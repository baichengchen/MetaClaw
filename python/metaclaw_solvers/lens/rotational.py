"""Bounded Fourier reduction of an explicitly supplied cyclic vector system.

This is an algebraic building block, not a continuum Maxwell/dome solver. The
caller must first establish that geometry, materials, mesh and boundary
conditions have the same C_N rotation symmetry. Vector components must be in
co-rotating local bases. Symmetry of a silhouette alone is insufficient.

Convention (the input is the FIRST BLOCK ROW, not the first column)::

    A[p, q] = K[(q - p) % N]
    sum_l K[l] x[(p + l) % N] = b[p]
    x_hat[m] = sum_p x[p] exp(-2 pi i m p / N) / sqrt(N)
    H[m] = sum_l K[l] exp(+2 pi i m l / N) = N * ifft(K)[m]
    H[m] x_hat[m] = b_hat[m]

Substitution and the finite Fourier orthogonality identity prove that these
modal equations are exactly equivalent to the supplied block-circulant system.
The PLUS sign in H is required by the block-row convention. Every interaction
with every other sector is retained in K; an isolated wedge is not equivalent.

All modes are solved by default. An explicit subset is accepted only if the
relative omitted RHS energy is at most 1e-24 for EACH excitation (or a stricter
caller threshold). Omitted solution coefficients are explicitly zero. This is
a particular solution, not a uniqueness certificate for unexamined modal
blocks. Small equation residuals do not establish conditioning, discretization
convergence, physical accuracy, material symmetry or continuum mode convergence.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np


MAX_SECTORS = 16_384
MAX_BLOCK_DIMENSION = 256
MAX_RIGHT_HAND_SIDES = 16
MAX_BLOCK_ENTRIES = 1_048_576
MAX_SOLVE_CUBIC_WORK = 67_108_864
MAX_WORKSPACE_BYTES = 128 * 1024**2
MAX_OMITTED_RHS_ENERGY_FRACTION = 1e-24
RESIDUAL_TOLERANCE = 1e-11


class CyclicAdmissionError(ValueError):
    """The explicitly supplied system violates the bounded input contract."""


class CyclicNumericalError(RuntimeError):
    """A selected modal solve or full-system residual failed; no result exists."""


@dataclass(frozen=True)
class CyclicSolveResult:
    """One solution of the declared discrete system, with immutable array views.

    ``solution`` and ``modal_solution`` have the input RHS shape. Fourier indices
    are canonical integers in [0, N); N-1 denotes harmonic -1. Residuals are
    ||A x - b||_2 / ||b||_2 per excitation, including any omitted excitation.
    Both residual and omitted energy are zero for an exactly zero RHS.
    ``estimated_workspace_bytes`` bounds declared array/workspace admission,
    not total process RSS or a vendor BLAS implementation's private memory.
    """

    solution: np.ndarray
    modal_solution: np.ndarray
    solved_modes: tuple[int, ...]
    relative_residuals: tuple[float, ...]
    normalized_residual: float
    omitted_rhs_energy_fractions: tuple[float, ...]
    sector_count: int
    block_dimension: int
    rhs_count: int
    estimated_workspace_bytes: int


def _array_header(value: np.ndarray, name: str, dimensions: tuple[int, ...]) -> None:
    # Do not call asarray on an unknown object: shape and resource admission
    # must precede conversion, allocation, callbacks or large-array scanning.
    if type(value) is not np.ndarray:
        raise CyclicAdmissionError(f"{name} must be a NumPy ndarray (no subclasses)")
    if value.ndim not in dimensions or value.dtype.kind not in "iufc":
        raise CyclicAdmissionError(f"{name} has an unsupported shape or numeric dtype")
    if value.dtype.itemsize > 16:
        raise CyclicAdmissionError(f"{name} dtype must fit a complex128 conversion")


def _mode_indices(modes, sectors: int) -> tuple[int, ...]:
    if modes is None:
        return tuple(range(sectors))
    if type(modes) is np.ndarray:
        if modes.ndim != 1 or modes.dtype.kind not in "iu":
            raise CyclicAdmissionError("modes must contain canonical integer Fourier indices")
    elif type(modes) not in (list, tuple):
        raise CyclicAdmissionError("modes must be an explicit list, tuple or integer ndarray")
    if len(modes) > sectors:
        raise CyclicAdmissionError("modes cannot contain more entries than sectors")
    checked = []
    for mode in modes:
        if isinstance(mode, (bool, np.bool_)) or not isinstance(mode, Integral):
            raise CyclicAdmissionError("modes must contain canonical integer Fourier indices")
        if not 0 <= mode < sectors:
            raise CyclicAdmissionError(f"mode indices must be in [0, {sectors})")
        checked.append(int(mode))
    if len(set(checked)) != len(checked):
        raise CyclicAdmissionError("duplicate mode indices are not permitted")
    return tuple(sorted(checked))


def _validate(block_row, rhs, modes, tolerance, budget):
    _array_header(block_row, "block_row", (3,))
    _array_header(rhs, "rhs", (2, 3))
    sectors, dimension, second_dimension = block_row.shape
    if not 1 <= sectors <= MAX_SECTORS or not 1 <= dimension <= MAX_BLOCK_DIMENSION:
        raise CyclicAdmissionError("sector count or block dimension exceeds the declared limits")
    if second_dimension != dimension or rhs.shape[:2] != (sectors, dimension):
        raise CyclicAdmissionError("expected block_row (N,d,d) and rhs (N,d) or (N,d,r)")
    rhs_count = rhs.shape[2] if rhs.ndim == 3 else 1
    if not 1 <= rhs_count <= MAX_RIGHT_HAND_SIDES:
        raise CyclicAdmissionError("right-hand-side count exceeds the declared limits")
    coefficients = sectors * dimension * dimension
    if coefficients > MAX_BLOCK_ENTRIES:
        raise CyclicAdmissionError("block-row coefficient count exceeds the declared limit")
    selected = _mode_indices(modes, sectors)
    if len(selected) * dimension**3 > MAX_SOLVE_CUBIC_WORK:
        raise CyclicAdmissionError("requested modal factorization work exceeds the declared limit")
    if isinstance(tolerance, (bool, np.bool_)) or not isinstance(tolerance, Real):
        raise CyclicAdmissionError("omitted RHS energy tolerance must be a finite real number")
    if not math.isfinite(tolerance) or not 0 <= tolerance <= MAX_OMITTED_RHS_ENERGY_FRACTION:
        raise CyclicAdmissionError("omitted RHS energy tolerance must be in [0, 1e-24]")
    if isinstance(budget, (bool, np.bool_)) or not isinstance(budget, Integral):
        raise CyclicAdmissionError("memory_budget_bytes must be an integer")
    if not 0 < budget <= MAX_WORKSPACE_BYTES:
        raise CyclicAdmissionError("memory budget must be in (0, 128 MiB]")
    vectors = sectors * dimension * rhs_count
    # Conservative simultaneous complex128 arrays, FFT/copy scratch and one
    # modal LAPACK workspace; this is not an OS process-memory enforcement.
    estimated = (16 * (4 * coefficients + 10 * vectors + 4 * dimension**2
                       + 4 * dimension * rhs_count)
                 + 16 * sectors * rhs_count + 64 * len(selected) + 65_536)
    if estimated > budget:
        raise CyclicAdmissionError(f"declared workspace requires {estimated} bytes; budget is {budget}")
    # Only admitted, bounded arrays are scanned or copied.
    if not np.isfinite(block_row).all() or not np.isfinite(rhs).all():
        raise CyclicAdmissionError("all block-row and RHS entries must be finite")
    return sectors, dimension, rhs_count, selected, estimated


def _relative_norm(numerator: np.ndarray, denominator: np.ndarray) -> float:
    """Stable norm ratio for bounded finite arrays, including exact zero RHS."""
    numerator_scale = float(np.max(np.abs(numerator), initial=0.0))
    denominator_scale = float(np.max(np.abs(denominator), initial=0.0))
    if denominator_scale == 0:
        return 0.0 if numerator_scale == 0 else math.inf
    if numerator_scale == 0:
        return 0.0
    numerator_norm = float(np.linalg.norm(numerator / numerator_scale))
    denominator_norm = float(np.linalg.norm(denominator / denominator_scale))
    return (numerator_scale / denominator_scale) * (numerator_norm / denominator_norm)


def _finite(value: np.ndarray, stage: str) -> None:
    if not np.isfinite(value).all():
        raise CyclicNumericalError(f"non-finite arithmetic during {stage}")


def solve_cyclic(
    block_row: np.ndarray,
    rhs: np.ndarray,
    *,
    modes: list[int] | tuple[int, ...] | np.ndarray | None = None,
    omitted_rhs_energy_tolerance: float = MAX_OMITTED_RHS_ENERGY_FRACTION,
    memory_budget_bytes: int = MAX_WORKSPACE_BYTES,
) -> CyclicSolveResult:
    """Solve an admitted block-circulant system without forming its dense matrix.

    Inputs must be plain NumPy numeric ndarrays: K has shape (N,d,d); b has
    shape (N,d) or (N,d,r), with independent excitations along the final axis.
    Neither input is mutated. All units and co-rotating vector components are
    caller-defined and must be consistent. Arbitrary nonsymmetric systems are
    not accepted through this representation, and symmetry is not inferred.

    Work is O(N d^2 log N + M d^3 + M d^2 r) for M selected modes; storage is
    O(N d^2 + N d r). Sector dimension d, kernel construction and physical
    discretization can still be large: this function makes no dome-scale
    speed, continuum accuracy or closed-form final-field claim.
    """
    sectors, dimension, rhs_count, selected, estimated = _validate(
        block_row, rhs, modes, omitted_rhs_energy_tolerance, memory_budget_bytes)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            blocks = np.array(block_row, dtype=np.complex128, copy=True)
            forcing = np.array(rhs, dtype=np.complex128, copy=True).reshape(sectors, dimension, rhs_count)
            operators = np.fft.ifft(blocks, axis=0) * sectors
            del blocks
            modal_rhs = np.fft.fft(forcing, axis=0, norm="ortho")
            _finite(operators, "operator Fourier transform")
            _finite(modal_rhs, "RHS Fourier transform")
            omitted = np.ones(sectors, dtype=bool)
            omitted[list(selected)] = False
            omitted_energy = tuple(
                _relative_norm(modal_rhs[omitted, :, column], modal_rhs[:, :, column])**2
                for column in range(rhs_count))
            if any(energy > omitted_rhs_energy_tolerance for energy in omitted_energy):
                raise CyclicAdmissionError(
                    "selected modes omit substantive RHS energy; include the excited modes "
                    f"(per-RHS omitted fractions: {omitted_energy})")
            modal_solution = np.zeros_like(modal_rhs)
            for mode in selected:
                try:
                    modal_solution[mode] = np.linalg.solve(operators[mode], modal_rhs[mode])
                except np.linalg.LinAlgError as error:
                    raise CyclicNumericalError(f"selected modal block {mode} is singular") from error
            _finite(modal_solution, "modal solve")
            solution = np.fft.ifft(modal_solution, axis=0, norm="ortho")
            # Re-transform reconstructed x, then apply every modal block. Thus
            # reconstruction error and the omitted RHS enter the full residual.
            transformed = np.fft.fft(solution, axis=0, norm="ortho")
            applied = np.fft.ifft(
                np.einsum("nij,njk->nik", operators, transformed), axis=0, norm="ortho")
            difference = applied - forcing
            _finite(solution, "reconstruction")
            _finite(difference, "full-system residual")
            residuals = tuple(_relative_norm(difference[:, :, column], forcing[:, :, column])
                              for column in range(rhs_count))
            if any(not math.isfinite(value) or value > RESIDUAL_TOLERANCE for value in residuals):
                raise CyclicNumericalError(
                    f"full-system relative residual exceeds {RESIDUAL_TOLERANCE}: {residuals}")
    except (FloatingPointError, OverflowError) as error:
        raise CyclicNumericalError("finite input exceeded representable numerical range") from error
    solution = solution.reshape(rhs.shape)
    modal_solution = modal_solution.reshape(rhs.shape)
    solution.flags.writeable = False
    modal_solution.flags.writeable = False
    return CyclicSolveResult(
        solution=solution,
        modal_solution=modal_solution,
        solved_modes=selected,
        relative_residuals=residuals,
        normalized_residual=max(residuals),
        omitted_rhs_energy_fractions=omitted_energy,
        sector_count=sectors,
        block_dimension=dimension,
        rhs_count=rhs_count,
        estimated_workspace_bytes=estimated,
    )
