"""Bounded selected-response preparation for the existing RFIC Maxwell operator.

This module solves ``A X = B`` and retains ``C X``; it never forms ``A**-1``.
``A``, ``B`` and ``C`` can be read unchanged from the native PNGF assembly export.
The iterative route uses right block-Jacobi or globally coupled equilibrated ILU
preconditioning and restarted global block GMRES (a shared Krylov polynomial,
not independent per-column GMRES).
All off-block coupling remains in A. A strict original-system residual is checked
for *each* source, including after restarting. No regularization, dropped physics,
or relaxed coupon tolerance is used when this inexpensive preconditioner fails.

This is a CPU numerical implementation and qualification entrypoint. It is not
automatically selected by the native campaign worker. Full-die throughput,
physical ports, material/mesh accuracy and external-solver agreement must still
be admitted by that worker's finite allocation before production use.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import math
import os
import subprocess
import struct
import sys
import time
from typing import Callable
import warnings
import zipfile

import numpy as np
import scipy
from scipy import linalg, sparse
from scipy.sparse.linalg import spilu, splu

from .coupling import checked_solve, measured_network


ORIGINAL_RESIDUAL_LIMIT = 1e-10


class MaxwellSolveFailure(RuntimeError):
    """A failed numerical solve with diagnostics; no partial bank is returned."""

    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


class _SparseFactorFailure(ValueError):
    def __init__(self, message, details):
        super().__init__(message)
        self.details = details


@dataclass(frozen=True)
class SolvePolicy:
    """Explicit work/memory ceilings, not a campaign allocation or physics gate."""

    memory_budget_bytes: int
    timeout_seconds: float
    source_batch_size: int = 2
    restart: int = 24
    maximum_cycles: int = 12
    preconditioner_block_size: int = 32
    residual_tolerance: float = ORIGINAL_RESIDUAL_LIMIT
    residual_chunk_rows: int = 2048
    preconditioner: str = "block_jacobi"
    ilu_fill_factor: float = 12.0
    ilu_drop_tolerance: float = 1e-6
    direct_fill_factor_limit: float = 64.0
    maximum_refinement_steps: int = 3
    retain_states: bool = False
    column_ordering: str = "COLAMD"
    factor_workspace_reserve_multiplier: int = 6

    def __post_init__(self):
        for name in ("memory_budget_bytes", "source_batch_size", "restart",
                     "maximum_cycles", "preconditioner_block_size", "residual_chunk_rows",
                     "maximum_refinement_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not (type(self.timeout_seconds) in (int, float)
                and math.isfinite(self.timeout_seconds) and self.timeout_seconds > 0):
            raise ValueError("A finite positive numerical deadline is required")
        if not (type(self.residual_tolerance) in (int, float)
                and math.isfinite(self.residual_tolerance)
                and 0 < self.residual_tolerance <= ORIGINAL_RESIDUAL_LIMIT):
            raise ValueError("The original-system 1e-10 ceiling cannot be weakened")
        if self.preconditioner not in ("block_jacobi", "equilibrated_ilu", "equilibrated_lu_refinement"):
            raise ValueError("Unknown admitted Maxwell preconditioner")
        if (type(self.ilu_fill_factor) not in (int, float)
                or not math.isfinite(self.ilu_fill_factor) or self.ilu_fill_factor < 1):
            raise ValueError("Finite ILU fill factor of at least one required")
        if (type(self.ilu_drop_tolerance) not in (int, float)
                or not math.isfinite(self.ilu_drop_tolerance) or not 0 <= self.ilu_drop_tolerance < 1):
            raise ValueError("Finite ILU drop tolerance in [0, 1) required")
        if (type(self.direct_fill_factor_limit) not in (int, float)
                or not math.isfinite(self.direct_fill_factor_limit) or self.direct_fill_factor_limit < 1):
            raise ValueError("Finite direct-factor fill ceiling required")
        if type(self.retain_states) is not bool:
            raise ValueError("Explicit twofold state-retention flag required")
        if self.retain_states and self.preconditioner != "equilibrated_lu_refinement":
            raise ValueError("Twofold state retention belongs to the explicit refinement route")
        if self.column_ordering not in ("COLAMD", "MMD_AT_PLUS_A"):
            raise ValueError("Explicit supported sparse column ordering required")
        if (type(self.factor_workspace_reserve_multiplier) is not int
                or self.factor_workspace_reserve_multiplier < 2):
            raise ValueError("At least two extra sparse-factor workspace reserves required")


def _csr(value, *, name, shape=None):
    if not sparse.issparse(value) or value.format != "csr":
        raise ValueError(f"{name} must be an explicit CSR operator")
    if value.dtype != np.dtype("complex128") or (shape is not None and value.shape != shape):
        raise ValueError(f"{name} must have the declared shape and complex128 values")
    value.check_format(full_check=True)
    if not value.has_canonical_format or not np.isfinite(value.data).all():
        raise ValueError(f"{name} must have finite, sorted, duplicate-free CSR entries")
    return value


def _bytes(value):
    return int(value.data.nbytes + value.indices.nbytes + value.indptr.nbytes)


def _finite(value, *, shape=None, name="array"):
    result = np.asarray(value, dtype=np.complex128)
    if (shape is not None and result.shape != shape) or not np.isfinite(result).all():
        raise ValueError(f"Finite {name} with its declared shape is required")
    return result


def _norm_columns(value):
    # Scaling prevents the ordinary squared norm from overflowing/underflowing
    # for a perfectly finite, very small or large physical source amplitude.
    scale = np.max(np.abs(value), axis=0)
    divisor = np.where(scale == 0, 1, scale)
    return scale * np.sqrt(np.sum(np.abs(value / divisor) ** 2, axis=0))


def _relative_columns(actual, reference):
    """Relative column errors without squaring tiny/huge physical magnitudes.

    Scale both operands before subtraction; an exactly zero reference accepts
    only an exactly zero actual column. No amplitude floor hides small errors.
    """
    actual = np.asarray(actual); reference = np.asarray(reference)
    if (actual.ndim != 2 or actual.shape != reference.shape or not actual.shape[0]
            or not np.isfinite(actual).all() or not np.isfinite(reference).all()):
        raise ValueError("Matching finite two-dimensional comparison arrays required")
    scale = np.maximum.reduce([np.max(abs(x), axis=0) for x in
        (actual.real, actual.imag, reference.real, reference.imag)])
    divisor = np.where(scale == 0, 1, scale)
    left = actual/divisor; right = reference/divisor
    numerator = _norm_columns(left-right); denominator = _norm_columns(right)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator/denominator
    return np.where((numerator == 0) & (denominator == 0), 0, result)


def _two_sum(a, b):
    high = a + b
    b_virtual = high - a
    low = (a - (high - b_virtual)) + (b - b_virtual)
    return high, low


def _product(a, b):
    """Dekker product, splitting significands to avoid splitter overflow."""
    a_m, a_e = np.frexp(a)
    b_m, b_e = np.frexp(b)
    splitter = float(2**27 + 1)
    a_split, b_split = splitter * a_m, splitter * b_m
    a_hi, b_hi = a_split - (a_split - a_m), b_split - (b_split - b_m)
    a_lo, b_lo = a_m - a_hi, b_m - b_hi
    product = a_m * b_m
    error = ((a_hi * b_hi - product) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    exponent = a_e + b_e
    high, low = np.ldexp(product, exponent), np.ldexp(error, exponent)
    if np.any((a != 0) & (b != 0) & (abs(high) < np.finfo(float).tiny)):
        raise ValueError("Residual product underflow requires an explicitly rescaled numerical problem")
    return high, low


def _accumulate(high, low, value, error):
    next_high, next_low = _two_sum(high, value)
    return _two_sum(next_high, low + next_low + error)


def _compensated_difference(a, state, source, *, state_low=None, chunk_rows=2048, checkpoint=None,
                            paired_backend=None, memory_budget_bytes=None):
    x = _finite(state, name="Maxwell state")
    if x.ndim != 2 or x.shape[0] != a.shape[1] or not x.shape[1]:
        raise ValueError("Independent Maxwell states must be [unknown, source]")
    x_low = None if state_low is None else _finite(state_low, shape=x.shape, name="low Maxwell state")
    b = _finite(source, shape=(a.shape[0], x.shape[1]), name="Maxwell sources")
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError("Positive residual row chunk required")
    if paired_backend is not None:
        from .paired_csr60 import CompiledPairedCSR
        if not isinstance(paired_backend, CompiledPairedCSR):
            raise ValueError("Explicit compiled original-difference backend required")
        if type(memory_budget_bytes) is not int or memory_budget_bytes <= 0 or chunk_rows > 65536:
            raise ValueError("Explicit compiled residual byte budget and bounded chunk required")
        # Count all resident columns as well as the largest contiguous source
        # group and native output. Admission precedes zeros/copies/output.
        stored = sum(value.nbytes for value in (a.data, a.indices, a.indptr))
        columns = min(4, x.shape[1])
        estimate = (2*stored + 2*x.nbytes + (0 if x_low is None else x_low.nbytes)
                    + 2*b.nbytes + 16*columns*(4*a.shape[1]+6*a.shape[0]) + 2**20)
        if estimate > memory_budget_bytes:
            raise MemoryError("Complete compiled residual workspace exceeds byte budget")
        residual = np.empty_like(b)
        for begin in range(0, x.shape[1], 4):
            if checkpoint is not None:
                checkpoint()
            end = min(begin+4, x.shape[1])
            low = np.zeros_like(x[:, begin:end]) if x_low is None else x_low[:, begin:end]
            residual[:, begin:end] = paired_backend.difference(a, x[:, begin:end], low,
                b[:, begin:end], memory_budget_bytes=memory_budget_bytes,
                chunk_rows=chunk_rows, checkpoint=checkpoint)
        return residual
    residual = np.empty_like(b)
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for begin in range(0, a.shape[0], chunk_rows):
            if checkpoint is not None:
                checkpoint()
            end = min(begin + chunk_rows, a.shape[0])
            starts = a.indptr[begin:end]
            lengths = np.diff(a.indptr[begin:end + 1])
            real_hi, imag_hi = b[begin:end].real.copy(), b[begin:end].imag.copy()
            real_lo, imag_lo = np.zeros_like(real_hi), np.zeros_like(imag_hi)
            for k in range(int(lengths.max(initial=0))):
                if checkpoint is not None and k % 128 == 0:
                    checkpoint()
                active = lengths > k
                indices = starts[active] + k
                values = a.data[indices, None]
                for component in (x,) if x_low is None else (x, x_low):
                    states = component[a.indices[indices]]
                    # b - ((ar*xr - ai*xi) + j*(ar*xi + ai*xr)).
                    for left, right, sign, real in (
                        (values.real, states.real, -1, True),
                        (values.imag, states.imag, 1, True),
                        (values.real, states.imag, -1, False),
                        (values.imag, states.real, -1, False),
                    ):
                        product, error = _product(left, right)
                        if real:
                            real_hi[active], real_lo[active] = _accumulate(
                                real_hi[active], real_lo[active], sign * product, sign * error)
                        else:
                            imag_hi[active], imag_lo[active] = _accumulate(
                                imag_hi[active], imag_lo[active], sign * product, sign * error)
            residual[begin:end] = (real_hi + real_lo) + 1j * (imag_hi + imag_lo)
    if not np.isfinite(residual).all():
        raise ValueError("Nonfinite original-system residual")
    return residual


def original_residual(operator, state, source, *, state_low=None, chunk_rows=2048, checkpoint=None,
                      paired_backend=None, memory_budget_bytes=None):
    """Return b-A(x_high+x_low), retaining both state components in every product.

    Windows NumPy longdouble is binary64. This checker instead retains product
    and summation error explicitly. It is not an interval-arithmetic proof, and
    it never treats a changed high component as the whole twofold solution.
    """
    a = _csr(operator, name="Maxwell matrix")
    if a.shape[0] != a.shape[1] or not a.shape[0]:
        raise ValueError("A nonempty square Maxwell matrix is required")
    residual = _compensated_difference(a, state, source, state_low=state_low,
                                      chunk_rows=chunk_rows, checkpoint=checkpoint,
                                      paired_backend=paired_backend, memory_budget_bytes=memory_budget_bytes)
    b = np.asarray(source)
    norms = _norm_columns(b)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("Every independent source must have a finite nonzero norm")
    return residual, _norm_columns(residual) / norms


def add_twofold_state(high, low, correction):
    """Error-preserving correction of the represented high+low complex state."""
    high = _finite(high, name="high state")
    low = _finite(low, shape=high.shape, name="low state")
    correction = _finite(correction, shape=high.shape, name="defect correction")
    real_hi, real_lo = _accumulate(high.real, low.real, correction.real, 0)
    imag_hi, imag_lo = _accumulate(high.imag, low.imag, correction.imag, 0)
    return real_hi + 1j * imag_hi, real_lo + 1j * imag_lo


def project_twofold(observations, high, low, *, chunk_rows=2048, checkpoint=None,
                    paired_backend=None, memory_budget_bytes=None):
    """Project the represented solution once, rather than first rounding high+low."""
    c = _csr(observations, name="Observation matrix")
    high = _finite(high, name="high state")
    if high.ndim != 2:
        raise ValueError("Independent twofold states required")
    if paired_backend is not None and (type(memory_budget_bytes) is not int
            or 16*c.shape[0]*high.shape[1] > memory_budget_bytes):
        raise MemoryError("Original projection source buffer exceeds explicit byte budget")
    zero = np.zeros((c.shape[0], high.shape[1]), dtype=complex)
    return -_compensated_difference(c, high, zero, state_low=low, chunk_rows=chunk_rows,
        checkpoint=checkpoint, paired_backend=paired_backend, memory_budget_bytes=memory_budget_bytes)


def combine_twofold_states(high, low, coefficients, *, chunk_rows=8192, checkpoint=None):
    """Form coherent states while retaining complex product and sum roundoff.

    This is a linear combination of retained independent solutions, not a new
    solve. Its unchanged original source/operator residual must be checked by
    the caller. Coefficients are [independent source, requested combination].
    """
    high = _finite(high, name="high source states")
    low = _finite(low, shape=high.shape, name="low source states")
    weights = _finite(coefficients, name="coherent source coefficients")
    if (high.ndim != 2 or not all(high.shape) or weights.ndim != 2
            or weights.shape[0] != high.shape[1] or not weights.shape[1]
            or type(chunk_rows) is not int or chunk_rows < 1):
        raise ValueError("Complete states, source coefficient matrix and positive row chunk required")
    result_high = np.empty((high.shape[0], weights.shape[1]), dtype=complex)
    result_low = np.empty_like(result_high)
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for begin in range(0, high.shape[0], chunk_rows):
            if checkpoint is not None:
                checkpoint()
            end = min(begin + chunk_rows, high.shape[0])
            real_terms, imag_terms = [], []
            def append_expansion(parts, value):
                # Keep errors until large source terms have cancelled; early
                # compression can discard the coherent state's leading digits.
                updated = []
                for prior in parts:
                    value, error = _two_sum(value, prior)
                    updated.append(error)
                updated.append(value)
                return updated
            for source in range(high.shape[1]):
                weight = weights[source][None, :]
                for component in (high, low):
                    state = component[begin:end, source, None]
                    for left, right, sign, real in (
                        (state.real, weight.real, 1, True),
                        (state.imag, weight.imag, -1, True),
                        (state.real, weight.imag, 1, False),
                        (state.imag, weight.real, 1, False),
                    ):
                        product, error = _product(left, right)
                        if real:
                            real_terms = append_expansion(append_expansion(real_terms, sign*product), sign*error)
                        else:
                            imag_terms = append_expansion(append_expansion(imag_terms, sign*product), sign*error)
            rh, rl = _two_sum(real_terms[-1], sum(real_terms[:-1]))
            ih, il = _two_sum(imag_terms[-1], sum(imag_terms[:-1]))
            result_high[begin:end] = rh + 1j*ih
            result_low[begin:end] = rl + 1j*il
    if not np.isfinite(result_high).all() or not np.isfinite(result_low).all():
        raise ValueError("Nonfinite coherent twofold state")
    return result_high, result_low


def read_native_operator(path, *, source_count, memory_budget_bytes):
    """Read exact native [A B; C 0] CSR; trailing zero observation RHS are omitted.

    This does not reinterpret material values, fix gauges, alter boundaries, or
    infer physical current normalization from column labels. The caller must
    bind the export to the canonical scene and the actual native assembly receipt.
    """
    path = Path(path)
    if type(memory_budget_bytes) is not int or memory_budget_bytes < 1:
        raise ValueError("Explicit positive read-memory budget required")
    with path.open("rb") as stream:
        header = stream.read(32)
    if len(header) != 32 or header[:8] != b"MCAPF001":
        raise ValueError("Exact native MCAPF001 CSR export required")
    n, nnz, selected = struct.unpack("<QQQ", header[8:])
    if not 0 < selected < n or not 0 < nnz <= n * n:
        raise ValueError("Native dimensions are invalid")
    if type(source_count) is not int or not 0 < source_count <= selected:
        raise ValueError("Explicit count of independent native source columns required")
    length = 32 + (n + 1) * 8 + nnz * 24 + selected * 8
    if path.stat().st_size != length:
        raise ValueError("Native CSR file length disagrees with its header")
    # Mapped input plus copies/slices and index validation workspace. This is a
    # conservative input admission; iterative workspace is admitted separately.
    if 4 * length + 64 * n > memory_budget_bytes:
        raise MemoryError("Native input read exceeds the declared memory budget")
    data = np.memmap(path, dtype=np.uint8, mode="r")
    offsets = np.ndarray((n + 1,), "<i8", buffer=data, offset=32)
    columns = np.ndarray((nnz,), "<i8", buffer=data, offset=32 + (n + 1) * 8)
    values = np.ndarray((nnz,), "<c16", buffer=data, offset=32 + (n + 1) * 8 + nnz * 8)
    selected_rows = np.ndarray((selected,), "<i8", buffer=data,
                               offset=32 + (n + 1) * 8 + nnz * 24)
    if (offsets[0] != 0 or offsets[-1] != nnz or np.any(np.diff(offsets) < 0)
            or np.any(columns < 0) or np.any(columns >= n)
            or not np.array_equal(selected_rows, np.arange(n - selected, n))):
        raise ValueError("Native CSR arrays or trailing Schur ordering are invalid")
    augmented = _csr(sparse.csr_matrix((values, columns, offsets), shape=(n, n)), name="Native CSR")
    interior = n - selected
    if np.any(augmented[interior:, interior:].data != 0):
        raise ValueError("Native export has a nonzero Schur boundary block")
    if np.any(augmented[:interior, interior + source_count:].data != 0):
        raise ValueError("Undeclared nonzero native source columns would be omitted")
    return {
        "operator": augmented[:interior, :interior].copy(),
        "sources": augmented[:interior, interior:interior + source_count].copy(),
        "observations": augmented[interior:, :interior].copy(),
        "native_unknowns": int(interior), "native_augmented_unknowns": int(n),
        "numerical_qualification": False, "physical_qualification": False,
    }


def memory_plan(operator, sources, observations, policy):
    """Peak numerical array estimate; no dense n-by-source history is retained."""
    if not isinstance(policy, SolvePolicy):
        raise ValueError("Explicit selected Maxwell SolvePolicy required")
    a = _csr(operator, name="Maxwell matrix")
    n = a.shape[0]
    if not n or a.shape != (n, n):
        raise ValueError("Nonempty square Maxwell matrix required")
    b = _csr(sources, name="Source matrix")
    c = _csr(observations, name="Observation matrix")
    if b.shape[0] != n or not b.shape[1] or c.shape[1] != n or not c.shape[0]:
        raise ValueError("Source/observation dimensions differ from the Maxwell operator")
    batch = min(policy.source_batch_size, b.shape[1])
    block = min(policy.preconditioner_block_size, n)
    # Fixed right preconditioning requires only V, not another retained Z basis.
    krylov = 16 * n * batch * (policy.restart + 1)
    dense_vectors = 16 * n * batch * 16
    preconditioner = 16 * n * block + 8 * n + 128 * math.ceil(n / block)
    local_factor_work = 16 * block * block * 4
    if policy.preconditioner in ("equilibrated_ilu", "equilibrated_lu_refinement"):
        # SuperLU fill_factor is a setup target, not a hard resident-memory
        # bound. Default to six factor-sized workspaces; a measured caller policy
        # can select an explicit smaller reserve (at least two). The contained process
        # enforces measured memory/time and checks the resulting factor storage.
        fill = (policy.ilu_fill_factor if policy.preconditioner == "equilibrated_ilu"
                else policy.direct_fill_factor_limit)
        preconditioner = math.ceil(24 * a.nnz * fill) + 32 * n
        local_factor_work = policy.factor_workspace_reserve_multiplier * preconditioner + 4 * _bytes(a)
    residual_work = 512 * min(policy.residual_chunk_rows, n) * batch
    small_krylov = 16 * (policy.restart + 1) ** 2 * 6
    projected = 16 * c.shape[0] * b.shape[1]
    retained_states = 32 * n * b.shape[1] if policy.retain_states else 0
    # Include supplied sparse arrays and private operator/preconditioner copies.
    sparse_storage = 3 * (_bytes(a) + _bytes(b) + _bytes(c))
    subtotal = (krylov + dense_vectors + preconditioner + local_factor_work
                + residual_work + small_krylov + projected + sparse_storage + retained_states)
    # Python/BLAS overhead and bounded local work arrays, not a measured RSS claim.
    estimated = math.ceil(subtotal * 1.25) + 8 * 2**20
    return {
        "schema": "metahz.rfic-selected-maxwell-memory/1", "unknowns": n,
        "source_count": b.shape[1], "observation_count": c.shape[0],
        "source_batch_size": batch, "restart": policy.restart,
        "preconditioner_block_size": block, "estimated_peak_bytes": estimated,
        "preconditioner": policy.preconditioner,
        "memory_budget_bytes": policy.memory_budget_bytes,
        "admitted": estimated <= policy.memory_budget_bytes,
        "full_inverse_formed": False, "full_source_states_retained": policy.retain_states,
        "retained_state_bytes": retained_states,
        "estimate_is_measured_peak": False,
    }


def operator_diagnostics(operator):
    """Read-only scaling diagnostics, without inventing a condition estimate.

    A zero pivot in an incomplete factor is not proof that the original A is
    singular. Gradient/nullspace diagnosis additionally needs the same assembly's
    bound derivative/gradient operators and PML convention, which CSR alone does
    not identify.
    """
    a = _csr(operator, name="Maxwell matrix")
    if not a.shape[0] or a.shape[0] != a.shape[1]:
        raise ValueError("Nonempty square Maxwell matrix required")
    rows = np.asarray(abs(a).max(axis=1).toarray()).ravel()
    diagonal = abs(a.diagonal())
    nonzero = rows[rows > 0]
    scaled = sparse.diags(np.divide(1.0, rows, out=np.zeros_like(rows), where=rows != 0)) @ a
    columns = np.asarray(abs(scaled).max(axis=0).toarray()).ravel()
    return dict(unknowns=a.shape[0], nonzeros=a.nnz,
        row_magnitude_min=float(rows.min()), row_magnitude_max=float(rows.max()),
        nonzero_row_scale_ratio=None if not len(nonzero) else float(nonzero.max() / nonzero.min()),
        diagonal_magnitude_min=float(diagonal.min()), diagonal_magnitude_max=float(diagonal.max()),
        zero_rows=int(np.count_nonzero(rows == 0)), zero_columns=int(np.count_nonzero(columns == 0)),
        row_equilibrated_column_min=float(columns.min()), row_equilibrated_column_max=float(columns.max()),
        zero_diagonal_entries=int(np.count_nonzero(diagonal == 0)),
        condition_number_estimated=False, gradient_nullspace_tested=False,
        gradient_diagnostic_dependency="Same-assembly discrete gradient and PML convention required")


class _BlockJacobi:
    def __init__(self, operator, block_size, checkpoint):
        self.blocks = []
        self.n = operator.shape[0]
        self.checkpoint = checkpoint
        self.diagnostics = {"kind": "block_jacobi", "operator_modified": False}
        for begin in range(0, self.n, block_size):
            checkpoint()
            end = min(begin + block_size, self.n)
            block = operator[begin:end, begin:end].toarray()
            # No shifts, artificial conductivity, diagonal replacement or drop
            # tolerance. A singular local block rejects this preconditioner.
            with warnings.catch_warnings():
                warnings.simplefilter("error", linalg.LinAlgWarning)
                try:
                    factors = linalg.lu_factor(block, overwrite_a=True, check_finite=True)
                except (linalg.LinAlgWarning, ValueError) as exc:
                    raise ValueError(f"Singular block-Jacobi block at row {begin}") from exc
            if not np.isfinite(factors[0]).all() or np.any(np.diag(factors[0]) == 0):
                raise ValueError(f"Invalid block-Jacobi factor at row {begin}")
            self.blocks.append((begin, end, factors))

    def apply(self, rhs):
        result = np.empty_like(rhs)
        for begin, end, factor in self.blocks:
            self.checkpoint()
            result[begin:end] = linalg.lu_solve(factor, rhs[begin:end], check_finite=False)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite preconditioned state")
        return result


class _EquilibratedILU:
    """Global sparse factors are a preconditioner, never the accepted equation."""

    def __init__(self, operator, policy, checkpoint, event_callback=None):
        checkpoint()
        self.checkpoint = checkpoint
        row_magnitude = np.asarray(abs(operator).max(axis=1).toarray()).ravel()
        if np.any(row_magnitude == 0) or not np.isfinite(row_magnitude).all():
            raise ValueError("Maxwell operator has a missing or nonfinite equation")
        row_scaled = sparse.diags(1 / row_magnitude) @ operator
        column_magnitude = np.asarray(abs(row_scaled).max(axis=0).toarray()).ravel()
        if np.any(column_magnitude == 0) or not np.isfinite(column_magnitude).all():
            raise ValueError("Maxwell operator has an unconstrained or nonfinite unknown")
        scaled = (row_scaled @ sparse.diags(1 / column_magnitude)).tocsc()
        self.rows, self.columns = row_magnitude, column_magnitude
        direct = policy.preconditioner == "equilibrated_lu_refinement"
        fill = policy.direct_fill_factor_limit if direct else policy.ilu_fill_factor
        self.diagnostics = {"kind": policy.preconditioner, "operator_modified": False,
            "row_magnitude_min": float(row_magnitude.min()),
            "row_magnitude_max": float(row_magnitude.max()),
            "column_magnitude_min": float(column_magnitude.min()),
            "column_magnitude_max": float(column_magnitude.max()),
            "drop_tolerance": None if direct else policy.ilu_drop_tolerance,
            "fill_factor_limit": fill,
            "column_ordering": policy.column_ordering,
            "factorization": "SuperLU general complex complete LU" if direct else "SuperLU general complex incomplete LU",
            "condition_number_estimated": False}
        checkpoint()
        # The entire call must run inside solve_selected_contained. SuperLU does
        # not expose a safe Python cancellation callback while factoring.
        try:
            if event_callback is not None:
                event_callback("native_factor_enter", utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                               factorization=self.diagnostics["factorization"], unknowns=operator.shape[0],
                               nonzeros=operator.nnz)
            self.factor = (splu(scaled, permc_spec=policy.column_ordering, diag_pivot_thresh=1.0, options={"Equil": False})
                if direct else spilu(scaled, drop_tol=policy.ilu_drop_tolerance,
                    fill_factor=policy.ilu_fill_factor, permc_spec=policy.column_ordering,
                    diag_pivot_thresh=1.0, options={"Equil": False}))
            if event_callback is not None:
                event_callback("native_factor_return", utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
        except RuntimeError as exc:
            raise _SparseFactorFailure(str(exc), self.diagnostics) from exc
        checkpoint()
        factor_nnz = self.factor.L.nnz + self.factor.U.nnz
        self.diagnostics["factor_nnz"] = factor_nnz
        self.diagnostics["actual_fill_factor"] = factor_nnz / max(operator.nnz, 1)
        if factor_nnz > math.ceil(operator.nnz * fill):
            raise _SparseFactorFailure(
                f"Actual sparse factor fill {self.diagnostics['actual_fill_factor']:.9g} exceeds admitted {fill}",
                self.diagnostics)

    def apply(self, rhs):
        self.checkpoint()
        result = self.factor.solve(rhs / self.rows[:, None]) / self.columns[:, None]
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite globally preconditioned state")
        return result


def _refine_selected(a, b, c, policy, factor, diagnostics, checkpoint, event, initial_state):
    warm = None if initial_state is None else _finite(initial_state, shape=b.shape, name="initial native state")
    diagnostics["initial_state"] = "retained supplied complex128 state" if warm is not None else "fresh sparse-LU solve"
    diagnostics["state_representation"] = "complex128 high plus complex128 low"
    diagnostics["factorizations"] = 1
    diagnostics["refinement_rhs_blocks"] = 0
    result = np.empty((c.shape[0], b.shape[1]), dtype=complex)
    all_high = np.empty(b.shape, dtype=complex) if policy.retain_states else None
    all_low = np.empty(b.shape, dtype=complex) if policy.retain_states else None
    for begin in range(0, b.shape[1], policy.source_batch_size):
        checkpoint()
        end = min(begin + policy.source_batch_size, b.shape[1])
        rhs = b[:, begin:end].toarray()
        high = warm[:, begin:end].copy() if warm is not None else factor.apply(rhs)
        low = np.zeros_like(high)
        record = dict(source_columns=list(range(begin, end)), residual_history=[],
                      defect_corrections=0, completed=False)
        diagnostics["source_batches"].append(record)
        for step in range(policy.maximum_refinement_steps + 1):
            checkpoint()
            defect, relative = original_residual(a, high, rhs, state_low=low,
                chunk_rows=policy.residual_chunk_rows, checkpoint=checkpoint)
            record["residual_history"].append(relative.tolist())
            event("twofold_original_residual", source_columns=list(range(begin, end)),
                  step=step, relative_residuals=relative.tolist())
            if np.all(relative <= policy.residual_tolerance):
                record["completed"] = True
                break
            if step == policy.maximum_refinement_steps:
                break
            correction = factor.apply(defect)
            high, low = add_twofold_state(high, low, correction)
            record["defect_corrections"] += 1
            diagnostics["refinement_rhs_blocks"] += 1
        record["maximum_original_relative_residual"] = float(relative.max())
        if not record["completed"]:
            raise ValueError("Twofold original Maxwell residual exceeds strict tolerance after bounded refinement")
        # Report why rounding the represented state would be a different result.
        _, high_only_residual = original_residual(a, high, rhs,
            chunk_rows=policy.residual_chunk_rows, checkpoint=checkpoint)
        record["high_only_relative_residual"] = high_only_residual.tolist()
        result[:, begin:end] = project_twofold(c, high, low,
            chunk_rows=policy.residual_chunk_rows, checkpoint=checkpoint)
        if all_high is not None:
            all_high[:, begin:end], all_low[:, begin:end] = high, low
    answer = {"response": result}
    if all_high is not None:
        answer.update(state_high=all_high, state_low=all_low)
    return answer


def solve_selected(operator, sources, observations, *, policy: SolvePolicy,
                   cancel_check: Callable[[], bool] | None = None,
                   event_callback=None, initial_state=None, _contained=False):
    """Return strict original-CSR selected responses with bounded work.

    The returned matrix is [observation, actual source]. Source columns are
    normalized independently during Arnoldi, then restored before the strict
    residual and projection. A weak source can never hide behind a strong one.
    Cancellation/deadline checks bound Python work at iteration/row-chunk/local
    factor boundaries; callers still need an owned-process timeout for a stuck
    native BLAS call. No worker, ledger, GPU or thread settings are changed here.
    """
    if not isinstance(policy, SolvePolicy):
        raise ValueError("Explicit selected Maxwell SolvePolicy required")
    if policy.preconditioner in ("equilibrated_ilu", "equilibrated_lu_refinement") and not _contained:
        raise ValueError("Sparse factors require solve_selected_contained for native factor memory/deadline enforcement")
    if initial_state is not None and policy.preconditioner != "equilibrated_lu_refinement":
        raise ValueError("A retained native state requires the explicit twofold refinement route")
    plan = memory_plan(operator, sources, observations, policy)
    if initial_state is not None:
        initial_state = _finite(initial_state, shape=sources.shape, name="initial native state")
        plan["estimated_peak_bytes"] += initial_state.nbytes * 2
        plan["admitted"] = plan["estimated_peak_bytes"] <= policy.memory_budget_bytes
    diagnostics = {
        "schema": "metahz.rfic-selected-maxwell-solve/1",
        "method": "right-preconditioned restarted global-block-GMRES",
        "policy": asdict(policy), "memory": plan, "source_batches": [],
        "residual_accumulation": "compensated binary64 products and sums",
        "original_operator_unchanged": True, "full_inverse_formed": False,
        "solver_completed": False, "numerical_qualification": False,
        "physical_qualification": False,
        "software": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
    }
    if policy.preconditioner == "equilibrated_lu_refinement":
        diagnostics["method"] = "equilibrated sparse LU with compensated high+low same-factor defect refinement"
    if not plan["admitted"]:
        raise MaxwellSolveFailure("Selected Maxwell workspace exceeds memory budget", diagnostics)
    start = time.monotonic()

    def event(stage, **details):
        if event_callback is not None:
            event_callback(dict(stage=stage, elapsed_seconds=time.monotonic() - start, **details))

    def checkpoint():
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Selected Maxwell solve cancelled")
        if time.monotonic() - start > policy.timeout_seconds:
            raise TimeoutError("Selected Maxwell numerical deadline exceeded")

    try:
        checkpoint()
        a = operator.copy()
        b = sources.copy()
        c = observations.copy()
        diagnostics["operator"] = operator_diagnostics(a)
        event("operator_diagnostics", **diagnostics["operator"])
        event("preconditioner_started", kind=policy.preconditioner)
        preconditioner = (_EquilibratedILU(a, policy, checkpoint, event_callback=event)
            if policy.preconditioner in ("equilibrated_ilu", "equilibrated_lu_refinement")
            else _BlockJacobi(a, plan["preconditioner_block_size"], checkpoint))
        diagnostics["preconditioner"] = preconditioner.diagnostics
        event("preconditioner_completed", **preconditioner.diagnostics)
        diagnostics["preconditioner_seconds"] = time.monotonic() - start
        if policy.preconditioner == "equilibrated_lu_refinement":
            answer = _refine_selected(a, b, c, policy, preconditioner, diagnostics,
                                      checkpoint, event, initial_state)
            checkpoint()
            diagnostics["solver_completed"] = True
            diagnostics["maximum_original_relative_residual"] = max(
                r["maximum_original_relative_residual"] for r in diagnostics["source_batches"])
            diagnostics["elapsed_seconds"] = time.monotonic() - start
            return {**answer, "diagnostics": diagnostics}
        result = np.empty((c.shape[0], b.shape[1]), dtype=complex)
        for begin in range(0, b.shape[1], plan["source_batch_size"]):
            checkpoint()
            end = min(begin + plan["source_batch_size"], b.shape[1])
            rhs = b[:, begin:end].toarray()
            norms = _norm_columns(rhs)
            if np.any(norms == 0) or not np.isfinite(norms).all():
                raise ValueError("Every independent Maxwell source must have finite nonzero norm")
            state = np.zeros_like(rhs)
            batch_report = {"source_columns": list(range(begin, end)), "iterations": 0,
                            "residual_history": [], "arnoldi_residual_history": [],
                            "completed": False}
            diagnostics["source_batches"].append(batch_report)
            for cycle in range(policy.maximum_cycles):
                checkpoint()
                residual, relative = original_residual(a, state * norms, rhs,
                    chunk_rows=policy.residual_chunk_rows, checkpoint=checkpoint)
                batch_report["residual_history"].append(relative.tolist())
                event("original_residual", source_columns=list(range(begin, end)), cycle=cycle,
                      relative_residuals=relative.tolist())
                if np.all(relative <= policy.residual_tolerance):
                    break
                # Compute the scaled residual from the compensated original one
                # rather than the potentially optimistic Arnoldi residual.
                residual /= norms
                beta = float(linalg.norm(residual))
                basis = np.empty((policy.restart + 1, *rhs.shape), dtype=complex)
                basis[0] = residual / beta
                h = np.zeros((policy.restart + 1, policy.restart), dtype=complex)
                g = np.zeros(policy.restart + 1, dtype=complex)
                g[0] = beta
                update = None
                for k in range(policy.restart):
                    checkpoint()
                    work = a @ preconditioner.apply(basis[k])
                    # Reorthogonalization matters for highly scaled finite-metal
                    # systems. A shared block inner product also handles linearly
                    # dependent RHS without a rank-deficient block QR inverse.
                    for _ in range(2):
                        for j in range(k + 1):
                            coefficient = np.vdot(basis[j], work)
                            h[j, k] += coefficient
                            work -= coefficient * basis[j]
                    h[k + 1, k] = linalg.norm(work)
                    small_h = h[:k + 2, :k + 1]
                    weights = linalg.lstsq(small_h, g[:k + 2],
                                          check_finite=True, lapack_driver="gelsy")[0]
                    batch_report["iterations"] += 1
                    arnoldi_residual = float(linalg.norm(g[:k + 2] - small_h @ weights))
                    batch_report["arnoldi_residual_history"].append(arnoldi_residual)
                    event("arnoldi_residual", source_columns=list(range(begin, end)), cycle=cycle,
                          iteration=k, global_scaled_residual=arnoldi_residual)
                    breakdown = abs(h[k + 1, k]) <= np.finfo(float).eps * max(
                        1.0, float(linalg.norm(h[:k + 1, k])))
                    if arnoldi_residual <= policy.residual_tolerance * 0.1 or breakdown or k + 1 == policy.restart:
                        combined = np.zeros_like(state)
                        for j, weight in enumerate(weights):
                            combined += weight * basis[j]
                        update = preconditioner.apply(combined)
                        break
                    basis[k + 1] = work / h[k + 1, k]
                state += update
                if not np.isfinite(state).all():
                    raise ValueError("Nonfinite iterated Maxwell state")
                # Release the Krylov basis before allocating the next one.
                del basis, work, combined, update
            # This check is also mandatory when the last allowed cycle finishes.
            checkpoint()
            full_state = state * norms
            _, relative = original_residual(a, full_state, rhs,
                chunk_rows=policy.residual_chunk_rows, checkpoint=checkpoint)
            batch_report["residual_history"].append(relative.tolist())
            event("final_original_residual", source_columns=list(range(begin, end)),
                  relative_residuals=relative.tolist())
            converged = bool(np.all(relative <= policy.residual_tolerance))
            batch_report["completed"] = converged
            batch_report["maximum_original_relative_residual"] = float(relative.max())
            if not converged:
                raise ValueError("Original Maxwell residual exceeds strict tolerance after bounded iterations")
            result[:, begin:end] = c @ full_state
            if not np.isfinite(result[:, begin:end]).all():
                raise ValueError("Nonfinite selected Maxwell response")
        checkpoint()
        diagnostics["solver_completed"] = True
        diagnostics["maximum_original_relative_residual"] = max(
            r["maximum_original_relative_residual"] for r in diagnostics["source_batches"])
        diagnostics["elapsed_seconds"] = time.monotonic() - start
        return {"response": result, "diagnostics": diagnostics}
    except (ValueError, ArithmeticError, RuntimeError, MemoryError, linalg.LinAlgError,
            InterruptedError, TimeoutError) as exc:
        if isinstance(exc, _SparseFactorFailure):
            diagnostics["preconditioner"] = exc.details
            event("sparse_factor_failed", **exc.details)
        diagnostics["elapsed_seconds"] = time.monotonic() - start
        diagnostics["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        raise MaxwellSolveFailure(str(exc), diagnostics) from exc


def solve_selected_contained(operator, sources, observations, *, policy: SolvePolicy,
                             workdir, cancel_check=None, initial_state=None):
    """Owned subprocess envelope for native sparse factor setup/solve; retain failed inputs.

    ``workdir`` must be a fresh directory under the caller's temporary campaign
    area. Observed child + parent RSS and retained scratch bytes share the same
    declared ceiling. Memory is sampled every 20 ms (not an OS hard-limit claim).
    The subprocess is killed on cancellation or the finite deadline; unrelated
    processes and the pre-existing campaign allocation are never touched.
    """
    import psutil
    from metaclaw_core import yaml_io

    plan = memory_plan(operator, sources, observations, policy)
    if initial_state is not None:
        if policy.preconditioner != "equilibrated_lu_refinement":
            raise ValueError("A retained native state requires the explicit twofold refinement route")
        initial_state = _finite(initial_state, shape=sources.shape, name="initial native state")
        plan["estimated_peak_bytes"] += initial_state.nbytes * 2
        plan["admitted"] = plan["estimated_peak_bytes"] <= policy.memory_budget_bytes
    workdir = Path(workdir).resolve()
    start = time.monotonic()
    report = {"schema": "metahz.rfic-contained-selected-maxwell/1", "memory": plan,
        "solver_completed": False, "physical_qualification": False,
        "native_gpu_launch": False, "sample_period_seconds": .02}
    if not plan["admitted"]:
        raise MaxwellSolveFailure("Contained selected Maxwell memory admission failed", report)
    if workdir.exists():
        raise FileExistsError("A fresh retained numerical work directory is required")
    workdir.mkdir(parents=True)
    for name, matrix in (("operator", operator), ("sources", sources), ("observations", observations)):
        sparse.save_npz(workdir / f"{name}.npz", matrix, compressed=False)
    yaml_io.write_yaml(workdir / "policy.yaml", asdict(policy), overwrite=False)
    if initial_state is not None:
        with (workdir / "initial-state.npy").open("xb") as stream:
            np.save(stream, initial_state)
    process = None
    failure = None
    peak_child = peak_total = 0
    try:
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Contained Maxwell solve cancelled before launch")
        environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with (workdir / "process.log").open("x", encoding="utf8") as log:
            process = subprocess.Popen([sys.executable, "-m", __name__, "--contained-run", str(workdir)],
                stdout=log, stderr=subprocess.STDOUT, env=environment,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            owner = psutil.Process(process.pid)
            parent = psutil.Process()
            while process.poll() is None:
                if cancel_check is not None and cancel_check():
                    raise InterruptedError("Contained Maxwell solve cancelled")
                if time.monotonic() - start >= policy.timeout_seconds:
                    raise TimeoutError("Contained Maxwell deadline exceeded including native sparse factor setup")
                try:
                    child_rss = owner.memory_info().rss
                except psutil.NoSuchProcess:
                    break
                scratch = sum(path.stat().st_size for path in workdir.iterdir() if path.is_file())
                total = child_rss + parent.memory_info().rss + scratch
                peak_child, peak_total = max(peak_child, child_rss), max(peak_total, total)
                if total > policy.memory_budget_bytes:
                    raise MemoryError("Contained Maxwell observed parent/child/scratch memory ceiling exceeded")
                time.sleep(.02)
            code = process.wait(timeout=2)
        if time.monotonic() - start >= policy.timeout_seconds:
            raise TimeoutError("Contained Maxwell deadline exceeded before result admission")
        report["exit_code"] = code
        if (workdir / "result.yaml").is_file():
            report["numerical_solve"] = yaml_io.read_yaml(workdir / "result.yaml", max_bytes=32 * 2**20)
        if code or not report.get("numerical_solve", {}).get("solver_completed"):
            raise RuntimeError(report.get("numerical_solve", {}).get("failure", {}).get(
                "message", "Contained Maxwell numerical solver did not complete"))
        native_peak = report["numerical_solve"].get("process_peak_working_set_bytes", 0)
        if native_peak > policy.memory_budget_bytes:
            raise MemoryError("Retained native working-set peak exceeds the declared memory ceiling")
        response = np.load(workdir / "response.npy", allow_pickle=False)
        if response.shape != (observations.shape[0], sources.shape[1]) or not np.isfinite(response).all():
            raise ValueError("Contained Maxwell response shape or finite-value check failed")
        report["solver_completed"] = True
    except (OSError, ValueError, RuntimeError, InterruptedError, TimeoutError, MemoryError) as exc:
        failure = exc
        report["failure"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=3)
        report.update(elapsed_seconds=time.monotonic() - start,
            sampled_peak_child_rss_bytes=peak_child,
            sampled_peak_parent_child_scratch_bytes=peak_total,
            owned_process_exited=process is None or process.poll() is not None)
        yaml_io.write_yaml(workdir / "process.yaml", report, overwrite=False, max_bytes=32 * 2**20)
    if failure is not None:
        raise MaxwellSolveFailure(str(failure), report) from failure
    answer = {"response": response, "diagnostics": report}
    if policy.retain_states:
        answer["state_artifacts"] = {
            "representation": "complex128 high plus complex128 low",
            "high": str(workdir / "state_high.npy"), "low": str(workdir / "state_low.npy"),
            "both_required": True,
        }
    return answer


def load_twofold_result(workdir, *, memory_budget_bytes, cancel_check=None):
    """Verify a retained pair and its projection; a lone high state is rejected.

    This read-only loader repeats no factorization or solve. Its independent
    original-equation check prevents a consumer from silently dropping the low
    component, or from treating high-only fields as the qualified projection.
    Physical qualification is never acquired by reading the saved arrays.
    """
    from metaclaw_core import yaml_io

    if type(memory_budget_bytes) is not int or memory_budget_bytes < 1:
        raise ValueError("Explicit retained-result read memory ceiling required")
    root = Path(workdir)
    report = yaml_io.read_yaml(root / "process.yaml", max_bytes=32 * 2**20)
    numerical = report.get("numerical_solve", {})
    if (report.get("schema") != "metahz.rfic-contained-selected-maxwell/1"
            or report.get("solver_completed") is not True
            or numerical.get("solver_completed") is not True
            or numerical.get("state_representation") != "complex128 high plus complex128 low"
            or numerical.get("policy", {}).get("retain_states") is not True):
        raise ValueError("Completed retained twofold solve receipt required")
    policy = SolvePolicy(**numerical["policy"])
    names = ("operator.npz", "sources.npz", "observations.npz", "state_high.npy", "state_low.npy", "response.npy")
    for name in names:
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise ValueError("Both regular high and low state artifacts and original inputs are required")
    uncompressed = sum((root / name).stat().st_size for name in names if name.endswith(".npy"))
    for name in names[:3]:
        with zipfile.ZipFile(root / name) as archive:
            uncompressed += sum(entry.file_size for entry in archive.infolist())
    if 4 * uncompressed + 8 * 2**20 > memory_budget_bytes:
        raise MemoryError("Retained twofold arrays exceed the read memory ceiling")
    a, b, c = [_csr(sparse.load_npz(root / name), name=name) for name in names[:3]]
    declared = numerical.get("memory", {})
    if (a.shape != (b.shape[0], b.shape[0]) or c.shape[1] != b.shape[0]
            or not b.shape[1] or not c.shape[0]
            or declared.get("unknowns") != a.shape[0]
            or declared.get("source_count") != b.shape[1]
            or declared.get("observation_count") != c.shape[0]):
        raise ValueError("Retained original operator/source/observation shape mismatch")
    high = np.load(root / "state_high.npy", mmap_mode="r", allow_pickle=False)
    low = np.load(root / "state_low.npy", mmap_mode="r", allow_pickle=False)
    response = np.load(root / "response.npy", allow_pickle=False)
    if high.dtype != np.complex128 or low.dtype != np.complex128 or high.shape != b.shape or low.shape != b.shape:
        raise ValueError("The complete complex128 high and low state pair is required")
    _finite(response, shape=(c.shape[0], b.shape[1]), name="retained projected response")
    residuals = []
    started = time.monotonic()

    def checkpoint():
        if cancel_check is not None and cancel_check():
            raise InterruptedError("Retained twofold read cancelled")
        if time.monotonic() - started > policy.timeout_seconds:
            raise TimeoutError("Retained twofold read deadline exceeded")

    for begin in range(0, b.shape[1], policy.source_batch_size):
        checkpoint()
        end = min(begin + policy.source_batch_size, b.shape[1])
        _, relative = original_residual(a, high[:, begin:end], b[:, begin:end].toarray(),
            state_low=low[:, begin:end], chunk_rows=policy.residual_chunk_rows, checkpoint=checkpoint)
        if np.any(relative > policy.residual_tolerance):
            raise ValueError("Retained high+low pair fails the original Maxwell residual")
        projected = project_twofold(c, high[:, begin:end], low[:, begin:end],
                                   chunk_rows=policy.residual_chunk_rows, checkpoint=checkpoint)
        norm = np.maximum(_norm_columns(projected), np.finfo(float).tiny)
        if np.any(_norm_columns(projected - response[:, begin:end]) / norm > ORIGINAL_RESIDUAL_LIMIT):
            raise ValueError("Retained response did not preserve the twofold projection")
        residuals.extend(relative.tolist())
    return {"response": response, "diagnostics": report, "pair_verified": True,
            "original_relative_residuals": residuals, "physical_qualification": False,
            "state_artifacts": {"high": str(root / "state_high.npy"),
                                "low": str(root / "state_low.npy"), "both_required": True}}


def _contained_worker(workdir):
    from metaclaw_core import yaml_io
    import psutil

    root = Path(workdir)
    policy = SolvePolicy(**yaml_io.read_yaml(root / "policy.yaml"))
    matrices = [sparse.load_npz(root / f"{name}.npz") for name in ("operator", "sources", "observations")]
    warm_path = root / "initial-state.npy"
    initial = np.load(warm_path, allow_pickle=False) if warm_path.is_file() else None
    code = 0
    try:
        with (root / "iterations.yaml").open("x", encoding="utf8") as events:
            def write_event(value):
                events.write("---\n" + yaml_io.dumps(value))
                events.flush()
            answer = solve_selected(*matrices, policy=policy, _contained=True,
                                    event_callback=write_event, initial_state=initial)
        report = answer["diagnostics"]
        with (root / "response.npy").open("xb") as stream:
            np.save(stream, answer["response"])
        if policy.retain_states:
            for name in ("state_high", "state_low"):
                with (root / f"{name}.npy").open("xb") as stream:
                    np.save(stream, answer[name])
    except MaxwellSolveFailure as exc:
        report, code = exc.diagnostics, 2
    process_memory = psutil.Process().memory_info()
    report["process_rss_at_completion"] = process_memory.rss
    if hasattr(process_memory, "peak_wset"):
        report["process_peak_working_set_bytes"] = process_memory.peak_wset
    yaml_io.write_yaml(root / "result.yaml", report, overwrite=False, max_bytes=32 * 2**20)
    return code


def port_network(voltage, current, reference_ohm=50.0):
    """Use the existing RMS into-network V/I conversion, retaining all entries.

    Both arrays are actual [port, source] observations, with one independent
    source per port. This does not infer terminal currents from the impressed
    source amplitudes or transfer physical port qualification from the solver.
    """
    v, i = _finite(voltage), _finite(current)
    if v.ndim != 2 or i.shape != v.shape or v.shape[0] != v.shape[1] or not v.shape[0]:
        raise ValueError("Complete independent voltage and current observations required")
    # Reject complex references before the existing convenience converter can
    # cast them to real and inadvertently discard their imaginary component.
    if np.iscomplexobj(reference_ohm):
        raise ValueError("Real positive reference resistances required")
    network = measured_network(v[None], i[None], reference_ohm)
    incoming, outgoing, scattering = (network[k][0] for k in ("incident", "outgoing", "S"))
    error = _norm_columns(outgoing - scattering @ incoming)
    scale = np.maximum(_norm_columns(outgoing), _norm_columns(incoming))
    relative = error / scale
    if not np.isfinite(relative).all() or np.any(relative > ORIGINAL_RESIDUAL_LIMIT):
        raise ValueError("Full port-wave matrix reconstruction failed")
    return {"S": scattering, "incident_basis": incoming, "outgoing_basis": outgoing,
            "incident_condition": float(network["condition"][0]),
            "wave_equation_relative_residual": relative,
            "accepted_power_W": np.real(np.sum(v * i.conj(), axis=0)),
            "power_identity_absolute_error_W": network["power_identity_absolute_error_W"],
            "physical_port_qualification": False}


def coherent_observations(response, incident_basis, desired_incident):
    """Recover fields using solved source coefficients, never terminal voltages.

    ``response`` includes total background plus candidate-specific response for
    the exact source columns of ``incident_basis``. The caller supplies canonical
    field locations/units and candidate binding; this routine does not invent or
    interpolate fields in compact-device interiors.
    """
    response = _finite(response)
    incident = _finite(incident_basis)
    wanted = _finite(desired_incident)
    if (incident.ndim != 2 or not incident.shape[0] or incident.shape[0] != incident.shape[1]
            or response.ndim != 2 or response.shape[1] != incident.shape[1]
            or wanted.shape != (incident.shape[0],)):
        raise ValueError("Complete independent field/source excitation basis required")
    condition = float(np.linalg.cond(incident))
    if not np.isfinite(condition) or condition > 1e12:
        raise ValueError("Ill-conditioned incident-wave source basis")
    coefficients, scaled_condition, residual = checked_solve(incident, wanted[:, None])
    coefficients = coefficients[:, 0]
    result = response @ coefficients
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite coherent field reconstruction")
    return {"observations": result, "source_coefficients": coefficients,
            "excitation_solve": {"condition": condition, "equilibrated_condition": scaled_condition,
                                 "normalized_residual": residual},
            "physical_field_qualification": False}


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--contained-run":
        raise SystemExit("Internal contained-worker invocation required")
    raise SystemExit(_contained_worker(sys.argv[2]))
