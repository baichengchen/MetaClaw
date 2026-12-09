"""End-to-end study for operator-derived scientific translation validation.

The benchmark in this module is deliberately a *mechanism* experiment.  It
uses a sparse, lossy two-dimensional TE curl--curl discretization so that the
nominal model has the same algebraic form as a frequency-domain Maxwell
solve::

    A(omega) u = b,               y = C u
    A = K - omega**2 M_epsilon + 1j * omega M_sigma.

Typed lowering defects perturb the operator, source, or observation map.  The
study asks whether those perturbations can be translated automatically into
physical response signatures, whether the requested statistical risk is
actually supported, and which declared out-of-library directions remain
unobservable.  It is not a full-vector production Maxwell benchmark and it
does not make a solver-speed claim.

The implementation is split from the three reusable kernels so that the
benchmark cannot silently redefine their guarantees.  The public entry point
is :func:`run_operator_observability_benchmark`; semantic replay is provided by
:func:`replay_operator_observability_benchmark`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from concurrent.futures import ProcessPoolExecutor
import hashlib
import hmac
import inspect
import itertools
import math
import platform
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import scipy
from scipy import sparse
from scipy.linalg import block_diag
from scipy.sparse.linalg import splu, spsolve
from scipy.stats import gamma as gamma_distribution, norm as normal_distribution

from metaclaw_core import canonical_yaml as yaml_protocol
from metaclaw_core import yaml_io
from metaclaw_core.canonical_yaml import normalized_yaml_text as canonical_yaml, normalized_yaml_identity as yaml_identity

from .risk_calibrated_observability import (
    compile_risk_calibrated_observability,
    required_mahalanobis_separation,
)
from .operator_signature_compiler import (
    MaxwellOperatorSystem,
    OperatorPerturbation,
    ReassembledOperatorSample,
    compile_operator_signature_certificate,
    replay_operator_signature_report,
)


BENCHMARK_SCHEMA = "metaclaw.operator-observability-benchmark/2.0"
REPORT_SCHEMA = "metaclaw.operator-observability-study-report/2.1"
ATTESTATION_SCHEMA = "metaclaw.operator-observability-study-attestation/2.0"
PUBLIC_DEFAULT_REPRODUCIBILITY_KEY = b"metaclaw-operator-observability-key-2026"


def _hmac_key_scope(key: bytes) -> str:
    return (
        "public_default_reproducibility_key"
        if hmac.compare_digest(key, PUBLIC_DEFAULT_REPRODUCIBILITY_KEY)
        else "externally_supplied_shared_key"
    )


class OperatorObservabilityBenchmarkError(ValueError):
    """Raised when the benchmark definition or a replay artifact is invalid."""


@dataclass(frozen=True)
class OperatorBenchmarkConfig:
    """Frozen evaluator configuration for the sparse mechanism study."""

    development_seeds: tuple[int, ...] = (17, 29, 43, 61)
    evaluation_seeds: tuple[int, ...] = (73, 89, 101, 127, 149, 173)
    grid_sizes: tuple[int, ...] = (9, 13, 17)
    angular_frequencies: tuple[float, ...] = (0.42, 0.58, 0.74)
    perturbation_scales: tuple[float, ...] = (0.01, 0.03, 0.08, 0.16)
    noise_std_scales: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
    target_pairwise_error: float = 0.01
    target_familywise_error: float = 0.05
    confidence_level: float = 0.95
    monte_carlo_repetitions: int = 64
    maximum_parallel_workers: int = 6
    evaluator_seed: int = 20260814
    evaluator_key_id: str = "metaclaw-operator-observability-evaluator-v1"
    evaluator_signing_key: bytes = PUBLIC_DEFAULT_REPRODUCIBILITY_KEY

    def __post_init__(self) -> None:
        if not self.development_seeds or not self.evaluation_seeds:
            raise OperatorObservabilityBenchmarkError(
                "development and evaluation seeds must be non-empty"
            )
        if set(self.development_seeds) & set(self.evaluation_seeds):
            raise OperatorObservabilityBenchmarkError(
                "development and evaluation seeds must be disjoint"
            )
        if not self.grid_sizes or any(value < 5 for value in self.grid_sizes):
            raise OperatorObservabilityBenchmarkError(
                "grid sizes must be at least five"
            )
        if not self.angular_frequencies or any(
            value <= 0 for value in self.angular_frequencies
        ):
            raise OperatorObservabilityBenchmarkError(
                "angular frequencies must be positive"
            )
        if not self.perturbation_scales or any(
            value <= 0 for value in self.perturbation_scales
        ):
            raise OperatorObservabilityBenchmarkError(
                "perturbation scales must be positive"
            )
        if not self.noise_std_scales or any(
            value <= 0 for value in self.noise_std_scales
        ):
            raise OperatorObservabilityBenchmarkError(
                "noise standard-deviation scales must be positive"
            )
        for value, label in (
            (self.target_pairwise_error, "target_pairwise_error"),
            (self.target_familywise_error, "target_familywise_error"),
        ):
            if not 0 < value < 0.5:
                raise OperatorObservabilityBenchmarkError(
                    f"{label} must be in (0, 0.5)"
                )
        if not 0.5 < self.confidence_level < 1:
            raise OperatorObservabilityBenchmarkError(
                "confidence_level must be in (0.5, 1)"
            )
        if self.monte_carlo_repetitions < 16:
            raise OperatorObservabilityBenchmarkError(
                "at least sixteen Monte Carlo repetitions are required"
            )
        if self.maximum_parallel_workers < 1:
            raise OperatorObservabilityBenchmarkError(
                "maximum_parallel_workers must be positive"
            )
        if len(self.evaluator_signing_key) < 32:
            raise OperatorObservabilityBenchmarkError(
                "evaluator signing key must contain at least 32 bytes"
            )

    def public_identity(self) -> dict[str, Any]:
        body = {
            "schema": BENCHMARK_SCHEMA,
            "development_seeds": list(self.development_seeds),
            "evaluation_seeds": list(self.evaluation_seeds),
            "grid_sizes": list(self.grid_sizes),
            "angular_frequencies": list(self.angular_frequencies),
            "perturbation_scales": list(self.perturbation_scales),
            "noise_std_scales": list(self.noise_std_scales),
            "target_pairwise_error": self.target_pairwise_error,
            "target_familywise_error": self.target_familywise_error,
            "confidence_level": self.confidence_level,
            "monte_carlo_repetitions": self.monte_carlo_repetitions,
            "maximum_parallel_workers": self.maximum_parallel_workers,
            "evaluator_seed": self.evaluator_seed,
            "evaluator_key_id": self.evaluator_key_id,
            "hmac_key_scope": _hmac_key_scope(self.evaluator_signing_key),
            "scope": "sparse_lossy_2d_te_curl_curl_mechanism_study",
            "native_solver_evidence": False,
            "performance_claim_authorized": False,
        }
        return {**body, "benchmark_definition_sha256": _sha256_json(body)}


@dataclass(frozen=True)
class SparseMaxwellProblem:
    """One deterministic sparse TE system and its typed perturbation library."""

    problem_id: str
    grid_size: int
    angular_frequency: float
    operator: sparse.csc_matrix
    source: np.ndarray
    observation: sparse.csr_matrix
    diagnostic: sparse.csr_matrix
    operator_faults: Mapping[str, sparse.csc_matrix]
    source_faults: Mapping[str, np.ndarray]
    observation_faults: Mapping[str, sparse.csr_matrix]
    unknown_operator_directions: Mapping[str, sparse.csc_matrix]
    reference_plane_phase_rates: np.ndarray


KNOWN_FAULT_IDS = (
    "absorber_omission",
    "material_scale",
    "reference_plane",
    "source_phase",
    "source_shift",
)
DECLARED_UNKNOWN_IDS = (
    "unseen_lower_inclusion",
    "unseen_upper_inclusion",
)


def build_sparse_te_problem(
    *, seed: int, grid_size: int, angular_frequency: float
) -> SparseMaxwellProblem:
    """Build a deterministic lossy scalar-TE curl--curl problem.

    Boundary nodes are eliminated (Dirichlet electric boundary).  The random
    seed changes smooth material/loss inclusions and probe placement without
    changing the benchmark topology.  Every returned matrix is sparse.
    """

    if grid_size < 5:
        raise OperatorObservabilityBenchmarkError("grid_size must be at least five")
    if not math.isfinite(angular_frequency) or angular_frequency <= 0:
        raise OperatorObservabilityBenchmarkError(
            "angular_frequency must be finite and positive"
        )
    rng = np.random.default_rng(seed)
    n = grid_size
    node_count = n * n

    one = np.ones(n, dtype=float)
    laplace_1d = sparse.diags((-one[:-1], 2.0 * one, -one[:-1]), (-1, 0, 1))
    identity = sparse.eye(n, format="csc")
    curl_curl = sparse.kron(identity, laplace_1d) + sparse.kron(laplace_1d, identity)

    yy, xx = np.mgrid[0:n, 0:n]
    x = (xx + 1.0) / (n + 1.0)
    y = (yy + 1.0) / (n + 1.0)
    cx = 0.42 + 0.08 * rng.uniform(-1.0, 1.0)
    cy = 0.51 + 0.08 * rng.uniform(-1.0, 1.0)
    radius = 0.16 + 0.025 * rng.uniform(-1.0, 1.0)
    inclusion = ((x - cx) ** 2 + (y - cy) ** 2 <= radius**2).astype(float)
    epsilon = 1.0 + (0.55 + 0.08 * rng.uniform(-1.0, 1.0)) * inclusion
    boundary_distance = np.minimum.reduce((x, 1.0 - x, y, 1.0 - y))
    absorber = np.clip((0.18 - boundary_distance) / 0.18, 0.0, 1.0) ** 2
    conductivity = 0.025 + 0.20 * absorber + 0.015 * inclusion

    mass_epsilon = sparse.diags(epsilon.ravel(), format="csc")
    mass_sigma = sparse.diags(conductivity.ravel(), format="csc")
    operator = (
        curl_curl.tocsc()
        - (angular_frequency**2) * mass_epsilon
        + 1j * angular_frequency * mass_sigma
    ).tocsc()

    source = np.zeros(node_count, dtype=np.complex128)
    source_row = int(round((0.28 + 0.10 * rng.random()) * (n - 1)))
    source_col = max(1, int(round(0.18 * (n - 1))))
    source_index = source_row * n + source_col
    source[source_index] = 1.0 + 0.0j

    sensor_coordinates = (
        (int(round(0.28 * (n - 1))), int(round(0.78 * (n - 1)))),
        (int(round(0.50 * (n - 1))), int(round(0.82 * (n - 1)))),
        (int(round(0.72 * (n - 1))), int(round(0.76 * (n - 1)))),
    )
    rows: list[int] = []
    cols: list[int] = []
    data: list[complex] = []
    for row_index, (sensor_row, sensor_col) in enumerate(sensor_coordinates):
        rows.append(row_index)
        cols.append(sensor_row * n + sensor_col)
        data.append(complex(np.exp(1j * 0.11 * row_index)))
    observation = sparse.csr_matrix(
        (np.asarray(data), (np.asarray(rows), np.asarray(cols))),
        shape=(len(sensor_coordinates), node_count),
        dtype=np.complex128,
    )
    diagnostic_indices = np.arange(node_count, dtype=int)
    phase = np.exp(1j * 0.173 * diagnostic_indices) / math.sqrt(node_count)
    spatial = ((x.ravel() - 0.5) + 1j * (y.ravel() - 0.5)) * np.exp(
        -1j * 0.097 * diagnostic_indices
    )
    spatial /= max(float(np.linalg.norm(spatial)), np.finfo(float).tiny)
    diagnostic = sparse.csr_matrix(
        (
            np.concatenate((phase, spatial)),
            (
                np.concatenate(
                    (
                        np.zeros(node_count, dtype=int),
                        np.ones(node_count, dtype=int),
                    )
                ),
                np.concatenate((diagnostic_indices, diagnostic_indices)),
            ),
        ),
        shape=(2, node_count),
        dtype=np.complex128,
    )

    def _disc_mask(center_x: float, center_y: float, disc_radius: float) -> np.ndarray:
        return (((x - center_x) ** 2 + (y - center_y) ** 2) <= disc_radius**2).astype(
            float
        )

    material_mask = _disc_mask(cx, cy, radius)
    boundary_mask = ((x > 0.80) & (np.abs(y - 0.5) < 0.30)).astype(float)
    hidden_a = _disc_mask(0.62, 0.28, 0.10)
    hidden_b = _disc_mask(0.62, 0.72, 0.10)

    operator_faults = {
        "material_scale": sparse.diags(
            (-(angular_frequency**2) * 0.45 * material_mask).ravel(),
            format="csc",
        ),
        "absorber_omission": sparse.diags(
            (-1j * angular_frequency * 0.20 * boundary_mask).ravel(),
            format="csc",
        ),
    }
    source_phase = 1j * source
    shifted_source = np.zeros_like(source)
    shifted_col = min(n - 2, source_col + 1)
    shifted_source[source_row * n + shifted_col] = 1.0
    source_faults = {
        "source_phase": source_phase,
        "source_shift": shifted_source - source,
    }
    phase_ramp = np.asarray([0.20j, 0.34j, 0.48j], dtype=np.complex128)
    observation_faults = {
        "reference_plane": sparse.diags(phase_ramp, format="csr") @ observation,
    }
    unknown_operator_directions = {
        "unseen_upper_inclusion": sparse.diags(
            (-(angular_frequency**2) * 0.40 * hidden_a).ravel(), format="csc"
        ),
        "unseen_lower_inclusion": sparse.diags(
            (-(angular_frequency**2) * 0.80 * hidden_b).ravel(), format="csc"
        ),
    }
    return SparseMaxwellProblem(
        problem_id=f"te-{seed}-{grid_size}-{angular_frequency:.4f}",
        grid_size=grid_size,
        angular_frequency=float(angular_frequency),
        operator=operator,
        source=source,
        observation=observation,
        diagnostic=diagnostic,
        operator_faults=operator_faults,
        source_faults=source_faults,
        observation_faults=observation_faults,
        unknown_operator_directions=unknown_operator_directions,
        reference_plane_phase_rates=np.asarray(phase_ramp.imag, dtype=np.float64),
    )


def reassemble_semantic_fault_system(
    problem: SparseMaxwellProblem,
    fault_id: str,
    perturbation_scale: float,
) -> tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix]:
    """Independently assemble one semantic perturbation of ``A``, ``b``, ``C``.

    This is deliberately separate from the first-order perturbation records
    consumed by the signature compiler.  Material and loss changes alter the
    assembled operator; a source-phase change uses the exact complex
    exponential; a sub-cell source displacement uses a differentiable linear
    shape-function interpolation; and a reference-plane displacement uses an
    exact row-wise phase translation.  The resulting snapshots let an
    evaluator check that a declared derivative is the derivative of the real
    lowering path rather than of a self-referential affine surrogate.
    """

    if not math.isfinite(perturbation_scale):
        raise OperatorObservabilityBenchmarkError("perturbation_scale must be finite")
    operator = problem.operator.copy().tocsc()
    source = problem.source.copy()
    observation = problem.observation.copy().tocsr()
    if fault_id in problem.operator_faults:
        operator = (
            operator + perturbation_scale * problem.operator_faults[fault_id]
        ).tocsc()
    elif fault_id == "source_phase":
        source = np.exp(1j * perturbation_scale) * source
    elif fault_id == "source_shift":
        source = source + perturbation_scale * problem.source_faults[fault_id]
    elif fault_id == "reference_plane":
        row_phase = np.exp(
            1j * perturbation_scale * problem.reference_plane_phase_rates
        )
        observation = (sparse.diags(row_phase, format="csr") @ observation).tocsr()
    elif fault_id in problem.unknown_operator_directions:
        operator = (
            operator
            + perturbation_scale * problem.unknown_operator_directions[fault_id]
        ).tocsc()
    else:
        raise OperatorObservabilityBenchmarkError(f"unknown fault_id: {fault_id}")
    if (
        not np.all(np.isfinite(operator.data))
        or not np.all(np.isfinite(source))
        or not np.all(np.isfinite(observation.data))
    ):
        raise OperatorObservabilityBenchmarkError(
            f"semantic reassembly produced non-finite values: {fault_id}"
        )
    return operator, source, observation


def solve_nominal_response(problem: SparseMaxwellProblem) -> np.ndarray:
    """Return the finite complex observation of the nominal sparse system."""

    field = np.asarray(spsolve(problem.operator, problem.source)).reshape(-1)
    response = np.asarray(problem.observation @ field).reshape(-1)
    if field.shape != problem.source.shape or not np.all(np.isfinite(field)):
        raise OperatorObservabilityBenchmarkError("nominal sparse solve failed")
    if response.shape != (problem.observation.shape[0],) or not np.all(
        np.isfinite(response)
    ):
        raise OperatorObservabilityBenchmarkError(
            "nominal observation contains invalid values"
        )
    return response.astype(np.complex128, copy=False)


def solve_exact_fault_residual(
    problem: SparseMaxwellProblem, fault_id: str, perturbation_scale: float
) -> np.ndarray:
    """Evaluate one typed fault with a fresh perturbed sparse solve.

    This function is the evaluator oracle used to measure the tangent
    compiler.  It intentionally does not call the signature compiler.
    """

    if not math.isfinite(perturbation_scale) or perturbation_scale <= 0:
        raise OperatorObservabilityBenchmarkError(
            "perturbation_scale must be finite and positive"
        )
    nominal_field = np.asarray(spsolve(problem.operator, problem.source)).reshape(-1)
    nominal = np.asarray(problem.observation @ nominal_field).reshape(-1)
    operator, source, observation = reassemble_semantic_fault_system(
        problem, fault_id, perturbation_scale
    )
    perturbed_field = np.asarray(spsolve(operator, source)).reshape(-1)
    perturbed = np.asarray(observation @ perturbed_field).reshape(-1)
    residual = perturbed - nominal
    if residual.shape != nominal.shape or not np.all(np.isfinite(residual)):
        raise OperatorObservabilityBenchmarkError(
            f"fault solve produced invalid response: {fault_id}"
        )
    return residual.astype(np.complex128, copy=False)


def solve_exact_nominal_equation_diagnostic(
    problem: SparseMaxwellProblem, fault_id: str, perturbation_scale: float
) -> np.ndarray:
    """Return a projected nominal-equation residual for an exact fault solve.

    The physical field is solved under the perturbed model, while the residual
    is evaluated against the nominal ``A u = b`` contract.  This is an
    independent invariant channel: it can expose a lowering defect even when
    its requested output happens to alias a known response.
    """

    if not math.isfinite(perturbation_scale) or perturbation_scale <= 0:
        raise OperatorObservabilityBenchmarkError(
            "perturbation_scale must be finite and positive"
        )
    operator, source, _ = reassemble_semantic_fault_system(
        problem, fault_id, perturbation_scale
    )
    field = np.asarray(spsolve(operator, source)).reshape(-1)
    nominal_equation_residual = problem.operator @ field - problem.source
    value = np.asarray(problem.diagnostic @ nominal_equation_residual).reshape(-1)
    if value.shape != (problem.diagnostic.shape[0],) or not np.all(np.isfinite(value)):
        raise OperatorObservabilityBenchmarkError(
            f"fault diagnostic produced invalid response: {fault_id}"
        )
    return value.astype(np.complex128, copy=False)


def measurement_covariance(
    problem: SparseMaxwellProblem, *, noise_std_scale: float
) -> np.ndarray:
    """Return the evaluator-known proper-complex noise covariance.

    The base standard deviation is one percent of the nominal RMS response,
    with a small absolute floor.  ``noise_std_scale`` multiplies standard
    deviation, so the covariance contribution scales quadratically.
    """

    if not math.isfinite(noise_std_scale) or noise_std_scale <= 0:
        raise OperatorObservabilityBenchmarkError(
            "noise_std_scale must be finite and positive"
        )
    nominal = solve_nominal_response(problem)
    base_standard_deviation = max(
        float(np.linalg.norm(nominal) / math.sqrt(nominal.size)) * 0.01,
        1e-7,
    )
    variance = (base_standard_deviation * noise_std_scale) ** 2
    return np.eye(nominal.size, dtype=np.complex128) * variance


def diagnostic_covariance(
    problem: SparseMaxwellProblem, *, noise_std_scale: float
) -> np.ndarray:
    """Return uncertainty for the independent nominal-equation residual sketch."""

    if not math.isfinite(noise_std_scale) or noise_std_scale <= 0:
        raise OperatorObservabilityBenchmarkError(
            "noise_std_scale must be finite and positive"
        )
    standard_deviation = 2e-4 * noise_std_scale
    return np.eye(problem.diagnostic.shape[0], dtype=np.complex128) * (
        standard_deviation**2
    )


def _dense_complex_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value, dtype="<c16"))
    digest = hashlib.sha256()
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _sparse_complex_sha256(value: sparse.spmatrix) -> str:
    matrix = value.tocsr(copy=True)
    matrix.sum_duplicates()
    matrix.sort_indices()
    digest = hashlib.sha256()
    digest.update(np.asarray(matrix.shape, dtype="<i8").tobytes())
    digest.update(np.asarray(matrix.indptr, dtype="<i8").tobytes())
    digest.update(np.asarray(matrix.indices, dtype="<i8").tobytes())
    digest.update(np.asarray(matrix.data, dtype="<c16").tobytes())
    return digest.hexdigest()


def _problem_artifact_sha256(problem: SparseMaxwellProblem) -> str:
    return _sha256_json(
        {
            "problem_id": problem.problem_id,
            "operator_sha256": _sparse_complex_sha256(problem.operator),
            "source_sha256": _dense_complex_sha256(problem.source),
            "observation_sha256": _sparse_complex_sha256(problem.observation),
            "diagnostic_sha256": _sparse_complex_sha256(problem.diagnostic),
        }
    )


def _assembled_bundle_sha256(
    operator: sparse.spmatrix,
    source: np.ndarray,
    observation: sparse.spmatrix,
) -> str:
    return _sha256_json(
        {
            "operator_a_sha256": _sparse_complex_sha256(operator),
            "source_b_sha256": _dense_complex_sha256(source),
            "observation_c_sha256": _sparse_complex_sha256(observation),
        }
    )


def _assembler_authority_sha256() -> str:
    return hashlib.sha256(
        (
            inspect.getsource(build_sparse_te_problem)
            + "\n"
            + inspect.getsource(reassemble_semantic_fault_system)
        ).encode("utf-8")
    ).hexdigest()


def _basis_identity_sha256(problem: SparseMaxwellProblem) -> str:
    return _sha256_json(
        {
            "basis": "row-major-scalar-te-nodal-grid/1.0",
            "grid_size": problem.grid_size,
            "state_dimension": int(problem.operator.shape[0]),
            "boundary_model": "eliminated-dirichlet-electric-boundary",
        }
    )


def _physics_contract_sha256(problem: SparseMaxwellProblem) -> str:
    return _sha256_json(
        {
            "model": "lossy-scalar-te-curl-curl-surrogate/1.0",
            "angular_frequency": problem.angular_frequency,
            "complex_time_convention": "exp(+j*omega*t)",
            "boundary_model": "dirichlet-electric",
            "claim_scope": "assembled-linear-operator-not-full-vector-maxwell",
        }
    )


def _physics_invariant_report_sha256(problem: SparseMaxwellProblem) -> str:
    diagonal_imaginary = np.imag(problem.operator.diagonal())
    return _sha256_json(
        {
            "all_operator_entries_finite": bool(
                np.all(np.isfinite(problem.operator.data))
            ),
            "all_source_entries_finite": bool(np.all(np.isfinite(problem.source))),
            "all_observation_entries_finite": bool(
                np.all(np.isfinite(problem.observation.data))
            ),
            "nonnegative_loss_diagonal": bool(
                np.all(diagonal_imaginary >= -64.0 * np.finfo(float).eps)
            ),
            "screen_scope": (
                "finite assembled scalar-TE arrays and nonnegative diagonal loss; "
                "no de-Rham, gauge, passivity, or reciprocity proof"
            ),
        }
    )


def _reassembly_samples(
    problem: SparseMaxwellProblem,
    fault_id: str,
    *,
    positive_epsilons: Sequence[float],
    include_diagnostic: bool = False,
) -> tuple[ReassembledOperatorSample, ...]:
    positive = sorted({float(value) for value in positive_epsilons})
    if len(positive) < 2 or any(
        not math.isfinite(value) or value <= 0 for value in positive
    ):
        raise OperatorObservabilityBenchmarkError(
            "positive reassembly epsilons must contain two finite values"
        )
    # Both signs at two central resolutions plus every positive sweep point.
    signed = sorted({*positive, -positive[0], -positive[1]})
    basis_identity = _basis_identity_sha256(problem)
    authority = _assembler_authority_sha256()
    if include_diagnostic:
        pristine_observation = sparse.vstack(
            (problem.observation, problem.diagnostic @ problem.operator),
            format="csr",
        )
        output_contract_id = (
            "three-electric-samples-plus-two-nominal-equation-residuals/1.0"
        )
    else:
        pristine_observation = problem.observation
        output_contract_id = "three-oriented-complex-electric-point-samples/1.0"
    pristine_artifact = _assembled_bundle_sha256(
        problem.operator, problem.source, pristine_observation
    )
    samples: list[ReassembledOperatorSample] = []
    for epsilon in signed:
        operator, source, observation = reassemble_semantic_fault_system(
            problem, fault_id, epsilon
        )
        if include_diagnostic:
            # The diagnostic is the perturbed field evaluated in the nominal
            # equation A0 u = b0.  Its response difference is therefore
            # D A0 (u_epsilon-u0), exactly matching
            # solve_exact_nominal_equation_diagnostic.
            observation = sparse.vstack(
                (observation, problem.diagnostic @ problem.operator),
                format="csr",
            )
        samples.append(
            ReassembledOperatorSample(
                epsilon=epsilon,
                operator_a=operator,
                source_b=source,
                observation_c=observation,
                assembler="metaclaw-synthetic-lossy-te-curl-curl",
                assembler_version="2.0",
                artifact_sha256=_assembled_bundle_sha256(operator, source, observation),
                pristine_operator_a=problem.operator,
                pristine_source_b=problem.source,
                pristine_observation_c=pristine_observation,
                pristine_artifact_sha256=pristine_artifact,
                basis_identity_sha256=basis_identity,
                output_contract_id=output_contract_id,
                assembler_authority_sha256=authority,
            )
        )
    return tuple(samples)


def _fault_artifact_sha256(
    problem: SparseMaxwellProblem,
    fault_id: str,
    *,
    include_diagnostic: bool = False,
) -> str:
    zero_operator = sparse.csc_matrix(problem.operator.shape, dtype=np.complex128)
    zero_source = np.zeros_like(problem.source)
    zero_observation = sparse.csr_matrix(problem.observation.shape, dtype=np.complex128)
    if fault_id in problem.operator_faults:
        delta_a = problem.operator_faults[fault_id]
        delta_b = zero_source
        delta_c = zero_observation
    elif fault_id in problem.source_faults:
        delta_a = zero_operator
        delta_b = problem.source_faults[fault_id]
        delta_c = zero_observation
    elif fault_id in problem.observation_faults:
        delta_a = zero_operator
        delta_b = zero_source
        delta_c = problem.observation_faults[fault_id]
    elif fault_id in problem.unknown_operator_directions:
        delta_a = problem.unknown_operator_directions[fault_id]
        delta_b = zero_source
        delta_c = zero_observation
    else:
        raise OperatorObservabilityBenchmarkError(f"unknown fault_id: {fault_id}")
    if include_diagnostic:
        delta_c = sparse.vstack(
            (
                delta_c,
                sparse.csr_matrix(
                    (problem.diagnostic.shape[0], problem.operator.shape[1]),
                    dtype=np.complex128,
                ),
            ),
            format="csr",
        )
    return _sha256_json(
        {
            "problem_artifact_sha256": _problem_artifact_sha256(problem),
            "fault_id": fault_id,
            "delta_a_sha256": _sparse_complex_sha256(delta_a),
            "delta_b_sha256": _dense_complex_sha256(delta_b),
            "delta_c_sha256": _sparse_complex_sha256(delta_c),
        }
    )


def _operator_compiler_inputs(
    problem: SparseMaxwellProblem,
    *,
    fault_ids: Sequence[str] = (*KNOWN_FAULT_IDS, *DECLARED_UNKNOWN_IDS),
    reassembly_epsilons: Sequence[float] | None = None,
    include_diagnostic: bool = False,
) -> tuple[MaxwellOperatorSystem, tuple[OperatorPerturbation, ...]]:
    nominal_response = solve_nominal_response(problem)
    observation = problem.observation
    output_scales = np.maximum(np.abs(nominal_response), 1e-8)
    output_units: tuple[str, ...] = (
        "normalized_electric_field",
    ) * problem.observation.shape[0]
    output_contract_id = "three-oriented-complex-electric-point-samples/1.0"
    if include_diagnostic:
        observation = sparse.vstack(
            (problem.observation, problem.diagnostic @ problem.operator),
            format="csr",
        )
        diagnostic_reference = np.asarray(
            problem.diagnostic @ problem.source, dtype=np.complex128
        ).reshape(-1)
        output_scales = np.concatenate(
            (
                output_scales,
                np.maximum(np.abs(diagnostic_reference), 2e-4),
            )
        )
        output_units = ("normalized_electric_field",) * problem.observation.shape[0] + (
            "normalized_nominal_equation_residual",
        ) * problem.diagnostic.shape[0]
        output_contract_id = (
            "three-electric-samples-plus-two-nominal-equation-residuals/1.0"
        )
    basis_identity = _basis_identity_sha256(problem)
    authority = _assembler_authority_sha256()
    system = MaxwellOperatorSystem(
        system_id=problem.problem_id,
        operator_a=problem.operator,
        source_b=problem.source,
        observation_c=observation,
        assembler="metaclaw-synthetic-lossy-te-curl-curl",
        assembler_version="2.0",
        artifact_sha256=_problem_artifact_sha256(problem),
        output_reference_scales=output_scales,
        output_units=output_units,
        basis_identity_sha256=basis_identity,
        output_contract_id=output_contract_id,
        assembler_authority_sha256=authority,
        physics_contract_sha256=_physics_contract_sha256(problem),
        physics_invariant_report_sha256=(_physics_invariant_report_sha256(problem)),
    )
    zero_operator = sparse.csc_matrix(problem.operator.shape, dtype=np.complex128)
    zero_source = np.zeros_like(problem.source)
    zero_observation = sparse.csr_matrix(observation.shape, dtype=np.complex128)
    perturbations: list[OperatorPerturbation] = []
    for fault_id in fault_ids:
        if fault_id in problem.operator_faults:
            delta_a = problem.operator_faults[fault_id]
            delta_b = zero_source
            delta_c = zero_observation
            generator = "typed-operator-material-or-loss-delta"
        elif fault_id in problem.source_faults:
            delta_a = zero_operator
            delta_b = problem.source_faults[fault_id]
            delta_c = zero_observation
            generator = "typed-source-delta"
        elif fault_id in problem.observation_faults:
            delta_a = zero_operator
            delta_b = zero_source
            delta_c = problem.observation_faults[fault_id]
            if include_diagnostic:
                delta_c = sparse.vstack(
                    (
                        delta_c,
                        sparse.csr_matrix(
                            (
                                problem.diagnostic.shape[0],
                                problem.operator.shape[1],
                            ),
                            dtype=np.complex128,
                        ),
                    ),
                    format="csr",
                )
            generator = "typed-observation-map-delta"
        elif fault_id in problem.unknown_operator_directions:
            delta_a = problem.unknown_operator_directions[fault_id]
            delta_b = zero_source
            delta_c = zero_observation
            generator = "evaluator-declared-unknown-operator-direction"
        else:
            raise OperatorObservabilityBenchmarkError(f"unknown fault_id: {fault_id}")
        perturbations.append(
            OperatorPerturbation(
                fault_id=fault_id,
                delta_a=delta_a,
                delta_b=delta_b,
                delta_c=delta_c,
                generator=generator,
                generator_version="1.0",
                artifact_sha256=_fault_artifact_sha256(
                    problem,
                    fault_id,
                    include_diagnostic=include_diagnostic,
                ),
                reassembly_samples=(
                    None
                    if reassembly_epsilons is None
                    else _reassembly_samples(
                        problem,
                        fault_id,
                        positive_epsilons=reassembly_epsilons,
                        include_diagnostic=include_diagnostic,
                    )
                ),
            )
        )
    return system, tuple(perturbations)


def _decode_complex_pairs(value: Any) -> np.ndarray:
    try:
        result = np.asarray(
            [complex(float(item[0]), float(item[1])) for item in value],
            dtype=np.complex128,
        )
    except (TypeError, ValueError, IndexError) as exc:
        raise OperatorObservabilityBenchmarkError(
            "operator signature contains invalid complex pairs"
        ) from exc
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise OperatorObservabilityBenchmarkError(
            "operator signature contains non-finite values"
        )
    return result


def _signature_map(report: Mapping[str, Any]) -> dict[str, np.ndarray]:
    if report.get("terminal") != "certified":
        raise OperatorObservabilityBenchmarkError(
            "operator signature report is not certified"
        )
    result = {
        str(item["fault_id"]): _decode_complex_pairs(item["output_signature_dy"])
        for item in report.get("signatures", [])
    }
    if not result:
        raise OperatorObservabilityBenchmarkError(
            "certified report contains no signatures"
        )
    return result


def _proper_complex_noise(
    rng: np.random.Generator, covariance: np.ndarray
) -> np.ndarray:
    covariance_array = np.asarray(covariance, dtype=np.complex128)
    if (
        covariance_array.ndim != 2
        or covariance_array.shape[0] != covariance_array.shape[1]
        or not np.allclose(
            covariance_array, covariance_array.conj().T, rtol=1e-10, atol=1e-12
        )
    ):
        raise OperatorObservabilityBenchmarkError(
            "proper-complex covariance must be square and Hermitian"
        )
    try:
        factor = np.linalg.cholesky(covariance_array)
    except np.linalg.LinAlgError as exc:
        raise OperatorObservabilityBenchmarkError(
            "proper-complex covariance must be positive definite"
        ) from exc
    standard = (
        rng.standard_normal(covariance_array.shape[0])
        + 1j * rng.standard_normal(covariance_array.shape[0])
    ) / math.sqrt(2.0)
    return factor @ standard


def _inverse_sqrt_covariance(covariance: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(np.asarray(covariance, dtype=np.complex128))
    if values.size == 0 or float(np.min(values)) <= 0:
        raise OperatorObservabilityBenchmarkError(
            "covariance must be positive definite"
        )
    return (vectors * (1.0 / np.sqrt(values))) @ vectors.conj().T


def _nearest_hypothesis(
    observation: np.ndarray,
    hypothesis_means: Mapping[str, np.ndarray],
    covariance: np.ndarray,
) -> tuple[str, float, float]:
    whitener = _inverse_sqrt_covariance(covariance)
    distances = sorted(
        (
            float(
                np.linalg.norm(
                    whitener
                    @ (
                        np.asarray(observation, dtype=np.complex128)
                        - np.asarray(mean, dtype=np.complex128)
                    )
                )
            ),
            hypothesis_id,
        )
        for hypothesis_id, mean in hypothesis_means.items()
    )
    if len(distances) < 2:
        raise OperatorObservabilityBenchmarkError(
            "at least two hypotheses are required for classification"
        )
    return distances[0][1], distances[0][0], distances[1][0] - distances[0][0]


def _nearest_hypothesis_magnitude_only(
    observation: np.ndarray,
    hypothesis_means: Mapping[str, np.ndarray],
    covariance: np.ndarray,
) -> tuple[str, float, float]:
    """Baseline that discards complex phase before nearest-template matching."""

    diagonal_variance = np.real(np.diag(np.asarray(covariance, dtype=np.complex128)))
    if diagonal_variance.size != np.asarray(observation).size or np.any(
        diagonal_variance <= 0
    ):
        raise OperatorObservabilityBenchmarkError(
            "magnitude baseline requires positive per-channel variances"
        )
    scale = np.sqrt(diagonal_variance)
    observed_magnitude = np.abs(np.asarray(observation, dtype=np.complex128))
    distances = sorted(
        (
            float(
                np.linalg.norm((observed_magnitude - np.abs(np.asarray(mean))) / scale)
            ),
            hypothesis_id,
        )
        for hypothesis_id, mean in hypothesis_means.items()
    )
    if len(distances) < 2:
        raise OperatorObservabilityBenchmarkError(
            "at least two hypotheses are required for classification"
        )
    return distances[0][1], distances[0][0], distances[1][0] - distances[0][0]


def _run_phase_information_ablation(
    config: OperatorBenchmarkConfig,
) -> dict[str, Any]:
    """Compare full complex evidence with a magnitude-only QoI baseline."""

    rows: list[dict[str, Any]] = []
    for perturbation_scale in config.perturbation_scales:
        complex_correct = 0
        magnitude_correct = 0
        total = 0
        family_rows: list[dict[str, Any]] = []
        for seed in config.evaluation_seeds:
            means, covariance, _ = _exact_family_library(
                seed=seed,
                grid_size=13,
                angular_frequencies=config.angular_frequencies,
                perturbation_scale=perturbation_scale,
                noise_std_scale=1.0,
            )
            rng = np.random.default_rng(
                _stable_seed(
                    config.evaluator_seed,
                    seed,
                    perturbation_scale,
                    "phase-information-ablation",
                )
            )
            family_complex = 0
            family_magnitude = 0
            family_total = 0
            for truth_id, mean in sorted(means.items()):
                for _ in range(config.monte_carlo_repetitions):
                    observation = mean + _proper_complex_noise(rng, covariance)
                    complex_prediction, _, _ = _nearest_hypothesis(
                        observation, means, covariance
                    )
                    magnitude_prediction, _, _ = _nearest_hypothesis_magnitude_only(
                        observation, means, covariance
                    )
                    family_complex += int(complex_prediction == truth_id)
                    family_magnitude += int(magnitude_prediction == truth_id)
                    family_total += 1
            complex_correct += family_complex
            magnitude_correct += family_magnitude
            total += family_total
            family_rows.append(
                {
                    "seed": seed,
                    "full_complex_accuracy": family_complex / family_total,
                    "full_complex_false_claim_rate": 1.0
                    - family_complex / family_total,
                    "magnitude_only_accuracy": family_magnitude / family_total,
                    "magnitude_only_false_claim_rate": 1.0
                    - family_magnitude / family_total,
                    "trial_count": family_total,
                }
            )
        rows.append(
            {
                "perturbation_scale": perturbation_scale,
                "full_complex_accuracy": complex_correct / total,
                "full_complex_false_claim_rate": 1.0 - complex_correct / total,
                "magnitude_only_accuracy": magnitude_correct / total,
                "magnitude_only_false_claim_rate": 1.0 - magnitude_correct / total,
                "accuracy_delta": (complex_correct - magnitude_correct) / total,
                "trial_count": total,
                "families": family_rows,
            }
        )
    return {
        "evidence_class": "synthetic_exact_oracle_phase_ablation",
        "rows": rows,
        "baseline": (
            "magnitude-only nearest-template matching with identical channels, "
            "samples, and per-channel variance scales"
        ),
    }


def _run_closed_set_unknown_failure(
    config: OperatorBenchmarkConfig,
) -> dict[str, Any]:
    """Measure how a closed known-fault library mislabels unseen mechanisms."""

    rows: list[dict[str, Any]] = []
    for perturbation_scale in config.perturbation_scales:
        assigned_known_fault = 0
        assigned_clean = 0
        total = 0
        assignments: dict[str, int] = {
            hypothesis_id: 0 for hypothesis_id in ("clean", *KNOWN_FAULT_IDS)
        }
        for seed in config.evaluation_seeds:
            known_means, covariance, problems = _exact_family_library(
                seed=seed,
                grid_size=13,
                angular_frequencies=config.angular_frequencies,
                perturbation_scale=perturbation_scale,
                noise_std_scale=1.0,
            )
            unknown_means = {
                fault_id: np.concatenate(
                    [
                        solve_exact_fault_residual(
                            problem, fault_id, perturbation_scale
                        )
                        for problem in problems
                    ]
                )
                for fault_id in DECLARED_UNKNOWN_IDS
            }
            rng = np.random.default_rng(
                _stable_seed(
                    config.evaluator_seed,
                    seed,
                    perturbation_scale,
                    "closed-set-unknown-failure",
                )
            )
            for unknown_mean in unknown_means.values():
                for _ in range(config.monte_carlo_repetitions):
                    observation = unknown_mean + _proper_complex_noise(rng, covariance)
                    predicted, _, _ = _nearest_hypothesis(
                        observation, known_means, covariance
                    )
                    assignments[predicted] += 1
                    assigned_clean += int(predicted == "clean")
                    assigned_known_fault += int(predicted != "clean")
                    total += 1
        rows.append(
            {
                "perturbation_scale": perturbation_scale,
                "unknown_trial_count": total,
                "unknown_rejection_count": 0,
                "unknown_rejection_rate": 0.0,
                "false_known_fault_attribution_rate": assigned_known_fault / total,
                "false_clear_rate": assigned_clean / total,
                "definitive_coverage": 1.0,
                "false_claims_per_unknown_trial": 1.0,
                "assignment_counts": assignments,
            }
        )
    return {
        "evidence_class": "synthetic_exact_unknown_closed_set_negative_control",
        "rows": rows,
        "baseline": "closed-set nearest known-fault template without abstention",
        "expected_failure": (
            "every unseen mechanism is necessarily assigned either a known fault "
            "or clean because the decision rule has no outside-scope terminal"
        ),
    }


def _run_exact_noise_robustness(
    config: OperatorBenchmarkConfig,
    *,
    perturbation_scale: float = 0.08,
) -> dict[str, Any]:
    """Freeze the fault amplitude and stress the declared noise covariance."""

    rows: list[dict[str, Any]] = []
    for noise_std_scale in config.noise_std_scales:
        correct = 0
        total = 0
        calibrated_families = 0
        risk_gated_decision_trials = 0
        risk_gated_false_claims = 0
        family_rows: list[dict[str, Any]] = []
        for seed in config.evaluation_seeds:
            means, covariance, _ = _exact_family_library(
                seed=seed,
                grid_size=13,
                angular_frequencies=config.angular_frequencies,
                perturbation_scale=perturbation_scale,
                noise_std_scale=noise_std_scale,
            )
            risk_report = _compile_bound_risk_report(
                config,
                seed=seed,
                grid_size=13,
                perturbation_scale=perturbation_scale,
                noise_std_scale=noise_std_scale,
                hypothesis_means=means,
                covariance=covariance,
                signature_source="exact-perturbed-solve-private-oracle",
            )
            calibrated = risk_report["terminal"] == "risk_calibrated"
            calibrated_families += int(calibrated)
            rng = np.random.default_rng(
                _stable_seed(
                    config.evaluator_seed,
                    seed,
                    perturbation_scale,
                    noise_std_scale,
                    "exact-noise-robustness",
                )
            )
            family_correct = 0
            family_total = 0
            for truth_id, mean in sorted(means.items()):
                for _ in range(config.monte_carlo_repetitions):
                    observation = mean + _proper_complex_noise(rng, covariance)
                    predicted, _, _ = _nearest_hypothesis(
                        observation, means, covariance
                    )
                    family_correct += int(predicted == truth_id)
                    family_total += 1
            correct += family_correct
            total += family_total
            family_errors = family_total - family_correct
            if calibrated:
                risk_gated_decision_trials += family_total
                risk_gated_false_claims += family_errors
            family_rows.append(
                {
                    "seed": seed,
                    "risk_terminal": risk_report["terminal"],
                    "minimum_mahalanobis_separation": risk_report["metrics"][
                        "minimum_mahalanobis_separation"
                    ],
                    **_diagnostic_classification_metrics(
                        correct_count=family_correct,
                        trial_count=family_total,
                        confidence_level=config.confidence_level,
                    ),
                    **_decision_metrics(
                        "risk_gated",
                        decision_trial_count=(family_total if calibrated else 0),
                        false_claim_count=(family_errors if calibrated else 0),
                        potential_trial_count=family_total,
                        confidence_level=config.confidence_level,
                    ),
                }
            )
        aggregate_diagnostic = _diagnostic_classification_metrics(
            correct_count=correct,
            trial_count=total,
            confidence_level=config.confidence_level,
        )
        rows.append(
            {
                "noise_standard_deviation_scale": noise_std_scale,
                "noise_covariance_scale": noise_std_scale**2,
                "risk_calibrated_family_count": calibrated_families,
                "family_count": len(config.evaluation_seeds),
                "risk_calibrated_family_solve_rate": calibrated_families
                / len(config.evaluation_seeds),
                **aggregate_diagnostic,
                **_decision_metrics(
                    "risk_gated",
                    decision_trial_count=risk_gated_decision_trials,
                    false_claim_count=risk_gated_false_claims,
                    potential_trial_count=total,
                    confidence_level=config.confidence_level,
                ),
                "families": family_rows,
            }
        )
    return {
        "evidence_class": "synthetic_exact_oracle_frozen_amplitude_noise_stress",
        "perturbation_scale": perturbation_scale,
        "rows": rows,
    }


def _exact_family_library(
    *,
    seed: int,
    grid_size: int,
    angular_frequencies: Sequence[float],
    perturbation_scale: float,
    noise_std_scale: float,
) -> tuple[dict[str, np.ndarray], np.ndarray, tuple[SparseMaxwellProblem, ...]]:
    problems = tuple(
        build_sparse_te_problem(
            seed=seed,
            grid_size=grid_size,
            angular_frequency=float(frequency),
        )
        for frequency in angular_frequencies
    )
    means: dict[str, np.ndarray] = {
        "clean": np.zeros(
            sum(item.observation.shape[0] for item in problems), dtype=complex
        )
    }
    for fault_id in KNOWN_FAULT_IDS:
        means[fault_id] = np.concatenate(
            [
                solve_exact_fault_residual(problem, fault_id, perturbation_scale)
                for problem in problems
            ]
        )
    covariance = block_diag(
        *[
            measurement_covariance(problem, noise_std_scale=noise_std_scale)
            for problem in problems
        ]
    ).astype(np.complex128, copy=False)
    return means, covariance, problems


def _open_world_oracle_inputs(
    *,
    seed: int,
    grid_size: int,
    angular_frequencies: Sequence[float],
    perturbation_scale: float,
    noise_std_scale: float,
) -> tuple[
    tuple[Any, ...],
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, np.ndarray]],
    dict[str, SparseMaxwellProblem],
]:
    # Import lazily because the open-world policy is an independently
    # versioned research kernel.  Exact-oracle and operator-certificate
    # ablations remain executable if that optional stage is unavailable.
    from .open_world_guard import OpenWorldProbe

    problems = {
        f"frequency-{index}": build_sparse_te_problem(
            seed=seed,
            grid_size=grid_size,
            angular_frequency=float(frequency),
        )
        for index, frequency in enumerate(angular_frequencies)
    }
    probes = tuple(
        OpenWorldProbe(
            probe_id,
            1.0,
            problem.observation.shape[0],
            problem.diagnostic.shape[0],
        )
        for probe_id, problem in problems.items()
    )
    known = {
        "clean": {
            probe_id: np.zeros(problem.observation.shape[0], dtype=np.complex128)
            for probe_id, problem in problems.items()
        }
    }
    known_invariants = {
        "clean": {
            probe_id: np.zeros(problem.diagnostic.shape[0], dtype=np.complex128)
            for probe_id, problem in problems.items()
        }
    }
    for fault_id in KNOWN_FAULT_IDS:
        known[fault_id] = {
            probe_id: solve_exact_fault_residual(problem, fault_id, perturbation_scale)
            for probe_id, problem in problems.items()
        }
        known_invariants[fault_id] = {
            probe_id: solve_exact_nominal_equation_diagnostic(
                problem, fault_id, perturbation_scale
            )
            for probe_id, problem in problems.items()
        }
    unknown = {
        fault_id: {
            probe_id: solve_exact_fault_residual(problem, fault_id, perturbation_scale)
            for probe_id, problem in problems.items()
        }
        for fault_id in DECLARED_UNKNOWN_IDS
    }
    unknown_invariants = {
        fault_id: {
            probe_id: solve_exact_nominal_equation_diagnostic(
                problem, fault_id, perturbation_scale
            )
            for probe_id, problem in problems.items()
        }
        for fault_id in DECLARED_UNKNOWN_IDS
    }
    return (
        probes,
        known,
        known_invariants,
        unknown,
        unknown_invariants,
        problems,
    )


def _joint_open_world_covariance(
    problems: Mapping[str, SparseMaxwellProblem], *, noise_std_scale: float
) -> np.ndarray:
    """Return covariance in the guard's committed global channel order.

    The open-world schema orders every measurement channel first and every
    invariant channel second.  Frequencies are separate FDFD solves in this
    mechanism study, so the declared cross-probe blocks are zero rather than
    being silently estimated as independent scalar readouts.
    """

    ordered = [problems[item] for item in sorted(problems)]
    measurement = block_diag(
        *[
            measurement_covariance(problem, noise_std_scale=noise_std_scale)
            for problem in ordered
        ]
    )
    invariant = block_diag(
        *[
            diagnostic_covariance(problem, noise_std_scale=noise_std_scale)
            for problem in ordered
        ]
    )
    return block_diag(measurement, invariant).astype(np.complex128, copy=False)


def _proper_complex_radius(*, dimension: int, tail_probability: float) -> float:
    if dimension < 1:
        raise OperatorObservabilityBenchmarkError(
            "complex residual dimension must be positive"
        )
    if not 0 < tail_probability < 0.5:
        raise OperatorObservabilityBenchmarkError(
            "tail_probability must lie in (0, 0.5)"
        )
    quantile = float(
        gamma_distribution.ppf(1.0 - tail_probability, a=dimension, scale=1.0)
    )
    if not math.isfinite(quantile) or quantile <= 0:
        raise OperatorObservabilityBenchmarkError(
            "proper-complex residual threshold is not finite"
        )
    return math.sqrt(quantile)


def _wilson_score_interval(
    event_count: int, trial_count: int, *, confidence_level: float
) -> dict[str, Any] | None:
    """Return a transparent pooled-binomial interval for an empirical rate.

    The Monte Carlo rows pool balanced seeds and hypotheses.  This interval is
    therefore reported as a pooled-binomial descriptive interval, not as a
    certificate that all strata share one population probability.
    """

    if trial_count == 0:
        return None
    if (
        not isinstance(event_count, int)
        or not isinstance(trial_count, int)
        or event_count < 0
        or trial_count < 1
        or event_count > trial_count
        or not 0.5 < confidence_level < 1.0
    ):
        raise OperatorObservabilityBenchmarkError(
            "invalid empirical-rate confidence-interval input"
        )
    z = float(normal_distribution.ppf(0.5 + 0.5 * confidence_level))
    rate = event_count / trial_count
    denominator = 1.0 + z**2 / trial_count
    center = (rate + z**2 / (2.0 * trial_count)) / denominator
    radius = (
        z
        * math.sqrt(rate * (1.0 - rate) / trial_count + z**2 / (4.0 * trial_count**2))
        / denominator
    )
    lower = 0.0 if event_count == 0 else max(0.0, center - radius)
    upper = 1.0 if event_count == trial_count else min(1.0, center + radius)
    return {
        "method": "wilson_score_pooled_binomial_descriptive",
        "confidence_level": confidence_level,
        "event_count": event_count,
        "trial_count": trial_count,
        "lower": lower,
        "upper": upper,
        "scope": (
            "balanced pooled Monte Carlo trials; not a claim of identical "
            "event probability across seeds or hypotheses"
        ),
    }


def _diagnostic_classification_metrics(
    *, correct_count: int, trial_count: int, confidence_level: float
) -> dict[str, Any]:
    if correct_count < 0 or trial_count < 0 or correct_count > trial_count:
        raise OperatorObservabilityBenchmarkError(
            "invalid diagnostic classification counts"
        )
    error_count = trial_count - correct_count
    return {
        "diagnostic_classification_correct_count": correct_count,
        "diagnostic_classification_error_count": error_count,
        "diagnostic_classification_trial_count": trial_count,
        "diagnostic_classification_accuracy": (
            None if trial_count == 0 else correct_count / trial_count
        ),
        "diagnostic_classification_error_rate": (
            None if trial_count == 0 else error_count / trial_count
        ),
        "diagnostic_classification_error_rate_confidence_interval": (
            _wilson_score_interval(
                error_count,
                trial_count,
                confidence_level=confidence_level,
            )
        ),
    }


def _decision_metrics(
    prefix: str,
    *,
    decision_trial_count: int,
    false_claim_count: int,
    potential_trial_count: int,
    confidence_level: float,
) -> dict[str, Any]:
    if (
        not prefix
        or decision_trial_count < 0
        or false_claim_count < 0
        or potential_trial_count < 1
        or decision_trial_count > potential_trial_count
        or false_claim_count > decision_trial_count
    ):
        raise OperatorObservabilityBenchmarkError("invalid certified-decision counts")
    return {
        f"{prefix}_decision_trial_count": decision_trial_count,
        "potential_evaluation_trial_count": potential_trial_count,
        f"{prefix}_decision_coverage": decision_trial_count / potential_trial_count,
        f"{prefix}_false_claim_count": false_claim_count,
        f"{prefix}_false_claims_per_evaluation_trial": false_claim_count
        / potential_trial_count,
        f"{prefix}_false_claims_per_evaluation_trial_confidence_interval": (
            None
            if decision_trial_count == 0
            else _wilson_score_interval(
                false_claim_count,
                potential_trial_count,
                confidence_level=confidence_level,
            )
        ),
        f"{prefix}_false_claim_rate_per_definitive_claim": (
            None
            if decision_trial_count == 0
            else false_claim_count / decision_trial_count
        ),
        f"{prefix}_false_claim_rate_per_definitive_claim_confidence_interval": (
            _wilson_score_interval(
                false_claim_count,
                decision_trial_count,
                confidence_level=confidence_level,
            )
        ),
    }


def _compile_bound_risk_report(
    config: OperatorBenchmarkConfig,
    *,
    seed: int,
    grid_size: int,
    perturbation_scale: float,
    noise_std_scale: float,
    hypothesis_means: Mapping[str, np.ndarray],
    covariance: np.ndarray,
    signature_source: str,
) -> dict[str, Any]:
    runtime_provenance = {
        "runtime_id": "numpy-scipy-synthetic-evaluator",
        "runtime_version": f"numpy-{np.__version__}",
        "implementation_sha256": _sha256_json(
            {
                "builder": "lossy-2d-te-curl-curl/1.0",
                "risk_module": "proper-complex-gaussian-risk/2.0",
            }
        ),
    }
    assumptions = {
        "proper_complex_gaussian": True,
        "shared_known_covariance": True,
        "equal_priors": True,
        "frozen_before_evaluation": True,
        "calibration_iid": True,
        "calibration_independent_of_tuning": True,
        "labels_truth_oracle_attested": True,
        "sampling_frame_frozen": True,
        "no_sample_exclusion": True,
    }
    comparison_count = len(hypothesis_means) - 1
    return compile_risk_calibrated_observability(
        hypothesis_means,
        covariance,
        target_pairwise_error=config.target_pairwise_error,
        target_familywise_error=config.target_familywise_error,
        familywise_comparison_count=comparison_count,
        assumptions=assumptions,
        deployment_distribution_id=(
            f"synthetic-te-seed-{seed}-noise-{noise_std_scale}"
        ),
        distribution_manifest_sha256=_sha256_json(
            {
                "generator": "lossy-2d-te-curl-curl/1.0",
                "seed": seed,
                "grid_size": grid_size,
                "angular_frequencies": list(config.angular_frequencies),
                "perturbation_scale": perturbation_scale,
                "noise_std_scale": noise_std_scale,
                "noise_covariance_sha256": _dense_complex_sha256(covariance),
                "hypothesis_ids": sorted(hypothesis_means),
                "signature_source": signature_source,
            }
        ),
        sampling_protocol_sha256=_sha256_json(
            {
                "sampler": "proper-complex-normal-cholesky/1.0",
                "repetitions_per_hypothesis": config.monte_carlo_repetitions,
                "seed_derivation": "sha256-jcs-first-64-bits/1.0",
            }
        ),
        decision_rule_sha256=_sha256_json(
            {
                "rule": "nearest-shared-covariance-mahalanobis/1.0",
                "tie_break": "lexicographic-hypothesis-id",
            }
        ),
        evaluator_key_id=config.evaluator_key_id,
        evaluator_signing_key=config.evaluator_signing_key,
        runtime_provenance=runtime_provenance,
    )


def _run_exact_oracle_risk_sweep(
    config: OperatorBenchmarkConfig,
) -> dict[str, Any]:
    """Measure the risk gate against exact perturbed-solve templates.

    This is an oracle-controlled ablation: it isolates the value of replacing
    an arbitrary algebraic margin before the tangent compiler is introduced.
    """

    hypothesis_count = 1 + len(KNOWN_FAULT_IDS)
    comparison_count = hypothesis_count - 1
    derived_threshold = required_mahalanobis_separation(
        config.target_pairwise_error,
        target_familywise_error=config.target_familywise_error,
        familywise_comparison_count=comparison_count,
    )
    arbitrary_margin = 0.05
    rows: list[dict[str, Any]] = []
    for perturbation_scale in config.perturbation_scales:
        correct = 0
        trials = 0
        risk_calibrated_families = 0
        arbitrary_margin_families = 0
        risk_gated_decision_trials = 0
        risk_gated_false_claims = 0
        arbitrary_margin_decision_trials = 0
        arbitrary_margin_false_claims = 0
        family_rows: list[dict[str, Any]] = []
        for seed in config.evaluation_seeds:
            means, covariance, _ = _exact_family_library(
                seed=seed,
                grid_size=13,
                angular_frequencies=config.angular_frequencies,
                perturbation_scale=perturbation_scale,
                noise_std_scale=1.0,
            )
            risk_report = _compile_bound_risk_report(
                config,
                seed=seed,
                grid_size=13,
                perturbation_scale=perturbation_scale,
                noise_std_scale=1.0,
                hypothesis_means=means,
                covariance=covariance,
                signature_source="exact-perturbed-solve-private-oracle",
            )
            minimum_distance = float(
                risk_report["metrics"]["minimum_mahalanobis_separation"]
            )
            risk_passed = risk_report["terminal"] == "risk_calibrated"
            arbitrary_passed = minimum_distance >= arbitrary_margin
            risk_calibrated_families += int(risk_passed)
            arbitrary_margin_families += int(arbitrary_passed)
            rng = np.random.default_rng(
                _stable_seed(
                    config.evaluator_seed,
                    seed,
                    perturbation_scale,
                    "exact-risk-sweep",
                )
            )
            family_correct = 0
            family_trials = 0
            for truth_id, mean in sorted(means.items()):
                for _ in range(config.monte_carlo_repetitions):
                    observation = mean + _proper_complex_noise(rng, covariance)
                    predicted, _, _ = _nearest_hypothesis(
                        observation, means, covariance
                    )
                    family_correct += int(predicted == truth_id)
                    family_trials += 1
            correct += family_correct
            trials += family_trials
            family_errors = family_trials - family_correct
            if risk_passed:
                risk_gated_decision_trials += family_trials
                risk_gated_false_claims += family_errors
            if arbitrary_passed:
                arbitrary_margin_decision_trials += family_trials
                arbitrary_margin_false_claims += family_errors
            family_rows.append(
                {
                    "seed": seed,
                    "risk_terminal": risk_report["terminal"],
                    "risk_report_sha256": risk_report["report_sha256"],
                    "minimum_mahalanobis_separation": minimum_distance,
                    "arbitrary_margin_passed": arbitrary_passed,
                    **_diagnostic_classification_metrics(
                        correct_count=family_correct,
                        trial_count=family_trials,
                        confidence_level=config.confidence_level,
                    ),
                    **_decision_metrics(
                        "risk_gated",
                        decision_trial_count=(family_trials if risk_passed else 0),
                        false_claim_count=(family_errors if risk_passed else 0),
                        potential_trial_count=family_trials,
                        confidence_level=config.confidence_level,
                    ),
                    **_decision_metrics(
                        "arbitrary_margin",
                        decision_trial_count=(family_trials if arbitrary_passed else 0),
                        false_claim_count=(family_errors if arbitrary_passed else 0),
                        potential_trial_count=family_trials,
                        confidence_level=config.confidence_level,
                    ),
                }
            )
        diagnostic = _diagnostic_classification_metrics(
            correct_count=correct,
            trial_count=trials,
            confidence_level=config.confidence_level,
        )
        arbitrary_decisions = _decision_metrics(
            "arbitrary_margin",
            decision_trial_count=arbitrary_margin_decision_trials,
            false_claim_count=arbitrary_margin_false_claims,
            potential_trial_count=trials,
            confidence_level=config.confidence_level,
        )
        rows.append(
            {
                "perturbation_scale": perturbation_scale,
                "family_count": len(config.evaluation_seeds),
                "risk_calibrated_family_count": risk_calibrated_families,
                "risk_calibrated_family_solve_rate": risk_calibrated_families
                / len(config.evaluation_seeds),
                "arbitrary_margin_certified_family_count": arbitrary_margin_families,
                "arbitrary_margin_certified_family_solve_rate": (
                    arbitrary_margin_families / len(config.evaluation_seeds)
                ),
                **diagnostic,
                **_decision_metrics(
                    "risk_gated",
                    decision_trial_count=risk_gated_decision_trials,
                    false_claim_count=risk_gated_false_claims,
                    potential_trial_count=trials,
                    confidence_level=config.confidence_level,
                ),
                **arbitrary_decisions,
                "arbitrary_margin_empirical_target_violation": (
                    arbitrary_margin_families > 0
                    and arbitrary_decisions[
                        "arbitrary_margin_false_claim_rate_per_definitive_claim"
                    ]
                    > config.target_familywise_error
                ),
                "families": family_rows,
            }
        )
    return {
        "evidence_class": "synthetic_exact_perturbed_solve_oracle_ablation",
        "derived_threshold": derived_threshold,
        "arbitrary_algebraic_margin": arbitrary_margin,
        "rows": rows,
        "claim_scope": (
            "risk-threshold ablation only; exact perturbed signatures are private "
            "oracle values and are not available to the proposed compiler"
        ),
    }


def _compile_operator_family(
    config: OperatorBenchmarkConfig,
    *,
    seed: int,
    grid_size: int,
    perturbation_scale: float,
    noise_std_scale: float,
) -> dict[str, Any]:
    problems = tuple(
        build_sparse_te_problem(
            seed=seed,
            grid_size=grid_size,
            angular_frequency=float(frequency),
        )
        for frequency in config.angular_frequencies
    )
    reports: list[dict[str, Any]] = []
    signature_blocks: dict[str, list[np.ndarray]] = {
        fault_id: [] for fault_id in (*KNOWN_FAULT_IDS, *DECLARED_UNKNOWN_IDS)
    }
    remainder_blocks: dict[str, list[float]] = {
        fault_id: [] for fault_id in KNOWN_FAULT_IDS
    }
    maximum_target_bound = 0.0
    maximum_global_bound = 0.0
    epsilons = tuple(perturbation_scale * factor for factor in (0.25, 0.5, 1.0))
    for problem in problems:
        system, perturbations = _operator_compiler_inputs(
            problem,
            fault_ids=KNOWN_FAULT_IDS,
            reassembly_epsilons=epsilons,
        )
        report = compile_operator_signature_certificate(
            system,
            perturbations,
            epsilons=epsilons,
            maximum_relative_remainder=0.05,
            maximum_neumann_ratio=0.8,
            minimum_empirical_order=1.8,
            maximum_condition_number=1e12,
            solve_residual_tolerance=1e-10,
            direct_adjoint_tolerance=1e-10,
            maximum_exact_norm_dimension=512,
            require_reassembly_evidence=True,
            maximum_reassembly_derivative_relative_error=0.02,
            maximum_reassembly_derivative_consistency=0.10,
            evaluator_key_id=config.evaluator_key_id,
            evaluator_signing_key=config.evaluator_signing_key,
        )
        replay_operator_signature_report(
            report,
            trusted_evaluator_keys={
                config.evaluator_key_id: config.evaluator_signing_key
            },
        )
        reports.append(report)
        for item in report.get("signatures", []):
            for sample in item["exact_sweep"]:
                target = sample.get("relative_target_functional_remainder_bound")
                global_bound = sample.get("relative_global_neumann_remainder_bound")
                if target is not None:
                    maximum_target_bound = max(maximum_target_bound, float(target))
                if global_bound is not None:
                    maximum_global_bound = max(
                        maximum_global_bound, float(global_bound)
                    )
        if report["terminal"] == "certified":
            signature_map = _signature_map(report)
            covariance_block = measurement_covariance(
                problem, noise_std_scale=noise_std_scale
            )
            for fault_id, signature in signature_map.items():
                signature_blocks[fault_id].append(signature)
                item = _signature_item(report, fault_id)
                remainder_blocks[fault_id].append(
                    _whitened_remainder_bound(
                        system,
                        item,
                        covariance_block,
                        epsilon=perturbation_scale,
                    )
                )

    operator_certified = all(report["terminal"] == "certified" for report in reports)
    covariance = block_diag(
        *[
            measurement_covariance(problem, noise_std_scale=noise_std_scale)
            for problem in problems
        ]
    ).astype(np.complex128, copy=False)
    exact_means = {
        "clean": np.zeros(covariance.shape[0], dtype=np.complex128),
        **{
            fault_id: np.concatenate(
                [
                    solve_exact_fault_residual(problem, fault_id, perturbation_scale)
                    for problem in problems
                ]
            )
            for fault_id in KNOWN_FAULT_IDS
        },
    }
    tangent_means: dict[str, np.ndarray] | None = None
    risk_report: dict[str, Any] | None = None
    signature_errors: dict[str, float] = {}
    model_error_radii = {
        "clean": 0.0,
        **{
            fault_id: (
                float(np.linalg.norm(remainder_blocks[fault_id]))
                if remainder_blocks[fault_id]
                else None
            )
            for fault_id in KNOWN_FAULT_IDS
        },
    }
    robust_minimum_separation: float | None = None
    robust_minimum_pair: list[str] | None = None
    robust_risk_calibrated = False
    if operator_certified:
        tangent_means = {
            "clean": np.zeros(covariance.shape[0], dtype=np.complex128),
            **{
                fault_id: perturbation_scale
                * np.concatenate(signature_blocks[fault_id])
                for fault_id in KNOWN_FAULT_IDS
            },
        }
        risk_report = _compile_bound_risk_report(
            config,
            seed=seed,
            grid_size=grid_size,
            perturbation_scale=perturbation_scale,
            noise_std_scale=noise_std_scale,
            hypothesis_means=tangent_means,
            covariance=covariance,
            signature_source="operator-derived-certified-tangent",
        )
        for fault_id in KNOWN_FAULT_IDS:
            signature_errors[fault_id] = float(
                np.linalg.norm(tangent_means[fault_id] - exact_means[fault_id])
                / max(float(np.linalg.norm(exact_means[fault_id])), 1e-15)
            )
        cholesky = np.linalg.cholesky(covariance)
        robust_rows = []
        for left_id, right_id in itertools.combinations(sorted(tangent_means), 2):
            nominal_distance = float(
                np.linalg.norm(
                    np.linalg.solve(
                        cholesky,
                        tangent_means[left_id] - tangent_means[right_id],
                    )
                )
            )
            robust_distance = max(
                0.0,
                nominal_distance
                - float(model_error_radii[left_id])
                - float(model_error_radii[right_id]),
            )
            robust_rows.append((robust_distance, left_id, right_id))
        robust_minimum_separation, left_id, right_id = min(robust_rows)
        robust_minimum_pair = [left_id, right_id]
        required = float(
            risk_report["metrics"]["threshold"][
                "required_minimum_mahalanobis_separation"
            ]
        )
        robust_risk_calibrated = bool(
            risk_report["terminal"] == "risk_calibrated"
            and robust_minimum_separation >= required
        )

    correct = 0
    trials = 0
    if tangent_means is not None:
        rng = np.random.default_rng(
            _stable_seed(
                config.evaluator_seed,
                seed,
                grid_size,
                perturbation_scale,
                noise_std_scale,
                "operator-tangent-evaluation",
            )
        )
        for truth_id, exact_mean in sorted(exact_means.items()):
            for _ in range(config.monte_carlo_repetitions):
                observation = exact_mean + _proper_complex_noise(rng, covariance)
                predicted, _, _ = _nearest_hypothesis(
                    observation, tangent_means, covariance
                )
                correct += int(predicted == truth_id)
                trials += 1

    risk_terminal = None if risk_report is None else risk_report["terminal"]
    joint_certified = operator_certified and robust_risk_calibrated
    diagnostic = _diagnostic_classification_metrics(
        correct_count=correct,
        trial_count=trials,
        confidence_level=config.confidence_level,
    )
    potential_trials = (1 + len(KNOWN_FAULT_IDS)) * config.monte_carlo_repetitions
    diagnostic_errors = trials - correct
    return {
        "seed": seed,
        "grid_size": grid_size,
        "perturbation_scale": perturbation_scale,
        "noise_std_scale": noise_std_scale,
        "operator_certified": operator_certified,
        "operator_terminals": [report["terminal"] for report in reports],
        "operator_report_sha256": [report["report_sha256"] for report in reports],
        "risk_terminal": risk_terminal,
        "risk_report_sha256": (
            None if risk_report is None else risk_report["report_sha256"]
        ),
        "robust_risk_calibrated": robust_risk_calibrated,
        "joint_certified": joint_certified,
        "model_error_whitened_radii": model_error_radii,
        "robust_minimum_mahalanobis_separation": robust_minimum_separation,
        "robust_minimum_separation_pair": robust_minimum_pair,
        "maximum_target_functional_relative_bound": maximum_target_bound,
        "maximum_global_neumann_relative_bound": maximum_global_bound,
        "maximum_tangent_to_exact_relative_error": (
            None if not signature_errors else max(signature_errors.values())
        ),
        "per_fault_tangent_to_exact_relative_error": signature_errors,
        **diagnostic,
        **_decision_metrics(
            "certified",
            decision_trial_count=(potential_trials if joint_certified else 0),
            false_claim_count=(diagnostic_errors if joint_certified else 0),
            potential_trial_count=potential_trials,
            confidence_level=config.confidence_level,
        ),
    }


def _signature_item(report: Mapping[str, Any], fault_id: str) -> Mapping[str, Any]:
    for item in report.get("signatures", []):
        if item.get("fault_id") == fault_id:
            return item
    raise OperatorObservabilityBenchmarkError(
        f"operator report is missing signature: {fault_id}"
    )


def _sample_at_epsilon(
    signature: Mapping[str, Any], epsilon: float
) -> Mapping[str, Any]:
    candidates = [
        item
        for item in signature.get("exact_sweep", [])
        if math.isclose(
            float(item.get("epsilon", math.nan)),
            epsilon,
            rel_tol=0.0,
            abs_tol=8.0 * np.finfo(float).eps * max(1.0, abs(epsilon)),
        )
    ]
    if len(candidates) != 1:
        raise OperatorObservabilityBenchmarkError(
            f"operator signature lacks one epsilon sample: {epsilon}"
        )
    return candidates[0]


def _whitened_remainder_bound(
    system: MaxwellOperatorSystem,
    signature: Mapping[str, Any],
    covariance: np.ndarray,
    *,
    epsilon: float,
    symmetric_parameter_domain: bool = False,
) -> float:
    """Convert a scaled-L1 output bound into whitened L2 units.

    A signed real parameter box requires a bound valid for both signs and the
    whole interval.  For the affine declared-unknown operator directions, the
    global Neumann bound depends on ``abs(epsilon)`` and is such a symmetric
    envelope.  The tighter goal-oriented perturbed-adjoint value is used only
    for the one-sided positive known-fault evaluation.
    """

    sample = _sample_at_epsilon(signature, epsilon)
    bound_key = (
        "global_neumann_output_remainder_bound"
        if symmetric_parameter_domain
        else "target_functional_output_remainder_bound"
    )
    bound = sample.get(bound_key)
    if not sample.get("passes") or bound is None:
        raise OperatorObservabilityBenchmarkError(
            "operator sample lacks a passing target-functional bound"
        )
    scales = np.asarray(system.output_reference_scales, dtype=float).reshape(-1)
    covariance = np.asarray(covariance, dtype=np.complex128)
    if covariance.shape != (scales.size, scales.size):
        raise OperatorObservabilityBenchmarkError(
            "operator output scales and noise covariance disagree"
        )
    transfer = np.linalg.solve(np.linalg.cholesky(covariance), np.diag(scales))
    # If sum_i |e_i|/scale_i <= B, the maximum whitened L2 error is B
    # times the largest column norm of L^-1 diag(scale).
    gain = max(
        float(np.linalg.norm(transfer[:, index])) for index in range(scales.size)
    )
    return float(bound) * gain


def _compile_extended_operator_bundle(
    config: OperatorBenchmarkConfig,
    *,
    seed: int,
    grid_size: int,
    perturbation_scale: float,
    noise_std_scale: float,
    fault_ids: Sequence[str],
) -> dict[str, Any]:
    probe_ids = [
        f"frequency-{index}" for index in range(len(config.angular_frequencies))
    ]
    problems = {
        probe_id: build_sparse_te_problem(
            seed=seed,
            grid_size=grid_size,
            angular_frequency=float(frequency),
        )
        for probe_id, frequency in zip(probe_ids, config.angular_frequencies)
    }
    epsilons = tuple(perturbation_scale * factor for factor in (0.25, 0.5, 1.0))
    reports: dict[str, dict[str, Any]] = {}
    systems: dict[str, MaxwellOperatorSystem] = {}
    signatures: dict[str, dict[str, np.ndarray]] = {
        fault_id: {} for fault_id in fault_ids
    }
    remainder_blocks: dict[str, list[float]] = {fault_id: [] for fault_id in fault_ids}
    for probe_id in probe_ids:
        problem = problems[probe_id]
        system, perturbations = _operator_compiler_inputs(
            problem,
            fault_ids=fault_ids,
            reassembly_epsilons=epsilons,
            include_diagnostic=True,
        )
        report = compile_operator_signature_certificate(
            system,
            perturbations,
            epsilons=epsilons,
            maximum_relative_remainder=0.05,
            maximum_neumann_ratio=0.8,
            minimum_empirical_order=1.8,
            maximum_condition_number=1e12,
            solve_residual_tolerance=1e-10,
            # The augmented nominal-equation residual channels are scaled to
            # their 2e-4 noise floor.  Their residual-inflated parity bound is
            # correspondingly looser than the three primary field samples,
            # while observed direct/adjoint disagreement remains ~1e-15.
            direct_adjoint_tolerance=1e-9,
            maximum_exact_norm_dimension=512,
            require_reassembly_evidence=True,
            maximum_reassembly_derivative_relative_error=0.02,
            maximum_reassembly_derivative_consistency=0.10,
            evaluator_key_id=config.evaluator_key_id,
            evaluator_signing_key=config.evaluator_signing_key,
        )
        replay_operator_signature_report(
            report,
            trusted_evaluator_keys={
                config.evaluator_key_id: config.evaluator_signing_key
            },
        )
        reports[probe_id] = report
        systems[probe_id] = system
        if report["terminal"] != "certified":
            continue
        covariance = block_diag(
            measurement_covariance(problem, noise_std_scale=noise_std_scale),
            diagnostic_covariance(problem, noise_std_scale=noise_std_scale),
        ).astype(np.complex128, copy=False)
        for fault_id in fault_ids:
            item = _signature_item(report, fault_id)
            signatures[fault_id][probe_id] = _decode_complex_pairs(
                item["output_signature_dy"]
            )
            remainder_blocks[fault_id].append(
                _whitened_remainder_bound(
                    system,
                    item,
                    covariance,
                    epsilon=perturbation_scale,
                    symmetric_parameter_domain=True,
                )
            )
    certified = all(report["terminal"] == "certified" for report in reports.values())
    return {
        "certified": certified,
        "problems": problems,
        "systems": systems,
        "reports": reports,
        "signatures": signatures,
        "remainder_bounds": {
            fault_id: float(np.linalg.norm(values)) if values else None
            for fault_id, values in remainder_blocks.items()
        },
        "operator_bundle_sha256": _sha256_json(
            {
                "report_sha256": {
                    probe_id: report["report_sha256"]
                    for probe_id, report in sorted(reports.items())
                },
                "fault_ids": list(fault_ids),
                "perturbation_scale": perturbation_scale,
            }
        ),
    }


def _open_world_policy(
    config: OperatorBenchmarkConfig,
    *,
    total_dimension: int,
    invariant_dimension: int,
    policy_inputs_sha256: str,
):
    from .open_world_guard import ClassificationPolicy

    # Split the false-rejection allocation between the full joint residual and
    # the separately reported invariant residual by a union bound.
    tail = config.target_familywise_error / 2.0
    values = {
        "maximum_known_residual": _proper_complex_radius(
            dimension=total_dimension, tail_probability=tail
        ),
        "minimum_runner_up_margin": 0.0,
        "maximum_invariant_residual": (
            0.0
            if invariant_dimension == 0
            else _proper_complex_radius(
                dimension=invariant_dimension, tail_probability=tail
            )
        ),
        "maximum_declared_scope_residual": _proper_complex_radius(
            dimension=total_dimension, tail_probability=tail
        ),
        "minimum_known_separation": float(
            required_mahalanobis_separation(config.target_pairwise_error)[
                "required_minimum_mahalanobis_separation"
            ]
        ),
        "exact_tie_tolerance": 64.0 * np.finfo(float).eps,
        "minimum_unknown_parameter_norm": 0.25,
    }
    artifact_sha256 = _sha256_json(
        {
            "schema": "metaclaw.operator-open-world-policy-derivation/2.0",
            "base_policy_inputs_sha256": policy_inputs_sha256,
            "total_complex_dimension": total_dimension,
            "invariant_complex_dimension": invariant_dimension,
            "familywise_tail_split": {
                "method": "two-event-union-bound",
                "total_alpha": config.target_familywise_error,
                "per_event_tail_probability": tail,
            },
            "proper_complex_radius_distribution": "Gamma(dimension,scale=1)",
            "known_separation_formula": "Phi(-d/sqrt(2))",
            "derived_policy": values,
        }
    )
    return ClassificationPolicy(
        **values,
        policy_artifact_sha256=artifact_sha256,
    )


def _split_joint_observation(
    problems: Mapping[str, SparseMaxwellProblem], value: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    ordered = sorted(problems)
    array = np.asarray(value, dtype=np.complex128).reshape(-1)
    measurement_count = sum(problems[item].observation.shape[0] for item in ordered)
    if array.size != measurement_count + sum(
        problems[item].diagnostic.shape[0] for item in ordered
    ):
        raise OperatorObservabilityBenchmarkError(
            "joint observation has the wrong dimension"
        )
    measurements: dict[str, np.ndarray] = {}
    invariants: dict[str, np.ndarray] = {}
    offset = 0
    for probe_id in ordered:
        dimension = problems[probe_id].observation.shape[0]
        measurements[probe_id] = array[offset : offset + dimension]
        offset += dimension
    offset = measurement_count
    for probe_id in ordered:
        dimension = problems[probe_id].diagnostic.shape[0]
        invariants[probe_id] = array[offset : offset + dimension]
        offset += dimension
    return measurements, invariants


def _open_world_family(
    config: OperatorBenchmarkConfig,
    *,
    seed: int,
    grid_size: int,
    perturbation_scale: float,
    unknown_ids: Sequence[str],
    noise_std_scale: float = 1.0,
) -> dict[str, Any]:
    from .open_world_guard import (
        JointNoiseModel,
        NumericalResolutionPolicy,
        UnknownParameterModel,
        build_open_world_evidence,
        classify_open_world_observation,
        compile_open_world_guard,
        replay_open_world_classification,
        replay_open_world_guard,
    )

    fault_ids = tuple(unknown_ids)
    bundle = _compile_extended_operator_bundle(
        config,
        seed=seed,
        grid_size=grid_size,
        perturbation_scale=perturbation_scale,
        noise_std_scale=noise_std_scale,
        fault_ids=fault_ids,
    )
    report_hashes = {
        probe_id: report["report_sha256"]
        for probe_id, report in sorted(bundle["reports"].items())
    }
    base = {
        "seed": seed,
        "grid_size": grid_size,
        "perturbation_scale": perturbation_scale,
        "noise_std_scale": noise_std_scale,
        "declared_unknown_ids": list(fault_ids),
        "operator_certified": bool(bundle["certified"]),
        "operator_terminals": {
            probe_id: report["terminal"]
            for probe_id, report in sorted(bundle["reports"].items())
        },
        "operator_report_sha256": report_hashes,
    }
    if not bundle["certified"]:
        return {
            **base,
            "guard_terminal": "not_compiled",
            "guard_report_sha256": None,
            "selection": None,
            "performance": None,
            "reason": "operator_signature_certificate_failed_closed",
        }

    problems = bundle["problems"]
    probe_ids = sorted(problems)
    probes, _, _, _, _, _ = _open_world_oracle_inputs(
        seed=seed,
        grid_size=grid_size,
        angular_frequencies=config.angular_frequencies,
        perturbation_scale=perturbation_scale,
        noise_std_scale=noise_std_scale,
    )
    known = {
        "clean": {
            probe_id: np.zeros(
                problems[probe_id].observation.shape[0], dtype=np.complex128
            )
            for probe_id in probe_ids
        }
    }
    known_invariants = {
        "clean": {
            probe_id: np.zeros(
                problems[probe_id].diagnostic.shape[0], dtype=np.complex128
            )
            for probe_id in probe_ids
        }
    }
    unknown = {
        fault_id: {
            probe_id: bundle["signatures"][fault_id][probe_id][
                : problems[probe_id].observation.shape[0]
            ]
            for probe_id in probe_ids
        }
        for fault_id in fault_ids
    }
    unknown_invariants = {
        fault_id: {
            probe_id: bundle["signatures"][fault_id][probe_id][
                problems[probe_id].observation.shape[0] :
            ]
            for probe_id in probe_ids
        }
        for fault_id in fault_ids
    }
    covariance = _joint_open_world_covariance(problems, noise_std_scale=noise_std_scale)
    source_model_sha256 = _sha256_json(
        {
            "problem_artifacts": {
                probe_id: _problem_artifact_sha256(problems[probe_id])
                for probe_id in probe_ids
            },
            "assembler_authority_sha256": _assembler_authority_sha256(),
            "scope": "clean_base_plus_declared_unknown_tangent_box",
        }
    )
    parameter_models = [
        UnknownParameterModel(
            fault_id,
            "absolute_parameter_delta",
            "dimensionless_fault_amplitude",
            "real",
            perturbation_scale,
            float(bundle["remainder_bounds"][fault_id]),
            _sha256_json(
                {
                    "fault_id": fault_id,
                    "operator_report_sha256": report_hashes,
                    "perturbation_scale": perturbation_scale,
                    "whitened_remainder_bound": bundle["remainder_bounds"][fault_id],
                }
            ),
        )
        for fault_id in fault_ids
    ]
    risk_separation = float(
        required_mahalanobis_separation(config.target_pairwise_error)[
            "required_minimum_mahalanobis_separation"
        ]
    )
    aggregate_remainder = sum(
        float(item.maximum_whitened_remainder) for item in parameter_models
    )
    # Algebraic rank is not detection power.  The true response must retain
    # the requested risk separation after the symmetric nonlinear model-error
    # envelope is subtracted.
    minimum_sensitivity = risk_separation + aggregate_remainder
    policy_inputs = _sha256_json(
        {
            "target_pairwise_error": config.target_pairwise_error,
            "target_familywise_error": config.target_familywise_error,
            "joint_covariance_sha256": _dense_complex_sha256(covariance),
            "source_model_sha256": source_model_sha256,
            "operator_bundle_sha256": bundle["operator_bundle_sha256"],
        }
    )
    full_dimension = covariance.shape[0]
    full_invariant_dimension = sum(
        item.diagnostic.shape[0] for item in problems.values()
    )

    def compile_with_policy(total_dimension: int, invariant_dimension: int):
        return compile_open_world_guard(
            probes,
            known,
            unknown,
            unknown_parameter_models=parameter_models,
            joint_noise_model=JointNoiseModel(
                covariance,
                _dense_complex_sha256(covariance),
                "analytic_proper_complex_covariance_specification_not_sample_fit",
                # The v2 schema requires a positive count.  This is one
                # content-addressed analytic covariance specification record,
                # not a claim that measurement samples were fitted.
                1,
            ),
            classification_policy=_open_world_policy(
                config,
                total_dimension=total_dimension,
                invariant_dimension=invariant_dimension,
                policy_inputs_sha256=policy_inputs,
            ),
            numerical_resolution=NumericalResolutionPolicy(1e-10, 1e-10),
            known_invariant_residuals=known_invariants,
            declared_unknown_invariant_basis=unknown_invariants,
            minimum_unknown_sensitivity=minimum_sensitivity,
            maximum_total_cost=None,
            exact_probe_limit=14,
            source_model_sha256=source_model_sha256,
            operator_bundle_sha256=bundle["operator_bundle_sha256"],
            evaluator_key_id=config.evaluator_key_id,
            evaluator_signing_key=config.evaluator_signing_key,
        )

    provisional = compile_with_policy(full_dimension, full_invariant_dimension)
    selected = provisional["selection"]["selected_probe_ids"]
    selected_total_dimension = sum(
        problems[item].observation.shape[0] + problems[item].diagnostic.shape[0]
        for item in selected
    )
    selected_invariant_dimension = sum(
        problems[item].diagnostic.shape[0] for item in selected
    )
    guard = compile_with_policy(selected_total_dimension, selected_invariant_dimension)
    if guard["selection"]["selected_probe_ids"] != selected:
        raise OperatorObservabilityBenchmarkError(
            "open-world selection changed after dimension-bound policy calibration"
        )
    replay_open_world_guard(
        guard,
        trusted_evaluator_keys={config.evaluator_key_id: config.evaluator_signing_key},
    )
    if guard["terminal"] not in {"certified", "partially_observable"}:
        return {
            **base,
            "guard_terminal": guard["terminal"],
            "guard_report_sha256": guard["report_sha256"],
            "selection": guard["selection"],
            "minimum_unknown_sensitivity_required": minimum_sensitivity,
            "risk_separation_before_remainder": risk_separation,
            "aggregate_whitened_remainder_bound": guard["observability"][
                "aggregate_whitened_remainder_bound"
            ],
            "performance": None,
            "reason": "remainder_aware_separation_not_certified",
        }

    rng = np.random.default_rng(
        _stable_seed(
            config.evaluator_seed,
            seed,
            perturbation_scale,
            tuple(fault_ids),
            "bounded-open-world-evaluation",
        )
    )
    amplitude_fractions = (0.0, 0.5, 1.0, 1.25)
    performance_rows = []
    trusted = {config.evaluator_key_id: config.evaluator_signing_key}
    baseline_fault_ids = [
        item for item in KNOWN_FAULT_IDS if item not in set(fault_ids)
    ]
    baseline_means = {
        "clean": np.zeros(covariance.shape[0], dtype=np.complex128),
        **{
            baseline_id: np.concatenate(
                [
                    *[
                        solve_exact_fault_residual(
                            problems[item], baseline_id, perturbation_scale
                        )
                        for item in probe_ids
                    ],
                    *[
                        solve_exact_nominal_equation_diagnostic(
                            problems[item], baseline_id, perturbation_scale
                        )
                        for item in probe_ids
                    ],
                ]
            )
            for baseline_id in baseline_fault_ids
        },
    }
    for fault_id in fault_ids:
        for fraction in amplitude_fractions:
            terminal_counts = {
                terminal: 0
                for terminal in (
                    "clean",
                    "known",
                    "unknown_detected",
                    "ambiguous",
                    "outside_certified_scope",
                )
            }
            baseline_clean = 0
            baseline_known = 0
            amplitude = perturbation_scale * fraction
            exact = np.concatenate(
                [
                    *[
                        (
                            np.zeros(problem.observation.shape[0], dtype=complex)
                            if fraction == 0.0
                            else solve_exact_fault_residual(
                                problem, fault_id, amplitude
                            )
                        )
                        for problem in [problems[item] for item in probe_ids]
                    ],
                    *[
                        (
                            np.zeros(problem.diagnostic.shape[0], dtype=complex)
                            if fraction == 0.0
                            else solve_exact_nominal_equation_diagnostic(
                                problem, fault_id, amplitude
                            )
                        )
                        for problem in [problems[item] for item in probe_ids]
                    ],
                ]
            )
            for repetition in range(config.monte_carlo_repetitions):
                observation = exact + _proper_complex_noise(rng, covariance)
                baseline_prediction, _, _ = _nearest_hypothesis(
                    observation, baseline_means, covariance
                )
                baseline_clean += int(baseline_prediction == "clean")
                baseline_known += int(baseline_prediction != "clean")
                responses, invariants = _split_joint_observation(problems, observation)
                evidence = build_open_world_evidence(
                    guard,
                    {item: responses[item] for item in selected},
                    observed_invariant_residuals={
                        item: invariants[item] for item in selected
                    },
                    evaluator_key_id=config.evaluator_key_id,
                    evaluator_signing_key=config.evaluator_signing_key,
                    solver="synthetic-sparse-te-private-oracle",
                    solver_version="1.0",
                    artifact_sha256=_sha256_json(
                        {
                            "seed": seed,
                            "fault_id": fault_id,
                            "amplitude_fraction": fraction,
                            "repetition": repetition,
                            "observation_sha256": _dense_complex_sha256(observation),
                        }
                    ),
                )
                decision = classify_open_world_observation(
                    guard, evidence, trusted_evaluator_keys=trusted
                )
                replay_open_world_classification(
                    decision,
                    guard,
                    evidence,
                    trusted_evaluator_keys=trusted,
                )
                terminal_counts[decision["terminal"]] += 1
            total = config.monte_carlo_repetitions
            definitive_count = sum(
                terminal_counts[item] for item in ("clean", "known", "unknown_detected")
            )
            if fraction == 0.0:
                false_claim_count = (
                    terminal_counts["known"] + terminal_counts["unknown_detected"]
                )
            elif fraction <= 1.0:
                false_claim_count = terminal_counts["clean"] + terminal_counts["known"]
            else:
                # The physical truth is outside the signed parameter box, so
                # any definitive in-scope label overclaims the certificate.
                false_claim_count = definitive_count
            performance_rows.append(
                {
                    "fault_id": fault_id,
                    "amplitude_fraction_of_declared_radius": fraction,
                    "trial_count": total,
                    "terminal_counts": terminal_counts,
                    "clean_acceptance_rate": terminal_counts["clean"] / total,
                    "declared_unknown_detection_rate": terminal_counts[
                        "unknown_detected"
                    ]
                    / total,
                    "non_clean_or_known_rate": (
                        terminal_counts["unknown_detected"]
                        + terminal_counts["ambiguous"]
                        + terminal_counts["outside_certified_scope"]
                    )
                    / total,
                    "definitive_coverage": definitive_count / total,
                    "false_claims_per_trial": false_claim_count / total,
                    "false_definitive_claim_rate": (
                        None
                        if definitive_count == 0
                        else false_claim_count / definitive_count
                    ),
                    "closed_set_oracle_baseline": {
                        "unknown_rejection_rate": 0.0,
                        "clean_attribution_rate": baseline_clean / total,
                        "known_fault_attribution_rate": baseline_known / total,
                        "false_claims_per_unknown_trial": (
                            0.0 if fraction == 0.0 else 1.0
                        ),
                        "known_library_excludes_declared_unknown_ids": True,
                        "uses_exact_known_templates": True,
                    },
                }
            )
    return {
        **base,
        "guard_terminal": guard["terminal"],
        "guard_report_sha256": guard["report_sha256"],
        "selection": guard["selection"],
        "minimum_unknown_sensitivity_required": minimum_sensitivity,
        "risk_separation_before_remainder": risk_separation,
        "aggregate_whitened_remainder_bound": guard["observability"][
            "aggregate_whitened_remainder_bound"
        ],
        "performance": performance_rows,
        "reason": None,
    }


def _aggregate_operator_decision_metrics(
    family_rows: Sequence[Mapping[str, Any]], *, confidence_level: float
) -> dict[str, Any]:
    family_count = len(family_rows)
    if family_count == 0:
        raise OperatorObservabilityBenchmarkError(
            "operator decision aggregation requires at least one family"
        )
    diagnostic_trials = sum(
        int(row["diagnostic_classification_trial_count"]) for row in family_rows
    )
    diagnostic_correct = sum(
        int(row["diagnostic_classification_correct_count"]) for row in family_rows
    )
    potential_trials = sum(
        int(row["potential_evaluation_trial_count"]) for row in family_rows
    )
    certified_trials = sum(
        int(row["certified_decision_trial_count"]) for row in family_rows
    )
    certified_false_claims = sum(
        int(row["certified_false_claim_count"]) for row in family_rows
    )
    certified_family_count = sum(bool(row["joint_certified"]) for row in family_rows)
    return {
        "certified_family_solve_rate": certified_family_count / family_count,
        **_diagnostic_classification_metrics(
            correct_count=diagnostic_correct,
            trial_count=diagnostic_trials,
            confidence_level=confidence_level,
        ),
        **_decision_metrics(
            "certified",
            decision_trial_count=certified_trials,
            false_claim_count=certified_false_claims,
            potential_trial_count=potential_trials,
            confidence_level=confidence_level,
        ),
    }


def _run_joint_certified_window_sweep(
    config: OperatorBenchmarkConfig,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for perturbation_scale in config.perturbation_scales:
        maximum_workers = min(
            config.maximum_parallel_workers, len(config.evaluation_seeds)
        )
        kwargs = [
            {
                "config": config,
                "seed": seed,
                "grid_size": 13,
                "perturbation_scale": perturbation_scale,
                "noise_std_scale": 1.0,
            }
            for seed in config.evaluation_seeds
        ]
        if maximum_workers == 1:
            family_rows = [_compile_operator_family(**item) for item in kwargs]
        else:
            with ProcessPoolExecutor(max_workers=maximum_workers) as executor:
                futures = [
                    executor.submit(_compile_operator_family, **item) for item in kwargs
                ]
                family_rows = [future.result() for future in futures]
        family_rows.sort(key=lambda item: int(item["seed"]))
        decision_metrics = _aggregate_operator_decision_metrics(
            family_rows, confidence_level=config.confidence_level
        )
        rows.append(
            {
                "perturbation_scale": perturbation_scale,
                "family_count": len(family_rows),
                "operator_certified_family_count": sum(
                    row["operator_certified"] for row in family_rows
                ),
                "risk_calibrated_family_count": sum(
                    row["risk_terminal"] == "risk_calibrated" for row in family_rows
                ),
                "robust_risk_calibrated_family_count": sum(
                    row["robust_risk_calibrated"] for row in family_rows
                ),
                "joint_certified_family_count": sum(
                    row["joint_certified"] for row in family_rows
                ),
                **decision_metrics,
                "maximum_target_functional_relative_bound": max(
                    row["maximum_target_functional_relative_bound"]
                    for row in family_rows
                ),
                "maximum_global_neumann_relative_bound": max(
                    row["maximum_global_neumann_relative_bound"] for row in family_rows
                ),
                "maximum_tangent_to_exact_relative_error": max(
                    (
                        row["maximum_tangent_to_exact_relative_error"] or 0.0
                        for row in family_rows
                    ),
                    default=0.0,
                ),
                "families": family_rows,
            }
        )
    return {
        "evidence_class": "synthetic_sparse_operator_compiler_with_private_exact_oracle",
        "maximum_relative_remainder": 0.05,
        "maximum_neumann_ratio": 0.8,
        "rows": rows,
        "success_definition": (
            "operator remainder certificate and the model-error-subtracted "
            "risk separation must both pass"
        ),
    }


def _run_semantic_self_reference_ablation(
    config: OperatorBenchmarkConfig,
) -> dict[str, Any]:
    """Show why an affine solver replay cannot validate its own lowering.

    Each declared derivative is sign-flipped while the evaluator-owned
    semantic reassembly remains unchanged.  The manual affine mode sees only
    the corrupted derivative and can certify its internally consistent but
    physically wrong surrogate.  Separately reassembled positive and negative
    perturbation samples must reject the same row.
    """

    rows: list[dict[str, Any]] = []
    epsilons = (0.01, 0.02, 0.04)

    def compile_one(
        system: MaxwellOperatorSystem,
        perturbation: OperatorPerturbation,
        *,
        require_reassembly: bool,
    ) -> dict[str, Any]:
        return compile_operator_signature_certificate(
            system,
            (perturbation,),
            epsilons=epsilons,
            maximum_relative_remainder=0.05,
            maximum_neumann_ratio=0.8,
            minimum_empirical_order=1.8,
            maximum_condition_number=1e12,
            solve_residual_tolerance=1e-10,
            direct_adjoint_tolerance=1e-10,
            maximum_exact_norm_dimension=512,
            require_reassembly_evidence=require_reassembly,
            maximum_reassembly_derivative_relative_error=0.02,
            maximum_reassembly_derivative_consistency=0.10,
            evaluator_key_id=config.evaluator_key_id,
            evaluator_signing_key=config.evaluator_signing_key,
        )

    for seed in config.evaluation_seeds:
        problem = build_sparse_te_problem(
            seed=seed, grid_size=9, angular_frequency=0.58
        )
        for fault_id in KNOWN_FAULT_IDS:
            system, (correct,) = _operator_compiler_inputs(
                problem,
                fault_ids=(fault_id,),
                reassembly_epsilons=epsilons,
            )
            control = compile_one(system, correct, require_reassembly=True)
            if control["terminal"] != "certified":
                raise OperatorObservabilityBenchmarkError(
                    f"semantic-mutation control failed: {seed}/{fault_id}"
                )
            corrupted = replace(
                correct,
                delta_a=-correct.delta_a,
                delta_b=-np.asarray(correct.delta_b),
                delta_c=-correct.delta_c,
                artifact_sha256=_sha256_json(
                    {
                        "schema": "metaclaw.semantic-derivative-mutation/2.0",
                        "source_artifact_sha256": correct.artifact_sha256,
                        "mutation": "sign_flip_declared_dA_db_dC",
                        "delta_a_sha256": _sparse_complex_sha256(-correct.delta_a),
                        "delta_b_sha256": _dense_complex_sha256(
                            -np.asarray(correct.delta_b)
                        ),
                        "delta_c_sha256": _sparse_complex_sha256(-correct.delta_c),
                    }
                ),
            )
            manual = compile_one(
                system,
                replace(corrupted, reassembly_samples=None),
                require_reassembly=False,
            )
            checked = compile_one(system, corrupted, require_reassembly=True)
            replay_operator_signature_report(
                control,
                trusted_evaluator_keys={
                    config.evaluator_key_id: config.evaluator_signing_key
                },
            )
            replay_operator_signature_report(
                manual,
                trusted_evaluator_keys={
                    config.evaluator_key_id: config.evaluator_signing_key
                },
            )
            replay_operator_signature_report(
                checked,
                trusted_evaluator_keys={
                    config.evaluator_key_id: config.evaluator_signing_key
                },
            )
            wrong_prediction_error = None
            if manual["terminal"] == "certified":
                predicted = 0.04 * _decode_complex_pairs(
                    _signature_item(manual, fault_id)["output_signature_dy"]
                )
                truth = solve_exact_fault_residual(problem, fault_id, 0.04)
                wrong_prediction_error = float(
                    np.linalg.norm(predicted - truth)
                    / max(float(np.linalg.norm(truth)), np.finfo(float).tiny)
                )
            false_certification = bool(
                manual["terminal"] == "certified"
                and wrong_prediction_error is not None
                and wrong_prediction_error > 0.05
            )
            rows.append(
                {
                    "seed": seed,
                    "fault_id": fault_id,
                    "mutation": "sign_flip_declared_dA_db_dC",
                    "correct_reassembly_control_terminal": control["terminal"],
                    "manual_affine_terminal": manual["terminal"],
                    "reassembly_checked_terminal": checked["terminal"],
                    "correct_control_report_sha256": control["report_sha256"],
                    "manual_report_sha256": manual["report_sha256"],
                    "reassembly_report_sha256": checked["report_sha256"],
                    "wrong_tangent_to_true_response_relative_error": (
                        wrong_prediction_error
                    ),
                    "manual_affine_false_certification": false_certification,
                    "reassembly_rejected_corruption": checked["terminal"]
                    != "certified",
                }
            )
    count = len(rows)
    return {
        "evidence_class": "synthetic_evaluator_controlled_semantic_mutation",
        "case_count": count,
        "manual_affine_false_certification_count": sum(
            row["manual_affine_false_certification"] for row in rows
        ),
        "manual_affine_false_certification_rate": sum(
            row["manual_affine_false_certification"] for row in rows
        )
        / count,
        "reassembly_rejection_count": sum(
            row["reassembly_rejected_corruption"] for row in rows
        ),
        "reassembly_rejection_rate": sum(
            row["reassembly_rejected_corruption"] for row in rows
        )
        / count,
        "minimum_wrong_tangent_relative_error": min(
            row["wrong_tangent_to_true_response_relative_error"]
            for row in rows
            if row["wrong_tangent_to_true_response_relative_error"] is not None
        ),
        "rows": rows,
        "causal_interpretation": (
            "a validator assembled from the same corrupted derivative can be "
            "self-consistent; evaluator-owned semantic reassembly breaks the "
            "shared failure ancestry"
        ),
    }


def _run_open_world_sweep(config: OperatorBenchmarkConfig) -> dict[str, Any]:
    scenarios = (
        {
            "scenario_id": "withheld-affine-source-shift-positive-control",
            "scenario_class": "withheld_generator_mechanism_positive_control",
            "perturbation_scale": 0.08,
            "unknown_ids": ("source_shift",),
            "scenario_role": (
                "positive control: mechanism exists in the generator but is "
                "withheld from the guard's known-hypothesis library"
            ),
        },
        {
            "scenario_id": "single-lower-inside-linear-window",
            "scenario_class": "genuinely_unseen_single_operator_direction",
            "perturbation_scale": 0.03,
            "unknown_ids": ("unseen_lower_inclusion",),
            "scenario_role": "genuinely held-out operator-direction challenge",
        },
        {
            "scenario_id": "two-direction-identifiability-stress",
            "scenario_class": "genuinely_unseen_two_operator_direction_stress",
            "perturbation_scale": 0.03,
            "unknown_ids": DECLARED_UNKNOWN_IDS,
            "scenario_role": "algebraic and nonlinear-remainder stress",
        },
        {
            "scenario_id": "single-lower-large-amplitude-stress",
            "scenario_class": "genuinely_unseen_single_operator_direction_stress",
            "perturbation_scale": 0.08,
            "unknown_ids": ("unseen_lower_inclusion",),
            "scenario_role": "linear-regime extrapolation stress",
        },
    )
    scenario_rows = []
    for scenario in scenarios:
        maximum_workers = min(
            config.maximum_parallel_workers, len(config.evaluation_seeds)
        )
        kwargs = [
            {
                "config": config,
                "seed": seed,
                "grid_size": 13,
                "perturbation_scale": scenario["perturbation_scale"],
                "unknown_ids": scenario["unknown_ids"],
            }
            for seed in config.evaluation_seeds
        ]
        if maximum_workers == 1:
            families = [_open_world_family(**item) for item in kwargs]
        else:
            with ProcessPoolExecutor(max_workers=maximum_workers) as executor:
                futures = [
                    executor.submit(_open_world_family, **item) for item in kwargs
                ]
                families = [future.result() for future in futures]
        families.sort(key=lambda item: int(item["seed"]))
        compiled = [item for item in families if item["performance"] is not None]
        radius_rows = [
            row
            for family in compiled
            for row in family["performance"]
            if row["amplitude_fraction_of_declared_radius"] == 1.0
        ]
        clean_rows = [
            row
            for family in compiled
            for row in family["performance"]
            if row["amplitude_fraction_of_declared_radius"] == 0.0
        ]
        outside_radius_rows = [
            row
            for family in compiled
            for row in family["performance"]
            if row["amplitude_fraction_of_declared_radius"] == 1.25
        ]
        radius_trials = sum(row["trial_count"] for row in radius_rows)
        clean_trials = sum(row["trial_count"] for row in clean_rows)
        outside_radius_trials = sum(row["trial_count"] for row in outside_radius_rows)
        radius_false_claims = sum(
            round(row["trial_count"] * row["false_claims_per_trial"])
            for row in radius_rows
        )
        clean_false_claims = sum(
            round(row["trial_count"] * row["false_claims_per_trial"])
            for row in clean_rows
        )
        outside_radius_false_claims = sum(
            round(row["trial_count"] * row["false_claims_per_trial"])
            for row in outside_radius_rows
        )
        outside_radius_definitive_claims = sum(
            round(row["trial_count"] * row["definitive_coverage"])
            for row in outside_radius_rows
        )
        scenario_rows.append(
            {
                **scenario,
                "unknown_ids": list(scenario["unknown_ids"]),
                "known_hypothesis_scope": "clean_only",
                "family_count": len(families),
                "operator_certified_family_count": sum(
                    item["operator_certified"] for item in families
                ),
                "remainder_aware_separation_certified_family_count": len(compiled),
                "fully_observable_guard_family_count": sum(
                    item["guard_terminal"] == "certified" for item in compiled
                ),
                "declared_radius_detection_rate": (
                    None
                    if radius_trials == 0
                    else sum(
                        row["terminal_counts"]["unknown_detected"]
                        for row in radius_rows
                    )
                    / radius_trials
                ),
                "declared_radius_non_clean_or_known_rate": (
                    None
                    if radius_trials == 0
                    else sum(
                        row["trial_count"] * row["non_clean_or_known_rate"]
                        for row in radius_rows
                    )
                    / radius_trials
                ),
                "declared_radius_definitive_coverage": (
                    None
                    if radius_trials == 0
                    else sum(
                        row["trial_count"] * row["definitive_coverage"]
                        for row in radius_rows
                    )
                    / radius_trials
                ),
                "declared_radius_false_claims_per_trial": (
                    None if radius_trials == 0 else radius_false_claims / radius_trials
                ),
                "declared_radius_false_claims_per_trial_confidence_interval": (
                    _wilson_score_interval(
                        radius_false_claims,
                        radius_trials,
                        confidence_level=config.confidence_level,
                    )
                ),
                "clean_false_alarm_rate": (
                    None
                    if clean_trials == 0
                    else 1.0
                    - sum(row["terminal_counts"]["clean"] for row in clean_rows)
                    / clean_trials
                ),
                "clean_false_claims_per_trial": (
                    None if clean_trials == 0 else clean_false_claims / clean_trials
                ),
                "clean_false_claims_per_trial_confidence_interval": (
                    _wilson_score_interval(
                        clean_false_claims,
                        clean_trials,
                        confidence_level=config.confidence_level,
                    )
                ),
                "outside_declared_radius_detection_rate": (
                    None
                    if outside_radius_trials == 0
                    else sum(
                        row["terminal_counts"]["unknown_detected"]
                        for row in outside_radius_rows
                    )
                    / outside_radius_trials
                ),
                "outside_declared_radius_definitive_coverage": (
                    None
                    if outside_radius_trials == 0
                    else outside_radius_definitive_claims / outside_radius_trials
                ),
                "outside_declared_radius_false_claims_per_trial": (
                    None
                    if outside_radius_trials == 0
                    else outside_radius_false_claims / outside_radius_trials
                ),
                "outside_declared_radius_false_claims_per_trial_confidence_interval": (
                    _wilson_score_interval(
                        outside_radius_false_claims,
                        outside_radius_trials,
                        confidence_level=config.confidence_level,
                    )
                ),
                "outside_declared_radius_false_claim_rate_per_definitive_claim": (
                    None
                    if outside_radius_definitive_claims == 0
                    else outside_radius_false_claims / outside_radius_definitive_claims
                ),
                "families": families,
            }
        )
    return {
        "evidence_class": "synthetic_operator_derived_bounded_open_world_guard",
        "scenarios": scenario_rows,
        "scope": (
            "all guards use a clean-only known-hypothesis base; single-direction "
            "guards are physically evaluated only after certification; the "
            "two-direction scenario is an identifiability stress only because "
            "cross-direction nonlinear remainder interactions are not certified"
        ),
        "universal_open_world_detection_claimed": False,
    }


def _run_grid_robustness(
    config: OperatorBenchmarkConfig,
    *,
    perturbation_scale: float = 0.08,
    precomputed_grid_rows: Mapping[int, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    precomputed = {
        int(key): [dict(item) for item in value]
        for key, value in (precomputed_grid_rows or {}).items()
    }
    jobs = [
        {
            "config": config,
            "seed": seed,
            "grid_size": grid_size,
            "perturbation_scale": perturbation_scale,
            "noise_std_scale": 1.0,
        }
        for grid_size in config.grid_sizes
        for seed in config.evaluation_seeds
        if grid_size not in precomputed
    ]
    maximum_workers = min(config.maximum_parallel_workers, len(jobs)) if jobs else 0
    if maximum_workers == 1:
        families = [_compile_operator_family(**item) for item in jobs]
    elif maximum_workers > 1:
        with ProcessPoolExecutor(max_workers=maximum_workers) as executor:
            futures = [
                executor.submit(_compile_operator_family, **item) for item in jobs
            ]
            families = [future.result() for future in futures]
    else:
        families = []
    for grid_size, rows in precomputed.items():
        for row in rows:
            if int(row.get("grid_size", -1)) != grid_size:
                raise OperatorObservabilityBenchmarkError(
                    "precomputed grid robustness row has mismatched grid size"
                )
        families.extend(rows)
    families.sort(key=lambda item: (int(item["grid_size"]), int(item["seed"])))
    rows = []
    for grid_size in config.grid_sizes:
        subset = [item for item in families if item["grid_size"] == grid_size]
        decision_metrics = _aggregate_operator_decision_metrics(
            subset, confidence_level=config.confidence_level
        )
        rows.append(
            {
                "grid_size": grid_size,
                "state_dimension": grid_size**2,
                "family_count": len(subset),
                "operator_certified_family_count": sum(
                    item["operator_certified"] for item in subset
                ),
                "nominal_risk_calibrated_family_count": sum(
                    item["risk_terminal"] == "risk_calibrated" for item in subset
                ),
                "model_error_robust_risk_calibrated_family_count": sum(
                    item["robust_risk_calibrated"] for item in subset
                ),
                "joint_certified_family_count": sum(
                    item["joint_certified"] for item in subset
                ),
                **decision_metrics,
                "maximum_tangent_to_exact_relative_error": max(
                    (
                        item["maximum_tangent_to_exact_relative_error"] or 0.0
                        for item in subset
                    ),
                    default=0.0,
                ),
                "minimum_robust_mahalanobis_separation": min(
                    (
                        item["robust_minimum_mahalanobis_separation"]
                        for item in subset
                        if item["robust_minimum_mahalanobis_separation"] is not None
                    ),
                    default=None,
                ),
                "families": subset,
            }
        )
    return {
        "evidence_class": "synthetic_sparse_discretization_robustness",
        "perturbation_scale": perturbation_scale,
        "rows": rows,
        "claim_scope": (
            "discretization-family robustness for the scalar-TE mechanism study; "
            "not mesh-converged native full-wave validation"
        ),
    }


def _run_adjoint_scaling_ablation() -> dict[str, Any]:
    """Measure direct/adjoint signature scaling on one frozen sparse system.

    Timing is descriptive same-process evidence.  The deterministic scientific
    checks are direct/adjoint parity and the factorization/triangular-solve
    counts; no cross-machine speedup claim is authorized.
    """

    problem = build_sparse_te_problem(seed=73, grid_size=33, angular_frequency=0.58)
    node_count = problem.operator.shape[0]
    perturbation_scale = 0.08
    repetition_count = 3
    rows: list[dict[str, Any]] = []

    # Warm the sparse solver/library import paths outside the measured region.
    warm_factorization = splu(problem.operator)
    warm_factorization.solve(problem.source)

    for fault_count in (8, 32, 128):
        indices = np.linspace(0, node_count - 1, fault_count, dtype=int)
        perturbations = tuple(
            sparse.csc_matrix(
                (
                    np.asarray([-0.02], dtype=np.complex128),
                    (np.asarray([index]), np.asarray([index])),
                ),
                shape=problem.operator.shape,
            )
            for index in indices
        )
        exact_times: list[float] = []
        direct_times: list[float] = []
        adjoint_times: list[float] = []
        maximum_direct_adjoint_error = 0.0
        maximum_first_order_error = 0.0
        for _ in range(repetition_count):
            started = time.perf_counter()
            nominal_field = np.asarray(
                spsolve(problem.operator, problem.source)
            ).reshape(-1)
            nominal_response = np.asarray(problem.observation @ nominal_field).reshape(
                -1
            )
            exact_residuals = [
                np.asarray(
                    problem.observation
                    @ spsolve(
                        problem.operator + perturbation_scale * delta_a,
                        problem.source,
                    )
                ).reshape(-1)
                - nominal_response
                for delta_a in perturbations
            ]
            exact_times.append(time.perf_counter() - started)

            started = time.perf_counter()
            direct_factorization = splu(problem.operator)
            direct_field = direct_factorization.solve(problem.source)
            direct_derivatives = [
                np.asarray(
                    problem.observation
                    @ direct_factorization.solve(-(delta_a @ direct_field))
                ).reshape(-1)
                for delta_a in perturbations
            ]
            direct_times.append(time.perf_counter() - started)

            started = time.perf_counter()
            adjoint_factorization = splu(problem.operator)
            adjoint_field = adjoint_factorization.solve(problem.source)
            adjoint_vectors = [
                adjoint_factorization.solve(
                    np.asarray(problem.observation.getrow(row).toarray())
                    .reshape(-1)
                    .conj(),
                    trans="H",
                )
                for row in range(problem.observation.shape[0])
            ]
            adjoint_derivatives = [
                np.asarray(
                    [
                        -np.vdot(vector, delta_a @ adjoint_field)
                        for vector in adjoint_vectors
                    ]
                )
                for delta_a in perturbations
            ]
            adjoint_times.append(time.perf_counter() - started)

            maximum_direct_adjoint_error = max(
                maximum_direct_adjoint_error,
                max(
                    float(np.linalg.norm(direct - adjoint))
                    / max(float(np.linalg.norm(direct)), 1e-15)
                    for direct, adjoint in zip(direct_derivatives, adjoint_derivatives)
                ),
            )
            maximum_first_order_error = max(
                maximum_first_order_error,
                max(
                    float(np.linalg.norm(exact - perturbation_scale * derivative))
                    / max(float(np.linalg.norm(exact)), 1e-15)
                    for exact, derivative in zip(exact_residuals, direct_derivatives)
                ),
            )

        median_exact = float(np.median(exact_times))
        median_direct = float(np.median(direct_times))
        median_adjoint = float(np.median(adjoint_times))
        rows.append(
            {
                "fault_count": fault_count,
                "state_dimension": node_count,
                "output_dimension": problem.observation.shape[0],
                "repetition_count": repetition_count,
                "median_wall_seconds": {
                    "fresh_exact_perturbed_solve_per_fault": median_exact,
                    "one_factorization_direct_tangent": median_direct,
                    "one_factorization_adjoint_tangent": median_adjoint,
                },
                "descriptive_wall_speed_ratio_exact_over_adjoint": (
                    median_exact / median_adjoint
                ),
                "factorization_count": {
                    "fresh_exact_perturbed_solve_per_fault": fault_count + 1,
                    "direct_tangent": 1,
                    "adjoint_tangent": 1,
                },
                "triangular_solve_count": {
                    "direct_tangent": fault_count + 1,
                    "adjoint_tangent": problem.observation.shape[0] + 1,
                },
                "maximum_direct_adjoint_relative_error": (maximum_direct_adjoint_error),
                "maximum_first_order_relative_error": maximum_first_order_error,
            }
        )
    return {
        "evidence_class": "same_process_sparse_surrogate_timing",
        "rows": rows,
        "deterministic_claim": (
            "adjoint tangent signatures require one factorization and one "
            "transpose solve per output, independent of fault count"
        ),
        "timing_claim_scope": (
            "descriptive on this host only; not a native full-wave or "
            "cross-platform solver-speed claim"
        ),
    }


def _stable_seed(*parts: Any) -> int:
    # Current YAML generation: distinct from retained original JSON-seeded samples.
    digest = hashlib.sha256(_canonical_json_bytes(list(parts))).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _canonicalize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _canonicalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, np.generic):
        return _canonicalize(value.item())
    if isinstance(value, float):
        if not math.isfinite(value):
            raise OperatorObservabilityBenchmarkError(
                "non-finite values cannot be committed"
            )
        return 0.0 if value == 0.0 else float(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise OperatorObservabilityBenchmarkError(
        f"unsupported canonical value: {type(value).__name__}"
    )


def _canonical_json_bytes(value: Any) -> bytes:
    return canonical_yaml(_canonicalize(value)).encode("utf-8")


def _sha256_json(value: Any) -> str:
    return yaml_identity(_canonicalize(value))[1]


def _attest(body: Mapping[str, Any], *, key_id: str, key: bytes) -> dict[str, str]:
    if not key_id or len(key) < 32:
        raise OperatorObservabilityBenchmarkError("invalid evaluator attestation input")
    body_sha256 = _sha256_json(body)
    signature = hmac.new(key, _canonical_json_bytes(body), hashlib.sha256).hexdigest()
    return {
        "schema": ATTESTATION_SCHEMA,
        "evaluator_key_id": key_id,
        "body_sha256": body_sha256,
        "hmac_sha256": signature,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _numeric_build_identity(module: Any) -> dict[str, Any]:
    config = getattr(getattr(module, "__config__", None), "CONFIG", {})
    if not isinstance(config, Mapping):
        config = {}
    compilers = config.get("Compilers", {})
    dependencies = config.get("Build Dependencies", {})
    machines = config.get("Machine Information", {})

    def selected(values: Any, keys: Sequence[str]) -> dict[str, Any]:
        if not isinstance(values, Mapping):
            return {}
        return {key: values[key] for key in keys if key in values}

    return {
        "version": str(module.__version__),
        "compilers": {
            str(name): selected(value, ("name", "version", "linker"))
            for name, value in sorted(compilers.items())
            if isinstance(value, Mapping)
        },
        "linear_algebra": {
            name: selected(dependencies.get(name), ("name", "version", "found"))
            for name in ("blas", "lapack")
        },
        "build_machine": selected(
            machines.get("build"), ("cpu", "family", "endian", "system")
        ),
    }


def _runtime_manifest() -> dict[str, Any]:
    body = {
        "schema": "metaclaw.operator-observability-runtime-manifest/2.0",
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "cache_tag": getattr(sys.implementation, "cache_tag", None),
        },
        "runtime_platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "architecture": platform.architecture()[0],
            "byteorder": sys.byteorder,
        },
        "numpy": _numeric_build_identity(np),
        "scipy": _numeric_build_identity(scipy),
        "sparse_solver": "scipy.sparse.linalg.splu-superlu",
        "float64": {
            "mantissa_bits": int(np.finfo(np.float64).nmant),
            "epsilon": float(np.finfo(np.float64).eps),
        },
        "canonical_yaml_sha256": _file_sha256(Path(yaml_protocol.__file__).resolve()),
    }
    return {**body, "runtime_manifest_sha256": _sha256_json(body)}


def _benchmark_source_manifest() -> dict[str, Any]:
    from . import open_world_guard, operator_signature_compiler
    from . import risk_calibrated_observability

    root = Path(__file__).resolve().parents[3]
    paths = {
        "canonical_yaml": Path(yaml_protocol.__file__).resolve(),
        "yaml_io": Path(yaml_io.__file__).resolve(),
        "operator_observability_benchmark": Path(__file__).resolve(),
        "operator_signature_compiler": Path(
            operator_signature_compiler.__file__
        ).resolve(),
        "risk_calibrated_observability": Path(
            risk_calibrated_observability.__file__
        ).resolve(),
        "open_world_guard": Path(open_world_guard.__file__).resolve(),
    }
    entries = []
    for component_id, path in sorted(paths.items()):
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            relative = path.name
        entries.append(
            {
                "component_id": component_id,
                "path": relative,
                "sha256": _file_sha256(path),
            }
        )
    body = {
        "schema": "metaclaw.operator-observability-source-manifest/2.0",
        "entries": entries,
    }
    return {**body, "manifest_sha256": _sha256_json(body)}


def _deterministic_results_projection(results: Mapping[str, Any]) -> dict[str, Any]:
    projected = copy.deepcopy(dict(results))
    scaling = projected.get("adjoint_scaling")
    if isinstance(scaling, Mapping):
        normalized_scaling = copy.deepcopy(dict(scaling))
        normalized_rows = []
        for raw in normalized_scaling.get("rows", []):
            row = dict(raw)
            row.pop("median_wall_seconds", None)
            row.pop("descriptive_wall_speed_ratio_exact_over_adjoint", None)
            normalized_rows.append(row)
        normalized_scaling["rows"] = normalized_rows
        projected["adjoint_scaling"] = normalized_scaling
    return projected


def _config_from_identity(
    value: Mapping[str, Any], *, evaluator_signing_key: bytes
) -> OperatorBenchmarkConfig:
    if not isinstance(value, Mapping):
        raise OperatorObservabilityBenchmarkError(
            "benchmark definition must be a mapping"
        )
    normalized = dict(value)
    digest = normalized.pop("benchmark_definition_sha256", None)
    if digest != _sha256_json(normalized):
        raise OperatorObservabilityBenchmarkError(
            "benchmark definition SHA-256 mismatch"
        )
    expected_fields = {
        "schema",
        "development_seeds",
        "evaluation_seeds",
        "grid_sizes",
        "angular_frequencies",
        "perturbation_scales",
        "noise_std_scales",
        "target_pairwise_error",
        "target_familywise_error",
        "confidence_level",
        "monte_carlo_repetitions",
        "maximum_parallel_workers",
        "evaluator_seed",
        "evaluator_key_id",
        "hmac_key_scope",
        "scope",
        "native_solver_evidence",
        "performance_claim_authorized",
    }
    if set(normalized) != expected_fields:
        raise OperatorObservabilityBenchmarkError(
            "benchmark definition fields are invalid"
        )
    if (
        normalized["schema"] != BENCHMARK_SCHEMA
        or normalized["scope"] != "sparse_lossy_2d_te_curl_curl_mechanism_study"
        or normalized["native_solver_evidence"] is not False
        or normalized["performance_claim_authorized"] is not False
        or normalized["hmac_key_scope"] != _hmac_key_scope(evaluator_signing_key)
    ):
        raise OperatorObservabilityBenchmarkError(
            "benchmark definition scope is invalid"
        )
    return OperatorBenchmarkConfig(
        development_seeds=tuple(int(item) for item in normalized["development_seeds"]),
        evaluation_seeds=tuple(int(item) for item in normalized["evaluation_seeds"]),
        grid_sizes=tuple(int(item) for item in normalized["grid_sizes"]),
        angular_frequencies=tuple(
            float(item) for item in normalized["angular_frequencies"]
        ),
        perturbation_scales=tuple(
            float(item) for item in normalized["perturbation_scales"]
        ),
        noise_std_scales=tuple(float(item) for item in normalized["noise_std_scales"]),
        target_pairwise_error=float(normalized["target_pairwise_error"]),
        target_familywise_error=float(normalized["target_familywise_error"]),
        confidence_level=float(normalized["confidence_level"]),
        monte_carlo_repetitions=int(normalized["monte_carlo_repetitions"]),
        maximum_parallel_workers=int(normalized["maximum_parallel_workers"]),
        evaluator_seed=int(normalized["evaluator_seed"]),
        evaluator_key_id=str(normalized["evaluator_key_id"]),
        evaluator_signing_key=evaluator_signing_key,
    )


def _summarize_study(results: Mapping[str, Any]) -> dict[str, Any]:
    risk_rows = results["exact_oracle_risk_ablation"]["rows"]
    joint_rows = results["operator_joint_certificate"]["rows"]
    open_rows = results["bounded_open_world_guard"]["scenarios"]
    grid_rows = results["grid_robustness"]["rows"]
    semantic = results["semantic_self_reference_ablation"]
    return {
        "semantic_self_reference_manual_false_certification_rate": semantic[
            "manual_affine_false_certification_rate"
        ],
        "semantic_reassembly_rejection_rate": semantic["reassembly_rejection_rate"],
        "arbitrary_margin_empirical_target_violation_scale_count": sum(
            row["arbitrary_margin_empirical_target_violation"] for row in risk_rows
        ),
        "operator_joint_certified_family_count_by_scale": [
            {
                "perturbation_scale": row["perturbation_scale"],
                "joint_certified_family_count": row["joint_certified_family_count"],
                "family_count": row["family_count"],
                "certified_family_solve_rate": row["certified_family_solve_rate"],
                "certified_decision_coverage": row["certified_decision_coverage"],
                "certified_false_claims_per_evaluation_trial": row[
                    "certified_false_claims_per_evaluation_trial"
                ],
                "certified_false_claim_rate_per_definitive_claim": row[
                    "certified_false_claim_rate_per_definitive_claim"
                ],
                "diagnostic_classification_error_rate": row[
                    "diagnostic_classification_error_rate"
                ],
            }
            for row in joint_rows
        ],
        "open_world_outcomes": [
            {
                "scenario_id": row["scenario_id"],
                "scenario_class": row["scenario_class"],
                "scenario_role": row["scenario_role"],
                "known_hypothesis_scope": row["known_hypothesis_scope"],
                "remainder_aware_separation_certified_family_count": row[
                    "remainder_aware_separation_certified_family_count"
                ],
                "fully_observable_guard_family_count": row[
                    "fully_observable_guard_family_count"
                ],
                "family_count": row["family_count"],
                "declared_radius_detection_rate": row["declared_radius_detection_rate"],
                "declared_radius_definitive_coverage": row[
                    "declared_radius_definitive_coverage"
                ],
                "declared_radius_false_claims_per_trial": row[
                    "declared_radius_false_claims_per_trial"
                ],
                "clean_false_alarm_rate": row["clean_false_alarm_rate"],
                "clean_false_claims_per_trial": row["clean_false_claims_per_trial"],
                "outside_declared_radius_detection_rate": row[
                    "outside_declared_radius_detection_rate"
                ],
                "outside_declared_radius_definitive_coverage": row[
                    "outside_declared_radius_definitive_coverage"
                ],
                "outside_declared_radius_false_claims_per_trial": row[
                    "outside_declared_radius_false_claims_per_trial"
                ],
                "outside_declared_radius_false_claim_rate_per_definitive_claim": row[
                    "outside_declared_radius_false_claim_rate_per_definitive_claim"
                ],
            }
            for row in open_rows
        ],
        "genuinely_unseen_operator_challenge": {
            "remainder_aware_separation_certified_family_count": sum(
                row["remainder_aware_separation_certified_family_count"]
                for row in open_rows
                if row["scenario_class"].startswith("genuinely_unseen_")
            ),
            "family_count": sum(
                row["family_count"]
                for row in open_rows
                if row["scenario_class"].startswith("genuinely_unseen_")
            ),
            "performance_evaluated_only_after_certificate": True,
        },
        "grid_joint_certification": [
            {
                "grid_size": row["grid_size"],
                "joint_certified_family_count": row["joint_certified_family_count"],
                "family_count": row["family_count"],
                "certified_family_solve_rate": row["certified_family_solve_rate"],
                "certified_decision_coverage": row["certified_decision_coverage"],
                "certified_false_claims_per_evaluation_trial": row[
                    "certified_false_claims_per_evaluation_trial"
                ],
            }
            for row in grid_rows
        ],
        "native_solver_evidence": False,
        "performance_claim_authorized": False,
    }


def run_operator_observability_benchmark(
    config: OperatorBenchmarkConfig = OperatorBenchmarkConfig(),
) -> dict[str, Any]:
    """Run the evaluator-controlled operator/risk/open-world mechanism study."""

    exact_risk = _run_exact_oracle_risk_sweep(config)
    phase = _run_phase_information_ablation(config)
    closed_set = _run_closed_set_unknown_failure(config)
    noise = _run_exact_noise_robustness(config, perturbation_scale=0.08)
    semantic = _run_semantic_self_reference_ablation(config)
    joint = _run_joint_certified_window_sweep(config)
    open_world = _run_open_world_sweep(config)
    precomputed = {}
    for row in joint["rows"]:
        if math.isclose(float(row["perturbation_scale"]), 0.08):
            precomputed[13] = row["families"]
            break
    grid = _run_grid_robustness(
        config,
        perturbation_scale=0.08,
        precomputed_grid_rows=precomputed,
    )
    scaling = _run_adjoint_scaling_ablation()
    results = {
        "exact_oracle_risk_ablation": exact_risk,
        "phase_information_ablation": phase,
        "closed_set_unknown_failure": closed_set,
        "noise_robustness": noise,
        "semantic_self_reference_ablation": semantic,
        "operator_joint_certificate": joint,
        "bounded_open_world_guard": open_world,
        "grid_robustness": grid,
        "adjoint_scaling": scaling,
    }
    body = {
        "schema": REPORT_SCHEMA,
        "benchmark_definition": config.public_identity(),
        "source_manifest": _benchmark_source_manifest(),
        "runtime_manifest": _runtime_manifest(),
        "results": results,
        "summary": _summarize_study(results),
        "deterministic_results_sha256": _sha256_json(
            _deterministic_results_projection(results)
        ),
        "claims": {
            "operator_semantics_checked_against_separately_reassembled_positive_and_negative_samples": True,
            "goal_oriented_model_error_subtracted_from_risk_margin": True,
            "known_fault_mahalanobis_risk_separation_threshold_derived_not_manually_tuned": True,
            "bounded_open_world_detection_only": True,
            "minimum_cost_subset_over_declared_finite_probe_catalog_proven_by_exact_enumeration": True,
            "hmac_reproducible_integrity_only": True,
            "hmac_authenticity_or_nonrepudiation": False,
            "third_party_attestation": False,
            "public_default_reproducibility_key_used": (
                _hmac_key_scope(config.evaluator_signing_key)
                == "public_default_reproducibility_key"
            ),
            "native_solver_evidence": False,
            "maxwell_physics_certified": False,
            "native_scale_acceleration": False,
            "performance_claim_authorized": False,
        },
        "limitations": {
            "model": "synthetic_sparse_lossy_scalar_TE_mechanism",
            "operator_certificate": "assembled_linear_operator_not_Maxwell_proof",
            "floating_point": "residual_bound_without_directed_rounding_interval",
            "attestation": (
                (
                    "public_default_key_HMAC_is_reproducible_integrity_only_not_"
                    "authentication_nonrepudiation_or_independent_attestation"
                )
                if _hmac_key_scope(config.evaluator_signing_key)
                == "public_default_reproducibility_key"
                else (
                    "externally_supplied_shared_key_HMAC_proves_key_possession_"
                    "and_integrity_not_nonrepudiation_or_independent_attestation"
                )
            ),
            "open_world": "declared_bounded_directions_not_universal_OOD",
            "compute": "adjoint_counts_exact_but_wall_timings_descriptive",
            "native_solver": "not_run",
        },
    }
    attestation = _attest(
        body, key_id=config.evaluator_key_id, key=config.evaluator_signing_key
    )
    semantic_report = {**body, "evaluator_attestation": attestation}
    return {
        **semantic_report,
        "report_sha256": _sha256_json(semantic_report),
    }


def replay_operator_observability_benchmark(
    report: Mapping[str, Any], *, trusted_evaluator_keys: Mapping[str, bytes]
) -> dict[str, Any]:
    """Verify provenance and semantically rerun every deterministic result."""

    expected_fields = {
        "schema",
        "benchmark_definition",
        "source_manifest",
        "runtime_manifest",
        "results",
        "summary",
        "deterministic_results_sha256",
        "claims",
        "limitations",
        "evaluator_attestation",
        "report_sha256",
    }
    if not isinstance(report, Mapping) or set(report) != expected_fields:
        raise OperatorObservabilityBenchmarkError("study report fields are invalid")
    if report.get("schema") != REPORT_SCHEMA:
        raise OperatorObservabilityBenchmarkError("study report schema is invalid")
    semantic = dict(report)
    digest = semantic.pop("report_sha256")
    if digest != _sha256_json(semantic):
        raise OperatorObservabilityBenchmarkError("study report SHA-256 mismatch")
    attestation = semantic.get("evaluator_attestation")
    if not isinstance(attestation, Mapping) or set(attestation) != {
        "schema",
        "evaluator_key_id",
        "body_sha256",
        "hmac_sha256",
    }:
        raise OperatorObservabilityBenchmarkError(
            "study evaluator attestation is invalid"
        )
    if attestation.get("schema") != ATTESTATION_SCHEMA:
        raise OperatorObservabilityBenchmarkError(
            "study evaluator attestation schema is invalid"
        )
    key_id = attestation.get("evaluator_key_id")
    if key_id not in trusted_evaluator_keys:
        raise OperatorObservabilityBenchmarkError(
            f"untrusted study evaluator key: {key_id}"
        )
    key = trusted_evaluator_keys[key_id]
    if not isinstance(key, bytes) or len(key) < 32:
        raise OperatorObservabilityBenchmarkError(
            "trusted study evaluator key is invalid"
        )
    body = {
        key_name: item
        for key_name, item in semantic.items()
        if key_name != "evaluator_attestation"
    }
    if attestation.get("body_sha256") != _sha256_json(body):
        raise OperatorObservabilityBenchmarkError(
            "study attestation body SHA-256 mismatch"
        )
    expected_hmac = hmac.new(
        key, _canonical_json_bytes(body), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(str(attestation.get("hmac_sha256")), expected_hmac):
        raise OperatorObservabilityBenchmarkError("study attestation HMAC mismatch")
    if report["source_manifest"] != _benchmark_source_manifest():
        raise OperatorObservabilityBenchmarkError("study source manifest drift")
    if report["runtime_manifest"] != _runtime_manifest():
        raise OperatorObservabilityBenchmarkError("study runtime manifest drift")
    if report["deterministic_results_sha256"] != _sha256_json(
        _deterministic_results_projection(report["results"])
    ):
        raise OperatorObservabilityBenchmarkError(
            "deterministic study-results SHA-256 mismatch"
        )
    config = _config_from_identity(
        report["benchmark_definition"], evaluator_signing_key=key
    )
    recomputed = run_operator_observability_benchmark(config)
    if _canonical_json_bytes(
        _deterministic_results_projection(recomputed["results"])
    ) != _canonical_json_bytes(_deterministic_results_projection(report["results"])):
        raise OperatorObservabilityBenchmarkError(
            "study deterministic semantic replay mismatch"
        )
    if recomputed["summary"] != report["summary"]:
        raise OperatorObservabilityBenchmarkError("study summary replay mismatch")
    return {
        "valid": True,
        "report_sha256": report["report_sha256"],
        "deterministic_results_sha256": report["deterministic_results_sha256"],
        "source_manifest_verified": True,
        "runtime_manifest_verified": True,
        "semantic_replay_verified": True,
        "descriptive_wall_timings_replayed_exactly": False,
        "native_solver_evidence": False,
        "performance_claim_authorized": False,
    }


def write_operator_observability_benchmark(
    output_path: str | Path,
    config: OperatorBenchmarkConfig = OperatorBenchmarkConfig(),
) -> dict[str, Any]:
    """Run and atomically retain the integrated benchmark report."""

    path = Path(output_path)
    if path.suffix.lower() not in {'.yaml', '.yml'}:
        raise ValueError('Current benchmark output requires a YAML path')
    if path.exists():
        raise FileExistsError(path)
    report = run_operator_observability_benchmark(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing report: {path}")
    yaml_io.write_yaml(path, _canonicalize(report), sort_keys=True, max_bytes=64*1024*1024)
    return report
