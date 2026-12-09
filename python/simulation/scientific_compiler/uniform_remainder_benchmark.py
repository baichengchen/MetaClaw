"""Evaluator-controlled study of uniform goal-remainder certificates.

This extension asks a narrow question left open by the operator-observability
study: can a target-weighted Neumann output-moment certificate replace the
very loose global state-norm envelope without accepting an unsupported
operator direction?  The experiment is deliberately limited to finite,
affine-A-only, sparse scalar-TE systems and floating-point residual checks.  It is
not an interval-arithmetic proof, a general nonlinear certificate, a
full-vector Maxwell validation, a native-solver benchmark, or a novelty
claim.

The baseline study is imported read-only.  Reports produced here have their
own versioned schema, source/runtime manifests, deterministic result digest,
HMAC integrity envelope, atomic writer, and full semantic replay.
"""

from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import hmac
import itertools
import math
import os
import platform
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import scipy
from scipy import sparse
from scipy.linalg import block_diag
from scipy.sparse.linalg import spsolve

from metaclaw_core import canonical_yaml as yaml_protocol
from metaclaw_core import yaml_io
from metaclaw_core.canonical_yaml import normalized_yaml_text as canonical_yaml, normalized_yaml_identity as yaml_identity

from . import operator_observability_benchmark as baseline
from .operator_signature_compiler import (
    compile_operator_signature_certificate,
    replay_operator_signature_report,
)
from .uniform_goal_remainder import (
    compile_uniform_goal_remainder,
    replay_uniform_goal_remainder,
)


BENCHMARK_SCHEMA = "metaclaw.uniform-remainder-benchmark/2.0"
REPORT_SCHEMA = "metaclaw.uniform-remainder-study-report/2.0"
INTEGRITY_SCHEMA = "metaclaw.uniform-remainder-study-integrity/2.0"
SOURCE_MANIFEST_SCHEMA = "metaclaw.uniform-remainder-source-manifest/2.0"
RUNTIME_MANIFEST_SCHEMA = "metaclaw.uniform-remainder-runtime-manifest/2.0"
OUTPUT_CHANNEL_BINDING_SCHEMA = "metaclaw.output-channel-binding/2.0"
PUBLIC_DEFAULT_INTEGRITY_KEY = b"metaclaw-uniform-remainder-integrity-key-2026"
METHOD_IDS = ("global_state_neumann", "output_moment_b1", "output_moment_b2")


class UniformRemainderBenchmarkError(ValueError):
    """Raised when the study definition or a retained report is invalid."""


def _key_scope(key: bytes) -> str:
    return (
        "public_default_reproducibility_key"
        if hmac.compare_digest(key, PUBLIC_DEFAULT_INTEGRITY_KEY)
        else "externally_supplied_shared_key"
    )


@dataclass(frozen=True)
class UniformRemainderBenchmarkConfig:
    """Frozen evaluator choices for the extension and robustness sweeps."""

    evaluation_seeds: tuple[int, ...] = (73, 89, 101, 127, 149, 173)
    angular_frequencies: tuple[float, ...] = (0.42, 0.58, 0.74)
    primary_grid_size: int = 13
    primary_direction: str = "unseen_lower_inclusion"
    primary_radius: float = 0.03
    primary_noise_std_scale: float = 1.0
    required_mahalanobis_separation: float = 3.289952714266374
    validation_point_count: int = 121
    robustness_radii: tuple[float, ...] = (0.01, 0.03, 0.05, 0.08)
    robustness_noise_std_scales: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
    robustness_grid_sizes: tuple[int, ...] = (9, 13, 17)
    robustness_directions: tuple[str, ...] = (
        "unseen_lower_inclusion",
        "unseen_upper_inclusion",
    )
    maximum_parallel_workers: int = 6
    evaluator_key_id: str = "metaclaw-uniform-remainder-evaluator-v1"
    evaluator_integrity_key: bytes = PUBLIC_DEFAULT_INTEGRITY_KEY

    def __post_init__(self) -> None:
        if (
            not self.evaluation_seeds
            or any(
                not isinstance(item, int) or isinstance(item, bool) or item < 0
                for item in self.evaluation_seeds
            )
            or len(set(self.evaluation_seeds)) != len(self.evaluation_seeds)
        ):
            raise UniformRemainderBenchmarkError(
                "evaluation_seeds must be unique nonnegative integers"
            )
        if len(self.angular_frequencies) != 3 or any(
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(item)
            or item <= 0
            for item in self.angular_frequencies
        ):
            raise UniformRemainderBenchmarkError(
                "exactly three positive angular frequencies are required"
            )
        if (
            not isinstance(self.primary_grid_size, int)
            or isinstance(self.primary_grid_size, bool)
            or self.primary_grid_size < 5
        ):
            raise UniformRemainderBenchmarkError(
                "primary grid must be an integer of at least five"
            )
        if (
            not isinstance(self.primary_direction, str)
            or self.primary_direction not in baseline.DECLARED_UNKNOWN_IDS
        ):
            raise UniformRemainderBenchmarkError(
                "primary_direction must be an evaluator-declared unknown direction"
            )
        for value, name in (
            (self.primary_radius, "primary_radius"),
            (self.primary_noise_std_scale, "primary_noise_std_scale"),
            (
                self.required_mahalanobis_separation,
                "required_mahalanobis_separation",
            ),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise UniformRemainderBenchmarkError(f"{name} must be positive")
        if (
            not isinstance(self.validation_point_count, int)
            or isinstance(self.validation_point_count, bool)
            or self.validation_point_count < 3
            or self.validation_point_count % 2 == 0
        ):
            raise UniformRemainderBenchmarkError(
                "validation_point_count must be an odd integer of at least three"
            )
        for values, name in (
            (self.robustness_radii, "robustness_radii"),
            (self.robustness_noise_std_scales, "robustness_noise_std_scales"),
        ):
            if not values or any(
                isinstance(item, bool)
                or not isinstance(item, (int, float))
                or not math.isfinite(item)
                or item <= 0
                for item in values
            ):
                raise UniformRemainderBenchmarkError(
                    f"{name} must contain positive finite values"
                )
            if len(set(values)) != len(values):
                raise UniformRemainderBenchmarkError(f"{name} must be unique")
        if not self.robustness_grid_sizes or any(
            not isinstance(item, int) or isinstance(item, bool) or item < 5
            for item in self.robustness_grid_sizes
        ):
            raise UniformRemainderBenchmarkError(
                "robustness_grid_sizes must be integers of at least five"
            )
        if len(set(self.robustness_grid_sizes)) != len(self.robustness_grid_sizes):
            raise UniformRemainderBenchmarkError("robustness_grid_sizes must be unique")
        if not self.robustness_directions or any(
            not isinstance(item, str) or item not in baseline.DECLARED_UNKNOWN_IDS
            for item in self.robustness_directions
        ):
            raise UniformRemainderBenchmarkError(
                "robustness directions must be evaluator-declared unknown directions"
            )
        if len(set(self.robustness_directions)) != len(self.robustness_directions):
            raise UniformRemainderBenchmarkError("robustness_directions must be unique")
        if (
            not isinstance(self.maximum_parallel_workers, int)
            or isinstance(self.maximum_parallel_workers, bool)
            or self.maximum_parallel_workers < 1
        ):
            raise UniformRemainderBenchmarkError(
                "maximum_parallel_workers must be positive"
            )
        if (
            not isinstance(self.evaluator_key_id, str)
            or not self.evaluator_key_id
            or not isinstance(self.evaluator_integrity_key, bytes)
            or len(self.evaluator_integrity_key) < 32
        ):
            raise UniformRemainderBenchmarkError(
                "evaluator integrity identity is invalid"
            )

    def public_identity(self) -> dict[str, Any]:
        body = {
            "schema": BENCHMARK_SCHEMA,
            "evaluation_seeds": list(self.evaluation_seeds),
            "angular_frequencies": list(self.angular_frequencies),
            "primary_grid_size": self.primary_grid_size,
            "primary_direction": self.primary_direction,
            "primary_radius": self.primary_radius,
            "primary_noise_std_scale": self.primary_noise_std_scale,
            "required_mahalanobis_separation": self.required_mahalanobis_separation,
            "validation_point_count": self.validation_point_count,
            "robustness_radii": list(self.robustness_radii),
            "robustness_noise_std_scales": list(self.robustness_noise_std_scales),
            "robustness_grid_sizes": list(self.robustness_grid_sizes),
            "robustness_directions": list(self.robustness_directions),
            "maximum_parallel_workers": self.maximum_parallel_workers,
            "evaluator_key_id": self.evaluator_key_id,
            "hmac_key_scope": _key_scope(self.evaluator_integrity_key),
            "scope": "finite_affine_A_only_sparse_scalar_te_mechanism_extension",
            "native_solver_evidence": False,
            "maxwell_physics_certified": False,
            "performance_claim_authorized": False,
        }
        return {**body, "benchmark_definition_sha256": _sha256_json(body)}


@dataclass
class _ProbePhysics:
    probe_id: str
    problem: Any
    system: Any
    delta_operator: sparse.csc_matrix
    delta_source: np.ndarray
    delta_observation: sparse.csr_matrix
    tangent: np.ndarray | None
    operator_report: dict[str, Any]
    validation_epsilons: np.ndarray
    exact_remainders: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _OutputCovarianceBundle:
    """Covariance plus the ordered semantic identity of every matrix row."""

    matrix: np.ndarray
    channel_ids: tuple[str, ...]
    channel_sources: tuple[str, ...]
    matrix_sha256: str
    row_sha256s: tuple[str, ...]


def _require_operator_only_perturbation(
    perturbation: Any, *, state_dimension: int, output_dimension: int
) -> tuple[sparse.csc_matrix, np.ndarray, sparse.csr_matrix]:
    """Normalize and enforce the extension's explicit ``dA``-only scope."""

    delta_operator = sparse.csc_matrix(perturbation.delta_a, dtype=np.complex128)
    delta_source = np.asarray(perturbation.delta_b, dtype=np.complex128).reshape(-1)
    delta_observation = sparse.csr_matrix(perturbation.delta_c, dtype=np.complex128)
    if (
        delta_operator.shape != (state_dimension, state_dimension)
        or delta_source.shape != (state_dimension,)
        or delta_observation.shape != (output_dimension, state_dimension)
    ):
        raise UniformRemainderBenchmarkError(
            "operator-only perturbation dimensions are invalid"
        )
    if np.any(delta_source != 0) or np.any(delta_observation.data != 0):
        raise UniformRemainderBenchmarkError(
            "uniform-remainder extension supports affine operator-only "
            "directions with exact delta_b=0 and delta_C=0"
        )
    return delta_operator, delta_source, delta_observation


def _canonicalize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _canonicalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, np.generic):
        return _canonicalize(value.item())
    if isinstance(value, float):
        if not math.isfinite(value):
            raise UniformRemainderBenchmarkError(
                "non-finite values cannot be committed"
            )
        return 0.0 if value == 0.0 else float(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise UniformRemainderBenchmarkError(
        f"unsupported canonical value: {type(value).__name__}"
    )


def _canonical_json_bytes(value: Any) -> bytes:
    return canonical_yaml(_canonicalize(value)).encode("utf-8")


def _sha256_json(value: Any) -> str:
    return yaml_identity(_canonicalize(value))[1]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _attest(body: Mapping[str, Any], *, key_id: str, key: bytes) -> dict[str, str]:
    if not key_id or len(key) < 32:
        raise UniformRemainderBenchmarkError("invalid integrity-envelope input")
    return {
        "schema": INTEGRITY_SCHEMA,
        "evaluator_key_id": key_id,
        "body_sha256": _sha256_json(body),
        "hmac_sha256": hmac.new(
            key, _canonical_json_bytes(body), hashlib.sha256
        ).hexdigest(),
    }


def _dense_complex_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(value, dtype="<c16"))
    digest = hashlib.sha256()
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _canonical_csr(value: sparse.spmatrix) -> sparse.csr_matrix:
    matrix = sparse.csr_matrix(value, dtype=np.complex128, copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix


def _sparse_complex_sha256(value: sparse.spmatrix) -> str:
    matrix = _canonical_csr(value)
    digest = hashlib.sha256()
    digest.update(np.asarray(matrix.shape, dtype="<i8").tobytes())
    digest.update(np.asarray(matrix.indptr, dtype="<i8").tobytes())
    digest.update(np.asarray(matrix.indices, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(matrix.data, dtype="<c16").tobytes())
    return digest.hexdigest()


def _sparse_exact_equal(left: sparse.spmatrix, right: sparse.spmatrix) -> bool:
    left_csr = _canonical_csr(left)
    right_csr = _canonical_csr(right)
    return bool(
        left_csr.shape == right_csr.shape
        and np.array_equal(left_csr.indptr, right_csr.indptr)
        and np.array_equal(left_csr.indices, right_csr.indices)
        and np.array_equal(left_csr.data, right_csr.data)
    )


def _ordered_output_channel_ids(problem: Any) -> tuple[str, ...]:
    measurement_count = int(problem.observation.shape[0])
    diagnostic_count = int(problem.diagnostic.shape[0])
    if measurement_count < 1 or diagnostic_count < 1:
        raise UniformRemainderBenchmarkError(
            "output contract requires measurement and diagnostic channels"
        )
    return (
        *(
            f"electric_field.sensor[index={index}]"
            for index in range(measurement_count)
        ),
        *(
            f"nominal_equation_residual.sketch[index={index}]"
            for index in range(diagnostic_count)
        ),
    )


def _observation_channel_rows(
    problem: Any, observation_c: sparse.spmatrix
) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    """Bind actual observation rows to the independently assembled channel order."""

    expected = sparse.vstack(
        (problem.observation, problem.diagnostic @ problem.operator), format="csr"
    )
    actual = _canonical_csr(observation_c)
    if not np.all(np.isfinite(actual.data)) or not _sparse_exact_equal(
        actual, expected
    ):
        raise UniformRemainderBenchmarkError(
            "compiled observation rows do not match the ordered semantic assembly"
        )
    channel_ids = _ordered_output_channel_ids(problem)
    if actual.shape[0] != len(channel_ids):
        raise UniformRemainderBenchmarkError(
            "observation row count disagrees with semantic channel identifiers"
        )
    return (
        channel_ids,
        _sparse_complex_sha256(actual),
        tuple(
            _sparse_complex_sha256(actual.getrow(index))
            for index in range(actual.shape[0])
        ),
    )


def _output_covariance_bundle(
    problem: Any, noise_std_scale: float
) -> _OutputCovarianceBundle:
    """Assemble covariance blocks together with their semantic row identities."""

    measurement = np.asarray(
        baseline.measurement_covariance(problem, noise_std_scale=noise_std_scale),
        dtype=np.complex128,
    )
    diagnostic = np.asarray(
        baseline.diagnostic_covariance(problem, noise_std_scale=noise_std_scale),
        dtype=np.complex128,
    )
    matrix = block_diag(measurement, diagnostic).astype(np.complex128, copy=False)
    channel_ids = _ordered_output_channel_ids(problem)
    channel_sources = (
        *("measurement_covariance" for _ in range(measurement.shape[0])),
        *("diagnostic_covariance" for _ in range(diagnostic.shape[0])),
    )
    if matrix.shape != (len(channel_ids), len(channel_ids)):
        raise UniformRemainderBenchmarkError(
            "covariance blocks disagree with semantic channel identifiers"
        )
    if not np.all(np.isfinite(matrix)):
        raise UniformRemainderBenchmarkError("output covariance is non-finite")
    return _OutputCovarianceBundle(
        matrix=matrix,
        channel_ids=channel_ids,
        channel_sources=channel_sources,
        matrix_sha256=_dense_complex_sha256(matrix),
        row_sha256s=tuple(
            _dense_complex_sha256(matrix[index : index + 1, :])
            for index in range(matrix.shape[0])
        ),
    )


def _bind_output_channels(
    problem: Any,
    observation_c: sparse.spmatrix,
    covariance: _OutputCovarianceBundle,
    *,
    noise_std_scale: float,
) -> dict[str, Any]:
    """Fail closed unless C rows and covariance rows share one exact order."""

    observation_ids, observation_sha256, observation_row_sha256s = (
        _observation_channel_rows(problem, observation_c)
    )
    expected_covariance = _output_covariance_bundle(problem, noise_std_scale)
    actual_matrix = np.asarray(covariance.matrix, dtype=np.complex128)
    if actual_matrix.ndim != 2 or actual_matrix.shape[0] != actual_matrix.shape[1]:
        raise UniformRemainderBenchmarkError(
            "covariance rows do not form a square channel matrix"
        )
    actual_matrix_sha256 = _dense_complex_sha256(actual_matrix)
    actual_row_sha256s = tuple(
        _dense_complex_sha256(actual_matrix[index : index + 1, :])
        for index in range(actual_matrix.shape[0])
    )
    if (
        covariance.channel_ids != expected_covariance.channel_ids
        or covariance.channel_sources != expected_covariance.channel_sources
        or covariance.matrix_sha256 != actual_matrix_sha256
        or covariance.row_sha256s != actual_row_sha256s
        or actual_matrix.shape != expected_covariance.matrix.shape
        or not np.array_equal(actual_matrix, expected_covariance.matrix)
        or actual_matrix_sha256 != expected_covariance.matrix_sha256
        or actual_row_sha256s != expected_covariance.row_sha256s
    ):
        raise UniformRemainderBenchmarkError(
            "covariance rows do not match the ordered semantic channel assembly"
        )
    if observation_ids != covariance.channel_ids:
        raise UniformRemainderBenchmarkError(
            "observation and covariance channel identifiers disagree"
        )
    channels = [
        {
            "position": index,
            "channel_id": channel_id,
            "covariance_source": covariance.channel_sources[index],
            "observation_row_sha256": observation_row_sha256s[index],
            "covariance_row_sha256": actual_row_sha256s[index],
        }
        for index, channel_id in enumerate(observation_ids)
    ]
    body = {
        "schema": OUTPUT_CHANNEL_BINDING_SCHEMA,
        "ordered_channel_ids": list(observation_ids),
        "observation_c_sha256": observation_sha256,
        "covariance_sha256": actual_matrix_sha256,
        "channels": channels,
    }
    return {**body, "binding_sha256": _sha256_json(body)}


def _whitened_norm(value: np.ndarray, covariance: np.ndarray) -> float:
    array = np.asarray(value, dtype=np.complex128).reshape(-1)
    covariance_array = np.asarray(covariance, dtype=np.complex128)
    if covariance_array.shape != (array.size, array.size):
        raise UniformRemainderBenchmarkError("value and covariance dimensions disagree")
    if not np.all(np.isfinite(covariance_array)) or not np.allclose(
        covariance_array,
        covariance_array.conjugate().T,
        rtol=1e-10,
        atol=1e-12,
    ):
        raise UniformRemainderBenchmarkError(
            "output covariance must be finite and Hermitian"
        )
    try:
        factor = np.linalg.cholesky(covariance_array)
    except np.linalg.LinAlgError as exc:
        raise UniformRemainderBenchmarkError(
            "output covariance must be positive definite"
        ) from exc
    result = float(np.linalg.norm(np.linalg.solve(factor, array)))
    if not math.isfinite(result):
        raise UniformRemainderBenchmarkError("whitened norm is non-finite")
    return result


def _certificate_units(channel_ids: Sequence[str]) -> dict[str, Any]:
    output_units = [str(item) for item in channel_ids]
    if not output_units or len(set(output_units)) != len(output_units):
        raise UniformRemainderBenchmarkError(
            "certificate output channel identifiers must be nonempty and unique"
        )
    return {
        "parameter": "dimensionless_fault_amplitude",
        "state": "normalized_scalar_te_field",
        "residual": "normalized_operator_residual",
        "outputs": output_units,
        "covariance_outputs": list(output_units),
    }


def _validation_grid(radius: float, count: int) -> np.ndarray:
    nonnegative = np.linspace(0.0, radius, count // 2 + 1, dtype=np.float64)
    return np.concatenate((-nonnegative[:0:-1], nonnegative))


def _non_affine_stress_case() -> dict[str, Any]:
    """Declare a quadratic operator path as unsupported without executing it."""

    return {
        "scenario_id": "quadratic_operator_path",
        "requested_family": "quadratic: A(epsilon)=A0+epsilon*D+epsilon^2*E",
        "compiler_supported_family": "A(epsilon)=A0+epsilon*D",
        "terminal": "not_attempted_unsupported_non_affine_family",
        "evaluation_executed": False,
        "certificate_emitted": False,
        "reason": (
            "the output-moment derivation requires the supplied affine path; "
            "silently dropping the quadratic term would invalidate the bound"
        ),
    }


def _compile_probe_physics(
    config: UniformRemainderBenchmarkConfig,
    *,
    seed: int,
    grid_size: int,
    angular_frequency: float,
    probe_id: str,
    direction: str,
    radius: float,
) -> _ProbePhysics:
    """Compile the pre-existing semantic/operator gate and validation oracle."""

    problem = baseline.build_sparse_te_problem(
        seed=seed,
        grid_size=grid_size,
        angular_frequency=angular_frequency,
    )
    epsilons = tuple(radius * factor for factor in (0.25, 0.5, 1.0))
    system, perturbations = baseline._operator_compiler_inputs(
        problem,
        fault_ids=(direction,),
        reassembly_epsilons=epsilons,
        include_diagnostic=True,
    )
    perturbation = perturbations[0]
    delta_operator, delta_source, delta_observation = (
        _require_operator_only_perturbation(
            perturbation,
            state_dimension=system.operator_a.shape[0],
            output_dimension=system.observation_c.shape[0],
        )
    )
    operator_report = compile_operator_signature_certificate(
        system,
        perturbations,
        epsilons=epsilons,
        maximum_relative_remainder=0.05,
        maximum_neumann_ratio=0.8,
        minimum_empirical_order=1.8,
        maximum_condition_number=1e12,
        solve_residual_tolerance=1e-10,
        direct_adjoint_tolerance=1e-9,
        maximum_exact_norm_dimension=512,
        require_reassembly_evidence=True,
        maximum_reassembly_derivative_relative_error=0.02,
        maximum_reassembly_derivative_consistency=0.10,
        evaluator_key_id=config.evaluator_key_id,
        evaluator_signing_key=config.evaluator_integrity_key,
    )
    replay_operator_signature_report(
        operator_report,
        trusted_evaluator_keys={
            config.evaluator_key_id: config.evaluator_integrity_key
        },
    )
    validation_epsilons = _validation_grid(radius, config.validation_point_count)
    if operator_report["terminal"] != "certified":
        return _ProbePhysics(
            probe_id=probe_id,
            problem=problem,
            system=system,
            delta_operator=delta_operator,
            delta_source=delta_source,
            delta_observation=delta_observation,
            tangent=None,
            operator_report=operator_report,
            validation_epsilons=validation_epsilons,
            exact_remainders=(),
        )

    signature = baseline._signature_item(operator_report, direction)
    tangent = baseline._decode_complex_pairs(signature["output_signature_dy"])
    if tangent.shape != (system.observation_c.shape[0],):
        raise UniformRemainderBenchmarkError(
            "operator tangent has the wrong output dimension"
        )
    nominal_field = np.asarray(
        spsolve(system.operator_a, system.source_b), dtype=np.complex128
    ).reshape(-1)
    nominal_output = np.asarray(
        system.observation_c @ nominal_field, dtype=np.complex128
    ).reshape(-1)
    exact_remainders: list[np.ndarray] = []
    for epsilon in validation_epsilons:
        perturbed_operator, perturbed_source, perturbed_observation = (
            baseline.reassemble_semantic_fault_system(
                problem, direction, float(epsilon)
            )
        )
        augmented_observation = sparse.vstack(
            (
                perturbed_observation,
                problem.diagnostic @ problem.operator,
            ),
            format="csr",
        )
        perturbed_field = np.asarray(
            spsolve(perturbed_operator, perturbed_source), dtype=np.complex128
        ).reshape(-1)
        perturbed_output = np.asarray(
            augmented_observation @ perturbed_field, dtype=np.complex128
        ).reshape(-1)
        remainder = perturbed_output - nominal_output - float(epsilon) * tangent
        if remainder.shape != tangent.shape or not np.all(np.isfinite(remainder)):
            raise UniformRemainderBenchmarkError(
                "signed interval validation produced an invalid remainder"
            )
        exact_remainders.append(remainder)
    return _ProbePhysics(
        probe_id=probe_id,
        problem=problem,
        system=system,
        delta_operator=delta_operator,
        delta_source=delta_source,
        delta_observation=delta_observation,
        tangent=tangent,
        operator_report=operator_report,
        validation_epsilons=validation_epsilons,
        exact_remainders=tuple(exact_remainders),
    )


def _global_whitened_bound(
    physics: _ProbePhysics,
    covariance: np.ndarray,
    *,
    direction: str,
    radius: float,
) -> float:
    signature = baseline._signature_item(physics.operator_report, direction)
    return baseline._whitened_remainder_bound(
        physics.system,
        signature,
        covariance,
        epsilon=radius,
        symmetric_parameter_domain=True,
    )


def _compile_output_moment_bound(
    config: UniformRemainderBenchmarkConfig,
    physics: _ProbePhysics,
    covariance: np.ndarray,
    channel_binding: Mapping[str, Any],
    *,
    radius: float,
    moment_order: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    channel_ids = channel_binding.get("ordered_channel_ids")
    if not isinstance(channel_ids, list) or len(channel_ids) != (
        physics.system.observation_c.shape[0]
    ):
        raise UniformRemainderBenchmarkError(
            "bound compiler received an invalid output-channel binding"
        )
    units = _certificate_units(channel_ids)
    report = compile_uniform_goal_remainder(
        physics.system.operator_a,
        physics.system.source_b,
        physics.system.observation_c,
        physics.delta_operator,
        physics.delta_source,
        physics.delta_observation,
        covariance,
        radius=radius,
        m=moment_order,
        units=units,
        evaluator_key_id=config.evaluator_key_id,
        evaluator_integrity_key=config.evaluator_integrity_key,
        validation_epsilons=(),
        maximum_condition_number=1e12,
        solve_residual_tolerance=1e-10,
        maximum_dimension=512,
    )
    replay_uniform_goal_remainder(
        report,
        trusted_integrity_keys={
            config.evaluator_key_id: config.evaluator_integrity_key
        },
    )
    certificate = report.get("certificate")
    if not isinstance(certificate, Mapping):
        if report.get("terminal") == "certified":
            raise UniformRemainderBenchmarkError(
                "certified uniform-remainder report lacks a certificate mapping"
            )
        certificate = {}
    bound = certificate.get("uniform_whitened_l2_remainder_bound")
    certified = (
        report.get("terminal") == "certified"
        and certificate.get("admissible") is True
        and certificate.get("symmetric_parameter_domain") is True
        and isinstance(bound, (int, float))
        and math.isfinite(float(bound))
        and float(bound) >= 0
    )
    projection = {
        "method_id": f"output_moment_b{moment_order}",
        "publication_safe_name": ("target-weighted Neumann output-moment certificate"),
        "moment_order": moment_order,
        "terminal": report.get("terminal"),
        "certified": certified,
        "uniform_whitened_l2_remainder_bound": (float(bound) if certified else None),
        "kernel_report_sha256": report.get("report_sha256"),
        "kernel_report_semantically_replayed": True,
        "output_channel_contract": units,
        "output_channel_contract_sha256": _sha256_json(units),
        "output_channel_binding_sha256": channel_binding.get("binding_sha256"),
        "symmetric_affine_interval": bool(
            certificate.get("symmetric_parameter_domain")
        ),
        "neumann": copy.deepcopy(certificate.get("neumann")),
        "coefficient_terms": copy.deepcopy(certificate.get("coefficient_terms")),
        "tail": copy.deepcopy(certificate.get("tail")),
        "conditional_scope": (
            "supplied affine A-only path with exact delta_b=delta_C=0, "
            "supplied covariance, and "
            "finite-dimensional floating-point direct solves"
        ),
    }
    return report, projection


def _validate_bounds(
    physics: _ProbePhysics,
    covariance: np.ndarray,
    methods: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    actual = [
        _whitened_norm(remainder, covariance) for remainder in physics.exact_remainders
    ]
    if not actual:
        raise UniformRemainderBenchmarkError(
            "certified operator probe lacks interval validation results"
        )
    maximum_index = int(np.argmax(np.asarray(actual)))
    maximum_actual = float(actual[maximum_index])
    method_rows: dict[str, Any] = {}
    for method_id, method in methods.items():
        bound = method.get("uniform_whitened_l2_remainder_bound")
        certified = method.get("certified") is True and bound is not None
        coverage = bool(certified and maximum_actual <= float(bound))
        method_rows[method_id] = {
            "certificate_available": certified,
            "all_fixed_points_covered": coverage,
            "covered_point_count": (
                sum(item <= float(bound) for item in actual) if certified else 0
            ),
            "point_count": len(actual),
            "comparison": (
                "direct_float_validation_remainder_le_certified_upper_bound_"
                "without_added_validation_slack"
            ),
            "effectivity_bound_over_maximum_observed_remainder": (
                None
                if not certified or maximum_actual <= np.finfo(float).tiny
                else float(bound) / maximum_actual
            ),
        }
    return {
        "role": "fixed_grid_validation_only_not_certificate_construction",
        "assembly_path": (
            "semantic reassembly at each fixed point, separate from the "
            "declared first-order perturbation payload"
        ),
        "failure_ancestry": (
            "the reassembly function and benchmark share one repository and "
            "process; this is not third-party or disjoint-implementation evidence"
        ),
        "point_count": len(actual),
        "signed_interval_endpoints": [
            float(physics.validation_epsilons[0]),
            float(physics.validation_epsilons[-1]),
        ],
        "maximum_observed_whitened_l2_remainder": maximum_actual,
        "epsilon_at_maximum_observed_remainder": float(
            physics.validation_epsilons[maximum_index]
        ),
        "methods": method_rows,
    }


def _evaluate_probe(
    config: UniformRemainderBenchmarkConfig,
    physics: _ProbePhysics,
    *,
    direction: str,
    radius: float,
    noise_std_scale: float,
) -> dict[str, Any]:
    covariance_bundle = _output_covariance_bundle(physics.problem, noise_std_scale)
    channel_binding = _bind_output_channels(
        physics.problem,
        physics.system.observation_c,
        covariance_bundle,
        noise_std_scale=noise_std_scale,
    )
    channel_contract = _certificate_units(channel_binding["ordered_channel_ids"])
    covariance = covariance_bundle.matrix
    base = {
        "probe_id": physics.probe_id,
        "angular_frequency": physics.problem.angular_frequency,
        "operator_terminal": physics.operator_report["terminal"],
        "operator_report_sha256": physics.operator_report["report_sha256"],
        "operator_certificate_required": True,
        "operator_report_semantically_replayed": True,
        "output_channel_contract": channel_contract,
        "output_channel_contract_sha256": _sha256_json(channel_contract),
        "output_channel_binding": channel_binding,
        "output_channel_binding_sha256": channel_binding["binding_sha256"],
    }
    if physics.operator_report["terminal"] != "certified":
        return {
            **base,
            "tangent_whitened_l2_at_radius": None,
            "methods": {
                method_id: {
                    "method_id": method_id,
                    "terminal": "not_compiled",
                    "certified": False,
                    "uniform_whitened_l2_remainder_bound": None,
                    "reason": "operator_signature_certificate_failed_closed",
                }
                for method_id in METHOD_IDS
            },
            "interval_validation": None,
        }
    if physics.tangent is None:
        raise UniformRemainderBenchmarkError(
            "certified operator probe lacks its tangent"
        )
    old_bound = _global_whitened_bound(
        physics,
        covariance,
        direction=direction,
        radius=radius,
    )
    methods: dict[str, dict[str, Any]] = {
        "global_state_neumann": {
            "method_id": "global_state_neumann",
            "publication_safe_name": "global state-norm Neumann envelope",
            "terminal": "certified",
            "certified": True,
            "uniform_whitened_l2_remainder_bound": old_bound,
            "symmetric_affine_interval": True,
            "source": "existing operator-signature global bound",
        }
    }
    for moment_order in (1, 2):
        _, projection = _compile_output_moment_bound(
            config,
            physics,
            covariance,
            channel_binding,
            radius=radius,
            moment_order=moment_order,
        )
        methods[projection["method_id"]] = projection
    validation = _validate_bounds(physics, covariance, methods)
    return {
        **base,
        "tangent_whitened_l2_at_radius": _whitened_norm(
            radius * physics.tangent, covariance
        ),
        "methods": methods,
        "interval_validation": validation,
    }


def _exact_minimum_cost_subset(
    probes: Sequence[Mapping[str, Any]],
    *,
    method_id: str,
    required_separation: float,
) -> dict[str, Any]:
    """Enumerate all non-empty subsets of the declared three-probe catalog."""

    ordered = sorted(probes, key=lambda item: str(item["probe_id"]))
    if len(ordered) != 3:
        raise UniformRemainderBenchmarkError(
            "the exact selection study requires three probes"
        )
    rows: list[dict[str, Any]] = []
    required_separation_upper = float(
        np.nextafter(float(required_separation), math.inf)
    )
    for count in range(1, len(ordered) + 1):
        for subset in itertools.combinations(ordered, count):
            probe_ids = [str(item["probe_id"]) for item in subset]
            eligible = all(
                item["methods"][method_id].get("certified") is True
                and item.get("tangent_whitened_l2_at_radius") is not None
                for item in subset
            )
            if eligible:
                tangent_components = [
                    float(item["tangent_whitened_l2_at_radius"]) for item in subset
                ]
                remainder_components = [
                    float(
                        item["methods"][method_id][
                            "uniform_whitened_l2_remainder_bound"
                        ]
                    )
                    for item in subset
                ]
                tangent_norm = math.sqrt(
                    sum(component**2 for component in tangent_components)
                )
                remainder_bound = math.sqrt(
                    sum(component**2 for component in remainder_components)
                )
                tangent_lower_squared = 0.0
                for component in tangent_components:
                    component_lower = max(
                        0.0, float(np.nextafter(component, -math.inf))
                    )
                    square_lower = float(
                        np.nextafter(component_lower * component_lower, -math.inf)
                    )
                    tangent_lower_squared = max(
                        0.0,
                        float(
                            np.nextafter(
                                tangent_lower_squared + square_lower,
                                -math.inf,
                            )
                        ),
                    )
                tangent_norm_lower = max(
                    0.0,
                    float(np.nextafter(math.sqrt(tangent_lower_squared), -math.inf)),
                )
                remainder_upper_squared = 0.0
                for component in remainder_components:
                    component_upper = float(np.nextafter(component, math.inf))
                    square_upper = float(
                        np.nextafter(component_upper * component_upper, math.inf)
                    )
                    remainder_upper_squared = float(
                        np.nextafter(remainder_upper_squared + square_upper, math.inf)
                    )
                remainder_bound_upper = float(
                    np.nextafter(math.sqrt(remainder_upper_squared), math.inf)
                )
                robust_margin = float(
                    np.nextafter(
                        tangent_norm_lower - remainder_bound_upper,
                        -math.inf,
                    )
                )
                gate_passed = robust_margin >= required_separation_upper
            else:
                tangent_norm = None
                remainder_bound = None
                tangent_norm_lower = None
                remainder_bound_upper = None
                robust_margin = None
                gate_passed = False
            rows.append(
                {
                    "probe_ids": probe_ids,
                    "total_cost": float(count),
                    "eligible": eligible,
                    "joint_tangent_whitened_l2": tangent_norm,
                    "joint_tangent_whitened_l2_lower_rounding_guard": (
                        tangent_norm_lower
                    ),
                    "joint_uniform_remainder_bound": remainder_bound,
                    "joint_uniform_remainder_bound_upper_rounding_guard": (
                        remainder_bound_upper
                    ),
                    "remainder_subtracted_separation_lower_rounding_guard": (
                        robust_margin
                    ),
                    "remainder_subtracted_separation": robust_margin,
                    "required_mahalanobis_separation": required_separation,
                    "required_mahalanobis_separation_upper_rounding_guard": (
                        required_separation_upper
                    ),
                    "floating_point_separation_gate_passed": gate_passed,
                }
            )
    feasible_rows = [
        item for item in rows if item["floating_point_separation_gate_passed"]
    ]
    minimum_cost = (
        min(float(item["total_cost"]) for item in feasible_rows)
        if feasible_rows
        else None
    )
    co_minimal = (
        sorted(
            [
                item["probe_ids"]
                for item in feasible_rows
                if float(item["total_cost"]) == minimum_cost
            ]
        )
        if minimum_cost is not None
        else []
    )
    return {
        "method_id": method_id,
        "terminal": (
            "floating_point_separation_gate_passed"
            if co_minimal
            else "insufficient_floating_point_separation"
        ),
        "floating_point_separation_gate_passed": bool(co_minimal),
        "selected_probe_ids": co_minimal[0] if co_minimal else [],
        "co_minimal_probe_subsets": co_minimal,
        "minimum_total_cost": minimum_cost,
        "declared_probe_catalog_size": len(ordered),
        "enumerated_nonempty_subset_count": len(rows),
        "proof_scope": (
            "exact enumeration over the declared finite three-probe catalog "
            "conditional on stored floating-point feasibility inputs; subsets "
            "containing uncertified probes are ineligible"
        ),
        "amplitude_scope": (
            "separation is evaluated at the signed endpoints |epsilon|=radius; "
            "no detection claim is made at epsilon=0 or every interior amplitude"
        ),
        "floating_point_decision_guard": (
            "signal norm rounded downward, combined remainder rounded upward, "
            "and required threshold rounded upward with numpy.nextafter"
        ),
        "subsets": rows,
    }


def _evaluate_family(
    config: UniformRemainderBenchmarkConfig,
    physics: Sequence[_ProbePhysics],
    *,
    seed: int,
    grid_size: int,
    direction: str,
    radius: float,
    noise_std_scale: float,
) -> dict[str, Any]:
    probes = [
        _evaluate_probe(
            config,
            item,
            direction=direction,
            radius=radius,
            noise_std_scale=noise_std_scale,
        )
        for item in physics
    ]
    return {
        "seed": seed,
        "grid_size": grid_size,
        "direction": direction,
        "radius": radius,
        "noise_std_scale": noise_std_scale,
        "operator_certified_probe_count": sum(
            item["operator_terminal"] == "certified" for item in probes
        ),
        "probe_count": len(probes),
        "probes": probes,
        "minimum_cost_selection": {
            method_id: _exact_minimum_cost_subset(
                probes,
                method_id=method_id,
                required_separation=config.required_mahalanobis_separation,
            )
            for method_id in METHOD_IDS
        },
    }


def _scenario_specs(
    config: UniformRemainderBenchmarkConfig,
) -> tuple[dict[str, Any], ...]:
    specs: list[dict[str, Any]] = [
        {
            "scenario_id": "primary",
            "axis": "primary",
            "axis_value": "fixed",
            "grid_size": config.primary_grid_size,
            "direction": config.primary_direction,
            "radius": config.primary_radius,
            "noise_std_scale": config.primary_noise_std_scale,
        }
    ]
    specs.extend(
        {
            "scenario_id": f"radius-{radius:.12g}",
            "axis": "radius",
            "axis_value": radius,
            "grid_size": config.primary_grid_size,
            "direction": config.primary_direction,
            "radius": radius,
            "noise_std_scale": config.primary_noise_std_scale,
        }
        for radius in config.robustness_radii
    )
    specs.extend(
        {
            "scenario_id": f"noise-{noise:.12g}",
            "axis": "noise",
            "axis_value": noise,
            "grid_size": config.primary_grid_size,
            "direction": config.primary_direction,
            "radius": config.primary_radius,
            "noise_std_scale": noise,
        }
        for noise in config.robustness_noise_std_scales
    )
    specs.extend(
        {
            "scenario_id": f"grid-{grid_size}",
            "axis": "grid",
            "axis_value": grid_size,
            "grid_size": grid_size,
            "direction": config.primary_direction,
            "radius": config.primary_radius,
            "noise_std_scale": config.primary_noise_std_scale,
        }
        for grid_size in config.robustness_grid_sizes
    )
    specs.extend(
        {
            "scenario_id": f"direction-{direction}",
            "axis": "direction",
            "axis_value": direction,
            "grid_size": config.primary_grid_size,
            "direction": direction,
            "radius": config.primary_radius,
            "noise_std_scale": config.primary_noise_std_scale,
        }
        for direction in config.robustness_directions
    )
    scenario_ids = [str(item["scenario_id"]) for item in specs]
    if len(set(scenario_ids)) != len(scenario_ids):
        raise UniformRemainderBenchmarkError("robustness scenario IDs collide")
    return tuple(specs)


def _run_seed_scenarios(
    config: UniformRemainderBenchmarkConfig,
    seed: int,
    specs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    physics_cache: dict[tuple[int, str, float], tuple[_ProbePhysics, ...]] = {}
    evaluation_cache: dict[tuple[int, str, float, float], dict[str, Any]] = {}
    scenarios: dict[str, dict[str, Any]] = {}
    for spec in specs:
        grid_size = int(spec["grid_size"])
        direction = str(spec["direction"])
        radius = float(spec["radius"])
        noise_std_scale = float(spec["noise_std_scale"])
        physics_key = (grid_size, direction, radius)
        if physics_key not in physics_cache:
            physics_cache[physics_key] = tuple(
                _compile_probe_physics(
                    config,
                    seed=seed,
                    grid_size=grid_size,
                    angular_frequency=float(frequency),
                    probe_id=f"frequency-{index}",
                    direction=direction,
                    radius=radius,
                )
                for index, frequency in enumerate(config.angular_frequencies)
            )
        evaluation_key = (*physics_key, noise_std_scale)
        if evaluation_key not in evaluation_cache:
            evaluation_cache[evaluation_key] = _evaluate_family(
                config,
                physics_cache[physics_key],
                seed=seed,
                grid_size=grid_size,
                direction=direction,
                radius=radius,
                noise_std_scale=noise_std_scale,
            )
        scenarios[str(spec["scenario_id"])] = copy.deepcopy(
            evaluation_cache[evaluation_key]
        )
    return {"seed": seed, "scenarios": scenarios}


def _aggregate_scenario(
    spec: Mapping[str, Any], family_rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    if not family_rows:
        raise UniformRemainderBenchmarkError(
            "scenario aggregation requires at least one family"
        )
    methods: dict[str, Any] = {}
    for method_id in METHOD_IDS:
        certified_probe_count = 0
        covered_probe_count = 0
        effectivities: list[float] = []
        robust_family_count = 0
        minimum_costs: list[float] = []
        for family in family_rows:
            selection = family["minimum_cost_selection"][method_id]
            robust_family_count += int(
                selection["floating_point_separation_gate_passed"]
            )
            if selection["minimum_total_cost"] is not None:
                minimum_costs.append(float(selection["minimum_total_cost"]))
            for probe in family["probes"]:
                method = probe["methods"][method_id]
                if method.get("certified") is not True:
                    continue
                certified_probe_count += 1
                validation = probe["interval_validation"]["methods"][method_id]
                covered_probe_count += int(validation["all_fixed_points_covered"])
                effectivity = validation[
                    "effectivity_bound_over_maximum_observed_remainder"
                ]
                if effectivity is not None:
                    effectivities.append(float(effectivity))
        methods[method_id] = {
            "certified_probe_count": certified_probe_count,
            "operator_eligible_probe_count": sum(
                int(probe["operator_terminal"] == "certified")
                for family in family_rows
                for probe in family["probes"]
            ),
            "signed_interval_validation_covered_probe_count": covered_probe_count,
            "signed_interval_validation_coverage_rate": (
                None
                if certified_probe_count == 0
                else covered_probe_count / certified_probe_count
            ),
            "median_effectivity": (
                None if not effectivities else float(np.median(effectivities))
            ),
            "maximum_effectivity": (None if not effectivities else max(effectivities)),
            "floating_point_separation_gate_passed_family_count": (robust_family_count),
            "family_count": len(family_rows),
            "minimum_costs_for_floating_point_gate_passed_families": (minimum_costs),
        }
    return {
        "scenario_id": spec["scenario_id"],
        "axis": spec["axis"],
        "axis_value": spec["axis_value"],
        "grid_size": spec["grid_size"],
        "direction": spec["direction"],
        "radius": spec["radius"],
        "noise_std_scale": spec["noise_std_scale"],
        "family_count": len(family_rows),
        "all_three_operator_probes_certified_family_count": sum(
            int(family["operator_certified_probe_count"] == family["probe_count"])
            for family in family_rows
        ),
        "methods": methods,
        "families": list(family_rows),
    }


def _run_experiment_matrix(
    config: UniformRemainderBenchmarkConfig,
) -> dict[str, Any]:
    specs = _scenario_specs(config)
    maximum_workers = min(config.maximum_parallel_workers, len(config.evaluation_seeds))
    if maximum_workers == 1:
        seed_rows = [
            _run_seed_scenarios(config, seed, specs) for seed in config.evaluation_seeds
        ]
    else:
        with ProcessPoolExecutor(max_workers=maximum_workers) as executor:
            futures = [
                executor.submit(_run_seed_scenarios, config, seed, specs)
                for seed in config.evaluation_seeds
            ]
            seed_rows = [future.result() for future in futures]
    seed_rows.sort(key=lambda item: int(item["seed"]))
    aggregated = {
        str(spec["scenario_id"]): _aggregate_scenario(
            spec,
            [row["scenarios"][str(spec["scenario_id"])] for row in seed_rows],
        )
        for spec in specs
    }
    return {
        "primary": aggregated["primary"],
        "robustness": {
            axis: [
                aggregated[str(spec["scenario_id"])]
                for spec in specs
                if spec["axis"] == axis
            ]
            for axis in ("radius", "noise", "grid", "direction")
        },
        "stress_cases": {"non_affine": _non_affine_stress_case()},
        "experimental_contract": {
            "robustness_design": "one_factor_at_a_time",
            "joint_interactions_evaluated": False,
            "validation_grid_role": "validation_only_not_certificate_construction",
            "validation_points_per_signed_interval": (config.validation_point_count),
            "probe_costs": {
                f"frequency-{index}": 1.0
                for index in range(len(config.angular_frequencies))
            },
            "cross_probe_covariance": (
                "block diagonal across separately solved frequency probes; "
                "this is an evaluator declaration, not an estimated fact"
            ),
            "selection_proof": (
                "exact enumeration of all seven non-empty subsets of the "
                "declared three-probe catalog"
            ),
        },
    }


def _numeric_build_identity(module: Any) -> dict[str, Any]:
    configuration = getattr(getattr(module, "__config__", None), "CONFIG", {})
    if not isinstance(configuration, Mapping):
        configuration = {}
    dependencies = configuration.get("Build Dependencies", {})
    return {
        "version": str(module.__version__),
        "linear_algebra": {
            name: {
                key: value[key]
                for key in ("name", "version", "found")
                if isinstance(value := dependencies.get(name), Mapping) and key in value
            }
            for name in ("blas", "lapack")
        },
    }


def _runtime_manifest() -> dict[str, Any]:
    body = {
        "schema": RUNTIME_MANIFEST_SCHEMA,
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
        "sparse_solver": "scipy.sparse.linalg.spsolve/superlu",
        "float64": {
            "mantissa_bits": int(np.finfo(np.float64).nmant),
            "epsilon": float(np.finfo(np.float64).eps),
        },
        "canonical_yaml_sha256": _file_sha256(Path(yaml_protocol.__file__).resolve()),
    }
    return {**body, "runtime_manifest_sha256": _sha256_json(body)}


def _source_manifest() -> dict[str, Any]:
    from . import operator_signature_compiler, uniform_goal_remainder

    root = Path(__file__).resolve().parents[3]
    paths = {
        "canonical_yaml": Path(yaml_protocol.__file__).resolve(),
        "yaml_io": Path(yaml_io.__file__).resolve(),
        "operator_observability_benchmark": Path(baseline.__file__).resolve(),
        "operator_signature_compiler": Path(
            operator_signature_compiler.__file__
        ).resolve(),
        "uniform_goal_remainder": Path(uniform_goal_remainder.__file__).resolve(),
        "uniform_remainder_benchmark": Path(__file__).resolve(),
    }
    entries = []
    for component_id, path in sorted(paths.items()):
        try:
            relative_path = path.relative_to(root).as_posix()
        except ValueError:
            relative_path = path.name
        entries.append(
            {
                "component_id": component_id,
                "path": relative_path,
                "sha256": _file_sha256(path),
            }
        )
    body = {"schema": SOURCE_MANIFEST_SCHEMA, "entries": entries}
    return {**body, "manifest_sha256": _sha256_json(body)}


def _summarize_results(results: Mapping[str, Any]) -> dict[str, Any]:
    primary = results["primary"]
    methods = primary["methods"]
    return {
        "primary_problem": {
            "direction": primary["direction"],
            "radius": primary["radius"],
            "noise_std_scale": primary["noise_std_scale"],
            "grid_size": primary["grid_size"],
            "family_count": primary["family_count"],
        },
        "primary_method_outcomes": {
            method_id: {
                "certified_probe_count": methods[method_id]["certified_probe_count"],
                "signed_interval_validation_coverage_rate": methods[method_id][
                    "signed_interval_validation_coverage_rate"
                ],
                "median_effectivity": methods[method_id]["median_effectivity"],
                "floating_point_separation_gate_passed_family_count": methods[
                    method_id
                ]["floating_point_separation_gate_passed_family_count"],
                "family_count": methods[method_id]["family_count"],
            }
            for method_id in METHOD_IDS
        },
        "robustness_floating_point_gate_pass_counts": {
            axis: [
                {
                    "axis_value": row["axis_value"],
                    "methods": {
                        method_id: row["methods"][method_id][
                            "floating_point_separation_gate_passed_family_count"
                        ]
                        for method_id in METHOD_IDS
                    },
                    "family_count": row["family_count"],
                }
                for row in results["robustness"][axis]
            ]
            for axis in ("radius", "noise", "grid", "direction")
        },
        "non_affine_stress_terminal": results["stress_cases"]["non_affine"]["terminal"],
        "native_solver_evidence": False,
        "maxwell_physics_certified": False,
        "performance_claim_authorized": False,
    }


def _config_from_identity(
    value: Mapping[str, Any], *, evaluator_integrity_key: bytes
) -> UniformRemainderBenchmarkConfig:
    if not isinstance(value, Mapping):
        raise UniformRemainderBenchmarkError("benchmark definition must be a mapping")
    normalized = dict(value)
    digest = normalized.pop("benchmark_definition_sha256", None)
    if digest != _sha256_json(normalized):
        raise UniformRemainderBenchmarkError("benchmark definition SHA-256 mismatch")
    expected = {
        "schema",
        "evaluation_seeds",
        "angular_frequencies",
        "primary_grid_size",
        "primary_direction",
        "primary_radius",
        "primary_noise_std_scale",
        "required_mahalanobis_separation",
        "validation_point_count",
        "robustness_radii",
        "robustness_noise_std_scales",
        "robustness_grid_sizes",
        "robustness_directions",
        "maximum_parallel_workers",
        "evaluator_key_id",
        "hmac_key_scope",
        "scope",
        "native_solver_evidence",
        "maxwell_physics_certified",
        "performance_claim_authorized",
    }
    if set(normalized) != expected:
        raise UniformRemainderBenchmarkError("benchmark definition fields are invalid")
    if (
        normalized["schema"] != BENCHMARK_SCHEMA
        or normalized["scope"]
        != "finite_affine_A_only_sparse_scalar_te_mechanism_extension"
        or normalized["native_solver_evidence"] is not False
        or normalized["maxwell_physics_certified"] is not False
        or normalized["performance_claim_authorized"] is not False
        or normalized["hmac_key_scope"] != _key_scope(evaluator_integrity_key)
    ):
        raise UniformRemainderBenchmarkError("benchmark definition scope is invalid")
    return UniformRemainderBenchmarkConfig(
        evaluation_seeds=tuple(int(item) for item in normalized["evaluation_seeds"]),
        angular_frequencies=tuple(
            float(item) for item in normalized["angular_frequencies"]
        ),
        primary_grid_size=int(normalized["primary_grid_size"]),
        primary_direction=str(normalized["primary_direction"]),
        primary_radius=float(normalized["primary_radius"]),
        primary_noise_std_scale=float(normalized["primary_noise_std_scale"]),
        required_mahalanobis_separation=float(
            normalized["required_mahalanobis_separation"]
        ),
        validation_point_count=int(normalized["validation_point_count"]),
        robustness_radii=tuple(float(item) for item in normalized["robustness_radii"]),
        robustness_noise_std_scales=tuple(
            float(item) for item in normalized["robustness_noise_std_scales"]
        ),
        robustness_grid_sizes=tuple(
            int(item) for item in normalized["robustness_grid_sizes"]
        ),
        robustness_directions=tuple(
            str(item) for item in normalized["robustness_directions"]
        ),
        maximum_parallel_workers=int(normalized["maximum_parallel_workers"]),
        evaluator_key_id=str(normalized["evaluator_key_id"]),
        evaluator_integrity_key=evaluator_integrity_key,
    )


def run_uniform_remainder_benchmark(
    config: UniformRemainderBenchmarkConfig = UniformRemainderBenchmarkConfig(),
) -> dict[str, Any]:
    """Run the fixed primary experiment and declared one-factor robustness suite."""

    source_manifest = _source_manifest()
    runtime_manifest = _runtime_manifest()
    results = _run_experiment_matrix(config)
    if _source_manifest() != source_manifest:
        raise UniformRemainderBenchmarkError(
            "source manifest changed during benchmark execution"
        )
    if _runtime_manifest() != runtime_manifest:
        raise UniformRemainderBenchmarkError(
            "runtime manifest changed during benchmark execution"
        )
    body = {
        "schema": REPORT_SCHEMA,
        "benchmark_definition": config.public_identity(),
        "source_manifest": source_manifest,
        "runtime_manifest": runtime_manifest,
        "results": results,
        "summary": _summarize_results(results),
        "deterministic_results_sha256": _sha256_json(copy.deepcopy(results)),
        "claims": {
            "target_weighted_neumann_output_moment_certificate_evaluated": True,
            "uniform_bound_is_conditional_on_supplied_affine_A_only_path_and_covariance": True,
            "affine_A_only_zero_delta_b_zero_delta_C_enforced": True,
            "signed_interval_validation_is_not_certificate_construction": True,
            "minimum_cost_subset_over_declared_finite_probe_catalog_proven_by_exact_enumeration": True,
            "unsupported_non_affine_path_marked_out_of_scope": True,
            "non_affine_rejection_execution_claimed": False,
            "hmac_reproducible_integrity_only": True,
            "hmac_authenticity_or_nonrepudiation": False,
            "third_party_attestation": False,
            "public_default_reproducibility_key_used": (
                _key_scope(config.evaluator_integrity_key)
                == "public_default_reproducibility_key"
            ),
            "new_neumann_or_krylov_theorem_claimed": False,
            "native_solver_evidence": False,
            "maxwell_physics_certified": False,
            "native_scale_acceleration": False,
            "performance_claim_authorized": False,
            "novelty_claim_authorized": False,
        },
        "limitations": {
            "model": "synthetic_sparse_lossy_scalar_TE_mechanism",
            "affine_path": (
                "certificate applies only to the supplied finite-dimensional "
                "affine A-only path; exact delta_b=0 and delta_C=0 are enforced"
            ),
            "floating_point": (
                "residual-inflated finite-dimensional direct solves without "
                "directed-rounding interval arithmetic"
            ),
            "tangent_separation": (
                "uses the operator-certified floating tangent after direct/adjoint "
                "parity checks; it is not an interval lower bound on sensitivity"
            ),
            "covariance": "conditional on the evaluator-supplied covariance",
            "output_channel_order": (
                "measurement then diagnostic channel IDs and ordered C/covariance "
                "row hashes are content-bound before entering the kernel"
            ),
            "cross_probe_noise": (
                "block-diagonal frequency independence is declared, not estimated"
            ),
            "robustness_design": (
                "one-factor-at-a-time sweeps only; joint interactions among "
                "radius, noise, grid, and direction were not evaluated"
            ),
            "validation": (
                f"{config.validation_point_count}-point grid is validation "
                "evidence not a proof"
            ),
            "validation_ancestry": (
                "semantic reassembly is a separate code path from the declared "
                "tangent payload but shares the benchmark repository/process; "
                "independent or disjoint implementation ancestry is not claimed"
            ),
            "integrity_envelope": (
                "public-default-key HMAC is reproducible integrity only, not "
                "authentication, nonrepudiation, or independent attestation"
                if _key_scope(config.evaluator_integrity_key)
                == "public_default_reproducibility_key"
                else (
                    "shared-key HMAC proves key possession and integrity, not "
                    "nonrepudiation or independent attestation"
                )
            ),
            "native_solver": "not_run",
            "novelty": "not_established_by_this_mechanism_experiment",
        },
    }
    envelope = _attest(
        body,
        key_id=config.evaluator_key_id,
        key=config.evaluator_integrity_key,
    )
    semantic = {**body, "integrity_envelope": envelope}
    report = {**semantic, "report_sha256": _sha256_json(semantic)}
    if _source_manifest() != source_manifest:
        raise UniformRemainderBenchmarkError(
            "source manifest changed while finalizing benchmark report"
        )
    if _runtime_manifest() != runtime_manifest:
        raise UniformRemainderBenchmarkError(
            "runtime manifest changed while finalizing benchmark report"
        )
    return report


def replay_uniform_remainder_benchmark(
    report: Mapping[str, Any], *, trusted_integrity_keys: Mapping[str, bytes]
) -> dict[str, Any]:
    """Verify the retained envelope/manifests and rerun every result."""

    expected = {
        "schema",
        "benchmark_definition",
        "source_manifest",
        "runtime_manifest",
        "results",
        "summary",
        "deterministic_results_sha256",
        "claims",
        "limitations",
        "integrity_envelope",
        "report_sha256",
    }
    if not isinstance(report, Mapping) or set(report) != expected:
        raise UniformRemainderBenchmarkError("study report fields are invalid")
    if report.get("schema") != REPORT_SCHEMA:
        raise UniformRemainderBenchmarkError("study report schema is invalid")
    semantic = dict(report)
    digest = semantic.pop("report_sha256")
    if digest != _sha256_json(semantic):
        raise UniformRemainderBenchmarkError("study report SHA-256 mismatch")
    envelope = semantic.get("integrity_envelope")
    if not isinstance(envelope, Mapping) or set(envelope) != {
        "schema",
        "evaluator_key_id",
        "body_sha256",
        "hmac_sha256",
    }:
        raise UniformRemainderBenchmarkError("study integrity envelope is invalid")
    if envelope.get("schema") != INTEGRITY_SCHEMA:
        raise UniformRemainderBenchmarkError(
            "study integrity-envelope schema is invalid"
        )
    key_id = envelope.get("evaluator_key_id")
    definition = report.get("benchmark_definition")
    if not isinstance(definition, Mapping) or key_id != definition.get(
        "evaluator_key_id"
    ):
        raise UniformRemainderBenchmarkError(
            "integrity-envelope and benchmark evaluator key identities disagree"
        )
    if key_id not in trusted_integrity_keys:
        raise UniformRemainderBenchmarkError(f"untrusted study integrity key: {key_id}")
    key = trusted_integrity_keys[key_id]
    if not isinstance(key, bytes) or len(key) < 32:
        raise UniformRemainderBenchmarkError("trusted integrity key is invalid")
    body = {
        name: value for name, value in semantic.items() if name != "integrity_envelope"
    }
    if envelope.get("body_sha256") != _sha256_json(body):
        raise UniformRemainderBenchmarkError(
            "study integrity-envelope body SHA-256 mismatch"
        )
    expected_hmac = hmac.new(
        key, _canonical_json_bytes(body), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(str(envelope.get("hmac_sha256")), expected_hmac):
        raise UniformRemainderBenchmarkError("study integrity HMAC mismatch")
    if report["source_manifest"] != _source_manifest():
        raise UniformRemainderBenchmarkError("study source manifest drift")
    if report["runtime_manifest"] != _runtime_manifest():
        raise UniformRemainderBenchmarkError("study runtime manifest drift")
    if report["deterministic_results_sha256"] != _sha256_json(report["results"]):
        raise UniformRemainderBenchmarkError(
            "deterministic study-results SHA-256 mismatch"
        )
    config = _config_from_identity(
        report["benchmark_definition"], evaluator_integrity_key=key
    )
    recomputed = run_uniform_remainder_benchmark(config)
    if recomputed["benchmark_definition"] != report["benchmark_definition"]:
        raise UniformRemainderBenchmarkError(
            "study benchmark-definition semantic replay mismatch"
        )
    if _canonical_json_bytes(recomputed["results"]) != _canonical_json_bytes(
        report["results"]
    ):
        raise UniformRemainderBenchmarkError(
            "study deterministic semantic replay mismatch"
        )
    if recomputed["summary"] != report["summary"]:
        raise UniformRemainderBenchmarkError("study summary replay mismatch")
    if recomputed["claims"] != report["claims"]:
        raise UniformRemainderBenchmarkError("study claims replay mismatch")
    if recomputed["limitations"] != report["limitations"]:
        raise UniformRemainderBenchmarkError("study limitations replay mismatch")
    return {
        "valid": True,
        "report_sha256": report["report_sha256"],
        "deterministic_results_sha256": report["deterministic_results_sha256"],
        "source_manifest_verified": True,
        "runtime_manifest_verified": True,
        "semantic_replay_verified": True,
        "benchmark_definition_semantics_verified": True,
        "claim_semantics_verified": True,
        "limitation_semantics_verified": True,
        "native_solver_evidence": False,
        "maxwell_physics_certified": False,
        "performance_claim_authorized": False,
    }


def write_uniform_remainder_benchmark(
    output_path: str | Path,
    config: UniformRemainderBenchmarkConfig = UniformRemainderBenchmarkConfig(),
) -> dict[str, Any]:
    """Run and atomically retain one report without overwriting evidence."""

    path = Path(output_path)
    if path.suffix.lower() not in {'.yaml', '.yml'}:
        raise ValueError('Current benchmark output requires a YAML path')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing report: {path}")
    report = run_uniform_remainder_benchmark(config)
    if path.exists():
        raise FileExistsError(
            f"report path appeared during benchmark execution: {path}"
        )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_json_bytes(report) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        # A same-directory hard link publishes the fully written inode and,
        # unlike replace(), fails atomically if another writer won the final
        # path after our preflight check.
        os.link(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.unlink()
    return report
