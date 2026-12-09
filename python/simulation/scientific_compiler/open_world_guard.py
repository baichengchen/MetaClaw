"""Fail-closed, preregistered open-world scientific fault guard.

The implementation certifies only a signed, bounded union of per-hypothesis
local tangent models.  It never claims universal unknown-fault detection.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import itertools
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import lsq_linear

from metaclaw_core.canonical_yaml import normalized_yaml_text as canonical_yaml, normalized_yaml_identity as yaml_identity


PROBE_SCHEMA = "metaclaw.open-world-guard-probe/3.0"
PROBLEM_SCHEMA = "metaclaw.open-world-guard-problem/3.0"
REPORT_SCHEMA = "metaclaw.open-world-guard-report/3.0"
REPORT_ATTESTATION_SCHEMA = "metaclaw.open-world-guard-report-attestation/3.0"
EVIDENCE_SCHEMA = "metaclaw.open-world-guard-evidence/3.0"
EVIDENCE_ATTESTATION_SCHEMA = "metaclaw.open-world-guard-evidence-attestation/3.0"
CLASSIFICATION_SCHEMA = "metaclaw.open-world-guard-classification/3.0"
CLASSIFICATION_ATTESTATION_SCHEMA = (
    "metaclaw.open-world-guard-classification-attestation/3.0"
)
ALGORITHM = "bounded-union-affine-open-world-guard/2.0"
UNCERTAINTY_MODEL = "joint_proper_complex_second_moment_whitening"
UNKNOWN_MODEL = "bounded_real_parameter_union_of_per_hypothesis_affine_tangents"
CLASSIFICATION_TERMINALS = (
    "clean",
    "known",
    "unknown_detected",
    "ambiguous",
    "outside_certified_scope",
)
DEFAULT_EXACT_PROBE_LIMIT = 14
MAX_EXACT_PROBE_LIMIT = 20
_ID_MAX_LENGTH = 128


class OpenWorldGuardError(ValueError):
    """Raised when a guard input, attestation, or replay is invalid."""


@dataclass(frozen=True)
class OpenWorldProbe:
    probe_id: str
    cost: float
    measurement_dimension: int
    invariant_dimension: int = 0

    def __post_init__(self) -> None:
        _identifier(self.probe_id, "probe_id")
        _positive_finite(self.cost, f"probe cost: {self.probe_id}")
        _positive_integer(
            self.measurement_dimension,
            f"measurement dimension: {self.probe_id}",
        )
        _nonnegative_integer(
            self.invariant_dimension,
            f"invariant dimension: {self.probe_id}",
        )


@dataclass(frozen=True)
class UnknownParameterModel:
    parameter_id: str
    metric: str
    units: str
    field: str
    radius: float
    maximum_whitened_remainder: float
    remainder_certificate_sha256: str

    def __post_init__(self) -> None:
        _identifier(self.parameter_id, "parameter_id")
        if self.metric != "absolute_parameter_delta":
            raise OpenWorldGuardError(
                "metric must be 'absolute_parameter_delta'"
            )
        _nonempty_text(self.units, "parameter units")
        if self.field != "real":
            raise OpenWorldGuardError(
                "field must be 'real' in open-world guard version 2"
            )
        _positive_finite(self.radius, f"parameter radius: {self.parameter_id}")
        _nonnegative_finite(
            self.maximum_whitened_remainder,
            f"maximum whitened remainder: {self.parameter_id}",
        )
        _sha256(
            self.remainder_certificate_sha256,
            f"remainder certificate: {self.parameter_id}",
        )


@dataclass(frozen=True)
class JointNoiseModel:
    covariance: Any
    calibration_artifact_sha256: str
    calibration_method: str
    calibration_sample_count: int

    def __post_init__(self) -> None:
        _sha256(self.calibration_artifact_sha256, "calibration_artifact_sha256")
        _nonempty_text(self.calibration_method, "calibration_method")
        _positive_integer(self.calibration_sample_count, "calibration_sample_count")


@dataclass(frozen=True)
class ClassificationPolicy:
    maximum_known_residual: float
    minimum_runner_up_margin: float
    maximum_invariant_residual: float
    maximum_declared_scope_residual: float
    minimum_known_separation: float
    exact_tie_tolerance: float
    minimum_unknown_parameter_norm: float
    policy_artifact_sha256: str

    def __post_init__(self) -> None:
        _nonnegative_finite(self.maximum_known_residual, "maximum_known_residual")
        _nonnegative_finite(
            self.minimum_runner_up_margin, "minimum_runner_up_margin"
        )
        _nonnegative_finite(
            self.maximum_invariant_residual, "maximum_invariant_residual"
        )
        _nonnegative_finite(
            self.maximum_declared_scope_residual,
            "maximum_declared_scope_residual",
        )
        _positive_finite(self.minimum_known_separation, "minimum_known_separation")
        _nonnegative_finite(self.exact_tie_tolerance, "exact_tie_tolerance")
        value = _positive_finite(
            self.minimum_unknown_parameter_norm,
            "minimum_unknown_parameter_norm",
        )
        if value > 1.0:
            raise OpenWorldGuardError(
                "minimum_unknown_parameter_norm cannot exceed 1"
            )
        _sha256(self.policy_artifact_sha256, "policy_artifact_sha256")


@dataclass(frozen=True)
class NumericalResolutionPolicy:
    absolute_tolerance: float
    relative_tolerance: float

    def __post_init__(self) -> None:
        _positive_finite(self.absolute_tolerance, "absolute_tolerance")
        _positive_finite(self.relative_tolerance, "relative_tolerance")


def canonical_json_bytes(value: Any) -> bytes:
    return canonical_yaml(value).encode("utf-8")


def sha256_json(value: Any) -> str:
    return yaml_identity(value)[1]


def _identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or len(value) > _ID_MAX_LENGTH:
        raise OpenWorldGuardError(f"{label} must be a non-empty short string")
    if any(character.isspace() for character in value):
        raise OpenWorldGuardError(f"{label} cannot contain whitespace")
    return value


def _nonempty_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OpenWorldGuardError(f"{label} must be non-empty text")
    return value.strip()


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise OpenWorldGuardError(f"{label} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise OpenWorldGuardError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise OpenWorldGuardError(f"{label} must be finite")
    return result


def _positive_finite(value: Any, label: str) -> float:
    result = _finite(value, label)
    if result <= 0.0:
        raise OpenWorldGuardError(f"{label} must be positive")
    return result


def _nonnegative_finite(value: Any, label: str) -> float:
    result = _finite(value, label)
    if result < 0.0:
        raise OpenWorldGuardError(f"{label} must be non-negative")
    return result


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise OpenWorldGuardError(f"{label} must be a positive integer")
    return value


def _nonnegative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise OpenWorldGuardError(f"{label} must be a non-negative integer")
    return value


def _sha256(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise OpenWorldGuardError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _stable_float(value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise OpenWorldGuardError("computed metric is not finite")
    if abs(result) < 1e-15:
        return 0.0
    return float(f"{result:.15g}")


def _response_vector(
    value: Any,
    label: str,
    *,
    expected_dimension: int,
) -> np.ndarray:
    if isinstance(value, np.ndarray):
        result = np.asarray(value, dtype=np.complex128)
    elif isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        result = np.asarray(list(value), dtype=np.complex128)
    else:
        result = np.asarray([value], dtype=np.complex128)
    if result.ndim != 1 or len(result) != expected_dimension:
        raise OpenWorldGuardError(
            f"{label} must contain {expected_dimension} complex values"
        )
    if not np.all(np.isfinite(result.real)) or not np.all(np.isfinite(result.imag)):
        raise OpenWorldGuardError(f"{label} contains a non-finite value")
    return result


def _covariance_matrix(value: Any, dimension: int, label: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.complex128)
    if result.ndim == 0:
        if abs(float(result.imag)) > 0.0:
            raise OpenWorldGuardError(f"{label} scalar must be real")
        result = np.eye(dimension, dtype=np.complex128) * float(result.real)
    if result.shape != (dimension, dimension):
        raise OpenWorldGuardError(f"{label} must have shape {dimension}x{dimension}")
    if not np.all(np.isfinite(result.real)) or not np.all(np.isfinite(result.imag)):
        raise OpenWorldGuardError(f"{label} contains a non-finite value")
    if not np.allclose(result, result.conj().T, atol=1e-13, rtol=0.0):
        raise OpenWorldGuardError(f"{label} must be Hermitian")
    try:
        np.linalg.cholesky(result)
    except np.linalg.LinAlgError as exc:
        raise OpenWorldGuardError(f"{label} must be positive definite") from exc
    return result


def _encode_complex(value: complex) -> list[float]:
    return [_stable_float(value.real), _stable_float(value.imag)]


def _encode_complex_vector(value: np.ndarray) -> list[list[float]]:
    return [_encode_complex(complex(item)) for item in value]


def _encode_complex_matrix(value: np.ndarray) -> list[list[list[float]]]:
    return [[_encode_complex(complex(item)) for item in row] for row in value]


def _decode_complex(value: Any, label: str) -> complex:
    if not isinstance(value, list) or len(value) != 2:
        raise OpenWorldGuardError(f"{label} must be a [real, imag] pair")
    return complex(_finite(value[0], label), _finite(value[1], label))


def _decode_complex_vector(value: Any, dimension: int, label: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != dimension:
        raise OpenWorldGuardError(f"{label} must contain {dimension} complex pairs")
    return np.asarray(
        [_decode_complex(item, label) for item in value], dtype=np.complex128
    )


def _decode_complex_matrix(value: Any, dimension: int, label: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != dimension:
        raise OpenWorldGuardError(f"{label} has an invalid row count")
    rows = []
    for row in value:
        if not isinstance(row, list) or len(row) != dimension:
            raise OpenWorldGuardError(f"{label} has an invalid column count")
        rows.append([_decode_complex(item, label) for item in row])
    return _covariance_matrix(np.asarray(rows, dtype=np.complex128), dimension, label)


def _normalize_probe(value: OpenWorldProbe | Mapping[str, Any]) -> OpenWorldProbe:
    if isinstance(value, OpenWorldProbe):
        return value
    if not isinstance(value, Mapping) or set(value) != {
        "probe_id",
        "cost",
        "measurement_dimension",
        "invariant_dimension",
    }:
        raise OpenWorldGuardError("probe fields are invalid")
    return OpenWorldProbe(
        probe_id=value["probe_id"],
        cost=value["cost"],
        measurement_dimension=value["measurement_dimension"],
        invariant_dimension=value["invariant_dimension"],
    )


def _normalize_parameter(
    value: UnknownParameterModel | Mapping[str, Any],
) -> UnknownParameterModel:
    if isinstance(value, UnknownParameterModel):
        return value
    fields = {
        "parameter_id",
        "metric",
        "units",
        "field",
        "radius",
        "maximum_whitened_remainder",
        "remainder_certificate_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != fields:
        raise OpenWorldGuardError("unknown parameter model fields are invalid")
    return UnknownParameterModel(**{item: value[item] for item in fields})


def _normalize_noise(value: JointNoiseModel | Mapping[str, Any]) -> JointNoiseModel:
    if isinstance(value, JointNoiseModel):
        return value
    fields = {
        "covariance",
        "calibration_artifact_sha256",
        "calibration_method",
        "calibration_sample_count",
    }
    if not isinstance(value, Mapping) or set(value) != fields:
        raise OpenWorldGuardError("joint noise model fields are invalid")
    return JointNoiseModel(**{item: value[item] for item in fields})


def _normalize_classification_policy(
    value: ClassificationPolicy | Mapping[str, Any],
) -> ClassificationPolicy:
    if isinstance(value, ClassificationPolicy):
        return value
    fields = {
        "maximum_known_residual",
        "minimum_runner_up_margin",
        "maximum_invariant_residual",
        "maximum_declared_scope_residual",
        "minimum_known_separation",
        "exact_tie_tolerance",
        "minimum_unknown_parameter_norm",
        "policy_artifact_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != fields:
        raise OpenWorldGuardError("classification policy fields are invalid")
    return ClassificationPolicy(**{item: value[item] for item in fields})


def _normalize_resolution(
    value: NumericalResolutionPolicy | Mapping[str, Any],
) -> NumericalResolutionPolicy:
    if isinstance(value, NumericalResolutionPolicy):
        return value
    fields = {"absolute_tolerance", "relative_tolerance"}
    if not isinstance(value, Mapping) or set(value) != fields:
        raise OpenWorldGuardError("numerical resolution policy fields are invalid")
    return NumericalResolutionPolicy(**{item: value[item] for item in fields})


def _policy_object(policy: ClassificationPolicy) -> dict[str, Any]:
    return {
        "maximum_known_residual": _stable_float(policy.maximum_known_residual),
        "minimum_runner_up_margin": _stable_float(
            policy.minimum_runner_up_margin
        ),
        "maximum_invariant_residual": _stable_float(
            policy.maximum_invariant_residual
        ),
        "maximum_declared_scope_residual": _stable_float(
            policy.maximum_declared_scope_residual
        ),
        "minimum_known_separation": _stable_float(
            policy.minimum_known_separation
        ),
        "exact_tie_tolerance": _stable_float(policy.exact_tie_tolerance),
        "minimum_unknown_parameter_norm": _stable_float(
            policy.minimum_unknown_parameter_norm
        ),
        "policy_artifact_sha256": policy.policy_artifact_sha256,
    }


def _resolution_object(policy: NumericalResolutionPolicy) -> dict[str, Any]:
    return {
        "absolute_tolerance": _stable_float(policy.absolute_tolerance),
        "relative_tolerance": _stable_float(policy.relative_tolerance),
        "rank_interpretation": "numerically_resolved_not_exact_symbolic_rank",
        "svd_implementation": "numpy.linalg.svd",
    }


def _channel_order(probes: Sequence[OpenWorldProbe]) -> list[str]:
    measurement = [
        f"{probe.probe_id}/measurement/{index}"
        for probe in probes
        for index in range(probe.measurement_dimension)
    ]
    invariant = [
        f"{probe.probe_id}/invariant/{index}"
        for probe in probes
        for index in range(probe.invariant_dimension)
    ]
    return [*measurement, *invariant]


def _validate_optional_nested(
    value: Mapping[str, Mapping[str, Any]] | None,
    outer_ids: set[str],
    invariant_probe_ids: set[str],
    label: str,
) -> None:
    if value is None:
        return
    if not isinstance(value, Mapping) or set(value) != outer_ids:
        raise OpenWorldGuardError(f"{label} outer IDs are invalid")
    for outer_id, inner in value.items():
        if not isinstance(inner, Mapping) or set(inner) != invariant_probe_ids:
            raise OpenWorldGuardError(f"{label} probe IDs are invalid: {outer_id}")


def _optional_nested_value(
    value: Mapping[str, Mapping[str, Any]] | None,
    outer_id: str,
    probe_id: str,
    dimension: int,
) -> Any:
    if value is None:
        return np.zeros(dimension, dtype=np.complex128)
    return value[outer_id][probe_id]


def _normalize_problem(
    probes: Sequence[OpenWorldProbe | Mapping[str, Any]],
    known_responses: Mapping[str, Mapping[str, Any]],
    declared_unknown_basis: Mapping[str, Mapping[str, Any]],
    *,
    unknown_parameter_models: Sequence[
        UnknownParameterModel | Mapping[str, Any]
    ],
    joint_noise_model: JointNoiseModel | Mapping[str, Any],
    classification_policy: ClassificationPolicy | Mapping[str, Any],
    numerical_resolution: NumericalResolutionPolicy | Mapping[str, Any],
    known_invariant_residuals: Mapping[str, Mapping[str, Any]] | None,
    declared_unknown_invariant_basis: Mapping[str, Mapping[str, Any]] | None,
    clean_hypothesis_id: str,
    minimum_unknown_sensitivity: float,
    maximum_total_cost: float | None,
    exact_probe_limit: int,
    source_model_sha256: str,
    operator_bundle_sha256: str,
) -> dict[str, Any]:
    if (
        not isinstance(probes, Sequence)
        or isinstance(probes, (str, bytes, bytearray))
        or not probes
    ):
        raise OpenWorldGuardError("probes must be a non-empty sequence")
    normalized_probe_objects = [_normalize_probe(item) for item in probes]
    probe_by_id = {item.probe_id: item for item in normalized_probe_objects}
    if len(probe_by_id) != len(normalized_probe_objects):
        raise OpenWorldGuardError("probe IDs must be unique")
    probe_objects = [probe_by_id[item] for item in sorted(probe_by_id)]
    probe_ids = [item.probe_id for item in probe_objects]

    clean_id = _identifier(clean_hypothesis_id, "clean_hypothesis_id")
    if not isinstance(known_responses, Mapping) or not known_responses:
        raise OpenWorldGuardError("known_responses must be a non-empty mapping")
    hypothesis_ids = sorted(
        _identifier(item, "hypothesis_id") for item in known_responses
    )
    if clean_id not in hypothesis_ids:
        raise OpenWorldGuardError("clean hypothesis is absent from known_responses")
    for hypothesis_id in hypothesis_ids:
        response = known_responses[hypothesis_id]
        if not isinstance(response, Mapping) or set(response) != set(probe_ids):
            raise OpenWorldGuardError(
                f"known responses must exactly match probes: {hypothesis_id}"
            )

    if not isinstance(declared_unknown_basis, Mapping) or not declared_unknown_basis:
        raise OpenWorldGuardError(
            "declared_unknown_basis must be a non-empty mapping"
        )
    direction_ids = sorted(
        _identifier(item, "unknown direction ID")
        for item in declared_unknown_basis
    )
    for direction_id in direction_ids:
        response = declared_unknown_basis[direction_id]
        if not isinstance(response, Mapping) or set(response) != set(probe_ids):
            raise OpenWorldGuardError(
                f"unknown basis must exactly match probes: {direction_id}"
            )

    if (
        not isinstance(unknown_parameter_models, Sequence)
        or isinstance(unknown_parameter_models, (str, bytes, bytearray))
        or not unknown_parameter_models
    ):
        raise OpenWorldGuardError(
            "unknown_parameter_models must be a non-empty sequence"
        )
    parameter_objects = [
        _normalize_parameter(item) for item in unknown_parameter_models
    ]
    parameter_by_id = {item.parameter_id: item for item in parameter_objects}
    if len(parameter_by_id) != len(parameter_objects):
        raise OpenWorldGuardError("unknown parameter IDs must be unique")
    if set(parameter_by_id) != set(direction_ids):
        raise OpenWorldGuardError(
            "unknown parameter models must exactly match declared basis IDs"
        )

    invariant_probe_ids = {
        item.probe_id for item in probe_objects if item.invariant_dimension
    }
    _validate_optional_nested(
        known_invariant_residuals,
        set(hypothesis_ids),
        invariant_probe_ids,
        "known_invariant_residuals",
    )
    _validate_optional_nested(
        declared_unknown_invariant_basis,
        set(direction_ids),
        invariant_probe_ids,
        "declared_unknown_invariant_basis",
    )

    noise = _normalize_noise(joint_noise_model)
    policy = _normalize_classification_policy(classification_policy)
    resolution = _normalize_resolution(numerical_resolution)
    channel_order = _channel_order(probe_objects)
    covariance = _covariance_matrix(
        noise.covariance,
        len(channel_order),
        "joint noise covariance",
    )
    sensitivity = _positive_finite(
        minimum_unknown_sensitivity, "minimum_unknown_sensitivity"
    )
    budget = (
        None
        if maximum_total_cost is None
        else _positive_finite(maximum_total_cost, "maximum_total_cost")
    )
    if (
        isinstance(exact_probe_limit, bool)
        or not isinstance(exact_probe_limit, int)
        or not 0 <= exact_probe_limit <= MAX_EXACT_PROBE_LIMIT
    ):
        raise OpenWorldGuardError(
            f"exact_probe_limit must be between 0 and {MAX_EXACT_PROBE_LIMIT}"
        )
    source_hash = _sha256(source_model_sha256, "source_model_sha256")
    operator_hash = _sha256(operator_bundle_sha256, "operator_bundle_sha256")

    normalized_probes = [
        {
            "schema": PROBE_SCHEMA,
            "probe_id": item.probe_id,
            "cost": _stable_float(item.cost),
            "measurement_dimension": item.measurement_dimension,
            "invariant_dimension": item.invariant_dimension,
        }
        for item in probe_objects
    ]
    normalized_known = []
    for hypothesis_id in hypothesis_ids:
        responses = []
        invariants = []
        for probe in probe_objects:
            responses.append(
                {
                    "probe_id": probe.probe_id,
                    "response": _encode_complex_vector(
                        _response_vector(
                            known_responses[hypothesis_id][probe.probe_id],
                            f"known response: {hypothesis_id}/{probe.probe_id}",
                            expected_dimension=probe.measurement_dimension,
                        )
                    ),
                }
            )
            if probe.invariant_dimension:
                invariants.append(
                    {
                        "probe_id": probe.probe_id,
                        "residual": _encode_complex_vector(
                            _response_vector(
                                _optional_nested_value(
                                    known_invariant_residuals,
                                    hypothesis_id,
                                    probe.probe_id,
                                    probe.invariant_dimension,
                                ),
                                f"known invariant: {hypothesis_id}/{probe.probe_id}",
                                expected_dimension=probe.invariant_dimension,
                            )
                        ),
                    }
                )
        normalized_known.append(
            {
                "hypothesis_id": hypothesis_id,
                "responses": responses,
                "invariant_residuals": invariants,
            }
        )

    normalized_unknown = []
    for direction_id in direction_ids:
        parameter = parameter_by_id[direction_id]
        responses = []
        invariants = []
        for probe in probe_objects:
            responses.append(
                {
                    "probe_id": probe.probe_id,
                    "tangent": _encode_complex_vector(
                        _response_vector(
                            declared_unknown_basis[direction_id][probe.probe_id],
                            f"unknown tangent: {direction_id}/{probe.probe_id}",
                            expected_dimension=probe.measurement_dimension,
                        )
                    ),
                }
            )
            if probe.invariant_dimension:
                invariants.append(
                    {
                        "probe_id": probe.probe_id,
                        "tangent": _encode_complex_vector(
                            _response_vector(
                                _optional_nested_value(
                                    declared_unknown_invariant_basis,
                                    direction_id,
                                    probe.probe_id,
                                    probe.invariant_dimension,
                                ),
                                f"unknown invariant tangent: {direction_id}/{probe.probe_id}",
                                expected_dimension=probe.invariant_dimension,
                            )
                        ),
                    }
                )
        normalized_unknown.append(
            {
                "direction_id": direction_id,
                "parameter_model": {
                    "parameter_id": parameter.parameter_id,
                    "metric": parameter.metric,
                    "units": parameter.units,
                    "field": parameter.field,
                    "radius": _stable_float(parameter.radius),
                    "maximum_whitened_remainder": _stable_float(
                        parameter.maximum_whitened_remainder
                    ),
                    "remainder_certificate_sha256": (
                        parameter.remainder_certificate_sha256
                    ),
                },
                "responses": responses,
                "invariant_residuals": invariants,
            }
        )

    normalized_policy = _policy_object(policy)
    risk_policy_hash = sha256_json(normalized_policy)
    return {
        "schema": PROBLEM_SCHEMA,
        "probes": normalized_probes,
        "joint_noise_model": {
            "uncertainty_model": UNCERTAINTY_MODEL,
            "channel_order": channel_order,
            "covariance": _encode_complex_matrix(covariance),
            "calibration_artifact_sha256": noise.calibration_artifact_sha256,
            "calibration_method": noise.calibration_method,
            "calibration_sample_count": noise.calibration_sample_count,
        },
        "known_hypotheses": normalized_known,
        "declared_unknown_directions": normalized_unknown,
        "classification_policy": normalized_policy,
        "design_policy": {
            "clean_hypothesis_id": clean_id,
            "unknown_model": UNKNOWN_MODEL,
            "parameter_domain": "radius_normalized_real_linf_box",
            "sensitivity_metric": "euclidean_l2_on_radius_normalized_coordinates",
            "minimum_unknown_sensitivity": _stable_float(sensitivity),
            "maximum_total_cost": budget,
            "exact_probe_limit": exact_probe_limit,
            "numerical_resolution": _resolution_object(resolution),
        },
        "scientific_provenance": {
            "source_model_sha256": source_hash,
            "operator_bundle_sha256": operator_hash,
            "risk_policy_sha256": risk_policy_hash,
            "joint_noise_calibration_sha256": noise.calibration_artifact_sha256,
        },
    }


def _decode_items(
    raw_items: Any,
    probe_ids: Sequence[str],
    dimensions: Mapping[str, int],
    value_key: str,
    label: str,
) -> dict[str, np.ndarray]:
    if not isinstance(raw_items, list):
        raise OpenWorldGuardError(f"{label} items are invalid")
    actual_ids = [
        item.get("probe_id") if isinstance(item, Mapping) else None
        for item in raw_items
    ]
    if actual_ids != list(probe_ids):
        raise OpenWorldGuardError(f"{label} probe order is invalid")
    result = {}
    for item in raw_items:
        if set(item) != {"probe_id", value_key}:
            raise OpenWorldGuardError(f"{label} fields are invalid")
        probe_id = item["probe_id"]
        result[probe_id] = _decode_complex_vector(
            item[value_key], dimensions[probe_id], f"{label}/{probe_id}"
        )
    return result


def _validate_normalized_problem(value: Mapping[str, Any]) -> dict[str, Any]:
    fields = {
        "schema",
        "probes",
        "joint_noise_model",
        "known_hypotheses",
        "declared_unknown_directions",
        "classification_policy",
        "design_policy",
        "scientific_provenance",
    }
    if not isinstance(value, Mapping) or set(value) != fields:
        raise OpenWorldGuardError("open-world problem fields are invalid")
    if value.get("schema") != PROBLEM_SCHEMA:
        raise OpenWorldGuardError("open-world problem schema is invalid")
    raw_probes = value.get("probes")
    if not isinstance(raw_probes, list) or not raw_probes:
        raise OpenWorldGuardError("normalized probes are invalid")
    probes = []
    for item in raw_probes:
        if not isinstance(item, Mapping) or set(item) != {
            "schema",
            "probe_id",
            "cost",
            "measurement_dimension",
            "invariant_dimension",
        } or item.get("schema") != PROBE_SCHEMA:
            raise OpenWorldGuardError("normalized probe fields are invalid")
        probes.append(
            OpenWorldProbe(
                item["probe_id"],
                item["cost"],
                item["measurement_dimension"],
                item["invariant_dimension"],
            )
        )
    probe_ids = [item.probe_id for item in probes]
    if probe_ids != sorted(set(probe_ids)):
        raise OpenWorldGuardError("normalized probe IDs must be unique and sorted")
    measurement_dimensions = {
        item.probe_id: item.measurement_dimension for item in probes
    }
    invariant_dimensions = {
        item.probe_id: item.invariant_dimension for item in probes
    }
    invariant_probe_ids = [
        item.probe_id for item in probes if item.invariant_dimension
    ]

    noise = value.get("joint_noise_model")
    if not isinstance(noise, Mapping) or set(noise) != {
        "uncertainty_model",
        "channel_order",
        "covariance",
        "calibration_artifact_sha256",
        "calibration_method",
        "calibration_sample_count",
    }:
        raise OpenWorldGuardError("normalized joint noise model is invalid")
    if noise.get("uncertainty_model") != UNCERTAINTY_MODEL:
        raise OpenWorldGuardError("joint noise uncertainty model is unsupported")
    expected_channel_order = _channel_order(probes)
    if noise.get("channel_order") != expected_channel_order:
        raise OpenWorldGuardError("joint noise channel order is invalid")
    covariance = _decode_complex_matrix(
        noise["covariance"], len(expected_channel_order), "joint noise covariance"
    )
    noise_model = JointNoiseModel(
        covariance,
        noise["calibration_artifact_sha256"],
        noise["calibration_method"],
        noise["calibration_sample_count"],
    )

    raw_known = value.get("known_hypotheses")
    if not isinstance(raw_known, list) or not raw_known:
        raise OpenWorldGuardError("normalized known hypotheses are invalid")
    known_responses: dict[str, dict[str, np.ndarray]] = {}
    known_invariants: dict[str, dict[str, np.ndarray]] = {}
    hypothesis_ids = []
    for item in raw_known:
        if not isinstance(item, Mapping) or set(item) != {
            "hypothesis_id",
            "responses",
            "invariant_residuals",
        }:
            raise OpenWorldGuardError("normalized known hypothesis is invalid")
        hypothesis_id = _identifier(item["hypothesis_id"], "hypothesis_id")
        hypothesis_ids.append(hypothesis_id)
        known_responses[hypothesis_id] = _decode_items(
            item["responses"],
            probe_ids,
            measurement_dimensions,
            "response",
            f"known response: {hypothesis_id}",
        )
        known_invariants[hypothesis_id] = _decode_items(
            item["invariant_residuals"],
            invariant_probe_ids,
            invariant_dimensions,
            "residual",
            f"known invariant: {hypothesis_id}",
        )
    if hypothesis_ids != sorted(set(hypothesis_ids)):
        raise OpenWorldGuardError(
            "normalized hypothesis IDs must be unique and sorted"
        )

    raw_unknown = value.get("declared_unknown_directions")
    if not isinstance(raw_unknown, list) or not raw_unknown:
        raise OpenWorldGuardError("normalized unknown directions are invalid")
    unknown_responses: dict[str, dict[str, np.ndarray]] = {}
    unknown_invariants: dict[str, dict[str, np.ndarray]] = {}
    parameter_models = []
    direction_ids = []
    for item in raw_unknown:
        if not isinstance(item, Mapping) or set(item) != {
            "direction_id",
            "parameter_model",
            "responses",
            "invariant_residuals",
        }:
            raise OpenWorldGuardError("normalized unknown direction is invalid")
        direction_id = _identifier(item["direction_id"], "direction_id")
        direction_ids.append(direction_id)
        parameter = _normalize_parameter(item["parameter_model"])
        if parameter.parameter_id != direction_id:
            raise OpenWorldGuardError(
                "unknown direction and parameter model IDs differ"
            )
        parameter_models.append(parameter)
        unknown_responses[direction_id] = _decode_items(
            item["responses"],
            probe_ids,
            measurement_dimensions,
            "tangent",
            f"unknown tangent: {direction_id}",
        )
        unknown_invariants[direction_id] = _decode_items(
            item["invariant_residuals"],
            invariant_probe_ids,
            invariant_dimensions,
            "tangent",
            f"unknown invariant tangent: {direction_id}",
        )
    if direction_ids != sorted(set(direction_ids)):
        raise OpenWorldGuardError(
            "normalized unknown direction IDs must be unique and sorted"
        )

    policy = _normalize_classification_policy(value.get("classification_policy"))
    design = value.get("design_policy")
    if not isinstance(design, Mapping) or set(design) != {
        "clean_hypothesis_id",
        "unknown_model",
        "parameter_domain",
        "sensitivity_metric",
        "minimum_unknown_sensitivity",
        "maximum_total_cost",
        "exact_probe_limit",
        "numerical_resolution",
    }:
        raise OpenWorldGuardError("normalized design policy is invalid")
    if design.get("unknown_model") != UNKNOWN_MODEL:
        raise OpenWorldGuardError("unknown model is unsupported")
    if design.get("parameter_domain") != "radius_normalized_real_linf_box":
        raise OpenWorldGuardError("unknown parameter domain is unsupported")
    if (
        design.get("sensitivity_metric")
        != "euclidean_l2_on_radius_normalized_coordinates"
    ):
        raise OpenWorldGuardError("unknown sensitivity metric is unsupported")
    resolution_raw = design.get("numerical_resolution")
    if not isinstance(resolution_raw, Mapping) or set(resolution_raw) != {
        "absolute_tolerance",
        "relative_tolerance",
        "rank_interpretation",
        "svd_implementation",
    }:
        raise OpenWorldGuardError("normalized numerical resolution is invalid")
    if (
        resolution_raw.get("rank_interpretation")
        != "numerically_resolved_not_exact_symbolic_rank"
        or resolution_raw.get("svd_implementation") != "numpy.linalg.svd"
    ):
        raise OpenWorldGuardError("numerical resolution semantics are invalid")
    resolution = NumericalResolutionPolicy(
        resolution_raw["absolute_tolerance"],
        resolution_raw["relative_tolerance"],
    )

    provenance = value.get("scientific_provenance")
    if not isinstance(provenance, Mapping) or set(provenance) != {
        "source_model_sha256",
        "operator_bundle_sha256",
        "risk_policy_sha256",
        "joint_noise_calibration_sha256",
    }:
        raise OpenWorldGuardError("scientific provenance fields are invalid")
    if provenance.get("risk_policy_sha256") != sha256_json(_policy_object(policy)):
        raise OpenWorldGuardError("risk policy SHA-256 mismatch")
    if (
        provenance.get("joint_noise_calibration_sha256")
        != noise_model.calibration_artifact_sha256
    ):
        raise OpenWorldGuardError("joint noise calibration binding mismatch")

    return _normalize_problem(
        probes,
        known_responses,
        unknown_responses,
        unknown_parameter_models=parameter_models,
        joint_noise_model=noise_model,
        classification_policy=policy,
        numerical_resolution=resolution,
        known_invariant_residuals=known_invariants,
        declared_unknown_invariant_basis=unknown_invariants,
        clean_hypothesis_id=design["clean_hypothesis_id"],
        minimum_unknown_sensitivity=design["minimum_unknown_sensitivity"],
        maximum_total_cost=design["maximum_total_cost"],
        exact_probe_limit=design["exact_probe_limit"],
        source_model_sha256=provenance["source_model_sha256"],
        operator_bundle_sha256=provenance["operator_bundle_sha256"],
    )


def _item_vector(
    items: Sequence[Mapping[str, Any]], probe_id: str, value_key: str
) -> np.ndarray:
    for item in items:
        if item["probe_id"] == probe_id:
            return _decode_complex_vector(
                item[value_key], len(item[value_key]), f"{probe_id}/{value_key}"
            )
    raise OpenWorldGuardError(f"normalized response is missing: {probe_id}")


def _selected_channel_indices(
    problem: Mapping[str, Any], probe_ids: Sequence[str]
) -> list[int]:
    selected = set(probe_ids)
    valid = {item["probe_id"] for item in problem["probes"]}
    if not selected <= valid or len(selected) != len(probe_ids):
        raise OpenWorldGuardError("selected probe IDs are invalid")
    return [
        index
        for index, channel in enumerate(
            problem["joint_noise_model"]["channel_order"]
        )
        if channel.split("/", 1)[0] in selected
    ]


def _raw_models(
    problem: Mapping[str, Any], probe_ids: Sequence[str]
) -> tuple[dict[str, np.ndarray], np.ndarray, list[str]]:
    indices = _selected_channel_indices(problem, probe_ids)
    probe_order = [item["probe_id"] for item in problem["probes"]]
    known: dict[str, np.ndarray] = {}
    for hypothesis in problem["known_hypotheses"]:
        measurement = [
            _item_vector(hypothesis["responses"], probe_id, "response")
            for probe_id in probe_order
        ]
        invariant = [
            _item_vector(hypothesis["invariant_residuals"], probe_id, "residual")
            for probe_id in probe_order
            if any(
                probe["probe_id"] == probe_id
                and int(probe["invariant_dimension"]) > 0
                for probe in problem["probes"]
            )
        ]
        full = np.concatenate([*measurement, *invariant])
        known[hypothesis["hypothesis_id"]] = full[indices]
    direction_ids = [
        item["direction_id"] for item in problem["declared_unknown_directions"]
    ]
    columns = []
    for direction in problem["declared_unknown_directions"]:
        measurement = [
            _item_vector(direction["responses"], probe_id, "tangent")
            for probe_id in probe_order
        ]
        invariant = [
            _item_vector(direction["invariant_residuals"], probe_id, "tangent")
            for probe_id in probe_order
            if any(
                probe["probe_id"] == probe_id
                and int(probe["invariant_dimension"]) > 0
                for probe in problem["probes"]
            )
        ]
        full = np.concatenate([*measurement, *invariant])
        columns.append(full[indices])
    return known, np.column_stack(columns), direction_ids


def _whitened_models(
    problem: Mapping[str, Any], probe_ids: Sequence[str]
) -> tuple[dict[str, np.ndarray], np.ndarray, list[str], np.ndarray]:
    known, unknown, direction_ids = _raw_models(problem, probe_ids)
    full_dimension = len(problem["joint_noise_model"]["channel_order"])
    covariance = _decode_complex_matrix(
        problem["joint_noise_model"]["covariance"],
        full_dimension,
        "joint noise covariance",
    )
    indices = _selected_channel_indices(problem, probe_ids)
    selected_covariance = covariance[np.ix_(indices, indices)]
    cholesky = np.linalg.cholesky(selected_covariance)
    return (
        {
            hypothesis_id: np.linalg.solve(cholesky, response)
            for hypothesis_id, response in known.items()
        },
        np.linalg.solve(cholesky, unknown),
        direction_ids,
        selected_covariance,
    )


def _real_embedding(matrix: np.ndarray) -> np.ndarray:
    return np.vstack((matrix.real, matrix.imag)).astype(float, copy=False)


def _real_vector(value: np.ndarray) -> np.ndarray:
    return np.concatenate((value.real, value.imag)).astype(float, copy=False)


def _resolution(problem: Mapping[str, Any]) -> tuple[float, float]:
    policy = problem["design_policy"]["numerical_resolution"]
    return float(policy["absolute_tolerance"]), float(policy["relative_tolerance"])


def _rank_details(
    matrix: np.ndarray, problem: Mapping[str, Any]
) -> tuple[int, np.ndarray, float]:
    singular = np.linalg.svd(matrix, compute_uv=False)
    absolute, relative = _resolution(problem)
    largest = float(singular[0]) if singular.size else 0.0
    threshold = max(absolute, relative * max(matrix.shape, default=0) * largest)
    rank = int(np.count_nonzero(singular > threshold))
    return rank, singular, threshold


def _parameter_models(problem: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [item["parameter_model"] for item in problem["declared_unknown_directions"]]


def _aggregate_remainder(problem: Mapping[str, Any]) -> float:
    return sum(
        float(item["maximum_whitened_remainder"])
        for item in _parameter_models(problem)
    )


def _bounded_affine_fit(
    unknown: np.ndarray,
    target_delta: np.ndarray,
    problem: Mapping[str, Any],
) -> dict[str, Any]:
    matrix = _real_embedding(unknown)
    target = _real_vector(target_delta)
    radii = np.asarray(
        [float(item["radius"]) for item in _parameter_models(problem)], dtype=float
    )
    absolute, relative = _resolution(problem)
    tolerance = max(absolute, relative, 1e-14)
    result = lsq_linear(
        matrix,
        target,
        bounds=(-radii, radii),
        method="trf",
        tol=tolerance,
        lsmr_tol=tolerance,
        max_iter=500,
    )
    coefficients = np.asarray(result.x, dtype=float)
    residual = target_delta - unknown @ coefficients
    normalized = float(np.max(np.abs(coefficients) / radii))
    return {
        "converged": bool(result.success),
        "status": int(result.status),
        "coefficients": coefficients,
        "normalized_parameter_norm": normalized,
        "residual_norm": float(np.linalg.norm(residual)),
        "optimality": float(result.optimality),
    }


def _canonical_real_vector(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value, dtype=float).copy()
    if not len(result):
        return result
    pivot = int(np.argmax(np.abs(result)))
    if result[pivot] < 0:
        result *= -1.0
    return result


def _nullspace_vectors(
    unknown: np.ndarray, problem: Mapping[str, Any]
) -> tuple[list[np.ndarray], int, float, float]:
    radii = np.asarray(
        [float(item["radius"]) for item in _parameter_models(problem)], dtype=float
    )
    # Singular values are measured in dimensionless q_i = delta_i / radius_i
    # coordinates.  This prevents mixed physical units or arbitrary parameter
    # rescaling from silently changing the declared observability metric.
    real_unknown = _real_embedding(unknown @ np.diag(radii))
    rank, singular, threshold = _rank_details(real_unknown, problem)
    dimension = unknown.shape[1]
    minimum = float(singular[rank - 1]) if rank else 0.0
    if rank == dimension:
        return [], rank, minimum, threshold
    _, _, vh = np.linalg.svd(real_unknown, full_matrices=True)
    return (
        [_canonical_real_vector(item) for item in vh[rank:, :]],
        rank,
        minimum,
        threshold,
    )


def _scaled_nullspace_coefficient(
    vector: np.ndarray, problem: Mapping[str, Any]
) -> np.ndarray:
    radii = np.asarray(
        [float(item["radius"]) for item in _parameter_models(problem)], dtype=float
    )
    maximum = float(np.max(np.abs(vector)))
    if maximum == 0.0:
        raise OpenWorldGuardError("numerical nullspace witness is zero")
    normalized_coefficient = vector * (0.5 / maximum)
    return radii * normalized_coefficient


def _confound_records(
    problem: Mapping[str, Any],
    known: Mapping[str, np.ndarray],
    unknown: np.ndarray,
) -> list[dict[str, Any]]:
    parameter_ids = [item["parameter_id"] for item in _parameter_models(problem)]
    nullspace, _, _, rank_threshold = _nullspace_vectors(unknown, problem)
    remainder = _aggregate_remainder(problem)
    records = []
    hypothesis_ids = sorted(known)
    if nullspace:
        coefficient = _scaled_nullspace_coefficient(nullspace[0], problem)
        residual = float(np.linalg.norm(unknown @ coefficient))
        for hypothesis_id in hypothesis_ids:
            records.append(
                {
                    "target_hypothesis_id": hypothesis_id,
                    "base_hypothesis_id": hypothesis_id,
                    "cause": "numerically_unresolved_self_nullspace",
                    "parameter_coefficients": [
                        {
                            "parameter_id": parameter_id,
                            "coefficient": _stable_float(float(value)),
                        }
                        for parameter_id, value in zip(parameter_ids, coefficient)
                    ],
                    "whitened_residual_norm": _stable_float(residual),
                    "resolution_limit": _stable_float(rank_threshold),
                }
            )
    absolute, relative = _resolution(problem)
    for target_id in hypothesis_ids:
        for base_id in hypothesis_ids:
            if target_id == base_id:
                continue
            delta = known[target_id] - known[base_id]
            fit = _bounded_affine_fit(unknown, delta, problem)
            scale = max(1.0, float(np.linalg.norm(delta)), float(np.linalg.norm(unknown)))
            resolution_limit = max(absolute, relative * scale)
            exclusion_limit = resolution_limit + remainder
            if not fit["converged"]:
                records.append(
                    {
                        "target_hypothesis_id": target_id,
                        "base_hypothesis_id": base_id,
                        "cause": "bounded_confound_solver_unresolved_fail_closed",
                        "parameter_coefficients": [
                            {
                                "parameter_id": parameter_id,
                                "coefficient": _stable_float(float(value)),
                            }
                            for parameter_id, value in zip(
                                parameter_ids, fit["coefficients"]
                            )
                        ],
                        "whitened_residual_norm": _stable_float(
                            fit["residual_norm"]
                        ),
                        "resolution_limit": _stable_float(exclusion_limit),
                    }
                )
            elif (
                fit["normalized_parameter_norm"] > absolute
                and fit["residual_norm"] <= exclusion_limit
            ):
                records.append(
                    {
                        "target_hypothesis_id": target_id,
                        "base_hypothesis_id": base_id,
                        "cause": "bounded_unknown_cannot_be_excluded_at_declared_resolution_and_remainder",
                        "parameter_coefficients": [
                            {
                                "parameter_id": parameter_id,
                                "coefficient": _stable_float(float(value)),
                            }
                            for parameter_id, value in zip(
                                parameter_ids, fit["coefficients"]
                            )
                        ],
                        "whitened_residual_norm": _stable_float(
                            fit["residual_norm"]
                        ),
                        "resolution_limit": _stable_float(exclusion_limit),
                    }
                )
    return sorted(
        records,
        key=lambda item: (
            item["target_hypothesis_id"],
            item["base_hypothesis_id"],
            item["cause"],
        ),
    )


def _known_aliases(
    problem: Mapping[str, Any], known: Mapping[str, np.ndarray]
) -> tuple[list[dict[str, Any]], float]:
    threshold = float(problem["classification_policy"]["minimum_known_separation"])
    aliases = []
    minimum = math.inf
    for left_id, right_id in itertools.combinations(sorted(known), 2):
        distance = float(np.linalg.norm(known[left_id] - known[right_id]))
        minimum = min(minimum, distance)
        if distance < threshold:
            aliases.append(
                {
                    "left_hypothesis_id": left_id,
                    "right_hypothesis_id": right_id,
                    "whitened_separation": _stable_float(distance),
                }
            )
    return aliases, minimum


def _design_metrics(
    problem: Mapping[str, Any], probe_ids: Sequence[str]
) -> dict[str, Any]:
    known, unknown, direction_ids, _ = _whitened_models(problem, probe_ids)
    nullspace, rank, minimum, rank_threshold = _nullspace_vectors(unknown, problem)
    aliases, known_minimum = _known_aliases(problem, known)
    confounds = _confound_records(problem, known, unknown)
    return {
        "probe_ids": list(probe_ids),
        "known": known,
        "unknown": unknown,
        "direction_ids": direction_ids,
        "observable_rank": rank,
        "unknown_dimension": unknown.shape[1],
        "minimum_observable_sensitivity": minimum,
        "rank_resolution_threshold": rank_threshold,
        "nullspace_vectors": nullspace,
        "known_aliases": aliases,
        "minimum_known_separation": known_minimum,
        "confounds": confounds,
    }


def _alias_keys(metrics: Mapping[str, Any]) -> set[tuple[str, str]]:
    return {
        (item["left_hypothesis_id"], item["right_hypothesis_id"])
        for item in metrics["known_aliases"]
    }


def _confound_keys(metrics: Mapping[str, Any]) -> set[tuple[str, str]]:
    return {
        (item["target_hypothesis_id"], item["base_hypothesis_id"])
        for item in metrics["confounds"]
    }


def _selection_safety(
    full: Mapping[str, Any], selected: Mapping[str, Any]
) -> dict[str, Any]:
    extra_aliases = sorted(_alias_keys(selected) - _alias_keys(full))
    extra_confounds = sorted(_confound_keys(selected) - _confound_keys(full))
    rank_preserved = int(selected["observable_rank"]) == int(
        full["observable_rank"]
    )
    return {
        "observable_rank_preserved": rank_preserved,
        "no_new_known_aliases": not extra_aliases,
        "no_new_unknown_known_confounds": not extra_confounds,
        "new_known_alias_pairs": [
            {"left_hypothesis_id": left, "right_hypothesis_id": right}
            for left, right in extra_aliases
        ],
        "new_unknown_known_confounds": [
            {"target_hypothesis_id": target, "base_hypothesis_id": base}
            for target, base in extra_confounds
        ],
        "safe": rank_preserved and not extra_aliases and not extra_confounds,
    }


def _selection_eligible(
    problem: Mapping[str, Any],
    full: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> bool:
    safety = _selection_safety(full, candidate)
    threshold = float(problem["design_policy"]["minimum_unknown_sensitivity"])
    return bool(
        safety["safe"]
        and int(candidate["observable_rank"]) == int(full["observable_rank"])
        and float(candidate["minimum_observable_sensitivity"]) + 1e-15
        >= threshold
    )


def _selection_record(
    problem: Mapping[str, Any],
    full: Mapping[str, Any],
    metrics: Mapping[str, Any],
    *,
    algorithm: str,
    minimum_cost_proven: bool,
    infeasibility_proven: bool,
) -> dict[str, Any]:
    costs = {item["probe_id"]: float(item["cost"]) for item in problem["probes"]}
    total_cost = sum(costs[item] for item in metrics["probe_ids"])
    budget = problem["design_policy"]["maximum_total_cost"]
    sensitivity = float(metrics["minimum_observable_sensitivity"])
    threshold = float(problem["design_policy"]["minimum_unknown_sensitivity"])
    return {
        "algorithm": algorithm,
        "selected_probe_ids": list(metrics["probe_ids"]),
        "total_cost": _stable_float(total_cost),
        "observable_rank": int(metrics["observable_rank"]),
        "minimum_observable_sensitivity": _stable_float(sensitivity),
        "sensitivity_threshold_met": sensitivity + 1e-15 >= threshold,
        "safety": _selection_safety(full, metrics),
        "minimum_cost_proven": minimum_cost_proven,
        "eligible_design_infeasibility_proven": infeasibility_proven,
        "within_cost_budget": budget is None or total_cost <= float(budget) + 1e-15,
    }


def _exact_selection(
    problem: Mapping[str, Any], full: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    probe_ids = [item["probe_id"] for item in problem["probes"]]
    costs = {item["probe_id"]: float(item["cost"]) for item in problem["probes"]}
    feasible = []
    for count in range(1, len(probe_ids) + 1):
        for subset in itertools.combinations(probe_ids, count):
            metrics = _design_metrics(problem, subset)
            if _selection_eligible(problem, full, metrics):
                feasible.append(
                    (
                        sum(costs[item] for item in subset),
                        count,
                        tuple(subset),
                        metrics,
                    )
                )
    if feasible:
        _, _, _, selected = min(feasible, key=lambda item: item[:3])
        return (
            _selection_record(
                problem,
                full,
                selected,
                algorithm="exact_safe_minimum_cost_enumeration",
                minimum_cost_proven=True,
                infeasibility_proven=False,
            ),
            selected,
        )
    return (
        _selection_record(
            problem,
            full,
            full,
            algorithm="exact_safe_minimum_cost_enumeration",
            minimum_cost_proven=False,
            infeasibility_proven=True,
        ),
        full,
    )


def _greedy_selection(
    problem: Mapping[str, Any], full: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    probes = [item["probe_id"] for item in problem["probes"]]
    costs = {item["probe_id"]: float(item["cost"]) for item in problem["probes"]}
    selected: list[str] = []
    remaining = list(probes)
    metrics: dict[str, Any] | None = None
    while remaining:
        trials = []
        for probe_id in remaining:
            subset = sorted([*selected, probe_id])
            candidate = _design_metrics(problem, subset)
            safety = _selection_safety(full, candidate)
            trials.append(
                (
                    -int(safety["safe"]),
                    -int(candidate["observable_rank"]),
                    -float(candidate["minimum_observable_sensitivity"]),
                    len(safety["new_known_alias_pairs"])
                    + len(safety["new_unknown_known_confounds"]),
                    costs[probe_id],
                    probe_id,
                    candidate,
                )
            )
        *_, chosen, metrics = min(trials, key=lambda item: item[:6])
        selected.append(chosen)
        selected.sort()
        remaining.remove(chosen)
        if _selection_eligible(problem, full, metrics):
            break
    assert metrics is not None
    return (
        _selection_record(
            problem,
            full,
            metrics,
            algorithm="deterministic_safe_rank_sensitivity_greedy",
            minimum_cost_proven=False,
            infeasibility_proven=False,
        ),
        metrics,
    )


def _nullspace_certificate(
    problem: Mapping[str, Any], metrics: Mapping[str, Any]
) -> list[dict[str, Any]]:
    parameter_models = _parameter_models(problem)
    records = []
    for index, vector in enumerate(metrics["nullspace_vectors"], start=1):
        coefficient = _scaled_nullspace_coefficient(vector, problem)
        residual = float(np.linalg.norm(metrics["unknown"] @ coefficient))
        records.append(
            {
                "witness_id": f"numerical-null-{index:03d}",
                "probe_ids": list(metrics["probe_ids"]),
                "parameter_coefficients": [
                    {
                        "parameter_id": model["parameter_id"],
                        "units": model["units"],
                        "coefficient": _stable_float(float(value)),
                    }
                    for model, value in zip(parameter_models, coefficient)
                ],
                "whitened_response_norm": _stable_float(residual),
                "rank_resolution_threshold": _stable_float(
                    float(metrics["rank_resolution_threshold"])
                ),
                "interpretation": "numerically_unresolved_at_declared_tolerance_not_exact_symbolic_nullspace",
            }
        )
    return records


def _compile_normalized(
    problem: Mapping[str, Any],
    *,
    evaluator_key_id: str,
    evaluator_signing_key: bytes,
) -> dict[str, Any]:
    normalized = _validate_normalized_problem(problem)
    key_id = _identifier(evaluator_key_id, "evaluator_key_id")
    key = _trusted_key(evaluator_signing_key, "evaluator_signing_key")
    all_probe_ids = [item["probe_id"] for item in normalized["probes"]]
    full = _design_metrics(normalized, all_probe_ids)
    exact_limit = int(normalized["design_policy"]["exact_probe_limit"])
    if len(all_probe_ids) <= exact_limit:
        selection, selected = _exact_selection(normalized, full)
    else:
        selection, selected = _greedy_selection(normalized, full)

    if int(full["observable_rank"]) == 0:
        terminal = "unobservable"
    elif not (
        selection["safety"]["safe"]
        and selection["sensitivity_threshold_met"]
        and selection["within_cost_budget"]
    ):
        terminal = "insufficient_evidence"
    elif (
        int(full["observable_rank"]) == int(full["unknown_dimension"])
        and not full["confounds"]
        and not full["known_aliases"]
    ):
        terminal = "certified"
    else:
        terminal = "partially_observable"

    body = {
        "schema": REPORT_SCHEMA,
        "algorithm": ALGORITHM,
        "problem": normalized,
        "problem_sha256": sha256_json(normalized),
        "terminal": terminal,
        "selection": selection,
        "observability": {
            "declared_parameter_dimension": int(full["unknown_dimension"]),
            "full_library_observable_rank": int(full["observable_rank"]),
            "selected_observable_rank": int(selected["observable_rank"]),
            "full_library_minimum_observable_sensitivity": _stable_float(
                float(full["minimum_observable_sensitivity"])
            ),
            "selected_minimum_observable_sensitivity": _stable_float(
                float(selected["minimum_observable_sensitivity"])
            ),
            "full_library_numerically_unresolved_directions": (
                _nullspace_certificate(normalized, full)
            ),
            "selected_numerically_unresolved_directions": (
                _nullspace_certificate(normalized, selected)
            ),
            "full_library_unknown_known_confounds": full["confounds"],
            "selected_unknown_known_confounds": selected["confounds"],
            "full_library_known_aliases": full["known_aliases"],
            "selected_known_aliases": selected["known_aliases"],
            "aggregate_whitened_remainder_bound": _stable_float(
                _aggregate_remainder(normalized)
            ),
        },
        "claims": {
            "design_frozen_before_evaluation": True,
            "classification_policy_preregistered_and_signed": True,
            "classification_has_no_runtime_threshold_arguments": True,
            "scope_is_union_of_bounded_per_hypothesis_affine_models": True,
            "joint_cross_probe_covariance_used": True,
            "universal_open_world_detection": False,
            "exact_symbolic_nullspace_proven": False,
            "numerical_resolution_only": True,
            "sensitivity_uses_dimensionless_radius_normalized_parameters": True,
            "minimum_cost_proven": bool(selection["minimum_cost_proven"]),
        },
        "limitations": {
            "unknowns_outside_declared_bounded_union": "not_certified",
            "subthreshold_unknowns": "clean_or_known_means_policy_compatible_not_proof_of_absence",
            "reported_nullspace": "numerically_unresolved_at_declared_tolerance",
            "finite_nonlinearity": "covered_only_by_bound_referenced_in_each_parameter_model",
            "hmac_attestation": "provenance_integrity_not_independent_physical_truth",
            "source_hashes": "bind_declared_artifacts_but_do_not_validate_their_physics",
            "complex_parameter_fields": "unsupported_in_version_2",
        },
    }
    attestation = _make_attestation(
        body,
        schema=REPORT_ATTESTATION_SCHEMA,
        evaluator_key_id=key_id,
        evaluator_signing_key=key,
    )
    semantic = {**body, "evaluator_attestation": attestation}
    return {**semantic, "report_sha256": sha256_json(semantic)}


def _trusted_key(value: Any, label: str) -> bytes:
    if not isinstance(value, bytes) or len(value) < 16:
        raise OpenWorldGuardError(f"{label} must contain at least 16 bytes")
    return value


def _make_attestation(
    body: Mapping[str, Any],
    *,
    schema: str,
    evaluator_key_id: str,
    evaluator_signing_key: bytes,
) -> dict[str, Any]:
    payload = canonical_json_bytes(body)
    return {
        "schema": schema,
        "evaluator_key_id": _identifier(evaluator_key_id, "evaluator_key_id"),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "hmac_sha256": hmac.new(
            _trusted_key(evaluator_signing_key, "evaluator_signing_key"),
            payload,
            hashlib.sha256,
        ).hexdigest(),
    }


def _verify_envelope(
    value: Mapping[str, Any],
    *,
    schema: str,
    attestation_schema: str,
    hash_field: str,
    trusted_evaluator_keys: Mapping[str, bytes],
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or value.get("schema") != schema:
        raise OpenWorldGuardError("signed object schema is invalid")
    normalized = dict(value)
    digest = normalized.pop(hash_field, None)
    if digest != sha256_json(normalized):
        raise OpenWorldGuardError(f"{hash_field} mismatch")
    attestation = normalized.get("evaluator_attestation")
    if not isinstance(attestation, Mapping) or set(attestation) != {
        "schema",
        "evaluator_key_id",
        "payload_sha256",
        "hmac_sha256",
    } or attestation.get("schema") != attestation_schema:
        raise OpenWorldGuardError("evaluator attestation is invalid")
    key_id = _identifier(attestation["evaluator_key_id"], "evaluator_key_id")
    if key_id not in trusted_evaluator_keys:
        raise OpenWorldGuardError(f"untrusted evaluator key: {key_id}")
    body = {
        key: item
        for key, item in normalized.items()
        if key != "evaluator_attestation"
    }
    payload = canonical_json_bytes(body)
    if attestation["payload_sha256"] != hashlib.sha256(payload).hexdigest():
        raise OpenWorldGuardError("evaluator attestation payload digest mismatch")
    expected = hmac.new(
        _trusted_key(trusted_evaluator_keys[key_id], f"trusted key: {key_id}"),
        payload,
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(str(attestation["hmac_sha256"]), expected):
        raise OpenWorldGuardError("evaluator attestation HMAC mismatch")
    return dict(value)


def compile_open_world_guard(
    probes: Sequence[OpenWorldProbe | Mapping[str, Any]],
    known_responses: Mapping[str, Mapping[str, complex | Sequence[complex]]],
    declared_unknown_basis: Mapping[
        str, Mapping[str, complex | Sequence[complex]]
    ],
    *,
    unknown_parameter_models: Sequence[
        UnknownParameterModel | Mapping[str, Any]
    ],
    joint_noise_model: JointNoiseModel | Mapping[str, Any],
    classification_policy: ClassificationPolicy | Mapping[str, Any],
    numerical_resolution: NumericalResolutionPolicy | Mapping[str, Any],
    known_invariant_residuals: Mapping[
        str, Mapping[str, complex | Sequence[complex]]
    ]
    | None = None,
    declared_unknown_invariant_basis: Mapping[
        str, Mapping[str, complex | Sequence[complex]]
    ]
    | None = None,
    clean_hypothesis_id: str = "clean",
    minimum_unknown_sensitivity: float,
    maximum_total_cost: float | None = None,
    exact_probe_limit: int = DEFAULT_EXACT_PROBE_LIMIT,
    source_model_sha256: str,
    operator_bundle_sha256: str,
    evaluator_key_id: str,
    evaluator_signing_key: bytes,
) -> dict[str, Any]:
    """Compile a signed design before any held-out observation is available."""

    problem = _normalize_problem(
        probes,
        known_responses,
        declared_unknown_basis,
        unknown_parameter_models=unknown_parameter_models,
        joint_noise_model=joint_noise_model,
        classification_policy=classification_policy,
        numerical_resolution=numerical_resolution,
        known_invariant_residuals=known_invariant_residuals,
        declared_unknown_invariant_basis=declared_unknown_invariant_basis,
        clean_hypothesis_id=clean_hypothesis_id,
        minimum_unknown_sensitivity=minimum_unknown_sensitivity,
        maximum_total_cost=maximum_total_cost,
        exact_probe_limit=exact_probe_limit,
        source_model_sha256=source_model_sha256,
        operator_bundle_sha256=operator_bundle_sha256,
    )
    return _compile_normalized(
        problem,
        evaluator_key_id=evaluator_key_id,
        evaluator_signing_key=evaluator_signing_key,
    )


def replay_open_world_guard(
    report: Mapping[str, Any],
    *,
    trusted_evaluator_keys: Mapping[str, bytes],
) -> dict[str, Any]:
    normalized = _verify_envelope(
        report,
        schema=REPORT_SCHEMA,
        attestation_schema=REPORT_ATTESTATION_SCHEMA,
        hash_field="report_sha256",
        trusted_evaluator_keys=trusted_evaluator_keys,
    )
    key_id = normalized["evaluator_attestation"]["evaluator_key_id"]
    expected = _compile_normalized(
        normalized["problem"],
        evaluator_key_id=key_id,
        evaluator_signing_key=_trusted_key(
            trusted_evaluator_keys[key_id], f"trusted key: {key_id}"
        ),
    )
    if canonical_json_bytes(expected) != canonical_json_bytes(normalized):
        raise OpenWorldGuardError("open-world guard semantic replay mismatch")
    return {
        "valid": True,
        "terminal": normalized["terminal"],
        "problem_sha256": normalized["problem_sha256"],
        "report_sha256": normalized["report_sha256"],
        "risk_policy_sha256": normalized["problem"]["scientific_provenance"][
            "risk_policy_sha256"
        ],
    }


def build_open_world_evidence(
    report: Mapping[str, Any],
    observed_responses: Mapping[str, complex | Sequence[complex]],
    *,
    observed_invariant_residuals: Mapping[
        str, complex | Sequence[complex]
    ]
    | None = None,
    evaluator_key_id: str,
    evaluator_signing_key: bytes,
    solver: str,
    solver_version: str,
    artifact_sha256: str,
) -> dict[str, Any]:
    key = _trusted_key(evaluator_signing_key, "evaluator_signing_key")
    trusted = {evaluator_key_id: key}
    report_replay = replay_open_world_guard(
        report, trusted_evaluator_keys=trusted
    )
    normalized_report = _verify_envelope(
        report,
        schema=REPORT_SCHEMA,
        attestation_schema=REPORT_ATTESTATION_SCHEMA,
        hash_field="report_sha256",
        trusted_evaluator_keys=trusted,
    )
    selected = list(normalized_report["selection"]["selected_probe_ids"])
    if not selected:
        raise OpenWorldGuardError("evidence requires a non-empty selected design")
    if set(observed_responses) != set(selected):
        raise OpenWorldGuardError(
            "observed responses must exactly match selected probe IDs"
        )
    problem = normalized_report["problem"]
    probe_by_id = {item["probe_id"]: item for item in problem["probes"]}
    expected_invariants = [
        probe_id
        for probe_id in selected
        if int(probe_by_id[probe_id]["invariant_dimension"]) > 0
    ]
    invariant_values = observed_invariant_residuals or {}
    if set(invariant_values) != set(expected_invariants):
        raise OpenWorldGuardError(
            "observed invariant residuals must exactly match selected invariant probes"
        )
    responses = [
        {
            "probe_id": probe_id,
            "response": _encode_complex_vector(
                _response_vector(
                    observed_responses[probe_id],
                    f"observed response: {probe_id}",
                    expected_dimension=int(
                        probe_by_id[probe_id]["measurement_dimension"]
                    ),
                )
            ),
        }
        for probe_id in selected
    ]
    invariants = [
        {
            "probe_id": probe_id,
            "residual": _encode_complex_vector(
                _response_vector(
                    invariant_values[probe_id],
                    f"observed invariant: {probe_id}",
                    expected_dimension=int(
                        probe_by_id[probe_id]["invariant_dimension"]
                    ),
                )
            ),
        }
        for probe_id in expected_invariants
    ]
    provenance = problem["scientific_provenance"]
    body = {
        "schema": EVIDENCE_SCHEMA,
        "problem_sha256": report_replay["problem_sha256"],
        "source_report_sha256": report_replay["report_sha256"],
        "risk_policy_sha256": provenance["risk_policy_sha256"],
        "source_model_sha256": provenance["source_model_sha256"],
        "operator_bundle_sha256": provenance["operator_bundle_sha256"],
        "selected_probe_ids": selected,
        "responses": responses,
        "invariant_residuals": invariants,
        "provenance": {
            "solver": _nonempty_text(solver, "solver"),
            "solver_version": _nonempty_text(solver_version, "solver_version"),
            "artifact_sha256": _sha256(artifact_sha256, "artifact_sha256"),
        },
    }
    attestation = _make_attestation(
        body,
        schema=EVIDENCE_ATTESTATION_SCHEMA,
        evaluator_key_id=evaluator_key_id,
        evaluator_signing_key=key,
    )
    semantic = {**body, "evaluator_attestation": attestation}
    return {**semantic, "evidence_sha256": sha256_json(semantic)}


def _validate_evidence_content(
    report: Mapping[str, Any], evidence: Mapping[str, Any]
) -> None:
    fields = {
        "schema",
        "problem_sha256",
        "source_report_sha256",
        "risk_policy_sha256",
        "source_model_sha256",
        "operator_bundle_sha256",
        "selected_probe_ids",
        "responses",
        "invariant_residuals",
        "provenance",
        "evaluator_attestation",
        "evidence_sha256",
    }
    if set(evidence) != fields:
        raise OpenWorldGuardError("evidence fields are invalid")
    problem = report["problem"]
    provenance = problem["scientific_provenance"]
    bindings = {
        "problem_sha256": report["problem_sha256"],
        "source_report_sha256": report["report_sha256"],
        "risk_policy_sha256": provenance["risk_policy_sha256"],
        "source_model_sha256": provenance["source_model_sha256"],
        "operator_bundle_sha256": provenance["operator_bundle_sha256"],
    }
    for field, expected in bindings.items():
        if evidence.get(field) != expected:
            raise OpenWorldGuardError(f"evidence {field} binding mismatch")
    selected = report["selection"]["selected_probe_ids"]
    if evidence.get("selected_probe_ids") != selected:
        raise OpenWorldGuardError("evidence selected probes do not match report")
    probe_by_id = {item["probe_id"]: item for item in problem["probes"]}
    responses = evidence.get("responses")
    if not isinstance(responses, list) or [
        item.get("probe_id") if isinstance(item, Mapping) else None
        for item in responses
    ] != selected:
        raise OpenWorldGuardError("evidence response order is invalid")
    expected_invariants = [
        probe_id
        for probe_id in selected
        if int(probe_by_id[probe_id]["invariant_dimension"]) > 0
    ]
    invariants = evidence.get("invariant_residuals")
    if not isinstance(invariants, list) or [
        item.get("probe_id") if isinstance(item, Mapping) else None
        for item in invariants
    ] != expected_invariants:
        raise OpenWorldGuardError("evidence invariant order is invalid")
    for item in responses:
        if set(item) != {"probe_id", "response"}:
            raise OpenWorldGuardError("evidence response fields are invalid")
        probe_id = item["probe_id"]
        _decode_complex_vector(
            item["response"],
            int(probe_by_id[probe_id]["measurement_dimension"]),
            f"evidence response: {probe_id}",
        )
    for item in invariants:
        if set(item) != {"probe_id", "residual"}:
            raise OpenWorldGuardError("evidence invariant fields are invalid")
        probe_id = item["probe_id"]
        _decode_complex_vector(
            item["residual"],
            int(probe_by_id[probe_id]["invariant_dimension"]),
            f"evidence invariant: {probe_id}",
        )
    evidence_provenance = evidence.get("provenance")
    if not isinstance(evidence_provenance, Mapping) or set(evidence_provenance) != {
        "solver",
        "solver_version",
        "artifact_sha256",
    }:
        raise OpenWorldGuardError("evidence provenance is invalid")
    _nonempty_text(evidence_provenance["solver"], "solver")
    _nonempty_text(evidence_provenance["solver_version"], "solver_version")
    _sha256(evidence_provenance["artifact_sha256"], "artifact_sha256")


def _raw_evidence_vector(
    problem: Mapping[str, Any], evidence: Mapping[str, Any]
) -> np.ndarray:
    response_by_id = {item["probe_id"]: item for item in evidence["responses"]}
    invariant_by_id = {
        item["probe_id"]: item for item in evidence["invariant_residuals"]
    }
    selected = evidence["selected_probe_ids"]
    probe_by_id = {item["probe_id"]: item for item in problem["probes"]}
    measurements = [
        _decode_complex_vector(
            response_by_id[probe_id]["response"],
            int(probe_by_id[probe_id]["measurement_dimension"]),
            f"evidence response: {probe_id}",
        )
        for probe_id in selected
    ]
    invariants = [
        _decode_complex_vector(
            invariant_by_id[probe_id]["residual"],
            int(probe_by_id[probe_id]["invariant_dimension"]),
            f"evidence invariant: {probe_id}",
        )
        for probe_id in selected
        if int(probe_by_id[probe_id]["invariant_dimension"]) > 0
    ]
    return np.concatenate([*measurements, *invariants])


def _whitened_evidence(
    problem: Mapping[str, Any], evidence: Mapping[str, Any]
) -> np.ndarray:
    selected = evidence["selected_probe_ids"]
    indices = _selected_channel_indices(problem, selected)
    full_dimension = len(problem["joint_noise_model"]["channel_order"])
    covariance = _decode_complex_matrix(
        problem["joint_noise_model"]["covariance"],
        full_dimension,
        "joint noise covariance",
    )
    selected_covariance = covariance[np.ix_(indices, indices)]
    return np.linalg.solve(
        np.linalg.cholesky(selected_covariance),
        _raw_evidence_vector(problem, evidence),
    )


def _invariant_distance(
    problem: Mapping[str, Any],
    evidence: Mapping[str, Any],
    hypothesis_id: str,
) -> float:
    selected = evidence["selected_probe_ids"]
    probe_by_id = {item["probe_id"]: item for item in problem["probes"]}
    invariant_probe_ids = [
        item
        for item in selected
        if int(probe_by_id[item]["invariant_dimension"]) > 0
    ]
    if not invariant_probe_ids:
        return 0.0
    global_order = problem["joint_noise_model"]["channel_order"]
    channel_indices = [
        index
        for index, channel in enumerate(global_order)
        if channel.split("/", 1)[0] in invariant_probe_ids
        and "/invariant/" in channel
    ]
    full_covariance = _decode_complex_matrix(
        problem["joint_noise_model"]["covariance"],
        len(global_order),
        "joint noise covariance",
    )
    covariance = full_covariance[np.ix_(channel_indices, channel_indices)]
    observed_by_id = {
        item["probe_id"]: item for item in evidence["invariant_residuals"]
    }
    hypothesis = next(
        item
        for item in problem["known_hypotheses"]
        if item["hypothesis_id"] == hypothesis_id
    )
    observed = np.concatenate(
        [
            _decode_complex_vector(
                observed_by_id[probe_id]["residual"],
                int(probe_by_id[probe_id]["invariant_dimension"]),
                f"observed invariant: {probe_id}",
            )
            for probe_id in invariant_probe_ids
        ]
    )
    expected = np.concatenate(
        [
            _item_vector(
                hypothesis["invariant_residuals"], probe_id, "residual"
            )
            for probe_id in invariant_probe_ids
        ]
    )
    return float(
        np.linalg.norm(
            np.linalg.solve(np.linalg.cholesky(covariance), observed - expected)
        )
    )


def _union_scope_fits(
    problem: Mapping[str, Any],
    known: Mapping[str, np.ndarray],
    unknown: np.ndarray,
    observation: np.ndarray,
) -> list[dict[str, Any]]:
    parameter_ids = [item["parameter_id"] for item in _parameter_models(problem)]
    fits = []
    for hypothesis_id in sorted(known):
        fit = _bounded_affine_fit(
            unknown, observation - known[hypothesis_id], problem
        )
        fits.append(
            {
                "base_hypothesis_id": hypothesis_id,
                "converged": bool(fit["converged"]),
                "status": int(fit["status"]),
                "whitened_residual_norm": float(fit["residual_norm"]),
                "normalized_parameter_norm": float(
                    fit["normalized_parameter_norm"]
                ),
                "optimality": float(fit["optimality"]),
                "parameter_coefficients": [
                    {
                        "parameter_id": parameter_id,
                        "coefficient": _stable_float(float(value)),
                    }
                    for parameter_id, value in zip(
                        parameter_ids, fit["coefficients"]
                    )
                ],
            }
        )
    return sorted(
        fits,
        key=lambda item: (
            item["whitened_residual_norm"],
            item["base_hypothesis_id"],
        ),
    )


def _classify(
    report: Mapping[str, Any],
    evidence: Mapping[str, Any],
    *,
    trusted_evaluator_keys: Mapping[str, bytes],
) -> dict[str, Any]:
    replay_open_world_guard(report, trusted_evaluator_keys=trusted_evaluator_keys)
    normalized_report = _verify_envelope(
        report,
        schema=REPORT_SCHEMA,
        attestation_schema=REPORT_ATTESTATION_SCHEMA,
        hash_field="report_sha256",
        trusted_evaluator_keys=trusted_evaluator_keys,
    )
    normalized_evidence = _verify_envelope(
        evidence,
        schema=EVIDENCE_SCHEMA,
        attestation_schema=EVIDENCE_ATTESTATION_SCHEMA,
        hash_field="evidence_sha256",
        trusted_evaluator_keys=trusted_evaluator_keys,
    )
    _validate_evidence_content(normalized_report, normalized_evidence)
    problem = normalized_report["problem"]
    selected = normalized_report["selection"]["selected_probe_ids"]
    observation = _whitened_evidence(problem, normalized_evidence)
    known, unknown, _, _ = _whitened_models(problem, selected)
    distances = sorted(
        (float(np.linalg.norm(observation - value)), hypothesis_id)
        for hypothesis_id, value in known.items()
    )
    nearest_distance, nearest_id = distances[0]
    runner_up_distance = distances[1][0] if len(distances) > 1 else math.inf
    runner_margin = runner_up_distance - nearest_distance
    invariant_distance = _invariant_distance(
        problem, normalized_evidence, nearest_id
    )
    scope_fits = _union_scope_fits(problem, known, unknown, observation)
    best_fit = scope_fits[0]
    policy = problem["classification_policy"]
    remainder = _aggregate_remainder(problem)
    scope_limit = float(policy["maximum_declared_scope_residual"]) + remainder
    tie_limit = max(
        float(policy["exact_tie_tolerance"]), _resolution(problem)[0]
    )
    confounded_targets = {
        item["target_hypothesis_id"]
        for item in normalized_report["observability"][
            "selected_unknown_known_confounds"
        ]
    }
    unresolved_alias_targets = {
        hypothesis_id
        for item in normalized_report["observability"]["selected_known_aliases"]
        for hypothesis_id in (
            item["left_hypothesis_id"],
            item["right_hypothesis_id"],
        )
    }

    classified_id: str | None = None
    known_compatible = bool(
        nearest_distance <= float(policy["maximum_known_residual"])
        and invariant_distance <= float(policy["maximum_invariant_residual"])
    )
    if normalized_report["terminal"] not in {
        "certified",
        "partially_observable",
    }:
        terminal = "outside_certified_scope"
        reason = "selected_design_lacks_a_valid_open_world_certificate"
    elif not all(item["converged"] for item in scope_fits):
        terminal = "outside_certified_scope"
        reason = "bounded_union_scope_solver_did_not_converge"
    elif best_fit["whitened_residual_norm"] > scope_limit:
        terminal = "outside_certified_scope"
        reason = "observation_outside_bounded_union_of_affine_models"
    elif len(distances) > 1 and abs(runner_margin) <= tie_limit:
        terminal = "ambiguous"
        reason = "exact_or_numerically_unresolved_known_hypothesis_tie"
    elif known_compatible and nearest_id in confounded_targets:
        terminal = "outside_certified_scope"
        reason = "nearest_known_hypothesis_is_confounded_by_declared_unknown"
    elif known_compatible and nearest_id in unresolved_alias_targets:
        terminal = "ambiguous"
        reason = "nearest_known_hypothesis_is_below_preregistered_separation"
    elif known_compatible and runner_margin < float(
        policy["minimum_runner_up_margin"]
    ):
        terminal = "ambiguous"
        reason = "known_hypotheses_within_preregistered_runner_up_margin"
    elif known_compatible:
        clean_id = problem["design_policy"]["clean_hypothesis_id"]
        terminal = "clean" if nearest_id == clean_id else "known"
        classified_id = nearest_id
        reason = "unique_unconfounded_known_prototype_within_preregistered_gates"
    elif best_fit["normalized_parameter_norm"] < float(
        policy["minimum_unknown_parameter_norm"]
    ):
        terminal = "ambiguous"
        reason = "bounded_union_fit_has_unresolved_parameter_amplitude"
    elif nearest_distance - remainder <= float(policy["maximum_known_residual"]):
        terminal = "ambiguous"
        reason = "unknown_response_not_separated_after_remainder_bound"
    else:
        terminal = "unknown_detected"
        reason = "resolved_bounded_unknown_inside_preregistered_union_scope"

    body = {
        "schema": CLASSIFICATION_SCHEMA,
        "problem_sha256": normalized_report["problem_sha256"],
        "source_report_sha256": normalized_report["report_sha256"],
        "source_evidence_sha256": normalized_evidence["evidence_sha256"],
        "risk_policy_sha256": problem["scientific_provenance"][
            "risk_policy_sha256"
        ],
        "source_model_sha256": problem["scientific_provenance"][
            "source_model_sha256"
        ],
        "operator_bundle_sha256": problem["scientific_provenance"][
            "operator_bundle_sha256"
        ],
        "terminal": terminal,
        "classified_hypothesis_id": classified_id,
        "reason": reason,
        "metrics": {
            "nearest_known_hypothesis_id": nearest_id,
            "nearest_known_residual": _stable_float(nearest_distance),
            "runner_up_margin": None
            if math.isinf(runner_margin)
            else _stable_float(runner_margin),
            "invariant_residual_to_nearest_known": _stable_float(
                invariant_distance
            ),
            "best_union_base_hypothesis_id": best_fit["base_hypothesis_id"],
            "best_union_scope_residual": _stable_float(
                float(best_fit["whitened_residual_norm"])
            ),
            "bounded_union_scope_limit_including_remainder": _stable_float(
                scope_limit
            ),
            "best_union_normalized_parameter_norm": _stable_float(
                float(best_fit["normalized_parameter_norm"])
            ),
            "best_union_parameter_coefficients": best_fit[
                "parameter_coefficients"
            ],
        },
        "claims": {
            "runtime_threshold_overrides_used": False,
            "heldout_label_used_in_decision": False,
            "universal_open_world_detection": False,
            "decision_limited_to_signed_bounded_union_scope": True,
            "clean_or_known_proves_unknown_absence": False,
        },
    }
    key_id = normalized_evidence["evaluator_attestation"]["evaluator_key_id"]
    key = _trusted_key(trusted_evaluator_keys[key_id], f"trusted key: {key_id}")
    attestation = _make_attestation(
        body,
        schema=CLASSIFICATION_ATTESTATION_SCHEMA,
        evaluator_key_id=key_id,
        evaluator_signing_key=key,
    )
    semantic = {**body, "evaluator_attestation": attestation}
    return {**semantic, "classification_sha256": sha256_json(semantic)}


def classify_open_world_observation(
    report: Mapping[str, Any],
    evidence: Mapping[str, Any],
    *,
    trusted_evaluator_keys: Mapping[str, bytes],
) -> dict[str, Any]:
    """Apply only the classification policy preregistered in ``report``."""

    return _classify(
        report, evidence, trusted_evaluator_keys=trusted_evaluator_keys
    )


def replay_open_world_classification(
    decision: Mapping[str, Any],
    report: Mapping[str, Any],
    evidence: Mapping[str, Any],
    *,
    trusted_evaluator_keys: Mapping[str, bytes],
) -> dict[str, Any]:
    normalized = _verify_envelope(
        decision,
        schema=CLASSIFICATION_SCHEMA,
        attestation_schema=CLASSIFICATION_ATTESTATION_SCHEMA,
        hash_field="classification_sha256",
        trusted_evaluator_keys=trusted_evaluator_keys,
    )
    expected = _classify(
        report, evidence, trusted_evaluator_keys=trusted_evaluator_keys
    )
    if canonical_json_bytes(expected) != canonical_json_bytes(normalized):
        raise OpenWorldGuardError(
            "open-world classification semantic replay mismatch"
        )
    return {
        "valid": True,
        "terminal": normalized["terminal"],
        "classified_hypothesis_id": normalized["classified_hypothesis_id"],
        "classification_sha256": normalized["classification_sha256"],
    }


__all__ = [
    "ALGORITHM",
    "CLASSIFICATION_SCHEMA",
    "CLASSIFICATION_TERMINALS",
    "ClassificationPolicy",
    "EVIDENCE_SCHEMA",
    "JointNoiseModel",
    "NumericalResolutionPolicy",
    "OpenWorldGuardError",
    "OpenWorldProbe",
    "PROBLEM_SCHEMA",
    "PROBE_SCHEMA",
    "REPORT_SCHEMA",
    "UnknownParameterModel",
    "build_open_world_evidence",
    "canonical_json_bytes",
    "classify_open_world_observation",
    "compile_open_world_guard",
    "replay_open_world_classification",
    "replay_open_world_guard",
    "sha256_json",
]
