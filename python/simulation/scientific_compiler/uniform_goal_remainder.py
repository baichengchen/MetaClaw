"""Target-weighted uniform output-remainder certificates for affine systems.

This module certifies a narrow finite-dimensional statement.  For a supplied
affine path

    A(e) = A + e D,  b(e) = b + e f,  C(e) = C + e G,

it bounds the whitened first-order output remainder for every real
``|e| <= radius``.  The certificate is conditional on the supplied matrices,
covariance, units, and ordinary floating-point direct solves.  It does not
establish that a physical model is affine, validate Maxwell physics, include
covariance-estimation uncertainty, or provide directed-rounding interval
arithmetic.
"""

from __future__ import annotations

import hashlib
import hmac
import math
from fractions import Fraction
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu

from metaclaw_core.canonical_yaml import normalized_yaml_text as canonical_yaml, normalized_yaml_identity as yaml_identity


REPORT_SCHEMA = "metaclaw.uniform-goal-remainder-report/2.2"
PROBLEM_SCHEMA = "metaclaw.uniform-goal-remainder-problem/2.0"
POLICY_SCHEMA = "metaclaw.uniform-goal-remainder-policy/2.0"
INTEGRITY_SCHEMA = "metaclaw.uniform-goal-remainder-integrity/2.1"
ALGORITHM_ID = "target-weighted-neumann-output-moment/1.2"


class UniformGoalRemainderError(ValueError):
    """Raised when a certificate input or retained report is invalid."""


def _canonicalize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _canonicalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, np.generic):
        return _canonicalize(value.item())
    if isinstance(value, float):
        if not math.isfinite(value):
            raise UniformGoalRemainderError("non-finite values cannot be committed")
        return 0.0 if value == 0.0 else float(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise UniformGoalRemainderError(
        f"unsupported canonical value: {type(value).__name__}"
    )


def _canonical_bytes(value: Any) -> bytes:
    return canonical_yaml(_canonicalize(value)).encode("utf-8")


def _sha256_json(value: Any) -> str:
    return yaml_identity(_canonicalize(value))[1]


def _complex_scalar(value: complex) -> list[float]:
    item = complex(value)
    if not math.isfinite(item.real) or not math.isfinite(item.imag):
        raise UniformGoalRemainderError("matrix values must be finite")
    return [float(item.real), float(item.imag)]


def _encode_array(value: np.ndarray) -> dict[str, Any]:
    array = np.asarray(value, dtype=np.complex128)
    if not np.all(np.isfinite(array)):
        raise UniformGoalRemainderError("array values must be finite")
    return {
        "schema": "metaclaw.complex-array/2.0",
        "shape": list(array.shape),
        "values": [_complex_scalar(item) for item in array.reshape(-1)],
    }


def _decode_array(value: Mapping[str, Any]) -> np.ndarray:
    if not isinstance(value, Mapping) or set(value) != {"schema", "shape", "values"}:
        raise UniformGoalRemainderError("encoded array fields are invalid")
    if value.get("schema") != "metaclaw.complex-array/2.0":
        raise UniformGoalRemainderError("encoded array schema is invalid")
    shape = value.get("shape")
    values = value.get("values")
    if (
        not isinstance(shape, list)
        or not shape
        or any(not isinstance(item, int) or item < 0 for item in shape)
        or not isinstance(values, list)
        or math.prod(shape) != len(values)
    ):
        raise UniformGoalRemainderError("encoded array dimensions are invalid")
    decoded: list[complex] = []
    for item in values:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or any(not isinstance(part, (int, float)) for part in item)
        ):
            raise UniformGoalRemainderError("encoded complex value is invalid")
        number = complex(float(item[0]), float(item[1]))
        if not math.isfinite(number.real) or not math.isfinite(number.imag):
            raise UniformGoalRemainderError("encoded complex value is non-finite")
        decoded.append(number)
    return np.asarray(decoded, dtype=np.complex128).reshape(tuple(shape))


def _encode_matrix(value: Any) -> dict[str, Any]:
    if sparse.issparse(value):
        matrix = sparse.csr_matrix(value, dtype=np.complex128)
        matrix.sum_duplicates()
        matrix.sort_indices()
        if not np.all(np.isfinite(matrix.data)):
            raise UniformGoalRemainderError("sparse matrix values must be finite")
        return {
            "schema": "metaclaw.complex-csr/2.0",
            "shape": list(matrix.shape),
            "indptr": [int(item) for item in matrix.indptr],
            "indices": [int(item) for item in matrix.indices],
            "data": [_complex_scalar(item) for item in matrix.data],
        }
    return _encode_array(np.asarray(value, dtype=np.complex128))


def _decode_matrix(value: Mapping[str, Any]) -> np.ndarray | sparse.csr_matrix:
    if not isinstance(value, Mapping):
        raise UniformGoalRemainderError("encoded matrix is invalid")
    if value.get("schema") == "metaclaw.complex-array/2.0":
        return _decode_array(value)
    if set(value) != {"schema", "shape", "indptr", "indices", "data"}:
        raise UniformGoalRemainderError("encoded sparse matrix fields are invalid")
    if value.get("schema") != "metaclaw.complex-csr/2.0":
        raise UniformGoalRemainderError("encoded sparse matrix schema is invalid")
    shape = value.get("shape")
    indptr = value.get("indptr")
    indices = value.get("indices")
    data = value.get("data")
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(not isinstance(item, int) or item < 0 for item in shape)
        or not isinstance(indptr, list)
        or len(indptr) != shape[0] + 1
        or not isinstance(indices, list)
        or not isinstance(data, list)
        or len(indices) != len(data)
    ):
        raise UniformGoalRemainderError("encoded sparse matrix dimensions are invalid")
    decoded = []
    for item in data:
        if not isinstance(item, list) or len(item) != 2:
            raise UniformGoalRemainderError("encoded sparse value is invalid")
        decoded.append(complex(float(item[0]), float(item[1])))
    matrix = sparse.csr_matrix(
        (np.asarray(decoded), np.asarray(indices), np.asarray(indptr)),
        shape=tuple(shape),
        dtype=np.complex128,
    )
    matrix.sum_duplicates()
    matrix.sort_indices()
    if not np.all(np.isfinite(matrix.data)):
        raise UniformGoalRemainderError("encoded sparse values are non-finite")
    return matrix


def _dense(value: Any) -> np.ndarray:
    if sparse.issparse(value):
        return sparse.csr_matrix(value, dtype=np.complex128).toarray()
    return np.asarray(value, dtype=np.complex128)


def _normalize_vector(value: Any, *, size: int, name: str) -> np.ndarray:
    vector = _dense(value).reshape(-1)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise UniformGoalRemainderError(
            f"{name} must be a finite vector of length {size}"
        )
    return vector


def _solve_factory(operator: Any):
    if sparse.issparse(operator):
        factor = splu(sparse.csc_matrix(operator, dtype=np.complex128))

        def solve(rhs: np.ndarray) -> np.ndarray:
            return np.asarray(factor.solve(np.asarray(rhs, dtype=np.complex128)))

        return solve
    matrix = np.asarray(operator, dtype=np.complex128)

    def solve(rhs: np.ndarray) -> np.ndarray:
        return np.asarray(
            linalg.solve(matrix, np.asarray(rhs, dtype=np.complex128), assume_a="gen")
        )

    return solve


def _gamma(operation_count: int) -> float:
    if operation_count < 1:
        return 0.0
    if operation_count >= 2**52:
        return math.inf
    exact = Fraction(operation_count, 2**53 - operation_count)
    candidate = float(exact)
    if Fraction.from_float(candidate) < exact:
        candidate = math.nextafter(candidate, math.inf)
    return candidate


def _up(value: float, *, operations: int = 1) -> float:
    if math.isnan(value) or value < 0:
        raise UniformGoalRemainderError("cannot outward-round an invalid value")
    if math.isinf(value):
        return value
    count = max(operations, 1)
    relative_factor = Fraction(1) + Fraction.from_float(_gamma(count))
    exact_upper = Fraction.from_float(
        value
    ) * relative_factor + count * Fraction.from_float(float(np.nextafter(0.0, 1.0)))
    try:
        inflated = float(exact_upper)
    except OverflowError:
        return math.inf
    if math.isinf(inflated):
        return math.inf
    if Fraction.from_float(inflated) < exact_upper:
        inflated = math.nextafter(inflated, math.inf)
    return inflated


def _safe_sum_up(values: Sequence[float]) -> float:
    if any(math.isnan(item) or item < 0 for item in values):
        raise UniformGoalRemainderError("cannot sum invalid nonnegative values")
    if any(math.isinf(item) for item in values):
        return math.inf
    exact = sum((Fraction.from_float(item) for item in values), Fraction())
    try:
        candidate = float(exact)
    except OverflowError:
        return math.inf
    if Fraction.from_float(candidate) < exact:
        candidate = math.nextafter(candidate, math.inf)
    return candidate


def _safe_product_up(*values: float) -> float:
    if any(math.isnan(item) or item < 0 for item in values):
        raise UniformGoalRemainderError("cannot multiply invalid nonnegative values")
    if any(math.isinf(item) for item in values):
        return math.inf
    if any(item == 0 for item in values):
        return 0.0
    exact = Fraction(1)
    for item in values:
        exact *= Fraction.from_float(item)
    try:
        candidate = float(exact)
    except OverflowError:
        return math.inf
    if math.isinf(candidate):
        return math.inf
    if candidate == 0.0:
        return float(np.nextafter(0.0, 1.0))
    if Fraction.from_float(candidate) < exact:
        candidate = math.nextafter(candidate, math.inf)
    return candidate


def _safe_divide_up(numerator: float, denominator: float) -> float:
    if denominator <= 0 or math.isnan(denominator):
        return math.inf
    if math.isinf(numerator):
        return math.inf
    exact = Fraction.from_float(numerator) / Fraction.from_float(denominator)
    try:
        candidate = float(exact)
    except OverflowError:
        return math.inf
    if math.isinf(candidate):
        return math.inf
    if candidate == 0.0 and numerator > 0.0:
        return float(np.nextafter(0.0, 1.0))
    if Fraction.from_float(candidate) < exact:
        candidate = math.nextafter(candidate, math.inf)
    return candidate


def _stable_l2_up(value: Any) -> float:
    vector = np.asarray(value, dtype=np.complex128).reshape(-1)
    if not np.all(np.isfinite(vector)):
        return math.inf
    norm = float(linalg.norm(vector, ord=2))
    return _up(norm, operations=max(8 * vector.size, 1))


def _norm1_up(value: Any) -> float:
    array = np.asarray(value, dtype=np.complex128)
    if not np.all(np.isfinite(array)):
        return math.inf
    if array.ndim == 1:
        norm = float(linalg.norm(array, ord=1))
        operations = max(4 * array.size, 1)
    elif array.ndim == 2:
        norm = float(linalg.norm(array, ord=1))
        operations = max(4 * array.shape[0], 1)
    else:
        raise UniformGoalRemainderError("1-norm input must be a vector or matrix")
    return _up(norm, operations=operations)


def _induced_1_to_2_up(value: Any) -> float:
    matrix = np.asarray(value, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[1] < 1:
        raise UniformGoalRemainderError("target map must be a nonempty matrix")
    return max(_stable_l2_up(matrix[:, column]) for column in range(matrix.shape[1]))


def _matmul_roundoff_1_up(left: Any, right: Any) -> float:
    left_array = np.asarray(left, dtype=np.complex128)
    right_array = np.asarray(right, dtype=np.complex128)
    if left_array.ndim != 2 or right_array.ndim not in (1, 2):
        raise UniformGoalRemainderError("matrix-product enclosure shapes are invalid")
    inner = left_array.shape[1]
    if right_array.shape[0] != inner:
        raise UniformGoalRemainderError("matrix-product enclosure dimensions mismatch")
    operation_count = max(8 * inner + 8, 1)
    return _safe_sum_up(
        [
            _safe_product_up(
                _gamma(operation_count),
                _norm1_up(left_array),
                _norm1_up(right_array),
            ),
            _safe_product_up(
                float(np.nextafter(0.0, 1.0)),
                float(operation_count),
                float(left_array.shape[0]),
            ),
        ]
    )


def _residual_norm_1_up(left: Any, solution: Any, right: Any) -> float:
    left_array = np.asarray(left, dtype=np.complex128)
    solution_array = np.asarray(solution, dtype=np.complex128)
    right_array = np.asarray(right, dtype=np.complex128)
    residual = left_array @ solution_array - right_array
    computed = _norm1_up(residual)
    product_roundoff = _matmul_roundoff_1_up(left_array, solution_array)
    subtraction_roundoff = _safe_product_up(
        _gamma(8),
        _safe_sum_up(
            [
                _safe_product_up(_norm1_up(left_array), _norm1_up(solution_array)),
                _norm1_up(right_array),
            ]
        ),
    )
    return _safe_sum_up([computed, product_roundoff, subtraction_roundoff])


def _target_matmul_roundoff_up(left: Any, right: Any) -> float:
    left_array = np.asarray(left, dtype=np.complex128)
    right_array = np.asarray(right, dtype=np.complex128)
    inner = left_array.shape[1]
    operation_count = max(8 * inner + 8, 1)
    return _safe_sum_up(
        [
            _safe_product_up(
                _gamma(operation_count),
                _induced_1_to_2_up(left_array),
                _norm1_up(right_array),
            ),
            _safe_product_up(
                float(np.nextafter(0.0, 1.0)),
                float(operation_count),
                math.sqrt(float(left_array.shape[0])),
            ),
        ]
    )


def _validate_units(units: Mapping[str, Any], output_count: int) -> dict[str, Any]:
    if not isinstance(units, Mapping) or set(units) != {
        "parameter",
        "state",
        "residual",
        "outputs",
        "covariance_outputs",
    }:
        raise UniformGoalRemainderError("units contract fields are invalid")
    normalized = _canonicalize(units)
    if any(
        not isinstance(normalized[key], str) or not normalized[key]
        for key in ("parameter", "state", "residual")
    ):
        raise UniformGoalRemainderError("base units must be non-empty strings")
    outputs = normalized["outputs"]
    covariance_outputs = normalized["covariance_outputs"]
    if (
        not isinstance(outputs, list)
        or len(outputs) != output_count
        or any(not isinstance(item, str) or not item for item in outputs)
        or covariance_outputs != outputs
    ):
        raise UniformGoalRemainderError(
            "output and covariance units must match every output channel"
        )
    return normalized


def _problem(
    operator_a: Any,
    source_b: Any,
    observation_c: Any,
    delta_a: Any,
    delta_b: Any,
    delta_c: Any,
    covariance: Any,
    units: Mapping[str, Any],
) -> dict[str, Any]:
    body = {
        "schema": PROBLEM_SCHEMA,
        "operator_a": _encode_matrix(operator_a),
        "source_b": _encode_array(np.asarray(_dense(source_b)).reshape(-1)),
        "observation_c": _encode_matrix(observation_c),
        "delta_a": _encode_matrix(delta_a),
        "delta_b": _encode_array(np.asarray(_dense(delta_b)).reshape(-1)),
        "delta_c": _encode_matrix(delta_c),
        "covariance": _encode_array(np.asarray(_dense(covariance))),
        "units": _canonicalize(units),
        "affine_path_contract": {
            "operator": "A(epsilon)=A+epsilon*D",
            "source": "b(epsilon)=b+epsilon*f",
            "observation": "C(epsilon)=C+epsilon*G",
            "epsilon_field": "real",
        },
    }
    return {**body, "problem_sha256": _sha256_json(body)}


def _policy(
    *,
    radius: float,
    m: int,
    validation_epsilons: Sequence[float],
    maximum_condition_number: float,
    solve_residual_tolerance: float,
    maximum_dimension: int,
) -> dict[str, Any]:
    body = {
        "schema": POLICY_SCHEMA,
        "algorithm_id": ALGORITHM_ID,
        "radius": float(radius),
        "moment_order": int(m),
        "validation_epsilons": [float(item) for item in validation_epsilons],
        "maximum_condition_number": float(maximum_condition_number),
        "solve_residual_tolerance": float(solve_residual_tolerance),
        "maximum_dimension": int(maximum_dimension),
        "validation_is_certificate_input": False,
    }
    return {**body, "policy_sha256": _sha256_json(body)}


def _validate_problem_and_policy(
    problem: Mapping[str, Any], policy: Mapping[str, Any]
) -> None:
    problem_fields = {
        "schema",
        "operator_a",
        "source_b",
        "observation_c",
        "delta_a",
        "delta_b",
        "delta_c",
        "covariance",
        "units",
        "affine_path_contract",
        "problem_sha256",
    }
    policy_fields = {
        "schema",
        "algorithm_id",
        "radius",
        "moment_order",
        "validation_epsilons",
        "maximum_condition_number",
        "solve_residual_tolerance",
        "maximum_dimension",
        "validation_is_certificate_input",
        "policy_sha256",
    }
    if not isinstance(problem, Mapping) or set(problem) != problem_fields:
        raise UniformGoalRemainderError("problem fields are invalid")
    if problem.get("schema") != PROBLEM_SCHEMA:
        raise UniformGoalRemainderError("problem schema is invalid")
    problem_body = {
        key: item for key, item in problem.items() if key != "problem_sha256"
    }
    if problem.get("problem_sha256") != _sha256_json(problem_body):
        raise UniformGoalRemainderError("problem SHA-256 mismatch")
    if problem.get("affine_path_contract") != {
        "operator": "A(epsilon)=A+epsilon*D",
        "source": "b(epsilon)=b+epsilon*f",
        "observation": "C(epsilon)=C+epsilon*G",
        "epsilon_field": "real",
    }:
        raise UniformGoalRemainderError("affine path contract is invalid")
    if not isinstance(policy, Mapping) or set(policy) != policy_fields:
        raise UniformGoalRemainderError("policy fields are invalid")
    if (
        policy.get("schema") != POLICY_SCHEMA
        or policy.get("algorithm_id") != ALGORITHM_ID
        or policy.get("validation_is_certificate_input") is not False
    ):
        raise UniformGoalRemainderError("policy semantics are invalid")
    policy_body = {key: item for key, item in policy.items() if key != "policy_sha256"}
    if policy.get("policy_sha256") != _sha256_json(policy_body):
        raise UniformGoalRemainderError("policy SHA-256 mismatch")
    if (
        not isinstance(policy.get("radius"), (int, float))
        or isinstance(policy.get("radius"), bool)
        or not math.isfinite(float(policy["radius"]))
        or float(policy["radius"]) <= 0
        or policy.get("moment_order") not in (1, 2)
        or isinstance(policy.get("moment_order"), bool)
        or not isinstance(policy.get("maximum_dimension"), int)
        or isinstance(policy.get("maximum_dimension"), bool)
        or int(policy["maximum_dimension"]) < 1
        or not isinstance(policy.get("validation_epsilons"), list)
        or not isinstance(policy.get("maximum_condition_number"), (int, float))
        or isinstance(policy.get("maximum_condition_number"), bool)
        or not math.isfinite(float(policy["maximum_condition_number"]))
        or float(policy["maximum_condition_number"]) < 1
        or not isinstance(policy.get("solve_residual_tolerance"), (int, float))
        or isinstance(policy.get("solve_residual_tolerance"), bool)
        or not math.isfinite(float(policy["solve_residual_tolerance"]))
        or float(policy["solve_residual_tolerance"]) <= 0
        or any(
            not isinstance(item, (int, float))
            or isinstance(item, bool)
            or not math.isfinite(float(item))
            or abs(float(item)) > float(policy["radius"])
            for item in policy.get("validation_epsilons", [])
        )
    ):
        raise UniformGoalRemainderError("policy values are invalid")


def _claims(terminal: str) -> dict[str, bool]:
    return {
        "uniform_for_every_real_epsilon_in_declared_affine_interval": (
            terminal == "certified"
        ),
        "validation_samples_used_to_form_certificate": False,
        "non_affine_paths_covered": False,
        "covariance_estimation_uncertainty_covered": False,
        "directed_rounding_interval_proof": False,
        "maxwell_physics_certified": False,
        "native_performance_claim": False,
        "hmac_integrity_not_physical_truth": True,
    }


def _limitations() -> dict[str, str]:
    return {
        "scope": "finite-dimensional supplied affine A/b/C path and supplied covariance",
        "floating_point": (
            "residual- and roundoff-inflated binary64 bounds; no directed-rounding interval proof"
        ),
        "provenance": (
            "shared-key HMAC binds retained content but does not establish physical truth"
        ),
    }


def _compile_normalized(
    problem: Mapping[str, Any], policy: Mapping[str, Any]
) -> dict[str, Any]:
    _validate_problem_and_policy(problem, policy)
    A = _decode_matrix(problem["operator_a"])
    D = _decode_matrix(problem["delta_a"])
    C = _dense(_decode_matrix(problem["observation_c"]))
    G = _dense(_decode_matrix(problem["delta_c"]))
    covariance = _decode_array(problem["covariance"])
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise UniformGoalRemainderError("operator_a must be square")
    n = A.shape[0]
    if n < 1 or n > int(policy["maximum_dimension"]):
        raise UniformGoalRemainderError("system dimension is outside policy")
    b = _normalize_vector(_decode_array(problem["source_b"]), size=n, name="source_b")
    f = _normalize_vector(_decode_array(problem["delta_b"]), size=n, name="delta_b")
    if D.shape != (n, n) or C.ndim != 2 or C.shape[1] != n or G.shape != C.shape:
        raise UniformGoalRemainderError(
            "operator/output perturbation shapes are invalid"
        )
    p = C.shape[0]
    if p < 1 or covariance.shape != (p, p):
        raise UniformGoalRemainderError("covariance shape is invalid")
    _validate_units(problem["units"], p)
    if not np.array_equal(covariance, covariance.conj().T):
        raise UniformGoalRemainderError("covariance must be Hermitian")
    try:
        chol = linalg.cholesky(covariance, lower=True)
    except linalg.LinAlgError as exc:
        raise UniformGoalRemainderError("covariance must be positive definite") from exc
    covariance_condition = _up(float(np.linalg.cond(covariance)), operations=64 * p)
    if not math.isfinite(covariance_condition):
        raise UniformGoalRemainderError("covariance condition number is invalid")

    base = {
        "symmetric_parameter_domain": True,
        "radius": float(policy["radius"]),
        "moment_order": int(policy["moment_order"]),
        "condition_number_upper_bound": None,
        "covariance_condition_number": covariance_condition,
        "admissible": False,
        "uniform_whitened_l2_remainder_bound": None,
        "uniform_covariance_mahalanobis_l2_remainder_bound": None,
        "neumann": None,
        "coefficient_terms": [],
        "tail": None,
    }
    if covariance_condition > float(policy["maximum_condition_number"]):
        return {"terminal": "ill_conditioned", "certificate": base, "validation": []}
    try:
        solve = _solve_factory(A)
        A_dense = _dense(A)
        D_dense = _dense(D)
        inverse_approximation = solve(np.eye(n, dtype=np.complex128))
        inverse_residual = _residual_norm_1_up(
            A_dense, inverse_approximation, np.eye(n, dtype=np.complex128)
        )
        if not math.isfinite(inverse_residual) or inverse_residual >= 1.0:
            return {
                "terminal": "insufficient_evidence",
                "certificate": {
                    **base,
                    "approximate_inverse_residual_upper_bound": inverse_residual,
                },
                "validation": [],
            }
        inverse_norm_upper = _safe_divide_up(
            _norm1_up(inverse_approximation), 1.0 - inverse_residual
        )
        condition_number_upper = _safe_product_up(
            _norm1_up(A_dense), inverse_norm_upper
        )
        base["condition_number_upper_bound"] = condition_number_upper
        if not math.isfinite(condition_number_upper) or condition_number_upper > float(
            policy["maximum_condition_number"]
        ):
            return {
                "terminal": "ill_conditioned",
                "certificate": {
                    **base,
                    "approximate_inverse_residual_upper_bound": inverse_residual,
                },
                "validation": [],
            }
        u = solve(b)
        T = solve(D_dense)
        rhs_v = f - D_dense @ u
        v = solve(rhs_v)
    except (linalg.LinAlgError, RuntimeError, ValueError) as exc:
        return {
            "terminal": "singular_operator",
            "certificate": {**base, "failure": str(exc)},
            "validation": [],
        }
    if any(not np.all(np.isfinite(item)) for item in (inverse_approximation, u, T, v)):
        return {
            "terminal": "insufficient_evidence",
            "certificate": base,
            "validation": [],
        }

    u_residual = _residual_norm_1_up(A_dense, u, b)
    u_error = _safe_product_up(inverse_norm_upper, u_residual)
    t_residual = _residual_norm_1_up(A_dense, T, D_dense)
    t_error = _safe_product_up(inverse_norm_upper, t_residual)
    v_raw_residual = _norm1_up(A_dense @ v + D_dense @ u - f)
    v_roundoff = _safe_sum_up(
        [
            _matmul_roundoff_1_up(A_dense, v),
            _matmul_roundoff_1_up(D_dense, u),
            _safe_product_up(
                _gamma(12),
                _safe_sum_up(
                    [
                        _safe_product_up(_norm1_up(A_dense), _norm1_up(v)),
                        _safe_product_up(_norm1_up(D_dense), _norm1_up(u)),
                        _norm1_up(f),
                    ]
                ),
            ),
        ]
    )
    v_residual = _safe_sum_up([v_raw_residual, v_roundoff])
    v_error = _safe_product_up(
        inverse_norm_upper,
        _safe_sum_up([v_residual, _safe_product_up(_norm1_up(D_dense), u_error)]),
    )
    maximum_solve_residual = max(u_residual, t_residual, v_residual)
    if maximum_solve_residual > float(policy["solve_residual_tolerance"]):
        return {
            "terminal": "insufficient_evidence",
            "certificate": {
                **base,
                "approximate_inverse_residual_upper_bound": inverse_residual,
                "solve_residual_maximum_upper_bound": maximum_solve_residual,
            },
            "validation": [],
        }

    beta_computed = _norm1_up(T)
    beta_upper = _safe_sum_up([beta_computed, t_error])
    radius = float(policy["radius"])
    q = _safe_product_up(radius, beta_upper)
    denominator = math.nextafter(1.0 - q, -math.inf)
    neumann = {
        "computed_beta_induced_state_1_norm": beta_computed,
        "beta_roundoff_and_solve_error_upper_bound": t_error,
        "beta_induced_state_1_norm_upper_bound": beta_upper,
        "radius_times_beta_upper_bound": q,
        "denominator_lower_bound": denominator,
        "beta_evaluation": "residual-enclosed finite-dimensional floating evaluation",
        "directed_rounding_upper_bound": False,
    }
    if not math.isfinite(q) or q >= 1.0 or denominator <= 0:
        return {
            "terminal": "outside_certified_domain",
            "certificate": {**base, "neumann": neumann},
            "validation": [],
        }
    W = linalg.solve_triangular(chol, np.eye(p, dtype=np.complex128), lower=True)
    if not np.all(np.isfinite(W)):
        return {
            "terminal": "insufficient_evidence",
            "certificate": base,
            "validation": [],
        }
    whitened_covariance_left = W @ covariance
    whitened_covariance = whitened_covariance_left @ W.conj().T
    whitening_residual = _norm1_up(whitened_covariance - np.eye(p))
    first_product_error = _matmul_roundoff_1_up(W, covariance)
    whitening_residual = _safe_sum_up(
        [
            whitening_residual,
            _safe_product_up(first_product_error, _norm1_up(W.conj().T)),
            _matmul_roundoff_1_up(whitened_covariance_left, W.conj().T),
            _safe_product_up(
                _gamma(8),
                _safe_sum_up([_norm1_up(whitened_covariance), 1.0]),
            ),
        ]
    )
    if (
        not math.isfinite(whitening_residual)
        or whitening_residual >= 1.0
        or whitening_residual > float(policy["solve_residual_tolerance"])
    ):
        return {
            "terminal": "insufficient_evidence",
            "certificate": {
                **base,
                "covariance_whitener_residual_upper_bound": whitening_residual,
            },
            "validation": [],
        }
    whitening_denominator_lower = math.nextafter(1.0 - whitening_residual, -math.inf)
    whitening_sqrt_lower = math.nextafter(
        math.sqrt(whitening_denominator_lower), -math.inf
    )
    covariance_metric_inflation = _safe_divide_up(1.0, whitening_sqrt_lower)

    computed_ct = C @ T
    Q = G - computed_ct
    c_norm = _norm1_up(C)
    q_error = _safe_sum_up(
        [
            _safe_product_up(c_norm, t_error),
            _matmul_roundoff_1_up(C, T),
            _safe_product_up(
                _gamma(8),
                _safe_sum_up(
                    [
                        _norm1_up(G),
                        _safe_product_up(c_norm, _norm1_up(T)),
                    ]
                ),
            ),
        ]
    )
    P = W @ Q
    if not np.all(np.isfinite(Q)) or not np.all(np.isfinite(P)):
        return {
            "terminal": "insufficient_evidence",
            "certificate": {**base, "neumann": neumann},
            "validation": [],
        }
    p_norm_computed = _induced_1_to_2_up(P)
    w_norm = _induced_1_to_2_up(W)
    p_error = _safe_sum_up(
        [
            _safe_product_up(w_norm, q_error),
            _target_matmul_roundoff_up(W, Q),
        ]
    )
    p_norm_upper = _safe_sum_up([p_norm_computed, p_error])
    coefficient_terms: list[dict[str, Any]] = []
    state = v
    state_error = v_error
    bound_terms: list[float] = []
    for order in range(int(policy["moment_order"])):
        with np.errstate(over="ignore", invalid="ignore"):
            mapped = P @ state
        if not np.all(np.isfinite(mapped)):
            return {
                "terminal": "insufficient_evidence",
                "certificate": {**base, "neumann": neumann},
                "validation": [],
            }
        mapped_norm = _stable_l2_up(mapped)
        state_norm = _norm1_up(state)
        mapped_roundoff = _target_matmul_roundoff_up(P, state)
        cholesky_metric_moment_upper = _safe_sum_up(
            [
                mapped_norm,
                mapped_roundoff,
                _safe_product_up(p_norm_computed, state_error),
                _safe_product_up(p_error, _safe_sum_up([state_norm, state_error])),
            ]
        )
        moment_upper = _safe_product_up(
            covariance_metric_inflation, cholesky_metric_moment_upper
        )
        contribution = _safe_product_up(*([radius] * (order + 2)), moment_upper)
        coefficient_terms.append(
            {
                "order": order,
                "computed_cholesky_metric_output_moment_l2_norm": mapped_norm,
                "cholesky_metric_output_moment_l2_norm_upper_bound": (
                    cholesky_metric_moment_upper
                ),
                "covariance_mahalanobis_output_moment_l2_norm_upper_bound": (
                    moment_upper
                ),
                "solve_roundoff_and_whitener_inflation": moment_upper - mapped_norm,
                "full_remainder_contribution_upper_bound": contribution,
            }
        )
        bound_terms.append(contribution)
        with np.errstate(over="ignore", invalid="ignore"):
            next_state = T @ state
        if not np.all(np.isfinite(next_state)):
            return {
                "terminal": "insufficient_evidence",
                "certificate": {**base, "neumann": neumann},
                "validation": [],
            }
        next_error = _safe_sum_up(
            [
                _safe_product_up(beta_upper, state_error),
                _safe_product_up(t_error, state_norm),
                _matmul_roundoff_1_up(T, state),
            ]
        )
        state = next_state
        state_error = next_error
    terminal_state_norm = _norm1_up(state)
    terminal_state_upper = _safe_sum_up([terminal_state_norm, state_error])
    cholesky_metric_tail_bound = _safe_divide_up(
        _safe_product_up(
            *([radius] * (int(policy["moment_order"]) + 2)),
            p_norm_upper,
            terminal_state_upper,
        ),
        denominator,
    )
    tail_bound = _safe_product_up(
        covariance_metric_inflation, cholesky_metric_tail_bound
    )
    bound_terms.append(tail_bound)
    bound = _safe_sum_up(bound_terms)
    if not math.isfinite(bound):
        return {
            "terminal": "insufficient_evidence",
            "certificate": {**base, "neumann": neumann},
            "validation": [],
        }
    tail = {
        "computed_target_map_induced_1_to_2_norm": p_norm_computed,
        "target_map_error_upper_bound": p_error,
        "target_map_induced_1_to_2_norm_upper_bound": p_norm_upper,
        "computed_terminal_state_moment_1_norm": terminal_state_norm,
        "terminal_state_error_upper_bound": state_error,
        "terminal_state_moment_1_norm_upper_bound": terminal_state_upper,
        "cholesky_metric_tail_bound": cholesky_metric_tail_bound,
        "covariance_metric_inflation": covariance_metric_inflation,
        "tail_bound": tail_bound,
    }

    validation: list[dict[str, Any]] = []
    validation_failed = False
    for epsilon in policy["validation_epsilons"]:
        epsilon = float(epsilon)
        A_eps = A_dense + epsilon * D_dense
        b_eps = b + epsilon * f
        C_eps = C + epsilon * G
        try:
            u_eps = linalg.solve(A_eps, b_eps, assume_a="gen")
        except linalg.LinAlgError:
            validation.append(
                {"epsilon": epsilon, "terminal": "singular_validation_sample"}
            )
            validation_failed = True
            continue
        y = C @ u
        tangent = G @ u + C @ v
        remainder = C_eps @ u_eps - y - epsilon * tangent
        whitened = W @ remainder
        observed = _stable_l2_up(whitened)
        covered = observed <= bound
        validation_failed = validation_failed or not covered
        validation.append(
            {
                "epsilon": epsilon,
                "terminal": "evaluated",
                "whitened_l2_remainder": observed,
                "covered_by_certificate": covered,
            }
        )

    certificate = {
        **base,
        "admissible": not validation_failed,
        "uniform_whitened_l2_remainder_bound": bound,
        "uniform_covariance_mahalanobis_l2_remainder_bound": bound,
        "neumann": neumann,
        "coefficient_terms": coefficient_terms,
        "tail": tail,
        "approximate_inverse_residual_upper_bound": inverse_residual,
        "inverse_1_norm_upper_bound": inverse_norm_upper,
        "solve_residual_maximum_upper_bound": maximum_solve_residual,
        "state_error_upper_bound": u_error,
        "transfer_operator_error_upper_bound": t_error,
        "tangent_state_error_upper_bound": v_error,
        "covariance_whitener_residual_upper_bound": whitening_residual,
        "covariance_metric_inflation": covariance_metric_inflation,
        "floating_point_residual_inflation_implemented": True,
        "validation_vetoed_certificate": validation_failed,
    }
    return {
        "terminal": "insufficient_evidence" if validation_failed else "certified",
        "certificate": certificate,
        "validation": validation,
    }


def compile_uniform_goal_remainder(
    operator_a: Any,
    source_b: Any,
    observation_c: Any,
    delta_a: Any,
    delta_b: Any,
    delta_c: Any,
    covariance: Any,
    *,
    radius: float,
    m: int,
    units: Mapping[str, Any],
    evaluator_key_id: str,
    evaluator_integrity_key: bytes,
    validation_epsilons: Sequence[float] = (),
    maximum_condition_number: float = 1e12,
    solve_residual_tolerance: float = 1e-10,
    maximum_dimension: int = 512,
) -> dict[str, Any]:
    """Compile a signed-domain target-weighted output-moment certificate."""

    if (
        not isinstance(radius, (int, float))
        or isinstance(radius, bool)
        or not math.isfinite(float(radius))
        or float(radius) <= 0
    ):
        raise UniformGoalRemainderError("radius must be positive and finite")
    if not isinstance(m, int) or isinstance(m, bool) or m not in (1, 2):
        raise UniformGoalRemainderError("m must be 1 or 2")
    if (
        not isinstance(maximum_condition_number, (int, float))
        or isinstance(maximum_condition_number, bool)
        or not math.isfinite(float(maximum_condition_number))
        or float(maximum_condition_number) < 1
        or not isinstance(solve_residual_tolerance, (int, float))
        or isinstance(solve_residual_tolerance, bool)
        or not math.isfinite(float(solve_residual_tolerance))
        or float(solve_residual_tolerance) <= 0
        or not isinstance(maximum_dimension, int)
        or isinstance(maximum_dimension, bool)
        or maximum_dimension < 1
    ):
        raise UniformGoalRemainderError("certificate policy is invalid")
    if (
        not isinstance(evaluator_key_id, str)
        or not evaluator_key_id
        or not isinstance(evaluator_integrity_key, bytes)
        or len(evaluator_integrity_key) < 32
    ):
        raise UniformGoalRemainderError("integrity identity is invalid")
    if not isinstance(validation_epsilons, Sequence) or isinstance(
        validation_epsilons, (str, bytes)
    ):
        raise UniformGoalRemainderError("validation epsilons must be a sequence")
    if any(
        not isinstance(item, (int, float)) or isinstance(item, bool)
        for item in validation_epsilons
    ):
        raise UniformGoalRemainderError("validation epsilons must be numeric")
    validation = [float(item) for item in validation_epsilons]
    if any(not math.isfinite(item) or abs(item) > float(radius) for item in validation):
        raise UniformGoalRemainderError("validation epsilons must be finite")

    C_dense = _dense(observation_c)
    if C_dense.ndim != 2:
        raise UniformGoalRemainderError("observation_c must be a matrix")
    normalized_units = _validate_units(units, C_dense.shape[0])
    problem = _problem(
        operator_a,
        source_b,
        observation_c,
        delta_a,
        delta_b,
        delta_c,
        covariance,
        normalized_units,
    )
    policy = _policy(
        radius=radius,
        m=m,
        validation_epsilons=validation,
        maximum_condition_number=maximum_condition_number,
        solve_residual_tolerance=solve_residual_tolerance,
        maximum_dimension=maximum_dimension,
    )
    compiled = _compile_normalized(problem, policy)
    body = {
        "schema": REPORT_SCHEMA,
        "problem": problem,
        "policy": policy,
        "terminal": compiled["terminal"],
        "certificate": compiled["certificate"],
        "validation": compiled["validation"],
        "claims": _claims(compiled["terminal"]),
        "limitations": _limitations(),
    }
    integrity = {
        "schema": INTEGRITY_SCHEMA,
        "evaluator_key_id": evaluator_key_id,
        "body_sha256": _sha256_json(body),
        "hmac_sha256": hmac.new(
            evaluator_integrity_key,
            _canonical_bytes(
                {
                    "schema": INTEGRITY_SCHEMA,
                    "evaluator_key_id": evaluator_key_id,
                    "body": body,
                }
            ),
            hashlib.sha256,
        ).hexdigest(),
    }
    semantic = {**body, "integrity": integrity}
    return {**semantic, "report_sha256": _sha256_json(semantic)}


def replay_uniform_goal_remainder(
    report: Mapping[str, Any], *, trusted_integrity_keys: Mapping[str, bytes]
) -> dict[str, Any]:
    """Authenticate and semantically replay a retained certificate report."""

    expected = {
        "schema",
        "problem",
        "policy",
        "terminal",
        "certificate",
        "validation",
        "claims",
        "limitations",
        "integrity",
        "report_sha256",
    }
    if not isinstance(report, Mapping) or set(report) != expected:
        raise UniformGoalRemainderError("report fields are invalid")
    if report.get("schema") != REPORT_SCHEMA:
        raise UniformGoalRemainderError("report schema is invalid")
    semantic = dict(report)
    digest = semantic.pop("report_sha256")
    if digest != _sha256_json(semantic):
        raise UniformGoalRemainderError("report SHA-256 mismatch")
    integrity = report.get("integrity")
    if not isinstance(integrity, Mapping) or set(integrity) != {
        "schema",
        "evaluator_key_id",
        "body_sha256",
        "hmac_sha256",
    }:
        raise UniformGoalRemainderError("integrity envelope is invalid")
    key_id = integrity.get("evaluator_key_id")
    if (
        integrity.get("schema") != INTEGRITY_SCHEMA
        or not isinstance(key_id, str)
        or not key_id
    ):
        raise UniformGoalRemainderError("integrity envelope semantics are invalid")
    if key_id not in trusted_integrity_keys:
        raise UniformGoalRemainderError("integrity key is not trusted")
    key = trusted_integrity_keys[key_id]
    if not isinstance(key, bytes) or len(key) < 32:
        raise UniformGoalRemainderError("trusted integrity key is invalid")
    body = {
        key_name: item for key_name, item in semantic.items() if key_name != "integrity"
    }
    if integrity.get("body_sha256") != _sha256_json(body):
        raise UniformGoalRemainderError("integrity body SHA-256 mismatch")
    expected_hmac = hmac.new(
        key,
        _canonical_bytes(
            {
                "schema": integrity["schema"],
                "evaluator_key_id": key_id,
                "body": body,
            }
        ),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(str(integrity.get("hmac_sha256")), expected_hmac):
        raise UniformGoalRemainderError("integrity HMAC mismatch")
    problem = report["problem"]
    policy = report["policy"]
    _validate_problem_and_policy(problem, policy)
    recomputed = _compile_normalized(problem, policy)
    if recomputed["terminal"] != report["terminal"]:
        raise UniformGoalRemainderError("terminal semantic replay mismatch")
    if _canonical_bytes(recomputed["certificate"]) != _canonical_bytes(
        report["certificate"]
    ):
        raise UniformGoalRemainderError("certificate semantic replay mismatch")
    if _canonical_bytes(recomputed["validation"]) != _canonical_bytes(
        report["validation"]
    ):
        raise UniformGoalRemainderError("validation semantic replay mismatch")
    if report["claims"] != _claims(str(report["terminal"])):
        raise UniformGoalRemainderError("claims semantic replay mismatch")
    if report["limitations"] != _limitations():
        raise UniformGoalRemainderError("limitations semantic replay mismatch")
    return {
        "valid": True,
        "report_sha256": report["report_sha256"],
        "terminal": report["terminal"],
        "integrity_verified": True,
        "semantic_replay_verified": True,
        "uniform_affine_interval_certificate": report["terminal"] == "certified",
        "directed_rounding_interval_proof": False,
        "maxwell_physics_certified": False,
    }


__all__ = [
    "ALGORITHM_ID",
    "REPORT_SCHEMA",
    "UniformGoalRemainderError",
    "compile_uniform_goal_remainder",
    "replay_uniform_goal_remainder",
]
