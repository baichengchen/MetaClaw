"""Deterministic passivity and reciprocity screens for scattering matrices.

The screen is deliberately narrow.  It applies to power-wave S parameters
with a common, real, positive reference impedance.  A passing result verifies
only the requested algebraic invariants; it does not validate geometry,
boundary conditions, calibration, causality, or the underlying experiment.
"""

from __future__ import annotations

import hashlib
from metaclaw_core import yaml_io
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple


SCHEMA = "metaclaw.scattering-invariant-screen/2.0"


def screen_scattering_invariants(
    request: Mapping[str, Any],
    *,
    passivity_tolerance: float = 1.0e-6,
    reciprocity_tolerance: float = 1.0e-6,
) -> Dict[str, Any]:
    """Screen a frequency series of complex square S matrices.

    Each sample is ``{"frequency_hz": f, "s_matrix": matrix}``, where each
    matrix entry is a JSON pair ``[real, imag]``.  The validity declaration
    must state ``linear_time_invariant=true``, ``power_wave_normalized=true``,
    and one common real positive ``reference_impedance_ohm``.  The requested
    checks are controlled by ``passive_expected`` and ``reciprocal_expected``.
    """

    source_sha256 = _sha256_json(request)
    input_errors: List[str] = []
    scope_errors: List[str] = []
    policy = {
        "passivity_tolerance": _positive_finite(
            passivity_tolerance, "passivity_tolerance", input_errors
        ),
        "reciprocity_tolerance": _positive_finite(
            reciprocity_tolerance, "reciprocity_tolerance", input_errors
        ),
    }
    validity = request.get("validity")
    if not isinstance(validity, Mapping):
        input_errors.append("validity_declaration_missing")
        validity = {}
    if validity.get("linear_time_invariant") is not True:
        scope_errors.append("requires_linear_time_invariant_network")
    if validity.get("power_wave_normalized") is not True:
        scope_errors.append("requires_power_wave_normalized_s_parameters")
    reference_impedance = _finite_float(validity.get("reference_impedance_ohm"))
    if reference_impedance is None or reference_impedance <= 0.0:
        input_errors.append("reference_impedance_ohm_must_be_positive_and_real")

    passive_expected = validity.get("passive_expected")
    reciprocal_expected = validity.get("reciprocal_expected")
    if not isinstance(passive_expected, bool):
        input_errors.append("passive_expected_must_be_boolean")
    if not isinstance(reciprocal_expected, bool):
        input_errors.append("reciprocal_expected_must_be_boolean")
    if passive_expected is False and reciprocal_expected is False:
        input_errors.append("at_least_one_invariant_must_be_requested")

    normalized, sample_errors = _normalize_samples(request.get("samples"))
    input_errors.extend(sample_errors)
    diagnostics: Dict[str, Any] = {
        "sample_count": len(normalized),
        "port_count": len(normalized[0]["s_matrix"]) if normalized else None,
        "passivity_checked": passive_expected is True,
        "reciprocity_checked": reciprocal_expected is True,
        "maximum_singular_value": None,
        "worst_passivity_frequency_hz": None,
        "maximum_reciprocity_relative_residual": None,
        "worst_reciprocity_frequency_hz": None,
        "samples": [],
    }
    violations: List[str] = []
    if not input_errors and not scope_errors:
        diagnostics, violations = _evaluate(
            normalized,
            check_passivity=passive_expected is True,
            check_reciprocity=reciprocal_expected is True,
            passivity_tolerance=float(policy["passivity_tolerance"]),
            reciprocity_tolerance=float(policy["reciprocity_tolerance"]),
            diagnostics=diagnostics,
        )

    input_errors = sorted(set(input_errors))
    scope_errors = sorted(set(scope_errors))
    violations = sorted(set(violations))
    if input_errors:
        terminal = "insufficient_evidence"
        claims = ["scattering_invariant_evidence_insufficient"]
    elif scope_errors:
        terminal = "outside_validity_domain"
        claims = ["scattering_invariant_scope_not_satisfied"]
    elif violations:
        terminal = "violated"
        claims = ["scattering_invariant_violated"]
    else:
        terminal = "verified"
        claims = ["scattering_invariants_verified"]
    return {
        "schema": SCHEMA,
        "terminal": terminal,
        "success": terminal == "verified",
        "claims": claims,
        "source_sha256": source_sha256,
        "certification_scope": "declared_scattering_invariants_only",
        "scientific_solution_certified": False,
        "solver_declared_convergence_used": False,
        "validity": dict(validity),
        "policy": policy,
        "input_errors": input_errors,
        "scope_errors": scope_errors,
        "violations": violations,
        "diagnostics": diagnostics,
    }


def screen_parsed_touchstone_invariants(
    parsed: Mapping[str, Any],
    *,
    linear_time_invariant: bool,
    power_wave_normalized: bool,
    passive_expected: bool,
    reciprocal_expected: bool,
    passivity_tolerance: float = 1.0e-6,
    reciprocity_tolerance: float = 1.0e-6,
) -> Dict[str, Any]:
    """Adapt a ``touchstone_utils.parse_touchstone`` result into the screen.

    Normalization and model-class declarations remain explicit caller
    responsibilities; parsing a Touchstone file cannot establish them.
    """

    frequencies = parsed.get("freq_hz")
    matrices = parsed.get("S_matrices")
    samples: List[Dict[str, Any]] = []
    if isinstance(frequencies, list) and isinstance(matrices, list):
        samples = [
            {"frequency_hz": frequency, "s_matrix": matrix}
            for frequency, matrix in zip(frequencies, matrices)
        ]
    request = {
        "validity": {
            "linear_time_invariant": linear_time_invariant,
            "power_wave_normalized": power_wave_normalized,
            "reference_impedance_ohm": parsed.get("z0"),
            "passive_expected": passive_expected,
            "reciprocal_expected": reciprocal_expected,
        },
        "samples": samples,
    }
    report = screen_scattering_invariants(
        request,
        passivity_tolerance=passivity_tolerance,
        reciprocity_tolerance=reciprocity_tolerance,
    )
    report["adapter"] = {
        "source": "touchstone_utils.parse_touchstone",
        "parsed_port_count": parsed.get("n_ports"),
        "parsed_point_count": parsed.get("n_points"),
        "sample_count_forwarded": len(samples),
        "parameter_type": parsed.get("parameter_type"),
        "parse_complete": parsed.get("parse_complete"),
        "parse_errors": parsed.get("parse_errors"),
        "frequency_matrix_count_match": bool(
            isinstance(frequencies, list)
            and isinstance(matrices, list)
            and len(frequencies) == len(matrices)
        ),
    }
    adapter_errors: List[str] = []
    if parsed.get("parameter_type") != "S":
        adapter_errors.append("touchstone_parameter_type_must_be_s")
    if parsed.get("parse_complete") is not True or parsed.get("parse_errors"):
        adapter_errors.append("touchstone_parse_incomplete")
    if not report["adapter"]["frequency_matrix_count_match"]:
        adapter_errors.append("touchstone_frequency_matrix_count_mismatch")
    if adapter_errors:
        report["terminal"] = "insufficient_evidence"
        report["success"] = False
        report["claims"] = ["scattering_invariant_evidence_insufficient"]
        report["input_errors"] = sorted(
            set(report["input_errors"] + adapter_errors)
        )
    return report


def _normalize_samples(raw: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
    errors: List[str] = []
    if not isinstance(raw, list) or not raw:
        return [], ["at_least_one_scattering_sample_required"]
    result: List[Dict[str, Any]] = []
    port_count: int | None = None
    prior_frequency = -math.inf
    for sample_index, sample in enumerate(raw):
        prefix = f"samples[{sample_index}]"
        if not isinstance(sample, Mapping):
            errors.append(f"{prefix}_must_be_an_object")
            continue
        frequency = _finite_float(sample.get("frequency_hz"))
        if frequency is None or frequency <= 0.0:
            errors.append(f"{prefix}.frequency_hz_invalid")
        elif frequency <= prior_frequency:
            errors.append("sample_frequencies_must_strictly_increase")
        else:
            prior_frequency = frequency
        matrix = sample.get("s_matrix")
        normalized_matrix: List[List[List[float]]] = []
        if not isinstance(matrix, list) or not matrix:
            errors.append(f"{prefix}.s_matrix_invalid")
        else:
            size = len(matrix)
            if port_count is None:
                port_count = size
            elif size != port_count:
                errors.append("port_count_mismatch_across_samples")
            for row_index, row in enumerate(matrix):
                normalized_row: List[List[float]] = []
                if not isinstance(row, list) or len(row) != size:
                    errors.append(f"{prefix}.s_matrix_must_be_square")
                    continue
                for column_index, pair in enumerate(row):
                    real, imag = _complex_pair(
                        pair,
                        f"{prefix}.s_matrix[{row_index}][{column_index}]",
                        errors,
                    )
                    normalized_row.append([real, imag])
                normalized_matrix.append(normalized_row)
        result.append(
            {"frequency_hz": frequency, "s_matrix": normalized_matrix}
        )
    return result, errors


def _evaluate(
    samples: Sequence[Mapping[str, Any]],
    *,
    check_passivity: bool,
    check_reciprocity: bool,
    passivity_tolerance: float,
    reciprocity_tolerance: float,
    diagnostics: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[str]]:
    try:
        import numpy as np
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError("numpy is required for scattering invariant screens") from exc

    violations: List[str] = []
    maximum_singular_value = -math.inf
    maximum_reciprocity = -math.inf
    for sample in samples:
        matrix = np.asarray(
            [
                [complex(float(pair[0]), float(pair[1])) for pair in row]
                for row in sample["s_matrix"]
            ],
            dtype=np.complex128,
        )
        singular_value = float(np.linalg.svd(matrix, compute_uv=False)[0])
        matrix_norm = float(np.linalg.norm(matrix, ord="fro"))
        reciprocity_residual = float(
            np.linalg.norm(matrix - matrix.T, ord="fro") / max(matrix_norm, 1.0e-30)
        )
        frequency = float(sample["frequency_hz"])
        if singular_value > maximum_singular_value:
            maximum_singular_value = singular_value
            diagnostics["worst_passivity_frequency_hz"] = frequency
        if reciprocity_residual > maximum_reciprocity:
            maximum_reciprocity = reciprocity_residual
            diagnostics["worst_reciprocity_frequency_hz"] = frequency
        diagnostics["samples"].append(
            {
                "frequency_hz": frequency,
                "maximum_singular_value": singular_value,
                "reciprocity_relative_residual": reciprocity_residual,
            }
        )
        if check_passivity and singular_value > 1.0 + passivity_tolerance:
            violations.append("passivity_contractive_condition_violated")
        if check_reciprocity and reciprocity_residual > reciprocity_tolerance:
            violations.append("reciprocity_symmetry_condition_violated")
    diagnostics["maximum_singular_value"] = maximum_singular_value
    diagnostics["maximum_reciprocity_relative_residual"] = maximum_reciprocity
    return diagnostics, violations


def _complex_pair(value: Any, name: str, errors: List[str]) -> Tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        errors.append(f"{name}_must_be_real_imag_pair")
        return math.nan, math.nan
    real = _finite_float(value[0])
    imag = _finite_float(value[1])
    if real is None or imag is None:
        errors.append(f"{name}_must_be_finite")
        return math.nan, math.nan
    return real, imag


def _positive_finite(value: Any, name: str, errors: List[str]) -> float | None:
    result = _finite_float(value)
    if result is None or result <= 0.0:
        errors.append(f"{name}_must_be_positive_and_finite")
    return result


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _sha256_json(value: Any) -> str:
    payload = "# metaclaw.scattering-invariant-yaml/2\n" + yaml_io.dumps(_hashable_json_value(value), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _hashable_json_value(value: Any) -> Any:
    """Preserve a deterministic source identity even for rejected nonfinite input."""

    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            label = "nan"
        else:
            label = "positive_infinity" if value > 0.0 else "negative_infinity"
        return {"__rejected_nonfinite_float__": label}
    if isinstance(value, Mapping):
        return {str(key): _hashable_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_hashable_json_value(item) for item in value]
    return value


__all__ = [
    "SCHEMA",
    "screen_parsed_touchstone_invariants",
    "screen_scattering_invariants",
]
