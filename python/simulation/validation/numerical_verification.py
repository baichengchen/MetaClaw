"""Fail-closed, multi-axis numerical verification diagnostics.

This module deliberately stops short of claiming that a simulation is
scientifically correct.  It checks whether four independent, one-factor-at-a-
time numerical studies support a retained scalar quantity of interest:

* spatial mesh refinement;
* time-step refinement with a declared CFL/stability limit;
* run-duration extension; and
* window/spectral-fit agreement.

Every observation is bound to declared component fingerprints.  The varied
axis must change while geometry, materials, equations, boundaries, excitation,
QoI definition, and the other numerical controls remain fixed.  An evaluator
should derive these hashes independently from canonical solver inputs; hashes
supplied by the system under test are declarations, not proof by themselves.
"""

from __future__ import annotations

import hashlib
from metaclaw_core import yaml_io
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from .refinement_certificate import certify_refinement


SCHEMA = "metaclaw.multi-axis-numerical-verification/2.0"
EVIDENCE_SCHEMA = "metaclaw.multi-axis-numerical-evidence/2.0"
VERIFICATION_SCHEMA = "metaclaw.multi-axis-numerical-verification-replay/2.0"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

REQUIRED_AXES = (
    "spatial_mesh",
    "time_step",
    "run_duration",
    "spectral_fit",
)
SETUP_FINGERPRINT_COMPONENTS = (
    "geometry",
    "materials",
    "governing_equations",
    "boundary_conditions",
    "excitation",
    "qoi_definition",
    "mesh",
    "time_step",
    "run_duration",
    "spectral_extraction",
)
AXIS_CONTROL_COMPONENT = {
    "spatial_mesh": "mesh",
    "time_step": "time_step",
    "run_duration": "run_duration",
    "spectral_fit": "spectral_extraction",
}

def certify_numerical_verification(
    evidence: Mapping[str, Any],
    *,
    relative_tolerance: float = 0.02,
    refinement_ratio_tolerance: float = 0.05,
    minimum_observed_order: float = 0.1,
    maximum_observed_order: float = 10.0,
    safety_factor: float = 1.25,
    absolute_floor: float = 1.0e-15,
    cfl_scaling_tolerance: float = 0.05,
    maximum_fit_residual_relative: float = 0.01,
    minimum_spectral_methods: int = 2,
    minimum_window_functions: int = 2,
    cross_axis_relative_tolerance: float | None = None,
) -> Dict[str, Any]:
    """Evaluate a multi-axis numerical evidence bundle deterministically.

    ``evidence`` must provide ``quantity``, ``unit``, a
    ``reference_setup_fingerprints`` mapping, and all four entries under
    ``axes``.  Refinement observations use ``control_value``; it is mesh size,
    time step, or run duration according to the axis.  Spectral observations
    use ``fit_method``, ``window_function``, and ``fit_residual_relative``.

    A passing terminal supports a numerical diagnostic only.  It does not
    establish model-form validity, physical correctness, experimental
    agreement, uniqueness, or a bound on every error source.
    """

    if cross_axis_relative_tolerance is None:
        cross_axis_relative_tolerance = relative_tolerance
    policy = {
        "relative_tolerance": float(relative_tolerance),
        "refinement_ratio_tolerance": float(refinement_ratio_tolerance),
        "minimum_observed_order": float(minimum_observed_order),
        "maximum_observed_order": float(maximum_observed_order),
        "safety_factor": float(safety_factor),
        "absolute_floor": float(absolute_floor),
        "cfl_scaling_tolerance": float(cfl_scaling_tolerance),
        "maximum_fit_residual_relative": float(maximum_fit_residual_relative),
        "minimum_spectral_methods": minimum_spectral_methods,
        "minimum_window_functions": minimum_window_functions,
        "cross_axis_relative_tolerance": float(cross_axis_relative_tolerance),
    }
    input_errors = _validate_policy(policy)
    if not isinstance(evidence, Mapping):
        evidence = {}
        input_errors.append("evidence_must_be_an_object")
    if evidence.get("schema") != EVIDENCE_SCHEMA:
        input_errors.append("evidence_schema_invalid")

    quantity = str(evidence.get("quantity") or "").strip()
    unit = str(evidence.get("unit") or "").strip()
    if not quantity:
        input_errors.append("quantity_missing")
    if not unit:
        input_errors.append("unit_missing")

    reference = _normalize_fingerprints(
        evidence.get("reference_setup_fingerprints"),
        path="reference_setup_fingerprints",
        errors=input_errors,
    )
    raw_axes = evidence.get("axes")
    if not isinstance(raw_axes, Mapping):
        raw_axes = {}
        input_errors.append("axes_must_be_an_object")
    unknown_axes = sorted(set(raw_axes) - set(REQUIRED_AXES))
    input_errors.extend(f"axes.{axis}_unsupported" for axis in unknown_axes)

    axis_reports: Dict[str, Any] = {}
    normalized_axes: Dict[str, Any] = {}
    for axis in REQUIRED_AXES:
        raw_axis = raw_axes.get(axis)
        if not isinstance(raw_axis, Mapping):
            input_errors.append(f"axes.{axis}_missing")
            raw_axis = {}
        observations, observation_errors = _normalize_axis_observations(
            axis,
            raw_axis.get("observations"),
            quantity=quantity,
            unit=unit,
        )
        setup_errors = _validate_one_factor_setup(axis, observations, reference)
        normalized_axes[axis] = {"observations": observations}
        if axis == "spectral_fit":
            report = _certify_spectral_axis(observations, policy)
        else:
            report = _certify_refinement_axis(axis, observations, policy)
        report["input_errors"] = sorted(
            set(report["input_errors"] + observation_errors + setup_errors)
        )
        if report["input_errors"]:
            report["terminal"] = "insufficient_evidence"
            report["success"] = False
        axis_reports[axis] = report

    input_errors = sorted(set(input_errors))
    axis_input_errors = [
        f"axes.{axis}.{error}"
        for axis, report in axis_reports.items()
        for error in report["input_errors"]
    ]
    scientific_failures = sorted(
        {
            f"axes.{axis}.{failure}"
            for axis, report in axis_reports.items()
            for failure in report["scientific_failures"]
        }
    )
    cross_axis_consistency = _cross_axis_consistency(axis_reports, policy)
    scientific_failures = sorted(
        set(scientific_failures + cross_axis_consistency["scientific_failures"])
    )
    all_input_errors = sorted(set(input_errors + axis_input_errors))
    if all_input_errors:
        terminal = "insufficient_evidence"
        claims = ["multi_axis_numerical_evidence_insufficient"]
    elif scientific_failures:
        terminal = "not_numerically_verified"
        claims = ["multi_axis_numerical_diagnostics_not_verified"]
    else:
        terminal = "numerical_diagnostics_passed"
        claims = ["independent_multi_axis_numerical_diagnostics_passed"]

    source = {
        "schema": EVIDENCE_SCHEMA,
        "quantity": quantity,
        "unit": unit,
        "reference_setup_fingerprints": reference,
        "axes": normalized_axes,
        "policy": policy,
    }
    return {
        "schema": SCHEMA,
        "evidence_schema": EVIDENCE_SCHEMA,
        "terminal": terminal,
        "success": terminal == "numerical_diagnostics_passed",
        "claims": claims,
        "source_sha256": hashlib.sha256(_canonical_json(source).encode("utf-8")).hexdigest(),
        "quantity": quantity,
        "unit": unit,
        "reference_setup_fingerprints": reference,
        "axes": axis_reports,
        "cross_axis_consistency": cross_axis_consistency,
        "policy": policy,
        "input_errors": all_input_errors,
        "scientific_failures": scientific_failures,
        "solver_declared_convergence_used": False,
        "verification_scope": {
            "kind": "multi_axis_numerical_diagnostic",
            "full_scientific_certification": False,
            "supports": [
                "spatial_discretization_diagnostic",
                "temporal_discretization_and_declared_cfl_diagnostic",
                "run_duration_diagnostic",
                "window_and_spectral_fit_agreement_diagnostic",
                "cross_axis_retained_qoi_agreement_diagnostic",
            ],
            "does_not_establish": [
                "governing_equation_or_constitutive_model_validity",
                "boundary_or_excitation_physical_correctness",
                "experimental_validation",
                "solution_uniqueness",
                "absence_of_unchecked_numerical_error_sources",
                "end_to_end_scientific_correctness",
            ],
            "fingerprint_trust": (
                "declared_only_unless_independently_derived_by_the_evaluator"
            ),
        },
    }


def write_numerical_verification(
    path: Path,
    evidence: Mapping[str, Any],
    **policy: Any,
) -> Dict[str, Any]:
    """Atomically retain the diagnostic and return its artifact evidence."""

    destination = Path(path)
    if destination.suffix.lower() not in {'.yaml', '.yml'}:
        raise ValueError('Current validation records require a YAML path')
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Current validation output must be new')
    report = certify_numerical_verification(evidence, **policy)
    payload = (yaml_io.dumps(report, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp_path, destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return {
        "report": report,
        "artifact": {
            "path": str(destination.resolve()),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
        },
    }


def verify_numerical_verification(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Replay a retained diagnostic and reject altered inputs or conclusions."""

    errors: List[str] = []
    if report.get("schema") != SCHEMA:
        errors.append("report_schema_invalid")
    policy = report.get("policy")
    axes = report.get("axes")
    reference = report.get("reference_setup_fingerprints")
    if not isinstance(policy, Mapping):
        errors.append("report_policy_invalid")
        policy = {}
    if not isinstance(axes, Mapping):
        errors.append("report_axes_invalid")
        axes = {}
    evidence = {
        "schema": report.get("evidence_schema"),
        "quantity": report.get("quantity"),
        "unit": report.get("unit"),
        "reference_setup_fingerprints": reference,
        "axes": {
            axis: {"observations": axes.get(axis, {}).get("observations", [])}
            if isinstance(axes.get(axis), Mapping)
            else {}
            for axis in REQUIRED_AXES
        },
    }
    replay: Dict[str, Any] | None = None
    if not errors:
        try:
            replay = certify_numerical_verification(evidence, **dict(policy))
        except (KeyError, TypeError, ValueError):
            errors.append("report_policy_invalid")
    if replay is not None and _canonical_json(dict(report)) != _canonical_json(replay):
        errors.append("report_replay_mismatch")
    return {
        "schema": VERIFICATION_SCHEMA,
        "success": not errors,
        "errors": sorted(set(errors)),
        "source_sha256": report.get("source_sha256"),
        "terminal": report.get("terminal"),
        "replayed_terminal": replay.get("terminal") if replay else None,
    }


def _normalize_axis_observations(
    axis: str,
    raw_observations: Any,
    *,
    quantity: str,
    unit: str,
) -> tuple[List[Dict[str, Any]], List[str]]:
    errors: List[str] = []
    if not isinstance(raw_observations, list):
        return [], ["observations_must_be_an_array"]
    observations: List[Dict[str, Any]] = []
    for index, raw in enumerate(raw_observations):
        path = f"observations[{index}]"
        if not isinstance(raw, Mapping):
            errors.append(f"{path}_must_be_an_object")
            raw = {}
        run_id = str(raw.get("run_id") or "").strip()
        value = _finite_float(raw.get("value"))
        artifact_sha256 = str(raw.get("artifact_sha256") or "").strip().lower()
        fingerprints = _normalize_fingerprints(
            raw.get("setup_fingerprints"),
            path=f"{path}.setup_fingerprints",
            errors=errors,
        )
        if not run_id:
            errors.append(f"{path}.run_id_missing")
        if value is None:
            errors.append(f"{path}.value_invalid")
        if not _SHA256_RE.fullmatch(artifact_sha256):
            errors.append(f"{path}.artifact_sha256_invalid")
        observation: Dict[str, Any] = {
            "run_id": run_id,
            "value": value,
            "quantity": quantity,
            "unit": unit,
            "artifact_sha256": artifact_sha256,
            "setup_fingerprints": fingerprints,
        }
        if axis == "spectral_fit":
            observation.update(
                {
                    "fit_method": str(raw.get("fit_method") or "").strip(),
                    "window_function": str(raw.get("window_function") or "").strip(),
                    "fit_residual_relative": _finite_float(
                        raw.get("fit_residual_relative")
                    ),
                }
            )
            if not observation["fit_method"]:
                errors.append(f"{path}.fit_method_missing")
            if not observation["window_function"]:
                errors.append(f"{path}.window_function_missing")
            residual = observation["fit_residual_relative"]
            if residual is None or residual < 0.0:
                errors.append(f"{path}.fit_residual_relative_invalid")
        else:
            control_value = _finite_float(raw.get("control_value"))
            observation["control_value"] = control_value
            if control_value is None or control_value <= 0.0:
                errors.append(f"{path}.control_value_invalid")
            if axis == "time_step":
                cfl_number = _finite_float(raw.get("cfl_number"))
                cfl_limit = _finite_float(raw.get("cfl_limit"))
                observation["cfl_number"] = cfl_number
                observation["cfl_limit"] = cfl_limit
                if cfl_number is None or cfl_number <= 0.0:
                    errors.append(f"{path}.cfl_number_invalid")
                if cfl_limit is None or cfl_limit <= 0.0:
                    errors.append(f"{path}.cfl_limit_invalid")
        observations.append(observation)
    run_ids = [item["run_id"] for item in observations if item["run_id"]]
    hashes = [item["artifact_sha256"] for item in observations if item["artifact_sha256"]]
    if len(run_ids) != len(set(run_ids)):
        errors.append("run_ids_must_be_unique_within_axis")
    if len(hashes) != len(set(hashes)):
        errors.append("artifact_sha256_values_must_be_unique_within_axis")
    return observations, errors


def _normalize_fingerprints(
    raw: Any,
    *,
    path: str,
    errors: List[str],
) -> Dict[str, str]:
    if not isinstance(raw, Mapping):
        errors.append(f"{path}_must_be_an_object")
        raw = {}
    normalized: Dict[str, str] = {}
    for component in SETUP_FINGERPRINT_COMPONENTS:
        value = str(raw.get(component) or "").strip().lower()
        normalized[component] = value
        if not _SHA256_RE.fullmatch(value):
            errors.append(f"{path}.{component}_invalid")
    unknown = sorted(set(raw) - set(SETUP_FINGERPRINT_COMPONENTS))
    errors.extend(f"{path}.{component}_unsupported" for component in unknown)
    return normalized


def _validate_one_factor_setup(
    axis: str,
    observations: Sequence[Mapping[str, Any]],
    reference: Mapping[str, str],
) -> List[str]:
    errors: List[str] = []
    control_component = AXIS_CONTROL_COMPONENT[axis]
    control_hashes: List[str] = []
    control_pairs: List[tuple[float, str]] = []
    for index, observation in enumerate(observations):
        fingerprints = observation["setup_fingerprints"]
        for component in SETUP_FINGERPRINT_COMPONENTS:
            value = fingerprints.get(component)
            if component == control_component:
                if value:
                    control_hashes.append(value)
                    if axis != "spectral_fit":
                        control_value = observation.get("control_value")
                        if isinstance(control_value, (int, float)) and math.isfinite(
                            control_value
                        ):
                            control_pairs.append((float(control_value), value))
            elif value != reference.get(component):
                errors.append(
                    f"observations[{index}].setup_fingerprints.{component}_confounds_{axis}"
                )
    if control_hashes:
        if len(set(control_hashes)) < 2:
            errors.append(f"{control_component}_fingerprint_does_not_vary")
        if reference.get(control_component) not in control_hashes:
            errors.append(f"{control_component}_reference_fingerprint_not_observed")
        if axis == "spectral_fit":
            if len(set(control_hashes)) != len(observations):
                errors.append("spectral_extraction_fingerprints_must_be_unique")
        else:
            value_to_hashes: Dict[float, set[str]] = {}
            hash_to_values: Dict[str, set[float]] = {}
            for control_value, control_hash in control_pairs:
                value_to_hashes.setdefault(control_value, set()).add(control_hash)
                hash_to_values.setdefault(control_hash, set()).add(control_value)
            if any(len(values) != 1 for values in value_to_hashes.values()):
                errors.append(f"{control_component}_value_maps_to_multiple_fingerprints")
            if any(len(values) != 1 for values in hash_to_values.values()):
                errors.append(f"{control_component}_fingerprint_reused_for_distinct_values")
            if len(control_pairs) != len(observations):
                errors.append(f"{control_component}_control_fingerprint_pair_missing")
    return errors


def _certify_refinement_axis(
    axis: str,
    observations: Sequence[Mapping[str, Any]],
    policy: Mapping[str, Any],
) -> Dict[str, Any]:
    converted: List[Dict[str, Any]] = []
    for observation in observations:
        control = observation.get("control_value")
        characteristic_size = None
        if isinstance(control, (int, float)) and math.isfinite(control) and control > 0.0:
            characteristic_size = 1.0 / control if axis == "run_duration" else control
        converted.append(
            {
                "run_id": observation["run_id"],
                "characteristic_size": characteristic_size,
                "value": observation["value"],
                "quantity": observation["quantity"],
                "unit": observation["unit"],
                "artifact_sha256": observation["artifact_sha256"],
            }
        )
    refinement = certify_refinement(
        converted,
        relative_tolerance=policy["relative_tolerance"],
        refinement_ratio_tolerance=policy["refinement_ratio_tolerance"],
        minimum_observed_order=policy["minimum_observed_order"],
        maximum_observed_order=policy["maximum_observed_order"],
        safety_factor=policy["safety_factor"],
        absolute_floor=policy["absolute_floor"],
    )
    input_errors = list(refinement["input_errors"])
    failures = list(refinement["scientific_failures"])
    diagnostics: Dict[str, Any] = {
        "method": (
            "inverse_duration_richardson_diagnostic"
            if axis == "run_duration"
            else "three_finest_richardson_gci_diagnostic"
        ),
        "refinement": refinement["diagnostics"],
    }
    if axis == "time_step":
        cfls = [observation.get("cfl_number") for observation in observations]
        limits = [observation.get("cfl_limit") for observation in observations]
        diagnostics["cfl_numbers"] = cfls
        diagnostics["declared_cfl_limits"] = limits
        valid_pairs = [
            (float(observation["control_value"]), float(observation["cfl_number"]))
            for observation in observations
            if isinstance(observation.get("control_value"), (int, float))
            and isinstance(observation.get("cfl_number"), (int, float))
            and observation["control_value"] > 0.0
            and observation["cfl_number"] > 0.0
        ]
        valid_limits = [
            float(value)
            for value in limits
            if isinstance(value, (int, float)) and math.isfinite(value) and value > 0.0
        ]
        if valid_limits and max(valid_limits) != min(valid_limits):
            input_errors.append("declared_cfl_limits_must_match")
        for index, (cfl, limit) in enumerate(zip(cfls, limits)):
            if (
                isinstance(cfl, (int, float))
                and isinstance(limit, (int, float))
                and math.isfinite(cfl)
                and math.isfinite(limit)
                and cfl > limit
            ):
                failures.append(f"observations[{index}].cfl_exceeds_declared_limit")
        if len(valid_pairs) >= 2:
            cfl_per_step = [cfl / step for step, cfl in valid_pairs]
            scale = max(abs(value) for value in cfl_per_step)
            spread = (max(cfl_per_step) - min(cfl_per_step)) / max(
                scale, policy["absolute_floor"]
            )
            diagnostics["cfl_per_time_step"] = cfl_per_step
            diagnostics["cfl_scaling_relative_spread"] = spread
            if spread > policy["cfl_scaling_tolerance"]:
                failures.append("cfl_does_not_scale_with_time_step")

    input_errors = sorted(set(input_errors))
    failures = sorted(set(failures))
    if input_errors:
        terminal = "insufficient_evidence"
    elif failures:
        terminal = "not_verified"
    else:
        terminal = "verified"
    return {
        "terminal": terminal,
        "success": terminal == "verified",
        "observations": list(observations),
        "diagnostics": diagnostics,
        "input_errors": input_errors,
        "scientific_failures": failures,
    }


def _certify_spectral_axis(
    observations: Sequence[Mapping[str, Any]],
    policy: Mapping[str, Any],
) -> Dict[str, Any]:
    input_errors: List[str] = []
    failures: List[str] = []
    if len(observations) < 3:
        input_errors.append("at_least_three_spectral_observations_required")
    methods = {item["fit_method"] for item in observations if item.get("fit_method")}
    windows = {
        item["window_function"] for item in observations if item.get("window_function")
    }
    if len(methods) < policy["minimum_spectral_methods"]:
        input_errors.append("independent_spectral_fit_methods_insufficient")
    if len(windows) < policy["minimum_window_functions"]:
        input_errors.append("independent_window_functions_insufficient")
    values = [
        float(item["value"])
        for item in observations
        if isinstance(item.get("value"), (int, float)) and math.isfinite(item["value"])
    ]
    relative_spread = None
    if values:
        scale = max(max(abs(value) for value in values), policy["absolute_floor"])
        relative_spread = (max(values) - min(values)) / scale
        if relative_spread > policy["relative_tolerance"]:
            failures.append("spectral_estimates_disagree_beyond_tolerance")
    residuals = [item.get("fit_residual_relative") for item in observations]
    for index, residual in enumerate(residuals):
        if (
            isinstance(residual, (int, float))
            and math.isfinite(residual)
            and residual > policy["maximum_fit_residual_relative"]
        ):
            failures.append(f"observations[{index}].fit_residual_exceeds_tolerance")

    input_errors = sorted(set(input_errors))
    failures = sorted(set(failures))
    if input_errors:
        terminal = "insufficient_evidence"
    elif failures:
        terminal = "not_verified"
    else:
        terminal = "verified"
    return {
        "terminal": terminal,
        "success": terminal == "verified",
        "observations": list(observations),
        "diagnostics": {
            "method": "independent_window_and_spectral_fit_agreement",
            "fit_methods": sorted(methods),
            "window_functions": sorted(windows),
            "relative_estimate_spread": relative_spread,
            "fit_residuals_relative": residuals,
        },
        "input_errors": input_errors,
        "scientific_failures": failures,
    }


def _cross_axis_consistency(
    axis_reports: Mapping[str, Mapping[str, Any]],
    policy: Mapping[str, Any],
) -> Dict[str, Any]:
    """Require independently retained axis estimates to describe one QoI.

    Passing each study in isolation is insufficient: four internally converged
    studies can still converge to four incompatible answers. Refinement axes
    contribute their Richardson-extrapolated estimate; the spectral axis
    contributes the median of its independently fitted estimates.
    """

    estimates: Dict[str, float] = {}
    unavailable: List[str] = []
    for axis in REQUIRED_AXES:
        report = axis_reports.get(axis, {})
        estimate: Any = None
        if axis == "spectral_fit":
            values = sorted(
                float(item["value"])
                for item in report.get("observations", [])
                if isinstance(item.get("value"), (int, float))
                and math.isfinite(item["value"])
            )
            if values:
                middle = len(values) // 2
                estimate = (
                    values[middle]
                    if len(values) % 2
                    else 0.5 * (values[middle - 1] + values[middle])
                )
        else:
            refinement = report.get("diagnostics", {}).get("refinement", {})
            estimate = refinement.get("extrapolated_value")
        if isinstance(estimate, (int, float)) and math.isfinite(estimate):
            estimates[axis] = float(estimate)
        else:
            unavailable.append(axis)

    relative_spread = None
    failures: List[str] = []
    # Axis-local input/scientific failures already fail closed. Only introduce
    # the cross-axis claim when all four retained estimates are available.
    if not unavailable:
        values = list(estimates.values())
        scale = max(max(abs(value) for value in values), policy["absolute_floor"])
        relative_spread = (max(values) - min(values)) / scale
        if relative_spread > policy["cross_axis_relative_tolerance"]:
            failures.append("cross_axis_retained_estimates_disagree_beyond_tolerance")
    return {
        "method": "richardson_extrapolates_plus_median_spectral_estimate",
        "retained_estimates": estimates,
        "unavailable_axes": unavailable,
        "relative_spread": relative_spread,
        "relative_tolerance": policy["cross_axis_relative_tolerance"],
        "success": not unavailable and not failures,
        "scientific_failures": failures,
    }


def _validate_policy(policy: Mapping[str, Any]) -> List[str]:
    errors: List[str] = []
    for key in (
        "relative_tolerance",
        "refinement_ratio_tolerance",
        "minimum_observed_order",
        "maximum_observed_order",
        "safety_factor",
        "absolute_floor",
        "cfl_scaling_tolerance",
        "maximum_fit_residual_relative",
        "cross_axis_relative_tolerance",
    ):
        value = policy[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
            errors.append(f"policy.{key}_must_be_positive_and_finite")
    for key in ("minimum_spectral_methods", "minimum_window_functions"):
        value = policy[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            errors.append(f"policy.{key}_must_be_an_integer_at_least_two")
    if policy["minimum_observed_order"] >= policy["maximum_observed_order"]:
        errors.append("policy.observed_order_bounds_invalid")
    return errors


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _canonical_json(value: Any) -> str:
    return yaml_io.dumps(value, sort_keys=True)
