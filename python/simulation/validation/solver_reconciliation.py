"""Fail-closed L4 cross-solver validity and reconciliation kernel.

This module is deliberately separate from :mod:`validation.cross_solver`,
which checks adapter translation but does not compare scientific outputs.
L4 first predicts whether two solver results are meaningfully comparable,
then (and only then) evaluates agreement.  Solver declarations are treated as
inputs, never as proof of physical correctness.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from metaclaw_core import yaml_io
from metaclaw_core.canonical_yaml import CANONICAL_DATA_BINDING, canonical_data_sha256


REGISTRY_SCHEMA = "metaclaw.solver-validity-domain-registry/2.0"
CALIBRATION_STORE_SCHEMA = "metaclaw.solver-calibration-store/2.0"
CALIBRATION_RECORD_SCHEMA = "metaclaw.solver-calibration-record/2.0"
PREDICTION_SCHEMA = "metaclaw.cross-solver-agreement-prediction/2.0"
REPORT_SCHEMA = "metaclaw.cross-solver-reconciliation/2.0"
REPLAY_SCHEMA = "metaclaw.cross-solver-reconciliation-replay/2.0"
DEFAULT_REGISTRY_PATH = Path(__file__).with_name("solver_validity_registry_v2.yaml")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_OPERATORS = {"equals", "one_of", "gte", "lte", "present"}
_ALLOWED_EVIDENCE_CLASSES = {
    "native_solver_measurement",
    "analytic_reference",
    "synthetic_protocol_fixture",
}


def load_solver_validity_registry(path: Path = DEFAULT_REGISTRY_PATH) -> Dict[str, Any]:
    payload = yaml_io.read_yaml(path)
    errors = validate_solver_validity_registry(payload)
    if errors:
        raise ValueError("invalid solver validity registry: " + ", ".join(errors))
    return payload


def validate_solver_validity_registry(registry: Any) -> List[str]:
    errors: List[str] = []
    if not isinstance(registry, Mapping):
        return ["registry_must_be_an_object"]
    if registry.get("schema") != REGISTRY_SCHEMA:
        errors.append("registry_schema_invalid")
    if registry.get("binding_encoding") != CANONICAL_DATA_BINDING:
        errors.append("registry_binding_encoding_invalid")
    if not str(registry.get("registry_id") or "").strip():
        errors.append("registry_id_missing")
    if not str(registry.get("registry_version") or "").strip():
        errors.append("registry_version_missing")
    solvers = registry.get("solvers")
    if not isinstance(solvers, list) or not solvers:
        errors.append("registry_solvers_missing")
        solvers = []
    solver_ids: List[str] = []
    for index, solver in enumerate(solvers):
        prefix = f"solvers[{index}]"
        if not isinstance(solver, Mapping):
            errors.append(f"{prefix}_must_be_an_object")
            continue
        solver_id = str(solver.get("solver_id") or "").strip()
        if not solver_id:
            errors.append(f"{prefix}.solver_id_missing")
        solver_ids.append(solver_id)
        quantities = solver.get("supported_quantities")
        if not isinstance(quantities, list) or not all(isinstance(v, str) and v for v in quantities):
            errors.append(f"{prefix}.supported_quantities_invalid")
        required_evidence = solver.get("required_evidence")
        if not isinstance(required_evidence, list) or not all(
            isinstance(value, str) and value.endswith("_sha256")
            for value in required_evidence
        ):
            errors.append(f"{prefix}.required_evidence_invalid")
        errors.extend(_validate_predicates(solver.get("validity"), f"{prefix}.validity"))
    if len(solver_ids) != len(set(solver_ids)):
        errors.append("solver_ids_must_be_unique")

    rules = registry.get("pair_rules")
    if not isinstance(rules, list) or not rules:
        errors.append("registry_pair_rules_missing")
        rules = []
    rule_ids: List[str] = []
    for index, rule in enumerate(rules):
        prefix = f"pair_rules[{index}]"
        if not isinstance(rule, Mapping):
            errors.append(f"{prefix}_must_be_an_object")
            continue
        rule_id = str(rule.get("rule_id") or "").strip()
        rule_ids.append(rule_id)
        ids = rule.get("solver_ids")
        if not _valid_id_pair(ids):
            errors.append(f"{prefix}.solver_ids_invalid")
        elif any(value not in solver_ids for value in ids):
            errors.append(f"{prefix}.solver_id_unknown")
        if not str(rule.get("quantity") or "") or not str(rule.get("unit") or ""):
            errors.append(f"{prefix}.quantity_or_unit_missing")
        errors.extend(_validate_predicates(rule.get("validity"), f"{prefix}.validity"))
        calibration = rule.get("calibration")
        if not isinstance(calibration, Mapping) or not isinstance(calibration.get("required"), bool):
            errors.append(f"{prefix}.calibration_invalid")
        elif calibration.get("required"):
            if calibration.get("kind") not in {"additive_offset", "affine"}:
                errors.append(f"{prefix}.calibration.kind_invalid")
            calibration_ids = [
                calibration.get("source_solver_id"),
                calibration.get("target_solver_id"),
            ]
            if _valid_id_pair(ids) and (
                not _valid_id_pair(calibration_ids) or set(calibration_ids) != set(ids)
            ):
                errors.append(f"{prefix}.calibration_solver_ids_invalid")
        agreement = rule.get("agreement")
        if not isinstance(agreement, Mapping) or agreement.get("metric") not in {"absolute", "relative"}:
            errors.append(f"{prefix}.agreement_invalid")
        elif _positive_float(agreement.get("tolerance")) is None:
            errors.append(f"{prefix}.agreement_tolerance_invalid")
    if len(rule_ids) != len(set(rule_ids)) or any(not value for value in rule_ids):
        errors.append("rule_ids_must_be_nonempty_and_unique")
    try:
        _sha(registry)
    except (TypeError, ValueError) as exc:
        errors.append(f"registry_not_canonicalizable:{exc}")
    return sorted(set(errors))


def make_calibration_store(records: Sequence[Mapping[str, Any]] = ()) -> Dict[str, Any]:
    normalized = [dict(record) for record in records]
    records_sha = _sha(normalized)
    store = {
        "schema": CALIBRATION_STORE_SCHEMA,
        "binding_encoding": CANONICAL_DATA_BINDING,
        "records": normalized,
        "records_sha256": records_sha,
    }
    errors = validate_calibration_store(store)
    if errors:
        raise ValueError("invalid calibration store: " + ", ".join(errors))
    return store


def validate_calibration_store(store: Any) -> List[str]:
    errors: List[str] = []
    if not isinstance(store, Mapping):
        return ["calibration_store_must_be_an_object"]
    if store.get("schema") != CALIBRATION_STORE_SCHEMA:
        errors.append("calibration_store_schema_invalid")
    if store.get("binding_encoding") != CANONICAL_DATA_BINDING:
        errors.append("calibration_store_binding_encoding_invalid")
    records = store.get("records")
    if not isinstance(records, list):
        errors.append("calibration_records_must_be_an_array")
        records = []
    ids: List[str] = []
    for index, record in enumerate(records):
        prefix = f"records[{index}]"
        if not isinstance(record, Mapping):
            errors.append(f"{prefix}_must_be_an_object")
            continue
        if record.get("schema") != CALIBRATION_RECORD_SCHEMA:
            errors.append(f"{prefix}.schema_invalid")
        if record.get("binding_encoding") != CANONICAL_DATA_BINDING:
            errors.append(f"{prefix}.binding_encoding_invalid")
        calibration_id = str(record.get("calibration_id") or "").strip()
        ids.append(calibration_id)
        for field in ("source_solver_id", "target_solver_id", "quantity", "unit", "created_at"):
            if not str(record.get(field) or "").strip():
                errors.append(f"{prefix}.{field}_missing")
        for field in ("source_solver_build_sha256", "target_solver_build_sha256"):
            if not _valid_sha(record.get(field)):
                errors.append(f"{prefix}.{field}_invalid")
        if record.get("kind") not in {"additive_offset", "affine"}:
            errors.append(f"{prefix}.kind_invalid")
        scale = _finite_float(record.get("scale"))
        offset = _finite_float(record.get("offset"))
        uncertainty = _finite_float(record.get("uncertainty"))
        if scale is None or scale == 0.0 or offset is None:
            errors.append(f"{prefix}.transform_invalid")
        if record.get("kind") == "additive_offset" and scale != 1.0:
            errors.append(f"{prefix}.additive_offset_scale_must_equal_one")
        if uncertainty is None or uncertainty < 0.0:
            errors.append(f"{prefix}.uncertainty_invalid")
        evidence_class = record.get("evidence_class")
        if evidence_class not in _ALLOWED_EVIDENCE_CLASSES:
            errors.append(f"{prefix}.evidence_class_invalid")
        errors.extend(_validate_predicates(record.get("validity"), f"{prefix}.validity"))
        provenance = record.get("provenance")
        if not isinstance(provenance, Mapping):
            errors.append(f"{prefix}.provenance_missing")
        else:
            artifacts = provenance.get("artifact_sha256s")
            if not isinstance(artifacts, list) or len(artifacts) < 2:
                errors.append(f"{prefix}.provenance_artifacts_insufficient")
            elif any(not _valid_sha(value) for value in artifacts):
                errors.append(f"{prefix}.provenance_artifact_sha256_invalid")
            if not _valid_sha(provenance.get("canonical_case_sha256")):
                errors.append(f"{prefix}.canonical_case_sha256_invalid")
            if evidence_class == "native_solver_measurement" and not _valid_sha(
                provenance.get("measurement_campaign_sha256")
            ):
                errors.append(f"{prefix}.measurement_campaign_sha256_required")
    if len(ids) != len(set(ids)) or any(not value for value in ids):
        errors.append("calibration_ids_must_be_nonempty_and_unique")
    try:
        expected = _sha(records)
        if store.get("records_sha256") != expected:
            errors.append("calibration_store_records_sha256_mismatch")
    except (TypeError, ValueError) as exc:
        errors.append(f"calibration_store_not_canonicalizable:{exc}")
    return sorted(set(errors))


def write_calibration_store(path: Path, records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    store = make_calibration_store(records)
    artifact = _atomic_write_yaml(Path(path), store)
    return {"store": store, "artifact": artifact}


def verify_calibration_store(store: Mapping[str, Any]) -> Dict[str, Any]:
    errors = validate_calibration_store(store)
    return {
        "schema": "metaclaw.solver-calibration-store-verification/2.0",
        "binding_encoding": CANONICAL_DATA_BINDING,
        "success": not errors,
        "errors": errors,
        "records_sha256": store.get("records_sha256"),
    }


def predict_solver_agreement(
    case: Mapping[str, Any],
    registry: Mapping[str, Any],
    calibration_store: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    registry_errors = validate_solver_validity_registry(registry)
    store = calibration_store if calibration_store is not None else make_calibration_store()
    store_errors = validate_calibration_store(store)
    source_sha = _sha({"case": case, "registry": registry, "calibration_store": store})
    input_errors = list(registry_errors) + list(store_errors)
    solver_ids = case.get("solver_ids")
    if not _valid_id_pair(solver_ids):
        input_errors.append("case_solver_ids_invalid")
        solver_ids = []
    quantity = str(case.get("quantity") or "").strip()
    unit = str(case.get("unit") or "").strip()
    features = case.get("features")
    if not quantity:
        input_errors.append("case_quantity_missing")
    if not unit:
        input_errors.append("case_unit_missing")
    if not isinstance(features, Mapping):
        input_errors.append("case_features_missing")
        features = {}
    solver_builds = case.get("solver_build_sha256")
    if not isinstance(solver_builds, Mapping):
        input_errors.append("case_solver_build_sha256_missing")
        solver_builds = {}
    for solver_id in solver_ids:
        if not _valid_sha(solver_builds.get(solver_id)):
            input_errors.append(f"solver_build_sha256_invalid:{solver_id}")

    raw_solvers = registry.get("solvers", [])
    if not isinstance(raw_solvers, list):
        raw_solvers = []
    solvers = {
        str(item.get("solver_id")): item
        for item in raw_solvers
        if isinstance(item, Mapping) and isinstance(item.get("solver_id"), str)
    }
    missing: List[str] = []
    conflicts: List[str] = []
    profiles: List[Mapping[str, Any]] = []
    for solver_id in solver_ids:
        profile = solvers.get(solver_id)
        if profile is None:
            input_errors.append(f"solver_not_registered:{solver_id}")
            continue
        profiles.append(profile)
        if quantity not in profile.get("supported_quantities", []):
            conflicts.append(f"solver_quantity_unsupported:{solver_id}:{quantity}")
        predicate_result = _evaluate_predicates(profile.get("validity", []), features)
        missing.extend(f"{solver_id}:{value}" for value in predicate_result["missing"])
        conflicts.extend(f"{solver_id}:{value}" for value in predicate_result["conflicts"])

    raw_rules = registry.get("pair_rules", [])
    if not isinstance(raw_rules, list):
        raw_rules = []
    matching_rules = [
        rule for rule in raw_rules
        if isinstance(rule, Mapping)
        and _valid_id_pair(rule.get("solver_ids"))
        and set(rule.get("solver_ids", [])) == set(solver_ids)
        and rule.get("quantity") == quantity
    ]
    rule = matching_rules[0] if len(matching_rules) == 1 else None
    if len(matching_rules) > 1:
        input_errors.append("multiple_pair_rules_match")
    elif rule is None and len(profiles) == 2:
        conflicts.append("pair_rule_not_registered")
    if rule is not None:
        if rule.get("unit") != unit:
            conflicts.append(f"unit_mismatch:expected_{rule.get('unit')}")
        predicate_result = _evaluate_predicates(rule.get("validity", []), features)
        missing.extend(predicate_result["missing"])
        conflicts.extend(predicate_result["conflicts"])

    calibration_record: Mapping[str, Any] | None = None
    calibration_errors: List[str] = []
    calibration = rule.get("calibration", {}) if rule else {}
    if rule and calibration.get("required") and not input_errors and not missing and not conflicts:
        candidates = [
            record for record in store.get("records", [])
            if _calibration_matches(record, calibration, quantity, unit, features, solver_builds)
        ]
        if len(candidates) == 1:
            calibration_record = candidates[0]
        elif len(candidates) > 1:
            calibration_errors.append("ambiguous_matching_calibration_records")

    input_errors = sorted(set(input_errors))
    missing = sorted(set(missing))
    conflicts = sorted(set(conflicts))
    calibration_errors = sorted(set(calibration_errors))
    if input_errors or calibration_errors:
        terminal = "insufficient_evidence"
    elif missing:
        terminal = "insufficient_evidence"
    elif conflicts:
        terminal = "outside_shared_validity_domain"
    elif rule and calibration.get("required") and calibration_record is None:
        terminal = "calibration_required"
    elif calibration_record is not None:
        terminal = "agreement_expected_after_calibration"
    elif rule:
        terminal = "agreement_expected"
    else:
        terminal = "agreement_not_predictable"
    registry_sha = _sha(registry)
    store_sha = _sha(store)
    return {
        "schema": PREDICTION_SCHEMA,
        "binding_encoding": CANONICAL_DATA_BINDING,
        "terminal": terminal,
        "success": terminal in {"agreement_expected", "agreement_expected_after_calibration"},
        "source_sha256": source_sha,
        "registry_sha256": registry_sha,
        "calibration_store_sha256": store_sha,
        "rule_id": rule.get("rule_id") if rule else None,
        "rule_evidence_status": rule.get("evidence_status") if rule else None,
        "agreement": dict(rule.get("agreement", {})) if rule else None,
        "input_errors": input_errors,
        "missing_predicates": missing,
        "conflicting_predicates": conflicts,
        "calibration_errors": calibration_errors,
        "calibration_record": dict(calibration_record) if calibration_record else None,
        "scientific_solution_certified": False,
    }


def reconcile_solver_outputs(
    request: Mapping[str, Any],
    registry: Mapping[str, Any],
    calibration_store: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Reconcile two provenance-bearing scalar observations, fail closed."""

    store = calibration_store if calibration_store is not None else make_calibration_store()
    case = request.get("case")
    raw_observations = request.get("observations")
    input_errors: List[str] = []
    if not isinstance(case, Mapping):
        input_errors.append("case_missing")
        case = {}
    observations, observation_errors = _normalize_observations(raw_observations)
    input_errors.extend(observation_errors)
    prediction = predict_solver_agreement(case, registry, store)
    case_solver_ids = case.get("solver_ids", []) if isinstance(case, Mapping) else []
    if len(observations) == 2 and {item["solver_id"] for item in observations} != set(case_solver_ids):
        input_errors.append("observation_solver_ids_do_not_match_case")
    raw_profiles = registry.get("solvers", [])
    if not isinstance(raw_profiles, list):
        raw_profiles = []
    profiles = {
        item["solver_id"]: item
        for item in raw_profiles
        if isinstance(item, Mapping) and item.get("solver_id")
    }
    for observation in observations:
        if observation["quantity"] != case.get("quantity") or observation["unit"] != case.get("unit"):
            input_errors.append(f"observation_quantity_or_unit_mismatch:{observation['solver_id']}")
        case_builds = case.get("solver_build_sha256", {})
        if isinstance(case_builds, Mapping) and observation["solver_build_sha256"] != case_builds.get(observation["solver_id"]):
            input_errors.append(f"observation_solver_build_mismatch:{observation['solver_id']}")
        profile = profiles.get(observation["solver_id"])
        if isinstance(profile, Mapping):
            for evidence_name in profile.get("required_evidence", []):
                if not _valid_sha(observation["evidence_sha256"].get(evidence_name)):
                    input_errors.append(
                        f"required_solver_evidence_missing:{observation['solver_id']}:{evidence_name}"
                    )
    canonical_hashes = {
        item["evidence_sha256"].get("canonical_model_sha256")
        for item in observations
        if item["evidence_sha256"].get("canonical_model_sha256")
    }
    if len(canonical_hashes) > 1:
        input_errors.append("canonical_model_sha256_mismatch")

    comparison: Dict[str, Any] | None = None
    if not input_errors and prediction["success"] and len(observations) == 2:
        values = {item["solver_id"]: item["value"] for item in observations}
        calibration = prediction.get("calibration_record")
        applied: Dict[str, Any] | None = None
        if isinstance(calibration, Mapping):
            source_id = calibration["source_solver_id"]
            corrected = float(calibration["scale"]) * values[source_id] + float(calibration["offset"])
            values[source_id] = corrected
            applied = {
                "calibration_id": calibration["calibration_id"],
                "record_sha256": _sha(calibration),
                "source_solver_id": source_id,
                "corrected_value": corrected,
                "evidence_class": calibration["evidence_class"],
            }
            source_observation = next(
                item for item in observations if item["solver_id"] == source_id
            )
            if source_observation["evidence_sha256"].get("calibration_record_sha256") != applied["record_sha256"]:
                input_errors.append("observation_calibration_record_sha256_mismatch")
                comparison = None
        ordered_ids = list(case_solver_ids)
        first, second = values[ordered_ids[0]], values[ordered_ids[1]]
        agreement = prediction["agreement"]
        if agreement["metric"] == "absolute":
            discrepancy = abs(first - second)
        else:
            discrepancy = abs(first - second) / max(abs(first), abs(second), 1.0e-30)
        tolerance = float(agreement["tolerance"])
        calibration_uncertainty = (
            float(calibration["uncertainty"])
            if isinstance(calibration, Mapping)
            else 0.0
        )
        conservative_discrepancy = discrepancy + calibration_uncertainty
        if not input_errors:
            comparison = {
                "metric": agreement["metric"],
                "values_after_calibration": {key: values[key] for key in ordered_ids},
                "discrepancy": discrepancy,
                "calibration_uncertainty": calibration_uncertainty,
                "conservative_discrepancy": conservative_discrepancy,
                "tolerance": tolerance,
                "within_tolerance": conservative_discrepancy <= tolerance,
                "applied_calibration": applied,
            }

    input_errors = sorted(set(input_errors))
    if input_errors:
        terminal = "insufficient_evidence"
    elif not prediction["success"]:
        terminal = prediction["terminal"]
    elif comparison and comparison["within_tolerance"]:
        terminal = "reconciled"
    else:
        terminal = "disagreement_detected"
    claims = {
        "reconciled": ["cross_solver_outputs_reconciled"],
        "disagreement_detected": ["cross_solver_disagreement_detected"],
        "calibration_required": ["cross_solver_calibration_required"],
        "outside_shared_validity_domain": ["cross_solver_outside_shared_validity_domain"],
        "agreement_not_predictable": ["cross_solver_agreement_not_predictable"],
        "insufficient_evidence": ["cross_solver_evidence_insufficient"],
    }.get(terminal, ["cross_solver_evidence_insufficient"])
    normalized_request = {"case": dict(case), "observations": observations}
    return {
        "schema": REPORT_SCHEMA,
        "binding_encoding": CANONICAL_DATA_BINDING,
        "terminal": terminal,
        "success": terminal == "reconciled",
        "claims": claims,
        "source_sha256": _sha(normalized_request),
        "request": normalized_request,
        "registry": dict(registry),
        "calibration_store": dict(store),
        "prediction": prediction,
        "comparison": comparison,
        "input_errors": input_errors,
        "scope": "cross_solver_scalar_agreement_only",
        "native_cross_solver_measurement_performed_by_this_module": False,
        "scientific_solution_certified": False,
    }


def write_solver_reconciliation(
    path: Path,
    request: Mapping[str, Any],
    registry: Mapping[str, Any],
    calibration_store: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    report = reconcile_solver_outputs(request, registry, calibration_store)
    artifact = _atomic_write_yaml(Path(path), report)
    return {"report": report, "artifact": artifact}


def verify_solver_reconciliation(report: Mapping[str, Any]) -> Dict[str, Any]:
    errors: List[str] = []
    if report.get("schema") != REPORT_SCHEMA:
        errors.append("report_schema_invalid")
    if report.get("binding_encoding") != CANONICAL_DATA_BINDING:
        errors.append("report_binding_encoding_invalid")
    for field in ("request", "registry", "calibration_store"):
        if not isinstance(report.get(field), Mapping):
            errors.append(f"report_{field}_invalid")
    replay: Dict[str, Any] | None = None
    if not errors:
        try:
            replay = reconcile_solver_outputs(
                report["request"], report["registry"], report["calibration_store"]
            )
        except (KeyError, TypeError, ValueError):
            errors.append("report_replay_failed")
    if replay is not None and _sha(report) != _sha(replay):
        errors.append("report_replay_mismatch")
    return {
        "schema": REPLAY_SCHEMA,
        "binding_encoding": CANONICAL_DATA_BINDING,
        "success": not errors,
        "errors": sorted(set(errors)),
        "source_sha256": report.get("source_sha256"),
        "terminal": report.get("terminal"),
        "replayed_terminal": replay.get("terminal") if replay else None,
    }


def _normalize_observations(raw: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
    errors: List[str] = []
    if not isinstance(raw, list) or len(raw) != 2:
        return [], ["exactly_two_observations_required"]
    result: List[Dict[str, Any]] = []
    for index, item in enumerate(raw):
        prefix = f"observations[{index}]"
        if not isinstance(item, Mapping):
            errors.append(f"{prefix}_must_be_an_object")
            item = {}
        value = _finite_float(item.get("value"))
        evidence_class = item.get("evidence_class")
        raw_evidence = item.get("evidence_sha256")
        evidence: Dict[str, str] = {}
        if isinstance(raw_evidence, Mapping):
            evidence.update(
                {str(key): str(value or "").lower() for key, value in raw_evidence.items()}
            )
        for evidence_name in (
            "canonical_model_sha256",
            "native_artifact_sha256",
            "numerical_certificate_sha256",
            "calibration_record_sha256",
            "analytic_input_sha256",
            "implementation_sha256",
        ):
            if evidence_name in item:
                evidence[evidence_name] = str(item.get(evidence_name) or "").lower()
        normalized = {
            "solver_id": str(item.get("solver_id") or "").strip(),
            "quantity": str(item.get("quantity") or "").strip(),
            "unit": str(item.get("unit") or "").strip(),
            "value": value,
            "solver_build_sha256": str(item.get("solver_build_sha256") or "").lower(),
            "evidence_sha256": evidence,
            "evidence_class": evidence_class,
        }
        for field in ("solver_id", "quantity", "unit"):
            if not normalized[field]:
                errors.append(f"{prefix}.{field}_missing")
        if value is None:
            errors.append(f"{prefix}.value_invalid")
        if not _valid_sha(normalized["solver_build_sha256"]):
            errors.append(f"{prefix}.solver_build_sha256_invalid")
        for field, digest in evidence.items():
            if not field.endswith("_sha256") or not _valid_sha(digest):
                errors.append(f"{prefix}.evidence_sha256.{field}_invalid")
        if evidence_class not in _ALLOWED_EVIDENCE_CLASSES:
            errors.append(f"{prefix}.evidence_class_invalid")
        result.append(normalized)
    ids = [item["solver_id"] for item in result]
    if len(ids) != len(set(ids)):
        errors.append("observation_solver_ids_must_be_unique")
    return result, errors


def _calibration_matches(
    record: Mapping[str, Any],
    requirement: Mapping[str, Any],
    quantity: str,
    unit: str,
    features: Mapping[str, Any],
    solver_builds: Mapping[str, Any],
) -> bool:
    if record.get("source_solver_id") != requirement.get("source_solver_id"):
        return False
    if record.get("target_solver_id") != requirement.get("target_solver_id"):
        return False
    if record.get("kind") != requirement.get("kind"):
        return False
    if record.get("quantity") != quantity or record.get("unit") != unit:
        return False
    if record.get("source_solver_build_sha256") != solver_builds.get(record.get("source_solver_id")):
        return False
    if record.get("target_solver_build_sha256") != solver_builds.get(record.get("target_solver_id")):
        return False
    result = _evaluate_predicates(record.get("validity", []), features)
    return not result["missing"] and not result["conflicts"]


def _validate_predicates(raw: Any, prefix: str) -> List[str]:
    errors: List[str] = []
    if not isinstance(raw, list):
        return [f"{prefix}_must_be_an_array"]
    for index, predicate in enumerate(raw):
        path = f"{prefix}[{index}]"
        if not isinstance(predicate, Mapping):
            errors.append(f"{path}_must_be_an_object")
            continue
        if not str(predicate.get("path") or "").strip():
            errors.append(f"{path}.path_missing")
        operator = predicate.get("operator")
        if operator not in _ALLOWED_OPERATORS:
            errors.append(f"{path}.operator_invalid")
        if operator == "one_of" and not isinstance(predicate.get("value"), list):
            errors.append(f"{path}.value_must_be_array")
        elif operator != "present" and "value" not in predicate:
            errors.append(f"{path}.value_missing")
    return errors


def _evaluate_predicates(predicates: Any, features: Mapping[str, Any]) -> Dict[str, List[str]]:
    missing: List[str] = []
    conflicts: List[str] = []
    for predicate in predicates if isinstance(predicates, list) else []:
        path = str(predicate.get("path") or "")
        exists, actual = _lookup(features, path)
        operator = predicate.get("operator")
        if operator == "present":
            if not exists:
                missing.append(f"predicate_missing:{path}")
            continue
        if not exists:
            missing.append(f"predicate_missing:{path}")
            continue
        expected = predicate.get("value")
        matches = False
        if operator == "equals":
            matches = actual == expected
        elif operator == "one_of":
            matches = actual in expected
        elif operator in {"gte", "lte"}:
            actual_number = _finite_float(actual)
            expected_number = _finite_float(expected)
            matches = bool(
                actual_number is not None and expected_number is not None
                and (actual_number >= expected_number if operator == "gte" else actual_number <= expected_number)
            )
        if not matches:
            conflicts.append(f"predicate_conflict:{path}")
    return {"missing": missing, "conflicts": conflicts}


def _lookup(value: Mapping[str, Any], dotted_path: str) -> Tuple[bool, Any]:
    current: Any = value
    for part in dotted_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return False, None
        current = current[part]
    return True, current


def _atomic_write_yaml(path: Path, value: Mapping[str, Any]) -> Dict[str, Any]:
    # Original output aliases select new YAML without touching retained evidence.
    if path.suffix.lower() == ".json":
        path = path.with_suffix(".yaml")
    yaml_io.write_yaml(path, dict(value), sort_keys=True)
    payload = path.read_bytes()
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)}


def reconciliation_identity(value: Any) -> str:
    """Current owned identity; original reports require the explicit legacy inspector."""
    return canonical_data_sha256(value, "solver-reconciliation")


def _sha(value: Any) -> str:
    return reconciliation_identity(value)


def _valid_sha(value: Any) -> bool:
    return bool(_SHA256_RE.fullmatch(str(value or "").lower()))


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _positive_float(value: Any) -> float | None:
    number = _finite_float(value)
    return number if number is not None and number > 0.0 else None


def _valid_id_pair(value: Any) -> bool:
    return bool(
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(item, str) and item.strip() for item in value)
        and value[0] != value[1]
    )


__all__ = [
    "CALIBRATION_RECORD_SCHEMA",
    "reconciliation_identity",
    "CALIBRATION_STORE_SCHEMA",
    "DEFAULT_REGISTRY_PATH",
    "PREDICTION_SCHEMA",
    "REGISTRY_SCHEMA",
    "REPORT_SCHEMA",
    "load_solver_validity_registry",
    "make_calibration_store",
    "predict_solver_agreement",
    "reconcile_solver_outputs",
    "validate_calibration_store",
    "validate_solver_validity_registry",
    "verify_calibration_store",
    "verify_solver_reconciliation",
    "write_calibration_store",
    "write_solver_reconciliation",
]
