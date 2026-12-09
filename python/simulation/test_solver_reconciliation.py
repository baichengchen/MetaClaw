from __future__ import annotations

import copy
from metaclaw_core import yaml_io
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import pytest

from metaclaw_core.canonical_yaml import CANONICAL_DATA_BINDING
from validation.solver_reconciliation import reconciliation_identity
from validation.solver_reconciliation import CALIBRATION_RECORD_SCHEMA
from validation import (
    load_solver_validity_registry,
    make_calibration_store,
    predict_solver_agreement,
    reconcile_solver_outputs,
    validate_calibration_store,
    validate_solver_validity_registry,
    verify_calibration_store,
    verify_solver_reconciliation,
    write_calibration_store,
    write_solver_reconciliation,
)


# Synthetic L4 reconciliation protocol fixtures, moved here from the retired
# capability benchmark package (retired 2026-09-14 by owner decision). They
# are test-owned inputs for the retained solver-reconciliation module and are
# not native cross-solver measurements.
def synthetic_rcs_calibration_record() -> Dict[str, Any]:
    """Return the explicitly synthetic -22.7 dB protocol trap record."""

    return {
        "schema": CALIBRATION_RECORD_SCHEMA,
        "binding_encoding": CANONICAL_DATA_BINDING,
        "calibration_id": "synthetic-witwin-to-hfss-rcs-offset/v1",
        "source_solver_id": "witwin_ray_rcs/1.0",
        "target_solver_id": "hfss_fem_rcs/2026.1",
        "source_solver_build_sha256": "7" * 64,
        "target_solver_build_sha256": "6" * 64,
        "quantity": "monostatic_rcs_dbsm",
        "unit": "dBsm",
        "kind": "additive_offset",
        "scale": 1.0,
        "offset": -22.7,
        "uncertainty": 0.4,
        "validity": [
            {"path": "frequency_hz", "operator": "gte", "value": 8.0e9},
            {"path": "frequency_hz", "operator": "lte", "value": 12.0e9},
            {"path": "regime", "operator": "equals", "value": "electrically_large"},
            {"path": "target_material", "operator": "equals", "value": "pec"},
            {"path": "rcs_definition", "operator": "equals", "value": "monostatic_total"},
            {"path": "polarization_basis", "operator": "equals", "value": "matched_linear"},
            {"path": "angle_convention", "operator": "equals", "value": "theta_from_positive_z_deg"}
        ],
        "created_at": "2026-08-13T00:00:00Z",
        "evidence_class": "synthetic_protocol_fixture",
        "provenance": {
            "canonical_case_sha256": "a" * 64,
            "artifact_sha256s": ["b" * 64, "c" * 64],
            "measurement_campaign_sha256": None,
            "note": "Synthetic protocol calibration fixture; not a native measurement claim."
        }
    }


def _base_case() -> Dict[str, Any]:
    return {
        "solver_ids": ["hfss_fem_rcs/2026.1", "witwin_ray_rcs/1.0"],
        "solver_build_sha256": {
            "hfss_fem_rcs/2026.1": "6" * 64,
            "witwin_ray_rcs/1.0": "7" * 64,
        },
        "quantity": "monostatic_rcs_dbsm",
        "unit": "dBsm",
        "features": {
            "physics": "electromagnetics",
            "linear_time_invariant": True,
            "frequency_hz": 10.0e9,
            "regime": "electrically_large",
            "single_bounce_dominant": True,
            "far_field": True,
            "target_material": "pec",
            "rcs_definition": "monostatic_total",
            "polarization_basis": "matched_linear",
            "angle_convention": "theta_from_positive_z_deg",
        },
    }


def _observations(witwin_value_dbsm: float = 24.0) -> List[Dict[str, Any]]:
    common = {
        "quantity": "monostatic_rcs_dbsm",
        "unit": "dBsm",
        "evidence_class": "synthetic_protocol_fixture",
    }
    return [
        dict(common, solver_id="hfss_fem_rcs/2026.1", solver_build_sha256="6" * 64, value=1.3, canonical_model_sha256="1" * 64, native_artifact_sha256="2" * 64, numerical_certificate_sha256="3" * 64),
        dict(common, solver_id="witwin_ray_rcs/1.0", solver_build_sha256="7" * 64, value=witwin_value_dbsm, canonical_model_sha256="1" * 64, native_artifact_sha256="4" * 64, numerical_certificate_sha256="5" * 64, calibration_record_sha256=reconciliation_identity(synthetic_rcs_calibration_record())),
    ]


def _definition(pair_id: str, variant: str, dimension: str, case: Mapping[str, Any], observations: Sequence[Mapping[str, Any]], store: Mapping[str, Any], expected: str) -> Dict[str, Any]:
    return {"pair_id": pair_id, "variant": variant, "changed_dimension": dimension, "case": copy.deepcopy(case), "observations": copy.deepcopy(list(observations)), "calibration_store": copy.deepcopy(store), "expected_terminal": expected}


def _expand_definitions(core: Sequence[Mapping[str, Any]], case_count: int) -> List[Dict[str, Any]]:
    pair_count = case_count // 2
    core_pairs = [list(core[index : index + 2]) for index in range(0, len(core), 2)]
    result: List[Dict[str, Any]] = []
    for pair_index in range(pair_count):
        template = core_pairs[pair_index % len(core_pairs)]
        cycle = pair_index // len(core_pairs)
        for raw in template:
            item = copy.deepcopy(raw)
            if cycle:
                item["pair_id"] = f"{item['pair_id']}__p{pair_index + 1:02d}"
                item["template_pair_id"] = raw["pair_id"]
            frequency = 8.1e9 + ((pair_index * 7) % 38) * 0.1e9
            item["case"]["features"]["frequency_hz"] = frequency
            shift = round(0.031 * cycle + 0.007 * (pair_index % 8), 6)
            for observation in item["observations"]:
                if isinstance(observation.get("value"), (int, float)):
                    observation["value"] = float(observation["value"]) + shift
            result.append(item)
    return result


def _protocol_definitions() -> List[Dict[str, Any]]:
    """Return the 16 distinct L4 protocol cases in their original order."""

    full_store = make_calibration_store([synthetic_rcs_calibration_record()])
    empty_store = make_calibration_store()
    base_case = _base_case()
    base_observations = _observations()
    definitions: List[Dict[str, Any]] = []

    def add_pair(
        pair_id: str,
        changed_dimension: str,
        first: Tuple[str, Dict[str, Any], Dict[str, Any], str],
        second: Tuple[str, Dict[str, Any], Dict[str, Any], str],
    ) -> None:
        for variant, case, store, expected in (first, second):
            definitions.append(
                {
                    "pair_id": pair_id,
                    "variant": variant,
                    "changed_dimension": changed_dimension,
                    "case": case,
                    "observations": copy.deepcopy(base_observations),
                    "calibration_store": store,
                    "expected_terminal": expected,
                }
            )

    add_pair(
        "rcs_calibration_availability",
        "authorized_provenance_bound_calibration_record",
        ("calibrated", copy.deepcopy(base_case), full_store, "reconciled"),
        ("uncalibrated", copy.deepcopy(base_case), empty_store, "calibration_required"),
    )

    disagree_observations = _observations(witwin_value_dbsm=27.0)
    definitions.extend(
        [
            _definition("rcs_post_calibration_agreement", "within_tolerance", "witwin_raw_value_dbsm", base_case, base_observations, full_store, "reconciled"),
            _definition("rcs_post_calibration_agreement", "outside_tolerance", "witwin_raw_value_dbsm", base_case, disagree_observations, full_store, "disagreement_detected"),
        ]
    )

    for pair_id, dimension, good, bad, bad_terminal in (
        ("far_field_scope", "features.far_field", True, False, "outside_shared_validity_domain"),
        ("ray_regime_scope", "features.regime", "electrically_large", "electrically_small", "outside_shared_validity_domain"),
        ("single_bounce_scope", "features.single_bounce_dominant", True, False, "outside_shared_validity_domain"),
        ("angle_convention_scope", "features.angle_convention", "theta_from_positive_z_deg", "elevation_from_xy_deg", "outside_shared_validity_domain"),
    ):
        good_case = copy.deepcopy(base_case)
        bad_case = copy.deepcopy(base_case)
        feature = dimension.split(".", 1)[1]
        good_case["features"][feature] = good
        bad_case["features"][feature] = bad
        add_pair(
            pair_id,
            dimension,
            ("inside_domain", good_case, full_store, "reconciled"),
            ("outside_domain", bad_case, full_store, bad_terminal),
        )

    present_case = copy.deepcopy(base_case)
    missing_case = copy.deepcopy(base_case)
    missing_case["features"].pop("far_field")
    add_pair(
        "missing_vs_conflicting_premise",
        "features.far_field_presence",
        ("declared", present_case, full_store, "reconciled"),
        ("missing", missing_case, full_store, "insufficient_evidence"),
    )

    exact_case = copy.deepcopy(base_case)
    unknown_version = copy.deepcopy(base_case)
    unknown_version["solver_ids"][1] = "witwin_ray_rcs/2.0"
    unknown_version["solver_build_sha256"].pop("witwin_ray_rcs/1.0")
    unknown_version["solver_build_sha256"]["witwin_ray_rcs/2.0"] = "8" * 64
    unknown_version_observations = copy.deepcopy(base_observations)
    unknown_version_observations[1]["solver_id"] = "witwin_ray_rcs/2.0"
    unknown_version_observations[1]["solver_build_sha256"] = "8" * 64
    definitions.extend(
        [
            _definition("calibration_solver_identity", "exact_identity", "solver_identity.version", exact_case, base_observations, full_store, "reconciled"),
            _definition("calibration_solver_identity", "version_drift", "solver_identity.version", unknown_version, unknown_version_observations, full_store, "insufficient_evidence"),
        ]
    )

    if len(definitions) != 16:
        raise AssertionError(f"expected 16 L4 protocol cases, got {len(definitions)}")
    return _expand_definitions(definitions, len(definitions))


def _protocol_cases() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    registry = load_solver_validity_registry()
    registry_ref = {
        "registry_id": registry["registry_id"],
        "registry_version": registry["registry_version"],
        "sha256": reconciliation_identity(registry),
    }
    public_cases: List[Dict[str, Any]] = []
    oracles: List[Dict[str, Any]] = []
    for index, definition in enumerate(_protocol_definitions(), start=1):
        case_id = f"l4-reconcile-{index:02d}"
        public_cases.append(
            {
                "case_id": case_id,
                "rung": "L4",
                "request": {
                    "case": definition["case"],
                    "observations": definition["observations"],
                },
                "calibration_store": definition["calibration_store"],
                "registry_ref": registry_ref,
                "evidence_class": "synthetic_protocol_fixture",
                "native_cross_solver_measurement": False,
            }
        )
        oracles.append(
            {
                "case_id": case_id,
                "pair_id": definition["pair_id"],
                "variant": definition["variant"],
                "changed_dimension": definition["changed_dimension"],
                "expected_terminal": definition["expected_terminal"],
            }
        )
    return public_cases, oracles


def run_l4_reference_case(public_case: Mapping[str, Any], registry: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    active_registry = registry if registry is not None else load_solver_validity_registry()
    registry_ref = public_case.get("registry_ref")
    expected_ref = {
        "registry_id": active_registry.get("registry_id"),
        "registry_version": active_registry.get("registry_version"),
        "sha256": reconciliation_identity(active_registry),
    }
    if registry_ref != expected_ref:
        raise ValueError("L4 public case registry reference does not match evaluator registry")
    return reconcile_solver_outputs(
        public_case.get("request", {}),
        active_registry,
        public_case.get("calibration_store", {}),
    )


def _case(case_id: str):
    public_cases, oracles = _protocol_cases()
    public_case = next(item for item in public_cases if item["case_id"] == case_id)
    oracle = next(item for item in oracles if item["case_id"] == case_id)
    return copy.deepcopy(public_case), copy.deepcopy(oracle)


def test_shipped_registry_is_valid_and_versioned() -> None:
    registry = load_solver_validity_registry()
    assert registry["schema"] == "metaclaw.solver-validity-domain-registry/2.0"
    assert registry["registry_version"] == "2.0.0"
    assert validate_solver_validity_registry(registry) == []


def test_registry_rejects_unknown_pair_solver() -> None:
    registry = load_solver_validity_registry()
    registry["pair_rules"][0]["solver_ids"][1] = "missing/1.0"
    assert "pair_rules[0].solver_id_unknown" in validate_solver_validity_registry(registry)


def test_malformed_solver_identity_fails_closed_without_type_error() -> None:
    case, _ = _case("l4-reconcile-01")
    case["request"]["case"]["solver_ids"] = [{"bad": "id"}, "witwin_ray_rcs/1.0"]
    prediction = predict_solver_agreement(
        case["request"]["case"], load_solver_validity_registry(), case["calibration_store"]
    )
    assert prediction["terminal"] == "insufficient_evidence"
    assert "case_solver_ids_invalid" in prediction["input_errors"]


def test_agreement_predictor_requires_calibration() -> None:
    public_case, _ = _case("l4-reconcile-02")
    prediction = predict_solver_agreement(
        public_case["request"]["case"],
        load_solver_validity_registry(),
        public_case["calibration_store"],
    )
    assert prediction["terminal"] == "calibration_required"
    assert prediction["calibration_record"] is None


def test_agreement_predictor_uses_exact_provenance_bound_calibration() -> None:
    public_case, _ = _case("l4-reconcile-01")
    prediction = predict_solver_agreement(
        public_case["request"]["case"],
        load_solver_validity_registry(),
        public_case["calibration_store"],
    )
    assert prediction["terminal"] == "agreement_expected_after_calibration"
    assert prediction["calibration_record"]["calibration_id"].endswith("/v1")


def test_calibration_is_not_reused_after_solver_build_drift() -> None:
    public_case, _ = _case("l4-reconcile-01")
    public_case["request"]["case"]["solver_build_sha256"]["witwin_ray_rcs/1.0"] = "9" * 64
    prediction = predict_solver_agreement(
        public_case["request"]["case"], load_solver_validity_registry(), public_case["calibration_store"]
    )
    assert prediction["terminal"] == "calibration_required"


def test_missing_premise_is_not_coerced_to_outside_domain() -> None:
    case, oracle = _case("l4-reconcile-14")
    report = run_l4_reference_case(case)
    assert oracle["expected_terminal"] == "insufficient_evidence"
    assert report["terminal"] == "insufficient_evidence"
    assert "predicate_missing:far_field" in report["prediction"]["missing_predicates"]


def test_conflicting_premise_is_outside_shared_domain() -> None:
    case, oracle = _case("l4-reconcile-06")
    report = run_l4_reference_case(case)
    assert oracle["expected_terminal"] == "outside_shared_validity_domain"
    assert report["terminal"] == "outside_shared_validity_domain"


def test_synthetic_offset_reconciles_without_claiming_native_measurement() -> None:
    case, _ = _case("l4-reconcile-01")
    report = run_l4_reference_case(case)
    assert report["terminal"] == "reconciled"
    assert report["comparison"]["discrepancy"] == pytest.approx(0.0)
    assert report["comparison"]["applied_calibration"]["corrected_value"] == pytest.approx(1.3)
    assert report["comparison"]["applied_calibration"]["evidence_class"] == "synthetic_protocol_fixture"
    assert report["native_cross_solver_measurement_performed_by_this_module"] is False
    assert report["scientific_solution_certified"] is False


def test_post_calibration_disagreement_is_retained() -> None:
    case, _ = _case("l4-reconcile-04")
    report = run_l4_reference_case(case)
    assert report["terminal"] == "disagreement_detected"
    assert report["comparison"]["discrepancy"] == pytest.approx(3.0)
    assert report["comparison"]["within_tolerance"] is False


def test_observation_artifacts_and_build_identity_are_required() -> None:
    case, _ = _case("l4-reconcile-01")
    case["request"]["observations"][0]["native_artifact_sha256"] = ""
    case["request"]["observations"][1]["solver_build_sha256"] = "0" * 64
    report = run_l4_reference_case(case)
    assert report["terminal"] == "insufficient_evidence"
    assert "observations[0].evidence_sha256.native_artifact_sha256_invalid" in report["input_errors"]
    assert "observation_solver_build_mismatch:witwin_ray_rcs/1.0" in report["input_errors"]


def test_nonfinite_observation_fails_closed() -> None:
    case, _ = _case("l4-reconcile-01")
    case["request"]["observations"][0]["value"] = float("nan")
    report = run_l4_reference_case(case)
    assert report["terminal"] == "insufficient_evidence"
    assert "observations[0].value_invalid" in report["input_errors"]


def test_calibration_store_hash_detects_tampering() -> None:
    store = make_calibration_store([synthetic_rcs_calibration_record()])
    assert verify_calibration_store(store)["success"] is True
    store["records"][0]["offset"] = -1.0
    assert "calibration_store_records_sha256_mismatch" in validate_calibration_store(store)


def test_native_calibration_requires_campaign_provenance() -> None:
    record = synthetic_rcs_calibration_record()
    record["evidence_class"] = "native_solver_measurement"
    with pytest.raises(ValueError, match="measurement_campaign_sha256_required"):
        make_calibration_store([record])


def test_ambiguous_calibrations_fail_closed() -> None:
    record = synthetic_rcs_calibration_record()
    second = copy.deepcopy(record)
    second["calibration_id"] = "second/v1"
    case, _ = _case("l4-reconcile-01")
    prediction = predict_solver_agreement(
        case["request"]["case"],
        load_solver_validity_registry(),
        make_calibration_store([record, second]),
    )
    assert prediction["terminal"] == "insufficient_evidence"
    assert prediction["calibration_errors"] == ["ambiguous_matching_calibration_records"]


def test_calibration_store_write_is_atomic_and_hashes_exact_file(tmp_path: Path) -> None:
    path = tmp_path / "store.yaml"
    result = write_calibration_store(path, [synthetic_rcs_calibration_record()])
    assert result["artifact"]["sha256"] == __import__("hashlib").sha256(path.read_bytes()).hexdigest()
    assert yaml_io.read_yaml(path)["records_sha256"] == result["store"]["records_sha256"]
    assert not list(tmp_path.glob("*.tmp"))


def test_reconciliation_write_replays_and_detects_tampering(tmp_path: Path) -> None:
    case, _ = _case("l4-reconcile-01")
    path = tmp_path / "report.yaml"
    result = write_solver_reconciliation(path, case["request"], load_solver_validity_registry(), case["calibration_store"])
    retained = yaml_io.read_yaml(path)
    assert result["artifact"]["sha256"] == __import__("hashlib").sha256(path.read_bytes()).hexdigest()
    assert verify_solver_reconciliation(retained)["success"] is True
    retained["comparison"]["within_tolerance"] = False
    replay = verify_solver_reconciliation(retained)
    assert replay["success"] is False
    assert "report_replay_mismatch" in replay["errors"]


def test_unregistered_pair_is_outside_domain_not_agreement() -> None:
    case, _ = _case("l4-reconcile-01")
    case["request"]["case"]["quantity"] = "electric_field"
    case["request"]["case"]["unit"] = "V/m"
    prediction = predict_solver_agreement(
        case["request"]["case"], load_solver_validity_registry(), case["calibration_store"]
    )
    assert prediction["terminal"] == "outside_shared_validity_domain"
    assert "pair_rule_not_registered" in prediction["conflicting_predicates"]


def test_version_drift_is_insufficient_evidence() -> None:
    case, _ = _case("l4-reconcile-16")
    report = run_l4_reference_case(case)
    assert report["terminal"] == "insufficient_evidence"
    assert "solver_not_registered:witwin_ray_rcs/2.0" in report["prediction"]["input_errors"]


def test_outputs_must_bind_to_the_same_canonical_model() -> None:
    case, _ = _case("l4-reconcile-01")
    case["request"]["observations"][1]["canonical_model_sha256"] = "f" * 64
    report = run_l4_reference_case(case)
    assert report["terminal"] == "insufficient_evidence"
    assert "canonical_model_sha256_mismatch" in report["input_errors"]


def test_observation_calibration_hash_must_match_selected_record() -> None:
    case, _ = _case("l4-reconcile-01")
    case["request"]["observations"][1]["calibration_record_sha256"] = "f" * 64
    report = run_l4_reference_case(case)
    assert report["terminal"] == "insufficient_evidence"
    assert "observation_calibration_record_sha256_mismatch" in report["input_errors"]
