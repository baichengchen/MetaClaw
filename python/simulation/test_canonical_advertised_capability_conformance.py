from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
from metaclaw_core import yaml_io


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from canonical_gateway import CANONICAL_SOLVER_ADAPTERS  # noqa: E402
import validation.canonical_advertised_capability_conformance as conformance  # noqa: E402


@pytest.fixture(scope="module")
def report():
    return conformance.evaluate_advertised_capability_conformance()


def test_every_advertised_geometry_material_transform_and_parameter_feature_is_exact(
    report,
) -> None:
    assert report["schema_version"] == (
        "metaclaw.canonical-advertised-capability-conformance/2.0"
    )
    assert report["binding_encoding"] == "metaclaw.advertised-conformance-binding/2"
    assert report["evidence_scope"] == (
        "advertised_canonical_geometry_material_parameter_projector_source_no_launch"
    )
    assert report["deterministic"] is True
    assert report["two_root_stable"] is True
    assert report["launch_attempted"] is False
    assert report["native_project_created"] is False
    assert report["summary"]["passed_all"] is True
    assert report["summary"]["solver_count"] == 3
    assert report["summary"]["advertised_feature_count"] == 68
    assert report["summary"]["exact_source_feature_count"] == 68
    assert report["summary"]["advertised_feature_defect_count"] == 0
    assert report["summary"]["expected_blocker_count"] == 7
    assert report["summary"]["unexpected_constraint_acceptance_count"] == 0
    assert len(report["report_sha256"]) == 64

    feature_matrix = {
        (entry["solver"], entry["feature"]): entry
        for entry in report["feature_matrix"]
    }
    assert len(feature_matrix) == report["summary"]["advertised_feature_count"]
    for solver, adapter in CANONICAL_SOLVER_ADAPTERS.items():
        profile, _constraints = adapter.capability_loader()
        advertised = set(conformance._profile_features(profile))
        observed = {
            feature for (target, feature) in feature_matrix if target == solver
        }
        assert observed == advertised
        for feature in advertised:
            entry = feature_matrix[(solver, feature)]
            assert entry["advertised"] is True
            assert entry["status"] == "exact_source_generated"
            assert len(entry["projector_source_test_sha256"]) == 64


def test_required_solver_specific_features_are_present(report) -> None:
    features = {
        (entry["solver"], entry["feature"]) for entry in report["feature_matrix"]
    }
    assert {
        ("hfss", "primitive:sheet"),
        ("hfss", "transform:euler:extrinsic_xyz"),
        ("hfss", "material:electric_loss_tangent:scalar"),
        ("hfss", "material:frequency_validity:true"),
        ("hfss", "named_parameters"),
        ("comsol", "transform:arbitrary_pivot"),
        ("comsol", "material:kind:conductor"),
        ("comsol", "named_parameters"),
        ("remcom_xfdtd", "primitive:cone"),
        ("remcom_xfdtd", "primitive:sheet"),
        ("remcom_xfdtd", "material:kind:perfect_electric_conductor"),
        ("remcom_xfdtd", "material:density:true"),
        ("remcom_xfdtd", "named_parameters"),
    } <= features

    for solver_record in report["solvers"]:
        assert solver_record["passed"] is True
        assert solver_record["case_count"] == 3
        assert len(solver_record["capability_profile_sha256"]) == 64
        assert len(solver_record["projection_constraints_sha256"]) == 64
        for case in solver_record["cases"]:
            assert case["status"] == "exact_source_generated"
            assert case["advertised_feature_defect"] is False
            assert case["two_root_stable"] is True
            assert len(case["projection_sha256"]) == 64
            witness = case["projection_witness"]
            assert isinstance(witness["projected_primitives"], list)
            assert isinstance(witness["projected_booleans"], list)
            assert isinstance(witness["transform_operations"], list)
            assert isinstance(witness["material_kinds"], list)
            assert isinstance(witness["material_properties"], list)
            assert isinstance(witness["parameter_ids"], list)
            assert case["artifact_count"] > 0
            assert case["normalized_total_bytes"] > 0
            assert case["launch_attempted"] is False
            assert case["native_project_created"] is False


def test_unadvertised_or_constrained_transform_variants_are_structured_blockers(
    report,
) -> None:
    blockers = {case["case_id"]: case for case in report["constraint_blocker_cases"]}
    assert set(blockers) == {
        "hfss_noncardinal_axis_angle",
        "hfss_arbitrary_pivot",
        "hfss_negative_scale",
        "comsol_unadvertised_euler",
        "comsol_negative_scale",
        "remcom_xfdtd_unadvertised_euler",
        "remcom_xfdtd_negative_scale",
    }
    for blocker in blockers.values():
        assert blocker["status"] == "expected_structured_blocker"
        assert blocker["issues"]
        assert len(blocker["blocker_sha256"]) == 64
        assert blocker["source_generated"] is False
        assert blocker["launch_attempted"] is False
        assert blocker["native_project_created"] is False


def test_report_is_byte_stable_across_independent_two_root_runs(report) -> None:
    second = conformance.evaluate_advertised_capability_conformance()
    assert second == report
    assert yaml_io.dumps(second, sort_keys=True) == yaml_io.dumps(
        report, sort_keys=True
    )


def test_retained_report_recomputes_current_projector_and_source_behavior(
    tmp_path: Path,
) -> None:
    evidence_root = tmp_path / "retained-capability-evidence"
    retained = conformance.retain_advertised_capability_conformance(evidence_root)
    assert retained["artifact_retention_mode"] == (
        "normalized_inventory_only_source_bytes_ephemeral"
    )
    assert (evidence_root / conformance.REPORT_FILENAME).is_file()
    assert (evidence_root / conformance.REPORT_SHA256_FILENAME).is_file()
    verification = conformance.verify_retained_advertised_capability_conformance(
        evidence_root
    )
    assert verification["verified"] is True
    assert verification["advertised_feature_count"] == 68
    assert verification["expected_blocker_count"] == 7
    assert verification["current_projector_source_regenerated"] is True
    assert verification["launch_attempted"] is False


def test_retained_report_refuses_tamper_and_existing_output(tmp_path: Path) -> None:
    evidence_root = tmp_path / "retained-capability-evidence"
    conformance.retain_advertised_capability_conformance(evidence_root)
    with pytest.raises(conformance.AdvertisedCapabilityConformanceError):
        conformance.retain_advertised_capability_conformance(evidence_root)

    report_path = evidence_root / conformance.REPORT_FILENAME
    payload = yaml_io.loads(report_path.read_text(encoding="utf-8"))
    payload["summary"]["advertised_feature_count"] = 0
    report_path.write_text(yaml_io.dumps(payload), encoding="utf-8")
    with pytest.raises(
        conformance.AdvertisedCapabilityConformanceError,
        match="core hash",
    ):
        conformance.verify_retained_advertised_capability_conformance(
            evidence_root
        )


def test_source_generation_does_not_spawn_a_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_popen(*_args, **_kwargs):
        raise AssertionError("advertised capability conformance must not spawn")

    monkeypatch.setattr(subprocess, "Popen", forbidden_popen)
    report = conformance.evaluate_advertised_capability_conformance()
    assert report["summary"]["passed_all"] is True


def test_advertised_projection_failure_is_a_structured_defect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = conformance._project_source_once

    def fail_one(*, case_id, **kwargs):
        if case_id == "comsol_geometry":
            raise ValueError("deliberate advertised capability regression")
        return original(case_id=case_id, **kwargs)

    monkeypatch.setattr(conformance, "_project_source_once", fail_one)
    report = conformance.evaluate_advertised_capability_conformance()
    assert report["summary"]["passed_all"] is False
    assert report["summary"]["advertised_feature_defect_count"] > 0
    comsol = next(item for item in report["solvers"] if item["solver"] == "comsol")
    geometry = next(item for item in comsol["cases"] if item["case_id"] == "comsol_geometry")
    assert geometry["status"] == "structured_blocker"
    assert geometry["advertised_feature_defect"] is True
    assert geometry["issues"][0]["code"] == "ValueError"
    assert geometry["projector_source_test_sha256"] is None
