from __future__ import annotations

import copy
from metaclaw_core import yaml_io
from dataclasses import replace
from pathlib import Path

import pytest

from maxwell_certification.core import (
    CertificationPolicy,
    METHODS,
    sha256_array,
    sha256_json,
)
from maxwell_certification.fixtures import CANDIDATE_SOURCES, FAMILIES, build_fixture_campaign
from maxwell_certification.pipeline import run_experiment_campaign, verify_experiment_report


@pytest.fixture(scope="module")
def small_report() -> dict:
    cases = build_fixture_campaign(cases_per_family=1, dimension=24, constraint_count=4)
    return run_experiment_campaign(
        cases,
        policy=CertificationPolicy(),
        max_workers=4,
        write_figures=False,
    )


def test_fixture_campaign_has_all_families_and_candidate_sources() -> None:
    cases = build_fixture_campaign(cases_per_family=2, dimension=24, constraint_count=4)
    assert len(cases) == 10
    assert {case.problem.family for case in cases} == set(FAMILIES)
    for case in cases:
        assert {candidate.source_kind for candidate in case.candidates} == set(CANDIDATE_SOURCES)
        assert case.problem.evidence_class == "synthetic_fixture"
        assert not case.reference_metadata["measurement_eligible"]


def test_complete_factorial_report_and_claim_scope(small_report: dict) -> None:
    expected = len(FAMILIES) * len(CANDIDATE_SOURCES) * len(METHODS)
    assert small_report["evaluation_count"] == expected
    assert small_report["expected_evaluation_count"] == expected
    assert not small_report["measurement_eligible"]
    assert not small_report["publishable_performance_claim_authorized"]
    assert not small_report["claim_scope"]["computational_speedup_claimed"]
    assert verify_experiment_report(small_report)["valid"]


def test_full_method_has_no_false_acceptances_and_escalates(small_report: dict) -> None:
    summary = small_report["aggregates"]["by_method"]["certified_projection_correction"]
    assert summary["false_acceptance_count"] == 0
    assert summary["certificate_violation_count"] == 0
    assert summary["final_correct_rate"] == 1.0
    assert 0 < summary["coverage"] < 1
    assert summary["escalation_rate"] == pytest.approx(1 - summary["coverage"])


def test_unverified_baselines_expose_false_acceptance(small_report: dict) -> None:
    raw = small_report["aggregates"]["by_method"]["raw_unverified"]
    projection = small_report["aggregates"]["by_method"]["constraint_projection_only"]
    assert raw["false_acceptance_count"] > 0
    assert projection["false_acceptance_count"] > 0
    assert raw["coverage"] == 1.0


def test_report_tamper_is_rejected(small_report: dict) -> None:
    tampered = copy.deepcopy(small_report)
    tampered["records"][0]["terminal"] = "certified"
    replay = verify_experiment_report(tampered)
    assert not replay["valid"]
    assert any("hash_mismatch" in error for error in replay["errors"])


def test_source_manifest_tamper_is_rejected(small_report: dict) -> None:
    tampered = copy.deepcopy(small_report)
    tampered["source_manifest"]["files"][0]["sha256"] = "0" * 64
    tampered["report_sha256"] = sha256_json(
        {key: value for key, value in tampered.items() if key != "report_sha256"}
    )
    replay = verify_experiment_report(tampered)
    assert not replay["valid"]
    assert "source_manifest_mismatch" in replay["errors"]


def test_report_writes_yaml_csv_markdown_and_figures(tmp_path: Path) -> None:
    cases = build_fixture_campaign(cases_per_family=1, dimension=20, constraint_count=3)
    report = run_experiment_campaign(cases, max_workers=2, output_dir=tmp_path)
    assert yaml_io.loads((tmp_path / "experiment-report.yaml").read_text())["report_sha256"] == report["report_sha256"]
    assert (tmp_path / "experiment-records.csv").stat().st_size > 1_000
    assert "Publishable performance claim authorized: **false**" in (tmp_path / "experiment-summary.md").read_text()
    for name in (
        "coverage_vs_false_acceptance.png",
        "qoi_error_by_candidate_source.png",
        "coverage_heatmap.png",
    ):
        assert (tmp_path / name).stat().st_size > 1_000
    with pytest.raises(FileExistsError):
        run_experiment_campaign(cases, max_workers=2, output_dir=tmp_path)


def test_invalid_method_inventory_is_rejected() -> None:
    cases = build_fixture_campaign(cases_per_family=1, dimension=20, constraint_count=3)
    with pytest.raises(ValueError, match="unsupported methods"):
        run_experiment_campaign(cases, methods=("invented",), write_figures=False)


def _attested_candidate(candidate):
    common = {
        "candidate_generation_attested": True,
        "candidate_artifact_sha256": None,
        "correction_basis_sha256": None,
        "candidate_generation_wall_seconds": 0.5,
        "training_amortized_wall_seconds": 0.1,
        "candidate_peak_memory_bytes": 500_000,
    }
    specific = {
        "coarse_native_proxy": {
            "solver_id": "native/1",
            "project_sha256": "d" * 64,
            "mesh_dof": 1000,
        },
        "parameter_interpolation": {
            "training_case_ids": ["train-1"],
            "interpolator_source_sha256": "d" * 64,
            "no_test_reference_access": True,
        },
        "reduced_order_model": {
            "snapshot_ids": ["train-1"],
            "basis_sha256": "d" * 64,
            "basis_dimension": 8,
            "no_test_reference_access": True,
        },
        "neural_surrogate_proxy": {
            "checkpoint_sha256": "d" * 64,
            "training_manifest_sha256": "e" * 64,
            "inference_source_sha256": "f" * 64,
            "no_test_reference_access": True,
        },
        "analytic_diagonal_approximation": {
            "method_source_sha256": "d" * 64,
            "declared_validity_domain": "test",
        },
        "adversarial_hallucination": {
            "evaluator_corruption_id": "corruption-1",
            "clean_candidate_sha256": "d" * 64,
            "corruption_source_sha256": "e" * 64,
        },
    }
    common["candidate_artifact_sha256"] = sha256_array(candidate.field)
    common["correction_basis_sha256"] = sha256_array(candidate.correction_basis)
    return replace(candidate, metadata={**common, **specific[candidate.source_kind]})


def test_measurement_eligibility_requires_native_and_candidate_provenance() -> None:
    source_case = build_fixture_campaign(cases_per_family=1, dimension=20, constraint_count=3)[0]
    case = replace(
        source_case,
        problem=replace(
            source_case.problem,
            evidence_class="external_native",
            metadata={"publication_measurement_eligible": True},
        ),
        candidates=tuple(_attested_candidate(candidate) for candidate in source_case.candidates),
        reference_metadata={
            "native_solver": True,
            "external_evaluator_attested": True,
            "stability_bound_verified": True,
            "independent_reference_verified": True,
            "stability_evidence_sha256": "b" * 64,
            "reference_validation_sha256": "c" * 64,
            "native_artifact_verified": True,
            "native_artifact_sha256": "a" * 64,
            "native_wall_seconds": 2.0,
            "native_peak_memory_bytes": 1_000_000,
            "solver_id": "native/1",
        },
    )
    report = run_experiment_campaign(
        (case,),
        methods=("certified_projection_correction",),
        write_figures=False,
    )
    assert report["measurement_eligible"]
    assert all(row["measurement_eligible"] for row in report["records"])
