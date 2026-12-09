from __future__ import annotations

import copy
from metaclaw_core import yaml_io
import math

import pytest

from validation.refinement_certificate import (
    certify_refinement,
    verify_refinement_certificate,
    write_refinement_certificate,
)


def _observations(values=(11.0, 10.25, 10.0625)) -> list[dict]:
    return [
        {
            "run_id": f"run-{index}",
            "characteristic_size": size,
            "value": value,
            "quantity": "resonant_frequency",
            "unit": "GHz",
            "artifact_sha256": f"{index + 1:x}" * 64,
        }
        for index, (size, value) in enumerate(zip((1.0, 0.5, 0.25), values))
    ]


def test_certifies_quadratic_refinement_and_ignores_solver_declaration() -> None:
    observations = _observations()
    for item in observations:
        item["solver_declared_converged"] = False
    report = certify_refinement(observations)
    assert report["terminal"] == "certified"
    assert report["solver_declared_convergence_used"] is False
    assert report["diagnostics"]["observed_order"] == pytest.approx(2.0)
    assert report["diagnostics"]["extrapolated_value"] == pytest.approx(10.0)
    assert report["claims"] == ["independent_refinement_verified"]


def test_refinement_certificate_is_exposed_by_validation_package() -> None:
    from validation import certify_refinement as exported

    assert exported(_observations())["terminal"] == "certified"


@pytest.mark.parametrize(
    ("name", "mutate", "expected_terminal", "expected_code"),
    [
        ("exact_plateau", lambda o: [dict(x, value=10.0) for x in o], "not_certified", "identical_values"),
        ("only_two", lambda o: o[:2], "insufficient_evidence", "at_least_three_refinement_observations_required"),
        ("missing_hash", lambda o: [dict(x, artifact_sha256="") for x in o], "insufficient_evidence", "artifact_sha256_invalid"),
        ("duplicate_runs", lambda o: [dict(x, run_id="same") for x in o], "insufficient_evidence", "run_ids_must_be_unique"),
        ("duplicate_artifacts", lambda o: [dict(x, artifact_sha256="a" * 64) for x in o], "insufficient_evidence", "artifact_sha256_values_must_be_unique"),
        ("quantity_mismatch", lambda o: [*o[:2], dict(o[2], quantity="gain")], "insufficient_evidence", "quantity_mismatch"),
        ("unit_mismatch", lambda o: [*o[:2], dict(o[2], unit="MHz")], "insufficient_evidence", "unit_mismatch"),
        ("nonfinite", lambda o: [*o[:2], dict(o[2], value=math.nan)], "insufficient_evidence", "value_invalid"),
        ("negative_h", lambda o: [*o[:2], dict(o[2], characteristic_size=-0.25)], "insufficient_evidence", "characteristic_size_invalid"),
        ("increasing_difference", lambda o: _observations((10.0, 10.1, 10.5)), "not_certified", "refinement_differences_do_not_decrease"),
        ("flat_nonzero_difference", lambda o: _observations((10.0, 10.5, 11.0)), "not_certified", "refinement_differences_do_not_decrease"),
        ("partial_plateau", lambda o: _observations((11.0, 10.0, 10.0)), "not_certified", "observed_order_not_estimable"),
        ("irregular_ratio", lambda o: [o[0], dict(o[1], characteristic_size=0.7), o[2]], "not_certified", "refinement_ratio_inconsistent"),
        ("outside_tolerance", lambda o: _observations((20.0, 15.0, 12.5)), "not_certified", "exceeds_tolerance"),
        ("duplicate_h", lambda o: [o[0], dict(o[1], characteristic_size=1.0), o[2]], "not_certified", "strictly_refine"),
        ("oscillatory", lambda o: _observations((100.0, 99.0, 99.25)), "not_certified", "oscillatory"),
    ],
)
def test_refinement_gold_cases(name, mutate, expected_terminal, expected_code) -> None:
    report = certify_refinement(mutate(copy.deepcopy(_observations())))
    assert report["terminal"] == expected_terminal, (name, report)
    if expected_code:
        codes = report["input_errors"] + report["scientific_failures"]
        assert any(expected_code in code for code in codes), (name, report)


def test_certificate_source_hash_is_deterministic() -> None:
    first = certify_refinement(_observations())
    second = certify_refinement(_observations())
    assert first["source_sha256"] == second["source_sha256"]
    assert len(first["source_sha256"]) == 64


def test_mode_identity_must_remain_constant_across_refinement() -> None:
    observations = _observations()
    for item in observations:
        item["mode_identity_sha256"] = "a" * 64
    observations[-1]["mode_identity_sha256"] = "b" * 64
    report = certify_refinement(observations)
    assert report["terminal"] == "insufficient_evidence"
    assert "mode_identity_mismatch_across_refinement_observations" in report[
        "input_errors"
    ]


def test_partial_mode_identity_evidence_fails_closed() -> None:
    observations = _observations()
    observations[0]["mode_identity_sha256"] = "a" * 64
    report = certify_refinement(observations)
    assert report["terminal"] == "insufficient_evidence"
    assert "mode_identity_sha256_required_for_all_observations" in report[
        "input_errors"
    ]


def test_retained_certificate_replays_and_detects_tampering(tmp_path) -> None:
    retained = write_refinement_certificate(tmp_path / "certificate.yaml", _observations())
    certificate = yaml_io.loads((tmp_path / "certificate.yaml").read_text(encoding="utf-8"))
    assert retained["artifact"]["size_bytes"] > 0
    assert verify_refinement_certificate(certificate)["success"] is True

    certificate["terminal"] = "not_certified"
    verification = verify_refinement_certificate(certificate)
    assert verification["success"] is False
    assert "certificate_replay_mismatch" in verification["errors"]
