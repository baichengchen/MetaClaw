"""Harvested TS-002 reference fixtures: source recorded, fabrication rule ported, coarse rules cross-checked."""
from __future__ import annotations

from pathlib import Path
import re

import pytest

from metaclaw_core import yaml_io
from metaclaw_core.unit_cell import contracts, critic

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def reference():
    return yaml_io.read_yaml(FIXTURES / "reference-fixtures.yaml")


def test_source_commit_is_recorded_and_files_are_archived_text():
    source = yaml_io.read_yaml(FIXTURES / "ts002" / "SOURCE.yaml")
    assert re.fullmatch(r"[0-9a-f]{40}", source["source_commit"])
    assert source["deletion_commit"].startswith("3c2556ea")
    for item in source["files"]:
        archived = FIXTURES / "ts002" / item["archived_as"]
        assert archived.suffix == ".txt" and archived.stat().st_size > 0
    text = (FIXTURES / "ts002" / "evaluation-agent.ts.txt").read_text(encoding="utf-8")
    assert "cannot authorize" in text and "fabricate" in text
    assert not any((FIXTURES / "ts002").glob("*.ts"))


def test_fabrication_rule_cases(reference):
    for case in reference["fabrication_rule"]["cases"]:
        result = contracts.recommendation_from_source(case["recommendation"], source=case["source"])
        assert result["recommendation"] == case["expected_recommendation"], case


def test_coarse_physics_rules_against_r1_at_normal_incidence(reference):
    cases = {case["name"]: case for case in reference["physics_critic"]["cases"]}
    wl = cases["wavelength_60ghz"]
    assert critic.wavelength_mm(wl["frequency_ghz"]) == pytest.approx(wl["expected_wavelength_mm"], abs=wl["tolerance_mm"])
    for name in ("pitch_over_half_lambda_rejected", "pitch_under_half_lambda_accepted"):
        case = cases[name]
        # The TS half-wave rule is the normal-incidence specular-only limit of R1 (exit index 1).
        limit = critic.grating_free_pitch_limit_mm(case["frequency_ghz"], 0.0)
        assert limit == pytest.approx(critic.wavelength_mm(case["frequency_ghz"]), rel=1e-12)
        verdict = critic.rule_r1_grating_orders(pitch_x_mm=case["pitch_mm"], pitch_y_mm=case["pitch_mm"],
                                                f_max_ghz=case["frequency_ghz"])
        # A 3 mm pitch at 60 GHz is 0.6 lambda: the coarse rule rejected it, R1 accepts it at normal incidence,
        # because the grating onset is at one wavelength. The fixture records the coarse expectation.
        expected_coarse = case["expected"]
        coarse = "reject" if case["pitch_mm"] > case["pitch_over_lambda"] * critic.wavelength_mm(case["frequency_ghz"]) else "pass"
        assert coarse == expected_coarse
        assert verdict["verdict"] == "pass"
    thick = cases["substrate_over_quarter_lambda"]
    coarse_limit = thick["substrate_over_lambda"] * critic.wavelength_mm(thick["frequency_ghz"])
    assert thick["substrate_thickness_mm"] > coarse_limit
