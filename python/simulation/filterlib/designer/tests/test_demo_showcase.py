"""Fast showcase checks: prompt parsing, output rules and a small real receipt."""
from __future__ import annotations

import pytest
import yaml

from simulation.filterlib.designer import demo_showcase as showcase, intent, optimize
from simulation.filterlib.designer.contracts import ContractError


def test_every_showcase_prompt_parses_with_its_stated_masks():
    for name, (prompt, mode, budget) in showcase.SHOWCASE.items():
        res = intent.interpret(prompt)
        assert not res["errors"], name
        req = res["requirement"]
        assert req.min_return_loss_db == pytest.approx(10.0)
        assert mode in ("ga", "ado") and 1 <= budget <= 200
        if "rejection" in prompt:
            assert len(req.stopbands) == 1, name



def test_showcase_margin_matches_the_designer_default():
    from simulation.filter_designer_service import DEFAULT_MARGIN_DB
    assert showcase.MARGIN_DB == DEFAULT_MARGIN_DB


def test_output_must_be_a_new_timestamp_under_root(tmp_path):
    with pytest.raises(ContractError):
        showcase._output(tmp_path / "20261028T000000.000Z")
    with pytest.raises(ContractError):
        showcase._output(showcase.ROOT / "not-a-stamp")
    with pytest.raises(ContractError):
        showcase.run_showcase(tmp_path, only=("S9",))


def test_small_budget_receipt_reports_margins_and_dense_recheck(tmp_path):
    prompt, mode, _ = showcase.SHOWCASE["S1"]
    summary = showcase._one(tmp_path / "S1", "S1", prompt, mode, 4, 26)
    assert summary["status"] == "completed_circuit"
    assert summary["optimizer"]["actual_circuit_calls"] <= 4
    dense = summary["dense_recheck"]
    assert dense["frequency_points"] >= optimize.DENSE_POINTS
    # A pass needs both the tuner's grid and the dense recheck.
    assert summary["spec_met"] == (summary["rf_mask_passed"] and dense["spec_satisfied"])
    assert set(summary["margins"]) >= {"min_passband_rl_db", "stopbands_db"}
    assert summary["reproduce_in_designer"]["optimize"] == {"mode": mode, "evaluations": 4, "seed": 26, "margin_db": showcase.MARGIN_DB}
    for name in ("summary.yaml", "run.yaml", "evaluation_circuit.s2p", "layout.svg", "response.png", "baseline/design.yaml"):
        assert (tmp_path / "S1" / name).is_file(), name
    saved = yaml.safe_load((tmp_path / "S1" / "summary.yaml").read_text(encoding="utf-8"))
    assert saved["spec_met"] == summary["spec_met"]
