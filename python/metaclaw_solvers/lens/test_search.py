"""Physical inverse-design invariants around the real unified evaluator."""
from copy import deepcopy
import time

import numpy as np
import pytest

from metaclaw_core.lens_contract import default_scene
from metaclaw_solvers.lens.analytical import compile_candidate, evaluate
from metaclaw_solvers.lens.search import _candidate, optimize, variables
from metaclaw_solvers.lens.test_pngf import tiny_scene


def search_scene(fidelity="pngf"):
    spec, _ = tiny_scene(True, False, "bistatic")
    spec["solver"]["fidelity"] = fidelity
    spec["observation"]["grid_shape"] = [5, 7]
    spec["optimization"].update(max_evaluations=8, max_seconds=60., variables=[
        {"path": "candidate.lenses.0.thickness_m.0", "lower": .0002, "upper": .0003, "step": .0001},
        {"path": "candidate.lenses.0.transform.position_m.0", "lower": -.0001, "upper": .0001, "step": .0001},
        {"path": "candidate.lenses.0.transform.position_m.2", "lower": .009, "upper": .011, "step": .0001, "locked": True}])
    return spec


def test_source_pose_optimization_does_not_regenerate_locked_lens():
    spec = default_scene()
    initial = compile_candidate(spec)
    spec["optimization"]["variables"] = [
        {"path": "tx.transform.position_m.0", "lower": 0., "upper": .005, "step": .001},
        {"path": "candidate.lenses.0.thickness_m.0", "lower": .0004, "upper": .2,
         "step": .0002, "locked": True}]
    definitions = variables(spec, initial)
    changed_scene, changed = _candidate(spec, initial, definitions, [.005], 7)
    assert changed_scene["tx"]["transform"]["position_m"][0] == .005
    assert changed["lenses"][0]["thickness_m"] == initial["lenses"][0]["thickness_m"]
    assert changed["lenses"][0]["phase_rad"] == initial["lenses"][0]["phase_rad"]
    assert initial["lenses"][0]["transform"] == changed["lenses"][0]["transform"]


def test_actual_pngf_ga_bounded_reproducible_best_and_locked_variables():
    spec = search_scene()
    first = optimize(spec, fidelity="pngf", mode="ga")
    second = optimize(spec, fidelity="pngf", mode="ga")
    def successful(result):
        return [row for row in result["search"]["trace"] if "score" in row]
    trace = successful(first)
    assert any(row["kind"] == "proposal" for row in trace)
    assert first["search"]["evaluations"] <= 8
    assert first["search"]["elapsed_seconds"] < 60
    assert [row.get("values") for row in trace] == [row.get("values") for row in successful(second)]
    np.testing.assert_allclose([row["score"] for row in trace], [row["score"] for row in successful(second)], rtol=1e-13)
    for row in trace:
        if row.get("values"):
            thickness, x = row["values"]
            assert .0002 <= thickness <= .0003
            assert -.0001 <= x <= .0001
    eligible = [row for row in trace if row["kind"] not in ("no_lens", "uniform_control")]
    winner = max(eligible, key=lambda row: row["score"])
    assert first["candidate_id"] == winner["candidate_id"]
    assert first["candidate"]["lenses"][0]["transform"]["position_m"][2] == .01
    assert first["candidate"]["lenses"][0]["material"] == spec["lenses"][0]["material"]
    assert first["records"][0]["evidence"]["physical_geometry_evaluated"]
    assert first["search"]["trace"][-1]["kind"] == "fresh_final_evaluation"
    receipt = first["search"]["fresh_final_evaluation"]
    assert receipt["performed"] and receipt["fresh_pngf_source_solve"]
    assert receipt["fresh_evaluation_id"] != receipt["previous_evaluation_id"]
    assert first["records"][0]["evidence"]["fresh_solution_requested"]
    assert not first["records"][0]["evidence"]["source_basis_solution_reused"]


def test_hybrid_revalidates_and_reranks_exact_physical_candidates():
    result = optimize(search_scene("hybrid"), fidelity="hybrid", mode="ga")
    assert result["fidelity"] == "hybrid"
    assert result.get("analytical_metrics")
    final_id = result["candidate"]["id"]
    assert result["candidate_id"] == final_id
    assert all(row["candidate_id"] == final_id and row["evidence"]["candidate_id"] == final_id for row in result["records"])
    physical = [row for row in result["search"]["trace"]
                if row.get("fidelity") == "pngf" or row["kind"].startswith("physical_")]
    assert len({row["candidate_id"] for row in physical}) >= 2
    assert result["search"]["evaluations"] <= 8
    exact = evaluate(result["scene"], result["candidate"], "pngf")
    assert exact["candidate_id"] == final_id
    np.testing.assert_allclose(exact["metrics"]["target_intensity"], result["metrics"]["target_intensity"], rtol=1e-13)


def test_imported_magnitude_or_unqualified_source_never_gets_solver_badge():
    spec = search_scene()
    spec["tx"]["element_model"] = "magnitude_pattern"
    with pytest.raises(ValueError, match="calibrated complex field"):
        evaluate(spec, fidelity="pngf")


def test_duplicate_ado_proposal_gets_new_decision_and_rejection_feedback():
    class Advisor:
        calls = []
        def propose(self, **kwargs):
            self.calls.append(kwargs)
            # Contract-only advisor fixture. Physical evaluations are real;
            # actual local model evidence is retained separately.
            if len(self.calls) == 1:
                values = kwargs["evidence"]["best_values"]
            else:
                values = [.0002, .0001]
            return {"values": values}, {"fixture": True}
    advisor = Advisor()
    spec = search_scene()
    spec["optimization"]["max_evaluations"] = 5
    result = optimize(spec, fidelity="pngf", mode="ado", advisor=advisor,
                      model_selection={"model": "fixture", "base_url": "http://127.0.0.1:11434"})
    assert [call["decision_index"] for call in advisor.calls] == [1, 2]
    assert advisor.calls[1]["evidence"]["recent_rejections"][0]["kind"] == "duplicate_proposal"
    assert advisor.calls[1]["evidence"]["evaluated_vectors"]
    assert result["search"]["evaluations"] == 5
    assert result["search"]["model_decisions"] == 2


def test_cancelled_search_persists_exact_best_fields_without_completed_result(tmp_path):
    from metaclaw_core import yaml_io
    from metaclaw_solvers.lens.worker import checkpoint_best
    stopped = [False]
    captured = []
    def checkpoint(result, search):
        checkpoint_best(tmp_path, "001122334455", result, search)
        captured.append(result)
        stopped[0] = True
    with pytest.raises(InterruptedError, match="cancelled"):
        optimize(search_scene(), fidelity="pngf", mode="ga", checkpoint=checkpoint,
                 cancelled=lambda: stopped[0])
    pointer = yaml_io.read_yaml(tmp_path/"best-checkpoint.yaml", max_bytes=8*1024*1024)
    assert pointer["complete"] is False
    assert pointer["candidate_id"] == captured[-1]["candidate_id"]
    assert pointer["search"]["evaluations"] == 3
    assert not (tmp_path/"result.yaml").exists()
    with np.load(tmp_path/pointer["fields_artifact"], allow_pickle=False) as fields:
        assert fields["candidate_id"].item() == captured[-1]["candidate_id"]
        raw = captured[-1]["records"][0]["fields"]["tx_lens"]
        np.testing.assert_array_equal(fields["r0_tx_lens"], np.asarray(raw["real"])+1j*np.asarray(raw["imag"]))
    spec = search_scene()
    spec["tx"]["frequency_response"] = [
        {"frequency_Hz": 62e9, "response": [1., 0.]},
        {"frequency_Hz": 62.5e9, "response": [1., 0.]}]
    with pytest.raises(ValueError, match="cover every requested frequency"):
        evaluate(spec, fidelity="pngf")


def test_search_reserves_measured_wall_time_for_fresh_final(monkeypatch):
    from metaclaw_solvers.lens import search
    real_evaluate = search.evaluate
    scene = search_scene("analytical")
    scene["optimization"].update(max_evaluations=7, max_seconds=5.)
    def measured(*args, **kwargs):
        time.sleep(.25)
        return real_evaluate(*args, **kwargs)
    monkeypatch.setattr(search, "evaluate", measured)
    result = optimize(scene, fidelity="analytical", mode="ga")
    assert result["search"]["stop_reason"] == "time_reserve_for_fresh_final"
    assert result["search"]["fresh_final_evaluation"]["performed"] is True
    assert result["search"]["evaluations"] == 4


def test_search_timeout_is_not_reported_as_user_cancellation():
    with pytest.raises(TimeoutError, match="wall-time budget"):
        optimize(search_scene("analytical"), fidelity="analytical", mode="ga",
                 cancelled=lambda: True, stop_reason=lambda: "timeout")


def test_ado_second_physical_proposal_receives_prior_numerical_feedback():
    class Advisor:
        calls = []
        def propose(self, **kwargs):
            self.calls.append(kwargs)
            return {"values": [.0002, .0001 if len(self.calls) == 1 else -.0001]}, {"fixture": True}
    advisor = Advisor()
    scene = search_scene("analytical")
    scene["optimization"]["max_evaluations"] = 6
    result = optimize(scene, fidelity="analytical", mode="ado", advisor=advisor,
                      model_selection={"model": "fixture", "base_url": "http://127.0.0.1:11434"})
    assert len(advisor.calls) == 2
    assert all(call["response_envelope"] == "optional_yaml_fence" for call in advisor.calls)
    prior = [r for r in advisor.calls[1]["evidence"]["last_evaluations"] if r["kind"] == "proposal"]
    assert len(prior) == 1 and prior[0]["metrics"]["target_intensity"] > 0
    assert prior[0]["values"] == [.0002, .0001]
    assert result["search"]["evaluations"] == 6
    assert result["search"]["fresh_final_evaluation"]["performed"]
    proposal_rows = [r for r in result["search"]["trace"] if r["kind"] == "ado_proposal"]
    assert proposal_rows[1]["feedback"] == advisor.calls[1]["evidence"]
    recorded_prior = next(r for r in proposal_rows[1]["feedback"]["last_evaluations"] if r["kind"] == "proposal")
    assert recorded_prior["score"] == prior[0]["score"]
    assert all("receipt" not in r and "feedback" not in r for r in proposal_rows[1]["feedback"]["last_evaluations"])


def test_fenced_model_values_reach_real_evaluator_and_keep_domain_bounds():
    from metaclaw_core.ado.ollama import OllamaClient
    calls = []
    def transport(path, body, timeout):
        if path == "/api/tags":
            return {"models": [{"name": "model-fixture"}]}
        calls.append(body)
        value = .0001 if len(calls) == 1 else -.0001
        return {"model": "model-fixture", "done": True, "done_reason": "stop", "total_duration": 123,
                "message": {"content": f"```yaml\nvalues: [0.0002, {value}]\n```"}}
    scene = search_scene("analytical")
    scene["optimization"]["max_evaluations"] = 6
    result = optimize(scene, mode="ado", fidelity="analytical",
        advisor=OllamaClient("http://127.0.0.1:11434", synthetic_transport=True, transport=transport),
        model_selection={"model": "model-fixture", "base_url": "http://127.0.0.1:11434"})
    proposals = [r for r in result["search"]["trace"] if r["kind"] == "proposal"]
    assert [r["values"] for r in proposals] == [[.0002, .0001], [.0002, -.0001]]
    assert all(r["metrics"]["target_intensity"] > 0 for r in proposals)
    assert result["search"]["evaluations"] == 6 and len(calls) == 2
    receipts = [r["receipt"] for r in result["search"]["trace"] if r["kind"] == "ado_proposal"]
    assert all(r["response_envelope"]["fence_removed"] and r["automatic_retries"] == 0 for r in receipts)
    replies = ["[0.2, 0.0]", "[0.0002, 0.00015]", "[0.0002, 0.0001]", "[0.0002, -0.0001]"]
    recovered_calls = []
    def recovering_transport(path, body, timeout):
        if path == "/api/tags": return {"models": [{"name": "model-fixture"}]}
        recovered_calls.append(body)
        return {"model": "model-fixture", "done": True, "done_reason": "stop", "total_duration": 123,
                "message": {"content": f"```yaml\nvalues: {replies[len(recovered_calls)-1]}\n```"}}
    recovered = optimize(scene, mode="ado", fidelity="analytical",
        advisor=OllamaClient("http://127.0.0.1:11434", synthetic_transport=True, transport=recovering_transport),
        model_selection={"model": "model-fixture", "base_url": "http://127.0.0.1:11434"})
    invalid = [r for r in recovered["search"]["trace"] if r["kind"] == "invalid_proposal"]
    assert [(r["decision"], r["values"]) for r in invalid] == [(1, [.2, 0.]), (2, [.0002, .00015])]
    assert "candidate.lenses.0.thickness_m.0" in invalid[0]["reason"] and "position_m.0" not in invalid[0]["reason"]
    assert "candidate.lenses.0.transform.position_m.0" in invalid[1]["reason"]
    assert [r["values"] for r in recovered["search"]["trace"] if r["kind"] == "proposal"] == [[.0002, .0001], [.0002, -.0001]]
    assert recovered["search"]["stop_reason"] == "evaluation_limit" and recovered["search"]["evaluations"] == 6
    feedback = [r["feedback"]["recent_rejections"] for r in recovered["search"]["trace"] if r["kind"] == "ado_proposal"]
    assert feedback[1] == invalid[:1] and feedback[2] == invalid
    def invalid_transport(path, body, timeout):
        if path == "/api/tags": return {"models": [{"name": "model-fixture"}]}
        return {"model": "model-fixture", "done": True, "done_reason": "stop", "total_duration": 123,
                "message": {"content": "```yaml\nvalues: [0.2, 0.0]\n```"}}
    rejected = optimize(scene, mode="ado", fidelity="analytical",
        advisor=OllamaClient("http://127.0.0.1:11434", synthetic_transport=True, transport=invalid_transport),
        model_selection={"model": "model-fixture", "base_url": "http://127.0.0.1:11434"})
    assert rejected["search"]["stop_reason"] == "proposal_allowance_exhausted"
    assert rejected["search"]["evaluations"] == 4
    assert sum(r["kind"] == "invalid_proposal" for r in rejected["search"]["trace"]) == 31
    assert not any(r["kind"] in {"proposal", "search_failure"} for r in rejected["search"]["trace"])
    assert rejected["candidate"]["lenses"] == rejected["baselines"]["initialization"]["candidate"]["lenses"]
