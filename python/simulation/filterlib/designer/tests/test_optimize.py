"""L7 optimization and D6 circuit evidence; synthetic fixtures test software only."""
from dataclasses import replace
from functools import lru_cache
import importlib.util
import json
import math
from threading import Event

import numpy as np
import pytest

from metaclaw_core.yaml_io import dumps as yaml_dumps, loads as yaml_loads

from simulation.filterlib.designer import circuit, layout, optimize, synthesis
from simulation.filterlib.designer.contracts import (
    ContractError, DesignRun, Evaluation, FilterPhysicalDesign, FilterRequirement,
    StopbandRequirement, Substrate, pack_s_matrix,
)


@lru_cache(None)
def _case():
    f0, bw = 5.8e9, 200e6
    lo = (math.sqrt(bw*bw + 4*f0*f0)-bw)/2
    req = FilterRequirement(
        "bandpass", lo, lo+bw, ripple_db=.5, max_insertion_loss_db=1.5,
        min_return_loss_db=15.,
        stopbands=(StopbandRequirement(5.4e9, 5.4e9, 30.), StopbandRequirement(6.2e9, 6.2e9, 30.)),
        substrate=Substrate("ro4350b", 3.66, .0037, .762e-3,
                            source="Rogers design Dk; explicit D6 stack"),
        topology="hairpin_bandpass", prototype="chebyshev", order=3)
    design = layout.generate(req, synthesis.synthesize(req, req.topology, req.prototype, req.order))
    return req, design


def _fixture_evaluation(design, *, transmission=.5, reflection=.1, slope=0., fidelity="circuit",
                        status="completed", qualified=False):
    """Passive reciprocal synthetic two-port with known delay, no solver claim."""
    req, _ = _case()
    f = optimize.frequency_grid(req)
    phase = -2*np.pi*(1e-9*f + .5*slope*(f-5.8e9)**2)
    s = np.zeros((len(f), 2, 2), complex)
    s[:, 0, 0] = s[:, 1, 1] = reflection
    s[:, 0, 1] = s[:, 1, 0] = transmission * np.exp(1j*phase)
    return Evaluation("synthetic:software-test", "1", fidelity, design.revision, status,
                      tuple(f), pack_s_matrix(s), badge="em_converged" if qualified else "circuit_only",
                      qualifications=("HARP_QUALIFIED",) if qualified else (),
                      convergence={"study_design_revision": design.revision, "refinement_passed": qualified,
                                   "calibrated_microstrip_ports": qualified})


def _budget(count=8, **updates):
    return {"max_evaluations": count, "max_full_em": 0, "max_seconds": 180., **updates}


@lru_cache(None)
def _review_ripple_case(default=False):
    """L12-05's real drawn-circuit reproducer; provenance is the only variant."""
    assumptions = ({"field": "ripple_db", "value": .01, "source": "default",
                    "reason": "Regression isolates the coordinator's default exemption"},) if default else ()
    req = FilterRequirement("lowpass", passband_high_hz=2.45e9, ripple_db=.01,
                            min_return_loss_db=.1, max_insertion_loss_db=10., prototype="chebyshev",
                            substrate=Substrate("review", 3.48, .0037, .0008), assumptions=assumptions)
    design = layout.generate(req, synthesis.synthesize(req, "stepped_impedance_lowpass", "chebyshev", 3))
    violations = optimize.artwork.check(design)
    assert violations == []
    evaluation = circuit.response(design, optimize.frequency_grid(req))
    return req, design, evaluation


@pytest.mark.parametrize("default", [False, True])
def test_l12_05_real_circuit_ripple_acceptance_and_default_exemption(default):
    req, design, evaluation = _review_ripple_case(default)
    score, details = optimize.objective(req, evaluation, design, optimize.artwork.check(design))
    m = details["metrics"]
    assert m["passband_il_variation_db"] == pytest.approx(.09070871527268227, abs=1e-10)
    assert m["max_passband_il_db"] < req.max_insertion_loss_db
    assert m["min_passband_rl_db"] > req.min_return_loss_db
    expected = 0. if default else ((m["passband_il_variation_db"]-.01)/.01)**2
    assert details["terms"]["passband_variation"] == pytest.approx(expected)
    assert score == pytest.approx(expected)
    assert details["spec_satisfied"] is default
    print(f"L12-05 {'default' if default else 'explicit'}: J={score:.12g}, satisfied={details['spec_satisfied']}, "
          f"variation_db={m['passband_il_variation_db']:.12g}, IL_db={m['max_passband_il_db']:.12g}, "
          f"RL_db={m['min_passband_rl_db']:.12g}; fidelity=circuit")


@pytest.mark.parametrize("records,enforced", [
    ((), True),
    (({"field": "ripple_db", "source": "user"},), True),
    (({"field": "ripple_db", "source": "assumption"},), True),
    (({"field": "port_z0_ohm", "source": "default"},), True),
    (({"field": "ripple_db", "source": "default"},), False),
    (({"field": "ripple_db", "source": "default"}, {"field": "ripple_db", "source": "user"}), False),
])
def test_physical_ripple_limit_uses_exact_coordinator_provenance_rule(records, enforced):
    req, _, _ = _review_ripple_case()
    limit = optimize._physical_ripple_limit(replace(req, assumptions=records))
    assert (limit is not None) is enforced
    if enforced:
        assert limit == .01


def test_zero_variation_weight_does_not_waive_requested_ripple_acceptance():
    req, design, evaluation = _review_ripple_case()
    req = replace(req, priority_weights={"passband_variation": 0.})
    score, details = optimize.objective(req, evaluation, design, [])
    assert score == 0. and details["terms"]["passband_variation"] == 0.
    assert details["normalized_squared_violations"]["passband_variation"] > 0.
    assert details["spec_satisfied"] is False


@pytest.mark.parametrize("mode", ["ga", "ado"])
@pytest.mark.parametrize("default", [False, True])
def test_ripple_only_miss_cannot_trigger_spec_satisfied_stop(mode, default):
    req, design, _ = _review_ripple_case(default)
    result = optimize.run(req, design, mode=mode, budget=_budget(1), seed=5)
    assert result.optimizer["spent"]["evaluations"] == 1
    assert result.optimizer["stop_reason"] == ("spec_satisfied" if default else "max_evaluations")
    assert result.lineage[0]["objective"]["spec_satisfied"] is default


def test_objective_signs_and_normalizations_against_closed_form_db():
    req, design = _case()
    req = replace(req, min_return_loss_db=20., max_insertion_loss_db=2.)
    result = _fixture_evaluation(design, transmission=.5, reflection=.2)
    total, details = optimize.objective(req, result, design, [])
    il, rl = -20*math.log10(.5), -20*math.log10(.2)
    expected = ((il-2)/2)**2 + ((20-rl)/20)**2 + 2*((30-il)/30)**2
    assert details["metrics"]["max_passband_il_db"] == pytest.approx(il)
    assert details["metrics"]["min_passband_rl_db"] == pytest.approx(rl)
    assert total == pytest.approx(expected)
    assert not details["spec_satisfied"]


def test_delay_area_length_and_weighted_terms():
    req, design = _case()
    base = optimize.metrics(req, _fixture_evaluation(design), design)
    req = replace(req, group_delay_variation_max_s=.1e-9, max_area_m2=base["area_m2"]/2,
                  max_length_m=base["length_m"]/2, priority_weights={"area": 3., "length": 2.})
    total, details = optimize.objective(req, _fixture_evaluation(design, slope=2e-18), design, [])
    delay = 2e-18 * (req.passband_high_hz-req.passband_low_hz)
    assert details["metrics"]["group_delay_variation_s"] == pytest.approx(delay, rel=1e-8)
    assert details["terms"]["group_delay"] == pytest.approx(((delay-.1e-9)/.1e-9)**2, rel=1e-8)
    assert details["terms"]["area"] == pytest.approx(3.)
    assert details["terms"]["length"] == pytest.approx(2.)
    assert total == pytest.approx(sum(details["terms"].values()))


def test_optional_objective_terms_require_explicit_evidence():
    req, design = _case()
    req = replace(req, priority_weights={"uncertainty": 2., "cost": 3.})
    result = _fixture_evaluation(design)
    with pytest.raises(ContractError, match="explicit"):
        optimize.objective(req, result, design, [])
    result = replace(result, convergence={"uncertainty_normalized": .2, "cost_normalized": .5})
    _, details = optimize.objective(req, result, design, [])
    assert details["terms"]["uncertainty"] == pytest.approx(.08)
    assert details["terms"]["cost"] == pytest.approx(.75)


@pytest.mark.parametrize("weights", [{"drc": 0.}, {"passband_il": 0., "return_loss": 0., "stopband": 0.}])
def test_constraints_remain_hard_or_required_even_with_zero_weights(weights):
    req, design = _case()
    req = replace(req, priority_weights=weights)
    score, details = optimize.objective(req, None, design, [{"severity": "error", "message": "bad copper"}])
    assert math.isinf(score) and not details["feasible"]
    _, details = optimize.objective(req, _fixture_evaluation(design), design, [])
    assert not details["spec_satisfied"]


@pytest.mark.parametrize("mutate", ["revision", "reference", "active", "grid", "missing_stop", "failed", "nan"])
def test_bad_evidence_fails_closed(mutate):
    req, design = _case()
    result = _fixture_evaluation(design)
    if mutate == "revision":
        result = replace(result, design_revision="foreign-design")
    elif mutate == "reference":
        result = replace(result, reference_impedance_ohm=75.)
    elif mutate == "active":
        result = _fixture_evaluation(design, transmission=1.2)
    elif mutate == "grid":
        result = replace(result, frequencies_hz=tuple(reversed(result.frequencies_hz)))
    elif mutate == "missing_stop":
        result = replace(result, frequencies_hz=result.frequencies_hz[1:], s_matrix=result.s_matrix[1:])
    elif mutate == "failed":
        result = replace(result, status="failed", errors=("test failure",))
    else:
        result = replace(result, frequencies_hz=(math.nan, *result.frequencies_hz[1:]))
    with pytest.raises(ContractError):
        optimize.objective(req, result, design, [])


def test_undefined_delay_is_a_rejection_instead_of_nan_score():
    req, design = _case()
    req = replace(req, group_delay_variation_max_s=1e-10)
    score, details = optimize.objective(req, _fixture_evaluation(design, transmission=1e-5), design, [])
    assert math.isinf(score) and "undefined" in details["errors"][0]


def test_bandstop_delay_scalar_is_max_window_and_cross_window_offset_is_separate():
    req, design = _case()
    req = replace(req, filter_class="bandstop", passband_low_hz=2.1e9,
                  passband_high_hz=2.7e9, stopbands=(), topology="stub_bandstop")
    f = optimize.frequency_grid(req)
    delay = np.where(f <= req.passband_low_hz, 1e-9, 3e-9)
    s = np.zeros((len(f), 2, 2), complex)
    s[:, 0, 0] = s[:, 1, 1] = .1
    s[:, 0, 1] = s[:, 1, 0] = .5*np.exp(-2j*np.pi*f*delay)
    result = Evaluation("synthetic:software-test", "1", "circuit", design.revision, "completed",
                        tuple(f), pack_s_matrix(s))
    m = optimize.metrics(req, result, design)
    assert m["group_delay_range_across_windows_s"] == pytest.approx(2e-9, abs=1e-20)
    assert m["group_delay_variation_s"] == max(m["group_delay_variation_per_window_s"])
    assert max(m["group_delay_variation_per_window_s"]) < 1e-20


def test_nonzero_delay_variation_scalar_is_not_the_requirement_violation():
    req, design = _case()
    req = replace(req, group_delay_variation_max_s=1e-9)
    result = _fixture_evaluation(design, slope=2e-18)
    score, details = optimize.objective(req, result, design, [])
    m = details["metrics"]
    assert m["group_delay_variation_s"] == pytest.approx(.4e-9, abs=1e-18)
    assert m["group_delay_variation_s"] == max(m["group_delay_variation_per_window_s"])
    assert details["terms"]["group_delay"] == 0. and score > 0.


def test_gap_coordinates_are_positive_log_interpolation_and_seed_exact():
    _, design = _case()
    coordinates = optimize._Coordinates(design)
    seed = {name: .5 for name in coordinates.names}
    updates = coordinates.updates(seed)
    for name in coordinates.names:
        assert updates[name] == pytest.approx(design.parameters[name])
    name = next(name for name in coordinates.names if name.startswith("gap_"))
    quarter = coordinates.updates({**seed, name: .25})[name]
    assert quarter == pytest.approx(math.sqrt(design.parameter_bounds[name][0] * design.parameters[name]))
    with pytest.raises(ContractError):
        coordinates.updates({**seed, name: -1.})


@pytest.mark.parametrize("mode", ["ga", "ado"])
def test_drc_precedes_evaluator_and_retains_rejection(monkeypatch, mode):
    req, design = _case()
    monkeypatch.setattr(optimize.artwork, "check", lambda *_: [{"rule": "short", "severity": "error", "message": "test short"}])
    calls = []
    result = optimize.run(req, design, mode=mode, budget=_budget(), seed=7,
                          evaluator=lambda d: calls.append(d))
    assert not calls
    assert result.optimizer["spent"]["evaluations"] == 0
    assert result.optimizer["stop_reason"] == "seed_rejected"
    assert result.lineage[0]["status"] == "drc_rejected"
    assert not result.best_predicted_revision


@pytest.mark.parametrize("mode", ["ga", "ado"])
def test_drc_failed_offspring_spend_no_evaluations_and_attempts_are_bounded(monkeypatch, mode):
    req, design = _case()
    def check(candidate, *_):
        return [] if candidate.revision == design.revision else [
            {"rule": "short", "severity": "error", "message": "software test rejects offspring"}]
    monkeypatch.setattr(optimize.artwork, "check", check)
    calls = []
    def evaluator(d):
        calls.append(d.revision)
        return _fixture_evaluation(d)
    result = optimize.run(req, design, mode=mode, budget=_budget(2, fidelity="circuit"), seed=8, evaluator=evaluator)
    assert calls == [design.revision]
    assert result.optimizer["spent"]["evaluations"] == 1
    assert result.optimizer["stop_reason"] == "max_proposals"
    assert any(row["status"] == "drc_rejected" for row in result.lineage)
    assert all(not row["evaluated"] for row in result.lineage[1:])


@pytest.mark.parametrize("mode", ["ga", "ado"])
def test_budget_lineage_progress_and_serialization(mode):
    req, design = _case()
    progress = []
    result = optimize.run(req, design, mode=mode, budget=_budget(7), seed=31, progress=progress.append)
    spent = result.optimizer["spent"]
    evaluated = [row for row in result.lineage if row["evaluated"]]
    assert spent["evaluations"] == len(evaluated) == len(progress) == 7
    assert spent["full_em"] == 0 and spent["by_fidelity"] == {"circuit": 7}
    assert result.optimizer["stop_reason"] == "max_evaluations"
    seen = set()
    for iteration, row in enumerate(result.lineage):
        assert row["iteration"] == iteration
        assert row["action"] and "parent" in row
        if row["parent"] is not None:
            assert row["parent"] in seen
        if row.get("design_revision"):
            seen.add(row["design_revision"])
        if row["evaluated"]:
            assert row["evaluation"]["design_revision"] == row["design_revision"]
            assert row["objective"] and row["fidelity"] == "circuit"
            assert FilterPhysicalDesign.from_dict(row["design"]).parameters == row["parameters"]
    # Finite persistence is part of the delivery contract, including no-score failures.
    plain = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    restored = DesignRun.from_dict(yaml_loads(yaml_dumps(plain)))
    assert restored.best_predicted_revision == result.best_predicted_revision
    assert not result.best_verified_revision
    assert min(row["score"] for row in evaluated) <= evaluated[0]["score"]


@pytest.mark.parametrize("mode", ["ga", "ado"])
def test_cancel_checked_between_calls_and_event_supported(mode):
    req, design = _case()
    event, progress = Event(), []
    def callback(row):
        progress.append(row)
        if len(progress) == 2:
            event.set()
    result = optimize.run(req, design, mode=mode, budget=_budget(), seed=13, progress=callback, cancel=event)
    assert result.optimizer["spent"]["evaluations"] == 2
    assert result.optimizer["stop_reason"] == "cancelled"
    assert result.optimizer["state"] == "CANCELLED"


@pytest.mark.parametrize("mode", ["ga", "ado"])
@pytest.mark.parametrize("budget,reason", [(_budget(0), "max_evaluations"), (_budget(max_seconds=0.), "max_seconds")])
def test_zero_budget_does_no_work(mode, budget, reason):
    req, design = _case()
    result = optimize.run(req, design, mode=mode, budget=budget, seed=0)
    assert result.optimizer["stop_reason"] == reason and not result.lineage


def test_synchronous_time_overrun_charged_and_next_call_withheld(monkeypatch):
    req, design = _case()
    ticks = [0.]
    monkeypatch.setattr(optimize.time, "monotonic", lambda: ticks[0])
    def evaluator(d):
        ticks[0] += 2.
        return _fixture_evaluation(d)
    result = optimize.run(req, design, mode="ado", budget=_budget(max_seconds=1., fidelity="circuit"), seed=1, evaluator=evaluator)
    assert result.optimizer["spent"]["evaluations"] == 1
    assert result.optimizer["spent"]["seconds"] == 2.
    assert result.optimizer["stop_reason"] == "max_seconds"


def test_evaluator_failure_keeps_charge_and_never_falls_back():
    req, design = _case()
    calls = []
    def evaluator(d):
        calls.append(d)
        raise RuntimeError("explicit solver test failure")
    result = optimize.run(req, design, mode="ga", budget=_budget(fidelity="circuit"), seed=1, evaluator=evaluator)
    assert len(calls) == result.optimizer["spent"]["evaluations"] == 1
    assert result.optimizer["spent"]["by_fidelity"] == {"circuit": 1}
    assert result.optimizer["stop_reason"] == "evaluator_failed"
    assert result.lineage[0]["score"] is None and not result.best_predicted_revision


@pytest.mark.parametrize("status,reason,state", [("cancelled", "cancelled", "CANCELLED"),
                                                ("rejected", "evaluator_rejected", "REJECTED")])
def test_evaluator_terminal_status_preserved_without_external_cancel(status, reason, state):
    req, design = _case()
    def evaluator(d):
        return replace(_fixture_evaluation(d), status=status, s_matrix=(), errors=("software test terminal status",))
    result = optimize.run(req, design, mode="ga", budget=_budget(fidelity="circuit"), seed=1, evaluator=evaluator)
    assert result.optimizer["stop_reason"] == reason and result.optimizer["state"] == state
    assert result.optimizer["spent"]["evaluations"] == 1
    assert result.lineage[0]["status"] == status


@pytest.mark.parametrize("field", ["frequencies", "runtime"])
def test_malformed_evaluator_evidence_keeps_charge_and_finite_failure_history(field):
    req, design = _case()
    def evaluator(d):
        result = _fixture_evaluation(d)
        return (replace(result, frequencies_hz=(math.nan, *result.frequencies_hz[1:])) if field == "frequencies"
                else replace(result, runtime_s={"test": math.inf}))
    result = optimize.run(req, design, mode="ga", budget=_budget(fidelity="circuit"), seed=1, evaluator=evaluator)
    assert result.optimizer["stop_reason"] == "evaluator_failed"
    assert result.optimizer["spent"]["evaluations"] == 1
    assert not result.best_predicted_revision
    assert "nonfinite" in result.lineage[0]["errors"][0]
    if field == "frequencies":
        assert result.lineage[0]["evaluation"] is None
    else:
        assert "omitted" in result.optimizer["telemetry"][0]["report_error"]
    restored = DesignRun.from_dict(yaml_loads(yaml_dumps(json.loads(json.dumps(result.to_dict(), allow_nan=False)))))
    assert restored.optimizer["spent"]["evaluations"] == 1


@pytest.mark.parametrize("qualified", [False, True])
def test_full_wave_budget_and_qualification_are_independent(qualified):
    req, design = _case()
    def evaluator(d):
        return _fixture_evaluation(d, fidelity="full_wave_harp", qualified=qualified)
    result = optimize.run(req, design, mode="ado", budget=_budget(7, max_full_em=2, fidelity="full_wave_harp"),
                          seed=9, evaluator=evaluator)
    assert result.optimizer["spent"]["evaluations"] == result.optimizer["spent"]["full_em"] == 2
    assert result.optimizer["spent"]["by_fidelity"] == {"full_wave_harp": 2}
    assert result.optimizer["stop_reason"] == "max_full_em"
    assert bool(result.best_verified_revision) is qualified
    assert bool(result.best_predicted_revision) is not qualified


def test_full_wave_zero_budget_unknown_fidelity_and_mismatch_fail_closed():
    req, design = _case()
    calls = []
    def evaluator(d):
        calls.append(d)
        return _fixture_evaluation(d, fidelity="full_wave_harp")
    result = optimize.run(req, design, mode="ga", budget=_budget(), seed=0, evaluator=evaluator)
    assert not calls and result.optimizer["stop_reason"] == "max_full_em_undeclared_evaluator"
    result = optimize.run(req, design, mode="ga", budget=_budget(fidelity="full_wave_harp"), seed=0, evaluator=evaluator)
    assert not calls and result.optimizer["stop_reason"] == "max_full_em"
    result = optimize.run(req, design, mode="ga", budget=_budget(max_full_em=2, fidelity="circuit"), seed=0, evaluator=evaluator)
    assert len(calls) == 1 and result.optimizer["stop_reason"] == "evaluator_fidelity_mismatch"
    assert not result.best_predicted_revision and not result.best_verified_revision


def test_unqualified_harp_cannot_be_promoted_even_with_refinement_pass():
    _, design = _case()
    result = _fixture_evaluation(design, fidelity="full_wave_harp", qualified=True)
    assert optimize._qualified(result)
    for changed in (replace(result, status="unqualified"), replace(result, badge="em_run"),
                    replace(result, convergence={**result.convergence, "calibrated_microstrip_ports": False}),
                    replace(result, convergence={**result.convergence, "study_design_revision": "foreign"})):
        assert not optimize._qualified(changed)


def test_spec_satisfaction_stops_even_at_prediction_level_without_verification():
    req, design = _case()
    req = replace(req, max_insertion_loss_db=20., min_return_loss_db=1., stopbands=())
    result = optimize.run(req, design, mode="ga", budget=_budget(), seed=2,
                          evaluator=lambda d: _fixture_evaluation(d), progress=None)
    # Undeclared evaluator is conservatively withheld when EM budget is zero.
    assert result.optimizer["spent"]["evaluations"] == 0
    result = optimize.run(req, design, mode="ga", budget=_budget(fidelity="circuit"), seed=2,
                          evaluator=lambda d: _fixture_evaluation(d))
    assert result.optimizer["stop_reason"] == "spec_satisfied"
    assert result.optimizer["spent"]["evaluations"] == 1
    assert result.best_predicted_revision == design.revision and not result.best_verified_revision


def test_select_full_wave_returns_unique_ranked_snapshots_and_excludes_attempts():
    req, design = _case()
    result = optimize.run(req, design, mode="ga", budget=_budget(8), seed=8)
    selected = optimize.select_for_full_wave(result, 3)
    assert len(selected) == 3 and len({r["design_revision"] for r in selected}) == 3
    forbidden = selected[0]["design_revision"]
    attempted = {**selected[0], "evaluated": True, "fidelity": "full_wave_harp", "status": "failed"}
    amended = replace(result, lineage=(*result.lineage, attempted))
    assert forbidden not in {r["design_revision"] for r in optimize.select_for_full_wave(amended, 100)}
    assert optimize.select_for_full_wave(result, 0) == []
    with pytest.raises(ContractError):
        optimize.select_for_full_wave(result, -1)
    legacy = result.to_dict()
    for row in legacy["lineage"]:
        if row.get("objective"):
            row["objective"].get("normalized_squared_violations", {}).pop("passband_variation", None)
    selected_legacy = optimize.select_for_full_wave(DesignRun.from_dict(legacy), 3)
    assert len(selected_legacy) == 3
    assert all("passband_variation" not in row["objective"]["normalized_squared_violations"] for row in selected_legacy)


@pytest.mark.parametrize("budget", [{"max_evaluations": True}, {"max_evaluations": -1},
                                    {"max_full_em": -1}, {"max_seconds": math.inf},
                                    {"max_seconds": -1}, {"evaluations": 2, "max_evaluations": 3}])
def test_invalid_budget_rejected(budget):
    req, design = _case()
    with pytest.raises(ContractError):
        optimize.run(req, design, mode="ga", budget=budget, seed=0)


@pytest.mark.parametrize("updates", [{"topology": "parallel_coupled_bandpass"},
                                     {"prototype": "butterworth"}, {"order": 4}])
def test_requirement_pins_must_match_seed_before_work(updates):
    req, design = _case()
    with pytest.raises(ContractError, match="pinned"):
        optimize.run(replace(req, **updates), design, mode="ga", budget=_budget(), seed=0)


@pytest.mark.parametrize("mode", ["ga", "ado"])
def test_d6_same_circuit_seed_budget_repeatability_and_measured_improvement(mode):
    """Actual lossy drawn-hairpin circuit evaluations; no EM or mask-pass claim."""
    req, design = _case()
    budget = _budget(64)
    first = optimize.run(req, design, mode=mode, budget=budget, seed=24)
    second = optimize.run(req, design, mode=mode, budget=budget, seed=24)
    assert first.lineage == second.lineage
    assert first.run_id != second.run_id
    assert first.best_predicted_revision == second.best_predicted_revision
    evaluated = [row for row in first.lineage if row["evaluated"] and row["score"] is not None]
    assert first.optimizer["spent"]["evaluations"] == second.optimizer["spent"]["evaluations"] == 64
    best = min(evaluated, key=lambda row: row["score"])
    baseline = evaluated[0]
    assert best["score"] < baseline["score"]
    assert first.best_predicted_revision == best["design_revision"]
    assert not first.best_verified_revision
    m0, m1 = baseline["objective"]["metrics"], best["objective"]["metrics"]
    print(f"D6 {mode}: calls=64 seed=24 J={baseline['score']:.9f}->{best['score']:.9f} "
          f"improvement={baseline['score']-best['score']:.9f} "
          f"max_IL_db={m0['max_passband_il_db']:.9f}->{m1['max_passband_il_db']:.9f} "
          f"min_RL_db={m0['min_passband_rl_db']:.9f}->{m1['min_passband_rl_db']:.9f} "
          f"min_stop_db={m0['min_stopband_attenuation_db']:.9f}->{m1['min_stopband_attenuation_db']:.9f}")
    print(f"D6 dependencies: scipy={importlib.util.find_spec('scipy') is not None}, "
          f"scikit_rf={importlib.util.find_spec('skrf') is not None}; fidelity=circuit")


def test_with_margin_tightens_levels_but_not_ripple():
    req, _ = _case()
    tight = optimize.with_margin(req, .2)
    assert tight.min_return_loss_db == pytest.approx(15.2)
    assert tight.max_insertion_loss_db == pytest.approx(1.3)
    assert [b.min_attenuation_db for b in tight.stopbands] == pytest.approx([30.2, 30.2])
    assert tight.ripple_db == req.ripple_db
    assert optimize.with_margin(req, 0.) is req
    for bad in (-.1, float("nan"), optimize.MAX_MARGIN_DB + .1, True, "x"):
        with pytest.raises(ContractError):
            optimize.with_margin(req, bad)
    with pytest.raises(ContractError):
        optimize.with_margin(replace(req, max_insertion_loss_db=.2), .2)


@pytest.mark.parametrize("mode", ["ga", "ado"])
def test_margin_keeps_searching_after_a_bare_mask_pass(mode):
    req, design = _case()
    req = replace(req, max_insertion_loss_db=None, stopbands=())
    # Constant 16 dB return loss: inside the 15 dB mask, outside a 2 dB margin.
    evaluator = lambda d: _fixture_evaluation(d, reflection=10**(-16/20))
    bare = optimize.run(req, design, mode=mode, budget=_budget(2, fidelity="circuit"), seed=5, evaluator=evaluator)
    assert bare.optimizer["stop_reason"] == "spec_satisfied"
    assert "margin_objective" not in bare.lineage[0]
    held = optimize.run(req, design, mode=mode, budget=_budget(1, fidelity="circuit", margin_db=2.),
                        seed=5, evaluator=evaluator)
    assert held.optimizer["stop_reason"] == "max_evaluations"
    assert held.optimizer["margin_db"] == 2.
    row = held.lineage[0]
    assert row["objective"]["spec_satisfied"] is True
    assert row["margin_objective"]["spec_satisfied"] is False
    assert row["score"] > 0.
    met = optimize.run(req, design, mode=mode, budget=_budget(2, fidelity="circuit", margin_db=.5),
                       seed=5, evaluator=evaluator)
    assert met.optimizer["stop_reason"] == "spec_satisfied_with_margin"


def test_dense_recheck_keeps_the_grid_and_adds_pass_window_samples():
    req, design, evaluation = _review_ripple_case(True)
    result = optimize.dense_recheck(req, design)
    assert result["frequency_points"] >= optimize.DENSE_POINTS
    assert result["design_revision"] == design.revision and result["fidelity"] == "circuit"
    _, coarse = optimize.objective(req, evaluation, design, [])
    assert result["metrics"]["min_passband_rl_db"] <= coarse["metrics"]["min_passband_rl_db"] + 1e-9


@pytest.mark.parametrize("mode", ["ga", "ado"])
def test_model_domain_rejection_skips_the_candidate_and_continues(mode):
    from simulation.filterlib.designer.contracts import ModelDomainError
    req, design = _case()
    calls = []

    def evaluator(candidate):
        calls.append(candidate.revision)
        if len(calls) == 2:
            raise ModelDomainError("adjacent-width step model is restricted to ratio <= 2")
        return _fixture_evaluation(candidate)

    run = optimize.run(req, design, mode=mode, budget=_budget(4, fidelity="circuit"), seed=5, evaluator=evaluator)
    assert run.optimizer["state"] == "COMPLETED"
    assert run.optimizer["stop_reason"] == "max_evaluations"
    assert run.optimizer["spent"]["evaluations"] == 4 == len(calls)
    assert run.optimizer["model_rejections"] == 1
    rejected = [row for row in run.lineage if row.get("status") == "model_rejected"]
    assert len(rejected) == 1 and rejected[0]["score"] is None and rejected[0]["evaluated"]
    assert "ModelDomainError" in rejected[0]["errors"][0]


def test_model_domain_rejection_of_the_seed_is_a_rejected_run():
    from simulation.filterlib.designer.contracts import ModelDomainError
    req, design = _case()

    def evaluator(candidate):
        raise ModelDomainError("outside model")

    run = optimize.run(req, design, mode="ga", budget=_budget(4, fidelity="circuit"), seed=5, evaluator=evaluator)
    assert run.optimizer["stop_reason"] == "seed_rejected" and run.optimizer["state"] == "REJECTED"


def test_other_evaluator_errors_still_stop_the_search():
    req, design = _case()

    def evaluator(candidate):
        raise ContractError("broken evaluator contract")

    run = optimize.run(req, design, mode="ga", budget=_budget(4, fidelity="circuit"), seed=5, evaluator=evaluator)
    assert run.optimizer["stop_reason"] == "evaluator_failed" and run.optimizer["state"] == "FAILED"


def test_circuit_raises_model_domain_error_for_out_of_range_width_steps():
    from simulation.filterlib.designer import intent, planner
    from simulation.filterlib.designer.contracts import ModelDomainError
    req = intent.interpret("5.8 GHz parallel coupled-line bandpass, 400 MHz bandwidth, 0.5 dB ripple Chebyshev, "
                           "50 ohm, RO4350B 0.762 mm, return loss 10 dB")["requirement"]
    chosen = next(c for c in planner.summarize(req)["candidates"] if not c.get("rejected") and c.get("score") is not None)
    seed = layout.generate(req, synthesis.synthesize(req, chosen["topology"], chosen["prototype"], chosen["order"]))
    # The GA child that once failed a whole 300-evaluation search: 3.11 mm coupled arm after a 1.43 mm feed.
    wide = layout.regenerate(seed, {"w_feed_m": 1.4278e-3, "w_coupled_0_m": 3.1097e-3})
    with pytest.raises(ModelDomainError, match="ratio <= 2"):
        circuit.response(wide, optimize.frequency_grid(req))
