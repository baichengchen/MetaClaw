"""Synthetic formula/contract evidence; these tests do not qualify PNGF physics."""
from dataclasses import FrozenInstanceError, replace
import json
import math

import pytest

from metaclaw_core.ado.contracts import (Candidate, ContractError, EvaluationResult,
    EvaluationStatus, ProposalContext, SamplingProtocol, Stage, decode_proposal,
    primitive, proposal_document, strict_json)
from metaclaw_core.ado.defaults import demo_problem, resolve_run_config
from metaclaw_core.ado.metrics import (NumericalMetricError, normalize_powers,
    rank_evaluation, ranked_scores)


def sample(problem=None, *, full=False, candidate_id="c1", s11=0.1, eta=0.6, gain=1.0):
    problem = problem or demo_problem()
    protocol = problem.full if full else problem.coarse
    return EvaluationResult(candidate_id, candidate_id + "-geometry", candidate_id + "-mask", protocol.protocol_id,
                            protocol.frequencies_hz, protocol.azimuths_deg,
                            (s11,) * len(protocol.frequencies_hz), (eta,) * len(protocol.frequencies_hz),
                            ((gain,) * len(protocol.azimuths_deg),) * len(protocol.frequencies_hz),
                            evidence_kind="SYNTHETIC_TEST_ONLY")


def context(**kwargs):
    values = dict(state_revision="state1", stage=Stage.PARAMETER_SEARCH,
                  evidence_ids=frozenset({"measured1"}), parameter_group_ids=frozenset({"radiator"}),
                  allowed_operations=frozenset({"CONTINUE", "FOCUS_PARAMETER_GROUP", "SET_MUTATION_PROFILE", "INJECT_BOUNDED_SEEDS", "DIVERSIFY_WITHIN_DOMAIN"}),
                  parameter_bounds=(("length", 0.01, 0.05),), parent_ids=frozenset({"parent"}), batch_size=4)
    return ProposalContext(**(values | kwargs))


def proposal(operation="CONTINUE", **kwargs):
    return dict(schema_version="ado.action.v1", state_revision="state1", stage="PARAMETER_SEARCH",
                operation=operation, evidence_ids=["measured1"], hypothesis="Length affects the matching minimum.",
                expected_metric_id="matching", experiment_rule_id="TWO_BATCH_COMPARE_V1",
                explanation="Retain the measured radiator search.") | kwargs


def test_exact_immutable_demo_protocols():
    problem = demo_problem()
    assert [len(band.full_frequencies) for band in problem.bands] == [11, 29, 49]
    assert len(problem.full.frequencies_hz) == 89
    assert len(problem.coarse.frequencies_hz) == 15
    assert [len(problem.coarse.azimuths_deg), len(problem.full.azimuths_deg)] == [24, 72]
    assert 360 not in problem.full.azimuths_deg
    assert set(problem.coarse.frequencies_hz) < set(problem.full.frequencies_hz)
    assert [problem.bands[0].coarse_frequencies[i] for i in range(5)] == [2400000000, 2420000000, 2450000000, 2470000000, 2500000000]
    assert problem.coordinate_transform is None
    with pytest.raises(FrozenInstanceError):
        problem.requirements = None
    with pytest.raises(ContractError):
        replace(problem, full=replace(problem.full, frequencies_hz=problem.full.frequencies_hz[:-1]))


@pytest.mark.parametrize("seconds", [0, 599, 86401, float("nan"), True])
def test_duration_and_boolean_strictness(seconds):
    with pytest.raises(ContractError):
        resolve_run_config({"total_active_seconds": seconds})


def test_default_origins_and_compatible_population():
    config = resolve_run_config(existing={"population_size": 48, "model": "local-model"})
    assert config.logical_batch_size == 32 and config.population_size == 48
    assert dict(config.origins)["population_size"] == "existing_repository"
    assert dict(config.origins)["logical_batch_size"] == "spec_default"
    fallback = resolve_run_config({"logical_batch_size": 64}, {"population_size": 48})
    assert fallback.population_size == 66
    assert dict(fallback.origins)["population_size"] == "spec_default"
    with pytest.raises(ContractError):
        resolve_run_config({"logical_batch_size": 64, "population_size": 48})


def test_power_definitions_and_amplitude_invariance():
    def compute(scale):
        return normalize_powers(incident_power_w=scale, reflected_power_w=0.25 * scale,
                                radiated_power_w=0.6 * scale, radiation_intensity_w_per_sr=(scale / (4 * math.pi),),
                                s11_magnitude=0.5)
    one, four = compute(1), compute(4)
    assert one.radiation_efficiency == pytest.approx(0.8)
    assert one.total_efficiency == pytest.approx(0.6)
    assert one.realized_gain_linear == pytest.approx((1.0,))
    assert four.radiation_efficiency == one.radiation_efficiency
    assert four.realized_gain_linear == one.realized_gain_linear
    assert four.accepted_power_w == 4 * one.accepted_power_w


def test_zero_power_has_json_safe_flags_and_degeneracy():
    zero = normalize_powers(incident_power_w=1, reflected_power_w=0, radiated_power_w=0,
                            radiation_intensity_w_per_sr=(0,), s11_magnitude=0)
    assert zero.s11_db is None and zero.zero_reflection
    assert zero.realized_gain_dbi == (None,) and zero.zero_gain_directions == (0,)
    json.dumps(primitive(zero), allow_nan=False)
    degenerate = normalize_powers(incident_power_w=1, reflected_power_w=1, radiated_power_w=0,
                                  radiation_intensity_w_per_sr=(0,), s11_magnitude=1)
    assert degenerate.status == EvaluationStatus.CANDIDATE_DEGENERATE
    assert degenerate.radiation_efficiency is None


@pytest.mark.parametrize("change", [{"reflected_power_w": 1.1}, {"radiated_power_w": 1.1},
                                  {"s11_magnitude": 0.2}, {"radiation_intensity_w_per_sr": (float("nan"),)}])
def test_invalid_power_not_clipped_or_scored(change):
    args = dict(incident_power_w=1, reflected_power_w=0.01, radiated_power_w=0.8,
                radiation_intensity_w_per_sr=(0.1,), s11_magnitude=0.1)
    with pytest.raises(ContractError):
        normalize_powers(**(args | change))


def test_ranking_has_no_cross_metric_compensation_and_density_weighting():
    problem = demo_problem()
    poor = sample(problem, eta=0.4)
    score = rank_evaluation(poor, problem, problem.coarse)
    assert not score.feasible
    assert score.worst_violation == pytest.approx(1)
    assert score.summed_violation == pytest.approx(3)
    full = rank_evaluation(sample(problem, eta=0.4, full=True), problem, problem.full)
    assert full.worst_violation == score.worst_violation
    assert full.summed_violation == score.summed_violation
    assert len(score.violations) == 12
    with pytest.raises(ContractError, match="coarse and full"):
        ranked_scores((score, full))


def test_rank_comparison_prioritizes_worst_then_sum_then_id():
    problem = demo_problem()
    a = rank_evaluation(sample(problem, candidate_id="a", eta=0.4), problem, problem.coarse)
    b = rank_evaluation(sample(problem, candidate_id="b", eta=0.4), problem, problem.coarse)
    c = rank_evaluation(sample(problem, candidate_id="c", eta=0.39), problem, problem.coarse)
    assert [score.candidate_id for score in ranked_scores((c, b, a))] == ["a", "b", "c"]
    good = rank_evaluation(sample(problem, candidate_id="z"), problem, problem.coarse)
    assert ranked_scores((a, good))[0].candidate_id == "z"


def test_zero_gain_is_explicit_unbounded_violation_not_json_infinity():
    problem = demo_problem()
    score = rank_evaluation(sample(problem, s11=0, gain=0), problem, problem.coarse)
    assert not score.feasible and score.worst_violation is None
    assert score.violations[0].passed
    assert score.violations[2].zero_power
    json.dumps(primitive(score), allow_nan=False)


@pytest.mark.parametrize("change", [{"s11_magnitude": (1.1,) * 15}, {"radiation_efficiency": (1.1,) * 15},
                                  {"radiation_efficiency": ()}, {"azimuths_deg": (0, 15)},
                                  {"fresh": True, "residual": 1e-6}])
def test_unphysical_missing_or_wrong_samples_are_failures(change):
    problem = demo_problem()
    with pytest.raises(NumericalMetricError):
        rank_evaluation(replace(sample(problem), **change), problem, problem.coarse)


@pytest.mark.parametrize("text", ['{"operation":1,"operation":2}', '{"value":NaN}', '{"value":1e309}', '{} trailing'])
def test_atomic_json_rejects_duplicate_nonfinite_partial(text):
    with pytest.raises(ContractError):
        strict_json(text)


@pytest.mark.parametrize("change", [{"shell": "danger"}, {"state_revision": "old"},
                                  {"evidence_ids": ["invented"]}, {"stage": "TOPOLOGY_REFINEMENT"},
                                  {"expected_metric_id": "success"}, {"operation": "EXTEND_TIME"}])
def test_closed_action_rejects_unauthorized_fields_references(change):
    with pytest.raises(ContractError):
        decode_proposal(proposal(**change), context())


def test_focus_and_two_batch_hold():
    raw = proposal("FOCUS_PARAMETER_GROUP", parameter_group_ids=["radiator"], mutation_profile="SMALL", exploratory=True)
    action = decode_proposal(raw, context())
    assert action.parameter_group_ids == ("radiator",)
    assert proposal_document(action) == raw
    with pytest.raises(ContractError, match="pending"):
        decode_proposal(raw, context(experiment_pending=True))
    assert decode_proposal(proposal(), context(experiment_pending=True)).operation == "CONTINUE"


def test_nonexploratory_focus_requires_matching_effect_evidence():
    raw = proposal("FOCUS_PARAMETER_GROUP", parameter_group_ids=["radiator"], mutation_profile="SMALL", exploratory=False)
    with pytest.raises(ContractError, match="matching measured"):
        decode_proposal(raw, context())
    accepted = decode_proposal(raw, context(parameter_effect_evidence=(("radiator", ("measured1",)),)))
    assert not accepted.exploratory


def test_failed_incremental_residual_cannot_rank_as_passing():
    problem = demo_problem()
    with pytest.raises(NumericalMetricError, match="residual"):
        rank_evaluation(replace(sample(problem), residual=1.0, fresh=False), problem, problem.coarse)


def test_bounded_seeds_and_action_discriminators():
    seed = {"parent_id": "parent", "parameters": {"length": 0.03}}
    raw = proposal("INJECT_BOUNDED_SEEDS", experiment_rule_id="ONE_BATCH_SEEDS_V1", seeds=[seed])
    assert proposal_document(decode_proposal(raw, context())) == raw
    with pytest.raises(ContractError, match="quota"):
        decode_proposal(raw | {"seeds": [seed, seed]}, context())
    with pytest.raises(ContractError, match="bounds"):
        decode_proposal(raw | {"seeds": [{"parent_id": "parent", "parameters": {"length": 0.2}}]}, context())
    with pytest.raises(ContractError, match="unknown fields"):
        decode_proposal(proposal(mutation_profile="LARGE"), context())


def test_candidate_deep_immutability_and_roundtrip():
    candidate = Candidate("c1", "g1", "m1", (("length", 0.01),))
    assert Candidate.from_dict(primitive(candidate)) == candidate
    with pytest.raises(ContractError):
        Candidate("c1", "g1", "m1", [("length", 0.01)])


def test_protected_thresholds_not_model_fields():
    with pytest.raises(ContractError):
        decode_proposal(proposal(max_s11_db=-6), context())
