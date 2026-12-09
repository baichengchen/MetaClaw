"""Synthetic geometry compiler exercises bounded parameter operators only."""
from dataclasses import replace
import json

import pytest

from metaclaw_core.ado.contracts import Candidate, ContractError, Stage, decode_proposal
from metaclaw_core.ado.defaults import demo_problem
from metaclaw_core.ado.genetics import ParameterGene, ParameterGenerator, parameter_diversity
from metaclaw_core.ado.tests.test_contracts_metrics import context, proposal
from metaclaw_core.ado.tests.test_controller import controller, step_until


def genes():
    return (ParameterGene("length", "radiator", "m", "continuous", 0.03, 0.01, 0.05),
            ParameterGene("slot_width", "slot", "m", "continuous", 0.003, 0.001, 0.01),
            ParameterGene("cell_count", "cells", "1", "integer", 3, 1, 8),
            ParameterGene("shape", "shape", "1", "categorical", "ring", allowed_values=("ring", "strip", "slot")),
            ParameterGene("feed_gap", "feed", "m", "continuous", 0.001, 0.0005, 0.002, frozen=True))


def compile_synthetic(values, candidate_id, parent_ids, action):
    # This identity is an inert synthetic fixture, not a physical mask mapping.
    identity = repr(values)
    return Candidate(candidate_id, identity, identity, values, parent_ids, action)


def generator(**kwargs):
    return ParameterGenerator(genes(), compile_synthetic, **kwargs)


def test_parameter_generator_reproduces_seed_and_resumes_inert_rng():
    first, second = generator(), generator()
    protocol = demo_problem().coarse
    initial1 = first.next_batch((), 1, None, Stage.BASELINE, protocol)
    initial2 = second.next_batch((), 1, None, Stage.BASELINE, protocol)
    assert initial1 == initial2
    assert first.next_batch(initial1, 8, None, Stage.PARAMETER_SEARCH, protocol) == second.next_batch(initial2, 8, None, Stage.PARAMETER_SEARCH, protocol)
    saved = json.loads(json.dumps(first.checkpoint(), allow_nan=False))
    restarted = generator()
    restarted.restore(saved)
    assert first.next_batch(initial1, 8, None, Stage.PARAMETER_SEARCH, protocol) == restarted.next_batch(initial1, 8, None, Stage.PARAMETER_SEARCH, protocol)


def test_categorical_integer_and_frozen_values_remain_typed_and_bounded():
    value = generator()
    protocol = demo_problem().coarse
    initial = value.next_batch((), 1, None, Stage.BASELINE, protocol)
    population = value.next_batch(initial, 64, None, Stage.PARAMETER_SEARCH, protocol)
    for candidate in population:
        parameters = dict(candidate.parameters)
        for gene in genes(): gene.validate(parameters[gene.parameter_id])
        assert parameters["feed_gap"] == 0.001
        assert type(parameters["cell_count"]) is int
        assert parameters["shape"] in {"ring", "strip", "slot"}


def test_focus_preserves_seventy_five_percent_and_joint_exploration():
    value = generator()
    protocol = demo_problem().coarse
    initial = value.next_batch((), 1, None, Stage.BASELINE, protocol)
    action = decode_proposal(proposal("FOCUS_PARAMETER_GROUP", parameter_group_ids=["radiator"], mutation_profile="SMALL", exploratory=True), context())
    population = value.next_batch(initial, 8, action, Stage.PARAMETER_SEARCH, protocol)
    initial_values = dict(initial[0].parameters)
    for candidate in population[:6]:
        assert all(number == initial_values[name] for name, number in candidate.parameters if name != "length")
    assert value.statistics["focused_offspring"] == 6
    assert value.statistics["joint_offspring"] == 2


def test_invalid_geometry_and_duplicate_stream_are_bounded_no_phantom_evaluations():
    def reject(values, candidate_id, parent_ids, action):
        raise ContractError("fabrication gap invalid")
    value = ParameterGenerator(genes(), reject, max_attempts_per_slot=3)
    with pytest.raises(ContractError, match="exhausted 3"):
        value.next_batch((), 4, None, Stage.PARAMETER_SEARCH, demo_problem().coarse)
    assert value.statistics["proposal_attempts"] == 3
    assert value.statistics["generated"] == 0
    def same_mask(values, candidate_id, parent_ids, action):
        return Candidate(candidate_id, "geometry", "same-mask", values, parent_ids, action)
    duplicate = ParameterGenerator(genes(), same_mask, max_attempts_per_slot=2)
    initial = duplicate.next_batch((), 1, None, Stage.BASELINE, demo_problem().coarse)
    with pytest.raises(ContractError, match="exhausted 2"):
        duplicate.next_batch(initial, 4, None, Stage.PARAMETER_SEARCH, demo_problem().coarse)
    assert duplicate.statistics["duplicates"] == 2


def test_unregistered_topology_never_becomes_arbitrary_edge_flips():
    with pytest.raises(ContractError, match="BLOCKED_CAPABILITY"):
        generator().next_batch((), 4, None, Stage.TOPOLOGY_REFINEMENT, demo_problem().coarse)


def test_screening_pairs_and_joint_trials_preserve_review_batch_size():
    value = generator()
    protocol = demo_problem().coarse
    initial = value.next_batch((), 1, None, Stage.BASELINE, protocol)[0]
    trials = value.screening_candidates(initial, protocol, logical_batch_size=4)
    assert len(trials) % 4 == 0
    assert {trial.direction for trial in trials} >= {"plus", "minus", "seeded"}
    assert any(trial.group_id == "joint" for trial in trials)
    plus = next(trial for trial in trials if trial.group_id == "radiator" and trial.direction == "plus")
    assert dict(plus.candidate.parameters)["length"] == pytest.approx(0.032)
    assert all(dict(trial.candidate.parameters)["feed_gap"] == 0.001 for trial in trials)


def test_diversity_uses_range_scaled_numbers_and_discrete_categories():
    registry = (ParameterGene("length", "radiator", "m", "continuous", 0.02, 0.01, 0.05),
                ParameterGene("shape", "shape", "1", "categorical", "a", allowed_values=("a", "b")))
    a = Candidate("a", "ga", "ma", (("length", 0.01), ("shape", "a")))
    b = Candidate("b", "gb", "mb", (("length", 0.05), ("shape", "b")))
    assert parameter_diversity((a, b), registry) == 1
    assert parameter_diversity((a, replace(b, parameters=(("length", 0.01), ("shape", "b")))), registry) == 0.5


def test_controller_runs_baseline_screening_review_then_parameter_search():
    ctl, backend, _, advisor, clock = controller()
    ctl.generator = generator()
    ctl.parameter_group_ids = frozenset({"radiator", "slot", "cells", "shape"})
    ctl.start()
    step_until(ctl, lambda: ctl.stage == Stage.PARAMETER_SEARCH and not ctl._pending_review)
    assert ctl.screening_table
    assert all(row["status"] == "MEASURED_LOCAL_EFFECT" for row in ctl.screening_table)
    assert ctl.parameter_batches == 0
    assert ctl.review_count == ctl.completed_batches
    assert all(context.allowed_operations == frozenset({"CONTINUE"}) for context in advisor.contexts[:-1])
    assert all(len(call[2]) == ctl.config.logical_batch_size for call in backend.calls[1:])
    assert clock.now < 180


def test_screening_skips_whole_batch_when_ten_percent_budget_cannot_fit():
    ctl, backend, _, _, clock = controller()
    ctl.generator = generator()
    ctl.parameter_group_ids = frozenset({"radiator", "slot", "cells", "shape"})
    ctl.start(); ctl.advance(); ctl.advance()
    clock.advance(177)
    ctl.advance()
    assert ctl.stage == Stage.PARAMETER_SEARCH
    assert len(backend.calls) == 1
    stage = next(record for record in ctl.records if record["kind"] == "SCREENING_STAGE_RESULT")
    assert stage["untested_groups"] == ["cells", "radiator", "shape", "slot"]


def test_screening_checkpoint_restores_future_genetics_and_trial_metadata():
    ctl, *_ = controller()
    ctl.generator = generator()
    ctl.parameter_group_ids = frozenset({"radiator", "slot", "cells", "shape"})
    ctl.start(); ctl.advance(); ctl.advance(); ctl.advance()
    assert ctl._screening_cursor == 4
    restarted, *_ = controller()
    restarted.generator = generator()
    restarted.parameter_group_ids = ctl.parameter_group_ids
    restarted.restore(json.loads(json.dumps(ctl.snapshot(), allow_nan=False)), unaccounted_active_seconds=0)
    assert restarted._screening_trials == ctl._screening_trials
    assert restarted.screening_table == ctl.screening_table
    restarted.resume(expected_revision=restarted.state_revision)
    step_until(restarted, lambda: restarted.stage == Stage.PARAMETER_SEARCH and not restarted._pending_review)
    assert all(row["status"] == "MEASURED_LOCAL_EFFECT" for row in restarted.screening_table)
