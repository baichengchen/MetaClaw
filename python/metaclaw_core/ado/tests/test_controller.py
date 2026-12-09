"""Deterministic SYNTHETIC_TEST_ONLY orchestration, never solver qualification."""
from dataclasses import replace
import json

import pytest

from metaclaw_core.ado.contracts import (Candidate, ContractError, EvaluationResult,
    EvaluationStatus, ReadinessReceipt, RunStatus, Stage, primitive)
from metaclaw_core.ado.controller import DiscoveryController
from metaclaw_core.ado.defaults import demo_problem, resolve_run_config
from metaclaw_core.ado.policy import replay_routes


class Clock:
    def __init__(self): self.now = 0.0
    def __call__(self): return self.now
    def advance(self, value): self.now += value


class Generator:
    def __init__(self): self.index = 0; self.actions = []
    def next_batch(self, population, count, action, stage, protocol):
        self.actions.append(None if action is None else action.operation)
        result = []
        for _ in range(count):
            self.index += 1
            name = f"c{self.index:04d}"
            result.append(Candidate(name, name + "-physical", name + "-mask", (("length", 0.03),)))
        return tuple(result)
    def checkpoint(self): return {"index": self.index, "actions": list(self.actions)}
    def restore(self, state): self.index = state["index"]; self.actions = list(state["actions"])


class Backend:
    def __init__(self, clock):
        self.clock = clock
        self.search_pass = False
        self.verification_pass = False
        self.calls = []
        self.quiesced = True
        self.callback = None
        self.error_status = None
    def readiness(self, problem, config):
        return ReadinessReceipt(True, True, True, True, True, True, "bank1", "numeric1",
                                "SYNTHETIC_TEST_ONLY", verification_seconds=(1.0, 2.0, 3.0), topology_ready=True)
    def make(self, candidate, protocol, passed, fresh=False):
        if self.error_status:
            return EvaluationResult(candidate.candidate_id, candidate.physical_revision, candidate.mask_revision,
                protocol.protocol_id, status=self.error_status, failure_reason="explicit synthetic error",
                fresh=fresh, bank_revision="bank1", numerical_revision="numeric1", evidence_kind="SYNTHETIC_TEST_ONLY")
        return EvaluationResult(candidate.candidate_id, candidate.physical_revision, candidate.mask_revision,
            protocol.protocol_id, protocol.frequencies_hz, protocol.azimuths_deg,
            (0.1,) * len(protocol.frequencies_hz), (0.6 if passed else 0.4,) * len(protocol.frequencies_hz),
            ((1.0,) * len(protocol.azimuths_deg),) * len(protocol.frequencies_hz), fresh=fresh,
            residual=1e-10 if fresh else None, evidence_kind="SYNTHETIC_TEST_ONLY", bank_revision="bank1", numerical_revision="numeric1")
    def evaluate_batch(self, candidates, protocol):
        self.calls.append(("batch", protocol.protocol_id, tuple(candidate.candidate_id for candidate in candidates)))
        self.clock.advance(2)
        results = tuple(self.make(candidate, protocol, self.search_pass) for candidate in candidates)
        if self.callback: self.callback()
        return tuple(reversed(results))  # completion order must not affect ranking
    def verify_candidate_fresh(self, candidate, protocol):
        self.calls.append(("verify", protocol.protocol_id, candidate.candidate_id))
        self.clock.advance(3)
        if self.callback: self.callback()
        return self.make(candidate, protocol, self.verification_pass, fresh=True)
    def quiesce(self): return self.quiesced


class Advisor:
    def __init__(self, clock): self.clock = clock; self.contexts = []; self.operation = "CONTINUE"; self.callback = None; self.error = None
    def review(self, evidence, context, timeout_seconds):
        self.contexts.append(context)
        self.clock.advance(1)
        if self.callback: self.callback()
        if self.error: raise self.error
        operation = self.operation if not context.experiment_pending else "CONTINUE"
        result = dict(schema_version="ado.action.v1", state_revision=context.state_revision,
                      stage=context.stage.value, operation=operation, evidence_ids=sorted(context.evidence_ids),
                      hypothesis="Test a declared strategy against the saved score.", expected_metric_id="matching",
                      experiment_rule_id="TWO_BATCH_COMPARE_V1", explanation="The recorded score remains unmet.")
        if operation == "SET_MUTATION_PROFILE": result["mutation_profile"] = "SMALL"
        return result


def controller(*, production=False):
    clock = Clock()
    backend, generator, advisor = Backend(clock), Generator(), Advisor(clock)
    ctl = DiscoveryController(demo_problem(coordinate_transform="theta=90-elevation;right-handed-z-up"),
        resolve_run_config({"logical_batch_size": 4, "population_size": 8, "model": "installed-test-model"}),
        backend, generator, advisor, clock=clock, production=production, review_estimate_seconds=1,
        topology_edits=frozenset({("slot-region", "shorten-slot")}))
    return ctl, backend, generator, advisor, clock


def step_until(ctl, predicate, limit=50):
    for _ in range(limit):
        if predicate(): return
        ctl.advance()
    assert predicate(), (ctl.status, ctl.last_exit_reason)


def test_production_synthetic_readiness_cannot_start_clock():
    ctl, *_ = controller(production=True)
    assert ctl.start() == RunStatus.BLOCKED_CAPABILITY
    assert not ctl.ledger.started
    assert "QUALIFIED_PNGF" in ctl.last_exit_reason


def test_each_completed_batch_gets_review_with_no_microbatch_callbacks():
    ctl, backend, _, advisor, _ = controller()
    ctl.start()
    step_until(ctl, lambda: ctl.completed_batches == 3 and not ctl._pending_review)
    assert ctl.review_count == 3 and len(advisor.contexts) == 3
    assert len([call for call in backend.calls if call[0] == "batch"]) == 3
    assert ctl.ledger.elapsed == 9
    assert ctl.population[0].candidate_id == "c0001"


def test_search_pass_verifies_before_review_and_synthetic_success_is_separate():
    ctl, backend, _, advisor, _ = controller()
    backend.search_pass = backend.verification_pass = True
    ctl.start(); ctl.advance(); ctl.advance(); ctl.advance()
    assert [call[0] for call in backend.calls] == ["batch", "verify"]
    assert not advisor.contexts
    assert ctl.status == RunStatus.SYNTHETIC_TEST_SUCCESS
    assert ctl.status != RunStatus.VERIFIED_SUCCESS


def test_verification_failure_permanently_escalates_rescores_and_suppresses_repeat():
    ctl, backend, _, advisor, _ = controller()
    backend.search_pass = True
    ctl.start(); ctl.advance(); ctl.advance()
    backend.search_pass = False
    ctl.advance()  # full activation
    assert ctl.protocol.full and ctl._rescore_pending and not ctl.scores
    ctl.advance()  # all retained candidates rescored
    assert not ctl._rescore_pending
    assert {score.protocol_id for score in ctl.scores.values()} == {ctl.problem.full.protocol_id}
    assert ctl.ledger.elapsed == 7
    ctl.advance()  # original logical batch review still happens once
    assert ctl.review_count == 1
    assert len([call for call in backend.calls if call[0] == "verify"]) == 1
    assert ctl._verification_key(ctl.population[0]) in ctl.failed_verifications
    ctl.advance()
    assert backend.calls[-1][1] == ctl.problem.full.protocol_id


@pytest.mark.parametrize("error", [TimeoutError("local model timeout"), ConnectionError("local Ollama unavailable"), ValueError("truncated response")])
def test_model_failure_quiesces_pauses_and_never_falls_back(error):
    ctl, backend, _, advisor, clock = controller()
    advisor.error = error
    ctl.start(); ctl.advance(); ctl.advance()
    assert ctl.status == RunStatus.PAUSED
    assert "AGENT_INTERVENTION_REQUIRED" in ctl.last_exit_reason
    old = ctl.ledger.elapsed
    clock.advance(500)
    assert ctl.ledger.elapsed == old
    calls = len(backend.calls)
    ctl.advance()
    assert len(backend.calls) == calls


def test_unauthorized_action_pauses():
    ctl, _, _, advisor, _ = controller()
    advisor.operation = "CHANGE_FEED"
    ctl.start(); ctl.advance(); ctl.advance()
    assert ctl.status == RunStatus.PAUSED
    assert "unknown action operation" in ctl.last_exit_reason


def test_two_batch_strategy_hold_and_nonimproving_reversion():
    ctl, _, generator, advisor, _ = controller()
    advisor.operation = "SET_MUTATION_PROFILE"
    ctl.start(); ctl.advance(); ctl.advance()
    assert ctl.experiment.remaining_batches == 2
    ctl.advance(); ctl.advance()
    assert advisor.contexts[-1].allowed_operations == frozenset({"CONTINUE"})
    assert ctl.experiment.remaining_batches == 1
    ctl.advance()
    assert ctl.experiment is None and ctl.action is None
    assert generator.actions[-2:] == ["SET_MUTATION_PROFILE", "SET_MUTATION_PROFILE"]
    assert any(record.get("outcome") == "REVERTED" for record in ctl.records)


def test_topology_needs_six_completed_parameter_batches_and_stagnation():
    ctl, _, _, _, _ = controller()
    ctl.start()
    step_until(ctl, lambda: ctl.stage == Stage.TOPOLOGY_REFINEMENT)
    assert ctl.parameter_batches == 6
    assert ctl.completed_batches == 7
    assert ctl.review_count == 6  # seventh review follows transition, still once
    ctl.advance()
    assert ctl.review_count == 7


def test_numerical_errors_trip_breaker_but_degenerate_candidates_do_not():
    ctl, backend, *_ = controller()
    backend.error_status = EvaluationStatus.NUMERICAL_FAILURE
    ctl.start(); ctl.advance(); ctl.advance()
    assert ctl.status == RunStatus.PAUSED and "CIRCUIT_BREAKER" in ctl.last_exit_reason
    other, backend2, *_ = controller()
    backend2.error_status = EvaluationStatus.CANDIDATE_DEGENERATE
    other.start(); other.advance(); other.advance()
    assert other.status == RunStatus.RUNNING
    assert other.review_count == 1 and other.fresh_evaluation_count == 0


def test_pause_does_not_stop_charging_before_owned_worker_quiesces():
    ctl, backend, _, _, clock = controller()
    ctl.start()
    backend.quiesced = False
    ctl.pause(); ctl.advance()
    assert ctl.status == RunStatus.PAUSING
    clock.advance(12)
    assert ctl.ledger.elapsed == 12
    backend.quiesced = True
    ctl.confirm_quiescence()
    clock.advance(10)
    assert ctl.status == RunStatus.PAUSED and ctl.ledger.elapsed == 12


def test_cancel_dominates_late_verified_result_without_dropping_receipt():
    ctl, backend, *_ = controller()
    backend.search_pass = backend.verification_pass = True
    ctl.start(); ctl.advance()
    backend.callback = lambda: ctl.cancel(reason="user cancelled during solve")
    ctl.advance(); ctl.advance()
    assert len(ctl.verification_results) == 1
    assert ctl.status == RunStatus.CANCELLED


def test_duration_reduction_during_model_call_supersedes_proposal():
    ctl, _, _, advisor, clock = controller()
    ctl.start(); ctl.advance()
    clock.advance(700)
    advisor.callback = lambda: ctl.edit_total(600, expected_revision=ctl.state_revision, reason="user reduced allowance")
    ctl.advance(); ctl.advance()
    assert not ctl.accepted_actions
    assert ctl.status == RunStatus.COMPLETED_UNVERIFIED
    assert any(record["kind"] == "AGENT_REPLY_SUPERSEDED" for record in ctl.records)


def test_checkpoint_restore_keeps_time_rng_population_and_replay():
    ctl, _, _, _, clock = controller()
    ctl.start(); ctl.advance(); ctl.advance(); ctl.advance()
    clock.advance(100)
    snapshot = json.loads(json.dumps(ctl.snapshot(), allow_nan=False))
    resumed, backend, generator, advisor, new_clock = controller()
    resumed.restore(snapshot, unaccounted_active_seconds=5)
    assert resumed.status == RunStatus.PAUSED
    assert resumed.ledger.elapsed == 110
    assert resumed.population == ctl.population
    assert generator.index == 5
    assert replay_routes(resumed.route_records)
    resumed.resume(expected_revision=resumed.state_revision)
    resumed.advance()
    assert resumed.review_count == ctl.review_count + 1
    assert resumed.ledger.elapsed == 111
    mismatch, *_ = controller(production=True)
    with pytest.raises(ContractError, match="differs"):
        mismatch.restore(snapshot, unaccounted_active_seconds=0)


def test_fresh_verification_requires_fresh_bound_receipt():
    ctl, backend, *_ = controller()
    backend.search_pass = True
    original = backend.verify_candidate_fresh
    backend.verify_candidate_fresh = lambda candidate, protocol: replace(original(candidate, protocol), fresh=False)
    ctl.start(); ctl.advance(); ctl.advance()
    assert ctl.status == RunStatus.PAUSED
    assert "fresh solve" in ctl.last_exit_reason


def test_forged_restored_success_flag_cannot_create_verified_success():
    ctl, *_ = controller()
    ctl.start(); ctl.advance()
    state = ctl.snapshot()
    state["verification_passed"] = True
    state["verification_completion_seconds"] = 2.0
    restored, *_ = controller()
    with pytest.raises(ContractError, match="success flag"):
        restored.restore(state, unaccounted_active_seconds=0)


@pytest.mark.parametrize("event", ["deadline", "cancel", "pause"])
def test_generator_cannot_dispatch_after_budget_or_user_event(event):
    ctl, backend, generator, _, clock = controller()
    original = generator.next_batch
    def generate(*args):
        result = original(*args)
        if event == "deadline": clock.advance(1801)
        elif event == "cancel": ctl.cancel()
        else: ctl.pause()
        return result
    generator.next_batch = generate
    ctl.start(); ctl.advance()
    assert backend.calls == []
    assert ctl.status != RunStatus.RUNNING


def test_pending_cancel_retains_terminal_outcome_through_quiescence():
    ctl, backend, *_ = controller()
    ctl.start(); backend.quiesced = False
    ctl.cancel(); ctl.advance()
    assert ctl.status == RunStatus.PAUSING
    backend.quiesced = True
    ctl.confirm_quiescence()
    assert ctl.status == RunStatus.CANCELLED


def test_fresh_pass_is_committed_at_return_before_next_tick():
    ctl, backend, _, _, clock = controller()
    backend.search_pass = backend.verification_pass = True
    ctl.start(); ctl.advance()
    clock.now = 1796
    ctl.advance()
    assert ctl.status == RunStatus.SYNTHETIC_TEST_SUCCESS
    clock.now = 1801
    ctl.advance()
    assert ctl.status == RunStatus.SYNTHETIC_TEST_SUCCESS


def test_restore_does_not_freeze_remote_execution_without_quiescence():
    ctl, *_ = controller()
    ctl.start(); ctl.advance()
    resumed, backend, _, _, clock = controller()
    backend.quiesced = False
    resumed.restore(ctl.snapshot(), unaccounted_active_seconds=7)
    assert resumed.status == RunStatus.PAUSING
    clock.advance(10)
    assert resumed.ledger.elapsed == 19
    backend.quiesced = True
    resumed.confirm_quiescence()
    assert resumed.status == RunStatus.PAUSED


def test_restore_rejects_foreign_physical_evaluation_revision():
    ctl, *_ = controller()
    ctl.start(); ctl.advance()
    state = ctl.snapshot()
    state["evaluations"][0]["mask_revision"] = "another-mask"
    resumed, *_ = controller()
    with pytest.raises(ContractError, match="different candidate"):
        resumed.restore(state, unaccounted_active_seconds=0)


def test_active_recovery_work_is_charged_before_worker_quiescence():
    ctl, *_ = controller()
    ctl.start(); ctl.advance()
    resumed, backend, _, _, clock = controller()
    original = backend.readiness
    def readiness(*args):
        clock.advance(20)
        return original(*args)
    backend.readiness = readiness
    resumed.restore(ctl.snapshot(), unaccounted_active_seconds=7)
    assert resumed.status == RunStatus.PAUSED
    assert resumed.ledger.elapsed == 29
