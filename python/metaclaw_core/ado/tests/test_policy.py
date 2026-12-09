from dataclasses import replace
import pytest

from metaclaw_core.ado.contracts import ContractError, Stage, primitive
from metaclaw_core.ado.policy import (ActiveTimeLedger, RouteInput, batch_fits,
    conservative_verification_estimate, replay_routes, route, topology_eligible,
    verification_reserve)
from metaclaw_core.ado.metrics import RankScore


class FakeClock:
    def __init__(self):
        self.now = 0.0
    def __call__(self):
        return self.now
    def advance(self, seconds):
        self.now += seconds


def test_live_total_edit_and_quiesced_pause_do_not_restart_search():
    clock = FakeClock()
    ledger = ActiveTimeLedger(1800, clock)
    ledger.start()
    clock.advance(1200)
    ledger.edit_total(3600, actor="user", reason="authorize one hour total")
    assert ledger.remaining == 2400
    ledger.pause(quiesced=False, reason="remote still busy")
    clock.advance(10)
    assert ledger.remaining == 2390
    ledger.pause(quiesced=True, reason="remote stopped")
    clock.advance(900)
    assert ledger.remaining == 2390
    ledger.resume()
    clock.advance(5)
    assert ledger.elapsed == 1215
    with pytest.raises(ContractError):
        ledger.start()
    with pytest.raises(ContractError):
        ledger.edit_total(7200, actor="agent", reason="more compute")


def test_clock_restore_reconciles_active_outage_and_rejects_backwards():
    clock = FakeClock()
    ledger = ActiveTimeLedger(1800, clock)
    ledger.start()
    clock.advance(1200)
    value = ledger.snapshot()
    restart = FakeClock()
    with pytest.raises(ContractError, match="reconciled"):
        ActiveTimeLedger.restore(value, restart)
    restored = ActiveTimeLedger.restore(value, restart, unaccounted_active_seconds=30)
    assert restored.remaining == 570
    restored.resume()
    restart.advance(20)
    assert restored.elapsed == 1250
    restart.now = 1
    with pytest.raises(ContractError, match="backward"):
        _ = restored.elapsed


def test_reserve_calibration_and_admission():
    assert conservative_verification_estimate([1, 5, 2]) == 5
    assert verification_reserve([1, 5, 2], 1) == 15
    assert verification_reserve([12, 10, 8], 2) == 26
    assert conservative_verification_estimate(list(range(1, 21))) == 19
    assert batch_fits(45, 20, 10, 15)
    assert not batch_fits(44, 20, 10, 15)
    with pytest.raises(ContractError):
        verification_reserve([])


@pytest.mark.parametrize("overrides,operation", [
    ({"cancel_requested": True, "pause_requested": True, "verification_passed": True}, "CANCEL"),
    ({"pause_requested": True, "verification_passed": True}, "PAUSE"),
    ({"fatal_failure": "numerical", "verification_passed": True}, "PAUSE"),
    ({"remaining_seconds": 0, "verification_passed": True}, "FINALIZE"),
    ({"verification_passed": True, "completed_batch": True}, "SUCCESS"),
    ({"passing_candidate": True, "completed_batch": True}, "VERIFY"),
    ({"verification_failed_physically": True}, "ESCALATE_FULL"),
    ({"full_rescore_pending": True, "completed_batch": True}, "RESCORE"),
    ({"remaining_seconds": 20, "best_unverified_available": True}, "VERIFY"),
    ({"remaining_seconds": 20}, "FINALIZE"),
    ({"topology_trigger": True, "completed_batch": True}, "ENTER_TOPOLOGY"),
    ({"completed_batch": True}, "REVIEW"),
    ({}, "DISPATCH"),
])
def test_explicit_event_priority_and_replay(overrides, operation):
    state = RouteInput(Stage.PARAMETER_SEARCH, 100, 15, 5, 20, 10)
    state = replace(state, **overrides)
    decision = route(state)
    assert decision.operation == operation
    assert replay_routes([{"input": primitive(state), "decision": primitive(decision)}]) == (decision,)


def score(w=1, s=3, protocol="coarse"):
    return RankScore("best", protocol, False, w, s, ())


def test_topology_requires_all_evidence_time_and_finished_experiment():
    args = dict(parameter_batches=6, history=[score()] * 4, topology_ready=True,
                experiment_pending=False, remaining=100, batch_seconds=20,
                review_seconds=10, reserve=15)
    assert topology_eligible(**args)
    for patch in [dict(parameter_batches=5), dict(topology_ready=False), dict(experiment_pending=True),
                  dict(remaining=74), dict(history=[score()] * 3),
                  dict(history=[score(), score(), score(), score(0.98)]),
                  dict(history=[score(), score(), score(), score(protocol="full")])]:
        assert not topology_eligible(**(args | patch))
