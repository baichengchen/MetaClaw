"""Pure routing, numerical safeguards, and restart-aware active time accounting."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

from .contracts import ContractError, RunStatus, Stage, finite, primitive
from .defaults import DEFAULTS
from .metrics import RankScore


class ActiveTimeLedger:
    """Charge monotonic active intervals, including quiescence and model work.

Restoring a previously active process requires an explicit conservative unknown
interval supplied by recovery; a clock restart never grants a fresh allowance.
"""
    def __init__(self, total_seconds: float, clock: Callable[[], float]) -> None:
        self._validate_total(total_seconds)
        self.total_seconds = float(total_seconds)
        self.clock = clock
        self.accumulated_seconds = 0.0
        self.running_since: float | None = None
        self.last_reading: float | None = None
        self.started = False
        self.sequence = 0
        self.events: list[dict[str, Any]] = []

    @staticmethod
    def _validate_total(value: float) -> None:
        finite(value, "total active duration")
        if not DEFAULTS.minimum_active_seconds <= value <= DEFAULTS.maximum_active_seconds:
            raise ContractError("total active duration must be between 600 and 86400 seconds")

    def _now(self) -> float:
        now = finite(self.clock(), "monotonic clock", minimum=0)
        if self.last_reading is not None and now < self.last_reading:
            raise ContractError("monotonic clock moved backward; recovery is required")
        self.last_reading = now
        return now

    def _record(self, kind: str, **payload: Any) -> None:
        self.sequence += 1
        self.events.append({"sequence": self.sequence, "kind": kind, **payload})

    def start(self) -> None:
        if self.started:
            raise ContractError("timed search cannot restart its logical clock")
        self.started = True
        self.running_since = self._now()
        self._record("START")

    @property
    def elapsed(self) -> float:
        return self.accumulated_seconds + (0.0 if self.running_since is None else self._now() - self.running_since)

    @property
    def remaining(self) -> float:
        return max(0.0, self.total_seconds - self.elapsed)

    def pause(self, *, quiesced: bool, reason: str) -> None:
        if not quiesced:
            self._record("QUIESCENCE_PENDING", reason=reason)
            return
        if self.running_since is not None:
            now = self._now()
            duration = now - self.running_since
            self.accumulated_seconds += duration
            self.running_since = None
            self._record("ACTIVE_INTERVAL", duration_seconds=duration, reason=reason)
            self._record("PAUSED", at_monotonic=now, reason=reason)

    def resume(self) -> None:
        if not self.started or self.running_since is not None:
            raise ContractError("only a quiesced, previously started clock may resume")
        self.running_since = self._now()
        self._record("RESUMED", at_monotonic=self.running_since)

    def edit_total(self, new_total: float, *, actor: str, reason: str) -> None:
        self._validate_total(new_total)
        if actor != "user" or not reason.strip():
            raise ContractError("only an explicit user event may change total authorization")
        old = self.total_seconds
        self.total_seconds = float(new_total)
        self._record("DURATION_EDIT", old_seconds=old, new_seconds=self.total_seconds, actor=actor, reason=reason, elapsed_seconds=self.elapsed)

    def snapshot(self) -> dict[str, Any]:
        return {"schema_version": "ado.clock.v1", "total_seconds": self.total_seconds,
                "elapsed_seconds": self.elapsed, "started": self.started,
                "was_active": self.running_since is not None, "sequence": self.sequence,
                "events": primitive(self.events)}

    @classmethod
    def restore(cls, value: Mapping[str, Any], clock: Callable[[], float], *, unaccounted_active_seconds: float | None = None) -> ActiveTimeLedger:
        if value.get("schema_version") != "ado.clock.v1":
            raise ContractError("unsupported clock checkpoint")
        if value.get("was_active") and unaccounted_active_seconds is None:
            raise ContractError("active checkpoint requires reconciled unknown active duration")
        extra = finite(0 if unaccounted_active_seconds is None else unaccounted_active_seconds, "unknown active duration", minimum=0)
        result = cls(value["total_seconds"], clock)
        result.accumulated_seconds = finite(value["elapsed_seconds"], "checkpoint elapsed", minimum=0) + extra
        result.started = value["started"] is True
        result.sequence = value["sequence"]
        result.events = list(value["events"])
        result._record("RESTORED_QUIESCED", reconciled_active_seconds=extra)
        return result


def conservative_verification_estimate(observations: Sequence[float]) -> float:
    values = tuple(finite(value, "verification duration", minimum=0) for value in observations)
    if not values or any(value <= 0 for value in values):
        raise ContractError("actual positive full-verification timing observations are required")
    if len(values) < 5:
        return max(values)
    # Documented nearest-rank p95 over the last 100 observations.
    ordered = sorted(values[-100:])
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def verification_reserve(observations: Sequence[float], report_flush_seconds: float = 0.0) -> float:
    flush = finite(report_flush_seconds, "report flush duration", minimum=0)
    return max(DEFAULTS.minimum_verification_reserve_seconds, 2 * conservative_verification_estimate(observations) + flush)


def batch_fits(remaining: float, batch_seconds: float, review_seconds: float, reserve: float) -> bool:
    for value in (remaining, batch_seconds, review_seconds, reserve):
        finite(value, "budget estimate", minimum=0)
    return batch_seconds + review_seconds + reserve <= remaining


def significantly_improved(before: RankScore, after: RankScore) -> bool:
    if before.protocol_id != after.protocol_id:
        raise ContractError("progress compares only one protocol cohort")
    for first, last in ((before.worst_violation, after.worst_violation), (before.summed_violation, after.summed_violation)):
        if first is None and last is not None:
            return True
        if first is not None and last is not None and first - last >= max(DEFAULTS.improvement_absolute, DEFAULTS.improvement_relative * max(first, DEFAULTS.improvement_absolute)):
            return True
    return False


def topology_eligible(*, parameter_batches: int, history: Sequence[RankScore], topology_ready: bool,
                      experiment_pending: bool, remaining: float, batch_seconds: float,
                      review_seconds: float, reserve: float) -> bool:
    if parameter_batches < DEFAULTS.minimum_parameter_batches or len(history) < DEFAULTS.stagnation_window or not topology_ready or experiment_pending:
        return False
    window = history[-DEFAULTS.stagnation_window:]
    if any(score.feasible for score in window) or len({score.protocol_id for score in window}) != 1:
        return False
    return (not significantly_improved(window[0], window[-1]) and
            batch_fits(remaining, DEFAULTS.minimum_topology_batches * batch_seconds,
                       DEFAULTS.minimum_topology_batches * review_seconds, reserve))


@dataclass(frozen=True)
class RouteInput:
    stage: Stage
    remaining_seconds: float
    reserve_seconds: float
    verification_seconds: float
    batch_seconds: float
    review_seconds: float
    cancel_requested: bool = False
    pause_requested: bool = False
    fatal_failure: str | None = None
    stale_event: bool = False
    verification_passed: bool = False
    passing_candidate: bool = False
    verification_failed_physically: bool = False
    full_rescore_pending: bool = False
    best_unverified_available: bool = False
    topology_trigger: bool = False
    completed_batch: bool = False


@dataclass(frozen=True)
class RouteDecision:
    operation: str
    rule_id: str
    reason: str


def route(state: RouteInput) -> RouteDecision:
    """Ordered pure decision; user control and exhausted budget dominate success."""
    if state.cancel_requested:
        return RouteDecision("CANCEL", "USER_CANCEL_V1", "authorized cancellation precedes completions")
    if state.pause_requested:
        return RouteDecision("PAUSE", "USER_PAUSE_V1", "quiesce owned work before freezing active time")
    if state.stale_event:
        return RouteDecision("IGNORE", "STALE_EVENT_V1", "stale or duplicate completion cannot change committed state")
    if state.fatal_failure:
        return RouteDecision("PAUSE", "FAILURE_INTERVENTION_V1", state.fatal_failure)
    if state.remaining_seconds <= 0:
        return RouteDecision("FINALIZE", "ACTIVE_DEADLINE_V1", "authorized active time is exhausted")
    if state.verification_passed:
        return RouteDecision("SUCCESS", "FRESH_FULL_PASS_V1", "fresh qualified full-protocol evidence passes every requirement")
    if state.passing_candidate and state.verification_seconds <= state.remaining_seconds:
        return RouteDecision("VERIFY", "SEARCH_PASS_VERIFY_FIRST_V1", "fresh verification precedes the next model review")
    if state.verification_failed_physically:
        return RouteDecision("ESCALATE_FULL", "FRESH_PHYSICS_FAILURE_FULL_V1", "permanently require full-grid evaluation and consistent rescoring")
    if state.full_rescore_pending:
        return RouteDecision("RESCORE", "FULL_COHORT_RESCORE_V1", "retained population cannot mix coarse and full scores")
    if not batch_fits(state.remaining_seconds, state.batch_seconds, state.review_seconds, state.reserve_seconds):
        if state.best_unverified_available and state.verification_seconds <= state.remaining_seconds:
            return RouteDecision("VERIFY", "RESERVE_BEST_VERIFY_V1", "a full batch plus review and reserve no longer fits")
        return RouteDecision("FINALIZE", "NO_LEGAL_WORK_FITS_V1", "remaining time cannot support another legal batch or eligible verification")
    if state.topology_trigger:
        return RouteDecision("ENTER_TOPOLOGY", "SIX_BATCH_FOUR_STAGNANT_V1", "parameter evidence and resource checks admit declared topology")
    if state.completed_batch:
        return RouteDecision("REVIEW", "LOGICAL_BATCH_REVIEW_V1", "every completed logical batch requires one model review")
    return RouteDecision("DISPATCH", "BOUNDED_BATCH_DISPATCH_V1", "frozen batch, review, and verification reserve fit")


def replay_routes(records: Sequence[Mapping[str, Any]]) -> tuple[RouteDecision, ...]:
    decisions = []
    for record in records:
        data = dict(record["input"])
        data["stage"] = Stage(data["stage"])
        decision = route(RouteInput(**data))
        if primitive(decision) != record["decision"]:
            raise ContractError("recorded route differs from deterministic replay")
        decisions.append(decision)
    return tuple(decisions)
