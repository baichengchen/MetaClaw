"""Injected ADO orchestration with deterministic decisions and inert checkpoints.

This controller owns no genetic operators, network client, solver, or disk store.
The currently shipped PNGF adapter blocks unqualified physical execution.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import time
from typing import Any, Callable, Mapping, Protocol, Sequence

from .contracts import (AgentProposal, Candidate, ContractError, EvaluationResult,
                        EvaluationStatus, ProblemSpec, ProposalContext, ReadinessReceipt,
                        RunStatus, SamplingProtocol, Stage, decode_proposal, finite,
                        primitive, proposal_document)
from .defaults import DEFAULTS, ResolvedRunConfig
from .metrics import NumericalMetricError, RankScore, rank_evaluation, ranked_scores
from .policy import (ActiveTimeLedger, RouteInput, batch_fits,
                     conservative_verification_estimate, route, topology_eligible,
                     verification_reserve)


def domain_feedback_controller(store, campaign, domain):
    """Dispatch a qualified non-antenna domain through ADO's feedback mode.

    The original antenna protocols and genetic/advisor behavior remain separate;
    RFIC does not pretend amplifier gain is an antenna radiation metric.
    """
    from .feedback import FeedbackController
    return FeedbackController(store, campaign, domain)


class Backend(Protocol):
    def readiness(self, problem: ProblemSpec, config: ResolvedRunConfig) -> ReadinessReceipt: ...
    def evaluate_batch(self, candidates: tuple[Candidate, ...], protocol: SamplingProtocol) -> tuple[EvaluationResult, ...]: ...
    def verify_candidate_fresh(self, candidate: Candidate, protocol: SamplingProtocol) -> EvaluationResult: ...
    def quiesce(self) -> bool: ...


class Generator(Protocol):
    def next_batch(self, population: tuple[Candidate, ...], count: int,
                   action: AgentProposal | None, stage: Stage,
                   protocol: SamplingProtocol) -> tuple[Candidate, ...]: ...
    def checkpoint(self) -> Mapping[str, Any]: ...
    def restore(self, state: Mapping[str, Any]) -> None: ...


class Advisor(Protocol):
    def review(self, evidence: Mapping[str, Any], context: ProposalContext,
               timeout_seconds: float) -> Mapping[str, Any] | str: ...


@dataclass
class OperatorExperiment:
    previous_action: AgentProposal | None
    action: AgentProposal
    starting_score: RankScore | None
    starting_unique_fraction: float
    starting_diversity_distance: float | None
    remaining_batches: int
    protocol_id: str


class DiscoveryController:
    """One advance performs one bounded external operation or committed transition.

    Caller-supplied adapters must honor finite execution limits and only return
    after their owned work is complete. UI events may call edit_total, pause, or
    cancel while an operation runs; returned evidence is retained before routing.
    Persistence is an injected atomic checkpoint sink, not hidden process state.
    """
    def __init__(self, problem: ProblemSpec, config: ResolvedRunConfig,
                 backend: Backend, generator: Generator, advisor: Advisor,
                 *, clock: Callable[[], float] = time.monotonic,
                 wall_clock: Callable[[], str] | None = None,
                 checkpoint_sink: Callable[[Mapping[str, Any]], None] | None = None,
                 production: bool = True,
                 batch_estimate_seconds: float = 1.0,
                 review_estimate_seconds: float = DEFAULTS.search_timeout_seconds,
                 parameter_group_ids: frozenset[str] = frozenset(),
                 parameter_bounds: tuple[tuple[str, float, float], ...] = (),
                 topology_edits: frozenset[tuple[str, str]] = frozenset(),
                 initial_candidate: Candidate | None = None) -> None:
        self.problem, self.config = problem, config
        self.backend, self.generator, self.advisor = backend, generator, advisor
        self.clock, self.checkpoint_sink, self.production = clock, checkpoint_sink, production
        self.wall_clock = wall_clock or (lambda: datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
        self.batch_estimate_seconds = finite(batch_estimate_seconds, "batch estimate", minimum=0)
        self.review_estimate_seconds = finite(review_estimate_seconds, "review estimate", minimum=0)
        self.parameter_group_ids, self.parameter_bounds, self.topology_edits = parameter_group_ids, parameter_bounds, topology_edits
        self.initial_candidate = initial_candidate
        self.ledger = ActiveTimeLedger(config.total_active_seconds, clock)
        self.status, self.stage = RunStatus.CREATED, Stage.READINESS
        self.protocol = problem.coarse
        self.readiness: ReadinessReceipt | None = None
        self.revision = 0
        self.records: list[dict[str, Any]] = []
        self.route_records: list[dict[str, Any]] = []
        self.candidates: dict[str, Candidate] = {}
        self.evaluations: dict[str, EvaluationResult] = {}
        self.scores: dict[str, RankScore] = {}
        self.population: tuple[Candidate, ...] = ()
        self.completed_batches = 0
        self.parameter_batches = 0
        self.review_count = 0
        self.fresh_evaluation_count = 0
        self.history: list[RankScore] = []
        self.accepted_actions: list[dict[str, Any]] = []
        self.action: AgentProposal | None = None
        self.experiment: OperatorExperiment | None = None
        self._pending_review = False
        self._rescore_pending = False
        self._full_permanent = False
        self._verification_passed = False
        self._verification_failed = False
        self._pause_requested = False
        self._cancel_requested = False
        self._fatal_failure: str | None = None
        self._numerical_consecutive = 0
        self._pending_terminal_status: RunStatus | None = None
        self._verification_completion_seconds: float | None = None
        self._baseline_completed = False
        self._screening_trials: tuple[Any, ...] = ()
        self._screening_cursor = 0
        self._screening_baseline_id: str | None = None
        self._screening_started_seconds = 0.0
        self.screening_table: tuple[dict[str, Any], ...] = ()
        self.failed_verifications: set[tuple[str, str, str, str]] = set()
        self.verification_results: list[EvaluationResult] = []
        self.last_exit_reason = "SEARCH_NOT_STARTED"

    @property
    def state_revision(self) -> str:
        return f"ado-state-{self.revision}"

    @property
    def best(self) -> RankScore | None:
        return ranked_scores(tuple(self.scores.values()))[0] if self.scores else None

    def _record(self, kind: str, **payload: Any) -> None:
        self.revision += 1
        self.records.append({"sequence": self.revision, "kind": kind,
                             "timestamp": self.wall_clock(),
                             "active_seconds": self.ledger.elapsed, **primitive(payload)})

    def _save(self) -> None:
        if self.checkpoint_sink:
            self.checkpoint_sink(self.snapshot())

    def start(self) -> RunStatus:
        if self.status != RunStatus.CREATED:
            raise ContractError("only a new controller may start")
        try:
            ready = self.backend.readiness(self.problem, self.config)
            if not isinstance(ready, ReadinessReceipt):
                raise ContractError("backend must return a typed readiness receipt")
            self.readiness = ready
            blockers = list(ready.blockers)
            if not ready.ready:
                blockers.append("BANK_PHYSICAL_METRIC_OR_TIMING_READINESS_INCOMPLETE")
            if self.problem.coordinate_transform is None:
                blockers.append("problem.coordinate_transform")
            if not self.config.model:
                blockers.append("agent.selected_installed_local_model")
            if self.production and ready.evidence_kind != "QUALIFIED_PNGF":
                blockers.append("PRODUCTION_REQUIRES_QUALIFIED_PNGF_EVIDENCE")
            if not blockers:
                reserve = verification_reserve(ready.verification_seconds, ready.report_flush_seconds)
                if reserve > self.ledger.total_seconds:
                    blockers.append("FULL_VERIFICATION_RESERVE_EXCEEDS_AUTHORIZED_TIME")
            if blockers:
                self.status = RunStatus.BLOCKED_CAPABILITY
                self.last_exit_reason = "; ".join(dict.fromkeys(blockers))
                self._record("READINESS_BLOCKED", blockers=tuple(dict.fromkeys(blockers)))
            else:
                self.ledger.start()
                self.status, self.stage = RunStatus.RUNNING, Stage.BASELINE
                self._record("TIMED_SEARCH_STARTED", readiness=ready)
        except Exception as error:
            self.status = RunStatus.BLOCKED_CAPABILITY
            self.last_exit_reason = f"READINESS_FAILED: {type(error).__name__}: {error}"
            self._record("READINESS_BLOCKED", reason=self.last_exit_reason)
        self._save()
        return self.status

    def _verification_key(self, candidate: Candidate) -> tuple[str, str, str, str]:
        assert self.readiness is not None
        return (candidate.physical_revision, candidate.mask_revision, self.problem.full.protocol_id, self.readiness.numerical_revision)

    def _eligible_for_verification(self, *, passing_only: bool = False) -> Candidate | None:
        for score in ranked_scores(tuple(self.scores.values())):
            candidate = self.candidates[score.candidate_id]
            if (not passing_only or score.feasible) and self._verification_key(candidate) not in self.failed_verifications:
                return candidate
        return None

    def _route_input(self) -> RouteInput:
        assert self.readiness is not None
        reserve = verification_reserve(self.readiness.verification_seconds, self.readiness.report_flush_seconds)
        remaining = self.ledger.remaining
        topology = self.stage == Stage.PARAMETER_SEARCH and topology_eligible(
            parameter_batches=self.parameter_batches, history=self.history,
            topology_ready=self.readiness.topology_ready and bool(self.topology_edits),
            experiment_pending=self.experiment is not None, remaining=remaining,
            batch_seconds=self.batch_estimate_seconds, review_seconds=self.review_estimate_seconds, reserve=reserve)
        return RouteInput(self.stage, remaining, reserve,
                          conservative_verification_estimate(self.readiness.verification_seconds),
                          self.batch_estimate_seconds, self.review_estimate_seconds,
                          cancel_requested=self._cancel_requested, pause_requested=self._pause_requested,
                          fatal_failure=self._fatal_failure, verification_passed=self._verification_passed,
                          passing_candidate=not self._verification_failed and self._eligible_for_verification(passing_only=True) is not None,
                          verification_failed_physically=self._verification_failed,
                          full_rescore_pending=self._rescore_pending,
                          best_unverified_available=self._eligible_for_verification() is not None,
                          topology_trigger=topology, completed_batch=self._pending_review)

    def advance(self) -> RunStatus:
        if self.status != RunStatus.RUNNING:
            return self.status
        incoming = self._route_input()
        decision = route(incoming)
        self.route_records.append({"input": primitive(incoming), "decision": primitive(decision)})
        self._record("ROUTE", decision=decision)
        operation = decision.operation
        try:
            if operation == "CANCEL":
                self._finish(RunStatus.CANCELLED, decision.rule_id)
            elif operation == "PAUSE":
                self._quiesce_pause(decision.reason)
            elif operation == "FINALIZE":
                status = RunStatus.COMPLETED_TARGETS_UNMET if self.verification_results else RunStatus.COMPLETED_UNVERIFIED
                self._finish(status, decision.rule_id)
            elif operation == "SUCCESS":
                self._finish(RunStatus.VERIFIED_SUCCESS if self.production else RunStatus.SYNTHETIC_TEST_SUCCESS, decision.rule_id)
            elif operation == "VERIFY":
                self._verify(self._eligible_for_verification(passing_only=True) or self._eligible_for_verification())
            elif operation == "ESCALATE_FULL":
                self._activate_full()
            elif operation == "RESCORE":
                self._rescore()
            elif operation == "ENTER_TOPOLOGY":
                self.stage = Stage.TOPOLOGY_REFINEMENT
                self._record("STAGE_ENTERED", stage=self.stage, rule_id=decision.rule_id)
            elif operation == "REVIEW":
                self._review()
            elif operation == "DISPATCH":
                self._dispatch()
        except Exception as error:
            self._fatal_failure = f"{type(error).__name__}: {error}"
            self._record("OPERATION_FAILED", operation=operation, reason=self._fatal_failure)
            self._quiesce_pause(self._fatal_failure)
        self._save()
        return self.status

    def _validate_result(self, candidate: Candidate, result: EvaluationResult, protocol: SamplingProtocol, *, fresh: bool = False) -> None:
        assert self.readiness is not None
        if not isinstance(result, EvaluationResult) or (result.candidate_id, result.physical_revision, result.mask_revision) != (candidate.candidate_id, candidate.physical_revision, candidate.mask_revision):
            raise ContractError("result refers to a different candidate or physical/mask revision")
        if result.protocol_id != protocol.protocol_id or result.bank_revision != self.readiness.bank_revision or result.numerical_revision != self.readiness.numerical_revision:
            raise ContractError("result bank, numerical or protocol identity differs from readiness")
        if self.production and (result.evidence_kind != "QUALIFIED_PNGF" or not result.qualified):
            raise ContractError("unqualified/synthetic evidence is prohibited in production")
        if fresh and not result.fresh:
            raise ContractError("verification requires a fresh solve receipt")

    def _commit_results(self, candidates: tuple[Candidate, ...], results: Sequence[EvaluationResult], *, rescore: bool = False) -> None:
        expected = {candidate.candidate_id: candidate for candidate in candidates}
        if len(expected) != len(candidates) or len(results) != len(candidates) or {result.candidate_id for result in results} != set(expected):
            raise ContractError("batch has missing, duplicate or foreign candidate results")
        numerical_count = 0
        breaker = False
        for result in sorted(results, key=lambda value: value.candidate_id):
            candidate = expected[result.candidate_id]
            self._validate_result(candidate, result, self.protocol)
            self.candidates[candidate.candidate_id] = candidate
            self.evaluations[candidate.candidate_id] = result
            self.fresh_evaluation_count += int(result.fresh)
            if result.status == EvaluationStatus.OK:
                try:
                    self.scores[candidate.candidate_id] = rank_evaluation(result, self.problem, self.protocol)
                    self._numerical_consecutive = 0
                except NumericalMetricError as error:
                    result = replace(result, status=EvaluationStatus.NUMERICAL_FAILURE, failure_reason=str(error))
                    self.evaluations[candidate.candidate_id] = result
            if result.status == EvaluationStatus.NUMERICAL_FAILURE:
                self.scores.pop(candidate.candidate_id, None)
                self._numerical_consecutive += 1
                numerical_count += 1
                breaker |= self._numerical_consecutive >= DEFAULTS.numerical_consecutive_limit
            elif result.status != EvaluationStatus.OK:
                self.scores.pop(candidate.candidate_id, None)
                self._numerical_consecutive = 0
                if result.status == EvaluationStatus.BLOCKED_CAPABILITY:
                    self._fatal_failure = result.failure_reason
            self._record("EVALUATION_COMMITTED", result=result, rescore=rescore)
        if breaker or numerical_count / len(candidates) > DEFAULTS.numerical_batch_fraction_limit:
            self._fatal_failure = "NUMERICAL_ERROR_CIRCUIT_BREAKER"
        ordered = ranked_scores(tuple(self.scores.values()))
        self.population = tuple(self.candidates[score.candidate_id] for score in ordered[:self.config.population_size])
        retained = {candidate.candidate_id for candidate in self.population}
        self.scores = {key: score for key, score in self.scores.items() if key in retained}

    def _dispatch(self) -> None:
        if self.stage == Stage.BASELINE and self._baseline_completed:
            self._dispatch_screening()
            return
        baseline = self.stage == Stage.BASELINE
        count = 1 if baseline else self.config.logical_batch_size
        if baseline and self.initial_candidate is not None:
            candidates = (self.initial_candidate,)
        else:
            candidates = tuple(self.generator.next_batch(self.population, count, self.action, self.stage, self.protocol))
        if self._interrupted_before_external_work():
            return
        incoming = self._route_input()
        if not batch_fits(incoming.remaining_seconds, incoming.batch_seconds, incoming.review_seconds, incoming.reserve_seconds):
            self._record("DISPATCH_WITHHELD", reason="generation consumed required batch/review/reserve allowance")
            return
        if len(candidates) != count:
            raise ContractError("generator returned an incomplete frozen logical batch; no phantom evaluations")
        if len({candidate.candidate_id for candidate in candidates}) != len(candidates) or any(candidate.candidate_id in self.candidates for candidate in candidates):
            raise ContractError("generator reused a stable candidate ID")
        identities = [(candidate.physical_revision, candidate.mask_revision) for candidate in candidates]
        previous = {(candidate.physical_revision, candidate.mask_revision) for candidate in self.population}
        if len(set(identities)) != len(identities) or any(identity in previous for identity in identities):
            raise ContractError("duplicate candidate stream; generator must deduplicate/reuse cache before dispatch")
        started = self.ledger.elapsed
        results = self.backend.evaluate_batch(tuple(sorted(candidates, key=lambda candidate: candidate.candidate_id)), self.protocol)
        self.batch_estimate_seconds = max(self.batch_estimate_seconds, self.ledger.elapsed - started)
        self._commit_results(candidates, results)
        self.completed_batches += 1
        if baseline:
            self._baseline_completed = True
            self._screening_baseline_id = candidates[0].candidate_id
            if not callable(getattr(self.generator, "screening_candidates", None)) or candidates[0].candidate_id not in self.scores:
                self.stage = Stage.PARAMETER_SEARCH
                self._record("SCREENING_SKIPPED", reason="GENERATOR_HAS_NO_REGISTERED_SCREENING_OR_BASELINE_IS_INELIGIBLE", untested_groups=sorted(self.parameter_group_ids))
        else:
            self.parameter_batches += int(self.stage == Stage.PARAMETER_SEARCH)
            if self.best is not None:
                self.history.append(self.best)
            self._complete_experiment_batch()
        self._pending_review = True
        self._record("LOGICAL_BATCH_COMPLETED", completed_batches=self.completed_batches, baseline=baseline,
                     candidate_ids=tuple(candidate.candidate_id for candidate in candidates))

    def _dispatch_screening(self) -> None:
        assert self.readiness is not None
        from .genetics import ScreeningTrial
        reserve = verification_reserve(self.readiness.verification_seconds, self.readiness.report_flush_seconds)
        cap = min(DEFAULTS.screening_time_fraction * self.ledger.total_seconds, self.ledger.total_seconds - reserve)
        used = self.ledger.elapsed - self._screening_started_seconds
        if used + self.batch_estimate_seconds + self.review_estimate_seconds > cap:
            self._finish_screening("SCREENING_TEN_PERCENT_ALLOWANCE_EXHAUSTED")
            return
        if not self._screening_trials:
            initial = self.candidates[self._screening_baseline_id]
            self._screening_trials = tuple(self.generator.screening_candidates(
                initial, self.protocol, max_groups=DEFAULTS.screening_max_groups,
                normalized_step=DEFAULTS.screening_normalized_step,
                logical_batch_size=self.config.logical_batch_size))
            if any(not isinstance(trial, ScreeningTrial) for trial in self._screening_trials) or len(self._screening_trials) % self.config.logical_batch_size:
                raise ContractError("screening must provide typed complete frozen logical batches")
            self._record("SCREENING_PLAN", trials=self._screening_trials,
                         unavailable=getattr(self.generator, "screening_unavailable", []))
        if self._interrupted_before_external_work():
            return
        used = self.ledger.elapsed - self._screening_started_seconds
        if used + self.batch_estimate_seconds + self.review_estimate_seconds > cap or not batch_fits(
                self.ledger.remaining, self.batch_estimate_seconds, self.review_estimate_seconds, reserve):
            self._finish_screening("SCREENING_BATCH_REVIEW_AND_RESERVE_DO_NOT_FIT")
            return
        batch = self._screening_trials[self._screening_cursor:self._screening_cursor + self.config.logical_batch_size]
        if not batch:
            self._finish_screening("SCREENING_PLAN_COMPLETE")
            return
        candidates = tuple(trial.candidate for trial in batch)
        start = self.ledger.elapsed
        results = self.backend.evaluate_batch(candidates, self.protocol)
        self.batch_estimate_seconds = max(self.batch_estimate_seconds, self.ledger.elapsed - start)
        self._commit_results(candidates, results)
        self.completed_batches += 1
        self._screening_cursor += len(batch)
        self._pending_review = True
        self._update_screening_table()
        self._record("LOGICAL_BATCH_COMPLETED", completed_batches=self.completed_batches, screening=True,
                     candidate_ids=tuple(candidate.candidate_id for candidate in candidates), screening_table=self.screening_table)
        if self._screening_cursor == len(self._screening_trials):
            self._finish_screening("SCREENING_PLAN_COMPLETE")

    def _update_screening_table(self) -> None:
        from .genetics import screening_effects
        baseline_result = self.evaluations.get(self._screening_baseline_id)
        if baseline_result is None or baseline_result.status != EvaluationStatus.OK:
            self.screening_table = ()
            return
        baseline_protocol = self.problem.full if baseline_result.protocol_id == self.problem.full.protocol_id else self.problem.coarse
        baseline = rank_evaluation(baseline_result, self.problem, baseline_protocol)
        scores = {}
        for trial in self._screening_trials:
            result = self.evaluations.get(trial.candidate.candidate_id)
            if result is not None and result.status == EvaluationStatus.OK and result.protocol_id == baseline.protocol_id:
                scores[result.candidate_id] = rank_evaluation(result, self.problem, baseline_protocol)
        self.screening_table = screening_effects(baseline, self._screening_trials, scores)

    def _finish_screening(self, reason: str) -> None:
        self._update_screening_table()
        self.stage = Stage.PARAMETER_SEARCH
        measured_groups = {row["group_id"] for row in self.screening_table if row["status"] == "MEASURED_LOCAL_EFFECT"}
        self._record("SCREENING_STAGE_RESULT", exact_exit_reason=reason, effects=self.screening_table,
                     untested_groups=sorted(self.parameter_group_ids - measured_groups),
                     next_rule_id="BOUNDED_PARAMETER_SEARCH_V1")

    def _verify(self, candidate: Candidate | None) -> None:
        if candidate is None:
            raise ContractError("no eligible candidate for verification")
        assert self.readiness is not None
        previous_stage = self.stage
        self.stage = Stage.VERIFICATION
        self._record("FRESH_VERIFICATION_STARTED", candidate_id=candidate.candidate_id)
        # All evaluation methods are synchronous completion boundaries. Explicit
        # quiescence still protects adapters retaining internal microbatch jobs.
        if not self.backend.quiesce():
            raise ContractError("owned search work has not quiesced for fresh verification")
        if self._interrupted_before_external_work():
            return
        if conservative_verification_estimate(self.readiness.verification_seconds) > self.ledger.remaining:
            self.stage = previous_stage
            self._finish(RunStatus.COMPLETED_UNVERIFIED, "VERIFICATION_NO_LONGER_FITS")
            return
        start = self.ledger.elapsed
        result = self.backend.verify_candidate_fresh(candidate, self.problem.full)
        elapsed = self.ledger.elapsed - start
        self._validate_result(candidate, result, self.problem.full, fresh=True)
        self.verification_results.append(result)
        self.fresh_evaluation_count += 1
        if elapsed > 0:
            self.readiness = replace(self.readiness, verification_seconds=(*self.readiness.verification_seconds, elapsed))
        self._record("FRESH_VERIFICATION_RETURNED", result=result)
        self.stage = previous_stage
        if result.status != EvaluationStatus.OK:
            if result.status == EvaluationStatus.CANDIDATE_DEGENERATE:
                self.failed_verifications.add(self._verification_key(candidate))
                self._verification_failed = True
            else:
                self._fatal_failure = f"FRESH_VERIFICATION_{result.status.value}: {result.failure_reason}"
            return
        score = rank_evaluation(result, self.problem, self.problem.full)
        self._verification_passed = score.feasible
        self._verification_completion_seconds = self.ledger.elapsed
        if not score.feasible:
            self.failed_verifications.add(self._verification_key(candidate))
            self._verification_failed = True
        self._record("VERIFICATION_COMPLIANCE", score=score)
        # Commit a returned, timely pass in this completion transaction. Waiting
        # for a later caller tick must not turn a timely verified result into a
        # target failure. User events observed during the solve still win.
        if score.feasible and not self._interrupted_before_external_work():
            self._finish(RunStatus.VERIFIED_SUCCESS if self.production else RunStatus.SYNTHETIC_TEST_SUCCESS, "FRESH_FULL_PASS_V1")

    def _interrupted_before_external_work(self) -> bool:
        if self._cancel_requested:
            self._finish(RunStatus.CANCELLED, "USER_CANCEL_V1")
            return True
        if self._pause_requested or self._fatal_failure:
            self._quiesce_pause(self._fatal_failure or "USER_PAUSE_V1")
            return True
        if self.ledger.remaining <= 0:
            has_physical_failure = bool(self.failed_verifications)
            self._finish(RunStatus.COMPLETED_TARGETS_UNMET if has_physical_failure else RunStatus.COMPLETED_UNVERIFIED, "ACTIVE_DEADLINE_V1")
            return True
        return False

    def _activate_full(self) -> None:
        self.protocol = self.problem.full
        self._full_permanent = True
        self._verification_failed = False
        self._rescore_pending = bool(self.population)
        self.scores.clear()
        self.history.clear()
        if self.stage == Stage.BASELINE:
            self._finish_screening("SCREENING_INTERRUPTED_BY_PERMANENT_FULL_PROTOCOL")
        if self.experiment:
            self.action = self.experiment.previous_action
            self._record("EXPERIMENT_FINALIZED", outcome="INCOMPARABLE_PROTOCOL_CHANGE_REVERTED")
            self.experiment = None
        self._record("FULL_PROTOCOL_ACTIVATED", protocol_id=self.protocol.protocol_id, retained_candidates=tuple(candidate.candidate_id for candidate in self.population))

    def _rescore(self) -> None:
        assert self.readiness is not None
        reserve = verification_reserve(self.readiness.verification_seconds, self.readiness.report_flush_seconds)
        estimate = self.batch_estimate_seconds * max(1, len(self.population) / self.config.logical_batch_size)
        if not batch_fits(self.ledger.remaining, estimate, self.review_estimate_seconds if self._pending_review else 0, reserve):
            self._finish(RunStatus.COMPLETED_TARGETS_UNMET, "FULL_RESCORE_CANNOT_FIT")
            return
        retained = self.population
        results = self.backend.evaluate_batch(retained, self.protocol)
        self._commit_results(retained, results, rescore=True)
        self._rescore_pending = False
        self._record("FULL_COHORT_RESCORED", candidate_ids=tuple(candidate.candidate_id for candidate in retained))

    def _unique_fraction(self) -> float:
        if not self.population:
            return 0.0
        return len({candidate.mask_revision for candidate in self.population}) / len(self.population)

    def _diversity_distance(self) -> float | None:
        function = getattr(self.generator, "diversity", None)
        if not callable(function):
            return None
        value = finite(function(self.population), "registered genome diversity", minimum=0)
        if value > 1:
            raise ContractError("registered normalized genome diversity must be <= 1")
        return value

    def _context(self) -> ProposalContext:
        allowed = {"CONTINUE"}
        if self.experiment is None and self.stage in {Stage.PARAMETER_SEARCH, Stage.TOPOLOGY_REFINEMENT}:
            allowed.add("SET_MUTATION_PROFILE")
            if self.parameter_group_ids and self.stage == Stage.PARAMETER_SEARCH:
                allowed.add("FOCUS_PARAMETER_GROUP")
            if self.parameter_bounds and self.config.logical_batch_size >= 4:
                allowed.add("INJECT_BOUNDED_SEEDS")
            distance = self._diversity_distance()
            if self._unique_fraction() < DEFAULTS.low_diversity_unique_fraction or (distance is not None and distance < DEFAULTS.low_diversity_distance):
                allowed.add("DIVERSIFY_WITHIN_DOMAIN")
            if self.stage == Stage.TOPOLOGY_REFINEMENT and self.topology_edits:
                allowed.add("APPLY_DECLARED_TOPOLOGY_EDIT")
        measured = tuple(row for row in self.screening_table if row["status"] == "MEASURED_LOCAL_EFFECT")
        effect_ids = frozenset(f"screen-{row['candidate_id']}" for row in measured)
        group_evidence = tuple((group, tuple(f"screen-{row['candidate_id']}" for row in measured if row["group_id"] == group)) for group in sorted(self.parameter_group_ids))
        return ProposalContext(self.state_revision, self.stage,
                               frozenset({f"batch-{self.completed_batches}"}) | effect_ids,
                               self.parameter_group_ids, self.parameter_bounds,
                               frozenset(candidate.candidate_id for candidate in self.population),
                               self.topology_edits, frozenset(allowed), self.config.logical_batch_size,
                               self.experiment is not None, parameter_effect_evidence=group_evidence)

    def _review(self) -> None:
        assert self.readiness is not None
        context = self._context()
        evidence = {"schema_version": "ado.evidence.v1", "state_revision": context.state_revision,
                    "decision_index": self.review_count,
                    "evidence_ids": sorted(context.evidence_ids), "stage": self.stage.value,
                    "protocol": primitive(self.protocol), "requirements": primitive(self.problem.requirements),
                    "frozen_problem": primitive(self.problem),
                    "parameter_registry": primitive(getattr(self.generator, "genes", ())),
                    "best": primitive(self.best), "candidates": [primitive(candidate) for candidate in self.population[:5]],
                    "recent_scores": [primitive(score) for score in self.history[-4:]],
                    "screening_effects": primitive(self.screening_table),
                    "diversity": {"unique_mask_fraction": self._unique_fraction(), "mean_registered_gene_distance": self._diversity_distance()},
                    "allowed_operations": sorted(context.allowed_operations),
                    "remaining_active_seconds": self.ledger.remaining,
                    "batch_size": self.config.logical_batch_size,
                    "experiment_pending": self.experiment is not None}
        reserve = verification_reserve(self.readiness.verification_seconds, self.readiness.report_flush_seconds)
        timeout = min(DEFAULTS.search_timeout_seconds, max(0.0, self.ledger.remaining - reserve))
        if timeout <= 0:
            self._finish(RunStatus.COMPLETED_UNVERIFIED, "NO_REVIEW_TIME_AFTER_RESERVE")
            return
        start = self.ledger.elapsed
        self.review_count += 1
        raw: Any = None
        try:
            raw = self.advisor.review(evidence, context, timeout)
            duration = self.ledger.elapsed - start
            self.review_estimate_seconds = max(self.review_estimate_seconds, duration)
            if self._cancel_requested or self._pause_requested or self.ledger.remaining <= 0:
                self._record("AGENT_REPLY_SUPERSEDED", reason="AUTHORIZED_USER_EVENT_OR_DEADLINE", evidence=evidence)
                return
            if duration > timeout:
                raise ContractError("model review exceeded its authorized timeout")
            if context.state_revision != self.state_revision:
                raise ContractError("agent reply refers to stale state after a user event")
            proposal = decode_proposal(raw, context)
            self.accepted_actions.append(proposal_document(proposal))
            if proposal.operation != "CONTINUE":
                horizon = 1 if proposal.operation == "INJECT_BOUNDED_SEEDS" else DEFAULTS.strategy_horizon_batches
                self.experiment = OperatorExperiment(self.action, proposal, self.best, self._unique_fraction(), self._diversity_distance(), horizon, self.protocol.protocol_id)
                self.action = proposal
            self._pending_review = False
            self._record("AGENT_ACTION_ACCEPTED", proposal=proposal_document(proposal), evidence=evidence)
        except Exception as error:
            self._fatal_failure = f"AGENT_INTERVENTION_REQUIRED: {type(error).__name__}: {error}"
            self._record("AGENT_ACTION_REJECTED", reason=self._fatal_failure, evidence=evidence,
                         raw_reply=raw if isinstance(raw, str) else primitive(raw))
            self._quiesce_pause(self._fatal_failure)

    def _complete_experiment_batch(self) -> None:
        experiment = self.experiment
        if experiment is None:
            return
        experiment.remaining_batches -= 1
        if experiment.remaining_batches > 0:
            return
        best = self.best
        improves = (best is not None and (experiment.starting_score is None or
                    (best.protocol_id == experiment.starting_score.protocol_id and best.key[:3] < experiment.starting_score.key[:3])))
        distance = self._diversity_distance()
        diversity = (experiment.action.operation == "DIVERSIFY_WITHIN_DOMAIN" and
                     (self._unique_fraction() > experiment.starting_unique_fraction or
                      (distance is not None and experiment.starting_diversity_distance is not None and distance > experiment.starting_diversity_distance)) and
                     best is not None and (experiment.starting_score is None or best.key[:3] <= experiment.starting_score.key[:3]))
        retain = improves or diversity
        if not retain or experiment.action.operation == "INJECT_BOUNDED_SEEDS":
            self.action = experiment.previous_action
        self._record("EXPERIMENT_FINALIZED", outcome="RETAINED" if retain else "REVERTED", empirical_association_only=True,
                     starting_score=experiment.starting_score, ending_score=best)
        self.experiment = None

    def _quiesce_pause(self, reason: str) -> None:
        self.status = RunStatus.PAUSING
        try:
            quiesced = self.backend.quiesce() is True
        except Exception as error:
            quiesced = False
            reason += f"; quiescence unknown: {type(error).__name__}"
        self.ledger.pause(quiesced=quiesced, reason=reason)
        self.status = RunStatus.PAUSED if quiesced else RunStatus.PAUSING
        self.last_exit_reason = reason
        self._record("INTERVENTION_PAUSE", quiesced=quiesced, reason=reason)

    def confirm_quiescence(self) -> RunStatus:
        if self.status != RunStatus.PAUSING:
            raise ContractError("no pending intervention quiescence")
        if self._pending_terminal_status is not None:
            self._finish(self._pending_terminal_status, self.last_exit_reason)
        else:
            self._quiesce_pause(self.last_exit_reason)
        self._save()
        return self.status

    def _finish(self, status: RunStatus, reason: str) -> None:
        self._pending_terminal_status = status
        quiesced = self.backend.quiesce() is True
        self.ledger.pause(quiesced=quiesced, reason=reason)
        self.last_exit_reason = reason if quiesced else reason + "; OWNED_WORK_NOT_YET_QUIESCED"
        self.status = status if quiesced else RunStatus.PAUSING
        if quiesced:
            self._pending_terminal_status = None
        self.stage = Stage.FINALIZE
        self._record("FINALIZED" if quiesced else "FINALIZATION_PENDING_QUIESCENCE", status=status, reason=self.last_exit_reason)

    def pause(self, *, reason: str = "explicit user intervention") -> None:
        self._pause_requested = True
        self._record("USER_PAUSE_REQUESTED", reason=reason)
        self._save()

    def cancel(self, *, reason: str = "explicit user cancellation") -> None:
        self._cancel_requested = True
        self._record("USER_CANCEL_REQUESTED", reason=reason)
        if self.status in {RunStatus.PAUSED, RunStatus.PAUSING}:
            self._finish(RunStatus.CANCELLED, "USER_CANCEL_V1")
        self._save()

    def edit_total(self, seconds: float, *, expected_revision: str, actor: str = "user", reason: str) -> None:
        if expected_revision != self.state_revision:
            raise ContractError("stale duration edit revision")
        self.ledger.edit_total(seconds, actor=actor, reason=reason)
        self._record("USER_DURATION_EDIT", total_seconds=seconds, actor=actor, reason=reason)
        self._save()

    def resume(self, *, expected_revision: str, actor: str = "user") -> None:
        if actor != "user" or expected_revision != self.state_revision or self.status != RunStatus.PAUSED:
            raise ContractError("resume requires an explicit current user event and quiesced pause")
        if self.ledger.remaining <= 0:
            raise ContractError("cannot resume an exhausted authorization")
        current = self.backend.readiness(self.problem, self.config)
        if not current.ready or self.readiness is None or (current.bank_revision, current.numerical_revision, current.evidence_kind) != (self.readiness.bank_revision, self.readiness.numerical_revision, self.readiness.evidence_kind):
            raise ContractError("resume readiness or numerical/bank identity changed")
        self._pause_requested = False
        self._fatal_failure = None
        self.ledger.resume()
        self.status = RunStatus.RUNNING
        self._record("USER_RESUMED")
        self._save()

    def snapshot(self) -> dict[str, Any]:
        experiment = None if self.experiment is None else {
            "previous_action": None if self.experiment.previous_action is None else proposal_document(self.experiment.previous_action),
            "action": proposal_document(self.experiment.action),
            "starting_score_candidate_id": None if self.experiment.starting_score is None else self.experiment.starting_score.candidate_id,
            "starting_score": primitive(self.experiment.starting_score),
            "starting_unique_fraction": self.experiment.starting_unique_fraction,
            "starting_diversity_distance": self.experiment.starting_diversity_distance,
            "remaining_batches": self.experiment.remaining_batches, "protocol_id": self.experiment.protocol_id}
        return {"schema_version": "ado.checkpoint.v1", "production": self.production,
                "problem": primitive(self.problem), "config": primitive(self.config),
                "status": self.status.value, "stage": self.stage.value, "protocol_id": self.protocol.protocol_id,
                "revision": self.revision, "clock": self.ledger.snapshot(), "readiness": primitive(self.readiness),
                "candidates": [primitive(candidate) for candidate in self.candidates.values()],
                "evaluations": [primitive(result) for result in self.evaluations.values()],
                "population_ids": [candidate.candidate_id for candidate in self.population],
                "completed_batches": self.completed_batches, "parameter_batches": self.parameter_batches,
                "review_count": self.review_count, "fresh_evaluation_count": self.fresh_evaluation_count,
                "history": [primitive(score) for score in self.history],
                "accepted_actions": primitive(self.accepted_actions), "experiment": experiment,
                "action": None if self.action is None else proposal_document(self.action),
                "failed_verifications": [list(key) for key in sorted(self.failed_verifications)],
                "verification_results": [primitive(result) for result in self.verification_results],
                "pending_review": self._pending_review, "rescore_pending": self._rescore_pending,
                "full_permanent": self._full_permanent, "verification_passed": self._verification_passed,
                "verification_failed": self._verification_failed, "numerical_consecutive": self._numerical_consecutive,
                "pending_terminal_status": None if self._pending_terminal_status is None else self._pending_terminal_status.value,
                "verification_completion_seconds": self._verification_completion_seconds,
                "baseline_completed": self._baseline_completed,
                "screening_trials": primitive(self._screening_trials), "screening_cursor": self._screening_cursor,
                "screening_baseline_id": self._screening_baseline_id,
                "screening_started_seconds": self._screening_started_seconds,
                "screening_table": primitive(self.screening_table),
                "cancel_requested": self._cancel_requested, "pause_requested": self._pause_requested,
                "fatal_failure": self._fatal_failure, "last_exit_reason": self.last_exit_reason,
                "batch_estimate_seconds": self.batch_estimate_seconds, "review_estimate_seconds": self.review_estimate_seconds,
                "generator_state": primitive(self.generator.checkpoint()),
                "records": primitive(self.records), "route_records": primitive(self.route_records)}

    def restore(self, snapshot: Mapping[str, Any], *, unaccounted_active_seconds: float | None = None) -> None:
        """Restore only into a fresh controller, quiesced, after exact compatibility.

        It deliberately does not deserialize executable RNG pickle data. The
        generator owns its typed JSON RNG restoration and rejects incompatibility.
        """
        if self.status != RunStatus.CREATED or snapshot.get("schema_version") != "ado.checkpoint.v1":
            raise ContractError("restore requires a fresh controller and supported checkpoint")
        if snapshot["status"] not in {RunStatus.RUNNING.value, RunStatus.PAUSED.value, RunStatus.PAUSING.value}:
            raise ContractError("terminal/readiness checkpoints are replay artifacts, not resumable active runs")
        if snapshot["production"] != self.production or snapshot["problem"] != primitive(self.problem) or snapshot["config"] != primitive(self.config):
            raise ContractError("checkpoint physical/configuration/production contract differs")
        if snapshot["protocol_id"] not in {self.problem.coarse.protocol_id, self.problem.full.protocol_id}:
            raise ContractError("checkpoint references an unknown protocol")
        if snapshot["full_permanent"] and snapshot["protocol_id"] != self.problem.full.protocol_id:
            raise ContractError("checkpoint cannot downgrade permanent full-grid search")
        self.protocol = self.problem.full if snapshot["full_permanent"] else self.problem.coarse
        self.ledger = ActiveTimeLedger.restore(snapshot["clock"], self.clock, unaccounted_active_seconds=unaccounted_active_seconds)
        if snapshot["clock"]["was_active"]:
            self.ledger.resume()  # Recovery and reconciliation are active work until actual quiescence.
        ready = dict(snapshot["readiness"])
        for name in ("blockers", "verification_seconds"):
            ready[name] = tuple(ready[name])
        self.readiness = ReadinessReceipt(**ready)
        current_ready = self.backend.readiness(self.problem, self.config)
        if not current_ready.ready or (current_ready.bank_revision, current_ready.numerical_revision, current_ready.evidence_kind) != (self.readiness.bank_revision, self.readiness.numerical_revision, self.readiness.evidence_kind):
            raise ContractError("checkpoint bank/numerical readiness is no longer admitted")
        if self.production and current_ready.evidence_kind != "QUALIFIED_PNGF":
            raise ContractError("production restoration requires current qualified PNGF readiness")
        self.candidates = {candidate.candidate_id: candidate for candidate in map(Candidate.from_dict, snapshot["candidates"])}
        self.evaluations = {result.candidate_id: result for result in map(EvaluationResult.from_dict, snapshot["evaluations"])}
        for result in self.evaluations.values():
            candidate = self.candidates.get(result.candidate_id)
            if candidate is None:
                raise ContractError("restored evaluation lacks its exact candidate")
            result_protocol = self.problem.full if result.protocol_id == self.problem.full.protocol_id else self.problem.coarse
            self._validate_result(candidate, result, result_protocol)
        self.population = tuple(self.candidates[candidate_id] for candidate_id in snapshot["population_ids"])
        self.scores = {candidate.candidate_id: rank_evaluation(self.evaluations[candidate.candidate_id], self.problem, self.protocol)
                       for candidate in self.population if self.evaluations[candidate.candidate_id].protocol_id == self.protocol.protocol_id}
        from .metrics import Violation
        def score_from_dict(value: Mapping[str, Any]) -> RankScore:
            data = dict(value)
            data["violations"] = tuple(Violation(**violation) for violation in data["violations"])
            return RankScore(**data)
        self.history = [score_from_dict(value) for value in snapshot["history"]]
        self.revision = snapshot["revision"]
        self.stage = Stage(snapshot["stage"])
        for name in ("completed_batches", "parameter_batches", "review_count", "fresh_evaluation_count", "last_exit_reason", "batch_estimate_seconds", "review_estimate_seconds"):
            setattr(self, name, snapshot[name])
        for name in ("pending_review", "rescore_pending", "full_permanent", "verification_failed", "numerical_consecutive", "cancel_requested", "pause_requested", "fatal_failure"):
            setattr(self, "_" + name, snapshot[name])
        self.accepted_actions = list(snapshot["accepted_actions"])
        self.failed_verifications = {tuple(key) for key in snapshot["failed_verifications"]}
        self.verification_results = [EvaluationResult.from_dict(value) for value in snapshot["verification_results"]]
        passed_receipt = False
        for result in self.verification_results:
            candidate = self.candidates.get(result.candidate_id)
            if candidate is None:
                raise ContractError("restored verification lacks its candidate")
            self._validate_result(candidate, result, self.problem.full, fresh=True)
            if result.status == EvaluationStatus.OK:
                passed_receipt |= rank_evaluation(result, self.problem, self.problem.full).feasible
        completion = snapshot["verification_completion_seconds"]
        if completion is not None:
            finite(completion, "verification completion active seconds", minimum=0)
        self._verification_passed = passed_receipt and completion is not None and completion <= self.ledger.total_seconds
        if snapshot["verification_passed"] != self._verification_passed:
            raise ContractError("restored success flag is not supported by a timely fresh bound full receipt")
        self._verification_completion_seconds = completion
        from .genetics import ScreeningTrial
        self._baseline_completed = snapshot["baseline_completed"]
        self._screening_trials = tuple(ScreeningTrial(Candidate.from_dict(value["candidate"]), value["group_id"], value["direction"]) for value in snapshot["screening_trials"])
        self._screening_cursor = snapshot["screening_cursor"]
        self._screening_baseline_id = snapshot["screening_baseline_id"]
        self._screening_started_seconds = snapshot["screening_started_seconds"]
        self.screening_table = tuple(snapshot["screening_table"])
        pending_terminal = snapshot["pending_terminal_status"]
        self._pending_terminal_status = None if pending_terminal is None else RunStatus(pending_terminal)
        if self._pending_terminal_status in {RunStatus.VERIFIED_SUCCESS, RunStatus.SYNTHETIC_TEST_SUCCESS} and not self._verification_passed:
            raise ContractError("pending verified termination lacks its fresh receipt")
        self.records, self.route_records = list(snapshot["records"]), list(snapshot["route_records"])
        def restore_action(value: Mapping[str, Any] | None) -> AgentProposal | None:
            if value is None:
                return None
            context = replace(self._context(), state_revision=value["state_revision"], stage=Stage(value["stage"]),
                              evidence_ids=frozenset(value["evidence_ids"]), experiment_pending=False,
                              allowed_operations=frozenset({value["operation"]}),
                              parent_ids=frozenset(self.candidates))
            return decode_proposal(value, context)
        self.action = restore_action(snapshot["action"])
        if snapshot["experiment"] is not None:
            exp = snapshot["experiment"]
            self.experiment = OperatorExperiment(restore_action(exp["previous_action"]), restore_action(exp["action"]),
                                                None if exp["starting_score"] is None else score_from_dict(exp["starting_score"]),
                                                exp["starting_unique_fraction"], exp["starting_diversity_distance"], exp["remaining_batches"], exp["protocol_id"])
        self.generator.restore(snapshot["generator_state"])
        if self.backend.quiesce() is True:
            self.ledger.pause(quiesced=True, reason="recovery confirmed owned worker quiescence")
            self.status = RunStatus.PAUSED
            if self._pending_terminal_status is not None:
                self._finish(self._pending_terminal_status, "RESTORED_TERMINATION_QUIESCED")
            self._record("CHECKPOINT_RESTORED_QUIESCED")
        else:
            if self.ledger.running_since is None:
                self.ledger.resume()
            self.status = RunStatus.PAUSING
            self._record("CHECKPOINT_RESTORED_QUIESCENCE_PENDING")
        self._save()
