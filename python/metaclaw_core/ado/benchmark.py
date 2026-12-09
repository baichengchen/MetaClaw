"""Paired Basic GA/ADO evidence harness, with no default solver or model factory.

Callers explicitly select both existing execution modes and supply their
controllers. This module adds no GA engine, implicit fallback, model calls, or
scientific qualification. Synthetic comparisons remain visibly test-only.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import copy
from metaclaw_core.yaml_io import dumps
import time
from typing import Any, Callable, Mapping

from .contracts import (Candidate, ContractError, EvaluationResult, EvaluationStatus,
                        ProblemSpec, RunStatus, primitive)
from .defaults import ResolvedRunConfig
from .metrics import NumericalMetricError, rank_evaluation


MODES = ("BASIC_GA", "ADO")


def canonical(value):
    return dumps(primitive(value), sort_keys=True)


@dataclass(frozen=True)
class TrialContext:
    mode: str
    seed: int
    problem: ProblemSpec
    config: ResolvedRunConfig
    initial_candidate: Candidate
    physical_contract: dict
    bank_contract: dict

    def binding(self):
        return primitive({"mode": self.mode, "seed": self.seed, "problem": self.problem,
                          "config": self.config, "initial_candidate": self.initial_candidate,
                          "physical_contract": self.physical_contract, "bank_contract": self.bank_contract})


@dataclass(frozen=True)
class BoundController:
    """Factory receipt binds actual mode/physical inputs to its controller."""
    controller: Any
    binding: dict


def _summary(snapshot, context, preparation_seconds, wall_seconds):
    problem = context.problem
    protocols = {problem.coarse.protocol_id: problem.coarse, problem.full.protocol_id: problem.full}
    ready = snapshot.get("readiness") or {}
    if ready.get("bank_prepared") and any(ready.get(key) != context.bank_contract[key]
                                          for key in ("bank_revision", "numerical_revision")):
        raise ContractError("benchmark readiness differs from the requested bank/numerical contract")
    evidence_kind = ready.get("evidence_kind", "UNQUALIFIED") if snapshot.get("production") is True else "SYNTHETIC_TEST_ONLY"
    total = snapshot["clock"]["total_seconds"]
    elapsed = snapshot["clock"]["elapsed_seconds"]
    counters = {"evaluation_count": 0, "fresh_evaluation_count": 0, "valid_evaluation_count": 0,
                "degenerate_evaluation_count": 0, "numerical_failure_count": 0,
                "invalid_geometry_count": 0, "blocked_evaluation_count": 0}
    traces = {key: [] for key in protocols}
    best = {}
    full_passes = []
    evaluated_identities = set()
    previous_sequence = 0
    previous_elapsed = -1.0
    agent_seconds = 0.0
    pending_model_start = None
    candidates = {candidate.candidate_id: candidate for candidate in
                  (Candidate.from_dict(value) for value in snapshot["candidates"])}
    if len(candidates) != len(snapshot["candidates"]):
        raise ContractError("benchmark candidate journal contains duplicate IDs")
    for record in snapshot["records"]:
        sequence, when = record["sequence"], record["active_seconds"]
        if (type(sequence) is not int or sequence <= previous_sequence or type(when) not in (int, float)
                or when < previous_elapsed or when > elapsed):
            raise ContractError("benchmark journal is unordered or outside its active-time ledger")
        previous_sequence, previous_elapsed = sequence, when
        if record["kind"] == "ROUTE" and record.get("decision", {}).get("operation") == "REVIEW":
            pending_model_start = when
        if record["kind"] in {"AGENT_ACTION_ACCEPTED", "AGENT_ACTION_REJECTED", "AGENT_REPLY_SUPERSEDED"}:
            if pending_model_start is not None:
                agent_seconds += when - pending_model_start
                pending_model_start = None
        if record["kind"] not in {"EVALUATION_COMMITTED", "FRESH_VERIFICATION_RETURNED"}:
            continue
        result = EvaluationResult.from_dict(record["result"])
        candidate = candidates.get(result.candidate_id)
        if candidate is None or (candidate.physical_revision, candidate.mask_revision) != (result.physical_revision, result.mask_revision):
            raise ContractError("benchmark result is not bound to its exact candidate geometry/mask")
        if (result.protocol_id not in protocols or result.bank_revision != ready.get("bank_revision")
                or result.numerical_revision != ready.get("numerical_revision")):
            raise ContractError("benchmark result differs from frozen bank/numerical/protocol binding")
        counters["evaluation_count"] += 1
        counters["fresh_evaluation_count"] += int(result.fresh)
        evaluated_identities.add((result.physical_revision, result.mask_revision))
        status_keys = {EvaluationStatus.CANDIDATE_DEGENERATE: "degenerate_evaluation_count",
                       EvaluationStatus.NUMERICAL_FAILURE: "numerical_failure_count",
                       EvaluationStatus.INVALID_GEOMETRY: "invalid_geometry_count",
                       EvaluationStatus.BLOCKED_CAPABILITY: "blocked_evaluation_count"}
        if result.status != EvaluationStatus.OK:
            counters[status_keys[result.status]] += 1
            continue
        try:
            score = rank_evaluation(result, problem, protocols[result.protocol_id])
        except NumericalMetricError:
            counters["numerical_failure_count"] += 1
            continue
        counters["valid_evaluation_count"] += 1
        if result.protocol_id not in best or score.key < best[result.protocol_id].key:
            best[result.protocol_id] = score
        current = best[result.protocol_id]
        traces[result.protocol_id].append({"active_seconds": when,
            "fresh_evaluation_count": counters["fresh_evaluation_count"],
            "evaluated_candidate_id": result.candidate_id, "best_candidate_id": current.candidate_id,
            "W": current.worst_violation, "S": current.summed_violation, "feasible": current.feasible,
            "fresh_verification": record["kind"] == "FRESH_VERIFICATION_RETURNED"})
        if (record["kind"] == "FRESH_VERIFICATION_RETURNED" and result.protocol_id == problem.full.protocol_id
                and result.fresh and score.feasible and when <= total):
            full_passes.append((when, result))
    if counters["fresh_evaluation_count"] != snapshot["fresh_evaluation_count"]:
        raise ContractError("benchmark fresh-evaluation counter disagrees with recorded completed results")
    if context.mode == "BASIC_GA" and snapshot["review_count"]:
        raise ContractError("Basic GA comparison mode must not run model reviews or silently become ADO")
    qualified = [when for when, result in full_passes
                 if evidence_kind == "QUALIFIED_PNGF" and result.evidence_kind == "QUALIFIED_PNGF" and result.qualified]
    if snapshot["status"] == RunStatus.VERIFIED_SUCCESS.value and not qualified:
        raise ContractError("benchmark verified success has no bound fresh qualified full-grid receipt")
    generator = snapshot.get("generator_state") or {}
    diagnostics = generator.get("statistics", generator.get("diagnostics", {}))
    return {"schema_version": "ado.benchmark-trial.v1", "mode": context.mode, "seed": context.seed,
            "status": snapshot["status"], "evidence_kind": evidence_kind,
            "preparation_elapsed_seconds": preparation_seconds, "active_elapsed_seconds": elapsed,
            "wall_elapsed_seconds": wall_seconds,
            "active_overrun_seconds": max(0.0, elapsed - total),
            "model_calls": snapshot["review_count"], "model_review_elapsed_seconds": agent_seconds,
            **counters, "distinct_evaluated_geometry_count": len(evaluated_identities),
            "duplicate_proposal_count": diagnostics.get("duplicates"),
            "invalid_proposal_count": diagnostics.get("invalid_geometry"),
            "proposal_count_note": "Null means the selected generator did not expose that diagnostic.",
            "best_progress_by_protocol": traces,
            "first_verified_success_seconds": min(qualified) if qualified and snapshot["status"] == RunStatus.VERIFIED_SUCCESS.value else None,
            "first_synthetic_full_pass_seconds": min(when for when, _ in full_passes) if full_passes and evidence_kind == "SYNTHETIC_TEST_ONLY" else None,
            "generator_diagnostics": primitive(diagnostics),
            "worker_utilization": None, "worker_utilization_note": "No worker utilization receipt was supplied.",
            "binding": context.binding(), "checkpoint": snapshot,
            "limitations": ["Preparation is timed separately; active time includes recorded inference and communication.",
                            "Coarse and full score traces remain separate and cannot be compared as one fitness cohort.",
                            "Controller observations are not independent numerical or physical qualification."]}


def run_comparison(*, problem: ProblemSpec, config: ResolvedRunConfig,
                   initial_candidate: Candidate, physical_contract: Mapping[str, Any],
                   bank_contract: Mapping[str, Any], factories: Mapping[str, Callable[[TrialContext], BoundController]],
                   seeds: tuple[int, ...] | None = None, multiple_seeds_authorized: bool = False,
                   max_advances: int = 100000, clock=time.monotonic,
                   trial_sink: Callable[[Mapping[str, Any]], None] | None = None):
    """Execute explicit paired factories; no jobs run merely by importing this module.

    A factory must return an untouched controller bound to the supplied exact
    context. BASIC_GA is an explicitly selected adapter, never an ADO recovery
    fallback. Multiple-seed campaigns require separate affirmative authorization.
    """
    if set(factories) != set(MODES) or any(not callable(factories[mode]) for mode in MODES):
        raise ContractError("explicit BASIC_GA and ADO controller factories are required")
    if not isinstance(problem, ProblemSpec) or not isinstance(config, ResolvedRunConfig) or not isinstance(initial_candidate, Candidate):
        raise ContractError("typed frozen problem/configuration/initial candidate required")
    if not isinstance(physical_contract, Mapping) or not physical_contract or not isinstance(bank_contract, Mapping) or not bank_contract:
        raise ContractError("complete recorded physical and bank contracts are required")
    if any(not isinstance(bank_contract.get(key), str) or not bank_contract[key]
           for key in ("bank_revision", "numerical_revision")):
        raise ContractError("bank and numerical revisions are required alongside the complete bank contract")
    if type(multiple_seeds_authorized) is not bool or type(max_advances) is not int or not 1 <= max_advances <= 1000000:
        raise ContractError("invalid campaign authorization or step bound")
    selected = (config.master_seed,) if seeds is None else seeds
    if (type(selected) is not tuple or not 1 <= len(selected) <= 32
            or any(type(seed) is not int or not 0 <= seed <= 2**32-1 for seed in selected)
            or len(set(selected)) != len(selected)):
        raise ContractError("one to 32 distinct explicit unsigned integer seeds required")
    if len(selected) > 1 and not multiple_seeds_authorized:
        raise ContractError("MULTIPLE_SEED_CAMPAIGN_APPROVAL_REQUIRED")
    physical = primitive(dict(physical_contract))
    bank = primitive(dict(bank_contract))
    trials = []
    for seed in selected:
        seeded = replace(config, master_seed=seed)
        for mode in MODES:
            context = TrialContext(mode, seed, problem, seeded, initial_candidate, copy.deepcopy(physical), copy.deepcopy(bank))
            expected = canonical(context.binding())
            bound = factories[mode](context)
            if not isinstance(bound, BoundController) or canonical(bound.binding) != expected or canonical(context.binding()) != expected:
                raise ContractError("benchmark factory changed frozen mode, seed, geometry, bank or problem binding")
            controller = bound.controller
            if (canonical(controller.problem) != canonical(problem) or canonical(controller.config) != canonical(seeded)
                    or canonical(controller.initial_candidate) != canonical(initial_candidate)
                    or controller.status != RunStatus.CREATED):
                raise ContractError("benchmark controller differs from its exact supplied trial binding")
            start = clock()
            controller.start()
            preparation_seconds = clock() - start
            advances = 0
            while controller.status == RunStatus.RUNNING and advances < max_advances:
                controller.advance(); advances += 1
            if controller.status == RunStatus.RUNNING:
                controller.cancel(reason="Explicit comparison harness step bound reached")
                controller.advance()
            snapshot = controller.snapshot()
            summary = _summary(snapshot, context, preparation_seconds, clock() - start)
            summary["advance_count"] = advances
            if trial_sink is not None:
                trial_sink(copy.deepcopy(summary))
            trials.append(summary)
    kinds = {trial["evidence_kind"] for trial in trials}
    if len(kinds) != 1:
        raise ContractError("paired comparison cannot mix synthetic, qualified and unqualified evidence")
    return {"schema_version": "ado.comparison.v1", "evidence_kind": next(iter(kinds)),
            "modes": list(MODES), "seeds": list(selected), "problem": primitive(problem),
            "physical_contract": physical, "bank_contract": bank, "trials": trials,
            "claim": "Recorded paired observations only; no speedup or antenna qualification is established.",
            "scientific_validation": False}
