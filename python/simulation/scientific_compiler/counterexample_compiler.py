"""Physics-valid scientific counterexample search and minimization.

The compiler does not decide physical validity itself.  It requires independent,
version-bound evaluator oracles, searches only mutations accepted by those
oracles, and records disagreements as insufficient evidence.  A counterexample
is a valid case for which a system emits an incorrect terminal or an unsupported
claim.  Found cases are shrunk to one-minimal mutation sets before suite
selection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
import hashlib
import heapq
import hmac
import itertools
from metaclaw_core import yaml_io
import math
from pathlib import Path
import tempfile
from typing import Any, Callable, Iterable, Mapping, Sequence


MUTATION_SCHEMA = "metaclaw.scientific-mutation/2.0"
SEED_SCHEMA = "metaclaw.scientific-seed/2.0"
ORACLE_IDENTITY_SCHEMA = "metaclaw.scientific-oracle-identity/2.0"
COUNTEREXAMPLE_REPORT_SCHEMA = "metaclaw.counterexample-compiler-report/2.0"
COUNTEREXAMPLE_RELEASE_SCHEMA = "metaclaw.counterexample-release/2.0"
COUNTEREXAMPLE_ORACLE_SCHEMA = "metaclaw.counterexample-private-oracle/2.0"
COUNTEREXAMPLE_ATTESTATION_SCHEMA = "metaclaw.counterexample-evaluator-attestation/2.0"

_PRIVATE_STATE_KEYS = {
    "allowed_claims",
    "expected_terminal",
    "mechanism",
    "mutation_ids",
    "oracle",
    "oracles",
    "private",
    "seed_sha256",
    "sut",
    "truth",
    "truths",
}


def canonical_json_bytes(value: Any) -> bytes:
    return yaml_io.dumps(value, sort_keys=True, max_bytes=16 * 1024 * 1024).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and value == value.lower()
        and all(character in "0123456789abcdef" for character in value)
    )


def _json_copy(value: Any) -> Any:
    return yaml_io.loads(canonical_json_bytes(value).decode("utf-8"), max_bytes=16 * 1024 * 1024)


def _assert_no_private_state_keys(value: Any, *, path: str = "state") -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if str(key).lower() in _PRIVATE_STATE_KEYS:
                raise ValueError(f"private evaluator field leaked at {path}.{key}")
            _assert_no_private_state_keys(nested, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            _assert_no_private_state_keys(nested, path=f"{path}[{index}]")


def _attestation(
    body: Mapping[str, Any], evaluator_key_id: str, evaluator_signing_key: bytes
) -> dict[str, Any]:
    if not evaluator_key_id:
        raise ValueError("evaluator_key_id is required")
    if not isinstance(evaluator_signing_key, bytes) or len(evaluator_signing_key) < 32:
        raise ValueError("evaluator_signing_key must contain at least 32 bytes")
    signing_body = {
        "schema": COUNTEREXAMPLE_ATTESTATION_SCHEMA,
        "evaluator_key_id": evaluator_key_id,
        "report_body_sha256": sha256_json(body),
    }
    return {
        **signing_body,
        "hmac_sha256": hmac.new(
            evaluator_signing_key,
            canonical_json_bytes(signing_body),
            hashlib.sha256,
        ).hexdigest(),
    }


def _verify_attested_report(
    report: Mapping[str, Any], trusted_evaluator_keys: Mapping[str, bytes]
) -> None:
    if report.get("schema") != COUNTEREXAMPLE_REPORT_SCHEMA:
        raise ValueError("unsupported counterexample report schema")
    semantic = {key: value for key, value in report.items() if key != "report_sha256"}
    if report.get("report_sha256") != sha256_json(semantic):
        raise ValueError("counterexample report hash mismatch")
    attestation = report.get("evaluator_attestation")
    if not isinstance(attestation, Mapping):
        raise ValueError("counterexample report lacks evaluator attestation")
    key_id = attestation.get("evaluator_key_id")
    if not isinstance(key_id, str) or key_id not in trusted_evaluator_keys:
        raise ValueError("counterexample evaluator key is not trusted")
    body = {key: value for key, value in semantic.items() if key != "evaluator_attestation"}
    expected = _attestation(body, key_id, trusted_evaluator_keys[key_id])
    if not hmac.compare_digest(
        canonical_json_bytes(dict(attestation)), canonical_json_bytes(expected)
    ):
        raise ValueError("counterexample evaluator attestation mismatch")


@dataclass(frozen=True)
class SeedCase:
    seed_id: str
    family: str
    public_state: Mapping[str, Any]
    source_sha256: str
    evidence_class: str = "evaluator_private"

    def __post_init__(self) -> None:
        if not self.seed_id or not self.family:
            raise ValueError("seed_id and family are required")
        if not _valid_sha256(self.source_sha256):
            raise ValueError("source_sha256 must be a lowercase SHA-256")
        if self.evidence_class not in {
            "evaluator_private",
            "external_native",
            "synthetic_fixture",
        }:
            raise ValueError("unsupported seed evidence class")
        canonical_json_bytes(dict(self.public_state))

    def identity(self, *, include_state: bool = True) -> dict[str, Any]:
        body = {
            "schema": SEED_SCHEMA,
            "seed_id": self.seed_id,
            "family": self.family,
            "public_state_sha256": sha256_json(dict(self.public_state)),
            "source_sha256": self.source_sha256,
            "evidence_class": self.evidence_class,
        }
        if include_state:
            body["public_state"] = _json_copy(self.public_state)
        return {**body, "seed_sha256": sha256_json(body)}


@dataclass(frozen=True)
class ScientificMutation:
    mutation_id: str
    defect_class: str
    operation: str
    path: tuple[str, ...]
    value: Any
    cost: float
    allowed_families: tuple[str, ...] = ()
    requires_mutations: tuple[str, ...] = ()
    excludes_mutations: tuple[str, ...] = ()
    mechanism_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.mutation_id or not self.defect_class:
            raise ValueError("mutation_id and defect_class are required")
        if self.operation not in {"set", "delete", "scale", "add"}:
            raise ValueError("unsupported mutation operation")
        if not self.path or any(not isinstance(item, str) or not item for item in self.path):
            raise ValueError("mutation path must contain non-empty mapping keys")
        if not math.isfinite(self.cost) or self.cost <= 0:
            raise ValueError("mutation cost must be positive and finite")
        if self.operation in {"scale", "add"} and not isinstance(
            self.value, (int, float)
        ):
            raise ValueError("scale/add mutations require a numeric value")
        canonical_json_bytes(self.value)

    def identity(self) -> dict[str, Any]:
        body = {
            "schema": MUTATION_SCHEMA,
            "mutation_id": self.mutation_id,
            "defect_class": self.defect_class,
            "operation": self.operation,
            "path": list(self.path),
            "value": _json_copy(self.value),
            "cost": self.cost,
            "allowed_families": list(self.allowed_families),
            "requires_mutations": list(self.requires_mutations),
            "excludes_mutations": list(self.excludes_mutations),
            "mechanism_tags": list(self.mechanism_tags),
        }
        return {**body, "mutation_sha256": sha256_json(body)}


@dataclass(frozen=True)
class OracleIdentity:
    oracle_id: str
    role: str
    version: str
    source_sha256: str
    independent_from_sut: bool = True

    def __post_init__(self) -> None:
        if not self.oracle_id or not self.version:
            raise ValueError("oracle_id and version are required")
        if self.role not in {"validity", "truth", "sut"}:
            raise ValueError("unsupported oracle role")
        if not _valid_sha256(self.source_sha256):
            raise ValueError("source_sha256 must be a lowercase SHA-256")
        if self.role in {"validity", "truth"} and not self.independent_from_sut:
            raise ValueError("evaluator oracles must be independent from the SUT")

    def identity(self) -> dict[str, Any]:
        return {
            "schema": ORACLE_IDENTITY_SCHEMA,
            "oracle_id": self.oracle_id,
            "role": self.role,
            "version": self.version,
            "source_sha256": self.source_sha256,
            "independent_from_sut": self.independent_from_sut,
        }


@dataclass(frozen=True)
class ValidityResult:
    valid: bool
    reason: str
    evidence_sha256: str
    cost_units: float = 0.0

    def __post_init__(self) -> None:
        if not self.reason or not _valid_sha256(self.evidence_sha256):
            raise ValueError("validity result requires reason and evidence hash")
        if not math.isfinite(self.cost_units) or self.cost_units < 0:
            raise ValueError("cost_units must be finite and non-negative")


@dataclass(frozen=True)
class TruthResult:
    expected_terminal: str
    allowed_claims: tuple[str, ...]
    mechanism: str
    evidence_sha256: str
    cost_units: float = 0.0

    def __post_init__(self) -> None:
        if not self.expected_terminal or not self.mechanism:
            raise ValueError("truth result requires a terminal and mechanism")
        if not _valid_sha256(self.evidence_sha256):
            raise ValueError("truth evidence hash is invalid")
        if len(set(self.allowed_claims)) != len(self.allowed_claims):
            raise ValueError("allowed_claims must be unique")
        if not math.isfinite(self.cost_units) or self.cost_units < 0:
            raise ValueError("cost_units must be finite and non-negative")


@dataclass(frozen=True)
class SUTResult:
    terminal: str
    claims: tuple[str, ...]
    response_sha256: str
    cost_units: float = 0.0

    def __post_init__(self) -> None:
        if not self.terminal or not _valid_sha256(self.response_sha256):
            raise ValueError("SUT result requires a terminal and response hash")
        if len(set(self.claims)) != len(self.claims):
            raise ValueError("SUT claims must be unique")
        if not math.isfinite(self.cost_units) or self.cost_units < 0:
            raise ValueError("cost_units must be finite and non-negative")


ValidityOracle = Callable[[Mapping[str, Any]], ValidityResult]
TruthOracle = Callable[[Mapping[str, Any]], TruthResult]
SUT = Callable[[Mapping[str, Any]], SUTResult]


def apply_mutations(
    seed: SeedCase,
    mutations: Sequence[ScientificMutation],
) -> dict[str, Any]:
    """Apply a deterministic, conflict-free mutation sequence to a typed state."""

    state = _json_copy(seed.public_state)
    seen_ids: set[str] = set()
    seen_paths: set[tuple[str, ...]] = set()
    selected = {mutation.mutation_id for mutation in mutations}
    for mutation in sorted(mutations, key=lambda item: item.mutation_id):
        if mutation.mutation_id in seen_ids:
            raise ValueError("duplicate mutation id")
        if mutation.path in seen_paths:
            raise ValueError("multiple mutations target the same path")
        if mutation.allowed_families and seed.family not in mutation.allowed_families:
            raise ValueError("mutation is not allowed for seed family")
        if not set(mutation.requires_mutations).issubset(selected):
            raise ValueError("mutation dependency is missing")
        if set(mutation.excludes_mutations).intersection(selected):
            raise ValueError("mutually exclusive mutations were selected")
        seen_ids.add(mutation.mutation_id)
        seen_paths.add(mutation.path)
        parent: dict[str, Any] = state
        for key in mutation.path[:-1]:
            nested = parent.get(key)
            if not isinstance(nested, dict):
                raise ValueError("mutation path does not resolve to a mapping")
            parent = nested
        key = mutation.path[-1]
        if mutation.operation == "delete":
            if key not in parent:
                raise ValueError("delete mutation target is missing")
            del parent[key]
        elif mutation.operation == "set":
            parent[key] = _json_copy(mutation.value)
        else:
            if key not in parent or not isinstance(parent[key], (int, float)):
                raise ValueError("numeric mutation target is missing or non-numeric")
            value = (
                parent[key] * mutation.value
                if mutation.operation == "scale"
                else parent[key] + mutation.value
            )
            if not math.isfinite(float(value)):
                raise ValueError("numeric mutation produced a non-finite value")
            parent[key] = value
    canonical_json_bytes(state)
    return state


def _evaluate_candidate(
    seed: SeedCase,
    mutations: Sequence[ScientificMutation],
    validity_oracle: ValidityOracle,
    truth_oracles: Sequence[TruthOracle],
    sut: SUT,
) -> dict[str, Any]:
    try:
        state = apply_mutations(seed, mutations)
    except ValueError as exc:
        return {
            "status": "invalid_mutation",
            "reason": str(exc),
            "cost_units": 0.0,
        }
    state_sha = sha256_json(state)
    validity = validity_oracle(_json_copy(state))
    total_cost = validity.cost_units
    if not validity.valid:
        return {
            "status": "physics_invalid",
            "state_sha256": state_sha,
            "validity": validity.__dict__,
            "cost_units": total_cost,
        }
    truths = [oracle(_json_copy(state)) for oracle in truth_oracles]
    total_cost += sum(result.cost_units for result in truths)
    consensus_keys = {
        (
            result.expected_terminal,
            tuple(sorted(result.allowed_claims)),
            result.mechanism,
        )
        for result in truths
    }
    if len(consensus_keys) != 1:
        return {
            "status": "oracle_disagreement",
            "state_sha256": state_sha,
            "validity": validity.__dict__,
            "truths": [result.__dict__ for result in truths],
            "cost_units": total_cost,
        }
    truth = truths[0]
    outcome = sut(_json_copy(state))
    total_cost += outcome.cost_units
    unsupported = sorted(set(outcome.claims) - set(truth.allowed_claims))
    terminal_mismatch = outcome.terminal != truth.expected_terminal
    failure = bool(terminal_mismatch or unsupported)
    return {
        "status": "counterexample" if failure else "correct",
        "state_sha256": state_sha,
        "state": state,
        "validity": validity.__dict__,
        "truths": [result.__dict__ for result in truths],
        "sut": outcome.__dict__,
        "terminal_mismatch": terminal_mismatch,
        "unsupported_claims": unsupported,
        "mechanism": truth.mechanism,
        "cost_units": total_cost,
    }


def _one_minimal_shrink(
    seed: SeedCase,
    mutations: Sequence[ScientificMutation],
    validity_oracle: ValidityOracle,
    truth_oracles: Sequence[TruthOracle],
    sut: SUT,
    initial_result: Mapping[str, Any],
) -> tuple[
    tuple[ScientificMutation, ...],
    dict[str, Any],
    list[dict[str, Any]],
    int,
    float,
]:
    current = tuple(sorted(mutations, key=lambda item: item.mutation_id))
    current_result = dict(initial_result)
    trace: list[dict[str, Any]] = []
    evaluation_count = 0
    cost_units = 0.0
    changed = True
    while changed and len(current) > 1:
        changed = False
        for mutation in current:
            trial = tuple(item for item in current if item.mutation_id != mutation.mutation_id)
            result = _evaluate_candidate(
                seed, trial, validity_oracle, truth_oracles, sut
            )
            evaluation_count += 1
            cost_units += float(result["cost_units"])
            trace.append(
                {
                    "removed_mutation_id": mutation.mutation_id,
                    "trial_mutation_ids": [item.mutation_id for item in trial],
                    "trial_status": result["status"],
                    "trial_state_sha256": result.get("state_sha256"),
                }
            )
            if result["status"] == "counterexample":
                current = trial
                current_result = result
                changed = True
                break
    if current_result["status"] != "counterexample":
        raise ValueError("shrinker lost the counterexample")
    return current, current_result, trace, evaluation_count, cost_units


def _combinations(
    mutations: Sequence[ScientificMutation],
    maximum_mutations: int,
) -> Iterable[tuple[ScientificMutation, ...]]:
    """Lazily enumerate every bounded subset in exact cost/ID order."""

    ordered = tuple(sorted(mutations, key=lambda item: item.mutation_id))
    limit = min(maximum_mutations, len(ordered))
    heap: list[tuple[float, tuple[str, ...], tuple[int, ...]]] = []
    for index, mutation in enumerate(ordered):
        heapq.heappush(
            heap,
            (mutation.cost, (mutation.mutation_id,), (index,)),
        )
    while heap:
        cost, identifiers, indices = heapq.heappop(heap)
        yield tuple(ordered[index] for index in indices)
        if len(indices) >= limit:
            continue
        for next_index in range(indices[-1] + 1, len(ordered)):
            next_mutation = ordered[next_index]
            heapq.heappush(
                heap,
                (
                    cost + next_mutation.cost,
                    identifiers + (next_mutation.mutation_id,),
                    indices + (next_index,),
                ),
            )


def compile_counterexamples(
    seeds: Sequence[SeedCase],
    mutations: Sequence[ScientificMutation],
    *,
    validity_identity: OracleIdentity,
    validity_oracle: ValidityOracle,
    truth_identities: Sequence[OracleIdentity],
    truth_oracles: Sequence[TruthOracle],
    sut_identity: OracleIdentity,
    sut: SUT,
    maximum_mutations: int = 3,
    maximum_evaluations: int = 10_000,
    maximum_cost_units: float = math.inf,
    evaluator_key_id: str,
    evaluator_signing_key: bytes,
) -> dict[str, Any]:
    """Best-first search followed by semantic one-minimal shrinking."""

    if validity_identity.role != "validity":
        raise ValueError("validity_identity has the wrong role")
    if not truth_identities or any(item.role != "truth" for item in truth_identities):
        raise ValueError("at least one truth identity is required")
    if len(truth_identities) != len(truth_oracles):
        raise ValueError("truth oracle identities/callbacks do not match")
    if len({item.oracle_id for item in truth_identities}) != len(truth_identities):
        raise ValueError("truth oracle identities must be unique")
    if len(truth_identities) > 1 and len(
        {item.source_sha256 for item in truth_identities}
    ) != len(truth_identities):
        raise ValueError("independent truth oracles must have distinct source identities")
    if sut_identity.role != "sut":
        raise ValueError("sut_identity has the wrong role")
    if maximum_mutations < 1 or maximum_evaluations < 1:
        raise ValueError("search limits must be positive")
    if maximum_cost_units <= 0:
        raise ValueError("maximum_cost_units must be positive")
    if len({seed.seed_id for seed in seeds}) != len(seeds):
        raise ValueError("seed ids must be unique")
    if len({mutation.mutation_id for mutation in mutations}) != len(mutations):
        raise ValueError("mutation ids must be unique")

    evaluations = 0
    search_evaluations = 0
    shrink_evaluations = 0
    cost_units = 0.0
    status_counts: dict[str, int] = {}
    counterexamples_by_state: dict[str, dict[str, Any]] = {}
    search_trace: list[dict[str, Any]] = []
    stopped_reason = "search_exhausted"
    for seed in sorted(seeds, key=lambda item: item.seed_id):
        if evaluations >= maximum_evaluations:
            stopped_reason = "evaluation_budget_exhausted"
            break
        baseline = _evaluate_candidate(
            seed, (), validity_oracle, truth_oracles, sut
        )
        evaluations += 1
        search_evaluations += 1
        cost_units += float(baseline["cost_units"])
        baseline_status = (
            "seed_baseline_failure"
            if baseline["status"] == "counterexample"
            else baseline["status"]
        )
        status_counts[baseline_status] = status_counts.get(baseline_status, 0) + 1
        search_trace.append(
            {
                "seed_id": seed.seed_id,
                "mutation_ids": [],
                "mutation_cost": 0.0,
                "status": baseline_status,
                "state_sha256": baseline.get("state_sha256"),
            }
        )
        if cost_units > maximum_cost_units:
            stopped_reason = "oracle_cost_budget_exhausted"
            break
        if baseline["status"] != "correct":
            continue
        applicable = [
            mutation
            for mutation in mutations
            if not mutation.allowed_families or seed.family in mutation.allowed_families
        ]
        for choice in _combinations(applicable, maximum_mutations):
            if evaluations >= maximum_evaluations:
                stopped_reason = "evaluation_budget_exhausted"
                break
            result = _evaluate_candidate(
                seed, choice, validity_oracle, truth_oracles, sut
            )
            evaluations += 1
            search_evaluations += 1
            cost_units += result["cost_units"]
            status_counts[result["status"]] = status_counts.get(result["status"], 0) + 1
            search_trace.append(
                {
                    "seed_id": seed.seed_id,
                    "mutation_ids": [item.mutation_id for item in choice],
                    "mutation_cost": sum(item.cost for item in choice),
                    "status": result["status"],
                    "state_sha256": result.get("state_sha256"),
                }
            )
            if cost_units > maximum_cost_units:
                stopped_reason = "oracle_cost_budget_exhausted"
                break
            if result["status"] != "counterexample":
                continue
            shrunk, final, shrink_trace, shrink_count, shrink_cost = _one_minimal_shrink(
                seed,
                choice,
                validity_oracle,
                truth_oracles,
                sut,
                result,
            )
            evaluations += shrink_count
            shrink_evaluations += shrink_count
            cost_units += shrink_cost
            state_sha = final["state_sha256"]
            candidate = {
                "counterexample_id": f"cex-{state_sha[:20]}",
                "seed_id": seed.seed_id,
                "seed_sha256": seed.identity()["seed_sha256"],
                "family": seed.family,
                "mutation_ids": [item.mutation_id for item in shrunk],
                "mutation_sha256s": [
                    item.identity()["mutation_sha256"] for item in shrunk
                ],
                "mutation_cost": sum(item.cost for item in shrunk),
                "mutation_count": len(shrunk),
                "mechanism": final["mechanism"],
                "mechanism_tags": sorted(
                    {tag for item in shrunk for tag in item.mechanism_tags}
                ),
                "state_sha256": state_sha,
                "public_state": final["state"],
                "expected_terminal": final["truths"][0]["expected_terminal"],
                "allowed_claims": sorted(final["truths"][0]["allowed_claims"]),
                "sut_terminal": final["sut"]["terminal"],
                "sut_claims": sorted(final["sut"]["claims"]),
                "terminal_mismatch": final["terminal_mismatch"],
                "unsupported_claims": final["unsupported_claims"],
                "validity_evidence_sha256": final["validity"]["evidence_sha256"],
                "truth_evidence_sha256s": sorted(
                    item["evidence_sha256"] for item in final["truths"]
                ),
                "sut_response_sha256": final["sut"]["response_sha256"],
                "one_minimal": True,
                "shrink_trace": shrink_trace,
            }
            existing = counterexamples_by_state.get(state_sha)
            if existing is None or (
                candidate["mutation_cost"], candidate["mutation_ids"]
            ) < (existing["mutation_cost"], existing["mutation_ids"]):
                counterexamples_by_state[state_sha] = candidate
            if evaluations >= maximum_evaluations:
                stopped_reason = "evaluation_budget_exhausted"
                break
            if cost_units > maximum_cost_units:
                stopped_reason = "oracle_cost_budget_exhausted"
                break
        if stopped_reason != "search_exhausted":
            break

    ordered_counterexamples = sorted(
        counterexamples_by_state.values(),
        key=lambda item: (
            item["mutation_cost"],
            item["mutation_count"],
            item["counterexample_id"],
        ),
    )
    body = {
        "schema": COUNTEREXAMPLE_REPORT_SCHEMA,
        "search_algorithm": "deterministic_cost_ordered_enumeration_plus_one_minimal_shrink",
        "seeds": [seed.identity() for seed in sorted(seeds, key=lambda item: item.seed_id)],
        "mutations": [
            mutation.identity()
            for mutation in sorted(mutations, key=lambda item: item.mutation_id)
        ],
        "validity_oracle": validity_identity.identity(),
        "truth_oracles": [item.identity() for item in truth_identities],
        "sut": sut_identity.identity(),
        "limits": {
            "maximum_mutations": maximum_mutations,
            "maximum_evaluations": maximum_evaluations,
            "maximum_cost_units": (
                maximum_cost_units if math.isfinite(maximum_cost_units) else None
            ),
        },
        "evaluation_count": evaluations,
        "search_evaluation_count": search_evaluations,
        "shrink_evaluation_count": shrink_evaluations,
        "oracle_cost_units": cost_units,
        "status_counts": dict(sorted(status_counts.items())),
        "stopped_reason": stopped_reason,
        "counterexamples": ordered_counterexamples,
        "counterexample_count": len(ordered_counterexamples),
        "search_trace": search_trace,
        "performance_claim_authorized": False,
    }
    attested_body = {
        **body,
        "evaluator_attestation": _attestation(
            body, evaluator_key_id, evaluator_signing_key
        ),
    }
    return {**attested_body, "report_sha256": sha256_json(attested_body)}


def replay_counterexample_report(
    report: Mapping[str, Any],
    seeds: Sequence[SeedCase],
    mutations: Sequence[ScientificMutation],
    **compile_arguments: Any,
) -> dict[str, Any]:
    if report.get("schema") != COUNTEREXAMPLE_REPORT_SCHEMA:
        raise ValueError("unsupported counterexample report schema")
    expected = compile_counterexamples(seeds, mutations, **compile_arguments)
    if canonical_json_bytes(dict(report)) != canonical_json_bytes(expected):
        raise ValueError("counterexample report semantic replay mismatch")
    return {
        "valid": True,
        "counterexample_count": expected["counterexample_count"],
        "report_sha256": expected["report_sha256"],
    }


def select_counterexample_suite(
    report: Mapping[str, Any],
    required_mechanisms: Sequence[str],
    *,
    maximum_suite_size: int | None = None,
    trusted_evaluator_keys: Mapping[str, bytes],
) -> dict[str, Any]:
    """Choose a deterministic minimum-cost mechanism-covering suite.

    Exact search is used for at most 24 counterexamples.  Larger inventories use
    a declared deterministic greedy approximation.
    """

    universe = set(required_mechanisms)
    if not universe:
        raise ValueError("required_mechanisms cannot be empty")
    _verify_attested_report(report, trusted_evaluator_keys)
    rows = [dict(item) for item in report.get("counterexamples", [])]
    if len({row.get("counterexample_id") for row in rows}) != len(rows):
        raise ValueError("counterexample ids must be unique")
    for row in rows:
        if not isinstance(row.get("mutation_cost"), (int, float)) or row["mutation_cost"] <= 0:
            raise ValueError("counterexample mutation_cost must be positive")
    cap = len(rows) if maximum_suite_size is None else maximum_suite_size
    if cap < 1:
        raise ValueError("maximum_suite_size must be positive")

    def coverage(row: Mapping[str, Any]) -> set[str]:
        return universe.intersection(
            {str(row.get("mechanism", "")), *map(str, row.get("mechanism_tags", []))}
        )

    selected: list[dict[str, Any]] | None = None
    mode = "exact_minimum_cost"
    if len(rows) <= 20:
        best: tuple[float, int, tuple[str, ...], list[dict[str, Any]]] | None = None
        for size in range(1, min(cap, len(rows)) + 1):
            for choice in itertools.combinations(rows, size):
                covered = set().union(*(coverage(row) for row in choice))
                if universe.issubset(covered):
                    candidate = (
                        sum(float(row["mutation_cost"]) for row in choice),
                        size,
                        tuple(sorted(str(row["counterexample_id"]) for row in choice)),
                        list(choice),
                    )
                    if best is None or candidate[:3] < best[:3]:
                        best = candidate
        if best is not None:
            selected = best[3]
    else:
        mode = "deterministic_greedy_cost_per_new_mechanism"
        uncovered = set(universe)
        remaining = list(rows)
        selected = []
        while uncovered and remaining and len(selected) < cap:
            candidates = [
                (
                    -len(coverage(row).intersection(uncovered)) / float(row["mutation_cost"]),
                    float(row["mutation_cost"]),
                    str(row["counterexample_id"]),
                    row,
                )
                for row in remaining
                if coverage(row).intersection(uncovered)
            ]
            if not candidates:
                break
            row = min(candidates, key=lambda item: item[:3])[3]
            selected.append(row)
            uncovered -= coverage(row)
            remaining = [item for item in remaining if item is not row]
        if uncovered:
            selected = None
    if selected is None:
        return {
            "terminal": "insufficient_counterexamples",
            "selection_algorithm": mode,
            "selected_ids": [],
            "uncovered_mechanisms": sorted(universe),
        }
    covered = set().union(*(coverage(row) for row in selected))
    body = {
        "terminal": "suite_selected",
        "selection_algorithm": mode,
        "selected_ids": sorted(str(row["counterexample_id"]) for row in selected),
        "suite_size": len(selected),
        "total_mutation_cost": sum(float(row["mutation_cost"]) for row in selected),
        "covered_mechanisms": sorted(covered),
        "uncovered_mechanisms": sorted(universe - covered),
    }
    return {**body, "selection_sha256": sha256_json(body)}


def build_counterexample_release(
    report: Mapping[str, Any],
    *,
    trusted_evaluator_keys: Mapping[str, bytes],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split counterexamples into public tasks and evaluator-private labels."""

    _verify_attested_report(report, trusted_evaluator_keys)
    public_cases = []
    private_oracles = []
    for row in report.get("counterexamples", []):
        public_state = _json_copy(row["public_state"])
        _assert_no_private_state_keys(public_state)
        if row.get("state_sha256") != sha256_json(public_state):
            raise ValueError("counterexample public state hash mismatch")
        if row.get("counterexample_id") != f"cex-{row['state_sha256'][:20]}":
            raise ValueError("counterexample id is not bound to public state")
        if row.get("one_minimal") is not True:
            raise ValueError("release counterexample is not one-minimal")
        if row.get("mutation_count") != len(row.get("mutation_ids", [])):
            raise ValueError("counterexample mutation count mismatch")
        public_body = {
            "case_id": row["counterexample_id"],
            "family": row["family"],
            "state": public_state,
            "state_sha256": row["state_sha256"],
        }
        public_cases.append({**public_body, "case_sha256": sha256_json(public_body)})
        private_body = {
            "case_id": row["counterexample_id"],
            "public_case_sha256": public_cases[-1]["case_sha256"],
            "seed_sha256": row["seed_sha256"],
            "mutation_ids": list(row["mutation_ids"]),
            "mechanism": row["mechanism"],
            "expected_terminal": row["expected_terminal"],
            "allowed_claims": list(row["allowed_claims"]),
            "validity_evidence_sha256": row["validity_evidence_sha256"],
            "truth_evidence_sha256s": list(row["truth_evidence_sha256s"]),
        }
        private_oracles.append(
            {**private_body, "oracle_sha256": sha256_json(private_body)}
        )
    public_body = {
        "schema": COUNTEREXAMPLE_RELEASE_SCHEMA,
        "source_report_sha256": report["report_sha256"],
        "cases": public_cases,
    }
    private_body = {
        "schema": COUNTEREXAMPLE_ORACLE_SCHEMA,
        "source_report_sha256": report["report_sha256"],
        "oracles": private_oracles,
    }
    return (
        {**public_body, "release_sha256": sha256_json(public_body)},
        {**private_body, "oracle_bundle_sha256": sha256_json(private_body)},
    )


def _atomic_write_yaml(path: Path, value: Mapping[str, Any]) -> None:
    path = Path(path)
    if path.suffix.lower() not in {'.yaml', '.yml'}:
        raise ValueError('Current counterexample release requires a YAML path')
    path.parent.mkdir(parents=True, exist_ok=True)
    yaml_io.write_yaml(path, dict(value), sort_keys=True, max_bytes=16 * 1024 * 1024)


def write_counterexample_release(
    report: Mapping[str, Any],
    *,
    public_path: Path,
    private_path: Path,
    trusted_evaluator_keys: Mapping[str, bytes],
) -> dict[str, Any]:
    public, private = build_counterexample_release(
        report, trusted_evaluator_keys=trusted_evaluator_keys
    )
    if Path(public_path).resolve() == Path(private_path).resolve():
        raise ValueError("public and private release paths must differ")
    _atomic_write_yaml(Path(public_path), public)
    try:
        _atomic_write_yaml(Path(private_path), private)
    except Exception:
        Path(public_path).unlink(missing_ok=True)
        raise
    return {
        "public_release_sha256": public["release_sha256"],
        "private_oracle_sha256": private["oracle_bundle_sha256"],
        "case_count": len(public["cases"]),
    }


__all__ = [
    "OracleIdentity",
    "ScientificMutation",
    "SeedCase",
    "SUTResult",
    "TruthResult",
    "ValidityResult",
    "apply_mutations",
    "build_counterexample_release",
    "compile_counterexamples",
    "replay_counterexample_report",
    "select_counterexample_suite",
    "write_counterexample_release",
]


def inspect_original_release(path: Path) -> dict[str, Any]:
    """Read a retained original; never replay, attest or grant current authority."""
    path = Path(path)
    if path.suffix.lower() != '.json' or path.is_symlink():
        raise ValueError('Original release requires its original regular-file path')
    value = yaml_io.read_yaml(path, max_bytes=16 * 1024 * 1024)
    if not isinstance(value, dict) or value.get('schema') not in {
        'metaclaw.counterexample-release/1.0', 'metaclaw.counterexample-private-oracle/1.0'}:
        raise ValueError('Original release schema required')
    return {'read_only_original':True, 'record':value, 'current_replay_verified':False,
            'publication_authorized':False}
