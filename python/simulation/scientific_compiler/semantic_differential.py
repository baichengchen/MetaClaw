"""Deterministic semantic-conformance compiler for scientific lowerings.

The compiler treats solver translation as a proof-obligation problem.  A
lowering is equivalent only when every declared mapping is present and every
required physical witness has sample-level evidence.  Failed or contradictory
samples dominate; solver outputs are never averaged to manufacture agreement.

The module validates bounded typed records. Current generation2 uses canonical
YAML for replay binding; original signed records remain original evidence.
"""

from __future__ import annotations

from metaclaw_core import yaml_io
import hashlib
import hmac
import math
import re
from decimal import Decimal
from typing import Any, Dict, Iterable, Mapping, Sequence




def canonical_yaml(value: Any) -> str:
    return yaml_io.dumps(value, sort_keys=True, max_bytes=16 * 1024 * 1024)


def yaml_identity(value: Any) -> tuple[int, str]:
    body = canonical_yaml(value).encode('utf-8')
    return len(body), hashlib.sha256(body).hexdigest()


def _semantic_equal(left: Any, right: Any) -> bool:
    # Physical equality retains the former numeric comparison: 1 == 1.0,
    # signed zero is equal, and booleans are never numbers. Serialization is
    # deliberately not used to score evidence.
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is bool and type(right) is bool and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isfinite(left) and math.isfinite(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_semantic_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_semantic_equal(a,b) for a,b in zip(left,right))
    return type(left) is type(right) and left == right


CONTRACT_SCHEMA = "metaclaw.semantic-physical-contract/2.0"
LOWERING_SCHEMA = "metaclaw.semantic-lowering/2.0"
WITNESS_SCHEMA = "metaclaw.semantic-witness/2.0"
EVIDENCE_SCHEMA = "metaclaw.semantic-witness-evidence/2.0"
REFERENCE_COMMITMENT_SCHEMA = "metaclaw.semantic-reference-commitment/2.0"
EVALUATOR_ATTESTATION_SCHEMA = "metaclaw.semantic-evaluator-attestation/2.0"
SELECTION_SCHEMA = "metaclaw.semantic-witness-selection/2.0"
ACTIVE_ORDER_SCHEMA = "metaclaw.semantic-active-witness-order/2.0"
EVALUATION_SCHEMA = "metaclaw.semantic-obligation-evaluation/2.0"
COUNTEREXAMPLE_SCHEMA = "metaclaw.semantic-counterexample/2.0"
REPORT_SCHEMA = "metaclaw.semantic-differential-report/2.0"

TERMINALS = ("equivalent", "counterexample", "insufficient_evidence")
MAX_EXACT_CANDIDATES = 20

_INTENT_FIELDS = {
    "units",
    "constitutive_law",
    "boundary_source_law",
    "phasor_convention",
    "reference_plane",
    "normalization",
    "requested_observable",
    "validity_domain",
}
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


class SemanticDifferentialError(ValueError):
    """Raised when a semantic contract, evidence set, or replay fails closed."""


def validate_contract(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a versioned typed physical contract."""

    contract = _object(value, "contract")
    _fields(
        contract,
        {"schema", "contract_id", "intent", "obligations"},
        "contract",
    )
    if contract.get("schema") != CONTRACT_SCHEMA:
        _fail("contract schema is invalid")
    contract_id = _identifier(contract.get("contract_id"), "contract_id")
    intent = _object(contract.get("intent"), "contract intent")
    _fields(intent, _INTENT_FIELDS, "contract intent")
    if intent.get("phasor_convention") not in {"exp(+jwt)", "exp(-jwt)"}:
        _fail("contract phasor_convention is invalid")
    for name in _INTENT_FIELDS - {"phasor_convention"}:
        if not isinstance(intent.get(name), Mapping) or not intent[name]:
            _fail(f"contract intent field must be a non-empty object: {name}")

    raw_obligations = contract.get("obligations")
    if not isinstance(raw_obligations, list) or not raw_obligations:
        _fail("contract obligations must be a non-empty array")
    obligations: list[Dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_obligations:
        item = _object(raw, "contract obligation")
        _fields(
            item,
            {
                "obligation_id",
                "semantic",
                "critical",
                "expected",
                "mapping_comparator",
                "evidence_comparator",
                "witness_required",
            },
            "contract obligation",
        )
        obligation_id = _identifier(item.get("obligation_id"), "obligation_id")
        if obligation_id in seen:
            _fail(f"duplicate obligation_id: {obligation_id}")
        seen.add(obligation_id)
        semantic = str(item.get("semantic") or "")
        if semantic not in _INTENT_FIELDS:
            _fail(f"obligation semantic is invalid: {obligation_id}")
        if not isinstance(item.get("critical"), bool):
            _fail(f"obligation critical flag is invalid: {obligation_id}")
        if not isinstance(item.get("witness_required"), bool):
            _fail(f"obligation witness_required flag is invalid: {obligation_id}")
        obligations.append(
            {
                "obligation_id": obligation_id,
                "semantic": semantic,
                "critical": item["critical"],
                "expected": item.get("expected"),
                "mapping_comparator": _comparator(
                    item.get("mapping_comparator"),
                    f"mapping comparator for {obligation_id}",
                ),
                "evidence_comparator": _comparator(
                    item.get("evidence_comparator"),
                    f"evidence comparator for {obligation_id}",
                ),
                "witness_required": item["witness_required"],
            }
        )
    obligations.sort(key=lambda item: item["obligation_id"])
    return {
        "schema": CONTRACT_SCHEMA,
        "contract_id": contract_id,
        "intent": dict(intent),
        "obligations": obligations,
    }


def validate_lowering(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and normalize one solver lowering and its explicit claims."""

    lowering = _object(value, "lowering")
    _fields(
        lowering,
        {
            "schema",
            "lowering_id",
            "contract_id",
            "contract_sha256",
            "solver",
            "solver_version",
            "claims",
        },
        "lowering",
    )
    if lowering.get("schema") != LOWERING_SCHEMA:
        _fail("lowering schema is invalid")
    lowering_id = _identifier(lowering.get("lowering_id"), "lowering_id")
    contract_id = _identifier(lowering.get("contract_id"), "lowering contract_id")
    contract_sha256 = _sha256(lowering.get("contract_sha256"), "contract_sha256")
    solver = _nonempty(lowering.get("solver"), "lowering solver")
    solver_version = _nonempty(
        lowering.get("solver_version"), "lowering solver_version"
    )
    raw_claims = lowering.get("claims")
    if not isinstance(raw_claims, list):
        _fail("lowering claims must be an array")
    claims: list[Dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_claims:
        item = _object(raw, "lowering claim")
        _fields(item, {"obligation_id", "status", "actual"}, "lowering claim")
        obligation_id = _identifier(item.get("obligation_id"), "claim obligation_id")
        if obligation_id in seen:
            _fail(f"duplicate lowering claim: {obligation_id}")
        seen.add(obligation_id)
        status = item.get("status")
        if status not in {"discharged", "unsupported", "unresolved"}:
            _fail(f"lowering claim status is invalid: {obligation_id}")
        actual = item.get("actual")
        if status != "discharged" and actual is not None:
            _fail(
                f"non-discharged lowering claim cannot supply a default value: {obligation_id}"
            )
        claims.append(
            {
                "obligation_id": obligation_id,
                "status": status,
                "actual": actual,
            }
        )
    claims.sort(key=lambda item: item["obligation_id"])
    return {
        "schema": LOWERING_SCHEMA,
        "lowering_id": lowering_id,
        "contract_id": contract_id,
        "contract_sha256": contract_sha256,
        "solver": solver,
        "solver_version": solver_version,
        "claims": claims,
    }


def validate_witness(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and normalize one candidate physical witness."""

    witness = _object(value, "witness")
    _fields(
        witness,
        {
            "schema",
            "witness_id",
            "title",
            "cost",
            "covers",
            "detection_probabilities",
        },
        "witness",
    )
    if witness.get("schema") != WITNESS_SCHEMA:
        _fail("witness schema is invalid")
    witness_id = _identifier(witness.get("witness_id"), "witness_id")
    title = _nonempty(witness.get("title"), f"witness title: {witness_id}")
    cost = _positive_number(witness.get("cost"), f"witness cost: {witness_id}")
    raw_covers = witness.get("covers")
    if not isinstance(raw_covers, list) or not raw_covers:
        _fail(f"witness covers must be a non-empty array: {witness_id}")
    covers = sorted(
        _identifier(item, f"covered obligation in {witness_id}") for item in raw_covers
    )
    if len(covers) != len(set(covers)):
        _fail(f"witness contains duplicate covered obligations: {witness_id}")
    raw_probabilities = _object(
        witness.get("detection_probabilities"),
        f"witness detection probabilities: {witness_id}",
    )
    if set(raw_probabilities) != set(covers):
        _fail(f"witness detection probabilities must exactly match covers: {witness_id}")
    probabilities: Dict[str, float] = {}
    for obligation_id in covers:
        probability = _probability(
            raw_probabilities[obligation_id],
            f"detection probability {witness_id}/{obligation_id}",
        )
        if probability <= 0.0:
            _fail(
                f"covered obligation must have positive detection probability: "
                f"{witness_id}/{obligation_id}"
            )
        probabilities[obligation_id] = probability
    return {
        "schema": WITNESS_SCHEMA,
        "witness_id": witness_id,
        "title": title,
        "cost": cost,
        "covers": covers,
        "detection_probabilities": probabilities,
    }


def validate_evidence(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and normalize one native witness-evidence record."""

    evidence = _object(value, "evidence")
    _fields(
        evidence,
        {
            "schema",
            "evidence_id",
            "contract_id",
            "lowering_id",
            "witness_id",
            "execution_status",
            "results",
            "provenance",
            "reference_commitment",
        },
        "evidence",
    )
    if evidence.get("schema") != EVIDENCE_SCHEMA:
        _fail("evidence schema is invalid")
    evidence_id = _identifier(evidence.get("evidence_id"), "evidence_id")
    contract_id = _identifier(evidence.get("contract_id"), "evidence contract_id")
    lowering_id = _identifier(evidence.get("lowering_id"), "evidence lowering_id")
    witness_id = _identifier(evidence.get("witness_id"), "evidence witness_id")
    execution_status = evidence.get("execution_status")
    if execution_status not in {"completed", "failed"}:
        _fail(f"evidence execution_status is invalid: {evidence_id}")
    provenance = _object(evidence.get("provenance"), f"provenance: {evidence_id}")
    _fields(
        provenance,
        {"solver", "solver_version", "runtime_seconds", "artifact_sha256"},
        f"provenance: {evidence_id}",
    )
    normalized_provenance = {
        "solver": _nonempty(provenance.get("solver"), "evidence solver"),
        "solver_version": _nonempty(
            provenance.get("solver_version"), "evidence solver_version"
        ),
        "runtime_seconds": _nonnegative_number(
            provenance.get("runtime_seconds"), "evidence runtime_seconds"
        ),
        "artifact_sha256": _sha256(
            provenance.get("artifact_sha256"), "evidence artifact_sha256"
        ),
    }
    raw_results = evidence.get("results")
    if not isinstance(raw_results, list):
        _fail(f"evidence results must be an array: {evidence_id}")
    if execution_status == "failed" and raw_results:
        _fail(f"failed witness execution cannot contain results: {evidence_id}")
    if execution_status == "completed" and not raw_results:
        _fail(f"completed witness execution must contain results: {evidence_id}")
    results: list[Dict[str, Any]] = []
    result_ids: set[str] = set()
    for raw_result in raw_results:
        result = _object(raw_result, f"evidence result: {evidence_id}")
        _fields(result, {"obligation_id", "samples"}, "evidence result")
        obligation_id = _identifier(
            result.get("obligation_id"), "evidence result obligation_id"
        )
        if obligation_id in result_ids:
            _fail(f"duplicate evidence result: {evidence_id}/{obligation_id}")
        result_ids.add(obligation_id)
        raw_samples = result.get("samples")
        if not isinstance(raw_samples, list) or not raw_samples:
            _fail(f"evidence result samples must be non-empty: {evidence_id}/{obligation_id}")
        samples: list[Dict[str, Any]] = []
        sample_ids: set[str] = set()
        for raw_sample in raw_samples:
            sample = _object(raw_sample, "evidence sample")
            _fields(sample, {"sample_id", "reference", "observed"}, "evidence sample")
            sample_id = _identifier(sample.get("sample_id"), "sample_id")
            if sample_id in sample_ids:
                _fail(f"duplicate evidence sample: {evidence_id}/{sample_id}")
            sample_ids.add(sample_id)
            samples.append(
                {
                    "sample_id": sample_id,
                    "reference": sample.get("reference"),
                    "observed": sample.get("observed"),
                }
            )
        samples.sort(key=lambda item: item["sample_id"])
        results.append({"obligation_id": obligation_id, "samples": samples})
    results.sort(key=lambda item: item["obligation_id"])
    reference_commitment = _validate_reference_commitment(
        evidence.get("reference_commitment"), results, evidence_id
    )
    return {
        "schema": EVIDENCE_SCHEMA,
        "evidence_id": evidence_id,
        "contract_id": contract_id,
        "lowering_id": lowering_id,
        "witness_id": witness_id,
        "execution_status": execution_status,
        "results": results,
        "provenance": normalized_provenance,
        "reference_commitment": reference_commitment,
    }


def build_reference_commitment(
    contract: Mapping[str, Any],
    lowering_id: str,
    witness: Mapping[str, Any],
    results: Sequence[Mapping[str, Any]],
    *,
    evaluator_key_id: str | None = None,
    evaluator_key: bytes | None = None,
) -> Dict[str, Any]:
    """Bind evaluator reference samples to one contract and witness.

    An unkeyed commitment becomes authoritative only when its digest is pinned
    by the evaluator at compile/replay time.  Supplying ``evaluator_key`` adds
    an HMAC attestation that can instead be verified under a trusted key map.
    """

    normalized_contract = validate_contract(contract)
    normalized_witness = validate_witness(witness)
    normalized_lowering_id = _identifier(lowering_id, "reference lowering_id")
    references = _normalize_reference_projection(results)
    obligation_ids = {item["obligation_id"] for item in references}
    contract_obligation_ids = {
        item["obligation_id"] for item in normalized_contract["obligations"]
    }
    if not obligation_ids.issubset(contract_obligation_ids):
        _fail("reference commitment names obligations outside the contract")
    if not obligation_ids.issubset(set(normalized_witness["covers"])):
        _fail("reference commitment names obligations outside witness coverage")
    body = {
        "schema": REFERENCE_COMMITMENT_SCHEMA,
        "contract_id": normalized_contract["contract_id"],
        "contract_sha256": _digest(normalized_contract),
        "lowering_id": normalized_lowering_id,
        "witness_id": normalized_witness["witness_id"],
        "witness_sha256": _digest(normalized_witness),
        "references_sha256": _digest(references),
    }
    committed = {**body, "commitment_sha256": _digest(body)}
    if (evaluator_key_id is None) != (evaluator_key is None):
        _fail("evaluator_key_id and evaluator_key must be supplied together")
    attestation = None
    if evaluator_key is not None:
        key_id = _identifier(evaluator_key_id, "evaluator_key_id")
        key = _trusted_key(evaluator_key, f"evaluator key: {key_id}")
        attestation = {
            "schema": EVALUATOR_ATTESTATION_SCHEMA,
            "key_id": key_id,
            "hmac_sha256": _hmac_digest(key, committed),
        }
    return {**committed, "attestation": attestation}


def _validate_reference_commitment(
    value: Any,
    results: Sequence[Mapping[str, Any]],
    evidence_id: str,
) -> Dict[str, Any]:
    commitment = _object(value, f"reference commitment: {evidence_id}")
    _fields(
        commitment,
        {
            "schema",
            "contract_id",
            "contract_sha256",
            "lowering_id",
            "witness_id",
            "witness_sha256",
            "references_sha256",
            "commitment_sha256",
            "attestation",
        },
        f"reference commitment: {evidence_id}",
    )
    if commitment.get("schema") != REFERENCE_COMMITMENT_SCHEMA:
        _fail(f"reference commitment schema is invalid: {evidence_id}")
    body = {
        "schema": REFERENCE_COMMITMENT_SCHEMA,
        "contract_id": _identifier(
            commitment.get("contract_id"), "reference contract_id"
        ),
        "contract_sha256": _sha256(
            commitment.get("contract_sha256"), "reference contract_sha256"
        ),
        "lowering_id": _identifier(
            commitment.get("lowering_id"), "reference lowering_id"
        ),
        "witness_id": _identifier(
            commitment.get("witness_id"), "reference witness_id"
        ),
        "witness_sha256": _sha256(
            commitment.get("witness_sha256"), "reference witness_sha256"
        ),
        "references_sha256": _sha256(
            commitment.get("references_sha256"), "references_sha256"
        ),
    }
    commitment_sha256 = _sha256(
        commitment.get("commitment_sha256"), "reference commitment_sha256"
    )
    if commitment_sha256 != _digest(body):
        _fail(f"reference commitment hash mismatch: {evidence_id}")
    if body["references_sha256"] != _digest(_reference_projection(results)):
        _fail(f"reference sample commitment mismatch: {evidence_id}")
    raw_attestation = commitment.get("attestation")
    attestation = None
    if raw_attestation is not None:
        item = _object(raw_attestation, f"evaluator attestation: {evidence_id}")
        _fields(
            item,
            {"schema", "key_id", "hmac_sha256"},
            f"evaluator attestation: {evidence_id}",
        )
        if item.get("schema") != EVALUATOR_ATTESTATION_SCHEMA:
            _fail(f"evaluator attestation schema is invalid: {evidence_id}")
        attestation = {
            "schema": EVALUATOR_ATTESTATION_SCHEMA,
            "key_id": _identifier(item.get("key_id"), "evaluator key_id"),
            "hmac_sha256": _sha256(item.get("hmac_sha256"), "evaluator HMAC"),
        }
    return {**body, "commitment_sha256": commitment_sha256, "attestation": attestation}


def _normalize_reference_projection(
    results: Sequence[Mapping[str, Any]],
) -> list[Dict[str, Any]]:
    if not isinstance(results, Sequence) or isinstance(results, (str, bytes, bytearray)):
        _fail("reference results must be an array")
    normalized = yaml_io.loads(canonical_yaml(results), max_bytes=16 * 1024 * 1024)
    if not isinstance(normalized, list):
        _fail("reference results must be an array")
    seen_results: set[str] = set()
    projected: list[Dict[str, Any]] = []
    for raw_result in normalized:
        result = _object(raw_result, "reference result")
        _fields(result, {"obligation_id", "samples"}, "reference result")
        obligation_id = _identifier(
            result.get("obligation_id"), "reference obligation_id"
        )
        if obligation_id in seen_results:
            _fail(f"duplicate reference result: {obligation_id}")
        seen_results.add(obligation_id)
        samples = result.get("samples")
        if not isinstance(samples, list) or not samples:
            _fail(f"reference samples must be non-empty: {obligation_id}")
        seen_samples: set[str] = set()
        projected_samples: list[Dict[str, Any]] = []
        for raw_sample in samples:
            sample = _object(raw_sample, "reference sample")
            _fields(sample, {"sample_id", "reference", "observed"}, "reference sample")
            sample_id = _identifier(sample.get("sample_id"), "reference sample_id")
            if sample_id in seen_samples:
                _fail(f"duplicate reference sample: {obligation_id}/{sample_id}")
            seen_samples.add(sample_id)
            projected_samples.append(
                {"sample_id": sample_id, "reference": sample.get("reference")}
            )
        projected_samples.sort(key=lambda item: item["sample_id"])
        projected.append(
            {"obligation_id": obligation_id, "samples": projected_samples}
        )
    projected.sort(key=lambda item: item["obligation_id"])
    return projected


def _reference_projection(
    results: Sequence[Mapping[str, Any]],
) -> list[Dict[str, Any]]:
    return [
        {
            "obligation_id": result["obligation_id"],
            "samples": [
                {"sample_id": sample["sample_id"], "reference": sample["reference"]}
                for sample in result["samples"]
            ],
        }
        for result in results
    ]


def select_witness_set(
    obligation_ids: Sequence[str],
    candidates: Sequence[Mapping[str, Any]],
    *,
    exact_candidate_limit: int = 18,
) -> Dict[str, Any]:
    """Choose a deterministic minimum-cost cover, or a bounded greedy cover.

    Dynamic programming is exact when the reviewed candidate count is within
    ``exact_candidate_limit``.  Above that bound a deterministic cost-benefit
    greedy policy is used and the report names the fallback explicitly.
    """

    if (
        isinstance(exact_candidate_limit, bool)
        or not isinstance(exact_candidate_limit, int)
        or not 0 <= exact_candidate_limit <= MAX_EXACT_CANDIDATES
    ):
        _fail(
            f"exact_candidate_limit must be between 0 and {MAX_EXACT_CANDIDATES}"
        )
    targets = sorted({_identifier(item, "target obligation_id") for item in obligation_ids})
    normalized = _witness_library(candidates)
    target_set = set(targets)
    useful = [
        item for item in normalized if target_set.intersection(item["covers"])
    ]
    if len(normalized) <= exact_candidate_limit:
        algorithm = "exact_minimum_cost"
        selected = _exact_cover(targets, useful)
    else:
        algorithm = "deterministic_greedy"
        selected = _greedy_cover(targets, useful)
    covered = set().union(
        *(target_set.intersection(item["covers"]) for item in selected)
    ) if selected else set()
    uncovered = sorted(target_set - covered)
    total = sum((_decimal(item["cost"]) for item in selected), Decimal(0))
    return {
        "schema": SELECTION_SCHEMA,
        "algorithm": algorithm,
        "exact_candidate_limit": exact_candidate_limit,
        "candidate_count": len(normalized),
        "selected_witness_ids": [item["witness_id"] for item in selected],
        "total_cost": _decimal_number(total),
        "coverage_complete": not uncovered,
        "uncovered_obligation_ids": uncovered,
    }


def order_active_witnesses(
    obligation_ids: Sequence[str],
    candidates: Sequence[Mapping[str, Any]],
    *,
    defect_priors: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Order witnesses by all-pass-path information gain per unit cost."""

    targets = sorted({_identifier(item, "active obligation_id") for item in obligation_ids})
    normalized = _witness_library(candidates)
    if defect_priors is None:
        prior = 1.0 / (len(targets) + 1.0) if targets else 0.0
        residual = {item: prior for item in targets}
    else:
        raw_priors = _object(defect_priors, "defect_priors")
        if set(raw_priors) != set(targets):
            _fail("defect_priors must exactly match active obligation_ids")
        residual = {
            item: _probability(raw_priors[item], f"defect prior: {item}")
            for item in targets
        }
        if sum(residual.values()) > 1.0 + 1e-12:
            _fail("defect priors must sum to at most one")
    no_defect = max(0.0, 1.0 - sum(residual.values()))
    remaining = list(normalized)
    ordering: list[Dict[str, Any]] = []
    while remaining:
        scored = []
        for witness in remaining:
            probabilities = witness["detection_probabilities"]
            p_fail = sum(
                residual.get(obligation_id, 0.0) * probability
                for obligation_id, probability in probabilities.items()
            )
            conditional_noise = sum(
                residual.get(obligation_id, 0.0) * _binary_entropy(probability)
                for obligation_id, probability in probabilities.items()
            )
            gain = max(0.0, _binary_entropy(p_fail) - conditional_noise)
            ratio = gain / float(witness["cost"])
            scored.append((ratio, gain, p_fail, witness))
        ratio, gain, p_fail, chosen = min(
            scored,
            key=lambda item: (
                -_stable_float(item[0]),
                float(item[3]["cost"]),
                item[3]["witness_id"],
            ),
        )
        ordering.append(
            {
                "rank": len(ordering) + 1,
                "witness_id": chosen["witness_id"],
                "expected_information_gain_bits": _stable_float(gain),
                "information_gain_per_cost": _stable_float(ratio),
                "predicted_failure_probability": _stable_float(p_fail),
            }
        )
        remaining = [
            item for item in remaining if item["witness_id"] != chosen["witness_id"]
        ]
        denominator = 1.0 - p_fail
        if denominator <= 1e-15:
            residual = {item: 0.0 for item in residual}
            no_defect = 1.0
        else:
            residual = {
                obligation_id: residual_probability
                * (1.0 - chosen["detection_probabilities"].get(obligation_id, 0.0))
                / denominator
                for obligation_id, residual_probability in residual.items()
            }
            no_defect /= denominator
    return {
        "schema": ACTIVE_ORDER_SCHEMA,
        "policy": "expected_information_gain_per_cost_all_pass_path",
        "prior_no_defect_probability": _stable_float(
            max(0.0, 1.0 - sum(
                (_probability(defect_priors[item], f"defect prior: {item}") for item in targets),
                0.0,
            )) if defect_priors is not None else (1.0 / (len(targets) + 1.0) if targets else 1.0)
        ),
        "ordering": ordering,
    }


def compile_semantic_differential(
    contract: Mapping[str, Any],
    lowering: Mapping[str, Any],
    witnesses: Sequence[Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
    *,
    exact_candidate_limit: int = 18,
    defect_priors: Mapping[str, Any] | None = None,
    trusted_reference_commitments: Sequence[str] | None = None,
    trusted_evaluator_keys: Mapping[str, bytes] | None = None,
) -> Dict[str, Any]:
    """Compile a fail-closed semantic decision from structurally valid inputs.

    Reference values are authoritative only when their commitment is explicitly
    pinned by the caller or HMAC-attested under a caller-supplied evaluator key.
    Structural validity alone never promotes evidence to trusted evidence.
    """

    normalized_contract = validate_contract(contract)
    normalized_lowering = validate_lowering(lowering)
    normalized_witnesses = _witness_library(witnesses)
    normalized_evidence = _evidence_set(evidence)
    contract_hash = _digest(normalized_contract)
    if normalized_lowering["contract_id"] != normalized_contract["contract_id"]:
        _fail("lowering contract_id does not match contract")
    if normalized_lowering["contract_sha256"] != contract_hash:
        _fail("lowering contract_sha256 does not match contract")

    obligations = {
        item["obligation_id"]: item for item in normalized_contract["obligations"]
    }
    unknown_claims = {
        item["obligation_id"] for item in normalized_lowering["claims"]
    } - set(obligations)
    if unknown_claims:
        _fail(f"lowering claims unknown obligations: {sorted(unknown_claims)}")
    witness_by_id = {item["witness_id"]: item for item in normalized_witnesses}
    for witness in normalized_witnesses:
        unknown = set(witness["covers"]) - set(obligations)
        if unknown:
            _fail(
                f"witness covers unknown obligations: {witness['witness_id']}:{sorted(unknown)}"
            )
    for item in normalized_evidence:
        if item["contract_id"] != normalized_contract["contract_id"]:
            _fail(f"evidence contract_id mismatch: {item['evidence_id']}")
        if item["lowering_id"] != normalized_lowering["lowering_id"]:
            _fail(f"evidence lowering_id mismatch: {item['evidence_id']}")
        witness = witness_by_id.get(item["witness_id"])
        if witness is None:
            _fail(f"evidence names unknown witness: {item['evidence_id']}")
        commitment = item["reference_commitment"]
        if commitment["contract_id"] != normalized_contract["contract_id"]:
            _fail(f"reference commitment contract_id mismatch: {item['evidence_id']}")
        if commitment["contract_sha256"] != contract_hash:
            _fail(f"reference commitment contract_sha256 mismatch: {item['evidence_id']}")
        if commitment["lowering_id"] != normalized_lowering["lowering_id"]:
            _fail(f"reference commitment lowering_id mismatch: {item['evidence_id']}")
        if commitment["witness_id"] != item["witness_id"]:
            _fail(f"reference commitment witness_id mismatch: {item['evidence_id']}")
        if commitment["witness_sha256"] != _digest(witness):
            _fail(f"reference commitment witness_sha256 mismatch: {item['evidence_id']}")
        for result in item["results"]:
            if result["obligation_id"] not in witness["covers"]:
                _fail(
                    f"evidence result is outside witness coverage: {item['evidence_id']}/"
                    f"{result['obligation_id']}"
                )

    pinned_commitments = _trusted_commitment_set(trusted_reference_commitments)
    evaluator_keys = _trusted_evaluator_key_map(trusted_evaluator_keys)
    trust_by_evidence = {
        item["evidence_id"]: _reference_trust_mode(
            item, pinned_commitments, evaluator_keys
        )
        for item in normalized_evidence
    }

    witness_targets = [
        item["obligation_id"]
        for item in normalized_contract["obligations"]
        if item["witness_required"]
    ]
    selection = select_witness_set(
        witness_targets,
        normalized_witnesses,
        exact_candidate_limit=exact_candidate_limit,
    )
    active_order = order_active_witnesses(
        witness_targets,
        normalized_witnesses,
        defect_priors=defect_priors,
    )
    selected_witness_ids = set(selection["selected_witness_ids"])
    execution_metrics = _selected_execution_metrics(
        witness_targets,
        witness_by_id,
        selected_witness_ids,
        normalized_evidence,
        trust_by_evidence,
        selection["coverage_complete"],
    )
    obligation_results, counterexamples = _evaluate_obligations(
        normalized_contract,
        normalized_lowering,
        witness_by_id,
        normalized_evidence,
        selected_witness_ids=selected_witness_ids,
        trust_by_evidence=trust_by_evidence,
    )
    if any(item["status"] == "fail" for item in obligation_results):
        terminal = "counterexample"
    elif (
        not execution_metrics["evidence_matches_selected_witness_set"]
        or any(item["status"] != "pass" for item in obligation_results)
    ):
        terminal = "insufficient_evidence"
    else:
        terminal = "equivalent"
    body = {
        "schema": REPORT_SCHEMA,
        "contract_id": normalized_contract["contract_id"],
        "lowering_id": normalized_lowering["lowering_id"],
        "contract_sha256": contract_hash,
        "lowering_sha256": _digest(normalized_lowering),
        "witness_library_sha256": _digest(normalized_witnesses),
        "evidence_set_sha256": _digest(normalized_evidence),
        "witness_selection": selection,
        "active_witness_order": active_order,
        "evidence_trust": {
            "trusted_reference_commitment_sha256s": sorted(pinned_commitments),
            "trusted_evaluator_key_ids": sorted(evaluator_keys),
            "trust_mode_by_evidence_id": dict(sorted(trust_by_evidence.items())),
            "trusted_evidence_ids": sorted(
                evidence_id
                for evidence_id, mode in trust_by_evidence.items()
                if mode != "untrusted"
            ),
            "untrusted_evidence_ids": sorted(
                evidence_id
                for evidence_id, mode in trust_by_evidence.items()
                if mode == "untrusted"
            ),
        },
        "execution_metrics": execution_metrics,
        "obligation_results": obligation_results,
        "counterexamples": counterexamples,
        "terminal": terminal,
        "claims": {
            "semantic_equivalence_certified": terminal == "equivalent",
            "sample_level_comparisons_required": True,
            "averaging_used": False,
            "trusted_evidence_required": True,
            "structural_validation_is_not_semantic_verification": True,
        },
    }
    return {**body, "report_sha256": _digest(body)}


def evaluate_obligations(
    contract: Mapping[str, Any],
    lowering: Mapping[str, Any],
    witnesses: Sequence[Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
    *,
    trusted_reference_commitments: Sequence[str] | None = None,
    trusted_evaluator_keys: Mapping[str, bytes] | None = None,
) -> Dict[str, Any]:
    """Return the deterministic obligation ledger without weakening the gate."""

    report = compile_semantic_differential(
        contract,
        lowering,
        witnesses,
        evidence,
        trusted_reference_commitments=trusted_reference_commitments,
        trusted_evaluator_keys=trusted_evaluator_keys,
    )
    return {
        "schema": EVALUATION_SCHEMA,
        "contract_id": report["contract_id"],
        "lowering_id": report["lowering_id"],
        "terminal": report["terminal"],
        "obligation_results": report["obligation_results"],
        "counterexamples": report["counterexamples"],
        "execution_metrics": report["execution_metrics"],
    }


def validate_semantic_differential_report(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Perform structural validation only; do not claim semantic verification."""

    report = _object(value, "semantic differential report")
    expected_fields = {
        "schema",
        "contract_id",
        "lowering_id",
        "contract_sha256",
        "lowering_sha256",
        "witness_library_sha256",
        "evidence_set_sha256",
        "witness_selection",
        "active_witness_order",
        "evidence_trust",
        "execution_metrics",
        "obligation_results",
        "counterexamples",
        "terminal",
        "claims",
        "report_sha256",
    }
    _fields(report, expected_fields, "semantic differential report")
    if report.get("schema") != REPORT_SCHEMA:
        _fail("semantic differential report schema is invalid")
    if report.get("terminal") not in TERMINALS:
        _fail("semantic differential report terminal is invalid")
    _sha256(report.get("report_sha256"), "report_sha256")
    body = {key: value for key, value in report.items() if key != "report_sha256"}
    if report["report_sha256"] != _digest(body):
        _fail("semantic differential report hash mismatch")
    return {
        "structurally_valid": True,
        "semantically_verified": False,
        "report_sha256": report["report_sha256"],
        "report": dict(report),
    }


def verify_semantic_differential_report(
    report: Mapping[str, Any],
    contract: Mapping[str, Any],
    lowering: Mapping[str, Any],
    witnesses: Sequence[Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
    *,
    exact_candidate_limit: int = 18,
    defect_priors: Mapping[str, Any] | None = None,
    trusted_reference_commitments: Sequence[str] | None = None,
    trusted_evaluator_keys: Mapping[str, bytes] | None = None,
) -> Dict[str, Any]:
    """Replay all inputs and return an explicit semantic-verification result."""

    structural = validate_semantic_differential_report(report)
    normalized = structural["report"]
    expected = compile_semantic_differential(
        contract,
        lowering,
        witnesses,
        evidence,
        exact_candidate_limit=exact_candidate_limit,
        defect_priors=defect_priors,
        trusted_reference_commitments=trusted_reference_commitments,
        trusted_evaluator_keys=trusted_evaluator_keys,
    )
    if normalized != expected:
        _fail("semantic differential report does not match deterministic replay")
    return {
        "structurally_valid": True,
        "semantically_verified": True,
        "report_sha256": expected["report_sha256"],
        "report": expected,
    }


def counterexample_signature(counterexample: Mapping[str, Any]) -> str:
    """Return the deterministic signature of one normalized counterexample."""

    item = _object(counterexample, "counterexample")
    body = {key: value for key, value in item.items() if key != "signature_sha256"}
    return _digest(body)


def _trusted_commitment_set(values: Sequence[str] | None) -> set[str]:
    if values is None:
        return set()
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        _fail("trusted_reference_commitments must be an array")
    return {
        _sha256(value, "trusted reference commitment")
        for value in values
    }


def _trusted_evaluator_key_map(
    values: Mapping[str, bytes] | None,
) -> Dict[str, bytes]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        _fail("trusted_evaluator_keys must be an object")
    normalized: Dict[str, bytes] = {}
    for raw_key_id, raw_key in values.items():
        key_id = _identifier(raw_key_id, "trusted evaluator key_id")
        if key_id in normalized:
            _fail(f"duplicate trusted evaluator key_id: {key_id}")
        normalized[key_id] = _trusted_key(raw_key, f"trusted evaluator key: {key_id}")
    return normalized


def _reference_trust_mode(
    evidence: Mapping[str, Any],
    pinned_commitments: set[str],
    evaluator_keys: Mapping[str, bytes],
) -> str:
    commitment = evidence["reference_commitment"]
    pinned = commitment["commitment_sha256"] in pinned_commitments
    attestation = commitment["attestation"]
    hmac_trusted = False
    if attestation is not None and attestation["key_id"] in evaluator_keys:
        committed = {
            key: value for key, value in commitment.items() if key != "attestation"
        }
        expected = _hmac_digest(evaluator_keys[attestation["key_id"]], committed)
        if not hmac.compare_digest(attestation["hmac_sha256"], expected):
            _fail(f"evaluator HMAC mismatch: {evidence['evidence_id']}")
        hmac_trusted = True
    if pinned and hmac_trusted:
        return "pinned+hmac"
    if pinned:
        return "pinned"
    if hmac_trusted:
        return "hmac"
    return "untrusted"


def _selected_execution_metrics(
    witness_targets: Sequence[str],
    witness_by_id: Mapping[str, Mapping[str, Any]],
    selected_witness_ids: set[str],
    evidence: Sequence[Mapping[str, Any]],
    trust_by_evidence: Mapping[str, str],
    coverage_complete: bool,
) -> Dict[str, Any]:
    target_set = set(witness_targets)
    trusted = [
        item
        for item in evidence
        if trust_by_evidence[item["evidence_id"]] != "untrusted"
    ]
    trusted_selected = [
        item for item in trusted if item["witness_id"] in selected_witness_ids
    ]
    trusted_unselected = [
        item for item in trusted if item["witness_id"] not in selected_witness_ids
    ]
    decisive_witness_ids: list[str] = []
    decisive_evidence_ids: set[str] = set()
    for witness_id in sorted(selected_witness_ids):
        required = target_set.intersection(witness_by_id[witness_id]["covers"])
        completed = [
            item
            for item in trusted_selected
            if item["witness_id"] == witness_id
            and item["execution_status"] == "completed"
        ]
        covered: set[str] = set()
        for item in completed:
            supplied = {
                result["obligation_id"] for result in item["results"]
            }.intersection(required)
            if supplied:
                decisive_evidence_ids.add(item["evidence_id"])
                covered.update(supplied)
        if required and covered == required:
            decisive_witness_ids.append(witness_id)
    missing_witness_ids = sorted(selected_witness_ids - set(decisive_witness_ids))
    selected_cost = sum(
        (_decimal(witness_by_id[item]["cost"]) for item in selected_witness_ids),
        Decimal(0),
    )
    decisive_cost = sum(
        (_decimal(witness_by_id[item]["cost"]) for item in decisive_witness_ids),
        Decimal(0),
    )
    selected_runtime = sum(
        (_decimal(item["provenance"]["runtime_seconds"]) for item in trusted_selected),
        Decimal(0),
    )
    decisive_runtime = sum(
        (
            _decimal(item["provenance"]["runtime_seconds"])
            for item in trusted_selected
            if item["evidence_id"] in decisive_evidence_ids
        ),
        Decimal(0),
    )
    exact_match = (
        coverage_complete
        and set(decisive_witness_ids) == selected_witness_ids
    )
    return {
        "selected_witness_ids": sorted(selected_witness_ids),
        "decisive_selected_witness_ids": decisive_witness_ids,
        "missing_selected_witness_ids": missing_witness_ids,
        "trusted_selected_evidence_ids": sorted(
            item["evidence_id"] for item in trusted_selected
        ),
        "decisive_selected_evidence_ids": sorted(decisive_evidence_ids),
        "trusted_unselected_evidence_ids": sorted(
            item["evidence_id"] for item in trusted_unselected
        ),
        "selected_witness_cost": _decimal_number(selected_cost),
        "decisive_selected_witness_cost": _decimal_number(decisive_cost),
        "trusted_selected_runtime_seconds": _decimal_number(selected_runtime),
        "decisive_selected_runtime_seconds": _decimal_number(decisive_runtime),
        "evidence_matches_selected_witness_set": exact_match,
    }


def _evaluate_obligations(
    contract: Mapping[str, Any],
    lowering: Mapping[str, Any],
    witness_by_id: Mapping[str, Mapping[str, Any]],
    evidence: Sequence[Mapping[str, Any]],
    *,
    selected_witness_ids: set[str],
    trust_by_evidence: Mapping[str, str],
) -> tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    claims = {item["obligation_id"]: item for item in lowering["claims"]}
    evidence_results: Dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = {}
    for item in evidence:
        if item["execution_status"] != "completed":
            continue
        for result in item["results"]:
            evidence_results.setdefault(result["obligation_id"], []).append((item, result))

    results: list[Dict[str, Any]] = []
    counterexamples: list[Dict[str, Any]] = []
    for obligation in contract["obligations"]:
        obligation_id = obligation["obligation_id"]
        claim = claims.get(obligation_id)
        mapping_status = "unresolved"
        evidence_status = "not_required"
        evidence_ids: set[str] = set()
        local_counterexamples: list[Dict[str, Any]] = []
        reason = "mapping_claim_missing"
        if claim is not None and claim["status"] == "discharged":
            mapping_passed, comparison = _compare(
                obligation["expected"],
                claim["actual"],
                obligation["mapping_comparator"],
            )
            if mapping_passed:
                mapping_status = "pass"
                reason = "mapping_discharged"
            else:
                mapping_status = "fail"
                reason = "mapping_counterexample"
                local_counterexamples.append(
                    _counterexample(
                        contract_id=contract["contract_id"],
                        lowering_id=lowering["lowering_id"],
                        obligation=obligation,
                        source="mapping",
                        witness_id=None,
                        evidence_id=None,
                        sample_id=None,
                        expected=obligation["expected"],
                        observed=claim["actual"],
                        comparison=comparison,
                    )
                )
        elif claim is not None:
            reason = f"mapping_{claim['status']}"

        matching = evidence_results.get(obligation_id, [])
        selected_for_obligation = sorted(
            witness_id
            for witness_id in selected_witness_ids
            if obligation_id in witness_by_id[witness_id]["covers"]
        )
        trusted_matching = [
            pair
            for pair in matching
            if trust_by_evidence[pair[0]["evidence_id"]] != "untrusted"
        ]
        if mapping_status == "pass" and (
            obligation["witness_required"] or trusted_matching
        ):
            trusted_selected_by_witness = {
                witness_id: [
                    pair
                    for pair in trusted_matching
                    if pair[0]["witness_id"] == witness_id
                ]
                for witness_id in selected_for_obligation
            }
            missing_selected = [
                witness_id
                for witness_id, pairs in trusted_selected_by_witness.items()
                if not pairs
            ]
            selected_evidence_missing = obligation["witness_required"] and (
                not selected_for_obligation or missing_selected
            )
            if selected_evidence_missing:
                evidence_status = "missing"
                reason = "selected_witness_evidence_missing"
            else:
                evidence_status = "pass"
            for evidence_item, evidence_result in trusted_matching:
                evidence_ids.add(evidence_item["evidence_id"])
                witness = witness_by_id[evidence_item["witness_id"]]
                if obligation_id not in witness["covers"]:
                    _fail(
                        f"evidence result outside witness coverage: {evidence_item['evidence_id']}"
                    )
                for sample in evidence_result["samples"]:
                    passed, comparison = _compare(
                        sample["reference"],
                        sample["observed"],
                        obligation["evidence_comparator"],
                    )
                    if not passed:
                        evidence_status = "fail"
                        local_counterexamples.append(
                            _counterexample(
                                contract_id=contract["contract_id"],
                                lowering_id=lowering["lowering_id"],
                                obligation=obligation,
                                source="witness",
                                witness_id=evidence_item["witness_id"],
                                evidence_id=evidence_item["evidence_id"],
                                sample_id=sample["sample_id"],
                                expected=sample["reference"],
                                observed=sample["observed"],
                                comparison=comparison,
                            )
                        )
            if evidence_status == "fail":
                reason = "witness_counterexample"
            elif evidence_status == "pass":
                reason = "mapping_and_witness_discharged"

        if mapping_status == "fail" or evidence_status == "fail":
            status = "fail"
        elif mapping_status != "pass" or evidence_status == "missing":
            status = "insufficient_evidence"
        else:
            status = "pass"
        local_counterexamples.sort(key=lambda item: item["signature_sha256"])
        counterexamples.extend(local_counterexamples)
        results.append(
            {
                "obligation_id": obligation_id,
                "semantic": obligation["semantic"],
                "critical": obligation["critical"],
                "mapping_status": mapping_status,
                "evidence_status": evidence_status,
                "status": status,
                "reason_code": reason,
                "selected_witness_ids": sorted(
                    witness_id
                    for witness_id in selected_witness_ids
                    if obligation_id in witness_by_id[witness_id]["covers"]
                ),
                "trusted_evidence_ids": sorted(evidence_ids),
                "untrusted_evidence_ids": sorted(
                    item["evidence_id"]
                    for item, _ in matching
                    if trust_by_evidence[item["evidence_id"]] == "untrusted"
                ),
                "counterexample_signatures": [
                    item["signature_sha256"] for item in local_counterexamples
                ],
            }
        )
    counterexamples.sort(key=lambda item: item["signature_sha256"])
    return results, counterexamples


def _counterexample(
    *,
    contract_id: str,
    lowering_id: str,
    obligation: Mapping[str, Any],
    source: str,
    witness_id: str | None,
    evidence_id: str | None,
    sample_id: str | None,
    expected: Any,
    observed: Any,
    comparison: Mapping[str, Any],
) -> Dict[str, Any]:
    body = {
        "schema": COUNTEREXAMPLE_SCHEMA,
        "contract_id": contract_id,
        "lowering_id": lowering_id,
        "obligation_id": obligation["obligation_id"],
        "semantic": obligation["semantic"],
        "source": source,
        "witness_id": witness_id,
        "evidence_id": evidence_id,
        "sample_id": sample_id,
        "expected": expected,
        "observed": observed,
        "comparison": dict(comparison),
    }
    return {**body, "signature_sha256": _digest(body)}


def _compare(expected: Any, observed: Any, comparator: Mapping[str, Any]) -> tuple[bool, Dict[str, Any]]:
    if comparator["kind"] == "exact":
        passed = _semantic_equal(expected, observed)
        return passed, {"kind": "exact"}
    expected_number = _finite_number(expected, "numeric comparison reference")
    observed_number = _finite_number(observed, "numeric comparison observation")
    absolute_error = abs(observed_number - expected_number)
    allowed_error = float(comparator["absolute_tolerance"]) + float(
        comparator["relative_tolerance"]
    ) * abs(expected_number)
    return absolute_error <= allowed_error, {
        "kind": "numeric",
        "absolute_error": _stable_float(absolute_error),
        "allowed_error": _stable_float(allowed_error),
        "absolute_tolerance": comparator["absolute_tolerance"],
        "relative_tolerance": comparator["relative_tolerance"],
    }


def _comparator(value: Any, label: str) -> Dict[str, Any]:
    comparator = _object(value, label)
    kind = comparator.get("kind")
    if kind == "exact":
        _fields(comparator, {"kind"}, label)
        return {"kind": "exact"}
    if kind == "numeric":
        _fields(
            comparator,
            {"kind", "absolute_tolerance", "relative_tolerance"},
            label,
        )
        return {
            "kind": "numeric",
            "absolute_tolerance": _nonnegative_number(
                comparator.get("absolute_tolerance"), f"{label} absolute_tolerance"
            ),
            "relative_tolerance": _nonnegative_number(
                comparator.get("relative_tolerance"), f"{label} relative_tolerance"
            ),
        }
    _fail(f"{label} kind is invalid")


def _exact_cover(
    targets: Sequence[str], candidates: Sequence[Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    if not targets:
        return []
    bit = {obligation_id: 1 << index for index, obligation_id in enumerate(targets)}
    full = (1 << len(targets)) - 1
    ordered = sorted(candidates, key=lambda item: item["witness_id"])
    states: Dict[int, tuple[Decimal, tuple[str, ...]]] = {0: (Decimal(0), ())}
    by_id = {item["witness_id"]: item for item in ordered}
    for candidate in ordered:
        cover = 0
        for obligation_id in candidate["covers"]:
            cover |= bit.get(obligation_id, 0)
        if not cover:
            continue
        updates = dict(states)
        for mask, (cost, selected) in states.items():
            new_mask = mask | cover
            proposal = (cost + _decimal(candidate["cost"]), selected + (candidate["witness_id"],))
            incumbent = updates.get(new_mask)
            if incumbent is None or _cover_key(proposal) < _cover_key(incumbent):
                updates[new_mask] = proposal
        states = updates
    chosen_mask = full
    if full not in states:
        chosen_mask = min(
            states,
            key=lambda mask: (
                -mask.bit_count(),
                *_cover_key(states[mask]),
                mask,
            ),
        )
    return [by_id[item] for item in states[chosen_mask][1]]


def _greedy_cover(
    targets: Sequence[str], candidates: Sequence[Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    uncovered = set(targets)
    remaining = sorted(candidates, key=lambda item: item["witness_id"])
    selected: list[Mapping[str, Any]] = []
    while uncovered:
        useful = [
            (len(uncovered.intersection(item["covers"])), item)
            for item in remaining
            if uncovered.intersection(item["covers"])
        ]
        if not useful:
            break
        _, chosen = min(
            useful,
            key=lambda pair: (
                -(_decimal(pair[0]) / _decimal(pair[1]["cost"])),
                _decimal(pair[1]["cost"]),
                pair[1]["witness_id"],
            ),
        )
        selected.append(chosen)
        uncovered.difference_update(chosen["covers"])
        remaining = [
            item for item in remaining if item["witness_id"] != chosen["witness_id"]
        ]
    return selected


def _cover_key(value: tuple[Decimal, tuple[str, ...]]) -> tuple[Any, ...]:
    return value[0], len(value[1]), value[1]


def _witness_library(values: Sequence[Mapping[str, Any]]) -> list[Dict[str, Any]]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        _fail("witness library must be an array")
    result = [validate_witness(item) for item in values]
    ids = [item["witness_id"] for item in result]
    if len(ids) != len(set(ids)):
        _fail("witness library contains duplicate witness_id values")
    return sorted(result, key=lambda item: item["witness_id"])


def _evidence_set(values: Sequence[Mapping[str, Any]]) -> list[Dict[str, Any]]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        _fail("evidence set must be an array")
    result = [validate_evidence(item) for item in values]
    ids = [item["evidence_id"] for item in result]
    if len(ids) != len(set(ids)):
        _fail("evidence set contains duplicate evidence_id values")
    return sorted(result, key=lambda item: item["evidence_id"])


def _object(value: Any, label: str) -> Dict[str, Any]:
    try:
        normalized = yaml_io.loads(canonical_yaml(value), max_bytes=16 * 1024 * 1024)
    except (TypeError, ValueError) as exc:
        raise SemanticDifferentialError(f"{label} is not canonical YAML: {exc}") from exc
    if not isinstance(normalized, dict):
        _fail(f"{label} must be an object")
    return normalized


def _fields(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        _fail(
            f"{label} fields are invalid; missing={sorted(expected - set(value))}, "
            f"unexpected={sorted(set(value) - expected)}"
        )


def _identifier(value: Any, label: str) -> str:
    text = str(value or "")
    if not _ID_RE.fullmatch(text):
        _fail(f"{label} is invalid")
    return text


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(f"{label} must be a non-empty string")
    return value


def _sha256(value: Any, label: str) -> str:
    text = str(value or "").lower()
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        _fail(f"{label} must be a lowercase SHA-256 digest")
    return text


def _trusted_key(value: Any, label: str) -> bytes:
    if not isinstance(value, (bytes, bytearray)):
        _fail(f"{label} must be bytes")
    key = bytes(value)
    if len(key) < 32:
        _fail(f"{label} must contain at least 32 bytes")
    return key


def _hmac_digest(key: bytes, value: Any) -> str:
    return hmac.new(
        key,
        canonical_yaml(value).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        _fail(f"{label} must be a finite number")
    return number


def _positive_number(value: Any, label: str) -> int | float:
    number = _finite_number(value, label)
    if number <= 0.0:
        _fail(f"{label} must be positive")
    return value


def _nonnegative_number(value: Any, label: str) -> int | float:
    number = _finite_number(value, label)
    if number < 0.0:
        _fail(f"{label} must be nonnegative")
    return value


def _probability(value: Any, label: str) -> float:
    number = _finite_number(value, label)
    if not 0.0 <= number <= 1.0:
        _fail(f"{label} must be between zero and one")
    return number


def _binary_entropy(probability: float) -> float:
    if probability <= 0.0 or probability >= 1.0:
        return 0.0
    return -probability * math.log2(probability) - (1.0 - probability) * math.log2(
        1.0 - probability
    )


def _decimal(value: Any) -> Decimal:
    return Decimal(str(value))


def _decimal_number(value: Decimal) -> int | float:
    if value == value.to_integral_value():
        return int(value)
    return float(value)


def _stable_float(value: float) -> float:
    if abs(value) < 5e-16:
        return 0.0
    return float(f"{value:.15g}")


def _digest(value: Any) -> str:
    return yaml_identity(value)[1]


def _fail(message: str) -> None:
    raise SemanticDifferentialError(message)


__all__ = [
    "ACTIVE_ORDER_SCHEMA",
    "CONTRACT_SCHEMA",
    "COUNTEREXAMPLE_SCHEMA",
    "EVALUATOR_ATTESTATION_SCHEMA",
    "EVIDENCE_SCHEMA",
    "EVALUATION_SCHEMA",
    "LOWERING_SCHEMA",
    "MAX_EXACT_CANDIDATES",
    "REFERENCE_COMMITMENT_SCHEMA",
    "REPORT_SCHEMA",
    "SELECTION_SCHEMA",
    "SemanticDifferentialError",
    "TERMINALS",
    "WITNESS_SCHEMA",
    "build_reference_commitment",
    "compile_semantic_differential",
    "counterexample_signature",
    "evaluate_obligations",
    "order_active_witnesses",
    "select_witness_set",
    "validate_contract",
    "validate_evidence",
    "validate_lowering",
    "validate_semantic_differential_report",
    "validate_witness",
    "verify_semantic_differential_report",
]
