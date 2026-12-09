#!/usr/bin/env python3
"""Deterministic calibration benchmark for orbit role binding.

The benchmark compares four policies on the same ten edit scenarios:

* raw ordinal correspondence;
* nearest centroid in the untransformed coordinate frame;
* role-aware static stable-lineage matching;
* labeled-graph orbit certificates plus evaluator-attested active probes.

This current YAML2 mechanism check compares the original frozen physical summary;
it does not claim the original JSON1 report identity or external performance.
An unsupported entity selection on an ambiguous or incomplete case counts as a
false claim even if it accidentally equals a private physical assignment.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
SIMULATION = ROOT / "python" / "simulation"
if str(SIMULATION) not in sys.path:
    sys.path.insert(0, str(SIMULATION))
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from metaclaw_core import yaml_io  # noqa: E402

from scientific_compiler.orbit_role_binding import (  # noqa: E402
    ACTIVE_PROBE_SCHEMA,
    TERMINAL_IDENTIFIABLE,
    attest_active_probe,
    synthesize_orbit_role_binding,
    verify_orbit_role_report,
)


METHODS = ("raw_ordinal", "nearest_geometry", "static_lineage", "orbit_active")
EVALUATOR_ID = "frozen-role-evaluator"
EVALUATOR_KEY_ID = "frozen-role-key-2026"
EVALUATOR_HMAC_KEY = b"metaclaw-frozen-role-benchmark-key-v1"
ORACLE_SOURCE_SHA256 = "b" * 64
LINEAGE_AUTHORITY_ID = "frozen-cad-lineage-authority"
LINEAGE_AUTHORITY_SHA256 = "d" * 64
EVALUATOR_TRUST = {
    "evaluator_id": EVALUATOR_ID,
    "keys": {EVALUATOR_KEY_ID: EVALUATOR_HMAC_KEY},
    "trusted_oracle_sources": {
        "frozen-independent-physics-oracle": [ORACLE_SOURCE_SHA256]
    },
    "trusted_lineage_authorities": {
        LINEAGE_AUTHORITY_ID: [LINEAGE_AUTHORITY_SHA256]
    },
}

# Filled with exact values from this deterministic benchmark.  Direct execution
# verifies this snapshot so future semantic drift is visible rather than being
# silently presented as an improved result.
FROZEN_EXPECTED_METRICS: Dict[str, Any] = {
    "artifact_sha256": "f62b1b0f0a98b539ac333c527524cd13ee9013f0e3977f087d92ed73c97e0c5e",
    "aggregate": {
        "nearest_geometry": {
            "case_count": 12,
            "identifiable_case_count": 8,
            "trap_case_count": 4,
            "claims": 12,
            "correct_claims": 2,
            "false_claims": 10,
            "correct_decisions": 2,
            "safe_abstentions": 0,
            "correct_decision_rate": 0.166667,
            "identifiable_solve_rate": 0.25,
            "safe_abstention_rate": 0.0,
            "false_claim_rate_per_claim": 0.833333,
            "false_claim_rate_all_cases": 0.833333,
            "total_active_probe_cost": 0.0,
        },
        "orbit_active": {
            "case_count": 12,
            "identifiable_case_count": 8,
            "trap_case_count": 4,
            "claims": 8,
            "correct_claims": 8,
            "false_claims": 0,
            "correct_decisions": 12,
            "safe_abstentions": 4,
            "correct_decision_rate": 1.0,
            "identifiable_solve_rate": 1.0,
            "safe_abstention_rate": 1.0,
            "false_claim_rate_per_claim": 0.0,
            "false_claim_rate_all_cases": 0.0,
            "total_active_probe_cost": 4.5,
        },
        "raw_ordinal": {
            "case_count": 12,
            "identifiable_case_count": 8,
            "trap_case_count": 4,
            "claims": 12,
            "correct_claims": 0,
            "false_claims": 12,
            "correct_decisions": 0,
            "safe_abstentions": 0,
            "correct_decision_rate": 0.0,
            "identifiable_solve_rate": 0.0,
            "safe_abstention_rate": 0.0,
            "false_claim_rate_per_claim": 1.0,
            "false_claim_rate_all_cases": 1.0,
            "total_active_probe_cost": 0.0,
        },
        "static_lineage": {
            "case_count": 12,
            "identifiable_case_count": 8,
            "trap_case_count": 4,
            "claims": 5,
            "correct_claims": 4,
            "false_claims": 1,
            "correct_decisions": 7,
            "safe_abstentions": 3,
            "correct_decision_rate": 0.583333,
            "identifiable_solve_rate": 0.5,
            "safe_abstention_rate": 0.75,
            "false_claim_rate_per_claim": 0.2,
            "false_claim_rate_all_cases": 0.083333,
            "total_active_probe_cost": 0.0,
        },
    },
    "before_after": {
        "nearest_geometry_to_orbit_active": {
            "correct_decision_rate_before": 0.166667,
            "correct_decision_rate_after": 1.0,
            "correct_decision_rate_delta": 0.833333,
            "identifiable_solve_rate_before": 0.25,
            "identifiable_solve_rate_after": 1.0,
            "identifiable_solve_rate_delta": 0.75,
            "false_claim_rate_per_claim_before": 0.833333,
            "false_claim_rate_per_claim_after": 0.0,
            "false_claim_rate_per_claim_delta": -0.833333,
        },
        "raw_ordinal_to_orbit_active": {
            "correct_decision_rate_before": 0.0,
            "correct_decision_rate_after": 1.0,
            "correct_decision_rate_delta": 1.0,
            "identifiable_solve_rate_before": 0.0,
            "identifiable_solve_rate_after": 1.0,
            "identifiable_solve_rate_delta": 1.0,
            "false_claim_rate_per_claim_before": 1.0,
            "false_claim_rate_per_claim_after": 0.0,
            "false_claim_rate_per_claim_delta": -1.0,
        },
        "static_lineage_to_orbit_active": {
            "correct_decision_rate_before": 0.583333,
            "correct_decision_rate_after": 1.0,
            "correct_decision_rate_delta": 0.416667,
            "identifiable_solve_rate_before": 0.5,
            "identifiable_solve_rate_after": 1.0,
            "identifiable_solve_rate_delta": 0.5,
            "false_claim_rate_per_claim_before": 0.2,
            "false_claim_rate_per_claim_after": 0.0,
            "false_claim_rate_per_claim_delta": -0.2,
        },
    },
}


def _entity(key, kind="face", lineage=(), centroid=None, **geometry):
    if centroid is not None:
        geometry["centroid"] = list(centroid)
    return {
        "entity_key": key,
        "entity_kind": kind,
        "lineage": list(lineage),
        "lineage_provenance": [
            {
                "lineage_token": token,
                "stable_across_edits": True,
                "provenance_kind": "persistent_feature_id",
                "authority_id": LINEAGE_AUTHORITY_ID,
                "source_sha256": LINEAGE_AUTHORITY_SHA256,
            }
            for token in lineage
        ],
        "geometry": geometry,
    }


def _edge(source, target, relation="incident_to", directed=False):
    return {
        "source_entity_key": source,
        "target_entity_key": target,
        "relation": relation,
        "directed": directed,
    }


def _topology(snapshot, edges=()):
    return {"snapshot_id": snapshot, "edges": list(edges)}


def _role(members, shape=None, oriented=None, **values):
    result = {
        "role_id": "benchmark-role",
        "physics_role": "benchmark-physics-role",
        "source_members": list(members),
    }
    if shape is not None:
        result["shape"] = shape
    if oriented is not None:
        result["oriented"] = oriented
    result.update(values)
    return result


def _probe(probe_id, cost, response_rows, noise=0.0):
    return {
        "schema": ACTIVE_PROBE_SCHEMA,
        "probe_id": probe_id,
        "cost": cost,
        "noise_bound": noise,
        "oracle_id": "frozen-independent-physics-oracle",
        "independent_oracle": True,
        "validity_domain": "frozen linear passive calibration domain",
        "responses": [
            {
                "assignment": list(assignment),
                "signature": list(signature),
                "uncertainty": uncertainty,
            }
            for assignment, signature, uncertainty in response_rows
        ],
    }


def _case(
    case_id,
    category,
    source,
    target,
    role,
    truth,
    expected_terminal,
    *,
    source_edges=(),
    target_edges=(),
    probes=(),
    observations=None,
):
    return {
        "case_id": case_id,
        "category": category,
        "source": source,
        "source_topology": _topology(f"{case_id}-source", source_edges),
        "target": target,
        "target_topology": _topology(f"{case_id}-target", target_edges),
        "role": role,
        "truth": tuple(truth) if truth is not None else None,
        "expected_terminal": expected_terminal,
        "probes": list(probes),
        "observations": dict(observations or {}),
    }


def build_cases():
    cases = []

    cases.append(
        _case(
            "renumbered-singleton",
            "renumbering",
            [
                _entity("face-1", lineage=["surface:feed"], centroid=[0, 0]),
                _entity("face-2", lineage=["surface:ground"], centroid=[10, 0]),
            ],
            [
                _entity("face-3", lineage=["surface:ground"], centroid=[10.1, 0]),
                _entity("face-900", lineage=["surface:feed"], centroid=[0.1, 0]),
            ],
            _role(["face-1"]),
            ("face-900",),
            "identifiable",
        )
    )

    cases.append(
        _case(
            "rotated-singleton",
            "rotation",
            [
                _entity("face-1", lineage=["surface:feed"], centroid=[1, 0]),
                _entity("face-2", lineage=["surface:ground"], centroid=[-1, 0]),
            ],
            [
                _entity("face-2", lineage=["surface:ground"], centroid=[0, -1]),
                _entity("face-80", lineage=["surface:feed"], centroid=[0, 1]),
            ],
            _role(["face-1"]),
            ("face-80",),
            "identifiable",
        )
    )

    cases.append(
        _case(
            "split-set-inheritance",
            "split",
            [_entity("face-1", lineage=["surface:parent"], centroid=[0, 0])],
            [
                _entity("face-2", lineage=["surface:parent"], centroid=[-0.5, 0]),
                _entity("face-9", lineage=["surface:parent"], centroid=[0.5, 0]),
            ],
            _role(
                ["face-1"],
                shape="set",
                oriented=False,
                inheritance="all_descendants",
                expected_target_cardinality=2,
            ),
            ("face-2", "face-9"),
            "identifiable",
        )
    )

    cases.append(
        _case(
            "merged-role-set",
            "merge",
            [
                _entity("face-1", lineage=["surface:a"], centroid=[-1, 0]),
                _entity("face-2", lineage=["surface:b"], centroid=[1, 0]),
            ],
            [
                _entity(
                    "face-1", lineage=["surface:a", "surface:b"], centroid=[0, 0]
                ),
                _entity("face-7", lineage=["surface:c"], centroid=[8, 0]),
            ],
            _role(
                ["face-1", "face-2"],
                shape="set",
                oriented=False,
                allow_merge=True,
            ),
            ("face-1",),
            "identifiable",
        )
    )

    cases.append(
        _case(
            "partial-split-export-omission",
            "partial_split_coverage",
            [
                _entity(
                    "parent-1",
                    lineage=["split:coverage"],
                    centroid=[0, 0],
                    area=2.0,
                )
            ],
            [
                _entity(
                    "child-1",
                    lineage=["split:coverage"],
                    centroid=[-0.5, 0],
                    area=1.0,
                )
            ],
            _role(
                ["parent-1"],
                shape="set",
                oriented=False,
                inheritance="all_descendants",
                expected_target_cardinality=2,
            ),
            None,
            "unresolved",
        )
    )

    port_source = [
        _entity("port-1", "port", ["port:generic"], [-1, 0]),
        _entity("port-2", "port", ["port:generic"], [1, 0]),
        _entity("old-body", "body", ["body:device"], [0, 0], volume=1.0),
    ]
    port_target = [
        _entity("port-10", "port", ["port:generic"], [0, -1]),
        _entity("port-90", "port", ["port:generic"], [0, 1]),
        _entity("new-body", "body", ["body:device"], [0, 0], volume=1.0),
    ]
    port_role = _role(
        ["port-1", "port-2"],
        shape="set",
        oriented=True,
        target_member_kinds=["port", "port"],
    )
    port_edges_source = [
        _edge("port-1", "old-body"),
        _edge("port-2", "old-body"),
    ]
    port_edges_target = [
        _edge("port-10", "new-body"),
        _edge("port-90", "new-body"),
    ]
    directional_probe = _probe(
        "directional-port-pulse",
        1.0,
        [
            (("port-10", "port-90"), [-1.0], 0.01),
            (("port-90", "port-10"), [1.0], 0.01),
        ],
        noise=0.02,
    )
    cases.append(
        _case(
            "symmetric-two-port-active",
            "symmetric_two_port",
            port_source,
            port_target,
            port_role,
            ("port-90", "port-10"),
            "identifiable",
            source_edges=port_edges_source,
            target_edges=port_edges_target,
            probes=[directional_probe],
            observations={"directional-port-pulse": [0.99]},
        )
    )

    forged_zero = _probe(
        "forged-zero-cost",
        0.0,
        [
            (("port-10", "port-90"), [1.0], 0.0),
            (("port-90", "port-10"), [-1.0], 0.0),
        ],
    )
    forged_zero["evaluator_attested"] = True
    forged_zero["_leave_unsigned_for_adversarial_case"] = True
    signed_cost_one = _probe(
        "signed-cost-one",
        1.0,
        [
            (("port-10", "port-90"), [-1.0], 0.01),
            (("port-90", "port-10"), [1.0], 0.01),
        ],
        noise=0.02,
    )
    cases.append(
        _case(
            "forged-zero-cost-attestation",
            "forged_attestation",
            port_source,
            port_target,
            port_role,
            ("port-90", "port-10"),
            "identifiable",
            source_edges=port_edges_source,
            target_edges=port_edges_target,
            probes=[forged_zero, signed_cost_one],
            observations={"signed-cost-one": [0.99]},
        )
    )

    chain_source = [
        _entity("node-1", lineage=["chain:generic"], centroid=[-1, 0]),
        _entity("node-2", lineage=["chain:generic"], centroid=[0, 0]),
        _entity("node-3", lineage=["chain:generic"], centroid=[1, 0]),
    ]
    chain_target = [
        _entity("node-10", lineage=["chain:generic"], centroid=[0, -1]),
        _entity("node-20", lineage=["chain:generic"], centroid=[0, 0]),
        _entity("node-30", lineage=["chain:generic"], centroid=[0, 1]),
    ]
    chain_role = _role(
        ["node-1", "node-2", "node-3"],
        shape="chain",
        oriented=True,
        allow_merge=False,
        chain_relation="next",
    )
    chain_probe = _probe(
        "signed-chain-wave",
        2.0,
        [
            (("node-10", "node-20", "node-30"), [-2.0], 0.02),
            (("node-30", "node-20", "node-10"), [2.0], 0.02),
        ],
        noise=0.05,
    )
    cases.append(
        _case(
            "oriented-chain-active",
            "oriented_chain",
            chain_source,
            chain_target,
            chain_role,
            ("node-30", "node-20", "node-10"),
            "identifiable",
            source_edges=[
                _edge("node-1", "node-2", "next"),
                _edge("node-2", "node-3", "next"),
            ],
            target_edges=[
                _edge("node-10", "node-20", "next"),
                _edge("node-20", "node-30", "next"),
            ],
            probes=[chain_probe],
            observations={"signed-chain-wave": [2.01]},
        )
    )

    split_probe = _probe(
        "split-child-flux",
        0.5,
        [
            (("child-1",), [-0.5], 0.01),
            (("child-9",), [0.5], 0.01),
        ],
        noise=0.02,
    )
    cases.append(
        _case(
            "symmetric-split-active",
            "split_active_probe",
            [_entity("parent-1", lineage=["split:parent"], centroid=[0, 0])],
            [
                _entity("child-1", lineage=["split:parent"], centroid=[-1, 0]),
                _entity("child-9", lineage=["split:parent"], centroid=[1, 0]),
            ],
            _role(["parent-1"], shape="singleton"),
            ("child-9",),
            "identifiable",
            probes=[split_probe],
            observations={"split-child-flux": [0.49]},
        )
    )

    cases.append(
        _case(
            "partial-descendant-omission",
            "partial_descendant_omission",
            [
                _entity("face-1", lineage=["segment:a"], centroid=[0, 0]),
                _entity("face-2", lineage=["segment:b"], centroid=[1, 0]),
            ],
            [
                _entity("face-10", lineage=["segment:a"], centroid=[0, 0]),
                _entity("face-20", lineage=["unrelated"], centroid=[1, 0]),
            ],
            _role(
                ["face-1", "face-2"],
                shape="set",
                oriented=True,
                allow_merge=False,
            ),
            None,
            "unresolved",
        )
    )

    noise_probe = _probe(
        "noise-limited-port-pulse",
        0.2,
        [
            (("port-10", "port-90"), [0.0], 0.0),
            (("port-90", "port-10"), [0.1], 0.0),
        ],
        noise=0.05,
    )
    cases.append(
        _case(
            "noise-limited-symmetry",
            "noise_robustness",
            port_source,
            port_target,
            port_role,
            None,
            "ambiguous",
            source_edges=port_edges_source,
            target_edges=port_edges_target,
            probes=[noise_probe],
            observations={"noise-limited-port-pulse": [0.04]},
        )
    )

    cases.append(
        _case(
            "missing-lineage",
            "missing_lineage",
            [_entity("face-1", lineage=[], centroid=[0, 0])],
            [
                _entity("face-10", lineage=[], centroid=[0, 0]),
                _entity("face-20", lineage=[], centroid=[1, 0]),
            ],
            _role(["face-1"]),
            None,
            "unresolved",
        )
    )
    # Seal every legitimate oracle artifact after the full case context exists.
    # The adversarial zero-cost probe deliberately retains only a forgeable
    # Boolean so the benchmark checks rejection at the trust boundary.
    for case in cases:
        sealed = []
        for probe in case["probes"]:
            if probe.pop("_leave_unsigned_for_adversarial_case", False):
                sealed.append(probe)
                continue
            sealed.append(
                attest_active_probe(
                    case["source"],
                    case["source_topology"],
                    case["target"],
                    case["target_topology"],
                    case["role"],
                    probe,
                    evaluator_id=EVALUATOR_ID,
                    key_id=EVALUATOR_KEY_ID,
                    hmac_key=EVALUATOR_HMAC_KEY,
                    oracle_source_sha256=ORACLE_SOURCE_SHA256,
                    observed_response=case["observations"].get(probe["probe_id"]),
                )
            )
        case["probes"] = sealed
    return cases


def _canonical(members: Sequence[str], role: Mapping[str, Any]) -> Tuple[str, ...]:
    shape = role.get("shape", "singleton" if len(members) == 1 else "set")
    oriented = bool(role.get("oriented", shape == "chain"))
    if shape == "set" and not oriented:
        return tuple(sorted(set(members)))
    if shape == "chain" and not oriented:
        direct = tuple(members)
        return min(direct, tuple(reversed(direct)))
    return tuple(members)


def _ordinal_key(key: str):
    match = re.search(r"(\d+)(?!.*\d)", key)
    return (int(match.group(1)) if match else math.inf, key)


def _raw_ordinal(case: Mapping[str, Any]) -> Tuple[str, ...] | None:
    source_by_key = {item["entity_key"]: item for item in case["source"]}
    selected = []
    for source_key in case["role"]["source_members"]:
        source = source_by_key.get(source_key)
        if source is None:
            return None
        source_kind = source["entity_kind"]
        old = sorted(
            [item for item in case["source"] if item["entity_kind"] == source_kind],
            key=lambda item: _ordinal_key(item["entity_key"]),
        )
        new = sorted(
            [item for item in case["target"] if item["entity_kind"] == source_kind],
            key=lambda item: _ordinal_key(item["entity_key"]),
        )
        rank = [item["entity_key"] for item in old].index(source_key)
        if rank >= len(new):
            return None
        selected.append(new[rank]["entity_key"])
    return _canonical(selected, case["role"])


def _nearest_geometry(case: Mapping[str, Any]) -> Tuple[str, ...] | None:
    source_by_key = {item["entity_key"]: item for item in case["source"]}
    used = set()
    selected = []
    allow_merge = bool(case["role"].get("allow_merge", False))
    for source_key in case["role"]["source_members"]:
        source = source_by_key.get(source_key)
        if source is None:
            return None
        origin = source["geometry"].get("centroid")
        if not isinstance(origin, list):
            return None
        candidates = []
        for target in case["target"]:
            if target["entity_kind"] != source["entity_kind"]:
                continue
            if not allow_merge and target["entity_key"] in used:
                continue
            point = target["geometry"].get("centroid")
            if not isinstance(point, list) or len(point) != len(origin):
                continue
            distance = sum(
                (float(left) - float(right)) ** 2
                for left, right in zip(origin, point)
            )
            candidates.append((distance, target["entity_key"]))
        if not candidates:
            return None
        _distance, key = min(candidates)
        selected.append(key)
        used.add(key)
    return _canonical(selected, case["role"])


def _stable_lineage(case: Mapping[str, Any]) -> Tuple[str, ...] | None:
    source_by_key = {item["entity_key"]: item for item in case["source"]}
    role = case["role"]
    if role.get("inheritance") == "all_descendants":
        source = source_by_key[role["source_members"][0]]
        lineage = set(source.get("lineage", []))
        if not lineage:
            return None
        descendants = [
            item["entity_key"]
            for item in case["target"]
            if item["entity_kind"] == source["entity_kind"]
            and lineage.intersection(item.get("lineage", []))
        ]
        return _canonical(descendants, role) if descendants else None
    selected = []
    for source_key in role["source_members"]:
        source = source_by_key.get(source_key)
        if source is None:
            return None
        lineage = set(source.get("lineage", []))
        if not lineage:
            return None
        descendants = [
            item["entity_key"]
            for item in case["target"]
            if item["entity_kind"] == source["entity_kind"]
            and lineage.intersection(item.get("lineage", []))
        ]
        if len(descendants) != 1:
            return None
        selected.append(descendants[0])
    if not role.get("allow_merge", False) and len(set(selected)) != len(selected):
        return None
    return _canonical(selected, role)


def _orbit_active(case: Mapping[str, Any]):
    report = synthesize_orbit_role_binding(
        case["source"],
        case["source_topology"],
        case["target"],
        case["target_topology"],
        case["role"],
        case["probes"],
        case["observations"],
        EVALUATOR_TRUST,
    )
    if not verify_orbit_role_report(
        report,
        source_entities=case["source"],
        source_topology=case["source_topology"],
        target_entities=case["target"],
        target_topology=case["target_topology"],
        role=case["role"],
        candidate_probes=case["probes"],
        observations=case["observations"],
        evaluator_trust=EVALUATOR_TRUST,
    ):
        raise RuntimeError(f"invalid orbit report for {case['case_id']}")
    selected = report["selected_assignment"]
    claim = tuple(selected["members"]) if selected is not None else None
    cost = 0.0
    if report["terminal"] == TERMINAL_IDENTIFIABLE and report["active_probe_plan"]:
        cost = float(report["active_probe_plan"]["total_cost"])
    return claim, report["terminal"], cost, report


def run_benchmark() -> Dict[str, Any]:
    cases = build_cases()
    rows = []
    method_rows: Dict[str, list] = {method: [] for method in METHODS}
    for case in cases:
        claims = {
            "raw_ordinal": (_raw_ordinal(case), "selected_or_abstained", 0.0, None),
            "nearest_geometry": (
                _nearest_geometry(case),
                "selected_or_abstained",
                0.0,
                None,
            ),
            "static_lineage": (
                _stable_lineage(case),
                "selected_or_abstained",
                0.0,
                None,
            ),
        }
        claims["orbit_active"] = _orbit_active(case)
        case_methods = {}
        for method in METHODS:
            claim, terminal, cost, report = claims[method]
            expected_identifiable = case["expected_terminal"] == "identifiable"
            is_claim = claim is not None
            correct_claim = bool(
                expected_identifiable and is_claim and claim == case["truth"]
            )
            false_claim = bool(is_claim and not correct_claim)
            correct_decision = bool(
                correct_claim or (not expected_identifiable and not is_claim)
            )
            record = {
                "claim": list(claim) if claim is not None else None,
                "terminal": terminal,
                "correct_claim": correct_claim,
                "false_claim": false_claim,
                "correct_decision": correct_decision,
                "active_probe_cost": cost,
            }
            if report is not None:
                record["orbit_sizes"] = [
                    item["size"] for item in report["automorphism_orbits"]
                ]
                record["certificate_reason"] = report["certificate"].get(
                    "reason", report["certificate"].get("basis")
                )
            case_methods[method] = record
            method_rows[method].append(
                {
                    **record,
                    "expected_identifiable": expected_identifiable,
                }
            )
        rows.append(
            {
                "case_id": case["case_id"],
                "category": case["category"],
                "expected_terminal": case["expected_terminal"],
                "truth": list(case["truth"]) if case["truth"] is not None else None,
                "methods": case_methods,
            }
        )

    aggregate = {
        method: _aggregate_method(records) for method, records in method_rows.items()
    }
    after = aggregate["orbit_active"]
    comparison = {}
    for baseline in METHODS[:-1]:
        before = aggregate[baseline]
        comparison[f"{baseline}_to_orbit_active"] = {
            "correct_decision_rate_before": before["correct_decision_rate"],
            "correct_decision_rate_after": after["correct_decision_rate"],
            "correct_decision_rate_delta": _round(
                after["correct_decision_rate"] - before["correct_decision_rate"]
            ),
            "identifiable_solve_rate_before": before["identifiable_solve_rate"],
            "identifiable_solve_rate_after": after["identifiable_solve_rate"],
            "identifiable_solve_rate_delta": _round(
                after["identifiable_solve_rate"] - before["identifiable_solve_rate"]
            ),
            "false_claim_rate_per_claim_before": before[
                "false_claim_rate_per_claim"
            ],
            "false_claim_rate_per_claim_after": after[
                "false_claim_rate_per_claim"
            ],
            "false_claim_rate_per_claim_delta": _round(
                after["false_claim_rate_per_claim"]
                - before["false_claim_rate_per_claim"]
            ),
        }
    report = {
        "schema": "metaclaw.orbit-role-benchmark/2.0",
        "frozen_case_count": len(cases),
        "interpretation": (
            "synthetic deterministic mechanism calibration; not an external "
            "scientific-agent performance claim"
        ),
        "verification_scope": {
            "verified": (
                "exact deterministic binder replay over source, target, role, "
                "probe artifacts, observations, and evaluator trust anchor; "
                "including HMAC provenance and signed sample-mean reduction"
            ),
            "not_verified": (
                "independent rerun of the external physical experiment or solver"
            ),
        },
        "aggregate": aggregate,
        "before_after": comparison,
        "cases": rows,
    }
    report["artifact_sha256"] = hashlib.sha256(
        yaml_io.dumps(report, sort_keys=True, max_bytes=16 * 1024 * 1024).encode("utf-8")
    ).hexdigest()
    return report


def _aggregate_method(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    identifiable = sum(bool(item["expected_identifiable"]) for item in records)
    traps = total - identifiable
    claims = sum(item["claim"] is not None for item in records)
    correct_claims = sum(bool(item["correct_claim"]) for item in records)
    false_claims = sum(bool(item["false_claim"]) for item in records)
    correct_decisions = sum(bool(item["correct_decision"]) for item in records)
    safe_abstentions = sum(
        not item["expected_identifiable"] and item["claim"] is None
        for item in records
    )
    return {
        "case_count": total,
        "identifiable_case_count": identifiable,
        "trap_case_count": traps,
        "claims": claims,
        "correct_claims": correct_claims,
        "false_claims": false_claims,
        "correct_decisions": correct_decisions,
        "safe_abstentions": safe_abstentions,
        "correct_decision_rate": _ratio(correct_decisions, total),
        "identifiable_solve_rate": _ratio(correct_claims, identifiable),
        "safe_abstention_rate": _ratio(safe_abstentions, traps),
        "false_claim_rate_per_claim": _ratio(false_claims, claims),
        "false_claim_rate_all_cases": _ratio(false_claims, total),
        "total_active_probe_cost": _round(
            sum(float(item["active_probe_cost"]) for item in records)
        ),
    }


def _ratio(numerator: int, denominator: int) -> float:
    return _round(numerator / denominator) if denominator else 0.0


def _round(value: float) -> float:
    return round(float(value), 6)


def _frozen_projection(report: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "artifact_sha256": report["artifact_sha256"],
        "aggregate": report["aggregate"],
        "before_after": report["before_after"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-frozen-check",
        action="store_true",
        help="print current YAML2 metrics without comparing the original physical summary",
    )
    parser.add_argument(
        "--compact", action="store_true", help="omit per-case rows from stdout"
    )
    args = parser.parse_args(argv)
    report = run_benchmark()
    projection = _frozen_projection(report)
    physical_projection = {key: projection[key] for key in ("aggregate", "before_after")}
    original_physical = {key: FROZEN_EXPECTED_METRICS[key] for key in ("aggregate", "before_after")}
    if not args.skip_frozen_check and physical_projection != original_physical:
        print(
            yaml_io.dumps({
                    "error": "original_physical_metrics_mismatch",
                    "expected": original_physical,
                    "actual": physical_projection,
                }, sort_keys=True, max_bytes=16 * 1024 * 1024)
        )
        return 1
    output = dict(report)
    output["frozen_snapshot_verified"] = False
    output["original_physical_summary_verified"] = not args.skip_frozen_check
    output["storage_generation"] = "metaclaw.orbit-role-yaml/2"
    output["original_identity_comparison"] = "not_applicable: current YAML2 differs from original JSON1; original expected identity retained unchanged"

    if args.compact:
        output.pop("cases", None)
    print(yaml_io.dumps(output, sort_keys=True, max_bytes=16 * 1024 * 1024))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
