"""Automorphism-orbit certificates for physics-role identifiability.

This module answers a narrower question than geometric entity matching:
whether the *available physical description* uniquely identifies a role.  A
role can be a singleton, an unordered set, or an oriented set/chain.  Two
candidate assignments are observationally indistinguishable when a
label-preserving automorphism of the target topology maps one to the other.

If a non-trivial orbit remains, the binder does not choose an entity key.  It
instead returns a symmetry certificate and, when supplied with independently
attested response signatures, an exact minimum-cost active micro-probe plan.
The implementation is intentionally fail-closed: incomplete lineage,
partially missing descendants, invalid probes, and observations outside every
certified response interval are unresolved rather than guessed.

The graphs used by the research kernel are deliberately small.  Orbit
equivalence is decided exactly by constrained graph-automorphism search; no
ordinal entity key is ever a binding feature or tie-breaker.
"""

from __future__ import annotations

import hashlib
import hmac
import itertools
from metaclaw_core import yaml_io
import math
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Literal, Mapping, Sequence, Tuple


ORBIT_ROLE_SCHEMA = "metaclaw.orbit-role-request/2.0"
ORBIT_REPORT_SCHEMA = "metaclaw.orbit-role-binding-report/2.0"
IDENTIFIABLE_CERTIFICATE_SCHEMA = (
    "metaclaw.orbit-role-identifiable-certificate/2.0"
)
AMBIGUITY_CERTIFICATE_SCHEMA = "metaclaw.orbit-role-ambiguity-certificate/2.0"
UNRESOLVED_CERTIFICATE_SCHEMA = "metaclaw.orbit-role-unresolved-certificate/2.0"
MISSING_DISCRIMINATOR_SCHEMA = (
    "metaclaw.orbit-role-missing-discriminator/2.0"
)
ACTIVE_PROBE_SCHEMA = "metaclaw.physics-role-active-probe/2.0"
ACTIVE_PROBE_PLAN_SCHEMA = "metaclaw.physics-role-active-probe-plan/2.0"
PROBE_REPLAY_SCHEMA = "metaclaw.physics-role-probe-replay/2.0"
PROBE_ATTESTATION_SCHEMA = "metaclaw.physics-role-probe-attestation/2.0"
PROBE_ATTESTATION_PAYLOAD_SCHEMA = (
    "metaclaw.physics-role-probe-attestation-payload/2.0"
)
ALGORITHM = "labeled-graph-automorphism-orbit-plus-active-probe/1.0"

TERMINAL_IDENTIFIABLE = "identifiable"
TERMINAL_AMBIGUOUS = "ambiguous"
TERMINAL_UNRESOLVED = "unresolved"
Terminal = Literal["identifiable", "ambiguous", "unresolved"]

MAX_ENTITIES = 96
MAX_ASSIGNMENTS = 4096
MAX_PROBES = 64
_EPSILON = 1.0e-12
_COORDINATE_FIELDS = {
    "centroid",
    "center",
    "centre",
    "coordinate",
    "coordinates",
    "normal",
    "origin",
    "position",
    "rotation",
    "x",
    "y",
    "z",
}
_TRUSTED_LINEAGE_PROVENANCE_KINDS = {
    "cad_feature_uuid",
    "evaluator_coverage_manifest",
    "persistent_feature_id",
}


def synthesize_orbit_role_binding(
    source_entities: Sequence[Mapping[str, Any]],
    source_topology: Mapping[str, Any],
    target_entities: Sequence[Mapping[str, Any]],
    target_topology: Mapping[str, Any],
    role: Mapping[str, Any],
    candidate_probes: Sequence[Mapping[str, Any]] = (),
    observations: Mapping[str, Sequence[float]] | None = None,
    evaluator_trust: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Return an identifiability, ambiguity, or unresolved certificate.

    ``source_members`` in ``role`` identifies the old role representation.
    Stable lineage generates possible target assignments.  ``shape`` is one
    of ``singleton``, ``set``, or ``chain``; ``oriented=True`` preserves member
    order, including for an oriented set such as ``(source_port, load_port)``.

    ``evaluator_trust`` is an out-of-band trust anchor owned by the locked
    evaluator; it must never be constructed from agent/task artifacts.  A
    caller-supplied Boolean is deliberately not an attestation.

    Candidate probes contain evaluator-attested response signatures.  A probe
    separates two assignments only when their L-infinity response distance is
    greater than both signature uncertainties plus twice the measurement-noise
    bound.  The returned plan is the exact minimum-cost cover of all still
    indistinguishable assignment pairs.
    """

    source = _normalize_entities(source_entities, "source")
    target = _normalize_entities(target_entities, "target")
    source_graph = _normalize_topology(source_topology, source, "source")
    target_graph = _normalize_topology(target_topology, target, "target")
    normalized_role = _normalize_role(role, source)
    normalized_observations = _normalize_observations(observations or {})
    normalized_trust = _normalize_evaluator_trust(evaluator_trust)
    commitments = {
        "source_sha256": _digest({"entities": source, "topology": source_graph}),
        "target_sha256": _digest({"entities": target, "topology": target_graph}),
        "role_sha256": _digest(normalized_role),
        "probe_library_sha256": _digest(list(candidate_probes)),
        "observations_sha256": _digest(normalized_observations),
        "evaluator_trust_anchor_sha256": _public_trust_commitment(
            normalized_trust
        ),
    }

    source_by_key = {entity["entity_key"]: entity for entity in source}
    target_by_key = {entity["entity_key"]: entity for entity in target}
    source_members: List[Dict[str, Any]] = []
    for index, key in enumerate(normalized_role["source_members"]):
        entity = source_by_key.get(key)
        if entity is None:
            return _unresolved_report(
                commitments,
                normalized_role,
                "source_member_not_present",
                {
                    "member_index": index,
                    "source_member": key,
                    "required_discriminator": "present_source_role_member",
                },
            )
        source_members.append(entity)

    descendant_sets: List[List[str]] = []
    for index, source_member in enumerate(source_members):
        lineage = _stable_lineage(source_member, normalized_trust)
        if not lineage:
            return _unresolved_report(
                commitments,
                normalized_role,
                "missing_source_lineage",
                {
                    "member_index": index,
                    "source_member": source_member["entity_key"],
                    "required_discriminator": "stable_lineage_token",
                },
            )
        expected_kind = normalized_role["target_member_kinds"][index]
        same_kind = [
            entity for entity in target if entity["entity_kind"] == expected_kind
        ]
        descendants = sorted(
            entity["entity_key"]
            for entity in same_kind
            if lineage.intersection(_stable_lineage(entity, normalized_trust))
        )
        if not descendants:
            missing_kind = (
                "missing_target_lineage"
                if same_kind
                and all(
                    not _stable_lineage(item, normalized_trust) for item in same_kind
                )
                else "partial_descendant_omission"
            )
            return _unresolved_report(
                commitments,
                normalized_role,
                missing_kind,
                {
                    "member_index": index,
                    "source_member": source_member["entity_key"],
                    "source_lineage": sorted(lineage),
                    "required_discriminator": (
                        "stable_target_lineage_token"
                        if missing_kind == "missing_target_lineage"
                        else "complete_descendant_manifest"
                    ),
                },
            )
        descendant_sets.append(descendants)

    coverage_failure = _descendant_coverage_failure(
        descendant_sets, source_members, target_by_key, normalized_role
    )
    if coverage_failure is not None:
        reason, details = coverage_failure
        return _unresolved_report(
            commitments,
            normalized_role,
            reason,
            details,
        )

    assignments = _candidate_assignments(
        descendant_sets, target_graph, normalized_role
    )
    if not assignments:
        return _unresolved_report(
            commitments,
            normalized_role,
            "no_assignment_satisfies_role_shape",
            {
                "descendant_sets": descendant_sets,
                "required_discriminator": "role_shape_or_topology_constraint",
            },
        )
    if len(assignments) > MAX_ASSIGNMENTS:
        return _unresolved_report(
            commitments,
            normalized_role,
            "assignment_search_limit",
            {
                "candidate_count": len(assignments),
                "limit": MAX_ASSIGNMENTS,
                "required_discriminator": "additional_static_role_constraint",
            },
        )

    assignment_records = [
        {
            "assignment_id": _assignment_id(assignment),
            "members": list(assignment),
        }
        for assignment in assignments
    ]
    graph = _graph_model(target, target_graph, normalized_role, normalized_trust)
    orbits, witnesses = _assignment_orbits(
        graph, assignments, normalized_role["shape"], normalized_role["oriented"]
    )
    orbit_records = [
        {
            "orbit_id": f"orbit-{index:04d}",
            "assignment_ids": [_assignment_id(assignments[item]) for item in orbit],
            "members": [list(assignments[item]) for item in orbit],
            "size": len(orbit),
        }
        for index, orbit in enumerate(orbits)
    ]

    if len(assignments) == 1:
        return _finalize(
            _base_report(
                commitments,
                normalized_role,
                TERMINAL_IDENTIFIABLE,
                assignment_records,
                orbit_records,
                selected_assignment=assignment_records[0],
                certificate={
                    "schema": IDENTIFIABLE_CERTIFICATE_SCHEMA,
                    "basis": "unique_static_lineage_and_role_shape_assignment",
                    "candidate_count": 1,
                    "automorphism_orbit_size": 1,
                    "descendant_coverage": _descendant_coverage_certificate(
                        normalized_role
                    ),
                    "ordinal_entity_id_fallback_used": False,
                },
                minimal_missing_discriminator=None,
                active_probe_plan=None,
                automorphism_witnesses=witnesses,
            )
        )

    # More than one structural orbit means the graph already distinguishes
    # candidates, but the role request supplies no intent telling us which
    # orbit is correct.  Guessing the most convenient orbit would be unsound.
    if len(orbits) != 1:
        discriminator = {
            "schema": MISSING_DISCRIMINATOR_SCHEMA,
            "kind": "role_intent_predicate",
            "minimum_new_discriminator_count": 1,
            "lower_bound_reason": "multiple_non_equivalent_structural_orbits_survive",
            "required_partition": [
                record["assignment_ids"] for record in orbit_records
            ],
            "suggested_discriminator": (
                "a physics-intent predicate selecting one structural orbit"
            ),
        }
        return _finalize(
            _base_report(
                commitments,
                normalized_role,
                TERMINAL_UNRESOLVED,
                assignment_records,
                orbit_records,
                selected_assignment=None,
                certificate={
                    "schema": UNRESOLVED_CERTIFICATE_SCHEMA,
                    "reason": "multiple_structural_orbits_without_role_intent",
                    "candidate_count": len(assignments),
                    "orbit_count": len(orbits),
                    "ordinal_entity_id_fallback_used": False,
                },
                minimal_missing_discriminator=discriminator,
                active_probe_plan=None,
                automorphism_witnesses=witnesses,
            )
        )

    (
        normalized_probes,
        rejected_probes,
        trusted_observations,
        rejected_observations,
    ) = _normalize_probes(
        candidate_probes,
        assignment_records,
        normalized_role,
        commitments,
        normalized_trust,
        normalized_observations,
    )
    plan = _minimum_cost_probe_plan(normalized_probes, assignment_records)
    discriminator = _symmetry_discriminator(
        normalized_role, assignment_records, plan
    )

    if plan is not None and trusted_observations:
        survivors = _surviving_assignments(
            assignment_records, normalized_probes, plan, trusted_observations
        )
        plan = dict(plan)
        plan["observed_probe_ids"] = sorted(
            probe_id
            for probe_id in plan["probe_ids"]
            if probe_id in trusted_observations
        )
        plan["surviving_assignment_ids"] = [
            record["assignment_id"] for record in survivors
        ]
        if len(survivors) == 1:
            return _finalize(
                _base_report(
                    commitments,
                    normalized_role,
                    TERMINAL_IDENTIFIABLE,
                    assignment_records,
                    orbit_records,
                    selected_assignment=survivors[0],
                    certificate={
                        "schema": IDENTIFIABLE_CERTIFICATE_SCHEMA,
                        "basis": "evaluator_hmac_attested_active_physics_response",
                        "candidate_count_before_probe": len(assignments),
                        "candidate_count_after_probe": 1,
                        "probe_ids": list(plan["probe_ids"]),
                        "automorphism_proves_zero_static_discriminators_insufficient": True,
                        "ordinal_entity_id_fallback_used": False,
                    },
                    minimal_missing_discriminator=None,
                    active_probe_plan=plan,
                    automorphism_witnesses=witnesses,
                    rejected_probes=rejected_probes,
                    rejected_observations=rejected_observations,
                )
            )
        if not survivors and all(
            probe_id in trusted_observations for probe_id in plan["probe_ids"]
        ):
            return _finalize(
                _base_report(
                    commitments,
                    normalized_role,
                    TERMINAL_UNRESOLVED,
                    assignment_records,
                    orbit_records,
                    selected_assignment=None,
                    certificate={
                        "schema": UNRESOLVED_CERTIFICATE_SCHEMA,
                        "reason": "observation_outside_all_certified_response_intervals",
                        "ordinal_entity_id_fallback_used": False,
                    },
                    minimal_missing_discriminator=discriminator,
                    active_probe_plan=plan,
                    automorphism_witnesses=witnesses,
                    rejected_probes=rejected_probes,
                    rejected_observations=rejected_observations,
                )
            )

    return _finalize(
        _base_report(
            commitments,
            normalized_role,
            TERMINAL_AMBIGUOUS,
            assignment_records,
            orbit_records,
            selected_assignment=None,
            certificate={
                "schema": AMBIGUITY_CERTIFICATE_SCHEMA,
                "reason": "candidate_roles_share_one_labeled_graph_automorphism_orbit",
                "candidate_count": len(assignments),
                "orbit_size": len(assignments),
                "zero_additional_static_discriminators_are_insufficient": True,
                "probe_available": plan is not None,
                "ordinal_entity_id_fallback_forbidden": True,
            },
            minimal_missing_discriminator=discriminator,
            active_probe_plan=plan,
            automorphism_witnesses=witnesses,
            rejected_probes=rejected_probes,
            rejected_observations=rejected_observations,
        )
    )


def analyze_physics_role_identifiability(
    source_entities: Sequence[Mapping[str, Any]],
    source_topology: Mapping[str, Any],
    target_entities: Sequence[Mapping[str, Any]],
    target_topology: Mapping[str, Any],
    role: Mapping[str, Any],
    candidate_probes: Sequence[Mapping[str, Any]] = (),
    observations: Mapping[str, Sequence[float]] | None = None,
    evaluator_trust: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Descriptive alias for :func:`synthesize_orbit_role_binding`."""

    return synthesize_orbit_role_binding(
        source_entities,
        source_topology,
        target_entities,
        target_topology,
        role,
        candidate_probes,
        observations,
        evaluator_trust,
    )


def verify_orbit_role_report(
    report: Mapping[str, Any],
    *,
    source_entities: Sequence[Mapping[str, Any]] | None = None,
    source_topology: Mapping[str, Any] | None = None,
    target_entities: Sequence[Mapping[str, Any]] | None = None,
    target_topology: Mapping[str, Any] | None = None,
    role: Mapping[str, Any] | None = None,
    candidate_probes: Sequence[Mapping[str, Any]] = (),
    observations: Mapping[str, Sequence[float]] | None = None,
    evaluator_trust: Mapping[str, Any] | None = None,
) -> bool:
    """Semantically replay and verify a report against trusted exact inputs.

    A self-consistent digest is only an integrity check; an attacker can edit a
    selected entity and recompute it.  Verification therefore fails closed
    unless the exact source snapshot, target snapshot, role request, probe
    artifacts, observations, and out-of-band evaluator trust anchor are
    supplied.  It reruns this deterministic binder and requires byte-semantic
    equality with the complete report.

    The replay validates signed response-sample reduction and HMAC provenance;
    it does not independently rerun the external physical experiment or solver.
    """

    if report.get("schema") != ORBIT_REPORT_SCHEMA:
        return False
    claimed = report.get("report_sha256")
    if not isinstance(claimed, str) or len(claimed) != 64:
        return False
    body = dict(report)
    body.pop("report_sha256", None)
    if _digest(body) != claimed:
        return False
    if (
        source_entities is None
        or source_topology is None
        or target_entities is None
        or target_topology is None
        or role is None
    ):
        return False
    try:
        replayed = synthesize_orbit_role_binding(
            source_entities,
            source_topology,
            target_entities,
            target_topology,
            role,
            candidate_probes,
            observations,
            evaluator_trust,
        )
    except (TypeError, ValueError):
        return False
    return replayed == dict(report)


def _normalize_entities(
    entities: Sequence[Mapping[str, Any]], label: str
) -> List[Dict[str, Any]]:
    if isinstance(entities, (str, bytes)) or not isinstance(entities, Sequence):
        raise ValueError(f"{label}_entities must be a sequence")
    if len(entities) > MAX_ENTITIES:
        raise ValueError(f"{label}_entities exceeds {MAX_ENTITIES}")
    normalized: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(entities):
        if not isinstance(raw, Mapping):
            raise ValueError(f"{label}_entities[{index}] must be an object")
        key = raw.get("entity_key")
        kind = raw.get("entity_kind")
        if not isinstance(key, str) or not key:
            raise ValueError(f"{label}_entities[{index}].entity_key is required")
        if key in seen:
            raise ValueError(f"duplicate {label} entity_key: {key}")
        seen.add(key)
        if not isinstance(kind, str) or not kind:
            raise ValueError(f"{label}_entities[{index}].entity_kind is required")
        lineage_raw = raw.get("lineage", [])
        if isinstance(lineage_raw, (str, bytes)) or not isinstance(
            lineage_raw, Sequence
        ):
            raise ValueError(f"{label}_entities[{index}].lineage must be a list")
        lineage = []
        for token in lineage_raw:
            if not isinstance(token, str) or not token:
                raise ValueError("lineage tokens must be non-empty strings")
            if token not in lineage:
                lineage.append(token)
        geometry_raw = raw.get("geometry", {})
        if not isinstance(geometry_raw, Mapping):
            raise ValueError(f"{label}_entities[{index}].geometry must be an object")
        geometry = _normalize_json_value(dict(geometry_raw), "geometry")
        provenance_raw = raw.get("lineage_provenance", [])
        if isinstance(provenance_raw, (str, bytes)) or not isinstance(
            provenance_raw, Sequence
        ):
            raise ValueError("lineage_provenance must be a list")
        provenance: List[Dict[str, Any]] = []
        for item in provenance_raw:
            if not isinstance(item, Mapping):
                raise ValueError("lineage_provenance entries must be objects")
            token = item.get("lineage_token")
            if not isinstance(token, str) or not token:
                raise ValueError("lineage provenance needs lineage_token")
            provenance.append(
                {
                    "lineage_token": token,
                    "stable_across_edits": bool(item.get("stable_across_edits", False)),
                    "provenance_kind": str(item.get("provenance_kind", "unspecified")),
                    "authority_id": str(item.get("authority_id", "")),
                    "source_sha256": str(item.get("source_sha256", "")),
                }
            )
        labels_raw = raw.get("physics_labels", {})
        if not isinstance(labels_raw, Mapping):
            raise ValueError("physics_labels must be an object")
        normalized.append(
            {
                "entity_key": key,
                "entity_kind": kind,
                "lineage": sorted(lineage),
                "lineage_provenance": sorted(
                    provenance,
                    key=lambda item: (
                        item["lineage_token"],
                        item["provenance_kind"],
                        item["authority_id"],
                        item["source_sha256"],
                    ),
                ),
                "geometry": geometry,
                "physics_labels": _normalize_json_value(
                    dict(labels_raw), "physics_labels"
                ),
            }
        )
    return sorted(normalized, key=lambda item: item["entity_key"])


def _normalize_topology(
    topology: Mapping[str, Any],
    entities: Sequence[Mapping[str, Any]],
    label: str,
) -> Dict[str, Any]:
    if not isinstance(topology, Mapping):
        raise ValueError(f"{label}_topology must be an object")
    keys = {str(entity["entity_key"]) for entity in entities}
    edges_raw = topology.get("edges", [])
    if isinstance(edges_raw, (str, bytes)) or not isinstance(edges_raw, Sequence):
        raise ValueError(f"{label}_topology.edges must be a list")
    edges: List[Dict[str, Any]] = []
    for index, raw in enumerate(edges_raw):
        if not isinstance(raw, Mapping):
            raise ValueError(f"{label}_topology.edges[{index}] must be an object")
        source = raw.get("source_entity_key")
        target = raw.get("target_entity_key")
        relation = raw.get("relation")
        if source not in keys or target not in keys:
            raise ValueError(f"{label} topology edge references unknown entity")
        if not isinstance(relation, str) or not relation:
            raise ValueError("topology edge relation is required")
        edges.append(
            {
                "source_entity_key": str(source),
                "target_entity_key": str(target),
                "relation": relation,
                "directed": bool(raw.get("directed", False)),
            }
        )
    edges.sort(
        key=lambda item: (
            item["relation"],
            item["source_entity_key"],
            item["target_entity_key"],
            item["directed"],
        )
    )
    return {"snapshot_id": str(topology.get("snapshot_id", label)), "edges": edges}


def _normalize_role(
    role: Mapping[str, Any], source: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    if not isinstance(role, Mapping):
        raise ValueError("role must be an object")
    role_id = role.get("role_id")
    if not isinstance(role_id, str) or not role_id:
        raise ValueError("role.role_id is required")
    source_members_raw = role.get("source_members")
    if source_members_raw is None and isinstance(role.get("source_entity_key"), str):
        source_members_raw = [role["source_entity_key"]]
    if isinstance(source_members_raw, (str, bytes)) or not isinstance(
        source_members_raw, Sequence
    ):
        raise ValueError("role.source_members must be a non-empty list")
    source_members = list(source_members_raw)
    if not source_members or any(
        not isinstance(item, str) or not item for item in source_members
    ):
        raise ValueError("role.source_members must contain non-empty strings")
    if len(set(source_members)) != len(source_members):
        raise ValueError("role.source_members must be unique")
    shape = str(role.get("shape", "singleton" if len(source_members) == 1 else "set"))
    if shape not in {"singleton", "set", "chain"}:
        raise ValueError("role.shape must be singleton, set, or chain")
    if shape == "singleton" and len(source_members) != 1:
        raise ValueError("singleton role must have exactly one source member")
    oriented = bool(role.get("oriented", shape == "chain"))
    source_by_key = {str(item["entity_key"]): item for item in source}
    kinds_raw = role.get("target_member_kinds")
    if kinds_raw is None:
        fallback = role.get("target_entity_kind")
        kinds_raw = [
            fallback
            if isinstance(fallback, str) and fallback
            else source_by_key.get(key, {}).get("entity_kind", "")
            for key in source_members
        ]
    if isinstance(kinds_raw, (str, bytes)) or not isinstance(kinds_raw, Sequence):
        raise ValueError("role.target_member_kinds must be a list")
    kinds = list(kinds_raw)
    if len(kinds) == 1 and len(source_members) > 1:
        kinds *= len(source_members)
    if len(kinds) != len(source_members) or any(
        not isinstance(item, str) or not item for item in kinds
    ):
        raise ValueError("target_member_kinds must match source_members")
    inheritance = str(role.get("inheritance", "one_per_source"))
    if inheritance not in {"one_per_source", "all_descendants"}:
        raise ValueError("role.inheritance is invalid")
    if inheritance == "all_descendants" and shape != "set":
        raise ValueError("all_descendants inheritance requires a set role")
    relation = role.get("chain_relation")
    if relation is not None and (not isinstance(relation, str) or not relation):
        raise ValueError("chain_relation must be a non-empty string or null")
    fields_raw = role.get("observable_geometry_fields")
    if fields_raw is not None:
        if isinstance(fields_raw, (str, bytes)) or not isinstance(
            fields_raw, Sequence
        ):
            raise ValueError("observable_geometry_fields must be a list")
        fields = sorted({str(item) for item in fields_raw})
    else:
        fields = None
    tolerance = _finite_nonnegative(
        role.get("geometry_label_tolerance", 1.0e-9),
        "geometry_label_tolerance",
    )
    expected_cardinality_raw = role.get("expected_target_cardinality")
    expected_cardinality: int | None = None
    if expected_cardinality_raw is not None:
        if (
            isinstance(expected_cardinality_raw, bool)
            or not isinstance(expected_cardinality_raw, int)
            or expected_cardinality_raw < 1
        ):
            raise ValueError("expected_target_cardinality must be a positive integer")
        expected_cardinality = expected_cardinality_raw
    measure_raw = role.get("descendant_measure_constraint")
    measure: Dict[str, Any] | None = None
    if measure_raw is not None:
        if not isinstance(measure_raw, Mapping):
            raise ValueError("descendant_measure_constraint must be an object")
        field = measure_raw.get("field")
        if not isinstance(field, str) or not field:
            raise ValueError("descendant_measure_constraint.field is required")
        expected = measure_raw.get("expected_total")
        source_total = bool(measure_raw.get("use_source_total", expected is None))
        if expected is None and not source_total:
            raise ValueError("descendant measure needs expected_total or source total")
        normalized_expected = (
            None
            if expected is None
            else _finite_nonnegative(expected, "descendant_measure.expected_total")
        )
        measure = {
            "field": field,
            "expected_total": normalized_expected,
            "use_source_total": source_total,
            "absolute_tolerance": _finite_nonnegative(
                measure_raw.get("absolute_tolerance", 1.0e-9),
                "descendant_measure.absolute_tolerance",
            ),
        }
    return {
        "schema": ORBIT_ROLE_SCHEMA,
        "role_id": role_id,
        "physics_role": str(role.get("physics_role", role_id)),
        "source_members": source_members,
        "target_member_kinds": kinds,
        "shape": shape,
        "oriented": oriented,
        "inheritance": inheritance,
        "allow_merge": bool(
            role.get("allow_merge", shape == "set" and not oriented)
        ),
        "chain_relation": relation,
        "chain_relation_directed": bool(role.get("chain_relation_directed", False)),
        "use_lineage_labels": bool(role.get("use_lineage_labels", True)),
        "observable_geometry_fields": fields,
        "geometry_label_tolerance": tolerance,
        "expected_target_cardinality": expected_cardinality,
        "descendant_measure_constraint": measure,
    }


def _stable_lineage(
    entity: Mapping[str, Any], trust: Mapping[str, Any] | None
) -> set[str]:
    """Return only lineage authorized out-of-band for cross-edit identity.

    A token and a ``stable_across_edits`` Boolean are both caller-controlled.
    Eligibility additionally requires a recognized provenance type and an
    authority/source digest present in the evaluator-owned trust anchor.
    """

    if trust is None:
        return set()
    authorities = trust.get("lineage_authorities", {})
    provenance = entity.get("lineage_provenance", [])
    stable = {
        str(item["lineage_token"])
        for item in provenance
        if bool(item.get("stable_across_edits", False))
        and item.get("provenance_kind") in _TRUSTED_LINEAGE_PROVENANCE_KINDS
        and item.get("authority_id") in authorities
        and item.get("source_sha256")
        in authorities.get(item.get("authority_id"), set())
    }
    return stable.intersection(set(entity.get("lineage", [])))


def _descendant_coverage_failure(
    descendant_sets: Sequence[Sequence[str]],
    source_members: Sequence[Mapping[str, Any]],
    target_by_key: Mapping[str, Mapping[str, Any]],
    role: Mapping[str, Any],
) -> Tuple[str, Dict[str, Any]] | None:
    """Check an explicit split-coverage obligation for all-descendant roles.

    Discovering every *present* child with a lineage token does not prove that
    the target snapshot contains every actual child.  Therefore
    ``all_descendants`` cannot certify coverage from enumeration alone.  The
    role must bind either an expected cardinality or a conserved geometric
    measure, and every supplied obligation must pass.
    """

    if role["inheritance"] != "all_descendants":
        return None
    descendants = sorted(set(itertools.chain.from_iterable(descendant_sets)))
    expected_cardinality = role.get("expected_target_cardinality")
    measure = role.get("descendant_measure_constraint")
    if expected_cardinality is None and measure is None:
        return (
            "descendant_coverage_unproven",
            {
                "observed_descendants": descendants,
                "observed_cardinality": len(descendants),
                "required_discriminator": (
                    "expected_target_cardinality_or_conserved_descendant_measure"
                ),
            },
        )
    if expected_cardinality is not None and len(descendants) != expected_cardinality:
        return (
            "partial_descendant_omission",
            {
                "observed_descendants": descendants,
                "observed_cardinality": len(descendants),
                "expected_target_cardinality": expected_cardinality,
                "required_discriminator": "complete_descendant_manifest",
            },
        )
    if measure is None:
        return None
    field = str(measure["field"])
    target_values: List[float] = []
    for key in descendants:
        value = target_by_key[key].get("geometry", {}).get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return (
                "descendant_measure_unavailable",
                {
                    "entity_key": key,
                    "field": field,
                    "required_discriminator": "complete_descendant_measure_evidence",
                },
            )
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            return (
                "descendant_measure_unavailable",
                {
                    "entity_key": key,
                    "field": field,
                    "required_discriminator": "finite_nonnegative_descendant_measure",
                },
            )
        target_values.append(number)
    expected = measure.get("expected_total")
    if bool(measure.get("use_source_total", False)):
        source_values: List[float] = []
        for source in source_members:
            value = source.get("geometry", {}).get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return (
                    "source_measure_unavailable",
                    {
                        "source_member": source["entity_key"],
                        "field": field,
                        "required_discriminator": "source_measure_for_conservation",
                    },
                )
            source_values.append(float(value))
        expected = math.fsum(source_values)
    assert expected is not None
    observed = math.fsum(target_values)
    tolerance = float(measure["absolute_tolerance"])
    if abs(observed - float(expected)) > tolerance + _EPSILON:
        return (
            "partial_descendant_omission",
            {
                "observed_descendants": descendants,
                "measure_field": field,
                "observed_total": observed,
                "expected_total": float(expected),
                "absolute_tolerance": tolerance,
                "required_discriminator": "measure_complete_descendant_manifest",
            },
        )
    return None


def _descendant_coverage_certificate(role: Mapping[str, Any]) -> Dict[str, Any]:
    if role["inheritance"] != "all_descendants":
        return {"required": False, "basis": "not_all_descendants_inheritance"}
    if role.get("expected_target_cardinality") is not None:
        return {
            "required": True,
            "basis": "expected_target_cardinality",
            "expected_target_cardinality": role["expected_target_cardinality"],
        }
    measure = role["descendant_measure_constraint"]
    return {
        "required": True,
        "basis": "conserved_descendant_measure",
        "constraint": dict(measure),
    }


def _candidate_assignments(
    descendant_sets: Sequence[Sequence[str]],
    target_graph: Mapping[str, Any],
    role: Mapping[str, Any],
) -> List[Tuple[str, ...]]:
    if role["inheritance"] == "all_descendants":
        members = tuple(sorted(set(itertools.chain.from_iterable(descendant_sets))))
        return [members] if members else []
    assignments: set[Tuple[str, ...]] = set()
    for product in itertools.product(*descendant_sets):
        if not role["allow_merge"] and len(set(product)) != len(product):
            continue
        if role["shape"] == "chain" and not _is_chain(
            product,
            target_graph,
            role["chain_relation"],
            role["chain_relation_directed"],
        ):
            continue
        assignment = _canonical_assignment(
            product, role["shape"], role["oriented"]
        )
        if assignment:
            assignments.add(assignment)
    return sorted(assignments)


def _canonical_assignment(
    members: Sequence[str], shape: str, oriented: bool
) -> Tuple[str, ...]:
    if shape == "singleton":
        return (members[0],)
    if shape == "set" and not oriented:
        return tuple(sorted(set(members)))
    result = tuple(members)
    if shape == "chain" and not oriented:
        reverse = tuple(reversed(result))
        return min(result, reverse)
    return result


def _is_chain(
    members: Sequence[str],
    topology: Mapping[str, Any],
    relation: str | None,
    directed: bool,
) -> bool:
    if len(members) < 2:
        return True
    edges = topology["edges"]
    for left, right in zip(members, members[1:]):
        found = False
        for edge in edges:
            if relation is not None and edge["relation"] != relation:
                continue
            if edge["source_entity_key"] == left and edge["target_entity_key"] == right:
                found = True
                break
            if not directed and (
                edge["source_entity_key"] == right
                and edge["target_entity_key"] == left
            ):
                found = True
                break
        if not found:
            return False
    return True


def _graph_model(
    entities: Sequence[Mapping[str, Any]],
    topology: Mapping[str, Any],
    role: Mapping[str, Any],
    lineage_trust: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    nodes = [str(entity["entity_key"]) for entity in entities]
    labels = {
        str(entity["entity_key"]): _node_label(entity, role, lineage_trust)
        for entity in entities
    }
    adjacency: Dict[Tuple[str, str], Tuple[Tuple[str, int], ...]] = {}
    counts: Dict[Tuple[str, str], Counter[str]] = defaultdict(Counter)
    for edge in topology["edges"]:
        source = edge["source_entity_key"]
        target = edge["target_entity_key"]
        relation = edge["relation"]
        counts[(source, target)][f"out:{relation}"] += 1
        if edge["directed"]:
            counts[(target, source)][f"in:{relation}"] += 1
        else:
            counts[(target, source)][f"out:{relation}"] += 1
    for left in nodes:
        for right in nodes:
            adjacency[(left, right)] = tuple(sorted(counts[(left, right)].items()))
    signatures: Dict[str, Tuple[Any, ...]] = {}
    for node in nodes:
        outgoing = Counter()
        incoming = Counter()
        for other in nodes:
            outgoing.update(dict(adjacency[(node, other)]))
            incoming.update(dict(adjacency[(other, node)]))
        signatures[node] = (
            labels[node],
            tuple(sorted(outgoing.items())),
            tuple(sorted(incoming.items())),
            adjacency[(node, node)],
        )
    return {
        "nodes": tuple(sorted(nodes)),
        "labels": labels,
        "adjacency": adjacency,
        "signatures": signatures,
    }


def _node_label(
    entity: Mapping[str, Any],
    role: Mapping[str, Any],
    lineage_trust: Mapping[str, Any] | None,
) -> Tuple[Any, ...]:
    geometry = entity.get("geometry", {})
    requested_fields = role["observable_geometry_fields"]
    if requested_fields is None:
        fields = sorted(
            key for key in geometry if key.lower() not in _COORDINATE_FIELDS
        )
    else:
        fields = [key for key in requested_fields if key in geometry]
    tolerance = float(role["geometry_label_tolerance"])
    geometry_label = tuple(
        (field, _quantized_value(geometry[field], tolerance)) for field in fields
    )
    lineage_label: Tuple[str, ...] = ()
    if role["use_lineage_labels"]:
        lineage_label = tuple(sorted(_stable_lineage(entity, lineage_trust)))
    physics_labels = tuple(
        sorted(
            (
                str(key),
                _quantized_value(value, tolerance),
            )
            for key, value in entity.get("physics_labels", {}).items()
        )
    )
    return (
        str(entity["entity_kind"]),
        lineage_label,
        geometry_label,
        physics_labels,
    )


def _quantized_value(value: Any, tolerance: float) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if tolerance <= 0.0:
            return value
        return int(round(value / tolerance))
    if isinstance(value, list):
        return tuple(_quantized_value(item, tolerance) for item in value)
    if isinstance(value, dict):
        return tuple(
            sorted(
                (str(key), _quantized_value(item, tolerance))
                for key, item in value.items()
            )
        )
    return str(value)


def _assignment_orbits(
    graph: Mapping[str, Any],
    assignments: Sequence[Tuple[str, ...]],
    shape: str,
    oriented: bool,
) -> Tuple[List[List[int]], List[Dict[str, Any]]]:
    parent = list(range(len(assignments)))
    witnesses: List[Dict[str, Any]] = []

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left in range(len(assignments)):
        for right in range(left + 1, len(assignments)):
            mapping = _find_assignment_automorphism(
                graph, assignments[left], assignments[right], shape, oriented
            )
            if mapping is not None:
                union(left, right)
                witnesses.append(
                    {
                        "from_assignment_id": _assignment_id(assignments[left]),
                        "to_assignment_id": _assignment_id(assignments[right]),
                        "node_map": {
                            key: mapping[key] for key in sorted(mapping)
                        },
                    }
                )
    grouped: Dict[int, List[int]] = defaultdict(list)
    for index in range(len(assignments)):
        grouped[find(index)].append(index)
    orbits = sorted(
        (sorted(items) for items in grouped.values()),
        key=lambda items: tuple(assignments[index] for index in items),
    )
    witnesses.sort(
        key=lambda item: (
            item["from_assignment_id"], item["to_assignment_id"]
        )
    )
    return orbits, witnesses


def _find_assignment_automorphism(
    graph: Mapping[str, Any],
    left: Tuple[str, ...],
    right: Tuple[str, ...],
    shape: str,
    oriented: bool,
) -> Dict[str, str] | None:
    if shape == "set" and not oriented:
        return _find_automorphism(graph, {}, (set(left), set(right)))
    targets = [right]
    if shape == "chain" and not oriented:
        targets.append(tuple(reversed(right)))
    for target in targets:
        fixed: Dict[str, str] = {}
        valid = True
        for source_node, target_node in zip(left, target):
            prior = fixed.get(source_node)
            if prior is not None and prior != target_node:
                valid = False
                break
            if target_node in fixed.values() and prior != target_node:
                valid = False
                break
            fixed[source_node] = target_node
        if valid:
            result = _find_automorphism(graph, fixed, None)
            if result is not None:
                return result
    return None


def _find_automorphism(
    graph: Mapping[str, Any],
    fixed: Mapping[str, str],
    set_constraint: Tuple[set[str], set[str]] | None,
) -> Dict[str, str] | None:
    nodes: Tuple[str, ...] = graph["nodes"]
    signatures: Mapping[str, Any] = graph["signatures"]
    adjacency: Mapping[Tuple[str, str], Any] = graph["adjacency"]
    mapping: Dict[str, str] = {}
    inverse: Dict[str, str] = {}

    def allowed(source: str, target: str) -> bool:
        if signatures[source] != signatures[target]:
            return False
        if set_constraint is not None:
            domain_set, codomain_set = set_constraint
            if (source in domain_set) != (target in codomain_set):
                return False
        return True

    def consistent(source: str, target: str) -> bool:
        if adjacency[(source, source)] != adjacency[(target, target)]:
            return False
        for old_source, old_target in mapping.items():
            if adjacency[(source, old_source)] != adjacency[(target, old_target)]:
                return False
            if adjacency[(old_source, source)] != adjacency[(old_target, target)]:
                return False
        return True

    for source, target in sorted(fixed.items()):
        if source not in nodes or target not in nodes:
            return None
        if source in mapping and mapping[source] != target:
            return None
        if target in inverse and inverse[target] != source:
            return None
        if not allowed(source, target) or not consistent(source, target):
            return None
        mapping[source] = target
        inverse[target] = source

    candidates = {
        source: tuple(
            target
            for target in nodes
            if allowed(source, target)
        )
        for source in nodes
    }

    def search() -> bool:
        if len(mapping) == len(nodes):
            return True
        best_source: str | None = None
        best_targets: List[str] | None = None
        for source in nodes:
            if source in mapping:
                continue
            viable = [
                target
                for target in candidates[source]
                if target not in inverse and consistent(source, target)
            ]
            if not viable:
                return False
            if best_targets is None or len(viable) < len(best_targets):
                best_source = source
                best_targets = viable
        assert best_source is not None and best_targets is not None
        for target in best_targets:
            mapping[best_source] = target
            inverse[target] = best_source
            if search():
                return True
            del mapping[best_source]
            del inverse[target]
        return False

    return dict(mapping) if search() else None


def attest_active_probe(
    source_entities: Sequence[Mapping[str, Any]],
    source_topology: Mapping[str, Any],
    target_entities: Sequence[Mapping[str, Any]],
    target_topology: Mapping[str, Any],
    role: Mapping[str, Any],
    probe: Mapping[str, Any],
    *,
    evaluator_id: str,
    key_id: str,
    hmac_key: bytes | str,
    oracle_source_sha256: str,
    observed_response: Sequence[float] | None = None,
) -> Dict[str, Any]:
    """Evaluator-side helper that seals a replayable active-probe artifact.

    The HMAC key is a trust-boundary secret and is never placed in the returned
    probe.  The attestation binds the oracle source, source and target
    snapshots, normalized role, validity domain, response samples, reducer,
    uncertainty, cost, noise model, and optional observed response.
    """

    if not isinstance(probe, Mapping):
        raise ValueError("probe must be an object")
    if not isinstance(evaluator_id, str) or not evaluator_id:
        raise ValueError("evaluator_id is required")
    if not isinstance(key_id, str) or not key_id:
        raise ValueError("key_id is required")
    if not _is_sha256(oracle_source_sha256):
        raise ValueError("oracle_source_sha256 must be 64 lowercase hex characters")
    source = _normalize_entities(source_entities, "source")
    target = _normalize_entities(target_entities, "target")
    source_graph = _normalize_topology(source_topology, source, "source")
    target_graph = _normalize_topology(target_topology, target, "target")
    normalized_role = _normalize_role(role, source)
    source_sha256 = _digest({"entities": source, "topology": source_graph})
    target_sha256 = _digest({"entities": target, "topology": target_graph})
    role_sha256 = _digest(normalized_role)
    probe_id = probe.get("probe_id")
    oracle_id = probe.get("oracle_id")
    validity_domain = probe.get("validity_domain")
    if not isinstance(probe_id, str) or not probe_id:
        raise ValueError("probe_id is required")
    if not isinstance(oracle_id, str) or not oracle_id:
        raise ValueError("oracle_id is required")
    if not isinstance(validity_domain, str) or not validity_domain.strip():
        raise ValueError("validity_domain is required")
    if not bool(probe.get("independent_oracle", False)):
        raise ValueError("evaluator may only attest an independent oracle")
    cost = _finite_nonnegative(probe.get("cost", 0.0), f"{probe_id}.cost")
    noise = _finite_nonnegative(
        probe.get("noise_bound", 0.0), f"{probe_id}.noise_bound"
    )
    rows_raw = probe.get("responses", [])
    if isinstance(rows_raw, (str, bytes)) or not isinstance(rows_raw, Sequence):
        raise ValueError("probe.responses must be a list")
    replay_rows: List[Dict[str, Any]] = []
    declared_rows: List[Dict[str, Any]] = []
    for index, raw in enumerate(rows_raw):
        if not isinstance(raw, Mapping):
            raise ValueError("probe responses must be objects")
        identity: Dict[str, Any]
        if isinstance(raw.get("assignment_id"), str):
            identity = {"assignment_id": raw["assignment_id"]}
        else:
            members = raw.get("assignment")
            if isinstance(members, (str, bytes)) or not isinstance(
                members, Sequence
            ):
                raise ValueError("probe response needs assignment_id or assignment")
            if any(not isinstance(member, str) for member in members):
                raise ValueError("probe assignment members must be strings")
            canonical = _canonical_assignment(
                tuple(members), normalized_role["shape"], normalized_role["oriented"]
            )
            identity = {"assignment": list(canonical)}
        samples_raw = raw.get("samples")
        if samples_raw is None:
            samples_raw = [raw.get("signature")]
        samples = _numeric_matrix(samples_raw, f"{probe_id}.responses[{index}].samples")
        replayed_signature = _componentwise_mean(samples)
        if raw.get("signature") is not None:
            declared = _numeric_vector(
                raw.get("signature"),
                f"{probe_id}.responses[{index}].signature",
            )
            if declared != replayed_signature:
                raise ValueError("declared signature does not equal replayed sample mean")
        uncertainty = _finite_nonnegative(
            raw.get("uncertainty", 0.0),
            f"{probe_id}.responses[{index}].uncertainty",
        )
        replay_rows.append(
            {
                **identity,
                "samples": samples,
                "uncertainty": uncertainty,
            }
        )
        declared_rows.append(
            {
                **identity,
                "signature": replayed_signature,
                "uncertainty": uncertainty,
            }
        )
    signed_observation = (
        None
        if observed_response is None
        else _numeric_vector(observed_response, "observed_response")
    )
    replay = {
        "schema": PROBE_REPLAY_SCHEMA,
        "response_semantics": "componentwise-sample-mean-plus-linf-bounds/1.0",
        "probe_id": probe_id,
        "oracle_id": oracle_id,
        "oracle_source_sha256": oracle_source_sha256,
        "independent_oracle": True,
        "validity_domain": validity_domain,
        "cost": cost,
        "noise_bound": noise,
        "source_snapshot_sha256": source_sha256,
        "target_snapshot_sha256": target_sha256,
        "role_sha256": role_sha256,
        "responses": replay_rows,
        "observed_response": signed_observation,
    }
    artifact_sha256 = _digest(replay)
    payload = _attestation_payload(
        evaluator_id,
        key_id,
        probe_id,
        oracle_id,
        oracle_source_sha256,
        artifact_sha256,
        source_sha256,
        target_sha256,
        role_sha256,
    )
    signature = hmac.new(
        _secret_bytes(hmac_key),
        _canonical_bytes(payload),
        hashlib.sha256,
    ).hexdigest()
    result = dict(probe)
    result.pop("evaluator_attested", None)
    result.update(
        {
            "schema": ACTIVE_PROBE_SCHEMA,
            "probe_id": probe_id,
            "oracle_id": oracle_id,
            "independent_oracle": True,
            "validity_domain": validity_domain,
            "cost": cost,
            "noise_bound": noise,
            "responses": declared_rows,
            "semantic_replay": replay,
            "attestation": {
                "schema": PROBE_ATTESTATION_SCHEMA,
                "evaluator_id": evaluator_id,
                "key_id": key_id,
                "oracle_source_sha256": oracle_source_sha256,
                "artifact_sha256": artifact_sha256,
                "signature_hmac_sha256": signature,
            },
        }
    )
    return result


def _normalize_evaluator_trust(
    trust: Mapping[str, Any] | None,
) -> Dict[str, Any] | None:
    if trust is None:
        return None
    if not isinstance(trust, Mapping):
        raise ValueError("evaluator_trust must be an object")
    evaluator_id = trust.get("evaluator_id")
    if not isinstance(evaluator_id, str) or not evaluator_id:
        raise ValueError("evaluator_trust.evaluator_id is required")
    keys_raw = trust.get("keys")
    if not isinstance(keys_raw, Mapping) or not keys_raw:
        raise ValueError("evaluator_trust.keys must be a non-empty object")
    keys: Dict[str, bytes] = {}
    for key_id, secret in keys_raw.items():
        if not isinstance(key_id, str) or not key_id:
            raise ValueError("evaluator trust key IDs must be non-empty strings")
        keys[key_id] = _secret_bytes(secret)
    sources_raw = trust.get("trusted_oracle_sources")
    if not isinstance(sources_raw, Mapping) or not sources_raw:
        raise ValueError("trusted_oracle_sources must be a non-empty object")
    sources: Dict[str, set[str]] = {}
    for oracle_id, hashes_raw in sources_raw.items():
        if not isinstance(oracle_id, str) or not oracle_id:
            raise ValueError("trusted oracle IDs must be non-empty strings")
        if isinstance(hashes_raw, (str, bytes)) or not isinstance(
            hashes_raw, Sequence
        ):
            raise ValueError("trusted oracle sources must be lists")
        hashes = {str(item) for item in hashes_raw}
        if not hashes or any(not _is_sha256(item) for item in hashes):
            raise ValueError("trusted oracle source hashes must be lowercase SHA-256")
        sources[oracle_id] = hashes
    lineage_raw = trust.get("trusted_lineage_authorities", {})
    if not isinstance(lineage_raw, Mapping):
        raise ValueError("trusted_lineage_authorities must be an object")
    lineage_authorities: Dict[str, set[str]] = {}
    for authority_id, hashes_raw in lineage_raw.items():
        if not isinstance(authority_id, str) or not authority_id:
            raise ValueError("lineage authority IDs must be non-empty strings")
        if isinstance(hashes_raw, (str, bytes)) or not isinstance(
            hashes_raw, Sequence
        ):
            raise ValueError("trusted lineage authority sources must be lists")
        hashes = {str(item) for item in hashes_raw}
        if not hashes or any(not _is_sha256(item) for item in hashes):
            raise ValueError("lineage authority hashes must be lowercase SHA-256")
        lineage_authorities[authority_id] = hashes
    return {
        "evaluator_id": evaluator_id,
        "keys": keys,
        "sources": sources,
        "lineage_authorities": lineage_authorities,
    }


def _public_trust_commitment(trust: Mapping[str, Any] | None) -> str | None:
    if trust is None:
        return None
    public = {
        "evaluator_id": trust["evaluator_id"],
        "key_ids": sorted(trust["keys"]),
        "trusted_oracle_sources": {
            oracle_id: sorted(hashes)
            for oracle_id, hashes in sorted(trust["sources"].items())
        },
        "trusted_lineage_authorities": {
            authority_id: sorted(hashes)
            for authority_id, hashes in sorted(
                trust["lineage_authorities"].items()
            )
        },
    }
    return _digest(public)


def _normalize_probes(
    probes: Sequence[Mapping[str, Any]],
    assignments: Sequence[Mapping[str, Any]],
    role: Mapping[str, Any],
    commitments: Mapping[str, Any],
    evaluator_trust: Mapping[str, Any] | None,
    observations: Mapping[str, Sequence[float]],
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, str]],
    Dict[str, List[float]],
    List[Dict[str, str]],
]:
    if isinstance(probes, (str, bytes)) or not isinstance(probes, Sequence):
        raise ValueError("candidate_probes must be a sequence")
    if len(probes) > MAX_PROBES:
        raise ValueError(f"candidate_probes exceeds {MAX_PROBES}")
    known = {str(item["assignment_id"]): item for item in assignments}
    members_to_id = {
        _assignment_id(tuple(item["members"])): str(item["assignment_id"])
        for item in assignments
    }
    normalized: List[Dict[str, Any]] = []
    rejected: List[Dict[str, str]] = []
    trusted_observations: Dict[str, List[float]] = {}
    rejected_observations: List[Dict[str, str]] = []
    seen: set[str] = set()
    processed_observations: set[str] = set()
    for index, raw in enumerate(probes):
        if not isinstance(raw, Mapping):
            raise ValueError(f"candidate_probes[{index}] must be an object")
        probe_id = raw.get("probe_id")
        if not isinstance(probe_id, str) or not probe_id:
            raise ValueError("probe_id is required")
        if probe_id in seen:
            raise ValueError(f"duplicate probe_id: {probe_id}")
        seen.add(probe_id)
        if raw.get("schema", ACTIVE_PROBE_SCHEMA) != ACTIVE_PROBE_SCHEMA:
            rejected.append({"probe_id": probe_id, "reason": "wrong_schema"})
            continue
        replay, attestation_summary, error = _verified_probe_replay(
            raw, commitments, evaluator_trust
        )
        if error is not None:
            rejected.append({"probe_id": probe_id, "reason": error})
            continue
        assert replay is not None and attestation_summary is not None
        derived = _responses_from_replay(
            replay["responses"], probe_id, known, members_to_id, role
        )
        declared = _declared_responses(
            raw.get("responses", []), probe_id, known, members_to_id, role
        )
        if derived != declared:
            rejected.append(
                {"probe_id": probe_id, "reason": "semantic_replay_mismatch"}
            )
            continue
        if set(derived) != set(known):
            rejected.append(
                {"probe_id": probe_id, "reason": "incomplete_response_signatures"}
            )
            continue
        normalized.append(
            {
                "schema": ACTIVE_PROBE_SCHEMA,
                "probe_id": probe_id,
                "cost": float(replay["cost"]),
                "noise_bound": float(replay["noise_bound"]),
                "validity_domain": replay["validity_domain"],
                "oracle_id": replay["oracle_id"],
                "independent_oracle": True,
                "attestation_verified": True,
                "attestation": attestation_summary,
                "responses": derived,
            }
        )
        if probe_id in observations:
            processed_observations.add(probe_id)
            signed_observation = replay.get("observed_response")
            if signed_observation is None:
                rejected_observations.append(
                    {
                        "probe_id": probe_id,
                        "reason": "observation_not_bound_to_attested_artifact",
                    }
                )
            elif list(observations[probe_id]) != list(signed_observation):
                rejected_observations.append(
                    {
                        "probe_id": probe_id,
                        "reason": "observation_artifact_mismatch",
                    }
                )
            else:
                trusted_observations[probe_id] = list(signed_observation)
    for probe_id in sorted(set(observations).difference(processed_observations)):
        rejected_observations.append(
            {"probe_id": probe_id, "reason": "no_verified_probe_artifact"}
        )
    normalized.sort(key=lambda item: (item["cost"], item["probe_id"]))
    rejected.sort(key=lambda item: (item["probe_id"], item["reason"]))
    rejected_observations.sort(
        key=lambda item: (item["probe_id"], item["reason"])
    )
    return normalized, rejected, trusted_observations, rejected_observations


def _verified_probe_replay(
    raw: Mapping[str, Any],
    commitments: Mapping[str, Any],
    trust: Mapping[str, Any] | None,
) -> Tuple[Dict[str, Any] | None, Dict[str, Any] | None, str | None]:
    if trust is None:
        return None, None, "missing_evaluator_trust_anchor"
    replay = raw.get("semantic_replay")
    attestation = raw.get("attestation")
    if not isinstance(replay, Mapping) or not isinstance(attestation, Mapping):
        return None, None, "missing_cryptographic_attestation"
    if replay.get("schema") != PROBE_REPLAY_SCHEMA:
        return None, None, "wrong_semantic_replay_schema"
    if attestation.get("schema") != PROBE_ATTESTATION_SCHEMA:
        return None, None, "wrong_attestation_schema"
    artifact_sha256 = _digest(replay)
    if attestation.get("artifact_sha256") != artifact_sha256:
        return None, None, "artifact_digest_mismatch"
    probe_id = raw.get("probe_id")
    oracle_id = raw.get("oracle_id")
    expected_fields = {
        "probe_id": probe_id,
        "oracle_id": oracle_id,
        "source_snapshot_sha256": commitments["source_sha256"],
        "target_snapshot_sha256": commitments["target_sha256"],
        "role_sha256": commitments["role_sha256"],
    }
    if any(replay.get(key) != value for key, value in expected_fields.items()):
        return None, None, "probe_artifact_context_mismatch"
    if replay.get("response_semantics") != (
        "componentwise-sample-mean-plus-linf-bounds/1.0"
    ):
        return None, None, "unsupported_response_semantics"
    if not bool(replay.get("independent_oracle", False)):
        return None, None, "oracle_not_independent"
    for field in ("validity_domain",):
        if raw.get(field) != replay.get(field):
            return None, None, "probe_artifact_field_mismatch"
    try:
        if _finite_nonnegative(raw.get("cost"), "probe.cost") != _finite_nonnegative(
            replay.get("cost"), "replay.cost"
        ):
            return None, None, "probe_artifact_field_mismatch"
        if _finite_nonnegative(
            raw.get("noise_bound"), "probe.noise_bound"
        ) != _finite_nonnegative(replay.get("noise_bound"), "replay.noise_bound"):
            return None, None, "probe_artifact_field_mismatch"
    except ValueError:
        return None, None, "invalid_probe_numeric_contract"
    evaluator_id = attestation.get("evaluator_id")
    key_id = attestation.get("key_id")
    source_sha256 = attestation.get("oracle_source_sha256")
    signature = attestation.get("signature_hmac_sha256")
    if evaluator_id != trust["evaluator_id"]:
        return None, None, "untrusted_evaluator_id"
    if not isinstance(key_id, str) or key_id not in trust["keys"]:
        return None, None, "untrusted_evaluator_key"
    if not isinstance(oracle_id, str) or oracle_id not in trust["sources"]:
        return None, None, "untrusted_oracle_id"
    if source_sha256 not in trust["sources"][oracle_id]:
        return None, None, "untrusted_oracle_source"
    if replay.get("oracle_source_sha256") != source_sha256:
        return None, None, "oracle_source_artifact_mismatch"
    if not _is_sha256(signature):
        return None, None, "invalid_attestation_signature"
    payload = _attestation_payload(
        evaluator_id,
        key_id,
        str(probe_id),
        oracle_id,
        source_sha256,
        artifact_sha256,
        commitments["source_sha256"],
        commitments["target_sha256"],
        commitments["role_sha256"],
    )
    expected_signature = hmac.new(
        trust["keys"][key_id], _canonical_bytes(payload), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(signature, expected_signature):
        return None, None, "invalid_attestation_signature"
    summary = {
        "schema": PROBE_ATTESTATION_SCHEMA,
        "evaluator_id": evaluator_id,
        "key_id": key_id,
        "oracle_source_sha256": source_sha256,
        "artifact_sha256": artifact_sha256,
        "signature_hmac_sha256": signature,
        "source_snapshot_sha256": commitments["source_sha256"],
        "target_snapshot_sha256": commitments["target_sha256"],
        "role_sha256": commitments["role_sha256"],
    }
    return dict(replay), summary, None


def _responses_from_replay(
    rows: Any,
    probe_id: str,
    known: Mapping[str, Any],
    members_to_id: Mapping[str, str],
    role: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise ValueError("semantic replay responses must be a list")
    result: Dict[str, Dict[str, Any]] = {}
    dimension: int | None = None
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError("semantic replay responses must be objects")
        assignment_id = _response_assignment_id(row, known, members_to_id, role)
        samples = _numeric_matrix(
            row.get("samples"), f"{probe_id}.replay[{index}].samples"
        )
        signature = _componentwise_mean(samples)
        if dimension is None:
            dimension = len(signature)
        elif len(signature) != dimension:
            raise ValueError(f"{probe_id} replay response dimensions do not match")
        if assignment_id in result:
            raise ValueError(f"duplicate replay response for {assignment_id}")
        result[assignment_id] = {
            "signature": signature,
            "uncertainty": _finite_nonnegative(
                row.get("uncertainty", 0.0),
                f"{probe_id}.replay[{index}].uncertainty",
            ),
        }
    return result


def _declared_responses(
    rows: Any,
    probe_id: str,
    known: Mapping[str, Any],
    members_to_id: Mapping[str, str],
    role: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise ValueError(f"{probe_id}.responses must be a list")
    result: Dict[str, Dict[str, Any]] = {}
    dimension: int | None = None
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError("probe responses must be objects")
        assignment_id = _response_assignment_id(row, known, members_to_id, role)
        signature = _numeric_vector(
            row.get("signature"), f"{probe_id}.responses[{index}].signature"
        )
        if dimension is None:
            dimension = len(signature)
        elif len(signature) != dimension:
            raise ValueError(f"{probe_id} response dimensions do not match")
        if assignment_id in result:
            raise ValueError(f"duplicate response for {assignment_id}")
        result[assignment_id] = {
            "signature": signature,
            "uncertainty": _finite_nonnegative(
                row.get("uncertainty", 0.0),
                f"{probe_id}.responses[{index}].uncertainty",
            ),
        }
    return result


def _response_assignment_id(
    row: Mapping[str, Any],
    known: Mapping[str, Any],
    members_to_id: Mapping[str, str],
    role: Mapping[str, Any],
) -> str:
    assignment_id = row.get("assignment_id")
    if assignment_id is None:
        members = row.get("assignment")
        if isinstance(members, (str, bytes)) or not isinstance(members, Sequence):
            raise ValueError("probe response needs assignment_id or assignment")
        if any(not isinstance(member, str) for member in members):
            raise ValueError("probe assignment members must be strings")
        canonical = _canonical_assignment(
            tuple(members), str(role["shape"]), bool(role["oriented"])
        )
        assignment_id = members_to_id.get(_assignment_id(canonical))
    if not isinstance(assignment_id, str) or assignment_id not in known:
        raise ValueError("probe response references unknown assignment")
    return assignment_id


def _attestation_payload(
    evaluator_id: str,
    key_id: str,
    probe_id: str,
    oracle_id: str,
    oracle_source_sha256: str,
    artifact_sha256: str,
    source_snapshot_sha256: str,
    target_snapshot_sha256: str,
    role_sha256: str,
) -> Dict[str, str]:
    return {
        "schema": PROBE_ATTESTATION_PAYLOAD_SCHEMA,
        "evaluator_id": evaluator_id,
        "key_id": key_id,
        "probe_id": probe_id,
        "oracle_id": oracle_id,
        "oracle_source_sha256": oracle_source_sha256,
        "artifact_sha256": artifact_sha256,
        "source_snapshot_sha256": source_snapshot_sha256,
        "target_snapshot_sha256": target_snapshot_sha256,
        "role_sha256": role_sha256,
    }


def _minimum_cost_probe_plan(
    probes: Sequence[Mapping[str, Any]],
    assignments: Sequence[Mapping[str, Any]],
) -> Dict[str, Any] | None:
    assignment_ids = [str(item["assignment_id"]) for item in assignments]
    pairs = list(itertools.combinations(assignment_ids, 2))
    if not pairs:
        return None
    full_mask = (1 << len(pairs)) - 1
    masks: List[Tuple[Mapping[str, Any], int, Dict[str, float]]] = []
    for probe in probes:
        mask = 0
        margins: Dict[str, float] = {}
        for index, (left, right) in enumerate(pairs):
            left_response = probe["responses"][left]
            right_response = probe["responses"][right]
            distance = _linf_distance(
                left_response["signature"], right_response["signature"]
            )
            required = (
                float(left_response["uncertainty"])
                + float(right_response["uncertainty"])
                + 2.0 * float(probe["noise_bound"])
            )
            margin = distance - required
            margins[f"{left}|{right}"] = margin
            if margin > _EPSILON:
                mask |= 1 << index
        if mask:
            masks.append((probe, mask, margins))
    # Dynamic programming over separated assignment pairs gives an exact
    # minimum-cost plan without enumerating all probe subsets.
    states: Dict[int, Tuple[float, Tuple[str, ...], Tuple[int, ...]]] = {
        0: (0.0, (), ())
    }
    for probe_index, (probe, mask, _margins) in enumerate(masks):
        next_states = dict(states)
        for covered, (cost, ids, indices) in states.items():
            new_mask = covered | mask
            candidate = (
                cost + float(probe["cost"]),
                ids + (str(probe["probe_id"]),),
                indices + (probe_index,),
            )
            prior = next_states.get(new_mask)
            if prior is None or _plan_key(candidate) < _plan_key(prior):
                next_states[new_mask] = candidate
        states = next_states
    result = states.get(full_mask)
    if result is None:
        return None
    total_cost, probe_ids, selected_indices = result
    selected_probes = [masks[index][0] for index in selected_indices]
    minimum_margin = math.inf
    for pair_index in range(len(pairs)):
        pair_margin = max(
            masks[index][2][
                f"{pairs[pair_index][0]}|{pairs[pair_index][1]}"
            ]
            for index in selected_indices
        )
        minimum_margin = min(minimum_margin, pair_margin)
    return {
        "schema": ACTIVE_PROBE_PLAN_SCHEMA,
        "probe_ids": list(probe_ids),
        "selected_probe_id": probe_ids[0] if len(probe_ids) == 1 else None,
        "total_cost": total_cost,
        "probe_count": len(probe_ids),
        "separated_pair_count": len(pairs),
        "minimum_certified_separation_margin": minimum_margin,
        "optimality": "exact_minimum_total_cost_over_supplied_probe_library",
        "tie_break": "fewest_probes_then_lexicographic_probe_ids",
        "verified_attestations": [
            dict(probe["attestation"]) for probe in selected_probes
        ],
    }


def _plan_key(
    plan: Tuple[float, Tuple[str, ...], Tuple[int, ...]]
) -> Tuple[float, int, Tuple[str, ...]]:
    return (plan[0], len(plan[1]), plan[1])


def _surviving_assignments(
    assignments: Sequence[Mapping[str, Any]],
    probes: Sequence[Mapping[str, Any]],
    plan: Mapping[str, Any],
    observations: Mapping[str, Sequence[float]],
) -> List[Dict[str, Any]]:
    by_id = {str(probe["probe_id"]): probe for probe in probes}
    survivors: List[Dict[str, Any]] = []
    for assignment in assignments:
        assignment_id = str(assignment["assignment_id"])
        compatible = True
        for probe_id in plan["probe_ids"]:
            if probe_id not in observations:
                continue
            probe = by_id[probe_id]
            expected = probe["responses"][assignment_id]
            observed = list(observations[probe_id])
            if len(observed) != len(expected["signature"]):
                compatible = False
                break
            allowed = float(probe["noise_bound"]) + float(expected["uncertainty"])
            if _linf_distance(observed, expected["signature"]) > allowed + _EPSILON:
                compatible = False
                break
        if compatible:
            survivors.append(dict(assignment))
    return survivors


def _symmetry_discriminator(
    role: Mapping[str, Any],
    assignments: Sequence[Mapping[str, Any]],
    plan: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    if role["oriented"] and role["shape"] in {"set", "chain"}:
        kind = "orientation_anchor_or_active_response"
        suggestion = "directional excitation with signed phase/polarization response"
    else:
        kind = "symmetry_breaking_physical_response"
        suggestion = "asymmetric excitation/readout outside the static graph labels"
    result: Dict[str, Any] = {
        "schema": MISSING_DISCRIMINATOR_SCHEMA,
        "kind": kind,
        "minimum_new_discriminator_count_lower_bound": 1,
        "lower_bound_reason": (
            "a witnessed non-trivial labeled-graph automorphism maps the candidates; "
            "zero new invariant predicates cannot separate them"
        ),
        "candidate_assignment_ids": [
            str(item["assignment_id"]) for item in assignments
        ],
        "suggested_discriminator": suggestion,
    }
    if plan is not None:
        result.update(
            {
                "minimum_supplied_probe_plan_cost": plan["total_cost"],
                "minimum_supplied_probe_count": plan["probe_count"],
                "selected_probe_ids": list(plan["probe_ids"]),
                "upper_bound_reason": (
                    "selected response signatures separate every candidate pair "
                    "after certified noise and uncertainty margins"
                ),
            }
        )
        if plan["probe_count"] == 1:
            result["minimum_new_discriminator_count"] = 1
            result["minimality_proved"] = True
    return result


def _base_report(
    commitments: Mapping[str, Any],
    role: Mapping[str, Any],
    terminal: Terminal,
    assignments: Sequence[Mapping[str, Any]],
    orbits: Sequence[Mapping[str, Any]],
    *,
    selected_assignment: Mapping[str, Any] | None,
    certificate: Mapping[str, Any],
    minimal_missing_discriminator: Mapping[str, Any] | None,
    active_probe_plan: Mapping[str, Any] | None,
    automorphism_witnesses: Sequence[Mapping[str, Any]],
    rejected_probes: Sequence[Mapping[str, Any]] = (),
    rejected_observations: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    return {
        "schema": ORBIT_REPORT_SCHEMA,
        "algorithm": ALGORITHM,
        "terminal": terminal,
        "role_id": role["role_id"],
        "physics_role": role["physics_role"],
        "role_shape": role["shape"],
        "oriented": role["oriented"],
        "commitments": dict(commitments),
        "candidate_assignments": list(assignments),
        "automorphism_orbits": list(orbits),
        "automorphism_witnesses": list(automorphism_witnesses),
        "selected_assignment": (
            dict(selected_assignment) if selected_assignment is not None else None
        ),
        "certificate": dict(certificate),
        "minimal_missing_discriminator": (
            dict(minimal_missing_discriminator)
            if minimal_missing_discriminator is not None
            else None
        ),
        "active_probe_plan": (
            dict(active_probe_plan) if active_probe_plan is not None else None
        ),
        "rejected_probes": list(rejected_probes),
        "rejected_observations": list(rejected_observations),
        "active_probe_trust_policy": (
            "evaluator-hmac-source-artifact-binding-plus-semantic-replay"
        ),
        "ordinal_entity_id_fallback_used": False,
    }


def _unresolved_report(
    commitments: Mapping[str, Any],
    role: Mapping[str, Any],
    reason: str,
    details: Mapping[str, Any],
) -> Dict[str, Any]:
    discriminator = {
        "schema": MISSING_DISCRIMINATOR_SCHEMA,
        "kind": details.get("required_discriminator", "additional_role_evidence"),
        "minimum_new_discriminator_count": 1,
        "lower_bound_reason": reason,
        "details": dict(details),
    }
    return _finalize(
        _base_report(
            commitments,
            role,
            TERMINAL_UNRESOLVED,
            [],
            [],
            selected_assignment=None,
            certificate={
                "schema": UNRESOLVED_CERTIFICATE_SCHEMA,
                "reason": reason,
                "details": dict(details),
                "ordinal_entity_id_fallback_used": False,
            },
            minimal_missing_discriminator=discriminator,
            active_probe_plan=None,
            automorphism_witnesses=[],
        )
    )


def _normalize_observations(
    observations: Mapping[str, Sequence[float]],
) -> Dict[str, List[float]]:
    if not isinstance(observations, Mapping):
        raise ValueError("observations must be an object")
    return {
        str(probe_id): _numeric_vector(value, f"observation[{probe_id}]")
        for probe_id, value in sorted(observations.items())
    }


def _numeric_vector(value: Any, label: str) -> List[float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"{label} must be a non-empty numeric list")
    result: List[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{label} must contain only numbers")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"{label} must be finite")
        result.append(number)
    return result


def _numeric_matrix(value: Any, label: str) -> List[List[float]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"{label} must be a non-empty list of numeric vectors")
    result = [
        _numeric_vector(row, f"{label}[{index}]") for index, row in enumerate(value)
    ]
    dimension = len(result[0])
    if any(len(row) != dimension for row in result):
        raise ValueError(f"{label} vectors must have equal dimensions")
    return result


def _componentwise_mean(samples: Sequence[Sequence[float]]) -> List[float]:
    if not samples:
        raise ValueError("cannot replay an empty response sample set")
    dimension = len(samples[0])
    if any(len(sample) != dimension for sample in samples):
        raise ValueError("response samples have different dimensions")
    return [
        math.fsum(float(sample[index]) for sample in samples) / len(samples)
        for index in range(dimension)
    ]


def _linf_distance(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("response vectors have different dimensions")
    return max(abs(float(a) - float(b)) for a, b in zip(left, right))


def _assignment_id(assignment: Tuple[str, ...]) -> str:
    return "assignment-" + _digest(list(assignment))[:16]


def _normalize_json_value(value: Any, label: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} contains a non-finite number")
        return value
    if isinstance(value, list):
        return [_normalize_json_value(item, label) for item in value]
    if isinstance(value, Mapping):
        return {
            str(key): _normalize_json_value(item, label)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    raise ValueError(f"{label} contains a unsupported typed value")


def _finite_nonnegative(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return result


def _digest(value: Any) -> str:
    payload = yaml_io.dumps(value, sort_keys=True, max_bytes=16 * 1024 * 1024)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return yaml_io.dumps(value, sort_keys=True, max_bytes=16 * 1024 * 1024).encode("utf-8")


def _secret_bytes(value: Any) -> bytes:
    if isinstance(value, str):
        result = value.encode("utf-8")
    elif isinstance(value, bytes):
        result = value
    else:
        raise ValueError("HMAC keys must be bytes or strings")
    if len(result) < 16:
        raise ValueError("HMAC keys must contain at least 16 bytes")
    return result


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _finalize(report: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(report)
    result["report_sha256"] = _digest(result)
    return result


__all__ = [
    "ACTIVE_PROBE_PLAN_SCHEMA",
    "ACTIVE_PROBE_SCHEMA",
    "ALGORITHM",
    "AMBIGUITY_CERTIFICATE_SCHEMA",
    "IDENTIFIABLE_CERTIFICATE_SCHEMA",
    "MISSING_DISCRIMINATOR_SCHEMA",
    "ORBIT_REPORT_SCHEMA",
    "ORBIT_ROLE_SCHEMA",
    "PROBE_ATTESTATION_PAYLOAD_SCHEMA",
    "PROBE_ATTESTATION_SCHEMA",
    "PROBE_REPLAY_SCHEMA",
    "TERMINAL_AMBIGUOUS",
    "TERMINAL_IDENTIFIABLE",
    "TERMINAL_UNRESOLVED",
    "UNRESOLVED_CERTIFICATE_SCHEMA",
    "analyze_physics_role_identifiability",
    "attest_active_probe",
    "synthesize_orbit_role_binding",
    "verify_orbit_role_report",
]
