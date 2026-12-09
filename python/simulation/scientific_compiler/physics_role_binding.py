"""Deterministic semantic binding for physics roles across geometry edits.

The binder deliberately treats snapshot-local entity keys as opaque handles.
They may identify graph nodes and appear in evidence, but they are never a
selector predicate or a tie breaker.  A binding must instead be justified by
lineage, topology, geometry, or an explicit conjunction of those predicates.
"""

from __future__ import annotations

import hashlib
import itertools
from metaclaw_core import yaml_io
import math
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Literal, Mapping, Sequence, TypedDict


ENTITY_SCHEMA = "metaclaw.physics-role-entity/2.0"
LINEAGE_PROVENANCE_SCHEMA = "metaclaw.physics-role-lineage-provenance/2.0"
TOPOLOGY_EDGE_SCHEMA = "metaclaw.physics-role-topology-edge/2.0"
TOPOLOGY_SCHEMA = "metaclaw.physics-role-topology/2.0"
ROLE_SCHEMA = "metaclaw.physics-role-request/2.0"
PREDICATE_SCHEMA = "metaclaw.physics-role-selector-predicate/2.0"
SELECTOR_SCHEMA = "metaclaw.physics-role-selector/2.0"
AMBIGUITY_SCHEMA = "metaclaw.physics-role-ambiguity-certificate/2.0"
UNRESOLVED_SCHEMA = "metaclaw.physics-role-unresolved-certificate/2.0"
REPORT_SCHEMA = "metaclaw.physics-role-binding-report/2.0"
REPLAY_SCHEMA = "metaclaw.physics-role-binding-replay/2.0"
ALGORITHM = "constrained-semantic-graph-match-plus-minimum-selector/1.0"

TERMINAL_BOUND = "bound"
TERMINAL_AMBIGUOUS = "ambiguous_binding"
TERMINAL_UNRESOLVED = "unresolved"

MAX_ENTITIES = 4096
MAX_EDGES = 65536
MAX_LINEAGE_TOKENS = 64
MAX_GEOMETRY_FIELDS = 64
MAX_SELECTOR_ATOMS = 96
MAX_SELECTOR_STATES = 250_000
_EPSILON = 1.0e-12
_RESERVED_GEOMETRY_FIELDS = {
    "entity_id",
    "entity_key",
    "entity_index",
    "face_id",
    "edge_id",
    "ordinal",
    "index",
}
_ORDINAL_FIELD_TOKENS = {
    "id",
    "identifier",
    "index",
    "number",
    "num",
    "ordinal",
}
_ENTITY_FIELD_TOKENS = {
    "body",
    "boundary",
    "cad",
    "edge",
    "entity",
    "face",
    "object",
    "selection",
    "vertex",
}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_UNSTABLE_NUMERIC_LINEAGE = re.compile(
    r"(?:^|[^a-z0-9])(?:body|boundary|cad|edge|entity|face|object|selection|vertex)"
    r"(?:[^a-z0-9]+[a-z]+)*[^a-z0-9]+\d+$",
    re.IGNORECASE,
)

Scalar = str | int | float | bool
Terminal = Literal["bound", "ambiguous_binding", "unresolved"]


class PhysicsEntity(TypedDict):
    schema: str
    entity_key: str
    entity_kind: str
    lineage: List[str]
    lineage_provenance: List["LineageProvenance"]
    geometry: Dict[str, Scalar]


class LineageProvenance(TypedDict):
    schema: str
    lineage_token: str
    provenance_kind: str
    stable_across_edits: bool
    source_sha256: str


class TopologyEdge(TypedDict):
    schema: str
    relation: str
    source_entity_key: str
    target_entity_key: str
    directed: bool


class PhysicsTopology(TypedDict):
    schema: str
    snapshot_id: str
    edges: List[TopologyEdge]


class SelectorPredicate(TypedDict, total=False):
    schema: str
    kind: str
    value: Scalar
    field: str
    minimum: float
    maximum: float
    relation: str
    direction: str
    neighbor_kind: str
    lineage_token: str
    count: int


class PhysicsRoleRequest(TypedDict):
    schema: str
    role_id: str
    physics_role: str
    source_entity_key: str
    target_entity_kind: str
    intent_predicates: List[SelectorPredicate]
    minimum_uniqueness_margin: float
    target_cardinality: str


def synthesize_physics_role_binding(
    source_entities: Sequence[Mapping[str, Any]],
    source_topology: Mapping[str, Any],
    target_entities: Sequence[Mapping[str, Any]],
    target_topology: Mapping[str, Any],
    role: Mapping[str, Any],
) -> Dict[str, Any]:
    """Bind a role and synthesize the smallest unique semantic selector.

    Malformed contracts raise ``ValueError``.  Valid but scientifically
    insufficient contracts return ``ambiguous_binding`` or ``unresolved``.
    """

    source = _normalize_entities(source_entities, "source")
    target = _normalize_entities(target_entities, "target")
    source_graph = _normalize_topology(source_topology, source, "source")
    target_graph = _normalize_topology(target_topology, target, "target")
    normalized_role = _normalize_role(role)
    source_by_key = {item["entity_key"]: item for item in source}
    target_by_key = {item["entity_key"]: item for item in target}
    source_entity = source_by_key.get(normalized_role["source_entity_key"])
    commitments = _input_commitments(
        source, source_graph, target, target_graph, normalized_role
    )
    if source_entity is None:
        return _finalize_report(
            _report_body(
                commitments,
                normalized_role,
                TERMINAL_UNRESOLVED,
                candidate_scores=[],
                selected_entity_key=None,
                selector=None,
                uniqueness_margin=None,
                ambiguity_certificate=None,
                unresolved_certificate=_unresolved_certificate(
                    "source_entity_not_present", 0
                ),
            )
        )
    if source_entity["entity_kind"] != normalized_role["target_entity_kind"]:
        return _finalize_report(
            _report_body(
                commitments,
                normalized_role,
                TERMINAL_UNRESOLVED,
                candidate_scores=[],
                selected_entity_key=None,
                selector=None,
                uniqueness_margin=None,
                ambiguity_certificate=None,
                unresolved_certificate=_unresolved_certificate(
                    "source_kind_does_not_match_role", 0
                ),
            )
        )

    source_index = _graph_index(source, source_graph)
    target_index = _graph_index(target, target_graph)
    same_kind = [
        item
        for item in target
        if item["entity_kind"] == normalized_role["target_entity_kind"]
    ]
    split_descendants = [
        item
        for item in same_kind
        if _lineage_identities(source_entity).intersection(_lineage_identities(item))
    ]
    candidates = [
        item
        for item in same_kind
        if all(
            _predicate_matches(predicate, item, target_by_key, target_index)
            for predicate in normalized_role["intent_predicates"]
        )
    ]
    if not candidates:
        return _finalize_report(
            _report_body(
                commitments,
                normalized_role,
                TERMINAL_UNRESOLVED,
                candidate_scores=[],
                selected_entity_key=None,
                selector=None,
                uniqueness_margin=None,
                ambiguity_certificate=None,
                unresolved_certificate=_unresolved_certificate(
                    "no_candidate_satisfies_kind_and_role_constraints", 0
                ),
            )
        )

    scored = [
        _score_candidate(
            source_entity,
            candidate,
            source_by_key,
            source_index,
            target_by_key,
            target_index,
            normalized_role["intent_predicates"],
        )
        for candidate in candidates
    ]
    # Entity keys make evidence serialization deterministic only.  Binding
    # decisions below use scores and margins, never this ordering.
    scored.sort(key=lambda item: (-item["score"], item["entity_key"]))
    best_score = float(scored[0]["score"])
    if best_score <= _EPSILON:
        return _finalize_report(
            _report_body(
                commitments,
                normalized_role,
                TERMINAL_UNRESOLVED,
                candidate_scores=scored,
                selected_entity_key=None,
                selector=None,
                uniqueness_margin=0.0,
                ambiguity_certificate=None,
                unresolved_certificate=_unresolved_certificate(
                    "no_positive_semantic_correspondence_evidence", len(candidates)
                ),
            )
        )

    # A one-to-many lineage continuation is a topology split, not evidence that
    # the numerically closest child alone inherits the physics role.  Binding a
    # single child is allowed only when the role explicitly declares a singleton
    # cardinality and its semantic intent leaves exactly one descendant.
    if len(split_descendants) > 1:
        eligible_split_keys = {
            item["entity_key"]
            for item in candidates
            if item["entity_key"]
            in {descendant["entity_key"] for descendant in split_descendants}
        }
        explicitly_single = (
            normalized_role["target_cardinality"] == "exactly_one"
            and bool(normalized_role["intent_predicates"])
            and len(eligible_split_keys) == 1
        )
        if not explicitly_single:
            split_scores = [
                item
                for item in scored
                if item["entity_key"]
                in {descendant["entity_key"] for descendant in split_descendants}
            ]
            split_best = max(float(item["score"]) for item in split_scores)
            ordered_split_scores = sorted(
                (float(item["score"]) for item in split_scores), reverse=True
            )
            split_runner_up = (
                ordered_split_scores[1] if len(ordered_split_scores) > 1 else 0.0
            )
            split_margin = split_best - split_runner_up
            return _finalize_report(
                _report_body(
                    commitments,
                    normalized_role,
                    TERMINAL_AMBIGUOUS,
                    candidate_scores=scored,
                    selected_entity_key=None,
                    selector=None,
                    uniqueness_margin=split_margin,
                    ambiguity_certificate=_ambiguity_certificate(
                        split_scores,
                        split_best,
                        split_runner_up,
                        split_margin,
                        normalized_role["minimum_uniqueness_margin"],
                        reason="one_to_many_lineage_split_requires_explicit_singleton_intent",
                    ),
                    unresolved_certificate=None,
                )
            )

    runner_up = float(scored[1]["score"]) if len(scored) > 1 else 0.0
    margin = best_score - runner_up
    required_margin = normalized_role["minimum_uniqueness_margin"]
    tied = len(scored) > 1 and math.isclose(
        best_score, runner_up, rel_tol=0.0, abs_tol=_EPSILON
    )
    if tied or margin < required_margin:
        close = [
            item
            for item in scored
            if best_score - float(item["score"])
            <= max(required_margin, _EPSILON)
        ]
        return _finalize_report(
            _report_body(
                commitments,
                normalized_role,
                TERMINAL_AMBIGUOUS,
                candidate_scores=scored,
                selected_entity_key=None,
                selector=None,
                uniqueness_margin=margin,
                ambiguity_certificate=_ambiguity_certificate(
                    close, best_score, runner_up, margin, required_margin
                ),
                unresolved_certificate=None,
            )
        )

    selected_key = str(scored[0]["entity_key"])
    selected = target_by_key[selected_key]
    selector, search_error = _minimum_unique_selector(
        selected,
        same_kind,
        target_by_key,
        target_index,
        normalized_role["intent_predicates"],
    )
    if selector is None:
        close = [item for item in scored if item["score"] == best_score]
        return _finalize_report(
            _report_body(
                commitments,
                normalized_role,
                TERMINAL_AMBIGUOUS,
                candidate_scores=scored,
                selected_entity_key=None,
                selector=None,
                uniqueness_margin=margin,
                ambiguity_certificate=_ambiguity_certificate(
                    close or scored[:2],
                    best_score,
                    runner_up,
                    margin,
                    required_margin,
                    reason=search_error or "no_semantic_selector_is_unique",
                ),
                unresolved_certificate=None,
            )
        )
    matched = apply_physics_role_selector(selector, target, target_graph)
    if matched != [selected_key]:
        raise AssertionError("synthesized selector is not uniquely bound")
    return _finalize_report(
        _report_body(
            commitments,
            normalized_role,
            TERMINAL_BOUND,
            candidate_scores=scored,
            selected_entity_key=selected_key,
            selector=selector,
            uniqueness_margin=margin,
            ambiguity_certificate=None,
            unresolved_certificate=None,
        )
    )


def apply_physics_role_selector(
    selector: Mapping[str, Any],
    entities: Sequence[Mapping[str, Any]],
    topology: Mapping[str, Any],
) -> List[str]:
    """Return all snapshot-local handles matched by a semantic selector."""

    normalized_entities = _normalize_entities(entities, "selector target")
    normalized_topology = _normalize_topology(
        topology, normalized_entities, "selector target"
    )
    normalized_selector = _normalize_selector(selector)
    by_key = {item["entity_key"]: item for item in normalized_entities}
    graph = _graph_index(normalized_entities, normalized_topology)
    return sorted(
        item["entity_key"]
        for item in normalized_entities
        if item["entity_kind"] == normalized_selector["target_entity_kind"]
        and all(
            _predicate_matches(predicate, item, by_key, graph)
            for predicate in normalized_selector["predicates"]
        )
    )


def replay_physics_role_binding(
    report: Mapping[str, Any],
    source_entities: Sequence[Mapping[str, Any]],
    source_topology: Mapping[str, Any],
    target_entities: Sequence[Mapping[str, Any]],
    target_topology: Mapping[str, Any],
    role: Mapping[str, Any],
) -> Dict[str, Any]:
    """Recompute a binding and reject report or input tampering."""

    errors: List[str] = []
    if not isinstance(report, Mapping) or report.get("schema") != REPORT_SCHEMA:
        errors.append("report_schema_invalid")
    elif set(report) != _REPORT_FIELDS:
        errors.append("report_fields_invalid")
    if isinstance(report, Mapping):
        body = {key: value for key, value in report.items() if key != "report_sha256"}
        if report.get("report_sha256") != _digest(body):
            errors.append("report_hash_mismatch")
    expected: Dict[str, Any] | None = None
    try:
        expected = synthesize_physics_role_binding(
            source_entities, source_topology, target_entities, target_topology, role
        )
    except (KeyError, TypeError, ValueError):
        errors.append("replay_inputs_invalid")
    if expected is not None and _canonical_json(report) != _canonical_json(expected):
        errors.append("report_replay_mismatch")
    return {
        "schema": REPLAY_SCHEMA,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "report_sha256": report.get("report_sha256")
        if isinstance(report, Mapping)
        else None,
        "replayed_report_sha256": expected.get("report_sha256")
        if expected is not None
        else None,
    }


def _score_candidate(
    source: Mapping[str, Any],
    candidate: Mapping[str, Any],
    source_by_key: Mapping[str, Mapping[str, Any]],
    source_graph: Mapping[str, Sequence[Mapping[str, Any]]],
    target_by_key: Mapping[str, Mapping[str, Any]],
    target_graph: Mapping[str, Sequence[Mapping[str, Any]]],
    intent_predicates: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    source_lineage = _lineage_identities(source)
    target_lineage = _lineage_identities(candidate)
    lineage = _jaccard(source_lineage, target_lineage)
    source_features = _topology_features(
        source["entity_key"], source_by_key, source_graph
    )
    target_features = _topology_features(
        candidate["entity_key"], target_by_key, target_graph
    )
    topology = _jaccard(source_features, target_features)
    geometry = _geometry_similarity(source["geometry"], candidate["geometry"])
    # Candidates have already passed every role-intent constraint.  A
    # nonempty explicit intent therefore supplies positive semantic evidence
    # even after a destructive edit removes comparable lineage/geometry.  It
    # cannot break a tie between multiple satisfying candidates.
    intent = 1.0 if intent_predicates else 0.0
    score = 0.45 * lineage + 0.3 * topology + 0.15 * geometry + 0.1 * intent
    return {
        "entity_key": candidate["entity_key"],
        "score": score,
        "components": {
            "lineage_jaccard": lineage,
            "topology_jaccard": topology,
            "geometry_similarity": geometry,
            "explicit_role_intent": intent,
        },
    }


def _minimum_unique_selector(
    selected: Mapping[str, Any],
    population: Sequence[Mapping[str, Any]],
    by_key: Mapping[str, Mapping[str, Any]],
    graph: Mapping[str, Sequence[Mapping[str, Any]]],
    role_predicates: Sequence[Mapping[str, Any]],
) -> tuple[Dict[str, Any] | None, str | None]:
    predicates = _candidate_predicates(
        selected, population, by_key, graph, role_predicates
    )
    if len(predicates) > MAX_SELECTOR_ATOMS:
        return None, "selector_atom_bound_exceeded"
    rivals = [
        item for item in population if item["entity_key"] != selected["entity_key"]
    ]
    all_rivals = (1 << len(rivals)) - 1
    covers: List[int] = []
    useful: List[Dict[str, Any]] = []
    for predicate in predicates:
        mask = 0
        for index, rival in enumerate(rivals):
            if not _predicate_matches(predicate, rival, by_key, graph):
                mask |= 1 << index
        if mask:
            useful.append(predicate)
            covers.append(mask)
    if not rivals:
        chosen: tuple[int, ...] = ()
    elif not useful or _or_all(covers) != all_rivals:
        return None, "no_semantic_selector_is_unique"
    else:
        states: Dict[int, tuple[int, ...]] = {0: ()}
        for index, cover in enumerate(covers):
            next_states = dict(states)
            for mask, combination in states.items():
                new_mask = mask | cover
                new_combination = (*combination, index)
                incumbent = next_states.get(new_mask)
                if incumbent is None or _combination_better(
                    new_combination, incumbent, useful
                ):
                    next_states[new_mask] = new_combination
            states = next_states
            if len(states) > MAX_SELECTOR_STATES:
                return None, "minimum_selector_search_bound_exceeded"
        chosen = states.get(all_rivals, ())
        if not chosen:
            return None, "no_semantic_selector_is_unique"
    selected_predicates = [useful[index] for index in chosen]
    selected_predicates.sort(key=_canonical_json)
    selector_body = {
        "schema": SELECTOR_SCHEMA,
        "target_entity_kind": selected["entity_kind"],
        "predicates": selected_predicates,
        "semantics": "conjunction",
        "ordinal_entity_id_fallback_allowed": False,
        "minimal_predicate_count": len(selected_predicates),
    }
    selector = {**selector_body, "selector_sha256": _digest(selector_body)}
    matches = apply_physics_role_selector(selector, list(by_key.values()), {
        "schema": TOPOLOGY_SCHEMA,
        "snapshot_id": "selector-internal-replay",
        "edges": _edges_from_index(graph),
    })
    if matches != [selected["entity_key"]]:
        return None, "selector_internal_replay_failed"
    return selector, None


def _candidate_predicates(
    selected: Mapping[str, Any],
    population: Sequence[Mapping[str, Any]],
    by_key: Mapping[str, Mapping[str, Any]],
    graph: Mapping[str, Sequence[Mapping[str, Any]]],
    role_predicates: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    predicates: List[Dict[str, Any]] = [dict(item) for item in role_predicates]
    selected_provenance = {
        item["lineage_token"]: item["source_sha256"]
        for item in selected.get("lineage_provenance", [])
    }
    predicates.extend(
        {
            "schema": PREDICATE_SCHEMA,
            "kind": "lineage_contains",
            "lineage_token": token,
            **(
                {"provenance_sha256": selected_provenance[token]}
                if token in selected_provenance
                else {}
            ),
        }
        for token in selected["lineage"]
    )
    predicates.extend(
        {
            "schema": PREDICATE_SCHEMA,
            "kind": "geometry_equals",
            "field": field,
            "value": value,
        }
        for field, value in selected["geometry"].items()
        if not (isinstance(value, (int, float)) and not isinstance(value, bool))
    )
    neighbor_groups = {
        (
            neighbor["relation"],
            neighbor["direction"],
            by_key[neighbor["neighbor_entity_key"]]["entity_kind"],
        )
        for item in population
        for neighbor in graph.get(item["entity_key"], [])
    }
    selected_neighbors = graph.get(selected["entity_key"], [])
    for relation, direction, neighbor_kind in sorted(neighbor_groups):
        count = sum(
            neighbor["relation"] == relation
            and neighbor["direction"] == direction
            and by_key[neighbor["neighbor_entity_key"]]["entity_kind"]
            == neighbor_kind
            for neighbor in selected_neighbors
        )
        predicates.append(
            {
                "schema": PREDICATE_SCHEMA,
                "kind": "neighbor_count",
                "relation": relation,
                "direction": direction,
                "neighbor_kind": neighbor_kind,
                "count": count,
            }
        )
    for neighbor in selected_neighbors:
        entity = by_key[neighbor["neighbor_entity_key"]]
        neighbor_provenance = {
            item["lineage_token"]: item["source_sha256"]
            for item in entity.get("lineage_provenance", [])
        }
        for token in entity["lineage"]:
            predicates.append(
                {
                    "schema": PREDICATE_SCHEMA,
                    "kind": "adjacent_to_lineage",
                    "relation": neighbor["relation"],
                    "direction": neighbor["direction"],
                    "neighbor_kind": entity["entity_kind"],
                    "lineage_token": token,
                    **(
                        {"provenance_sha256": neighbor_provenance[token]}
                        if token in neighbor_provenance
                        else {}
                    ),
                }
            )
    unique = {
        _canonical_json(predicate): _normalize_predicate(predicate)
        for predicate in predicates
        if _predicate_matches(predicate, selected, by_key, graph)
    }
    return [unique[key] for key in sorted(unique)]


def _predicate_matches(
    predicate: Mapping[str, Any],
    entity: Mapping[str, Any],
    by_key: Mapping[str, Mapping[str, Any]],
    graph: Mapping[str, Sequence[Mapping[str, Any]]],
) -> bool:
    item = _normalize_predicate(predicate)
    kind = item["kind"]
    if kind == "lineage_contains":
        if item["lineage_token"] not in entity["lineage"]:
            return False
        if "provenance_sha256" not in item:
            return True
        return any(
            provenance["lineage_token"] == item["lineage_token"]
            and provenance["source_sha256"] == item["provenance_sha256"]
            for provenance in entity.get("lineage_provenance", [])
        )
    if kind == "geometry_equals":
        return entity["geometry"].get(item["field"], object()) == item["value"]
    if kind == "geometry_range":
        value = entity["geometry"].get(item["field"])
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and item["minimum"] <= float(value) <= item["maximum"]
        )
    neighbors = graph.get(entity["entity_key"], [])
    matching = [
        neighbor
        for neighbor in neighbors
        if neighbor["relation"] == item["relation"]
        and neighbor["direction"] == item["direction"]
        and by_key[neighbor["neighbor_entity_key"]]["entity_kind"]
        == item["neighbor_kind"]
    ]
    if kind == "neighbor_count":
        return len(matching) == item["count"]
    if kind == "adjacent_to_lineage":
        return any(
            _neighbor_has_lineage(item, by_key[neighbor["neighbor_entity_key"]])
            for neighbor in matching
        )
    raise AssertionError("unreachable predicate kind")


def _neighbor_has_lineage(
    predicate: Mapping[str, Any], entity: Mapping[str, Any]
) -> bool:
    token = predicate["lineage_token"]
    if token not in entity["lineage"]:
        return False
    if "provenance_sha256" not in predicate:
        return True
    return any(
        item["lineage_token"] == token
        and item["source_sha256"] == predicate["provenance_sha256"]
        for item in entity.get("lineage_provenance", [])
    )


def _normalize_entities(
    value: Sequence[Mapping[str, Any]], label: str
) -> List[Dict[str, Any]]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) > MAX_ENTITIES
    ):
        raise ValueError(f"{label} entities must be a bounded sequence")
    result: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(value):
        required_fields = {
            "schema",
            "entity_key",
            "entity_kind",
            "lineage",
            "geometry",
        }
        if not isinstance(raw, Mapping) or not (
            set(raw) == required_fields
            or set(raw) == required_fields | {"lineage_provenance"}
        ):
            raise ValueError(f"{label} entity[{index}] fields are invalid")
        if raw.get("schema") != ENTITY_SCHEMA:
            raise ValueError(f"{label} entity[{index}] schema is invalid")
        key = _bounded_text(raw.get("entity_key"), f"{label} entity key")
        kind = _bounded_text(raw.get("entity_kind"), f"{label} entity kind")
        if key in seen:
            raise ValueError(f"duplicate {label} entity key: {key}")
        seen.add(key)
        lineage_raw = raw.get("lineage")
        if (
            not isinstance(lineage_raw, list)
            or len(lineage_raw) > MAX_LINEAGE_TOKENS
        ):
            raise ValueError(f"{label} entity lineage is invalid")
        lineage = sorted(
            {
                _bounded_text(token, f"{label} lineage token")
                for token in lineage_raw
            }
        )
        raw_provenance = raw.get("lineage_provenance", [])
        if not isinstance(raw_provenance, list):
            raise ValueError(f"{label} lineage provenance is invalid")
        provenance = [_normalize_lineage_provenance(item) for item in raw_provenance]
        if len({_canonical_json(item) for item in provenance}) != len(provenance):
            raise ValueError(f"duplicate {label} lineage provenance")
        provenance_by_token = {item["lineage_token"]: item for item in provenance}
        if len(provenance_by_token) != len(provenance):
            raise ValueError(f"duplicate {label} lineage provenance token")
        if not set(provenance_by_token).issubset(lineage):
            raise ValueError(f"{label} lineage provenance references an absent token")
        for token in lineage:
            if _looks_unstable_numeric_lineage(token) and token not in provenance_by_token:
                raise ValueError(
                    "ordinal-like lineage requires typed persistent provenance"
                )
        geometry_raw = raw.get("geometry")
        if (
            not isinstance(geometry_raw, Mapping)
            or len(geometry_raw) > MAX_GEOMETRY_FIELDS
        ):
            raise ValueError(f"{label} entity geometry is invalid")
        geometry: Dict[str, Scalar] = {}
        for field, scalar in geometry_raw.items():
            name = _bounded_text(field, f"{label} geometry field")
            if _looks_ordinal_field(name):
                raise ValueError("ordinal/entity identifiers cannot be geometry predicates")
            geometry[name] = _normalize_scalar(scalar, f"{label} geometry {name}")
        result.append(
            {
                "schema": ENTITY_SCHEMA,
                "entity_key": key,
                "entity_kind": kind,
                "lineage": lineage,
                "lineage_provenance": sorted(provenance, key=_canonical_json),
                "geometry": {key: geometry[key] for key in sorted(geometry)},
            }
        )
    return sorted(result, key=lambda item: item["entity_key"])


def _normalize_topology(
    value: Mapping[str, Any],
    entities: Sequence[Mapping[str, Any]],
    label: str,
) -> Dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
        "schema",
        "snapshot_id",
        "edges",
    }:
        raise ValueError(f"{label} topology fields are invalid")
    if value.get("schema") != TOPOLOGY_SCHEMA:
        raise ValueError(f"{label} topology schema is invalid")
    snapshot_id = _bounded_text(value.get("snapshot_id"), f"{label} snapshot_id")
    raw_edges = value.get("edges")
    if not isinstance(raw_edges, list) or len(raw_edges) > MAX_EDGES:
        raise ValueError(f"{label} topology edges are invalid")
    keys = {item["entity_key"] for item in entities}
    edges = []
    seen = set()
    for index, raw in enumerate(raw_edges):
        if not isinstance(raw, Mapping) or set(raw) != {
            "schema",
            "relation",
            "source_entity_key",
            "target_entity_key",
            "directed",
        }:
            raise ValueError(f"{label} topology edge[{index}] fields are invalid")
        if raw.get("schema") != TOPOLOGY_EDGE_SCHEMA:
            raise ValueError(f"{label} topology edge[{index}] schema is invalid")
        relation = _bounded_text(raw.get("relation"), f"{label} relation")
        source = _bounded_text(raw.get("source_entity_key"), f"{label} edge source")
        target = _bounded_text(raw.get("target_entity_key"), f"{label} edge target")
        directed = raw.get("directed")
        if not isinstance(directed, bool):
            raise ValueError(f"{label} edge directed flag is invalid")
        if source == target or source not in keys or target not in keys:
            raise ValueError(f"{label} topology edge endpoints are invalid")
        if not directed:
            source, target = sorted((source, target))
        edge = {
            "schema": TOPOLOGY_EDGE_SCHEMA,
            "relation": relation,
            "source_entity_key": source,
            "target_entity_key": target,
            "directed": directed,
        }
        identity = _canonical_json(edge)
        if identity in seen:
            raise ValueError(f"duplicate {label} topology edge")
        seen.add(identity)
        edges.append(edge)
    edges.sort(key=_canonical_json)
    return {"schema": TOPOLOGY_SCHEMA, "snapshot_id": snapshot_id, "edges": edges}


def _normalize_role(value: Mapping[str, Any]) -> Dict[str, Any]:
    required = {
        "schema",
        "role_id",
        "physics_role",
        "source_entity_key",
        "target_entity_kind",
        "intent_predicates",
        "minimum_uniqueness_margin",
    }
    if not isinstance(value, Mapping) or not (
        set(value) == required or set(value) == required | {"target_cardinality"}
    ):
        raise ValueError("physics role fields are invalid")
    if value.get("schema") != ROLE_SCHEMA:
        raise ValueError("physics role schema is invalid")
    margin = value.get("minimum_uniqueness_margin")
    if (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(float(margin))
        or not 0.0 <= float(margin) <= 1.0
    ):
        raise ValueError("minimum_uniqueness_margin must be in [0, 1]")
    predicates = value.get("intent_predicates")
    if not isinstance(predicates, list) or len(predicates) > MAX_SELECTOR_ATOMS:
        raise ValueError("role intent predicates are invalid")
    normalized_predicates = [_normalize_predicate(item) for item in predicates]
    if len({_canonical_json(item) for item in normalized_predicates}) != len(
        normalized_predicates
    ):
        raise ValueError("role intent predicates must be unique")
    normalized_predicates.sort(key=_canonical_json)
    target_cardinality = value.get("target_cardinality", "unspecified")
    if target_cardinality not in {"unspecified", "exactly_one"}:
        raise ValueError("target_cardinality must be unspecified or exactly_one")
    return {
        "schema": ROLE_SCHEMA,
        "role_id": _bounded_text(value.get("role_id"), "role_id"),
        "physics_role": _bounded_text(value.get("physics_role"), "physics_role"),
        "source_entity_key": _bounded_text(
            value.get("source_entity_key"), "source_entity_key"
        ),
        "target_entity_kind": _bounded_text(
            value.get("target_entity_kind"), "target_entity_kind"
        ),
        "intent_predicates": normalized_predicates,
        "minimum_uniqueness_margin": float(margin),
        "target_cardinality": target_cardinality,
    }


def _normalize_predicate(value: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(value, Mapping) or value.get("schema") != PREDICATE_SCHEMA:
        raise ValueError("selector predicate schema is invalid")
    kind = value.get("kind")
    common = {"schema", "kind"}
    result: Dict[str, Any] = {"schema": PREDICATE_SCHEMA, "kind": kind}
    if kind == "lineage_contains":
        required = common | {"lineage_token"}
        if frozenset(value) not in {
            frozenset(required),
            frozenset(required | {"provenance_sha256"}),
        }:
            raise ValueError("lineage predicate fields are invalid")
        token = _bounded_text(
            value.get("lineage_token"), "lineage token"
        )
        result["lineage_token"] = token
        if "provenance_sha256" in value:
            result["provenance_sha256"] = _require_sha256(
                value.get("provenance_sha256"), "lineage provenance hash"
            )
        elif _looks_unstable_numeric_lineage(token):
            raise ValueError("ordinal-like lineage predicate requires provenance")
    elif kind == "geometry_equals":
        if set(value) != common | {"field", "value"}:
            raise ValueError("geometry equality predicate fields are invalid")
        field = _bounded_text(value.get("field"), "geometry predicate field")
        if _looks_ordinal_field(field):
            raise ValueError("ordinal/entity identifiers cannot be selector predicates")
        scalar = _normalize_scalar(value.get("value"), "geometry value")
        if isinstance(scalar, (int, float)) and not isinstance(scalar, bool):
            raise ValueError(
                "numeric geometry equality is unstable; use a declared geometry_range"
            )
        result.update(
            {
                "field": field,
                "value": scalar,
            }
        )
    elif kind == "geometry_range":
        if set(value) != common | {"field", "minimum", "maximum"}:
            raise ValueError("geometry range predicate fields are invalid")
        field = _bounded_text(value.get("field"), "geometry predicate field")
        if _looks_ordinal_field(field):
            raise ValueError("ordinal/entity identifiers cannot be selector predicates")
        minimum = _finite(value.get("minimum"), "geometry minimum")
        maximum = _finite(value.get("maximum"), "geometry maximum")
        if minimum > maximum:
            raise ValueError("geometry predicate range is reversed")
        result.update({"field": field, "minimum": minimum, "maximum": maximum})
    elif kind in {"neighbor_count", "adjacent_to_lineage"}:
        required = common | {"relation", "direction", "neighbor_kind"}
        required |= {"count"} if kind == "neighbor_count" else {"lineage_token"}
        allowed = {frozenset(required)}
        if kind == "adjacent_to_lineage":
            allowed.add(frozenset(required | {"provenance_sha256"}))
        if frozenset(value) not in allowed:
            raise ValueError("topology predicate fields are invalid")
        direction = value.get("direction")
        if direction not in {"incoming", "outgoing", "undirected"}:
            raise ValueError("topology predicate direction is invalid")
        result.update(
            {
                "relation": _bounded_text(value.get("relation"), "relation"),
                "direction": direction,
                "neighbor_kind": _bounded_text(
                    value.get("neighbor_kind"), "neighbor kind"
                ),
            }
        )
        if kind == "neighbor_count":
            count = value.get("count")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("neighbor count is invalid")
            result["count"] = count
        else:
            token = _bounded_text(
                value.get("lineage_token"), "neighbor lineage token"
            )
            result["lineage_token"] = token
            if "provenance_sha256" in value:
                result["provenance_sha256"] = _require_sha256(
                    value.get("provenance_sha256"), "neighbor lineage provenance hash"
                )
            elif _looks_unstable_numeric_lineage(token):
                raise ValueError("ordinal-like neighbor lineage requires provenance")
    else:
        raise ValueError("selector predicate kind is unsupported")
    return result


def _normalize_selector(value: Mapping[str, Any]) -> Dict[str, Any]:
    expected = {
        "schema",
        "target_entity_kind",
        "predicates",
        "semantics",
        "ordinal_entity_id_fallback_allowed",
        "minimal_predicate_count",
        "selector_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError("selector fields are invalid")
    if value.get("schema") != SELECTOR_SCHEMA or value.get("semantics") != "conjunction":
        raise ValueError("selector schema or semantics are invalid")
    if value.get("ordinal_entity_id_fallback_allowed") is not False:
        raise ValueError("ordinal entity-ID fallback is forbidden")
    raw_predicates = value.get("predicates")
    if not isinstance(raw_predicates, list) or len(raw_predicates) > MAX_SELECTOR_ATOMS:
        raise ValueError("selector predicates are invalid")
    predicates = [_normalize_predicate(item) for item in raw_predicates]
    predicates.sort(key=_canonical_json)
    if raw_predicates != predicates:
        raise ValueError("selector predicates are not canonically ordered")
    if value.get("minimal_predicate_count") != len(predicates):
        raise ValueError("selector predicate count is invalid")
    body = {
        "schema": SELECTOR_SCHEMA,
        "target_entity_kind": _bounded_text(
            value.get("target_entity_kind"), "selector target kind"
        ),
        "predicates": predicates,
        "semantics": "conjunction",
        "ordinal_entity_id_fallback_allowed": False,
        "minimal_predicate_count": len(predicates),
    }
    if value.get("selector_sha256") != _digest(body):
        raise ValueError("selector hash mismatch")
    return {**body, "selector_sha256": value["selector_sha256"]}


def _graph_index(
    entities: Sequence[Mapping[str, Any]], topology: Mapping[str, Any]
) -> Dict[str, List[Dict[str, Any]]]:
    graph: Dict[str, List[Dict[str, Any]]] = {
        item["entity_key"]: [] for item in entities
    }
    for edge in topology["edges"]:
        if edge["directed"]:
            graph[edge["source_entity_key"]].append(
                {
                    "relation": edge["relation"],
                    "direction": "outgoing",
                    "neighbor_entity_key": edge["target_entity_key"],
                }
            )
            graph[edge["target_entity_key"]].append(
                {
                    "relation": edge["relation"],
                    "direction": "incoming",
                    "neighbor_entity_key": edge["source_entity_key"],
                }
            )
        else:
            for left, right in (
                (edge["source_entity_key"], edge["target_entity_key"]),
                (edge["target_entity_key"], edge["source_entity_key"]),
            ):
                graph[left].append(
                    {
                        "relation": edge["relation"],
                        "direction": "undirected",
                        "neighbor_entity_key": right,
                    }
                )
    for neighbors in graph.values():
        neighbors.sort(key=_canonical_json)
    return graph


def _edges_from_index(
    graph: Mapping[str, Sequence[Mapping[str, Any]]]
) -> List[Dict[str, Any]]:
    """Reconstruct canonical edges only for selector self-replay."""

    edges: Dict[str, Dict[str, Any]] = {}
    for key, neighbors in graph.items():
        for neighbor in neighbors:
            direction = neighbor["direction"]
            other = neighbor["neighbor_entity_key"]
            if direction == "outgoing":
                source, target, directed = key, other, True
            elif direction == "incoming":
                continue
            else:
                source, target = sorted((key, other))
                directed = False
            edge = {
                "schema": TOPOLOGY_EDGE_SCHEMA,
                "relation": neighbor["relation"],
                "source_entity_key": source,
                "target_entity_key": target,
                "directed": directed,
            }
            edges[_canonical_json(edge)] = edge
    return [edges[key] for key in sorted(edges)]


def _topology_features(
    key: str,
    by_key: Mapping[str, Mapping[str, Any]],
    graph: Mapping[str, Sequence[Mapping[str, Any]]],
) -> set[str]:
    features: set[str] = set()
    counts: Dict[tuple[str, str, str], int] = defaultdict(int)
    for neighbor in graph.get(key, []):
        entity = by_key[neighbor["neighbor_entity_key"]]
        prefix = (
            neighbor["relation"],
            neighbor["direction"],
            entity["entity_kind"],
        )
        counts[prefix] += 1
        features.add(_canonical_json([*prefix, "neighbor-kind"]))
        for identity in _lineage_identities(entity):
            features.add(_canonical_json([*prefix, "neighbor-lineage", identity]))
    for prefix, count in counts.items():
        features.add(_canonical_json([*prefix, "neighbor-count", count]))
    return features


def _lineage_identities(entity: Mapping[str, Any]) -> set[str]:
    provenance_by_token = {
        item["lineage_token"]: item["source_sha256"]
        for item in entity.get("lineage_provenance", [])
    }
    return {
        _canonical_json([token, provenance_by_token.get(token)])
        for token in entity["lineage"]
    }


def _geometry_similarity(
    left: Mapping[str, Scalar], right: Mapping[str, Scalar]
) -> float:
    shared = sorted(set(left) & set(right))
    if not shared:
        return 0.0
    scores = []
    for field in shared:
        a, b = left[field], right[field]
        if (
            isinstance(a, (int, float))
            and not isinstance(a, bool)
            and isinstance(b, (int, float))
            and not isinstance(b, bool)
        ):
            scale = max(abs(float(a)), abs(float(b)), 1.0)
            scores.append(max(0.0, 1.0 - abs(float(a) - float(b)) / scale))
        else:
            scores.append(1.0 if a == b else 0.0)
    coverage = len(shared) / max(len(set(left) | set(right)), 1)
    return coverage * sum(scores) / len(scores)


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _combination_better(
    candidate: tuple[int, ...],
    incumbent: tuple[int, ...],
    predicates: Sequence[Mapping[str, Any]],
) -> bool:
    # Edit-stability is an admissibility objective, not merely a tie breaker.
    # A longer lineage/topology conjunction is safer than a one-atom mutable
    # geometry equality.  Cardinality is minimized only within the same worst
    # stability tier.
    candidate_stability = tuple(
        sorted(_predicate_stability_key(predicates[index]) for index in candidate)
    )
    incumbent_stability = tuple(
        sorted(_predicate_stability_key(predicates[index]) for index in incumbent)
    )
    candidate_key = (
        max((item[0] for item in candidate_stability), default=-1),
        sum(item[0] for item in candidate_stability),
        len(candidate),
        candidate_stability,
    )
    incumbent_key = (
        max((item[0] for item in incumbent_stability), default=-1),
        sum(item[0] for item in incumbent_stability),
        len(incumbent),
        incumbent_stability,
    )
    return candidate_key < incumbent_key


def _predicate_stability_key(predicate: Mapping[str, Any]) -> tuple[int, str]:
    priority = {
        "lineage_contains": 0,
        "adjacent_to_lineage": 1,
        "neighbor_count": 2,
        "geometry_range": 3,
        "geometry_equals": 4,
    }
    return priority[str(predicate["kind"])], _canonical_json(predicate)


def _or_all(values: Iterable[int]) -> int:
    result = 0
    for value in values:
        result |= value
    return result


def _report_body(
    commitments: Mapping[str, Any],
    role: Mapping[str, Any],
    terminal: Terminal,
    *,
    candidate_scores: Sequence[Mapping[str, Any]],
    selected_entity_key: str | None,
    selector: Mapping[str, Any] | None,
    uniqueness_margin: float | None,
    ambiguity_certificate: Mapping[str, Any] | None,
    unresolved_certificate: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    return {
        "schema": REPORT_SCHEMA,
        "algorithm": ALGORITHM,
        **dict(commitments),
        "role_id": role["role_id"],
        "physics_role": role["physics_role"],
        "terminal": terminal,
        "candidate_scores": list(candidate_scores),
        "selected_entity_key": selected_entity_key,
        "selector": dict(selector) if selector is not None else None,
        "uniqueness_margin": uniqueness_margin,
        "minimum_uniqueness_margin": role["minimum_uniqueness_margin"],
        "ambiguity_certificate": (
            dict(ambiguity_certificate)
            if ambiguity_certificate is not None
            else None
        ),
        "unresolved_certificate": (
            dict(unresolved_certificate)
            if unresolved_certificate is not None
            else None
        ),
        "ordinal_entity_id_fallback_used": False,
    }


def _ambiguity_certificate(
    candidates: Sequence[Mapping[str, Any]],
    best_score: float,
    runner_up_score: float,
    margin: float,
    required_margin: float,
    *,
    reason: str = "semantic_uniqueness_margin_not_met",
) -> Dict[str, Any]:
    return {
        "schema": AMBIGUITY_SCHEMA,
        "reason": reason,
        "candidate_entity_keys": sorted(
            str(item["entity_key"]) for item in candidates
        ),
        "best_score": best_score,
        "runner_up_score": runner_up_score,
        "uniqueness_margin": margin,
        "required_margin": required_margin,
        "ordinal_entity_id_fallback_forbidden": True,
    }


def _unresolved_certificate(reason: str, candidate_count: int) -> Dict[str, Any]:
    return {
        "schema": UNRESOLVED_SCHEMA,
        "reason": reason,
        "candidate_count": candidate_count,
        "ordinal_entity_id_fallback_forbidden": True,
    }


def _input_commitments(
    source_entities: Sequence[Mapping[str, Any]],
    source_topology: Mapping[str, Any],
    target_entities: Sequence[Mapping[str, Any]],
    target_topology: Mapping[str, Any],
    role: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "source_entities_sha256": _digest(source_entities),
        "source_topology_sha256": _digest(source_topology),
        "target_entities_sha256": _digest(target_entities),
        "target_topology_sha256": _digest(target_topology),
        "role_sha256": _digest(role),
    }


def _finalize_report(body: Mapping[str, Any]) -> Dict[str, Any]:
    return {**dict(body), "report_sha256": _digest(body)}


def _normalize_lineage_provenance(value: Mapping[str, Any]) -> Dict[str, Any]:
    expected = {
        "schema",
        "lineage_token",
        "provenance_kind",
        "stable_across_edits",
        "source_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError("lineage provenance fields are invalid")
    if value.get("schema") != LINEAGE_PROVENANCE_SCHEMA:
        raise ValueError("lineage provenance schema is invalid")
    kind = value.get("provenance_kind")
    if kind not in {"persistent_feature_id", "operation_lineage", "semantic_label"}:
        raise ValueError("lineage provenance kind is invalid")
    if value.get("stable_across_edits") is not True:
        raise ValueError("lineage provenance must attest cross-edit stability")
    source_sha256 = value.get("source_sha256")
    if not isinstance(source_sha256, str) or not _HEX64.fullmatch(source_sha256):
        raise ValueError("lineage provenance source hash is invalid")
    token = _bounded_text(value.get("lineage_token"), "lineage provenance token")
    if _looks_unstable_numeric_lineage(token) and kind == "semantic_label":
        raise ValueError("ordinal-like lineage cannot be a semantic label")
    return {
        "schema": LINEAGE_PROVENANCE_SCHEMA,
        "lineage_token": token,
        "provenance_kind": kind,
        "stable_across_edits": True,
        "source_sha256": source_sha256,
    }


def _identifier_tokens(value: str) -> List[str]:
    separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", value)
    return [item.lower() for item in re.split(r"[^A-Za-z0-9]+", separated) if item]


def _looks_ordinal_field(value: str) -> bool:
    lowered = value.lower()
    if lowered in _RESERVED_GEOMETRY_FIELDS:
        return True
    tokens = _identifier_tokens(value)
    if not tokens:
        return False
    if any(token in {"index", "ordinal"} for token in tokens):
        return True
    return bool(set(tokens) & _ENTITY_FIELD_TOKENS) and bool(
        set(tokens) & _ORDINAL_FIELD_TOKENS
    )


def _looks_unstable_numeric_lineage(value: str) -> bool:
    if value.isdigit():
        return True
    return _UNSTABLE_NUMERIC_LINEAGE.search(value) is not None


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise ValueError(f"{label} is invalid")
    return value


def _normalize_scalar(value: Any, label: str) -> Scalar:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite")
        return float(value)
    if isinstance(value, str) and value and len(value) <= 256:
        return value
    raise ValueError(f"{label} must be a bounded scalar")


def _finite(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{label} must be finite")
    return float(value)


def _bounded_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 256:
        raise ValueError(f"{label} must contain 1..256 characters")
    return value


def _canonical_json(value: Any) -> str:
    return yaml_io.dumps(value, sort_keys=True, max_bytes=16 * 1024 * 1024)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


_REPORT_FIELDS = {
    "schema",
    "algorithm",
    "source_entities_sha256",
    "source_topology_sha256",
    "target_entities_sha256",
    "target_topology_sha256",
    "role_sha256",
    "role_id",
    "physics_role",
    "terminal",
    "candidate_scores",
    "selected_entity_key",
    "selector",
    "uniqueness_margin",
    "minimum_uniqueness_margin",
    "ambiguity_certificate",
    "unresolved_certificate",
    "ordinal_entity_id_fallback_used",
    "report_sha256",
}


__all__ = [
    "ALGORITHM",
    "AMBIGUITY_SCHEMA",
    "ENTITY_SCHEMA",
    "LINEAGE_PROVENANCE_SCHEMA",
    "PREDICATE_SCHEMA",
    "REPORT_SCHEMA",
    "REPLAY_SCHEMA",
    "ROLE_SCHEMA",
    "SELECTOR_SCHEMA",
    "TERMINAL_AMBIGUOUS",
    "TERMINAL_BOUND",
    "TERMINAL_UNRESOLVED",
    "TOPOLOGY_EDGE_SCHEMA",
    "TOPOLOGY_SCHEMA",
    "apply_physics_role_selector",
    "replay_physics_role_binding",
    "synthesize_physics_role_binding",
]
