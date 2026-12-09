from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .validate import validate_simir


TIME_FACTORS_TO_SECONDS = {
    "s": 1.0,
    "ms": 1.0e-3,
    "us": 1.0e-6,
    "ns": 1.0e-9,
    "ps": 1.0e-12,
}
SUPPORTED_INTERPOLATION_POLICIES = {
    "",
    "none",
    "no_interpolation",
    "sample_only",
    "sampled_only",
    "explicit_samples",
    "explicit_samples_only",
    "discrete_samples",
}
SUPPORTED_SNAPSHOT_POLICIES = {
    "",
    "translate_initial_frame_only",
    "static_frame_snapshot",
    "explicit_samples_only",
}
STRICT_RELATION_SOURCE_INHERITS_TARGET = {"inside", "semantic_part_of", "attached_to", "layered_on"}
STRICT_RELATION_TARGET_INHERITS_SOURCE = {"contains"}
SUPPORTED_RELATION_INHERITANCE_POLICIES = {
    "",
    "frame_tree",
    "inherit_frame",
    "preserve_offset",
    "preserve_relative_offset",
    "strict_relative_offset",
}
RELATION_OFFSET_TOLERANCE = 1.0e-7


@dataclass(frozen=True)
class MotionSnapshot:
    time: Dict[str, Any]
    simir: Dict[str, Any]
    moved_nodes: List[str] = field(default_factory=list)
    validation_errors: List[str] = field(default_factory=list)
    policy_checks: Dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return not self.validation_errors

    def to_dict(self) -> Dict[str, Any]:
        return {
            "time": dict(self.time),
            "simir_id": self.simir.get("metadata", {}).get("id") if isinstance(self.simir.get("metadata"), Mapping) else "",
            "moved_nodes": list(self.moved_nodes),
            "success": self.success,
            "validation_errors": list(self.validation_errors),
            "policy_checks": dict(self.policy_checks),
        }


@dataclass(frozen=True)
class MotionSnapshotExpansion:
    success: bool
    snapshots: List[MotionSnapshot] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "snapshot_count": len(self.snapshots),
            "snapshots": [snapshot.to_dict() for snapshot in self.snapshots],
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def expand_motion_snapshots(
    simir: Mapping[str, Any],
    *,
    requested_times: Optional[Sequence[Mapping[str, Any]]] = None,
    remove_motion: bool = True,
) -> MotionSnapshotExpansion:
    """Expand node motion samples into validated static SimIR snapshots.

    The helper deliberately supports only explicit sampled translations. It
    does not interpolate, rotate, or deform geometry. Unsupported motion is
    reported as an error so solver adapters never mistake a dynamic scene for a
    solved time-varying simulation.
    """

    base_errors = validate_simir(simir)
    if base_errors:
        return MotionSnapshotExpansion(success=False, errors=[f"base SimIR invalid: {error}" for error in base_errors])

    frames = _frame_map(simir)
    nodes = [node for node in simir.get("nodes", []) if isinstance(node, Mapping)]
    moving_nodes = [_moving_node_spec(index, node) for index, node in enumerate(nodes) if _node_motion(node)]
    if not moving_nodes:
        return MotionSnapshotExpansion(success=False, errors=["SimIR document does not contain any nodes with motion samples."])

    errors: List[str] = []
    warnings: List[str] = []
    for spec in moving_nodes:
        _validate_motion_node_spec(spec, frames, errors)
    relation_checks = _motion_relation_checks(simir, frames, nodes, moving_nodes, errors, warnings)
    if errors:
        return MotionSnapshotExpansion(success=False, errors=errors, warnings=warnings)
    policy_checks = _motion_policy_summary(relation_checks)

    times = _requested_or_union_times(moving_nodes, requested_times, errors)
    if errors:
        return MotionSnapshotExpansion(success=False, errors=errors, warnings=warnings)

    snapshots: List[MotionSnapshot] = []
    ordered_specs = sorted(moving_nodes, key=lambda item: _frame_depth(frames, item["frame_id"]))
    for time in times:
        snapshot = copy.deepcopy(simir)
        snapshot_frames = _frame_map(snapshot)
        moved_nodes: List[str] = []
        snapshot_errors: List[str] = []
        for spec in ordered_specs:
            sample = _sample_for_time(spec, time)
            if sample is None:
                snapshot_errors.append(
                    f"nodes[{spec['node_index']}].motion.samples has no sample at {_time_label(time)!r}."
                )
                continue
            local_translation = _snapshot_local_translation(spec, sample, snapshot_frames, snapshot_errors)
            if local_translation is None:
                continue
            frame = snapshot_frames.get(spec["frame_id"])
            if frame is None:
                snapshot_errors.append(f"nodes[{spec['node_index']}].frame references missing frame {spec['frame_id']!r}.")
                continue
            frame.setdefault("transform", {})["translation"] = local_translation
            moved_nodes.append(str(spec["node_id"]))

        snapshot_errors.extend(_snapshot_relation_policy_errors(relation_checks, snapshot_frames))
        if remove_motion:
            _remove_node_motion(snapshot)
        _annotate_snapshot(
            snapshot,
            time=time,
            moved_nodes=moved_nodes,
            remove_motion=remove_motion,
            policy_checks=policy_checks,
        )
        validation_errors = validate_simir(snapshot)
        snapshot_errors.extend(validation_errors)
        snapshots.append(
            MotionSnapshot(
                time=dict(time),
                simir=snapshot,
                moved_nodes=moved_nodes,
                validation_errors=snapshot_errors,
                policy_checks=dict(policy_checks),
            )
        )

    all_errors = [error for snapshot in snapshots for error in snapshot.validation_errors]
    return MotionSnapshotExpansion(success=not all_errors, snapshots=snapshots, errors=all_errors, warnings=warnings)


def _moving_node_spec(index: int, node: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "node_index": index,
        "node_id": node.get("id", index),
        "frame_id": node.get("frame"),
        "motion": _node_motion(node),
    }


def _node_motion(node: Mapping[str, Any]) -> Mapping[str, Any]:
    motion = node.get("motion")
    return motion if isinstance(motion, Mapping) and motion else {}


def _validate_motion_node_spec(spec: Mapping[str, Any], frames: Mapping[str, Mapping[str, Any]], errors: List[str]) -> None:
    frame_id = spec.get("frame_id")
    if frame_id not in frames:
        errors.append(f"nodes[{spec['node_index']}].frame references missing frame {frame_id!r}.")
        return
    motion = spec.get("motion") if isinstance(spec.get("motion"), Mapping) else {}
    if str(motion.get("kind", "trajectory")).casefold() not in {"trajectory", "sampled_trajectory"}:
        errors.append(f"nodes[{spec['node_index']}].motion.kind must be 'trajectory' or 'sampled_trajectory'.")
    interpolation_policy = _policy_name(
        motion,
        ("interpolation_policy", "interpolation", "interpolation_mode"),
    )
    if interpolation_policy not in SUPPORTED_INTERPOLATION_POLICIES:
        errors.append(
            f"nodes[{spec['node_index']}].motion.interpolation_policy {interpolation_policy!r} is not supported; "
            "snapshot expansion requires explicit sampled times."
        )
    snapshot_policy = _policy_name(motion, ("snapshot_policy", "snapshot_expansion_policy"))
    if snapshot_policy not in SUPPORTED_SNAPSHOT_POLICIES:
        errors.append(
            f"nodes[{spec['node_index']}].motion.snapshot_policy {snapshot_policy!r} is not supported by static snapshot expansion."
        )
    samples = motion.get("samples")
    if not isinstance(samples, list) or not samples:
        errors.append(f"nodes[{spec['node_index']}].motion.samples must include at least one sample.")
        return
    seen_times: set[Tuple[str, float]] = set()
    for sample_index, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            errors.append(f"nodes[{spec['node_index']}].motion.samples[{sample_index}] must be an object.")
            continue
        time = _sample_time(sample)
        if time is None:
            errors.append(f"nodes[{spec['node_index']}].motion.samples[{sample_index}].time must be a quantity.")
            continue
        try:
            key = _time_key(time)
        except ValueError as exc:
            errors.append(f"nodes[{spec['node_index']}].motion.samples[{sample_index}].time: {exc}")
            continue
        if key in seen_times:
            errors.append(f"nodes[{spec['node_index']}].motion.samples contains duplicate time {_time_label(time)!r}.")
        seen_times.add(key)
        if _sample_translation(sample) is None:
            errors.append(f"nodes[{spec['node_index']}].motion.samples[{sample_index}].translation must be a numeric 3-vector.")

    coordinate_frame = str(motion.get("coordinate_frame", "world"))
    parent = frames.get(str(frame_id), {}).get("parent")
    supported_frames = {"world", "parent_frame", "local", str(frame_id)}
    if parent is not None:
        supported_frames.add(str(parent))
    if coordinate_frame not in supported_frames:
        errors.append(
            f"nodes[{spec['node_index']}].motion.coordinate_frame {coordinate_frame!r} is not supported for snapshot expansion."
        )
    if coordinate_frame == "world" and not _frame_chain_is_axis_aligned(frames, str(frame_id)):
        errors.append(f"nodes[{spec['node_index']}].motion uses world coordinates but its frame chain is not axis-aligned.")


def _motion_relation_checks(
    simir: Mapping[str, Any],
    frames: Mapping[str, Mapping[str, Any]],
    nodes: Sequence[Mapping[str, Any]],
    moving_nodes: Sequence[Mapping[str, Any]],
    errors: List[str],
    warnings: List[str],
) -> List[Dict[str, Any]]:
    node_by_id = {str(node.get("id")): node for node in nodes if node.get("id")}
    moving_frames = {str(spec.get("frame_id")) for spec in moving_nodes if spec.get("frame_id")}
    checks: List[Dict[str, Any]] = []

    for index, relation in enumerate(simir.get("relations", []) or []):
        if not isinstance(relation, Mapping):
            continue
        kind = str(relation.get("kind") or "")
        if kind in STRICT_RELATION_SOURCE_INHERITS_TARGET:
            dependent_node_id = str(relation.get("source") or "")
            anchor_node_id = str(relation.get("target") or "")
        elif kind in STRICT_RELATION_TARGET_INHERITS_SOURCE:
            dependent_node_id = str(relation.get("target") or "")
            anchor_node_id = str(relation.get("source") or "")
        else:
            continue

        relation_policy = _policy_name(
            relation,
            ("motion_inheritance", "motion_inheritance_policy", "inheritance_policy"),
        )
        if relation_policy not in SUPPORTED_RELATION_INHERITANCE_POLICIES:
            errors.append(
                f"relations[{index}].motion_inheritance {relation_policy!r} is not supported for motion snapshot expansion."
            )
            continue

        dependent_node = node_by_id.get(dependent_node_id)
        anchor_node = node_by_id.get(anchor_node_id)
        if not isinstance(dependent_node, Mapping) or not isinstance(anchor_node, Mapping):
            continue
        dependent_frame = str(dependent_node.get("frame") or "")
        anchor_frame = str(anchor_node.get("frame") or "")
        if dependent_frame not in frames or anchor_frame not in frames:
            continue

        motion_sensitive = _frame_inherits_motion(frames, dependent_frame, moving_frames) or _frame_inherits_motion(
            frames, anchor_frame, moving_frames
        )
        if motion_sensitive and not _frame_is_descendant_of(frames, dependent_frame, anchor_frame):
            warnings.append(
                f"relations[{index}] {relation.get('id')!r} is motion-sensitive but frame ancestry does not encode "
                "the inheritance path; snapshot offsets will be checked explicitly."
            )

        baseline_offset = _relative_translation(frames, dependent_frame, anchor_frame)
        checks.append(
            {
                "index": index,
                "id": str(relation.get("id") or f"relation_{index}"),
                "kind": kind,
                "dependent_node": dependent_node_id,
                "anchor_node": anchor_node_id,
                "dependent_frame": dependent_frame,
                "anchor_frame": anchor_frame,
                "baseline_offset": baseline_offset,
                "motion_sensitive": motion_sensitive,
            }
        )
    return checks


def _snapshot_relation_policy_errors(
    relation_checks: Sequence[Mapping[str, Any]],
    snapshot_frames: Mapping[str, Mapping[str, Any]],
) -> List[str]:
    errors: List[str] = []
    for check in relation_checks:
        dependent_frame = str(check.get("dependent_frame") or "")
        anchor_frame = str(check.get("anchor_frame") or "")
        if dependent_frame not in snapshot_frames or anchor_frame not in snapshot_frames:
            errors.append(
                f"relations[{check.get('index')}].{check.get('kind')} cannot verify inherited motion because a frame is missing."
            )
            continue
        baseline = _vector3(check.get("baseline_offset"), [0.0, 0.0, 0.0])
        observed = _relative_translation(snapshot_frames, dependent_frame, anchor_frame)
        delta = [observed[index] - baseline[index] for index in range(3)]
        if any(abs(value) > RELATION_OFFSET_TOLERANCE for value in delta):
            errors.append(
                f"relations[{check.get('index')}] {check.get('id')!r} kind {check.get('kind')!r} does not preserve "
                f"relative frame offset during motion expansion: expected {baseline}, observed {observed}."
            )
    return errors


def _motion_policy_summary(relation_checks: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    kinds = sorted({str(check.get("kind") or "") for check in relation_checks if check.get("kind")})
    return {
        "interpolation_policy": "explicit_samples_only",
        "relation_policy": "preserve_strict_relation_offsets",
        "relation_check_count": len(relation_checks),
        "motion_sensitive_relation_count": sum(1 for check in relation_checks if check.get("motion_sensitive")),
        "strict_relation_kinds": kinds,
    }


def _requested_or_union_times(
    moving_nodes: Sequence[Mapping[str, Any]],
    requested_times: Optional[Sequence[Mapping[str, Any]]],
    errors: List[str],
) -> List[Dict[str, Any]]:
    if requested_times is not None:
        times: List[Dict[str, Any]] = []
        seen: set[Tuple[str, float]] = set()
        for index, raw_time in enumerate(requested_times):
            time = _normalize_time(raw_time)
            if time is None:
                errors.append(f"requested_times[{index}] must be a quantity with numeric value and supported unit.")
                continue
            key = _time_key(time)
            if key not in seen:
                times.append(time)
                seen.add(key)
        return sorted(times, key=_time_seconds)

    times_by_key: Dict[Tuple[str, float], Dict[str, Any]] = {}
    for spec in moving_nodes:
        motion = spec.get("motion") if isinstance(spec.get("motion"), Mapping) else {}
        for sample in motion.get("samples", []) or []:
            if not isinstance(sample, Mapping):
                continue
            time = _sample_time(sample)
            if time is not None:
                times_by_key[_time_key(time)] = dict(time)
    return sorted(times_by_key.values(), key=_time_seconds)


def _sample_for_time(spec: Mapping[str, Any], time: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    wanted = _time_key(time)
    motion = spec.get("motion") if isinstance(spec.get("motion"), Mapping) else {}
    for sample in motion.get("samples", []) or []:
        if isinstance(sample, Mapping):
            sample_time = _sample_time(sample)
            if sample_time is not None and _time_key(sample_time) == wanted:
                return sample
    return None


def _snapshot_local_translation(
    spec: Mapping[str, Any],
    sample: Mapping[str, Any],
    frames: Mapping[str, Mapping[str, Any]],
    errors: List[str],
) -> Optional[List[float]]:
    frame_id = str(spec.get("frame_id"))
    motion = spec.get("motion") if isinstance(spec.get("motion"), Mapping) else {}
    translation = _sample_translation(sample)
    if translation is None:
        errors.append(f"nodes[{spec['node_index']}].motion sample has no numeric translation.")
        return None

    coordinate_frame = str(motion.get("coordinate_frame", "world"))
    frame = frames.get(frame_id)
    if frame is None:
        errors.append(f"nodes[{spec['node_index']}].frame references missing frame {frame_id!r}.")
        return None
    parent = frame.get("parent")
    if coordinate_frame == "world":
        parent_translation = _absolute_translation(frames, str(parent)) if parent else [0.0, 0.0, 0.0]
        return [translation[index] - parent_translation[index] for index in range(3)]
    if coordinate_frame in {"parent_frame", "local", frame_id} or (parent is not None and coordinate_frame == str(parent)):
        return translation
    errors.append(f"nodes[{spec['node_index']}].motion.coordinate_frame {coordinate_frame!r} is unsupported.")
    return None


def _annotate_snapshot(
    snapshot: Dict[str, Any],
    *,
    time: Mapping[str, Any],
    moved_nodes: Sequence[str],
    remove_motion: bool,
    policy_checks: Mapping[str, Any],
) -> None:
    metadata = snapshot.setdefault("metadata", {})
    source_document_id = str(metadata.get("id") or "simir")
    metadata["id"] = f"{source_document_id}_snapshot_{_safe_time_suffix(time)}"
    metadata["updated_at"] = datetime.now().isoformat(timespec="seconds")
    metadata["motion_snapshot"] = {
        "source_document_id": source_document_id,
        "time": dict(time),
        "moved_nodes": list(moved_nodes),
        "policy": "static_frame_snapshot",
        "motion_removed": bool(remove_motion),
        "interpolation_policy": str(policy_checks.get("interpolation_policy") or "explicit_samples_only"),
        "relation_policy": str(policy_checks.get("relation_policy") or "preserve_strict_relation_offsets"),
        "relation_check_count": int(policy_checks.get("relation_check_count") or 0),
        "motion_sensitive_relation_count": int(policy_checks.get("motion_sensitive_relation_count") or 0),
        "strict_relation_kinds": list(policy_checks.get("strict_relation_kinds") or []),
    }
    source_ref = {
        "id": "source_motion_snapshot_expansion",
        "kind": "generated",
        "label": "MetaClaw deterministic motion snapshot expansion",
        "license_note": "Generated from existing SimIR motion samples; no external material or solver data imported.",
    }
    source_refs = metadata.setdefault("source_refs", [])
    if isinstance(source_refs, list) and not any(isinstance(item, Mapping) and item.get("id") == source_ref["id"] for item in source_refs):
        source_refs.append(source_ref)

    for study in snapshot.get("studies", []) or []:
        if not isinstance(study, dict):
            continue
        hints = study.setdefault("solver_hints", {})
        if isinstance(hints, dict):
            hints["motion_expansion"] = "static_frame_snapshot"
            hints["motion_snapshot_time"] = dict(time)
            hints["motion_source_document_id"] = source_document_id


def _remove_node_motion(snapshot: Dict[str, Any]) -> None:
    for node in snapshot.get("nodes", []) or []:
        if isinstance(node, dict):
            node.pop("motion", None)


def _frame_map(simir: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    return {
        str(frame.get("id")): frame
        for frame in simir.get("frames", []) or []
        if isinstance(frame, Mapping) and frame.get("id")
    }


def _absolute_translation(
    frames: Mapping[str, Mapping[str, Any]],
    frame_id: str,
    seen: Optional[set[str]] = None,
) -> List[float]:
    if seen is None:
        seen = set()
    if frame_id in seen:
        raise ValueError(f"Frame parent cycle detected at {frame_id!r}.")
    seen.add(frame_id)
    frame = frames.get(frame_id)
    if frame is None:
        return [0.0, 0.0, 0.0]
    transform = frame.get("transform", {}) if isinstance(frame.get("transform"), Mapping) else {}
    local = _vector3(transform.get("translation"), [0.0, 0.0, 0.0])
    parent = frame.get("parent")
    base = _absolute_translation(frames, str(parent), seen) if parent else [0.0, 0.0, 0.0]
    return [base[index] + local[index] for index in range(3)]


def _relative_translation(
    frames: Mapping[str, Mapping[str, Any]],
    dependent_frame: str,
    anchor_frame: str,
) -> List[float]:
    dependent_abs = _absolute_translation(frames, dependent_frame)
    anchor_abs = _absolute_translation(frames, anchor_frame)
    return [dependent_abs[index] - anchor_abs[index] for index in range(3)]


def _frame_is_descendant_of(
    frames: Mapping[str, Mapping[str, Any]],
    frame_id: str,
    ancestor_frame_id: str,
) -> bool:
    current = frame_id
    seen: set[str] = set()
    while current in frames:
        if current == ancestor_frame_id:
            return True
        if current in seen:
            return False
        seen.add(current)
        parent = frames[current].get("parent")
        if parent is None:
            return False
        current = str(parent)
    return False


def _frame_inherits_motion(
    frames: Mapping[str, Mapping[str, Any]],
    frame_id: str,
    moving_frames: set[str],
) -> bool:
    current = frame_id
    seen: set[str] = set()
    while current in frames:
        if current in moving_frames:
            return True
        if current in seen:
            return False
        seen.add(current)
        parent = frames[current].get("parent")
        if parent is None:
            return False
        current = str(parent)
    return False


def _frame_depth(frames: Mapping[str, Mapping[str, Any]], frame_id: str) -> int:
    depth = 0
    seen: set[str] = set()
    current = frame_id
    while current in frames:
        if current in seen:
            return depth
        seen.add(current)
        parent = frames[current].get("parent")
        if parent is None:
            return depth
        current = str(parent)
        depth += 1
    return depth


def _frame_chain_is_axis_aligned(frames: Mapping[str, Mapping[str, Any]], frame_id: str) -> bool:
    seen: set[str] = set()
    current = frame_id
    while current in frames:
        if current in seen:
            return False
        seen.add(current)
        frame = frames[current]
        transform = frame.get("transform", {}) if isinstance(frame.get("transform"), Mapping) else {}
        rotation = transform.get("rotation", {}) if isinstance(transform.get("rotation"), Mapping) else {}
        values = rotation.get("value", []) if isinstance(rotation, Mapping) else []
        if isinstance(values, list) and any(abs(float(value)) > 1.0e-9 for value in values if isinstance(value, (int, float))):
            return False
        scale = _vector3(transform.get("scale"), [1.0, 1.0, 1.0])
        if any(abs(value - 1.0) > 1.0e-9 for value in scale):
            return False
        parent = frame.get("parent")
        if parent is None:
            return True
        current = str(parent)
    return True


def _sample_time(sample: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    return _normalize_time(sample.get("time"))


def _normalize_time(value: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(value, Mapping):
        return None
    raw_value = value.get("value")
    unit = value.get("unit")
    if not isinstance(raw_value, (int, float)) or str(unit) not in TIME_FACTORS_TO_SECONDS:
        return None
    return {"value": float(raw_value), "unit": str(unit)}


def _time_key(time: Mapping[str, Any]) -> Tuple[str, float]:
    normalized = _normalize_time(time)
    if normalized is None:
        raise ValueError(f"unsupported time quantity {time!r}")
    return ("seconds", round(_time_seconds(normalized), 18))


def _time_seconds(time: Mapping[str, Any]) -> float:
    unit = str(time.get("unit"))
    if unit not in TIME_FACTORS_TO_SECONDS:
        raise ValueError(f"unsupported time unit {unit!r}")
    return float(time.get("value")) * TIME_FACTORS_TO_SECONDS[unit]


def _time_label(time: Mapping[str, Any]) -> str:
    return f"{time.get('value'):g}{time.get('unit')}"


def _safe_time_suffix(time: Mapping[str, Any]) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", _time_label(time)).strip("_").lower() or "time"


def _policy_name(mapping: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        if key not in mapping:
            continue
        value = mapping.get(key)
        if isinstance(value, Mapping):
            for nested_key in ("policy", "kind", "mode", "name"):
                nested = value.get(nested_key)
                if nested is not None:
                    return str(nested).strip().casefold()
            return ""
        if isinstance(value, bool):
            return "enabled" if value else ""
        if value is not None:
            return str(value).strip().casefold()
    return ""


def _sample_translation(sample: Mapping[str, Any]) -> Optional[List[float]]:
    return _maybe_vector3(sample.get("translation"))


def _vector3(value: Any, fallback: Sequence[float]) -> List[float]:
    parsed = _maybe_vector3(value)
    return parsed if parsed is not None else [float(item) for item in fallback]


def _maybe_vector3(value: Any) -> Optional[List[float]]:
    if not isinstance(value, list) or len(value) != 3:
        return None
    if not all(isinstance(item, (int, float)) for item in value):
        return None
    return [float(item) for item in value]
