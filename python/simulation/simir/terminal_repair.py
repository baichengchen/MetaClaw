from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .validate import validate_simir


CONTACT_TOLERANCE = 1e-6


def apply_terminal_sheet_conductor_repair(
    simir: Mapping[str, Any],
    repair_candidate: Mapping[str, Any],
) -> Dict[str, Any]:
    """Patch a Terminal lumped-port SimIR repair candidate without launching a solver.

    The supported repair converts a lumped-port endpoint that currently lands on
    a solid box conductor into an explicit sheet conductor node, then rewires
    the lumped-port waveform endpoint to that new sheet. Preconditions are
    deliberately strict: axis-aligned frames only, box-face contact only, no
    existing candidate node/frame collisions, and full SimIR schema validation
    after patching.
    """

    if not isinstance(simir, Mapping) or not simir:
        return _failure("invalid_simir", "A non-empty SimIR document is required.")
    if not isinstance(repair_candidate, Mapping) or not repair_candidate:
        return _failure("invalid_repair_candidate", "A non-empty repair candidate is required.")

    if str(repair_candidate.get("kind") or "") != "terminal_sheet_conductor_conversion":
        return _failure(
            "unsupported_repair_kind",
            "Only terminal_sheet_conductor_conversion repair candidates are supported.",
            repair_kind=str(repair_candidate.get("kind") or ""),
        )

    simir_path = str(repair_candidate.get("simir_path") or "")
    excitation_index = _excitation_index_from_path(simir_path)
    if excitation_index is None:
        return _failure(
            "unsupported_simir_path",
            "Terminal repair requires a repair candidate path like excitations[0].",
            simir_path=simir_path,
        )

    patched = copy.deepcopy(dict(simir))
    excitations = patched.get("excitations")
    if not isinstance(excitations, list) or excitation_index < 0 or excitation_index >= len(excitations):
        return _failure(
            "excitation_not_found",
            f"Excitation at {simir_path!r} was not found.",
            simir_path=simir_path,
        )
    excitation = excitations[excitation_index]
    if not isinstance(excitation, dict) or excitation.get("kind") != "lumped_port":
        return _failure(
            "unsupported_excitation",
            f"Excitation at {simir_path!r} is not a lumped_port.",
            simir_path=simir_path,
        )

    waveform = excitation.get("waveform")
    if not isinstance(waveform, dict):
        return _failure("waveform_missing", f"Excitation at {simir_path!r} has no waveform object.")
    integration_line = waveform.get("integration_line")
    if not isinstance(integration_line, Mapping):
        return _failure("integration_line_missing", "Terminal repair requires a waveform integration_line.")
    start = _point3(integration_line.get("start"))
    end = _point3(integration_line.get("end"))
    if start is None or end is None:
        return _failure("invalid_integration_line", "integration_line.start and integration_line.end must be 3D points.")

    target_sheet = _find_node(patched, str(excitation.get("target_node") or ""))
    sheet_side = _target_sheet_reference_size(target_sheet)
    if sheet_side is None:
        return _failure(
            "target_sheet_missing",
            "Terminal repair requires a lumped-port target_node with plane geometry and size.",
            target_node=str(excitation.get("target_node") or ""),
        )

    blocked_conductors = [
        dict(item) for item in repair_candidate.get("blocked_conductors", []) if isinstance(item, Mapping)
    ]
    if not blocked_conductors:
        return _failure("blocked_conductors_missing", "Repair candidate has no blocked_conductors entries.")

    repairs: List[Dict[str, Any]] = []
    for blocked in blocked_conductors:
        prepared = _prepare_blocked_conductor_repair(patched, waveform, blocked, start, end, sheet_side)
        if not prepared.get("success"):
            return prepared
        repairs.append(prepared)

    frames = patched.setdefault("frames", [])
    nodes = patched.setdefault("nodes", [])
    if not isinstance(frames, list) or not isinstance(nodes, list):
        return _failure("invalid_simir_collections", "SimIR frames and nodes must be arrays.")

    waveform_updates: List[Dict[str, Any]] = []
    added_nodes: List[str] = []
    added_frames: List[str] = []
    for prepared in repairs:
        frame = prepared["frame"]
        node = prepared["node"]
        role = prepared["role"]
        field = "signal_node" if role == "signal" else "reference_node"
        frames.append(frame)
        nodes.append(node)
        waveform[field] = node["id"]
        added_nodes.append(node["id"])
        added_frames.append(frame["id"])
        waveform_updates.append(
            {
                "role": role,
                "field": field,
                "from": prepared["source_node_id"],
                "to": node["id"],
                "contact_point": prepared["contact_point"],
                "face": prepared["face"],
            }
        )
        _append_study_target_nodes(patched, prepared["source_node_id"], node["id"])

    validation_errors = validate_simir(patched)
    execution_policy = _execution_policy(
        note="Terminal repair patches and validates SimIR only; it never launches HFSS, AEDT, Sionna, or any solver."
    )
    repair_audit = {
        "kind": "terminal_sheet_conductor_conversion",
        "simir_path": simir_path,
        "added_nodes": added_nodes,
        "added_frames": added_frames,
        "waveform_updates": waveform_updates,
        "blocked_conductors": blocked_conductors,
        "operations": [dict(item) for item in repair_candidate.get("operations", []) if isinstance(item, Mapping)],
        "validation_errors": validation_errors,
        "execution_policy": dict(execution_policy),
    }
    return {
        "success": not validation_errors,
        "status": "repaired" if not validation_errors else "patched_validation_failed",
        "error": "" if not validation_errors else "Patched SimIR document did not pass validation.",
        "simir": patched,
        "validation_errors": validation_errors,
        "repair_audit": repair_audit,
        "execution_policy": execution_policy,
    }


def _prepare_blocked_conductor_repair(
    document: Mapping[str, Any],
    waveform: Mapping[str, Any],
    blocked: Mapping[str, Any],
    start: Sequence[float],
    end: Sequence[float],
    sheet_side: float,
) -> Dict[str, Any]:
    role = str(blocked.get("role") or "")
    if role not in {"signal", "reference"}:
        return _failure("unsupported_terminal_role", "Terminal repair role must be signal or reference.", role=role)
    field = "signal_node" if role == "signal" else "reference_node"
    source_node_id = str(blocked.get("node_id") or blocked.get("node") or blocked.get("current_node") or "")
    if not source_node_id:
        return _failure("blocked_node_missing", "Blocked conductor repair entry is missing node_id.")
    if str(waveform.get(field) or "") != source_node_id:
        return _failure(
            "waveform_endpoint_changed",
            f"Waveform {field} no longer references blocked conductor {source_node_id!r}.",
            expected_node_id=source_node_id,
            current_node_id=str(waveform.get(field) or ""),
        )

    candidate_sheet_node = str(blocked.get("candidate_sheet_node") or "").strip()
    if not candidate_sheet_node:
        return _failure("candidate_sheet_node_missing", "Blocked conductor repair entry is missing candidate_sheet_node.")
    if _find_node(document, candidate_sheet_node) is not None:
        return _failure(
            "candidate_sheet_node_already_exists",
            f"Candidate sheet node {candidate_sheet_node!r} already exists.",
            candidate_sheet_node=candidate_sheet_node,
        )
    frame_id = f"frame_{_safe_identifier(candidate_sheet_node)}"
    if _find_frame(document, frame_id) is not None:
        return _failure(
            "candidate_sheet_frame_already_exists",
            f"Candidate sheet frame {frame_id!r} already exists.",
            candidate_sheet_frame=frame_id,
        )

    source_node = _find_node(document, source_node_id)
    if source_node is None:
        return _failure("blocked_node_not_found", f"Blocked conductor node {source_node_id!r} was not found.")
    source_geometry = source_node.get("geometry") if isinstance(source_node.get("geometry"), Mapping) else {}
    if str(source_geometry.get("kind") or "") != "box":
        return _failure(
            "unsupported_blocked_geometry",
            "Terminal sheet repair currently supports box conductors with axis-aligned frames.",
            node_id=source_node_id,
            geometry_kind=str(source_geometry.get("kind") or ""),
        )

    source_translation = _axis_aligned_frame_translation(document, str(source_node.get("frame") or ""))
    if source_translation is None:
        return _failure(
            "unsupported_blocked_frame",
            "Terminal repair requires the blocked conductor frame to be axis-aligned with unit scale.",
            node_id=source_node_id,
            frame=str(source_node.get("frame") or ""),
        )

    size = _box_size(source_geometry)
    if size is None:
        return _failure("blocked_box_size_missing", f"Blocked conductor {source_node_id!r} has no box size.")

    contact_point = list(start if role == "signal" else end)
    face = _box_face_at_point(contact_point, source_translation, size)
    if face is None:
        return _failure(
            "terminal_repair_contact_invalid",
            "The lumped-port integration line endpoint does not land on a single blocked-conductor box face.",
            node_id=source_node_id,
            role=role,
            contact_point=contact_point,
        )

    material_id = _first_material_id(source_node)
    if not material_id:
        return _failure(
            "blocked_conductor_material_missing",
            f"Blocked conductor {source_node_id!r} has no material_id to copy to the sheet conductor.",
            node_id=source_node_id,
        )

    frame = {
        "id": frame_id,
        "parent": "world",
        "transform": {
            "translation": contact_point,
            "rotation": {"kind": "euler_xyz", "value": [0, 0, 0]},
            "scale": [1, 1, 1],
        },
    }
    node = {
        "id": candidate_sheet_node,
        "kind": "fixture",
        "label": f"{role} terminal sheet for {source_node_id}",
        "semantic_tags": [
            "terminal_repair",
            "sheet_conductor",
            f"terminal_{role}_sheet",
        ],
        "frame": frame_id,
        "geometry": {
            "kind": "plane",
            "parameters": {
                "orientation": face["orientation"],
                "size": [sheet_side, sheet_side],
            },
        },
        "material_slots": [{"slot": "surface", "material_id": material_id}],
    }
    return {
        "success": True,
        "role": role,
        "source_node_id": source_node_id,
        "contact_point": contact_point,
        "face": face,
        "frame": frame,
        "node": node,
    }


def _append_study_target_nodes(document: Mapping[str, Any], source_node_id: str, candidate_sheet_node: str) -> None:
    studies = document.get("studies", [])
    if not isinstance(studies, list):
        return
    for study in studies:
        if not isinstance(study, dict):
            continue
        target_nodes = study.get("target_nodes")
        if not isinstance(target_nodes, list):
            continue
        if source_node_id in target_nodes and candidate_sheet_node not in target_nodes:
            target_nodes.append(candidate_sheet_node)


def _target_sheet_reference_size(node: Optional[Mapping[str, Any]]) -> Optional[float]:
    if node is None:
        return None
    geometry = node.get("geometry") if isinstance(node.get("geometry"), Mapping) else {}
    if str(geometry.get("kind") or "") != "plane":
        return None
    parameters = geometry.get("parameters") if isinstance(geometry.get("parameters"), Mapping) else {}
    size = parameters.get("size")
    if not isinstance(size, list):
        return None
    values: List[float] = []
    for item in size:
        try:
            value = float(item)
        except (TypeError, ValueError):
            return None
        if value <= 0:
            return None
        values.append(value)
    return min(values) if values else None


def _box_size(geometry: Mapping[str, Any]) -> Optional[List[float]]:
    parameters = geometry.get("parameters") if isinstance(geometry.get("parameters"), Mapping) else {}
    size = parameters.get("size")
    if not isinstance(size, list):
        size = geometry.get("bounds")
    point = _point3(size)
    if point is None or any(value <= 0 for value in point):
        return None
    return point


def _box_face_at_point(point: Sequence[float], center: Sequence[float], size: Sequence[float]) -> Optional[Dict[str, Any]]:
    half = [float(item) / 2.0 for item in size]
    local = [float(point[index]) - float(center[index]) for index in range(3)]
    faces: List[Tuple[str, int, int]] = []
    for name, index in (("x", 0), ("y", 1), ("z", 2)):
        coordinate = local[index]
        if abs(abs(coordinate) - half[index]) > CONTACT_TOLERANCE:
            continue
        other_indexes = [item for item in range(3) if item != index]
        if all(abs(local[item]) <= half[item] + CONTACT_TOLERANCE for item in other_indexes):
            faces.append((name, index, 1 if coordinate >= 0 else -1))
    if len(faces) != 1:
        return None
    axis, _index, sign = faces[0]
    orientation = {"x": "YZ", "y": "ZX", "z": "XY"}[axis]
    return {"axis": axis, "side": "positive" if sign > 0 else "negative", "orientation": orientation}


def _axis_aligned_frame_translation(document: Mapping[str, Any], frame_id: str) -> Optional[List[float]]:
    if frame_id == "world":
        return [0.0, 0.0, 0.0]
    frame = _find_frame(document, frame_id)
    if frame is None:
        return None
    if frame.get("parent") != "world":
        return None
    transform = frame.get("transform") if isinstance(frame.get("transform"), Mapping) else {}
    translation = _point3(transform.get("translation"))
    if translation is None:
        return None
    rotation = transform.get("rotation") if isinstance(transform.get("rotation"), Mapping) else {}
    rotation_values = rotation.get("value", [0, 0, 0])
    rotation_point = _point3(rotation_values)
    if rotation_point is None or any(abs(value) > CONTACT_TOLERANCE for value in rotation_point):
        return None
    scale = _point3(transform.get("scale", [1, 1, 1]))
    if scale is None or any(abs(value - 1.0) > CONTACT_TOLERANCE for value in scale):
        return None
    return translation


def _point3(value: Any) -> Optional[List[float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    result: List[float] = []
    for item in value:
        try:
            result.append(float(item))
        except (TypeError, ValueError):
            return None
    return result


def _first_material_id(node: Mapping[str, Any]) -> str:
    slots = node.get("material_slots")
    if not isinstance(slots, list):
        return ""
    for slot in slots:
        if isinstance(slot, Mapping) and slot.get("material_id"):
            return str(slot.get("material_id"))
    return ""


def _find_node(document: Mapping[str, Any], node_id: str) -> Optional[Dict[str, Any]]:
    nodes = document.get("nodes", [])
    if not isinstance(nodes, list):
        return None
    for node in nodes:
        if isinstance(node, dict) and str(node.get("id")) == str(node_id):
            return node
    return None


def _find_frame(document: Mapping[str, Any], frame_id: str) -> Optional[Dict[str, Any]]:
    frames = document.get("frames", [])
    if not isinstance(frames, list):
        return None
    for frame in frames:
        if isinstance(frame, dict) and str(frame.get("id")) == str(frame_id):
            return frame
    return None


def _safe_identifier(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_")
    return safe or "terminal_sheet"


def _excitation_index_from_path(path: str) -> Optional[int]:
    match = re.fullmatch(r"excitations\[(\d+)\]", path)
    if not match:
        return None
    return int(match.group(1))


def _execution_policy(note: str = "") -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "mode": "simir_terminal_repair_only",
        "solver_execution": False,
        "artifact_translation": False,
    }
    if note:
        payload["note"] = note
    return payload


def _failure(code: str, message: str, **extra: Any) -> Dict[str, Any]:
    return {
        "success": False,
        "status": code,
        "error": message,
        "validation_errors": [],
        "execution_policy": _execution_policy(),
        **extra,
    }
