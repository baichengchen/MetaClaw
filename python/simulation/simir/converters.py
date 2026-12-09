from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

if __package__ == "simir":  # Retained flat runtime import surface.
    from materials import MaterialLibraryStore, MaterialLookupError
else:
    from ..materials import MaterialLibraryStore, MaterialLookupError

from .material_grounding import (
    MaterialGroundingContext,
    ground_material_record,
    load_material_grounding_context,
    material_record_to_simir,
    resolve_material_suggestions,
)
from .models import (
    build_simir_document,
    make_frame,
    make_property,
    make_quantity,
    make_source_ref,
    material_from_em_properties,
    stable_id,
)
from .validate import validate_simir


@dataclass
class ConversionResult:
    simir: Dict[str, Any]
    warnings: List[str]
    errors: List[str]

    @property
    def success(self) -> bool:
        return not self.errors


def geometry_ir_to_simir(
    ops: List[Mapping[str, Any]],
    *,
    document_id: str = "geometry_ir_conversion",
    summary: str = "Converted MetaClaw Geometry IR document.",
    material_store: Optional[MaterialLibraryStore] = None,
) -> ConversionResult:
    if __package__ == "simir":  # Retained flat runtime import surface.
        from geometry_ir import prepare_geometry_ir_for_computation
    else:
        from ..geometry_ir import prepare_geometry_ir_for_computation

    prepared = prepare_geometry_ir_for_computation(ops)
    warnings: List[str] = list(prepared.warnings)
    if prepared.errors:
        return ConversionResult(simir={}, warnings=warnings, errors=[f"Geometry IR validation failed: {err}" for err in prepared.errors])
    ops = prepared.ops

    grounding = load_material_grounding_context(store=material_store)
    if not grounding.available and grounding.unavailable_reason:
        warnings.append(grounding.unavailable_reason)

    source_refs = [
        make_source_ref(
            "source_geometry_ir",
            kind="generated",
            label="MetaClaw Geometry IR conversion input",
        ),
        make_source_ref(
            "source_assumption",
            kind="assumption",
            label="MetaClaw converter assumption",
        ),
    ]
    materials: Dict[str, Dict[str, Any]] = {}
    frames: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []
    relations: List[Dict[str, Any]] = []
    excitations: List[Dict[str, Any]] = []
    boundaries: List[Dict[str, Any]] = []
    frequency_ghz: Optional[float] = None
    outputs: List[str] = []
    mesh_policy: Dict[str, Any] = {"resolution": "normal"}
    solver_hints: Dict[str, Any] = {}
    node_ids_by_name: Dict[str, str] = {}
    explicit_ground_ids: set[str] = set()
    conversion_errors: List[str] = []

    for index, op in enumerate(ops):
        kind = str(op.get("op"))
        if kind in {"domain", "solver_hint"}:
            if kind == "solver_hint":
                solver_hints.update({key: value for key, value in op.items() if key != "op"})
            continue
        if kind in {"box", "cylinder", "sphere", "polygon_extrude", "ring", "cone", "torus"}:
            node, frame = _geometry_shape_node(op, index, materials, node_ids_by_name, warnings, grounding)
            nodes.append(node)
            frames.append(frame)
            continue
        if kind in {"subtract", "union", "intersect"}:
            rel = _boolean_relation(op, index, node_ids_by_name, warnings)
            if rel:
                relations.append(rel)
            continue
        if kind == "ground_plane":
            node, frame = _ground_plane_node(op, index, materials, warnings, grounding)
            nodes.append(node)
            frames.append(frame)
            node_ids_by_name[str(op.get("name") or "ground_plane")] = node["id"]
            size = op.get("size")
            if (isinstance(size, list) and len(size) in (2, 3)
                    and all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in size[:2])):
                explicit_ground_ids.add(node["id"])
            continue
        if kind == "assign_material":
            conversion_errors.append("assign_material is not represented by this Geometry IR converter; set material and properties directly on the target shape before export")
            continue
        if kind == "symmetry":
            conversion_errors.append("symmetry is not represented by this Geometry IR converter; define explicit supported symmetry boundaries in SimIR before export")
            continue
        if kind in {"port", "excitation"}:
            excitations.append(_geometry_excitation(op, index, frequency_ghz))
            continue
        if kind == "boundary":
            boundaries.extend(_geometry_boundaries(op, index))
            continue
        if kind == "frequency":
            frequency_ghz = _frequency_ghz(op)
            continue
        if kind == "output":
            outputs.extend(str(term) for term in op.get("terms", []) if term)
            continue
        if kind == "mesh_override":
            mesh_policy = _mesh_policy(op)
            continue

    if frequency_ghz is None:
        return ConversionResult(simir={}, warnings=warnings, errors=["Geometry IR did not produce a frequency for SimIR study."])
    if not outputs:
        outputs = ["S11"]
        warnings.append("Geometry IR did not specify output terms; defaulted to S11 after legacy validation.")

    for material in materials.values():
        properties = material.get("domains", {}).get("em", {})
        if properties and all(prop.get("source_ref") == "source_assumption" for prop in properties.values()):
            conversion_errors.append(
                f"Material {material['name']!r} has no resolved electrical values; select a library material "
                "or provide finite numerical electrical properties. The default material assumption cannot be used for computation."
            )
    grounds = [node for node in nodes if "ground_plane" in node.get("semantic_tags", [])]
    for boundary in boundaries:
        if boundary["kind"] != "pec":
            continue
        axis = boundary["properties"].get("legacy_axis")
        if axis == "z_min" and len(grounds) == 1 and grounds[0]["id"] in explicit_ground_ids:
            ground = grounds[0]
            if ground["geometry"]["kind"] == "plane":
                ground["material_slots"] = []
                boundary.update(target=ground["id"], properties={"assignment": "object"})
                warnings.append(
                    f"Ground plane {ground['label']!r} uses the explicitly requested ideal PEC sheet boundary; "
                    "its declared bulk material does not define a finite-thickness conductor."
                )
            else:
                boundary.update(target=ground["id"], properties={"side": "z_min"})
        else:
            conversion_errors.append(
                f"Legacy domain PEC at {axis} needs exactly one explicit ground_plane with finite positive XY size; "
                "declare the physical conductor or use the canonical Unit Cell Designer."
            )

    study = {
        "id": "study_geometry_frequency_domain",
        "kind": _study_kind_from_solver_hints(solver_hints, default="fem_frequency_domain"),
        "target_nodes": [node["id"] for node in nodes],
        "frequency": make_quantity(frequency_ghz, "GHz"),
        "mesh": mesh_policy,
        "solver_hints": solver_hints,
        "outputs": [_result_spec(term) for term in outputs],
    }

    document = build_simir_document(
        document_id=document_id,
        task_type="antenna_design",
        summary=summary,
        units={
            "length": "mm",
            "frequency": "GHz",
            "time": "ns",
            "temperature": "K",
            "angle": "deg",
            "coordinate_system": "right_handed_z_up",
        },
        frames=frames,
        materials=list(materials.values()),
        nodes=nodes,
        relations=relations,
        excitations=excitations,
        boundaries=boundaries,
        studies=[study],
        source_refs=source_refs,
        adapter_policy={
            "preferred_targets": ["hfss", "ansys_aedt"],
            "accuracy_mode": "screening",
            "require_loss_report": True,
            "allow_surrogates": False,
        },
    )
    result = _validated(document, warnings)
    result.errors[:0] = conversion_errors
    return result


def scene_ir_to_simir(
    ops: List[Mapping[str, Any]],
    *,
    document_id: str = "scene_ir_conversion",
    summary: str = "Converted MetaClaw Scene IR document.",
    material_store: Optional[MaterialLibraryStore] = None,
) -> ConversionResult:
    from scene_ir import OBSTACLE_TYPES, WALL_MATERIALS, validate_scene_ir

    legacy_errors = validate_scene_ir(list(ops))
    if legacy_errors:
        return ConversionResult(simir={}, warnings=[], errors=[f"Scene IR validation failed: {err}" for err in legacy_errors])

    source_refs = [
        make_source_ref("source_scene_ir", kind="generated", label="MetaClaw Scene IR conversion input"),
        make_source_ref("source_assumption", kind="assumption", label="MetaClaw converter assumption"),
    ]
    warnings: List[str] = []
    grounding = load_material_grounding_context(store=material_store)
    if not grounding.available and grounding.unavailable_reason:
        warnings.append(grounding.unavailable_reason)
    materials: Dict[str, Dict[str, Any]] = {
        "mat_air": material_from_em_properties("air", {"eps_r": 1.0, "sigma": 0.0}, source_ref="source_assumption")
    }
    frames: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []
    sensors: List[Dict[str, Any]] = []
    relations: List[Dict[str, Any]] = []
    frequency_ghz = 60.0
    room_node_id = ""

    for index, op in enumerate(ops):
        kind = str(op.get("op"))
        if kind == "room":
            wall_material = str(op.get("wall_material", "concrete"))
            wall_props = WALL_MATERIALS.get(wall_material, {})
            material_id = _ensure_material(materials, wall_material, wall_props, source_ref="source_scene_ir", grounding=grounding, warnings=warnings)
            width = float(op.get("width_m", 10.0))
            length = float(op.get("length_m", 8.0))
            height = float(op.get("height_m", 3.0))
            room_node_id = "node_room"
            frames.append(make_frame("frame_room", translation=[width / 2.0, length / 2.0, height / 2.0]))
            nodes.append(
                {
                    "id": room_node_id,
                    "kind": "room",
                    "label": "Room",
                    "semantic_tags": ["room", "air_volume"],
                    "frame": "frame_room",
                    "geometry": {"kind": "box", "parameters": {"size": [width, length, height]}, "bounds": [width, length, height]},
                    "material_slots": [{"slot": "walls", "material_id": material_id}, {"slot": "medium", "material_id": "mat_air"}],
                }
            )
        elif kind in {"wall", "floor", "ceiling"}:
            node, frame = _surface_node(op, index, materials, warnings, grounding)
            frames.append(frame)
            nodes.append(node)
            if room_node_id:
                relations.append({"id": f"rel_{node['id']}_room", "kind": "semantic_part_of", "source": node["id"], "target": room_node_id})
        elif kind == "tx":
            node, frame, sensor = _scene_sensor_node(op, index, sensor_kind="transmitter")
            frames.append(frame)
            nodes.append(node)
            sensors.append(sensor)
            if room_node_id:
                relations.append({"id": f"rel_{node['id']}_inside_room", "kind": "inside", "source": node["id"], "target": room_node_id})
        elif kind == "rx":
            node, frame, sensor = _scene_sensor_node(op, index, sensor_kind="receiver")
            frames.append(frame)
            nodes.append(node)
            sensors.append(sensor)
            if room_node_id:
                relations.append({"id": f"rel_{node['id']}_inside_room", "kind": "inside", "source": node["id"], "target": room_node_id})
        elif kind == "ris":
            node, frame = _scene_ris_node(op, index, materials, warnings, grounding)
            frames.append(frame)
            nodes.append(node)
            if room_node_id:
                relations.append({"id": f"rel_{node['id']}_inside_room", "kind": "inside", "source": node["id"], "target": room_node_id})
        elif kind == "obstacle":
            node, frame = _scene_obstacle_node(op, index, materials, OBSTACLE_TYPES, warnings, grounding)
            frames.append(frame)
            nodes.append(node)
            if room_node_id:
                relations.append({"id": f"rel_{node['id']}_inside_room", "kind": "inside", "source": node["id"], "target": room_node_id})
        elif kind == "frequency":
            frequency_ghz = float(op.get("center_ghz", 60.0))
        elif kind == "config":
            warnings.append("Scene IR config fields are not yet normalized; preserved only in study solver_hints.")

    study = {
        "id": "study_scene_ray_tracing",
        "kind": "ray_tracing",
        "target_nodes": [node["id"] for node in nodes],
        "frequency": make_quantity(frequency_ghz, "GHz"),
        "mesh": {"resolution": "normal"},
        "solver_hints": {"legacy_scene_ir": True},
        "outputs": [
            {"kind": "path_gain", "format": "json"},
            {"kind": "channel_impulse_response", "format": "json"},
            {"kind": "radio_map", "format": "json"},
        ],
    }
    document = build_simir_document(
        document_id=document_id,
        task_type="coverage",
        summary=summary,
        units={
            "length": "m",
            "frequency": "GHz",
            "time": "ns",
            "temperature": "K",
            "angle": "deg",
            "coordinate_system": "right_handed_z_up",
        },
        frames=frames,
        materials=list(materials.values()),
        nodes=nodes,
        relations=relations,
        sensors=sensors,
        studies=[study],
        source_refs=source_refs,
        adapter_policy={
            "preferred_targets": ["sionna_rt", "remcom_wireless_insite"],
            "accuracy_mode": "screening",
            "require_loss_report": True,
            "allow_surrogates": True,
        },
    )
    return _validated(document, warnings)


def _validated(document: Dict[str, Any], warnings: List[str]) -> ConversionResult:
    errors = validate_simir(document)
    return ConversionResult(simir=document, warnings=warnings, errors=errors)


def _geometry_shape_node(
    op: Mapping[str, Any],
    index: int,
    materials: Dict[str, Dict[str, Any]],
    node_ids_by_name: Dict[str, str],
    warnings: List[str],
    grounding: MaterialGroundingContext,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    name = str(op.get("name") or f"shape_{index}")
    node_id = stable_id(name, prefix="node")
    frame_id = f"frame_{node_id}"
    node_ids_by_name[name] = node_id
    material_name = str(op.get("material") or "air")
    material_id = _ensure_material(materials, material_name, op, source_ref="source_geometry_ir", grounding=grounding, warnings=warnings)
    center = _vector(op.get("center"), [0.0, 0.0, 0.0])
    geometry = _geometry_spec(op)
    if geometry["kind"] == "custom":
        warnings.append(f"Geometry op {op.get('op')!r} converted as custom geometry for adapter-specific handling.")
    node = {
        "id": node_id,
        "kind": "object",
        "label": name,
        "semantic_tags": [str(op.get("op"))],
        "frame": frame_id,
        "geometry": geometry,
        "material_slots": [{"slot": "body", "material_id": material_id}],
    }
    return node, make_frame(frame_id, translation=center)


def _geometry_spec(op: Mapping[str, Any]) -> Dict[str, Any]:
    kind = str(op.get("op"))
    if kind == "box":
        size = _vector(op.get("size"), [1.0, 1.0, 1.0])
        return {"kind": "box", "parameters": {"size": size}, "bounds": size}
    if kind == "cylinder":
        return {
            "kind": "cylinder",
            "parameters": {"radius": float(op.get("radius", 1.0)), "height": float(op.get("height", 1.0)), "axis": op.get("axis", "z")},
        }
    if kind == "sphere":
        radius = float(op.get("radius", 1.0))
        return {"kind": "sphere", "parameters": {"radius": radius}, "bounds": [radius * 2, radius * 2, radius * 2]}
    return {"kind": "custom", "parameters": {key: value for key, value in op.items() if key not in {"op", "name", "material", "center"}}}


def _ground_plane_node(
    op: Mapping[str, Any],
    index: int,
    materials: Dict[str, Dict[str, Any]],
    warnings: List[str],
    grounding: MaterialGroundingContext,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    name = str(op.get("name") or f"ground_plane_{index}")
    node_id = stable_id(name, prefix="node")
    frame_id = f"frame_{node_id}"
    material_id = _ensure_material(
        materials,
        str(op.get("material") or "copper"),
        op,
        source_ref="source_geometry_ir",
        grounding=grounding,
        warnings=warnings,
    )
    z = float(op.get("z", 0.0))
    thickness = float(op.get("thickness", 0.035))
    declared_size = op.get("size")
    if isinstance(declared_size, list) and len(declared_size) == 2:
        declared_size = [*declared_size, thickness]
    size = _vector(declared_size, [1.0, 1.0, thickness])
    if thickness == 0:
        geometry = {"kind": "plane", "parameters": {"size": size[:2], "orientation": "XY"}, "bounds": [*size[:2], 0.0]}
    else:
        geometry = {"kind": "box", "parameters": {"size": size}, "bounds": size}
    return (
        {
            "id": node_id,
            "kind": "object",
            "label": name,
            "semantic_tags": ["ground_plane"],
            "frame": frame_id,
            "geometry": geometry,
            "material_slots": [{"slot": "body", "material_id": material_id, "thickness": make_quantity(thickness, "mm")}],
        },
        make_frame(frame_id, translation=[0.0, 0.0, z]),
    )


def _boolean_relation(
    op: Mapping[str, Any],
    index: int,
    node_ids_by_name: Mapping[str, str],
    warnings: List[str],
) -> Optional[Dict[str, Any]]:
    target = str(op.get("target") or "")
    tool = str(op.get("tool") or "")
    source_id = node_ids_by_name.get(target)
    target_id = node_ids_by_name.get(tool)
    if not source_id or not target_id:
        warnings.append(f"Boolean op at index {index} references names that were not converted to nodes: {target!r}, {tool!r}.")
        return None
    return {
        "id": f"rel_boolean_{index}",
        "kind": f"boolean_{op.get('op')}",
        "source": source_id,
        "target": target_id,
        "properties": {"legacy_op": dict(op)},
    }


def _geometry_excitation(op: Mapping[str, Any], index: int, frequency_ghz: Optional[float]) -> Dict[str, Any]:
    kind_map = {
        "floquet": "floquet_port",
        "waveguide": "wave_port",
        "lumped": "lumped_port",
        "coaxial": "antenna_port",
        "plane_wave": "plane_wave",
        "dipole": "antenna_port",
    }
    raw_kind = str(op.get("type") or "plane_wave")
    payload: Dict[str, Any] = {
        "id": f"excitation_{index}",
        "kind": kind_map.get(raw_kind, "custom"),
        "frame": "world",
        "waveform": {key: value for key, value in op.items() if key not in {"op"}},
    }
    if frequency_ghz is not None:
        payload["frequency"] = make_quantity(frequency_ghz, "GHz")
    if op.get("polarization"):
        payload["polarization"] = op.get("polarization")
    return payload


def _geometry_boundaries(op: Mapping[str, Any], index: int) -> List[Dict[str, Any]]:
    result = []
    for key in ("xy", "z_min", "z_top"):
        value = op.get(key)
        if not value:
            continue
        kind = "radiation" if value == "open" else str(value)
        result.append({"id": f"boundary_{index}_{key}", "kind": kind, "target": "domain", "properties": {"legacy_axis": key}})
    return result


def _frequency_ghz(op: Mapping[str, Any]) -> Optional[float]:
    if op.get("center_ghz") is not None:
        return float(op["center_ghz"])
    if op.get("start_ghz") is not None and op.get("stop_ghz") is not None:
        return (float(op["start_ghz"]) + float(op["stop_ghz"])) / 2.0
    return None


def _mesh_policy(op: Mapping[str, Any]) -> Dict[str, Any]:
    resolution = str(op.get("resolution") or op.get("mesh_resolution") or "normal")
    if resolution not in {"coarse", "normal", "fine", "adaptive"}:
        resolution = "normal"
    payload: Dict[str, Any] = {"resolution": resolution}
    if op.get("max_cell_size"):
        payload["max_cell_size"] = make_quantity(float(op["max_cell_size"]), str(op.get("unit") or "mm"))
    return payload


def _study_kind_from_solver_hints(hints: Mapping[str, Any], *, default: str) -> str:
    method = str(hints.get("preferred_method") or hints.get("method") or "").lower()
    if method == "ray_tracing":
        return "ray_tracing"
    if method == "fdtd":
        return "fdtd_time_domain"
    if method == "fem":
        return "fem_frequency_domain"
    return default


def _result_spec(term: str) -> Dict[str, Any]:
    s_terms = {"S11", "S12", "S21", "S22", "phase_S11", "phase_S21", "impedance", "insertion_loss"}
    mapping = {
        "near_field": "near_field",
        "far_field": "far_field",
        "path_gain": "path_gain",
        "channel_impulse_response": "channel_impulse_response",
        "delay_spread": "delay_spread",
        "gain": "far_field",
    }
    return {"kind": "s_parameters" if term in s_terms else mapping.get(term, "custom"), "target": term, "format": "json"}


def _surface_node(
    op: Mapping[str, Any],
    index: int,
    materials: Dict[str, Dict[str, Any]],
    warnings: List[str],
    grounding: MaterialGroundingContext,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    name = str(op.get("name") or f"{op.get('op')}_{index}")
    node_id = stable_id(name, prefix="node")
    frame_id = f"frame_{node_id}"
    material_name = str(op.get("material") or "concrete")
    material_id = _ensure_material(materials, material_name, op, source_ref="source_scene_ir", grounding=grounding, warnings=warnings)
    size = _vector(op.get("size"), [1.0, 0.1, 1.0])
    pos = _vector(op.get("pos"), [0.0, 0.0, 0.0])
    return (
        {
            "id": node_id,
            "kind": "fixture",
            "label": name,
            "semantic_tags": [str(op.get("op"))],
            "frame": frame_id,
            "geometry": {"kind": "box", "parameters": {"size": size}, "bounds": size},
            "material_slots": [{"slot": "body", "material_id": material_id}],
        },
        make_frame(frame_id, translation=pos),
    )


def _scene_sensor_node(op: Mapping[str, Any], index: int, *, sensor_kind: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    node_id = f"node_{sensor_kind}_{index}"
    frame_id = f"frame_{node_id}"
    pos = _vector(op.get("pos"), [0.0, 0.0, 0.0])
    node = {
        "id": node_id,
        "kind": "antenna",
        "label": sensor_kind.upper(),
        "semantic_tags": [sensor_kind, str(op.get("antenna_type", "omni"))],
        "frame": frame_id,
        "geometry": {"kind": "custom", "parameters": {"marker": sensor_kind}},
        "material_slots": [],
    }
    sensor = {
        "id": f"sensor_{sensor_kind}_{index}",
        "kind": sensor_kind,
        "node_id": node_id,
        "pattern": {"antenna_type": op.get("antenna_type", "omni")},
        "receiver_chain": {key: value for key, value in op.items() if key not in {"op", "pos", "antenna_type"}},
    }
    return node, make_frame(frame_id, translation=pos), sensor


def _scene_ris_node(
    op: Mapping[str, Any],
    index: int,
    materials: Dict[str, Dict[str, Any]],
    warnings: List[str],
    grounding: MaterialGroundingContext,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    node_id = f"node_ris_{index}"
    frame_id = f"frame_{node_id}"
    material_id = _ensure_material(
        materials,
        "metasurface_panel",
        {"eps_r": 1.0},
        source_ref="source_assumption",
        grounding=grounding,
        warnings=warnings,
    )
    rows = int(op.get("rows", 16))
    cols = int(op.get("cols", 16))
    return (
        {
            "id": node_id,
            "kind": "ris",
            "label": "RIS panel",
            "semantic_tags": ["ris", "metasurface"],
            "frame": frame_id,
            "geometry": {"kind": "plane", "parameters": {"rows": rows, "cols": cols, "element_spacing_wl": op.get("element_spacing_wl", 0.5)}},
            "material_slots": [{"slot": "surface", "material_id": material_id}],
            "control": {"rows": rows, "cols": cols, "orientation": op.get("orientation", [0, 0, 0])},
        },
        make_frame(frame_id, translation=_vector(op.get("pos"), [0.0, 0.0, 2.0])),
    )


def _scene_obstacle_node(
    op: Mapping[str, Any],
    index: int,
    materials: Dict[str, Dict[str, Any]],
    obstacle_types: Mapping[str, Mapping[str, Any]],
    warnings: List[str],
    grounding: MaterialGroundingContext,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    obstacle_type = str(op.get("type", "obstacle"))
    defaults = obstacle_types.get(obstacle_type, {})
    material_name = str(op.get("material") or defaults.get("material") or "wood")
    material_id = _ensure_material(materials, material_name, op, source_ref="source_scene_ir", grounding=grounding, warnings=warnings)
    size = _vector(op.get("size"), defaults.get("default_size", [1.0, 1.0, 1.0]))
    node_id = f"node_obstacle_{index}"
    frame_id = f"frame_{node_id}"
    return (
        {
            "id": node_id,
            "kind": "human_body" if obstacle_type == "person" else "object",
            "label": obstacle_type,
            "semantic_tags": ["obstacle", obstacle_type],
            "frame": frame_id,
            "geometry": {"kind": "box", "parameters": {"size": size}, "bounds": size},
            "material_slots": [{"slot": "body", "material_id": material_id}],
        },
        make_frame(frame_id, translation=_vector(op.get("pos"), [0.0, 0.0, 0.0])),
    )


def _ensure_material(
    materials: Dict[str, Dict[str, Any]],
    material_name: str,
    properties: Mapping[str, Any],
    *,
    source_ref: str,
    grounding: MaterialGroundingContext,
    warnings: List[str],
) -> str:
    if grounding.available:
        try:
            record = ground_material_record(material_name, context=grounding, required_domains=["em"])
        except MaterialLookupError as exc:
            suggestions = resolve_material_suggestions(material_name, context=grounding, required_domains=["em"])
            suffix = f" Suggestions: {', '.join(suggestions)}." if suggestions else ""
            warnings.append(
                f"Material {material_name!r} was not grounded from {grounding.library_path}: {exc}.{suffix} "
                "Legacy IR properties were preserved instead."
            )
        else:
            if record is not None:
                material_id = record.id
                if material_id not in materials:
                    materials[material_id] = material_record_to_simir(record, context=grounding)
                    warnings.append(f"Grounded material {material_name!r} to library record {material_id!r}.")
                return material_id

    material_id = stable_id(material_name, prefix="mat")
    if material_id not in materials:
        materials[material_id] = material_from_em_properties(material_name, properties, source_ref=source_ref)
    return material_id


def _vector(value: Any, fallback: Iterable[float]) -> List[float]:
    raw = list(value if isinstance(value, list) else fallback)
    if len(raw) != 3:
        raw = list(fallback)
    return [float(item) for item in raw]
