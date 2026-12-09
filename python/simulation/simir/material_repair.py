from __future__ import annotations

import copy
from typing import Any, Dict, Mapping, Optional

if __package__ == "simir":  # Retained flat runtime import surface.
    from materials import MaterialLibraryStore, MaterialLookupError
else:
    from ..materials import MaterialLibraryStore, MaterialLookupError

from .material_grounding import (
    MaterialGroundingContext,
    library_em_property_names,
    load_material_grounding_context,
    material_record_to_simir,
)
from .validate import validate_simir


def apply_material_frequency_repair(
    simir: Mapping[str, Any],
    *,
    node_id: str,
    slot_index: int,
    selected_material_id: str,
    property_name: str,
    requested_start_hz: float,
    requested_stop_hz: float,
    expected_material_id: str = "",
    material_store: Optional[MaterialLibraryStore] = None,
    context: Optional[MaterialGroundingContext] = None,
) -> Dict[str, Any]:
    """Patch a SimIR material slot with a frequency-compatible material record.

    This function performs only in-memory document repair and validation. It
    does not translate artifacts and does not launch any solver.
    """

    if not isinstance(simir, Mapping) or not simir:
        return _failure("invalid_simir", "A non-empty SimIR document is required.")

    grounding = context or load_material_grounding_context(store=material_store)
    if not grounding.store:
        return _failure(
            "material_library_unavailable",
            grounding.unavailable_reason or "No material library is available for repair.",
            library_path=grounding.library_path,
        )

    try:
        slot_index_int = int(slot_index)
    except (TypeError, ValueError):
        return _failure("invalid_slot_index", "slot_index must be an integer.")

    try:
        selected_record = grounding.store.get(selected_material_id)
    except MaterialLookupError as exc:
        return _failure("selected_material_not_found", str(exc), selected_material_id=selected_material_id)

    property_names = list(library_em_property_names(property_name))
    compatible_results = grounding.store.search_frequency_compatible(
        selected_material_id,
        start_hz=float(requested_start_hz),
        stop_hz=float(requested_stop_hz),
        required_domains=["em"],
        property_names=property_names,
        limit=1,
    )
    if not compatible_results or compatible_results[0].material.id != selected_record.id:
        return _failure(
            "selected_material_not_frequency_compatible",
            (
                f"Material {selected_material_id!r} does not declare explicit EM {property_name!r} "
                "coverage for the requested frequency range."
            ),
            selected_material_id=selected_material_id,
            property_names=property_names,
            requested_start_hz=float(requested_start_hz),
            requested_stop_hz=float(requested_stop_hz),
        )

    patched = copy.deepcopy(dict(simir))
    node = _find_node(patched, node_id)
    if node is None:
        return _failure("node_not_found", f"Node {node_id!r} was not found.", node_id=node_id)

    slots = node.get("material_slots")
    if not isinstance(slots, list):
        return _failure("material_slots_missing", f"Node {node_id!r} has no material_slots array.", node_id=node_id)
    if slot_index_int < 0 or slot_index_int >= len(slots):
        return _failure(
            "slot_index_out_of_range",
            f"Node {node_id!r} material_slots[{slot_index_int}] does not exist.",
            node_id=node_id,
            slot_index=slot_index_int,
        )
    slot = slots[slot_index_int]
    if not isinstance(slot, dict):
        return _failure("invalid_material_slot", f"Node {node_id!r} material_slots[{slot_index_int}] is not an object.")

    current_material_id = str(slot.get("material_id") or "")
    if expected_material_id and current_material_id != str(expected_material_id):
        return _failure(
            "material_slot_changed",
            (
                f"Node {node_id!r} material_slots[{slot_index_int}] references {current_material_id!r}, "
                f"not expected material {expected_material_id!r}."
            ),
            node_id=node_id,
            slot_index=slot_index_int,
            current_material_id=current_material_id,
            expected_material_id=expected_material_id,
        )

    source_index = _source_index(grounding.store.sources)
    covering_properties = [dict(item) for item in compatible_results[0].covering_properties]
    repair_audit = {
        "material_slot_path": f"nodes[{node_id}].material_slots[{slot_index_int}]",
        "node_id": node_id,
        "node_name": str(node.get("name") or node.get("label") or ""),
        "slot_index": slot_index_int,
        "property_name": str(property_name),
        "requested_frequency_range_hz": {
            "start": float(requested_start_hz),
            "stop": float(requested_stop_hz),
        },
        "replaced_material": _simir_material_audit_summary(simir, current_material_id),
        "selected_material": _material_record_audit_summary(selected_record, source_index),
        "covering_properties": covering_properties,
        "execution_policy": {
            "mode": "simir_material_repair_only",
            "solver_execution": False,
            "artifact_translation": False,
        },
    }

    slot["material_id"] = selected_record.id
    _upsert_simir_material(patched, material_record_to_simir(selected_record, context=grounding))
    validation_errors = validate_simir(patched)
    repair_audit["validation_errors"] = validation_errors
    return {
        "success": not validation_errors,
        "status": "repaired" if not validation_errors else "patched_validation_failed",
        "error": "" if not validation_errors else "Patched SimIR document did not pass validation.",
        "simir": patched,
        "validation_errors": validation_errors,
        "selected_material_id": selected_record.id,
        "replaced_material_id": current_material_id,
        "node_id": node_id,
        "slot_index": slot_index_int,
        "covering_properties": covering_properties,
        "repair_audit": repair_audit,
        "execution_policy": {
            "mode": "simir_material_repair_only",
            "solver_execution": False,
            "artifact_translation": False,
            "note": "Material repair patches and validates SimIR only; it never launches HFSS, Sionna, or any solver.",
        },
    }


def _find_node(document: Mapping[str, Any], node_id: str) -> Optional[Dict[str, Any]]:
    nodes = document.get("nodes", [])
    if not isinstance(nodes, list):
        return None
    for node in nodes:
        if isinstance(node, dict) and str(node.get("id")) == str(node_id):
            return node
    return None


def _upsert_simir_material(document: Dict[str, Any], material: Mapping[str, Any]) -> None:
    materials = document.setdefault("materials", [])
    if not isinstance(materials, list):
        document["materials"] = materials = []
    material_id = str(material.get("id") or "")
    replacement = copy.deepcopy(dict(material))
    for index, existing in enumerate(materials):
        if isinstance(existing, Mapping) and str(existing.get("id")) == material_id:
            materials[index] = replacement
            return
    materials.append(replacement)


def _source_index(sources: Any) -> Dict[str, Mapping[str, Any]]:
    if not isinstance(sources, list):
        return {}
    result: Dict[str, Mapping[str, Any]] = {}
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        source_id = str(source.get("id") or "")
        if source_id:
            result[source_id] = source
    return result


def _material_record_audit_summary(record: Any, source_index: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    payload = record.payload if isinstance(getattr(record, "payload", None), Mapping) else {}
    provenance = payload.get("provenance") if isinstance(payload.get("provenance"), Mapping) else {}
    raw_source_ids = provenance.get("source_ids", [])
    source_ids = [str(item) for item in raw_source_ids] if isinstance(raw_source_ids, list) else []
    return {
        "id": str(getattr(record, "id", "") or ""),
        "name": str(getattr(record, "name", "") or ""),
        "class": str(getattr(record, "material_class", "") or ""),
        "confidence": str(provenance.get("confidence") or ""),
        "source_ids": source_ids,
        "sources": [_source_summary(source_index.get(source_id, {"id": source_id})) for source_id in source_ids],
        "license_restrictions": str(provenance.get("license_restrictions") or ""),
        "notes": str(payload.get("notes") or ""),
    }


def _simir_material_audit_summary(document: Mapping[str, Any], material_id: str) -> Dict[str, Any]:
    material = _find_material(document, material_id)
    if material is None:
        return {"id": str(material_id), "name": "", "class": "", "source_ids": [], "sources": []}
    provenance = material.get("provenance", [])
    sources = [_source_summary(item) for item in provenance] if isinstance(provenance, list) else []
    record = material.get("material_library_record") if isinstance(material.get("material_library_record"), Mapping) else {}
    return {
        "id": str(material.get("id") or material_id),
        "name": str(material.get("name") or ""),
        "class": str(record.get("class") or ""),
        "source_ids": [str(source.get("id") or "") for source in sources if source.get("id")],
        "sources": sources,
    }


def _find_material(document: Mapping[str, Any], material_id: str) -> Optional[Mapping[str, Any]]:
    materials = document.get("materials", [])
    if not isinstance(materials, list):
        return None
    for material in materials:
        if isinstance(material, Mapping) and str(material.get("id")) == str(material_id):
            return material
    return None


def _source_summary(source: Any) -> Dict[str, str]:
    if not isinstance(source, Mapping):
        return {"id": str(source or ""), "kind": "", "name": "", "uri": "", "license_note": ""}
    source_id = str(source.get("id") or "")
    return {
        "id": source_id,
        "kind": str(source.get("kind") or ""),
        "name": str(source.get("name") or source.get("label") or source_id),
        "uri": str(source.get("uri") or source.get("url") or source.get("path") or ""),
        "license_note": str(source.get("license_note") or ""),
    }


def _failure(code: str, message: str, **extra: Any) -> Dict[str, Any]:
    return {
        "success": False,
        "status": code,
        "error": message,
        "validation_errors": [],
        "execution_policy": {
            "mode": "simir_material_repair_only",
            "solver_execution": False,
            "artifact_translation": False,
        },
        **extra,
    }
