"""Plan and define source-declared HFSS materials without owning a Desktop.

The injected backend supplies the active adapter's reviewed material lowering.
Geometry owns physical assignments; this component defines their registry and
retains readback evidence. It never invents a material for an unassigned sheet.
"""
from __future__ import annotations

import copy
import math
from contextlib import nullcontext
from . import material_protocol as protocol
from .quantities import conductivity_class_equal
from .material_identity import verify_binding
from typing import Any, Mapping, MutableMapping


def _fingerprint(value: Any) -> str:
    return protocol.fingerprint(value)


def plan_materials(simir: Mapping[str, Any]) -> dict[str, Any]:
    """Describe exact source definitions and assignments; perform no native call."""
    definitions = copy.deepcopy(simir.get("materials", []))
    if not isinstance(definitions, list):
        raise ValueError("SimIR materials must be a list")
    by_id: dict[str, dict[str, Any]] = {}
    for material in definitions:
        if not isinstance(material, dict) or not isinstance(material.get("id"), str) or not material["id"]:
            raise ValueError("Each source material needs a nonempty ID")
        if material["id"] in by_id:
            raise ValueError(f"Duplicate source material ID {material['id']!r}")
        by_id[material["id"]] = material
    assignments, used = [], set()
    node_ids = set()
    for node in simir.get("nodes", []):
        node_id = node.get("id")
        if not node_id or node_id in node_ids:
            raise ValueError("Material assignment nodes need distinct nonempty IDs")
        node_ids.add(node_id)
        slots = node.get("material_slots", [])
        if not isinstance(slots, list):
            raise ValueError(f"Material slots for {node_id!r} must be a list")
        for slot in slots:
            material_id = slot.get("material_id") if isinstance(slot, dict) else None
            if material_id not in by_id:
                raise ValueError(f"Material {material_id!r} referenced by {node_id!r} is not declared")
            used.add(material_id)
        geometry = node.get("geometry", {})
        sheet = geometry.get("kind") == "plane" or geometry.get("expected_imported_object_types") == ["sheet"]
        assignments.append({"node_id": node_id, "slots": copy.deepcopy(slots),
                            "geometry_kind": geometry.get("kind"),
                            "assignment_mode": "source_material_slots" if slots else "no_volume_material_for_source_sheet" if sheet else "source_has_no_material_slot",
                            "native_assignment_verified": False})
    return {"schema": protocol.PLAN_SCHEMA, "encoding": protocol.ENCODING, "component": "materials", "definitions": definitions, "assignments": assignments,
            "definition_count": len(definitions), "used_material_ids": sorted(used),
            "unused_material_ids": sorted(set(by_id) - used),
            "source_definitions_sha256": _fingerprint(definitions),
            "source_assumptions": copy.deepcopy(simir.get("metadata", {}).get("assumption_ledger", {})),
            "native_executed": False}


def plan(simir: Mapping[str, Any]) -> dict[str, Any]:
    return plan_materials(simir)


def _verify_definition_record(record: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
    if record.get("verified") is not True:
        raise RuntimeError("HFSS material definition has no matching verified readback")
    if 'native_name_binding' in record:
        verify_binding(record['native_name_binding'], spec['native_name'], record.get('native_name'))
        if record.get('requested_native_name') != spec['native_name']:
            raise RuntimeError('Native material source-requested identity changed')
    elif record.get('native_name') != spec['native_name']:
        raise RuntimeError('HFSS material definition has no matching verified readback')
    if spec.get('properties'):
        native = record.get('native_constitutive_readback', {})
        if (native.get('verified') is not True or native.get('cached_material_properties_used_as_evidence') is not False
                or native.get('native_name') != record.get('native_name')
                or set(native.get('properties', {})) != set(spec['properties'])):
            raise RuntimeError('HFSS material lacks independent native constitutive source evidence')
    readback = record.get("readback", {})
    for name, expected in spec.get("properties", {}).items():
        observed = readback.get(name, {}).get("evaluated")
        if isinstance(observed, bool) or not isinstance(observed, (int, float)) or not math.isfinite(observed):
            raise RuntimeError(f"HFSS material property {name!r} has no finite scalar readback")
        if not math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise RuntimeError(f"HFSS material property {name!r} differs from the source definition: {observed!r} != {expected!r}")
        if name == 'conductivity' and not conductivity_class_equal(expected, observed):
            raise RuntimeError('HFSS material conductivity changed native conductor classification')


def apply(hfss: Any, simir: Mapping[str, Any], backend: Any, context: MutableMapping[str, Any]) -> dict[str, Any]:
    """Predefine all explicit source materials, with exact property readbacks.

    Call after parameter creation and before geometry. Repeated calls within the
    same caller-owned context are idempotent; a different source/app is rejected.
    Start a new context for every native project even when reusing its Desktop.
    """
    source_plan = plan_materials(simir)
    by_id = {material["id"]: material for material in source_plan["definitions"]}
    errors = backend.material_definition_errors(simir) + backend.material_reference_errors(simir)
    if errors:
        raise ValueError(f"Source material lowering is invalid: {errors}")
    # Validate even unused declared definitions before making any native change.
    specs = {key: backend.material_definition_spec(material, simir) for key, material in by_id.items()}
    names: dict[str, str] = {}
    for key, spec in specs.items():
        native_key = spec["native_name"].casefold()
        if native_key in names:
            raise ValueError(f"Source material definitions collide at native name {spec['native_name']!r}")
        names[native_key] = key
    fingerprint = _fingerprint({"materials": source_plan["definitions"], "parameters": simir.get("parameters", [])})
    existing = context.get("_material_definition_scope")
    if existing is not None:
        if existing.get("encoding") != protocol.ENCODING or existing["hfss"] is not hfss or existing["fingerprint"] != fingerprint:
            raise ValueError("Material registry cannot be reused across different source definitions or HFSS applications")
        if existing.get("complete") is True:
            return {**copy.deepcopy(context["material_definition_report"]), "reused_context_registry": True}
        raise RuntimeError("An incomplete material definition attempt requires a fresh project context")
    context["_material_definition_scope"] = {"encoding": protocol.ENCODING, "hfss": hfss, "fingerprint": fingerprint, "complete": False}
    context["materials_by_id"] = by_id
    readbacks = context.setdefault("material_readbacks", {})
    from . import routing_native_records
    if routing_native_records.active():
        routing_native_records.active().report['material_definitions']=readbacks
    registry = context.setdefault("native_material_registry", {})
    if readbacks or registry:
        raise ValueError("Material definition phase requires a fresh registry")
    phase = context.get("phase")
    with phase("material_definitions") if phase else nullcontext():
        for material_id, material in by_id.items():
            native_name, record = backend.ensure_material(hfss, material, simir,
                parameter_readbacks=context.get('design_parameter_readbacks'))
            if routing_native_records.active():
                routing_native_records.active().add([material_id,record])
                readbacks[material_id]=record
            spec = specs[material_id]
            if native_name != record.get('native_name'):
                raise RuntimeError('Returned native material name differs from its identity record')
            _verify_definition_record(record, spec)
            readbacks[material_id] = record
            registry[material_id] = {"schema": protocol.REGISTRY_SCHEMA, "encoding": protocol.ENCODING, "native_name": native_name, "definition_sha256": _fingerprint(material),
                                     "verified": True}
            if 'native_name_binding' in record:
                registry[material_id].update(requested_native_name=spec['native_name'],
                                            native_name_binding=copy.deepcopy(record['native_name_binding']))
    report = {"material_definition_protocol": {"schema": "metaclaw.material-definition-report/2", "encoding": protocol.ENCODING}, "material_plan": source_plan, "material_definitions": copy.deepcopy(readbacks),
              "material_registry": copy.deepcopy(registry), "native_definition_count": len(registry),
              "native_definitions_verified": True, "native_assignments_verified": False,
              "reused_context_registry": False}
    context["_material_definition_scope"]["complete"] = True
    context["material_definition_report"] = copy.deepcopy(report)
    return report


def resolve_native_material(material_id: str, material: Mapping[str, Any], context: Mapping[str, Any]) -> str:
    """Resolve an already defined assignment without repeated property RPC calls.

    The geometry component can consume this resolver directly. No global helper
    functions are patched. Empty/unassigned slots must follow the source geometry
    carrier route explicitly instead of requesting a made-up default material.
    """
    scope = context.get("_material_definition_scope", {})
    if scope.get("complete") is not True or scope.get("encoding") != protocol.ENCODING:
        raise RuntimeError("Material definitions have not completed in this project context")
    record = context.get("native_material_registry", {}).get(material_id)
    if not protocol.current(record, protocol.REGISTRY_SCHEMA) or record.get("verified") is not True or record["definition_sha256"] != _fingerprint(material):
        raise ValueError("Material registry binding does not match this source definition")
    if 'native_name_binding' in record:
        verify_binding(record['native_name_binding'], record.get('requested_native_name'), record.get('native_name'))
    return record["native_name"]
