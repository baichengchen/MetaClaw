"""Build transformed CAD/primitives and measure the resulting native geometry."""
from __future__ import annotations
import math
from copy import deepcopy
from pathlib import Path

from . import mesh_operations, material_protocol


def box_material_assigner(hfss, backend, context, receipts, *, finite_volume_materials=None,
                          require_finite_volume_material=False):
    """Bind the optional solid assignment route to this project's registry."""
    from .material_assignment import try_assign_literal

    scope = context.get("_material_definition_scope", {})
    if scope.get("hfss") is not hfss or scope.get("complete") is not True or scope.get("encoding") != material_protocol.ENCODING:
        raise ValueError("Native material assignment requires this project's completed definition scope")
    registry = context["native_material_registry"]
    by_name = {}
    for material_id, record in registry.items():
        key = record["native_name"].casefold()
        if key in by_name:
            raise ValueError("Native material assignment registry names collide")
        by_name[key] = material_id

    def assign(app, obj, native_name):
        if app is not hfss or native_name.casefold() not in by_name:
            raise ValueError("Native material assignment is outside its project/source registry")
        material_id = by_name[native_name.casefold()]
        if require_finite_volume_material and material_id not in (finite_volume_materials or {}):
            raise ValueError("Native material differs from this exact finite-volume object binding")
        name = backend.object_name(obj)
        receipt = try_assign_literal(hfss, name,
            source_material=context["materials_by_id"][material_id],
            definition_record=context["material_readbacks"][material_id],
            registry_entry=registry[material_id],
            **({"finite_volume_binding":finite_volume_materials[material_id]} if finite_volume_materials and material_id in finite_volume_materials else {}))
        receipts.append(receipt)
        if receipt["handled"] is False:
            return False
        if receipt.get("verified") is not True or receipt.get("uncached_assignment_readback_verified") is not True:
            raise RuntimeError("Native material assignment did not retain uncached verification")
        wrapper = hfss.modeler[name] if isinstance(obj, str) else obj
        if backend.object_name(wrapper) != name or int(wrapper.id) != receipt["object_id"]:
            raise RuntimeError("Material assignment wrapper does not identify the verified native object")
        # PyAEDT's normal assign_material does these same cache writes. Only
        # already verified native values may refresh the current owned wrapper;
        # these caches are not used as evidence for the assignment above.
        wrapper._material_name = receipt["native_name"]
        wrapper._solve_inside = receipt["solve_inside"]
        receipt["wrapper_object_caches_synchronized"] = True
        receipt["wrapper_cache_values_are_independent_evidence"] = False
        return True

    return assign


def conditional_shared_volume_materials(simir, volume_bindings):
    """Validate the closed conditional interning map without merging any bodies."""
    metadata = simir.get("metadata", {})
    conditional = metadata.get("rfic60_conditional")
    if not isinstance(conditional, dict) or "material_definition_sharing" not in conditional:
        return None
    member = conditional.get("member")
    if (member not in {"s1-transparent-halo0p5-depth1-v1",
                       "routing-distributed-access-transparent-halo0p5-depth1-v2"}
        or conditional.get("purpose") != "conditional_diagnostic"
        or conditional.get("physical_qualification") is not False
        or conditional.get("production_admission") is not False
        or metadata.get("canonical_design", {}).get("kind") != "rfic60"
        or simir.get("relations")):
        raise ValueError("Shared volume definitions require the exact separate conditional member")
    if member == "routing-distributed-access-transparent-halo0p5-depth1-v2":
        # Source-host admission already rebuilds the complete compact SimIR.
        # Independently bind this material exception to the same explicit PDK,
        # routing descriptor and finite controls before any native assignment.
        import json
        from metaclaw_solvers.rfic_inverse import hfss60_conditional_native, routing_interface60
        source = hfss60_conditional_native.validate_input(simir, reconstruct=False)
        descriptor = json.loads(source["conditional_binding_json"])["conditional_interface"]
        routing_interface60.validate_routing_interface(descriptor, descriptor["source_scene"],
            pdk_root=conditional["original_pdk_root"])
    receipt = conditional["material_definition_sharing"]
    fields = {"schema", "original_definition_count", "shared_definition_count",
              "original_material_id_to_shared_id", "exact_nonidentity_definition_fields_preserved",
              "geometry_or_material_coefficients_changed"}
    if (not isinstance(receipt, dict) or set(receipt) != fields
        or receipt.get("schema") != "metaclaw.rfic60-conditional-material-sharing/1"
        or receipt.get("exact_nonidentity_definition_fields_preserved") is not True
        or receipt.get("geometry_or_material_coefficients_changed") is not False):
        raise ValueError("Exact conditional material interning receipt required")
    mapping = receipt["original_material_id_to_shared_id"]
    original_ids = {identity: ("mat_physical_vacuum" if identity == "physical_domain"
                    else "mat_material_" + identity) for identity in volume_bindings}
    definitions = {material["id"] for material in simir["materials"]}
    if (not isinstance(mapping, dict) or set(mapping) != set(original_ids.values())
        or len(definitions) != len(simir["materials"]) or set(mapping.values()) != definitions
        or any(mapping.get(identity) != identity for identity in definitions)
        or type(receipt["original_definition_count"]) is not int
        or receipt["original_definition_count"] != len(mapping)
        or type(receipt["shared_definition_count"]) is not int
        or receipt["shared_definition_count"] != len(definitions)):
        raise ValueError("Complete original-to-shared material identity map required")
    selected = {}
    for node in simir["nodes"]:
        if node["id"] in original_ids:
            expected = mapping[original_ids[node["id"]]]
            if node.get("material_slots") != [{"slot": "body", "material_id": expected}]:
                raise ValueError("Conditional body material differs from its original identity mapping")
            selected[node["id"]] = expected
    if set(selected) != set(volume_bindings):
        raise ValueError("Every separate finite volume must retain its own material binding")
    return selected


def apply(hfss, simir, backend, context):
    from .mesh_preflight import prepare_stl_placements
    h = backend
    frames, units, objects = context["frames"], context["length_unit"], context["objects"]
    materials, readbacks = context["materials_by_id"], context["material_readbacks"]
    report = {"geometry_readback": [], "geometry_transforms": [], "imported_cad_body_maps": [],
              "literal_material_assignments": []}
    from . import routing_native_records as records
    if records.active():
        # The owning build report retains all observed prefixes on exceptions.
        records.active().report.update(report);report=records.active().report
        for key in ('geometry_readback','geometry_transforms','literal_material_assignments'):
            report[key]=records.retain_list(report,key)
    from .material_assignment import rfic60_finite_volume_policy, verify_rfic60_finite_volumes, antenna_finite_volume_policy
    volume_bindings=rfic60_finite_volume_policy(simir) or antenna_finite_volume_policy(simir)
    shared_volume_materials=conditional_shared_volume_materials(simir, volume_bindings)
    volume_materials={}
    for node in simir.get("nodes", []):
        if node["id"] in volume_bindings:
            slots=node["material_slots"]
            if len(slots)!=1 or (shared_volume_materials is None and slots[0]["material_id"] in volume_materials):
                raise ValueError("RFIC finite-volume objects require distinct bound material definitions")
            if shared_volume_materials is None:
                volume_materials[slots[0]["material_id"]]=volume_bindings[node["id"]]
    native_assigner = (box_material_assigner(hfss, h, context, report["literal_material_assignments"], finite_volume_materials=volume_materials)
        if context.get("_material_definition_scope", {}).get("complete") is True else None)
    # Restrict this first route to objects whose identity survives independently.
    # Relations may merge or consume objects; their assignments use the existing
    # general route until post-Boolean material provenance is supported here.
    related_nodes = {value for relation in simir.get("relations", [])
        for key in ("source", "target") for value in
        (relation.get(key) if isinstance(relation.get(key), list) else [relation.get(key)])
        if isinstance(value, str)}
    # Alternate constructors use their own verified import payloads (e.g. original STEP).
    stl_paths = {}
    for node in simir.get("nodes", []):
        geom = node.get("geometry", {})
        asset = geom.get("asset", {})
        if (geom.get("kind") == "imported_asset" and str(asset.get("format")).casefold() == "stl"
                and not any(str(node["id"]) in context.get(key, {}) for key in
                            ("original_cad_nodes", "stl_facet_nodes", "planar_step_nodes"))):
            stl_paths[node["id"]] = Path(context["input_dir"]) / asset["path"]
    checked = prepare_stl_placements(stl_paths)
    for node in simir.get("nodes", []):
        with context["phase"]("geometry:" + str(node["id"])):
            kind = node.get("geometry", {}).get("kind")
            registration = None
            args = (hfss, node, frames, materials, units, simir)
            if kind == "imported_asset":
                selected = context.get("planar_step_nodes", {}).get(str(node["id"]))
                options = {}
                if selected is not None:
                    from .planar_bridge import make_importer
                    options["native_importer"] = make_importer(selected, backend=h,
                                                              output_dir=context["output_path"].parent)
                stl = context.get("stl_facet_nodes", {}).get(str(node["id"]))
                if stl is not None:
                    if options: raise ValueError("Conflicting alternate CAD construction selections")
                    from .stl_recovery import make_importer
                    options["native_importer"] = make_importer(stl, context["output_path"].parent, backend=h)
                cad = context.get('original_cad_nodes', {}).get(str(node['id']))
                if cad is not None:
                    if options: raise ValueError('Conflicting alternate CAD construction selections')
                    from .original_cad import make_importer
                    options['native_importer'] = make_importer(cad,context['output_path'].parent,backend=h)
                if node["id"] in stl_paths:
                    checked[node["id"]].check_source(stl_paths[node["id"]])
                registration = h.create_imported_cad(*args, Path(context["input_dir"]), readbacks, **options)
                created = registration["assignment"]
            elif kind in {"box", "sphere", "cylinder", "plane"}:
                node_assigner = native_assigner
                if shared_volume_materials is not None and node["id"] in shared_volume_materials:
                    node_assigner = box_material_assigner(hfss, h, context, report["literal_material_assignments"],
                        finite_volume_materials={shared_volume_materials[node["id"]]: volume_bindings[node["id"]]},
                        require_finite_volume_material=True)
                options = ({"native_assigner": node_assigner}
                    if kind == "box" and node_assigner is not None and node["id"] not in related_nodes else {})
                created = getattr(h, "create_" + kind)(*args, readbacks, **options)
            else:
                raise ValueError(f"Unsupported geometry kind {kind!r}")
            if created is None or created is False:
                raise RuntimeError(f"Native geometry creation failed for {node['id']!r}")
            objects[str(node["id"])] = created
            if registration is None:
                operations = h.frame_transform_operations(frames, node.get("frame"), simir)
                trace = h.apply_transform_operations(hfss, created, operations, units)
                report["geometry_transforms"].append({"node_id": node["id"], "frame_id": node.get("frame"), "operations": trace, "verified": True})
            measured = h.verify_node_geometry_readback(hfss, node, frames, simir, units, created, import_registration=registration)
            names = h.assignment_names(created)
            record = {"node_id": node["id"], "object_name": names[0], "object_names": names, "geometry_kind": kind, "readback": measured}
            if registration is not None:
                record["import_registration"] = registration
                report["imported_cad_body_maps"].append({"node_id": node["id"], "registration": registration, "semantic_readback": measured})
            report["geometry_readback"].append(record)
    report["material_definitions"] = readbacks
    from . import antenna_conductor_union
    copper_union = antenna_conductor_union.plan(simir)
    if copper_union:
        with context['phase']('antenna_conductor_union'):
            report['antenna_conductor_union'] = antenna_conductor_union.construct(
                hfss, simir, objects, h, native_assigner, context['native_material_registry'],
                report['literal_material_assignments'])
            surviving = set(hfss.oeditor.GetObjectsInGroup('Solids'))
            report['literal_material_assignments'] = list({r['assignment']:r for r in report['literal_material_assignments']
                if r['assignment'] in surviving}.values())
    from . import background_union
    union = background_union.plan(simir)
    if union:
        with context['phase']('background_union'):
            original_source = deepcopy(simir)
            original_source['metadata']['rfic60'].pop('background_union')
            original_source['metadata']['rfic60']['finite_volume_material_policy']['schema'] = 'metaclaw.rfic60-finite-volume-material-policy/1'
            report['rfic60_pre_union_materials'] = verify_rfic60_finite_volumes(hfss, original_source,
                {key:h.assignment_names(value) for key,value in objects.items()}, report['literal_material_assignments'], phase='construction')
            report['rfic60_original_material_assignments'] = list(report['literal_material_assignments'])
            report['rfic60_background_union'] = background_union.construct(
                hfss, simir, objects, h, native_assigner, context['native_material_registry'])
            # Preserve every original receipt separately. Only current surviving
            # bodies may enter the standard fresh assignment/reopen checks.
            surviving = set(hfss.oeditor.GetObjectsInGroup('Solids'))
            latest = {r['assignment']: r for r in report['literal_material_assignments'] if r.get('assignment') in surviving}
            report['literal_material_assignments'] = list(latest.values())
    with context["phase"]("mesh_and_booleans"):
        mesh_source = antenna_conductor_union.mesh_document(background_union.mesh_document(simir))
        selections = h.create_pre_union_mesh_selections(hfss, mesh_source, units, objects)
        report["pre_union_mesh_selections"] = selections["records"]
        report["mesh_refinements"] = h.apply_length_mesh_refinements(
            hfss, mesh_source, units, objects, selections["by_target"], native_assigner=mesh_operations.assign_length,
            **({'row_sink':records.retain_list(report,'mesh_refinements')} if records.active() else {}))
        from . import transformer_feed, transformer_feed_native
        feed_plan = transformer_feed.plan(simir)
        if feed_plan is not None:
            report["transformer_feed_native"] = transformer_feed_native.construct(hfss, feed_plan, objects)
            report["transformer_feed_original_material_assignments"] = deepcopy(report["literal_material_assignments"])
            surviving = set(hfss.modeler.oeditor.GetObjectsInGroup('Solids'))
            report["literal_material_assignments"] = [r for r in report["literal_material_assignments"]
                if not r.get('assignment') or r['assignment'] in surviving]
        report["geometry_booleans"] = h.apply_boolean_relations(hfss, simir, objects)
        if report["mesh_refinements"]:
            report["native_mesh_readback"] = h.native_length_mesh_readback(
                hfss, report["mesh_refinements"], selections["records"], native_module=hfss.odesign.GetModule("MeshSetup"),
                **({'row_sink':records.retain_list(report.setdefault('native_mesh_readback',{}),'operations')}
                   if records.active() else {}))
    with context["phase"]("measure_geometry"):
        if volume_bindings and simir.get('metadata', {}).get('canonical_design', {}).get('kind') == 'rfic60':
            report["rfic60_finite_volume_materials"]=verify_rfic60_finite_volumes(hfss,simir,
                {key:h.assignment_names(value) for key,value in objects.items()},
                report["literal_material_assignments"],phase="construction", union_readback=report.get('rfic60_background_union'),
                **({'row_sink':records.retain_list(report.setdefault('rfic60_finite_volume_materials',{}),'objects')}
                   if records.active() else {}))
        inventory = set(hfss.modeler.object_names)
        measured_objects = (records.retain_list(report.setdefault('measured_geometry',{'model_units':units}), 'objects')
                            if records.active() else [])
        logical_aliases = antenna_conductor_union.measurement_aliases(simir,
            {key:h.assignment_names(value) for key,value in objects.items()}, report.get('antenna_conductor_union'))
        consumed_nodes = []
        for node in simir.get("nodes", []):
            if node['id'] in logical_aliases:
                continue  # Measured once under the proved physical survivor.
            if node["id"] not in objects:
                consumed_nodes.append(node["id"])
                continue
            for name in h.assignment_names(objects[node["id"]]):
                if name not in inventory:
                    raise RuntimeError(f"Mapped surviving object {name!r} is missing from the native inventory")
                bounds = [float(x) for x in hfss.modeler.oeditor.GetObjectBoundingBox(name)]
                if len(bounds) != 6 or not all(math.isfinite(x) for x in bounds):
                    raise RuntimeError(f"Invalid native bounds for {name!r}")
                if any(bounds[axis] > bounds[axis + 3] for axis in range(3)):
                    raise RuntimeError(f"Reversed native bounds for {name!r}")
                record = {"name": name, "node_id": node["id"], "bounds": bounds, "semantic_tags": node.get("semantic_tags", [])}
                if node.get("geometry", {}).get("kind") == "plane":
                    record["face_ids"] = [face.id for face in hfss.modeler[name].faces]
                measured_objects.append(record)
        if not measured_objects:
            raise RuntimeError("Construction produced no measurable native geometry")
        context["measured_geometry"] = {"model_units": units, "objects": measured_objects,
                                        "boolean_consumed_node_ids": consumed_nodes,
                                        "proved_logical_union_aliases": logical_aliases}
        report["measured_geometry"] = context["measured_geometry"]
    return report
