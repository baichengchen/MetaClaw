"""Assign source-bound literal-conductivity materials without expression lookup.

This optional path covers single native solids only. Unsupported source or
native representations return handled=False before mutation, so the caller can
select its existing general assignment route. Source/native contradictions
raise. No material definitions, defaults, Desktop ownership or solves are added.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
from . import material_protocol as protocol
from .quantities import numeric_equal, material_arguments_equal

SCHEMA = protocol.ASSIGNMENT_SCHEMA
CONDUCTOR_THRESHOLD_S_PER_M = Decimal("100000")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fingerprint(value):
    return protocol.fingerprint(value)


def _scalar(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        return None
    text = str(value)
    if len(text) > 128 or re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text) is None:
        return None
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    if not number.is_finite() or not -400 <= number.adjusted() <= 400:
        return None
    return number


def _unhandled(reason, **bindings):
    return {"schema": SCHEMA, "encoding": protocol.ENCODING, "handled": False, "verified": False, "reason": reason,
            "native_assignment_performed": False, "wrapper_expression_evaluation_performed": False,
            "solve_performed": False, **bindings}


def _same_native_conductivity(expected, observed):
    """Literal serialization only; never cross the pinned conductor threshold."""
    left, right = _scalar(expected), _scalar(observed)
    return (left is not None and right is not None and numeric_equal(left, right)
            and (left < CONDUCTOR_THRESHOLD_S_PER_M) == (right < CONDUCTOR_THRESHOLD_S_PER_M))


def plan_literal_assignment(source_material, definition_record, registry_entry, *, finite_volume_binding=None):
    """Bind an existing per-project material registry to an explicit SI scalar.

    The threshold reproduces pinned PyAEDT 1.0.1 is_conductor's implementation,
    including sigma==100000. It is a compatibility rule, not a new EM heuristic.
    """
    _require(isinstance(source_material, dict), "Source material must be a mapping")
    sigma = source_material.get("domains", {}).get("em", {}).get("conductivity")
    if not isinstance(sigma, dict) or sigma.get("kind") != "constant":
        return _unhandled("Source lacks explicit constant conductivity")
    value = sigma.get("value")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return _unhandled("Source conductivity is not a literal numeric scalar")
    number = _scalar(value)
    _require(number is not None and number >= 0, "Source conductivity must be finite and nonnegative")
    unit = str(sigma.get("unit") or "").strip().casefold()
    _require(unit in {"", "s/m", "siemens/m", "siemens_per_meter"}, "Source conductivity unit must be S/m")
    _require(isinstance(definition_record, dict) and isinstance(registry_entry, dict), "Verified material registry and definition readback are required")
    source_sha = _fingerprint(source_material)
    _require(protocol.current(registry_entry, protocol.REGISTRY_SCHEMA) and registry_entry.get("verified") is True and registry_entry.get("definition_sha256") == source_sha,
             "Material registry does not bind the complete source definition")
    name = registry_entry.get("native_name")
    _require(isinstance(name, str) and bool(name) and not any(c in name for c in '\",\r\n'), "Native material name must be a literal safe name")
    _require(definition_record.get("verified") is True and definition_record.get("native_name") == name
             and definition_record.get("material_id") == source_material.get("id"), "Material definition readback identity differs")
    setters = [row for row in definition_record.get("setters", []) if row.get("hfss_property") == "conductivity"]
    _require(len(setters) == 1 and setters[0].get("parameterized") is False
             and _scalar(setters[0].get("nominal")) == number, "Conductivity setter is not bound to the source literal")
    _require(_scalar(definition_record.get("properties", {}).get("conductivity")) == number,
             "Material definition conductivity differs from source")
    readback = definition_record.get("readback", {}).get("conductivity", {})
    _require(_same_native_conductivity(number, readback.get("expression")) and _same_native_conductivity(number, readback.get("evaluated")),
             "Material registry conductivity readback differs from source")
    solve_inside = number < CONDUCTOR_THRESHOLD_S_PER_M
    if finite_volume_binding is not None:
        _validate_finite_volume_binding(finite_volume_binding)
        solve_inside = finite_volume_binding.get('model') != 'surface_impedance'
    plan = {"schema": SCHEMA, "encoding": protocol.ENCODING, "handled": True, "verified": False, "native_name": name,
            "source_material_id": source_material["id"], "source_definition_sha256": source_sha,
            "definition_record_sha256": _fingerprint(definition_record), "registry_entry_sha256": _fingerprint(registry_entry),
            "source_conductivity_s_per_m": str(number), "conductor_threshold_s_per_m": str(CONDUCTOR_THRESHOLD_S_PER_M),
            "solve_inside": solve_inside, "policy": "pyaedt_1_0_1_is_conductor_sigma_greater_than_or_equal_100000",
            "classification_source": "explicit_source_literal_and_verified_project_material_registry"}
    if finite_volume_binding is not None:
        plan.update(policy=("antenna_explicit_surface_impedance" if finite_volume_binding.get('model') == 'surface_impedance'
                            else "antenna_explicit_finite_volume" if finite_volume_binding.get('family') == 'antenna'
                            else "rfic60_explicit_finite_volume"), finite_volume_binding=dict(finite_volume_binding))
    return plan


def _native_definition(raw, expected_name):
    """Read only a direct scalar conductivity from native GetData argument form."""
    if not isinstance(raw, (list, tuple)):
        try:
            raw = list(raw)
        except TypeError as exc:
            raise ValueError("Native material definition is not an argument sequence") from exc
    _require(bool(raw) and raw[0] == "NAME:" + expected_name,
             f"Native material definition name differs: observed {raw[0] if raw else None!r}; expected {'NAME:'+expected_name!r}")
    scalars = {}; nested = []; index = 1
    while index < len(raw):
        token = raw[index]
        if isinstance(token, (list, tuple)):
            _require(bool(token) and isinstance(token[0], str) and token[0].startswith("NAME:"), "Malformed native material child")
            nested.append(token[0][5:]); index += 1
        else:
            _require(isinstance(token, str) and token.endswith(":=") and index + 1 < len(raw), "Malformed native material scalar")
            key = token[:-2]
            _require(key not in scalars, "Duplicate native material scalar")
            scalars[key] = raw[index + 1]; index += 2
    # A conductivity modifier or tensor needs the caller's general evaluator.
    if any(name.casefold() in {"modifierdata", "conductivity"} for name in nested):
        return None, "Native material has modifiers or nonscalar conductivity"
    number = _scalar(scalars.get("conductivity"))
    if number is None:
        return None, "Native material conductivity is absent or not a literal scalar"
    return number, None


def _native_boolean(value):
    if type(value) is bool:
        return value
    if isinstance(value, str) and value.strip().casefold() in {"true", "false"}:
        return value.strip().casefold() == "true"
    raise ValueError("Native Solve Inside is not an explicit boolean readback")


def try_assign_literal(hfss, assignment_name, *, source_material, definition_record, registry_entry, finite_volume_binding=None):
    """Use documented native AssignMaterial only after source/native agreement.

    The caller owns an already authorized HFSS session and current project.
    Raw GetData verifies the current native conductivity, independently of the
    wrapper's material-property cache. Raw attribute reads verify the assignment
    and Solve Inside before success; saved/fresh-reopened checks remain separate.
    """
    plan = plan_literal_assignment(source_material, definition_record, registry_entry, finite_volume_binding=finite_volume_binding)
    if plan["handled"] is False:
        return plan
    _require(isinstance(assignment_name, str) and assignment_name and not any(c in assignment_name for c in ',\r\n'),
             "One literal native object name is required")
    _require(str(hfss.odesign.GetDesignType()) == "HFSS", "Literal material assignment requires an HFSS design")
    editor = hfss.oeditor
    object_id = editor.GetObjectIDByName(assignment_name)
    _require(not isinstance(object_id, bool) and re.fullmatch(r"[1-9][0-9]*", str(object_id)) is not None,
             "Material assignment object does not exist")
    if assignment_name not in list(editor.GetObjectsInGroup("Solids")):
        return _unhandled("Literal assignment currently covers native solids only", assignment=assignment_name)
    raw_definition = list(hfss.omaterial_manager.GetData(plan["native_name"]))
    native_sigma, reason = _native_definition(raw_definition, plan["native_name"])
    if reason:
        return _unhandled(reason, assignment=assignment_name, source_definition_sha256=plan["source_definition_sha256"])
    _require(_same_native_conductivity(plan["source_conductivity_s_per_m"], native_sigma), "Current native conductivity differs from source and registry")
    native_definition_sha = _fingerprint(raw_definition)
    selections = ["NAME:Selections", "AllowRegionDependentPartSelectionForPMLCreation:=", True,
                  "AllowRegionSelectionForPMLCreation:=", True, "Selections:=", assignment_name]
    attributes = ["NAME:Attributes", "MaterialValue:=", '"' + plan["native_name"] + '"',
                  "SolveInside:=", plan["solve_inside"], "ShellElement:=", False, "ShellElementThickness:=", "nan ",
                  "IsMaterialEditable:=", True, "UseMaterialAppearance:=", True, "IsLightweight:=", False]
    result = editor.AssignMaterial(selections, attributes)
    _require(result is None or result is True, "Native AssignMaterial returned an unexpected result")
    raw_material = editor.GetPropertyValue("Geometry3DAttributeTab", assignment_name, "Material")
    raw_inside = editor.GetPropertyValue("Geometry3DAttributeTab", assignment_name, "Solve Inside")
    _require(isinstance(raw_material, str) and raw_material.strip('"').casefold() == plan["native_name"].casefold(),
             "Uncached native material assignment differs from the requested material")
    _require(_native_boolean(raw_inside) is plan["solve_inside"], "Uncached native Solve Inside differs from the pinned conductivity policy")
    _require(str(editor.GetObjectIDByName(assignment_name)) == str(object_id), "Material assignment changed object identity")
    return {**plan, "verified": True, "assignment": assignment_name, "object_id": int(object_id), "object_type": "solid",
            "native_definition_sha256": native_definition_sha, "native_definition_raw": raw_definition,
            "native_conductivity_s_per_m": str(native_sigma), "native_assignment_arguments": [selections, attributes],
            "native_assign_material_return": result, "raw_material_readback": raw_material, "raw_solve_inside_readback": raw_inside,
            "uncached_assignment_readback_verified": True, "native_assignment_performed": True,
            "wrapper_expression_evaluation_performed": False, "material_definition_modified": False,
            "wrapper_object_caches_synchronized": False,
            "save_reopen_verified": False, "solve_performed": False}


def _validated_receipts(build_receipts, *, original=False):
    fingerprint=protocol.original_fingerprint if original else _fingerprint
    _require(isinstance(build_receipts, list), "Build material receipts must be a list")
    selected = []; outside = []
    for receipt in build_receipts:
        _require(isinstance(receipt, dict) and ((receipt.get("schema") == protocol.ORIGINAL_ASSIGNMENT_SCHEMA and "encoding" not in receipt) if original else protocol.current(receipt, SCHEMA)) and type(receipt.get("handled")) is bool,
                 "Malformed literal material build receipt")
        if receipt["handled"] is False:
            _require(receipt.get("native_assignment_performed") is False, "Unhandled material receipt claims a native assignment")
            outside.append({"receipt_sha256": fingerprint(receipt), "reason": receipt.get("reason")})
            continue
        _require(receipt.get("verified") is True and receipt.get("uncached_assignment_readback_verified") is True
                 and receipt.get("native_assignment_performed") is True, "Build material receipt lacks uncached native verification")
        source_sigma = _scalar(receipt.get("source_conductivity_s_per_m"))
        explicit_volume = receipt.get("policy") in {"rfic60_explicit_finite_volume", "antenna_explicit_finite_volume"}
        explicit_surface = receipt.get('policy') == 'antenna_explicit_surface_impedance'
        if explicit_volume or explicit_surface:
            _validate_finite_volume_binding(receipt.get("finite_volume_binding"))
            _require((receipt['finite_volume_binding'].get('model') == 'surface_impedance') is explicit_surface,
                     'Finite copper model differs from assignment policy')
        else:
            _require("finite_volume_binding" not in receipt, "Finite-volume binding lacks its explicit policy")
        _require(source_sigma is not None and source_sigma >= 0
                 and _same_native_conductivity(source_sigma, receipt.get("native_conductivity_s_per_m"))
                 and receipt.get("conductor_threshold_s_per_m") == str(CONDUCTOR_THRESHOLD_S_PER_M)
                 and type(receipt.get("solve_inside")) is bool
                 and receipt["solve_inside"] is (True if explicit_volume else False if explicit_surface else source_sigma < CONDUCTOR_THRESHOLD_S_PER_M),
                 "Build material receipt conductivity policy differs")
        _require(fingerprint(receipt.get("native_definition_raw")) == receipt.get("native_definition_sha256"),
                 "Build native definition hash differs")
        before_sigma, reason = _native_definition(receipt["native_definition_raw"], receipt.get("native_name"))
        _require(reason is None and _same_native_conductivity(source_sigma, before_sigma), "Build native conductivity evidence differs")
        _require(_native_boolean(receipt.get("raw_solve_inside_readback")) is receipt["solve_inside"],
                 "Build raw Solve Inside evidence differs")
        selected.append(receipt)
    assignments = [row.get("assignment") for row in selected]
    _require(all(isinstance(name, str) and name for name in assignments) and len(set(assignments)) == len(assignments),
             "Build material assignment names are missing or duplicated")
    _require(len({row.get("object_id") for row in selected}) == len(selected), "Build material object identities are duplicated")
    return selected, outside


FINITE_VOLUME_POLICY_SCHEMA = "metaclaw.rfic60-finite-volume-material-policy/1"
FINITE_VOLUME_READBACK_SCHEMA = "metaclaw.rfic60-finite-volume-material-readback/1"


def _validate_finite_volume_binding(binding):
    if isinstance(binding, dict) and binding.get('family') == 'antenna':
        basic = {'candidate_id', 'node_id', 'canonical_object_id', 'role', 'family'}
        _require((set(binding) == basic or (set(binding) == basic | {'model'} and binding['model'] == 'surface_impedance'))
                 and binding['role'] == 'conductor' and all(isinstance(v, str) and v for v in binding.values()),
                 'Malformed explicit antenna finite-volume binding')
        return
    _require(isinstance(binding, dict) and set(binding) == {"candidate_id", "node_id", "canonical_object_id", "role"}
             and all(isinstance(binding[key], str) and binding[key] for key in binding)
             and binding["role"] in {"conductor", "background", "domain"}, "Malformed explicit RFIC finite-volume binding")


def antenna_finite_volume_policy(simir):
    """Each source conductor binds one actual solid; historical PEC stays separate."""
    metadata = simir.get('metadata', {})
    policy = metadata.get('antenna_finite_conductivity')
    if policy is None:
        return {}
    _require(metadata.get('canonical_design', {}).get('kind') == 'antenna_scene'
             and policy.get('schema') == 'metaclaw.antenna-finite-conductivity/1'
             and policy.get('representation') in ('volume', 'surface_impedance'), 'Invalid antenna finite-conductor policy')
    request = metadata['canonical_design']['request']
    _require(policy['representation'] == request.get('hfss_numerics', {}).get('conductor_model', 'volume'),
             'Antenna conductor representation differs from numerical source')
    selected = set(request['candidate']['conductor_ids'])
    expected = {f'conductor_{i}': row['id'] for i, row in enumerate(request['scene']['conductors'])
                if row.get('constitutive_model') == 'finite_conductivity'
                and (row['role'] == 'fixed' or row['id'] in selected)}
    bindings = {}
    for item in policy.get('objects', []):
        _validate_finite_volume_binding(item)
        _require(item.get('model', 'volume') == policy['representation'], 'Antenna conductor model binding differs')
        _require(item.get('family') == 'antenna' and item['candidate_id'] == request['candidate']['id']
                 and expected.get(item['node_id']) == item['canonical_object_id']
                 and item['node_id'] not in bindings, 'Antenna finite-volume ownership differs')
        node = next(n for n in simir['nodes'] if n['id'] == item['node_id'])
        _require(node['geometry']['kind'] == 'box' and len(node['material_slots']) == 1,
                 'Antenna finite conductor is not one material solid')
        bindings[item['node_id']] = item
    _require(set(bindings) == set(expected) and bool(expected), 'Antenna finite-volume roster differs')
    return bindings


def rfic60_finite_volume_policy(simir):
    """Closed source policy for every RFIC material volume; generic rules stay unchanged."""
    metadata=simir.get("metadata", {})
    rfic=metadata.get("rfic60")
    if rfic is None:
        _require(metadata.get("canonical_design", {}).get("kind") != "rfic60", "RFIC finite-volume policy is missing")
        return {}
    policy=rfic.get("finite_volume_material_policy")
    _require(isinstance(policy, dict) and set(policy)=={"schema","candidate_id","solve_inside","objects"}
             and policy["schema"] in {FINITE_VOLUME_POLICY_SCHEMA, "metaclaw.rfic60-finite-volume-material-policy/2"} and policy["solve_inside"] is True
             and policy["candidate_id"]==rfic.get("canonical_scene", {}).get("candidate_id"), "RFIC finite-volume policy is incomplete or unbound")
    _require(isinstance(policy["objects"], list) and policy["objects"], "RFIC finite-volume roster is empty")
    bindings={}
    source_geometry=rfic.get("canonical_scene", {}).get("numerical_geometry", {})
    source_objects=[("conductor", row.get("object_id")) for row in source_geometry.get("conductors", [])]
    source_objects += [("background", row.get("object_id")) for row in source_geometry.get("background_volumes", [])]
    _require(source_objects and all(isinstance(identity,str) and identity for _,identity in source_objects)
             and len({identity for _,identity in source_objects})==len(source_objects), "RFIC canonical material-object roster is missing or ambiguous")
    for item in policy["objects"]:
        _require(isinstance(item, dict) and set(item)=={"node_id","canonical_object_id","role"}, "RFIC finite-volume object has unknown fields")
        binding={"candidate_id":policy["candidate_id"], **item};_validate_finite_volume_binding(binding)
        if item["node_id"]=="physical_domain":
            _require(item["canonical_object_id"]=="physical_domain" and item["role"]=="domain", "RFIC radiation volume binding differs")
        else:
            match=re.fullmatch(r"body_([0-9]+)_([0-9]+)",item["node_id"])
            _require(match is not None and int(match[1])<len(source_objects), "RFIC material node is not a canonical partition primitive")
            _require((item["role"],item["canonical_object_id"])==source_objects[int(match[1])], "RFIC material binding differs from its canonical object/role")
        _require(item["node_id"] not in bindings, "RFIC finite-volume node is duplicated")
        bindings[item["node_id"]]=binding
    expected={node["id"] for node in simir.get("nodes", []) if node.get("geometry", {}).get("kind")=="box" and node.get("material_slots")}
    _require(set(bindings)==expected, "RFIC finite-volume policy must cover every material box exactly")
    from .background_union import plan
    union = plan(simir)
    _require((union is not None) == (policy['schema'].endswith('/2')), "Union policy version differs")
    return bindings


def verify_rfic60_finite_volumes(hfss, simir, node_object_map, build_receipts, *, phase, union_readback=None, row_sink=None):
    """Fresh direct native material/volume attributes, independent of wrapper caches."""
    bindings=rfic60_finite_volume_policy(simir)
    from .background_union import plan, member_map, verify_retained
    union = plan(simir)
    mapping = member_map(union) if union else {}
    if union:
        verify_retained(simir, union_readback)
        _require(union_readback['phase'] == phase, 'Union material/readback phase differs')
        for node_id, survivor in mapping.items():
            _require(node_object_map.get(node_id) == node_object_map.get(survivor), 'Union node-to-survivor material map differs')
    _require(bindings and phase in {"construction", "reopened_pre_solve"}, "Explicit RFIC finite-volume readback phase required")
    selected,_=_validated_receipts(build_receipts)
    by_name={row["assignment"]:row for row in selected}
    nodes={node["id"]:node for node in simir["nodes"]}
    editor=hfss.oeditor
    solids=set(editor.GetObjectsInGroup("Solids"));rows=[] if row_sink is None else row_sink;seen=set()
    for node_id,binding in bindings.items():
        if node_id in mapping and mapping[node_id] != node_id:
            continue
        names=node_object_map.get(node_id)
        _require(isinstance(names,list) and len(names)==1, "RFIC finite volume is missing or Boolean-consumed: "+node_id)
        name=names[0]
        _require(name in solids and name not in seen and name in by_name, "RFIC finite-volume native solid or assignment receipt is missing/duplicated: "+node_id)
        seen.add(name);prior=by_name[name]
        slots=nodes[node_id]["material_slots"]
        _require(len(slots)==1 and prior["source_material_id"]==slots[0]["material_id"]
                 and prior.get("finite_volume_binding")==binding and prior["solve_inside"] is True,
                 "RFIC finite-volume assignment differs from the canonical node/material")
        raw_inside=editor.GetPropertyValue("Geometry3DAttributeTab",name,"Solve Inside")
        raw_material=editor.GetPropertyValue("Geometry3DAttributeTab",name,"Material")
        _require(_native_boolean(raw_inside) is True, "RFIC finite-volume Solve Inside must be true: "+node_id)
        _require(isinstance(raw_material,str) and raw_material.strip('"').casefold()==prior["native_name"].casefold(), "RFIC finite-volume material changed: "+node_id)
        object_id=editor.GetObjectIDByName(name)
        _require(str(object_id)==str(prior["object_id"]), "RFIC finite-volume native body identity changed")
        raw_definition=list(hfss.omaterial_manager.GetData(prior["native_name"]))
        _require(material_arguments_equal(prior["native_definition_raw"], raw_definition), "RFIC finite-volume material definition changed")
        rows.append({**binding,"native_object_name":name,"native_object_id":int(object_id),
                     "source_material_id":prior["source_material_id"],"native_material_name":prior["native_name"],
                     "raw_material_readback":raw_material,"raw_solve_inside_readback":raw_inside,"solve_inside":True,
                     "native_definition_raw":raw_definition,"conductivity_s_per_m":prior["native_conductivity_s_per_m"]})
    return {"schema":(FINITE_VOLUME_READBACK_SCHEMA if not union else "metaclaw.rfic60-finite-volume-material-readback/2"),"verified":True,"phase":phase,
            "candidate_id":next(iter(bindings.values()))["candidate_id"],"objects":rows,
            "native_assignment_performed":False,"wrapper_cache_used_as_evidence":False,"solve_performed":False,
            **({'original_node_to_survivor_node': {k: mapping.get(k,k) for k in bindings}, 'union_readback': union_readback} if union else {})}


def inspect_original_receipt(receipt):
    """Validate original receipt fields without any fresh native access or upgrade."""
    selected,outside=_validated_receipts([receipt],original=True)
    return {"schema":"metaclaw.original-material-assignment-inspection/2", "encoding":protocol.ENCODING,
            "status":"read_only_original_inspection", "original_schema":receipt["schema"],
            "original_receipt_sha256":protocol.original_fingerprint(receipt),
            "selected_count":len(selected), "outside_scope_count":len(outside),
            "native_calls_performed":False, "current_assignment_authorized":False}


def verify_reopened_assignments(project, build_receipts, *, row_sink=None):
    """Verify current build receipts against fresh native readbacks; never assign."""
    selected,outside=_validated_receipts(build_receipts)
    result = {"schema": protocol.REOPEN_SCHEMA, "encoding": protocol.ENCODING, "verified": True,
              "scope": "fresh native readback of previously verified literal solid assignments only",
              "selected_count": len(selected), "outside_scope_count": len(outside), "outside_scope": outside,
              "assignments": [], "native_assignment_performed": False, "wrapper_expression_evaluation_performed": False,
              "solve_performed": False}
    if not selected:
        return result
    if row_sink is not None:result['assignments']=row_sink
    designs = list(project.GetDesigns())
    _require(len(designs) == 1 and str(designs[0].GetDesignType()) == "HFSS", "Fresh material verification requires exactly one HFSS design")
    editor = designs[0].SetActiveEditor("3D Modeler")
    solids = list(editor.GetObjectsInGroup("Solids"))
    manager = project.GetDefinitionManager().GetManager("Material")
    definitions = {}
    for prior in selected:
        name = prior["assignment"];material = prior["native_name"]
        _require(name in solids, "Fresh material target is missing, Boolean-consumed, or no longer a solid: " + name)
        object_id = editor.GetObjectIDByName(name)
        _require(type(prior.get("object_id")) is int and prior["object_id"] > 0
                 and not isinstance(object_id, bool) and str(object_id) == str(prior["object_id"]),
                 "Fresh material target object identity differs: " + name)
        if material not in definitions:
            raw = list(manager.GetData(material));sigma, reason = _native_definition(raw, material)
            _require(reason is None, "Fresh material conductivity is no longer a literal scalar: " + material)
            definitions[material] = (raw, sigma)
        raw, sigma = definitions[material]
        _require(_same_native_conductivity(prior["source_conductivity_s_per_m"], sigma), "Fresh material conductivity differs from bound source: " + material)
        raw_material = editor.GetPropertyValue("Geometry3DAttributeTab", name, "Material")
        raw_inside = editor.GetPropertyValue("Geometry3DAttributeTab", name, "Solve Inside")
        _require(isinstance(raw_material, str) and raw_material.strip('"').casefold() == material.casefold(),
                 "Fresh native material assignment differs: " + name)
        _require(_native_boolean(raw_inside) is prior["solve_inside"], "Fresh native Solve Inside differs: " + name)
        result["assignments"].append({"assignment": name, "object_id": int(object_id), "native_name": material,
            "source_definition_sha256": prior["source_definition_sha256"], "build_receipt_sha256": _fingerprint(prior),
            "source_conductivity_s_per_m": prior["source_conductivity_s_per_m"], "native_conductivity_s_per_m": str(sigma),
            "native_definition_raw": raw, "native_definition_sha256": _fingerprint(raw),
            "native_definition_serialization_changed": _fingerprint(raw) != prior["native_definition_sha256"],
            "full_material_definition_equivalence_verified": False,
            "raw_material_readback": raw_material, "raw_solve_inside_readback": raw_inside,
            "solve_inside": prior["solve_inside"], "verified": True, "uncached_native_readback": True})
    return result
