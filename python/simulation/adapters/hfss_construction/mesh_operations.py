"""Length mesh settings through native MeshSetup, without optional OO trees.

Uses the documented v242 AssignLengthOp/GetOperationNames/GetMeshOpAssignment
contract. No Desktop ownership, mesh generation, solve, or PyAEDT cache writes.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re


def _names(values, label):
    if not isinstance(values, (list, tuple)) or any(
        not isinstance(value, str) or not value.strip() or value != value.strip() for value in values
    ) or len(values) != len(set(values)):
        raise RuntimeError(label + " must contain distinct native names")
    return list(values)


def _ids(values):
    if not isinstance(values, (list, tuple)):
        raise RuntimeError("Native mesh assignments must be a sequence")
    tokens = [str(value) for value in values]
    if not tokens or len(tokens) != len(set(tokens)) or any(re.fullmatch(r"[1-9][0-9]*", value) is None for value in tokens):
        raise RuntimeError("Native mesh assignments must be distinct positive IDs")
    return tokens


def length_operation_args(spec, assignment_names):
    """Lower reviewed source settings to the pinned PyAEDT 1.0.1 API contract."""
    names = _names(assignment_names, "Object assignments")
    if not names:
        raise ValueError("Length mesh operation requires object assignments")
    name = spec.get("name")
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError("Length mesh operation requires an explicit name")
    inside, length, elements = spec.get("inside_selection"), spec.get("maximum_length_expr"), spec.get("maximum_elements")
    if not isinstance(inside, bool) or not isinstance(length, str) or not length.strip():
        raise ValueError("Length mesh operation requires explicit inside flag and length expression")
    if elements is not None and (isinstance(elements, bool) or not isinstance(elements, int) or elements <= 0):
        raise ValueError("Maximum elements must be positive or explicitly disabled")
    # These are native argument names, independently assembled from the public
    # API contract; there is no third-party MeshOperation implementation here.
    return ["NAME:" + name, "Type:=", "LengthBased", "RefineInside:=", inside,
            "Enabled:=", True, "Objects:=", names, "RestrictElem:=", elements is not None,
            "NumMaxElem:=", str(elements if elements is not None else 1000),
            "RestrictLength:=", True, "MaxLength:=", length]


def assign_length(hfss, spec, assignment_names, selection_record=None):
    """Assign once and check native inventory/IDs, leaving properties to saved verification."""
    args = length_operation_args(spec, assignment_names)
    module = hfss.odesign.GetModule("MeshSetup")
    before = _names(module.GetOperationNames("Length Based"), "Length operation inventory")
    name = spec["name"]
    if name in before:
        raise RuntimeError("Refusing to overwrite or rename an existing length mesh operation")
    if spec.get("requires_pre_union_named_selection") is True:
        if not isinstance(selection_record, dict) or assignment_names != [selection_record.get("name")]:
            raise RuntimeError("Pre-union mesh selection binding is missing")
        observed = hfss.modeler.get_entitylist_id(selection_record["name"])
        if observed != selection_record.get("entity_list_id"):
            raise RuntimeError("Pre-union mesh selection ID changed")
        expected_ids = _ids([observed])
    else:
        expected_ids = _ids([hfss.modeler.oeditor.GetObjectIDByName(name) for name in assignment_names])
    # Native AssignLengthOp returns None; success comes from subsequent evidence.
    module.AssignLengthOp(args)
    after = _names(module.GetOperationNames("Length Based"), "Length operation inventory")
    if set(after) != set(before) | {name}:
        raise RuntimeError("Native length mesh operation was not created with its bound name")
    observed_ids = _ids(module.GetMeshOpAssignment(name))
    if observed_ids != expected_ids:
        raise RuntimeError("Native length mesh assignment differs from the source target")
    return {"name": name, "immediate_readback": {
        "verified": True, "scope": "native_operation_inventory_and_assignment",
        "native_assignment_id_tokens": observed_ids, "expected_assignment_id_tokens": expected_ids,
        "native_arguments": args, "properties_verified": False,
        "property_verification_required": "Serialized AEDT settings plus fresh native reopen",
        "route": "caller_owned_native_MeshSetup.AssignLengthOp"}}


def verify_reopened_mesh(project, native_records, *, row_sink=None):
    """Check the fresh native project's length-operation inventory and assignment IDs."""
    designs = list(project.GetDesigns())
    if len(designs) != 1 or str(designs[0].GetDesignType()) != "HFSS":
        raise RuntimeError("Mesh verification requires one fresh native HFSS design")
    expected = native_records.get("operations", [])
    names = _names([record["name"] for record in expected], "Expected length operations")
    module = designs[0].GetModule("MeshSetup")
    editor = designs[0].SetActiveEditor("3D Modeler")
    actual = _names(module.GetOperationNames("Length Based"), "Reopened length operations")
    if set(actual) != set(names):
        raise RuntimeError("Reopened native mesh operation inventory differs")
    checked = [] if row_sink is None else row_sink
    for record in expected:
        targets = _names(record.get("assignment_names"), "Reopened mesh target names")
        if not targets:
            raise RuntimeError("Reopened mesh target names are missing")
        selection = record.get("named_selection")
        if isinstance(selection, dict):
            if targets != [selection.get("name")]:
                raise RuntimeError("Reopened mesh named-selection binding differs")
            target_ids = _ids([editor.GetEntityListIDByName(selection["name"])])
        else:
            target_ids = _ids([editor.GetObjectIDByName(name) for name in targets])
        ids = _ids(module.GetMeshOpAssignment(record["name"]))
        if ids != target_ids or ids != _ids(record["expected_assignment_id_tokens"]):
            raise RuntimeError("Reopened native mesh target IDs differ")
        checked.append({"name": record["name"], "native_assignment_id_tokens": ids,
                        "target_names": targets, "fresh_target_id_tokens": target_ids})
    return {"verified": True, "scope": "fresh_native_mesh_inventory_and_assignment",
            "operations": checked, "properties_verified": False, "solve_performed": False}


def _same_length(actual, expected):
    from .quantities import parse_quantity, quantities_equal
    a, b = parse_quantity(actual, dimension='length'), parse_quantity(expected, dimension='length')
    return bool(a and b and a[0] > 0 and b[0] > 0
                and quantities_equal(expected, actual, dimension='length', rel_tol=1e-12, abs_tol=0))


def verify_saved_mesh(output_path, applied_operations, native_records, *, row_sink=None, skin_operations=()):
    """Check direct serialized mesh properties and IDs; ignore nested/attached text."""
    path = Path(output_path)
    raw = path.read_bytes()
    ending = re.search(rb"(?m)^\s*\$end 'AnsoftProject'\s*\r?$", raw)
    if ending is None:
        raise RuntimeError("Saved AEDT has no complete project block")
    text = raw[:ending.end()].decode("utf-8-sig", errors="strict")
    parent = ["AnsoftProject", "HFSSModel", "MeshSetup", "MeshOperations"]
    stack, parsed, projects, designs = [], {}, 0, 0
    for line in text.splitlines():
        begin = re.fullmatch(r"\s*\$begin '((?:''|[^'])*)'\s*", line)
        end = re.fullmatch(r"\s*\$end '((?:''|[^'])*)'\s*", line)
        if begin:
            name = begin[1].replace("''", "'")
            if not stack and name == "AnsoftProject": projects += 1
            if stack == ["AnsoftProject"] and name == "HFSSModel": designs += 1
            if stack == parent:
                if name in parsed: raise RuntimeError("Duplicate saved mesh operation")
                parsed[name] = {}
            stack.append(name)
        elif end:
            if not stack or stack[-1] != end[1].replace("''", "'"):
                raise RuntimeError("Malformed saved AEDT block structure")
            stack.pop()
        elif len(stack) == 5 and stack[:4] == parent:
            scalar = re.fullmatch(r"\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.*?)\s*", line)
            array = re.fullmatch(r"\s*(Objects|Faces|Edges)\((.*?)\)\s*", line)
            if scalar or array:
                key, value = (scalar or array).groups()
                if key in parsed[stack[-1]]: raise RuntimeError("Duplicate saved mesh property")
                parsed[stack[-1]][key] = ([part.strip() for part in value.split(",")] if array else
                                        value[1:-1].replace("''", "'") if value.startswith("'") and value.endswith("'") else value)
    if stack or projects != 1 or designs != 1:
        raise RuntimeError("Saved mesh verification requires one complete HFSS project/design")
    names = _names([record["name"] for record in applied_operations], "Expected length operations")
    native_list = native_records.get("operations", [])
    native_names = _names([record["name"] for record in native_list], "Native length operations")
    native = {record["name"]: record for record in native_list}
    skin_names = _names([record['name'] for record in skin_operations], 'Expected skin mesh operations')
    if set(names).intersection(skin_names) or set(parsed) != set(names) | set(skin_names) or set(native_names) != set(names):
        raise RuntimeError("Saved mesh operation roster differs from the construction/native record")
    checked = [] if row_sink is None else row_sink
    for record in applied_operations:
        name, actual = record["name"], parsed[record["name"]]
        expected = {"Type": "LengthBased", "Enabled": "true",
                    "RefineInside": str(record["inside_selection"]).lower(),
                    "RestrictElem": str(record["maximum_elements"] is not None).lower(),
                    "NumMaxElem": str(record["maximum_elements"] if record["maximum_elements"] is not None else 1000),
                    "RestrictLength": "true"}
        from .quantities import integer_equal
        from .quantities import admitted_expression_equal
        length_matches = (admitted_expression_equal(record['maximum_length'], actual.get('MaxLength'))
                          if record.get('maximum_length_parameterized') is True else
                          _same_length(actual.get('MaxLength'), record['maximum_length']))
        if any(not integer_equal(value, actual.get(key)) if key == 'NumMaxElem' else actual.get(key) != value
               for key, value in expected.items()) or not length_matches:
            raise RuntimeError("Saved length mesh properties differ for " + name)
        if "Faces" in actual or "Edges" in actual or _ids(actual.get("Objects")) != _ids(native[name]["expected_assignment_id_tokens"]):
            raise RuntimeError("Saved length mesh target IDs differ for " + name)
        checked.append({"name": name, "expected_props": {**expected, "MaxLength": record["maximum_length"]},
                        "saved_props": actual, "verified": True})
    from .antenna_skin_mesh import verify_saved as verify_saved_skin
    skin_checked = verify_saved_skin(parsed, skin_operations)
    return {"schema": "metaclaw.saved-hfss-length-mesh/1", "verified": True,
            "path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "operations": checked,
            "scope": "serialized_native_mesh_settings_and_assignment", "native_reopen_verified": False,
            "solve_performed": False, "source_modified": False,
            **({'skin_operations': skin_checked} if skin_operations else {})}
