"""Saved native attributes bound to fresh IDs when v242 hides live getters.

This reader never changes Model flags or invokes a native setter. Geometry and
material definitions remain the authority; hidden values are read from the
current saved native project, with explicit design/name/history/ID binding.
"""
from __future__ import annotations

from pathlib import Path
import re


def _require(condition,reason):
    if not condition:
        raise ValueError("HFSS saved object attributes: "+reason)


def _state(path):
    info=path.stat()
    return info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns


def native_project_path(hfss,project_path=None):
    """Resolve only native GetPath/GetName, never a cached wrapper filename."""
    from .batch_worker import no_reparse
    directory=Path(str(hfss.oproject.GetPath()))
    name=str(hfss.oproject.GetName())
    _require(directory.is_absolute() and name and Path(name).name==name,"explicit native project identity unavailable")
    actual=directory if directory.suffix.casefold()==".aedt" else directory/(name+".aedt")
    no_reparse(actual)
    if project_path is not None:
        expected=Path(project_path)
        _require(expected.is_absolute() and expected.resolve()==actual.resolve(),"saved project differs from current native project")
    _require(actual.suffix.casefold()==".aedt" and actual.is_file() and actual.stat().st_size>0,
             "non-model attributes require the current nonempty saved native project")
    return actual


def saved_attribute_context(hfss,project_path=None):
    """Parse a stable saved project once and select the actual native design."""
    from .model_preparation_em import saved_blocks,_descendants
    path=native_project_path(hfss,project_path)
    before=_state(path)
    tree=saved_blocks(path)
    _require(before==_state(path),"saved native project changed during attribute parsing")
    design=str(hfss.odesign.GetName())
    designs=[node for node in _descendants(tree,"HFSSModel") if node["values"].get("Name")==design]
    _require(len(designs)==1,"one exact saved HFSSModel design is required")
    return {"project_path":path,"file_state":before,"design_name":design,"design":designs[0]}


def read_saved_object_attributes(hfss,name,context):
    """Read a non-model original's exact saved material and SolveInside."""
    from .model_preparation_em import _descendants,_one
    from .model_preparation_geometry import _bool
    path=native_project_path(hfss,context["project_path"])
    _require(_state(path)==context["file_state"] and str(hfss.odesign.GetName())==context["design_name"],
             "saved attribute context no longer matches the native project/design")
    editor=hfss.modeler.oeditor
    model=_bool(editor.GetPropertyValue("Geometry3DAttributeTab",name,"Model"))
    _require(model is False,"saved non-model fallback cannot replace a modeled object's native getters")
    properties=list(editor.GetProperties("Geometry3DAttributeTab",name))
    _require(all(isinstance(value,str) for value in properties) and len(properties)==len(set(properties)),
             "malformed native object property roster")
    matches=[]
    for part in _descendants(context["design"],"GeometryPart"):
        attributes=[child for child in part["children"] if child["name"]=="Attributes"]
        if len(attributes)==1 and attributes[0]["values"].get("Name")==name:
            matches.append(part)
    _require(len(matches)==1,"one exact saved GeometryPart name is required")
    part=matches[0]
    attributes=_one(part,"Attributes")["values"]
    flags=attributes.get("Flags")
    _require(isinstance(flags,str) and "NonModel#" in flags.split(),"saved original is not explicitly non-model")
    object_id=int(editor.GetObjectIDByName(name))
    operations=_one(part,"Operations")["children"]
    _require(object_id>0 and operations and all(operation["name"]=="Operation"
        and type(operation["values"].get("ParentPartID")) is int
        and operation["values"]["ParentPartID"]==object_id for operation in operations),
        "saved operation parent IDs differ from the fresh native object ID")
    creation=_one(operations[0],"OperationIdentity")["values"]
    body_id=creation.get("BodyID")
    if type(body_id) is int and body_id==object_id:
        binding="explicit_creation_body_id"
    else:
        _require(operations[0]["values"].get("OperationType")=="NativeBody" and type(body_id) is int and body_id==-1
            and all(type(creation.get(key)) is int and creation[key]==0 for key in ("NumNewFaces","NumNewEdges","NumNewVertices")),
            "saved creation identity is neither the native ID nor an exact imported NativeBody sentinel")
        binding="native_body_sentinel_with_exact_parent_part_id"
    raw=attributes.get("MaterialValue")
    _require(isinstance(raw,str) and re.fullmatch(r'"[^"\r\n]+"',raw) is not None,
             "saved original material must be an explicit quoted native value")
    material=raw[1:-1]
    inside=attributes.get("SolveInside")
    _require(type(inside) is bool,"saved original SolveInside must be explicitly true or false")
    material_exposed="Material" in properties
    inside_exposed="Solve Inside" in properties
    if material_exposed:
        actual=str(editor.GetPropertyValue("Geometry3DAttributeTab",name,"Material")).strip('"')
        _require(actual.casefold()==material.casefold(),"saved and native original material differ")
    if inside_exposed:
        _require(_bool(editor.GetPropertyValue("Geometry3DAttributeTab",name,"Solve Inside")) is inside,
                 "saved and native original SolveInside differ")
    _require(_state(path)==context["file_state"] and int(editor.GetObjectIDByName(name))==object_id
        and _bool(editor.GetPropertyValue("Geometry3DAttributeTab",name,"Model")) is False,
        "saved or native original identity changed during attribute readback")
    return {"material":material,"solve_inside":inside,"model":False,"native_object_id":object_id,
        "saved_project_path":str(path),"native_properties":properties,"material_getter_available":material_exposed,
        "solve_inside_getter_available":inside_exposed,"saved_material_value":raw,"saved_solve_inside":inside,
        "saved_flags":flags,"saved_geometry_identity_verified":True,"saved_nonmodel_flag_verified":True,
        "saved_creation_identity_binding":binding,"saved_operation_parent_ids":[object_id]*len(operations),
        "wrapper_cache_used":False,"native_setters_used":False}
