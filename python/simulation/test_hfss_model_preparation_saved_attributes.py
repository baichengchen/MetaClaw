"""Exact saved non-model attribute binding controls; no native process."""
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_saved_attributes as saved


def saved_project_text(*,name="compound",object_id=1,material="mh81_pending_tpu_geometry_only",inside="true",
                       flags="NonModel#",body_id=None,operation_type="NativeBody",design="Model"):
    body_id=-1 if body_id is None else body_id
    return f"""$begin 'AnsoftProject'
$begin 'HFSSModel'
Name='{design}'
$begin 'GeometryPart'
$begin 'Attributes'
Name='{name}'
Flags='{flags}'
MaterialValue='"{material}"'
SolveInside={inside}
$end 'Attributes'
$begin 'Operations'
$begin 'Operation'
OperationType='{operation_type}'
ParentPartID={object_id}
$begin 'OperationIdentity'
BodyID={body_id}
NumNewFaces=0
NumNewEdges=0
NumNewVertices=0
$end 'OperationIdentity'
$end 'Operation'
$end 'Operations'
$end 'GeometryPart'
$end 'HFSSModel'
$end 'AnsoftProject'
"""


@pytest.fixture
def source():
    scratch=Path(__file__).parents[2]/"tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hfss-saved-attributes-",dir=scratch) as folder:
        path=Path(folder)/"checkpoint.aedt"
        path.write_text(saved_project_text(),encoding="utf-8")
        state={"model":False,"id":1,"properties":["Name","Model"],"material":"mh81_pending_tpu_geometry_only","inside":True}
        calls=[]
        def property_value(tab,name,key):
            assert tab=="Geometry3DAttributeTab" and name=="compound"
            calls.append(key)
            if key=="Model":return state["model"]
            assert key in state["properties"],"Unsupported native non-model attribute getter was called"
            return state["material"] if key=="Material" else state["inside"]
        editor=SimpleNamespace(GetPropertyValue=property_value,GetProperties=lambda *args:list(state["properties"]),
                               GetObjectIDByName=lambda name:state["id"])
        app=SimpleNamespace(modeler=SimpleNamespace(oeditor=editor),
            oproject=SimpleNamespace(GetPath=lambda:str(path.parent),GetName=lambda:path.stem),
            odesign=SimpleNamespace(GetName=lambda:"Model"))
        yield SimpleNamespace(path=path,state=state,calls=calls,app=app)


def test_hidden_solid_material_and_inside_are_bound_to_saved_native_identity_without_setters(source):
    context=saved.saved_attribute_context(source.app,source.path)
    result=saved.read_saved_object_attributes(source.app,"compound",context)
    assert result["material"]=="mh81_pending_tpu_geometry_only" and result["solve_inside"] is True
    assert result["model"] is False and result["saved_nonmodel_flag_verified"] is True
    assert result["saved_geometry_identity_verified"] is True and result["native_object_id"]==1
    assert result["saved_creation_identity_binding"]=="native_body_sentinel_with_exact_parent_part_id"
    assert result["material_getter_available"] is result["solve_inside_getter_available"] is False
    assert result["native_setters_used"] is result["wrapper_cache_used"] is False
    assert set(source.calls)=={"Model"} and source.state["model"] is False


def test_primitive_creation_identity_and_exposed_getters_are_checked_independently(source):
    source.path.write_text(saved_project_text(body_id=1,operation_type="CreateBox"),encoding="utf-8")
    source.state["properties"] += ["Material","Solve Inside"]
    result=saved.read_saved_object_attributes(source.app,"compound",saved.saved_attribute_context(source.app))
    assert result["saved_creation_identity_binding"]=="explicit_creation_body_id"
    assert result["material_getter_available"] is result["solve_inside_getter_available"] is True
    assert set(source.calls)=={"Model","Material","Solve Inside"}


@pytest.mark.parametrize("failure",["project_path","design","missing_part","duplicate_part","saved_model","parent_id","creation_id",
    "not_native_body","nonzero_topology","missing_inside","typed_inside","unquoted_material","native_id","native_model",
    "material_mismatch","inside_mismatch","changed_file","changed_context_design"])
def test_saved_nonmodel_attributes_refuse_stale_ambiguous_or_mismatched_proof(source,failure):
    text=source.path.read_text()
    if failure=="project_path":
        with pytest.raises(ValueError,match="differs from current"):
            saved.saved_attribute_context(source.app,source.path.with_name("other.aedt"))
        return
    if failure=="design":text=text.replace("Name='Model'","Name='Other'")
    elif failure=="missing_part":text=text.replace("Name='compound'","Name='other'")
    elif failure=="duplicate_part":
        part=text[text.index("$begin 'GeometryPart'"):text.index("$end 'GeometryPart'")+len("$end 'GeometryPart'")]
        text=text.replace("$end 'HFSSModel'",part+"\n$end 'HFSSModel'")
    elif failure=="saved_model":text=text.replace("Flags='NonModel#'","Flags=''")
    elif failure=="parent_id":text=text.replace("ParentPartID=1","ParentPartID=2")
    elif failure=="creation_id":text=text.replace("BodyID=-1","BodyID=2")
    elif failure=="not_native_body":text=text.replace("OperationType='NativeBody'","OperationType='Unknown'")
    elif failure=="nonzero_topology":text=text.replace("NumNewFaces=0","NumNewFaces=4")
    elif failure=="missing_inside":text=text.replace("SolveInside=true","")
    elif failure=="typed_inside":text=text.replace("SolveInside=true","SolveInside=1")
    elif failure=="unquoted_material":text=text.replace("MaterialValue='\"mh81_pending_tpu_geometry_only\"'","MaterialValue='vacuum'")
    elif failure=="native_id":source.state["id"]=2
    elif failure=="native_model":source.state["model"]=True
    elif failure=="material_mismatch":source.state.update(material="vacuum",properties=["Name","Model","Material"])
    elif failure=="inside_mismatch":source.state.update(inside=False,properties=["Name","Model","Solve Inside"])
    source.path.write_text(text,encoding="utf-8")
    with pytest.raises(ValueError):
        context=saved.saved_attribute_context(source.app)
        if failure=="changed_file":source.path.write_text(text+"\n",encoding="utf-8")
        if failure=="changed_context_design":context["design_name"]="Other"
        saved.read_saved_object_attributes(source.app,"compound",context)
