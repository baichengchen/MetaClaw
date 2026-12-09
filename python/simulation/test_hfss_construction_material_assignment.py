"""Literal assignment safety and pinned native arguments without Desktop calls."""
import copy
from decimal import Decimal
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import material_protocol
from simulation.adapters.hfss_construction.material_assignment import plan_literal_assignment, try_assign_literal, verify_reopened_assignments


def fingerprint(value):
    return material_protocol.fingerprint(value)


def contracts(sigma=58000000.):
    material={"id":"mat_copper","backend_names":{"hfss":"mc_copper_nominal"},
              "domains":{"em":{"conductivity":{"kind":"constant","value":sigma,"unit":"S/m"}}}}
    record={"material_id":"mat_copper","native_name":"mc_copper_nominal","verified":True,
            "properties":{"conductivity":sigma},"setters":[{"hfss_property":"conductivity","nominal":sigma,"parameterized":False}],
            "readback":{"conductivity":{"expression":sigma,"evaluated":sigma}}}
    registry={"schema":material_protocol.REGISTRY_SCHEMA,"encoding":material_protocol.ENCODING,"native_name":"mc_copper_nominal","definition_sha256":fingerprint(material),"verified":True}
    return {"source_material":material,"definition_record":record,"registry_entry":registry}


class Editor:
    def __init__(self):
        self.calls=[];self.material='"vacuum"';self.inside="true";self.object_id=17;self.solid=True
        self.corrupt_material=False;self.corrupt_inside=None;self.change_identity=False;self.result=None

    def GetObjectIDByName(self,name):return self.object_id if name=="solid" else 0
    def GetObjectsInGroup(self,group):assert group=="Solids";return ["solid"] if self.solid else []
    def AssignMaterial(self,selections,attrs):
        self.calls.append((copy.deepcopy(selections),copy.deepcopy(attrs)))
        self.material=attrs[attrs.index("MaterialValue:=")+1] if not self.corrupt_material else '"vacuum"'
        self.inside=str(attrs[attrs.index("SolveInside:=")+1]).lower() if self.corrupt_inside is None else self.corrupt_inside
        if self.change_identity:self.object_id=18
        return self.result
    def GetPropertyValue(self,tab,name,key):
        assert tab=="Geometry3DAttributeTab" and name=="solid"
        return self.material if key=="Material" else self.inside


class App:
    def __init__(self,sigma=58000000.):
        self.oeditor=Editor();self.definition=["NAME:mc_copper_nominal","conductivity:=",str(sigma)]
        self.odesign=SimpleNamespace(GetDesignType=lambda:"HFSS")
        self.omaterial_manager=SimpleNamespace(GetData=lambda name:copy.deepcopy(self.definition))
    def assign_material(self,*args,**kwargs):raise AssertionError("Wrapper assign_material must not run")
    def evaluate_expression(self,*args,**kwargs):raise AssertionError("Expression evaluation must not run")
    @property
    def materials(self):raise AssertionError("Wrapper material library must not be scanned")


@pytest.mark.parametrize("sigma,inside",[(0,True),(0.1,True),(99999.999,True),(100000,False),(58000000,False)])
def test_exact_pinned_threshold_and_uncached_native_readbacks(sigma,inside):
    app=App(sigma);values=contracts(sigma);before=copy.deepcopy(values)
    result=try_assign_literal(app,"solid",**values)
    assert result["handled"] and result["verified"] and result["solve_inside"] is inside
    assert result["raw_solve_inside_readback"]==str(inside).lower()
    assert result["native_definition_raw"]==app.definition
    assert not result["wrapper_expression_evaluation_performed"] and not result["wrapper_object_caches_synchronized"]
    assert not result["save_reopen_verified"] and not result["solve_performed"]
    assert len(app.oeditor.calls)==1 and values==before


@pytest.mark.parametrize("change",[
    lambda c:c["registry_entry"].update(definition_sha256="0"*64),
    lambda c:c["registry_entry"].update(verified=False),
    lambda c:c["definition_record"].update(native_name="other"),
    lambda c:c["definition_record"].update(material_id="other"),
    lambda c:c["definition_record"]["setters"][0].update(parameterized=True),
    lambda c:c["definition_record"]["properties"].update(conductivity=0),
    lambda c:c["definition_record"]["readback"]["conductivity"].update(expression=0),
    lambda c:c["definition_record"]["readback"]["conductivity"].update(evaluated=0),
])
def test_source_registry_or_definition_drift_rejected_before_assignment(change):
    app=App();values=contracts();change(values)
    with pytest.raises(ValueError):try_assign_literal(app,"solid",**values)
    assert not app.oeditor.calls


@pytest.mark.parametrize("raw",["0","58000001",["NAME:conductivity","property_type:=","AnisoProperty"]])
def test_current_native_sigma_cannot_be_replaced_by_cached_match(raw):
    app=App()
    if isinstance(raw,list):
        app.definition=["NAME:mc_copper_nominal",raw]
        result=try_assign_literal(app,"solid",**contracts());assert not result["handled"]
    else:
        app.definition[-1]=raw
        with pytest.raises(ValueError,match="Current native conductivity differs"):try_assign_literal(app,"solid",**contracts())
    assert not app.oeditor.calls


@pytest.mark.parametrize("value",[{"parameter_id":"sigma"},"sigma",[1,2,3]])
def test_source_expressions_and_nonscalars_explicitly_leave_general_route(value):
    app=App();values=contracts();values["source_material"]["domains"]["em"]["conductivity"]["value"]=value
    result=try_assign_literal(app,"solid",**values)
    assert not result["handled"] and not result["native_assignment_performed"] and not app.oeditor.calls


@pytest.mark.parametrize("native",[
    ["NAME:mc_copper_nominal","conductivity:=","Freq*1000"],
    ["NAME:mc_copper_nominal"],
    ["NAME:mc_copper_nominal","conductivity:=","58000000",["NAME:ModifierData"]],
])
def test_unsupported_native_representation_does_not_coerce_or_assign(native):
    app=App();app.definition=native
    result=try_assign_literal(app,"solid",**contracts())
    assert not result["handled"] and not result["verified"] and not app.oeditor.calls


@pytest.mark.parametrize("native",[
    ["NAME:other","conductivity:=","58000000"],
    ["NAME:mc_copper_nominal","conductivity:=","58000000","conductivity:=","0"],
    ["NAME:mc_copper_nominal","conductivity:="],
])
def test_ambiguous_or_wrong_native_definition_rejected(native):
    app=App();app.definition=native
    with pytest.raises(ValueError):try_assign_literal(app,"solid",**contracts())
    assert not app.oeditor.calls


@pytest.mark.parametrize("attribute,value",[("corrupt_material",True),("corrupt_inside","true"),
    ("corrupt_inside","yes"),("corrupt_inside",1),("change_identity",True),("result",False)])
def test_uncached_post_assignment_failure_never_returns_verified(attribute,value):
    app=App();setattr(app.oeditor,attribute,value)
    with pytest.raises(ValueError):try_assign_literal(app,"solid",**contracts())
    assert len(app.oeditor.calls)==1


def test_sheet_and_invalid_object_do_not_reassign():
    app=App();app.oeditor.solid=False
    assert not try_assign_literal(app,"solid",**contracts())["handled"]
    with pytest.raises(ValueError):try_assign_literal(app,"missing",**contracts())
    with pytest.raises(ValueError):try_assign_literal(app,"solid,other",**contracts())
    assert not app.oeditor.calls


@pytest.mark.parametrize("value",[float("nan"),float("inf"),-1])
def test_invalid_numeric_source_has_no_classification(value):
    values=contracts();values["source_material"]["domains"]["em"]["conductivity"]["value"]=value
    with pytest.raises(ValueError):plan_literal_assignment(**values)


def test_native_assignment_arrays_match_installed_pyaedt_without_native_call():
    from ansys.aedt.core.application.analysis_3d import FieldAnalysis3D
    app=App();try_assign_literal(app,"solid",**contracts());wanted=app.oeditor.calls[0]
    editor=Editor();obj=SimpleNamespace()
    class Modeler:
        def convert_to_selections(self,values,as_list=False):
            return ([values] if isinstance(values,str) else values) if as_list else ",".join(values)
        def __getitem__(self,name):assert name=="solid";return obj
    mat=SimpleNamespace(name="mc_copper_nominal",is_dielectric=lambda:False,material_appearance=[1,2,3])
    legacy=SimpleNamespace(modeler=Modeler(),materials=SimpleNamespace(material_keys={mat.name:mat}),design_type="HFSS",oeditor=editor)
    assert FieldAnalysis3D.assign_material.__wrapped__(legacy,"solid",mat.name) is True
    assert editor.calls[0]==wanted


@pytest.mark.parametrize("literal",[0.0,58000000.0,"58000000"])
def test_pinned_expression_evaluator_attempts_variable_discovery_before_numeric_shortcut(literal):
    from ansys.aedt.core.application.design import Design
    class Variables:
        @property
        def variables(self):raise LookupError("variable discovery was reached")
    fake=SimpleNamespace(_variable_manager=Variables())
    with pytest.raises(LookupError,match="variable discovery was reached"):
        Design.evaluate_expression.__wrapped__(fake,literal)


def fresh_project(app):
    return SimpleNamespace(
        GetDesigns=lambda:[SimpleNamespace(GetDesignType=lambda:"HFSS",SetActiveEditor=lambda name:app.oeditor)],
        GetDefinitionManager=lambda:SimpleNamespace(GetManager=lambda name:app.omaterial_manager))


def test_fresh_native_material_sigma_and_solveinside_are_separate_uncached_readback():
    app=App();prior=try_assign_literal(app,"solid",**contracts());before=copy.deepcopy(prior)
    result=verify_reopened_assignments(fresh_project(app),[prior])
    assert result["verified"] and result["selected_count"]==1
    row=result["assignments"][0]
    assert row["build_receipt_sha256"]==fingerprint(prior) and row["raw_solve_inside_readback"]=="false"
    assert row["uncached_native_readback"] and not row["full_material_definition_equivalence_verified"]
    assert len(app.oeditor.calls)==1 and prior==before


@pytest.mark.parametrize("change,message",[
    (lambda a:setattr(a.oeditor,"material",'"vacuum"'),"material assignment differs"),
    (lambda a:setattr(a.oeditor,"inside","true"),"Solve Inside differs"),
    (lambda a:setattr(a.oeditor,"object_id",18),"object identity differs"),
    (lambda a:setattr(a.oeditor,"solid",False),"missing, Boolean-consumed"),
    (lambda a:a.definition.__setitem__(-1,"0"),"conductivity differs"),
    (lambda a:a.definition.__setitem__(-1,"Freq"),"no longer a literal"),
])
def test_fresh_change_cannot_hide_behind_verified_build_or_wrapper_cache(change,message):
    app=App();prior=try_assign_literal(app,"solid",**contracts());change(app)
    with pytest.raises(ValueError,match=message):verify_reopened_assignments(fresh_project(app),[prior])
    assert len(app.oeditor.calls)==1


@pytest.mark.parametrize("change",[
    lambda r:r.update(verified=False),lambda r:r.update(solve_inside=True),
    lambda r:r.update(source_conductivity_s_per_m="0"),lambda r:r.update(native_definition_sha256="0"*64),
    lambda r:r.update(raw_solve_inside_readback="true"),
])
def test_tampered_build_receipt_fails_before_fresh_native_access(change):
    app=App();prior=try_assign_literal(app,"solid",**contracts());change(prior)
    with pytest.raises(ValueError):verify_reopened_assignments(None,[prior])


def test_unhandled_scope_and_duplicate_targets_are_explicit():
    values=contracts();values["source_material"]["domains"]["em"].pop("conductivity")
    skipped=try_assign_literal(None,"unused",**values)
    result=verify_reopened_assignments(None,[skipped])
    assert result["selected_count"]==0 and result["outside_scope_count"]==1 and not result["assignments"]
    app=App();prior=try_assign_literal(app,"solid",**contracts())
    with pytest.raises(ValueError,match="duplicated"):verify_reopened_assignments(None,[prior,prior])
