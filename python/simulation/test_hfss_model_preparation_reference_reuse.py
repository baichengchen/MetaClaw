"""Configured periodic-reference edits on fake native APIs; no native process."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_em as em
from simulation.adapters.hfss_construction import model_preparation_contract as contract
from simulation.test_hfss_model_preparation_contract import periodic,finite


PROOF={"native_registry_verified":True,"saved_boundary_source_values_verified":True,
       "setup_mesh_semantics_verified":True,"saved_report_expression_source_semantics_require_additional_readback":False}


class Modeler:
    def __init__(self,state):self.state=state;self.oeditor=self;self.model_units="mm"
    def __getitem__(self,name):
        row=self.state.bodies[name];bounds=row["bounds"]
        faces=[]
        if row["type"]=="solid":
            for axis in range(3):
                area=1
                for other in range(3):
                    if other!=axis:area*=bounds[other+3]-bounds[other]
                for side in range(2):
                    center=[(bounds[i]+bounds[i+3])/2 for i in range(3)];center[axis]=bounds[axis+3*side]
                    faces.append(SimpleNamespace(id=row["id"]*10+axis*2+side+1,area=area,center=center))
        return SimpleNamespace(name=name,bounding_box=list(bounds),faces=faces)
    def GetObjectsInGroup(self,group):
        kind={"Solids":"solid","Sheets":"sheet","Lines":"line","Unclassified":"unclassified"}[group]
        return [name for name,row in self.state.bodies.items() if row["type"]==kind]
    def GetModelUnits(self):return "mm"
    def GetObjectIDByName(self,name):return self.state.bodies[name]["id"]
    def GetObjectBoundingBox(self,name):return list(self.state.bodies[name]["bounds"])
    def GetObjectVolume(self,name):
        bounds=self.state.bodies[name]["bounds"]
        return (bounds[3]-bounds[0])*(bounds[4]-bounds[1])*(bounds[5]-bounds[2])
    def GetFaceIDs(self,name):return [face.id for face in self[name].faces] or [self.state.bodies[name]["id"]*10+1]
    def GetPropertyValue(self,tab,name,key):
        assert tab=="Geometry3DAttributeTab"
        row=self.state.bodies[name]
        return {"Model":row["model"],"Material":row["material"],"Solve Inside":True}[key]
    def GetProperties(self,tab,server):
        assert tab=="Geometry3DCmdTab"
        if self.state.fault=="history_missing":return ["Position"]
        return ["Position","XSize","YSize","ZSize"]
    def ChangeProperty(self,args):
        self.state.events.append(("ChangeProperty",deepcopy(args)))
        server=args[1][1][1];name=server.split(":")[0]
        changes=args[1][2][1:];position=changes[0]
        coordinates=[float(position[position.index(axis+":=")+1][:-2]) for axis in "XYZ"]
        size=[]
        for row in changes[1:]:size.append(float(row[-1][:-2]))
        if len(size)==2:size.append(0)
        self.state.bodies[name]["bounds"]=coordinates+[a+b for a,b in zip(coordinates,size)]
        if self.state.fault=="history_id":self.state.bodies[name]["id"]+=100
        if self.state.fault=="physical_changed":self.state.bodies["Screen1"]["bounds"][0]-=1
    def refresh_all_ids(self):self.state.events.append(("refresh",))


@pytest.fixture
def reference_state(tmp_path,monkeypatch):
    spec=periodic()
    spec["study"].update(minimum_passes=2,minimum_converged_passes=2,maximum_passes=12)
    target=contract.compile_model_spec(spec,source_path="C:/source/MODEL_SPEC.json")
    finite_canonical=contract.compile_model_spec(finite(),source_path="C:/source/FINITE.json")
    donor=next(row for row in contract.compile_control_contracts(target,finite_canonical) if row["control"]["kind"]=="periodic_empty")
    old_bounds=em.expected_region_bounds(donor)
    bodies={em.REGION_NAME:{"id":1,"type":"solid","bounds":old_bounds,"material":em.AIR_MATERIAL_NAME,"model":True}}
    for index,name in enumerate(("PrepFluxTop","PrepFluxBottom"),2):
        z=.5+donor["original_spec"]["ports"]["deembed_distance_mm"]/2
        if name.endswith("Bottom"):z=-z
        lx,ly=donor["original_spec"]["geometry"]["lx_mm"],donor["original_spec"]["geometry"]["ly_mm"]
        bodies[name]={"id":index,"type":"sheet","bounds":[-lx/2,-ly/2,z,lx/2,ly/2,z],"material":em.AIR_MATERIAL_NAME,"model":False}
    names=["Screen1","Screen2","Screen3"]
    for index,name in enumerate(names,4):
        bodies[name]={"id":index,"type":"solid","bounds":[-.1,-.1,-.5,.1,.1,.5],"material":"mh81_conductive_pla","model":True}
    state=SimpleNamespace(root=tmp_path,bodies=bodies,events=[],fault=None,target=target,donor=donor,names=names)
    modeler=Modeler(state)
    faces=em._select_region_faces(modeler[em.REGION_NAME],old_bounds)
    old=em.expected_em_plan(donor,geometry_records=[],physical_bounds_mm=None,region_faces=faces)
    fields_rows=[*old["native_field_definitions"],*old["native_physical_output_definitions"]["normalized_field_expressions"],
                 *old["native_physical_output_definitions"]["material_absorption_expressions"],*old["native_physical_output_definitions"]["independent_flux_expressions"]]
    state.field_names={row["name"] for row in fields_rows}|{"ComplexMag_E"}
    def record(method):
        def call(*args):
            state.events.append((method,deepcopy(args)))
            if state.fault==method:raise RuntimeError("native "+method+" failed")
        return call
    class Fields:
        def DoesNamedExpressionExists(self,name):return name in state.field_names
        def DeleteNamedExpr(self,name):record("DeleteNamedExpr")(name);state.field_names.remove(name)
        def AddNamedExpression(self,name,folder):
            record("AddNamedExpression")(name,folder)
            if state.fault!="missing_loss":state.field_names.add(name)
        def __getattr__(self,method):return record(method)
    mesh_objects={row["name"]:list(row["objects"]) for row in old["mesh"]}
    class Mesh:
        def GetOperationNames(self,kind):return list(mesh_objects)
        def EditLengthOp(self,name,args):
            # Actual t02/v242 leaves its old Air assignment intact here.
            record("EditLengthOp")(name,args)
        def ReassignOp(self,name,args):
            record("ReassignOp")(name,args)
            if state.fault!="reassign_ignored":mesh_objects[name]=list(args[args.index("Objects:=")+1])
            if state.fault=="reassign_extra":mesh_objects[name].append(em.REGION_NAME)
        def GetMeshOpAssignment(self,name):
            if state.fault=="mesh_ids":return [1]
            return [bodies[object_name]["id"] for object_name in mesh_objects[name]]
    fields,mesh=Fields(),Mesh()
    setup_names=[old["setup"]["name"],*[row["name"] for row in old["additional_adaptive_verification_setups"]]]
    class Sweep:
        name=em.SWEEP_NAME
        def __init__(self):self.props={**old["sweep"]["properties"],"SweepRanges":{"Subrange":[{"RangeStart":"999GHz"}]}}
        def update(self):record("sweep.update")(deepcopy(self.props));return state.fault!="sweep_false"
    sweep=Sweep()
    class Setup:
        def __init__(self,name):self.name=name
        def update(self,props):record("setup.update")(self.name,props);return state.fault!="setup_false"
        def get_sweep(self,name):return sweep if name==em.SWEEP_NAME else False
    setups={name:Setup(name) for name in setup_names}
    reports=[row["name"] for row in old["native_reports"]]
    app=SimpleNamespace(modeler=modeler,
        oproject=SimpleNamespace(GetName=lambda:"construction",GetPath=lambda:str(tmp_path)),
        odesign=SimpleNamespace(GetName=lambda:"Model",GetModule=lambda name:{"FieldsReporter":fields,"MeshSetup":mesh}[name]),
        oboundary=SimpleNamespace(EditLatticePair=record("EditLatticePair"),ReassignBoundary=record("ReassignBoundary"),EditFloquetPort=record("EditFloquetPort")),
        osolution=SimpleNamespace(EditSources=record("EditSources")),get_setup=lambda name:setups.get(name,False),
        ooutput_variable=SimpleNamespace(EditOutputVariable=record("EditOutputVariable")),
        oreportsetup=SimpleNamespace(GetAllReportNames=lambda:list(reports),DeleteTraces=record("DeleteTraces"),AddTraces=record("AddTraces")))
    class App:
        def __getattr__(self,name):return getattr(app,name)
        def __setitem__(self,name,value):record("set_variable")(name,value)
    state.app=App()
    state.source=tmp_path/"donor.aedt";state.source.write_text("IMMUTABLE DONOR")
    state.working=tmp_path/"construction.aedt";state.working.write_text("MUTABLE COPIED DONOR")
    receipt={"schema":"metaclaw.hfss_model_preparation_receipt/1","case_id":"CTRL_PERIODIC_EMPTY","analyze_calls":0,
        "accepted":True,"native_saved":True,"native_reopened":True,"native_closed_before_reopen":True,"reopened_project_closed":True,
        "retained_native_saved":True,"retained_native_reopen_verified":True,"retained_project_closed":True,
        "retained_project_path":str(state.source),"solved":False,"converged":False,"retained_em":deepcopy(PROOF),"construction_em":old}
    state.reference={"canonical":donor,"preparation_receipt":receipt}
    state.receipt=receipt;state.old=old;state.sweep=sweep;state.mesh=mesh_objects;state.reports=reports
    def readback(hfss,canonical,expected,*,project_path):
        assert hfss is state.app and canonical is donor and expected is old and Path(project_path)==state.working
        state.events.append(("readback_copied_reference",))
        if state.fault=="readback":raise ValueError("current copy EM differs")
        return deepcopy(PROOF)
    monkeypatch.setattr(em,"readback_em",readback)
    monkeypatch.setattr(em,"observe_floquet_configuration",lambda hfss:{"physical_basis_phase_qualification":False})
    return state


def reuse(state,**kwargs):
    return em.prepare_em(state.app,state.target,state.names,reuse_existing=True,reference=state.reference,**kwargs)


def test_reference_reuse_edits_inherited_entities_without_any_new_geometry_setup_port_or_report(reference_state):
    s=reference_state;before=deepcopy(s.reference);physical=deepcopy({name:s.bodies[name] for name in s.names})
    result=reuse(s)
    assert s.events[0]==("readback_copied_reference",) and s.reference==before
    assert {name:s.bodies[name] for name in s.names}==physical
    assert s.source.read_text()=="IMMUTABLE DONOR" and s.working.read_text()=="MUTABLE COPIED DONOR"
    assert result["native_created"] is False and result["saved_reopened_verified"] is False
    assert result["schema"]==em.SCHEMA and result["basis_phase_calibration_pending"] is True
    assert result["reference_reuse"]["final_saved_reopen_verification_required"] is True
    assert result["reference_reuse"]["physical_source_objects_unchanged"] is True
    assert {event[0] for event in s.events}>={"ChangeProperty","EditLatticePair","ReassignBoundary","EditFloquetPort","setup.update","sweep.update","EditLengthOp","ReassignOp"}
    assert not {event[0] for event in s.events}&{"create_box","create_rectangle","create_setup","AssignFloquetPort","CreateReport","save_project"}
    assert all(s.mesh[row["name"]]==s.names for row in result["mesh"])
    losses=result["native_physical_output_definitions"]["material_absorption_expressions"]
    assert [row["material_object"] for row in losses if "material_object" in row]==s.names
    deleted=[event[1][0] for event in s.events if event[0]=="DeleteNamedExpr"]
    assert deleted==["Prep_VolumeAbsorptionFraction","Prep_TotalMaterialAbsorption"]
    added=[event[1][0] for event in s.events if event[0]=="AddNamedExpression"]
    assert set(added)=={row["name"] for row in losses}
    assert not any(event[0] in ("DeleteTraces","AddTraces") for event in s.events)
    assert all(row["native_method"]=="EditFloquetPort" for row in result["sources"])
    assert all("Faces:=" not in row["arguments"] for row in result["sources"])


def test_changed_pitch_and_mode_roster_rebind_faces_fields_mesh_and_report_traces(reference_state):
    s=reference_state;spec=s.target["original_spec"]
    spec["geometry"]["lx_mm"]+=.4
    spec["modes_per_port"].extend([{"m":3,"n":0,"polarization":polarization,"cutoff_ghz":100.0,
        "propagating_at_85ghz":False} for polarization in ("TE","TM")])
    spec["retained_mode_count_per_port"]=len(spec["modes_per_port"])
    result=reuse(s)
    assert result["region"]["bounds_mm"][3]==spec["geometry"]["lx_mm"]/2
    assert len([event for event in s.events if event[0]=="DeleteTraces"])==4
    assert len([event for event in s.events if event[0]=="AddTraces"])==4
    assert any(event[0]=="EditOutputVariable" for event in s.events)
    assert any(event[0]=="set_variable" and event[1][0]=="Prep_IncidentE" for event in s.events)
    assert result["sources"][0]["mode_count"]==spec["retained_mode_count_per_port"]


def test_legacy_donor_does_not_fabricate_a_missing_retained_close_field(reference_state):
    s=reference_state;s.receipt.pop("retained_project_closed")
    assert reuse(s)["reference_reuse"]["donor_retained_close_explicitly_recorded"] is None


@pytest.mark.parametrize("fault",["missing_evidence","wrong_control","failed_receipt","false_close","unverified_em","analyzed","original_path","unknown_object","missing_stock","unknown_setup_roster","readback"])
def test_bad_donor_or_ambiguous_copy_refuses_before_any_mutation(reference_state,fault):
    s=reference_state
    if fault=="missing_evidence":s.reference.pop("preparation_receipt")
    elif fault=="wrong_control":s.reference["canonical"]=s.target
    elif fault=="failed_receipt":s.receipt["accepted"]=False
    elif fault=="false_close":s.receipt["retained_project_closed"]=False
    elif fault=="unverified_em":s.receipt["retained_em"]["saved_boundary_source_values_verified"]=False
    elif fault=="analyzed":s.receipt["analyze_calls"]=1
    elif fault=="original_path":s.receipt["retained_project_path"]=str(s.working)
    elif fault=="unknown_object":s.bodies["unexpected"]=deepcopy(s.bodies["Screen1"])
    elif fault=="missing_stock":s.bodies.pop("PrepFluxBottom")
    elif fault=="unknown_setup_roster":s.old["additional_adaptive_verification_setups"]=[{"name":"Other"}]
    else:s.fault=fault
    with pytest.raises(ValueError):reuse(s)
    assert not any(event[0]!="readback_copied_reference" for event in s.events)


@pytest.mark.parametrize("fault",["history_missing","history_id","physical_changed","setup_false","sweep_false","mesh_ids","missing_loss","EditFloquetPort","ReassignOp"])
def test_actual_edit_or_preservation_failure_is_retained_and_cannot_claim_reopen_success(reference_state,fault):
    s=reference_state;s.fault=fault
    with pytest.raises((ValueError,RuntimeError)) as failure:reuse(s)
    proof=failure.value.hfss_reference_reuse_diagnostic
    assert proof["accepted"] is False and proof["final_saved_reopen_verified"] is False and proof["analyze_calls"]==0
    assert proof["mutable_project_path"]==str(s.working)
    assert s.source.read_text()=="IMMUTABLE DONOR"


@pytest.mark.parametrize("selection",[None,0,1,"yes",{}])
def test_reference_selection_is_strict_boolean_before_any_native_access(selection):
    with pytest.raises(ValueError,match="Boolean"):em.prepare_em(object(),{},[],reuse_existing=selection)


def test_finite_reference_and_implicit_evidence_refuse_without_touching_native(reference_state):
    s=reference_state
    with pytest.raises(ValueError,match="periodic models only"):
        em.prepare_em(object(),{"model_kind":"finite_assembled_guard_scattering"},[],reuse_existing=True,reference=s.reference)
    with pytest.raises(ValueError,match="explicit reuse_existing"):
        em.prepare_em(object(),{},[],reference=s.reference)
    with pytest.raises(ValueError,match="complete existing report roster"):reuse(s,create_reports=False)
    assert not s.events


def test_no_cutoff_subranges_from_donor_leak_into_a_changed_target(reference_state):
    s=reference_state;s.target["original_spec"]["frequency"]["extra_samples_ghz"]=[]
    reuse(s)
    assert "SweepRanges" not in s.sweep.props


def test_mesh_selection_uses_separate_native_reassignment_and_retains_exact_measured_ids(reference_state):
    s=reference_state
    result=reuse(s)
    rows=[event for event in result["reference_reuse"]["events"] if event["native_api"]=="EditLengthOp+ReassignOp"]
    assert len(rows)==3
    for row in rows:
        assert row["previous_assignment_id_values"]==[s.bodies[em.REGION_NAME]["id"]]
        assert row["assignment_arguments"]==["Objects:=",s.names]
        assert row["native_assignment_ids"]==row["expected_assignment_ids"]==[s.bodies[name]["id"] for name in s.names]
        assert row["assignment_verified"] is True
    native_calls=[event[0] for event in s.events if event[0] in ("EditLengthOp","ReassignOp")]
    assert native_calls==["EditLengthOp","ReassignOp"]*3


@pytest.mark.parametrize("fault",["reassign_ignored","reassign_extra"])
def test_mesh_selection_failure_keeps_expected_and_actual_assignments_without_accepting_air_or_extras(reference_state,fault):
    s=reference_state;s.fault=fault
    with pytest.raises(ValueError,match="mesh selection differs") as failure:reuse(s)
    row=failure.value.hfss_reference_reuse_diagnostic["events"][-1]
    assert row["name"]=="LocalVolumeLevel0" and row["assignment_verified"] is False
    assert row["expected_assignment_ids"]==[s.bodies[name]["id"] for name in s.names]
    assert row["native_assignment_ids"]!=row["expected_assignment_ids"]
    assert s.bodies[em.REGION_NAME]["id"] in row["native_assignment_ids"]


def test_native_report_query_order_is_not_an_extra_geometry_or_physics_gate(reference_state):
    s=reference_state;s.reports.reverse()
    assert reuse(s)["reference_reuse"]["geometry_inventory_preserved"] is True


def test_incomplete_fresh_copy_readback_cannot_be_replaced_with_historical_donor_proof(reference_state,monkeypatch):
    s=reference_state
    monkeypatch.setattr(em,"readback_em",lambda *args,**kwargs:{key:value for key,value in PROOF.items()
        if key!="saved_report_expression_source_semantics_require_additional_readback"})
    with pytest.raises(ValueError,match="Current copied reference"):reuse(s)
    assert not s.events


@pytest.mark.parametrize("reuse_selected",[False,True])
def test_native_mode_cap_is_preserved_in_both_existing_and_reference_lowerings(reference_state,reuse_selected):
    from simulation.test_hfss_model_preparation_em import large_roster_spec
    s=reference_state
    options={"reuse_existing":True,"reference":s.reference} if reuse_selected else {}
    with pytest.raises(em.UnsupportedNativePreparation):em.prepare_em(object(),large_roster_spec(114),[],**options)
    assert not s.events
