"""Fake solved/unsolved fresh-reopen export lifecycles; no native launch."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_modal_exports as modal
from simulation.adapters.hfss_construction import model_preparation_em as em
from simulation.adapters.hfss_construction import model_preparation_geometry as geometry
from simulation.test_hfss_model_preparation_contract import periodic,compile_spec


class Native:
    def __init__(self,callback):self.callback=callback;self.objectID=id(self)
    def __Invoke__(self,name,args):return self.callback(name,args)
    def __getattr__(self,name):return lambda *args:self.__Invoke__(name,args)


@pytest.fixture
def prepared(tmp_path,monkeypatch):
    canonical=compile_spec(periodic());asset=canonical["geometry_assets"][0]
    source=tmp_path/"model.aedt"
    source.write_text("$begin 'AnsoftProject'\n$begin 'HFSSModel'\nName='Model'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n")
    bounds=asset["expected_bounds_mm"]
    body={"object_name":"screen","object_id":10,"object_type":"solid","bounds_mm":deepcopy(bounds),"volume_mm3":5.,
          "material":"mh81_conductive_pla","model":True,"solve_inside":True,"face_count":4,"face_id_roster_retained":False}
    components=[]
    for index in range(3):
        low=deepcopy(bounds[0]);high=deepcopy(bounds[1]);width=(high[0]-low[0])/3
        low[0]+=index*width;high[0]=bounds[0][0]+(index+1)*width
        components.append({"object_type":"solid","bounds_mm":[low,high],"volume_mm3":5/3})
    materials={role:{"native_name":"mh81_"+role,"wrapper_cache_used":False,"readiness":"declared_assumption","physical_values_asserted":True,
        "properties":{native:str(props.get(key,props.get("loss_tangent"))) for key,native in geometry._PROPERTIES.items()}}
        for role,props in canonical["materials"].items()}
    inventory={"screen":"solid","PreparationAir":"solid","PrepFluxTop":"sheet","PrepFluxBottom":"sheet"}
    observed={"schema":geometry.SCHEMA,"units":"mm","analyze_calls":0,"native_inventory":inventory,"material_readback":materials,
        "assets":[{"asset_id":asset["asset_id"],"objects":[body],"connected_solid_count":3,"volume_mm3":5.,"bounds_mm":deepcopy(bounds),
          "component_probes":[{"components":components,"component_count":3,"cleanup_verified":True,"originals_modified":False}]}]}
    mapping={"assets":[{"asset_id":asset["asset_id"],"object_names":["screen"],"material_role":"conductive_pla",
        "transform_matrix4x4":deepcopy(asset["transform_matrix4x4"]),"applied_transform_count":1,"native_transform_trace":[]}]}
    receipt={"schema":"metaclaw.hfss_model_preparation_receipt/1","accepted":True,"case_id":canonical["model_id"],"native_reopened":False,
        "retained_native_reopen_verified":True,"retained_project_path":str(source),"retained_geometry":observed,
        "construction_geometry":{"asset_mapping":mapping},"construction_em":{"boundaries":[{"name":"Periodic_X","faces":[1,2]},
        {"name":"Periodic_Y","faces":[3,4]}],"sources":[{"name":"P1","face_id":5},{"name":"P2","face_id":6}]},
        "analyze_calls":0,"solved":False,"qualified":False,"authorizations":deepcopy(modal.AUTHORIZATIONS),"full_contract_verified":False}
    state=SimpleNamespace(canonical=canonical,receipt=receipt,source=source,output=tmp_path/"export/columns.json",projects=["unrelated"],
        events=[],queries=0,observations=0,body=deepcopy(body),materials=deepcopy(materials),mode_count=len(canonical["original_spec"]["modes_per_port"]),
        saved_modes=deepcopy(canonical["original_spec"]["modes_per_port"]),design="Model",mutation=None,solutions=["Pilot81:Band77_85"],
        assignment={"Periodic_X":[1,2],"Periodic_Y":[3,4],"P1":[5],"P2":[6]},matrix_data=1,close_fail=False)
    def desktop_call(name,args):
        state.events.append(name)
        if name=="GetProjectList":return list(state.projects)
        if name=="OpenProject":state.projects.append(Path(args[0]).stem);return None
        if name=="CloseProject":
            if state.close_fail:raise RuntimeError("owned close failed")
            state.projects.remove(args[0]);return None
        raise AssertionError(name)
    desktop=SimpleNamespace(odesktop=Native(desktop_call),aedt_process_id=47,port=5020)
    def editor_call(name,args):
        if name=="GetObjectsInGroup":return [name for name,kind in inventory.items() if {"Solids":"solid","Sheets":"sheet","Lines":"line","Unclassified":"unclassified"}[args[0]]==kind]
        if name=="GetObjectBoundingBox":return sum(state.body["bounds_mm"],[])
        if name=="GetObjectIDByName":return state.body["object_id"]
        if name=="GetObjectVolume":return state.body["volume_mm3"]
        if name=="GetFaceIDs":return [101,102,103,104]
        if name=="GetPropertyValue":return {"Model":state.body["model"],"Material":'"'+state.body["material"]+'"',"Solve Inside":state.body["solve_inside"]}[args[2]]
        raise AssertionError(name)
    def port_call(name,args):
        if name=="GetPropNames":return ["Num Modes","Deembed","Deembed Dist"]
        if name=="GetPropValue":return {"Num Modes":str(state.mode_count),"Deembed":True,
            "Deembed Dist":str(canonical["original_spec"]["ports"]["deembed_distance_mm"])+"mm"}[args[0]]
        raise AssertionError(name)
    port=Native(port_call);exc=Native(lambda name,args:port if name=="GetChildObject" else None)
    design=Native(lambda name,args:state.design if name=="GetName" else exc if name=="GetChildObject" else None)
    project=Native(lambda name,args:str(state.source.parent) if name=="GetPath" else state.source.stem if name=="GetName" else None)
    boundary=Native(lambda name,args:list(state.assignment[args[0]]) if name=="GetBoundaryAssignment" else None)
    def solution_call(name,args):
        if name=="GetValidISolutionList":assert args==(False,);return list(state.solutions)
        if name=="HasMatrixData":assert args==("Pilot81:Band77_85","");return state.matrix_data
        raise AssertionError(name)
    solution=Native(solution_call)
    def query(**kwargs):
        state.queries+=1
        if state.mutation=="native_mode_edit":boundary.EditFloquetPort("P1",[])
        if state.mutation=="navigation_switch":project.SetActiveDesign("DifferentModel")
        if state.mutation=="swallowed_material_edit":
            try:Native(editor_call).ChangeProperty([])
            except modal.ModalExportMutationRejected:pass
        if state.mutation=="geometry_drift":state.body["bounds_mm"][0][0]+=.1
        if state.mutation=="material_drift":state.materials["conductive_pla"]["properties"]["conductivity"]="0"
        if state.mutation=="saved_mode_drift":state.saved_modes[0]["m"]=1
        if state.mutation=="source_file_drift":source.write_text(source.read_text()+"\n")
        if state.mutation=="query_failure":raise RuntimeError("native data query failed")
        if state.mutation=="no_native_data":return None
        selected=kwargs["expressions"]
        assert kwargs["primary_sweep_variable"]=="Freq" and kwargs["report_category"]=="Modal Solution Data"
        return SimpleNamespace(primary_sweep="Freq",expressions=list(selected),units_sweeps={"Freq":"GHz"},primary_sweep_values=[77.,85.],
            data_real=lambda expression:[.2,.3],data_imag=lambda expression:[-.01,-.02])
    editor=Native(editor_call);fields=Native(lambda name,args:None);manager=Native(lambda name,args:None)
    app=SimpleNamespace(desktop_class=desktop,oproject=project,odesign=design,oboundary=boundary,osolution=solution,
                        oeditor=editor,oanalysis=Native(lambda name,args:None),oreportsetup=Native(lambda name,args:None),
                        ooutput_variable=Native(lambda name,args:None),ofieldsreporter=fields,omaterial_manager=manager,
                        materials=SimpleNamespace(omaterial_manager=manager),modeler=SimpleNamespace(oeditor=editor),
                        post=SimpleNamespace(get_solution_data=query,oeditor=editor,ofieldsreporter=fields))
    def factory(**kwargs):
        assert kwargs["new_desktop"] is False and kwargs["project"]==str(state.source.resolve()) and kwargs["design"]=="Model"
        assert kwargs["port"]==5020 and kwargs["aedt_process_id"]==47
        return app
    identity={"pid":47,"creation_time":1.,"executable":"owned.exe","version":"2024.2","transport":"gRPC"}
    monkeypatch.setattr(modal,"_owned_desktop",lambda desktop,lease:deepcopy(identity))
    monkeypatch.setattr(modal,"_owned",lambda app,lease:deepcopy(identity))
    monkeypatch.setattr(modal,"_wrapper_class",lambda:Native)
    monkeypatch.setattr(modal,"readback_materials",lambda app,canonical:deepcopy(state.materials))
    def saved_definition_readback(app,value,construction,*,project_path):
        state.observations+=1
        assert project_path==state.source
        modal.require(state.saved_modes==canonical["original_spec"]["modes_per_port"],"saved physical modes differ from canonical")
        return {"native_registry_verified":True,"saved_boundary_source_values_verified":True,"basis_phase_qualification":False,
                "physical_mode_rows":deepcopy(state.saved_modes)}
    # The exact saved-field parser and roster semantics have their own EM
    # regressions. This fixture exercises the real solved-export wrapper's
    # fresh face/count/deembed getters, binding and transaction orchestration.
    monkeypatch.setattr(em,"_readback_em_definitions",saved_definition_readback)
    state.desktop=desktop;state.app=app;state.factory=factory
    return state


def run(state):
    return modal.export_prepared_multimode_columns(state.canonical,state.receipt,state.source,state.output,
        desktop=state.desktop,hfss_factory=state.factory,owned_session={"pid":47})


def test_existing_solved_state_exports_after_fresh_open_without_requiring_global_basis_qualification(prepared):
    result=run(prepared);payload=json.loads(prepared.output.read_text())
    assert result["accepted"] is True and result["campaign_binding_verified"] is True
    assert result["native_project_opened"] is result["native_project_closed"] is True
    assert prepared.projects==["unrelated"] and prepared.events.count("OpenProject")==prepared.events.count("CloseProject")==1
    assert prepared.observations==2 and prepared.queries>0
    assert result["saved_definition_file_unchanged"] is True and result["native_to_global_basis_qualified"] is False
    assert payload["schema"]=="metaclaw.hfss.multimode-columns/1" and payload["native_to_global_basis_transform"] is None
    assert payload["native_definition_observation"]["before"]["definitions"]["existing_solutions_allowed"] is True
    assert payload["native_definition_observation"]["accepted"] is True
    assert result["analyze_calls"]==0 and result["solve_performed"] is result["qualified"] is False


def test_unsolved_prepared_control_retains_before_after_no_data_observation_and_closes_only_opened_project(prepared):
    prepared.solutions=[];prepared.matrix_data=0
    with pytest.raises(modal.NativeModalSolutionUnavailable) as failure:run(prepared)
    proof=failure.value.modal_export_observation
    assert proof["native_solution_observation"]["native_existing_solutions"]==[] and proof["native_project_closed"] is True
    assert proof["native_solution_observation"]["matrix_data_exists"] is False
    assert proof["before"]==proof["after"] and proof["accepted"] is False
    assert prepared.projects==["unrelated"] and prepared.queries==0 and not prepared.output.exists()


def test_independently_reopened_working_project_can_be_used_without_rewriting_retained_provenance(prepared):
    retained=prepared.source;retained_bytes=retained.read_bytes();working=retained.parent/"working/model.aedt"
    working.parent.mkdir();working.write_bytes(retained_bytes)
    prepared.receipt.update(native_reopened=True,project_path=str(working),reopened_geometry=deepcopy(prepared.receipt["retained_geometry"]))
    original_receipt=deepcopy(prepared.receipt);prepared.source=working
    result=run(prepared)
    assert result["before"]["geometry"]["project_path"]==str(working.resolve())
    assert result["before"]["geometry"]["final_location_reopen_used"] is False
    assert prepared.receipt==original_receipt and retained.read_bytes()==retained_bytes


@pytest.mark.parametrize("names,has_matrix",[(["Pilot81 : Band77_85"],1),(["Pilot81:Band77_85"],1),
    (["Pilot81 : OtherSweep"],1),(["Pilot 81 : Band77_85"],1),(["Pilot81 : Band77_85"],0),
    (["Pilot81:Band77_85","Pilot81 : Band77_85"],1),(["Pilot81:Band77_85"],None)])
def test_documented_native_selector_and_actual_matrix_data_are_both_required(prepared,names,has_matrix):
    prepared.solutions=names;prepared.matrix_data=has_matrix
    supported=len(names)==1 and names[0] in ("Pilot81 : Band77_85","Pilot81:Band77_85") and has_matrix==1
    if supported:
        assert run(prepared)["native_solution_observation"]["matrix_data_exists"] is True
    else:
        with pytest.raises((ValueError,modal.NativeModalSolutionUnavailable)):run(prepared)
        assert prepared.queries==0 and not prepared.output.exists()


def test_native_solution_label_without_numeric_data_is_still_a_closed_no_data_observation(prepared):
    prepared.mutation="no_native_data"
    with pytest.raises(modal.NativeModalSolutionUnavailable) as failure:run(prepared)
    proof=failure.value.modal_export_observation
    assert prepared.queries==1 and proof["before"]==proof["after"] and proof["native_project_closed"] is True
    assert not prepared.output.exists()


@pytest.mark.parametrize("fault",["case_id","source_path","canonical_material","canonical_modes","historical_geometry"])
def test_preparation_provenance_drift_refuses_before_project_open(prepared,fault):
    if fault=="case_id":prepared.receipt["case_id"]="another_same_shaped_case"
    elif fault=="source_path":
        other=prepared.source.with_name("same-numbered.aedt");other.write_bytes(prepared.source.read_bytes());prepared.source=other
    elif fault=="canonical_material":prepared.canonical["original_spec"]["materials"]["conductive_pla"]["conductivity_s_m"]=0
    elif fault=="canonical_modes":prepared.canonical["original_spec"]["modes_per_port"][0]["m"]=1
    else:prepared.receipt["retained_geometry"]["assets"][0]["volume_mm3"]=6
    with pytest.raises((ValueError,RuntimeError)):run(prepared)
    assert prepared.events==[] and prepared.queries==0 and prepared.projects==["unrelated"]


def test_open_that_raises_after_creating_its_project_is_cleaned_up_without_touching_existing_project(prepared):
    original=prepared.desktop.odesktop.callback
    def partial_open(name,args):
        result=original(name,args)
        if name=="OpenProject":raise RuntimeError("open failed after project registration")
        return result
    prepared.desktop.odesktop.callback=partial_open
    with pytest.raises(RuntimeError,match="project registration") as failure:run(prepared)
    assert prepared.projects==["unrelated"] and prepared.queries==0
    assert failure.value.modal_export_observation["native_project_closed"] is True


@pytest.mark.parametrize("fault",["same_named_loaded_source","wrong_model","wrong_material","wrong_mode","wrong_face","wrong_saved_mode"])
def test_wrong_model_material_or_mode_refuses_before_native_data_query(prepared,fault):
    if fault=="same_named_loaded_source":prepared.projects.append("model")
    elif fault=="wrong_model":prepared.design="DifferentModel"
    elif fault=="wrong_material":prepared.body["material"]="pec"
    elif fault=="wrong_mode":prepared.mode_count+=2
    elif fault=="wrong_face":prepared.assignment["P1"]=[999]
    else:prepared.saved_modes[0]["m"]=1
    with pytest.raises((ValueError,RuntimeError)):run(prepared)
    assert prepared.queries==0 and not prepared.output.exists()
    assert prepared.events.count("OpenProject")== (0 if fault=="same_named_loaded_source" else 1)
    assert prepared.events.count("CloseProject")== (0 if fault=="same_named_loaded_source" else 1)


@pytest.mark.parametrize("fault",["native_mode_edit","navigation_switch","swallowed_material_edit","geometry_drift","material_drift","saved_mode_drift","source_file_drift","query_failure"])
def test_mutations_and_postquery_current_vs_saved_drift_never_emit_bound_output(prepared,fault):
    prepared.mutation=fault
    with pytest.raises(BaseException) as failure:run(prepared)
    proof=failure.value.modal_export_observation
    assert proof["accepted"] is False and proof["native_project_closed"] is True
    assert prepared.projects==["unrelated"] and not prepared.output.exists()
    if fault in ("native_mode_edit","navigation_switch","swallowed_material_edit"):
        assert proof["native_call_trace"]["blocked_native_mutations"]


def test_close_failure_preserves_original_query_error_and_never_closes_another_project(prepared):
    prepared.mutation="query_failure";prepared.close_fail=True
    with pytest.raises(ExceptionGroup) as failure:run(prepared)
    assert "native data query failed" in str(failure.value.exceptions[0])
    assert "owned close failed" in str(failure.value.exceptions[1])
    assert prepared.projects==["unrelated","model"] and prepared.events.count("CloseProject")==1
    assert failure.value.modal_export_observation["native_project_closed"] is False


@pytest.mark.parametrize("method",["Analyze","GenerateMesh","Save","SaveAs","ChangeProperty","EditFloquetPort","AssignMaterial","Delete","OpenProject","CloseProject","SetActiveDesign"])
def test_readonly_native_fence_rejects_definition_writes_and_unscoped_lifecycle(method):
    forwarded=[];native=Native(lambda name,args:forwarded.append(name));fence=modal.ReadOnlyNativeFence()
    original=Native.__Invoke__
    with fence.installed(Native):
        with pytest.raises(modal.ModalExportMutationRejected):getattr(native,method)()
        native.GetProjectList()
    assert Native.__Invoke__ is original and forwarded==["GetProjectList"] and fence.blocked==[method]


def test_project_design_editor_navigation_is_permitted_only_during_explicit_fresh_wrapper_binding():
    forwarded=[];native=Native(lambda name,args:forwarded.append(name));fence=modal.ReadOnlyNativeFence()
    with fence.installed(Native):
        with fence.wrapper_binding():native.SetActiveDesign("Model");native.SetActiveEditor("3D Modeler")
        with pytest.raises(modal.ModalExportMutationRejected):native.SetActiveDesign("DifferentModel")
    assert forwarded==["SetActiveDesign","SetActiveEditor"] and fence.blocked==["SetActiveDesign"]


def test_real_pinned_lazy_editor_getter_and_all_consumed_handles_initialize_before_observation(prepared,monkeypatch):
    # Execute the installed official getter against a fake native design. Its
    # first access really calls SetActiveEditor; subsequent accesses are cached.
    sdk=pytest.importorskip("ansys.aedt.core.application.aedt_objects")
    base=prepared.app;selected=[]
    native_design=Native(lambda name,args:selected.append(args[0]) or base.oeditor if name=="SetActiveEditor" else None)
    engine=SimpleNamespace(_oeditor=None,_odesign=native_design,design_type="HFSS")
    class LazyModeler:
        @property
        def oeditor(self):return sdk.AedtObjects.oeditor.fget(engine)
    class LazyApp:
        def __init__(self):self.cache={};self.initialized=[]
        def __getattr__(self,name):
            if name not in self.cache:
                self.initialized.append(name)
                if name=="modeler":value=LazyModeler()
                elif name=="oeditor":value=self.modeler.oeditor
                elif name=="post":
                    # PostProcessor3D consumes these lazily at construction.
                    self.osolution;self.oreportsetup;self.ofieldsreporter
                    value=base.post
                elif name=="materials":self.omaterial_manager;value=base.materials
                else:value=getattr(base,name)
                self.cache[name]=value
            return self.cache[name]
    app=LazyApp();prepared.factory=lambda **kwargs:app
    original_observe=modal._observe
    def observe(*args,**kwargs):
        assert all(name in app.cache for name in ("post","materials","osolution","oanalysis","oboundary","ooutput_variable",
                                                   "ofieldsreporter","oreportsetup","omaterial_manager","oeditor"))
        return original_observe(*args,**kwargs)
    monkeypatch.setattr(modal,"_observe",observe)
    result=run(prepared)
    assert result["accepted"] is True and selected==["3D Modeler"]
    assert app.initialized.count("post")==app.initialized.count("materials")==1
    assert result["native_call_trace"]["blocked_native_mutations"]==[]
    assert result["native_handle_initialization"]["navigation_allowed_after_initialization"] is False


@pytest.mark.parametrize("method,target",[("SetActiveProject","other"),("SetActiveDesign","other"),("SetActiveEditor","other")])
def test_binding_navigation_is_limited_to_exact_source_project_model_and_3d_editor(method,target):
    forwarded=[];native=Native(lambda name,args:forwarded.append(name));fence=modal.ReadOnlyNativeFence("model")
    with fence.installed(Native):
        with fence.wrapper_binding():
            with pytest.raises(modal.ModalExportMutationRejected):getattr(native,method)(target)
    assert forwarded==[] and fence.blocked==[method]
