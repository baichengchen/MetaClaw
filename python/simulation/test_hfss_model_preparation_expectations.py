"""Pure recovery expectations and current native identifier binding; no launch."""
from copy import deepcopy
import math
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_em as em
from simulation.test_hfss_model_preparation_em import periodic_spec, finite_spec


def specification(periodic=False):
    if periodic:
        spec=periodic_spec()
        spec["mesh"]={"local_screen_edge_maxima_mm":[.1,.05,.025]}
        spec["study"]["additional_adaptive_verification_frequencies_ghz"]=[77,85]
        return spec
    spec=finite_spec()
    spec["frequency"].update(optional_band_ghz=[77,85],optional_step_ghz=.1)
    spec["boundaries"]={"initial_air_padding_mm":5,"periodic":False,"padding_sensitivity_multiplier":1.5}
    spec["numerical_requirements"]={"screen_local_max_edge_ladder_mm":[.1,.05,.025]}
    spec["interior_field_sampling"].update(regions=[{
        "cartesian_bounds_mm":[[index,0,0],[index+1,1,1]],"grid_step_mm":[.1,.1,.1],
        "post_export_xy_mask":{"radius_mm":.5},"center_xy_mm":[index+.5,.5]}
        for index in range(4)],diagnostic_z_planes_mm=[0,2])
    return spec


def geometry_records():
    return [{"name":"bodyA","material":"mh81_conductive_pla","model":True,"solve_inside":True},
            {"name":"bodyB","material":"mh81_conductive_pla","model":True,"solve_inside":True},
            {"name":"pendingTPU","material":"mh81_pending_tpu_geometry_only","model":False,"solve_inside":False}]


FACES={"x_min":101,"x_max":102,"y_min":103,"y_max":104,"z_min":105,"z_max":106}


class Fields:
    def __init__(self):self.named={};self.stack=[]
    def DoesNamedExpressionExists(self,name):return name=="ComplexMag_E" or name in self.named
    def CalcStack(self,operation):
        assert operation=="clear"
        self.stack=[]
    def AddNamedExpression(self,name,category):self.named[name]=deepcopy(self.stack)
    def __getattr__(self,name):
        assert name in {"EnterQty","CalcOp","CopyNamedExprToStack","EnterScalarFunc","EnterVol","EnterSurf"}
        return lambda *args:self.stack.append([name,list(args)])


class Sink:
    def __init__(self):
        self.fields=Fields();self.variables={};self.objects=[];self.reports=[];self.output_variables=[]
        self.odesign=SimpleNamespace(GetModule=lambda name:self.fields)
        self.modeler=SimpleNamespace(create_box=self.box,create_rectangle=self.rectangle)
        self.ooutput_variable=SimpleNamespace(CreateOutputVariable=lambda *args:self.output_variables.append(deepcopy(args)))
        self.oreportsetup=SimpleNamespace(GetAllCategories=lambda *args:[],GetAllReportNames=lambda:[row[0] for row in self.reports],
                                         CreateReport=lambda *args:self.reports.append(deepcopy(args)))
    def __setitem__(self,name,value):self.variables[name]=value
    def box(self,lower,size,*,name,material):
        row=SimpleNamespace(name=name,kind="solid",bounds=list(lower)+[a+b for a,b in zip(lower,size)],is_model=True,material=material)
        self.objects.append(row)
        return row
    def rectangle(self,plane,lower,size,*,name,material):
        row=SimpleNamespace(name=name,kind="sheet",bounds=list(lower)+[lower[0]+size[0],lower[1]+size[1],lower[2]],is_model=True,material=material)
        self.objects.append(row)
        return row


@pytest.mark.parametrize("periodic",[False,True])
def test_native_emitters_consume_identical_pure_field_physics_and_report_plans(monkeypatch,periodic):
    spec=specification(periodic);unchanged=deepcopy(spec)
    records=geometry_records();flags={row["name"]:{key:row[key] for key in ("material","model","solve_inside")} for row in records}
    original_records=deepcopy(records)
    fields=em.field_definition_plan()
    physical=em.physical_output_plan(spec,flags,fields)
    reports=em.report_definition_plan(spec)
    assert records==original_records and spec==unchanged
    native=Sink()
    assert native.variables=={} and native.objects==[] and native.reports==[]
    monkeypatch.setattr(em,"_modeled_geometry_flags",lambda app,names:(deepcopy(flags),["bodyA","bodyB"]))
    assert em.prepare_field_definitions(native)==fields
    assert em.prepare_physical_output_definitions(native,spec,list(flags),fields)==physical
    assert native.variables==physical["variables"]
    for row in physical["normalized_field_expressions"]+physical["material_absorption_expressions"]+physical["independent_flux_expressions"]:
        assert native.fields.named[row["name"]]==row["operations"]
    assert [row.name for row in native.objects]==[row["name"] for row in physical["sampling_objects"]]
    assert all(row.is_model is False and row.material==em.AIR_MATERIAL_NAME for row in native.objects)
    emitted=em.prepare_reports(native,spec)
    for actual,expected in zip(emitted,reports):
        actual=deepcopy(actual)
        if not periodic:actual["native_quantity_enumeration"]=None
        assert actual==expected
    for call,row in zip(native.reports,reports):
        assert call==(row["name"],row["report_type"],"Data Table",f"{em.SETUP_NAME} : {em.SWEEP_NAME}",
                      row["context"],row["families"],["X Component:=","Freq","Y Component:=",row["expressions"]])


@pytest.mark.parametrize("periodic",[False,True])
def test_pure_expected_plan_does_not_claim_native_creation_or_execute_setters(monkeypatch,periodic):
    def forbidden(*args,**kwargs):raise AssertionError("Native constructor called from pure expectation compiler")
    for name in ("prepare_em","prepare_reports","prepare_field_definitions","prepare_physical_output_definitions","_named_expression"):
        monkeypatch.setattr(em,name,forbidden)
    spec=specification(periodic);records=geometry_records();source=deepcopy((spec,records))
    plan=em.expected_em_plan(spec,geometry_records=records,physical_bounds_mm=[0,0,0,4,3,2],region_faces=FACES)
    assert plan["native_created"] is False and plan["native_calls_performed"] is False
    assert plan["historical_construction_verified"] is False and plan["historical_transform_execution_verified"] is False
    assert plan["native_definition_mutated"] is False and plan["expectation_only"] is True
    assert (spec,records)==source
    assert all(row["objects"]==["bodyA","bodyB"] and row["inside_selection"] is True for row in plan["mesh"])
    absorption=plan["native_physical_output_definitions"]["material_absorption_expressions"]
    assert [row["material_object"] for row in absorption if "material_object" in row]==["bodyA","bodyB"]
    assert all("pendingTPU" not in repr(row) for row in absorption)
    assert set(em.expected_nonphysical_object_names(spec))=={em.REGION_NAME,*[row["name"] for row in plan["native_physical_output_definitions"]["sampling_objects"]]}
    if periodic:
        assert len(plan["native_reports"])==4 and len(plan["additional_adaptive_verification_setups"])==2
        assert plan["basis_phase_calibration_pending"] is True
    else:
        assert len(plan["native_reports"])==12 and plan["region"]["bounds_mm"]==[-5,-5,-5,9,8,7]
        assert all(row["context"][-2:]==["SourceContext:=",row["source_id"]] for row in plan["native_reports"])


def saved_binding_fixture(path,*,mesh="22, 11",losses=((0,"bodyA",11),(1,"bodyB",22))):
    rows=["$begin 'AnsoftProject'","$begin 'HFSSModel'","$begin 'MeshSetup'","$begin 'MeshOperations'",
          "$begin 'LocalVolumeLevel0'",f"Objects({mesh})","$end 'LocalVolumeLevel0'","$end 'MeshOperations'",
          "$end 'MeshSetup'","$begin 'FieldsReporter'","$begin 'FieldsCalculator'"]
    for index,name,object_id in losses:
        rows.extend(["$begin 'Named_Expression'",f"Name('Prep_MaterialAbsorption{index}')",
                     f"EnterVolume('{name}', {object_id})","Operation('VolumeValue')","Operation('Integrate')","$end 'Named_Expression'"])
    rows.extend(["$end 'FieldsCalculator'","$end 'FieldsReporter'","$end 'HFSSModel'","$end 'AnsoftProject'"])
    path.write_text("\n".join(rows)+"\n",encoding="utf-8")
    return SimpleNamespace(modeler=SimpleNamespace(oeditor=SimpleNamespace(GetObjectIDByName=lambda name:{"bodyA":11,"bodyB":22,"pendingTPU":33}[name])))


def test_read_only_native_order_and_loss_label_bindings_preserve_source_sets_without_history_claim(tmp_path):
    path=tmp_path/"saved.aedt";hfss=saved_binding_fixture(path)
    spec=specification();records=geometry_records()
    binding=em.observe_saved_em_bindings(hfss,spec,records,project_path=path)
    assert binding["mesh_object_order"]==["bodyB","bodyA"]
    assert binding["loss_object_order"]==["bodyA","bodyB"]
    assert binding["historical_import_order_claim"] is False and binding["native_definition_mutated"] is False
    plan=em.expected_em_plan(spec,geometry_records=records,physical_bounds_mm=[0,0,0,4,3,2],region_faces=FACES,definition_bindings=binding)
    assert all(row["objects"]==["bodyB","bodyA"] for row in plan["mesh"])
    assert [row["material_object"] for row in plan["native_physical_output_definitions"]["material_absorption_expressions"] if "material_object" in row]==["bodyA","bodyB"]


@pytest.mark.parametrize("mesh,losses",[
    ("22, 11, 33",((0,"bodyA",11),(1,"bodyB",22))),
    ("22, 22",((0,"bodyA",11),(1,"bodyB",22))),
    ("22, 11",((0,"bodyA",11),(1,"bodyA",11))),
    ("22, 11",((0,"bodyA",11),(2,"bodyB",22))),
    ("22, 11",((0,"bodyA",999),(1,"bodyB",22))),
    ("22, 11",((0,"bodyA",11),(1,"pendingTPU",33))),
])
def test_missing_extra_duplicate_or_wrong_material_native_identifier_bindings_refuse(tmp_path,mesh,losses):
    path=tmp_path/"saved.aedt";hfss=saved_binding_fixture(path,mesh=mesh,losses=losses)
    with pytest.raises(ValueError):
        em.observe_saved_em_bindings(hfss,specification(),geometry_records(),project_path=path)


def test_geometry_role_and_region_id_inputs_are_explicit_and_strict():
    spec=specification();records=geometry_records()
    records[0]["model"]="true"
    with pytest.raises(ValueError,match="explicit material/Model/SolveInside"):
        em.expected_em_plan(spec,geometry_records=records,physical_bounds_mm=[0,0,0,4,3,2],region_faces=FACES)
    faces={**FACES,"z_min":True}
    with pytest.raises(ValueError,match="unique freshly bound"):
        em.expected_em_plan(spec,geometry_records=geometry_records(),physical_bounds_mm=[0,0,0,4,3,2],region_faces=faces)


@pytest.mark.parametrize("native_id",[True,11.0,None,"11.0","0",-1])
def test_native_identifier_getters_cannot_coerce_bool_float_or_missing_ids(tmp_path,native_id):
    path=tmp_path/"saved.aedt";hfss=saved_binding_fixture(path)
    hfss.modeler.oeditor.GetObjectIDByName=lambda name:native_id
    with pytest.raises(ValueError,match="positive integer ID"):
        em.observe_saved_em_bindings(hfss,specification(),geometry_records(),project_path=path)


def test_region_face_observer_checks_current_centers_area_and_source_bounds():
    bounds=[-5,-6,-7,8,9,10];faces=[]
    for axis in range(3):
        for offset in (0,3):
            center=[(bounds[index]+bounds[index+3])/2 for index in range(3)]
            center[axis]=bounds[axis+offset]
            faces.append(SimpleNamespace(id=len(faces)+1,center=center,area=math.prod(bounds[index+3]-bounds[index] for index in range(3) if index!=axis)))
    region=SimpleNamespace(bounding_box=list(bounds),faces=faces)
    hfss=SimpleNamespace(modeler={em.REGION_NAME:region})
    assert em.observe_saved_region_faces(hfss,bounds)==dict(zip(FACES,range(1,7)))
    region.bounding_box[0]-=1
    with pytest.raises(ValueError,match="source-derived expected bounds"):
        em.observe_saved_region_faces(hfss,bounds)
