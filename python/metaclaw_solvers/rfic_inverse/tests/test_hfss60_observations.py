"""Synthetic native ROI controls; no HFSS session or scientific qualification."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import json
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import hfss60_observations as obs


def contract():
    return dict(schema=obs.SCHEMA,candidate_id="c",quantity="VolumeLossDensity",
        regions=[dict(id="P1",bounds_um=[0.,0.,0.,2.,3.,4.])])


def scene():
    return dict(candidate_id="c",domain=dict(bounds_um=[-10.]*3+[10.]*3),partition={})


def voltage_fixture():
    physical=scene();physical["numerical_geometry"]={"conductors":[{
        "object_id":"electrode","outer_um":[[0.,0.],[2.,0.],[2.,3.],[0.,3.]],
        "holes_um":[],"z_min_um":0.,"thickness_um":4.}]}
    nodes,weights=np.polynomial.legendre.leggauss(6)
    points=np.column_stack(((1.+.5*nodes)*1e-6,np.full(6,1.5e-6),np.full(6,2e-6)))
    ids=["v"+str(i) for i in range(6)]
    path={"object_id":"electrode","axis":"x","point_ids":list(ids),
        "vector_weights_m":np.column_stack((weights*.5e-6,np.zeros((6,2)))).tolist()}
    value={"schema":"metaclaw.rfic60-native-interior-voltage-paths/1","candidate_id":"c","paths":[path]}
    return physical,{"point_ids":ids,"points_m":points.tolist()},value


def test_original_interior_path_preserves_complex_voltage_sign_phase_and_single_rms_factor():
    physical,roster,value=voltage_fixture()
    assert obs.validate_voltage_paths(value,physical,roster)==value
    fields=np.zeros((2,3,7,3),complex);fields[...,1:,0]=2+3j
    result=obs.interior_voltage_drops(fields,roster["point_ids"],1,value["paths"])
    assert result.shape==(2,3,1)
    np.testing.assert_allclose(result,-(2+3j)*1e-6/np.sqrt(2),rtol=1e-14)


@pytest.mark.parametrize("mutation",["candidate","axis","weights","point","id","geometry","complex"])
def test_interior_paths_reject_drift_before_native_export(mutation):
    physical,roster,value=voltage_fixture();path=value["paths"][0]
    if mutation=="candidate":value["candidate_id"]="other"
    if mutation=="axis":path["axis"]=None
    if mutation=="weights":path["vector_weights_m"][0][0]*=2
    if mutation=="point":roster["points_m"][0][0]+=1e-9
    if mutation=="id":path["point_ids"][0]="missing"
    if mutation=="geometry":physical["numerical_geometry"]["conductors"][0]["thickness_um"]=5.
    if mutation=="complex":path["vector_weights_m"][0][0]=1j
    with pytest.raises(ValueError):obs.validate_voltage_paths(value,physical,roster)


def test_voltage_reducer_refuses_nonfinite_or_mismatched_native_fields():
    _,roster,value=voltage_fixture()
    with pytest.raises(ValueError):obs.interior_voltage_drops(np.zeros((5,3)),roster["point_ids"],0,value["paths"])
    with pytest.raises(ValueError):obs.interior_voltage_drops(np.full((6,3),np.nan),roster["point_ids"],0,value["paths"])


class Editor:
    def __init__(self):
        self.bodies={"physical_body":dict(model=True,bounds=[-5.]*3+[5.]*3)}
        self.force_model=False
    def GetModelUnits(self):return "um"
    def GetObjectsInGroup(self,group):
        assert group=="Solids";return list(self.bodies)
    def GetPropertyValue(self,tab,name,key):
        assert (tab,key)==("Geometry3DAttributeTab","Model")
        return "true" if self.bodies[name]["model"] else "false"
    def CreateBox(self,params,attrs):
        assert attrs[attrs.index("Flags:=")+1]=="NonModel#"
        name=attrs[attrs.index("Name:=")+1]
        low=[float(params[params.index(q+"Position:=")+1][:-2]) for q in "XYZ"]
        size=[float(params[params.index(q+"Size:=")+1][:-2]) for q in "XYZ"]
        self.bodies[name]=dict(model=self.force_model,bounds=low+(np.array(low)+size).tolist())
        return name
    def GetObjectBoundingBox(self,name):return self.bodies[name]["bounds"]


class Fields:
    def __init__(self,editor):self.editor=editor;self.loss=3.;self.volume_scale=1.;self.phase_delta=0.
    def CalcStack(self,op):assert op=="clear"
    def EnterScalar(self,value):assert value==1.;self.quantity="unity"
    def EnterQty(self,quantity):assert quantity=="VolumeLossDensity";self.quantity=quantity
    def EnterVol(self,name):self.name=name
    def CalcOp(self,op):assert op=="Integrate"
    def CalculatorWrite(self,path,solution,variation):
        assert solution==["Solution:=","physical60 : Physical60"]
        assert variation[:2]==["Freq:=","60000000000Hz"]
        if self.quantity=="unity":
            bounds=np.array(self.editor.bodies[self.name]["bounds"])
            value=np.prod((bounds[3:]-bounds[:3])*1e-6)*self.volume_scale
        else:value=self.loss+(self.phase_delta if variation[-1]=="90deg" else 0.)
        Path(path).write_text("synthetic native calculator output\n"+str(value)+"\n")


class Backend:
    @staticmethod
    def write_json_create_once(path,record):
        with Path(path).open("x") as stream:json.dump(record,stream)
    @staticmethod
    def read_regular_nonreparse_file(path,label):return Path(path),Path(path).read_bytes()


def setup(tmp_path):
    editor=Editor();fields=Fields(editor)
    app=SimpleNamespace(odesign=SimpleNamespace(SetActiveEditor=lambda _:editor,GetModule=lambda _:fields))
    return app,editor,fields


def prepare(app,tmp_path):
    return obs.prepare_regions(app,contract(),root=tmp_path,backend=Backend,checkpoint=lambda:None)[0]


def export(app,rows,tmp_path):
    return obs.export_case(app,rows,root=tmp_path,label="basis_0",solution="physical60 : Physical60",
        frequency=60e9,backend=Backend,checkpoint=lambda:None)


def test_native_geometry_and_unity_integral_are_independent_of_python_volume_and_keep_average_loss(tmp_path):
    app,editor,fields=setup(tmp_path);rows=prepare(app,tmp_path)
    assert editor.bodies[rows[0]["native_name"]]["model"] is False
    record,files=export(app,rows,tmp_path)
    assert record["regions"][0]["native_volume_m3"]==pytest.approx(24e-18)
    assert record["regions"][0]["time_average_loss_W"]==3.
    assert record["additional_peak_to_rms_scale_applied"] is False
    assert len(files)==4 and all(Path(p).is_file() for p in files)


@pytest.mark.parametrize("mutation,match",[("volume","unity integral"),("phase","display phase"),
    ("negative","negative"),("zero","returned zero"),("nan","single real numeric")])
def test_native_volume_or_loss_defects_are_not_promoted(tmp_path,mutation,match):
    app,editor,fields=setup(tmp_path);rows=prepare(app,tmp_path)
    if mutation=="volume":fields.volume_scale=1e18
    if mutation=="phase":fields.phase_delta=1.
    if mutation=="negative":fields.loss=-1.
    if mutation=="zero":fields.loss=0.
    if mutation=="nan":fields.loss=float("nan")
    with pytest.raises(ValueError,match=match):export(app,rows,tmp_path)


def test_roi_created_as_physical_body_refuses_before_scalar_observation(tmp_path):
    app,editor,_=setup(tmp_path);editor.force_model=True
    with pytest.raises(ValueError,match="physical model"):prepare(app,tmp_path)


def test_existing_roi_cannot_be_overwritten(tmp_path):
    app,_,_=setup(tmp_path);prepare(app,tmp_path)
    with pytest.raises(ValueError,match="already exists"):prepare(app,tmp_path)


@pytest.mark.parametrize("change",["candidate","quantity","outside","nonfinite","duplicate","complex"])
def test_closed_volume_contract_rejects_drift(change):
    value=contract()
    if change=="candidate":value["candidate_id"]="other"
    if change=="quantity":value["quantity"]="Mag_E"
    if change=="outside":value["regions"][0]["bounds_um"][0]=-20.
    if change=="nonfinite":value["regions"][0]["bounds_um"][0]=float("nan")
    if change=="duplicate":value["regions"].append(deepcopy(value["regions"][0]))
    if change=="complex":value["regions"][0]["bounds_um"][0]=1j
    with pytest.raises(ValueError):obs.validate(value,scene())


@pytest.mark.parametrize("fail",[False,True])
def test_all_native_source_cases_include_loss_observation_and_restore_on_failure(tmp_path,monkeypatch,fail):
    from metaclaw_solvers.rfic_inverse import hfss60_native as native
    from metaclaw_solvers.rfic_inverse.tests.test_hfss60_native import request,report,FakeHfss,FakeBackend
    simir=request();source=simir["metadata"]["canonical_design"]["request"]
    source["execution"]["volume_observations"]={"schema":obs.SCHEMA,"candidate_id":"synthetic_coupon",
        "quantity":"VolumeLossDensity","regions":[{"id":"P1","bounds_um":[1.1,.1,2.1,1.9,.9,2.9]}]}
    from metaclaw_solvers.rfic_inverse.hfss60 import build_hfss_request
    simir=native.build_native_request(build_hfss_request(source["scene"],**source["lowering_options"]),
        controls=source["execution"],resource_policy=source["resource_policy"])
    app=FakeHfss();calls=[]
    def prepare_fake(hfss,value,*,root,backend,checkpoint):
        path=root/"synthetic-volume-rois.yaml";backend.write_json_create_once(path,{"synthetic_only":True})
        return [{"id":"P1"}],str(path)
    def export_fake(hfss,regions,*,root,label,**kwargs):
        calls.append((label,deepcopy(hfss.assignment)))
        if fail:raise ValueError("synthetic native loss failure")
        record={"synthetic_only":True,"case":label};path=root/(label+"-fake-volume.yaml")
        kwargs["backend"].write_json_create_once(path,record)
        return record,[str(path)]
    monkeypatch.setattr(obs,"prepare_regions",prepare_fake)
    monkeypatch.setattr(obs,"export_case",export_fake)
    args=SimpleNamespace(checkpoint_dir=tmp_path/"checkpoints")
    if fail:
        with pytest.raises(ValueError,match="synthetic native loss failure"):
            native.export_results(app,simir,report=report(),output_dir=tmp_path,args=args,backend=FakeBackend())
    else:
        result=native.export_results(app,simir,report=report(),output_dir=tmp_path,args=args,backend=FakeBackend())
        assert len(calls)==15 and len(result["native_volume_observations"]["cases"])==15
        assert sum("coherent" in name for name,_ in calls)==5
        assert calls[0][1]!=calls[1][1]!=calls[2][1]
    for name, original in app.original.items():
        restored=app.assignment[name]
        assert float(restored[0][:-1])==pytest.approx(float(original[0][:-1]),rel=1e-12)
        assert float(restored[1][:-3])==pytest.approx(float(original[1][:-3]),abs=1e-12)
    assert app.post_processing is False


def test_exact_native_port_voltage_uses_tangent_orientation_and_preserves_complex_phase(tmp_path):
    from metaclaw_solvers.rfic_inverse.tests.test_hfss60_native import FakeHfss,FakeBackend,request
    app=FakeHfss();physical=request()['metadata']['canonical_design']['request']['scene']
    rows,files=obs.prepare_port_lines(app,physical,root=tmp_path,solution='physical60 : Physical60',
        frequency=60e9,backend=FakeBackend(),checkpoint=lambda:None)
    record,outputs=obs.export_port_voltages(app,rows,root=tmp_path,label='basis_0',
        solution='physical60 : Physical60',frequency=60e9,backend=FakeBackend(),checkpoint=lambda:None)
    np.testing.assert_allclose(record['canonical_voltage_rms']['real'],-np.sqrt(2))
    np.testing.assert_allclose(record['canonical_voltage_rms']['imag'],-3/np.sqrt(2))
    assert len(files)==7 and len(outputs)==5
    assert record['independent_terminal_current_verified'] is False


@pytest.mark.parametrize('defect',['physical','reversed'])
def test_port_diagnostic_rejects_native_model_flag_or_signed_tangent_drift(tmp_path,defect):
    from metaclaw_solvers.rfic_inverse.tests.test_hfss60_native import FakeHfss,FakeBackend,request
    app=FakeHfss();physical=request()['metadata']['canonical_design']['request']['scene']
    if defect=='physical':app.line_editor.force_model=True
    else:app.line_editor.tangent_sign=-1.
    with pytest.raises(ValueError):obs.prepare_port_lines(app,physical,root=tmp_path,
        solution='physical60 : Physical60',frequency=60e9,backend=FakeBackend(),checkpoint=lambda:None)
