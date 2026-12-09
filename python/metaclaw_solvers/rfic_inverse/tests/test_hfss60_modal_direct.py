from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import hfss60_modal_native as m
from metaclaw_solvers.rfic_inverse import hfss60_native as native
from simulation.adapters.hfss_construction import modal_calibration_ports as ports


def controls():
    start=datetime(2000,1,1,tzinfo=timezone.utc);v=m.minimal_controls(start,measured=True)
    v['retained_export']={'action':'reopen_existing_solution_only','source_run_root':'original',
      'diagnostic':'modal06_direct_points_v1','allocation':{'schema':'metaclaw.rfic60-retained-export-allocation/1',
      'purpose':'retained_export_only','issued_at_utc':start.isoformat(),
      'deadline_utc':(start+timedelta(seconds=2200)).isoformat(),'wall_seconds':2200,'maximum_export_bytes':128*2**20}}
    return v


@pytest.mark.parametrize('raw', [[],['1','2'],['NaN'],['inf'],['1A/m'],[1.],True,['1+2i']])
def test_direct_raw_return_refuses_unsupported_grammar(raw):
    with pytest.raises(ValueError):m.direct_scalar(raw)


def test_direct_signed_scalar_is_not_magnitude_or_rms():
    assert m.direct_scalar([' -1.2345678901234567e-3 '])==-1.2345678901234567e-3
    assert math.copysign(1.,m.direct_scalar(['-0']))==-1


def test_fixed_point_explicit_unit_binding_and_wrong_coordinate():
    p=np.array([.002,.003,.0001])
    assert m.direct_point_position({'Position':['2mm','3000um','0.0001m']},p)['coordinates_m']==p.tolist()
    assert m.direct_point_position({'PointX':'2mm','PointY':'3mm','PointZ':'0.1mm'},p)['coordinates_m']==p.tolist()
    with pytest.raises(ValueError):m.direct_point_position({'Position':['2','3','0.1']},p)
    with pytest.raises(ValueError):m.direct_point_position({'Position':['2mm','3mm','0.11mm']},p)
    with pytest.raises(ValueError):m.direct_point_position({'unrecognized':'2mm,3mm,0.1mm'},p)


@pytest.mark.parametrize('mutation',[('wall_seconds',2400),('wall_seconds',True),('maximum_export_bytes',256*2**20)])
def test_direct_allocation_is_separate_and_closed(mutation):
    v=controls();assert m.validate_controls(v)==v
    assert native.operational_allocation(v)['wall_seconds']==2200 and v['budget']['wall_seconds']==4200
    v['retained_export']['allocation'][mutation[0]]=mutation[1]
    with pytest.raises(ValueError):m.validate_controls(v)


def test_direct_owned_guard_enforces_admission_export_reserve_and_no_solve(tmp_path):
    v=controls();start=datetime(2000,1,1,tzinfo=timezone.utc);clock=[0.]
    watch=SimpleNamespace(is_set=lambda:False);root=tmp_path/'case-A';root.with_name('case-A-watchdog').mkdir()
    guard=m.PhaseCancellation(watch,start+timedelta(seconds=2200),root,controls=v,
        utcnow=lambda:start+timedelta(seconds=clock[0]),monotonic=lambda:clock[0])
    assert guard.cutoffs=={'admission':1800,'export':2000,'cleanup':2200}
    clock[0]=1700;guard.observe_phase({'source':'native','phase':'native_start'})
    clock[0]=1899;assert not guard.is_set()
    clock[0]=1900;assert guard.is_set()  # 200 s local phase cap, before absolute +2000.


def test_direct_recovery_refuses_any_analysis_phase(tmp_path):
    v=controls();start=datetime(2000,1,1,tzinfo=timezone.utc);root=tmp_path/'case-A'
    root.with_name('case-A-watchdog').mkdir()
    guard=m.PhaseCancellation(SimpleNamespace(is_set=lambda:False),start+timedelta(seconds=2200),root,
        controls=v,utcnow=lambda:start,monotonic=lambda:0.)
    guard.observe_phase({'source':'native','phase':'native_solve'})
    assert guard.is_set() and 'forbidden' in guard.failure['message']


def test_actual_original_direct_recovery_before_any_license():
    import os
    from metaclaw_core import yaml_io
    from simulation.adapters.hfss_construction import data_protocol
    path=os.environ.get('MODAL06_ORIGINAL_RUN')
    if not path:pytest.skip('Actual retained consumer requires an explicit immutable evidence root')
    root=Path(path);original=yaml_io.read_yaml(root/'bound-runtime/hfss/simir_input.yaml')
    report=yaml_io.read_yaml(root/'evidence/hfss-run-report.yaml')
    saved=yaml_io.read_yaml(root/'evidence/post-solve-project-preservation.yaml')
    value=deepcopy(original);request=value['metadata']['canonical_design']['request']
    request['execution']['retained_export']=controls()['retained_export']
    request['execution']['retained_export']['source_run_root']=str(root)
    value['metadata']['canonical_design']['request_sha256']=data_protocol.canonical_sha256(request)
    m.validate_input(value);native._validate_recovery_proofs(value,original,report,saved)
    members=native.recovery_support(value)
    assert sum(p.stat().st_size for p in members.values())*2<3*2**30
    p,w=m.curl_input_data(root/'exports/calibration')
    assert p[list(m.DIRECT_POINT_INDICES)].shape==(3,3)


def test_direct_no_analyze_no_fld_or_physical_construction_calls():
    import ast,inspect,textwrap
    names=[n.func.attr for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(m.export_direct_points))))
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    assert not set(names)&{'analyze','analyze_setup','mesh','ExportToFile','CalculatorWrite','create_box','assign_material'}
    assert 'GetTopEntryValue' in names and 'ClcEval' in names and 'create_point' in names


@pytest.mark.parametrize('failure',['none','query','point_invalidates','restore'])
def test_direct_native_consumer_complete_roster_raw_first_and_restore(tmp_path,monkeypatch,failure):
    project=tmp_path/'project/CanonicalDesign.aedt';project.parent.mkdir();project.write_text('synthetic')
    q=m.model.quadrature_plan();support=project.parent/'modal06-diagnostic-inputs';support.mkdir()
    native._write_point_file(support/'quadrature.pts',q['points_m'])
    np.savez(support/'modal-basis.npz',points_m=q['points_m'],quadrature_weights_m2=q['weights_m2'])
    points={};state=[0];calls=[];edits=[];snapshots=[0]
    def source(*args):return {'column':args[2]}
    def edit(*args):
        state[0]=args[2];edits.append(state[0])
        if failure=='restore' and len(edits)>5:raise RuntimeError('restoration refused')
        return source(*args)
    def snapshot(*args):
        snapshots[0]+=1
        return {'physical':'changed' if failure=='point_invalidates' and snapshots[0]>1 else 'same'}
    monkeypatch.setattr(m,'direct_physical_snapshot',snapshot)
    monkeypatch.setattr(ports,'source_readback',source);monkeypatch.setattr(ports,'set_sources',edit)
    monkeypatch.setattr(native,'checkpoint',lambda *a:None)
    class Editor:
        def GetPoints(self):return list(points)
        def GetProperties(self,*args):return ['Position','Orientation']
        def GetPropertyValue(self,tab,name,key):return points[name] if key=='Position' else 'Global'
    class Fields:
        def CalcStack(self,value):assert value=='clear';self.stack=[]
        def EnterQty(self,value):assert value=='H';self.stack.append(value)
        def CalcOp(self,value):self.stack.append(value)
        def EnterPoint(self,name):assert name in points;self.point=name;self.stack.append(name)
        def ClcEval(self,solution,variables):
            assert solution=='modal60A : Modal60' and variables==['Freq:=','60000000000Hz','Phase:=','0deg']
            assert self.stack[-1]=='Value'
        def GetTopEntryValue(self,solution,variables):
            calls.append((state[0],self.point,list(self.stack)))
            if failure=='query' and len(calls)==7:return ['unsupported quantity A/m']
            axis='XYZ'.index(self.stack[1][-1]);part=self.stack[2]
            return [str((axis+1)*(-1 if part=='Imag' else 1))]
        def ExportToFile(self,*args):raise AssertionError('FLD route forbidden')
        def CalculatorWrite(self,*args):raise AssertionError('FLD route forbidden')
    editor=Editor();fields=Fields()
    def create(p,name):points[name]=p;return SimpleNamespace(name=name)
    hfss=SimpleNamespace(project_file=str(project),desktop_class=SimpleNamespace(aedt_process_id=42),
        modeler=SimpleNamespace(oeditor=editor,create_point=create),odesign=SimpleNamespace(GetModule=lambda _:fields))
    simir={'metadata':{'canonical_design':{'request':{'execution':controls()}}}}
    report={'retained_solution_export_only':True,'native_reopen':{'verified':True},'convergence_verified':True,
        'process_ownership':{'process':{'process_id':42},'cleanup_authorized':True}}
    out=tmp_path/'exports';out.mkdir()
    if failure=='none':
        r=m.export_direct_points(hfss,simir,report=report,output_dir=out,args=None,backend=None)
        assert len(calls)==90 and r['raw_return_records']==90 and not r['whole_field_qualified']
        assert edits==[0,1,2,3,'coherent_L1_R1_90deg',0]
        with np.load(out/'modal06-direct-points/native-points.npz') as data:
            assert np.array_equal(data['points_m'],q['points_m'][[0,160,295]])
            assert np.array_equal(data['H_rms'],data['H_native_peak']/math.sqrt(2))
    else:
        with pytest.raises((ValueError,RuntimeError)):
            m.export_direct_points(hfss,simir,report=report,output_dir=out,args=None,backend=None)
        assert edits[-1]==0
        if failure=='point_invalidates':assert not calls
        if failure=='query':
            assert len(calls)==7 and (out/'modal06-direct-points/query-0-1-X-Real.yaml').is_file()
        assert not (out/'modal06-direct-points/diagnostic.yaml').exists()
