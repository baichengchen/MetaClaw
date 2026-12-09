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

HEADER=b"""$begin 'Header'
NumSources=4
DataFormat='BINARY'
DataPrecision='Float'
Frequency=6e+10
Source_1='Port_1__Mode_1'
Source_2='Port_1__Mode_2'
Source_3='Port_2__Mode_1'
Source_4='Port_2__Mode_2'
MixedOrder='false'
HighestOrder=2
$end 'Header'
"""


def controls():
    start=datetime(2000,1,1,tzinfo=timezone.utc)
    value=m.minimal_controls(start,measured=True)
    value['retained_export']={'action':'reopen_existing_solution_only','source_run_root':'original',
        'diagnostic':'modal06_h_curl_v1','allocation':{'schema':'metaclaw.rfic60-retained-export-allocation/1',
            'purpose':'retained_export_only','issued_at_utc':start.isoformat(),
            'deadline_utc':(start+timedelta(seconds=2400)).isoformat(),'wall_seconds':2400,'maximum_export_bytes':128*2**20}}
    return value


@pytest.mark.parametrize('key,value',[('wall_seconds',True),('wall_seconds',3000),('maximum_export_bytes',2**30),('purpose','qualification')])
def test_closed_new_allocation_preserves_original_budget(key,value):
    c=controls();assert m.validate_controls(c)==c
    assert native.operational_allocation(c)['wall_seconds']==2400 and c['budget']['wall_seconds']==4200
    c['retained_export']['allocation'][key]=value
    with pytest.raises(ValueError):m.validate_controls(c)


@pytest.mark.parametrize('old,new',[(b"'Float'",b"'Double'"),(b'NumSources=4',b'NumSources=2'),
    (b'Frequency=6e+10',b'Frequency=5e+10'),(b'Port_2__Mode_2',b'Port_1__Mode_1')])
def test_actual_header_grammar_refuses_precision_frequency_source_changes(old,new):
    assert m.curl_header(HEADER)['native_rhs_count']==4
    with pytest.raises(ValueError):m.curl_header(HEADER.replace(old,new))


def write_inputs(root):
    root.mkdir(parents=True);q=m.model.quadrature_plan()
    native._write_point_file(root/'quadrature.pts',q['points_m'])
    np.savez(root/'modal-basis.npz',points_m=q['points_m'],quadrature_weights_m2=q['weights_m2'])
    return q


def test_original_points_are_exact_and_weights_stay_original(tmp_path):
    q=write_inputs(tmp_path/'inputs');p,w=m.curl_input_data(tmp_path/'inputs')
    assert np.array_equal(p,q['points_m']) and np.array_equal(w,q['weights_m2'])
    p[0,0]+=1e-12;np.savez(tmp_path/'inputs/modal-basis.npz',points_m=p,quadrature_weights_m2=w)
    with pytest.raises(ValueError,match='320point'):m.curl_input_data(tmp_path/'inputs')


@pytest.mark.parametrize('fail_at',[None,7])
def test_sixty_scalar_exports_original_sources_and_failure_restoration(tmp_path,monkeypatch,fail_at):
    project=tmp_path/'project/CanonicalDesign.aedt';project.parent.mkdir();project.write_text('owned synthetic project')
    h=project.parent/m.MODAL_CURL_HEADER;h.parent.mkdir(parents=True);h.write_bytes(HEADER)
    q=write_inputs(project.parent/'modal06-diagnostic-inputs');count=[0];state=[0];edits=[]
    def read(*args,**kwargs):return {'column':args[2]}
    def edit(*args,**kwargs):state[0]=args[2];edits.append(state[0]);return read(*args)
    monkeypatch.setattr(ports,'source_readback',read);monkeypatch.setattr(ports,'set_sources',edit)
    monkeypatch.setattr(native,'checkpoint',lambda *a:None)
    class Fields:
        def CalcStack(self,s):assert s=='clear';self.stack=[]
        def EnterQty(self,s):self.stack.append(s)
        def CalcOp(self,s):self.stack.append(s)
        def ExportToFile(self,path,points,solution,parameters,options):
            count[0]+=1
            if count[0]==fail_at:raise RuntimeError('synthetic exporter refusal')
            assert solution=='modal60A : Modal60' and parameters==['Freq:=','60000000000Hz','Phase:=','0deg']
            assert self.stack[0] in ('E','H') and ('Curl' in self.stack)==(self.stack[0]=='E')
            axis='XYZ'.index(self.stack[-2][-1]);v=complex(axis+1,2)
            if self.stack[0]=='E':v*=(-1j*m.model.OMEGA*m.model.MU)
            value=v.real if self.stack[-1]=='Real' else v.imag
            with Path(path).open('x') as f:
                f.write('Scalar data "'+Path(path).stem+'"\n')
                for row in q['points_m']:f.write(' '.join(format(float(x),'.17g') for x in [*row,value])+'\n')
    fields=Fields();hfss=SimpleNamespace(project_file=str(project),desktop_class=SimpleNamespace(aedt_process_id=42),
        odesign=SimpleNamespace(GetModule=lambda name:fields))
    simir={'metadata':{'canonical_design':{'request':{'execution':controls()}}}}
    report={'retained_solution_export_only':True,'native_reopen':{'verified':True},'convergence_verified':True,
        'process_ownership':{'process':{'process_id':42},'cleanup_authorized':True}}
    # Keep the real strict scalar file reader; these are deliberately synthetic
    # scalar records testing sign/unit/axis/copy/lifecycle code, not native proof.
    backend=SimpleNamespace(_register_complex_vector_named_expression=lambda *a:None)
    out=tmp_path/'exports';out.mkdir()
    if fail_at:
        with pytest.raises(RuntimeError,match='synthetic exporter'):
            m.export_curl_diagnostic(hfss,simir,report=report,output_dir=out,args=None,backend=backend)
        assert (out/'modal06-curl/failure.yaml').is_file()
    else:
        result=m.export_curl_diagnostic(hfss,simir,report=report,output_dir=out,args=None,backend=backend)
        assert result['scalar_file_count']==60 and count[0]==60 and result['scientific_validation_verified'] is False
        with np.load(out/'modal06-curl/native-fields.npz') as z:
            assert z['raw_peak_H_CurlE'].shape==(5,2,320,3)
            assert np.max(abs(z['H_rms']-z['H_from_curl_rms']))<2e-15
        assert edits[:-1]==[0,1,2,3,'coherent_L1_R1_90deg']
    assert edits[-1]==0 and (out/'modal06-curl/restored-source.yaml').is_file()


def test_absolute_cutoffs_and_no_analysis(tmp_path):
    start=datetime(2000,1,1,tzinfo=timezone.utc);t=[0.];root=tmp_path/'operation/case-A'
    root.parent.mkdir();root.with_name(root.name+'-watchdog').mkdir()
    guard=m.PhaseCancellation(SimpleNamespace(is_set=lambda:False),start+timedelta(seconds=2400),root,
        controls=controls(),utcnow=lambda:start+timedelta(seconds=t[0]),monotonic=lambda:t[0])
    assert guard.cutoffs=={'admission':1800,'export':2200,'cleanup':2400}
    t[0]=1799;assert not guard.is_set()
    guard.observe_phase({'source':'native','phase':'native_start'});t[0]=2199;assert guard.is_set()  #400s phase share
    guard.failure=None;t[0]=1800;guard.observe_phase({'source':'native','phase':'native_solve'})
    assert guard.failure['message']=='Analysis forbidden in retained modal diagnostic'


def original_proofs():
    c=controls();original_controls=deepcopy(c);original_controls.pop('retained_export')
    original=m.build_request('A',created_at=original_controls['budget']['issued_at_utc'],
        controls=original_controls,resource_policy=m.resource_binding())
    recovery=deepcopy(original);recovery['metadata']['canonical_design']['request']['execution']=c
    report={'success':True,'solver_execution_verified':True,'convergence_verified':True,
        'operational_completion_observed':True,'solved_project':{'size':100},
        'rfic60_exports':{'schema':'metaclaw.hfss-modal-calibration-exports/3',
            'network_extraction_completed_before_postprocessing':True,'actual_simultaneous_source_exported':True},
        'setups':[{'setup':'modal60A','analyze_setup_returned_true':True}],
        'release_desktop':{'success':True,'owned_processes_exit_verified':True,'unexpected_new_processes':[]},
        'construction':{'accepted':True},'native_reopen':{'verified':True}}
    return recovery,original,report,{'analyze_setup_returned_true':True,'save_returned_true':True}


@pytest.mark.parametrize('defect',[None,'geometry','source','budget','release','save','convergence','field_header'])
def test_retained_recovery_never_widens_original_science_or_proofs(defect):
    recovery,original,report,preservation=original_proofs()
    if defect=='geometry':recovery['metadata']['canonical_design']['request']['scene']['extra']='changed'
    elif defect=='source':recovery['metadata']['canonical_design']['request']['execution']['phase_schedule']='other'
    elif defect=='budget':recovery['metadata']['canonical_design']['request']['execution']['budget']['wall_seconds']=5000
    elif defect=='release':report['release_desktop']['owned_processes_exit_verified']=False
    elif defect=='save':preservation['save_returned_true']=False
    elif defect=='convergence':report['convergence_verified']=False
    elif defect=='field_header':report['rfic60_exports']['actual_simultaneous_source_exported']=False
    if defect:
        with pytest.raises((ValueError,KeyError)):native._validate_recovery_proofs(recovery,original,report,preservation)
    else:native._validate_recovery_proofs(recovery,original,report,preservation)


def test_actual_original_asset_consumer_before_any_license(monkeypatch):
    import os
    from metaclaw_core import yaml_io
    source=os.environ.get('MODAL06_ORIGINAL_RUN')
    if not source:pytest.skip('Optional actual retained consumer uses explicitly selected immutable evidence')
    source=Path(source);original=yaml_io.read_yaml(source/'bound-runtime/hfss/simir_input.yaml')
    report=yaml_io.read_yaml(source/'evidence/hfss-run-report.yaml')
    preservation=yaml_io.read_yaml(source/'evidence/post-solve-project-preservation.yaml')
    m.validate_curl_original(original,report)
    recovery=deepcopy(original)
    execution=recovery['metadata']['canonical_design']['request']['execution']
    execution['retained_export']=controls()['retained_export'];execution['retained_export']['source_run_root']=str(source)
    from simulation.adapters.hfss_construction import data_protocol
    recovery['metadata']['canonical_design']['request_sha256']=data_protocol.canonical_sha256(recovery['metadata']['canonical_design']['request'])
    m.validate_input(recovery);native._validate_recovery_proofs(recovery,original,report,preservation)
    members=native.recovery_support(recovery)
    assert 'hfss/rfic60-recovery/modal06-diagnostic-inputs/quadrature.pts' in members
    assert sum(path.stat().st_size for path in members.values())*2<3*2**30
    assert m.curl_header((source/'project'/m.MODAL_CURL_HEADER).read_bytes())['precision']=='Float'
    p,w=m.curl_input_data(source/'exports/calibration');assert p.shape==(320,3) and w.shape==(320,)


@pytest.mark.parametrize('fault',['storage','reparse','disappeared'])
def test_owned_storage_sample_refuses_ceiling_and_reparse_but_allows_removed_file(tmp_path,monkeypatch,fault):
    start=datetime(2000,1,1,tzinfo=timezone.utc);root=tmp_path/'case-A'
    root.with_name(root.name+'-watchdog').mkdir()
    class Entry:
        def lstat(self):
            if fault=='disappeared':raise FileNotFoundError('native temporary file gone')
            return SimpleNamespace(st_size=3*2**30+1 if fault=='storage' else 1,st_file_attributes=0)
        def is_file(self):return True
        def is_symlink(self):return fault=='reparse'
    monkeypatch.setattr(Path,'rglob',lambda *args:iter([Entry()]))
    guard=m.PhaseCancellation(SimpleNamespace(is_set=lambda:False),start+timedelta(seconds=2400),root,
        controls=controls(),utcnow=lambda:start,monotonic=lambda:0.)
    assert guard.is_set()==(fault!='disappeared')


def test_fixed_exporter_and_recovery_have_no_analysis_or_geometry_calls():
    import ast,inspect,textwrap
    for method in [m.export_curl_diagnostic,native.recover_project]:
        calls=[n.func.attr.lower() for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(method))))
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        assert not any(x.startswith(('analyze','assign','create_box','mesh','delete','solve')) for x in calls)


def test_copy_on_write_final_project_binding_and_fixed_member_capture(tmp_path,monkeypatch):
    from simulation.adapters.hfss_construction import data_protocol as codec
    recovery,original,report,preservation=original_proofs()
    raw_project=b'Final saved project after source restoration'
    report['solved_project']['size']=len(raw_project)
    prefix='hfss/rfic60-recovery/'
    source=tmp_path/'original';source.mkdir();(source/'CanonicalDesign.aedt').write_bytes(raw_project)
    q=write_inputs(source/'inputs')
    raw={'original.yaml':codec.dumps(original),'report.yaml':codec.dumps(report),
        'preservation.yaml':codec.dumps(preservation),'project/CanonicalDesign.aedt':raw_project,
        'project/'+m.MODAL_CURL_HEADER:HEADER}
    for name in ['quadrature.pts','modal-basis.npz']:raw['modal06-diagnostic-inputs/'+name]=(source/'inputs'/name).read_bytes()
    members={prefix+k:v for k,v in raw.items()}
    target=tmp_path/'copy/CanonicalDesign.aedt'
    result=native.recover_project(recovery,{'manifest':{'files':members}},target,
        SimpleNamespace(retained_bound_member=lambda bound,name:(None,members[name])))
    assert target.read_bytes()==raw_project and (source/'CanonicalDesign.aedt').read_bytes()==raw_project
    assert result['retained_solution_reopened_only'] is True
    assert np.array_equal(m.curl_input_data(target.parent/'modal06-diagnostic-inputs')[0],q['points_m'])
    with pytest.raises(ValueError,match='create-only'):
        native.recover_project(recovery,{'manifest':{'files':members}},target,
            SimpleNamespace(retained_bound_member=lambda bound,name:(None,members[name])))
