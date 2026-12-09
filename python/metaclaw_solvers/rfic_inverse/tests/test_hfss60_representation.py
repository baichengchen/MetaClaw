"""No-native controls for the fixed saved-field representation diagnostic."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import hfss60_current as c, hfss60_native as n
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_current import native_request, Hfss, StrictDataBackend, with_profile

def diagnostic(tmp_path):
    s=native_request();v=s['metadata']['canonical_design']['request']['execution']
    v['grid']={'origin':[-1.5,-.6,-.375],'spacing':[1.5,.6,.5],'counts':[3,3,3],'unit':'um','coordinate_system':'Global'}
    v['budget']['maximum_grid_points']=2523
    allocation=deepcopy(v['budget']);allocation.update(wall_seconds=2400.,maximum_field_snapshots=7,maximum_grid_points=27)
    v['retained_export']={'action':'reopen_existing_solution_only','source_run_root':str(tmp_path),
        'diagnostic':'h_curl_linearity_v1','allocation':allocation}
    return s

class Fields:
    def __init__(self,h,fault=None):self.h=h;self.fault=fault;self.calls=[]
    def CalcStack(self,op):assert op=='clear';self.ops=[]
    def EnterQty(self,q):self.ops.append(q)
    def CalcOp(self,op):self.ops.append(op)
    def ExportToFile(self,path,points,solution,variations,options):
        assert solution=='current60 : Current60'
        assert variations==['Freq:=','60000000000Hz','Phase:=','0deg']
        assert Path(points).read_text().splitlines()[0]=='Unit=meter'
        xyz=np.loadtxt(points,skiprows=1);a,b=self.h.currents()
        curl=np.tile([a,b,0j],(len(xyz),1));e=np.c_[b*xyz[:,2],np.zeros(len(xyz)),a*xyz[:,1]]
        v=curl if 'Curl' in self.ops else e if self.ops[0]=='E' else 1j*curl/(2*math.pi*60e9*c.fixture_scene()['mu_0_H_m'])
        axis='XYZ'.index(self.ops[-2][-1]);value=v[:,axis].real if self.ops[-1]=='Real' else v[:,axis].imag
        self.calls.append(tuple(self.ops))
        if self.fault=='raise':raise RuntimeError('synthetic export failure')
        if self.fault=='units':xyz=xyz*1e6
        if self.fault=='nonfinite':value[0]=float('nan')
        if self.fault=='rows':xyz=xyz[:-1];value=value[:-1]
        with Path(path).open('x') as stream:
            stream.write('Scalar data "'+self.expression+'"\n');np.savetxt(stream,np.c_[xyz,value])

def execute(tmp_path,monkeypatch,fault=None):
    monkeypatch.setattr(n,'checkpoint',lambda *args:None)
    h=Hfss();fields=Fields(h,fault);old=h.odesign.GetModule
    h.odesign.GetModule=lambda name:fields if name=='FieldsReporter' else old(name)
    h.odesign.GetName=lambda:'HFSSDesign1';h.oproject=SimpleNamespace(GetName=lambda:'CanonicalDesign')
    report=with_profile({'construction':{'retained_solution_reopened_only':True},'native_reopen':{'verified':True},
       'convergence_verified':True,'process_ownership':{'cleanup_authorized':True,'process':{'process_id':123}}},tmp_path)
    return h,fields,lambda:c.export_representation_diagnostic(h,diagnostic(tmp_path),report=report,output_dir=tmp_path,args=None,backend=StrictDataBackend())

def test_full_source_codec_stack_units_rotation_and_restoration(tmp_path,monkeypatch):
    h,fields,run=execute(tmp_path,monkeypatch);result=run()
    assert h.assignment==h.original and len(fields.calls)==126
    assert all(row in [('E','Scalar'+a,p),('H','Scalar'+a,p),('E','Curl','Scalar'+a,p)]
               for row in fields.calls for a in [row[-2][-1]] for p in [row[-1]])
    assert result['native_analysis_performed'] is False and result['scientific_validation_verified'] is False
    assert max(r['relative_l2'] for r in result['metrics']['H_vs_CurlE'])<1e-14
    assert max(r['relative_l2'] for q in result['metrics']['linearity'].values() for r in q.values())<1e-14
    assert len(list((tmp_path/'rfic60-current-representation').glob('*.fld')))==126
    with np.load(tmp_path/'rfic60-current-representation/diagnostic-native.npz',allow_pickle=False) as z:
        assert z['fields_native'].shape==(7,3,27,3)
    with pytest.raises(ValueError,match='create-only'):run()

@pytest.mark.parametrize('fault',['raise','units','nonfinite','rows'])
def test_failed_exports_restore_sources_without_promotion(tmp_path,monkeypatch,fault):
    h,fields,run=execute(tmp_path,monkeypatch,fault)
    with pytest.raises((ValueError,RuntimeError)):run()
    assert h.assignment==h.original and (tmp_path/'rfic60-current-representation/restored-sources.yaml').exists()
    assert not (tmp_path/'rfic60-current-representation/diagnostic.yaml').exists()

@pytest.mark.parametrize('change',['unknown','deadline','points','count','source_order','phase'])
def test_closed_diagnostic_controls_and_fixed_plan(tmp_path,change):
    s=diagnostic(tmp_path);v=s['metadata']['canonical_design']['request']['execution'];r=v['retained_export']
    if change=='unknown':r['diagnostic']='request.module'
    elif change=='deadline':r['allocation']['deadline_utc']='2099-01-01T00:00:00+00:00'
    elif change=='points':v['grid']['origin'][0]+=.001
    elif change=='count':r['allocation']['maximum_grid_points']=28
    else:
        # Caller-controlled plan/code is not an accepted recovery member.
        r[change]=['P2','P1'] if change=='source_order' else [0,61]
    with pytest.raises(ValueError):c.validate_controls(v,s)

def test_recovery_only_exact_original_failure_and_binding(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_inverse import hfss60_results
    s=diagnostic(tmp_path);original=deepcopy(s);original['metadata']['canonical_design']['request']['execution'].pop('retained_export')
    report={'stage':'native_exports','error':{'message':'Actual coherent current fields disagree with basis reconstruction'},
        'construction':{'accepted':True},'native_reopen':{'verified':True},'convergence_verified':True,
        'release_desktop':{'success':True,'owned_processes_exit_verified':True,'unexpected_new_processes':[]}}
    proof={'analyze_setup_returned_true':True,'save_returned_true':True};calls=[]
    monkeypatch.setattr(hfss60_results,'require_finite_volume_material_readbacks',lambda *a:calls.append(a))
    n._validate_recovery_proofs(s,original,report,proof);assert len(calls)==1
    for what in ('geometry','convergence','save','failure','action'):
        ss,rr,pp=deepcopy(s),deepcopy(report),deepcopy(proof)
        if what=='geometry':ss['metadata']['canonical_design']['request']['scene']['frequency_hz']=61e9
        elif what=='convergence':rr['convergence_verified']=False
        elif what=='save':pp['save_returned_true']=False
        elif what=='failure':rr['error']['message']='other failure'
        else:ss['metadata']['canonical_design']['request']['execution']['retained_export']['action']='analyze'
        with pytest.raises(ValueError):n._validate_recovery_proofs(ss,original,rr,pp)

def test_no_native_analysis_or_arbitrary_execution_in_diagnostic_source():
    import ast,inspect,textwrap
    tree=ast.parse(textwrap.dedent(inspect.getsource(c.export_representation_diagnostic)))
    calls=[node.func.attr for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)]
    assert not any(name.lower().startswith(('analyze','solve','assign','create_','mesh','delete')) for name in calls)
    assert c.representation_plan()['source_order']==['P1','P2']
    assert c.representation_plan()['phase_deg'][2]==[0.,60.]


def test_metrics_expose_wrong_curl_sign_and_source_rotation():
    plan=c.representation_plan();i=np.asarray(plan['magnitude_A'])*np.exp(1j*np.deg2rad(plan['phase_deg']))
    base=np.arange(162).reshape(2,27,3)+1.
    e=np.einsum('cs,spv->cpv',i,base);curl=e*2
    h=1j*curl/(2*math.pi*60e9*c.fixture_scene()['mu_0_H_m'])
    values=np.stack([e,h,curl],axis=1)
    good=c.representation_metrics(values)
    assert max(x['relative_l2'] for x in good['H_vs_CurlE'])<1e-14
    wrong=values.copy();wrong[:,2]*=-1
    assert min(x['relative_l2'] for x in c.representation_metrics(wrong)['H_vs_CurlE'])>1.99
    wrong=values.copy();wrong[4]=wrong[4].conj()
    assert c.representation_metrics(wrong)['linearity']['E']['rotate_P1']['relative_l2']>1.99


def test_diagnostic_cannot_raise_original_export_ceiling(tmp_path):
    s=diagnostic(tmp_path);v=s['metadata']['canonical_design']['request']['execution']
    v['retained_export']['allocation']['maximum_export_bytes']+=1
    with pytest.raises(ValueError,match='export ceiling'):c.validate_controls(v,s)


def test_admission_reserve_uses_existing_owned_cancel_without_extending_deadline():
    from datetime import datetime,timedelta,timezone
    now=datetime.now(timezone.utc)
    future=c.RepresentationAdmissionCancellation(None,now+timedelta(seconds=2400))
    assert not future.is_set()
    future.observe_phase({'phase':'host_lease'});assert not future.admitted
    future.observe_phase({'phase':'native_start'});assert future.admitted
    expired=c.RepresentationAdmissionCancellation(None,now+timedelta(seconds=599))
    assert expired.is_set()
    with pytest.raises(TimeoutError):expired.observe_phase({'phase':'native_start'})
    cancelled=c.RepresentationAdmissionCancellation(SimpleNamespace(is_set=lambda:True),now+timedelta(seconds=2400))
    assert cancelled.is_set()
