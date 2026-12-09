"""Closed source and finite-evidence tests; all native boundaries are inert."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
from simulation.adapters.hfss_construction import pcb_port_mesh_refinement as refinement
from simulation.adapters.hfss_construction import pcb_line_canonical as canonical,pcb_line_v2 as v2
from simulation.adapters.hfss_construction import pcb_line_resources as resources,data_protocol


@pytest.mark.parametrize('case',refinement.CASES)
def test_two_opt_in_sources_keep_all_physics_and_reach_real_embedded_setup_policy(case):
    from simulation.simir import validate_simir
    from simulation.adapters.hfss_construction.backend import load_backend
    s=canonical.bind_port_refinement(case);plain=canonical.projection(s);d=refinement.validate(plain)
    old=v2.source(refinement.COARSE)
    for key in('units','frames','nodes','relations','materials','excitations'):
        assert plain[key]==old[key]
    assert d['dut']==old['metadata']['pcb_line']['dut']and d['gates']==old['metadata']['pcb_line']['gates']
    assert d['aperture_scale']==2 and d['exterior_scale']==8 and d['port_accuracy_percent']==.025
    assert d['use_abc_on_port']is True and d['modes']==3
    assert not validate_simir(s)and canonical.plan(s)['accepted']
    native=load_backend();policy=native.setup_evidence_policy_spec(plain['studies'][0])
    expected=refinement.TRIANGLES[refinement.CASES.index(case)]
    assert(policy['props']['PortMinTri'],policy['props']['PortMaxTri'])==expected
    assert policy['props']['SolveType']=='PortsOnly'and policy['props']['PortAccuracy']==.025
    assert policy['props']['UseABCOnPort']is True
    contract=resources.from_source(s,excitation_count=6)
    assert resources.admitted_resource_setup(contract,policy['props'])
    assert not native.frequency_sweep_errors(s)


def test_original_case_roster_and_controls_are_not_retuned():
    assert len(v2.CASES)==25
    assert(v2.declaration('a2_e8_ports_coarse')['port_min_triangles'],v2.declaration('a2_e8_ports_coarse')['port_max_triangles'])==(1000,4000)
    assert(v2.declaration('a2_e8_ports_fine')['port_min_triangles'],v2.declaration('a2_e8_ports_fine')['port_max_triangles'])==(4000,16000)


@pytest.mark.parametrize('key,value',[
    ('port_min_triangles',3999),('port_max_triangles',16000),('port_accuracy_percent',.026),
    ('use_abc_on_port',False),('copper_sigma_s_m',57e6),('aperture_scale',1.5),('exterior_scale',6),
    ('native_execution_authorized',True),('modes',1)])
def test_co_mutated_request_and_source_controls_cannot_borrow_admission(key,value):
    s=canonical.bind_port_refinement(refinement.CASES[0]);s['metadata']['pcb_line'][key]=value
    b=s['metadata']['canonical_design'];b['request']['fixture']=deepcopy(s['metadata']['pcb_line'])
    b['request_sha256']=data_protocol.canonical_sha256(b['request'])
    with pytest.raises(ValueError):canonical.projection(s)


@pytest.mark.parametrize('fault',['missing_action','foreign_action','foreign_case','node','material','polarity','reference'])
def test_complete_scene_and_explicit_versioned_action_are_mandatory(fault):
    s=canonical.bind_port_refinement(refinement.CASES[0]);b=s['metadata']['canonical_design']
    if fault=='missing_action':del b['request']['port_refinement']
    elif fault=='foreign_action':b['request']['port_refinement']['action']='foreign'
    elif fault=='foreign_case':b['request']['port_refinement']['case']=refinement.CASES[1]
    elif fault=='node':s['nodes'][0]['geometry']['parameters']['size'][0]+=.01
    elif fault=='material':s['materials'][0]['domains']['em']['conductivity']['value']=57e6
    elif fault=='polarity':s['excitations'][0]['waveform']['integration_line']['end'][2]=.001
    else:s['excitations'][0]['waveform']['impedance']['value']=75
    b['request_sha256']=data_protocol.canonical_sha256(b['request'])
    with pytest.raises(ValueError):canonical.projection(s)


@pytest.mark.parametrize('kind',['success','zero','false','double','exception','cancel'])
def test_exact_one_original_analyze_receipt_and_instance_restoration(kind,tmp_path):
    calls=[]
    def original(*args,**kwargs):
        calls.append((args,kwargs))
        if kind=='exception':raise RuntimeError('original exception')
        if kind=='cancel':raise KeyboardInterrupt('original cancellation')
        return kind!='false'
    app=SimpleNamespace(analyze_setup=original);other=SimpleNamespace(analyze_setup=original)
    project=tmp_path/'project/CanonicalDesign.aedt';project.parent.mkdir();project.write_text('inert source fixture')
    (tmp_path/'evidence').mkdir()
    def run():return refinement.run_with_original_analyze_receipt(app,invoke,project_path=project,
        run_id='inert',source_request='a'*64,guard_nonce='b'*32)
    def invoke():
        if kind=='zero':return {'accepted':True}
        value=app.analyze_setup('pcb_line',blocking=True)
        if kind=='double':app.analyze_setup('pcb_line',blocking=True)
        return {'accepted':value}
    if kind=='success':
        result,receipt=run()
        assert result=={'accepted':True}and receipt['original_calls']==1 and receipt['original_API_returned_literal_True']is True
    else:
        expected=KeyboardInterrupt if kind=='cancel'else RuntimeError if kind=='exception'else ValueError
        with pytest.raises(expected):run()
    assert app.analyze_setup is original and other.analyze_setup is original
    assert len(calls)==(0 if kind=='zero'else 1)
    if kind!='zero':
        from metaclaw_core import owned_storage as core
        entry=core._read_committed(tmp_path/'evidence/port-refinement-api-entry.json')
        end=core._read_committed(tmp_path/'evidence/port-refinement-api-end.json')
        assert entry['binding']==end['binding']and entry['entered_ns']==end['entry_ns']
        assert end['actual_api_started_ns']>=entry['entered_ns']and end['actual_api_elapsed_s']>=0


def test_after_analyze_fresh_reopen_uses_same_owned_desktop_and_truthful_phase(monkeypatch,tmp_path):
    simir=canonical.bind_port_refinement(refinement.CASES[0]);events=[];project=SimpleNamespace(GetName=lambda:'board')
    desktop=SimpleNamespace(odesktop=SimpleNamespace(CloseProject=lambda n:events.append(('close',n)),GetProjectList=lambda:[],
        OpenProject=lambda p:events.append(('open',p))or project))
    old=SimpleNamespace(oproject=project);fresh=SimpleNamespace(desktop_class=SimpleNamespace(aedt_process_id=123,port=42))
    def verify(*args,**kwargs):events.append(('verify',kwargs['phase']));return {'verified':True}
    monkeypatch.setattr(canonical,'verify_reopened',verify)
    got,proof=refinement.reopen_after_analyze(old,simir,tmp_path/'board.aedt',desktop=desktop,factory=lambda **kwargs:fresh,
        port=42,ownership={'process':{'process_id':123}},built={})
    assert got is fresh and proof['verified']is True and proof['phase']=='fresh_reopen_after_analyze'
    assert events[0]==('close','board')and events[-1]==('verify','fresh_reopen_after_analyze')
    fresh.desktop_class.aedt_process_id=124
    with pytest.raises(ValueError):refinement.reopen_after_analyze(old,simir,tmp_path/'board.aedt',desktop=desktop,
        factory=lambda **kwargs:fresh,port=42,ownership={'process':{'process_id':123}},built={})


@pytest.mark.parametrize('case',refinement.CASES)
def test_new_saved_and_uncached_reopen_readers_keep_complete_native_controls(case):
    from simulation.test_hfss_pcb3d import fixture,saved
    from simulation.adapters.hfss_construction import pcb_line_readback as readback
    n=fixture(refinement.COARSE);n.source=refinement.source(case);n.d=n.source['metadata']['pcb_line']
    native=readback.observe(n,n.source,source_contract=refinement,material_bindings=n.material_bindings())
    raw=saved(n)
    for phase in('saved_before_reopen','fresh_reopen_before_analyze','fresh_reopen_after_analyze'):
        assert readback.verify_saved(raw,n.source,native,phase=phase,source_contract=refinement)['verified']
    for key in('PortMinTri','PortMaxTri'):
        old=f'{key}={refinement.setup_properties(n.source["studies"][0])["props"][key]}'.encode()
        assert old in raw
        with pytest.raises(ValueError):
            readback.verify_saved(raw.replace(old,f'{key}=1'.encode()),n.source,native,
                phase='fresh_reopen_after_analyze',source_contract=refinement)
    with pytest.raises(ValueError):
        readback.verify_saved(raw.replace(b'PortAccuracy=0.025',b'PortAccuracy=0.026'),n.source,native,
            phase='fresh_reopen_after_analyze',source_contract=refinement)


def test_actual_generated_standalone_preflight_admits_only_two_new_closed_cases(tmp_path):
    import json,os,subprocess,sys
    from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
    (tmp_path/'runner.py').write_text(render_hfss_pyaedt_script(),encoding='utf-8')
    for case in refinement.CASES:
        (tmp_path/(case+'.json')).write_text(json.dumps(canonical.bind_port_refinement(case)),encoding='utf-8')
    code='''import importlib.util,json,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('isolated',Path('runner.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
for case in ['a2_e8_ports_refine_4k8k','a2_e8_ports_refine_8k16k']:
 s=json.loads(Path(case+'.json').read_text());assert m.generic_native_solve_acceptance_plan(s)['accepted']
 p=m.setup_evidence_policy_spec(s['studies'][0]);assert p['props']['SolveType']=='PortsOnly'and p['props']['PortAccuracy']==.025
 evidence=Path(case+'-evidence');evidence.mkdir()
 m.main(['--input',str(Path(case+'.json').resolve()),'--project',str(Path(case+'.aedt').resolve()),'--preflight','--version','2024.2','--evidence-dir',str(evidence.resolve())])
 report=m.native_data.loads((evidence/'hfss-run-report.yaml').read_bytes());checks={row['name']:row for row in report['checks']}
 for name in ['generic_native_solve_profile_admissible','setup_lowering_contracts_valid','outputs_lowering_valid','source_boundary_lowering_valid']:assert checks[name]['success'],checks[name]
 assert not any(n=='simulation'or n.startswith('simulation.')for n in sys.modules)
print('isolated-refinement-preflight-pass')
'''
    result=subprocess.run([sys.executable,'-S','-c',code],cwd=tmp_path,
        env=dict(os.environ,PYTHONPATH=''),capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    assert result.stdout.strip().endswith('isolated-refinement-preflight-pass')
