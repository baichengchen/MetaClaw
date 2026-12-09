"""PCBv2 source/typed lifecycle contracts; synthetic native shapes are not solves."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
import json
import os
import subprocess
import sys
import pytest
from simulation.adapters.hfss_construction import pcb_line_contract as v1,pcb_line_v2 as v2
from simulation.adapters.hfss_construction import pcb_line_canonical as canonical,pcb_line_readback as readback
from simulation.adapters.hfss_construction import pcb_line_3d as pcb,pcb_line_3d_resources as resources
from simulation.test_hfss_pcb_line import NativeFixture,native_text


@pytest.fixture
def scratch():
    import tempfile
    with tempfile.TemporaryDirectory(prefix='pcb3d-',dir=Path(__file__).parents[2]/'tmp')as p:yield Path(p)


def fixture(case):
    n=NativeFixture('air_control');s=v2.source(case);n.source=s;n.d=s['metadata']['pcb_line']
    n.bounds=v2.body_bounds(n.d);n.volumes={name:(b[3]-b[0])*(b[4]-b[1])*(b[5]-b[2])for name,b in n.bounds.items()}
    n.volumes['air']-=sum(v for name,v in n.volumes.items()if name!='air')
    n.registry=[v for p in ('P1','P2')for i in range(1,n.d['modes']+1)for v in (f'{p}:{i}','Wave Port')]
    n.vertices={};n.vertices_by_face={};n.areas={}
    frames={f['id']:f for f in s['frames']}
    for node in s['nodes']:
        if node['geometry']['kind']!='plane':continue
        name=node['id'];g=node['geometry']['parameters'];axes={'x':(1,2),'y':(2,0),'z':(0,1)}[g['normal']]
        c=frames[node['frame']]['transform']['translation'];points=[]
        for a in(-1,1):
            for b in(-1,1):
                p=list(c);p[axes[0]]+=a*g['size'][0]/2;p[axes[1]]+=b*g['size'][1]/2;points.append(p)
        area=g['size'][0]*g['size'][1]
        if name in('radiation_xneg','radiation_xpos'):
            ap=v2.aperture_bounds(n.d,c[0]);points.extend([[c[0],y,z]for y in(ap[1],ap[4])for z in(ap[2],ap[5])]);area-=(ap[4]-ap[1])*(ap[5]-ap[2])
        ids=[]
        for point in points:
            identity=len(n.vertices)+1000;n.vertices[identity]=point;ids.append(identity)
        face=n.faces[name][0];n.vertices_by_face[face]=ids;n.areas[face]=area
    return n


def saved(n):
    return native_text(n).replace(b'BasisOrder=1',b'BasisOrder=1\nUseABCOnPort=true')


@pytest.mark.parametrize('case',v2.CASES)
def test_v2_orthogonal_sources_keep_actual_physics_and_validate(case):
    from simulation.simir import validate_simir
    from simulation.adapters.hfss_construction.backend import load_backend
    s=canonical.bind_v2(case);plain=canonical.projection(s);d=v2.validate(plain)
    assert not validate_simir(s)
    assert canonical.plan(s)['accepted'] and not canonical.plan(s)['physical_qualified']
    old=v1.source('mesh0');assert plain['materials']==old['materials'] and d['dut']==old['metadata']['pcb_line']['dut']
    for name in('signal','ground','substrate'):
        assert next(n for n in plain['nodes']if n['id']==name)==next(n for n in old['nodes']if n['id']==name)
    assert plain['excitations'][0]['waveform']['integration_line']==old['excitations'][0]['waveform']['integration_line']
    h=load_backend();policy=h.setup_evidence_policy_spec(plain['studies'][0])
    assert policy['valid'] and policy['props']['UseABCOnPort']is True
    assert not h.frequency_sweep_errors(s)


@pytest.mark.parametrize('case',['a1_e8_mesh0','a2_e4_ports_coarse','a2_e8_ports_fine'])
def test_saved_and_fresh_actual_geometry_abc_and_complete_source_are_bound(case):
    n=fixture(case);native=readback.observe(n,n.source,source_contract=v2,material_bindings=n.material_bindings())
    for phase in('saved_before_reopen','fresh_reopen_before_analyze'):
        assert readback.verify_saved(saved(n),n.source,native,phase=phase,source_contract=v2)['verified']
    for value in [b'false',b'1',b"'true'",b'nan',b'1e-999']:
        with pytest.raises(ValueError):readback.verify_saved(saved(n).replace(b'UseABCOnPort=true',b'UseABCOnPort='+value),n.source,native,phase='fresh_reopen_before_analyze',source_contract=v2)
    with pytest.raises(ValueError):readback.verify_saved(native_text(n),n.source,native,phase='saved_before_reopen',source_contract=v2)
    n.areas[n.faces['radiation_xneg'][0]]+=1.
    with pytest.raises(ValueError):readback.observe(n,n.source,source_contract=v2,material_bindings=n.material_bindings())


@pytest.mark.parametrize('path,value',[(('use_abc_on_port',),1),(('aperture_scale',),1.0001),
    (('exterior_scale',),6.),(('modes',),2),(('copper_sigma_s_m',),0.),(('epsilon_r',),float('nan')),
    (('substrate_height_mm',),1e-999),(('gates','source_vi'),.004),(('quadrature_counts',),[64,128,256])])
def test_resealed_v2_source_changes_cannot_borrow_binding(path,value):
    from simulation.adapters.hfss_construction import data_protocol
    s=canonical.bind_v2('a1_e8_mesh0');d=s['metadata']['pcb_line'];t=d
    for key in path[:-1]:t=t[key]
    t[path[-1]]=value
    if isinstance(value,float)and not __import__('math').isfinite(value):
        with pytest.raises(ValueError):canonical.projection(s)
    else:
        binding=s['metadata']['canonical_design'];binding['request']={'fixture':deepcopy(d)};binding['request_sha256']=data_protocol.canonical_sha256(binding['request'])
        with pytest.raises(ValueError):canonical.projection(s)


def test_v1_remains_pending_and_exact_two_rhs_source_contract_is_required():
    with pytest.raises(ValueError):canonical.require_ports_only(canonical.bind('mesh0'))
    s=canonical.bind_v2('a2_e8_mesh1');n=fixture('a2_e8_mesh1');binding=pcb.source_registry(n,s)
    contract=resources.from_source(s,source_binding=binding)
    assert contract['excitation_count']==2 and contract['frequency_hz']==list(v2.DIRECT_HZ)
    bad=deepcopy(binding);bad['native_source_order']=['P2:1','P1:1']
    with pytest.raises(ValueError):resources.from_source(s,source_binding=bad)
    n.registry.extend(['P2:2','Wave Port'])
    with pytest.raises(ValueError):pcb.source_registry(n,s)


@pytest.mark.parametrize('native_result',[True,False,'true',1])
def test_actual_analyze_is_instance_local_exactly_once_and_literal_true_required(monkeypatch,scratch,native_result):
    from simulation.adapters.hfss_construction import coax_lf_resources
    path=scratch/'CanonicalDesign.aedt';path.write_bytes(b'fresh')
    calls=[]
    class App:
        def analyze_setup(self,*args,**kw):calls.append((args,kw));return native_result
    app=App();app.odesign=SimpleNamespace(GetNominalVariation=lambda:'',
        ExportConvergence=lambda setup,variation,path:Path(path).write_text('raw native convergence'))
    monkeypatch.setattr(coax_lf_resources,'capture_raw',lambda *a,**k:dict(path=str(k['output']),actual=True))
    def invoke():
        result=app.analyze_setup('pcb_line');return dict(analyze_setup_returned_true=result is True)
    if native_result is True:
        _,state=pcb.run(app,SimpleNamespace(name='pcb_line'),canonical.bind_v2('a2_e8_mesh0'),path,scratch/'observe',run_id='new',invoke=invoke,storage_guard=nullcontext())
        assert state['original_native_analyze_returned_true']is True
    else:
        with pytest.raises(ValueError):pcb.run(app,SimpleNamespace(name='pcb_line'),canonical.bind_v2('a2_e8_mesh0'),path,scratch/'observe',run_id='new',invoke=invoke,storage_guard=nullcontext())
    assert len(calls)==1 and 'analyze_setup'not in app.__dict__


def test_pcb_only_export_capability_refuses_solve_save_and_foreign_modules():
    from simulation.adapters.hfss_construction.pcb_line_3d_exports import PostprocessOnly
    p=PostprocessOnly(SimpleNamespace())
    for name in('analyze_setup','save_project','modeler','create_setup'):
        with pytest.raises(ValueError):getattr(p,name)
    p=PostprocessOnly(SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda n:None)))
    with pytest.raises(ValueError):p.odesign.GetModule('AnalysisSetup')


def test_nominal_source_restoration_requires_actual_declared_getters():
    from simulation.adapters.hfss_construction.pcb_line_3d_exports import restore
    n=NativeFixture();n.edit_sources=lambda *a,**k:True
    assert restore(n)['verified']
    n.powers=['0W','1W']
    with pytest.raises(ValueError):restore(n)


def test_generated_v2_preflight_uses_embedded_same_source_without_host_imports(scratch):
    from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
    (scratch/'runner.py').write_text(render_hfss_pyaedt_script(),encoding='utf-8')
    for case in('a1_e8_mesh0','a2_e4_ports_coarse'):(scratch/(case+'.json')).write_text(json.dumps(canonical.bind_v2(case)))
    code='''import importlib.util,json,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('isolated',Path('runner.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
for case in ['a1_e8_mesh0','a2_e4_ports_coarse']:
 s=json.loads(Path(case+'.json').read_text());assert m.generic_native_solve_acceptance_plan(s)['accepted']
 assert m.setup_evidence_policy_spec(s['studies'][0])['props']['UseABCOnPort']is True
 evidence=Path(case+'-evidence');evidence.mkdir()
 m.main(['--input',str(Path(case+'.json').resolve()),'--project',str(Path(case+'.aedt').resolve()),'--preflight','--version','2024.2','--evidence-dir',str(evidence.resolve())])
 report=m.native_data.loads((evidence/'hfss-run-report.yaml').read_bytes());checks={row['name']:row for row in report['checks']}
 for name in ['generic_native_solve_profile_admissible','setup_lowering_contracts_valid','outputs_lowering_valid','source_boundary_lowering_valid']:assert checks[name]['success'],checks[name]
 assert not any(n=='simulation' or n.startswith('simulation.')for n in sys.modules)
print('v2-isolated-preflight-pass')
'''
    child=subprocess.run([sys.executable,'-S','-c',code],cwd=scratch,env=dict(os.environ,PYTHONPATH=''),capture_output=True,text=True,timeout=60)
    assert child.returncode==0,child.stdout+'\n'+child.stderr


def test_exact_full_forecast_refuses_default_and_admits_only_bound_optin():
    from simulation.adapters.hfss_construction import pcb_line_3d_exports as exports,pcb_line_3d_storage as storage
    s=canonical.bind_v2('a2_e8_mesh0');f=exports.forecast(s)
    assert f['total_points']==37440 and f['field_files']==960 and f['field_rows']==35942400
    assert f['field_upper_bytes']==3638046720 and f['export_file_forecast']==2119 and f['export_file_forecast']+1500<=4096
    with pytest.raises(ValueError,match='64MiB'):exports.require_budget(s)
    assert storage.admit(s,f)['whole_case_bytes']==8*1024**3
    bad=deepcopy(f);bad['export_file_forecast']=4096
    with pytest.raises(ValueError):storage.admit(s,bad)
    bad=deepcopy(f);bad['whole_observation_upper_bytes']=8*1024**3
    with pytest.raises(ValueError):storage.admit(s,bad)


def test_actual_storage_bytes_files_and_increments_fail_closed(monkeypatch,scratch):
    from simulation.adapters.hfss_construction import pcb_line_3d_storage as storage
    exports=scratch/'exports';exports.mkdir();(exports/'raw').write_bytes(b'12345678')
    assert storage.check_actual(scratch,export_root=exports)['raw_export_bytes']==8
    monkeypatch.setitem(storage.POLICY,'raw_export_bytes',10)
    with pytest.raises(ValueError):storage.check_actual(scratch,export_root=exports,increment_bytes=3)
    monkeypatch.setitem(storage.POLICY,'maximum_files',1)
    with pytest.raises(ValueError):storage.check_actual(scratch,export_root=exports,increment_files=1)
    with pytest.raises(ValueError):storage.check_actual(scratch,export_root=scratch.parent)


def test_missing_outer_storage_guard_refuses_before_any_native_call(scratch):
    calls=[]
    with pytest.raises(ValueError,match='storage guard'):
        pcb.run(SimpleNamespace(),SimpleNamespace(),canonical.bind_v2('a2_e8_mesh0'),scratch/'missing',scratch/'not-created',
            run_id='new',invoke=lambda:calls.append('native'))
    assert calls==[] and not(scratch/'not-created').exists()


def test_guard_descriptor_cannot_default_to_cwd_or_metadata(monkeypatch,scratch):
    from simulation.adapters.hfss_construction import pcb_line_3d_storage as storage
    monkeypatch.delenv('METACLAW_PCB3D_STORAGE_WATCHDOG',raising=False)
    with pytest.raises(ValueError,match='explicit owned'):storage.validate_guard(canonical.bind_v2('a2_e8_mesh0'),scratch/'project'/'CanonicalDesign.aedt',run_id='new',phase='before-license')
    monkeypatch.setenv('METACLAW_PCB3D_STORAGE_WATCHDOG','forged-relative.json')
    with pytest.raises(ValueError,match='absolute existing'):storage.validate_guard(canonical.bind_v2('a2_e8_mesh0'),scratch/'project'/'CanonicalDesign.aedt',run_id='new',phase='before-license')


def test_storage_bridge_binds_the_three_actual_native_phases(scratch,monkeypatch):
    from metaclaw_core import owned_storage
    from simulation.adapters.hfss_construction import pcb_line_3d_storage as storage
    descriptor=scratch/'storage-guardian.json';descriptor.write_text('{}')
    monkeypatch.setenv('METACLAW_PCB3D_STORAGE_WATCHDOG',str(descriptor.resolve()))
    calls=[]
    def validate(path,**kwargs):
        calls.append((path,kwargs))
        return {'accepted':True}
    monkeypatch.setattr(owned_storage,'validate_storage_watchdog',validate)
    simir=canonical.bind_v2('a2_e8_mesh0');project=scratch/'project'/'CanonicalDesign.aedt'
    storage.validate_guard(simir,project,run_id='ordered-source-fixture',phase='before-license')
    with storage.owned_guard(simir,project,run_id='ordered-source-fixture'):
        assert [v[1]['phase'] for v in calls]==['before-license','before-analyze']
    assert [v[1]['phase'] for v in calls]==['before-license','before-analyze','after-analyze']
    for path,values in calls:
        assert path==descriptor.resolve()
        assert values['case_root']==scratch.resolve()
        assert values['binding']==dict(run_id='ordered-source-fixture',source_request=simir,policy=storage.policy())
        assert values['limits'].case_bytes==8*1024**3 and values['limits'].case_files==4096
        assert values['limits'].export_bytes==4*1024**3
    with pytest.raises(ValueError,match='explicit ordered'):
        storage.validate_guard(simir,project,run_id='ordered-source-fixture',phase='metadata-only')


def test_historical_serialized_operators_without_raw_matrix_proof_cannot_admit_controls():
    from simulation.adapters.hfss_construction.pcb_line_3d_compare import compare_sensitivity
    refs=[]
    for a,e in v2.PAIRS:
        case=v2.case_id(a,e);s=canonical.bind_v2(case)
        refs.append(dict(schema='metaclaw.pcb3d-complete-raw-reference/2',source=s['metadata']['pcb_line'],
            canonical_binding=s['metadata']['canonical_design'],strict_network_admission=dict(production_parser_passed=True),
            rows=[dict(frequency_hz=f,scattering=[],field_loss_references=[dict(count=n,reference=dict(
                temperature_k=300.15,psd_convention='classical-two-sided-per-Hz',total_loss_admittance_s=[]))for n in(64,128,256,512)])for f in v2.DIRECT_HZ]))
    calls=[]
    with pytest.raises(ValueError,match='raw coherent'):
        compare_sensitivity(refs,lambda op:calls.append(op)or dict(accepted=True))
    assert calls==[]
    bad=deepcopy(refs);bad[0]['rows'].pop(0)
    with pytest.raises(ValueError):compare_sensitivity(bad,lambda op:dict(accepted=True))
    bad=deepcopy(refs);bad[0]['rows'][0]['field_loss_references'].pop()
    with pytest.raises(ValueError):compare_sensitivity(bad,lambda op:dict(accepted=True))
