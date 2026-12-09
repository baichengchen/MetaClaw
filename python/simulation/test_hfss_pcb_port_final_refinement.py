"""Versioned final-pair contracts with inert observations, never native physics."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json,os,subprocess,sys
import pytest
from simulation.adapters.hfss_construction import pcb_port_mesh_refinement as m,pcb_line_canonical as canonical
from simulation.adapters.hfss_construction import pcb_line_resources as resources,pcb_line_readback as readback
from simulation.adapters.hfss_construction import data_protocol
from simulation.test_hfss_pcb_port_refinement_evidence import records
from simulation.test_hfss_pcb_port_observation import actual_summary


def final_records(tmp_path):
    values=records(tmp_path);case=m.ADDITIONAL_CASES[0];source=canonical.bind_port_refinement(case)
    row=deepcopy(values[-1]);row.update(case=case,source_request=source,run_id='analytic-inert-3',
        project_path=str(tmp_path/'3/board.aedt'),actual_triangle_counts={'P1':25000,'P2':25001})
    row['Zo_observation']=actual_summary(tmp_path/'3',source=source['metadata']['canonical_design']['request_sha256'])
    for mode in row['Zo_observation']['datasets'][0]['modes']:mode['real_ohm']=[50.003]
    row['Gamma_spectrum'].update(case=case,source=source['metadata']['pcb_line'],native_run_id=row['run_id'],project_path=row['project_path'])
    values.append(row)
    # The original coarse protocol actually fails in this analytic fixture.
    # Its complete raw level remains required even though final2pairs can pass.
    values[0]['Zo_observation']['datasets'][0]['modes'][0]['real_ohm']=[60.]
    return values


def test_old_case_roster_source_actions_and_protocol_remain_v1():
    assert m.CASES==('a2_e8_ports_refine_4k8k','a2_e8_ports_refine_8k16k')
    assert m.TRIANGLES==((4000,8000),(8000,16000))
    for case in m.CASES:
        source=canonical.bind_port_refinement(case);d=source['metadata']['pcb_line']
        assert d['schema']==m.SCHEMA and m.operation(case)['action']==m.ACTION
        assert d['independent_modal_mesh_refinement']==dict(schema=m.EVIDENCE,Zo_relative_tolerance=.00025,
            Gamma_relative_tolerance=.005,Gamma_component_floor_per_m=1e-9,both_consecutive_pairs_required=True,
            native_stopping_reason_verified=False)


def test_new16k32k_exact_source_embedded_lowering_resource_and_native_shaped_readback(tmp_path):
    from simulation.simir import validate_simir
    from simulation.adapters.hfss_construction.backend import load_backend
    from simulation.test_hfss_pcb3d import fixture,saved
    case=m.ADDITIONAL_CASES[0];s=canonical.bind_port_refinement(case);plain=canonical.projection(s)
    old=m.base.source(m.COARSE)
    for key in('units','frames','nodes','relations','materials','excitations'):assert plain[key]==old[key]
    d=plain['metadata']['pcb_line'];assert d['schema']==m.SCHEMA_V2 and d['port_accuracy_percent']==.025
    assert d['independent_modal_mesh_refinement']['required_final_case_roster']==list(m.FINAL_CASES)
    assert not validate_simir(s)and canonical.plan(s)['accepted']
    policy=load_backend().setup_evidence_policy_spec(plain['studies'][0])
    assert (policy['props']['PortMinTri'],policy['props']['PortMaxTri'])==(16000,32000)
    assert policy['props']['UseABCOnPort']is True and policy['props']['PortAccuracy']==.025
    assert resources.admitted_resource_setup(resources.from_source(s,excitation_count=6),policy['props'])
    n=fixture(m.COARSE);n.source=plain;n.d=d
    observed=readback.observe(n,plain,source_contract=m,material_bindings=n.material_bindings())
    raw=saved(n)
    for phase in('saved_before_reopen','fresh_reopen_before_analyze','fresh_reopen_after_analyze'):
        assert readback.verify_saved(raw,plain,observed,phase=phase,source_contract=m)['verified']
    for a,b in[(b'PortMinTri=16000',b'PortMinTri=8000'),(b'PortMaxTri=32000',b'PortMaxTri=16000')]:
        assert a in raw
        with pytest.raises(ValueError):readback.verify_saved(raw.replace(a,b),plain,observed,
            phase='fresh_reopen_after_analyze',source_contract=m)


@pytest.mark.parametrize('fault',['schema','action','evidence','min','max','accuracy','geometry','physics'])
def test_co_mutated_new_source_cannot_change_closed_controls(fault):
    s=canonical.bind_port_refinement(m.ADDITIONAL_CASES[0]);d=s['metadata']['pcb_line'];r=s['metadata']['canonical_design']['request']
    if fault=='schema':d['schema']=m.SCHEMA
    elif fault=='action':r['port_refinement']['action']=m.ACTION
    elif fault=='evidence':r['port_refinement']['evidence_kind']=m.EVIDENCE
    elif fault=='min':d['port_min_triangles']=15999
    elif fault=='max':d['port_max_triangles']=64000
    elif fault=='accuracy':d['port_accuracy_percent']=.026
    elif fault=='geometry':s['nodes'][0]['geometry']['parameters']['size'][0]+=.01
    else:d['copper_sigma_s_m']=57e6
    r['fixture']=deepcopy(d);s['metadata']['canonical_design']['request_sha256']=data_protocol.canonical_sha256(r)
    with pytest.raises(ValueError):canonical.projection(s)


def test_full_roster_all18_rows_and_failed_original_protocol_are_preserved(tmp_path):
    values=final_records(tmp_path);before=deepcopy(values);out=m.compare_final_measurements(values)
    assert values==before and out['accepted']and out['independent_modal_mesh_refinement_verified']
    assert out['schema']==m.EVIDENCE_V2 and out['required_final_case_roster']==list(m.FINAL_CASES)
    assert len(out['all_adjacent_pairs'])==3 and sum(len(v['rows'])for v in out['all_adjacent_pairs'])==18
    assert not out['original_three_level_protocol']['accepted']
    assert out['all_adjacent_pairs'][0]==out['original_three_level_protocol']['pairs'][0]
    assert not out['all_adjacent_pairs'][0]['accepted']and all(v['accepted']for v in out['all_adjacent_pairs'][1:])
    for key in('native_2d_convergence_verified','native_stopping_reason_verified','physical_qualified'):assert out[key]is False


@pytest.mark.parametrize('index',[1,2,3])
def test_any_one_final_level_mode_failure_cannot_be_selected_away(tmp_path,index):
    values=final_records(tmp_path);values[index]['Zo_observation']['datasets'][0]['modes'][5]['real_ohm'][0]+=1.
    out=m.compare_final_measurements(values)
    assert not out['accepted']and len(out['all_adjacent_pairs'])==3
    assert any(not p['rows'][5]['accepted']for p in out['all_adjacent_pairs'][1:])


@pytest.mark.parametrize('fault',['dropcoarse','dropmode','reorder','sameid','falseclosure','weakalpha','nan','unit','promote'])
def test_original_identity_units_weak_components_and_closure_gates_still_refuse(tmp_path,fault):
    v=final_records(tmp_path)
    if fault=='dropcoarse':v=v[1:]
    elif fault=='dropmode':v[3]['Zo_observation']['datasets'][0]['modes'].pop()
    elif fault=='reorder':v[2],v[3]=v[3],v[2]
    elif fault=='sameid':v[3]['run_id']=v[2]['run_id']
    elif fault=='falseclosure':v[3]['closure_proof']['fresh_P0_clean']=False
    elif fault=='weakalpha':v[3]['Gamma_spectrum']['modes'][0]['alpha_per_m']+=.001
    elif fault=='nan':v[3]['Zo_observation']['datasets'][0]['modes'][0]['real_ohm']=[float('nan')]
    elif fault=='unit':v[3]['Zo_observation']['datasets'][0]['modes'][0]['storage_unit']='mOhm'
    elif fault=='promote':v[3]['native_stopping_reason_verified']=True
    if fault=='weakalpha':assert not m.compare_final_measurements(v)['accepted']
    else:
        with pytest.raises(ValueError):m.compare_final_measurements(v)


def test_v1_consumer_still_refuses_new_final_case_as_its_third_level(tmp_path):
    v=final_records(tmp_path)
    with pytest.raises(ValueError):m.compare_measurements([v[0],v[1],v[3]])


def test_new_case_stdlib_host_roundtrip_requires_real2_guard_and_exact_schema(tmp_path):
    from metaclaw_hfss.runtime import pcb_storage,design_host
    source=canonical.bind_port_refinement(m.ADDITIONAL_CASES[0]);root=tmp_path/'case'
    plan=pcb_storage.host_plan(source,root,root.with_name(root.name+'-host'))
    request=dict(schema=design_host.SCHEMA,simir=source,run_root=str(root),allow_launch=True,
        timeout_seconds=2100,descriptor={},source_files={},pcb_storage_plan=plan)
    design_host.validate_request(request);assert plan['schema']==pcb_storage.HOST_SCHEMA and 'phase_profile'not in plan
    for fault in('missing','oldschema','borrowed3'):
        bad=deepcopy(request)
        if fault=='missing':del bad['pcb_storage_plan']
        elif fault=='oldschema':bad['simir']['metadata']['pcb_line']['schema']=m.SCHEMA
        else:bad['pcb_storage_plan']['schema']=pcb_storage.HOST_SCHEMA_V3
        with pytest.raises(ValueError):design_host.validate_request(bad)


def test_standalone_no_site_reaches32000_but_does_not_admit_missing_native_tuple(tmp_path):
    from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
    (tmp_path/'runner.py').write_text(render_hfss_pyaedt_script(),encoding='utf-8')
    (tmp_path/'input.json').write_text(json.dumps(canonical.bind_port_refinement(m.ADDITIONAL_CASES[0])))
    code='''import importlib.util,json,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('isolated',Path('runner.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
s=json.loads(Path('input.json').read_text());assert m.generic_native_solve_acceptance_plan(s)['accepted']
p=m.setup_evidence_policy_spec(s['studies'][0]);assert p['props']['PortMinTri']==16000 and p['props']['PortMaxTri']==32000
Path('evidence').mkdir();m.main(['--input',str(Path('input.json').resolve()),'--project',str(Path('input.aedt').resolve()),'--preflight','--version','2024.2','--evidence-dir',str(Path('evidence').resolve())])
r=m.native_data.loads(Path('evidence/hfss-run-report.yaml').read_bytes());checks={v['name']:v for v in r['checks']}
for name in ['generic_native_solve_profile_admissible','setup_lowering_contracts_valid','outputs_lowering_valid','source_boundary_lowering_valid']:assert checks[name]['success'],checks[name]
assert r['preflight']is True and r['success']is False and r['release_desktop']['attempted']is False
assert {v['name']for v in r['checks']if v['success']is not True}=={'mesh_policy_recommendations_reviewed','runtime_contract_exact','aedt_transport_compatibility','pyaedt_hfss_importable'}
assert not any(n=='simulation'or n.startswith('simulation.')for n in sys.modules)
print('isolated-final-port-preflight-pass')
'''
    out=subprocess.run([sys.executable,'-S','-c',code],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=''),capture_output=True,text=True,timeout=60)
    assert out.returncode==0,out.stdout+'\n'+out.stderr
    assert out.stdout.strip().endswith('isolated-final-port-preflight-pass')
