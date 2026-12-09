"""Closed PCB native API/dispatcher boundaries, using source observations only."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import pytest
from simulation.adapters.hfss_construction import pcb_line_canonical as canonical
from simulation.adapters.hfss_construction import pcb_line_contract as source
from simulation.adapters.hfss_construction import pcb_line_resources as resources
from simulation.adapters.hfss_construction import canonical_design, data_protocol
from simulation.test_hfss_pcb_line import NativeFixture, native_text


@pytest.fixture
def scratch():
    with tempfile.TemporaryDirectory(prefix='pcb-hooks-',dir=Path(__file__).parents[2]/'tmp') as directory:
        yield Path(directory)


@pytest.mark.parametrize('case',source.CASES)
def test_authenticated_canonical_projection_has_only_one_removed_block(case):
    value=canonical.bind(case)
    assert canonical.projection(value)==source.source(case)
    assert canonical_design.validate_design(value)['kind']==canonical.KIND
    assert canonical_design.purpose_for(canonical.KIND)==canonical_design.PURPOSE
    assert canonical.plan(value)['accepted']==case.startswith('ports_')
    assert not canonical.plan(value)['physical_qualified']


@pytest.mark.parametrize('value',[True,float('nan'),float('inf'),0.,3.049])
def test_resealed_changed_source_cannot_acquire_canonical_authority(value):
    simir=canonical.bind('ports_coarse')
    simir['metadata']['pcb_line']['length_mm']=value
    simir['metadata']['canonical_design']['request']={'fixture':deepcopy(simir['metadata']['pcb_line'])}
    if isinstance(value,float) and not __import__('math').isfinite(value):
        with pytest.raises(ValueError):canonical.projection(simir)
    else:
        simir['metadata']['canonical_design']['request_sha256']=data_protocol.canonical_sha256(simir['metadata']['canonical_design']['request'])
        with pytest.raises(ValueError):canonical.projection(simir)


def test_resealed_request_bool_and_foreign_study_cannot_borrow_source_authority():
    simir=canonical.bind('ports_coarse')
    binding=simir['metadata']['canonical_design']
    binding['request']['fixture']['dut']['self_heating']=1
    binding['request_sha256']=data_protocol.canonical_sha256(binding['request'])
    with pytest.raises(ValueError):canonical.projection(simir)
    simir=canonical.bind('ports_coarse');study=deepcopy(simir['studies'][0]);study['frequency']['value']=1.
    with pytest.raises(ValueError):canonical_design.discrete_source_contract(study,{'native_source_order':list(range(6))},simir)


@pytest.mark.parametrize('case',['ports_coarse','ports_fine'])
def test_distinct_typed_2d_resources_and_six_natural_modes(case):
    simir=canonical.bind(case);native=NativeFixture(case)
    binding=canonical.source_registry(native,simir)
    assert binding['native_source_order']==[f'{p}:{i}'for p in('P1','P2')for i in(1,2,3)]
    assert not binding['incident_power_assignment_applied']
    contract=canonical_design.discrete_source_contract(simir['studies'][0],binding,simir)
    assert contract['schema']==resources.SCHEMA and resources.admitted_resource_setup(contract,resources.setup_policy(simir)['props'])
    foreign=deepcopy(binding);foreign['schema']='metaclaw.hfss-ports-only-source-registry/1'
    with pytest.raises(ValueError):canonical_design.discrete_source_contract(simir['studies'][0],foreign,simir)
    assert contract['triangle_refinement']==dict(minimum=source.declaration(case)['port_min_triangles'],maximum=source.declaration(case)['port_max_triangles'])
    bad=deepcopy(contract);bad['allocated_cores']=True
    assert not resources.admitted_resource_setup(bad,resources.setup_policy(simir)['props'])
    native.registry.extend(['P3:1','Wave Port'])
    with pytest.raises(ValueError):canonical.source_registry(native,simir)
    assert not resources.convergence({},[])['accepted']


@pytest.mark.parametrize('case',['ports_coarse','ports_fine'])
def test_pcb_profile_dispatch_requires_actual_2d_phase_both_port_counts_and_bound_identity(case):
    from simulation.test_hfss_coax_ports_only import profile
    from simulation.adapters.hfss_construction.backend import load_backend
    contract=resources.contract(case);count=contract['triangle_refinement']['minimum']
    raw=profile().replace(b'coax_ports_only',b'pcb_line').replace(b'    Stop Time:',
        f'    P1 Triangles: {count}, P2 Triangles: {count}\n    Stop Time:'.encode())
    def assess(value):
        return load_backend().assess_fresh_canary_resource_profile(value,expected_project='CanonicalDesign',
            expected_design='HFSSDesign1',expected_setup='pcb_line',expected_frequency='14010MHz',
            minimum_adaptive_passes=0,discrete_profile_contract=contract)
    accepted=assess(raw)
    assert accepted['accepted'] and accepted['observed']['native_2d_process_completion_verified']
    assert not accepted['observed']['native_2d_convergence_verified']
    assert not assess(raw.replace(b'pcb_line',b'foreign'))['accepted']
    assert not assess(raw.replace(f'P2 Triangles: {count}'.encode(),b'P2 Triangles: 1'))['accepted']
    assert not assess(raw.replace(b'    Stop Time:',b'  Matrix Solve  forbidden3D\n    Stop Time:'))['accepted']


@pytest.mark.parametrize('case',['mesh0','mesh1','mesh2','air_control'])
def test_three_dimensional_source_is_constructible_but_explicitly_not_analyzable(case):
    simir=canonical.bind(case)
    assert canonical.projection(simir)==source.source(case)
    with pytest.raises(ValueError,match='PCB3D Analyze pending'):canonical.require_ports_only(simir)
    with pytest.raises(ValueError):resources.from_source(simir,excitation_count=2)


def test_actual_saved_before_and_independent_fresh_source_observation_are_both_required(scratch):
    from simulation.adapters.hfss_construction.pcb_line_lowering import save_and_verify
    simir=canonical.bind('ports_coarse');native=NativeFixture('ports_coarse');path=scratch/'original.aedt'
    native.save_project=lambda name:Path(name).write_bytes(native_text(native))>0
    before=save_and_verify(native,canonical.projection(simir),path,phase='saved_before_reopen',material_bindings=native.material_bindings())
    with pytest.raises(ValueError,match='saved-before'):canonical.verify_reopened(native,simir,path,{})
    fresh=NativeFixture('ports_coarse')
    result=canonical.verify_reopened(fresh,simir,path,dict(pcb_line_saved=before,pcb_line_construction={'native_source_geometry':{'material_bindings':native.material_bindings()}}))
    assert result['verified'] and result['phase']=='fresh_reopen_before_analyze'
    fresh.material_data['substrate'][2]='4.0'
    with pytest.raises(ValueError):canonical.verify_reopened(fresh,simir,path,dict(pcb_line_saved=before,pcb_line_construction={'native_source_geometry':{'material_bindings':native.material_bindings()}}))


def test_workflow_calls_pcb_lowerer_and_new_save_once_without_generic_duplication(monkeypatch,scratch):
    from simulation.adapters.hfss_construction import workflow,pcb_line_lowering
    from simulation.adapters.hfss_construction.backend import load_backend
    backend=load_backend();app=SimpleNamespace(modeler=SimpleNamespace(object_names=[]))
    monkeypatch.setattr(workflow,'set_native_length_unit',lambda *a:dict(verified=True))
    monkeypatch.setattr(backend,'create_design_parameters',lambda *a:[])
    calls=[]
    def lower(hfss,plain,helper,context):
        calls.append('lower');assert plain==source.source('ports_coarse')
        context['objects']['signal']=['signal']
        return dict(materials={'literal_material_assignments':[]},geometry={'mesh_refinements':[]},
            boundaries={},ports={'port_excitations':[]},setups={'setups':[]},native_source_geometry={'material_bindings':{'explicit_wiring_fixture':True}})
    def save(hfss,plain,path,*,phase,material_bindings):
        calls.append('save');assert not path.exists() and phase=='saved_before_reopen'
        assert material_bindings=={'explicit_wiring_fixture':True}
        path.write_bytes(b'closed-source-fixture');return dict(verified=True,phase=phase)
    monkeypatch.setattr(pcb_line_lowering,'apply',lower)
    monkeypatch.setattr(pcb_line_lowering,'save_and_verify',save)
    result=workflow.build_one(app,canonical.bind('ports_coarse'),scratch,scratch/'project.aedt',backend=backend)
    assert calls==['lower','save'] and result['accepted']
    assert result['node_object_map']=={'signal':['signal']} and result['pcb_line_saved']['verified']


@pytest.mark.parametrize('case',['ports_coarse','air_control'])
def test_actual_pcb_boolean_consumer_preserves_native_tools_and_exact_source_map(case):
    from simulation.adapters.hfss_construction.backend import load_backend
    h=load_backend();simir=canonical.bind(case);calls=[]
    names=[node['id'] for node in simir['nodes']]
    class Modeler(dict):
        def subtract(self,target,tool,*,keep_originals):
            assert keep_originals is True;calls.append((target,tool));return True
    modeler=Modeler({name:SimpleNamespace(name=name)for name in names});modeler.object_names=names
    modeler.oeditor=SimpleNamespace(GetObjectsInGroup=lambda group:list(names))
    objects=dict(modeler);before=dict(objects)
    result=h.apply_boolean_relations(SimpleNamespace(modeler=modeler),simir,objects)
    assert len(calls)==len(simir['relations']) and set(objects)==set(before)
    assert all(row['call']['keep_originals'] is True and not row['source_consumed']
        and row['retained_tool_readback']['cached_properties_used']is False for row in result)
    modeler.oeditor=SimpleNamespace(GetObjectsInGroup=lambda group:['air'])
    with pytest.raises(RuntimeError,match='actual native group'):h.apply_boolean_relations(SimpleNamespace(modeler=modeler),simir,dict(before))


@pytest.mark.parametrize('change',['target','extra','kind','flag'])
def test_pcb_retained_boolean_plan_refuses_foreign_unbound_or_coerced_source(change):
    simir=canonical.bind('ports_coarse')
    if change=='target':simir['relations'][0]['target']='signal'
    elif change=='extra':simir['relations'].append(deepcopy(simir['relations'][0]))
    elif change=='kind':simir['metadata']['canonical_design']['kind']='unbound'
    else:simir['relations'][0]['properties']['keep_originals']=1
    with pytest.raises(ValueError):canonical.boolean_plan(simir)


@pytest.mark.parametrize('unit,value,expected',[('Np/m',2.,2.),('per_mm',.002,2.),('rad/mm',.002,2.)])
def test_pcb_gamma_caller_preserves_six_identities_units_and_source_binding(scratch,unit,value,expected):
    from simulation.adapters.hfss_construction.pcb_line_gamma import export_gamma
    from simulation.adapters.hfss_construction.port_gamma import EXPRESSIONS
    native=NativeFixture('ports_fine');calls=[]
    data=SimpleNamespace(primary_sweep='Freq',expressions=EXPRESSIONS,primary_sweep_values=[14.01],
        units_sweeps={'Freq':'GHz'},units_data={e:unit for e in EXPRESSIONS},
        get_expression_data=lambda e,**kw:([14.01],[value]))
    native.post=SimpleNamespace(available_report_quantities=lambda **kw:EXPRESSIONS,
        get_solution_data_per_variation=lambda **kw:calls.append(kw)or data)
    original=native.odesign.GetModule
    native.odesign=SimpleNamespace(GetModule=lambda name:SimpleNamespace(GetAvailableSolutions=lambda category:['pcb_line : PortOnly']) if name=='ReportSetup' else original(name))
    result=export_gamma(native,canonical.bind('ports_fine'),'pcb_line',scratch/'gamma.json',run_id='source-only',project_path=scratch/'native.aedt')
    saved=json.loads(Path(result['spectrum_path']).read_text())
    assert len(saved['modes'])==6 and all(row['alpha_per_m']==expected for row in saved['modes'])
    assert saved['case']=='ports_fine' and 'geometry'not in saved
    assert calls[0]['setup_sweep_name']=='pcb_line : PortOnly' and calls[0]['context']==[]


@pytest.mark.parametrize('bad',['nan','1e-999','1e999',True])
def test_shared_gamma_codec_refuses_nonfinite_underflow_overflow_or_bool(bad):
    from simulation.adapters.hfss_construction.port_gamma import gamma_si,GAMMA_SI_STORAGE
    with pytest.raises(ValueError):gamma_si(bad,1.,'Np/m',storage_context=GAMMA_SI_STORAGE)


def test_generated_pcb_preflight_has_no_host_imports_site_packages_or_native_calls(scratch):
    from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
    (scratch/'runner.py').write_text(render_hfss_pyaedt_script(),encoding='utf-8')
    for case in ('ports_coarse','ports_fine'):
        (scratch/(case+'.json')).write_text(json.dumps(canonical.bind(case)),encoding='utf-8')
    code='''import importlib.util,json,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('isolated',Path('runner.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
for case in ['ports_coarse','ports_fine']:
 s=json.loads(Path(case+'.json').read_text());assert m.generic_native_solve_acceptance_plan(s)['accepted']
 assert m.setup_evidence_policy_spec(s['studies'][0])['props']['SolveType']=='PortsOnly'
 assert m.inline_resource_policy_spec(s['studies'][0])['valid']
 evidence=Path(case+'-evidence');evidence.mkdir()
 result=m.main(['--input',str(Path(case+'.json').resolve()),'--project',str(Path(case+'.aedt').resolve()),'--preflight','--version','2024.2','--evidence-dir',str(evidence.resolve())])
 report=m.native_data.loads((evidence/'hfss-run-report.yaml').read_bytes());checks={row['name']:row for row in report['checks']}
 for name in ['generic_native_solve_profile_admissible','setup_lowering_contracts_valid','outputs_lowering_valid','source_boundary_lowering_valid']:assert checks[name]['success'],checks[name]
 assert not any(n=='simulation' or n.startswith('simulation.') for n in sys.modules)
print('isolated-pcb-preflight-pass')
'''
    result=subprocess.run([sys.executable,'-S','-c',code],cwd=scratch,env=dict(os.environ,PYTHONPATH=''),capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    assert result.stdout.strip().endswith('isolated-pcb-preflight-pass')
