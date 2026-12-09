"""No-launch completed-reference contracts; synthetic receipts are not evidence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import json
import os
import subprocess
import sys
import pytest
from simulation.adapters.hfss_construction import coax_coupling as coax, coax_recovery
from simulation.adapters.hfss_construction import coax_field_loss_recovery as recovery
from simulation.adapters.hfss_construction import coax_field_loss_run as run, quantities
from simulation.adapters.hfss_construction.backend import load_backend
from simulation.test_hfss_coax_curvature import source
from simulation.test_hfss_coax_dual import profile


@pytest.fixture
def scratch():
    root=Path(__file__).parents[2]/'tmp';root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='coax-loss-recovery-',dir=root)as directory:
        yield Path(directory)


def records():
    original=coax.canonical_input(source())
    simir=deepcopy(original)
    simir['metadata']['coax_coupling']['retained_export']={
        'action':recovery.ACTION,'source_run_root':'C:/synthetic-completed-NOT-native',
        'original_native_run_id':'synthetic-curved-source',
        'host_reconciliation_receipt':'C:/synthetic-handoff.json',
        'rust_helper_executable':'C:/synthetic-rust/coax-field-loss-reference.exe'}
    simir=coax.canonical_input(simir)
    report={'run_id':'synthetic-curved-source','success':True,'stage':'native_sweep_complete',
        'construction':{'accepted':True,'lowered_simir':original},
        'native_reopen':{'verified':True,'coax_global_curvature':{'verified':True}},
        'native_cleanup':{'cleaned':True},'release_desktop':{'api_release_returned_true':True,
            'owned_processes_exit_verified':True,'grpc_listener_closed_verified':True}}
    host={key:True for key in ['success','solver_execution_verified','convergence_verified',
        'terminal_artifacts_verified','process_release_verified']}
    host['native_report']=deepcopy(report)
    values={'original.yaml':original,'report.yaml':report,'host.json':host,
        'preservation.yaml':{'analyze_setup_returned_true':True,'save_returned_true':True,
            'byte_count':123,'project_path':'C:/synthetic-completed-NOT-native/project/CanonicalDesign.aedt'},
        'owner.json':{'protocol':'coax-curved-surface-protocol-02','case':0,
            'normal_completion':True,'native_analyze_launches':1,'stop_reason':None,'terminal':{'active_pids':[]}},
        'handoff.json':{'owned_native_drained':True,'normal_API_cleanup_observed':True,
            'original_process_handles_waited':True,'owned_Job_empty':True,
            'native_inventory':[],'P0_accepted':True}}
    return simir,values,profile().replace(b'Solution Basis Order: 1',b'Solution Basis Order: 2')


def test_valid_completed_source_profile_reaches_real_dispatch_pre_desktop_fence(scratch):
    simir,values,raw=records();backend=load_backend()
    proof=recovery.validate(simir,values,raw,backend)
    assert proof['accepted'] and not proof['fresh_solve_performed']
    assert proof['original_network_physical_admission'] is False
    assert coax.plan(simir)['retained_field_loss_only']
    assert coax_recovery.request(simir)==recovery.request(simir)
    proof=coax_recovery.observe_solution(SimpleNamespace(osolution=SimpleNamespace(
        ListVariations=lambda name:['synthetic-variation'])),SimpleNamespace(name='coax_full_network'),
        {'coax_retained_source_proof':proof})
    # Positive accepted source/profile/solution proof enters the actual runtime
    # dispatcher; the next independent native surface deliberately does not exist.
    with pytest.raises(RuntimeError,match='Desktop registry readback surface'):
        backend.solve_setup_with_resource_contract(SimpleNamespace(),SimpleNamespace(),
            resource_contract={'accepted':True,'request':{'tasks':1,'cores':4,'gpus':0,
                'analyze_gpus_argument':None,'use_auto_settings':False,'blocking':True},
                'canonical_design_binding':{'source_scope':{'design_kind':'uniform_coax'}}},
            host_dso_transaction={'accepted':True,'launch_permitted_by_prelaunch_authority':True,
                'host_terminal_required_after_release':True},
            evidence_policy=backend.setup_evidence_policy_spec(simir['studies'][0]),
            evidence_dir=scratch,run_id='no-native-positive-coherent-reference',
            bound_input_manifest_sha256='',runner_sha256='',
            discrete_profile_contract=proof['profile_contract'],retained_solution_export_only=True,
            coax_retained_export_proof=proof)


@pytest.mark.parametrize('name,path,value',[
    ('report.yaml',['success'],False),('report.yaml',['construction','lowered_simir'],{}),
    ('report.yaml',['native_reopen','coax_global_curvature','verified'],False),
    ('owner.json',['normal_completion'],False),('owner.json',['terminal','active_pids'],[999]),
    ('owner.json',['native_analyze_launches'],0),('handoff.json',['P0_accepted'],False),
    ('preservation.yaml',['save_returned_true'],False),('host.json',['native_report'],{})])
def test_changed_missing_or_foreign_completed_proofs_refuse(name,path,value):
    simir,values,raw=records();target=values[name]
    for key in path[:-1]:target=target[key]
    target[path[-1]]=value
    with pytest.raises(ValueError):recovery.validate(simir,values,raw,load_backend())


def test_physical_source_and_native_profile_cannot_change_for_export():
    simir,values,raw=records()
    changed=deepcopy(simir);changed['metadata']['coax_coupling']['conductivity_s_m']*=.99
    with pytest.raises(ValueError):recovery.validate(changed,values,raw,load_backend())
    for old,new in [(b'Cores: 4',b'Cores: 8'),(b'Type: Manual',b'Type: Automatic'),
                    (b'Solution Basis Order: 2',b'Solution Basis Order: 1')]:
        with pytest.raises(ValueError):recovery.validate(simir,values,raw.replace(old,new),load_backend())


@pytest.mark.parametrize('name',['analyze','analyze_setup','Analyze','AnalyzeAll','InsertSetup',
    'create_setup','create_linear_count_sweep','mesh','modeler'])
def test_postprocess_proxy_has_no_solve_setup_sweep_or_mesh_surface(name):
    def forbidden(*args,**kwargs):raise AssertionError('A forbidden native call was reached')
    proxy=run.PostprocessOnly(SimpleNamespace(**{name:forbidden}))
    with pytest.raises(ValueError):getattr(proxy,name)
    assert proxy.attempted


def test_native_design_analysis_and_mesh_modules_are_unreachable():
    def forbidden(*args,**kwargs):raise AssertionError('Native mutator reached')
    proxy=run.PostprocessOnly(SimpleNamespace(odesign=SimpleNamespace(Analyze=forbidden,
        AnalyzeAll=forbidden,GetModule=forbidden)))
    for name in ['Analyze','AnalyzeAll']:
        with pytest.raises(ValueError):getattr(proxy.odesign,name)
    for module in ['AnalysisSetup','MeshSetup']:
        with pytest.raises(ValueError):proxy.odesign.GetModule(module)


def header(frequency='2e9',precision='Float'):
    return "\n".join(["$begin 'Header'",'NumSources=2',"BigEndian=false","DataFormat='BINARY'",
        "DataPrecision='"+precision+"'",'Frequency='+frequency,
        "Source_1='Port_1__Mode_1'","Source_2='Port_2__Mode_1'","$end 'Header'",''])


def test_actual_saved_field_header_units_precision_source_vectors_and_underflow(scratch):
    project=scratch/'CanonicalDesign.aedt';project.write_text('not read as geometry in this header test')
    directory=scratch/'CanonicalDesign.aedtresults/fields';directory.mkdir(parents=True)
    (directory/'fields.evtrs').write_text(header('2000MHz'))
    for i in range(2):(directory/('fields.evtrs_'+str(i))).write_bytes(b'explicit synthetic binary vector')
    result=run.saved_storage(project,2e9,quantities=quantities)
    assert result['verified'] and result['precision_context']=='IEEE-binary32-complex-components'
    assert result['precision_interpretation_verified']is False
    assert all(v['native_frequency_storage_context_verified']is False for v in result['headers'])
    for frequency,precision in [('2000000001','Float'),('nan','Float'),('1e-999','Float'),('2e9','Double')]:
        (directory/'fields.evtrs').write_text(header(frequency,precision))
        with pytest.raises(ValueError):run.saved_storage(project,2e9,quantities=quantities)
    (directory/'fields.evtrs').write_text(header());(directory/'fields.evtrs_1').unlink()
    with pytest.raises(ValueError):run.saved_storage(project,2e9,quantities=quantities)


def test_generated_reference_preflight_has_no_site_packages_or_native_calls(scratch):
    from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
    (scratch/'runner.py').write_text(render_hfss_pyaedt_script(),encoding='utf-8')
    (scratch/'source.json').write_text(json.dumps(records()[0]),encoding='utf-8')
    code='''import importlib.util,json,sys
from pathlib import Path
root=Path.cwd();spec=importlib.util.spec_from_file_location('isolated_coherent_reference',root/'runner.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
evidence=root/'evidence';evidence.mkdir()
result=module.main(['--input',str(root/'source.json'),'--project',str(root/'CanonicalDesign.aedt'),'--preflight','--version','2024.2','--evidence-dir',str(evidence)])
report=module.native_data.loads((evidence/'hfss-run-report.yaml').read_bytes())
checks={v['name']:v for v in report['checks']}
for name in ['generic_native_solve_profile_admissible','setup_lowering_contracts_valid','outputs_lowering_valid','source_boundary_lowering_valid']:
    assert checks[name]['success'],(name,checks[name])
assert not any(n=='simulation' or n.startswith('simulation.') for n in sys.modules)
assert result in(0,2)
print(json.dumps({'isolated':True,'native_launches':0,'site_packages_enabled':not sys.flags.no_site}))
'''
    result=subprocess.run([sys.executable,'-S','-c',code],cwd=scratch,
        env=dict(os.environ,PYTHONPATH=''),capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    assert json.loads(result.stdout.splitlines()[-1])=={
        'isolated':True,'native_launches':0,'site_packages_enabled':False}
