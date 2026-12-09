"""No-launch partial-checkpoint contracts; synthetic records are not native evidence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
from simulation.adapters.hfss_construction import coax_coupling as coax,coax_resume as resume
from simulation.adapters.hfss_construction.backend import load_backend
from simulation.test_hfss_coax_dual import source


@pytest.fixture
def tmp_path():
    import tempfile
    root=Path(__file__).parents[2]/'tmp';root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='coax-resume-test-',dir=root) as path:
        yield Path(path)


def records():
    s=source();s['metadata']['coax_coupling']['numerical_accuracy']=coax.second_order_hints()
    s['studies'][0]['solver_hints']['evidence_policy'].update(basis_order=2,max_delta_s=1e-5)
    original=coax.canonical_input(s);simir=deepcopy(original)
    simir['metadata']['coax_coupling']['retained_resume']=dict(action=resume.ACTION,
        source_run_root='C:/synthetic-coax-NOT-native',original_native_run_id='synthetic-old-run',
        host_reconciliation_receipt='C:/synthetic-cleanup.json')
    simir=coax.canonical_input(simir)
    owner=dict(stop_reason='engine300s_deadline',native_analyze_launches=1,charged_engine_seconds=300,
        normal_completion=False,terminal=dict(active_pids=[]),phase_events=[dict(phase=p)for p in ['native_start','native_build','native_readback','native_solve']])
    host=dict(native_inventory=[],original_owned_job_empty=True,reconciliation=dict(accepted_host_state=True,status='already_restored'))
    launch=dict(run_id='synthetic-old-run',run_root='C:/synthetic-coax-NOT-native')
    conv=["$begin 'EMConvergenceData'","IsConverged=true","MaxPasses='12'","MinPasses='2'",
        "ConvTarget='1E-05'","ConvTargetConsecPasses='2'","ConvCurrentConsecPasses='2'"]
    for i in range(1,11):conv.extend(["$begin 'QuantityValues'",f'PassNo={i}',"Intrinsics=''",'MaxMagDeltaS(0.000001, 0)',"$end 'QuantityValues'"])
    conv.append("$end 'EMConvergenceData'")
    profile='\n'.join("ProfileItem('Data Transfer', 0, 0, 0, 0, 0, 'Adaptive Pass %d')"%i for i in range(1,11))+'\nAdaptive Passes converged'
    summaries=[('\n'.join([f'Frequency {f}','Success 1','NumTets 18245','MatrixSize 341648','NumCores 4','NumTasks 1','BasisOrder 2'])).encode()for f in [12000000000,14000000000]]
    return simir,original,owner,host,launch,'\n'.join(conv).encode(),profile.encode(),summaries


def test_only_original_partial_source_and_observed_later_cleanup_can_resume():
    args=records();proof=resume.validate_proofs(*args)
    assert proof['accepted'] and proof['new_analyze_required'] and not proof['original_analyze_completed']
    assert not proof['original_normal_api_cleanup_observed'] and not proof['independent_new_mesh']
    for index,path,value in [(2,['terminal','active_pids'],[123]),(2,['stop_reason'],'different failure'),
        (2,['normal_completion'],True),(3,['reconciliation','accepted_host_state'],False),
        (3,['native_inventory'],[{'pid':1}]),(4,['run_id'],'foreign-run'),(4,['run_root'],'C:/foreign')]:
        changed=deepcopy(args);target=changed[index]
        for key in path[:-1]:target=target[key]
        target[path[-1]]=value
        with pytest.raises(ValueError):resume.validate_proofs(*changed)
    changed=deepcopy(args);changed[0]['studies'][0]['mesh']['local_refinements'][0]['max_cell_size']['value']*=.9
    with pytest.raises(ValueError):resume.validate_proofs(*changed)
    changed=deepcopy(args);changed[0]['studies'][0]['solver_hints']['evidence_policy']['max_delta_s']=1e-4
    with pytest.raises(ValueError):resume.validate_proofs(*changed)


def test_native_quantity_formats_and_genuine_changes_at_resume_caller():
    args=records()
    for literal in [b'0.000010',b'1.0000000000000001e-5']:
        changed=list(args);changed[5]=args[5].replace(b"ConvTarget='1E-05'",b"ConvTarget='"+literal+b"'")
        assert resume.validate_proofs(*changed)['accepted']
    for literal in [b'0.00002',b'nan',b'1e-999']:
        changed=list(args);changed[5]=args[5].replace(b"ConvTarget='1E-05'",b"ConvTarget='"+literal+b"'")
        with pytest.raises(ValueError):resume.validate_proofs(*changed)
    changed=deepcopy(args);changed[7][0]=changed[7][0].replace(b'12000000000',b'1.2e10')
    assert resume.validate_proofs(*changed)['accepted']
    for literal in [b'12000000001',b'nan',b'1e-999']:
        changed=deepcopy(args);changed[7][0]=changed[7][0].replace(b'12000000000',literal)
        with pytest.raises(ValueError):resume.validate_proofs(*changed)
    changed=list(args);changed[5]=args[5].replace(b'IsConverged=true',b'IsConverged=false')
    with pytest.raises(ValueError):resume.validate_proofs(*changed)
    changed=list(args);changed[6]=b'no completed source adaptive pass roster'
    with pytest.raises(ValueError):resume.validate_proofs(*changed)


def test_forbidden_resume_action_refuses_before_copy_or_native_access(tmp_path):
    class Forbidden:
        def __getattr__(self,key):raise AssertionError('Native/copy action before source refusal: '+key)
    s=records()[0]
    for action in ['analyze','mesh','reopen_completed_dual_sweep_only','resume_changed_mesh']:
        changed=deepcopy(s);changed['metadata']['coax_coupling']['retained_resume']['action']=action
        assert not coax.plan(changed)['accepted']
        with pytest.raises(ValueError):resume.copy_checkpoint(changed,{},tmp_path/'CanonicalDesign.aedt',Forbidden())
        assert not (tmp_path/'CanonicalDesign.aedt').exists()
    changed=deepcopy(s);changed['metadata']['coax_coupling']['retained_resume']['allow_rebuild']=True
    with pytest.raises(ValueError):resume.request(changed)
    changed=deepcopy(s);changed['metadata']['coax_coupling']['retained_export']={}
    with pytest.raises(ValueError):resume.request(changed)


def test_loaded_old_or_foreign_project_path_refuses_before_any_Analyze(tmp_path):
    old=tmp_path/'old';new=tmp_path/'new';old.mkdir();new.mkdir()
    proof=dict(original_project_path=str(old/'CanonicalDesign.aedt'))
    class Project:
        def GetPath(self):return str(old)
        def GetName(self):return 'CanonicalDesign'
        def __getattr__(self,key):raise AssertionError('Forbidden native call '+key)
    hfss=SimpleNamespace(oproject=Project(),results_directory=str(old/'CanonicalDesign.aedtresults'))
    with pytest.raises(ValueError):resume.verify_loaded_paths(hfss,new/'CanonicalDesign.aedt',proof)
    hfss.oproject.GetPath=lambda:str(new)
    with pytest.raises(ValueError):resume.verify_loaded_paths(hfss,new/'CanonicalDesign.aedt',proof)
    hfss.results_directory=str(new/'CanonicalDesign.aedtresults')
    assert resume.verify_loaded_paths(hfss,new/'CanonicalDesign.aedt',proof)['uncached_project_GetPath_verified']


def test_unchanged_expected_p2_setup_records_match_original_saved_checkpoint():
    # Pure source projection; no native object or API is constructed.
    simir=records()[0];records_=resume.expected_setup_records(simir,load_backend())
    assert records_[0]['setup_update_returned_true'] is False
    props=records_[0]['setup_policy']['expected_props']
    assert props['BasisOrder']==2 and props['MaxDeltaS']==1e-5 and props['PortAccuracy']==.25
    assert [v['name']for v in records_[0]['frequency_sweeps']]==['ObservationFields','AllHarmonics']


def test_pinned_analyze_default_preserves_saved_mesh_without_native_call():
    import inspect
    from ansys.aedt.core import Hfss
    assert inspect.signature(Hfss.analyze_setup).parameters['revert_to_initial_mesh'].default is False


