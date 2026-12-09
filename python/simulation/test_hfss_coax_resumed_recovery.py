"""Synthetic two-owner resource/recovery regressions; no native execution."""
from copy import deepcopy
from pathlib import Path
import pytest
from simulation.adapters.hfss_construction import coax_coupling as coax,coax_resume as resume
from simulation.adapters.hfss_construction import coax_resume_resources as resources,coax_resumed_recovery as recovery,data_protocol
from simulation.adapters.hfss_construction.backend import load_backend
from simulation.test_hfss_coax_resume import records as partial_records


def composed_profile():
    identity=['HFSS Profile',' Project: CanonicalDesign',' Design: HFSSDesign1',' Solution setup: coax_full_network']
    def start(label):return ['  Solution Process   Start Time: '+label,
        '  HPC   Type: Manual, Distribution Types: Frequencies','  Machine   Name: synthetic, Tasks: 1, Cores: 4, Disk: 1TB','  Solution Basis Order: 2']
    pair=['  Matrix Solve   Time  Cores: 4, Matrix size: 341648','  Field Recovery   Time  Excitations: 2, Disk: 1MB']
    rows=identity+start('synthetic-original')
    for i in range(1,11):rows += [f'  Adaptive Pass {i}   Frequency: 14.01GHz']+pair
    rows+=['  Adaptive Passes converged','  Solution - ObservationFields   Discrete HFSS Frequency Sweep, Time: original','  From 100MHz to 14GHz, 8 Frequencies']
    for f in [14,12]:rows += [f'  Frequency - {f}GHz   synthetic']+pair
    rows += ['  Solution - ObservationFields   Terminated abnormally','  Frequency Sweep   Terminated abnormally','  Solution Process   Terminated abnormally']+start('synthetic-resume')
    rows += ['  Adaptive Passes converged','  Solution - ObservationFields   Discrete HFSS Frequency Sweep, Time: resumed',
        '  From 100MHz to 14GHz, 8 Frequencies','  Frequency: 12GHz has already been solved','  Frequency: 14GHz has already been solved']
    for f in ['10GHz','8GHz','6GHz','4GHz','2GHz','100MHz']:rows += ['  Frequency - '+f+'   synthetic']+pair
    rows += ['  Solution - ObservationFields   Elapsed Time: 00:03:13',
        '  Solution - AllHarmonics   Interpolating HFSS Frequency Sweep, Time: resumed','  From 100MHz to 14.01GHz, 51 Frequencies']
    for index,f in enumerate(['14.01GHz','100MHz','7.055GHz','10.5325GHz','12GHz','4GHz','2GHz'],1):
        if index in [3,4]:rows += ['  Frequency - '+f+'   synthetic']+pair
        else:rows += ['  Frequency: '+f+' has already been solved']
        status='Scattering matrix quantities converged; Passive within tolerance'if index==7 else'Additional basis points are needed before the interpolation error can be computed.'
        rows += [f'  Basis Element # {index}, Frequency: {f}; '+status]
    rows += ['  Solution - AllHarmonics   Elapsed Time: 00:01:01','  Interpolating sweep converged and is passive',
        '  Frequency Sweep   Elapsed Time: 00:04:16, Max number of processes/frequency: 1, Total number of cores: 4',
        '  Solution Process   Elapsed Time: 00:04:16','  Stop Time: synthetic, Status: Normal Completion']
    return ('\n'.join(rows)+'\n').encode()


def fixtures():
    p=partial_records();lineage=resume.validate_proofs(*p);original=p[0]
    simir=deepcopy(original);simir['metadata']['coax_coupling'].pop('retained_resume')
    simir['metadata']['coax_coupling']['retained_export']=dict(action=recovery.ACTION,source_run_root='C:/synthetic-completed-resume',
        original_native_run_id='synthetic-resume',host_reconciliation_receipt='C:/synthetic-completed-restoration.json')
    simir=coax.canonical_input(simir)
    report=dict(run_id='synthetic-resume',stage='solve',success=False,error=dict(message=recovery.ERROR),coax_partial_checkpoint_resumed=True,
        coax_resumed_checkpoint=lineage,construction=dict(schema='metaclaw.coax-observed-partial-checkpoint/1',accepted=True,observation_only=True,coax_resume_lineage=lineage),
        native_reopen=dict(verified=True),release_desktop=dict(success=True,owned_processes_exit_verified=True,unexpected_new_processes=[]))
    values={'original.yaml':original,'report.yaml':report,'preservation.yaml':dict(schema='metaclaw.hfss-post-solve-project-preservation/1',
        analyze_setup_returned_true=True,save_returned_true=True,byte_count=123,project_path='C:/synthetic-completed-resume/project/CanonicalDesign.aedt'),
        'owner.json':dict(native_analyze_launches=1,stop_reason=None,terminal=dict(active_pids=[]),charged_engine_seconds=326.078),
        'host.json':dict(host_execution=dict(process_release_verified=True),host_config_cleanup=dict(status='held')),
        'reconciliation.json':dict(status='already_restored',accepted_host_state=True,transaction_id='synthetic-resume'),
        'protection.json':dict(schema='metaclaw.coax-original-checkpoint-protection/1',accepted=True,original_inventory_unchanged=True,
            lease_release_verified=True,original_existing_files_write_delete_denied_during_owner=True,source=str(Path(lineage['original_project_path']).parent))}
    checkpoint=dict(zip(recovery.CHECKPOINT_KEYS,[data_protocol.dumps(p[i]).encode()for i in [1,2,3,4]]+[p[5],p[6],*p[7]]))
    return simir,values,checkpoint,lineage


def assess(raw=None):
    s,v,c,l=fixtures();contract=resources.from_study(s['studies'][0],l,resumed_native_run_id='synthetic-resume')
    return load_backend().assess_fresh_canary_resource_profile(composed_profile()if raw is None else raw,expected_project='CanonicalDesign',
        expected_design='HFSSDesign1',expected_setup='coax_full_network',expected_frequency='14.01GHz',minimum_adaptive_passes=2,discrete_profile_contract=contract)


def test_composed_segments_account_all_original_and_resumed_work_without_false_normal_history():
    result=assess();assert result['accepted'],result['errors']
    o=result['observed'];assert len(o['matrix_rows'])==len(o['field_recovery_rows'])==20
    assert not o['process_segments'][0]['normal_completion']and o['process_segments'][1]['normal_completion']
    assert not o['independent_new_mesh']and o['adaptive_inherited_only']and o['actual_basis_count']==7
    raw=composed_profile()
    for before,after in [(b'Cores: 4,',b'Cores: 8,'),(b'Tasks: 1,',b'Tasks: 2,'),
        (b'Solution Basis Order: 2',b'Solution Basis Order: 1'),
        (b'Frequency: 12GHz has already been solved',b'Frequency: 11GHz has already been solved'),
        (b'Frequency - 100MHz',b'Frequency - 100000001Hz'),
        (b'Frequency - 100MHz',b'Frequency - nanHz'),(b'Frequency - 100MHz',b'Frequency - 1e-999Hz'),
        (b'Adaptive Pass 10   ',b'Adaptive Pass 11   '),
        (b'Normal Completion',b'Abnormal Completion'),(b'Interpolating sweep converged and is passive',b'Interpolation failed')]:
        changed=raw.replace(before,after,1);assert changed!=raw
        assert not assess(changed)['accepted'],(before,after)
    assert not assess(raw+b'  Solution Process   Start Time: foreign\n')['accepted']
    assert assess(raw.replace(b'14.01GHz',b'14010000000Hz'))['accepted']
    assert assess(raw.replace(b'Frequency - 100MHz',b'Frequency - 1e8Hz'))['accepted']
    assert not assess(raw.replace(b'14.01GHz',b'14010000001Hz'))['accepted']


def test_completed_resume_recovery_requires_all_bound_checkpoint_owners_cleanup_and_saved_completion():
    s,v,c,l=fixtures();proof=recovery.validate(s,v,composed_profile(),c,load_backend())
    assert proof['accepted']and proof['kind']=='completed_resumed_dual_sweep'and not proof['fresh_solve_performed']
    assert proof['mesh_level_native_run_id']=='synthetic-old-run'
    for name,path,value in [('report.yaml',['error','message'],'unreviewed failure'),('preservation.yaml',['save_returned_true'],False),
        ('owner.json',['terminal','active_pids'],[999]),('owner.json',['stop_reason'],'engine400s_deadline'),
        ('protection.json',['original_inventory_unchanged'],False),('protection.json',['lease_release_verified'],False),
        ('reconciliation.json',['transaction_id'],'foreign-owner')]:
        changed=deepcopy(v);target=changed[name]
        for key in path[:-1]:target=target[key]
        target[path[-1]]=value
        with pytest.raises(ValueError):recovery.validate(s,changed,composed_profile(),c,load_backend())
    changed=deepcopy(s);changed['studies'][0]['mesh']['local_refinements'][0]['max_cell_size']['value']*=.9
    with pytest.raises(ValueError):recovery.validate(changed,v,composed_profile(),c,load_backend())


def test_forbidden_actions_fail_before_bound_read_copy_or_native():
    s,*_=fixtures()
    class Forbidden:
        def __getattr__(self,key):raise AssertionError('No native/bound access allowed: '+key)
    for action in ['analyze','mesh','sweep','resume_unchanged_partial_dual_sweep','reopen_completed_dual_sweep_only']:
        changed=deepcopy(s);changed['metadata']['coax_coupling']['retained_export']['action']=action
        with pytest.raises(ValueError):recovery.recover_project(changed,{},'C:/must-not-create.aedt',Forbidden())
