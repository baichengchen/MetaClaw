"""Zero-launch retained-export contracts; synthetic records are not native proof."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
from simulation.adapters.hfss_construction import coax_coupling as coax, coax_recovery as recovery
from simulation.adapters.hfss_construction.backend import load_backend
from simulation.test_hfss_coax_dual import source, profile


def records():
    original=coax.canonical_input(source());simir=deepcopy(original)
    simir['metadata']['coax_coupling']['retained_export']={
        'action':recovery.ACTION,'source_run_root':'C:/synthetic-not-native',
        'original_native_run_id':'synthetic-original','host_reconciliation_receipt':'C:/synthetic-reconcile.json'}
    simir=coax.canonical_input(simir)
    report=dict(run_id='synthetic-original',stage='solve',success=False,error=dict(message=recovery.ERROR),
        construction=dict(accepted=True),native_reopen=dict(verified=True),
        release_desktop=dict(success=True,owned_processes_exit_verified=True,unexpected_new_processes=[]))
    preservation=dict(schema='metaclaw.hfss-post-solve-project-preservation/1',
        analyze_setup_returned_true=True,save_returned_true=True,byte_count=64,project_path='C:/synthetic-project.aedt')
    owner=dict(native_analyze_launches=1,terminal=dict(active_pids=[]))
    host=dict(host_execution=dict(process_release_verified=True),host_config_cleanup=dict(status='finalized_unchanged'))
    reconciliation=dict(status='already_restored',accepted_host_state=True,transaction_id='synthetic-original')
    return simir,original,report,preservation,owner,host,reconciliation


def test_only_exact_reviewed_completed_engine_can_be_read_without_repeating_solve():
    args=records();proof=recovery.validate_proofs(*args,profile(),load_backend())
    assert proof['accepted'] and proof['original_reader_failure_retained']
    assert not proof['fresh_solve_performed']
    for index,path,value in [
        (2,['error','message'],'unreviewed numerical failure'),
        (3,['analyze_setup_returned_true'],False),(3,['save_returned_true'],False),
        (4,['terminal','active_pids'],[123]),(5,['host_config_cleanup','status'],'unknown'),
        (6,['transaction_id'],'another-owner'),(6,['accepted_host_state'],False),
        (2,['release_desktop','owned_processes_exit_verified'],False),
    ]:
        changed=deepcopy(args);target=changed[index]
        for key in path[:-1]:target=target[key]
        target[path[-1]]=value
        with pytest.raises(ValueError):recovery.validate_proofs(*changed,profile(),load_backend())
    changed=deepcopy(args);changed[0]['studies'][0]['mesh']['local_refinements'][0]['max_cell_size']['value']*=1.01
    with pytest.raises(ValueError):recovery.validate_proofs(*changed,profile(),load_backend())
    with pytest.raises(ValueError):recovery.validate_proofs(*args,profile().replace(b'Normal Completion',b'Abnormal Completion'),load_backend())


def test_forbidden_solve_actions_fail_before_any_native_reopen_or_bound_read(tmp_path):
    simir=records()[0]
    for action in ['analyze','mesh','sweep','resume','reopen_existing_solution_only']:
        changed=deepcopy(simir);changed['metadata']['coax_coupling']['retained_export']['action']=action
        class Forbidden:
            def __getattr__(self,name):raise AssertionError('Native/bound access before action validation: '+name)
        with pytest.raises(ValueError):recovery.recover_project(changed,{},tmp_path/'not-created.aedt',Forbidden())
        assert not (tmp_path/'not-created.aedt').exists()
    changed=deepcopy(simir);changed['metadata']['coax_coupling']['retained_export']['allow_solve']=True
    with pytest.raises(ValueError):recovery.request(changed)


def test_solution_observation_only_queries_bound_rosters_and_backend_rejects_unbound_bypass():
    proof=recovery.validate_proofs(*records(),profile(),load_backend())
    class ReadOnly:
        calls=[]
        def ListVariations(self,name):self.calls.append(name);return ['']
    native=ReadOnly();hfss=SimpleNamespace(osolution=native)
    observed=recovery.observe_solution(hfss,SimpleNamespace(name='coax_full_network'),
        dict(coax_retained_source_proof=proof))
    assert len(native.calls)==3 and observed['retained_solution_observed']
    assert not observed['fresh_solve_performed']
    with pytest.raises(RuntimeError,match='Exact bound retained coax'):
        load_backend().solve_setup_with_resource_contract(None,None,
            resource_contract=dict(canonical_design_binding=dict(source_scope=dict(design_kind='uniform_coax'))),
            host_dso_transaction=None,evidence_policy=None,evidence_dir=None,run_id='synthetic',
            bound_input_manifest_sha256='',runner_sha256='',retained_solution_export_only=True,
            coax_retained_export_proof={})
