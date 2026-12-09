"""Typed zero-solve export of one closed, completed uniform-coax dual sweep.

The original reader failure remains failed. Original native API completion,
normal profile, immutable copied project/results, and the new export owner have
separate provenance. No construction, mesh, sweep creation or Analyze is allowed.
"""
from copy import deepcopy
from pathlib import Path
from . import data_protocol, coax_coupling, coax_dual_resources

PREFIX = 'hfss/coax-recovery/'
ACTION = 'reopen_completed_dual_sweep_only'
ERROR = "Fresh HFSS resource profile failed the exact 1/4/0 contract: - 'ValueError: Coax dual resource proof: Native interpolation did not converge'\n"


def require(ok, message):
    if not ok: raise ValueError('HFSS retained coax: '+message)


def selected(simir):
    return (simir.get('metadata', {}).get('canonical_design', {}).get('kind') == 'uniform_coax'
        and 'retained_export' in simir.get('metadata', {}).get('coax_coupling', {}))


def request(simir):
    if simir.get('metadata', {}).get('coax_coupling', {}).get('retained_export', {}).get('action') == 'reopen_completed_curved_coax_for_terminal_integral_refinement_only':
        from . import coax_terminal_recovery
        return coax_terminal_recovery.request(simir)
    from . import coax_field_loss_recovery
    if coax_field_loss_recovery.selected(simir):return coax_field_loss_recovery.request(simir)
    from . import coax_resumed_recovery
    if coax_resumed_recovery.selected(simir):return coax_resumed_recovery.request(simir)
    value = simir['metadata']['coax_coupling']['retained_export']
    require(isinstance(value, dict) and set(value) == {'action','source_run_root','original_native_run_id','host_reconciliation_receipt'}
        and value.get('action') == ACTION and all(isinstance(value.get(k),str) and value[k].strip()
            for k in ['source_run_root','original_native_run_id','host_reconciliation_receipt']), 'Exact zero-solve action/source binding required')
    require(coax_coupling.dual(simir) and coax_coupling.plan(simir)['accepted'], 'Only the exact dual-sweep source can be recovered')
    return value


def validate_proofs(simir, original, report, preservation, owner, host, reconciliation, profile_raw, backend):
    value = request(simir)
    expected = deepcopy(simir)
    expected['metadata']['coax_coupling'].pop('retained_export')
    expected['metadata'].pop('canonical_design')
    actual = deepcopy(original); actual['metadata'].pop('canonical_design')
    require(expected == actual, 'Every original geometry/material/source/mesh/setup/output setting must remain unchanged')
    require(not selected(original) and coax_coupling.plan(original)['accepted'], 'Original ordinary dual-sweep input required')
    require(report.get('run_id') == value['original_native_run_id'] and report.get('stage') == 'solve'
        and report.get('success') is False and (report.get('error') or {}).get('message') == ERROR,
        'Only the explicitly reviewed interpolation-reader failure is recoverable')
    require(report.get('construction', {}).get('accepted') is True
        and report.get('native_reopen', {}).get('verified') is True,
        'Original actual construction and fresh physical readback required')
    release = report.get('release_desktop', {})
    require(release.get('success') is True and release.get('owned_processes_exit_verified') is True
        and release.get('unexpected_new_processes') == []
        and owner.get('native_analyze_launches') == 1 and not owner.get('terminal', {}).get('active_pids')
        and host.get('host_execution', {}).get('process_release_verified') is True
        and host.get('host_config_cleanup', {}).get('status') in {'finalized_unchanged','held'}
        and reconciliation.get('status') in {'already_restored','restored'}
        and reconciliation.get('accepted_host_state') is True
        and reconciliation.get('transaction_id') == value['original_native_run_id'],
        'Original owned native/Job/host cleanup must be observed')
    require(preservation.get('schema') == 'metaclaw.hfss-post-solve-project-preservation/1'
        and preservation.get('analyze_setup_returned_true') is True
        and preservation.get('save_returned_true') is True and preservation.get('byte_count',0)>0,
        'Actual completed Analyze and saved post-solve project required')
    profile = backend.assess_fresh_canary_resource_profile(profile_raw,
        expected_project='CanonicalDesign', expected_design='HFSSDesign1',expected_setup='coax_full_network',
        expected_frequency='14.01GHz',minimum_adaptive_passes=2,
        discrete_profile_contract=coax_dual_resources.from_study(original['studies'][0],excitation_count=2))
    require(profile.get('accepted') is True, 'Original complete native profile must pass the corrected exact resource reader')
    return {'schema':'metaclaw.coax-retained-source-proof/1','accepted':True,
        'original_native_run_id':value['original_native_run_id'], 'original_reader_failure_retained':True,
        'original_analyze_completion_observed':True,'original_profile_resource_replay_accepted':True,
        'fresh_solve_performed':False,'original_source_request':original['metadata']['canonical_design'],
        'original_host_closure_status':host['host_config_cleanup']['status'],
        'later_owned_host_reconciliation':reconciliation,
        'original_project_path':preservation['project_path'],'profile':profile}


def support(simir):
    if simir.get('metadata', {}).get('coax_coupling', {}).get('lf_expression') is not None:
        from . import coax_lf_expression
        return coax_lf_expression.support(simir)
    if simir.get('metadata', {}).get('coax_coupling', {}).get('retained_export', {}).get('action') == 'reopen_completed_curved_coax_for_terminal_integral_refinement_only':
        from . import coax_terminal_recovery
        return coax_terminal_recovery.support(simir)
    if not selected(simir): return {}
    from . import coax_field_loss_recovery
    if coax_field_loss_recovery.selected(simir):return coax_field_loss_recovery.support(simir)
    from . import coax_resumed_recovery
    if coax_resumed_recovery.selected(simir):return coax_resumed_recovery.support(simir)
    from .backend import load_backend
    value = request(simir); root=Path(value['source_run_root']).resolve(strict=True)
    fixed={'original.yaml':root/'bound-runtime/hfss/simir_input.yaml',
        'report.yaml':root/'evidence/hfss-run-report.yaml',
        'preservation.yaml':root/'evidence/post-solve-project-preservation.yaml',
        'owner.json':root.parent.parent/(root.parent.name+'-job.json'),
        'host.json':root.parent/'solve.json',
        'reconciliation.json':Path(value['host_reconciliation_receipt']).resolve(strict=True),
        'original.prof':root/'evidence/resource-profiles/coax_full_network.prof'}
    values=[data_protocol.loads(fixed[k].read_bytes()) for k in
        ['original.yaml','report.yaml','preservation.yaml','owner.json','host.json','reconciliation.json']]
    validate_proofs(simir,*values,fixed['original.prof'].read_bytes(),load_backend())
    paths=sorted((root/'project').rglob('*'))
    require(paths and all(not p.is_symlink() and not getattr(p.lstat(),'st_file_attributes',0)&0x400 for p in paths),
        'Retained project must contain no reparse paths')
    files=[p for p in paths if p.is_file()]
    require(1<len(files)<10000 and sum(p.stat().st_size for p in files)<2*2**30
        and any(p.name=='CanonicalDesign.aedt' for p in files)
        and any(p.suffix=='.asol' for p in files) and any(p.name.startswith('fields.evtrs_') for p in files)
        and not any(p.name.casefold().endswith('.lock') for p in files),
        'Closed saved project, actual native fields/results and bounded inventory required')
    fixed.update({'project/'+p.relative_to(root/'project').as_posix():p for p in files})
    return {PREFIX+k:v for k,v in fixed.items()}


def recover_project(simir,bound_runtime,project_path,backend):
    if simir.get('metadata', {}).get('coax_coupling', {}).get('retained_export', {}).get('action') == 'reopen_completed_curved_coax_for_terminal_integral_refinement_only':
        from . import coax_terminal_recovery
        return coax_terminal_recovery.recover_project(simir,bound_runtime,project_path,backend)
    from . import coax_field_loss_recovery
    if coax_field_loss_recovery.selected(simir):return coax_field_loss_recovery.recover_project(simir,bound_runtime,project_path,backend)
    from . import coax_resumed_recovery
    if coax_resumed_recovery.selected(simir):return coax_resumed_recovery.recover_project(simir,bound_runtime,project_path,backend)
    request(simir)  # Fail unknown/solve actions before opening a project.
    def read(name):return data_protocol.loads(backend.retained_bound_member(bound_runtime,PREFIX+name)[1])
    originals=[read(k) for k in ['original.yaml','report.yaml','preservation.yaml','owner.json','host.json','reconciliation.json']]
    proof=validate_proofs(simir,*originals,backend.retained_bound_member(bound_runtime,PREFIX+'original.prof')[1],backend)
    target=Path(project_path);require(not target.exists(),'Retained project copy must be create-only')
    members=[name for name in bound_runtime['manifest']['files'] if name.startswith(PREFIX+'project/')]
    require(members,'Bound retained project members required')
    for name in members:
        relative=Path(name[len(PREFIX+'project/'):]);require(not relative.is_absolute() and '..' not in relative.parts,'Retained member escaped')
        _,raw=backend.retained_bound_member(bound_runtime,name)
        destination=target.parent/relative;destination.parent.mkdir(parents=True,exist_ok=True)
        with destination.open('xb') as stream:stream.write(raw)
    preservation=originals[2]
    require(target.stat().st_size==preservation['byte_count']
        and target.resolve()!=Path(preservation['project_path']).resolve(),'Copied saved project binding differs')
    built=deepcopy(originals[1]['construction'])
    built.update(output_sha256=backend.sha256_file(target),output_path=str(target),output_bytes=target.stat().st_size,
        retained_solution_reopened_only=True,original_native_run_id=proof['original_native_run_id'],
        coax_retained_source_proof=proof)
    built['retained_copy_lineage']={'original_native_run_id':proof['original_native_run_id'],
        'original_project_path':preservation['project_path'],'owned_copy_path':str(target.resolve()),
        'create_only_copy_observed':True,'fresh_solve_performed':False}
    return built


def observe_solution(hfss,setup,built):
    proof=deepcopy(built.get('coax_retained_source_proof',{}))
    require(proof.get('accepted') is True and proof.get('fresh_solve_performed') is False,
        'Bound original source/native proof required before reading solutions')
    rosters={name:list(hfss.osolution.ListVariations(setup.name+' : '+name))
        for name in ['LastAdaptive','ObservationFields','AllHarmonics']}
    require(all(rosters.values()),'Copied actual adaptive/direct/interpolating native solutions must exist')
    proof['native_solution_rosters']=rosters
    proof['retained_solution_observed']=True
    return proof
