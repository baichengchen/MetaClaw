"""Zero-Analyze export of the explicitly completed unchanged coax resume.

Both native process histories, original interruption and reader refusal remain
bound. Fresh observation of the copied native geometry is mandatory; no old
construction acknowledgement is fabricated or used to skip actual getters.
"""
from copy import deepcopy
from pathlib import Path
from . import coax_coupling as coax, coax_resume, coax_resume_resources, data_protocol

ACTION='reopen_completed_resumed_dual_sweep_only'
PREFIX='hfss/coax-resumed-recovery/'
ERROR="Fresh HFSS resource profile failed the exact 1/4/0 contract: - 'RuntimeError: Solution Process start block is absent or ambiguous'\n"
CHECKPOINT_KEYS=['original.yaml','owner.json','reconciliation.json','launch.yaml','convergence.raw','profile.raw','direct0.raw','direct1.raw']


def require(ok,message):
    if not ok:raise ValueError('HFSS completed coax resume export: '+message)


def selected(simir):
    return simir.get('metadata',{}).get('coax_coupling',{}).get('retained_export',{}).get('action')==ACTION


def request(simir):
    value=simir['metadata']['coax_coupling']['retained_export']
    require(isinstance(value,dict)and set(value)==set(coax.RESUME_KEYS)and value.get('action')==ACTION
        and all(isinstance(value.get(k),str)and value[k].strip()for k in coax.RESUME_KEYS), 'Exact closed zero-Analyze request required')
    require('retained_resume'not in simir['metadata']['coax_coupling']and coax.plan(simir)['accepted']
        and coax.plan(simir)['profile']==coax.DUAL_P2_PROFILE and simir['metadata']['coax_coupling']['mesh_index']==0
        and simir.get('parameters',[])==[], 'Only the literal completed mesh0 second-order resume can be exported')
    return value


def validate(simir,values,profile_raw,checkpoint,backend):
    value=request(simir)
    original,report,preservation,owner,host,reconciliation,protection=[values[k]for k in
        ['original.yaml','report.yaml','preservation.yaml','owner.json','host.json','reconciliation.json','protection.json']]
    expected=deepcopy(simir);expected['metadata']['coax_coupling'].pop('retained_export');expected['metadata'].pop('canonical_design')
    actual=deepcopy(original);actual['metadata']['coax_coupling'].pop('retained_resume',None);actual['metadata'].pop('canonical_design')
    require(expected==actual and coax_resume.selected(original), 'Every source geometry/material/port/mesh/setup/numerical/output setting must remain identical')
    lineage=coax_resume.validate_proofs(original,*[data_protocol.loads(checkpoint[k])for k in CHECKPOINT_KEYS[:4]],
        checkpoint['convergence.raw'],checkpoint['profile.raw'],[checkpoint['direct0.raw'],checkpoint['direct1.raw']])
    require(report.get('run_id')==value['original_native_run_id']and report.get('stage')=='solve'
        and report.get('success')is False and (report.get('error')or{}).get('message')==ERROR
        and report.get('coax_partial_checkpoint_resumed')is True
        and report.get('construction',{}).get('schema')=='metaclaw.coax-observed-partial-checkpoint/1'
        and report.get('construction',{}).get('accepted')is True
        and report.get('construction',{}).get('observation_only')is True
        and report.get('native_reopen',{}).get('verified')is True, 'Only the reviewed completed-resume profile-reader refusal is recoverable')
    bound_lineage=report.get('coax_resumed_checkpoint',{})
    require(all(bound_lineage.get(k)==lineage[k]for k in lineage)
        and report['construction'].get('coax_resume_lineage')==bound_lineage,
        'Original partial checkpoint source/runtime proof must match the actual resumed owner')
    release=report.get('release_desktop',{})
    require(release.get('success')is True and release.get('owned_processes_exit_verified')is True
        and release.get('unexpected_new_processes')==[] and owner.get('native_analyze_launches')==1
        and owner.get('stop_reason')is None and owner.get('terminal',{}).get('active_pids')==[]
        and 0<owner.get('charged_engine_seconds',0)<=400
        and host.get('host_execution',{}).get('process_release_verified')is True
        and host.get('host_config_cleanup',{}).get('status')in {'finalized_unchanged','held'}
        and reconciliation.get('status')in {'already_restored','restored'}and reconciliation.get('accepted_host_state')is True
        and reconciliation.get('transaction_id')==value['original_native_run_id'], 'Actual resumed API/ownedJob/host drain and exact later P0 restoration required')
    require(protection.get('schema')=='metaclaw.coax-original-checkpoint-protection/1'
        and protection.get('accepted')is True and protection.get('original_inventory_unchanged')is True
        and protection.get('lease_release_verified')is True
        and protection.get('original_existing_files_write_delete_denied_during_owner')is True
        and Path(protection.get('source','')).resolve()==Path(lineage['original_project_path']).parent.resolve(),
        'Original interrupted project must remain protected and unchanged during the actual resumed owner')
    require(preservation.get('schema')=='metaclaw.hfss-post-solve-project-preservation/1'
        and preservation.get('analyze_setup_returned_true')is True and preservation.get('save_returned_true')is True
        and preservation.get('byte_count',0)>0, 'Actual completed resumed Analyze and saved project required')
    contract=coax_resume_resources.from_study(original['studies'][0],lineage,resumed_native_run_id=report['run_id'])
    profile=backend.assess_fresh_canary_resource_profile(profile_raw,expected_project='CanonicalDesign',expected_design='HFSSDesign1',
        expected_setup='coax_full_network',expected_frequency='14.01GHz',minimum_adaptive_passes=2,discrete_profile_contract=contract)
    require(profile.get('accepted')is True,'Complete composed native resource profile must pass without concealing the original forced stop')
    return dict(schema='metaclaw.coax-retained-source-proof/1',accepted=True,kind='completed_resumed_dual_sweep',
        original_native_run_id=report['run_id'],mesh_level_native_run_id=lineage['original_native_run_id'],
        original_reader_failure_retained=True,original_analyze_completion_observed=True,
        original_profile_resource_replay_accepted=True,fresh_solve_performed=False,
        original_source_request=original['metadata']['canonical_design'],original_project_path=preservation['project_path'],
        original_partial_checkpoint_lineage=lineage,original_source_protection=protection,
        original_host_closure_status=host['host_config_cleanup']['status'],later_owned_host_reconciliation=reconciliation,
        profile_contract=contract,profile=profile,independent_new_mesh=False)


def support(simir):
    if not selected(simir):return {}
    from .backend import load_backend
    value=request(simir);root=Path(value['source_run_root']).resolve(strict=True)
    fixed={'original.yaml':root/'bound-runtime/hfss/simir_input.yaml','report.yaml':root/'evidence/hfss-run-report.yaml',
        'preservation.yaml':root/'evidence/post-solve-project-preservation.yaml',
        'owner.json':root.parent.parent/(root.parent.name+'-job.json'),'host.json':root.parent/'solve.json',
        'reconciliation.json':Path(value['host_reconciliation_receipt']).resolve(strict=True),
        'protection.json':root.parent.parent/(root.parent.name+'-original-source-protection.json'),
        'complete.prof':root/'evidence/resource-profiles/coax_full_network.prof'}
    fixed.update({'checkpoint/'+k:root/'bound-runtime/hfss/coax-resume'/k for k in CHECKPOINT_KEYS})
    values={k:data_protocol.loads(p.read_bytes())for k,p in fixed.items()if k.endswith(('.json','.yaml'))and not k.startswith('checkpoint/')}
    validate(simir,values,fixed['complete.prof'].read_bytes(),{k:fixed['checkpoint/'+k].read_bytes()for k in CHECKPOINT_KEYS},load_backend())
    paths=sorted((root/'project').rglob('*'))
    require(paths and all(not p.is_symlink()and not getattr(p.lstat(),'st_file_attributes',0)&0x400 for p in paths),'No reparse retained project members')
    files=[p for p in paths if p.is_file()]
    require(1<len(files)<10000 and sum(p.stat().st_size for p in files)<2*2**30
        and [p for p in files if p.suffix=='.aedt']==[root/'project/CanonicalDesign.aedt']
        and any(p.suffix=='.asol'for p in files)and any(p.name.startswith('fields.evtrs_')for p in files)
        and not any(p.name.casefold().endswith('.lock')for p in files), 'Complete closed project/fields/results bounded inventory required')
    fixed.update({'project/'+p.relative_to(root/'project').as_posix():p for p in files})
    return {PREFIX+k:p for k,p in fixed.items()}


def recover_project(simir,bound_runtime,project_path,backend):
    request(simir)
    read_raw=lambda k:backend.retained_bound_member(bound_runtime,PREFIX+k)[1]
    keys=['original.yaml','report.yaml','preservation.yaml','owner.json','host.json','reconciliation.json','protection.json']
    proof=validate(simir,{k:data_protocol.loads(read_raw(k))for k in keys},read_raw('complete.prof'),
        {k:read_raw('checkpoint/'+k)for k in CHECKPOINT_KEYS},backend)
    target=Path(project_path);require(target.name=='CanonicalDesign.aedt'and not target.exists()
        and target.resolve()!=Path(proof['original_project_path']).resolve(),'Distinct create-only same-basename native project required')
    inventory=[]
    for name in bound_runtime['manifest']['files']:
        if not name.startswith(PREFIX+'project/'):continue
        relative=Path(name[len(PREFIX+'project/'):]);require(not relative.is_absolute()and '..'not in relative.parts
            and not relative.name.casefold().endswith('.lock'),'Closed retained project member required')
        _,raw=backend.retained_bound_member(bound_runtime,name);destination=target.parent/relative;destination.parent.mkdir(parents=True,exist_ok=True)
        with destination.open('xb')as stream:stream.write(raw)
        inventory.append(dict(relative_path=relative.as_posix(),bytes=len(raw)))
    require(target.is_file()and target.stat().st_size==data_protocol.loads(read_raw('preservation.yaml'))['byte_count'], 'Exact saved completed project copy required')
    return dict(accepted=True,coax_retained_source_proof=proof,retained_copy_lineage=dict(
        original_native_run_id=proof['original_native_run_id'],original_project_path=proof['original_project_path'],
        owned_copy_path=str(target.resolve()),create_only_copy_observed=True,fresh_solve_performed=False,
        independent_new_mesh=False,copy_inventory=inventory))


def observe_existing(hfss,simir,project_path,built,backend):
    request(simir);proof=deepcopy(built['coax_retained_source_proof'])
    observed=coax_resume.observe_existing(hfss,simir,project_path,proof,backend)
    observed.update(schema='metaclaw.coax-observed-completed-resume/1',coax_retained_source_proof=proof,
        retained_solution_reopened_only=True,retained_copy_lineage=built['retained_copy_lineage'])
    return observed
