"""Closed fresh port-refinement client for the existing four-phase /2 guardian."""
from contextlib import contextmanager
import os
from pathlib import Path
from metaclaw_core import owned_storage as core
from . import pcb_line_canonical as canonical,pcb_line_3d_storage

def long_profile(simir):
    d=simir['metadata']['pcb_line']
    return core.long_port_refinement_phases(d['case'])if d.get('schema')=='metaclaw.pcb-port-mesh-source/3'else None

SCHEMA='metaclaw.pcb-port-refinement-storage-challenge/1'
REPORT_SCHEMA='metaclaw.pcb-port-refinement-storage-challenges/1'
WORKER_PHASES=core.PHASES_V2[1:]


def require(ok,message):
    if not ok:raise ValueError('PCB port-refinement guardian: '+message)


def require_source(simir):
    require(canonical.port_refinement(simir),'explicit source-owned port-refinement action required')
    plain=canonical.require_ports_only(simir)
    require(plain['metadata']['pcb_line']['observation_storage']==pcb_line_3d_storage.policy(),
        'exact unchanged operational storage policy required')
    return plain


def validate_guard(simir,project_path,*,run_id,phase):
    require_source(simir);require(phase in WORKER_PHASES,'exact /2 worker phase required')
    path=os.environ.get(core.ENVIRONMENT)
    require(type(path)is str and Path(path).is_absolute(),'mandatory actual port-refinement guardian descriptor missing')
    root=Path(project_path).resolve().parent.parent;policy=pcb_line_3d_storage.policy()
    binding=dict(run_id=run_id,source_request=simir,policy=policy)
    proof=core.validate_storage_watchdog(path,case_root=root,export_root=root/'exports',binding=binding,
        limits=core.StorageLimits(case_bytes=8<<30,export_bytes=4<<30,case_files=4096,poll_seconds=.25),
        phase=phase,complete_scan_policy=core.native_io_complete_scan_policy(),
        **(dict(phase_profile=long_profile(simir))if long_profile(simir)is not None else{}))
    return dict(schema=SCHEMA,accepted=True,phase=phase,case_root=str(root),binding=binding,raw_proof=proof)


@contextmanager
def owned_guard(simir,project_path,*,run_id,rows):
    rows.append(validate_guard(simir,project_path,run_id=run_id,phase='worker-before-analyze'))
    primary=None
    try:yield
    except BaseException as error:
        primary=error;raise
    finally:
        try:rows.append(validate_guard(simir,project_path,run_id=run_id,phase='worker-after-analyze'))
        except BaseException as error:
            if primary is None:raise
            primary.add_note('Post-Analyze port-refinement guardian failed: '+str(error))


def verify_report(rows,simir,project_path,*,run_id):
    require_source(simir);root=Path(project_path).resolve().parent.parent
    require(type(rows)is list and len(rows)==3,'all three actual /2 worker challenges required')
    identities=[];nonces=[];policy=core.complete_scan_policy_record(core.native_io_complete_scan_policy())
    for row,phase in zip(rows,WORKER_PHASES):
        require(type(row)is dict and row.get('schema')==SCHEMA and row.get('accepted')is True
            and row.get('phase')==phase and row.get('case_root')==str(root)
            and row.get('binding')==dict(run_id=run_id,source_request=simir,policy=pcb_line_3d_storage.policy()),
            'worker source, actual case or phase differs')
        proof=row.get('raw_proof',{})
        profile=long_profile(simir)
        require(proof.get('schema')==(core.SCHEMA_V4 if profile is not None else core.SCHEMA_V2)
            and(proof.get('phase_profile')==core.phase_profile_record(profile)if profile is not None else'phase_profile'not in proof)and proof.get('phase')==phase
            and proof.get('accepted')is True and proof.get('sample',{}).get('complete')is True
            and proof.get('complete_scan_policy')==policy and type(proof.get('request_observed_ns'))is int
            and proof['sample'].get('started_ns',-1)>=proof['request_observed_ns'],'fresh complete /2 worker proof required')
        summary=proof['sample'].get('complete_scan',{})
        require(summary.get('policy')==policy and type(summary.get('attempts'))is int and 1<=summary['attempts']<=3,
            'actual complete-scan attempt binding differs')
        identities.append((proof.get('controller'),proof.get('original_job_root'),proof.get('worker'),proof.get('session')))
        nonces.append(proof.get('nonce'))
    require(all(v==identities[0]for v in identities)and all(type(n)is str and len(n)==32 for n in nonces)
        and len(set(nonces))==3,'guardian, actual worker or session drifted, or nonce reused')
    return dict(schema=REPORT_SCHEMA,accepted=True,worker_phases=list(WORKER_PHASES),challenges=rows,
        guardian_schema=core.SCHEMA_V4 if long_profile(simir)is not None else core.SCHEMA_V2,actual_Analyze_calls_required=1,
        continuous_export_and_cleanup_guard_required=True,
        outer_original_job_terminal_and_global_P0='mandatory separate outer-controller evidence')
