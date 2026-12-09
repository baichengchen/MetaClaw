"""Closed PCBv2-only output envelope, distinct from the64MiB default.

Counts and bytes are checked against the actual owned tree; files are never
deleted to satisfy this policy. The outer native process owner must additionally
enforce the same envelope during Analyze, when this Python thread is blocked.
"""
from pathlib import Path
import stat
import os
from contextlib import contextmanager
from . import pcb_line_v2 as source

POLICY=dict(schema='metaclaw.pcb3d-storage-policy/2',raw_export_bytes=4*1024**3,
    whole_case_bytes=8*1024**3,maximum_files=4096,native_reserve_bytes=4*1024**3,native_reserve_files=1500)


def policy():
    return dict(POLICY)


def admit(simir,forecast):
    from .pcb_line_3d import require_source
    plain=require_source(simir)
    source.require(source.values_equal(plain['metadata']['pcb_line'].get('observation_storage'),POLICY),
        'exact authenticated PCBv2 storage opt-in required')
    source.require(forecast['field_upper_bytes']+forecast['auxiliary_upper_bytes']<=POLICY['raw_export_bytes']
        and forecast['whole_observation_upper_bytes']+POLICY['native_reserve_bytes']<=POLICY['whole_case_bytes']
        and forecast['export_file_forecast']+POLICY['native_reserve_files']<=POLICY['maximum_files'],
        'complete PCB3D forecast exceeds declared storage envelope')
    return policy()


def check_actual(root,*,export_root=None,increment_bytes=0,increment_files=0):
    root=Path(root).resolve(strict=True)
    source.require(type(increment_bytes)is int and increment_bytes>=0 and type(increment_files)is int and increment_files>=0,
        'exact nonnegative storage increment required')
    exported=Path(export_root).resolve()if export_root is not None else None
    source.require(exported is None or exported.is_relative_to(root),'PCB export tree escaped owned case')
    count=total=raw=0
    for path in root.rglob('*'):
        info=path.lstat()
        source.require(not stat.S_ISLNK(info.st_mode) and not(getattr(info,'st_file_attributes',0)&0x400),
            'PCB owned storage cannot contain links/reparse points')
        if stat.S_ISDIR(info.st_mode):continue
        source.require(stat.S_ISREG(info.st_mode),'PCB storage requires regular files')
        count+=1;total+=info.st_size
        if exported is not None and path.is_relative_to(exported):raw+=info.st_size
        source.require(count+increment_files<=POLICY['maximum_files'] and total+increment_bytes<=POLICY['whole_case_bytes']
            and raw+increment_bytes<=POLICY['raw_export_bytes'],'actual PCB3D storage envelope exceeded')
    source.require(count+increment_files<=POLICY['maximum_files'] and total+increment_bytes<=POLICY['whole_case_bytes']
        and raw+increment_bytes<=POLICY['raw_export_bytes'],'PCB3D storage increment exceeds envelope')
    return dict(files=count,whole_bytes=total,raw_export_bytes=raw,policy=policy())


def validate_guard(simir,project_path,*,run_id,phase):
    """Fresh current-Job challenge, never a trusted serialized heartbeat flag."""
    from .pcb_line_3d_exports import forecast
    source.require(phase in ('before-license','before-analyze','after-analyze','worker-before-native-admission','worker-before-analyze','worker-after-analyze'),
        'explicit ordered native storage phase required')
    admit(simir,forecast(simir))
    value=os.environ.get('METACLAW_PCB3D_STORAGE_WATCHDOG')
    source.require(type(value)is str and bool(value),'explicit owned PCB3D storage guardian descriptor required')
    descriptor=Path(value)
    source.require(descriptor.is_absolute()and descriptor.is_file(),'absolute existing storage guardian descriptor required')
    from metaclaw_core.owned_storage import StorageLimits,validate_storage_watchdog,native_io_complete_scan_policy,PHASES_V2
    root=Path(project_path).resolve().parent.parent
    return validate_storage_watchdog(descriptor,case_root=root,export_root=root/'exports',
        binding=dict(run_id=run_id,source_request=simir,policy=policy()),
        limits=StorageLimits(case_bytes=POLICY['whole_case_bytes'],case_files=POLICY['maximum_files'],
            export_bytes=POLICY['raw_export_bytes'],poll_seconds=.25),timeout_seconds=2.,phase=phase,
        complete_scan_policy=native_io_complete_scan_policy()if phase in PHASES_V2 else None)


@contextmanager
def owned_guard(simir,project_path,*,run_id,protocol_v2=False):
    validate_guard(simir,project_path,run_id=run_id,phase='worker-before-analyze'if protocol_v2 else'before-analyze')
    primary=None
    try:
        yield
    except BaseException as error:
        primary=error
        raise
    finally:
        try:validate_guard(simir,project_path,run_id=run_id,phase='worker-after-analyze'if protocol_v2 else'after-analyze')
        except BaseException as error:
            if primary is None:raise
            primary.add_note('PCB3D post-native guardian validation failed: '+str(error))
