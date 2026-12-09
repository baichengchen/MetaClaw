"""Bounded one-case construction through the existing canonical build worker.

The parent process enforces a Windows Job memory/wall cap around the existing
license+supervisor+owned Desktop tree. No solve route is admitted here.
"""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import os
import subprocess
import sys
import time

from metaclaw_core import yaml_io

WALL_SECONDS=180
MEMORY_BYTES=8*1024**3


def _require_owned_allocation(root):
    """A direct child CLI invocation cannot bypass the parent memory/deadline gate."""
    import ctypes
    import psutil
    from metaclaw_core.owned_process import _kernel32,_ExtendedLimit
    if os.name!='nt':raise RuntimeError('Construction pilot requires the Windows owned Job')
    owner=yaml_io.read_yaml(root/'pilot-owner.yaml')
    parent=psutil.Process(os.getppid())
    if parent.pid!=owner['pid'] or parent.create_time()!=owner['creation_time'] or str(Path(parent.exe()).resolve())!=owner['executable']:
        raise RuntimeError('Construction coordinator is not a child of its exact allocation owner')
    if not time.time()<owner['deadline_epoch']<=time.time()+WALL_SECONDS:
        raise RuntimeError('Construction allocation deadline expired or exceeds the fixed cap')
    limits=_ExtendedLimit();returned=ctypes.c_ulong()
    if not _kernel32().QueryInformationJobObject(None,9,ctypes.byref(limits),ctypes.sizeof(limits),ctypes.byref(returned)):
        raise RuntimeError('Could not independently read current owned Job limits')
    if limits.JobMemoryLimit!=MEMORY_BYTES or limits.BasicLimitInformation.LimitFlags & 0x2200!=0x2200:
        raise RuntimeError('Construction child lacks the exact memory and kill-on-close Job limits')


def stage_construction(source_path,run_root):
    from metaclaw_hfss.preparation.construction_package import seal
    from simulation.adapters.hfss_construction.parallel import plan
    record=yaml_io.read_yaml(source_path,max_bytes=16*1024*1024)
    source=record['source']
    if source.get('source_valid') is not True or source.get('channel_indices')!=[0]:
        raise ValueError('Initial construction pilot admits exactly canonical channel00')
    if record['export_plan']['source_simir']!=source['simir']:
        raise ValueError('Source/export plan changed')
    root=Path(run_root).resolve()
    if root.exists(): raise FileExistsError('A native pilot requires a new unique directory')
    # Source folder is separate because the existing sealer creates its own root.
    staging=root.with_name(root.name+'-source');staging.mkdir(parents=True,exist_ok=False)
    native_source=staging/'simir.yaml';yaml_io.write_yaml(native_source,source['simir'])
    repo=Path(__file__).resolve().parents[3]
    package=seal(native_source,root,source_identity=source['simir']['metadata']['id'],repository_root=repo)
    prepared=plan([root],max_workers=1,memory_per_worker_gib=8,reserve_gib=8)
    yaml_io.write_yaml(root/'construction-plan.yaml',prepared)
    yaml_io.write_yaml(root/'rfic-allocation.yaml',{
        'schema':'metahz.rfdesign-native-construction-allocation/v1',
        'purpose':'construction_save_reopen_only','wall_seconds':WALL_SECONDS,
        'memory_bytes':MEMORY_BYTES,'maximum_native_sessions':1,'maximum_jobs':1,
        'solve_authorized':False,'gpu_authorized':False,'source_file':str(Path(source_path).resolve()),
        'design_binding':source['design_binding'],'issued_at':datetime.now(timezone.utc).isoformat(timespec='milliseconds')})
    return {'run_root':str(root),'source_valid':True,'job_count':package['job_count'],'native_launched':False}


def _child(root):
    """Existing coordinator performs fresh licensed, serialized construction."""
    from simulation.adapters.hfss_construction.parallel import run
    from simulation.adapters.hfss_construction.batch_worker import sha
    from metaclaw_hfss.runtime.design_campaign import license_script_root
    root=Path(root).resolve(strict=True)
    _require_owned_allocation(root)
    plan=yaml_io.read_yaml(root/'construction-plan.yaml')
    if plan['max_workers']!=1 or plan['job_count']!=1 or len(plan['workers'])!=1:
        raise ValueError('Construction pilot work exceeds the admitted single case')
    gate=license_script_root()/'license_gate_v242.ps1'
    powershell=Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
    # Existing product binding functions retain their established source contract.
    state=run(plan,root.with_name(root.name+'-dispatch'),python_executable=sys.executable,
              powershell_executable=powershell,license_gate_path=gate,
              license_gate_sha256=sha(gate),license_module_sha256=sha(gate.parent/'lib/HfssV242LicenseGate.psm1'))
    print(state['status'],flush=True)
    return 0 if state['status']=='completed' else 2


def run_construction(run_root):
    from metaclaw_core.owned_process import popen
    from metaclaw_hfss.campaign.project_driver import HostGlobalCampaignMutex
    root=Path(run_root).resolve(strict=True)
    allocation=yaml_io.read_yaml(root/'rfic-allocation.yaml')
    if allocation.get('wall_seconds')!=WALL_SECONDS or allocation.get('memory_bytes')!=MEMORY_BYTES or allocation.get('solve_authorized') is not False:
        raise ValueError('Closed construction allocation differs')
    receipt=root/'bounded-construction-receipt.yaml'
    if receipt.exists() or (root/'pilot.stdout.log').exists():raise FileExistsError('Pilot already attempted; no implicit retry')
    args=[sys.executable,'-m','metaclaw_solvers.rfic_array_em.pilot','child','--run-root',str(root)]
    began=time.monotonic();timed_out=False
    with HostGlobalCampaignMutex(),(root/'pilot.stdout.log').open('x') as stdout,(root/'pilot.stderr.log').open('x') as stderr:
        import psutil
        owner=psutil.Process()
        yaml_io.write_yaml(root/'pilot-owner.yaml',{'pid':owner.pid,'creation_time':owner.create_time(),
            'executable':str(Path(owner.exe()).resolve()),'deadline_epoch':time.time()+WALL_SECONDS})
        process=popen(args,stdout=stdout,stderr=stderr,max_memory_bytes=MEMORY_BYTES)
        try:
            try:code=process.wait(timeout=WALL_SECONDS-10)
            except subprocess.TimeoutExpired:
                timed_out=True
                # Existing supervisors recognize these exact scoped stop files.
                for directory in (root,root.with_name(root.name+'-dispatch')):
                    if directory.is_dir():
                        try:(directory/'STOP').write_text('RFIC construction allocation nearing deadline',encoding='utf-8')
                        except OSError:pass
                remaining=max(0.,WALL_SECONDS-(time.monotonic()-began))
                try:code=process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:process.kill();code=process.wait(timeout=10)
        finally:
            usage=process.resource_usage();process.close()
    result={'schema':'metahz.rfdesign-native-construction-receipt/v1',
            'issued_at':allocation['issued_at'],'finished_at':datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
            'run_root':str(root),'exit_code':code,'timed_out':timed_out,'elapsed_seconds':time.monotonic()-began,
            'wall_cap_seconds':WALL_SECONDS,'resource_usage':usage,'solve_authorized':False,'gpu_authorized':False,
            'physical_qualified':False,'native_report_path':str(root/'native-report.yaml')}
    yaml_io.write_yaml(receipt,result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description='One explicitly allocated RFIC HFSS construction pilot; no solve')
    p.add_argument('action',choices=['stage','run','child']);p.add_argument('--run-root',required=True);p.add_argument('--source')
    args=p.parse_args(argv)
    if args.action=='child':return _child(args.run_root)
    if args.action=='stage':
        if not args.source:p.error('--source is required for stage')
        result=stage_construction(args.source,args.run_root)
    else:result=run_construction(args.run_root)
    print({k:result[k] for k in ('run_root','native_launched','exit_code','elapsed_seconds','timed_out') if k in result},flush=True)
    return 0 if result.get('exit_code',0)==0 else 2


if __name__=='__main__':raise SystemExit(main())
