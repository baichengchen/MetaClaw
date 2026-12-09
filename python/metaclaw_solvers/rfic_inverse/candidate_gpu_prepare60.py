"""Owned read-only CPU preparation for a fresh candidate GPU continuation."""
from pathlib import Path
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

from .conditional_capture60 import InventoryCheckpoint
from .candidate_stage_process60 import _read,_save,_bytes,_capture_source,_job_ids,_execution_audit
from .candidate_stages60 import utc_now

SCHEMA='metahz.rfic60-candidate-gpu-preparation/1'
DEFAULT_POLICY='candidate_1200s_v1'
FULL_HISTORY_POLICY='routing_full_history_3600s_v1'
LIMITS=dict(memory_bytes=16*2**30,work_seconds=1200,cleanup_seconds=30,
            output_bytes=256*2**20,receipt_bytes=2*2**20,fresh_disk_bytes=2**30)


def preparation_limits(policy=DEFAULT_POLICY):
    """Select a fresh finite allocation, never extend an issued operation."""
    if policy not in (DEFAULT_POLICY,FULL_HISTORY_POLICY):
        raise ValueError('Explicit reviewed GPU preparation policy required')
    return dict(LIMITS,work_seconds=3600 if policy==FULL_HISTORY_POLICY else 1200)


def _allocation_limits(allocation):
    if allocation.get('schema')!=SCHEMA:
        raise ValueError('Exact current bounded GPU preparation required')
    limits=preparation_limits(allocation.get('preparation_policy'))
    if allocation.get('limits')!=limits:
        raise ValueError('Preparation policy and exact finite limits differ')
    started=allocation.get('started_monotonic')
    if (type(started) not in (int,float) or not math.isfinite(started)
            or allocation.get('deadline_monotonic')!=started+limits['work_seconds']
            or allocation.get('aggregate_deadline_monotonic')!=started+limits['work_seconds']+limits['cleanup_seconds']):
        raise ValueError('Original preparation work and cleanup deadlines differ from policy')
    return limits


def _admit_policy(policy,prepared,packet=None):
    from .candidate_gpu_contract60 import validate_binding,MEMBERS
    from .routing60 import FAMILY_V2
    preparation_limits(policy)
    binding=validate_binding(prepared['binding'])
    if policy==FULL_HISTORY_POLICY:
        if binding['conditional_member']!=MEMBERS[1]:
            raise ValueError('Full-history policy requires the independently verified routing v2 candidate')
        if packet is not None and (packet['scene'].get('family_id')!=FAMILY_V2
                or packet['scene'].get('candidate_id')!=binding['candidate_id']
                or packet['descriptor'].get('member')!=binding['conditional_member']):
            raise ValueError('Full-history policy requires the exact reconstructed routing v2 packet')


def _admit_paths(prepared,allocation):
    def resolved(value):
        if not isinstance(value,str) or not value or not Path(value).is_absolute():
            raise ValueError('Explicit absolute original preparation input path required')
        return Path(value).resolve()
    operation=resolved(allocation.get('assembly_operation'))
    pairs=((prepared.get('assembly_operation'),operation),
        (prepared.get('executable'),resolved(allocation.get('executable'))),
        (prepared.get('native_lineage',{}).get('AC_operation'),resolved(allocation.get('ac_operation'))),
        (prepared.get('apf'),(operation/'outputs/apf/original.apf').resolve()),
        (prepared.get('sidecar'),(operation/'outputs/mixed-local.bin').resolve()))
    if any(resolved(actual)!=expected for actual,expected in pairs):
        raise ValueError('Prepared producer, executable, native AC or canonical wire path differs from allocation')


def _worker(allocation_path):
    from .candidate_gpu_inputs60 import prepare_inputs
    from .candidate_native_stage60 import read_completed_lineage
    allocation=_read(allocation_path);root=Path(allocation_path).parent
    limits=_allocation_limits(allocation);policy=allocation['preparation_policy']
    guard=InventoryCheckpoint(lambda:_bytes(root),deadline=allocation['deadline_monotonic'],
        max_bytes=limits['output_bytes'],reserve_bytes=limits['receipt_bytes'])
    source=root/'source-at-dispatch/python'
    def origins():
        for name,module in tuple(sys.modules.items()):
            if name.startswith(('metaclaw_solvers','metaclaw_core')) and getattr(module,'__file__',None):
                if not Path(module.__file__).resolve().is_relative_to(source):
                    raise RuntimeError('GPU preparation source escaped immutable capture')
    origins();sys.addaudithook(_execution_audit)
    prepared=prepare_inputs(allocation['assembly_operation'],allocation['executable'],checkpoint=guard)
    packet_path=Path(prepared['assembly_operation'])/'inputs/mesh/inputs/prepared-cad.json'
    packet=_read(packet_path)
    _admit_policy(policy,prepared,packet)
    lineage=read_completed_lineage(allocation['ac_operation'],expected_scene=packet['scene'],
        expected_descriptor=packet['descriptor'],memory_budget_bytes=limits['memory_bytes'],checkpoint=guard)
    fields=('schema','candidate_id','trial_id','basis_operation','DC_operation','AC_operation',
        'issued_DC_points','DC_provenance','AC_provenance','original_geometry_descriptor_equal',
        'complete_original_basis_current_DC_AC_replayed','frequencies_hz','native_terminal_columns',
        'independent_native_readback_passed','native_runs','factorizations','mesh_convergence_verified','physical_qualification')
    proof={name:lineage[name] for name in fields}
    if (proof['candidate_id']!=prepared['binding']['candidate_id']
            or proof['complete_original_basis_current_DC_AC_replayed'] is not True
            or prepared['binding']['frequency_hz'] not in proof['frequencies_hz']):
        raise ValueError('Exact candidate/frequency and complete new DC/AC lineage required')
    result=dict(schema=SCHEMA,status='gpu_prepared',prepared_at=utc_now(),**prepared,
                native_lineage=proof,native_lineage_readback_passed=True,
                preparation_policy=policy,preparation_limits=limits)
    _admit_paths(result,allocation)
    origins();guard.admit(len(json.dumps(result).encode('utf8'))+1024)
    _save(root/'prepared-inputs.json',result);guard()
    return 0


def run_prepare(*,out,assembly_operation,ac_operation,executable,source_root,python_executable,
                preparation_policy=DEFAULT_POLICY):
    """One fresh read-only worker; no SSH, Gmsh, factor or native process."""
    from .candidate_basis_stage60 import _cleanup
    from metaclaw_core import owned_process
    import psutil
    limits=preparation_limits(preparation_policy)
    out=Path(out).resolve();python_executable=Path(python_executable).resolve()
    if os.name!='nt' or sys.version_info[:3]!=(3,11,7) or Path(sys.executable).resolve()!=python_executable:
        raise RuntimeError('Configured Windows CPython3.11.7 required')
    if out.exists():raise FileExistsError('Fresh GPU preparation directory required')
    ancestor=out.parent
    while not ancestor.exists():ancestor=ancestor.parent
    if psutil.virtual_memory().available<=limits['memory_bytes']+2*2**30 or shutil.disk_usage(ancestor).free<limits['fresh_disk_bytes']:
        raise MemoryError('Fresh preparation memory/disk unavailable')
    start=time.monotonic();deadline=start+limits['work_seconds'];total=deadline+limits['cleanup_seconds']
    out.mkdir(parents=True);child=None;failure=None;code=None;peak=0;dispatched=False
    guard=InventoryCheckpoint(lambda:_bytes(out),deadline=deadline,max_bytes=limits['output_bytes'],reserve_bytes=limits['receipt_bytes'])
    try:
        source=out/'source-at-dispatch/python';roster=_capture_source(source_root,source,checkpoint=guard)
        _save(out/'source-roster.json',dict(files=roster,captured_at=utc_now()))
        allocation=dict(schema=SCHEMA,issued_at=utc_now(),limits=limits,preparation_policy=preparation_policy,
            started_monotonic=start,deadline_monotonic=deadline,aggregate_deadline_monotonic=total,
            assembly_operation=str(Path(assembly_operation).resolve()),ac_operation=str(Path(ac_operation).resolve()),
            executable=str(Path(executable).resolve()))
        _save(out/'allocation.json',allocation);guard()
        env=os.environ.copy();env.update(PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',
            OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        with (out/'worker.log').open('xb') as log,(out/'resources.jsonl').open('x',encoding='utf8') as resources:
            child=owned_process.popen([str(python_executable),'-B','-m',
                'metaclaw_solvers.rfic_inverse.candidate_gpu_prepare60','--worker',str(out/'allocation.json')],
                cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,max_memory_bytes=limits['memory_bytes'])
            dispatched=True;_save(out/'owned-process.json',dict(pid=child.pid,created_at=psutil.Process(child.pid).create_time()))
            while True:
                code=child.poll();ids=_job_ids(child);rss=0
                for pid in ids:
                    try:rss+=psutil.Process(pid).memory_info().rss
                    except psutil.NoSuchProcess:pass
                peak=max(peak,rss);guard()
                resources.write(json.dumps(dict(at=utc_now(),rss_bytes=rss,owned_pids=ids,elapsed_seconds=time.monotonic()-start))+'\n');resources.flush()
                if rss>limits['memory_bytes']:raise MemoryError('Complete preparation RSS cap')
                if code is not None:
                    if code or ids:raise RuntimeError('Preparation failed or descendants remain')
                    ready=_read(out/'prepared-inputs.json')
                    if (ready['status']!='gpu_prepared' or ready.get('preparation_policy')!=preparation_policy
                            or ready.get('preparation_limits')!=limits):
                        raise ValueError('Complete original preparation policy/receipt required')
                    _admit_policy(preparation_policy,ready)
                    _admit_paths(ready,allocation)
                    break
                time.sleep(.5)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        cleanup=_cleanup(child,deadline=min(total,time.monotonic()+limits['cleanup_seconds']))
        if code is None and child is not None:code=child.returncode
        elapsed=time.monotonic()-start
        if not cleanup['reaped']:failure=failure or dict(type='CleanupUnknown',message='Preparation owned Job closure missing')
        if elapsed>limits['work_seconds']+limits['cleanup_seconds']:failure=failure or dict(type='AggregateDeadline',message='Preparation exceeded work plus cleanup')
        result=dict(schema=SCHEMA,status='gpu_prepared_clean' if failure is None else 'gpu_preparation_failed',
            completed_at=utc_now(),dispatched=dispatched,returncode=code,failure=failure,cleanup=cleanup,
            preparation_policy=preparation_policy,preparation_limits=limits,
            elapsed_seconds=elapsed,peak_observed_rss_bytes=peak,native_dispatch=False,physical_qualification=False)
        _save(out/'completion.json',result)
    return result


def read_prepared(directory):
    from .candidate_gpu_contract60 import exact,validate_binding
    root=Path(directory).resolve();closed=_read(root/'completion.json');result=_read(root/'prepared-inputs.json')
    exact(closed,schema=SCHEMA,status='gpu_prepared_clean',dispatched=True,returncode=0,failure=None,native_dispatch=False)
    exact(closed['cleanup'],reaped=True,remaining_owned_pids=[],cleanup_errors=[])
    exact(result,schema=SCHEMA,status='gpu_prepared',native_dispatch=False,native_lineage_readback_passed=True)
    allocation=_read(root/'allocation.json');limits=_allocation_limits(allocation);policy=allocation['preparation_policy']
    exact(closed,preparation_policy=policy,preparation_limits=limits)
    exact(result,preparation_policy=policy,preparation_limits=limits)
    elapsed=closed.get('elapsed_seconds')
    if type(elapsed) not in (int,float) or not math.isfinite(elapsed) or not 0<=elapsed<=limits['work_seconds']+limits['cleanup_seconds']:
        raise ValueError('Original preparation exceeded its finite policy allocation')
    _admit_policy(policy,result)
    _admit_paths(result,allocation)
    validate_binding(result['binding'])
    proof=result['native_lineage']
    exact(proof,schema='metahz.rfic60-routing-complete-native-lineage/1',candidate_id=result['binding']['candidate_id'],
        original_geometry_descriptor_equal=True,complete_original_basis_current_DC_AC_replayed=True,
        native_terminal_columns=18,independent_native_readback_passed=True,native_runs=0,factorizations=0,
        physical_qualification=False)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');parser.add_argument('--worker')
    parser.add_argument('--preparation-policy',choices=(DEFAULT_POLICY,FULL_HISTORY_POLICY),default=DEFAULT_POLICY)
    for name in ('out','assembly-operation','ac-operation','executable','source-root','python-executable'):parser.add_argument('--'+name)
    args=parser.parse_args(argv)
    if args.worker:return _worker(args.worker)
    if not args.prepare:
        print(json.dumps(dict(schema=SCHEMA,status='proposal_only',preparation_policy=args.preparation_policy,
            limits=preparation_limits(args.preparation_policy),native_dispatch=False),indent=2));return 0
    names=('out','assembly_operation','ac_operation','executable','source_root','python_executable')
    if any(getattr(args,n) is None for n in names):parser.error('Explicit new assembly, AC, executable, source and configured Python required')
    result=run_prepare(**{n:getattr(args,n) for n in names},preparation_policy=args.preparation_policy);print(json.dumps(result,indent=2))
    return 0 if result['status']=='gpu_prepared_clean' else 2


if __name__=='__main__':raise SystemExit(main())
