"""Fresh owned source preparation and native CAD stages for routing candidates.

With no action flag this CLI prints the proposed envelope only. ``--prepare``
executes a bounded source-only worker; ``--execute-cad`` requires its closed
prepared directory and creates a different operation. No mesh or solver runs.
"""
from pathlib import Path
import argparse
import ctypes
from ctypes import wintypes
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

from . import candidate_stages60 as stages
from . import candidate_mesh_stage60 as mesh_stage
from .conditional_capture60 import InventoryCheckpoint

PREPARE_ALLOCATION=dict(stages.CAD_ALLOCATION,stage='prepare',wall_seconds=300,
    committed_memory_bytes=2*2**30,native_fragment_calls=0)


def stage_allocation(mode):
    options={'prepare':PREPARE_ALLOCATION,'cad':stages.CAD_ALLOCATION,
        'mesh':mesh_stage.MESH_ALLOCATION,'static':mesh_stage.STATIC_ALLOCATION}
    if mode not in options:raise ValueError('Unknown closed candidate stage')
    return dict(options[mode])


def _closed_operation(directory,mode,status):
    completion=_read(Path(directory)/'completion.json')
    if (completion.get('status')!=status or completion.get('mode')!=mode or
            completion.get('failure') is not None or type(completion.get('returncode')) is not int or
            completion['returncode']!=0 or completion.get('dispatched') is not True or
            completion.get('cleanup',{}).get('all_owned_processes_gone') is not True or
            completion['cleanup'].get('remaining_owned_pids')!=[]):
        raise ValueError('Original '+mode+' operation must be completed and independently closed')
    return completion


def _execution_audit(event,arguments):
    # In-process Gmsh DLL calls and native threads remain permitted. A CAD or
    # preparation worker has no Python child-process or networking authority.
    if (event in ('subprocess.Popen','os.system','os.fork','os.forkpty','os.posix_spawn') or
            event.startswith('os.spawn') or event.startswith('socket.')):
        raise RuntimeError('Candidate stage forbids child-process and network dispatch: '+event)


def _save(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)


def _read(path,maximum=64*2**20):
    path=Path(path)
    if not path.is_file() or not 0<path.stat().st_size<=maximum:
        raise ValueError('Bounded original stage input required: '+path.name)
    reader=gzip.open if path.suffix=='.gz' else open
    with reader(path,'rb') as stream:
        data=stream.read(maximum+1)
    if len(data)>maximum:
        raise MemoryError('Expanded stage input exceeds byte admission')
    return json.loads(data)


def _bytes(directory):
    return sum(p.stat().st_size for p in Path(directory).rglob('*') if p.is_file())


def _job_ids(child):
    """Read the kernel-owned roster, including descendants after leader exit."""
    buffer=ctypes.create_string_buffer(8+1024*ctypes.sizeof(ctypes.c_size_t))
    returned=wintypes.DWORD()
    okay=child._api.QueryInformationJobObject(child._job,3,buffer,len(buffer),ctypes.byref(returned))
    if not okay:
        raise OSError(ctypes.get_last_error(),'Owned Job process census failed')
    assigned,count=(ctypes.c_uint32*2).from_buffer_copy(buffer.raw[:8])
    if count>1024 or count!=assigned:
        raise RuntimeError('Complete bounded owned Job process census required')
    array=(ctypes.c_size_t*count).from_buffer_copy(buffer.raw[8:8+count*ctypes.sizeof(ctypes.c_size_t)])
    return [int(pid) for pid in array]


def _capture_source(source_root,target,*,checkpoint=None):
    """Copy only the declared Python closure and two immutable package assets."""
    source_root=Path(source_root).resolve();target=Path(target)
    relative=[Path('metaclaw_solvers/__init__.py')]
    for package in ('metaclaw_solvers/rfic_inverse','metaclaw_solvers/rfic_amplifier',
                    'metaclaw_core','metaclaw_core/ado'):
        relative.extend(p.relative_to(source_root) for p in (source_root/package).glob('*.py'))
    relative.extend([Path('metaclaw_solvers/rfic_inverse/assets/seed-layout.yaml'),
        Path('metaclaw_solvers/rfic_amplifier/assets/SG13G2.xml')])
    if len(relative)!=len(set(relative)) or sum((source_root/p).stat().st_size for p in relative)>32*2**20:
        raise MemoryError('Explicit bounded source closure required')
    roster=[]
    for item in relative:
        if checkpoint:checkpoint()
        destination=target/item;destination.parent.mkdir(parents=True,exist_ok=True)
        with (source_root/item).open('rb') as src,destination.open('xb') as dst:
            shutil.copyfileobj(src,dst,1024*1024)
        roster.append(dict(path=item.as_posix(),bytes=destination.stat().st_size))
    if checkpoint:checkpoint()
    return roster


def _worker(allocation_path):
    allocation_path=Path(allocation_path).resolve();out=allocation_path.parent
    allocation=_read(allocation_path);limit=allocation['limits'];mode=allocation['mode']
    expected=stage_allocation(mode)
    if limit!=expected:
        raise ValueError('Closed original worker allocation required')
    source=out/'source-at-dispatch/python'
    guard=InventoryCheckpoint(lambda:_bytes(out),deadline=allocation['deadline_monotonic'],
        max_bytes=limit['output_bytes'],reserve_bytes=limit['receipt_reserve_bytes'])
    def write(name,value):
        data=json.dumps(value,indent=2,allow_nan=False).encode('utf-8');guard.admit(len(data))
        with (out/name).open('xb') as stream:stream.write(data)
    def event(name,data=None):
        guard();row=json.dumps(dict(at=stages.utc_now(),event=name,data=data),allow_nan=False)+'\n'
        guard.admit(len(row.encode('utf-8')))
        with (out/'events.jsonl').open('a',encoding='utf-8') as stream:stream.write(row)
    def verify_origins():
        for name,module in tuple(sys.modules.items()):
            if name.startswith(('metaclaw_solvers','metaclaw_core')) and getattr(module,'__file__',None):
                if not Path(module.__file__).resolve().is_relative_to(source):
                    raise RuntimeError('Worker source escaped frozen package capture: '+name)
    try:
        verify_origins()
        # Scientific packages are already imported. Optional in-process Gmsh
        # may load its pinned DLL afterward, but cannot dispatch Python peers.
        sys.addaudithook(_execution_audit)
        write('execution-guard.json',dict(installed_at=stages.utc_now(),
            python_child_process_dispatch=False,python_network_dispatch=False,
            in_process_pinned_gmsh_allowed=mode in ('cad','mesh')))
        if mode=='prepare':
            inputs=out/'inputs'
            packet=stages.prepare_cad(_read(inputs/'scene.json.gz'),_read(inputs/'parent.json.gz'),
                _read(inputs/'protocol.json'),_read(inputs/'interface.json.gz'),
                pdk_root=allocation['pdk_root'],engine_identity=allocation['engine_identity'],checkpoint=guard)
            result=stages.retain_preparation(packet,out/'prepared',checkpoint=guard,admit=guard.admit)
        elif mode=='cad':
            packet=_read(out/'inputs/prepared-cad.json')
            result=stages.execute_cad(packet,checkpoint=guard,admit=guard.admit,write_json=write,event=event)
        elif mode=='mesh':
            result=mesh_stage.execute_mesh(_read(out/'inputs/prepared-cad.json'),
                _read(out/'inputs/cad-result.json'),_read(out/'inputs/cad-census.json'),out,
                checkpoint=guard,admit=guard.admit,write_json=write,event=event)
        else:
            from . import candidate_static60, conditional_dc60
            packet=_read(out/'inputs/prepared-cad.json');stages.validate_cad_packet(packet,checkpoint=guard)
            raw=mesh_stage.load_raw_arrays(out/'inputs/original-mesh-arrays.npz',
                _read(out/'inputs/original-mesh-arrays.json'),checkpoint=guard)
            report=candidate_static60.assemble_and_retain(raw,_read(out/'inputs/cad-result.json'),
                packet['contact_contract'],packet['descriptor'],packet['scene'],out/'result',
                profile=conditional_dc60.ROUTING_PROFILE,memory_budget_bytes=16*2**30,
                checkpoint=guard,admit=guard.admit,pdk_root=packet['pdk_root'])
            reference=_read(out/'inputs/mesh-readback.json')
            if report['original_mesh_counts']!=reference['counts']:
                raise ValueError('Static rebound geometry count differs from original complete mesh')
            result=dict(status='static_assembly_completed',candidate_id=packet['candidate_id'],
                source_member=packet['member'],result_directory=str(out/'result'),
                original_mesh_counts=report['original_mesh_counts'],factorizations=0,solves=0,
                native_dc_calls=0,native_ac_calls=0,physical_interface_qualified=False)
        verify_origins();write('stage-result.json',result);event('worker_completed',dict(mode=mode));return 0
    except BaseException as exc:
        # The reserved receipt space survives an output-admission failure.
        _save(out/'worker-failure.json',dict(at=stages.utc_now(),type=type(exc).__name__,
            message=str(exc),traceback=traceback.format_exc()))
        raise


def run_stage(*,mode,out,python_executable,source_root,candidate_dir=None,interface_path=None,
              prepared_dir=None,cad_dir=None,mesh_dir=None,pdk_root=None,engine_root=None):
    """Issue exactly one fresh bounded operation; no automatic continuation."""
    limits=stage_allocation(mode)
    python_executable=Path(python_executable).resolve();out=Path(out).resolve()
    if (os.name!='nt' or sys.version_info[:3]!=(3,11,7) or
            Path(sys.executable).resolve()!=python_executable):
        raise RuntimeError('Explicit configured Windows CPython3.11.7 required')
    if out.exists():
        raise FileExistsError('Every stage requires a new create-only operation directory')
    if mode=='prepare':
        if any(x is None for x in (candidate_dir,interface_path,pdk_root,engine_root)):
            raise ValueError('Explicit candidate, descriptor, original PDK and pinned engine required')
        inputs=[(Path(candidate_dir)/name,name) for name in ('scene.json.gz','parent.json.gz','protocol.json')]
        inputs.append((Path(interface_path),'interface.json.gz'))
        identity=stages.gmsh_identity(engine_root)
    elif mode=='cad':
        if prepared_dir is None:
            raise ValueError('Closed source preparation directory required')
        prepared_dir=Path(prepared_dir).resolve();_closed_operation(prepared_dir,'prepare','prepared_clean')
        packet=_read(prepared_dir/'prepared/prepared-cad.json')
        identity=packet['engine_identity'];pdk_root=packet['pdk_root']
        inputs=[(prepared_dir/'prepared/prepared-cad.json','prepared-cad.json')]
    else:
        directory=cad_dir if mode=='mesh' else mesh_dir
        if directory is None:raise ValueError('Explicit closed producer operation required')
        directory=Path(directory).resolve()
        _closed_operation(directory,'cad' if mode=='mesh' else 'mesh',
            'cad_completed_clean' if mode=='mesh' else 'mesh_completed_clean')
        packet=_read(directory/'inputs/prepared-cad.json');identity=packet['engine_identity'];pdk_root=packet['pdk_root']
        inputs=[(directory/'inputs/prepared-cad.json','prepared-cad.json'),
            (directory/'completion.json','producer-completion.json'),
            (directory/'stage-result.json','producer-stage-result.json')]
        names=['cad-result.json','cad-census.json'] if mode=='mesh' else [
            'cad-result.json','original-mesh-arrays.npz','original-mesh-arrays.json','mesh-readback.json']
        inputs.extend((directory/name,name) for name in names)
    for path,name in inputs:
        maximum=512*2**20 if name=='original-mesh-arrays.npz' else 64*2**20
        if not path.is_file() or not 0<path.stat().st_size<=maximum:
            raise ValueError('Bounded complete original input required: '+name)
    import psutil
    ancestor=out.parent
    while not ancestor.exists():ancestor=ancestor.parent
    fresh=dict(available_ram_bytes=psutil.virtual_memory().available,free_disk_bytes=shutil.disk_usage(ancestor).free)
    if (fresh['available_ram_bytes']<=limits['committed_memory_bytes']+2*2**30 or
            fresh['free_disk_bytes']<limits['required_free_disk_bytes']):
        raise MemoryError('Fresh stage memory/disk headroom unavailable')
    start=time.monotonic();deadline=start+limits['wall_seconds']
    out.mkdir(parents=True);(out/'inputs').mkdir();source=out/'source-at-dispatch/python'
    def staging_check():
        if time.monotonic()>=deadline:
            raise TimeoutError('Source/input staging consumed fresh operation deadline')
    try:
        roster=_capture_source(source_root,source,checkpoint=staging_check)
        _save(out/'source-roster.json',dict(captured_at=stages.utc_now(),files=roster))
        binding=[]
        for original,name in inputs:
            staging_check()
            with original.open('rb') as src,(out/'inputs'/name).open('xb') as dst:
                shutil.copyfileobj(src,dst,1024*1024)
            binding.append(dict(original_path=str(original.resolve()),staged_path=name,bytes=(out/'inputs'/name).stat().st_size))
        allocation=dict(mode=mode,issued_at=stages.utc_now(),limits=limits,deadline_monotonic=deadline,
            pdk_root=str(Path(pdk_root).resolve()),engine_identity=identity,fresh_resources=fresh,input_binding=binding)
        _save(out/'allocation.json',allocation)
        staging_check()
        if _bytes(out)>limits['output_bytes']-limits['receipt_reserve_bytes']:
            raise MemoryError('Source/input staging exhausted fresh output admission')
    except BaseException as exc:
        result=dict(completed_at=stages.utc_now(),status='not_dispatched',mode=mode,dispatched=False,
            returncode=None,failure=dict(type=type(exc).__name__,message=str(exc)),
            cleanup=dict(all_owned_processes_gone=True,remaining_owned_pids=[]),
            elapsed_seconds=time.monotonic()-start,physical_interface_qualified=False)
        _save(out/'completion.json',result);return result
    env=os.environ.copy();env.update(PYTHONPATH=os.pathsep.join((str(source),str(Path(identity['module_path']).parent))),
        PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    from metaclaw_core import owned_process
    child=None;failure=None;code=None;usage=None;peak=0;dispatched=False;cleanup={}
    try:
        with (out/'worker.log').open('xb') as log,(out/'resources.jsonl').open('x',encoding='utf-8') as resources:
            child=owned_process.popen([str(python_executable),'-B','-m',
                'metaclaw_solvers.rfic_inverse.candidate_stage_process60','--worker',str(out/'allocation.json')],
                cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,max_memory_bytes=limits['committed_memory_bytes'])
            dispatched=True
            _save(out/'owned-process.json',dict(pid=child.pid,created_at=psutil.Process(child.pid).create_time(),
                ownership='suspended-start Windows kill-on-close Job',max_committed_bytes=limits['committed_memory_bytes']))
            while True:
                code=child.poll();ids=_job_ids(child);rss=0
                for pid in ids:
                    try:rss+=psutil.Process(pid).memory_info().rss
                    except psutil.NoSuchProcess:pass
                peak=max(peak,rss);usage=child.resource_usage();used=_bytes(out)
                resources.write(json.dumps(dict(at=stages.utc_now(),elapsed_seconds=time.monotonic()-start,
                    owned_pids=ids,rss_bytes=rss,output_bytes=used,job=usage))+'\n');resources.flush()
                if used>limits['output_bytes']-limits['receipt_reserve_bytes']:
                    raise MemoryError('Owned stage output ceiling exceeded')
                if rss>limits['committed_memory_bytes']:
                    raise MemoryError('Owned stage aggregate RSS ceiling exceeded')
                if time.monotonic()>=deadline:
                    raise TimeoutError('Owned stage deadline exhausted')
                if code is not None:
                    if ids:raise RuntimeError('Worker exited with surviving owned descendants')
                    if code!=0:raise RuntimeError('Owned stage exited with code '+str(code))
                    result=_read(out/'stage-result.json')
                    expected={'prepare':'prepared_only','cad':'native_cad_geometry_passed',
                        'mesh':'native_mesh_geometry_passed','static':'static_assembly_completed'}[mode]
                    if result.get('status')!=expected:
                        raise ValueError('Complete stage-specific result required')
                    break
                time.sleep(.5)
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        end=min(start+limits['wall_seconds']+limits['cleanup_seconds'],time.monotonic()+limits['cleanup_seconds'])
        if child is not None:
            try:
                before=_job_ids(child)
                if before:child.kill()
                ids=_job_ids(child)
                while ids and time.monotonic()<end:
                    time.sleep(.05);ids=_job_ids(child)
                if code is None:code=child.poll()
                cleanup=dict(all_owned_processes_gone=not ids,remaining_owned_pids=ids,owned_before_cleanup=before)
                usage=child.resource_usage()
            except BaseException as exc:
                cleanup=dict(all_owned_processes_gone=False,error=str(exc))
            finally:
                try:
                    child.close()
                    if code is None:code=child.returncode
                except BaseException as exc:
                    cleanup=dict(cleanup,all_owned_processes_gone=False,close_error=str(exc))
                    failure=failure or dict(type=type(exc).__name__,message='Owned Job close failed: '+str(exc))
        else:cleanup=dict(all_owned_processes_gone=True,remaining_owned_pids=[])
        elapsed=time.monotonic()-start
        if elapsed>limits['wall_seconds']+limits['cleanup_seconds']:
            failure=failure or dict(type='AggregateDeadlineExceeded',
                message='Stage work plus owned cleanup exceeded its complete elapsed allocation')
        successful={'prepare':'prepared_clean','cad':'cad_completed_clean','mesh':'mesh_completed_clean','static':'static_completed_clean'}
        status=successful[mode] if failure is None else 'stage_failed_clean'
        if not cleanup['all_owned_processes_gone']:
            status='cleanup_unknown';failure=failure or dict(type='CleanupUnknown',message='Owned Job closure unverified')
        _save(out/'completion.json',dict(completed_at=stages.utc_now(),status=status,mode=mode,
            dispatched=dispatched,returncode=code,failure=failure,cleanup=cleanup,
            elapsed_seconds=elapsed,peak_observed_rss_bytes=peak,job_usage=usage,
            physical_interface_qualified=False))
    return _read(out/'completion.json')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group()
    action.add_argument('--prepare',action='store_true');action.add_argument('--execute-cad',action='store_true')
    action.add_argument('--execute-mesh',action='store_true');action.add_argument('--execute-static',action='store_true')
    action.add_argument('--status',type=Path);action.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    for name in ('out','python','source-root','candidate-dir','interface','prepared-dir','cad-dir','mesh-dir','pdk-root','engine-root'):
        parser.add_argument('--'+name,type=Path)
    args=parser.parse_args(argv)
    if args.worker:return _worker(args.worker)
    if args.status:
        path=args.status/'completion.json'
        print(json.dumps(_read(path) if path.exists() else dict(status='not_closed'),indent=2));return 0
    if not (args.prepare or args.execute_cad or args.execute_mesh or args.execute_static):
        print(json.dumps(dict(status='prepared_only',source_preparation=PREPARE_ALLOCATION,
            proposed_native_cad=stages.CAD_ALLOCATION,proposed_mesh=mesh_stage.MESH_ALLOCATION,
            proposed_static=mesh_stage.STATIC_ALLOCATION,native_execution=False),indent=2));return 0
    if any(x is None for x in (args.out,args.python,args.source_root)):
        parser.error('Explicit --out, --python and --source-root required')
    mode='prepare' if args.prepare else 'cad' if args.execute_cad else 'mesh' if args.execute_mesh else 'static'
    result=run_stage(mode=mode,out=args.out,
        python_executable=args.python,source_root=args.source_root,candidate_dir=args.candidate_dir,
        interface_path=args.interface,prepared_dir=args.prepared_dir,cad_dir=args.cad_dir,mesh_dir=args.mesh_dir,
        pdk_root=args.pdk_root,engine_root=args.engine_root)
    print(json.dumps(dict(status=result['status'],failure=result['failure'],output=str(args.out)),indent=2))
    return 0 if result['failure'] is None else 2


if __name__=='__main__':
    raise SystemExit(main())
