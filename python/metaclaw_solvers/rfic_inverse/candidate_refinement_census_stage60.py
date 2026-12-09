"""Owned original-mesh refinement census; a proposal is the default action."""
from pathlib import Path
import argparse,json,os,shutil,subprocess,sys,time,traceback
import numpy as np

from . import candidate_refinement_census60 as census
from . import candidate_maxwell_stage60 as assembly
from . import candidate_maxwell_io60 as io
from . import candidate_stage_process60 as owner
from . import candidate_gpu_contract60 as contract
from . import candidate_basis_stage60 as basis_stage
from .candidate_stages60 import utc_now
from .conditional_capture60 import InventoryCheckpoint
from .immutable_inputs60 import ReadOnlyInputs

SCHEMA='metahz.rfic60-candidate-refinement-census-operation/1'
POLICY='original_routing_v2_refinement_census_32g_v1'
LIMITS=dict(work_seconds=1800,cleanup_seconds=60,total_seconds=1860,
    committed_memory_bytes=32*2**30,headroom_bytes=4*2**30,output_bytes=2*2**30,
    result_output_bytes=256*2**20,receipt_reserve_bytes=16*2**20,source_bytes=64*2**20,
    required_free_disk_bytes=4*2**30,cpu_threads=1,native_calls=0,gpu_calls=0,
    mesh_calls=0,operator_assemblies=0,automatic_continuations=0)


def prepare_request(*,mesh_directory,checkpoint,additional_memory_bytes=0,additional_disk_bytes=0):
    started=time.monotonic()
    if not callable(checkpoint):raise ValueError('Owned finite census preparation checkpoint required')
    def check():
        checkpoint()
        if time.monotonic()-started>120:raise TimeoutError('Census metadata preflight exceeded120seconds')
    for key,value in (('additional memory',additional_memory_bytes),('additional disk',additional_disk_bytes)):
        contract.integer(value,key)
    mesh=Path(mesh_directory).resolve(strict=True);check()
    packet,_=assembly._clean_mesh(mesh)
    basis_stage._closed(owner._read(mesh/'completion.json'),'mesh')
    if packet.get('member')!=census.interface.MEMBER_V2:raise ValueError('Only original corrected routing-v2 packet admitted')
    files=[mesh/name for name in ('completion.json','stage-result.json','inputs/prepared-cad.json',
        'cad-result.json','cad-census.json','original-mesh-arrays.json','original-mesh-arrays.npz','mesh-readback.json')]
    pdk=Path(packet['pdk_root'])
    if not pdk.is_absolute():raise ValueError('Explicit original absolute PDK root required')
    files.append(pdk/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib/sg13g2_tech.json')
    inputs=[]
    for path in files:
        check();path=path.resolve(strict=True)
        maximum=512*2**20 if path.suffix=='.npz' else 64*2**20
        inputs.append(dict(path=str(path),bytes=contract.regular(path,maximum=maximum)))
    total=sum(r['bytes'] for r in inputs)
    if total>2*2**30:raise MemoryError('Complete original census input roster exceeded')
    # Retain both original parsed packets and repeated canonical reconstruction;
    # this is a conservative reservation, still enforced by the aggregate Job.
    metadata_reserve=max(1024*2**20,64*sum(r['bytes'] for r in inputs if not r['path'].endswith('.npz'))+LIMITS['source_bytes'])
    with ReadOnlyInputs([r['path'] for r in inputs],maximum_bytes=total,checkpoint=check):
        current,_=assembly._clean_mesh(mesh)
        if current!=packet:raise ValueError('Original packet changed during census preparation')
        metadata=owner._read(mesh/'original-mesh-arrays.json');arrays=metadata.get('arrays',{})
        if set(arrays)!=assembly.RAW_NAMES:raise ValueError('Complete original eight-array census headers required')
        raw=0
        for name,row in arrays.items():
            shape=row['shape'];dtype=np.dtype(row['dtype'])
            if dtype.kind not in 'fi' or dtype.hasobject or len(shape)>2 or any(type(n) is not int or n<0 for n in shape):
                raise ValueError('Exact bounded original census header required')
            raw+=int(np.prod(shape,dtype=object))*dtype.itemsize
        estimate=census.forecast(nodes=arrays['nodes_um']['shape'][0],cells=arrays['tetrahedra']['shape'][0],
            surface_triangles=arrays['surface_triangles']['shape'][0],raw_bytes=raw,metadata_reserve_bytes=metadata_reserve)
    return dict(schema=SCHEMA,mode='census',policy=POLICY,limits=LIMITS,
        mesh_directory=str(mesh),candidate_id=packet['candidate_id'],member=packet['member'],
        original_pdk_root=str(pdk),inputs=inputs,input_bytes=total,forecast=estimate,
        additional_memory_bytes=additional_memory_bytes,additional_disk_bytes=additional_disk_bytes,
        mesh_created=False,native_calls=0,gpu_calls=0,physical_qualification=False)


def retain_result(directory,result,sets,*,checkpoint,admit):
    directory=Path(directory)
    if directory.exists():raise FileExistsError('Create-only census output required')
    expected={'source','cap','source_cap','conductor','conductor_interface','exterior'}
    if set(sets)!=expected:raise ValueError('Complete original six selection rosters required')
    for name,value in sets.items():
        if (not isinstance(value,np.ndarray) or value.dtype!=np.int64 or value.ndim!=1
                or np.any(value<0) or np.any(value>=result['counts']['cells'])
                or np.any(np.diff(value)<=0) or len(value)!=result['selection_counts'][name]):
            raise ValueError('Exact distinct ordered original census selections required')
    raw=sum(v.nbytes for v in sets.values())+len(sets)*65536
    encoded=json.dumps(result,indent=2,allow_nan=False).encode('utf8')
    if raw+len(encoded)>LIMITS['result_output_bytes']:raise MemoryError('Complete census output bound exceeded')
    checkpoint();admit(raw+len(encoded));directory.mkdir()
    with (directory/'original-selection-cells.npz').open('xb') as stream:np.savez(stream,**sets)
    roster={k:dict(shape=list(v.shape),dtype=v.dtype.str,fortran=False) for k,v in sets.items()}
    restored=io.read_array_bank(directory/'original-selection-cells.npz',roster,memory_budget_bytes=2*raw+2**20,
        file_budget_bytes=raw,checkpoint=checkpoint)
    if any(not np.array_equal(v,restored[k]) for k,v in sets.items()):raise ValueError('Original selection transport differs')
    io._write_json(directory/'census-result.json',dict(result,selection_array_roster=roster,
        selection_arrays_reread_exactly=True),checkpoint,admit)
    return owner._read(directory/'census-result.json')


def _worker(path):
    path=Path(path).resolve();out=path.parent;allocation=owner._read(path);request=allocation['request']
    contract.exact(allocation,schema=SCHEMA)
    if request['limits']!=LIMITS or request['policy']!=POLICY:raise ValueError('Exact original census allocation required')
    guard=InventoryCheckpoint(lambda:owner._bytes(out),deadline=allocation['deadline_monotonic'],
        max_bytes=LIMITS['output_bytes'],reserve_bytes=LIMITS['receipt_reserve_bytes'])
    source=out/'source-at-dispatch/python';lease=None
    def origins():
        for name,module in tuple(sys.modules.items()):
            if name.startswith(('metaclaw_solvers','metaclaw_core')) and getattr(module,'__file__',None):
                if not Path(module.__file__).resolve().is_relative_to(source):raise RuntimeError('Census import escaped source capture')
    def write(name,value):io._write_json(out/name,value,guard,guard.admit)
    try:
        origins();sys.addaudithook(owner._execution_audit)
        lease=ReadOnlyInputs([r['path'] for r in request['inputs']],maximum_bytes=request['input_bytes'],checkpoint=guard,
            expected=allocation['input_file_identities']).__enter__()
        checked=prepare_request(mesh_directory=request['mesh_directory'],checkpoint=guard,
            additional_memory_bytes=request['additional_memory_bytes'],additional_disk_bytes=request['additional_disk_bytes'])
        if checked!=request:raise ValueError('Original census request changed under input leases')
        write('input-lease.json',lease.verify());mesh=Path(request['mesh_directory']);packet,_=assembly._clean_mesh(mesh)
        raw=assembly._load_mesh_arrays(mesh/'original-mesh-arrays.npz',owner._read(mesh/'original-mesh-arrays.json'),checkpoint=guard)
        cad=owner._read(mesh/'cad-result.json')
        result,sets=census.census_candidate(raw,cad,packet['contact_contract'],packet['descriptor'],packet['scene'],
            pdk_root=request['original_pdk_root'],memory_budget_bytes=LIMITS['committed_memory_bytes'],checkpoint=guard,
            metadata_reserve_bytes=request['forecast']['packet_and_source_reserve_bytes'])
        if result['aggregate_forecast']!=request['forecast']:raise ValueError('Actual census memory differs from original header forecast')
        retained=retain_result(out/'outputs',result,sets,checkpoint=guard,admit=guard.admit)
        guard();origins();lease.verify()
        write('stage-result.json',dict(status='census_completed',mode='census',candidate_id=request['candidate_id'],
            result=retained,original_input_read_leases=True,native_calls=0,gpu_calls=0,physical_qualification=False));return 0
    except BaseException as exc:
        try:owner._save(out/'worker-failure.json',dict(type=type(exc).__name__,message=str(exc)[:4096],traceback=traceback.format_exc(limit=10)[-16384:]))
        except BaseException:pass
        return 1
    finally:
        if lease is not None:lease.close()


def run_stage(*,out,mesh_directory,source_root,python_executable,
              additional_memory_bytes=0,additional_disk_bytes=0):
    started=time.monotonic();deadline=started+LIMITS['work_seconds'];out=Path(out).resolve();exe=Path(python_executable).resolve()
    if os.name!='nt' or sys.version_info[:3]!=(3,11,7) or Path(sys.executable).resolve()!=exe:
        raise RuntimeError('Configured Windows CPython3.11.7 required')
    if out.exists():raise FileExistsError('Create-only census operation required')
    def before():
        if time.monotonic()>=deadline:raise TimeoutError('Aggregate census work deadline exceeded')
    request=prepare_request(mesh_directory=mesh_directory,checkpoint=before,
        additional_memory_bytes=additional_memory_bytes,additional_disk_bytes=additional_disk_bytes)
    import psutil
    ancestor=out.parent
    while not ancestor.exists():ancestor=ancestor.parent
    fresh=dict(available_ram_bytes=psutil.virtual_memory().available,free_disk_bytes=shutil.disk_usage(ancestor).free)
    if (fresh['available_ram_bytes']<LIMITS['committed_memory_bytes']+LIMITS['headroom_bytes']+additional_memory_bytes
            or fresh['free_disk_bytes']<LIMITS['required_free_disk_bytes']+additional_disk_bytes):
        raise MemoryError('Fresh aggregate census memory/disk reservation unavailable')
    out.mkdir(parents=True);source=out/'source-at-dispatch/python';child=None;lease=None;failure=None;code=None;dispatched=False;usage=None
    guard=InventoryCheckpoint(lambda:owner._bytes(out),deadline=deadline,max_bytes=LIMITS['output_bytes'],reserve_bytes=LIMITS['receipt_reserve_bytes'])
    def write(name,value):io._write_json(out/name,value,guard,guard.admit)
    try:
        guard.admit(LIMITS['source_bytes'])
        roster=owner._capture_source(source_root,source,checkpoint=guard);write('source-roster.json',dict(at=utc_now(),files=roster))
        lease=ReadOnlyInputs([r['path'] for r in request['inputs']],maximum_bytes=request['input_bytes'],checkpoint=guard).__enter__()
        identities=lease.verify()
        write('allocation.json',dict(schema=SCHEMA,request=request,issued_at=utc_now(),deadline_monotonic=deadline,
            input_file_identities=identities['files'],fresh_resources=fresh))
        env=os.environ.copy();env.update(PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        from metaclaw_core import owned_process
        with (out/'worker.log').open('xb') as log,(out/'resources.jsonl').open('x') as stats:
            child=owned_process.popen([str(exe),'-B','-m','metaclaw_solvers.rfic_inverse.candidate_refinement_census_stage60','--worker',str(out/'allocation.json')],
                cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,max_memory_bytes=LIMITS['committed_memory_bytes'])
            dispatched=True;write('owned-process.json',dict(pid=child.pid,created_at=psutil.Process(child.pid).create_time()))
            while True:
                guard();code=child.poll();ids=owner._job_ids(child);usage=child.resource_usage();rss=0
                for pid in ids:
                    try:rss+=psutil.Process(pid).memory_info().rss
                    except psutil.NoSuchProcess:pass
                row=json.dumps(dict(at=utc_now(),elapsed_seconds=time.monotonic()-started,pids=ids,rss_bytes=rss,job=usage))+'\n'
                guard.admit(len(row.encode('utf8')));stats.write(row);stats.flush()
                if rss>LIMITS['committed_memory_bytes']:raise MemoryError('Complete owned census RSS exceeded')
                if code is not None:
                    if code!=0 or ids:raise RuntimeError('Census worker failed or owned descendants remain')
                    result=owner._read(out/'stage-result.json')
                    contract.exact(result,status='census_completed',mode='census',candidate_id=request['candidate_id'],native_calls=0,gpu_calls=0)
                    break
                time.sleep(1.)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc)[:4096])
    finally:
        cleanup=dict(all_owned_processes_gone=child is None,remaining_owned_pids=[]);end=min(started+LIMITS['total_seconds'],time.monotonic()+LIMITS['cleanup_seconds'])
        if child is not None:
            try:
                ids=owner._job_ids(child)
                if ids:child.kill()
                ids=owner._job_ids(child)
                while ids and time.monotonic()<end:time.sleep(.05);ids=owner._job_ids(child)
                if code is None:code=child.poll()
                cleanup=dict(all_owned_processes_gone=not ids,remaining_owned_pids=ids);usage=child.resource_usage()
            except BaseException as exc:cleanup=dict(all_owned_processes_gone=False,error=str(exc))
            finally:
                try:child.close()
                except BaseException as exc:cleanup.update(all_owned_processes_gone=False,close_error=str(exc))
        if lease is not None:
            try:lease.verify()
            except BaseException as exc:failure=failure or dict(type=type(exc).__name__,message=str(exc))
            finally:
                try:lease.close();cleanup['input_leases_closed']=True
                except BaseException as exc:
                    cleanup.update(input_leases_closed=False,input_lease_close_error=str(exc));failure=failure or dict(type=type(exc).__name__,message=str(exc))
        else:cleanup['input_leases_closed']=True
        elapsed=time.monotonic()-started
        if elapsed>LIMITS['total_seconds']:failure=failure or dict(type='AggregateDeadlineExceeded',message='Census work plus cleanup exceeded budget')
        status='census_completed_clean' if failure is None else 'stage_failed_clean'
        if not cleanup['all_owned_processes_gone'] or not cleanup['input_leases_closed']:
            status='cleanup_unknown';failure=failure or dict(type='CleanupUnknown',message='Complete original Job/input closure required')
        result=dict(schema=SCHEMA,mode='census',status=status,completed_at=utc_now(),dispatched=dispatched,returncode=code,
            failure=failure,cleanup=cleanup,elapsed_seconds=elapsed,job_usage=usage,physical_qualification=False)
        owner._save(out/'completion.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--execute',action='store_true')
    action.add_argument('--prepare',action='store_true');action.add_argument('--worker',type=Path)
    parser.add_argument('--mesh-directory',type=Path);parser.add_argument('--out',type=Path)
    parser.add_argument('--source-root',type=Path);parser.add_argument('--python-executable',type=Path)
    parser.add_argument('--additional-memory-bytes',type=int,default=0);parser.add_argument('--additional-disk-bytes',type=int,default=0)
    args=parser.parse_args(argv)
    if args.worker:return _worker(args.worker)
    if not args.execute and not args.prepare:
        print(json.dumps(dict(status='proposal_only',policy=POLICY,limits=LIMITS,dispatched=False,physical_qualification=False),indent=2));return 0
    if args.mesh_directory is None:parser.error('Original closed corrected mesh required')
    kwargs=dict(mesh_directory=args.mesh_directory,additional_memory_bytes=args.additional_memory_bytes,
        additional_disk_bytes=args.additional_disk_bytes)
    if args.prepare:
        print(json.dumps(prepare_request(**kwargs,checkpoint=lambda:None),indent=2));return 0
    if any(x is None for x in (args.out,args.source_root,args.python_executable)):parser.error('Fresh output, source root and configured Python required')
    result=run_stage(**kwargs,out=args.out,source_root=args.source_root,python_executable=args.python_executable)
    print(json.dumps(result,indent=2));return 0 if result['status']=='census_completed_clean' else 1


if __name__=='__main__':raise SystemExit(main())

