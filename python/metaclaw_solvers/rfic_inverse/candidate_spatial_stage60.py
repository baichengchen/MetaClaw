"""Separate owned corrected RF spatial readback; proposal-only by default."""
from pathlib import Path
import argparse,json,os,shutil,subprocess,sys,time,traceback

from . import candidate_composition_stage60 as compose_stage
from . import candidate_composition60 as compose
from . import candidate_field_stage60 as field
from . import candidate_maxwell_stage60 as assembly
from . import candidate_frequency60 as frequency
from . import candidate_spatial60 as spatial
from . import candidate_maxwell_io60 as io
from . import candidate_stage_process60 as owner
from . import candidate_gpu_contract60 as gpu
from .candidate_stages60 import utc_now
from .conditional_capture60 import InventoryCheckpoint
from .immutable_inputs60 import ReadOnlyInputs

SCHEMA='metahz.rfic60-candidate-spatial-operation/1'
POLICY='routing_spatial_256g_v1'
LIMITS=dict(work_seconds=7200,cleanup_seconds=60,total_seconds=7260,
    committed_memory_bytes=256*2**30,headroom_bytes=16*2**30,output_bytes=2*2**30,
    result_output_bytes=2**30,receipt_reserve_bytes=16*2**20,source_bytes=64*2**20,
    required_free_disk_bytes=8*2**30,cpu_threads=8,source_rows=65536,cell_batch=64,
    native_calls=0,gpu_calls=0,automatic_continuations=0)


def _closed_composition(path):
    root=Path(path).resolve(strict=True)
    end=owner._closed_operation(root,'composition','composition_completed_clean')
    gpu.exact(end,schema=compose_stage.SCHEMA)
    if (end.get('physical_qualification') is not False or end['cleanup'].get('input_leases_closed') is not True
            or any(end['cleanup'].get(k) for k in ('error','close_error','cleanup_errors','input_lease_close_error'))):
        raise ValueError('Exact original composition cleanup and false qualification required')
    allocation=owner._read(root/'allocation.json')
    gpu.exact(allocation,schema=compose_stage.SCHEMA)
    result=owner._read(root/'outputs/composition-result.json')
    gpu.exact(result,schema=compose.SCHEMA,status='conditional_amplifier_composition_complete',
        exact_export_reread=True,complete_original_terminal_count=18,physical_qualification=False,eligible=False)
    stage=owner._read(root/'stage-result.json')
    gpu.exact(stage,mode='composition',status='composition_completed',native_calls=0,gpu_calls=0,
        original_input_read_leases=True,physical_qualification=False)
    if stage['result']!=result:raise ValueError('Completed composition stage and export differ')
    return root,allocation,result


def _prior_identities(operations):
    rows={}
    for root in operations:
        root=Path(root);allocation=owner._read(root/'allocation.json');lease=owner._read(root/'input-lease.json')
        values=allocation.get('input_file_identities')
        if (not isinstance(values,list) or not values or lease.get('files')!=values
                or lease.get('share_read_only') is not True or lease.get('write_and_delete_denied') is not True):
            raise ValueError('Original complete read-only field/composition identity receipt required')
        for row in values:
            if set(row)!={'path','volume_serial','file_index','bytes','write_time_100ns'}:
                raise ValueError('Exact original file identity fields required')
            key=os.path.normcase(str(Path(row['path']).resolve()))
            if key in rows and rows[key]!=row:raise ValueError('Original producer input identity changed between stages')
            rows[key]=row
    return rows


def verify_prior_identities(actual,expected):
    found={os.path.normcase(str(Path(r['path']).resolve())):r for r in actual}
    if any(found.get(key)!=row for key,row in expected.items()):
        raise ValueError('Original completed producer input bytes/identity/write-time no longer match')


def spatial_forecast(metadata,field_limits):
    summary=metadata['candidate_summary'];n=summary['mixed_after_caps'];nt=summary['tetrahedra'];nf=summary['exterior_triangles']
    for name,value in (('mixed',n),('cells',nt),('faces',nf)):gpu.integer(value,name,1)
    banks=metadata['bank_reservations']
    snapshot=2*sum(banks[k] for k in ('original_topology_materials','embedding_times6','gradient_times6'))
    snapshot+=8*summary['electric_before_caps']+64*2**20
    terms=field_limits['memory_terms'];wrapper=field_limits['wrapper_resident_bytes']
    # Both all51 original file-backed maps and the new one-drive pair count
    # toward the conservative simultaneous live reservation.
    workspace=snapshot+51*16*(n+17)+32*n+64*nt+1024*2**20
    peak=max(16*2**30,terms['restore_peak']+wrapper,terms['resident']+wrapper+workspace)
    result=32*n+64*nt+128*nf+128*2**20
    if peak>LIMITS['committed_memory_bytes'] or result>LIMITS['result_output_bytes']:
        raise MemoryError('Complete corrected spatial restore/workspace/output exceeds named allocation')
    return dict(estimated_peak_bytes=peak,spatial_workspace_bytes=workspace,extractor_snapshot_upper_bytes=snapshot,
        original_restore_peak_bytes=terms['restore_peak'],original_resident_upper_bytes=terms['resident'],
        wrapper_resident_bytes=wrapper,result_bytes_upper=result,mixed_unknowns=n,cells=nt,exterior_faces=nf,
        whole_domain_energy_scope=False,physical_qualification=False)


def prepare_request(*,composition_operation,frequency_hz,member,paired_library,checkpoint,
                    additional_memory_bytes=0,additional_disk_bytes=0):
    start=time.monotonic()
    if not callable(checkpoint):raise ValueError('Owned finite preflight checkpoint required')
    def check():
        checkpoint()
        if time.monotonic()-start>300:raise TimeoutError('Spatial preflight exceeded300seconds')
    if type(frequency_hz) is not float or frequency_hz not in compose.FREQUENCIES or member not in ('A','B','C'):
        raise ValueError('One declared member and exact floating-point sample required')
    for key,value in (('additional memory',additional_memory_bytes),('additional disk',additional_disk_bytes)):
        gpu.integer(value,key)
    root,allocation,result=_closed_composition(composition_operation);check()
    original=allocation['request']
    request=compose_stage.prepare_request(ac_operation=original['ac_operation'],numerical_operations=original['numerical_operations'],
        current_operations=original['current_operations'],checkpoint=check)
    if original!=request:raise ValueError('Exact original composition request and all dependencies required')
    chosen=[r for r in result['observations'] if r['frequency_hz']==frequency_hz]
    if len(chosen)!=1 or chosen[0]['current_operation'] is None:
        raise ValueError('One completed exact numerical/current sample required')
    row=chosen[0];num=Path(row['numerical_operation']).resolve();cur=Path(row['current_operation']).resolve()
    numerical=owner._read(num/'allocation.json')
    fr,pairs=field.prepare_request(mode='current',assembly_operation=numerical['assembly_operation'],
        native_operation=numerical['native_operation'],numerical_operation=num,expected_ac_operation=request['ac_operation'],
        paired_library=paired_library,checkpoint=check,resource_policy='routing_256g_v1')
    if fr['frequency_hz']!=frequency_hz:raise ValueError('Original selected field frequency differs')
    rows={}
    def add(path):
        check();path=Path(path).resolve(strict=True);size=gpu.regular(path,maximum=256*2**30)
        rows[os.path.normcase(str(path))]=dict(path=str(path),bytes=size)
        if len(rows)>4096 or sum(r['bytes'] for r in rows.values())>2*2**40:raise MemoryError('Finite complete original input lease roster exceeded')
    for path,_ in pairs:add(path)
    for item in request['inputs']:add(item['path'])
    for target in (root,num,cur):
        for name in ('allocation.json','completion.json','stage-result.json','input-lease.json'):add(target/name)
    for path,_ in field._files(root/'outputs','composition-outputs',check):add(path)
    prior=_prior_identities((root,num,cur))
    # Lease the complete original prior roster, even if an auxiliary receipt is
    # not needed by the later quadrature. Nothing is copied or silently dropped.
    for item in prior.values():add(item['path'])
    ordered=sorted(rows.values(),key=lambda r:os.path.normcase(r['path']));total=sum(r['bytes'] for r in ordered)
    with ReadOnlyInputs([r['path'] for r in ordered],maximum_bytes=total,checkpoint=check) as lease:
        verify_prior_identities(lease.verify()['files'],prior)
        metadata=owner._read(Path(fr['assembly_operation'])/'outputs/assembly-metadata.json')
        forecast=spatial_forecast(metadata,fr['limits'])
    return dict(schema=SCHEMA,mode='spatial',policy=POLICY,composition_operation=str(root),composition_request=request,
        numerical_operation=str(num),current_operation=str(cur),field_request=fr,frequency_hz=frequency_hz,member=member,
        candidate_id=request['candidate_id'],source_member=request['member'],inputs=ordered,input_bytes=total,
        original_identity_requirements=prior,forecast=forecast,limits=LIMITS,
        additional_memory_bytes=additional_memory_bytes,additional_disk_bytes=additional_disk_bytes,
        large_inputs_copied=False,native_calls=0,gpu_calls=0,physical_qualification=False)


def _worker(path):
    path=Path(path).resolve();out=path.parent;allocation=owner._read(path);request=allocation['request']
    gpu.exact(allocation,schema=SCHEMA)
    if request['limits']!=LIMITS or request['policy']!=POLICY:raise ValueError('Exact finite spatial allocation required')
    guard=InventoryCheckpoint(lambda:owner._bytes(out),deadline=allocation['deadline_monotonic'],
        max_bytes=LIMITS['output_bytes'],reserve_bytes=LIMITS['receipt_reserve_bytes'])
    def write(name,value):io._write_json(out/name,value,guard,guard.admit)
    source=out/'source-at-dispatch/python';lease=None
    def origins():
        for name,module in tuple(sys.modules.items()):
            if name.startswith(('metaclaw_solvers','metaclaw_core')) and getattr(module,'__file__',None):
                if not Path(module.__file__).resolve().is_relative_to(source):raise RuntimeError('Spatial import escaped captured source')
    try:
        origins();sys.addaudithook(owner._execution_audit)
        lease=ReadOnlyInputs([r['path'] for r in request['inputs']],maximum_bytes=request['input_bytes'],checkpoint=guard,
            expected=allocation['input_file_identities']).__enter__()
        fr=request['field_request']
        checked=prepare_request(composition_operation=request['composition_operation'],frequency_hz=request['frequency_hz'],member=request['member'],
            paired_library=fr['paired_library'],checkpoint=guard,additional_memory_bytes=request['additional_memory_bytes'],
            additional_disk_bytes=request['additional_disk_bytes'])
        if checked!=request:raise ValueError('Spatial request changed after acquiring original input leases')
        write('input-lease.json',lease.verify())
        # Native basis replay is complete before the large Maxwell restore.
        drive=spatial.replay_composed_drive(request['composition_operation'],request['composition_request'],
            frequency_hz=request['frequency_hz'],member=request['member'],checkpoint=guard,memory_budget_bytes=16*2**30)
        mesh=Path(fr['mesh_directory']);packet,_=assembly._clean_mesh(mesh)
        raw=assembly._load_mesh_arrays(mesh/'original-mesh-arrays.npz',owner._read(mesh/'original-mesh-arrays.json'),checkpoint=guard)
        cad=owner._read(mesh/'cad-result.json');budget=LIMITS['committed_memory_bytes']-fr['limits']['wrapper_resident_bytes']
        rebound=frequency.restore_candidate(raw,cad,packet['contact_contract'],packet['descriptor'],packet['scene'],
            Path(fr['assembly_operation'])/'outputs',enrichment=fr['enrichment'],binding_memory_bytes=fr['limits']['binding_memory_bytes'],
            memory_budget_bytes=budget,preparation_timeout_seconds=LIMITS['work_seconds'],checkpoint=guard,pdk_root=packet['pdk_root'])
        from .parallel_paired_csr60 import ParallelPairedCSR
        result=spatial.run_spatial(rebound,raw,cad,packet,drive,out/'outputs',memory_budget_bytes=budget,
            output_budget_bytes=LIMITS['result_output_bytes'],checkpoint=guard,admit=guard.admit,
            paired_backend=ParallelPairedCSR(fr['paired_library'],workers=LIMITS['cpu_threads']))
        guard();origins();verify_prior_identities(lease.verify()['files'],request['original_identity_requirements'])
        write('stage-result.json',dict(status='spatial_completed',mode='spatial',candidate_id=request['candidate_id'],
            member=request['member'],frequency_hz=request['frequency_hz'],result=result,original_input_read_leases=True,
            native_calls=0,gpu_calls=0,physical_qualification=False));return 0
    except BaseException as exc:
        try:owner._save(out/'worker-failure.json',dict(type=type(exc).__name__,message=str(exc)[:4096],traceback=traceback.format_exc(limit=10)[-16384:]))
        except BaseException:pass
        return 1
    finally:
        if lease is not None:lease.close()


def run_stage(*,out,composition_operation,frequency_hz,member,paired_library,source_root,python_executable,
              additional_memory_bytes=0,additional_disk_bytes=0):
    started=time.monotonic();deadline=started+LIMITS['work_seconds'];out=Path(out).resolve();exe=Path(python_executable).resolve()
    if os.name!='nt' or sys.version_info[:3]!=(3,11,7) or Path(sys.executable).resolve()!=exe:
        raise RuntimeError('Configured Windows CPython3.11.7 required')
    if out.exists():raise FileExistsError('Create-only spatial operation required')
    def before():
        if time.monotonic()>=deadline:raise TimeoutError('Aggregate spatial work deadline exceeded')
    request=prepare_request(composition_operation=composition_operation,frequency_hz=frequency_hz,member=member,
        paired_library=paired_library,checkpoint=before,additional_memory_bytes=additional_memory_bytes,additional_disk_bytes=additional_disk_bytes)
    import psutil
    ancestor=out.parent
    while not ancestor.exists():ancestor=ancestor.parent
    fresh=dict(available_ram_bytes=psutil.virtual_memory().available,free_disk_bytes=shutil.disk_usage(ancestor).free)
    if (fresh['available_ram_bytes']<LIMITS['committed_memory_bytes']+LIMITS['headroom_bytes']+additional_memory_bytes
            or fresh['free_disk_bytes']<LIMITS['required_free_disk_bytes']+additional_disk_bytes):
        raise MemoryError('Fresh aggregate spatial memory/disk reservation unavailable')
    out.mkdir(parents=True);source=out/'source-at-dispatch/python';child=None;lease=None;failure=None;code=None;dispatched=False;usage=None
    guard=InventoryCheckpoint(lambda:owner._bytes(out),deadline=deadline,max_bytes=LIMITS['output_bytes'],reserve_bytes=LIMITS['receipt_reserve_bytes'])
    def write(name,value):io._write_json(out/name,value,guard,guard.admit)
    try:
        guard.admit(LIMITS['source_bytes'])
        roster=owner._capture_source(source_root,source,checkpoint=guard);write('source-roster.json',dict(at=utc_now(),files=roster))
        lease=ReadOnlyInputs([r['path'] for r in request['inputs']],maximum_bytes=request['input_bytes'],checkpoint=guard).__enter__()
        identities=lease.verify();verify_prior_identities(identities['files'],request['original_identity_requirements'])
        write('allocation.json',dict(schema=SCHEMA,request=request,issued_at=utc_now(),deadline_monotonic=deadline,
            input_file_identities=identities['files'],fresh_resources=fresh))
        env=os.environ.copy();env.update(PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        from metaclaw_core import owned_process
        with (out/'worker.log').open('xb') as log,(out/'resources.jsonl').open('x') as stats:
            child=owned_process.popen([str(exe),'-B','-m','metaclaw_solvers.rfic_inverse.candidate_spatial_stage60','--worker',str(out/'allocation.json')],
                cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,max_memory_bytes=LIMITS['committed_memory_bytes'])
            dispatched=True;write('owned-process.json',dict(pid=child.pid,created_at=psutil.Process(child.pid).create_time()))
            while True:
                guard();code=child.poll();ids=owner._job_ids(child);usage=child.resource_usage();rss=0
                for pid in ids:
                    try:rss+=psutil.Process(pid).memory_info().rss
                    except psutil.NoSuchProcess:pass
                row=json.dumps(dict(at=utc_now(),elapsed_seconds=time.monotonic()-started,pids=ids,rss_bytes=rss,job=usage))+'\n'
                guard.admit(len(row.encode('utf8')));stats.write(row);stats.flush()
                if rss>LIMITS['committed_memory_bytes']:raise MemoryError('Complete owned spatial RSS exceeded')
                if code is not None:
                    if code!=0 or ids:raise RuntimeError('Spatial worker failed or owned descendants remain')
                    result=owner._read(out/'stage-result.json')
                    gpu.exact(result,status='spatial_completed',mode='spatial',candidate_id=request['candidate_id'],native_calls=0,gpu_calls=0)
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
            try:verify_prior_identities(lease.verify()['files'],request['original_identity_requirements'])
            except BaseException as exc:failure=failure or dict(type=type(exc).__name__,message=str(exc))
            finally:
                try:lease.close();cleanup['input_leases_closed']=True
                except BaseException as exc:
                    cleanup.update(input_leases_closed=False,input_lease_close_error=str(exc));failure=failure or dict(type=type(exc).__name__,message=str(exc))
        else:cleanup['input_leases_closed']=True
        elapsed=time.monotonic()-started
        if elapsed>LIMITS['total_seconds']:failure=failure or dict(type='AggregateDeadlineExceeded',message='Spatial work plus cleanup exceeded budget')
        status='spatial_completed_clean' if failure is None else 'stage_failed_clean'
        if not cleanup['all_owned_processes_gone'] or not cleanup['input_leases_closed']:
            status='cleanup_unknown';failure=failure or dict(type='CleanupUnknown',message='Complete original Job/input closure required')
        result=dict(schema=SCHEMA,mode='spatial',status=status,completed_at=utc_now(),dispatched=dispatched,returncode=code,
            failure=failure,cleanup=cleanup,elapsed_seconds=elapsed,job_usage=usage,physical_qualification=False)
        owner._save(out/'completion.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--execute',action='store_true');action.add_argument('--prepare',action='store_true');action.add_argument('--worker',type=Path)
    parser.add_argument('--composition-operation',type=Path);parser.add_argument('--frequency-hz',type=float,default=60e9)
    parser.add_argument('--member',choices=('A','B','C'),default='B');parser.add_argument('--paired-library',type=Path)
    parser.add_argument('--out',type=Path);parser.add_argument('--source-root',type=Path);parser.add_argument('--python-executable',type=Path)
    parser.add_argument('--additional-memory-bytes',type=int,default=0);parser.add_argument('--additional-disk-bytes',type=int,default=0)
    args=parser.parse_args(argv)
    if args.worker:return _worker(args.worker)
    if not args.execute and not args.prepare:
        print(json.dumps(dict(status='proposal_only',policy=POLICY,limits=LIMITS,dispatched=False,physical_qualification=False),indent=2));return 0
    if args.composition_operation is None or args.paired_library is None:parser.error('Original completed composition and paired library required')
    kwargs=dict(composition_operation=args.composition_operation,frequency_hz=args.frequency_hz,member=args.member,
        paired_library=args.paired_library,additional_memory_bytes=args.additional_memory_bytes,additional_disk_bytes=args.additional_disk_bytes)
    if args.prepare:
        print(json.dumps(prepare_request(**kwargs,checkpoint=lambda:None),indent=2));return 0
    if any(x is None for x in (args.out,args.source_root,args.python_executable)):parser.error('Fresh output, source root and configured Python required')
    result=run_stage(**kwargs,out=args.out,source_root=args.source_root,python_executable=args.python_executable)
    print(json.dumps(result,indent=2));return 0 if result['status']=='spatial_completed_clean' else 1


if __name__=='__main__':raise SystemExit(main())
