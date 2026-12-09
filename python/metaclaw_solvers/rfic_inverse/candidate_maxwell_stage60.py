"""Owned fresh-candidate Maxwell count or assembly, with no solver dispatch.

The default prints envelopes. Each explicit action creates one operation and
closes its Windows Job before reporting success. Counting never chains into
assembly; assembly never chains into a GPU solve.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

import numpy as np

from . import candidate_maxwell60 as maxwell
from . import candidate_stages60 as stages
from . import candidate_stage_process60 as owner
from .conditional_capture60 import InventoryCheckpoint

COUNT_ALLOCATION=dict(stage='maxwell_count',wall_seconds=1800,cleanup_seconds=60,
    committed_memory_bytes=128*2**30,output_bytes=4*2**30,receipt_reserve_bytes=4*2**20,
    required_free_disk_bytes=6*2**30,binding_memory_bytes=16*2**30,
    assembly_memory_bytes=128*2**30,assembly_seconds=5400,
    geometry_bindings=1,topology_policies=2,native_calls=0,gpu_calls=0)
ASSEMBLY_ALLOCATION=dict(COUNT_ALLOCATION,stage='maxwell_assembly',wall_seconds=7200,
    output_bytes=96*2**30,required_free_disk_bytes=128*2**30,topology_policies=1)
RAW_NAMES=frozenset(('nodes_um','node_tags','tetrahedra','tetrahedron_tags','cell_cad_volume_tags',
                    'surface_triangles','surface_triangle_tags','surface_cad_tags'))
MESH_FILES=('completion.json','stage-result.json','cad-result.json','cad-census.json',
            'original-mesh-arrays.npz','original-mesh-arrays.json','mesh-readback.json')


def _policy_roster(mode,enrichment):
    if mode not in ('count','assembly'):
        raise ValueError('Explicit count or assembly action required')
    if mode=='count' and enrichment is None:return maxwell.ENRICHMENTS
    if enrichment not in maxwell.ENRICHMENTS:
        raise ValueError('Explicit reviewed enrichment required')
    return (enrichment,)


def _stage_limits(mode,enrichment):
    policies=_policy_roster(mode,enrichment)
    return dict(COUNT_ALLOCATION if mode=='count' else ASSEMBLY_ALLOCATION,
                topology_policies=len(policies))


def _copy_input(original,target,*,maximum_bytes,checkpoint,admit):
    original=Path(original);target=Path(target)
    checkpoint()
    if (not original.is_file() or original.is_symlink()
            or not 0<original.stat().st_size<=maximum_bytes):
        raise ValueError('Bounded regular closed input required: '+original.name)
    size=original.stat().st_size;admit(size);written=0
    with original.open('rb') as src,target.open('xb') as dst:
        while True:
            checkpoint();block=src.read(min(2**20,size-written+1))
            if not block:break
            written+=len(block)
            if written>size:raise ValueError('Closed input grew during capture')
            dst.write(block)
    checkpoint()
    if written!=size or original.stat().st_size!=size:
        raise ValueError('Closed input length changed during capture')


def _clean_mesh(directory):
    directory=Path(directory)
    completion=owner._read(directory/'completion.json')
    result=owner._read(directory/'stage-result.json')
    packet=owner._read(directory/'inputs/prepared-cad.json')
    if (completion.get('status')!='mesh_completed_clean' or completion.get('mode')!='mesh'
            or completion.get('dispatched') is not True or type(completion.get('returncode')) is not int
            or completion['returncode']!=0 or completion.get('failure') is not None
            or completion.get('cleanup',{}).get('all_owned_processes_gone') is not True
            or completion['cleanup'].get('remaining_owned_pids')!=[]
            or result.get('status')!='native_mesh_geometry_passed'
            or result.get('candidate_id')!=packet.get('candidate_id')):
        raise ValueError('Complete clean exact-candidate native mesh operation required')
    return packet,result


def _load_mesh_arrays(path,metadata,*,checkpoint):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or not 0<path.stat().st_size<=512*2**20:
        raise ValueError('Bounded original native mesh array archive required')
    if (metadata.get('file')!=path.name or type(metadata.get('bytes')) is not int
            or metadata['bytes']!=path.stat().st_size):
        raise ValueError('Exact original native mesh transport receipt required')
    expected=metadata.get('arrays',{})
    if set(expected)!=RAW_NAMES:raise ValueError('Exact eight native-array headers required')
    total=0;roster=set()
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            checkpoint();name=item.filename
            if (not name.endswith('.npy') or '/' in name or '\\' in name
                    or name in roster or name[:-4] not in expected):
                raise ValueError('Distinct complete flat native-array roster required')
            roster.add(name);total+=item.file_size
            if total>512*2**20:raise MemoryError('Expanded native mesh archive exceeds header bound')
            with archive.open(item) as stream:
                version=np.lib.format.read_magic(stream)
                shape,fortran,dtype=np.lib.format._read_array_header(stream,version)
                payload_start=stream.tell()
            declared=expected[name[:-4]]
            expected_dtype=('float64' if name=='nodes_um.npy' else
                'int32' if name in ('cell_cad_volume_tags.npy','surface_cad_tags.npy') else 'int64')
            if (dtype.hasobject or fortran or list(shape)!=declared.get('shape')
                    or str(dtype)!=declared.get('dtype')
                    or dtype!=np.dtype(expected_dtype)):
                raise ValueError('Original native-array shape/type/order differs from receipt')
            count=1
            for dimension in shape:
                if type(dimension) is not int or dimension<0:raise ValueError('Finite array dimensions required')
                count*=dimension
                if count*dtype.itemsize>512*2**20:raise MemoryError('Declared native array exceeds budget')
            if payload_start+count*dtype.itemsize!=item.file_size:
                raise ValueError('Exact declared native-array payload required')
        if {name[:-4] for name in roster}!=RAW_NAMES:
            raise ValueError('Omitted original native array')
    from .conditional_mesh60 import ROUTING_PROFILE,policy_for_profile
    policy=policy_for_profile(ROUTING_PROFILE)
    nn,nt,ns=(expected[name]['shape'][0] for name in ('nodes_um','tetrahedra','surface_triangles'))
    if not (4<=nn<=policy['max_nodes'] and 1<=nt<=policy['max_tetrahedra'] and 1<=ns<=policy['max_surface_triangles']):
        raise MemoryError('Original routing mesh count admission failed')
    shapes=dict(nodes_um=[nn,3],node_tags=[nn],tetrahedra=[nt,4],tetrahedron_tags=[nt],
        cell_cad_volume_tags=[nt],surface_triangles=[ns,3],surface_triangle_tags=[ns],surface_cad_tags=[ns])
    if any(expected[name]['shape']!=shape for name,shape in shapes.items()):
        raise ValueError('Complete original native array shapes required')
    with np.load(path,allow_pickle=False) as bank:
        arrays={}
        for name in sorted(RAW_NAMES):
            checkpoint();arrays[name]=bank[name]
    return arrays


def _space_arrays(space):
    result={name:np.asarray(getattr(space.plan,name)) for name in (
        'tetrahedra','edges','faces','marked_cells','active_edges','active_faces','auxiliary_sizes',
        'cell_edge_indices','cell_face_indices')}
    result.update(free_electric=space.free_electric,required_complete_cells=space.required_complete_cells,
                  currents=space.currents)
    for name in ('embedding_times6','gradient_times6'):
        matrix=getattr(space.plan,name)
        for key in ('data','indices','indptr'):result[name+'__'+key]=getattr(matrix,key)
        result[name+'__shape']=np.asarray(matrix.shape,np.int64)
    return result


def _save_arrays(path,arrays,*,checkpoint,admit):
    checkpoint();reservation=sum(a.nbytes for a in arrays.values())+65536*len(arrays)
    admit(reservation)
    with Path(path).open('xb') as stream:np.savez(stream,**arrays)
    if Path(path).stat().st_size>reservation:raise MemoryError('Count topology archive exceeded reservation')
    _compare_arrays(path,arrays,checkpoint=checkpoint)


def _compare_arrays(path,arrays,*,checkpoint):
    path=Path(path);maximum=sum(a.nbytes for a in arrays.values())+65536*len(arrays)
    if not path.is_file() or path.is_symlink() or path.stat().st_size>maximum:
        raise ValueError('Bounded original topology archive required')
    with zipfile.ZipFile(path) as archive:
        items=archive.infolist()
        if (len(items)!=len(arrays) or len({i.filename for i in items})!=len(items)
                or {i.filename for i in items}!={k+'.npy' for k in arrays}
                or sum(i.file_size for i in items)>maximum):
            raise ValueError('Complete count topology archive differs')
        for item in items:
            checkpoint()
            with archive.open(item) as stream:
                version=np.lib.format.read_magic(stream)
                shape,fortran,dtype=np.lib.format._read_array_header(stream,version)
            value=arrays[item.filename[:-4]]
            if shape!=value.shape or dtype!=value.dtype or fortran:
                raise ValueError('Count topology header differs')
    with np.load(path,allow_pickle=False) as bank:
        for key,value in arrays.items():
            checkpoint()
            if not np.array_equal(bank[key],value):raise ValueError('Count topology coefficients differ: '+key)


def _worker(path):
    path=Path(path).resolve();out=path.parent;allocation=owner._read(path)
    mode=allocation['mode'];enrichment=allocation['enrichment'];limits=_stage_limits(mode,enrichment)
    if allocation['limits']!=limits:
        raise ValueError('Exact separate count/assembly allocation required')
    source=out/'source-at-dispatch/python'
    def origins():
        for name,module in tuple(sys.modules.items()):
            if name.startswith(('metaclaw_solvers','metaclaw_core')) and getattr(module,'__file__',None):
                if not Path(module.__file__).resolve().is_relative_to(source):
                    raise RuntimeError('Worker package escaped frozen source capture: '+name)
    guard=InventoryCheckpoint(lambda:owner._bytes(out),deadline=allocation['deadline_monotonic'],
        max_bytes=limits['output_bytes'],reserve_bytes=limits['receipt_reserve_bytes'])
    def write(name,value):
        raw=json.dumps(value,indent=2,allow_nan=False).encode();guard();guard.admit(len(raw))
        with (out/name).open('xb') as stream:stream.write(raw)
    try:
        origins();sys.addaudithook(owner._execution_audit)
        inputs=out/'inputs/mesh';packet,mesh_result=_clean_mesh(inputs)
        raw=_load_mesh_arrays(inputs/'original-mesh-arrays.npz',owner._read(inputs/'original-mesh-arrays.json'),checkpoint=guard)
        cad=owner._read(inputs/'cad-result.json')
        policies=_policy_roster(mode,enrichment)
        summaries=[];bound=None
        for enrichment in policies:
            guard()
            if bound is None:
                space=maxwell.prepare_candidate(raw,cad,packet['contact_contract'],packet['descriptor'],packet['scene'],
                    enrichment=enrichment,binding_memory_bytes=limits['binding_memory_bytes'],
                    memory_budget_bytes=limits['assembly_memory_bytes'],assembly_timeout_seconds=limits['assembly_seconds'],
                    checkpoint=guard,pdk_root=packet['pdk_root'])
                bound=space.bound
            else:
                space=maxwell._prepare_bound(bound,enrichment=enrichment,memory_budget_bytes=limits['assembly_memory_bytes'],
                    assembly_timeout_seconds=limits['assembly_seconds'],checkpoint=guard)
            summaries.append(space.summary)
            if mode=='count':
                write(enrichment+'.json',space.summary)
                _save_arrays(out/(enrichment+'.npz'),_space_arrays(space),checkpoint=guard,admit=guard.admit)
                print(json.dumps(dict(event='count_complete',enrichment=enrichment,
                    mixed=space.summary['mixed_after_caps'],output_bound=space.summary['retained_output_bound']['total_upper_bytes'])),flush=True)
            else:
                previous=owner._read(out/'inputs/count'/ (enrichment+'.json'))
                if previous!=space.summary:raise ValueError('Fresh assembly preparation differs from closed count')
                _compare_arrays(out/'inputs/count'/(enrichment+'.npz'),_space_arrays(space),checkpoint=guard)
                upper=space.summary['retained_output_bound']['total_upper_bytes']
                guard.admit(upper)
                from . import candidate_maxwell_io60 as transport
                bundle=maxwell.assemble_prepared(space,checkpoint=guard,
                    phase_callback=lambda record:print(json.dumps(record),flush=True))
                result=transport.retain_assembly(bundle,out/'outputs',
                    memory_budget_bytes=limits['assembly_memory_bytes'],output_budget_bytes=upper,
                    checkpoint=guard,admit=guard.admit)
                write('assembly-result.json',result)
                del bundle
            del space
        origins()
        write('stage-result.json',dict(status='count_completed' if mode=='count' else 'assembly_completed',
            candidate_id=packet['candidate_id'],source_member=packet['member'],counts=summaries,
            native_calls=0,physical_qualification=False))
        return 0
    except BaseException as exc:
        owner._save(out/'worker-failure.json',dict(at=stages.utc_now(),type=type(exc).__name__,
            message=str(exc),traceback=traceback.format_exc()))
        raise


def run_stage(*,mode,out,mesh_directory,source_root,python_executable,count_directory=None,enrichment=None):
    limits=_stage_limits(mode,enrichment)
    out=Path(out).resolve();mesh_directory=Path(mesh_directory).resolve();python_executable=Path(python_executable).resolve()
    if os.name!='nt' or sys.version_info[:3]!=(3,11,7) or Path(sys.executable).resolve()!=python_executable:
        raise RuntimeError('Configured Windows CPython3.11.7 required')
    if out.exists():raise FileExistsError('Every operation requires a fresh create-only directory')
    packet,_=_clean_mesh(mesh_directory)
    if mode=='assembly':
        if enrichment not in maxwell.ENRICHMENTS or count_directory is None:
            raise ValueError('Explicit reviewed enrichment and closed count required')
        count_directory=Path(count_directory).resolve();closed=owner._read(count_directory/'completion.json')
        counted=owner._read(count_directory/'stage-result.json')
        if (closed.get('status')!='count_completed_clean' or closed.get('failure') is not None
                or closed.get('mode')!='count' or closed.get('dispatched') is not True
                or type(closed.get('returncode')) is not int or closed['returncode']!=0
                or closed.get('cleanup',{}).get('all_owned_processes_gone') is not True
                or closed['cleanup'].get('remaining_owned_pids')!=[]
                or counted.get('status')!='count_completed' or counted.get('candidate_id')!=packet['candidate_id']):
            raise ValueError('Clean exact-candidate original count operation required')
    import psutil
    ancestor=out.parent
    while not ancestor.exists():ancestor=ancestor.parent
    fresh=dict(available_ram_bytes=psutil.virtual_memory().available,free_disk_bytes=shutil.disk_usage(ancestor).free)
    if (fresh['available_ram_bytes']<=limits['committed_memory_bytes']+4*2**30 or
            fresh['free_disk_bytes']<limits['required_free_disk_bytes']):
        raise MemoryError('Fresh complete-stage memory/disk reservation unavailable')
    started=time.monotonic();deadline=started+limits['wall_seconds'];out.mkdir(parents=True)
    source=out/'source-at-dispatch/python';child=None;failure=None;code=None;cleanup={};usage=None;peak=0;dispatched=False
    capture_guard=InventoryCheckpoint(lambda:owner._bytes(out),deadline=deadline,
        max_bytes=limits['output_bytes'],reserve_bytes=limits['receipt_reserve_bytes'])
    def check_staging():
        capture_guard()
    try:
        roster=owner._capture_source(source_root,source,checkpoint=check_staging)
        owner._save(out/'source-roster.json',dict(captured_at=stages.utc_now(),files=roster))
        inputs=out/'inputs/mesh';(inputs/'inputs').mkdir(parents=True)
        for name in (*MESH_FILES,'inputs/prepared-cad.json'):
            _copy_input(mesh_directory/name,inputs/name,
                maximum_bytes=512*2**20 if name.endswith('.npz') else 64*2**20,
                checkpoint=check_staging,admit=capture_guard.admit)
        if mode=='assembly':
            target=out/'inputs/count';target.mkdir()
            for name in ('completion.json','stage-result.json',enrichment+'.json',enrichment+'.npz'):
                _copy_input(count_directory/name,target/name,
                    maximum_bytes=2*2**30 if name.endswith('.npz') else 64*2**20,
                    checkpoint=check_staging,admit=capture_guard.admit)
        if owner._bytes(out)>limits['output_bytes']-limits['receipt_reserve_bytes']:
            raise MemoryError('Source/input capture exceeds complete output admission')
        allocation=dict(mode=mode,issued_at=stages.utc_now(),limits=limits,deadline_monotonic=deadline,
            mesh_directory=str(mesh_directory),candidate_id=packet['candidate_id'],enrichment=enrichment,
            count_directory=str(count_directory) if count_directory else None,fresh_resources=fresh)
        owner._save(out/'allocation.json',allocation);check_staging()
        env=os.environ.copy();env.update(PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',
            OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        from metaclaw_core import owned_process
        with (out/'worker.log').open('xb') as log,(out/'resources.jsonl').open('x',encoding='utf8') as resources:
            child=owned_process.popen([str(python_executable),'-B','-m',
                'metaclaw_solvers.rfic_inverse.candidate_maxwell_stage60','--worker',str(out/'allocation.json')],
                cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,max_memory_bytes=limits['committed_memory_bytes'])
            dispatched=True
            owner._save(out/'owned-process.json',dict(pid=child.pid,created_at=psutil.Process(child.pid).create_time(),
                ownership='suspended-start Windows kill-on-close Job'))
            while True:
                code=child.poll();ids=owner._job_ids(child);rss=0
                for pid in ids:
                    try:rss+=psutil.Process(pid).memory_info().rss
                    except psutil.NoSuchProcess:pass
                peak=max(peak,rss);usage=child.resource_usage();used=owner._bytes(out)
                resources.write(json.dumps(dict(at=stages.utc_now(),elapsed_seconds=time.monotonic()-started,
                    owned_pids=ids,rss_bytes=rss,output_bytes=used,job=usage))+'\n');resources.flush()
                if used>limits['output_bytes']-limits['receipt_reserve_bytes']:raise MemoryError('Complete stage output exceeded')
                if rss>limits['committed_memory_bytes']:raise MemoryError('Aggregate owned RSS exceeded')
                if time.monotonic()>=deadline:raise TimeoutError('Owned stage work deadline exceeded')
                if code is not None:
                    if ids or code!=0:raise RuntimeError('Worker failed or owned descendants remain')
                    result=owner._read(out/'stage-result.json')
                    if (result.get('status')!=('count_completed' if mode=='count' else 'assembly_completed')
                            or result.get('candidate_id')!=packet['candidate_id']):
                        raise ValueError('Complete exact-candidate worker result required')
                    break
                time.sleep(1.)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        end=min(started+limits['wall_seconds']+limits['cleanup_seconds'],time.monotonic()+limits['cleanup_seconds'])
        if child is not None:
            try:
                before=owner._job_ids(child)
                if before:child.kill()
                ids=owner._job_ids(child)
                while ids and time.monotonic()<end:time.sleep(.05);ids=owner._job_ids(child)
                if code is None:code=child.poll()
                cleanup=dict(all_owned_processes_gone=not ids,remaining_owned_pids=ids,owned_before_cleanup=before)
                usage=child.resource_usage()
            except BaseException as exc:cleanup=dict(all_owned_processes_gone=False,error=str(exc))
            finally:
                try:child.close()
                except BaseException as exc:
                    cleanup=dict(cleanup,all_owned_processes_gone=False,close_error=str(exc))
                    failure=failure or dict(type=type(exc).__name__,message=str(exc))
        else:cleanup=dict(all_owned_processes_gone=True,remaining_owned_pids=[])
        elapsed=time.monotonic()-started
        if elapsed>limits['wall_seconds']+limits['cleanup_seconds']:
            failure=failure or dict(type='AggregateDeadlineExceeded',message='Work plus cleanup exceeded stage allocation')
        status=mode+'_completed_clean' if failure is None else 'stage_failed_clean'
        if not cleanup['all_owned_processes_gone']:
            status='cleanup_unknown'
            failure=failure or dict(type='CleanupUnknown',message='Owned kernel Job closure is not established')
        result=dict(completed_at=stages.utc_now(),status=status,mode=mode,dispatched=dispatched,
            returncode=code,failure=failure,cleanup=cleanup,elapsed_seconds=elapsed,
            peak_observed_rss_bytes=peak,job_usage=usage,physical_qualification=False)
        owner._save(out/'completion.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group()
    action.add_argument('--count',action='store_true');action.add_argument('--assemble',action='store_true')
    action.add_argument('--worker');action.add_argument('--status')
    parser.add_argument('--out');parser.add_argument('--mesh-directory');parser.add_argument('--count-directory')
    parser.add_argument('--enrichment',choices=maxwell.ENRICHMENTS);parser.add_argument('--source-root')
    parser.add_argument('--python',dest='python_executable')
    args=parser.parse_args(argv)
    if args.worker:return _worker(args.worker)
    if args.status:
        root=Path(args.status);path=root/'completion.json'
        print(json.dumps(owner._read(path) if path.is_file() else dict(status='running_or_unclosed'),indent=2));return 0
    if not args.count and not args.assemble:
        print(json.dumps(dict(count=COUNT_ALLOCATION,assembly=ASSEMBLY_ALLOCATION,native_dispatch=False),indent=2));return 0
    if any(getattr(args,name) is None for name in ('out','mesh_directory','source_root','python_executable')):
        parser.error('Explicit out, mesh-directory, source-root and python required')
    result=run_stage(mode='count' if args.count else 'assembly',out=args.out,mesh_directory=args.mesh_directory,
        source_root=args.source_root,python_executable=args.python_executable,
        count_directory=args.count_directory,enrichment=args.enrichment)
    print(json.dumps(result,indent=2));return 0 if result['status'].endswith('_completed_clean') else 1


if __name__=='__main__':raise SystemExit(main())
