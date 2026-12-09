"""One fresh, contained 26-terminal routing-candidate static basis operation.

The default CLI prints a finite proposal and performs no dispatch. Execution
requires separate clean mesh and static operations. It freezes their original
inputs, reassembles every coefficient, factors once and independently replays
the paired states. No native compact model, Gmsh, GPU or network is launched.
"""
from pathlib import Path
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

import numpy as np

from . import candidate_static_basis60 as basis
from . import conditional_dc60 as dc
from . import conditional_dc_io60 as transport
from . import conditional_mesh60 as mesh
from .candidate_stage_process60 import _bytes, _capture_source, _execution_audit, _job_ids, _read, _save
from .candidate_stages60 import utc_now
from .conditional_capture60 import InventoryCheckpoint

SCHEMA='metahz.rfic60-candidate-static-basis-operation/1'
LIMITS=dict(total_seconds=3600,cleanup_seconds=60,committed_memory_bytes=16*2**30,
    output_bytes=4*2**30,receipt_reserve_bytes=16*2**20,required_free_disk_bytes=8*2**30,
    fresh_ram_headroom_bytes=2*2**30,source_bytes=32*2**20,worker_overhead_bytes=512*2**20,
    cpu_threads=1,maximum_factorizations=1,maximum_numeric_solve_calls=9,
    native_compact_calls=0,GPU_calls=0)
RAW_NAMES=('nodes_um','node_tags','tetrahedra','tetrahedron_tags','cell_cad_volume_tags',
    'surface_triangles','surface_triangle_tags','surface_cad_tags')


def _regular(path,maximum):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or not 0<path.stat().st_size<=maximum:
        raise ValueError('Bounded regular original input required: '+path.name)
    return path


def _closed(record,mode):
    cleanup=record.get('cleanup',{})
    if (record.get('status')!=mode+'_completed_clean' or record.get('mode')!=mode
            or record.get('dispatched') is not True or type(record.get('returncode')) is not int
            or record['returncode']!=0 or record.get('failure') is not None
            or cleanup.get('all_owned_processes_gone') is not True
            or cleanup.get('remaining_owned_pids')!=[]
            or any(cleanup.get(k) for k in ('error','close_error','cleanup_errors'))):
        raise ValueError('Clean original '+mode+' operation and owned closure required')


def _same_bytes(left,right,checkpoint):
    """Direct streaming equality of original inputs; no digest workflow."""
    if left.stat().st_size!=right.stat().st_size:raise ValueError('Static inputs differ from closed mesh')
    with left.open('rb') as a,right.open('rb') as b:
        while True:
            checkpoint();x=a.read(2**20);y=b.read(2**20)
            if x!=y:raise ValueError('Static inputs differ from closed mesh')
            if not x:return


def input_roster(mesh_directory,static_directory):
    """Only explicit existing stage artifacts, never an arbitrary glob."""
    m=Path(mesh_directory).resolve(strict=True);s=Path(static_directory).resolve(strict=True)
    if m==s:raise ValueError('Distinct closed mesh and static operations required')
    pairs=[(m/'completion.json','mesh-completion.json'),(s/'completion.json','static-completion.json'),
        (m/'inputs/prepared-cad.json','prepared-cad.json'),(m/'cad-result.json','cad-result.json'),
        (m/'cad-census.json','cad-census.json'),(m/'original-mesh-arrays.npz','original-mesh-arrays.npz'),
        (m/'original-mesh-arrays.json','original-mesh-arrays.json'),(m/'mesh-readback.json','mesh-readback.json'),
        (m/'stage-result.json','mesh-stage-result.json'),(s/'stage-result.json','static-stage-result.json'),
        (s/'result/assembly-readback.json','static/assembly-readback.json'),
        (s/'result/original-static-system.npz','static/original-static-system.npz')]
    for path,name in pairs:_regular(path,2*2**30 if name.endswith('.npz') else 64*2**20)
    _closed(_read(m/'completion.json'), 'mesh');_closed(_read(s/'completion.json'),'static')
    return pairs


def allocation_forecast(metadata,*,factor_nnz_limit,staged_input_bytes):
    """The core's exact reservation arithmetic from bounded assembly headers."""
    expected,contacts,sources,nn,nt,ni,na=transport._layout(metadata,dc.ROUTING_PROFILE)
    if len(contacts)!=26 or len(sources)!=16:raise ValueError('All26 caps and16 source pairs required')
    if type(factor_nnz_limit) is not int or not 2*ni<=factor_nnz_limit<=2*ni*ni:
        raise ValueError('Explicit bounded L plus U nonzero ceiling required')
    if type(staged_input_bytes) is not int or staged_input_bytes<=0:raise ValueError('Complete staged byte count required')
    n=ni+26;stored=sum(math.prod(shape)*np.dtype(kind).itemsize for name,(shape,kind) in expected.items()
        if any(name==prefix+part for prefix in ('operator_','interior_operator_') for part in ('data','indices','indptr')))
    numerical=4*stored+metadata['graph']['interior_nnz']*48+n*26*192+nt*26*8+nt*4*160+256*2**20
    factor=64*factor_nnz_limit+128*ni+64*2**20
    combined=metadata.get('estimated_combined_workspace_bytes');static=metadata.get('estimated_static_workspace_bytes')
    if type(static) is not int or type(combined) is not int or not 0<static<=combined:
        raise ValueError('Complete positive original workspace reservations required')
    peak=combined+numerical+factor+LIMITS['worker_overhead_bytes']
    result_bytes=3*n*26*16+26*26*32+16*2**20
    output=staged_input_bytes+LIMITS['source_bytes']+result_bytes+64*2**20+LIMITS['receipt_reserve_bytes']
    if peak>LIMITS['committed_memory_bytes']:raise MemoryError('Fresh complete factor/observer memory reservation exceeds Job')
    if output>LIMITS['output_bytes']:raise MemoryError('Complete staged inputs, paired states and receipts exceed output ceiling')
    return dict(nodes=nn,cells=nt,interior_unknowns=ni,reduced_unknowns=n,contacts=26,sources=16,
        factor_nnz_limit=factor_nnz_limit,factor_reserved_bytes=factor,estimated_peak_bytes=peak,
        maximum_basis_output_bytes=result_bytes,maximum_complete_output_bytes=output,
        maximum_factorizations=1,maximum_numeric_solve_calls=9,physical_qualification=False)


def load_raw_mesh(path,metadata,*,checkpoint):
    """Header-first fixed-roster restoration before native geometry replay."""
    path=_regular(path,512*2**20);policy=mesh.policy_for_profile(mesh.ROUTING_PROFILE)
    if (type(metadata) is not dict or metadata.get('file')!=path.name
            or type(metadata.get('bytes')) is not int or metadata['bytes']!=path.stat().st_size):
        raise ValueError('Exact original mesh transport receipt required')
    headers={}
    with zipfile.ZipFile(path) as archive:
        infos=archive.infolist()
        if len(infos)!=8 or {i.filename for i in infos}!={n+'.npy' for n in RAW_NAMES}:
            raise ValueError('Exact original eight-array native mesh roster required')
        for info in infos:
            checkpoint()
            if info.file_size>512*2**20:raise MemoryError('Bounded native mesh member required')
            with archive.open(info) as stream:
                version=np.lib.format.read_magic(stream)
                if version not in ((1,0),(2,0)):raise ValueError('Explicit native NPY1/2 header required')
                shape,fortran,dtype=(np.lib.format.read_array_header_1_0(stream) if version==(1,0)
                    else np.lib.format.read_array_header_2_0(stream))
                if fortran or dtype.hasobject or dtype not in (np.dtype('float64'),np.dtype('int64'),np.dtype('int32')):
                    raise ValueError('Original native contiguous numeric mesh ABI required')
                size=math.prod(shape)*dtype.itemsize
                if size>512*2**20 or stream.tell()+size!=info.file_size:raise ValueError('Exact bounded mesh payload required')
                headers[info.filename[:-4]]=(shape,str(dtype))
        nn=headers['nodes_um'][0][0];nt=headers['tetrahedra'][0][0];ns=headers['surface_triangles'][0][0]
        if not (4<=nn<=policy['max_nodes'] and 1<=nt<=policy['max_tetrahedra'] and 1<=ns<=policy['max_surface_triangles']):
            raise MemoryError('Original routing mesh count admission')
        expected={'nodes_um':((nn,3),'float64'),'node_tags':((nn,),'int64'),
            'tetrahedra':((nt,4),'int64'),'tetrahedron_tags':((nt,),'int64'),'cell_cad_volume_tags':((nt,),'int32'),
            'surface_triangles':((ns,3),'int64'),'surface_triangle_tags':((ns,),'int64'),'surface_cad_tags':((ns,),'int32')}
        if headers!=expected:raise ValueError('Original native mesh shape/dtype roster changed')
        if metadata.get('arrays')!={name:dict(shape=list(shape),dtype=kind) for name,(shape,kind) in expected.items()}:
            raise ValueError('Original native mesh receipt shape/dtype roster changed')
        if sum(i.file_size for i in infos)>512*2**20:raise MemoryError('Expanded original mesh bank exceeds cap')
    checkpoint()
    with np.load(path,allow_pickle=False) as bank:arrays={name:bank[name] for name in RAW_NAMES}
    checkpoint();return arrays


def _worker(allocation_path):
    out=Path(allocation_path).resolve().parent;allocation=_read(allocation_path)
    if allocation.get('schema')!=SCHEMA or allocation.get('limits')!=LIMITS:
        raise ValueError('Exact bounded basis allocation required')
    source=out/'source-at-dispatch/python';inputs=out/'inputs'
    guard=InventoryCheckpoint(lambda:_bytes(out),deadline=allocation['work_deadline_monotonic'],
        max_bytes=LIMITS['output_bytes'],reserve_bytes=LIMITS['receipt_reserve_bytes'])
    def write(name,value):
        data=json.dumps(value,indent=2,allow_nan=False).encode();guard.admit(len(data))
        with (out/name).open('xb') as stream:stream.write(data)
    def origins():
        for name,module in tuple(sys.modules.items()):
            if name.startswith(('metaclaw_solvers','metaclaw_core')) and getattr(module,'__file__',None):
                if not Path(module.__file__).resolve().is_relative_to(source):raise RuntimeError('Source escaped frozen basis capture: '+name)
    try:
        # NumPy/SciPy and their platform bootstrap are loaded before this hook.
        origins();sys.addaudithook(_execution_audit)
        write('execution-guard.json',dict(at=utc_now(),python_children=False,network=False,GPU=False))
        _closed(_read(inputs/'mesh-completion.json'),'mesh');_closed(_read(inputs/'static-completion.json'),'static')
        metadata=_read(inputs/'static/assembly-readback.json',2**20)
        actual=allocation_forecast(metadata,factor_nnz_limit=allocation['factor_nnz_limit'],
            staged_input_bytes=sum(v['bytes'] for v in allocation['input_binding']))
        if actual!=allocation['forecast']:raise ValueError('Fresh allocation and actual original headers differ')
        packet=_read(inputs/'prepared-cad.json');cad=_read(inputs/'cad-result.json')
        raw=load_raw_mesh(inputs/'original-mesh-arrays.npz',_read(inputs/'original-mesh-arrays.json',2**20),checkpoint=guard)
        result=basis.produce_candidate_basis(raw,cad,packet['contact_contract'],packet['descriptor'],packet['scene'],
            inputs/'static',out/'result',profile=dc.ROUTING_PROFILE,
            memory_budget_bytes=LIMITS['committed_memory_bytes']-LIMITS['worker_overhead_bytes'],
            factor_nnz_limit=allocation['factor_nnz_limit'],checkpoint=guard,admit=guard.admit,pdk_root=packet['pdk_root'])
        origins();write('stage-result.json',dict(status='fresh_static_basis_passed',candidate_id=packet['candidate_id'],
            final_state_file=result['final_state_file'],numerical_gates_passed=True,native_compact_calls=0,
            physical_qualification=False));guard();return 0
    except BaseException as exc:
        _save(out/'worker-failure.json',dict(at=utc_now(),type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise


def _cleanup(child,*,deadline):
    """Actual Job roster, termination, empty census, then handle close."""
    if child is None:return dict(reaped=True,all_owned_processes_gone=True,remaining_owned_pids=[],cleanup_errors=[],owned_before_cleanup=[])
    errors=[];ids=None;before=None;usage=None
    try:
        before=_job_ids(child)
        if before:child.kill()
        ids=_job_ids(child)
        while ids and time.monotonic()<deadline:time.sleep(.05);ids=_job_ids(child)
        usage=child.resource_usage()
    except BaseException as exc:errors.append(type(exc).__name__+': '+str(exc))
    try:child.close()
    except BaseException as exc:errors.append(type(exc).__name__+': '+str(exc))
    return dict(reaped=ids==[] and not errors,all_owned_processes_gone=ids==[] and not errors,
        remaining_owned_pids=ids,cleanup_errors=errors,owned_before_cleanup=before,job_usage=usage)


def run_stage(*,out,mesh_directory,static_directory,factor_nnz_limit,python_executable,source_root):
    """Explicit single dispatch only; every unsuccessful stage is retained."""
    executable=Path(python_executable).resolve();out=Path(out).resolve()
    if os.name!='nt' or sys.version_info[:3]!=(3,11,7) or Path(sys.executable).resolve()!=executable:
        raise RuntimeError('Explicit configured Windows CPython3.11.7 required')
    if out.exists():raise FileExistsError('New create-only basis operation required')
    start=time.monotonic();total_deadline=start+LIMITS['total_seconds'];work_deadline=total_deadline-LIMITS['cleanup_seconds']
    import psutil
    ancestor=out.parent
    while not ancestor.exists():ancestor=ancestor.parent
    fresh=dict(available_ram_bytes=psutil.virtual_memory().available,free_disk_bytes=shutil.disk_usage(ancestor).free)
    if (fresh['available_ram_bytes']<=LIMITS['committed_memory_bytes']+LIMITS['fresh_ram_headroom_bytes']
            or fresh['free_disk_bytes']<LIMITS['required_free_disk_bytes']):raise MemoryError('Fresh basis RAM/disk headroom unavailable')
    out.mkdir(parents=True);(out/'inputs').mkdir();source=out/'source-at-dispatch/python'
    guard=InventoryCheckpoint(lambda:_bytes(out),deadline=work_deadline,
        max_bytes=LIMITS['output_bytes'],reserve_bytes=LIMITS['receipt_reserve_bytes'])
    child=None;failure=None;code=None;dispatched=False;peak=0
    try:
        pairs=input_roster(mesh_directory,static_directory)
        for name in ('prepared-cad.json','cad-result.json','original-mesh-arrays.npz','mesh-readback.json'):
            original=next(p for p,n in pairs if n==name);static=_regular(Path(static_directory)/'inputs'/name,2*2**30)
            _same_bytes(original,static,guard)
        metadata=_read(Path(static_directory)/'result/assembly-readback.json',2**20)
        total_inputs=sum(p.stat().st_size for p,n in pairs)
        plan=allocation_forecast(metadata,factor_nnz_limit=factor_nnz_limit,staged_input_bytes=total_inputs)
        guard.admit(LIMITS['source_bytes']+total_inputs)
        roster=_capture_source(source_root,source,checkpoint=guard)
        _save(out/'source-roster.json',dict(captured_at=utc_now(),files=roster))
        binding=[]
        for original,name in pairs:
            guard.admit(original.stat().st_size);target=out/'inputs'/name;target.parent.mkdir(exist_ok=True,parents=True)
            with original.open('rb') as src,target.open('xb') as dst:
                while True:
                    guard();chunk=src.read(2**20)
                    if not chunk:break
                    dst.write(chunk)
            _same_bytes(original,target,guard)
            binding.append(dict(original_path=str(original.resolve()),staged_path=name,bytes=target.stat().st_size))
        # Repeat original dependency equality after staging; no snapshot can
        # silently consume inputs that changed during a completed stage copy.
        for name in ('prepared-cad.json','cad-result.json','original-mesh-arrays.npz','mesh-readback.json'):
            _same_bytes(out/'inputs'/name,Path(static_directory)/'inputs'/name,guard)
        allocation=dict(schema=SCHEMA,issued_at=utc_now(),limits=LIMITS,forecast=plan,
            factor_nnz_limit=factor_nnz_limit,work_deadline_monotonic=work_deadline,
            total_deadline_monotonic=total_deadline,fresh_resources=fresh,input_binding=binding)
        _save(out/'allocation.json',allocation);guard()
        env=os.environ.copy();env.update(PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',
            OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        from metaclaw_core import owned_process
        with (out/'worker.log').open('xb') as log,(out/'resources.jsonl').open('x',encoding='utf8') as resources:
            child=owned_process.popen([str(executable),'-B','-m','metaclaw_solvers.rfic_inverse.candidate_basis_stage60',
                '--worker',str(out/'allocation.json')],cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,
                max_memory_bytes=LIMITS['committed_memory_bytes']);dispatched=True
            _save(out/'owned-process.json',dict(pid=child.pid,created_at=psutil.Process(child.pid).create_time(),
                ownership='suspended-start Windows kill-on-close Job',max_committed_bytes=LIMITS['committed_memory_bytes']))
            while True:
                code=child.poll();ids=_job_ids(child);rss=0
                for pid in ids:
                    try:rss+=psutil.Process(pid).memory_info().rss
                    except psutil.NoSuchProcess:pass
                peak=max(peak,rss);guard()
                resources.write(json.dumps(dict(at=utc_now(),elapsed_seconds=time.monotonic()-start,
                    owned_pids=ids,rss_bytes=rss,output_bytes=_bytes(out),job=child.resource_usage()))+'\n');resources.flush()
                if rss>LIMITS['committed_memory_bytes']:raise MemoryError('Complete owned RSS ceiling exceeded')
                if code is not None:
                    if ids:raise RuntimeError('Basis leader exited with live owned descendants')
                    if code!=0:raise RuntimeError('Basis worker exit '+str(code))
                    result=_read(out/'stage-result.json',2**20)
                    if result.get('status')!='fresh_static_basis_passed' or result.get('numerical_gates_passed') is not True:
                        raise ValueError('Complete fresh numerical basis result required')
                    break
                time.sleep(.5)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        cleanup=_cleanup(child,deadline=min(total_deadline,time.monotonic()+LIMITS['cleanup_seconds']))
        if child is not None and code is None:code=child.returncode
        elapsed=time.monotonic()-start
        if elapsed>LIMITS['total_seconds']:failure=failure or dict(type='AggregateDeadlineExceeded',message='Staging, worker and cleanup exceeded total allocation')
        if not cleanup['reaped']:failure=failure or dict(type='CleanupUnknown',message='Owned Job closure not independently complete')
        if _bytes(out)>LIMITS['output_bytes']-LIMITS['receipt_reserve_bytes']:
            failure=failure or dict(type='OutputExceeded',message='Complete output exceeded reserved ceiling')
        result=dict(schema=SCHEMA,completed_at=utc_now(),status='static_basis_completed' if failure is None else 'static_basis_failed',
            dispatched=dispatched,returncode=code,failure=failure,cleanup=cleanup,result_directory=str(out/'result'),
            elapsed_seconds=elapsed,peak_observed_rss_bytes=peak,native_compact_calls=0,physical_qualification=False)
        _save(out/'completion.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument('--execute',action='store_true');action.add_argument('--worker')
    parser.add_argument('--out');parser.add_argument('--mesh-directory');parser.add_argument('--static-directory')
    parser.add_argument('--factor-nnz-limit',type=int);parser.add_argument('--python-executable');parser.add_argument('--source-root')
    args=parser.parse_args(argv)
    if args.worker:return _worker(args.worker)
    if not args.execute:
        print(json.dumps(dict(schema=SCHEMA,status='proposal_only',limits=LIMITS,dispatched=False,
            dependencies=['Clean actual routing mesh','Clean exact static equations','Actual dynamic reservation and explicit factor fill ceiling'],
            physical_qualification=False),indent=2));return 0
    names=('out','mesh_directory','static_directory','factor_nnz_limit','python_executable','source_root')
    if any(getattr(args,n) is None for n in names):parser.error('Explicit complete operation paths/runtime/factor ceiling required')
    result=run_stage(**{n:getattr(args,n) for n in names});print(json.dumps(result,indent=2))
    return 0 if result['status']=='static_basis_completed' else 2


if __name__=='__main__':raise SystemExit(main())
