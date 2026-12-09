"""Owned CPU-only amplifier composition; default is an unissued proposal.

Large original Maxwell/state banks are never copied or loaded into memory here.
Complete consumed native/basis/field inputs are held by Windows read leases
through worker closure. No native child, network, or automatic successor runs.
"""
from pathlib import Path
import argparse,json,os,shutil,subprocess,sys,time,traceback

from . import candidate_composition60 as composition
from . import candidate_native_stage60 as native
from . import candidate_basis_stage60 as basis
from . import candidate_stage_process60 as owner
from .candidate_stages60 import utc_now
from .conditional_capture60 import InventoryCheckpoint
from .immutable_inputs60 import ReadOnlyInputs

SCHEMA='metahz.rfic60-candidate-composition-operation/1'
LIMITS=dict(work_seconds=3600,cleanup_seconds=60,total_seconds=3660,
    committed_memory_bytes=16*2**30,worker_overhead_bytes=512*2**20,
    source_bytes=64*2**20,result_output_bytes=32*2**20,output_bytes=256*2**20,
    receipt_reserve_bytes=16*2**20,required_free_disk_bytes=512*2**20,
    non_state_input_bytes=16*2**30,maximum_input_files=4096,cpu_threads=1,
    native_calls=0,gpu_calls=0,automatic_continuations=0)
NUMERICAL_FILES=('completion.json','allocation.json','stage-result.json','owned-native-lineage.json',
    'outputs/numerical-summary.json','outputs/original-SI-equations.json',
    'outputs/original-state-coherence.json','outputs/input-binding.json',
    'outputs/conditional16port-original-SI-response.npz')
CURRENT_FILES=('completion.json','allocation.json','stage-result.json','outputs/current-result.json')


def _lease_extent(rows,native_banks):
    """Disk extents of already contract-checked files are not resident arrays."""
    state_bytes=sum(r['bytes'] for r in rows if r['native_state'])
    other_bytes=sum(r['bytes'] for r in rows if not r['native_state'])
    if state_bytes!=sum(native_banks.values()):raise ValueError('Every unique original GPU bank needs all51 exact state extents')
    if other_bytes>LIMITS['non_state_input_bytes']:raise MemoryError('Complete non-state lease extent exceeds bound')
    return dict(input_bytes=state_bytes+other_bytes,original_native_state_bytes=state_bytes,
        input_lease_ceiling_bytes=state_bytes+LIMITS['non_state_input_bytes'],input_extent_is_resident_memory=False)


def _assembly_packet(path,checkpoint):
    path=Path(path).resolve(strict=True);end=owner._read(path/'completion.json');mode=end.get('mode')
    if mode not in ('assembly','frequency'):raise ValueError('Closed original field assembly required')
    owner._closed_operation(path,mode,mode+'_completed_clean')
    if any(end['cleanup'].get(k) for k in ('error','close_error','cleanup_errors','input_lease_close_error')):
        raise ValueError('Exact original assembly cleanup required')
    allocation=owner._read(path/'allocation.json')
    mesh=path/'inputs/mesh' if mode=='assembly' else Path(allocation['mesh_directory']).resolve(strict=True)
    checkpoint();packet=owner._read(mesh/'inputs/prepared-cad.json')
    return packet,mesh,path


def prepare_request(*,ac_operation,numerical_operations,current_operations,checkpoint):
    """Enumerate only inputs consumed by the fixed reader, before computation."""
    if (not callable(checkpoint) or not isinstance(numerical_operations,(tuple,list))
            or not 1<=len(numerical_operations)<=5 or not isinstance(current_operations,(tuple,list))
            or len(current_operations)>5):raise ValueError('Explicit bounded direct numerical/current operations required')
    rows={};native_banks={}
    def add(path,*,native_state=False,expected=None):
        checkpoint();p=basis._regular(Path(path),2*2**30).resolve(strict=True);key=os.path.normcase(str(p))
        if expected is not None and (type(expected) is not int or p.stat().st_size!=expected):
            raise ValueError('Original stat-only input extent differs from closed native contract')
        row=dict(path=str(p),bytes=p.stat().st_size,native_state=native_state)
        if key in rows and rows[key]!=row:raise ValueError('Original input role/extent differs')
        rows.setdefault(key,row)
        if (len(rows)>LIMITS['maximum_input_files']
                or sum(r['bytes'] for r in rows.values() if not r['native_state'])>LIMITS['non_state_input_bytes']):
            raise MemoryError('Complete consumed composition input extent exceeds lease ceiling')
    def tree(path,*,native_operation=False):
        visited=0
        issued=[r['index'] for r in native.process.issued_history(path,maximum=12)] if native_operation else []
        for base,dirs,files in os.walk(path,followlinks=False):
            checkpoint();visited+=len(dirs)+len(files)
            if visited>16384:raise MemoryError('Finite original native tree inventory required')
            if native_operation:dirs[:]=[d for d in dirs if d not in ('source-at-dispatch','ledger','__pycache__')]
            if any((Path(base)/d).is_symlink() for d in dirs):raise ValueError('Original native directory symlink refused')
            for name in files:
                item=Path(base)/name
                if native_operation and native._optional_empty_log(item,item.relative_to(path).as_posix(),issued_indices=issued):continue
                add(item)
    ac=Path(ac_operation).resolve(strict=True);end=owner._read(ac/'completion.json')
    if (end.get('schema')!=native.SCHEMA or end.get('mode')!='ac' or end.get('status')!='ac_completed_clean'
            or end.get('dispatched') is not True or type(end.get('returncode')) is not int or end['returncode']!=0
            or end.get('failure') is not None or end.get('cleanup',{}).get('reaped') is not True
            or end['cleanup'].get('remaining_owned_pids')!=[] or end['cleanup'].get('cleanup_errors')!=[]):
        raise ValueError('Complete original native AC operation required')
    aa=owner._read(ac/'allocation.json')
    if aa.get('limits')!=native.AC_LIMITS:raise ValueError('Original finite native AC allocation required')
    dc,_=native._closed_dc(aa['dc_operation']);basis_root,basis_result=native._closed_basis(aa['basis_operation'])
    for root in (ac,dc):
        tree(root,native_operation=True);allocation=owner._read(root/'allocation.json')
        binding=allocation.get('input_binding')
        if not isinstance(binding,list) or not binding:raise ValueError('Complete original native input bindings required')
        for row in binding:
            if type(row.get('bytes')) is not int or row['bytes']<=0:raise ValueError('Original native input extent required')
            for key in ('original','staged'):
                add(row[key])
                if Path(row[key]).stat().st_size!=row['bytes']:raise ValueError('Original native input length changed')
    add(basis_root/'completion.json')
    for name in ('basis-result.json','candidate-binding.json','refined-reduction-arrays.npz',basis_result['final_state_file']):
        add(basis_root/'result'/name)
    packet=None;packet_path=None;frequencies=[];numbers=[];currents=[]
    assemblies=set(); band_discretization=None
    def assembly_receipts(assembly):
        assembly=Path(assembly).resolve(strict=True)
        if str(assembly) in assemblies:return
        assemblies.add(str(assembly));_,mesh,_=_assembly_packet(assembly,checkpoint)
        for name in ('completion.json','allocation.json','stage-result.json','assembly-result.json',
                'outputs/assembly-metadata.json','outputs/assembly-result.json'):
            add(assembly/name)
        add(mesh/'inputs/prepared-cad.json')
        declaration=owner._read(assembly/'allocation.json')
        if declaration['mode']=='frequency':assembly_receipts(declaration['assembly_operation'])
    def native_receipts(native,binding):
        from . import candidate_gpu_contract60 as gpu
        native=Path(native).resolve(strict=True);key=str(native)
        if key in native_banks:
            if native_banks[key]!=binding['state_bytes']:raise ValueError('Original native state allocation differs')
            return
        roster=gpu.raw_artifact_roster(native/'remote/native',binding)
        native_banks[key]=roster['total_raw_state_bytes']
        states={str((native/'remote/native'/r['name']).resolve()):r['bytes'] for r in roster['raw_files']}
        for name in ('completion.json','allocation.json','cleanup.json','download.json','remote/allocation.json','remote/envelope-result.json'):
            add(native/name)
        download=owner._read(native/'download.json')
        for row in download['transfers']:
            # load_fields below independently validates confined unique paths,
            # exact original download sum and required all17 roster.
            from pathlib import PurePosixPath
            name=PurePosixPath(row['path'])
            if name.is_absolute() or '..' in name.parts or '\\' in row['path'] or ':' in row['path']:
                raise ValueError('Confined original download path required')
            path=(native/'remote'/Path(*name.parts)).resolve(strict=True)
            if not path.is_relative_to(native/'remote'):raise ValueError('Original downloaded file escapes its operation')
            add(path,native_state=str(path) in states,expected=row['bytes'])
        if not set(states)<=set(r['path'] for r in rows.values() if r['native_state']):
            raise ValueError('All original native states must be locked, without copying')
    for path in numerical_operations:
        root,allocation,_=composition._closed(path,'numerical',checkpoint)
        if str(root) in numbers:raise ValueError('Distinct original numerical operations required')
        numbers.append(str(root));frequencies.append(allocation['frequency_hz'])
        if Path(allocation['expected_ac_operation']).resolve()!=ac:raise ValueError('Fields and frozen AC operation differ')
        actual,mesh,assembly=_assembly_packet(allocation['assembly_operation'],checkpoint)
        discretization=composition.discretization_binding(assembly,checkpoint)
        if band_discretization is not None and discretization!=band_discretization:
            raise ValueError('Composition requires one original base assembly and discretization across frequencies')
        band_discretization=discretization
        if packet is not None and actual!=packet:raise ValueError('Exact same root geometry/descriptor/PDK packet required')
        packet=actual;packet_path=mesh/'inputs/prepared-cad.json'
        for name in NUMERICAL_FILES:add(root/name)
        tree(root/'outputs');assembly_receipts(assembly)
        lineage=owner._read(root/'owned-native-lineage.json')
        native_receipts(allocation['native_operation'],lineage['native_binding'])
        add(packet_path)
    if len(set(frequencies))!=len(frequencies) or not set(frequencies).issubset(composition.FREQUENCIES):
        raise ValueError('Distinct exact direct frequency samples required')
    for path in current_operations:
        root,allocation,_=composition._closed(path,'current',checkpoint)
        if str(root) in currents or str(Path(allocation['numerical_operation']).resolve()) not in numbers:
            raise ValueError('Current observations require one of these same numerical operations')
        currents.append(str(root))
        for name in CURRENT_FILES:add(root/name)
        tree(root/'outputs')
    # Load the compact original observations under a later lease again; this
    # first pass supplies no authority to run an unbound reader.
    composition.load_fields(numbers,currents,ac_operation=ac,root_scene=packet['scene'],
        root_descriptor=packet['descriptor'],checkpoint=checkpoint,pdk_root=packet['pdk_root'])
    rule=Path(packet['pdk_root'])/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib/sg13g2_tech.json'
    add(rule)
    ordered=sorted(rows.values(),key=lambda r:os.path.normcase(r['path']))
    extent=_lease_extent(ordered,native_banks)
    return dict(schema=SCHEMA,mode='composition',candidate_id=packet['scene']['candidate_id'],
        member=packet['descriptor']['member'],packet_path=str(packet_path),pdk_root=packet['pdk_root'],
        ac_operation=str(ac),basis_operation=str(basis_root),numerical_operations=numbers,current_operations=currents,
        frequencies_hz=sorted(frequencies),inputs=ordered,**extent,
        base_discretization=band_discretization,
        input_files=len(ordered),large_Maxwell_and_GPU_states_copied=False,limits=LIMITS,
        native_calls=0,gpu_calls=0,physical_qualification=False)


def _worker(path):
    path=Path(path).resolve();out=path.parent;allocation=owner._read(path);request=allocation['request']
    if allocation.get('schema')!=SCHEMA or request.get('limits')!=LIMITS:raise ValueError('Exact finite composition allocation required')
    guard=InventoryCheckpoint(lambda:owner._bytes(out),deadline=allocation['work_deadline_monotonic'],
        max_bytes=LIMITS['output_bytes'],reserve_bytes=LIMITS['receipt_reserve_bytes'])
    lease=None
    def write(name,value):
        data=json.dumps(value,indent=2,allow_nan=False).encode();guard.admit(len(data))
        with (out/name).open('xb') as f:f.write(data)
    source=out/'source-at-dispatch/python'
    def origins():
        for name,module in tuple(sys.modules.items()):
            if name.startswith(('metaclaw_solvers','metaclaw_core')) and getattr(module,'__file__',None):
                if not Path(module.__file__).resolve().is_relative_to(source):raise RuntimeError('Composition import escaped frozen source')
    try:
        origins();sys.addaudithook(owner._execution_audit)
        lease=ReadOnlyInputs([r['path'] for r in request['inputs']],maximum_bytes=request['input_bytes'],checkpoint=guard,
            expected=allocation['input_file_identities']).__enter__()
        checked=prepare_request(ac_operation=request['ac_operation'],numerical_operations=request['numerical_operations'],
            current_operations=request['current_operations'],checkpoint=guard)
        if checked!=request:raise ValueError('Composition request changed after acquiring exact original leases')
        packet=owner._read(request['packet_path']);write('input-lease.json',lease.verify())
        result=composition.compose_candidate(root_scene=packet['scene'],root_descriptor=packet['descriptor'],
            ac_operation=request['ac_operation'],numerical_operations=request['numerical_operations'],
            current_operations=request['current_operations'],checkpoint=guard,pdk_root=packet['pdk_root'],
            memory_budget_bytes=LIMITS['committed_memory_bytes']-LIMITS['worker_overhead_bytes'])
        saved=composition.retain_composition(result,out/'outputs',checkpoint=guard,admit=guard.admit,
            output_budget_bytes=LIMITS['result_output_bytes'])
        origins();guard();lease.verify()
        write('stage-result.json',dict(status='composition_completed',mode='composition',candidate_id=request['candidate_id'],
            source_member=request['member'],result=saved,original_input_read_leases=True,native_calls=0,gpu_calls=0,
            physical_qualification=False));return 0
    except BaseException as exc:
        try:write('worker-failure.json',dict(at=utc_now(),type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(limit=10)))
        except BaseException:pass
        raise
    finally:
        if lease is not None:lease.close()


def run_stage(*,out,ac_operation,numerical_operations,current_operations,source_root,python_executable):
    executable=Path(python_executable).resolve();out=Path(out).resolve()
    if os.name!='nt' or sys.version_info[:3]!=(3,11,7) or Path(sys.executable).resolve()!=executable:
        raise RuntimeError('Configured Windows CPython3.11.7 required')
    if out.exists():raise FileExistsError('Fresh create-only composition operation required')
    start=time.monotonic();deadline=start+LIMITS['work_seconds'];total_deadline=start+LIMITS['total_seconds']
    import psutil
    ancestor=out.parent
    while not ancestor.exists():ancestor=ancestor.parent
    fresh=dict(available_ram_bytes=psutil.virtual_memory().available,free_disk_bytes=shutil.disk_usage(ancestor).free)
    if fresh['available_ram_bytes']<=LIMITS['committed_memory_bytes']+2*2**30 or fresh['free_disk_bytes']<LIMITS['required_free_disk_bytes']:
        raise MemoryError('Fresh composition memory/disk headroom unavailable')
    out.mkdir(parents=True);child=None;lease=None;failure=None;code=None;dispatched=False;peak=0
    guard=InventoryCheckpoint(lambda:owner._bytes(out),deadline=deadline,max_bytes=LIMITS['output_bytes'],reserve_bytes=LIMITS['receipt_reserve_bytes'])
    try:
        request=prepare_request(ac_operation=ac_operation,numerical_operations=numerical_operations,
            current_operations=current_operations,checkpoint=guard)
        lease=ReadOnlyInputs([r['path'] for r in request['inputs']],maximum_bytes=request['input_bytes'],checkpoint=guard).__enter__()
        identity=lease.verify()
        if request!=prepare_request(ac_operation=ac_operation,numerical_operations=numerical_operations,
                current_operations=current_operations,checkpoint=guard):raise ValueError('Composition inputs changed before lease acquisition')
        guard.admit(LIMITS['source_bytes']);source=out/'source-at-dispatch/python'
        roster=owner._capture_source(source_root,source,checkpoint=guard)
        owner._save(out/'source-roster.json',dict(at=utc_now(),files=roster))
        allocation=dict(schema=SCHEMA,issued_at=utc_now(),request=request,work_deadline_monotonic=deadline,
            total_deadline_monotonic=total_deadline,input_file_identities=identity['files'],fresh_resources=fresh)
        owner._save(out/'allocation.json',allocation);owner._save(out/'parent-input-lease.json',identity);guard()
        deps=Path(request['ac_operation'])/'dependencies';env=os.environ.copy()
        env.update(PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
            MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',METACLAW_RFIC_NGSPICE=str(deps/'bin/ngspice_con.exe'),
            METACLAW_RFIC_DEPENDENCIES=str(deps/'amplifier'),METACLAW_RFIC_INVERSE_DEPENDENCIES=str(deps/'inverse'))
        from metaclaw_core import owned_process
        with (out/'worker.log').open('xb') as log,(out/'resources.jsonl').open('x',encoding='utf8') as resources:
            child=owned_process.popen([str(executable),'-B','-m','metaclaw_solvers.rfic_inverse.candidate_composition_stage60',
                '--worker',str(out/'allocation.json')],cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,
                max_memory_bytes=LIMITS['committed_memory_bytes']);dispatched=True
            owner._save(out/'owned-process.json',dict(pid=child.pid,created_at=psutil.Process(child.pid).create_time(),ownership='Windows kill-on-close Job'))
            while True:
                code=child.poll();ids=owner._job_ids(child);rss=0
                for pid in ids:
                    try:rss+=psutil.Process(pid).memory_info().rss
                    except psutil.NoSuchProcess:pass
                peak=max(peak,rss);guard()
                resources.write(json.dumps(dict(at=utc_now(),elapsed_seconds=time.monotonic()-start,owned_pids=ids,
                    rss_bytes=rss,output_bytes=owner._bytes(out),job=child.resource_usage()))+'\n');resources.flush()
                if rss>LIMITS['committed_memory_bytes']:raise MemoryError('Complete owned composition RSS ceiling')
                if code is not None:
                    if ids or code!=0:raise RuntimeError('Composition worker failed or descendants remain')
                    result=owner._read(out/'stage-result.json')
                    if (result.get('status')!='composition_completed' or result.get('candidate_id')!=request['candidate_id']
                            or result.get('mode')!='composition' or result.get('source_member')!=request['member']
                            or result.get('native_calls')!=0 or result.get('gpu_calls')!=0
                            or result.get('original_input_read_leases') is not True or result.get('physical_qualification') is not False):
                        raise ValueError('Complete exact-candidate composition result required')
                    break
                time.sleep(.5)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        cleanup=basis._cleanup(child,deadline=min(total_deadline,time.monotonic()+LIMITS['cleanup_seconds']))
        cleanup['input_leases_closed']=lease is None
        if child is not None and code is None:code=child.returncode
        if lease is not None:
            try:lease.verify()
            except BaseException as exc:failure=failure or dict(type=type(exc).__name__,message=str(exc))
            finally:
                try:lease.close();cleanup['input_leases_closed']=True
                except BaseException as exc:
                    cleanup['input_lease_close_error']=str(exc);failure=failure or dict(type=type(exc).__name__,message=str(exc))
        if not cleanup['reaped']:failure=failure or dict(type='CleanupUnknown',message='Complete composition Job closure required')
        elapsed=time.monotonic()-start
        if elapsed>LIMITS['total_seconds']:failure=failure or dict(type='AggregateDeadlineExceeded',message='Composition work and cleanup exceeded allocation')
        if owner._bytes(out)>LIMITS['output_bytes']-LIMITS['receipt_reserve_bytes']:
            failure=failure or dict(type='OutputExceeded',message='Complete composition output ceiling')
        status='composition_completed_clean' if failure is None else 'composition_failed'
        if not cleanup['input_leases_closed']:status='cleanup_unknown'
        result=dict(schema=SCHEMA,completed_at=utc_now(),mode='composition',status=status,
            dispatched=dispatched,returncode=code,failure=failure,cleanup=cleanup,elapsed_seconds=elapsed,
            peak_observed_rss_bytes=peak,native_calls=0,gpu_calls=0,physical_qualification=False)
        owner._save(out/'completion.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group()
    action.add_argument('--execute',action='store_true');action.add_argument('--prepare',action='store_true');action.add_argument('--worker')
    for name in ('out','ac-operation','source-root','python-executable'):parser.add_argument('--'+name)
    parser.add_argument('--numerical-operations',nargs='+');parser.add_argument('--current-operations',nargs='*',default=[])
    args=parser.parse_args(argv)
    if args.worker:return _worker(args.worker)
    if not args.execute and not args.prepare:
        print(json.dumps(dict(schema=SCHEMA,status='proposal_only',limits=LIMITS,dispatched=False,
            dependencies=['Clean original numerical/current operations','Clean accepted original DC and all18/five-frequency AC','Clean original26-cap basis'],
            large_original_arrays_copied=False,physical_qualification=False),indent=2));return 0
    if not args.ac_operation or not args.numerical_operations:parser.error('Explicit original AC and numerical operations required')
    if args.prepare:
        deadline=time.monotonic()+300
        def check():
            if time.monotonic()>deadline:raise TimeoutError('Finite composition preparation deadline')
        result=prepare_request(ac_operation=args.ac_operation,numerical_operations=args.numerical_operations,
            current_operations=args.current_operations,checkpoint=check)
    else:
        if any(getattr(args,k) is None for k in ('out','source_root','python_executable')):parser.error('Explicit output, captured source and configured runtime required')
        result=run_stage(**{k:getattr(args,k) for k in ('out','ac_operation','numerical_operations','current_operations','source_root','python_executable')})
    print(json.dumps(result,indent=2));return 0 if not args.execute or result['status']=='composition_completed_clean' else 2


if __name__=='__main__':raise SystemExit(main())
