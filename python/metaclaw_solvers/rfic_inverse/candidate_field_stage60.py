"""Separate owned frequency, numerical and current candidate operations.

Default is proposal only. Every action leases original inputs and captures source,
owns one finite Windows Job, and closes before success. No GPU/vendor solver,
network, new geometry, bias change or automatic continuation is permitted.
"""
from pathlib import Path
import argparse,json,math,os,shutil,subprocess,sys,time,traceback,zipfile
import numpy as np

from . import candidate_frequency60 as frequency
from . import candidate_readback60 as reader
from . import candidate_maxwell_io60 as io
from . import candidate_maxwell_stage60 as assembly
from . import candidate_stage_process60 as owner
from . import candidate_stages60 as stages
from . import candidate_gpu_contract60 as gpu
from . import candidate_gpu_inputs60 as gpu_inputs
from .conditional_capture60 import InventoryCheckpoint
from .immutable_inputs60 import ReadOnlyInputs

MODES=('frequency','numerical','current')
FREQUENCY_STORAGE_POLICIES=('hardlink','copy')
MEMORY=128*2**30
DEFAULT_RESOURCE_POLICY='candidate_128g_v1'
LARGE_RESOURCE_POLICY='routing_256g_v1'
RESOURCE_POLICIES={DEFAULT_RESOURCE_POLICY:dict(committed_memory_bytes=MEMORY,headroom_bytes=4*2**30),
                   LARGE_RESOURCE_POLICY:dict(committed_memory_bytes=256*2**30,headroom_bytes=16*2**30)}
WORK_SECONDS={'frequency':7200,'numerical':14400,'current':7200}
SOURCE_RESERVE=64*2**20


def _closed(directory,mode):
    result=owner._closed_operation(directory,mode,mode+'_completed_clean')
    if any(result['cleanup'].get(k) for k in ('error','close_error','cleanup_errors','input_lease_close_error')):
        raise ValueError('Complete clean original Job closure required')
    return result


def _reference(directory,kind,checkpoint):
    packet,metadata,result=gpu_inputs._closed_producer(Path(directory),kind,checkpoint)
    if kind=='frequency':gpu_inputs._frequency_source(Path(directory),packet,metadata,checkpoint)
    elif metadata.get('shared_bank_files'):raise ValueError('Original assembly cannot inherit shared banks')
    return packet,metadata,result


def sparse_headers(directory,metadata,checkpoint):
    """Stream exact original CSR row pointers; never load matrix values here."""
    result={}
    for name in io._MATRICES:
        checkpoint();roster=metadata['array_rosters'][name];path=Path(directory)/(name+'.npz')
        if roster['shape']!=dict(shape=[2],dtype='<i8',fortran=False):raise ValueError('Bounded original two-element CSR shape declaration required')
        gpu.regular(path,maximum=metadata['bank_reservations'][name])
        with zipfile.ZipFile(path) as archive:
            infos=archive.infolist()
            if len(infos)!=4 or {i.filename for i in infos}!={k+'.npy' for k in roster}:
                raise ValueError('Complete distinct original CSR bank required')
            def vector(key):
                declaration=roster[key];info=archive.getinfo(key+'.npy')
                if info.compress_type!=zipfile.ZIP_STORED or info.flag_bits&1:raise ValueError('Stored original numeric vector required')
                stream=archive.open(info)
                try:
                    version=np.lib.format.read_magic(stream)
                    if version not in ((1,0),(2,0)):raise ValueError('Original NPY1/2 required')
                    shape,order,dtype=(np.lib.format.read_array_header_1_0(stream) if version==(1,0) else np.lib.format.read_array_header_2_0(stream))
                    if (len(shape)!=1 or key=='shape' and shape!=(2,) or order or declaration!=dict(shape=list(shape),dtype=dtype.str,fortran=False)
                            or dtype.str not in ('<i4','<i8') or stream.tell()+dtype.itemsize*shape[0]!=info.file_size):
                        raise ValueError('Exact original CSR integer header/extent required')
                    for first in range(0,shape[0],65536):
                        checkpoint();count=min(65536,shape[0]-first);raw=stream.read(count*dtype.itemsize)
                        if len(raw)!=count*dtype.itemsize:raise ValueError('Truncated original CSR vector')
                        yield np.frombuffer(raw,dtype=dtype)
                finally:stream.close()
            shape=np.concatenate(list(vector('shape')))
            if shape.shape!=(2,) or np.any(shape<=0):raise ValueError('Positive original CSR shape required')
            previous=None;maximum=0;count=0
            for part in vector('indptr'):
                if previous is None:
                    if part[0]!=0:raise ValueError('Original CSR must start at zero')
                elif part[0]<previous:raise ValueError('Monotonic original CSR required')
                else:maximum=max(maximum,int(part[0])-previous)
                diff=np.diff(part)
                if np.any(diff<0):raise ValueError('Monotonic original CSR required')
                maximum=max(maximum,int(diff.max(initial=0)));previous=int(part[-1]);count+=len(part)
            nnz=roster['data']['shape'][0]
            if count!=shape[0]+1 or previous!=nnz or maximum>shape[1]:raise ValueError('Complete original CSR offsets required')
            result[name]=dict(rows=int(shape[0]),columns=int(shape[1]),nnz=nnz,maximum_row_nnz=maximum,
                # All paired helpers cast values to complex128 and may widen indices.
                converted_csr_bytes=16*nnz+8*nnz+8*count)
    return result


def _resource_policy(name,metadata):
    if type(name) is not str or name not in RESOURCE_POLICIES:
        raise ValueError('Explicit closed candidate field resource policy required')
    if name==LARGE_RESOURCE_POLICY:
        from .routing_interface60 import MEMBER_V2
        if (metadata.get('bound',{}).get('conditional_member')!=MEMBER_V2
                or not isinstance(metadata['bound'].get('candidate_id'),str)
                or not metadata['bound']['candidate_id']):
            raise ValueError('Explicit256GiB policy requires the separately bound routing-v2 candidate')
    return dict(RESOURCE_POLICIES[name])


def forecast(metadata,input_bytes,mode,*,csr_headers=None,wrapper_resident_bytes=0,frequency_storage_policy='hardlink',
             resource_policy=DEFAULT_RESOURCE_POLICY):
    """Header-derived combined live storage; never a historical N/nnz guess."""
    if mode not in MODES or type(input_bytes) is not int or input_bytes<=0:raise ValueError('Explicit mode and complete captured extent required')
    if type(wrapper_resident_bytes) is not int or wrapper_resident_bytes<0:raise ValueError('Explicit nonnegative wrapper resident bound required')
    if frequency_storage_policy not in FREQUENCY_STORAGE_POLICIES:raise ValueError('Closed frequency bank storage policy required')
    selected=_resource_policy(resource_policy,metadata);memory=selected['committed_memory_bytes']
    banks=metadata['array_rosters'];sizes={name:io._layout(value)[1] for name,value in banks.items()}
    if set(sizes)!=set(io._MATRICES+io._BANKS):raise ValueError('Complete standard original array roster required')
    ne=metadata['electric_size'];n=metadata['mixed_size'];nt=banks['original_topology_materials']['geometry__tetrahedra']['shape'][0]
    nf=banks['original_topology_materials']['plan__faces']['shape'][0]
    nnz=sum(banks[k]['data']['shape'][0] for k in ('scaled_A','scaled_B','scaled_C'))
    apf_bytes=32+8*(n+18)+24*nnz+136
    fresh=3*sizes['original_topology_materials']+2*(sizes['embedding_times6']+sizes['gradient_times6'])+128*2**20
    owners=metadata['plan']['electric_size']*8+nf*192+nt*4*256+16*2**20
    live=fresh+sum(sizes.values())+apf_bytes+128*2**20
    names=('epsilon_mass','sigma_mass','integer_curl','inverse_curl_metric','radiation_mass','sheet_F')
    entries=sum(banks[k]['data']['shape'][0] for k in names)+banks['integer_curl']['data']['shape'][0]
    frequency_workspace=256*entries+32*sum(sizes[k] for k in names)+n*256+32*2**20
    matrices=sum(sizes[k] for k in ('original_A','original_L','original_B','original_C','scaled_A','scaled_B','scaled_C','congruence'))+nt*8+2**20
    restore=max(fresh+3*sum(sizes.values())+4*apf_bytes+64*2**20,live+frequency_workspace,live+matrices+owners)
    resident=live+matrices+owners
    workers=1
    if mode=='frequency':
        peak=max(restore,resident+frequency_workspace,resident+matrices+8*sum(sizes[k] for k in names)+16*2**20,
                 resident+sum(sizes.values())+fresh+max(2*max(sizes.values())+2**20,6*apf_bytes+4*sum(sizes[k] for k in ('scaled_A','scaled_B','scaled_C'))+8*2**20))
        output=metadata['candidate_summary']['retained_output_bound']['total_upper_bytes']
    else:
        # APF/pair checks, original pair/equation reservation and eight complete
        # row workers coexist. Current's hybrid snapshots also retain FE maps.
        state=32*n*17
        # maxwell_solve and pair_quadratic pass at most four source columns
        # per sparse call. The complete17-column states remain separately live.
        if not isinstance(csr_headers,dict) or set(csr_headers)!=set(io._MATRICES):
            raise ValueError('Actual complete original CSR row census required before reader admission')
        def paired_estimate(count):
            values=[]
            for name in ('original_A','scaled_A','original_C','scaled_C','integer_curl',
                         'inverse_curl_metric','epsilon_mass','sigma_mass','radiation_mass'):
                row=csr_headers[name];pair=32*row['columns']*4;rhs=16*row['rows']*4
                if (row['nnz']!=banks[name]['data']['shape'][0] or row['maximum_row_nnz']>row['columns']
                        or row['rows']!=banks[name]['indptr']['shape'][0]-1):
                    raise ValueError('Exact original CSR census differs from retained headers')
                shared=6*row['converted_csr_bytes']+4*pair
                expansion=1024*row['maximum_row_nnz']+2**20
                product=shared+8*rhs+count*(2*pair+expansion)
                difference=shared+4*rhs+count*(2*pair+4*rhs+expansion)
                values.extend((product,difference))
            return max(values)
        candidates=[]
        for count in (8,4,2,1):
            parallel=paired_estimate(count)
            packet=6*state+4*(sizes['scaled_A']+sizes['scaled_B']+sizes['scaled_C'])+32*2**20
            numerical=4*state+parallel+64*2**20
            projected=2*(state+fresh+owners+sum(sizes[k] for k in ('original_A','original_L','integer_curl','inverse_curl_metric','epsilon_mass','sigma_mass')))+256*2**20
            value=max(restore,resident+max(packet,8*state+16*n,numerical,projected))+wrapper_resident_bytes
            candidates.append((count,value))
        workers,peak=next(((count,value) for count,value in candidates if value<=memory),candidates[-1])
        source_owners=min(nt,2*sum(row['triangles']['shape'][0] for name,row in
            ((name,{k:banks['original_topology_materials'][v] for k,v in mapping.items()})
             for name,mapping in metadata['finite_face_array_map'].items()) if name.startswith('source:')))
        output=(source_owners*12*17*16+source_owners*8+16*2**20) if mode=='current' else 32*2**20
    if mode=='frequency':peak+=wrapper_resident_bytes
    # Original arrays/states stay under read-only leases, never copied here.
    complete=output+SOURCE_RESERVE+80*2**20
    disk=complete
    if mode=='frequency' and frequency_storage_policy=='hardlink':
        # Hardlinks contribute logical inventory bytes but no duplicate bank data.
        # NPZ files include headers beyond these retained payload bytes. Only
        # subtract this proven lower bound on the shared physical file sizes.
        disk-=sum(sizes[k] for k in io.SHARED_FREQUENCY_BANKS)
    result=dict(stage='candidate_'+mode,wall_seconds=WORK_SECONDS[mode],cleanup_seconds=60,
        committed_memory_bytes=memory,resource_policy=resource_policy,headroom_bytes=selected['headroom_bytes'],
        binding_memory_bytes=16*2**30,receipt_reserve_bytes=16*2**20,
        output_bytes=complete,required_free_disk_bytes=max(disk,0)+8*2**30,result_output_bytes=output,
        estimated_peak_bytes=peak,resident_upper_bytes=resident,source_bytes=SOURCE_RESERVE,
        wrapper_resident_bytes=wrapper_resident_bytes,
        memory_terms=dict(fresh_space=fresh,restored_banks=sum(sizes.values()),APF=apf_bytes,
            reconstructed_maps=owners,frequency_workspace=frequency_workspace,frequency_matrices=matrices,
            restore_peak=restore,resident=resident),
        frequency_storage_policy=frequency_storage_policy,
        n=n+17,interior_unknowns=n,electric=ne,cells=nt,source_columns=17,cpu_threads=workers,
        native_calls=0,gpu_calls=0,geometry_inherited=False,physical_qualification=False)
    if peak>memory:raise MemoryError(f'Combined {mode} memory forecast {peak} exceeds the selected{memory//2**30}GiB Job ({resource_policy})')
    return result


def _files(directory,prefix,checkpoint):
    directory=Path(directory);rows=[]
    count=0
    for root,dirs,files in os.walk(directory,followlinks=False):
        checkpoint();count+=len(dirs)+len(files)
        if count>4096:raise MemoryError('Bounded original complete tree inventory required')
        for name in dirs+files:
            checkpoint();p=Path(root)/name
            if p.is_symlink():raise ValueError('Original input symlink refused')
        for name in files:
            checkpoint();p=Path(root)/name
            if len(rows)>=2048:raise MemoryError('Bounded original input inventory required')
            gpu.regular(p,maximum=256*2**30);rows.append((p,prefix+'/'+p.relative_to(directory).as_posix()))
    return rows


def prepare_request(*,mode,assembly_operation,frequency_hz=None,native_operation=None,
                    numerical_operation=None,expected_ac_operation=None,paired_library=None,checkpoint=None,
                    frequency_storage_policy='hardlink',resource_policy=DEFAULT_RESOURCE_POLICY):
    prepare_deadline=time.monotonic()+300
    external_check=checkpoint
    def checkpoint():
        if external_check:external_check()
        if time.monotonic()>=prepare_deadline:raise TimeoutError('Bounded300-second field request preflight expired')
    checkpoint()
    if mode not in MODES:raise ValueError('One explicit candidate field action required')
    if frequency_storage_policy not in FREQUENCY_STORAGE_POLICIES:raise ValueError('Closed frequency bank storage policy required')
    if mode!='frequency' and frequency_storage_policy!='hardlink':raise ValueError('Storage selection applies only to a frequency producer')
    ref=Path(assembly_operation).resolve();closed=owner._read(ref/'completion.json');kind=closed.get('mode')
    if kind not in ('assembly','frequency'):raise ValueError('Closed original assembly or exact frequency operation required')
    _closed(ref,kind);producer_packet,metadata,_=_reference(ref,kind,checkpoint)
    mesh_directory=(ref/'inputs/mesh' if kind=='assembly' else Path(owner._read(ref/'allocation.json')['mesh_directory']))
    packet=owner._read(mesh_directory/'inputs/prepared-cad.json')
    if packet!=producer_packet:raise ValueError('Exact original mesh and producer source packet required')
    b=metadata['bound'];target=metadata['frequency_hz'] if frequency_hz is None else frequency_hz
    if (type(target) is not float or target not in frequency.FREQUENCIES or
            b['candidate_id']!=packet['candidate_id'] or b['conditional_member']!=packet['member']):
        raise ValueError('Exact fixed floating-point band sample and original candidate required')
    if mode=='frequency':
        if kind!='assembly' or any(v is not None for v in (native_operation,numerical_operation,expected_ac_operation,paired_library)):
            raise ValueError('Frequency action derives only from the original closed assembly')
    elif target!=metadata['frequency_hz'] or native_operation is None or expected_ac_operation is None or paired_library is None:
        raise ValueError('Reader requires exact native frequency, frozen AC and paired library')
    pairs=_files(ref/'outputs','inputs/reference/outputs',checkpoint)
    pairs += [(ref/name,'inputs/reference/'+name) for name in ('allocation.json','completion.json','stage-result.json','assembly-result.json','inputs/mesh/inputs/prepared-cad.json')]
    pairs += [(mesh_directory/name,'inputs/mesh/'+name) for name in (*assembly.MESH_FILES,'inputs/prepared-cad.json')]
    rule=Path(packet['pdk_root'])/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib/sg13g2_tech.json'
    gpu.regular(rule,maximum=4*2**20);pairs.append((rule,'inputs/rules/sg13g2_tech.json'))
    shared=metadata.get('shared_bank_files',{})
    if kind=='frequency':
        base=Path(owner._read(ref/'allocation.json')['assembly_operation']).resolve()/'outputs'
        if shared and set(shared)!=set(io.SHARED_FREQUENCY_BANKS):raise ValueError('Closed original frequency-shared bank roster required')
        for name in io.SHARED_FREQUENCY_BANKS:
            path=base/(name+'.npz')
            if shared and Path(shared[name]['source']).resolve()!=path:raise ValueError('Original shared assembly differs')
            if path.name!=name+'.npz':raise ValueError('Original shared bank name differs')
            pairs.append((path,'inputs/shared/'+name+'.npz'))
        _closed(base.parent,'assembly')
        pairs += [(base.parent/name,'inputs/shared/base/'+name) for name in ('allocation.json','completion.json','stage-result.json','assembly-result.json','inputs/mesh/inputs/prepared-cad.json')]
        pairs += [(base/name,'inputs/shared/base/outputs/'+name) for name in ('assembly-metadata.json','assembly-result.json')]
    if mode!='frequency':
        native=Path(native_operation).resolve();end=owner._read(native/'completion.json')
        gpu.exact(end,status='native_process_completed_download_complete',failure=None,analysis_only=False,
            native_process_completed=True,download_complete=True,all_owned_processes_gone=True)
        gpu.validate_cleanup(owner._read(native/'cleanup.json'))
        allocation=owner._read(native/'allocation.json');gpu.validate_binding(allocation['inputs'])
        if (Path(allocation['assembly_operation']).resolve()!=ref or
                Path(allocation['native_ac_operation']).resolve()!=Path(expected_ac_operation).resolve()):
            raise ValueError('Original native assembly/frozen-AC operation lineage differs')
        gpu.exact(allocation['inputs'],candidate_id=b['candidate_id'],conditional_member=b['conditional_member'],frequency_hz=target)
        pairs += [(native/name,'inputs/native/'+name) for name in ('allocation.json','completion.json','cleanup.json','download.json')]
        pairs += _files(native/'remote','inputs/native/remote',checkpoint)
        library=Path(paired_library).resolve();gpu.regular(library,maximum=16*2**20)
        pairs.append((library,'inputs/paired_csr.dll'))
    if mode=='current':
        if numerical_operation is None:raise ValueError('Separate clean complete numerical operation required before current action')
        num=Path(numerical_operation).resolve();_closed(num,'numerical');prior=owner._read(num/'allocation.json')
        if prior['assembly_operation']!=str(ref) or prior['native_operation']!=str(Path(native_operation).resolve()):
            raise ValueError('Current and numerical original inputs must be the same exact operations')
        summary=owner._read(num/'outputs/numerical-summary.json')
        gpu.exact(summary,candidate_id=b['candidate_id'],conditional_member=b['conditional_member'],frequency_hz=target,
            all17_sources_consumed=True,numerical_equation_gates_passed=True,passive_numerical_gate_passed=True)
        pairs += [(num/name,'inputs/numerical/'+name) for name in ('completion.json','allocation.json','stage-result.json','outputs/numerical-summary.json')]
    elif numerical_operation is not None:raise ValueError('Numerical predecessor belongs only to the current action')
    if len({name for _,name in pairs})!=len(pairs):raise ValueError('Distinct bounded input capture names required')
    # A source packet may have several logical dependency roles. Lease the
    # same absolute path once, retaining every role explicitly.
    unique={}
    for path,name in pairs:
        unique.setdefault(str(path.resolve()),dict(path=path.resolve(),names=[]))['names'].append(name)
    pairs=[(row['path'],row['names'][0]) for row in unique.values()]
    total=sum(gpu.regular(path,maximum=256*2**30) for path,_ in pairs)
    with ReadOnlyInputs([p for p,_ in pairs],maximum_bytes=total,checkpoint=checkpoint) as lease:
        locked_packet,locked_metadata,_=_reference(ref,kind,checkpoint)
        if locked_packet!=packet or locked_metadata!=metadata:raise ValueError('Producer changed during input admission')
        census=sparse_headers(ref/'outputs',metadata,checkpoint)
        identities={row['path']:row for row in lease.verify()['files']}
        for name,row in shared.items():
            original=identities[str(Path(row['source']).resolve())]
            linked=identities[str((ref/'outputs'/(name+'.npz')).resolve())]
            if original!=row['identity'] or any(original[k]!=linked[k] for k in original if k!='path'):
                raise ValueError('Exact original shared bank and hardlink file identity required')
    # Original raw mesh remains live alongside fresh bound arrays. Bound JSON
    # expansion separately; no assumption that nested records cost file bytes.
    wrapper_bytes=2*(mesh_directory/'original-mesh-arrays.npz').stat().st_size+32*sum(
        (mesh_directory/name).stat().st_size for name in ('cad-result.json','inputs/prepared-cad.json'))+128*2**20
    limits=forecast(metadata,total,mode,csr_headers=census,wrapper_resident_bytes=wrapper_bytes,
        frequency_storage_policy=frequency_storage_policy,resource_policy=resource_policy)
    request=dict(mode=mode,assembly_operation=str(ref),candidate_id=b['candidate_id'],member=b['conditional_member'],
        frequency_hz=target,native_operation=str(Path(native_operation).resolve()) if native_operation else None,
        numerical_operation=str(Path(numerical_operation).resolve()) if numerical_operation else None,
        expected_ac_operation=str(Path(expected_ac_operation).resolve()) if expected_ac_operation else None,
        limits=limits,inputs=[dict(source=str(path),target=name,roles=unique[str(path)]['names'],bytes=path.stat().st_size) for path,name in pairs],
        input_bytes=total,csr_headers=census,enrichment=metadata['candidate_summary']['enrichment'],
        frequency_storage_policy=frequency_storage_policy,
        resource_policy=resource_policy,
        mesh_directory=str(mesh_directory),paired_library=str(Path(paired_library).resolve()) if paired_library else None,
        native_dispatch=False,physical_qualification=False)
    return request,pairs


def band_disk_plan(metadata,*,free_disk_bytes,additional_reserved_bytes=0,frequency_storage_policy='hardlink'):
    """Conservative remaining four frequencies plus all five native/readers.

    The original completed assembly already occupies disk. Caller adds any
    unfinished assembly/static/native-circuit reservations explicitly. Nothing
    is deleted and every original native state remains retained.
    """
    if any(type(v) is not int or v<0 for v in (free_disk_bytes,additional_reserved_bytes)):
        raise ValueError('Actual free disk and explicit other reservations required')
    if frequency_storage_policy not in FREQUENCY_STORAGE_POLICIES:raise ValueError('Closed frequency bank storage policy required')
    rosters=metadata['array_rosters'];sizes={k:io._layout(v)[1]+1024*len(v) for k,v in rosters.items()}
    n=metadata['mixed_size']+17;nt=rosters['original_topology_materials']['geometry__tetrahedra']['shape'][0]
    nnz=sum(rosters[k]['data']['shape'][0] for k in ('scaled_A','scaled_B','scaled_C'))
    apf=32+8*(n+1)+24*nnz+136
    linked=io.SHARED_FREQUENCY_BANKS if frequency_storage_policy=='hardlink' else ()
    observed_increment=sum(v for k,v in sizes.items() if k not in linked)+apf+32+8*(nt+1)+64*2**20
    # Original volume-bank sparsity is an observation, not an upper bound for
    # a future frequency. The worker enforces this full logical output cap.
    # Shared files remove at least their raw typed payload from physical use.
    producer_cap=metadata['candidate_summary']['retained_output_bound']['total_upper_bytes']
    if type(producer_cap) is not int or producer_cap<=0:raise ValueError('Exact positive enforced frequency output cap required')
    increment=producer_cap+SOURCE_RESERVE+80*2**20-sum(io._layout(rosters[k])[1] for k in linked)
    apf_upper=metadata['candidate_summary']['retained_output_bound']['APF_upper_bytes']
    if type(apf_upper) is not int or apf_upper<apf:raise ValueError('Prospective complete APF upper bound required')
    states=n*17*48;sidecar=32+8*(nt+1)
    input_upper=apf_upper+sidecar+gpu.DRIVER_BYTES
    # Same closed rounding rule as candidate_gpu_contract60.resource_plan.
    # Each remote tree is retained; the local downloader excludes exactly the
    # original APF, mixed-local sidecar and driver. Include both native stages,
    # local captures/receipts, and one256MiB GPU preparation per frequency.
    def remote_cap(native_bytes):
        return ((input_upper+native_bytes+64*2**20+2**30-1)//2**30+1)*2**30
    symbolic_remote=remote_cap(16*2**20)
    factor_remote=remote_cap(states+17*17*16+16*2**20)
    # For each native stage, ceil((inputs+native+64MiB)/GiB)*GiB
    # +GiB-inputs is <= native+64MiB+2GiB, independent of APF
    # size and the ceiling discontinuities. No local APF copy is created.
    symbolic_download=16*2**20+64*2**20+2*2**30
    factor_download=states+17*17*16+16*2**20+64*2**20+2*2**30
    native=symbolic_download+factor_download+2*64*2**20+256*2**20
    source_faces=sum(rosters['original_topology_materials'][v['triangles']]['shape'][0]
                     for k,v in metadata['finite_face_array_map'].items() if k.startswith('source:'))
    source_owners=min(nt,2*source_faces)
    current=source_owners*12*17*16+source_owners*8+16*2**20
    readers=current+32*2**20+2*(SOURCE_RESERVE+80*2**20)
    # Retain an entire largest single-operation free-disk admission at the
    # end, even though most of it is already in the complete retained total.
    # This deliberately conservative reservation does not depend on ordering.
    terminal_headroom=max(increment+8*2**30,factor_remote+4*2**30,readers+8*2**30)
    required=4*increment+5*(native+readers)+additional_reserved_bytes+terminal_headroom
    return dict(frequency_samples=list(frequency.FREQUENCIES),new_frequency_operations=4,native_samples_retained=5,
        frequency_incremental_disk_bytes_upper=increment,native_bytes_per_sample_upper=native,
        observed_frequency_packet_increment_bytes_estimate=observed_increment,
        observed_packet_estimate_is_admission_authority=False,frequency_producer_output_cap_bytes=producer_cap,
        native_vectors_per_sample=51,native_vector_bytes_per_sample=states,
        prospective_APF_bytes_upper=apf_upper,symbolic_local_download_bytes_upper=symbolic_download,
        factor_local_download_bytes_upper=factor_download,
        symbolic_remote_output_cap_bytes=symbolic_remote,factor_remote_output_cap_bytes=factor_remote,
        all_five_remote_retained_bytes_upper=5*(symbolic_remote+factor_remote),
        local_APF_staging_copy_bytes=0,GPU_preparation_bytes_per_sample_upper=256*2**20,
        terminal_operation_headroom_bytes=terminal_headroom,
        reader_bytes_per_sample_upper=readers,shared_frequency_banks=list(linked),
        frequency_storage_policy=frequency_storage_policy,cross_volume_frequency_outputs=frequency_storage_policy=='copy',
        original_assembly_already_present=True,additional_reserved_bytes=additional_reserved_bytes,
        complete_remaining_bytes_upper=required,actual_free_disk_bytes=free_disk_bytes,
        complete_remaining_disk_admitted=required<=free_disk_bytes,deletion_required=False,physical_qualification=False)


def _worker(path):
    path=Path(path).resolve();out=path.parent;allocation=owner._read(path);mode=allocation['mode'];limits=allocation['limits']
    source=out/'source-at-dispatch/python'
    def origins():
        for name,module in tuple(sys.modules.items()):
            if name.startswith(('metaclaw_solvers','metaclaw_core')) and getattr(module,'__file__',None):
                if not Path(module.__file__).resolve().is_relative_to(source):raise RuntimeError('Worker import escaped captured source: '+name)
    guard=InventoryCheckpoint(lambda:owner._bytes(out),deadline=allocation['deadline_monotonic'],
        max_bytes=limits['output_bytes'],reserve_bytes=limits['receipt_reserve_bytes'])
    def write(name,value):io._write_json(out/name,value,guard,guard.admit)
    lease=None
    try:
        origins();sys.addaudithook(owner._execution_audit)
        lease=ReadOnlyInputs([r['source'] for r in allocation['inputs']],maximum_bytes=allocation['input_bytes'],
            checkpoint=guard,expected=allocation['input_file_identities']).__enter__()
        reference=Path(allocation['assembly_operation'])/'outputs'
        refkind=owner._read(reference.parent/'completion.json')['mode']
        _,metadata,_=_reference(reference.parent,refkind,guard)
        census=sparse_headers(reference,metadata,guard)
        if census!=allocation['csr_headers'] or forecast(metadata,allocation['input_bytes'],mode,csr_headers=census,
                wrapper_resident_bytes=limits['wrapper_resident_bytes'],
                frequency_storage_policy=allocation['frequency_storage_policy'],
                resource_policy=allocation['resource_policy'])!=limits:
            raise ValueError('Exact original aggregate allocation and actual CSR row census required')
        mesh=Path(allocation['mesh_directory']);packet,_=assembly._clean_mesh(mesh)
        raw=assembly._load_mesh_arrays(mesh/'original-mesh-arrays.npz',owner._read(mesh/'original-mesh-arrays.json'),checkpoint=guard)
        cad=owner._read(mesh/'cad-result.json')
        if (packet['candidate_id']!=allocation['candidate_id'] or packet['member']!=allocation['member']):
            raise ValueError('Original captured candidate identity differs')
        rebound=frequency.restore_candidate(raw,cad,packet['contact_contract'],packet['descriptor'],packet['scene'],
            reference,enrichment=allocation['enrichment'],binding_memory_bytes=limits['binding_memory_bytes'],
            memory_budget_bytes=limits['committed_memory_bytes']-limits['wrapper_resident_bytes'],preparation_timeout_seconds=limits['wall_seconds'],
            checkpoint=guard,pdk_root=packet['pdk_root'])
        if mode=='frequency':
            result=frequency.retain_frequency(rebound,allocation['frequency_hz'],out/'outputs',
                memory_budget_bytes=limits['committed_memory_bytes']-limits['wrapper_resident_bytes'],
                output_budget_bytes=limits['result_output_bytes'],checkpoint=guard,admit=guard.admit,
                shared_banks_directory=reference if allocation['frequency_storage_policy']=='hardlink' else None)
            write('assembly-result.json',result)
        else:
            closed=reader.read_closed_native_operation(rebound,allocation['native_operation'],
                expected_ac_operation=allocation['expected_ac_operation'],checkpoint=guard)
            write('owned-native-lineage.json',closed)
            from .parallel_paired_csr60 import ParallelPairedCSR
            backend=ParallelPairedCSR(allocation['paired_library'],workers=limits['cpu_threads'])
            fn=reader.run_readback if mode=='numerical' else reader.run_current_readback
            kwargs=dict(native_binding=closed['native_binding'],memory_budget_bytes=limits['committed_memory_bytes']-limits['wrapper_resident_bytes'],
                output_budget_bytes=limits['result_output_bytes'],checkpoint=guard,admit=guard.admit,paired_backend=backend,
                progress=lambda phase:print(json.dumps(dict(phase=phase,at=stages.utc_now())),flush=True))
            if mode=='numerical':kwargs['include_current']=False
            if mode=='current':
                _closed(allocation['numerical_operation'],'numerical')
                summary=owner._read(Path(allocation['numerical_operation'])/'outputs/numerical-summary.json')
                gpu.exact(summary,candidate_id=allocation['candidate_id'],frequency_hz=allocation['frequency_hz'],
                    numerical_equation_gates_passed=True,all17_sources_consumed=True,passive_numerical_gate_passed=True)
            result=fn(rebound,closed['native_directory'],out/'outputs',**kwargs)
        origins();guard();lease.verify()
        write('stage-result.json',dict(status=mode+'_completed',mode=mode,candidate_id=allocation['candidate_id'],
            source_member=allocation['member'],frequency_hz=allocation['frequency_hz'],result=result,
            original_input_read_leases=True,native_calls=0,gpu_calls=0,physical_qualification=False))
        return 0
    except BaseException as exc:
        try:write('failure.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(limit=10),physical_qualification=False))
        except BaseException:pass
        return 1
    finally:
        if lease is not None:lease.close()


def run_stage(*,mode,out,assembly_operation,source_root,python_executable,frequency_hz=None,
              native_operation=None,numerical_operation=None,expected_ac_operation=None,paired_library=None,
              frequency_storage_policy='hardlink',resource_policy=DEFAULT_RESOURCE_POLICY):
    if mode not in MODES:raise ValueError('One explicit bounded operation required')
    started=time.monotonic();deadline=started+WORK_SECONDS[mode]
    def prepare_check():
        if time.monotonic()>=deadline:raise TimeoutError('Aggregate stage deadline exceeded during request preparation')
    request,pairs=prepare_request(mode=mode,assembly_operation=assembly_operation,frequency_hz=frequency_hz,
        native_operation=native_operation,numerical_operation=numerical_operation,
        expected_ac_operation=expected_ac_operation,paired_library=paired_library,checkpoint=prepare_check,
        frequency_storage_policy=frequency_storage_policy,resource_policy=resource_policy)
    limits=request['limits'];out=Path(out).resolve();python_executable=Path(python_executable).resolve()
    if os.name!='nt' or sys.version_info[:3]!=(3,11,7) or Path(sys.executable).resolve()!=python_executable:
        raise RuntimeError('Configured Windows CPython3.11.7 required')
    if out.exists():raise FileExistsError('Fresh create-only field operation required')
    if mode=='frequency' and frequency_storage_policy=='hardlink' and out.drive.casefold()!=Path(assembly_operation).resolve().drive.casefold():
        raise ValueError('Default hardlink frequency output requires the same volume; select explicit copy for another volume')
    import psutil
    ancestor=out.parent
    while not ancestor.exists():ancestor=ancestor.parent
    fresh=dict(available_ram_bytes=psutil.virtual_memory().available,free_disk_bytes=shutil.disk_usage(ancestor).free)
    if (fresh['available_ram_bytes']<=limits['committed_memory_bytes']+limits.get('headroom_bytes',4*2**30) or
            fresh['free_disk_bytes']<limits['required_free_disk_bytes']):
        raise MemoryError('Fresh complete-stage memory/disk reservation unavailable')
    out.mkdir(parents=True)
    source=out/'source-at-dispatch/python';child=None;failure=None;code=None;cleanup={};usage=None;peak=0;dispatched=False;lease=None
    capture_guard=InventoryCheckpoint(lambda:owner._bytes(out),deadline=deadline,
        max_bytes=limits['output_bytes'],reserve_bytes=limits['receipt_reserve_bytes'])
    def check_staging():
        capture_guard()
    try:
        roster=owner._capture_source(source_root,source,checkpoint=check_staging)
        owner._save(out/'source-roster.json',dict(captured_at=stages.utc_now(),files=roster))
        lease=ReadOnlyInputs([p for p,_ in pairs],maximum_bytes=request['input_bytes'],checkpoint=check_staging).__enter__()
        identity=lease.verify()
        target=out/'inputs/mesh/inputs';target.mkdir(parents=True)
        assembly._copy_input(Path(request['mesh_directory'])/'inputs/prepared-cad.json',target/'prepared-cad.json',
            maximum_bytes=64*2**20,checkpoint=check_staging,admit=capture_guard.admit)
        allocation=dict(request,issued_at=stages.utc_now(),deadline_monotonic=deadline,
            input_file_identities=identity['files'],fresh_resources=fresh)
        owner._save(out/'input-lease.json',identity)
        owner._save(out/'allocation.json',allocation);check_staging()
        env=os.environ.copy();env.update(PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',
            OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        from metaclaw_core import owned_process
        with (out/'worker.log').open('xb') as log,(out/'resources.jsonl').open('x',encoding='utf8') as resources:
            child=owned_process.popen([str(python_executable),'-B','-m',
                'metaclaw_solvers.rfic_inverse.candidate_field_stage60','--worker',str(out/'allocation.json')],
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
                    if (result.get('status')!=mode+'_completed'
                            or result.get('candidate_id')!=request['candidate_id']):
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
        if lease is not None:
            try:
                lease.verify()
            except BaseException as exc:
                failure=failure or dict(type=type(exc).__name__,message=str(exc))
            finally:
                try:
                    lease.close();cleanup=dict(cleanup,input_leases_closed=True)
                except BaseException as exc:
                    failure=failure or dict(type=type(exc).__name__,message=str(exc))
                    cleanup=dict(cleanup,input_leases_closed=False,input_lease_close_error=str(exc))
        else:cleanup=dict(cleanup,input_leases_closed=True)
        elapsed=time.monotonic()-started
        if elapsed>limits['wall_seconds']+limits['cleanup_seconds']:
            failure=failure or dict(type='AggregateDeadlineExceeded',message='Work plus cleanup exceeded stage allocation')
        status=mode+'_completed_clean' if failure is None else 'stage_failed_clean'
        if not cleanup['all_owned_processes_gone'] or not cleanup['input_leases_closed']:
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
    action.add_argument('--frequency',action='store_true')
    action.add_argument('--numerical',action='store_true')
    action.add_argument('--current',action='store_true')
    action.add_argument('--prepare-mode',choices=MODES)
    action.add_argument('--worker',type=Path)
    action.add_argument('--status',type=Path)
    parser.add_argument('--assembly-operation',type=Path)
    parser.add_argument('--native-operation',type=Path)
    parser.add_argument('--numerical-operation',type=Path)
    parser.add_argument('--expected-ac-operation',type=Path)
    parser.add_argument('--paired-library',type=Path)
    parser.add_argument('--frequency-hz',type=float,choices=frequency.FREQUENCIES)
    parser.add_argument('--frequency-storage-policy',choices=FREQUENCY_STORAGE_POLICIES,default='hardlink')
    parser.add_argument('--resource-policy',choices=tuple(RESOURCE_POLICIES),default=DEFAULT_RESOURCE_POLICY)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--source-root',type=Path)
    parser.add_argument('--python-executable',type=Path)
    args=parser.parse_args(argv)
    if args.worker:return _worker(args.worker)
    if args.status:
        print(json.dumps(owner._read(args.status/'completion.json'),indent=2));return 0
    mode=args.prepare_mode or next((v for v in MODES if getattr(args,v)),None)
    if mode is None:
        print(json.dumps(dict(modes=list(MODES),dispatch=False,committed_memory_bytes=MEMORY,
            default_resource_policy=DEFAULT_RESOURCE_POLICY,resource_policies=RESOURCE_POLICIES,
            work_seconds=WORK_SECONDS,cleanup_seconds=60,original_inputs_leased=True,
            automatic_continuation=False,physical_qualification=False),indent=2));return 0
    if args.assembly_operation is None:parser.error('--assembly-operation required')
    kwargs=dict(mode=mode,assembly_operation=args.assembly_operation,frequency_hz=args.frequency_hz,
        native_operation=args.native_operation,numerical_operation=args.numerical_operation,
        expected_ac_operation=args.expected_ac_operation,paired_library=args.paired_library)
    kwargs['frequency_storage_policy']=args.frequency_storage_policy
    kwargs['resource_policy']=args.resource_policy
    if args.prepare_mode:
        result,_=prepare_request(**kwargs)
        if mode=='frequency':
            metadata=owner._read(args.assembly_operation/'outputs/assembly-metadata.json')
            ancestor=args.out or args.assembly_operation
            while not ancestor.exists():ancestor=ancestor.parent
            result['prospective_band_disk']=band_disk_plan(metadata,free_disk_bytes=shutil.disk_usage(ancestor).free,
                frequency_storage_policy=args.frequency_storage_policy)
            result['prospective_band_disk']['storage_volume']=str(ancestor.resolve().anchor)
            result['prospective_band_disk']['other_active_reservations_must_be_added_before_dispatch']=True
    else:
        if any(v is None for v in (args.out,args.source_root,args.python_executable)):
            parser.error('--out, --source-root and --python-executable required for explicit execution')
        result=run_stage(**kwargs,out=args.out,source_root=args.source_root,python_executable=args.python_executable)
    print(json.dumps(result,indent=2));return int(result.get('failure') is not None)


if __name__=='__main__':raise SystemExit(main())
