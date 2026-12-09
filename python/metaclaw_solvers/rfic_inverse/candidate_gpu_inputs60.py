"""Read-only GPU preparation from a clean assembly or exact frequency operation.

Only the exact degree/offset/scaling vectors are streamed here. Complete A/B/C
value readback remains attributed to the retained assembly producer, and fresh
GPU memory analysis remains a separate native operation.
"""
from contextlib import contextmanager
from pathlib import Path
import json
import struct
import zipfile

import numpy as np

from . import candidate_gpu_contract60 as contract

TRANSPORT = 'metahz.rfic60-candidate-maxwell-assembly-transport/1'


def _read(path,checkpoint):
    checkpoint();contract.regular(path,maximum=64*2**20)
    def invalid(_):raise ValueError('Finite original JSON required')
    return json.loads(Path(path).read_text(encoding='utf8'),parse_constant=invalid)


@contextmanager
def _member(root,metadata,bank,name,shape,checkpoint):
    path=root/(bank+'.npz');roster=metadata['array_rosters'][bank]
    contract.regular(path,maximum=metadata['bank_reservations'][bank]);checkpoint()
    want=dict(shape=list(shape),dtype='<i8',fortran=False)
    if roster.get(name)!=want:raise ValueError('Exact original integer-vector declaration required')
    with zipfile.ZipFile(path) as archive:
        infos=archive.infolist()
        if len(infos)!=len(roster) or {r.filename for r in infos}!={k+'.npy' for k in roster}:
            raise ValueError('Complete unique original bank roster required')
        info=archive.getinfo(name+'.npy')
        if info.compress_type!=zipfile.ZIP_STORED or info.flag_bits&1:
            raise ValueError('Original uncompressed numeric member required')
        with archive.open(info) as stream:
            version=np.lib.format.read_magic(stream)
            if version not in ((1,0),(2,0)):raise ValueError('Bounded original NPY1/2 required')
            got,order,dtype=(np.lib.format.read_array_header_1_0(stream) if version==(1,0)
                            else np.lib.format.read_array_header_2_0(stream))
            if got!=shape or order or dtype.str!='<i8' or stream.tell()+8*shape[0]!=info.file_size:
                raise ValueError('Original integer-vector header/extent differs')
            yield stream


def _chunks(stream,count,checkpoint):
    for first in range(0,count,65536):
        checkpoint();size=min(65536,count-first);raw=stream.read(size*8)
        if len(raw)!=size*8:raise ValueError('Truncated original integer vector')
        yield first,np.frombuffer(raw,dtype='<i8'),raw


def _closed_producer(operation,kind,checkpoint):
    if kind not in ('assembly','frequency'):
        raise ValueError('Explicit closed assembly or frequency producer required')
    closed=_read(operation/'completion.json',checkpoint)
    contract.exact(closed,status=kind+'_completed_clean',mode=kind,dispatched=True,
                   returncode=0,failure=None,physical_qualification=False)
    cleanup=closed.get('cleanup',{})
    if (cleanup.get('all_owned_processes_gone') is not True
            or cleanup.get('remaining_owned_pids')!=[]
            or any(cleanup.get(k) for k in ('error','close_error','cleanup_errors','input_lease_close_error'))):
        raise ValueError('Original producer kernel Job and input leases must be closed')
    packet=_read(operation/'inputs/mesh/inputs/prepared-cad.json',checkpoint)
    stage=_read(operation/'stage-result.json',checkpoint)
    contract.exact(stage,status=kind+'_completed',candidate_id=packet['candidate_id'],
                   source_member=packet['member'],native_calls=0,physical_qualification=False)
    metadata=_read(operation/'outputs/assembly-metadata.json',checkpoint)
    result=_read(operation/'outputs/assembly-result.json',checkpoint)
    if _read(operation/'assembly-result.json',checkpoint)!=result:
        raise ValueError('Original stage and retained transport receipts differ')
    return packet,metadata,result


def _same_bank(source,target,roster,maximum,checkpoint):
    """Compare every original typed member in bounded chunks, ignoring ZIP dates."""
    if not isinstance(roster,dict) or not 1<=len(roster)<=512:
        raise ValueError('Complete bounded original numeric bank roster required')
    with zipfile.ZipFile(source) as left,zipfile.ZipFile(target) as right:
        for archive in (left,right):
            infos=archive.infolist()
            if (len(infos)!=len(roster) or len({i.filename for i in infos})!=len(infos)
                    or {i.filename for i in infos}!={k+'.npy' for k in roster}
                    or sum(i.file_size for i in infos)>maximum):
                raise ValueError('Exact complete copied-bank member roster required')
        for name,declared in roster.items():
            checkpoint();pair=[]
            for archive in (left,right):
                info=archive.getinfo(name+'.npy')
                if info.compress_type!=zipfile.ZIP_STORED or info.flag_bits&1:
                    raise ValueError('Original uncompressed numeric member required')
                pair.append(info)
            with left.open(pair[0]) as a,right.open(pair[1]) as b:
                extents=[]
                for stream,info in zip((a,b),pair):
                    version=np.lib.format.read_magic(stream)
                    if version not in ((1,0),(2,0)):raise ValueError('Original bounded NPY1/2 required')
                    shape,order,dtype=(np.lib.format.read_array_header_1_0(stream) if version==(1,0)
                                      else np.lib.format.read_array_header_2_0(stream))
                    # The original producer preserves both C and Fortran
                    # storage. Compare the declared order exactly; payloads
                    # below stay in that original storage order, without casts.
                    if (dtype.hasobject or dtype.str not in ('|b1','<i4','<i8','<f8','<c16')
                            or not isinstance(declared,dict) or type(declared.get('fortran')) is not bool
                            or declared!=dict(shape=list(shape),dtype=dtype.str,fortran=order)):
                        raise ValueError('Copied-bank typed array header differs from original')
                    size=dtype.itemsize
                    for dimension in shape:
                        if type(dimension) is not int or dimension<0:raise ValueError('Bounded original array dimensions required')
                        size*=dimension
                        if size>maximum:raise MemoryError('Copied-bank array exceeds original finite reservation')
                    if stream.tell()+size!=info.file_size:raise ValueError('Exact original numeric member extent required')
                    extents.append(size)
                if extents[0]!=extents[1]:raise ValueError('Original and copied member extents differ')
                remaining=extents[0]
                while remaining:
                    checkpoint();count=min(remaining,2**20);x=a.read(count);y=b.read(count)
                    if len(x)!=count or len(y)!=count or x!=y:
                        raise ValueError('Copied frequency bank differs from original coefficients')
                    remaining-=count
                if a.read(1) or b.read(1):raise ValueError('Trailing copied-bank member bytes')


def _frequency_source(operation,packet,metadata,checkpoint):
    """Bind original banks by declared hardlink identity or complete typed copies."""
    from .candidate_maxwell_io60 import SHARED_FREQUENCY_BANKS
    from .immutable_inputs60 import ReadOnlyInputs
    allocation=_read(operation/'allocation.json',checkpoint)
    policy=allocation.get('frequency_storage_policy','hardlink')
    if policy not in ('hardlink','copy'):raise ValueError('Explicit known frequency storage policy required')
    contract.exact(allocation,mode='frequency',candidate_id=packet['candidate_id'],
                   member=packet['member'],frequency_hz=metadata['frequency_hz'],
                   native_dispatch=False,physical_qualification=False)
    if type(metadata['frequency_hz']) is not float or metadata['frequency_hz'] not in (58e9,59e9,60e9,61e9,62e9):
        raise ValueError('One exact frozen frequency sample required')
    base=Path(allocation['assembly_operation']).resolve()
    if base==operation:raise ValueError('Frequency producer must reference the original assembly')
    original,reference,result=_closed_producer(base,'assembly',checkpoint)
    if original!=packet or reference.get('shared_bank_files'):
        raise ValueError('Exact independently closed original source packet required')
    contract.exact(reference,schema=TRANSPORT,native_execution=False,native_factorization=False,
                   physical_qualification=False)
    contract.exact(result,schema=TRANSPORT,candidate_id=packet['candidate_id'],
                   conditional_member=packet['member'],all_original_arrays_reread_exactly=True,
                   sparse_patterns_and_values_reread_exactly=True,identity_metadata_reread_exactly=True,
                   scaled_APF_reread_exactly=True,mixed_local_reread_exactly=True,
                   native_execution=False,native_factorization=False,physical_qualification=False)
    old=dict(reference['bound']);new=dict(metadata['bound'])
    old.pop('frequency_hz',None);new.pop('frequency_hz',None)
    if old!=new:raise ValueError('Frequency producer changed original geometry/material/source metadata')
    shared=metadata.get('shared_bank_files')
    if policy=='hardlink' and (not isinstance(shared,dict) or set(shared)!=set(SHARED_FREQUENCY_BANKS)):
        raise ValueError('Complete exact unchanged frequency-bank roster required')
    if policy=='copy' and 'shared_bank_files' in metadata:
        raise ValueError('Copied banks must not claim inherited hardlink identities')
    paths=[];identities=[]
    for name in SHARED_FREQUENCY_BANKS:
        checkpoint();source=base/'outputs'/(name+'.npz');target=operation/'outputs'/(name+'.npz')
        if (metadata['array_rosters'][name]!=reference['array_rosters'][name]
                or metadata['bank_reservations'][name]!=reference['bank_reservations'][name]):
            raise ValueError('Frequency unchanged bank differs from the original closed producer')
        if policy=='hardlink':
            row=shared[name]
            if (not isinstance(row,dict) or set(row)!={'source','identity'}
                    or not isinstance(row['identity'],dict) or row['source']!=str(source)
                    or row['identity'].get('path')!=str(source)):
                raise ValueError('Original frequency hardlink identity required')
            identities.append(row['identity'])
        for path in (source,target):contract.regular(path,maximum=metadata['bank_reservations'][name])
        paths.extend((source,target))
    with ReadOnlyInputs(paths,maximum_bytes=sum(p.stat().st_size for p in paths),checkpoint=checkpoint) as lease:
        for index,name in enumerate(SHARED_FREQUENCY_BANKS):
            observed,linked=lease.rows[2*index:2*index+2]
            if policy=='hardlink':
                if observed!=identities[index] or {k:v for k,v in observed.items() if k!='path'}!={k:v for k,v in linked.items() if k!='path'}:
                    raise ValueError('Frequency bank is not the unchanged original hardlink identity')
            else:
                if all(observed[k]==linked[k] for k in ('volume_serial','file_index')):
                    raise ValueError('Explicit copied bank must have its own original file identity')
                _same_bank(paths[2*index],paths[2*index+1],metadata['array_rosters'][name],
                           metadata['bank_reservations'][name],checkpoint)
        lease.verify()
    return str(base)


def prepare_inputs(assembly_operation,executable,*,checkpoint):
    """Return actual binding and paths, never write, connect or dispatch."""
    if not callable(checkpoint):raise ValueError('Finite owned checkpoint required')
    operation=Path(assembly_operation).resolve();root=operation/'outputs'
    kind=_read(operation/'completion.json',checkpoint).get('mode')
    packet,metadata,result=_closed_producer(operation,kind,checkpoint)
    # Reconstruct the reviewed new source and its complete finite interfaces.
    from .candidate_stages60 import validate_cad_packet
    validate_cad_packet(packet,checkpoint=checkpoint)
    base=_frequency_source(operation,packet,metadata,checkpoint) if kind=='frequency' else str(operation)
    if kind=='assembly' and metadata.get('shared_bank_files'):
        raise ValueError('Original assembly must retain its own complete coefficient banks')
    contract.exact(metadata,schema=TRANSPORT,numerical_source_profile='s1_full_16plus1_v1',
        geometry_inherited_from_source_profile=False,native_execution=False,native_factorization=False,
        physical_qualification=False)
    contract.exact(result,schema=TRANSPORT,candidate_id=packet['candidate_id'],
        conditional_member=packet['member'],source_columns=17,physical_source_count=16,
        all_original_arrays_reread_exactly=True,sparse_patterns_and_values_reread_exactly=True,
        identity_metadata_reread_exactly=True,scaled_APF_reread_exactly=True,mixed_local_reread_exactly=True,
        geometry_inherited_from_source_profile=False,native_execution=False,native_factorization=False,
        physical_qualification=False)
    bound=metadata['bound']
    contract.exact(bound,candidate_id=packet['candidate_id'],conditional_member=packet['member'],
                   source_ids=list(contract.SOURCE_IDS))
    if len(bound['contact_ids'])!=26 or len(set(bound['contact_ids']))!=26:
        raise ValueError('All26 distinct original caps required')
    ne=contract.integer(metadata['electric_size'],'electric',1)
    mixed=contract.integer(metadata['mixed_size'],'mixed',1);nh=mixed-ne
    topology=metadata['array_rosters']['original_topology_materials']
    cells=topology['plan__auxiliary_sizes']['shape'][0]
    contract.integer(cells,'cells',1)
    if topology['geometry__tetrahedra']['shape']!=[cells,4]:
        raise ValueError('Actual original cells and mixed layout must agree')
    exponent=metadata['scaling']['local_face_exponent']
    if (type(exponent) is not int or not -500<=exponent<=500
            or metadata['scaling']['electric_exponent']!=-exponent):
        raise ValueError('Actual reciprocal original congruence exponents required')
    sidecar=root/'mixed-local.bin';contract.regular(sidecar,32+8*(cells+1))
    with _member(root,metadata,'original_topology_materials','auxiliary_offsets',(cells+1,),checkpoint) as original,sidecar.open('rb') as wire:
        if wire.read(32)!=struct.pack('<8sQQq',b'MCMLOC01',ne,cells+1,exponent):
            raise ValueError('Actual mixed-local header differs from original arrays')
        for _,values,raw in _chunks(original,cells+1,checkpoint):
            if wire.read(len(raw))!=raw:raise ValueError('Sidecar offsets differ from original offsets')
    counts={'3':0,'12':0}
    with _member(root,metadata,'original_topology_materials','plan__auxiliary_sizes',(cells,),checkpoint) as original:
        for _,values,_ in _chunks(original,cells,checkpoint):
            if np.any((values!=3)&(values!=12)):raise ValueError('Original cell degree unsupported')
            counts['3']+=int(np.count_nonzero(values==3));counts['12']+=int(np.count_nonzero(values==12))
    with _member(root,metadata,'congruence','row_exponents',(mixed,),checkpoint) as original:
        for first,values,_ in _chunks(original,mixed,checkpoint):
            split=max(0,min(len(values),ne-first))
            if np.any(values[:split]!=-exponent) or np.any(values[split:]!=exponent):
                raise ValueError('Every electric/auxiliary original scaling exponent required')
    nnz=sum(metadata['array_rosters'][name]['data']['shape'][0] for name in ('scaled_A','scaled_B','scaled_C'))
    for name,wanted in [('scaled_A',[mixed,mixed]),('scaled_B',[mixed,17]),('scaled_C',[16,mixed])]:
        if metadata['matrix_shapes'][name]!=wanted:raise ValueError('Complete original A/B/C dimensions required')
    n=mixed+17;f=metadata['frequency_hz'];apf=root/'apf/original.apf'
    contract.exact(result,original_unknowns=mixed,augmented_unknowns=n,frequency_hz=f)
    manifest=_read(root/'apf/manifest.json',checkpoint)
    contract.exact(manifest,schema='metahz.conforming-selected-apf/1',interior_unknowns=mixed,
        augmented_unknowns=n,selected_columns=17,actually_solved_source_columns=17,
        observed_physical_ports=16,D_exactly_zero=True,scaled_transport_only=True,
        source_binding_is_numerical_only=True,source_profile='s1_full_16plus1_v1',
        source_order=list(contract.SOURCE_IDS)+['actual_coherent'],
        response_rows=list(contract.SOURCE_IDS)+['zero_padding'])
    binding=dict(schema=contract.SCHEMA,candidate_id=packet['candidate_id'],conditional_member=packet['member'],
        frequency_hz=f,n=n,nnz=nnz,electric=ne,auxiliary=nh,cells=cells,source_columns=17,
        physical_source_count=16,source_ids=list(contract.SOURCE_IDS),cell_degree_counts=counts,
        auxiliary_exponent=exponent,numerical_source_profile='s1_full_16plus1_v1',
        apf_bytes=32+8*(n+1)+24*nnz+8*17,sidecar_bytes=32+8*(cells+1),vector_bytes=n*16,
        state_bytes=n*17*48,response_bytes=17*17*16,executable_bytes=contract.DRIVER_BYTES,
        assembly_complete=True,producer_array_readback_passed=True,producer_APF_readback_passed=True,
        producer_mixed_local_readback_passed=True,geometry_inherited=False,physical_qualification=False)
    contract.exact(manifest,input_bytes=binding['apf_bytes'])
    contract.admit_inputs(apf,sidecar,executable,binding,checkpoint=checkpoint)
    policy=('hardlink' if metadata.get('shared_bank_files') else 'copy') if kind=='frequency' else None
    return dict(binding=binding,assembly_operation=str(operation),producer_operation_kind=kind,
        reference_assembly_operation=base,frequency_storage_policy=policy,
        frequency_unchanged_banks_verified=kind=='frequency',frequency_shared_banks_verified=policy=='hardlink',apf=str(apf),sidecar=str(sidecar),
        executable=str(Path(executable).resolve()),original_degree_and_scaling_vectors_replayed=True,
        complete_coefficient_replay_by_this_reader=False,native_dispatch=False,physical_qualification=False)
