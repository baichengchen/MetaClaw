"""Fresh candidate mesh adapter with original staged captures and no solve.

The native CAD model is recreated from the exact source contract inside the
new mesh allocation. Its own contributor proof precedes every mesh call. This
does not reuse a live model or inherit a prior candidate's mesh qualification.
"""
from pathlib import Path
import math
import zipfile

import numpy as np

from . import candidate_stages60 as stages
from . import conditional_cad60 as cad
from . import conditional_capture60 as capture
from . import conditional_mesh60 as mesh
from .conditional_interface60 import _exact

MESH_ALLOCATION=dict(stages.CAD_ALLOCATION,stage='mesh',wall_seconds=4800,cleanup_seconds=60,
    committed_memory_bytes=32*2**30,output_bytes=8*2**30,receipt_reserve_bytes=4*2**20,
    required_free_disk_bytes=12*2**30,native_fragment_calls=1,mesh_calls=3)
STATIC_ALLOCATION=dict(stages.CAD_ALLOCATION,stage='static',wall_seconds=1200,cleanup_seconds=30,
    committed_memory_bytes=24*2**30,output_bytes=4*2**30,receipt_reserve_bytes=4*2**20,
    required_free_disk_bytes=6*2**30,native_fragment_calls=0,mesh_calls=0,static_assemblies=1)
RAW_NAMES=frozenset(('nodes_um','node_tags','tetrahedra','tetrahedron_tags','cell_cad_volume_tags',
    'surface_triangles','surface_triangle_tags','surface_cad_tags'))


def load_raw_arrays(path,metadata,*,checkpoint):
    """Admit exact numeric headers before loading; geometry is checked later."""
    if not callable(checkpoint):raise ValueError('Owned mesh input checkpoint required')
    path=Path(path);roster=metadata.get('arrays')
    if type(roster) is not dict or set(roster)!=RAW_NAMES:
        raise ValueError('Complete original eight-array roster required')
    limits=mesh.policy_for_profile(mesh.ROUTING_PROFILE)
    counts=[]
    for name,width,key in (('nodes_um',3,'max_nodes'),('tetrahedra',4,'max_tetrahedra'),
                            ('surface_triangles',3,'max_surface_triangles')):
        shape=roster[name].get('shape')
        if (type(shape) is not list or len(shape)!=2 or shape[1]!=width or
                type(shape[0]) is not int or not 1<=shape[0]<=limits[key]):
            raise MemoryError('Original native shape outside named candidate profile')
        counts.append(shape[0])
    nn,nt,ns=counts
    expected={'nodes_um':([nn,3],'float64'),'node_tags':([nn],'int64'),
        'tetrahedra':([nt,4],'int64'),'tetrahedron_tags':([nt],'int64'),'cell_cad_volume_tags':([nt],'int32'),
        'surface_triangles':([ns,3],'int64'),'surface_triangle_tags':([ns],'int64'),'surface_cad_tags':([ns],'int32')}
    if any(roster[name]!={'shape':shape,'dtype':kind} for name,(shape,kind) in expected.items()):
        raise ValueError('Exact original mesh dtype/shape relations required')
    total=sum(math.prod(shape)*np.dtype(kind).itemsize for shape,kind in expected.values())
    if (not path.is_file() or metadata.get('file')!=path.name or metadata.get('bytes')!=path.stat().st_size or
            not 0<path.stat().st_size<=total+65536*len(expected)):
        raise MemoryError('Bounded exact original raw mesh archive required')
    with zipfile.ZipFile(path) as archive:
        infos=archive.infolist()
        if len(infos)!=8 or {r.filename for r in infos}!={name+'.npy' for name in expected}:
            raise ValueError('Exact raw mesh NPZ member roster required')
        for info in infos:
            checkpoint();shape,kind=expected[info.filename[:-4]]
            with archive.open(info) as stream:
                version=np.lib.format.read_magic(stream)
                if version not in ((1,0),(2,0)):raise ValueError('Explicit NPY1/2 mesh transport required')
                actual,fortran,dtype=(np.lib.format.read_array_header_1_0(stream) if version==(1,0)
                    else np.lib.format.read_array_header_2_0(stream))
                if (actual!=tuple(shape) or fortran or dtype!=np.dtype(kind) or
                        stream.tell()+math.prod(shape)*dtype.itemsize!=info.file_size):
                    raise ValueError('Original native mesh array header changed')
    checkpoint()
    with np.load(path,allow_pickle=False) as archive:arrays={name:archive[name] for name in expected}
    checkpoint();return arrays


def retain_arrays(path,arrays,*,checkpoint,admit):
    if type(arrays) is not dict or not arrays or any(not isinstance(a,np.ndarray) or a.dtype.hasobject for a in arrays.values()):
        raise ValueError('Complete explicit numeric native array bank required')
    reservation=sum(a.nbytes for a in arrays.values())+65536*len(arrays)
    admit(reservation)
    with Path(path).open('xb') as stream:np.savez(stream,**arrays)
    checkpoint()
    if Path(path).stat().st_size>reservation:
        raise MemoryError('Native array transport exceeded prospective reservation')
    return dict(file=Path(path).name,bytes=Path(path).stat().st_size,
        arrays={name:dict(shape=list(a.shape),dtype=str(a.dtype)) for name,a in arrays.items()})


def admit_cad_reference(packet,reference,census,*,checkpoint):
    stages.validate_cad_packet(packet,checkpoint=checkpoint)
    if not _exact(reference['inputs'],packet['cad_inputs']):
        raise ValueError('Original prepared candidate/CAD input binding required')
    replay=cad.validate_fragment_readback(reference['raw'],packet['contact_contract'],
        packet['descriptor'],packet['scene'],pdk_root=packet['pdk_root'],checkpoint=checkpoint)
    if not _exact(replay,reference['validation']):
        raise ValueError('Closed CAD reference must independently replay')
    if (census.get('status')!='native_cad_geometry_passed' or census.get('candidate_id')!=packet['candidate_id'] or
            sum(census['entity_counts'].values())!=reference['raw']['entity_count'] or
            census['entity_counts']['2']!=len(reference['raw']['surfaces']) or
            census['entity_counts']['3']!=len(reference['raw']['volumes'])):
        raise ValueError('Complete exact-candidate native CAD census required')
    return mesh.capture_policy_for_profile(mesh.ROUTING_PROFILE,cad_entity_counts=census['entity_counts'])


def execute_mesh(packet,reference,census,directory,*,checkpoint,admit,write_json,event=None):
    """Caller-owned native CAD replay, three mesh stages and exact raw retention."""
    if not all(callable(fn) for fn in (checkpoint,admit,write_json)):
        raise ValueError('Owned mesh checkpoint, prewrite and create-only writer required')
    admit_cad_reference(packet,reference,census,checkpoint=checkpoint)
    directory=Path(directory)
    if not directory.is_absolute() or not directory.is_dir():
        raise ValueError('Existing absolute owned mesh directory required')
    import gmsh
    identity=stages.admit_gmsh_identity(gmsh,packet['engine_identity'])
    initialized=False
    try:
        checkpoint();gmsh.initialize(['candidate-mesh','-nopopup'],readConfigFiles=False);initialized=True
        options={'General.NumThreads':MESH_ALLOCATION['cpu_threads'],'General.Terminal':1,
            'Geometry.OCCParallel':0,'Geometry.Tolerance':1e-8,'Geometry.ToleranceBoolean':0}
        for name,value in options.items():
            gmsh.option.setNumber(name,value)
            if gmsh.option.getNumber(name)!=value:raise ValueError('Pinned native option changed: '+name)
        gmsh.model.add(packet['candidate_id'])
        write_json('native-engine.json',dict(identity,options=options,identity_admitted_before_initialize=True))
        fresh=cad.build_fragments(gmsh.model,packet['contact_contract'],packet['descriptor'],packet['scene'],
            limits=packet['cad_inputs']['limits'],pdk_root=packet['pdk_root'],checkpoint=checkpoint,event=event,
            retain_raw=lambda raw:write_json('native-cad-readback.json',raw))
        # Require deterministic replay before using the separately admitted
        # original census for staged capture. No former native ready flag wins.
        if not _exact(fresh,reference):
            raise ValueError('Fresh CAD differs from the complete closed original geometry readback')
        entities=gmsh.model.getEntities();counts={str(d):sum(dim==d for dim,tag in entities) for d in range(4)}
        if counts!=census['entity_counts']:raise ValueError('Recreated CAD census changed')
        policies=mesh.capture_policy_for_profile(mesh.ROUTING_PROFILE,cad_entity_counts=counts)
        write_json('cad-result.json',fresh);write_json('cad-census.json',census)
        def native(dimension):
            p=policies[dimension]
            receipt=capture.capture_native_msh(gmsh,directory/f'native-dimension-{dimension}.msh',dimension,
                max_nodes=p['max_nodes'],max_elements=p['max_elements'],max_entities=p['max_entities'],
                max_bytes=p['ascii_reservation_bytes'],admit=admit,checkpoint=checkpoint,event=event)
            write_json(f'native-dimension-{dimension}-receipt.json',receipt)
        def partial(dimension,arrays):
            receipt=retain_arrays(directory/f'original-dimension-{dimension}-arrays.npz',arrays,
                checkpoint=checkpoint,admit=admit)
            write_json(f'original-dimension-{dimension}-arrays.json',receipt)
        def retain_raw(arrays):
            if set(arrays)!=RAW_NAMES:raise ValueError('Exact eight original native mesh arrays required')
            receipt=retain_arrays(directory/'original-mesh-arrays.npz',arrays,checkpoint=checkpoint,admit=admit)
            write_json('original-mesh-arrays.json',receipt)
        result=mesh.generate_mesh_staged(gmsh,fresh,packet['contact_contract'],packet['descriptor'],packet['scene'],
            policy=mesh.policy_for_profile(mesh.ROUTING_PROFILE),checkpoint=checkpoint,event=event,
            retain_phase=partial,retain_raw=retain_raw,retain_native=native,pdk_root=packet['pdk_root'])
        report={key:value for key,value in result.items() if key not in ('arrays','finite_face_arrays')}
        write_json('mesh-readback.json',report)
        return dict(status='native_mesh_geometry_passed',candidate_id=packet['candidate_id'],counts=result['counts'],
            source_member=packet['member'],mesh_profile=mesh.ROUTING_PROFILE,native_fragment_calls=1,mesh_calls=3,
            structural_mesh_checks_passed=True,raw_array_file='original-mesh-arrays.npz',
            physical_interface_qualified=False,mesh_refinement_verified=False,native_dc_calls=0,native_ac_calls=0)
    finally:
        if initialized:gmsh.finalize()
