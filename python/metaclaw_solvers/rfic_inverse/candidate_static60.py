"""Create-only transport of a freshly rebound candidate's static equations.

This stage assembles conductivity equations; it never factors, solves, runs a
compact model, or inherits a historical bias point. The caller must own the
process, deadline, memory and output allocation. Every write is reserved first.
"""
from pathlib import Path
import json

import numpy as np

from . import conditional_dc60 as dc
from . import conditional_dc_io60 as transport


def _arrays(system, source_incidence):
    values={name:getattr(system,name) for name in transport._DENSE}
    for name in ('operator','interior_operator'):
        matrix=getattr(system,name)
        for part in ('data','indices','indptr'):
            values[name+'_'+part]=getattr(matrix,part)
        values[name+'_shape']=np.asarray(matrix.shape,dtype=np.int64)
    for i,triangles in enumerate(system.contact_triangles):
        values[f'contact_{i:03d}_triangles']=triangles
    values['source_incidence']=source_incidence
    return values


def _retain_bound(bound, directory, *, memory_budget_bytes, checkpoint, admit):
    """Internal serializer; public admission always calls assemble_candidate."""
    if not callable(checkpoint) or not callable(admit):
        raise ValueError('Owned checkpoint and explicit prewrite admission required')
    checkpoint()
    system=bound['system'];profile=bound['resource_profile']
    admission=dc.admission_for_profile(profile)
    arrays=_arrays(system,bound['source_incidence'])
    total=sum(a.nbytes for a in arrays.values())
    reservation=total+65536*len(arrays)
    if reservation>admission.max_retained_file_bytes:
        raise MemoryError('Static retained archive exceeds named family byte ceiling')
    # Assembly remains live while the reader restores a second complete bank.
    restore=2*total+64*2**20
    required=bound['estimated_combined_workspace_bytes']+restore
    if (type(memory_budget_bytes) is not int or
            not required<=memory_budget_bytes<=admission.max_combined_memory_bytes):
        raise MemoryError('Combined static assembly and independent transport readback admission')
    full=system.operator;interior=system.interior_operator
    report=dict(schema=transport.SCHEMA,candidate_id=bound['candidate_id'],
        conditional_member=bound['conditional_member'],resource_profile=profile,
        contact_ids=list(system.contact_ids),source_ids=list(bound['source_ids']),
        original_materials_and_caps_rebound=bound['original_materials_and_caps_rebound'],
        interior_count=system.interior_count,active_conducting_nodes=len(system.active_node_ids),
        cap_triangle_counts=[len(a) for a in system.contact_triangles],
        graph=dict(full_shape=list(full.shape),full_nnz=int(full.nnz),
            interior_shape=list(interior.shape),interior_nnz=int(interior.nnz)),
        original_mesh_counts=bound['mesh']['counts'],
        estimated_static_workspace_bytes=system.estimated_workspace_bytes,
        estimated_combined_workspace_bytes=bound['estimated_combined_workspace_bytes'],
        estimated_serialization_readback_peak_bytes=required,
        original_array_byte_count=total,
        array_roster={name:dict(shape=list(a.shape),dtype=str(a.dtype)) for name,a in arrays.items()},
        static_exterior=bound['static_exterior'],RF_exterior=bound['RF_exterior'],
        assembled=True,factorizations=0,solves=0,native_compact_runs=0,
        actual_candidate_DC=False,mesh_refinement_verified=False,
        physical_interface_qualified=False)
    # Validate declarations before creating even the first output file.
    transport._layout(report,profile)
    directory=Path(directory)
    if not directory.is_absolute() or not directory.parent.is_dir():
        raise ValueError('New absolute static output under an existing owned directory required')
    admit(reservation)
    directory.mkdir(exist_ok=False)
    archive=directory/'original-static-system.npz'
    with archive.open('xb') as stream:
        # Uncompressed storage makes the reservation independent of compression
        # workspace and ratio, while preserving original dtypes and both CSRs.
        np.savez(stream,**arrays)
    checkpoint()
    if archive.stat().st_size>reservation:
        raise MemoryError('Static archive exceeded admitted byte reservation')
    restored=transport.load_static_system(archive,report,profile=profile,
        memory_budget_bytes=memory_budget_bytes-bound['estimated_combined_workspace_bytes'],
        checkpoint=checkpoint)
    copies=_arrays(restored['system'],restored['source_incidence'])
    if copies.keys()!=arrays.keys():
        raise ValueError('Static transport changed the original array roster')
    for name,original in arrays.items():
        checkpoint();copy=copies[name]
        if copy.shape!=original.shape or copy.dtype!=original.dtype or not np.array_equal(copy,original):
            raise ValueError('Static transport changed original array '+name)
    report.update(all_serialized_arrays_reread_exactly=True,
        transport_relations_verified=restored['transport_relations_verified'],
        original_assembly_independently_recomputed=False,
        retained_archive_bytes=archive.stat().st_size)
    data=json.dumps(report,indent=2,allow_nan=False).encode('utf-8')
    admit(len(data))
    with (directory/'assembly-readback.json').open('xb') as stream:
        stream.write(data)
    checkpoint()
    return report


def assemble_and_retain(raw_arrays,cad,contract,descriptor,scene,directory,*,
                        profile,memory_budget_bytes,checkpoint,admit,pdk_root=None):
    """Reconstruct this candidate's geometry/material/caps and retain its CSR.

    A saved transport bank is assembly evidence only. Solving every terminal
    basis, checking original cell equations, and native coupled bias are later
    separately allocated stages. Unknown family/resource profiles are refused.
    """
    if not callable(checkpoint) or not callable(admit):
        raise ValueError('Owned checkpoint and prewrite admission required')
    bound=dc.assemble_candidate(raw_arrays,cad,contract,descriptor,scene,
        profile=profile,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint,pdk_root=pdk_root)
    return _retain_bound(bound,directory,memory_budget_bytes=memory_budget_bytes,
        checkpoint=checkpoint,admit=admit)
