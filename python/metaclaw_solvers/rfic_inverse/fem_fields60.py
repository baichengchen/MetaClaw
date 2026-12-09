"""Compensated projection of original high/low conforming Maxwell states.

Both state arrays are consumed by the existing error-compensated projector.
Final field values are rounded complex128 observations, not recombined states
used as an original-equation authority. Full-block high/low Green updates remain
outside this module. No native dispatch or physical qualification is added.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .fem_maxwell60 import MAXIMUM_SOURCES, _real_array
from .maxwell_solve import project_twofold
from .charge_correction60 import paired_product


def field_projectors(system,element_ids,barycentric,*,checkpoint=None,include_magnetic=True):
    if type(include_magnetic) is not bool:raise ValueError('Explicit magnetic projector selection required')
    ids=np.asarray(element_ids)
    lam=_real_array(barycentric,'barycentric')
    if (ids.ndim!=1 or ids.dtype.kind not in 'iu' or not 1<=len(ids)<=65536
            or lam.shape!=(len(ids),4) or np.any(ids<0) or np.any(ids>=len(system.elements))):
        raise ValueError('Bounded matching tetrahedron/sample roster required')
    if (np.max(abs(lam.sum(axis=1)-1),initial=0)>1e-12
            or np.any(lam < -1e-12) or np.any(lam > 1+1e-12)):
        raise ValueError('Barycentric samples must be inside their tetrahedra')
    if checkpoint is not None:checkpoint()
    lookup=np.full(len(system.edges),-1,dtype=np.int64)
    lookup[system.free_edges]=np.arange(len(system.free_edges))
    vertices=system.nodes_m[system.tetrahedra[ids]]
    jacobian=np.swapaxes(vertices[:,1:]-vertices[:,:1],1,2)
    gradients=np.empty((len(ids),4,3))
    gradients[:,1:]=np.linalg.inv(jacobian)
    gradients[:,0]=-gradients[:,1:].sum(axis=1)
    local=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
    i,j=local.T
    basis=lam[:,i,None]*gradients[:,j]-lam[:,j,None]*gradients[:,i]
    signs=system.element_signs[ids]
    electric=(np.swapaxes(basis,1,2)*signs[:,None,:]).ravel()
    magnetic=None
    if include_magnetic:
        curls=2*np.cross(gradients[:,i],gradients[:,j])
        magnetic=(-np.swapaxes(curls,1,2)*signs[:,None,:]
            /(1j*system.omega_rad_s*system.mu_H_m[ids,None,None])).ravel()
    columns=np.tile(lookup[system.element_edges[ids]],(1,3)).ravel()
    rows=np.repeat(np.arange(3*len(ids)),6)
    admitted=columns>=0
    rows=rows[admitted];columns=columns[admitted]
    electric=electric[admitted]
    if magnetic is not None:magnetic=magnetic[admitted]
    if not np.isfinite(electric).all() or magnetic is not None and not np.isfinite(magnetic).all():
        raise ValueError('Nonfinite affine field projector')
    if checkpoint is not None:checkpoint()
    shape=(3*len(ids),len(system.free_edges))
    def csr(values):
        result=sparse.coo_matrix((values,(rows,columns)),shape=shape,dtype=complex).tocsr()
        result.sum_duplicates();result.eliminate_zeros();result.sort_indices()
        return result
    return csr(electric),csr(magnetic) if magnetic is not None else None


def _states(high,low,n,memory_budget_bytes):
    if type(memory_budget_bytes) is not int or memory_budget_bytes<=0:
        raise ValueError('Explicit observation memory budget required')
    if low is None:raise ValueError('Both retained high and low components are required')
    high=np.asarray(high,dtype=complex);low=np.asarray(low,dtype=complex)
    if (high.ndim!=2 or high.shape[0]!=n or not 1<=high.shape[1]<=MAXIMUM_SOURCES
            or low.shape!=high.shape or not np.isfinite(high).all() or not np.isfinite(low).all()):
        raise ValueError('Matching finite original high/low state arrays required')
    if high.nbytes+low.nbytes>memory_budget_bytes:
        raise MemoryError('Original pair exceeds explicit observation memory budget')
    return high,low


def project_magnetic_stokes_twofold(system,high,low,element_ids,*,memory_budget_bytes,checkpoint=None):
    """Recover constant affine-element H from exact signed face circulations.

    Stokes' theorem factors the lowest-order Nedelec curl into integer edge/face
    incidence followed by a geometric map. Applying incidence first preserves
    cancellation of large gradient fields before rounded geometric coefficients
    enter. This is an observation of the same state, not a modified Maxwell solve.
    """
    high,low=_states(high,low,len(system.free_edges),memory_budget_bytes)
    ids=np.asarray(element_ids)
    if (ids.ndim!=1 or ids.dtype.kind not in 'iu' or not 1<=len(ids)<=65536
            or np.any(ids<0) or np.any(ids>=len(system.elements))):
        raise ValueError('Bounded affine tetrahedron roster required')
    count=len(ids)
    estimate=high.nbytes+low.nbytes+count*(18*256+3*high.shape[1]*16*16)+len(system.edges)*8
    if estimate>memory_budget_bytes:raise MemoryError('Stokes field workspace estimate exceeds budget')
    if checkpoint is not None:checkpoint()
    lookup=np.full(len(system.edges),-1,dtype=np.int64)
    lookup[system.free_edges]=np.arange(len(system.free_edges))
    # Positive local face paths 0->1->2->0, 0->1->3->0, 0->2->3->0.
    local_edges=np.array([[0,3,1],[0,4,2],[1,5,2]])
    orientation=np.array([1.,1.,-1.])
    columns=lookup[system.element_edges[ids][:,local_edges]].ravel()
    values=(system.element_signs[ids][:,local_edges]*orientation).ravel()
    rows=np.repeat(np.arange(3*count),3);keep=columns>=0
    incidence=sparse.coo_matrix((values[keep].astype(complex),(rows[keep],columns[keep])),
        shape=(3*count,len(system.free_edges))).tocsr()
    incidence.sort_indices()
    vertices=system.nodes_m[system.tetrahedra[ids]]
    displacement=vertices[:,1:]-vertices[:,:1]
    area=np.stack((np.cross(displacement[:,0],displacement[:,1]),
        np.cross(displacement[:,0],displacement[:,2]),
        np.cross(displacement[:,1],displacement[:,2])),axis=1)/2
    try:
        # area @ curl(E) = signed circulation; H = -curl(E)/(j omega mu).
        geometric=1j*np.linalg.inv(area)/(system.omega_rad_s*system.mu_H_m[ids,None,None])
    except np.linalg.LinAlgError as exc:
        raise ValueError('Degenerate affine face geometry') from exc
    if not np.isfinite(geometric).all():raise ValueError('Nonfinite Stokes geometric map')
    row_map=np.repeat(np.arange(3*count),3)
    col_map=np.broadcast_to((3*np.arange(count))[:,None,None]+np.arange(3),geometric.shape).ravel()
    mapping=sparse.coo_matrix((geometric.ravel(),(row_map,col_map)),shape=(3*count,3*count)).tocsr()
    mapping.eliminate_zeros();mapping.sort_indices()
    result=np.empty((3*count,high.shape[1]),complex)
    # The existing paired sparse-product contract handles at most four columns.
    # Preserve the public eight-source field contract with independent chunks.
    for first in range(0,high.shape[1],4):
        end=min(first+4,high.shape[1])
        face_hi,face_lo=paired_product(incidence,high[:,first:end],low[:,first:end],
            memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
        result[:,first:end]=project_twofold(mapping,face_hi,face_lo,checkpoint=checkpoint)
    return result.reshape(count,3,-1)


def project_fields_twofold(system,high,low,element_ids,barycentric,*,memory_budget_bytes,checkpoint=None):
    high,low=_states(high,low,len(system.free_edges),memory_budget_bytes)
    samples=len(element_ids)
    # Includes vector projector entries with Python construction object overhead,
    # both outputs and compensated-product temporaries. This is an estimate;
    # callers still own process containment for large retained readbacks.
    estimate=high.nbytes+low.nbytes+samples*(3*6*256+3*high.shape[1]*16*12)+len(system.edges)*8
    if estimate>memory_budget_bytes:raise MemoryError('Field projection workspace estimate exceeds budget')
    e,_=field_projectors(system,element_ids,barycentric,checkpoint=checkpoint,include_magnetic=False)
    electric=project_twofold(e,high,low,checkpoint=checkpoint).reshape(samples,3,-1)
    magnetic=project_magnetic_stokes_twofold(system,high,low,element_ids,
        memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
    return {'E_V_m':electric,'H_A_m':magnetic,'state_components_consumed':['high','low'],
        'state_recombined_before_projection':False,'output':'rounded complex128 observations',
        'estimated_workspace_bytes':estimate,'physical_qualification':False,
        'magnetic_representation':'paired_face_circulation_then_affine_Stokes',
        'continuous_material_interface_field_qualified':False,'native_execution':False}


def project_ports_twofold(port_loads,high,low,*,memory_budget_bytes,checkpoint=None):
    raw=sparse.csr_matrix(port_loads)
    if np.iscomplexobj(raw.data) and np.any(raw.data.imag!=0):
        raise ValueError('Physical sheet load coefficients must be real')
    loads=raw.astype(complex)
    if (not 1<=loads.shape[1]<=MAXIMUM_SOURCES or not np.isfinite(loads.data).all()
            or np.any(np.asarray(abs(loads).sum(axis=0)).ravel()==0)):
        raise ValueError('Nonzero finite physical sheet columns required')
    high,low=_states(high,low,loads.shape[0],memory_budget_bytes)
    estimate=high.nbytes+low.nbytes+loads.data.nbytes*8+64*1024
    if estimate>memory_budget_bytes:raise MemoryError('Port projection workspace estimate exceeds budget')
    voltage=project_twofold((-loads.T).tocsr(),high,low,checkpoint=checkpoint)
    return {'voltage_V':voltage,'state_components_consumed':['high','low'],
        'state_recombined_before_projection':False,'output':'rounded complex128 observations',
        'estimated_workspace_bytes':estimate,'physical_qualification':False,'native_execution':False}
