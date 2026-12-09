"""Explicitly bounded array/chunk assembly for supplied conforming tetrahedra.

This is a separate path from the frozen 4096-element reference. An AssemblyPolicy
is a source workspace/deadline contract, not permission to generate a mesh,
launch a native solve, or admit canonical RFIC geometry.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time

import numpy as np
from scipy import sparse

from .fem_maxwell60 import (LOCAL_EDGES, LOCAL_FACES, MeshSystem, _coefficient,
    _integer_array, _positive, _real_array, tetrahedron)


@dataclass(frozen=True)
class AssemblyPolicy:
    maximum_tetrahedra: int
    maximum_nodes: int
    maximum_edges: int
    memory_budget_bytes: int
    timeout_seconds: float
    chunk_tetrahedra: int = 256

    def __post_init__(self):
        limits={'maximum_tetrahedra':200000,'maximum_nodes':300000,
                'maximum_edges':300000,'chunk_tetrahedra':4096}
        for name, ceiling in limits.items():
            value=getattr(self,name)
            if type(value) is not int or not 1<=value<=ceiling:
                raise ValueError(f'Explicit {name} must be positive and at most {ceiling}')
        if type(self.memory_budget_bytes) is not int or self.memory_budget_bytes<=0:
            raise ValueError('Explicit assembly memory budget required')
        _positive(self.timeout_seconds,'timeout_seconds')


@dataclass(frozen=True)
class RefinedAssemblyPolicy(AssemblyPolicy):
    """Explicit mesh-refinement ceiling, separate from the original policy.

    This changes only admitted input counts. The same full consistent matrices,
    workspace estimate, cancellation checks and chunked algorithm are used.
    A prospective caller-owned process/time/storage allocation remains required.
    """
    def __post_init__(self):
        limits={'maximum_tetrahedra':300000,'maximum_nodes':500000,
                'maximum_edges':500000,'chunk_tetrahedra':4096}
        for name,ceiling in limits.items():
            value=getattr(self,name)
            if type(value) is not int or not 1<=value<=ceiling:
                raise ValueError(f'Explicit refined {name} must be positive and at most {ceiling}')
        if type(self.memory_budget_bytes) is not int or self.memory_budget_bytes<=0:
            raise ValueError('Explicit refined assembly memory budget required')
        _positive(self.timeout_seconds,'timeout_seconds')


@dataclass(frozen=True)
class FullS1AssemblyPolicy(AssemblyPolicy):
    """Closed full-layout first-order workspace, without scientific admission.

    Input counts match the separately bound S1 mesh family. This is not a
    claim of spatial convergence or permission to use an old control budget.
    The existing full consistent coefficient algorithm is unchanged.
    """
    def __post_init__(self):
        limits={'maximum_tetrahedra':1300000,'maximum_nodes':230000,
                'maximum_edges':2000000,'chunk_tetrahedra':4096}
        for name,ceiling in limits.items():
            value=getattr(self,name)
            if type(value) is not int or not 1<=value<=ceiling:
                raise ValueError(f'Explicit full-S1 {name} must be positive and at most {ceiling}')
        if type(self.memory_budget_bytes) is not int or not 0<self.memory_budget_bytes<=32*2**30:
            raise ValueError('Explicit full-S1 assembly budget at most32GiB required')
        _positive(self.timeout_seconds,'timeout_seconds')
        if self.timeout_seconds>1800:
            raise ValueError('Explicit full-S1 assembly deadline at most1800seconds required')


def workspace_plan(tetrahedra_count, node_count, policy):
    if not isinstance(policy,AssemblyPolicy):raise ValueError('Explicit AssemblyPolicy required')
    if (type(tetrahedra_count) is not int or type(node_count) is not int
            or not 1<=tetrahedra_count<=policy.maximum_tetrahedra
            or not 4<=node_count<=policy.maximum_nodes):
        raise ValueError('Input count exceeds explicit assembly policy')
    n=tetrahedra_count;chunk=min(n,policy.chunk_tetrahedra)
    # Worst-case local entries before compression; no per-entry Python objects.
    # Includes COO coordinates, three real coefficient arrays, all output CSRs,
    # sparse combination temporaries, edge/face sorting, input copies and reserve.
    entries=36*n
    items={
        'coo_row_column_and_three_values_bytes':entries*(2*8+3*8),
        'final_three_real_and_one_complex_CSR_upper_bytes':entries*(3*16+24)+8*4*(6*n+1),
        'sparse_combination_and_compression_reserve_bytes':entries*64,
        'edge_face_topology_and_sorting_reserve_bytes':n*2048+node_count*64,
        'element_batch_reserve_bytes':chunk*8192,
        'fixed_library_and_allocator_reserve_bytes':64*1024**2,
    }
    estimated=sum(items.values())
    return {'items':items,'estimated_workspace_bytes':estimated,
        'memory_budget_bytes':policy.memory_budget_bytes,
        'admitted':estimated<=policy.memory_budget_bytes,
        'factorization_included':False,'python_element_object_lists_used':False}


class _Elements:
    """Compute occasional local element readbacks lazily; store no local objects."""
    def __init__(self,nodes,cells):self.nodes,self.cells=nodes,cells
    def __len__(self):return len(self.cells)
    def __getitem__(self,index):
        if not isinstance(index,(int,np.integer)) or not 0<=index<len(self.cells):raise IndexError(index)
        return tetrahedron(self.nodes[self.cells[index]])


class _Faces:
    """Compact sorted triangle -> one/two owners index, compatible with source API."""
    dtype=np.dtype([('a',np.int64),('b',np.int64),('c',np.int64)])
    def __init__(self,faces,first,last,counts):
        self.faces,self.first,self.last,self.counts=faces,first,last,counts
        self.keys=faces.view(self.dtype).reshape(-1)
    def __len__(self):return len(self.faces)
    def __iter__(self):return (tuple(row) for row in self.faces)
    def items(self):
        """Lazy exact mapping view for geometry/contact boundary consumers."""
        for face,first,last,count in zip(self.faces,self.first,self.last,self.counts):
            yield tuple(face),[int(first)] if count==1 else [int(first),int(last)]
    def _find(self,key):
        if len(key)!=3:return None
        value=np.array([tuple(key)],dtype=self.dtype)
        index=int(np.searchsorted(self.keys,value)[0])
        return index if index<len(self.faces) and tuple(self.faces[index])==tuple(key) else None
    def __contains__(self,key):return self._find(key) is not None
    def __getitem__(self,key):
        index=self._find(key)
        if index is None:raise KeyError(key)
        return [int(self.first[index])] if self.counts[index]==1 else [int(self.first[index]),int(self.last[index])]


def _batch_integrals(vertices):
    jacobian=np.swapaxes(vertices[:,1:]-vertices[:,:1],1,2)
    scale=np.linalg.norm(jacobian,axis=1).max(axis=1)
    if np.any(scale<=0) or not np.isfinite(scale).all():raise ValueError('Degenerate tetrahedron')
    determinant=np.linalg.det(jacobian/scale[:,None,None])
    if np.any(abs(determinant)<1e-12) or not np.isfinite(determinant).all():
        raise ValueError('Degenerate or unadmitted near-flat tetrahedron')
    gradients=np.empty((len(vertices),4,3))
    gradients[:,1:]=np.linalg.inv(jacobian)
    gradients[:,0]=-gradients[:,1:].sum(axis=1)
    volume=abs(determinant)*scale**3/6
    i,j=np.asarray(LOCAL_EDGES).T
    curls=2*np.cross(gradients[:,i],gradients[:,j])
    moments=(np.ones((4,4))+np.eye(4))/20
    # Four full six-by-six moment/gradient contractions. No diagonal lumping.
    dot=lambda a,b:np.einsum('nic,njc->nij',a,b)
    mass=volume[:,None,None]*(
        moments[i[:,None],i[None,:]]*dot(gradients[:,j],gradients[:,j])
        -moments[i[:,None],j[None,:]]*dot(gradients[:,j],gradients[:,i])
        -moments[j[:,None],i[None,:]]*dot(gradients[:,i],gradients[:,j])
        +moments[j[:,None],j[None,:]]*dot(gradients[:,i],gradients[:,i]))
    curl=volume[:,None,None]*dot(curls,curls)
    if not np.isfinite(mass).all() or not np.isfinite(curl).all():
        raise ValueError('Nonfinite batched local Maxwell integrals')
    return mass,curl


def assemble_mesh_chunked(nodes_m,cells,*,frequency_hz,epsilon_F_m,mu_H_m,
                          conductivity_S_m,policy,loss_tangent=0.,pec_edges=(),
                          checkpoint=None,event_callback=None):
    """Return the source-compatible mesh system and explicit phase/workspace report.

    The caller owns process RSS/time containment for blocking NumPy/SciPy calls.
    No solve, factorization, new mesh or material geometry is produced here.
    """
    plan=workspace_plan(len(cells),len(nodes_m),policy)
    if not plan['admitted']:raise MemoryError('Explicit assembly workspace estimate exceeds budget')
    start=time.monotonic();events=[]
    def check():
        if checkpoint is not None:checkpoint()
        if time.monotonic()-start>policy.timeout_seconds:raise TimeoutError('Assembly deadline reached')
    def event(name,**data):
        check();record={'phase':name,'elapsed_seconds':time.monotonic()-start,**data}
        events.append(record)
        if event_callback is not None:event_callback(record)
    event('input_validation')
    nodes=_real_array(nodes_m,'nodes_m').copy()
    if nodes.shape!=(len(nodes_m),3):raise ValueError('Explicit xyz nodes required')
    tets=_integer_array(cells,'tetrahedra',columns=4)
    if np.any(tets<0) or np.any(tets>=len(nodes)):raise ValueError('Invalid tetrahedron node index')
    sorted_tets=np.sort(tets,axis=1)
    if (np.any(np.diff(sorted_tets,axis=1)==0) or len(np.unique(sorted_tets,axis=0))!=len(tets)
            or len(np.unique(nodes,axis=0))!=len(nodes) or len(np.unique(tets))!=len(nodes)):
        raise ValueError('Duplicate/unused node, repeated vertex or duplicate tetrahedron')
    del sorted_tets
    omega=2*math.pi*_positive(frequency_hz,'frequency_hz')
    eps=_coefficient(epsilon_F_m,len(tets),'epsilon_F_m',positive=True)
    mu=_coefficient(mu_H_m,len(tets),'mu_H_m',positive=True)
    sigma=_coefficient(conductivity_S_m,len(tets),'conductivity_S_m',positive=False)
    tangent=_coefficient(loss_tangent,len(tets),'loss_tangent',positive=False)
    sigma+=omega*eps*tangent
    if not math.isfinite(omega) or not np.isfinite(sigma).all():raise ValueError('Nonfinite material law')
    event('edge_topology')
    raw=tets[:,np.asarray(LOCAL_EDGES)]
    signs=np.where(raw[:,:,0]<raw[:,:,1],1.,-1.)
    edge_rows=np.sort(raw.reshape(-1,2),axis=1)
    edges,edge_inverse=np.unique(edge_rows,axis=0,return_inverse=True)
    del raw,edge_rows
    if len(edges)>policy.maximum_edges:raise MemoryError('Explicit global edge count cap exceeded')
    element_edges=edge_inverse.reshape(-1,6)
    event('face_topology',edges=len(edges))
    rows=np.sort(tets[:,np.asarray(LOCAL_FACES)].reshape(-1,3),axis=1)
    faces,inverse,counts=np.unique(rows,axis=0,return_inverse=True,return_counts=True)
    if np.any(counts>2):raise ValueError('Nonmanifold tetrahedral face')
    first=np.full(len(faces),len(tets),dtype=np.int64);last=np.full(len(faces),-1,dtype=np.int64)
    owners=np.repeat(np.arange(len(tets),dtype=np.int64),4)
    np.minimum.at(first,inverse,owners);np.maximum.at(last,inverse,owners)
    del rows,inverse,owners
    for begin in range(0,len(faces),policy.chunk_tetrahedra):
        check();ids=np.arange(begin,min(begin+policy.chunk_tetrahedra,len(faces)))
        ids=ids[counts[ids]==2]
        if not len(ids):continue
        face=faces[ids];points=nodes[face]
        normal=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
        opposite=[]
        for owner in (first[ids],last[ids]):
            cell=tets[owner]
            on_face=np.any(cell[:,:,None]==face[:,None,:],axis=2)
            vertex=cell[np.arange(len(cell)),np.argmax(~on_face,axis=1)]
            opposite.append(np.einsum('ij,ij->i',nodes[vertex]-points[:,0],normal))
        if np.any(opposite[0]*opposite[1]>=0):raise ValueError('Shared-face tetrahedra must lie on opposite sides')
    face_index=_Faces(faces,first,last,counts)
    pec=np.asarray(pec_edges)
    if pec.size==0:pec=np.empty((0,2),dtype=np.int64)
    pec=_integer_array(pec,'pec_edges',columns=2)
    edge_lookup={tuple(edge):number for number,edge in enumerate(edges)} if len(pec) else {}
    constrained=[]
    for edge in pec:
        key=tuple(sorted(edge))
        if key not in edge_lookup:raise ValueError('PEC edge absent')
        constrained.append(edge_lookup[key])
    if len(set(constrained))!=len(constrained):raise ValueError('Duplicate PEC edge')
    del edge_lookup
    free=np.setdiff1d(np.arange(len(edges)),np.asarray(constrained,dtype=np.int64),assume_unique=True)
    if not len(free):raise ValueError('No unconstrained Maxwell unknowns')
    event('element_integrals',free_edges=len(free),tetrahedra=len(tets))
    row_ids=np.repeat(element_edges,6,axis=1).ravel()
    col_ids=np.tile(element_edges,(1,6)).ravel()
    kval=np.empty((len(tets),6,6));evals=np.empty_like(kval);svals=np.empty_like(kval)
    for begin in range(0,len(tets),policy.chunk_tetrahedra):
        check();end=min(begin+policy.chunk_tetrahedra,len(tets))
        mass,curl=_batch_integrals(nodes[tets[begin:end]])
        orientation=signs[begin:end,:,None]*signs[begin:end,None,:]
        kval[begin:end]=curl/mu[begin:end,None,None]*orientation
        evals[begin:end]=mass*eps[begin:end,None,None]*orientation
        svals[begin:end]=mass*sigma[begin:end,None,None]*orientation
    event('sparse_compression')
    shape=(len(edges),len(edges))
    def compress(values):
        check()
        result=sparse.coo_matrix((values.ravel(),(row_ids,col_ids)),shape=shape).tocsr()[free][:,free].tocsr()
        result.sum_duplicates();result.eliminate_zeros();result.sort_indices()
        return result
    k=compress(kval);del kval
    e=compress(evals);del evals
    s=compress(svals);del svals,row_ids,col_ids
    a=(k-omega**2*e+1j*omega*s).astype(np.complex128).tocsr()
    a.sum_duplicates();a.eliminate_zeros();a.sort_indices()
    if not np.isfinite(a.data).all():raise ValueError('Nonfinite Maxwell operator')
    for array in (nodes,tets,edges,element_edges,signs,free,eps,mu,sigma,faces,first,last,counts):
        array.flags.writeable=False
    system=MeshSystem(nodes,tets,edges,element_edges,signs,free,omega,eps,mu,sigma,
        _Elements(nodes,tets),a,e,s,k,face_index)
    retained=sum(array.nbytes for array in (nodes,tets,edges,element_edges,signs,free,eps,mu,sigma,faces,first,last,counts))
    retained+=sum(matrix.data.nbytes+matrix.indices.nbytes+matrix.indptr.nbytes for matrix in (a,e,s,k))
    event('completed',operator_nonzeros=a.nnz,retained_array_bytes=retained)
    return system,{'schema':'metahz.source-tetrahedral-chunk-assembly/1',
        'policy':asdict(policy),'workspace_plan':plan,'phases':events,
        'elapsed_seconds':time.monotonic()-start,'retained_array_bytes':retained,
        'tetrahedra':len(tets),'nodes':len(nodes),'edges':len(edges),
        'native_Maxwell_executed':False,'physical_qualification':False}
