"""Prepared read-only observations of unchanged paired conforming states.

Copy and validate the complete original high/low state once. Each observation
then gathers ONLY columns actually present in its sparse row, preserving sorted
global column order and the existing compensated sparse arithmetic. Electric
quadrature, mixed H and independent Stokes H have separate entrypoints: asking
for H never computes an unused electric field. No matrix, source, solve or gate
changes. Original-equation checks remain the caller's independent authority.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .maxwell_solve import project_twofold
from .charge_correction60 import paired_product


def _bytes(value, seen=None):
    if seen is None: seen=set()
    if id(value) in seen:return 0
    seen.add(id(value))
    if isinstance(value,np.ndarray):return value.nbytes
    if sparse.issparse(value):return sum(_bytes(getattr(value,k),seen) for k in ('data','indices','indptr'))
    if isinstance(value,dict):return sum(_bytes(v,seen) for v in value.values())
    if isinstance(value,(list,tuple)):return sum(_bytes(v,seen) for v in value)
    if hasattr(value,'__dict__'):return _bytes(vars(value),seen)
    return 0


def _finite(value,checkpoint):
    width=int(np.prod(value.shape[1:]));step=max(1,131072//max(width,1))
    for first in range(0,len(value),step):
        if checkpoint:checkpoint()
        if not np.isfinite(value[first:first+step]).all():raise ValueError('Finite original arrays required')


class PreparedFields:
    """Owned frozen state/geometry observations, under an aggregate byte budget."""
    def __init__(self,mixed,high,low,*,memory_budget_bytes,checkpoint=None):
        mesh=mixed.electric_system;nt=len(mesh.tetrahedra);ne=mixed.electric_size
        if (not isinstance(high,np.ndarray) or high.dtype!=np.complex128 or high.ndim!=2
                or not isinstance(low,np.ndarray) or low.dtype!=np.complex128 or low.shape!=high.shape
                or not 1<=high.shape[1]<=8 or high.shape[0]!=mixed.operator.shape[0]
                or high.shape[0]!=ne+3*nt or not 1<=nt<=300000 or len(mesh.edges)>500000):
            raise ValueError('Complete bounded original mixed complex128 high/low states required')
        arrays=dict(nodes=mesh.nodes_m,tets=mesh.tetrahedra,element_edges=mesh.element_edges,
            element_signs=mesh.element_signs,free_edges=mesh.free_edges,mu=mesh.mu_H_m,
            area=mixed.area_vectors_m2,volumes=mixed.volumes_m3)
        if any(not isinstance(v,np.ndarray) or v.dtype.kind not in 'fiu' for v in arrays.values()):
            raise ValueError('Original real/integer numerical mesh arrays required')
        resident=_bytes(mixed)+high.nbytes+low.nbytes
        owned=sum(v.nbytes for v in arrays.values())+high.nbytes+low.nbytes+len(mesh.edges)*8
        estimate=resident+owned+64*2**20
        if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:
            raise MemoryError('Prepared paired state/mesh copies exceed aggregate byte admission')
        for value in (*arrays.values(),high,low):_finite(value,checkpoint)
        if checkpoint:checkpoint()
        self._data={k:np.array(v,copy=True) for k,v in arrays.items()}
        self._high=np.array(high,copy=True);self._low=np.array(low,copy=True)
        self._lookup=np.full(len(mesh.edges),-1,dtype=np.int64)
        self._lookup[self._data['free_edges']]=np.arange(ne)
        for value in (*self._data.values(),self._high,self._low,self._lookup):value.flags.writeable=False
        self._nt=nt;self._ne=ne;self._sources=high.shape[1];self._omega=float(mesh.omega_rad_s)
        self._budget=memory_budget_bytes;self._baseline=resident+owned
        self._checkpoint=checkpoint
        self.metadata=dict(schema='metahz.prepared-conforming-fields/1',
            estimated_preparation_bytes=estimate,owned_copy_bytes=owned,
            original_pair_components=['high','low'],all_source_columns=self._sources,
            state_recombined_before_projection=False,global_column_order_preserved=True,
            original_operator_or_source_changed=False,original_residual_not_inferred=True,
            native_execution=False,physical_qualification=False)

    def _admit(self,ids,*,samples=None):
        if (not isinstance(ids,np.ndarray) or ids.dtype.kind not in 'iu' or ids.ndim!=1
                or not 1<=len(ids)<=16384):raise ValueError('Bounded original element roster required')
        count=len(ids) if samples is None else samples
        # Original retained inputs + frozen copies + all observation arrays and
        # compact paired products. Complete bank scans/copies are not repeated.
        extra=64*2**20+count*(18*256+self._sources*16*64)
        if self._baseline+extra>self._budget:raise MemoryError('Prepared observation workspace exceeds aggregate budget')
        if self._checkpoint:self._checkpoint()
        if np.any(ids<0) or np.any(ids>=self._nt):raise ValueError('Original element ID outside mesh')
        return self._budget-self._baseline

    def _compact(self,rows,columns,values,shape_rows):
        keep=columns>=0
        columns=columns[keep];rows=rows[keep];values=values[keep]
        used,inverse=np.unique(columns,return_inverse=True)
        # np.unique is sorted by original global column, so compressed CSR
        # preserves each original sparse row's term/summation order exactly.
        matrix=sparse.coo_matrix((values,(rows,inverse)),shape=(shape_rows,len(used))).tocsr()
        matrix.sum_duplicates();matrix.eliminate_zeros();matrix.sort_indices()
        return matrix,self._high[used],self._low[used]

    def electric(self,element_ids,barycentric):
        """Affine electric values at exact original barycentric coordinates."""
        ids=element_ids;self._admit(ids)
        if (not isinstance(barycentric,np.ndarray) or barycentric.dtype!=np.float64
                or barycentric.shape!=(len(ids),4)):
            raise ValueError('One original float64 barycentric row per electric sample required')
        _finite(barycentric,self._checkpoint)
        if (np.max(abs(barycentric.sum(axis=1)-1))>1e-12 or np.any(barycentric < -1e-12)
                or np.any(barycentric > 1+1e-12)):raise ValueError('Electric sample outside its tetrahedron')
        v=self._data['nodes'][self._data['tets'][ids]]
        jacobian=np.swapaxes(v[:,1:]-v[:,:1],1,2)
        gradient=np.empty((len(ids),4,3));gradient[:,1:]=np.linalg.inv(jacobian)
        gradient[:,0]=-gradient[:,1:].sum(axis=1)
        local=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]]);i,j=local.T
        basis=barycentric[:,i,None]*gradient[:,j]-barycentric[:,j,None]*gradient[:,i]
        values=(np.swapaxes(basis,1,2)*self._data['element_signs'][ids,None,:]).ravel().astype(complex)
        columns=np.tile(self._lookup[self._data['element_edges'][ids]],(1,3)).ravel()
        rows=np.repeat(np.arange(3*len(ids)),6)
        operator,hi,lo=self._compact(rows,columns,values,3*len(ids))
        return project_twofold(operator,hi,lo,checkpoint=self._checkpoint).reshape(len(ids),3,self._sources)

    def magnetic(self,element_ids):
        """Mixed auxiliary H and independent paired-incidence Stokes H; no E."""
        ids=element_ids;available=self._admit(ids);count=len(ids)
        geometric=1j*np.swapaxes(self._data['area'][ids],1,2)/(self._omega*self._data['volumes'][ids,None,None])
        rows=np.repeat(np.arange(3*count),3)
        columns=(self._ne+np.broadcast_to(3*ids[:,None,None]+np.arange(3),(count,3,3))).ravel()
        operator,hi,lo=self._compact(rows,columns,geometric.ravel(),3*count)
        auxiliary=project_twofold(operator,hi,lo,checkpoint=self._checkpoint).reshape(count,3,self._sources)
        # Independent Stokes construction starts at original stored vertices,
        # not the mixed face metric. Integer circulation precedes geometry.
        local=np.array([[0,3,1],[0,4,2],[1,5,2]])
        columns=self._lookup[self._data['element_edges'][ids][:,local]].ravel()
        values=(self._data['element_signs'][ids][:,local]*np.array([1.,1.,-1.])).ravel().astype(complex)
        incidence,hi,lo=self._compact(rows,columns,values,3*count)
        v=self._data['nodes'][self._data['tets'][ids]];d=v[:,1:]-v[:,:1]
        area=np.stack((np.cross(d[:,0],d[:,1]),np.cross(d[:,0],d[:,2]),np.cross(d[:,1],d[:,2])),axis=1)/2
        geometric=1j*np.linalg.inv(area)/(self._omega*self._data['mu'][ids,None,None])
        columns=np.broadcast_to(3*np.arange(count)[:,None,None]+np.arange(3),geometric.shape).ravel()
        mapping=sparse.coo_matrix((geometric.ravel(),(rows,columns)),shape=(3*count,3*count)).tocsr()
        mapping.eliminate_zeros();mapping.sort_indices()
        stokes=np.empty((3*count,self._sources),complex)
        for first in range(0,self._sources,4):
            end=min(first+4,self._sources)
            fh,fl=paired_product(incidence,hi[:,first:end],lo[:,first:end],
                memory_budget_bytes=available,checkpoint=self._checkpoint)
            stokes[:,first:end]=project_twofold(mapping,fh,fl,checkpoint=self._checkpoint)
        return dict(H_RMS_A_m=auxiliary,Stokes_H_RMS_A_m=stokes.reshape(count,3,self._sources),
            unused_electric_field_computed=False,physical_qualification=False)
