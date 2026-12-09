"""Prepared paired local extraction and conservative polynomial norm bounds.

No solve or global assembly. The caller independently binds original mesh,
materials, caps, source roster and CSR. This module snapshots an already bound
global paired state; used-column projection preserves original row order.
"""
import math
import numpy as np
from scipy import sparse
from .charge_correction60 import paired_product
from .maxwell_solve import combine_twofold_states
from . import fem_nedelec2_polynomial60 as polynomial

BOUND_REVISION = 'complete-polynomial-triangle-bound-normal-IEEE/1'
ROUND_GUARD = 8192 * np.finfo(np.float64).eps


class PreparedLocalPairs:
    """One full/free lookup and owned high/low snapshot; no per-cell bank scan."""
    def __init__(self, extraction, free_electric, high, low, *, memory_budget_bytes):
        if (not sparse.isspmatrix_csr(extraction) or len(extraction.shape)!=2
                or any(not isinstance(v,(int,np.integer)) or not 1<=v<np.iinfo(np.intp).max for v in extraction.shape)
                or extraction.shape[0] % 20):
            raise ValueError('Canonical integer original local extraction dimensions required')
        # Inspect raw storage before nnz/canonical-format helpers, which may
        # dereference malformed pointers or scan a full bank before admission.
        if (any(not isinstance(a,np.ndarray) or a.ndim!=1 for a in (extraction.data,extraction.indices,extraction.indptr))
                or extraction.data.dtype!=np.int64
                or extraction.indices.dtype not in (np.dtype('int32'),np.dtype('int64'))
                or extraction.indptr.dtype!=extraction.indices.dtype
                or len(extraction.indptr)!=extraction.shape[0]+1
                or not extraction.shape[0]<=len(extraction.data)<=2*extraction.shape[0]
                or len(extraction.indices)!=len(extraction.data)
                or extraction.shape[1]-1>np.iinfo(extraction.indices.dtype).max):
            raise ValueError('Original extraction index storage is inconsistent')
        nt = extraction.shape[0] // 20
        if (not isinstance(free_electric, np.ndarray) or free_electric.dtype not in (np.dtype('int32'),np.dtype('int64'))
                or free_electric.ndim != 1 or not 1 <= len(free_electric) <= extraction.shape[1]):
            raise ValueError('Explicit bounded original free-electric roster required')
        ne = len(free_electric)
        if (not isinstance(high, np.ndarray) or high.dtype != np.complex128 or high.ndim != 2
                or high.shape[0] != ne + 12*nt or not 1 <= high.shape[1] <= 17
                or not isinstance(low, np.ndarray) or low.dtype != np.complex128 or low.shape != high.shape):
            raise ValueError('Complete original mixed high/low pair required')
        arrays = extraction.data.nbytes+extraction.indices.nbytes+extraction.indptr.nbytes
        resident = arrays+free_electric.nbytes+high.nbytes+low.nbytes
        validation_workspace=16*extraction.shape[0]+16*len(extraction.data)+high.size
        estimate = 2*resident+8*extraction.shape[1]+validation_workspace+128*2**20
        if type(memory_budget_bytes) is not int or memory_budget_bytes < estimate:
            raise MemoryError('Prepared local-pair snapshot aggregate admission')
        pointers=extraction.indptr
        if (pointers[0]!=0 or pointers[-1]!=len(extraction.data)
                or np.any(pointers<0) or np.any(pointers>len(extraction.data))
                or np.any(np.diff(pointers)<1) or np.any(np.diff(pointers)>2)
                or np.any(extraction.indices<0) or np.any(extraction.indices>=extraction.shape[1])):
            raise ValueError('Original extraction pointer/index range changed')
        two_entry_starts=pointers[:-1][np.diff(pointers)==2]
        if (np.any(free_electric < 0) or np.any(free_electric >= extraction.shape[1])
                or np.any(np.diff(free_electric) <= 0)
                or np.any((extraction.data!=-1)&(extraction.data!=1))
                or np.any(extraction.indices[two_entry_starts]>=extraction.indices[two_entry_starts+1])):
            raise ValueError('Original signed extraction/free order changed')
        if not np.isfinite(high).all() or not np.isfinite(low).all():
            raise ValueError('Finite complete original pair required')
        self.extraction = extraction.copy()
        self.high, self.low = high.copy(), low.copy()
        self.lookup = np.full(extraction.shape[1], -1, np.int64)
        self.lookup[free_electric] = np.arange(ne)
        self.ne, self.nt, self.sources = ne, nt, high.shape[1]
        self.estimated_workspace_bytes = estimate
        for a in (self.extraction.data, self.extraction.indices, self.extraction.indptr,
                  self.high, self.low, self.lookup):
            a.setflags(write=False)

    def extract(self, element_ids, *, memory_budget_bytes, checkpoint=None, paired_backend=None):
        """Original compact rows, optionally evaluated by an explicit backend.

        Python remains the default. Both paths use the identical canonical CSR,
        original source groups and actual auxiliary high/low gather; no field
        reconstruction or global residual authority is changed.
        """
        ids = element_ids
        if (not isinstance(ids, np.ndarray) or ids.dtype != np.int64 or ids.ndim != 1
                or not 1 <= len(ids) <= 64):
            raise ValueError('Explicit1..64 cell roster required')
        estimate = self.estimated_workspace_bytes + 128*2**20 + len(ids)*32*self.sources*16*8
        if type(memory_budget_bytes) is not int or memory_budget_bytes < estimate:
            raise MemoryError('Prepared local-pair observation admission')
        if np.any(ids < 0) or np.any(ids >= self.nt) or len(np.unique(ids)) != len(ids):
            raise ValueError('Distinct existing original cell IDs required')
        product = paired_product
        if paired_backend is not None:
            from .paired_csr60 import CompiledPairedCSR
            if not isinstance(paired_backend,CompiledPairedCSR):
                raise ValueError('Explicit compiled paired-CSR instance required')
            product = paired_backend.product
        rows = (20*ids[:, None]+np.arange(20)).ravel()
        # CSR row slicing does not build a full-column CSC map. Constrained
        # entries are removed, preserving each row's original ascending order.
        selected = self.extraction[rows]
        mapped = self.lookup[selected.indices]
        keep = mapped >= 0
        counts = np.bincount(np.repeat(np.arange(len(rows)), np.diff(selected.indptr))[keep], minlength=len(rows))
        indptr = np.concatenate(([0], np.cumsum(counts)))
        used = np.unique(mapped[keep])
        compact = sparse.csr_matrix((selected.data[keep].astype(complex), np.searchsorted(used, mapped[keep]), indptr),
                                    shape=(len(rows), len(used)))
        h = np.zeros((len(ids)*32, self.sources), complex)
        l = np.zeros_like(h)
        electric_h = np.empty((len(rows), self.sources), complex); electric_l = np.empty_like(electric_h)
        for first in range(0, self.sources, 4):
            end = min(first+4, self.sources)
            if not len(used):
                # A fully constrained trace has an exact empty electric sum.
                # Native CSR product APIs need a nonempty input dimension;
                # preserve the original Python empty-sum value explicitly.
                if checkpoint: checkpoint()
                electric_h[:, first:end] = 0.
                electric_l[:, first:end] = 0.
                continue
            electric_h[:, first:end], electric_l[:, first:end] = product(compact,
                self.high[used, first:end], self.low[used, first:end],
                memory_budget_bytes=memory_budget_bytes-self.estimated_workspace_bytes, checkpoint=checkpoint)
        h=h.reshape(len(ids),32,self.sources); l=l.reshape(len(ids),32,self.sources)
        h[:,:20]=electric_h.reshape(len(ids),20,self.sources); l[:,:20]=electric_l.reshape(len(ids),20,self.sources)
        auxiliary=self.ne+12*ids[:,None]+np.arange(12)
        h[:,20:]=self.high[auxiliary]; l[:,20:]=self.low[auxiliary]
        return h,l


def selected_cell_polynomials(prepared, requested_cells, local_matrix, *,
                              memory_budget_bytes, checkpoint=None, paired_backend=None):
    """Recover each requested original cell once, in sorted batches of64.

    This schedules the unchanged local extraction and coefficient arithmetic.
    The caller still owns the physical face roster, original point arithmetic,
    signed triangle accumulation, and memory for any retained output cache.
    """
    if (not isinstance(prepared,PreparedLocalPairs) or not callable(local_matrix)
            or not isinstance(requested_cells,np.ndarray) or requested_cells.dtype!=np.int64
            or requested_cells.ndim!=1 or not len(requested_cells)):
        raise ValueError('Prepared original pair and nonempty integer cell requests required')
    reserve=4*requested_cells.nbytes
    if (type(memory_budget_bytes) is not int
            or memory_budget_bytes<prepared.estimated_workspace_bytes+reserve+256*2**20):
        raise MemoryError('Selected-cell sorting and polynomial workspace admission')
    if np.any(requested_cells<0) or np.any(requested_cells>=prepared.nt):
        raise ValueError('Source cell request outside original topology')
    ids=np.unique(requested_cells)
    available=memory_budget_bytes-reserve
    for first in range(0,len(ids),64):
        if checkpoint:checkpoint()
        batch=ids[first:first+64]
        high,low=prepared.extract(batch,memory_budget_bytes=available,
            checkpoint=checkpoint,paired_backend=paired_backend)
        record=polynomial.build([local_matrix(int(i)) for i in batch],high,low,
            memory_budget_bytes=available-prepared.estimated_workspace_bytes,
            checkpoint=checkpoint,paired_backend=paired_backend)
        yield batch,record


def _normal_guard(arrays):
    # This certificate deliberately refuses extreme exponent ranges instead
    # of claiming a rounding bound in the gradual-underflow regime.
    for a in arrays:
        for part in (a.real,a.imag):
            nonzero=abs(part[part!=0])
            if len(nonzero) and (nonzero.min()<2.**-450 or nonzero.max()>2.**450):
                raise ValueError('Polynomial bound requires admitted normal IEEE range')


def energy_lower_bounds(record, integrals, absolute_determinants, *, memory_budget_bytes):
    """Conservative denominator guard using complete absolute Gram sums.

    The8192epsilon factor exceeds the rounded-moment/product/sum count for
   30 coefficients and four high/low bilinear combinations. It is fixed from
    operation count, never fitted to fields. Primary integrals are unchanged.
    """
    count,ns,_=polynomial._admit(record,64*30*17*64,memory_budget_bytes)
    d=absolute_determinants
    if not isinstance(d,np.ndarray) or d.dtype!=np.float64 or d.shape!=(count,) or not np.isfinite(d).all() or np.any(d<=0):
        raise ValueError('Complete finite positive determinant roster required')
    electric,magnetic=polynomial._moments();result={}
    for name in polynomial.FIELDS:
        h,l=record[name+'_high'],record[name+'_low'];_normal_guard((h,l))
        q=integrals.get(name)
        if not isinstance(q,np.ndarray) or q.dtype!=np.float64 or q.shape!=(count,ns) or not np.isfinite(q).all() or np.any(q<0):
            raise ValueError('Complete nonnegative original moment integrals required')
        amplitude=abs(h)+abs(l);mom=electric if name=='E' else magnetic
        with np.errstate(over='raise',invalid='raise',under='ignore'):
            absolute=d[:,None]*np.einsum('tacs,ab,tbcs->ts',amplitude,abs(mom),amplitude)
            error=np.nextafter(ROUND_GUARD*absolute,np.inf)
            lower=np.nextafter(q-error,-np.inf)
        if not np.isfinite(absolute).all() or np.any((absolute>0)&(absolute<np.finfo(float).tiny)):
            raise ValueError('Energy certificate outside normal range')
        # A truly zero field has exact zero denominator; it cannot certify a
        # relative nonzero residual. Caller must preserve that distinction.
        lower=np.maximum(lower,0.)
        result[name]=dict(lower=lower,rounding_error_upper=error,absolute_gram=absolute)
    return result


def _difference(ah,al,bh,bl,budget,checkpoint):
    count=ah.shape[0];a=ah.reshape(-1,ah.shape[-1]);la=al.reshape(a.shape)
    b=bh.reshape(a.shape);lb=bl.reshape(a.shape);rows=len(a)
    operator=sparse.hstack((sparse.eye(rows,format='csr'),-sparse.eye(rows,format='csr')),format='csr').astype(complex)
    h=np.concatenate((a,b));l=np.concatenate((la,lb));out=np.empty_like(a);low=np.empty_like(a)
    for first in range(0,a.shape[1],4):
        end=min(first+4,a.shape[1]);out[:,first:end],low[:,first:end]=paired_product(operator,h[:,first:end],l[:,first:end],
            memory_budget_bytes=budget,checkpoint=checkpoint)
    return out.reshape(ah.shape),low.reshape(ah.shape)


def residual_l2_upper_bounds(record, volumes, coherent_weights, *, memory_budget_bytes, checkpoint=None):
    """Conservative full-volume residual norm², never a fitted field norm.

    E uses monomial triangle inequality; affine H uses convex barycentric
    interpolation. Auxiliary/curl and coherent subtraction use compensated
    complete pairs before bounding. Caller compares against the same original
    relative gate using guarded original energy denominators.
    """
    count,ns,resident=polynomial._admit(record,64*30*17*128,memory_budget_bytes)
    if ns!=3:raise ValueError('Two independent plus one actual coherent source required')
    v=volumes;w=coherent_weights
    if (not isinstance(v,np.ndarray) or v.dtype!=np.float64 or v.shape!=(count,) or not np.isfinite(v).all() or np.any(v<=0)
            or not isinstance(w,np.ndarray) or w.dtype!=np.complex128 or w.shape!=(2,) or not np.isfinite(w).all()):
        raise ValueError('Original positive volumes and two complex coherent weights required')
    for name in polynomial.FIELDS:_normal_guard((record[name+'_high'],record[name+'_low']))
    budget=memory_budget_bytes-resident
    def bound(h,l,affine):
        amplitude=abs(h)+abs(l)
        lengths=np.linalg.norm(amplitude,axis=2)
        values=lengths.max(axis=1) if affine else lengths.sum(axis=1)
        with np.errstate(over='raise',invalid='raise',under='ignore'):
            squared=v[:,None]*values**2
            result=np.nextafter(squared*(1+ROUND_GUARD),np.inf)
        if not np.isfinite(result).all() or np.any((values>0)&(squared<np.finfo(float).tiny)):
            raise ValueError('Residual certificate outside normal range')
        result[values==0]=0.
        return result
    h,l=_difference(record['H_auxiliary_high'],record['H_auxiliary_low'],
        record['H_integer_curl_high'],record['H_integer_curl_low'],budget,checkpoint)
    result=dict(auxiliary_vs_curl_squared_upper=bound(h,l,True))
    for name in polynomial.FIELDS:
        shape=record[name+'_high'].shape;hh=record[name+'_high'].reshape(-1,3);ll=record[name+'_low'].reshape(-1,3)
        ph,pl=combine_twofold_states(hh[:,:2],ll[:,:2],w[:,None],checkpoint=checkpoint)
        predicted_h=ph.reshape(shape[:-1]+(1,));predicted_l=pl.reshape(shape[:-1]+(1,))
        dh,dl=_difference(record[name+'_high'][...,[2]],record[name+'_low'][...,[2]],predicted_h,predicted_l,budget,checkpoint)
        result[name+'_coherent_squared_upper']=bound(dh,dl,name!='E')[:,0]
    return dict(**result,bound_revision=BOUND_REVISION,actual_integral=False,
                paired_differences_preserved=True,physical_qualification=False)
