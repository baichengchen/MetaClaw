"""Paired full-block Green reuse of an unchanged discrete Maxwell environment.

This module runs no Maxwell factorization. Original source/patch solutions are
supplied by the existing selected-response engine. It retains their pairs and
checks original equations. Full mass changes are indexed matrices, never a
diagonal tile surrogate. Geometry/material provenance and spatial qualification
remain the caller's responsibility; a bank result cannot promote those gates.
"""
from __future__ import annotations
import time
import numpy as np
from scipy import sparse
from .charge_correction60 import paired_product, paired_linear_combinations
from .coupling import checked_solve
from .maxwell_solve import original_residual, combine_twofold_states, add_twofold_state, _norm_columns

REVISION='fixed-basis-paired-full-block-green/1'
RESIDUAL_LIMIT=1e-10


def _header(a,name):
    if (not sparse.isspmatrix_csr(a) or a.dtype!=np.complex128 or len(a.shape)!=2
            or any(not isinstance(v,(int,np.integer)) or not 1<=v<np.iinfo(np.intp).max for v in a.shape)
            or any(not isinstance(v,np.ndarray) or v.ndim!=1 for v in (a.data,a.indices,a.indptr))
            or a.indices.dtype not in (np.dtype('int32'),np.dtype('int64')) or a.indptr.dtype!=a.indices.dtype
            or len(a.indptr)!=a.shape[0]+1 or len(a.indices)!=len(a.data)):
        raise ValueError('Original complex128 CSR headers required: '+name)
    return sum(v.nbytes for v in (a.data,a.indices,a.indptr))


def _inspect(a):
    p=a.indptr
    if (p[0]!=0 or p[-1]!=len(a.data) or np.any(p<0) or np.any(p>len(a.data))
            or np.any(np.diff(p)<0) or np.any(a.indices<0) or np.any(a.indices>=a.shape[1])
            or not np.isfinite(a.data).all()):raise ValueError('Original CSR pointer/value range differs')
    # Do not trust cached canonical-format flags on a caller-mutable CSR.
    for first in range(0,a.shape[0],65536):
        end=min(first+65536,a.shape[0]);starts=p[first:end];counts=np.diff(p[first:end+1])
        for offset in range(int(counts.max(initial=0))-1):
            at=starts[counts>offset+1]+offset
            if np.any(a.indices[at]>=a.indices[at+1]):raise ValueError('Canonical sorted unique CSR required')


def _pair_header(high,low,shape):
    if (not isinstance(high,np.ndarray) or high.dtype!=np.complex128 or high.shape!=shape
            or not isinstance(low,np.ndarray) or low.dtype!=np.complex128 or low.shape!=shape):
        raise ValueError('Complete original complex128 high/low pair required')
    return high.nbytes+low.nbytes


def _basis_header(basis):
    if not isinstance(basis,dict) or not basis or len(basis)>32:raise ValueError('Explicit fixed-basis array binding required')
    size=0
    for name,a in basis.items():
        if (not isinstance(name,str) or not name or len(name)>128 or not isinstance(a,np.ndarray)
                or a.dtype not in (np.dtype('float64'),np.dtype('int64'),np.dtype('complex128'))
                or not 1<=a.ndim<=3 or not a.size):raise ValueError('Exact nonempty typed basis arrays required')
        size+=a.nbytes
    return size


def _same_csr(a,b):
    return a.shape==b.shape and all(np.array_equal(getattr(a,k),getattr(b,k)) for k in ('data','indices','indptr'))


def _freeze(a):
    value=a.copy()
    if sparse.issparse(value):
        for v in (value.data,value.indices,value.indptr):v.setflags(write=False)
    else:value.setflags(write=False)
    return value


def _left(matrix,high,low,budget,checkpoint):
    a=sparse.csr_matrix(matrix,dtype=complex);h=np.empty((a.shape[0],high.shape[1]),complex);l=np.empty_like(h)
    for first in range(0,high.shape[1],4):
        end=min(first+4,high.shape[1])
        h[:,first:end],l[:,first:end]=paired_product(a,high[:,first:end],low[:,first:end],memory_budget_bytes=budget,checkpoint=checkpoint)
    return h,l


def _sum(pairs,weights,checkpoint):
    count=pairs[0][0].shape[1]
    high=np.concatenate([p[0] for p in pairs],axis=1);low=np.concatenate([p[1] for p in pairs],axis=1)
    coefficients=np.vstack([w*np.eye(count,dtype=complex) for w in weights])
    return combine_twofold_states(high,low,coefficients,checkpoint=checkpoint)


def _small_solve(kh,kl,fh,fl,budget,checkpoint):
    # Refine the small reduced solve against both coefficient/RHS components.
    # The original Maxwell matrix is never factored in this operation.
    norm=_norm_columns(fh+fl)
    zh,_,_=checked_solve(kh+kl,fh+fl);zl=np.zeros_like(zh);factors=1
    for step in range(4):
        p=_left(kh,zh,zl,budget,checkpoint);q=_left(kl,zh,zl,budget,checkpoint)
        rh,rl=_sum(((fh,fl),p,q),(1,-1,-1),checkpoint)
        magnitude=_norm_columns(rh+rl)
        relative=np.divide(magnitude,norm,out=np.where(magnitude==0,0.,np.inf),where=norm>0)
        if not np.isfinite(relative).all():raise ValueError('Nonfinite derived reduced residual')
        if np.all(relative<=RESIDUAL_LIMIT):return zh,zl,relative,factors
        if step==3:break
        correction,_,_=checked_solve(kh+kl,rh+rl);factors+=1
        zh,zl=add_twofold_state(zh,zl,correction)
    raise ValueError('Paired original reduced equation fails unchanged1e-10 gate')


class PairedBlockBank:
    """Immutable numerical A0/B/C/basis snapshot and admitted patch responses.

    `fixed_basis_arrays` must be the caller's bound geometry, discretization,
    material-law, source/reference and frequency arrays. Equality is enforced;
    the caller still must prove their physical meaning. No hash-only identity or
    caller-supplied qualification label is accepted as numerical evidence.
    """
    def __init__(self,operator,sources,observations,patch_indices,base_high,base_low,patch_high,patch_low,
                 *,fixed_basis_arrays,memory_budget_bytes,checkpoint=None,paired_backend=None):
        tick=time.perf_counter();raw=sum(_header(a,n) for a,n in ((operator,'A0'),(sources,'B'),(observations,'C')))
        n=operator.shape[0];ns=sources.shape[1];no=observations.shape[0];ids=patch_indices
        if (operator.shape!=(n,n) or sources.shape[0]!=n or observations.shape[1]!=n
                or not 1<=ns<=17 or not 1<=no<=16 or not isinstance(ids,np.ndarray)
                or ids.dtype!=np.int64 or ids.ndim!=1 or not 1<=len(ids)<=64
                or len(ids)+max(ns,no)>64):raise ValueError('Complete bounded selected-response dimensions required')
        k=len(ids);pairs=_pair_header(base_high,base_low,(n,ns))+_pair_header(patch_high,patch_low,(n,k))
        basis_bytes=_basis_header(fixed_basis_arrays)
        estimate=4*raw+2*pairs+2*basis_bytes+ids.nbytes*2+128*2**20+n*16*(8+4*ns)+4096*(ns+2*k)*ns*256
        if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:raise MemoryError('Full paired bank prospective aggregate admission')
        if paired_backend is not None:
            from .paired_csr60 import CompiledPairedCSR
            if not isinstance(paired_backend,CompiledPairedCSR):raise ValueError('Explicit compiled paired-CSR instance required')
        working=memory_budget_bytes-estimate+128*2**20
        if np.any(ids<0) or np.any(ids>=n) or np.any(np.diff(ids)<=0):raise ValueError('Sorted unique existing patch coordinates required')
        for a in (operator,sources,observations):_inspect(a)
        if not all(np.isfinite(a).all() for a in (base_high,base_low,patch_high,patch_low,*fixed_basis_arrays.values())):
            raise ValueError('Finite original states and fixed-basis arrays required')
        residuals={}
        for label,h,l in [('base',base_high,base_low),('patch',patch_high,patch_low)]:
            errors=[]
            for first in range(0,h.shape[1],4):
                if checkpoint:checkpoint()
                end=min(first+4,h.shape[1])
                if label=='base':rhs=sources[:,first:end].toarray()
                else:
                    rhs=np.zeros((n,end-first),complex);rhs[ids[first:end],np.arange(end-first)]=1
                _,error=original_residual(operator,h[:,first:end],rhs,state_low=l[:,first:end],checkpoint=checkpoint)
                if not np.isfinite(error).all() or np.any(error>RESIDUAL_LIMIT):raise ValueError('Original '+label+' bank response fails unchanged1e-10 residual')
                errors.extend(error.tolist())
            residuals[label]=errors
        self.a,self.b,self.c=(_freeze(a) for a in (operator,sources,observations))
        self.ids=_freeze(ids);self.xh=_freeze(base_high);self.xl=_freeze(base_low);self.qh=_freeze(patch_high);self.ql=_freeze(patch_low)
        self.basis={name:_freeze(a) for name,a in fixed_basis_arrays.items()}
        self.gh,self.gl=self.qh[ids].copy(),self.ql[ids].copy();self.rh,self.rl=self.xh[ids].copy(),self.xl[ids].copy()
        self.oh,self.ol=_left(self.c,self.xh,self.xl,working,checkpoint)
        self.ch,self.cl=_left(self.c,self.qh,self.ql,working,checkpoint)
        self.estimate=estimate;self.hits=0
        self.paired_backend=paired_backend
        self.preparation=dict(seconds=time.perf_counter()-tick,original_residual=residuals,
            patch_dimension=k,source_columns=ns,observation_rows=no,owned_pair_bytes=pairs,
            estimated_workspace_bytes=estimate,native_factorizations_performed=0)

    def evaluate(self,candidate_operator,delta,*,sources,observations,fixed_basis_arrays,memory_budget_bytes,
                 recover_states=True,checkpoint=None):
        tick=time.perf_counter();extra=sum(_header(a,n) for a,n in ((candidate_operator,'candidate'),(sources,'B'),(observations,'C')))
        basis_bytes=_basis_header(fixed_basis_arrays);k=len(self.ids);ns=self.b.shape[1];n=self.a.shape[0]
        if candidate_operator.shape!=self.a.shape:raise ValueError('Candidate original matrix dimensions differ')
        if (not isinstance(delta,np.ndarray) or delta.dtype!=np.complex128 or delta.shape!=(k,k)
                or type(recover_states) is not bool):raise ValueError('Full explicit complex128 patch matrix required')
        estimate=self.estimate+extra*4+basis_bytes+delta.nbytes*16+n*ns*64
        if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:raise MemoryError('Warm full-block aggregate admission')
        working=memory_budget_bytes-estimate+128*2**20
        for a in (candidate_operator,sources,observations):_inspect(a)
        if (not _same_csr(sources,self.b) or not _same_csr(observations,self.c)
                or set(fixed_basis_arrays)!=set(self.basis)
                or any(a.dtype!=self.basis[name].dtype or not np.array_equal(a,self.basis[name]) for name,a in fixed_basis_arrays.items())):
            raise ValueError('Changed geometry/basis/source/reference/frequency requires a new bank')
        if not np.isfinite(delta).all():raise ValueError('Finite full material delta required')
        addition=sparse.coo_matrix((delta.ravel(),(np.repeat(self.ids,k),np.tile(self.ids,k))),shape=self.a.shape).tocsr()
        expected=(self.a+addition).tocsr();expected.sum_duplicates();expected.eliminate_zeros();expected.sort_indices()
        actual=candidate_operator.copy();actual.eliminate_zeros()
        if not _same_csr(actual,expected):raise ValueError('Candidate differs outside the exact supported full block')
        dh,dl=_left(delta,self.gh,self.gl,working,checkpoint)
        kh,kl=add_twofold_state(dh,dl,np.eye(k,dtype=complex))
        fh,fl=_left(delta,self.rh,self.rl,working,checkpoint)
        zh,zl,reduced,factors=_small_solve(kh,kl,fh,fl,working,checkpoint)
        def update(xh,xl,qh,ql):
            out=np.empty_like(xh);low=np.empty_like(xl)
            coefficients=np.vstack((np.eye(ns,dtype=complex),-zh,-zl))
            for first in range(0,len(xh),1024):
                if checkpoint:checkpoint()
                end=min(first+1024,len(xh))
                high=np.concatenate((xh[first:end],qh[first:end],qh[first:end]),axis=1)
                tail=np.concatenate((xl[first:end],ql[first:end],ql[first:end]),axis=1)
                out[first:end],low[first:end]=paired_linear_combinations(high,tail,coefficients,
                    memory_budget_bytes=working,checkpoint=checkpoint,paired_backend=self.paired_backend)
            return out,low
        oh,ol=update(self.oh,self.ol,self.ch,self.cl)
        result=dict(observation_high=oh,observation_low=ol,observations=oh+ol,reduced_each_source_residual=reduced,
            original_updated_residual_verified=False,native_factorizations_performed=0,reduced_factorizations=factors,
            full_local_block_retained=True,physical_qualification=False,device_interface_qualified=False,
            reuse_revision=REVISION,estimated_workspace_bytes=estimate)
        if recover_states:
            h,l=update(self.xh,self.xl,self.qh,self.ql);errors=[]
            for first in range(0,ns,4):
                end=min(first+4,ns)
                _,relative=original_residual(candidate_operator,h[:,first:end],sources[:,first:end].toarray(),state_low=l[:,first:end],checkpoint=checkpoint)
                if not np.isfinite(relative).all() or np.any(relative>RESIDUAL_LIMIT):raise ValueError('Original updated full operator residual fails unchanged1e-10 gate')
                errors.extend(relative.tolist())
            ph,pl=_left(self.c,h,l,working,checkpoint)
            difference,difference_low=_sum(((oh,ol),(ph,pl)),(1,-1),checkpoint)
            scale=_norm_columns(ph+pl);error=_norm_columns(difference+difference_low)
            relative=np.divide(error,scale,out=np.where(error==0,0.,np.inf),where=scale>0)
            if not np.isfinite(relative).all() or np.any(relative>RESIDUAL_LIMIT):raise ValueError('Reduced and recovered observation projections differ')
            result.update(state_high=h,state_low=l,original_updated_residual_verified=True,
                original_each_source_residual=np.asarray(errors),recovered_observation_relative_error=relative)
        self.hits+=1;result.update(bank_hit=self.hits,warm_seconds=time.perf_counter()-tick)
        return result
