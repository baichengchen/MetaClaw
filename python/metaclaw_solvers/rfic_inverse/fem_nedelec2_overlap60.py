"""Complete quadratic-E/affine-H overlap integrals, not a field solver.

Uses the existing unperturbed tetrahedron intersection construction with
positive degree-four-exact moments. Both polynomial state parts survive the
coordinate transformation and subtraction. Full-mesh callers must separately
prove original bank/mesh binding, material identity and per-cell coverage on
both meshes. No subset can qualify a mesh, and no tolerance is chosen here.
"""
import math
import numpy as np
from scipy import sparse
from . import fem_overlap60 as overlap
from . import fem_nedelec2_polynomial60 as polynomial
from .fem_nedelec2_60 import MONOMIALS
from .maxwell_solve import _accumulate


def _coordinate_transform(vertices,origin,scale,electric):
    """Exact polynomial substitution structure using represented affine maps."""
    inverse=np.linalg.inv(vertices[1:]-vertices[:1])
    offset=(origin-vertices[0])@inverse
    linear=scale*inverse
    # r_j = offset_j + sum_i y_i linear_ij.
    t=np.zeros((10,10 if electric else 4),float)
    if not electric:
        t[0]=np.r_[1-offset.sum(),offset]
        t[1:4,0]=-linear.sum(axis=1);t[1:4,1:]=linear
        return t
    lookup={p:i for i,p in enumerate(MONOMIALS)}
    for col,powers in enumerate(MONOMIALS):
        terms={(0,0,0):1.}
        for axis,power in enumerate(powers):
            for _ in range(power):
                next_terms={}
                for p,value in terms.items():
                    next_terms[p]=next_terms.get(p,0.)+value*offset[axis]
                    for j in range(3):
                        q=list(p);q[j]+=1;q=tuple(q)
                        next_terms[q]=next_terms.get(q,0.)+value*linear[j,axis]
                terms=next_terms
        for p,value in terms.items():t[lookup[p],col]=value
    if not np.isfinite(t).all():raise ValueError('Nonfinite original affine polynomial map')
    return t


def _transform(record,vertices,origins,scales,name,budget,checkpoint,product):
    count=len(vertices);ns=record[name+'_high'].shape[-1]
    maps=[sparse.kron(sparse.csr_matrix(_coordinate_transform(v,o,s,name=='E')),
        sparse.eye(3),format='csr') for v,o,s in zip(vertices,origins,scales)]
    matrix=sparse.block_diag(maps,format='csr').astype(complex)
    high=record[name+'_high'].reshape(-1,ns);low=record[name+'_low'].reshape(-1,ns)
    h,l=polynomial._product(matrix,high,low,budget,checkpoint,product)
    return h.reshape(count,30,ns),l.reshape(count,30,ns)


def _norm(high,low,moments,budget,checkpoint,product):
    count,_,ns=high.shape
    matrix=sparse.block_diag([sparse.kron(sparse.csr_matrix(m),sparse.eye(3),format='csr')
        for m in moments],format='csr').astype(complex)
    yh,yl=polynomial._product(matrix,high.reshape(-1,ns),low.reshape(-1,ns),budget,checkpoint,product)
    yh=yh.reshape(high.shape);yl=yl.reshape(high.shape);out=np.empty((count,ns))
    with np.errstate(over='raise',invalid='raise'):
        for cell in range(count):
            if checkpoint:checkpoint()
            for col in range(ns):
                terms=[]
                for a in (high[cell,:,col],low[cell,:,col]):
                    for b in (yh[cell,:,col],yl[cell,:,col]):
                        terms.extend((a.real*b.real).tolist());terms.extend((a.imag*b.imag).tolist())
                out[cell,col]=math.fsum(terms)
    if not np.isfinite(out).all() or np.any(out<0):
        raise ValueError('Nonfinite or negative exact-degree field integral')
    return out


def integrate_pairs(left_vertices,right_vertices,left_fields,right_fields,*,
                    memory_budget_bytes,checkpoint=None,paired_backend=None):
    """Per-pair overlap volume and error/finer-norm integrals, every source.

    Columns are supplied explicitly by the retained original bank; this cannot
    infer or repair a source mapping. At most64pairs enter each call.
    Output[field][pair,0/1,source] is squared difference / finer squared norm.
    Zero intersections yield zero volumes and integrals, never a missing row.
    """
    left=left_vertices;right=right_vertices
    if (not isinstance(left,np.ndarray) or left.dtype!=np.float64 or left.ndim!=3
            or left.shape[1:]!=(4,3) or not 1<=len(left)<=64
            or not isinstance(right,np.ndarray) or right.dtype!=np.float64 or right.shape!=left.shape):
        raise ValueError('One to64explicit original tetrahedron pairs required')
    count=len(left)
    # Covers the complete pair banks, maps, bounded hull/quadrature work and
    # paired product temporaries. Global bank/coverage storage belongs to caller.
    extra=256*2**20+count*2**20
    lc,ns,lb=polynomial._admit(left_fields,extra,memory_budget_bytes)
    rc,rns,rb=polynomial._admit(right_fields,extra+lb,memory_budget_bytes)
    if lc!=count or rc!=count or ns!=rns:raise ValueError('Complete pair/field/source roster differs')
    if not np.isfinite(left).all() or not np.isfinite(right).all():raise ValueError('Finite original physical geometry required')
    if checkpoint:checkpoint()
    product=polynomial._selected_product(paired_backend)
    origins,scales,moments=overlap.intersection_moments_batch(left,right,degree=4)
    result={'volume_m3':moments[:,0,0].copy(),'field_integrals':{},
        'every_pair_returned':True,'both_state_parts_consumed':True,
        'complete_mesh_coverage_verified':False,'physical_qualification':False}
    active=np.flatnonzero(moments[:,0,0]>0)
    if not len(active):
        for name in polynomial.FIELDS:result['field_integrals'][name]=np.zeros((count,2,ns))
        return result
    def select(record):
        return {k:(v[active] if isinstance(v,np.ndarray) and k.endswith(('_high','_low')) else v)
                for k,v in record.items()}
    lf,rf=select(left_fields),select(right_fields)
    for name in polynomial.FIELDS:
        if checkpoint:checkpoint()
        args=(origins[active],scales[active],name,memory_budget_bytes-lb-rb,checkpoint,product)
        ah,al=_transform(lf,left[active],*args);bh,bl=_transform(rf,right[active],*args)
        # Preserve errors in the subtraction, including a difference that is
        # present entirely in the low coefficient bank.
        dh,dl=_accumulate(ah.real,al.real,-bh.real,-bl.real)
        ih,il=_accumulate(ah.imag,al.imag,-bh.imag,-bl.imag)
        delta_h=dh+1j*ih;delta_l=dl+1j*il
        error=_norm(delta_h,delta_l,moments[active],memory_budget_bytes-lb-rb,checkpoint,product)
        finer=_norm(bh,bl,moments[active],memory_budget_bytes-lb-rb,checkpoint,product)
        values=np.zeros((count,2,ns));values[active,0]=error;values[active,1]=finer
        result['field_integrals'][name]=values
    return result
