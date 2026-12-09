"""Conservative total-current observation on the native Yee dual grid.

The native constitutive samples define normal dual-face current density.
Tensor RT0 interpolation preserves that normal trace; it does not replace it
with a pointwise material law applied to a primal Whitney electric field.
This is a discrete observation, never a physical interface qualification.
"""
from __future__ import annotations
import math
import numpy as np
from scipy import sparse
from .field_observations60 import _axes,component_shapes
from .maxwell_solve import project_twofold


def dual_face_projector(axes_m,points_m,*,memory_budget_bytes=512*2**20):
    """Normal-linear, tangential-constant RT0 map on axis-center dual cells.

    Each component has two normal face values and a shared trace between its
    adjacent dual cells. Tangential discontinuities use the positive-side cell;
    they do not enter an axis-aligned surface's normal-current integral.
    Coordinates and sample points are not moved to obtain conservation.
    """
    axes=_axes(axes_m);centers=[(a[:-1]+a[1:])/2 for a in axes]
    if np.iscomplexobj(points_m):raise ValueError('Real physical observation points required')
    points=np.asarray(points_m,float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Complete finite physical observation points required')
    estimate=768*len(points)
    if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:
        raise MemoryError('Dual-current projection exceeds explicit memory allocation')
    if any(np.any(points[:,q]<a[0]) or np.any(points[:,q]>a[-1]) for q,a in enumerate(centers)):
        raise ValueError('Observation points leave complete native dual-cell support')
    cells=np.column_stack([np.clip(np.searchsorted(a,points[:,q],side='right')-1,0,len(a)-2)
                           for q,a in enumerate(centers)])
    fractions=np.column_stack([(points[:,q]-a[cells[:,q]])/(a[cells[:,q]+1]-a[cells[:,q]])
                               for q,a in enumerate(centers)])
    shapes,_=component_shapes(axes);offset=0;rows=[];cols=[];data=[]
    for component,shape in enumerate(shapes):
        for upper in (0,1):
            index=cells.copy();index[:,component]+=upper
            weight=fractions[:,component] if upper else 1-fractions[:,component]
            keep=weight!=0;idx=index[keep]
            rows.append(3*np.flatnonzero(keep)+component)
            cols.append(offset+idx[:,0]+shape[0]*(idx[:,1]+shape[1]*idx[:,2]))
            data.append(weight[keep])
        offset+=math.prod(shape)
    result=sparse.csr_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),
                             shape=(3*len(points),offset))
    result.sort_indices()
    return result


def project_total_current(axes_m,points_m,physical_epsr,frequency_hz,state_high,state_low,*,
                          epsilon0_F_m,memory_budget_bytes=512*2**20,checkpoint=None):
    """Project exact native (j omega epsilon) E, including both field states.

    exp(+j omega t) and unchanged RMS input amplitudes are explicit. The
    negative imaginary part of native physical epsilon includes conductivity
    and dielectric loss once. PML-stretched epsilon must not be supplied.
    The vacuum permittivity is an explicit source-bound input: using a generic
    library constant can differ from the native assembler even when the
    physical difference is small. Artifact and constant provenance remain
    caller obligations.
    """
    spatial=dual_face_projector(axes_m,points_m,memory_budget_bytes=memory_budget_bytes)
    epsilon=np.asarray(physical_epsr,complex)
    high=np.asarray(state_high,complex);low=np.asarray(state_low,complex)
    if (type(frequency_hz) not in (int,float) or not math.isfinite(frequency_hz) or frequency_hz<=0
            or type(epsilon0_F_m) not in (int,float) or not math.isfinite(epsilon0_F_m) or epsilon0_F_m<=0
            or epsilon.shape!=(spatial.shape[1],) or high.ndim!=2 or high.shape[0]!=spatial.shape[1]
            or not high.shape[1] or low.shape!=high.shape
            or not all(np.isfinite(v).all() for v in (epsilon,high,low))
            or np.any(epsilon.real<1) or np.any(epsilon.imag>0)):
        raise ValueError('Complete passive native physical epsilon and same-source high/low fields required')
    prospective=768*len(points_m)+epsilon.nbytes+32*spatial.nnz+48*high.size
    if prospective>memory_budget_bytes:raise MemoryError('Total-current observation exceeds explicit memory allocation')
    observation=spatial.astype(complex)
    observation.data*=1j*(2*np.pi*frequency_hz*epsilon0_F_m)*epsilon[observation.indices]
    if checkpoint:checkpoint()
    result=project_twofold(observation,high,low,checkpoint=checkpoint)
    return result.reshape(len(points_m),3,high.shape[1])


def integrate_normal_current(current_rms_A_m2,weights_m2,outward_normals):
    """Direct complex outward flux; neither a source nor a desired answer is input."""
    current=np.asarray(current_rms_A_m2,complex)
    if np.iscomplexobj(weights_m2) or np.iscomplexobj(outward_normals):
        raise ValueError('Real surface geometry required')
    weights=np.asarray(weights_m2,float);normals=np.asarray(outward_normals,float)
    if (current.ndim!=3 or current.shape[1]!=3 or not current.shape[0] or not current.shape[2]
            or weights.shape!=(current.shape[0],) or normals.shape!=current.shape[:2]
            or not all(np.isfinite(v).all() for v in (current,weights,normals)) or np.any(weights<=0)
            or not np.allclose(np.linalg.norm(normals,axis=1),1,rtol=0,atol=1e-14)):
        raise ValueError('Complete finite RMS current and oriented surface quadrature required')
    terms=np.sum(current*normals[:,:,None],axis=1)*weights[:,None]
    return np.asarray([complex(math.fsum(terms[:,c].real),math.fsum(terms[:,c].imag))
                       for c in range(current.shape[2])])
