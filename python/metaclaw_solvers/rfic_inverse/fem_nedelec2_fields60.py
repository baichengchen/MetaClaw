"""Paired local observations for the isolated20-moment enriched element.

No global state assembly or solver dispatch. Both parts of electric/auxiliary
states are retained through exact-integer compensated products before any
rounded affine geometry. Original local mixed equations remain the authority;
agreement of two field representations alone grants no physical qualification.
"""
from __future__ import annotations
import math
import numpy as np
from scipy import sparse
from . import fem_nedelec2_60 as element
from .charge_correction60 import paired_product
from .maxwell_solve import project_twofold


def observe_local_pair(local,high,low,reference_points,*,memory_budget_bytes,checkpoint=None):
    """Observe1..17 complete local32-row paired columns, E then auxiliary z.

    The17-column contract includes16 independent sources and one actual
    coherent source. Four-column arithmetic chunks do not discard any column.
    """
    if type(memory_budget_bytes) is not int or memory_budget_bytes<=0:raise ValueError('Explicit aggregate byte budget required')
    if not isinstance(local,dict):raise ValueError('Captured local element contract required')
    if (not isinstance(high,np.ndarray) or high.dtype!=np.complex128 or high.ndim!=2
            or high.shape[0]!=32 or not 1<=high.shape[1]<=17 or not isinstance(low,np.ndarray)
            or low.dtype!=np.complex128 or low.shape!=high.shape):
        raise ValueError('Both complete complex128 local high/low arrays required')
    if (not isinstance(reference_points,np.ndarray) or reference_points.dtype!=np.float64
            or reference_points.ndim!=2 or reference_points.shape[1]!=3 or not 1<=len(reference_points)<=4096):
        raise ValueError('Bounded explicit reference-point roster required')
    local_bytes=sum(v.nbytes for v in local.values() if isinstance(v,np.ndarray))
    retained_bytes=local_bytes+high.nbytes+low.nbytes+reference_points.nbytes
    estimate=retained_bytes+256*2**20+len(reference_points)*high.shape[1]*3*16*12
    if estimate>memory_budget_bytes:raise MemoryError('Paired local observation exceeds aggregate byte admission')
    # All full scans follow shape and aggregate byte admission.
    if not all(np.isfinite(a).all() for a in (high,low,reference_points)):
        raise ValueError('Finite complete paired states and points required')
    if np.any(reference_points < -1e-13) or np.any(reference_points.sum(axis=1)>1+1e-13):raise ValueError('Points must lie in the reference tetrahedron')
    if checkpoint:checkpoint()
    required=('nodes_m','frequency_hz','epsilon_F_m','mu_H_m','conductivity_S_m')
    if any(k not in local for k in required):raise ValueError('Local physical input binding missing')
    original=element.local_matrices(local['nodes_m'],frequency_hz=local['frequency_hz'],epsilon_F_m=local['epsilon_F_m'],
        mu_H_m=local['mu_H_m'],conductivity_S_m=local['conductivity_S_m'])
    for key,value in original.items():
        if isinstance(value,np.ndarray):
            if key not in local or not isinstance(local[key],np.ndarray) or local[key].dtype!=value.dtype or not np.array_equal(local[key],value):
                raise ValueError('Local original coefficient/geometry binding changed: '+key)
        elif local.get(key)!=value:raise ValueError('Local original scalar binding changed: '+key)
    baseline=retained_bytes+sum(v.nbytes for v in original.values() if isinstance(v,np.ndarray))
    working_budget=memory_budget_bytes-baseline
    bary=np.column_stack((1-reference_points.sum(axis=1),reference_points))
    scales=np.asarray(element.reference_element().curl_row_scales,np.float64)
    ns=high.shape[1];count=len(reference_points);omega=2*math.pi*local['frequency_hz']
    def product(matrix,h,l):
        oh=np.empty((matrix.shape[0],ns),complex);ol=np.empty_like(oh)
        for first in range(0,ns,4):
            end=min(first+4,ns)
            oh[:,first:end],ol[:,first:end]=paired_product(matrix,h[:,first:end],l[:,first:end],
                memory_budget_bytes=working_budget,checkpoint=checkpoint)
        return oh,ol
    def project(matrix,h,l):
        out=np.empty((matrix.shape[0],ns),complex)
        for first in range(0,ns,4):
            end=min(first+4,ns)
            out[:,first:end]=project_twofold(matrix,h[:,first:end],l[:,first:end],checkpoint=checkpoint)
        return out
    D=sparse.csr_matrix(local['integer_curl'].astype(np.complex128))
    ch,cl=product(D,high[:20],low[:20])
    integer_node_inverse=20*np.eye(4,dtype=np.int64)-4*np.ones((4,4),dtype=np.int64)
    integer_aux=np.kron(integer_node_inverse,np.eye(3,dtype=np.int64))*scales.astype(np.int64)[None,:]
    ah,al=product(sparse.csr_matrix(integer_aux.astype(complex)),high[20:],low[20:])
    geometric=local['J']/local['det_J']
    aux_geometry=(local['det_J']*local['inverse_J']).T
    # Dense local observation blocks are bounded by the explicit point roster.
    curl_map=(1j/(omega*local['mu_H_m'])*np.einsum('pv,ab->pavb',bary,geometric)/scales.reshape(1,1,4,3)).reshape(3*count,12)
    aux_map=(1j/(omega*local['volume_m3'])*np.einsum('pv,ab->pavb',bary,aux_geometry)).reshape(3*count,12)
    hc=project(sparse.csr_matrix(curl_map),ch,cl).reshape(count,3,ns)
    ha=project(sparse.csr_matrix(aux_map),ah,al).reshape(count,3,ns)
    electric,_=element.tabulate(reference_points)
    electric=np.einsum('ab,pib->pai',local['inverse_J'].T,electric).reshape(3*count,20)
    e=project(sparse.csr_matrix(electric.astype(complex)),high[:20],low[:20]).reshape(count,3,ns)
    # Check each ORIGINAL local lower row; no projected field substitutes for it.
    original_lower=sparse.hstack((D,-sparse.csr_matrix(local['inverse_curl_metric'].astype(complex))),format='csr')
    residual=project(original_lower,high,low)
    de=project(D,high[:20],low[:20])
    wiz=project(sparse.csr_matrix(local['inverse_curl_metric'].astype(complex)),high[20:],low[20:])
    denominator=np.linalg.norm(de,axis=0)+np.linalg.norm(wiz,axis=0)
    relative=np.linalg.norm(residual,axis=0)/np.maximum(denominator,1e-300)
    if checkpoint:checkpoint()
    return dict(E_V_m=e,H_auxiliary_A_m=ha,H_integer_curl_A_m=hc,
        scaled_curl_high=ch,scaled_curl_low=cl,complete_source_columns=ns,
        original_lower_residual=residual,each_original_lower_relative_residual=relative,
        both_state_parts_consumed=True,integer_products_compensated_before_geometry=True,
        final_observations_rounded_complex128=True,estimated_workspace_bytes=estimate,
        native_execution=False,global_assembly=False,physical_qualification=False)
