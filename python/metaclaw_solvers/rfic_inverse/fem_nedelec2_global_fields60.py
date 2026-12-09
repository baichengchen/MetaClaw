"""Bounded paired enriched observations; no solve or field correction.

The caller supplies an already rebound original enriched system. Original
global equations remain separate authority. Every local integer extraction
uses compensated products before any geometry, preserving1..17 columns.
"""
import numpy as np
from .fem_nedelec2_topology60 import TinySystem
from .fem_nedelec2_fields60 import observe_local_pair
from .charge_correction60 import paired_product


def observe_cells(system,high,low,element_ids,reference_points,*,memory_budget_bytes,checkpoint=None):
    if not isinstance(system,TinySystem):raise ValueError('Bound original enriched system required')
    if (not isinstance(high,np.ndarray) or high.dtype!=np.complex128 or high.ndim!=2
            or high.shape[0]!=system.operator.shape[0] or not 1<=high.shape[1]<=17
            or not isinstance(low,np.ndarray) or low.dtype!=np.complex128 or low.shape!=high.shape):
        raise ValueError('Both complete original SI state arrays required for1..17 columns')
    if (not isinstance(element_ids,np.ndarray) or element_ids.dtype!=np.int64 or element_ids.ndim!=1
            or not 1<=len(element_ids)<=64):raise ValueError('Explicit bounded1..64 element batch required')
    if (not isinstance(reference_points,np.ndarray) or reference_points.dtype!=np.float64
            or reference_points.ndim!=2 or reference_points.shape[1]!=3 or not 1<=len(reference_points)<=64):
        raise ValueError('Explicit bounded1..64 reference points required')
    count=len(element_ids);points=len(reference_points);sources=high.shape[1]
    resident=system.estimated_workspace_bytes+high.nbytes+low.nbytes+reference_points.nbytes+element_ids.nbytes
    output_bytes=count*sources*16*(points*3*3+12)+count*sources*8
    estimate=resident+output_bytes+320*2**20
    if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:
        raise MemoryError('Aggregate paired enriched observation admission')
    if np.any(element_ids<0) or np.any(element_ids>=len(system.tetrahedra)) or len(np.unique(element_ids))!=count:
        raise ValueError('Distinct existing complete element IDs required')
    if not all(np.isfinite(a).all() for a in (high,low,reference_points)):raise ValueError('Finite paired states and coordinates required')
    ne=len(system.free_electric);data={name:np.empty((count,points,3,sources),complex)
        for name in ('E_V_m','H_auxiliary_A_m','H_integer_curl_A_m')}
    residual=np.empty((count,12,sources),complex);relative=np.empty((count,sources))
    working_budget=memory_budget_bytes-resident-output_bytes
    for out_index,index in enumerate(element_ids):
        if checkpoint:checkpoint()
        P=system.extraction[index][:,system.free_electric].astype(complex)
        h=np.empty((32,sources),complex);l=np.empty_like(h)
        for first in range(0,sources,4):
            end=min(first+4,sources)
            h[:20,first:end],l[:20,first:end]=paired_product(P,high[:ne,first:end],low[:ne,first:end],
                memory_budget_bytes=working_budget,checkpoint=checkpoint)
        start=ne+12*int(index);h[20:]=high[start:start+12];l[20:]=low[start:start+12]
        # One geometry/coefficient rebind per complete cell point roster, not
        # per point. Both auxiliary state parts remain actual original inputs.
        result=observe_local_pair(system.local[index],h,l,reference_points,
            memory_budget_bytes=working_budget,checkpoint=checkpoint)
        for name in data:data[name][out_index]=result[name]
        residual[out_index]=result['original_lower_residual']
        relative[out_index]=result['each_original_lower_relative_residual']
    return dict(**data,original_lower_residual=residual,each_original_lower_relative_residual=relative,
        element_ids=element_ids.copy(),complete_source_columns=sources,estimated_workspace_bytes=estimate,
        global_original_residual_verified=False,native_execution=False,physical_qualification=False)


def integrate_affine_sheet_jump(vertices_m,h_plus,h_minus,*,source_length_m):
    """Exact signed affine Hy jump from three vertex traces, normal+x/J+z.

    Vertex values represent complete affine traces, not sampled fitted fields.
    Complex current uses the centroid-exact rule; squared trace norm uses exact
    barycentric second moments. Fixed source orientation is never optimized.
    """
    if (not isinstance(vertices_m,np.ndarray) or vertices_m.dtype!=np.float64 or vertices_m.shape!=(3,3)
            or not isinstance(h_plus,np.ndarray) or h_plus.dtype!=np.complex128 or h_plus.ndim!=3
            or h_plus.shape[:2]!=(3,3) or not 1<=h_plus.shape[2]<=17
            or not isinstance(h_minus,np.ndarray) or h_minus.dtype!=np.complex128 or h_minus.shape!=h_plus.shape):
        raise ValueError('Full signed complex affine vertex traces and physical triangle required')
    if (isinstance(source_length_m,(bool,np.bool_)) or np.iscomplexobj(source_length_m)
            or not np.isscalar(source_length_m) or not np.isfinite(source_length_m) or source_length_m<=0):
        raise ValueError('Finite positive physical source length required')
    if not all(np.isfinite(v).all() for v in (vertices_m,h_plus,h_minus)):raise ValueError('Finite source geometry/traces required')
    if not np.all(vertices_m[:,0]==vertices_m[0,0]):raise ValueError('Fixed source normal+x requires exact constant-x triangle')
    normal=np.cross(vertices_m[1]-vertices_m[0],vertices_m[2]-vertices_m[0]);area=float(np.linalg.norm(normal)/2)
    if not np.isfinite(area) or area<=0:raise ValueError('Nondegenerate finite source triangle required')
    jump=h_plus[:,1,:]-h_minus[:,1,:]
    with np.errstate(over='raise',invalid='raise'):
        current=area/source_length_m*jump.mean(axis=0)
        moments=(np.eye(3)+np.ones((3,3)))/12
        squared=area*np.einsum('ic,ij,jc->c',jump.conj(),moments,jump).real
    if not np.isfinite(current).all() or not np.isfinite(squared).all():raise ValueError('Derived affine current/norm is not finite')
    return dict(current_RMS_A=current,area_m2=area,squared_jump_integral_A2=squared,
                source_normal='+x',current_direction='+z',physical_qualification=False)


def observe_cells_batched(system,high,low,element_ids,reference_points,*,memory_budget_bytes,checkpoint=None):
    """Additive row batching, preserving the original observer and arithmetic.

    Each local row retains its original coefficients and ascending column
    order. Block offsets only name disjoint local states; they add no terms.
    Geometry/material records are rebound before building any field operator.
    Actual auxiliary states remain independent of the integer-curl fields.
    """
    import math
    from scipy import sparse
    from . import fem_nedelec2_60 as element
    from .maxwell_solve import project_twofold
    if not isinstance(system,TinySystem):raise ValueError('Bound original enriched system required')
    if (not isinstance(high,np.ndarray) or high.dtype!=np.complex128 or high.ndim!=2
            or high.shape[0]!=system.operator.shape[0] or not 1<=high.shape[1]<=17
            or not isinstance(low,np.ndarray) or low.dtype!=np.complex128 or low.shape!=high.shape):
        raise ValueError('Both complete original SI state arrays required for1..17 columns')
    if (not isinstance(element_ids,np.ndarray) or element_ids.dtype!=np.int64 or element_ids.ndim!=1
            or not 1<=len(element_ids)<=64):raise ValueError('Explicit bounded1..64 element batch required')
    if (not isinstance(reference_points,np.ndarray) or reference_points.dtype!=np.float64
            or reference_points.ndim!=2 or reference_points.shape[1]!=3 or not 1<=len(reference_points)<=64):
        raise ValueError('Explicit bounded1..64 reference points required')
    count=len(element_ids);points=len(reference_points);sources=high.shape[1]
    resident=system.estimated_workspace_bytes+high.nbytes+low.nbytes+reference_points.nbytes+element_ids.nbytes
    output_bytes=count*sources*16*(points*3*3+12)+count*sources*8
    # All three field maps, COO/CSR coexistence, integer maps and local pairs.
    maps=count*(points*3*44*48+32*32*48+32*sources*32)
    estimate=resident+output_bytes+maps+320*2**20
    if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:
        raise MemoryError('Aggregate batched enriched observation admission')
    if np.any(element_ids<0) or np.any(element_ids>=len(system.tetrahedra)) or len(np.unique(element_ids))!=count:
        raise ValueError('Distinct existing complete element IDs required')
    if not all(np.isfinite(a).all() for a in (high,low,reference_points)):raise ValueError('Finite paired states and coordinates required')
    if np.any(reference_points < -1e-13) or np.any(reference_points.sum(axis=1)>1+1e-13):
        raise ValueError('Points must lie in the reference tetrahedron')
    working=memory_budget_bytes-resident-output_bytes-maps
    ne=len(system.free_electric);ns=sources
    def product(matrix,h,l):
        oh=np.empty((matrix.shape[0],ns),complex);ol=np.empty_like(oh)
        for first in range(0,ns,4):
            end=min(first+4,ns)
            oh[:,first:end],ol[:,first:end]=paired_product(matrix,h[:,first:end],l[:,first:end],
                memory_budget_bytes=working,checkpoint=checkpoint)
        return oh,ol
    def project(matrix,h,l):
        out=np.empty((matrix.shape[0],ns),complex)
        for first in range(0,ns,4):
            end=min(first+4,ns)
            out[:,first:end]=project_twofold(matrix,h[:,first:end],l[:,first:end],checkpoint=checkpoint)
        return out
    P=sparse.vstack([system.extraction[index][:,system.free_electric].astype(complex) for index in element_ids],format='csr')
    eh,el=product(P,high[:ne],low[:ne]);del P
    zh=np.empty((count,12,ns),complex);zl=np.empty_like(zh)
    bary=np.column_stack((1-reference_points.sum(axis=1),reference_points))
    scales=np.asarray(element.reference_element().curl_row_scales,np.float64)
    integer_aux=np.kron(20*np.eye(4,dtype=np.int64)-4*np.ones((4,4),dtype=np.int64),np.eye(3,dtype=np.int64))*scales.astype(np.int64)[None,:]
    electric_ref,_=element.tabulate(reference_points)
    rows={name:[] for name in ('D','aux_integer','curl','aux','electric','lower','inverse_metric')}
    for position,index in enumerate(element_ids):
        if checkpoint:checkpoint()
        local=system.local[index]
        required=('nodes_m','frequency_hz','epsilon_F_m','mu_H_m','conductivity_S_m')
        if any(k not in local for k in required):raise ValueError('Local physical input binding missing')
        original=element.local_matrices(local['nodes_m'],frequency_hz=local['frequency_hz'],epsilon_F_m=local['epsilon_F_m'],
            mu_H_m=local['mu_H_m'],conductivity_S_m=local['conductivity_S_m'])
        for key,value in original.items():
            if isinstance(value,np.ndarray):
                if key not in local or not isinstance(local[key],np.ndarray) or local[key].dtype!=value.dtype or not np.array_equal(local[key],value):
                    raise ValueError('Local original coefficient/geometry binding changed: '+key)
            elif local.get(key)!=value:raise ValueError('Local original scalar binding changed: '+key)
        start=ne+12*int(index);zh[position]=high[start:start+12];zl[position]=low[start:start+12]
        omega=2*math.pi*local['frequency_hz'];geometric=local['J']/local['det_J'];aux_geometry=(local['det_J']*local['inverse_J']).T
        D=sparse.csr_matrix(local['integer_curl'].astype(complex));wi=sparse.csr_matrix(local['inverse_curl_metric'].astype(complex))
        # Keep exactly the original per-cell expression/rounding order.
        curl=(1j/(omega*local['mu_H_m'])*np.einsum('pv,ab->pavb',bary,geometric)/scales.reshape(1,1,4,3)).reshape(3*points,12)
        aux=(1j/(omega*local['volume_m3'])*np.einsum('pv,ab->pavb',bary,aux_geometry)).reshape(3*points,12)
        electric=np.einsum('ab,pib->pai',local['inverse_J'].T,electric_ref).reshape(3*points,20)
        for name,value in [('D',D),('aux_integer',sparse.csr_matrix(integer_aux.astype(complex))),
            ('curl',sparse.csr_matrix(curl)),('aux',sparse.csr_matrix(aux)),('electric',sparse.csr_matrix(electric.astype(complex))),
            ('lower',sparse.hstack((D,-wi),format='csr')),('inverse_metric',wi)]:rows[name].append(value)
    operators={name:sparse.block_diag(value,format='csr') for name,value in rows.items()};del rows
    zh=zh.reshape(count*12,ns);zl=zl.reshape(count*12,ns)
    ch,cl=product(operators['D'],eh,el);ah,al=product(operators['aux_integer'],zh,zl)
    hc=project(operators['curl'],ch,cl).reshape(count,points,3,ns)
    ha=project(operators['aux'],ah,al).reshape(count,points,3,ns)
    e=project(operators['electric'],eh,el).reshape(count,points,3,ns)
    h=np.concatenate((eh.reshape(count,20,ns),zh.reshape(count,12,ns)),axis=1).reshape(count*32,ns)
    l=np.concatenate((el.reshape(count,20,ns),zl.reshape(count,12,ns)),axis=1).reshape(count*32,ns)
    residual=project(operators['lower'],h,l).reshape(count,12,ns)
    de=project(operators['D'],eh,el).reshape(count,12,ns)
    wiz=project(operators['inverse_metric'],zh,zl).reshape(count,12,ns)
    relative=np.empty((count,ns))
    for index in range(count):
        denominator=np.linalg.norm(de[index],axis=0)+np.linalg.norm(wiz[index],axis=0)
        relative[index]=np.linalg.norm(residual[index],axis=0)/np.maximum(denominator,1e-300)
    if checkpoint:checkpoint()
    return dict(E_V_m=e,H_auxiliary_A_m=ha,H_integer_curl_A_m=hc,original_lower_residual=residual,
        each_original_lower_relative_residual=relative,element_ids=element_ids.copy(),complete_source_columns=ns,
        estimated_workspace_bytes=estimate,global_original_residual_verified=False,native_execution=False,physical_qualification=False)
