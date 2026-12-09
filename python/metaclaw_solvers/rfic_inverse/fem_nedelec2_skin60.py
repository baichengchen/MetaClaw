"""Manufactured finite-Cu Maxwell trace/lifting controls; no solver dispatch.

The exact 0.25 um homogeneous cube isolates finite-thickness volume accuracy.
All six faces receive the analytical tangential electric trace, including the
nonzero lateral trace. This is not a current-sheet, contact or RFIC model.
Existing topology, mixed assembly and source defaults are unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass
import itertools
import math
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from . import fem_nedelec2_topology60 as topology

SCHEMA = 'metaclaw.enriched-finite-copper-skin-control/1'
THICKNESS_M = .25e-6
FREQUENCY_HZ = 60e9
EPSILON_F_M = 8.8541878188e-12
MU_H_M = 1.25663706127e-6
SIGMA_S_M = 5.8e7
OMEGA = 2 * math.pi * FREQUENCY_HZ
GAMMA = np.sqrt(1j * OMEGA * MU_H_M * (SIGMA_S_M + 1j * OMEGA * EPSILON_F_M))


def definition():
    return dict(schema=SCHEMA, thickness_m=THICKNESS_M, frequency_hz=FREQUENCY_HZ,
        epsilon_F_m=EPSILON_F_M, mu_H_m=MU_H_M, conductivity_S_m=SIGMA_S_M,
        convention='exp(+j omega t), RMS', intervals=[2,3,4],
        boundary_moment_orders=[8,12], comparison_orders=[6,8],
        boundary_quadrature_relative=1e-12, comparison_quadrature_relative=1e-8,
        original_numerical_relative=1e-10, physical_E_H_loss_flux_relative=.02,
        boundary_interpolation_relative=.02, adjacent_E_H_loss_relative=.02,
        boundary='all six faces: exact analytical tangential E moment lifting',
        contact_qualified=False, physical_fixture_qualified=False, native_execution=False)


def amplitudes():
    """Columns are left, right, and a separately prescribed coherent boundary."""
    return np.asarray([[1,0,1/math.sqrt(2)],
        [0,1,np.exp(1j*math.pi/3)/math.sqrt(2)]],np.complex128)


def _budget(budget,required):
    if type(budget) is not int or budget<=0:raise ValueError('Explicit positive integer byte budget required')
    if required>budget:raise MemoryError('Skin control prospective aggregate byte admission failed')


def reference_fields(points_m, *, memory_budget_bytes):
    if (not isinstance(points_m,np.ndarray) or points_m.dtype!=np.float64
        or points_m.ndim!=2 or points_m.shape[1]!=3):
        raise ValueError('Explicit float64 physical point rows required')
    _budget(memory_budget_bytes,points_m.nbytes+len(points_m)*1024+2**20)
    if (not np.isfinite(points_m).all() or np.any(points_m<0)
        or np.any(points_m>THICKNESS_M)):
        raise ValueError('Finite points inside the unchanged cube required')
    x=points_m[:,0,None];a,b=amplitudes();den=np.sinh(GAMMA*THICKNESS_M)
    e=(np.sinh(GAMMA*(THICKNESS_M-x))*a+np.sinh(GAMMA*x)*b)/den
    derivative=GAMMA*(-np.cosh(GAMMA*(THICKNESS_M-x))*a+np.cosh(GAMMA*x)*b)/den
    E=np.zeros((len(x),3,3),np.complex128);H=E.copy()
    E[:,1,:]=e;H[:,2,:]=1j*derivative/(OMEGA*MU_H_M)
    if not np.isfinite(E).all() or not np.isfinite(H).all():raise ValueError('Nonfinite analytical Maxwell fields')
    return E,H


def exact_integrals():
    """Closed exponential integrals, independent of tetrahedron quadrature."""
    a,b=amplitudes();q=GAMMA*THICKNESS_M;den=2*np.sinh(q)
    coefficients=np.stack(((b-a*np.exp(-q))/den,(a*np.exp(q)-b)/den))
    rates=np.asarray([GAMMA,-GAMMA]);moment=np.empty((2,2),np.complex128)
    for i,j in itertools.product(range(2),repeat=2):
        r=rates[i]+rates[j].conjugate()
        moment[i,j]=THICKNESS_M if r==0 else np.expm1(r*THICKNESS_M)/r
    def squared(c):
        value=np.einsum('is,ij,js->s',c,moment,c.conj())*THICKNESS_M**2
        if (not np.isfinite(value).all() or np.any(value.real<=0)
            or np.any(abs(value.imag)>1e-13*value.real)):
            raise ValueError('Nonpositive or nonreal analytical squared integral')
        return value.real
    e2=squared(coefficients)
    h2=squared(1j*rates[:,None]*coefficients/(OMEGA*MU_H_M))
    E,H=reference_fields(np.asarray([[0,0,0],[THICKNESS_M,0,0]],np.float64),memory_budget_bytes=2**20+4096)
    incoming=THICKNESS_M**2*(E[0,1]*H[0,2].conj()-E[1,1]*H[1,2].conj())
    volume_power=SIGMA_S_M*e2+1j*OMEGA*(MU_H_M*h2-EPSILON_F_M*e2)
    return dict(E_squared_integral=e2,H_squared_integral=h2,joule_W=SIGMA_S_M*e2,
        inward_power_VA=incoming,volume_power_VA=volume_power,
        attenuation_depth_m=1/GAMMA.real)


def positive_rule(order,dimension):
    if type(order) is not int or order not in (6,8,12) or dimension not in (1,2,3):
        raise ValueError('Frozen positive Gauss/Duffy rule required')
    x,w=np.polynomial.legendre.leggauss(order);x=(x+1)/2;w=w/2
    if dimension==1:return x[:,None],w
    if dimension==2:
        u,v=np.meshgrid(x,x,indexing='ij');a,b=np.meshgrid(w,w,indexing='ij')
        return np.column_stack((u.ravel(),((1-u)*v).ravel())),(a*b*(1-u)).ravel()
    u,v,z=np.meshgrid(x,x,x,indexing='ij');a,b,c=np.meshgrid(w,w,w,indexing='ij')
    return np.column_stack((u.ravel(),((1-u)*v).ravel(),((1-u)*(1-v)*z).ravel())),(a*b*c*(1-u)**2*(1-v)).ravel()


def structured_mesh(intervals):
    """n=1 is source algebra control only; physical frozen levels are2,3,4."""
    if type(intervals) is not int or intervals not in (1,2,3,4):raise ValueError('Frozen structured interval count required')
    n=intervals;grid=np.linspace(0,THICKNESS_M,n+1,dtype=np.float64)
    nodes=np.asarray(list(itertools.product(grid,repeat=3)),np.float64)
    def index(a):return (a[0]*(n+1)+a[1])*(n+1)+a[2]
    tetra=[]
    for corner in itertools.product(range(n),repeat=3):
        for axes in itertools.permutations(range(3)):
            p=np.asarray(corner,np.int64);row=[index(p)]
            for axis in axes:p=p.copy();p[axis]+=1;row.append(index(p))
            tetra.append(row)
    return nodes,np.asarray(tetra,np.int64)


def _system_bytes(system):
    if not isinstance(system,topology.TinySystem):raise ValueError('Original enriched topology system required')
    if system.frequency_hz!=FREQUENCY_HZ:raise ValueError('Frozen frequency required')
    nt=len(system.tetrahedra)
    if nt not in (6,48,162,384):raise ValueError('Only original frozen cube control sizes admitted')
    if (len(system.free_electric)!=system.full_integer_curl.shape[1]
        or not np.array_equal(system.free_electric,np.arange(len(system.free_electric)))):
        raise ValueError('Nonzero lifting requires original unconstrained electric space')
    return int(system.estimated_workspace_bytes)


def boundary_moments(system,*,order,memory_budget_bytes,checkpoint=None):
    """Original global edge/face moments, not field values at mesh vertices."""
    base=_system_bytes(system);ne=len(system.free_electric)
    _budget(memory_budget_bytes,base+ne*3*32+16*2**20)
    if type(order) is not int or order not in (8,12):raise ValueError('Frozen boundary quadrature order8 or12 required')
    for local in system.local:
        if (local['epsilon_F_m']!=EPSILON_F_M or local['mu_H_m']!=MU_H_M
            or local['conductivity_S_m']!=SIGMA_S_M):raise ValueError('Original homogeneous copper material required')
    exterior=[i for i,entries in enumerate(system.face_owners) if len(entries)==1]
    edges=set()
    for i in exterior:
        xyz=system.nodes_m[system.faces[i]]
        if not any(np.all(xyz[:,axis]==bound) for axis in range(3) for bound in (0,THICKNESS_M)):
            raise ValueError('Every exterior triangle must belong to the exact cube')
        edges.update(tuple(sorted(e)) for e in itertools.combinations(map(int,system.faces[i]),2))
    edge_index={tuple(map(int,e)):i for i,e in enumerate(system.edges)}
    ep,ew=positive_rule(order,1);fp,fw=positive_rule(order,2)
    values={}
    for edge in sorted(edges):
        if checkpoint:checkpoint()
        i=edge_index[edge];a,b=system.nodes_m[list(edge)];t=b-a
        xyz=a+ep*t
        # Convex combinations can round one endpoint-plane coordinate one ulp
        # outward. Here identical endpoint coordinates are set identically by
        # the affine formula (zero tangent), so no clipping/projection is used.
        E,_=reference_fields(xyz,memory_budget_bytes=memory_budget_bytes-base)
        trace=np.einsum('pcs,c->ps',E,t)
        values[2*i]=np.einsum('p,ps->s',ew*(1-ep[:,0]),trace)
        values[2*i+1]=np.einsum('p,ps->s',ew*ep[:,0],trace)
    offset=2*len(system.edges)
    for i in exterior:
        if checkpoint:checkpoint()
        a,b,c=system.nodes_m[system.faces[i]];u=b-a;v=c-a
        E,_=reference_fields(a+fp[:,0,None]*u+fp[:,1,None]*v,memory_budget_bytes=memory_budget_bytes-base)
        for k,t in enumerate((u,v)):
            values[offset+2*i+k]=np.einsum('p,pcs,c->s',fw,E,t)
    ids=np.asarray(sorted(values),np.int64);g=np.asarray([values[i] for i in ids],np.complex128)
    if not np.isfinite(g).all():raise ValueError('Nonfinite prescribed electric moments')
    return dict(dofs=ids,values=g,order=order,exterior_faces=np.asarray(exterior,np.int64),
        field_amplitudes_V_m=amplitudes(),source_semantics='prescribed tangential E, not current',
        physical_fixture_qualified=False)


@dataclass(frozen=True)
class LiftedSystem:
    original: topology.TinySystem
    prescribed_dofs: np.ndarray
    prescribed_values: np.ndarray
    free_electric: np.ndarray
    unknown_rows: np.ndarray
    operator: sparse.csr_matrix
    sources: np.ndarray
    observations: sparse.csr_matrix
    view: object
    estimated_workspace_bytes: int


def lift(system,trace,*,memory_budget_bytes):
    base=_system_bytes(system);ne=len(system.free_electric);n=system.operator.shape[0]
    if not isinstance(trace,dict) or 'dofs' not in trace or 'values' not in trace:raise ValueError('Original boundary trace record required')
    ids=trace['dofs'];g=trace['values']
    if (not isinstance(ids,np.ndarray) or ids.dtype!=np.int64 or ids.ndim!=1
        or not isinstance(g,np.ndarray) or g.dtype!=np.complex128 or g.shape!=(len(ids),3)):
        raise ValueError('Explicit original electric boundary indices and three columns required')
    estimate=base+system.operator.nnz*64+n*3*16*12+16*2**20
    _budget(memory_budget_bytes,estimate)
    if (len(ids)==0 or np.any(ids<0) or np.any(ids>=ne) or np.any(np.diff(ids)<=0)
        or not np.isfinite(g).all()):raise ValueError('Ordered distinct finite boundary moments required')
    expected=[];edges={}
    for i,e in enumerate(system.edges):edges[tuple(map(int,e))]=i
    for i,owners in enumerate(system.face_owners):
        if len(owners)!=1:continue
        expected.extend((2*len(system.edges)+2*i,2*len(system.edges)+2*i+1))
        for e in itertools.combinations(map(int,system.faces[i]),2):
            j=edges[tuple(sorted(e))];expected.extend((2*j,2*j+1))
    if not np.array_equal(ids,np.asarray(sorted(set(expected)),np.int64)):
        raise ValueError('Complete all-six-face trace moments required')
    free=np.setdiff1d(np.arange(ne,dtype=np.int64),ids,assume_unique=True)
    unknown=np.concatenate((free,np.arange(ne,n,dtype=np.int64)))
    A=system.operator[unknown][:,unknown].tocsr()
    b=-np.asarray(system.operator[unknown][:,ids]@g)
    if not np.isfinite(b).all() or np.any(np.linalg.norm(b,axis=0)==0):raise ValueError('Finite nonzero lifted RHS columns required')
    C=sparse.csr_matrix((np.ones(3,complex),(np.arange(3),np.arange(3))),shape=(3,len(unknown)))
    view=SimpleNamespace(operator=A,electric_size=len(free),material_block=system.L[free][:,free].tocsr(),
        incidence=system.integer_curl[:,free].tocsr(),inverse_curl_metric=system.inverse_curl_metric)
    return LiftedSystem(system,ids.copy(),g.copy(),free,unknown,A,b,C,view,estimate)


def recover_pair(lifted,high,low,*,memory_budget_bytes):
    if not isinstance(lifted,LiftedSystem):raise ValueError('Original bound lifting required')
    shape=(len(lifted.unknown_rows),3)
    if any(not isinstance(a,np.ndarray) or a.dtype!=np.complex128 or a.shape!=shape for a in (high,low)):
        raise ValueError('Both original complex128 three-source state components required')
    n=lifted.original.operator.shape[0]
    _budget(memory_budget_bytes,lifted.estimated_workspace_bytes+high.nbytes+low.nbytes+n*3*32)
    if not np.isfinite(high).all() or not np.isfinite(low).all():raise ValueError('Finite paired states required')
    h=np.zeros((n,3),np.complex128);l=h.copy()
    h[lifted.unknown_rows]=high;l[lifted.unknown_rows]=low
    h[lifted.prescribed_dofs]=lifted.prescribed_values
    return h,l


def reaction_power(boundary_values,reaction):
    """Inward RMS complex work from original SI electric boundary reactions."""
    if any(not isinstance(a,np.ndarray) or a.dtype!=np.complex128 or a.ndim!=2 or a.shape[1]!=3 for a in (boundary_values,reaction)):
        raise ValueError('Explicit complex three-source boundary arrays required')
    if reaction.shape!=boundary_values.shape or not np.isfinite(boundary_values).all() or not np.isfinite(reaction).all():
        raise ValueError('Finite matching original boundary reactions required')
    value=np.conj(np.sum(boundary_values.conj()*reaction,axis=0)/(1j*OMEGA))
    if not np.isfinite(value).all():raise ValueError('Nonfinite derived source work')
    return value


def paired_polynomials(system, high, low, *, memory_budget_bytes, checkpoint=None, chunk_cells=64):
    """Complete frozen-cube coefficient banks, using existing bounded kernels.

    This does not infer a solution or equation pass. Every original local map,
    both state parts and actual auxiliary magnetic coefficients are retained.
    The larger result is storage only; observations still use at most64 cells.
    """
    from . import fem_nedelec2_polynomial60 as polynomial
    from . import fem_nedelec2_retained60 as retained
    base=_system_bytes(system);nt=len(system.tetrahedra);shape=(system.operator.shape[0],3)
    if type(chunk_cells) is not int or not 1<=chunk_cells<=64:raise ValueError('Explicit bounded chunk size required')
    if any(not isinstance(v,np.ndarray) or v.dtype!=np.complex128 or v.shape!=shape for v in (high,low)):
        raise ValueError('Complete original three-source paired state headers required')
    resident=base+high.nbytes+low.nbytes+nt*3*54*32+nt*3*1024
    _budget(memory_budget_bytes,resident+256*2**20)
    prepared=retained.PreparedLocalPairs(sparse.vstack(system.extraction,format='csr'),system.free_electric,
        high,low,memory_budget_bytes=memory_budget_bytes)
    dets=np.asarray([abs(v['det_J']) for v in system.local],np.float64)
    record=None;integrals={};lower={};bounds={}
    for first in range(0,nt,chunk_cells):
        if checkpoint:checkpoint()
        ids=np.arange(first,min(first+chunk_cells,nt),dtype=np.int64)
        h,l=prepared.extract(ids,memory_budget_bytes=memory_budget_bytes-resident,checkpoint=checkpoint)
        block=polynomial.build([system.local[i] for i in ids],h,l,memory_budget_bytes=memory_budget_bytes-resident,checkpoint=checkpoint)
        ib=polynomial.squared_integrals(block,dets[ids],memory_budget_bytes=memory_budget_bytes-resident,checkpoint=checkpoint)
        lb=retained.energy_lower_bounds(block,ib,dets[ids],memory_budget_bytes=memory_budget_bytes-resident)
        bb=retained.residual_l2_upper_bounds(block,dets[ids]/6,amplitudes()[:,2],
            memory_budget_bytes=memory_budget_bytes-resident,checkpoint=checkpoint)
        if record is None:
            record={k:(np.empty((nt,)+v.shape[1:],v.dtype) if isinstance(v,np.ndarray) else v) for k,v in block.items()}
            integrals={k:np.empty((nt,)+v.shape[1:],v.dtype) for k,v in ib.items()}
            lower={k:{part:np.empty((nt,)+value.shape[1:],value.dtype) for part,value in v.items()} for k,v in lb.items()}
            bounds={k:(np.empty((nt,)+v.shape[1:],v.dtype) if isinstance(v,np.ndarray) else v) for k,v in bb.items()}
        for k,v in block.items():
            if isinstance(v,np.ndarray):record[k][ids]=v
        for k,v in ib.items():integrals[k][ids]=v
        for k,v in lb.items():
            for part,value in v.items():lower[k][part][ids]=value
        for k,v in bb.items():
            if isinstance(v,np.ndarray):bounds[k][ids]=v
    return dict(record=record,integrals=integrals,lower=lower,bounds=bounds,absolute_determinants=dets,
        complete_cells=nt,source_count=3,all_original_local_coefficients_rebound=True,solution_qualified=False)
