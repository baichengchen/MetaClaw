"""Manufactured staggered fields; not native field or amplifier evidence."""
import math
import numpy as np
import pytest
from scipy import sparse
from metaclaw_solvers.rfic_inverse.field_observations60 import (
    component_shapes,point_projector,collocated_point_projector,project_points,
    closed_box_quadrature,electric_dual_volumes,volume_ohmic_loss,surface_complex_power,power_balance,EPSILON_0,
)


def axes():
    return [np.asarray([0.,.3,.7,1.4,2.2,3.]),np.asarray([-.1,.2,.8,1.1,1.8,2.8]),
            np.asarray([-1.,-.4,.1,.5,.9,1.7,2.1])]


def staggered_coordinates(a):
    centers=[(v[:-1]+v[1:])/2 for v in a]
    result=[]
    for c in range(6):
        coords=[centers[q] if (q==c%3 if c<3 else q!=c%3) else a[q][1:-1] for q in range(3)]
        result.append(np.column_stack([v.ravel(order='F') for v in np.meshgrid(*coords,indexing='ij')]))
    return result


def test_native_component_offsets_and_collocation_reproduce_all_trilinear_fields():
    a=axes();coords=staggered_coordinates(a);points=np.asarray([[.45,.5,.25],[1.6,1.4,.7],[.7,.8,.5]])
    def field(x,c):return (c+1)*(1+.2j)*(1+2*x[:,0]-3*x[:,1]+x[:,2]+x[:,0]*x[:,1]*x[:,2])
    native=np.concatenate([field(x,c) for c,x in enumerate(coords)])
    actual=(collocated_point_projector(a,points)@native).reshape(-1,6)
    np.testing.assert_allclose(actual,np.column_stack([field(points,c) for c in range(6)]),rtol=2e-14,atol=2e-14)
    assert [len(v) for v in coords]==[math.prod(s) for s in sum((list(s) for s in component_shapes(a)),[])]


def test_whitney_edge_and_face_fields_reproduce_their_distinct_polynomial_spaces():
    a=axes();coords=staggered_coordinates(a);points=np.asarray([[.45,.5,.25],[1.6,1.4,.7]])
    def field(x,c):
        axis=c%3
        if c>=3:return (2.+3j)*(c+1)*(1+x[:,axis])
        u,v=[q for q in range(3) if q!=axis]
        return (2.+3j)*(c+1)*(1+x[:,u]+x[:,v]+x[:,u]*x[:,v])
    actual=(point_projector(a,points)@np.concatenate([field(x,c) for c,x in enumerate(coords)])).reshape(-1,6)
    np.testing.assert_allclose(actual,np.column_stack([field(points,c) for c in range(6)]),rtol=1e-14)


def test_compensated_projection_does_not_discard_low_state_before_observation():
    a=[np.arange(5.) for _ in range(3)];es,hs=component_shapes(a)
    ne=sum(math.prod(s) for s in es);nh=sum(math.prod(s) for s in hs)
    operator=sparse.vstack((sparse.eye(ne,format='csr',dtype=complex),sparse.csr_matrix((nh,ne),dtype=complex)),format='csr')
    points=np.asarray([[1.5,1.5,1.5]])
    row=point_projector(a,points).getrow(0);ids=row.indices;weights=row.data
    hi=np.zeros((ne,1),complex);lo=hi.copy()
    hi[ids[0]]=1e16/weights[0];hi[ids[1]]=-1e16/weights[1];lo[ids[0]]=1./weights[0]
    actual=project_points(a,points,operator,hi,lo,basis='whitney')
    assert actual[0,0,0]==1.
    assert (row[:,:ne]@(hi+lo))[0,0]==0.


def test_closed_surface_area_divergence_and_clipped_component_volume_are_independent():
    a=axes();quad=closed_box_quadrature(a,[1,1,1],[4,4,4]);bounds=np.asarray(quad['bounds_m']);size=bounds[3:]-bounds[:3]
    area=2*sum(size[q]*size[(q+1)%3] for q in range(3));volume=math.prod(size)
    assert quad['weights_m2'].sum()==pytest.approx(area,rel=1e-14)
    moment=np.einsum('ni,nj,n->ij',quad['outward_normals'],quad['points_m'],quad['weights_m2'])
    np.testing.assert_allclose(moment,volume*np.eye(3),atol=1e-13)
    volumes=electric_dual_volumes(a,bounds_m=bounds);sizes=[math.prod(s) for s in component_shapes(a)[0]]
    offset=0
    for n in sizes:
        assert volumes[offset:offset+n].sum()==pytest.approx(volume,rel=1e-14);offset+=n
    # Uniform complex E/H carry nonzero directional power, but no net power
    # through a closed volume. Orientation errors cannot cancel this control.
    eh=np.tile(np.asarray([1+2j,3-1j,2j,.1j,.2,.4-.2j])[None,:,None],(len(quad['points_m']),1,2))
    np.testing.assert_allclose(surface_complex_power(eh,quad),0.,atol=1e-13)


def test_clipped_passive_volume_power_counts_conductivity_once_with_complex_rms_fields():
    a=axes();bounds=[.5,.4,0.,1.8,1.6,.8];volume=1.3*1.2*.8
    n=sum(math.prod(s) for s in component_shapes(a)[0]);f=60e9;sigma=3.
    epsilon=np.full(n,2.-1j*sigma/(2*np.pi*f*EPSILON_0))
    high=np.full((n,2),1.+2j);low=np.full_like(high,1e-8+2e-8j)
    loss=volume_ohmic_loss(a,epsilon,f,high,low,bounds_m=bounds)
    np.testing.assert_allclose(loss,3*volume*sigma*5*(1+1e-8)**2,rtol=1e-14)
    balance=power_balance(loss+3j,np.full(2,3j),loss)
    np.testing.assert_allclose(balance['relative_error'],0.,atol=1e-14)
    assert not balance['physical_qualification']


@pytest.mark.parametrize('kind',['point_outside','nonfinite','bad_axis','quadrature_budget','bad_box','negative_material'])
def test_unsupported_or_incomplete_observations_fail_closed(kind):
    a=axes()
    with pytest.raises(ValueError):
        if kind=='point_outside':collocated_point_projector(a,[[10.,0.,0.]])
        elif kind=='nonfinite':point_projector(a,[[1.,1.,float('nan')]])
        elif kind=='bad_axis':point_projector([a[0][::-1],a[1],a[2]],[[1.,1.,1.]])
        elif kind=='quadrature_budget':closed_box_quadrature(a,[1,1,1],[4,4,4],maximum_points=2)
        elif kind=='bad_box':electric_dual_volumes(a,bounds_m=[1,1,1,0,0,0])
        else:
            n=sum(math.prod(s) for s in component_shapes(a)[0])
            volume_ohmic_loss(a,np.full(n,1.+1j),60e9,np.ones((n,1)),np.zeros((n,1)))


@pytest.mark.parametrize('kind',['complex_weight','complex_normal','empty_surface','empty_sources'])
def test_surface_power_rejects_nonphysical_geometry_and_empty_evidence(kind):
    field=np.ones((1,6,1),complex);quad=dict(weights_m2=np.ones(1),outward_normals=np.asarray([[1.,0.,0.]]))
    if kind=='complex_weight':quad['weights_m2']=np.asarray([1.+1j])
    elif kind=='complex_normal':quad['outward_normals']=np.asarray([[1.+1j,0.,0.]])
    elif kind=='empty_surface':
        field=np.empty((0,6,1),complex);quad=dict(weights_m2=np.empty(0),outward_normals=np.empty((0,3)))
    else:field=np.empty((1,6,0),complex)
    with pytest.raises(ValueError):surface_complex_power(field,quad)
