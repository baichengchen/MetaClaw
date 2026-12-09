import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.dual_current60 import dual_face_projector,project_total_current,integrate_normal_current
from metaclaw_solvers.rfic_inverse.field_observations60 import component_shapes,EPSILON_0

AXES=[np.array([-3.,-1.,0.,2.,5.,9.])*1e-6,np.array([-4.,-2.,1.,4.,8.])*1e-6,
      np.array([-5.,-2.,0.,3.,7.])*1e-6]

def face_values(fun):
    centers=[(a[:-1]+a[1:])/2 for a in AXES];result=[]
    for c in range(3):
        coordinates=[centers[q] if q==c else AXES[q][1:-1] for q in range(3)]
        grid=np.meshgrid(*coordinates,indexing='ij')
        result.append(fun(c,*grid).ravel(order='F'))
    return np.concatenate(result)

def fields(current):
    eps=2-np.linspace(.1,4,len(current))*1j
    e=current/(1j*2*np.pi*60e9*EPSILON_0*eps)
    return eps,e[:,None],np.zeros((len(e),1),complex)

def project(points,current):
    eps,hi,lo=fields(current)
    return project_total_current(AXES,points,eps,60e9,hi,lo,epsilon0_F_m=EPSILON_0)

def test_affine_normal_current_reproduced_on_nonuniform_dual_grid():
    slopes=np.array([2.,-3.,4.])*1e6;intercepts=np.array([1+2j,-3j,2-1j])
    fun=lambda c,x,y,z:intercepts[c]+slopes[c]*(x,y,z)[c]
    native=face_values(fun);points=np.array([[.2,.1,.3],[1.1,1.2,2.1],[-.2,-1.,-1.]])*1e-6
    actual=project(points,native)[:,:,0]
    np.testing.assert_allclose(actual,intercepts+points*slopes,rtol=3e-15,atol=3e-15)

def test_closed_flux_equals_independent_divergence_volume_no_half_factor():
    slopes=np.array([2+1j,-3+4j,4-2j])*1e6
    native=face_values(lambda c,x,y,z:(2-c)*np.ones_like(x)+slopes[c]*(x,y,z)[c])
    lo=np.array([-.2,-1.,-1.])*1e-6;hi=np.array([1.1,2.1,1.2])*1e-6
    points=[];normals=[];weights=[]
    for c in range(3):
        for sign in (-1,1):
            p=(lo+hi)/2;p[c]=lo[c] if sign<0 else hi[c];n=np.zeros(3);n[c]=sign
            points.append(p);normals.append(n);weights.append(np.prod(np.delete(hi-lo,c)))
    actual=integrate_normal_current(project(np.array(points),native),weights,normals)[0]
    np.testing.assert_allclose(actual,np.sum(slopes)*np.prod(hi-lo),rtol=5e-15)

def test_native_constitutive_jump_once_preserves_constant_normal_current():
    native=face_values(lambda c,x,y,z:np.full_like(x,c+1,dtype=complex)*(1+2j))
    points=np.array([[-.4,-.2,-.3],[1.4,2.,2.]])*1e-6
    np.testing.assert_allclose(project(points,native)[:,:,0],np.tile(np.arange(1,4)*(1+2j),(2,1)),rtol=3e-15)

def test_normal_trace_is_shared_at_dual_grid_plane():
    shapes,_=component_shapes(AXES);n=sum(np.prod(s) for s in shapes)
    native=np.random.default_rng(41).normal(size=n)+1j*np.random.default_rng(42).normal(size=n)
    center=(AXES[0][2]+AXES[0][3])/2
    p=np.array([[center-1e-18,.2e-6,.4e-6],[center,.2e-6,.4e-6],[center+1e-18,.2e-6,.4e-6]])
    actual=project(p,native)[:,0,0]
    np.testing.assert_allclose(actual,actual[1],rtol=0,atol=1e-11)

def test_complex_linearity_and_signed_orientation():
    native=face_values(lambda c,x,y,z:np.full_like(x,c+1))
    point=np.array([[0.,0.,0.]])*1e-6;j=project(point,native)
    plus=integrate_normal_current(j,[2e-12],[[1,0,0]])
    minus=integrate_normal_current(3j*j,[2e-12],[[-1,0,0]])
    np.testing.assert_allclose(minus,-3j*plus,rtol=1e-15)

def test_high_low_states_both_contribute():
    native=face_values(lambda c,x,y,z:np.full_like(x,c+1))
    eps,hi,lo=fields(native);lo=hi*.125
    actual=project_total_current(AXES,[[0.,0.,0.]],eps,60e9,hi,lo,epsilon0_F_m=EPSILON_0)
    np.testing.assert_allclose(actual[0,:,0],np.arange(1,4)*1.125,rtol=3e-15)

@pytest.mark.parametrize('change',['outside','complex','nan','memory'])
def test_projector_refuses_invalid_or_unbounded_input(change):
    p=np.array([[0.,0.,0.]])
    if change=='outside':p[0,0]=1
    if change=='complex':p=p.astype(complex)+1j
    if change=='nan':p[0,0]=np.nan
    with pytest.raises((ValueError,MemoryError)):
        dual_face_projector(AXES,p,memory_budget_bytes=1 if change=='memory' else 1024*1024)

@pytest.mark.parametrize('change',['active','missing','frequency','field','memory'])
def test_current_refuses_unbound_constitutive_or_field(change):
    native=face_values(lambda c,x,y,z:np.ones_like(x));eps,hi,lo=fields(native)
    if change=='active':eps[0]=1+1j
    if change=='missing':eps=eps[:-1]
    if change=='field':hi[0,0]=np.nan
    with pytest.raises((ValueError,MemoryError)):
        project_total_current(AXES,[[0.,0.,0.]],eps,0 if change=='frequency' else 60e9,hi,lo,
                              epsilon0_F_m=EPSILON_0,
                              memory_budget_bytes=1000 if change=='memory' else 2**20)


def test_native_vacuum_constant_is_explicit_and_changes_absolute_flux():
    native=face_values(lambda c,x,y,z:np.ones_like(x));eps,hi,lo=fields(native)
    source_constant=8.8541878188e-12
    result=project_total_current(AXES,[[0.,0.,0.]],eps,60e9,hi,lo,epsilon0_F_m=source_constant)
    np.testing.assert_allclose(result,source_constant/EPSILON_0,rtol=1e-15)
    with pytest.raises(TypeError):project_total_current(AXES,[[0.,0.,0.]],eps,60e9,hi,lo)
    with pytest.raises(ValueError):project_total_current(AXES,[[0.,0.,0.]],eps,60e9,hi,lo,epsilon0_F_m=0.)
