"""Independent analytic wave and boundary corruption controls."""
import numpy as np
import pytest
from scipy import sparse
from metaclaw_solvers.rfic_inverse.yee_power60 import boundary_operator, outward_power


def wave(n):
    # A lossy +x wave: Ey=e^(-(alpha+j beta)x), Hz=(beta-j alpha)Ey.
    # Units choose omega*mu=1. This checks the sign/placement against continuous
    # E cross H*, not a second implementation of the sparse commutator.
    x=np.linspace(0.,1.,n+1);d=np.diff(x);mid=(x[:-1]+x[1:])/2
    rows=[];cols=[];values=[]
    for i in range(n):
        if i>0:rows.append(i);cols.append(i-1);values.append(-1/d[i])
        if i<n-1:rows.append(i);cols.append(i);values.append(1/d[i])
    c=sparse.csr_matrix((values,(rows,cols)),shape=(n,n-1))
    a=.25;b=.75
    clip=lambda lo,hi:np.maximum(0.,np.minimum(hi,b)-np.maximum(lo,a))/(hi-lo)
    we=clip(mid[:-1],mid[1:]);wh=clip(x[:-1],x[1:])
    e=np.exp(-(0.7+2j)*x[1:-1])[:,None]
    h=((2-.7j)*np.exp(-(.7+2j)*mid))[:,None]
    exact=2*(np.exp(-1.4*b)-np.exp(-1.4*a))
    return c,d,we,wh,e,h,exact


def test_lossy_wave_sign_and_second_order_convergence():
    errors=[]
    for n in (24,48,96):
        c,d,we,wh,e,h,exact=wave(n)
        k=boundary_operator(c,d,we,wh,memory_budget_bytes=2**20)
        got=outward_power(k,e,e*0,h,h*0)
        errors.append(abs(got['real_outward_W'][0]-exact)/abs(exact))
        # H=(2-.7j)E, so E H* has positive imaginary/real ratio .35.
        assert abs(got['complex_outward_VA'][0]-exact*(1+.35j))/abs(exact)<.002
        assert got['real_outward_W'][0]<0 # Passive enclosed loss, inward flux.
        assert not got['physical_eligibility'] and not got['native_evidence_verified']
        assert k.nnz<c.nnz/3 # Interior entries disappear before projection.
    assert errors[-1]<1e-4
    assert errors[0]/errors[1]>3.9 and errors[1]/errors[2]>3.9


def test_high_low_states_all_enter_and_reversed_h_is_rejected_by_physical_sign():
    c,d,we,wh,e,h,exact=wave(48)
    k=boundary_operator(c,d,we,wh,memory_budget_bytes=2**20)
    expected=outward_power(k,e,e*0,h,h*0)['complex_outward_VA']
    got=outward_power(k,e*0,e,h*0,h)['complex_outward_VA']
    np.testing.assert_allclose(got,expected,rtol=1e-14,atol=0)
    bad=outward_power(k,e,e*0,-h,h*0)['real_outward_W'][0]
    assert bad>0 and abs(bad-exact)/abs(exact)>1.9


def test_uniform_region_has_no_interior_boundary():
    c,d,we,wh,e,h,_=wave(24)
    k=boundary_operator(c,d,np.ones_like(we),np.ones_like(wh),memory_budget_bytes=2**20)
    assert k.nnz==0
    np.testing.assert_array_equal(outward_power(k,e,e*0,h,h*0)['real_outward_W'],[0])


@pytest.mark.parametrize('kind',['negative_volume','fraction','complex','nan','budget','shape'])
def test_invalid_metrics_rejected(kind):
    c,d,we,wh,_,_,_=wave(24);budget=2**20
    if kind=='negative_volume':d[0]=-1
    elif kind=='fraction':we[0]=1.001
    elif kind=='complex':d=d.astype(complex)
    elif kind=='nan':wh[0]=np.nan
    elif kind=='budget':budget=1
    elif kind=='shape':we=we[:-1]
    with pytest.raises((ValueError,MemoryError)):
        boundary_operator(c,d,we,wh,memory_budget_bytes=budget)


def test_missing_field_column_rejected():
    c,d,we,wh,e,h,_=wave(24)
    k=boundary_operator(c,d,we,wh,memory_budget_bytes=2**20)
    with pytest.raises(ValueError,match='Complete finite'):
        outward_power(k,e,e*0,h[:-1],h[:-1]*0)
