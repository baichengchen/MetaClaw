"""Conditional continuum top controls, never an Academy MUR/native claim."""
from dataclasses import replace
import math
import numpy as np
import pytest
from scipy import sparse
from metaclaw_solvers.rfic_inverse import access_boundary60 as boundary
from metaclaw_solvers.rfic_inverse import fem_nedelec2_radiation60 as radiation
from metaclaw_solvers.rfic_inverse.tests.test_access_boundary60 import make

BUDGET=2**30
NAME=boundary.CONDITIONAL_TOP_MEMBER


@pytest.fixture(scope='module')
def original():return make()


def construct(s,b):
    return boundary.conditional_top_member(s,b,member_name=NAME,memory_budget_bytes=BUDGET)


@pytest.mark.parametrize('permuted',[False,True])
def test_independent_complete_surface_work_and_only_electric_addition(permuted):
    s,b,_,_=make(permuted)
    saved=[(m.data.copy(),m.indices.copy(),m.indptr.copy()) for m in
           (s.operator,s.L,s.permittivity_mass,s.conductivity_mass,s.integer_curl,s.inverse_curl_metric)]
    member=construct(s,b);ne=s.electric_size
    assert member.comparison['passed'] and not member.comparison['response_fitted']
    assert member.metadata['top_closed'] and not member.metadata['solve_ready']
    assert not member.metadata['MUR_equivalent'] and not member.metadata['physical_qualification']
    delta=member.system.operator-s.operator
    assert delta[ne:,:].nnz==0 and delta[:ne,ne:].nnz==0
    expected=1j*2*math.pi*s.frequency_hz*member.exterior.mass_S
    np.testing.assert_array_equal((delta[:ne,:ne]-expected).toarray(),np.zeros((ne,ne)))
    rng=np.random.default_rng(902)
    h=(rng.normal(size=(ne,5))+1j*rng.normal(size=(ne,5))).astype(complex)
    h[:,4]=h[:,0]+(.2-.3j)*h[:,3];low=h*2**-54
    # Independent Cartesian quadrature, including the fixed coherent column.
    trace=member.unweighted_trace
    electric=(trace['trace']@h+trace['trace']@low).reshape(2,9,3,5)
    y=math.sqrt(boundary.ACCESS_AIR_EPSILON_F_M/boundary.ACCESS_AIR_MU_H_M)
    numerical=np.einsum('fqcs,fq->s',abs(electric)**2,trace['weights_m2'])*y
    observed=radiation.outward_power(member.exterior,h,low,memory_budget_bytes=BUDGET)
    np.testing.assert_allclose(observed['weighted_trace_power_W'].sum(axis=0),numerical,rtol=2e-14,atol=0)
    np.testing.assert_allclose(observed['imposed_admittance_poynting_W'].sum(axis=0),numerical,rtol=2e-14,atol=0)
    # A complete low-only nonzero field must survive; no high-only shortcut.
    low_only=radiation.outward_power(member.exterior,np.zeros_like(h),h,memory_budget_bytes=BUDGET)
    np.testing.assert_allclose(low_only['weighted_trace_power_W'],observed['weighted_trace_power_W'],rtol=2e-14,atol=0)
    for before,matrix in zip(saved,(s.operator,s.L,s.permittivity_mass,s.conductivity_mass,s.integer_curl,s.inverse_curl_metric)):
        for a,v in zip(before,(matrix.data,matrix.indices,matrix.indptr)):np.testing.assert_array_equal(a,v)


@pytest.mark.parametrize('change',['duplicate','name','electric','auxiliary','curl','permittivity','sigma','side','free'])
def test_changed_original_or_repeated_boundary_refused(original,change):
    s,b,_,_=original
    if change=='name':
        with pytest.raises(ValueError,match='member name'):
            boundary.conditional_top_member(s,b,member_name='MUR',memory_budget_bytes=BUDGET)
        return
    if change=='duplicate':s=construct(s,b).system
    elif change in ('electric','auxiliary','curl'):
        a=s.operator.copy();row=0 if change=='electric' else s.electric_size
        column=0 if change!='auxiliary' else s.electric_size
        a[row,column]=a[row,column]+1.;s=replace(s,operator=a)
    elif change=='permittivity':s=replace(s,permittivity_mass=s.permittivity_mass*2)
    elif change=='sigma':s=replace(s,conductivity_mass=s.permittivity_mass.copy())
    elif change=='side':b=replace(b,side_codes=np.roll(b.side_codes,1))
    elif change=='free':s=replace(s,free_electric=s.free_electric[::-1])
    with pytest.raises(ValueError):construct(s,b)


@pytest.mark.parametrize('key,value',[('epsilon_F_m',1e-11),('mu_H_m',2e-6),('conductivity_S_m',1.)])
def test_mislabeled_top_medium_rejected(original,key,value):
    s,b,_,_=original
    class WrongTop:
        def __getitem__(self,cell):
            local=dict(s.local[cell]);local[key]=value;return local
    with pytest.raises(ValueError,match='lossless medium'):
        construct(replace(s,local=WrongTop()),b)


def test_roundoff_gate_uses_absolute_products_and_refuses_injected_difference():
    a=sparse.csr_matrix([[1.,-.99999999999999],[-.99999999999999,1.]])
    envelope=sparse.csr_matrix(np.ones((2,2))*1e3)
    observed=a.copy();observed.data[0]+=1e-13
    receipt=boundary._trace_roundoff_comparison(a,observed,envelope,2)
    assert receipt['passed'] and receipt['operation_count']==8*20+8*54+64
    bad=a.copy();bad.data[0]+=.001
    with pytest.raises(ValueError,match='roundoff envelope'):
        boundary._trace_roundoff_comparison(a,bad,envelope,2)
    # A zero positive envelope never gains an arbitrary denominator floor.
    with pytest.raises(ValueError,match='roundoff envelope'):
        boundary._trace_roundoff_comparison(sparse.csr_matrix([[0.]]),sparse.csr_matrix([[1e-300]]),sparse.csr_matrix([[0.]]),1)


def test_boundary_budget_before_scans_and_cancellation(original,monkeypatch):
    s,b,_,_=original
    with monkeypatch.context() as m:
        m.setattr(np,'isfinite',lambda *a:pytest.fail('scan before memory admission'))
        with pytest.raises(MemoryError):
            boundary.conditional_top_member(s,b,member_name=NAME,memory_budget_bytes=1)
    def stop():raise TimeoutError('owned cancellation')
    with pytest.raises(TimeoutError,match='owned cancellation'):
        boundary.conditional_top_member(s,b,member_name=NAME,memory_budget_bytes=BUDGET,checkpoint=stop)


def test_injected_canonical_sign_is_rejected(original,monkeypatch):
    s,b,_,_=original;original_assemble=radiation.assemble_exterior
    def corrupt(*args,**kwargs):
        result=original_assemble(*args,**kwargs)
        return replace(result,mass_S=-result.mass_S)
    monkeypatch.setattr(radiation,'assemble_exterior',corrupt)
    with pytest.raises(ValueError,match='roundoff envelope'):construct(s,b)


@pytest.mark.parametrize('change',['offset','negative','duplicate','nan'])
def test_raw_csr_rejected_without_mutating_input(original,change):
    s,b,_,_=original;a=s.operator.copy()
    if change=='offset':a.indptr[1]=-1
    elif change=='negative':a.indices[0]=-1
    elif change=='duplicate':
        row=next(i for i in range(a.shape[0]) if a.indptr[i+1]-a.indptr[i]>1)
        first=a.indptr[row];a.indices[first+1]=a.indices[first]
    else:a.data[0]=complex(float('nan'),0)
    before=[v.copy() for v in (a.data,a.indices,a.indptr)]
    with pytest.raises(ValueError,match='CSR'):construct(replace(s,operator=a),b)
    for x,y in zip(before,(a.data,a.indices,a.indptr)):np.testing.assert_array_equal(x,y)
