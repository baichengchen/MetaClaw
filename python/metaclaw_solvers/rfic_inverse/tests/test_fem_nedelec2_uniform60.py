import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import fem_nedelec2_topology60 as t
from metaclaw_solvers.rfic_inverse import fem_nedelec2_source_refined60 as f
from metaclaw_solvers.rfic_inverse import fem_nedelec2_coarse60 as old


def patch(n):
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])*1e-6
    return np.vstack([x+[i*3e-6,0,0] for i in range(n)]),np.arange(4*n,dtype=np.int64).reshape(n,4)


def params(n):return dict(frequency_hz=60e9,epsilon_F_m=np.full(n,8.8541878188e-12),
    mu_H_m=np.full(n,1.25663706127e-6),conductivity_S_m=np.arange(n,dtype=float)*5.8e7)


@pytest.mark.parametrize('n',[1,2,64])
def test_same_original_coefficients_and_order_as_retained_policy(n):
    x,c=patch(n);kw=params(n)
    a=t.assemble_uniform(x,c,policy=t.UniformAssemblyPolicy(2**30),**kw)
    b=f.assemble_space(x,c,policy=f.EnrichedSourceAssemblyPolicy(),memory_budget_bytes=2**30,**kw)
    for key in ('operator','L','integer_curl','full_integer_curl','integer_gradient_times6',
                'full_permittivity_mass','full_conductivity_mass','inverse_curl_metric'):
        left,right=getattr(a,key),getattr(b,key)
        assert left.shape==right.shape
        for part in ('data','indices','indptr'):np.testing.assert_array_equal(getattr(left,part),getattr(right,part))


@pytest.mark.parametrize('budget',[False,0,-1,1.5])
def test_explicit_positive_integer_byte_policy(budget):
    with pytest.raises(ValueError):t.UniformAssemblyPolicy(budget)


def test_admit_before_finite_scan_and_preserve_legacy_bounds(monkeypatch):
    x,c=patch(2)
    def refuse(*args,**kwargs):raise AssertionError('Scan before byte admission')
    monkeypatch.setattr(np,'isfinite',refuse)
    with pytest.raises(MemoryError):t.assemble_uniform(x,c,policy=t.UniformAssemblyPolicy(1),**params(2))
    assert f.EnrichedSourceAssemblyPolicy().maximum_tetrahedra==90363
    assert old.EnrichedCoarseAssemblyPolicy().maximum_full_electric==271446
    with pytest.raises(ValueError):t.assemble_tiny(*patch(65),memory_budget_bytes=2**30,**params(65))


@pytest.mark.parametrize('bad',['dtype','shape','index'])
def test_type_dimension_and_actual_index_refusals(bad):
    x,c=patch(2)
    if bad=='dtype':c=c.astype(np.int32)
    elif bad=='shape':c=c[:,:3]
    else:c[0,0]=999
    with pytest.raises(ValueError):t.assemble_uniform(x,c,policy=t.UniformAssemblyPolicy(2**30),**params(2))


def test_policy_cannot_be_mutated_after_construction():
    p=t.UniformAssemblyPolicy(2**30);object.__setattr__(p,'memory_budget_bytes',True)
    with pytest.raises(ValueError):t.assemble_uniform(*patch(1),policy=p,**params(1))


def test_caps_follow_actual_complex_dimensions_before_scans(monkeypatch):
    x,c=patch(1);materials=tuple(params(1)[k] for k in ('epsilon_F_m','mu_H_m','conductivity_S_m'))
    with pytest.raises(ValueError):t.uniform_assembly_admission(x,c,materials,{'bad':np.tile([[0,1,2]],(5,1)).astype(np.int64)},policy=t.UniformAssemblyPolicy(2**30))
    result=t.uniform_assembly_admission(x,c,materials,None,policy=t.UniformAssemblyPolicy(2**30))
    assert result['limits']==(4,1,20,12,1)
    assert result['estimated_workspace_bytes']>=128*2**20+512*2**10
