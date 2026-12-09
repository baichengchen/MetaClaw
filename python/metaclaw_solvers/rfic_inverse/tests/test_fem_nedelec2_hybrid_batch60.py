"""Explicit compiled hybrid gathering against unchanged per-cell authority."""
import os
from itertools import permutations
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import fem_nedelec2_60 as element
from metaclaw_solvers.rfic_inverse import fem_nedelec2_topology60 as topology
from metaclaw_solvers.rfic_inverse import fem_nedelec2_hybrid60 as hybrid
from metaclaw_solvers.rfic_inverse.paired_csr60 import CompiledPairedCSR


@pytest.fixture(scope='module')
def backend():
    path=os.environ.get('MC_PAIRED_CSR_LIBRARY')
    if not path:pytest.skip('Explicit separately built compiled paired library required')
    return CompiledPairedCSR(path)


def prepared(flags,ns,*,caps=False,permutation=(0,1,2,3)):
    nodes=np.array([[0.,0.,0.],[1.2,.1,0.],[.2,1.1,.1],[.1,.2,1.3],[.05,.1,-1.2]])*1e-6
    tets=np.array([np.array([0,1,2,3])[list(permutation)],[0,2,1,4]],np.int64)
    plan=hybrid.plan_space(tets,node_count=5,enriched_cells=np.array(flags,bool),memory_budget_bytes=2**30)
    system=hybrid.assemble_hybrid(nodes,tets,plan,frequency_hz=60e9,epsilon_F_m=np.array([8.8541878188e-12,3.4e-11]),
        mu_H_m=np.full(2,1.25663706127e-6),conductivity_S_m=np.array([0.,5.8e7]),
        cap_faces={'cap':np.array([[0,1,3]],np.int64)} if caps else {},
        policy=hybrid.HybridAssemblyPolicy(64,1280,2048,2*2**30,10.))
    n=system.operator.shape[0];high=np.empty((n,ns),complex)
    high.real=(np.arange(n)[:,None]%3-1)*2.**54
    high.imag=(np.arange(ns)[None,:]%3-1)*2.**53
    low=(np.arange(n)[:,None]+3*np.arange(ns)[None,:])*.03125+1j*.015625*np.arange(ns)[None,:]
    return hybrid.PreparedHybridPairs(system,high,low,memory_budget_bytes=2*2**30),high,low


def bits_equal(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    assert a.tobytes()==b.tobytes()


@pytest.mark.parametrize('flags',[[False,False],[True,False],[True,True]])
@pytest.mark.parametrize('ns',[1,3,17])
@pytest.mark.parametrize('caps',[False,True])
def test_actual_three_or_twelve_auxiliary_free_caps_and_all_parts(flags,ns,caps,backend):
    p,high,low=prepared(flags,ns,caps=caps);ids=np.array([1,0],np.int64)
    original=p.extract(ids,memory_budget_bytes=2*2**30)
    batch=p.extract(ids,memory_budget_bytes=2*2**30,paired_backend=backend)
    for a,b in zip(original,batch):bits_equal(a,b)
    high[:]=0;low[:]=0
    again=p.extract(ids,memory_budget_bytes=2*2**30,paired_backend=backend)
    for a,b in zip(original,again):bits_equal(a,b)


@pytest.mark.parametrize('permutation',list(permutations(range(4))))
def test_signed_local_permutations_preserve_original_row_arithmetic(permutation,backend):
    p,_,_=prepared([True,False],17,permutation=permutation)
    ids=np.array([0,1],np.int64)
    original=p.extract(ids,memory_budget_bytes=2*2**30)
    batch=p.extract(ids,memory_budget_bytes=2*2**30,paired_backend=backend)
    for a,b in zip(original,batch):bits_equal(a,b)


def test_all_electric_dofs_constrained_retains_actual_auxiliary(backend):
    vertices=np.asarray(element.VERTICES,float);nodes=np.vstack((vertices,vertices+[3.,0,0]))*1e-6
    t=np.array([[0,1,2,3],[4,5,6,7]],np.int64);plan=hybrid.plan_space(t,node_count=8,enriched_cells=np.zeros(2,bool),memory_budget_bytes=2**30)
    s=hybrid.assemble_hybrid(nodes,t,plan,frequency_hz=60e9,epsilon_F_m=np.full(2,8.85e-12),mu_H_m=np.full(2,1.25e-6),
        conductivity_S_m=np.zeros(2),cap_faces={'closed':np.array(list(element.FACES),np.int64)},
        policy=hybrid.HybridAssemblyPolicy(64,1280,2048,2*2**30,10.))
    high=np.ones((s.operator.shape[0],17),complex);low=np.full_like(high,.125)
    p=hybrid.PreparedHybridPairs(s,high,low,memory_budget_bytes=2*2**30);ids=np.array([0],np.int64)
    actual=p.extract(ids,memory_budget_bytes=2*2**30,paired_backend=backend)
    for a,b in zip(actual,p.extract(ids,memory_budget_bytes=2*2**30)):bits_equal(a,b)
    assert np.all(actual[0][:,:20]==0) and np.any(actual[0][:,20:])


def test_explicit_backend_required_and_budget_precedes_projection(backend,monkeypatch):
    p,_,_=prepared([True,False],17);ids=np.array([0,1],np.int64)
    with pytest.raises(ValueError,match='Explicit compiled'):p.extract(ids,memory_budget_bytes=2*2**30,paired_backend=object())
    def forbidden(*args,**kwargs):raise AssertionError('Projection/scanning before byte admission')
    monkeypatch.setattr(backend,'product',forbidden)
    monkeypatch.setattr(hybrid.np,'isfinite',forbidden)
    with pytest.raises(MemoryError):p.extract(ids,memory_budget_bytes=1,paired_backend=backend)


def test_checkpoint_cancellation_and_original_snapshot_remains_usable(backend):
    p,_,_=prepared([True,False],3);ids=np.array([0,1],np.int64)
    expected=p.extract(ids,memory_budget_bytes=2*2**30)
    def stop():raise TimeoutError('Original producer budget')
    with pytest.raises(TimeoutError):p.extract(ids,memory_budget_bytes=2*2**30,checkpoint=stop,paired_backend=backend)
    for a,b in zip(expected,p.extract(ids,memory_budget_bytes=2*2**30,paired_backend=backend)):bits_equal(a,b)
