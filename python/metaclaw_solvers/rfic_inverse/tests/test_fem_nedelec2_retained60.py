from itertools import permutations
import numpy as np
import pytest
from scipy import sparse
from metaclaw_solvers.rfic_inverse import fem_nedelec2_retained60 as retained
from metaclaw_solvers.rfic_inverse import fem_nedelec2_polynomial60 as poly
from metaclaw_solvers.rfic_inverse import fem_nedelec2_60 as element
from metaclaw_solvers.rfic_inverse.fem_nedelec2_fixture60 import positive_volume_rule
from metaclaw_solvers.rfic_inverse.charge_correction60 import paired_product

BUDGET=2**30


def test_prepared_pairs_admits_real_global_width_by_memory_and_indices():
    columns=575958
    free=np.arange(columns-20,columns,dtype=np.int64)
    p=sparse.csr_matrix((np.ones(20,np.int64),free,np.arange(21,dtype=np.int64)),shape=(20,columns))
    high=(np.arange(96).reshape(32,3)+1j).astype(np.complex128);low=high*2**-54
    prepared=retained.PreparedLocalPairs(p,free,high,low,memory_budget_bytes=BUDGET)
    a,b=prepared.extract(np.array([0],np.int64),memory_budget_bytes=BUDGET)
    assert np.array_equal(a[0],high) and np.array_equal(b[0],low)


def test_prepared_pairs_cell_dimension_is_memory_admitted_not_old_fixture_limit():
    nt=42468;rows=20*nt
    p=sparse.csr_matrix((np.ones(rows,np.int64),np.zeros(rows,np.int32),np.arange(rows+1,dtype=np.int32)),shape=(rows,1))
    high=np.zeros((1+12*nt,1),np.complex128);low=np.zeros_like(high)
    high[-12:]=2+3j;low[-12:]=2**-55
    prepared=retained.PreparedLocalPairs(p,np.array([0],np.int64),high,low,memory_budget_bytes=BUDGET)
    a,b=prepared.extract(np.array([nt-1],np.int64),memory_budget_bytes=BUDGET)
    assert np.array_equal(a[0,20:],high[-12:]) and np.array_equal(b[0,20:],low[-12:])


@pytest.mark.parametrize('corruption',['missing_pointer','float_indices','outside_column','negative_pointer','empty_row','stale_canonical_flag'])
def test_prepared_pair_invalid_index_storage_cannot_use_cached_canonical_flag(corruption):
    p=sparse.eye(20,dtype=np.int64,format='csr');_=p.has_canonical_format
    if corruption=='missing_pointer':p.indptr=np.array([],np.int32)
    elif corruption=='float_indices':p.indices=p.indices.astype(float)
    elif corruption=='outside_column':p.indices[0]=20
    elif corruption=='negative_pointer':p.indptr[1]=-1
    elif corruption=='empty_row':p.indptr[1]=0
    else:
        p=sparse.csr_matrix((np.ones(21,np.int64),np.r_[0,1,np.arange(1,20)],np.r_[0,np.arange(2,22)]),shape=(20,20))
        _=p.has_canonical_format;p.indices[:2]=[1,0]
    with pytest.raises(ValueError):
        retained.PreparedLocalPairs(p,np.arange(20,dtype=np.int64),np.ones((32,1),complex),np.zeros((32,1),complex),memory_budget_bytes=BUDGET)


def test_wide_prepared_pair_budget_refuses_before_scans(monkeypatch):
    p=sparse.csr_matrix((np.ones(20,np.int64),np.arange(20,dtype=np.int64),np.arange(21,dtype=np.int64)),shape=(20,2**33))
    monkeypatch.setattr(np,'isfinite',lambda *_:(_ for _ in ()).throw(AssertionError('unadmitted full-bank scan')))
    with pytest.raises(MemoryError):
        retained.PreparedLocalPairs(p,np.arange(20,dtype=np.int64),np.ones((32,1),complex),np.zeros((32,1),complex),memory_budget_bytes=BUDGET)


@pytest.mark.parametrize('ns,free_dtype',[(1,np.int64),(3,np.int64),(17,np.int64),(3,np.int32)])
def test_prepared_used_columns_exact_original_pairs_and_snapshot(ns,free_dtype):
    # Mixed rows, empty constrained rows, signed two-entry face moments.
    rr=np.repeat(np.arange(40),2);cc=np.tile(np.arange(2),40)+np.repeat(2*np.arange(40)%86,2)
    P=sparse.coo_matrix((np.tile([1,-1],40),(rr,cc)),shape=(40,90),dtype=np.int64).tocsr()
    free=np.arange(3,89,3,dtype=free_dtype);rng=np.random.default_rng(91)
    h=(rng.normal(size=(len(free)+24,ns))+1j*rng.normal(size=(len(free)+24,ns))).astype(complex)
    l=h*2**-55;oldh=h.copy();oldl=l.copy();prepared=retained.PreparedLocalPairs(P,free,h,l,memory_budget_bytes=BUDGET)
    h[:]=0;l[:]=0;P.data[:]=1
    ids=np.array([1,0],np.int64);a,b=prepared.extract(ids,memory_budget_bytes=BUDGET)
    for out,index in enumerate(ids):
        matrix=prepared.extraction[20*index:20*(index+1)][:,free].astype(complex)
        for first in range(0,ns,4):
            end=min(first+4,ns);eh,el=paired_product(matrix,oldh[:len(free),first:end],oldl[:len(free),first:end],memory_budget_bytes=BUDGET)
            assert np.array_equal(a[out,:20,first:end].view(np.uint64),eh.view(np.uint64))
            assert np.array_equal(b[out,:20,first:end].view(np.uint64),el.view(np.uint64))
        assert np.array_equal(a[out,20:],oldh[len(free)+12*index:len(free)+12*(index+1)])


def test_fully_constrained_cell_keeps_empty_electric_projection():
    P=sparse.csr_matrix((np.ones(20,np.int64),(np.arange(20),np.zeros(20,int))),shape=(20,2))
    h=np.ones((13,3),complex);prepared=retained.PreparedLocalPairs(P,np.array([1],np.int64),h,h*2**-55,memory_budget_bytes=BUDGET)
    a,b=prepared.extract(np.array([0],np.int64),memory_budget_bytes=BUDGET)
    assert not np.any(a[:,:20]) and not np.any(b[:,:20])
    assert np.all(a[:,20:]==1)


def test_prepare_admission_before_any_finite_scan(monkeypatch):
    P=sparse.csr_matrix((np.ones(20,np.int64),(np.arange(20),np.zeros(20,int))),shape=(20,2));h=np.zeros((13,3),complex)
    monkeypatch.setattr(np,'isfinite',lambda *a,**k:(_ for _ in ()).throw(AssertionError('premature scan')))
    with pytest.raises(MemoryError):retained.PreparedLocalPairs(P,np.array([1],np.int64),h,h,memory_budget_bytes=64)


@pytest.mark.parametrize('order',list(permutations(range(4))))
def test_signed_skewed_full_polynomial_bounds_dominate_independent_quadrature(order):
    nodes=np.array([[0.,0.,0.],[1.3,.1,0.],[.2,1.1,.3],[.1,-.1,1.7]])[list(order)]*1e-6
    local=element.local_matrices(nodes,frequency_hz=60e9,epsilon_F_m=8.854e-12,mu_H_m=1.256e-6,conductivity_S_m=5.8e7)
    rng=np.random.default_rng(2);h=(rng.normal(size=(1,32,3))+1j*rng.normal(size=(1,32,3))).astype(complex);l=h*2**-55
    record=poly.build([local],h,l,memory_budget_bytes=BUDGET);points,weights=positive_volume_rule();fields=poly.evaluate(record,points,memory_budget_bytes=BUDGET)
    w=np.array([1,1j],complex)/np.sqrt(2);vol=np.array([local['volume_m3']]);bound=retained.residual_l2_upper_bounds(record,vol,w,memory_budget_bytes=BUDGET)
    actual=vol[:,None]*np.einsum('q,tqcs->ts',weights,abs(fields['H_auxiliary']-fields['H_integer_curl'])**2)
    assert np.all(bound['auxiliary_vs_curl_squared_upper']>=actual)
    for name in poly.FIELDS:
        diff=fields[name][...,2]-np.einsum('tqci,i->tqc',fields[name][...,:2],w)
        actual=vol*np.einsum('q,tqc->t',weights,abs(diff)**2)
        assert np.all(bound[name+'_coherent_squared_upper']>=actual)
    energy=poly.squared_integrals(record,6*vol,memory_budget_bytes=BUDGET)
    lower=retained.energy_lower_bounds(record,energy,6*vol,memory_budget_bytes=BUDGET)
    for name in poly.FIELDS:
        actual=vol[:,None]*np.einsum('q,tqcs->ts',weights,abs(fields[name])**2)
        assert np.all(lower[name]['lower']<=actual)
        assert np.all(lower[name]['lower']>0)


def test_low_part_residual_and_coherent_cancellation_not_erased():
    local=element.local_matrices(np.eye(4,3,dtype=float),frequency_hz=60e9,epsilon_F_m=1e-11,mu_H_m=1e-6)
    z=np.zeros((1,32,3),complex);record=poly.build([local],z,z,memory_budget_bytes=BUDGET)
    for name in poly.FIELDS:
        record[name+'_high'][:]=2**50
        record[name+'_low'][...,2]=2**-20*(1+1j)
    record['H_integer_curl_low'][:]=0
    bound=retained.residual_l2_upper_bounds(record,np.array([1.]),np.array([.5,.5],complex),memory_budget_bytes=BUDGET)
    assert bound['auxiliary_vs_curl_squared_upper'][0,2]>0
    assert bound['E_coherent_squared_upper'][0]>0
    record['E_low'][:]=0
    zero=retained.residual_l2_upper_bounds(record,np.array([1.]),np.array([.5,.5],complex),memory_budget_bytes=BUDGET)
    assert zero['E_coherent_squared_upper'][0]==0


def test_underflow_range_refuses_a_false_certificate():
    local=element.local_matrices(np.eye(4,3,dtype=float),frequency_hz=60e9,epsilon_F_m=1e-11,mu_H_m=1e-6)
    z=np.zeros((1,32,3),complex);record=poly.build([local],z,z,memory_budget_bytes=BUDGET)
    record['E_low'][0,0,0,0]=1e-300
    with pytest.raises(ValueError,match='normal IEEE'):
        retained.residual_l2_upper_bounds(record,np.array([1.]),np.array([.5,.5],complex),memory_budget_bytes=BUDGET)
