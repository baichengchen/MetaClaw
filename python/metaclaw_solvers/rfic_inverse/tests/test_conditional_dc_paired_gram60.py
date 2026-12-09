"""Independent paired volume energy and fixed-operator correction controls."""
from decimal import Decimal,localcontext
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import conditional_dc60 as dc
from metaclaw_solvers.rfic_inverse.tests.test_conditional_dc60 import slab,assemble
from metaclaw_solvers.rfic_inverse.tests.test_conditional_dc_cell_action60 import decimal_action


def test_all26_low_only_affine_fields_exact_volume_gram():
    system=assemble(slab((5.,5.)));n=system.operator.shape[0];nc=26
    coefficients=np.arange(-13,13,dtype=float)*1e-6
    h=np.full((n,nc),2.**40);l=np.empty_like(h)
    for node,reduced in enumerate(system.node_to_reduced):l[reduced]=system.nodes_m[node,0]*coefficients
    before_h=h.copy();before_l=l.copy()
    out=dc.cell_variational_gram(system,h,l,memory_budget_bytes=2**30)
    expected=5*np.outer(coefficients,coefficients)
    np.testing.assert_allclose(out['independent_joule_gram'],expected,rtol=1e-13,atol=1e-24)
    np.testing.assert_allclose(out['per_cell_basis_joule_W'].sum(axis=0),np.diag(expected),rtol=1e-13,atol=1e-24)
    np.testing.assert_array_equal(h,before_h);np.testing.assert_array_equal(l,before_l)
    without=dc.cell_variational_gram(system,h,np.zeros_like(l),memory_budget_bytes=2**30)
    np.testing.assert_array_equal(without['independent_joule_gram'],0.)
    assert out['both_state_parts_consumed_before_differences'] and not out['physical_qualification']


def test_cross_column_gram_against_independent_decimal90_physical_work():
    system=assemble(slab((5.8e7,3.7),1e-6));n=system.operator.shape[0]
    h=np.full((n,3),2.**40);l=np.sin(np.arange(n*3).reshape(n,3))*.01
    expected,_=decimal_action(system,h,l)
    with localcontext() as ctx:
        ctx.prec=90
        gram=np.array([[float(sum((Decimal.from_float(l[r,i])*expected[r][j] for r in range(n)),Decimal(0))) for j in range(3)] for i in range(3)])
    out=dc.cell_variational_gram(system,h,l,memory_budget_bytes=2**30)
    np.testing.assert_allclose(out['independent_joule_gram'],gram,rtol=1e-13,atol=np.linalg.norm(gram)*1e-14)
    action=dc.cell_variational_action(system,h,l,memory_budget_bytes=2**30)
    energy=action['independent_cell_joule_high_W']+action['independent_cell_joule_low_W']
    np.testing.assert_allclose(np.diag(out['independent_joule_gram']),energy,rtol=1e-13)


def test_one_physical_defect_correction_preserves_original_matrix_and_boundaries():
    system=assemble(slab((5.,10.)));ni=system.interior_count
    operator=system.interior_operator.toarray();saved=operator.copy()
    x=np.linalg.solve(operator,system.terminal_rhs);x[0,0]+=.01
    h=np.vstack((x,np.eye(2)));l=np.zeros_like(h)
    old=dc.cell_variational_action(system,h,l,memory_budget_bytes=2**30)
    rhs=-(old['high'][:ni]+old['low'][:ni]);correction=np.linalg.solve(operator,rhs)
    _,add,_,_=dc._cell_pair_arithmetic();h[:ni],l[:ni]=add(h[:ni],l[:ni],correction,0.)
    new=dc.cell_variational_action(system,h,l,memory_budget_bytes=2**30)
    assert np.linalg.norm(new['high'][:ni])<1e-12*np.linalg.norm(old['high'][:ni])
    np.testing.assert_array_equal(h[ni:],np.eye(2));np.testing.assert_array_equal(l[ni:],0.)
    np.testing.assert_array_equal(operator,saved)
    assert np.linalg.norm(operator@(h[:ni]+l[:ni])-system.terminal_rhs)<1e-12


def test_pair_gram_early_admission_and_invalid_low(monkeypatch):
    system=assemble();h=np.zeros((system.operator.shape[0],2));l=h.copy()
    with monkeypatch.context() as p:
        p.setattr(np,'isfinite',lambda *a:(_ for _ in ()).throw(AssertionError('scan')))
        with pytest.raises(MemoryError):dc.cell_variational_gram(system,h,l,memory_budget_bytes=1)
    with pytest.raises(ValueError):dc.cell_variational_gram(system,h,l.astype(complex),memory_budget_bytes=2**30)
    with pytest.raises(RuntimeError,match='cancel'):
        dc.cell_variational_gram(system,h,l,memory_budget_bytes=2**30,checkpoint=lambda:(_ for _ in ()).throw(RuntimeError('cancel')))
