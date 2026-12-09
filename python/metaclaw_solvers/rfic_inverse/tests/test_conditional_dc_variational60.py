"""Independent P1 current/work controls; no full-layout solve or native model."""
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import conditional_dc60 as dc
from metaclaw_solvers.rfic_inverse.tests.test_conditional_dc60 import slab,assemble

def rotated():
    args=list(slab((5.8e7,5.8e7),1e-6));angle=.43;c,s=np.cos(angle),np.sin(angle)
    args[0]=args[0]@np.array([[c,-s,0],[s,c,0],[0,0,1.]]).T+np.array([2e-6,-3e-6,1e-6])
    return assemble(args)

def test_analytic_constant_shift_fails_assembled_current_and_passes_cell_lift():
    # A non-power-of-two common offset exercises rounded products as well as
    # the sparse sum; the earlier dyadic offset canceled exactly in this mesh.
    system=rotated();u=np.full((system.operator.shape[0],1),1e12+.1)
    legacy=system.operator[system.interior_count:]@u
    # This is the actual legacy assembled observation on an analytic zero-E
    # state. It is retained as the failure witness, not relabeled native data.
    assert np.max(np.abs(legacy))>1e-10
    out=dc.cell_variational_flux(system,u,memory_budget_bytes=2**30)
    np.testing.assert_array_equal(out['contact_currents_A'],0.)
    np.testing.assert_array_equal(out['per_cell_joule_W'],0.)
    np.testing.assert_array_equal(out['independent_joule_gram'],0.)

@pytest.mark.parametrize('sigmas',[(5.,10.),(5.8e7,5.8e7),(.1,100.)])
@pytest.mark.parametrize('scale',[1.,1e-6])
def test_exact_series_conduction_current_and_independent_energy(sigmas,scale):
    system=assemble(slab(sigmas,scale));x=np.linalg.solve(system.interior_operator.toarray(),system.terminal_rhs)
    original=dc.read_responses(system,x,memory_budget_bytes=2**30)
    out=dc.read_responses_variational(system,x,memory_budget_bytes=2**30)
    expected=scale/(.5/sigmas[0]+.5/sigmas[1])*np.array([[1.,-1.],[-1.,1.]])
    np.testing.assert_allclose(out['G_S'],expected,rtol=1e-12,atol=1e-15*np.max(np.abs(expected)))
    np.testing.assert_allclose(out['independent_joule_gram'],expected,rtol=1e-12)
    np.testing.assert_allclose(out['per_cell_basis_joule_W'].sum(axis=0),np.diag(expected),rtol=1e-12)
    np.testing.assert_array_equal(out['assembled_terminal_row_G_S'],original['G_S'])
    assert out['assembled_metrics']==original['metrics'] and out['metrics']['numerical_gates_passed']
    assert out['original_operator_modified'] is False and out['native_executed'] is False

def test_mixed_drive_shift_and_sign_without_resolved_basis_or_gram_substitution():
    system=assemble(slab((5.,5.)))
    # At equal conductivity the exact linear potential is x-coordinate.
    n=system.operator.shape[0];u=np.empty((n,2));u[:system.interior_count]=[.5,-.5]
    u[system.interior_count:]=[[0.,0.],[1.,-1.]]
    before=u.copy();out=dc.cell_variational_flux(system,u,memory_budget_bytes=2**30)
    shifted=dc.cell_variational_flux(system,u+2**30,memory_budget_bytes=2**30)
    np.testing.assert_allclose(out['contact_currents_A'],[[-5.,5.],[5.,-5.]],rtol=1e-14)
    np.testing.assert_array_equal(shifted['contact_currents_A'],out['contact_currents_A'])
    np.testing.assert_array_equal(shifted['independent_joule_gram'],out['independent_joule_gram'])
    np.testing.assert_array_equal(u,before)
    # Nonharmonic trial state: contact indicator work need not equal the trial
    # energy. This distinguishes this observer from replacing flux by a Gram.
    corrupt=u.copy();corrupt[0,0]+=.2
    bad=dc.cell_variational_flux(system,corrupt,memory_budget_bytes=2**30)
    assert not np.isclose(float([0.,1.]@bad['contact_currents_A'][:,0]),bad['independent_joule_gram'][0,0],rtol=1e-8)

def test_wrong_original_solution_still_fails_unchanged_equation_gate():
    system=assemble();x=np.linalg.solve(system.interior_operator.toarray(),system.terminal_rhs);x[0,0]+=.1
    out=dc.read_responses_variational(system,x,memory_budget_bytes=2**30)
    assert not out['metrics']['numerical_gates_passed']
    assert out['metrics']['maximum_original_relative_residual']>.01

def test_byte_admission_and_cancel_before_scan(monkeypatch):
    system=assemble();u=np.zeros((system.operator.shape[0],2))
    with monkeypatch.context() as patch:
        patch.setattr(dc.np,'isfinite',lambda *a,**k:(_ for _ in ()).throw(AssertionError('early scan')))
        with pytest.raises(MemoryError):dc.cell_variational_flux(system,u,memory_budget_bytes=1)
        with pytest.raises(MemoryError):dc.read_responses_variational(system,u[:system.interior_count],memory_budget_bytes=1)
    with pytest.raises(RuntimeError,match='cancelled'):
        dc.cell_variational_flux(system,u,memory_budget_bytes=2**30,checkpoint=lambda:(_ for _ in ()).throw(RuntimeError('cancelled')))

@pytest.mark.parametrize('bad',['complex','wrong_rows','nonfinite','too_many'])
def test_complete_input_refusals(bad):
    system=assemble();u=np.zeros((system.operator.shape[0],2))
    if bad=='complex':u=u.astype(complex)
    if bad=='wrong_rows':u=u[:-1]
    if bad=='nonfinite':u[0,0]=np.nan
    if bad=='too_many':u=np.zeros((system.operator.shape[0],33))
    with pytest.raises(ValueError):dc.cell_variational_flux(system,u,memory_budget_bytes=2**30)
