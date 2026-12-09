"""Source-only original-equation replay and header-admission controls."""
from pathlib import Path
import zipfile
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.conditional_native_bias60 import _read_refined_npz,_replay_refined_system
from metaclaw_solvers.rfic_inverse.tests.test_conditional_dc60 import slab,assemble


def pair():
    system=assemble(slab((5.,10.)))
    # Independent analytic two-half-domain series conduction: each x=.5
    # interior node has voltage sigma_left/(sigma_left+sigma_right) for
    # unit left boundary; no numerical solver is used by this control.
    h=np.vstack((np.tile([1/3,2/3],(system.interior_count,1)),np.eye(2)))
    return system,h,np.zeros_like(h)


def test_independent_series_conduction_full_pair_replay():
    system,h,l=pair();before=system.operator.data.copy()
    out=_replay_refined_system(system,h,l,memory_budget_bytes=2**30)
    expected=(1/(.5/5+.5/10))*np.array([[1.,-1.],[-1.,1.]])
    np.testing.assert_allclose(out['G_S'],expected,rtol=1e-14)
    np.testing.assert_allclose(out['independent_joule_gram'],expected,rtol=1e-14)
    assert max(out['metrics'].values())<1e-13
    assert out['native_runs']==out['factors']==0 and not out['physical_qualification']
    np.testing.assert_array_equal(system.operator.data,before)


def test_low_part_retained_before_equation_and_field_action():
    system,h,l=pair();original=h.copy()
    h[:system.interior_count]+=2**-10;l[:system.interior_count]=-2**-10
    out=_replay_refined_system(system,h,l,memory_budget_bytes=2**30)
    expected=_replay_refined_system(system,original,np.zeros_like(l),memory_budget_bytes=2**30)
    for key in ('G_S','independent_joule_gram','original_CSR_terminal_rows_S'):
        np.testing.assert_array_equal(out[key],expected[key])
    with pytest.raises(ValueError,match='residual'):_replay_refined_system(system,h,np.zeros_like(l),memory_budget_bytes=2**30)


def test_memory_and_boundary_refusals_precede_math(monkeypatch):
    system,h,l=pair()
    with monkeypatch.context() as p:
        p.setattr(np,'isfinite',lambda *a:(_ for _ in ()).throw(AssertionError('scan')))
        with pytest.raises(MemoryError):_replay_refined_system(system,h,l,memory_budget_bytes=1)
    l[-1,0]=1e-30
    with pytest.raises(ValueError,match='Dirichlet'):_replay_refined_system(system,h,l,memory_budget_bytes=2**30)


@pytest.mark.parametrize('order',['C','F'])
def test_relocated_pair_header_and_storage_order(tmp_path,order):
    h=np.array([[1.,2.],[3.,4.]],order=order);l=np.full_like(h,1e-30)
    p=tmp_path/'state.npz';np.savez(p,high=h,low=l)
    out=_read_refined_npz(p,{'high':(2,2),'low':(2,2)},byte_limit=16384)
    np.testing.assert_array_equal(out['high'],h);np.testing.assert_array_equal(out['low'],l)
    assert out['high'].flags.f_contiguous==(order=='F')


@pytest.mark.parametrize('kind',['shape','dtype','nonfinite','duplicate','oversize'])
def test_corrupt_or_unadmitted_pair_refuses(tmp_path,kind):
    h=np.eye(2);l=np.zeros_like(h);p=tmp_path/'pair.npz'
    if kind=='shape':h=h[:1]
    if kind=='dtype':h=h.astype('float32')
    if kind=='nonfinite':l[0,0]=float('nan')
    np.savez(p,high=h,low=l)
    if kind=='duplicate':
        with zipfile.ZipFile(p,'a') as z:z.writestr('high.npy',z.read('high.npy'))
    with pytest.raises((ValueError,MemoryError)):
        _read_refined_npz(p,{'high':(2,2),'low':(2,2)},byte_limit=1 if kind=='oversize' else 16384)
