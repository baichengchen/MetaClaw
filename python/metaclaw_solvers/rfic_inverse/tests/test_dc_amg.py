"""Independent scalar diffusion controls; no native PDK or RF qualification."""
import sys
import importlib.util
import numpy as np
import pytest
from scipy import sparse
from metaclaw_solvers.rfic_inverse.dc_spreading import reduce_conductors
from metaclaw_solvers.rfic_inverse.dc_amg import solve

requires_pyamg=pytest.mark.skipif(importlib.util.find_spec('pyamg') is None,
    reason='Optional explicit PyAMG5.3.0 dependency; native study retains a separate qualified control run')


def prism(name,x0,x1,sigma=5.):
    return dict(object_id=name,outer_um=[[x0,0],[x1,0],[x1,1],[x0,1]],holes_um=[],
        z_min_um=0.,thickness_um=1.,conductivity_S_m=sigma)


def contacts(length):
    return [dict(id='A',boxes_um=[[0,0,0,0,1,1]]),dict(id='B',boxes_um=[[length,0,0,length,1,1]])]


@requires_pyamg
def test_amg_uniform_prism_matches_analytic_conductance_and_direct_whole_matrix():
    bodies=[prism('a',0,1),prism('b',1,3,2.)];pins=contacts(3)
    direct=reduce_conductors(bodies,pins,max_step_um=.125,region_scope='exterior_bulk')
    iterative=reduce_conductors(bodies,pins,max_step_um=.125,region_scope='exterior_bulk',solver_method='cg_amg')
    g=1/(1e-6/(5*1e-12)+2e-6/(2*1e-12))
    assert np.asarray(iterative['G_S'])==pytest.approx(np.array([[g,-g],[-g,g]]),rel=2e-10)
    assert np.asarray(iterative['G_S'])==pytest.approx(np.asarray(direct['G_S']),rel=2e-10)
    assert iterative['checks']['normalized_linear_residual']<1e-10
    assert iterative['checks']['power_relative_error']<1e-9
    stats=iterative['sparse_solver']['component_solves'][0]['iterative_solver']
    assert stats['hierarchy_levels']>1 and stats['original_matrix_changed'] is False
    assert len(stats['terminal_solves'])==2


@requires_pyamg
def test_amg_three_terminal_spreading_and_material_contrast_agree_with_direct():
    bodies=[prism('a',0,1,5.),prism('b',1,2,.1)]
    pins=contacts(2)+[dict(id='C',boxes_um=[[.5,.25,1,1.5,.75,1]])]
    a=reduce_conductors(bodies,pins,max_step_um=.125,region_scope='exterior_bulk')
    b=reduce_conductors(bodies,pins,max_step_um=.125,region_scope='exterior_bulk',solver_method='cg_amg')
    assert np.asarray(b['G_S'])==pytest.approx(np.asarray(a['G_S']),rel=1e-9,abs=1e-17)
    assert b['checks']['power_relative_error']<1e-9
    assert len(b['sparse_solver']['component_solves'][0]['iterative_solver']['terminal_solves'])==3


@pytest.mark.parametrize('kind',['complex','asymmetric','floating','non_diffusion'])
@requires_pyamg
def test_non_spd_original_equations_are_refused(kind):
    a=sparse.csr_matrix([[2.,-1.],[-1.,2.]])
    if kind=='complex':a=a.astype(complex)
    if kind=='asymmetric':a=sparse.csr_matrix([[2.,-1.],[-.5,2.]])
    if kind=='floating':a=sparse.csr_matrix([[1.,-1.],[-1.,1.]])
    if kind=='non_diffusion':a=sparse.csr_matrix([[2.,1.],[1.,2.]])
    with pytest.raises(ValueError):solve(a,np.ones((2,1)),max_working_bytes=2**20)


@requires_pyamg
def test_false_iterative_success_does_not_bypass_original_equation_check(monkeypatch):
    monkeypatch.setattr('metaclaw_solvers.rfic_inverse.dc_amg.cg',lambda a,b,**kw:(np.zeros(len(b)),0))
    with pytest.raises(ValueError,match='original terminal equation'):
        solve(sparse.eye(3,format='csr'),np.ones((3,1)),max_working_bytes=2**20)


def test_explicit_dependency_and_static_scope_are_required(monkeypatch):
    with pytest.raises(ValueError,match='only for scalar exterior-bulk'):
        reduce_conductors([prism('a',0,1)],contacts(1),solver_method='cg_amg')
    monkeypatch.setitem(sys.modules,'pyamg',None)
    with pytest.raises(ValueError,match='dependency'):
        solve(sparse.eye(3,format='csr'),np.ones((3,1)),max_working_bytes=2**20)
    # The default historical direct route has no PyAMG dependency.
    assert reduce_conductors([prism('a',0,1)],contacts(1),max_step_um=.5)['checks']['power_relative_error']<1e-9


@requires_pyamg
def test_cancellation_and_memory_limit_are_admitted_before_hierarchy():
    a=sparse.eye(3,format='csr');b=np.ones((3,1))
    with pytest.raises(MemoryError):solve(a,b,max_working_bytes=1)
    with pytest.raises(InterruptedError):solve(a,b,max_working_bytes=2**20,cancel_check=lambda:True)
