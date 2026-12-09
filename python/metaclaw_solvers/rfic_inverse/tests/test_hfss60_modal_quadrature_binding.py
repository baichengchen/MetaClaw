"""Portable geometry/roundoff controls; original native files stay in evidence."""
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import hfss60_modal_results as r,hfss60_modal_calibration as m


def test_original_weights_survive_independent_gauss_area_and_all_exactness_moments():
    q=m.quadrature_plan();w=np.nextafter(q['weights_m2'],np.inf)
    assert not np.array_equal(w,q['weights_m2'])
    accepted=r.retained_quadrature(q['points_m'],w)
    assert np.array_equal(accepted['weights_m2'],w)
    assert accepted['binding']['maximum_roundoff_bound_fraction']<1
    assert accepted['binding']['scientific_tolerances_changed'] is False


@pytest.mark.parametrize('defect',['area','balanced','negative','nan','bool','reordered_points','empty'])
def test_corrupt_geometry_weights_are_not_amended_to_match(defect):
    q=m.quadrature_plan();p=q['points_m'];w=q['weights_m2'].copy()
    if defect=='area':w*=1.00001
    elif defect=='balanced':w[0]+=1e-12;w[1]-=1e-12
    elif defect=='negative':w[0]=-w[0]
    elif defect=='nan':w[0]=np.nan
    elif defect=='bool':w=w.astype(bool)
    elif defect=='reordered_points':p=p[::-1].copy()
    else:w=w[:0]
    with pytest.raises(ValueError):r.retained_quadrature(p,w)


def test_projection_roundoff_covers_reduction_cancellation_not_physical_error():
    q=m.quadrature_plan();sl=slice(0,32);p=q['points_m'][sl];w=q['weights_m2'][sl]
    e=np.zeros((32,3),complex);h=e.copy()
    e[:,2]=np.tile([1e8+1e8j,-1e8-1e8j,1,-1],8);h[:,1]=2-3j
    reference=m.project_plane(p,w,e,h,normalization='native_peak')
    bounds=r.projection_roundoff_bounds(p,w,e,h,normalization='native_peak')
    for key in bounds:
        expected=np.asarray(reference[key]);bound=np.asarray(bounds[key])
        actual=np.asarray(expected.copy()+bound/4)
        assert r.require_projection_binding(actual,expected,bound,key)<=.251
        with pytest.raises(ValueError,match='arithmetic bound'):
            r.require_projection_binding(np.asarray(expected+bound*4+1e-7),expected,bound,key)


@pytest.mark.parametrize('defect',['nan','wrong_shape','zero_bound_nonzero','negative_bound'])
def test_projection_array_binding_refuses_missing_or_nonfinite_data(defect):
    expected=np.ones(2,complex);actual=expected.copy();bound=np.full(2,1e-12)
    if defect=='nan':actual[0]=np.nan
    elif defect=='wrong_shape':actual=actual[:1]
    elif defect=='zero_bound_nonzero':bound[:]=0;actual[0]+=1e-12
    else:bound[:]=-1e-12
    with pytest.raises(ValueError):r.require_projection_binding(actual,expected,bound,defect)
