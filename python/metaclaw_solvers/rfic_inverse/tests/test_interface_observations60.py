"""Manufactured field controls only; no native physics evidence from these tests."""
from copy import deepcopy
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.interface60 import compile_electrode_control
from metaclaw_solvers.rfic_inverse.interface_observations60 import control_observation_plan,observe_control_fields
from metaclaw_solvers.rfic_inverse.pngf60 import grid,GridPolicy
from metaclaw_solvers.rfic_inverse.field_observations60 import EPSILON_0

STAMP='2026-09-25T08:00:00.000+00:00'


@pytest.fixture(scope='module')
def fixture():
    record=compile_electrode_control(created_at=STAMP)
    axes,*_=grid(record['scene'],policy=GridPolicy(maximum_interior_step_um=(2.,2.,1.)))
    return record,axes


def test_surface_material_sides_are_exact_and_source_sheet_is_outside(fixture):
    record,axes=fixture;plan=control_observation_plan(record,axes)
    for control in plan['controls']:
        area=0.;normal=np.zeros(3);feed_area=0.
        for patch in control['surface']['patches']:
            sample=control['samples'][patch['id']];a=sample['weights_m2'].sum();area+=a
            normal+=a*np.array(patch['normal'])
            if patch['role']=='feed':
                feed_area+=a
                assert np.all(sample['conductivity_S_m']==5.8e7)
                assert np.all(sample['epsilon_real_F_m']==EPSILON_0)
            else:
                below=sample['points_m'][:,2]<0
                assert np.array_equal(sample['conductivity_S_m'],np.where(below,5.,0.))
                assert np.allclose(sample['epsilon_real_F_m']/EPSILON_0,np.where(below,11.9,1.))
        width=np.array(control['bounds_m'])[3:]-control['bounds_m'][:3]
        assert area==pytest.approx(2*(width[0]*width[1]+width[0]*width[2]+width[1]*width[2]))
        assert abs(normal).max()<1e-25 and feed_area==pytest.approx(2e-12)
        assert control['bounds_m'][1]>1e-6


def test_manufactured_complex_feed_flux_sign_displacement_and_both_state_components(fixture,monkeypatch):
    record,axes=fixture;high=np.array([[2+1j]]);low=np.array([[1e-10j]])
    calls=[]
    def projection(a,points,operator,h,l,**kw):
        assert h is high and l is low;calls.append(len(points))
        fields=np.zeros((len(points),6,3),complex);fields[:,1,:]=1+2j
        return fields
    monkeypatch.setattr('metaclaw_solvers.rfic_inverse.interface_observations60.project_points',projection)
    monkeypatch.setattr('metaclaw_solvers.rfic_inverse.interface_observations60.volume_ohmic_loss',lambda *a,**k:np.zeros(3))
    norm=dict(amplitude='rms',convention='exp_positive_j_omega_t',raw_voltage_V=[[1.,1.,1.]],
        raw_current_A=[[1.,1.,1.]],reference_voltage_rms_V=[[1.,1.,1.]],reference_current_rms_A=[[1.,1.,1.]])
    result=observe_control_fields(record,axes,None,high,low,None,60e9,np.ones((3,3)),normalization=norm)
    expected=(5.8e7+2j*np.pi*60e9*EPSILON_0)*(1+2j)*2e-12
    assert calls
    for row in result['controls']:
        assert row['flux']['feed_current_into_A']==pytest.approx(np.full((1,3),expected))
        assert np.allclose(row['sampled_interior_voltage_drop_V'],abs(1+2j)*2.5e-6)
    assert result['native_evidence_verified'] is False and result['physical_eligibility'] is False


def test_native_or_geometry_provenance_is_never_inferred(fixture):
    record,axes=fixture
    changed=deepcopy(record);changed['eligible_for_amplifier']=True
    with pytest.raises(ValueError,match='differs'):control_observation_plan(changed,axes)
    bad=compile_electrode_control(created_at=STAMP,halo_um=1.)
    with pytest.raises(ValueError,match='finite EPI exterior'):control_observation_plan(bad,axes,offset_um=1.)
    with pytest.raises(ValueError,match='Prospective'):control_observation_plan(record,axes,offset_um=2.)
    with pytest.raises(ValueError,match='basis'):control_observation_plan(record,axes,basis='fitted')
    assert control_observation_plan(record,axes,basis='whitney')['field_basis']=='whitney'
