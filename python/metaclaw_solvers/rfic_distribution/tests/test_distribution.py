import math
import numpy as np
import pytest
from metaclaw_solvers.rfic_distribution import (solve_tree, loaded_tree, tree_topology,
                                               solve_rails, solve_thermal)


@pytest.fixture(scope='module')
def tree():
    return solve_tree([60e9], beta_per_m=[2000.0], alpha_per_m=[0.0],
                      arm_length_m=math.pi/4000)


def test_matched_ideal_four_stage_tree_is_power_division_not_loss(tree):
    s = tree['S'][0]
    assert s.shape == (17, 17)
    np.testing.assert_allclose(s[1:, 0], .25, atol=1e-12)
    np.testing.assert_allclose(s, s.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(s), 0, atol=1e-12)
    assert abs(np.sum(abs(s[1:, 0])**2)-1) < 1e-12
    assert len(tree_topology()['cells']) == 15
    assert tree_topology()['outputs'][15]['channel_id'] == 'ch_15'


def test_loaded_branch_feedback_and_resistor_dissipation(tree):
    loads = np.zeros((1, 16), complex)
    loads[0, 5] = .7j
    result = loaded_tree(tree, [1], [.2], loads)
    a, b = result['incident_sqrt_w'][0], result['outgoing_sqrt_w'][0]
    np.testing.assert_allclose(b, tree['S'][0] @ a, atol=1e-12)
    np.testing.assert_allclose(a[1:], loads[0]*b[1:], atol=1e-12)
    assert abs(a[0] - .2*b[0]-1) < 1e-12
    heat = sum(result['isolation_dissipation_w'][0].values())
    assert heat > 0
    assert abs(heat-result['net_into_tree_w'][0]) < 1e-12
    assert abs(abs(a[0])**2-abs(b[0])**2-result['delivered_load_w'].sum()-heat) < 1e-12


def test_propagation_at_changed_frequency_and_declared_loss():
    result = solve_tree([59e9, 60e9, 61e9], beta_per_m=np.array([59,60,61])/60*2000,
                        alpha_per_m=[3,3,3], arm_length_m=math.pi/4000)
    assert np.max(np.linalg.svd(result['S'], compute_uv=False)) <= 1+1e-12
    assert np.sum(abs(result['S'][1,1:,0])**2) < 1
    assert not np.allclose(result['S'][0], result['S'][2])


def test_rails_nonuniform_load_and_return_with_power_balance():
    result = solve_rails(fixed_voltages={'vdd':1.2,'gnd':0}, segments=[
        {'id':'s0','p':'vdd','n':'p0','resistance_ohm':1},
        {'id':'s1','p':'vdd','n':'p1','resistance_ohm':2,'cross_section_m2':1e-12,
         'current_density_limit_a_per_m2':1e8},
        {'id':'r','p':'ret','n':'gnd','resistance_ohm':.5}], loads=[
        {'id':'pa0','p':'p0','n':'ret','current_a':.01},
        {'id':'pa1','p':'p1','n':'ret','current_a':.03}])
    assert result['node_voltages_v']['ret'] == pytest.approx(.02)
    assert result['loads'][0]['voltage_v'] == pytest.approx(1.17)
    assert result['loads'][1]['voltage_v'] == pytest.approx(1.12)
    assert result['segments'][1]['current_density_outcome'] == 'fail'
    assert abs(result['power_balance_error_w']) < 1e-14


def test_floating_supply_rejected():
    with pytest.raises(ValueError, match='singular|condition|missing'):
        solve_rails(fixed_voltages={'gnd':0}, segments=[
            {'id':'r','p':'a','n':'b','resistance_ohm':1}], loads=[
            {'id':'l','p':'a','n':'b','current_a':.01}])


def test_declared_thermal_hotspot_and_missing_model():
    result = solve_thermal(instance_ids=['pa0','pa1'], power_w=[.01,.1],
        resistance_k_per_w=[[100,20],[20,100]], ambient_k=300, source='fixture')
    assert result['temperature_k'] == {'pa0':303.0,'pa1':310.2}
    assert result['hottest_instance_id'] == 'pa1'
    with pytest.raises(ValueError):
        solve_thermal(instance_ids=['pa0','pa1'], power_w=[.01,.1],
            resistance_k_per_w=None, ambient_k=300, source='model')
    with pytest.raises(ValueError, match='positive semidefinite'):
        solve_thermal(instance_ids=['pa0','pa1'], power_w=[.01,.1],
            resistance_k_per_w=[[1,2],[2,1]], ambient_k=300, source='fixture')
