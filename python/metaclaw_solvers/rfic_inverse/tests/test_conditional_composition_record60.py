"""Conditional diagnostic composition controls, never physical RF evidence."""
from copy import deepcopy

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import coupling60
from metaclaw_solvers.rfic_inverse.tests.test_conditional_coupling60 import manufactured
from metaclaw_solvers.rfic_inverse.tests.test_conditional_native_bias60 import control


def single_frequency(values):
    values = deepcopy(values)
    passive, devices = values[3], values[4]
    for item in [passive, *devices]:
        for key in ('frequencies_hz', 'voltage_basis_rms_V', 'current_basis_into_rms_A',
                    'original_equation_residual', 'source_current_relative_error',
                    'power_balance_relative_error', 'Y_S'):
            if key in item:
                item[key] = item[key][2:3].copy()
    return values


def test_record_accepts_one_frequency_but_defers_band_and_qualification(manufactured):
    values = single_frequency(manufactured)
    values[3]['source_current_relative_error'] = None
    values[3]['power_balance_relative_error'] = np.full((1, 17), .03)
    result = coupling60.evaluate_conditional(*values, gate_policy='record')
    assert result['S'].shape == (1, 2, 2)
    assert result['metrics'] is None
    assert result['metrics_status'] == 'deferred_incomplete_frozen_frequency_coverage'
    assert result['missing_optimization_frequencies_hz'] == [58e9, 59e9, 61e9, 62e9]
    assert len(result['sampled_metrics']['frequencies']) == 1
    diagnostic = result['qualification_diagnostics']
    assert diagnostic['source_current']['status'] == 'unavailable'
    assert diagnostic['source_current']['values'] is None
    assert not diagnostic['source_current']['passed']
    assert diagnostic['passive_power']['status'] == 'failed'
    assert not diagnostic['passive_power']['per_source_passed'].any()
    assert not result['eligible'] and not result['qualification_passed']
    assert not result['physical_interface_qualified']
    with pytest.raises(ValueError, match='Only admitted'):
        coupling60.rank_candidate(result)


def test_strict_default_requires_diagnostics_and_entire_frozen_band(manufactured):
    values = single_frequency(manufactured)
    with pytest.raises(ValueError, match='five frozen'):
        coupling60.evaluate_conditional(*values)
    values[3]['source_current_relative_error'] = None
    with pytest.raises(ValueError, match='Independent source current'):
        coupling60.evaluate_conditional(*values)


@pytest.mark.parametrize('failure', ['residual', 'coherence', 'passivity', 'native_equation',
                                      'current_nan', 'current_negative', 'power_shape'])
def test_record_never_bypasses_integrity_or_malformed_diagnostics(manufactured, failure):
    values = single_frequency(manufactured)
    passive = values[3]
    if failure == 'residual':
        passive['original_equation_residual'][0, 0] = 1e-9
    elif failure == 'coherence':
        passive['voltage_basis_rms_V'][0, 0, 16] += .01
    elif failure == 'passivity':
        passive['voltage_basis_rms_V'] *= -1
    elif failure == 'native_equation':
        values[4][0]['current_basis_into_rms_A'][0, 0, 0] += .01
    elif failure == 'current_nan':
        passive['source_current_relative_error'][0, 0] = np.nan
    elif failure == 'current_negative':
        passive['source_current_relative_error'][0, 0] = -.1
    else:
        passive['power_balance_relative_error'] = np.zeros((1, 16))
    with pytest.raises(ValueError):
        coupling60.evaluate_conditional(*values, gate_policy='record')


@pytest.mark.parametrize('member', ['A', 'B', 'C'])
def test_bn_bracket_preserves_original_native_terminal_equations(manufactured, member):
    values = single_frequency(manufactured)
    original_y = [item['Y_S'].copy() for item in values[4]]
    result = coupling60.evaluate_conditional(*values, gate_policy='record', substrate_convention=member)
    mapping = result['substrate_mapping']
    assert mapping['member'] == member
    assert not mapping['physical_electrodes_added'] and not mapping['physical_interface_qualified']
    assert result['terminal_basis']['contact_count'] == 26
    assert result['terminal_basis']['native_terminal_count'] == 18
    assert sum(len(o['terminal_order']) for o in result['native_terminal_observations'].values()) == 18
    assert max(o['relative_residual'].max() for o in result['native_terminal_observations'].values()) < 1e-12
    for previous, response in zip(original_y, values[4]):
        assert np.array_equal(previous, response['Y_S'])
    q = result['native_terminal_observations']['compact_Q1']
    nodes = result['composed']['node_order']
    voltages = result['composed']['node_voltage_basis_rms_V']
    record = mapping['mappings'][0]
    if member in ('A', 'C'):
        assert np.max(abs(q['voltage_relative_rms_V'][:, 3])) < 1e-12
        assert np.max(abs(voltages[:, nodes.index(record['compact_node'])]
                            - voltages[:, nodes.index(record['ac_short_to'])])) < 1e-12
    if member == 'A':
        assert len(nodes) == 28
        assert record['compact_node'] != record['existing_em_electrode']
        assert record['em_electrode_state'] == 'floating_unloaded'
    else:
        assert len(nodes) == 26
        assert record['compact_node'] == record['existing_em_electrode']


def test_bn_a_leaves_original_em_electrode_unloaded(manufactured):
    values = single_frequency(manufactured)
    result = coupling60.evaluate_conditional(*values, gate_policy='record', substrate_convention='A')
    basis = result['terminal_basis']
    contact_i = basis['contact_source_incidence'] @ result['composed']['interfaces']['physical_em']['current_into_rms_A']
    for record in result['substrate_mapping']['mappings']:
        row = basis['contact_ids'].index(record['existing_em_electrode'])
        assert np.max(abs(contact_i[:, row])) < 1e-12


@pytest.mark.parametrize('member',['A','C'])
def test_RSTAB_cross_tree_link_is_only_a_gauge_with_Q1_condition_fixed(manufactured,monkeypatch,member):
    values=single_frequency(manufactured)
    original=coupling60.evaluate_conditional(*values,gate_policy='record',substrate_convention=member)
    mapping=original['substrate_mapping'];rst=next(x for x in mapping['mappings'] if x['device_id']=='RSTAB')
    assert rst['constraint_scope']=='relative_gauge_only_between_independent_source_trees'
    assert rst['effective_compact_BN_condition']==('open' if member=='A' else 'conditional_electrode_connected_as_B')
    saved=coupling60._conditional_substrate_mapping
    def remove(scene,convention):
        result=saved(scene,convention)
        result['ac_constraints']=[x for x in result['ac_constraints'] if not x['id'].endswith('_RSTAB')]
        return result
    monkeypatch.setattr(coupling60,'_conditional_substrate_mapping',remove)
    removed=coupling60.evaluate_conditional(*values,gate_policy='record',substrate_convention=member)
    np.testing.assert_allclose(original['S'],removed['S'],rtol=0,atol=1e-12)
    for name,rows in original['composed']['interfaces'].items():
        for key in ('voltage_rms_V','current_into_rms_A'):
            np.testing.assert_allclose(rows[key],removed['composed']['interfaces'][name][key],rtol=0,atol=1e-11)
    if member=='A':
        assert np.max(abs(original['native_terminal_observations']['compact_RSTAB']['current_into_rms_A'][:,2]))<1e-12
    assert len(original['original_source_voltage_gauges'])==10
    assert original['local_voltage_gauges']==original['composed']['local_voltage_gauges']
    assert 'cross-component' in original['gauge_scope']


def test_passive_power_diagnostic_never_claims_independent_spatial_power(manufactured):
    values=single_frequency(manufactured)
    values[3]['power_evidence_scope']='original_discrete_matrix_quadratic_closure'
    # A caller's label cannot promote matrix consistency into field evidence.
    values[3]['power_field_integral_crosscheck_verified']=True
    result=coupling60.evaluate_conditional(*values,gate_policy='record')
    gate=result['qualification_diagnostics']['passive_power']
    assert gate['passed'] and gate['evidence_scope']=='original_discrete_matrix_quadratic_closure'
    assert not gate['power_field_integral_crosscheck_verified'] and not gate['qualifies_RF60_PASSIVE_POWER']
    assert not result['power_field_integral_crosscheck_verified']
    assert 'Field-integral power at a converged level' in result['admission_pending']


def test_full_band_record_mode_keeps_metrics_and_pass_flags(manufactured):
    result = coupling60.evaluate_conditional(*manufactured, gate_policy='record')
    assert result['metrics'] is not None
    assert result['missing_optimization_frequencies_hz'] == []
    assert all(g['passed'] for g in result['qualification_diagnostics'].values())
    assert not result['eligible'] and not result['qualification_passed']


@pytest.mark.parametrize('arguments', [dict(gate_policy='loose'), dict(substrate_convention='ground')])
def test_undeclared_policy_or_substrate_member_rejected(manufactured, arguments):
    with pytest.raises(ValueError):
        coupling60.evaluate_conditional(*manufactured, **arguments)


def test_exact_native_selection_never_interpolates(manufactured):
    selected = coupling60.select_native_samples(manufactured[4], [60e9])
    assert len(selected) == 6
    for original, response in zip(manufactured[4], selected):
        assert np.array_equal(response['Y_S'], original['Y_S'][2:3])
        assert response['frequency_selection']['indices'] == [2]
        assert not response['frequency_selection']['interpolation']
        assert original['Y_S'].shape[0] == 5
    with pytest.raises(ValueError, match='no exact retained'):
        coupling60.select_native_samples(manufactured[4], [60e9 + 1])


def test_bracket_reports_spread_without_claiming_robustness(manufactured):
    values = single_frequency(manufactured)
    result = coupling60.evaluate_conditional_bracket(*values, gate_policy='record')
    assert list(result['members']) == ['A', 'B', 'C']
    assert result['maximum_pairwise_absolute_S_difference'].shape == (1, 2, 2)
    assert result['gain_spread_dB'].shape == (1,)
    assert result['robust_to_bn'] is None
    assert not result['numerical_uncertainty_available']
    assert not result['eligible'] and not result['qualification_passed']
    direct = coupling60.evaluate_conditional(*values, gate_policy='record')
    assert np.array_equal(result['members']['B']['S'], direct['S'])
