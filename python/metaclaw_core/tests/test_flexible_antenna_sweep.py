"""Pure request/port algebra and frequency summary guards, without a solver."""
from copy import deepcopy
import math

import pytest

from metaclaw_core.flexible_antenna_contract import default_project
from metaclaw_core import flexible_antenna_sweep as c


def request():
    return {'project': default_project('wire'), 'state_index': 15, 'frequencies_hz': [2e9, 2.4e9, 3e9]}


def sample(index=0, reactance=-10.):
    z = complex(50, reactance)
    s = (z-50)/(z+50)
    pair = lambda v: [v.real, v.imag]
    return {'sample_id': f'{index+1:032x}', 'model': 'wire', 'state_index': 15, 'curvature_m_inv': 0.,
            'point_index': index, 'frequency_hz': request()['frequencies_hz'][index],
            'z_in_ohm': pair(z), 's11': pair(s), 'voltage_v': pair(10*(1+s)), 'current_a': pair(.2*(1-s)),
            's11_db': None if s == 0 else 20*math.log10(abs(s)), 'accepted_power_w': 1-abs(s)**2,
            'true_relative_residual': 1e-12, 'solve_elapsed_s': .1, 'solver_policy': {
                'fixture': 'pure-control-seam', 'model': 'wire', 'backend_id': 'flex_wire_mom_v1',
                'geometry_model_id': 'ideal_wire_v1', 'postprocessing': 'port_only', 'scientifically_qualified': False,
                'phasor_convention': 'peak_exp(+j*omega*t)', 'reference_ohm': 50., 'incident_power_w': 1., 'true_residual_limit': 1e-8},
            'status': 'computed_unqualified', 'converged': True,
            'diagnostics': {'frequency_hz': request()['frequencies_hz'][index], 'curvature_m_inv': 0.,
                            'postprocessing': 'port_only', 'fields_computed': False, 'radiation_computed': False}}


@pytest.mark.parametrize('frequencies', [[], [2e9], [2e9]*42, [2e9, 2e9], [3e9, 2e9], [True, 2e9], [1e9, float('nan')], [1e9, 4e9+1]])
def test_bounded_frequency_axis(frequencies):
    with pytest.raises(ValueError): c.validate_request({**request(), 'frequencies_hz': frequencies})


def test_project_stays_fixed_24ghz():
    value = request()
    value['project']['frequency_hz'] = 3e9
    with pytest.raises(ValueError): c.validate_request(value)


@pytest.mark.parametrize('key,value', [('point_index', True), ('state_index', 14), ('model', 'printed'),
    ('frequency_hz', 2.5e9), ('curvature_m_inv', 1.), ('converged', 1), ('status', 'qualified'),
    ('true_relative_residual', 1e-5), ('solve_elapsed_s', -1.), ('s11', [0., 0.]),
    ('voltage_v', [0., 0.]), ('accepted_power_w', 2.), ('s11_db', -100.), ('sample_id', 'bad')])
def test_point_refuses_changed_binding_algebra_or_scope(key, value):
    point = sample()
    point[key] = value
    with pytest.raises(ValueError): c.validate_sample(point, request(), 0)


def test_exact_match_has_null_db_and_separate_sampled_zero():
    point = sample(0, 0.)
    assert c.validate_sample(point, request(), 0) == point
    summary = c.summarize([point], 3)
    assert summary['best_sampled_match']['s11_db'] is None
    assert summary['reactance_zero_crossings'][0]['kind'] == 'sample_zero'
    assert not summary['complete']


def test_resonance_bracket_is_distinct_from_sampled_best_and_request_boundary():
    points = [sample(0, -30.), sample(1, 10.)]
    summary = c.summarize(points, 3)
    assert summary['best_sampled_match']['point_index'] == 1
    assert not summary['best_sampled_match']['at_sweep_boundary']
    crossing = summary['reactance_zero_crossings'][0]
    assert crossing['kind'] == 'linear_interpolation'
    assert crossing['frequency_hz'] == 2.3e9
    assert crossing['lower_frequency_hz'] == 2e9 and crossing['upper_frequency_hz'] == 2.4e9


def test_duplicate_solution_and_nonprefix_rejected():
    a, b = sample(), sample(1)
    b['sample_id'] = a['sample_id']
    with pytest.raises(ValueError): c.validate_samples([a, b], request())
    with pytest.raises(ValueError): c.validate_samples([sample(1)], request())


def test_status_sequence_exact_request_and_summary_binding():
    value = c.initial_sequence(request(), 'a'*12)
    value['samples'] = [sample()]
    value['point_source_run_ids'] = ['a'*12]
    value['summary'] = c.summarize(value['samples'], 3)
    assert c.validate_sequence(value, request(), 'a'*12) == value
    bad = deepcopy(value)
    bad['summary']['complete'] = True
    with pytest.raises(ValueError): c.validate_sequence(bad, request(), 'a'*12)
    value['phase'] = 'complete'
    with pytest.raises(ValueError): c.validate_sequence(value, request(), 'a'*12)


def test_diagnostics_must_remain_bounded_and_port_only():
    value = sample()
    value['diagnostics']['fields_computed'] = True
    with pytest.raises(ValueError): c.validate_sample(value, request(), 0)
    value = sample()
    value['diagnostics']['padding'] = 'a'*17000
    with pytest.raises(ValueError): c.validate_sample(value, request(), 0)
