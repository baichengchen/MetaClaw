"""Switched-line phase cell: exact convention fixtures and the surrogate two-state network.

Every network here is built from declared synthetic values. Passing these
checks verifies conventions and the solver path, not a physical phase cell.
"""
import math

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.coupling import NetworkBlock, compose_networks
from metaclaw_solvers.rfic_array import phase_cell, records
from metaclaw_solvers.rfic_array.records import Blocked


def _matrix(network):
    return np.array([[[complex(z['re'], z['im']) for z in row] for row in m] for m in network['s']])


def _values(metrics, name, **scope):
    return [row for row in metrics if row['metric_id'] == name
            and all(row['conditions'].get(key) == value for key, value in scope.items())]


def _line_s21(frequency, length, surrogate):
    block = NetworkBlock('line', [('A', '0'), ('B', '0')], 'Y',
                         np.array([phase_cell.line_admittance(frequency, length, surrogate)]))
    return compose_networks([frequency], [block], [], [('A', '0'), ('B', '0')])['S'][0]


def test_series_resistance_and_off_capacitance_fixtures_match_an_independent_solve():
    # Two 3-ohm on devices in a 50-ohm system: S21 = 100/106, about 0.506 dB.
    s21 = phase_cell.series_impedance_transmission(6.0)
    assert s21 == pytest.approx(100 / 106) and -20 * math.log10(abs(s21)) == pytest.approx(0.506, abs=1e-3)
    solved = compose_networks([60e9], [], [{'id': 'R', 'kind': 'R', 'p': 'A', 'n': 'B', 'value': 6.0}],
                              [('A', '0'), ('B', '0')])['S'][0]
    assert solved[1, 0] == pytest.approx(s21) and solved[0, 0] == pytest.approx(6.0 / 106)
    # A 20 fF off capacitance at 60 GHz: |X| about 132.6 ohm and about -4.41 dB, far from an open circuit.
    z = 1 / (2j * math.pi * 60e9 * 20e-15)
    leak = phase_cell.series_impedance_transmission(z)
    assert abs(z) == pytest.approx(132.6, abs=0.1) and 20 * math.log10(abs(leak)) == pytest.approx(-4.41, abs=0.01)
    solved = compose_networks([60e9], [], [{'id': 'C', 'kind': 'C', 'p': 'A', 'n': 'B', 'value': 20e-15}],
                              [('A', '0'), ('B', '0')])['S'][0]
    assert solved[1, 0] == pytest.approx(leak)


def test_matched_line_has_negative_phase_for_positive_length_and_the_half_wave_seed():
    surrogate = phase_cell.explanatory_surrogate()
    seed = phase_cell.initial_delay_length_m(60e9, 4.0)
    assert seed == pytest.approx(1.24913524e-3, rel=1e-8)
    quarter = _line_s21(60e9, seed / 2, surrogate)
    # exp(+j omega t): forward wave exp(-j beta l), so a quarter wave is -90 degrees and matched.
    assert quarter[1, 0] == pytest.approx(-1j, abs=1e-9) and abs(quarter[0, 0]) < 1e-9
    assert quarter[0, 1] == pytest.approx(quarter[1, 0])
    # Extra delay of the seed length: 171 degrees at 57 GHz and 189 degrees at 63 GHz.
    reference = 200e-6
    for frequency, degrees in ((57e9, 171.0), (63e9, 189.0)):
        ratio = _line_s21(frequency, reference + seed, surrogate)[1, 0] / _line_s21(frequency, reference, surrogate)[1, 0]
        assert math.degrees(-np.angle(ratio)) % 360 == pytest.approx(degrees, abs=1e-6)
    lossy = dict(surrogate, line_attenuation_np_per_m=50.0)
    assert abs(_line_s21(60e9, 1e-3, lossy)[1, 0]) == pytest.approx(math.exp(-0.05), rel=1e-9)
    with pytest.raises(ValueError, match='singular'):
        phase_cell.line_admittance(60e9, seed, surrogate)


def test_phase_separation_is_judged_modulo_two_pi_against_pi(requirement):
    h0 = 0.6 * np.exp(-0.4j)
    assert abs(phase_cell.phase_error(h0, h0)) == pytest.approx(math.pi)       # equal states: no separation
    assert phase_cell.phase_error(h0, -h0) == pytest.approx(0.0, abs=1e-12)     # opposite states: exact
    assert phase_cell.phase_error(h0, h0 * np.exp(-1j * math.radians(171))) == pytest.approx(math.radians(9))
    assert phase_cell.phase_error(h0, h0 * np.exp(-1j * math.radians(189))) == pytest.approx(math.radians(-9))
    assert phase_cell.wrap_phase(math.pi) == pytest.approx(math.pi) and phase_cell.wrap_phase(-math.pi) == pytest.approx(math.pi)
    # The target is stated in degrees; the core unit registry converts it to the metric's radians.
    rule = requirement('phase_cell.phase_error_rad', 'between',
                       [{'value': -10.0, 'unit': 'deg'}, {'value': 10.0, 'unit': 'deg'}])

    def outcome(h1):
        s = np.zeros((2, 1, 2, 2), complex)
        s[0, 0, 1, 0], s[1, 0, 1, 0] = h0, h1
        s[:, 0, 0, 1] = s[:, 0, 1, 0]
        metrics = phase_cell.metrics_from_states([60e9], s, {})
        return records.requirement_evaluation(rule, metrics,expected_cases=[{'frequency_hz':60e9}]), metrics

    assert outcome(h0)[0]['outcome'] == 'fail'
    assert outcome(-h0)[0]['outcome'] == 'pass'
    # A transmission null: phase is undefined, the metric is invalid and the requirement inconclusive.
    evaluation, metrics = outcome(0.0)
    error = _values(metrics, 'phase_cell.phase_error_rad')[0]
    assert error['value'] is None and error['validity'] == 'invalid' and error['reason_code'] == 'TRANSMISSION_NULL'
    assert evaluation['outcome'] == 'inconclusive'


def test_truth_table_traces_one_bit_to_eight_device_states():
    for bit, selected, other in ((0, 'reference', 'delay'), (1, 'delay', 'reference')):
        states = {row['device']: row for row in phase_cell.device_states(bit)}
        assert len(states) == 8 and sum(row['state'] == 'on' for row in states.values()) == 4
        for row in states.values():
            # Selected branch: series on, shunt off. Unselected branch: series off, shunt on.
            expected = (row['role'] == 'series') == (row['branch'] == selected)
            assert (row['state'] == 'on') == expected
            assert row['gate_level'] == ('high' if row['state'] == 'on' else 'low')
        assert {row['gate_net'] for row in states.values() if row['branch'] == other and row['role'] == 'shunt'} == {
            'SEL' if bit else 'SEL_N'}
    for bad in (2, True, '1'):
        with pytest.raises(ValueError):
            phase_cell.device_states(bad)


def test_surrogate_cell_solves_both_states_with_both_branches_present(phase_request, requirement):
    result = phase_cell.evaluate(phase_request)
    s0, s1 = _matrix(result['state_networks']['0']), _matrix(result['state_networks']['1'])
    assert not np.allclose(s0, s1)
    for s in (s0, s1):
        assert np.allclose(s[:, 0, 1], s[:, 1, 0], atol=1e-12)                       # reciprocal passive network
        assert all(np.linalg.norm(m, 2) <= 1 + 1e-9 for m in m_list(s))             # passive
    metrics = result['metrics']
    loss = [row['value']['value'] for row in _values(metrics, 'phase_cell.insertion_loss_db', frequency_hz=60e9)]
    assert len(loss) == 2 and all(value > 0.5 for value in loss)   # more than the bare two-switch 0.506 dB
    # A lossless extra half wave negates the chain matrix of both the selected and the unselected line,
    # so the complete cell inverts exactly at the design frequency; away from it the error is real.
    centre = _values(metrics, 'phase_cell.phase_error_rad', frequency_hz=60e9)[0]
    assert centre['validity'] == 'valid' and abs(centre['value']['value']) < 1e-9
    edge = _values(metrics, 'phase_cell.phase_error_rad', frequency_hz=58e9)[0]
    assert 1e-3 < abs(edge['value']['value']) < math.radians(45)
    lossy = dict(phase_request, analysis=dict(phase_request['analysis'], surrogate_model=dict(
        phase_request['analysis']['surrogate_model'], line_attenuation_np_per_m=50.0)))
    imbalance = _values(phase_cell.evaluate(lossy)['metrics'], 'phase_cell.amplitude_imbalance_db', frequency_hz=60e9)[0]
    assert imbalance['value']['value'] < -0.1   # the longer delay line loses more: state 1 is weaker
    assert result['evidence']['domain'] == 'surrogate' and result['evidence']['physical_qualified'] is False
    assert result['component']['actual_device_inserted'] is False
    assert {row['code'] for row in result['evidence']['native_route']} == {
        'DEVICE_RF_ACCURACY_UNQUALIFIED', 'PASSIVE_EXTRACTION_MISSING', 'CONTROL_CELLS_UNRESOLVED'}
    assert _values(metrics, 'phase_cell.input_p1db_w')[0]['validity'] == 'unavailable'

    # A requirement that demands device-circuit evidence is not decided by surrogate numbers, however good.
    target = [{'value': -10.0, 'unit': 'deg'}, {'value': 10.0, 'unit': 'deg'}]
    strict = requirement('phase_cell.phase_error_rad', 'between', target, evidence=('device_circuit', 'em_extracted'))
    lenient = requirement('phase_cell.phase_error_rad', 'between', target, evidence=('surrogate',))
    outcome = phase_cell.evaluate(dict(phase_request, requirements=[strict, lenient]))['requirement_evaluations']
    assert outcome[0]['outcome'] == 'not_evaluated' and outcome[0]['reason_code'] == 'EVIDENCE_DOMAIN_INSUFFICIENT'
    assert outcome[0]['observed_evidence_domains'] == ['surrogate'] and outcome[1]['outcome'] == 'pass'

    # The unselected branch is in the network: its off capacitance changes the selected state's response.
    leaky = dict(phase_request, analysis=dict(phase_request['analysis'], surrogate_model=dict(
        phase_request['analysis']['surrogate_model'], series_off_f=60e-15)))
    assert not np.allclose(_matrix(phase_cell.evaluate(leaky)['state_networks']['0']), s0, atol=1e-3)


def m_list(s):
    return [s[index] for index in range(s.shape[0])]


def test_bit_is_an_operating_control_and_switch_geometry_is_honestly_inert(phase_request):
    record = phase_cell.component(phase_request)
    assert len(record['devices']) == 8 and len(record['lines']) == 2
    assert all(row['model_ref'] == 'rf_switch_device' and row['owner'] == 'unresolved' for row in record['devices'])
    assert all(row['terminal_nets']['b'] == '0' and row['layout'] is None for row in record['devices'])
    delay = {row['name']: row for row in record['lines']}['tl_dly']
    assert delay['length_m'] == pytest.approx(200e-6 + phase_cell.initial_delay_length_m(60e9, 4.0))
    assert 'bit' not in phase_request['parameters'] and record['truth_table']['logical_states'][1]['bit'] == 1
    interface = {row['name']: row for row in phase_cell.parameter_interface()['variables']}
    assert interface['series_width_um']['affects_surrogate'] is False
    assert interface['delay_extra_length_um']['affects_surrogate'] is True
    wider = dict(phase_request, parameters=dict(phase_request['parameters'], series_width_um=80.0))
    assert phase_cell.evaluate(wider)['state_networks'] == phase_cell.evaluate(phase_request)['state_networks']
    longer = dict(phase_request, parameters=dict(phase_request['parameters'], delay_extra_length_um=1300.0))
    assert phase_cell.evaluate(longer)['state_networks']['1'] != phase_cell.evaluate(phase_request)['state_networks']['1']


@pytest.mark.parametrize('change', [{'series_width_um': 500.0}, {'series_fingers': 1, 'series_width_um': 40.0},
                                    {'shunt_fingers': 4.0}, {'gate_length_um': 0.1}, {'bit': 1}])
def test_geometry_outside_the_pdk_ranges_is_rejected(phase_request, change):
    request = dict(phase_request, parameters=dict(phase_request['parameters'], **change))
    with pytest.raises(ValueError):
        phase_cell.evaluate(request)


def test_surrogate_values_must_be_declared_synthetic_and_native_route_is_blocked(phase_request):
    claimed = dict(phase_request, analysis=dict(phase_request['analysis'], surrogate_model=dict(
        phase_request['analysis']['surrogate_model'], origin='pdk')))
    with pytest.raises(ValueError, match='synthetic'):
        phase_cell.evaluate(claimed)
    native = dict(phase_request, analysis={'kind': 'native_small_signal', 'frequencies_hz': [60e9],
                                           'design_frequency_hz': 60e9})
    plan = phase_cell.analysis_plan(native)
    assert plan['admission'] == 'blocked' and plan['resource_estimate']['native_launches'] is None
    with pytest.raises(Blocked) as caught:
        phase_cell.evaluate(native)
    assert caught.value.blockers[0]['code'] == 'DEVICE_RF_ACCURACY_UNQUALIFIED'
    assert phase_cell.analysis_plan(phase_request)['resource_estimate']['native_launches'] == 0


def test_group_delay_matches_a_known_line_and_refuses_sparse_phase():
    surrogate = phase_cell.explanatory_surrogate()
    length = 1e-3
    frequencies = np.linspace(58e9, 62e9, 41)
    h = np.array([_line_s21(f, length, surrogate)[1, 0] for f in frequencies])
    delay, reason = phase_cell.group_delay(frequencies, h)
    assert reason is None and np.allclose(delay, length * 2 / phase_cell.SPEED_OF_LIGHT_M_S, rtol=1e-6)
    sparse = np.array([10e9, 60e9, 110e9])
    # 1.2 mm is about 8 ps: 0.4 cycle between samples, too coarse to unwrap.
    h = np.array([_line_s21(f, 1.2e-3, surrogate)[1, 0] for f in sparse])
    assert phase_cell.group_delay(sparse, h) == (None, 'UNDERSAMPLED_PHASE')
    assert phase_cell.group_delay([60e9], [1.0])[1] == 'INSUFFICIENT_FREQUENCY_SAMPLES'
