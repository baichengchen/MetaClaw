"""Amplifier adapter: admission, budget boundary, metric validity and no-launch replay.

These are software and numerical-convention checks on synthetic networks.
They exercise no transistor model and qualify no amplifier.
"""
import numpy as np
import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier, records
from metaclaw_solvers.rfic_array.records import Blocked

DC = {'model_limit_violations': [], 'Pdc_total_W': 0.024, 'collector_current_A': 0.017, 'VBE_V': 0.9,
      'VCE_V': 1.3, 'self_heating_rise_K': 4.0}
# Bilateral two-ports at one frequency. STABLE has K > 1; UNSTABLE converges numerically yet has K < 1.
STABLE = np.array([[[0.2 + 0.1j, 0.02 - 0.01j], [3.0 + 1.0j, 0.3 - 0.1j]]])
UNSTABLE = np.array([[[0.7 + 0.3j, 0.12 + 0.05j], [3.5 - 1.0j, 0.75 - 0.2j]]])


def _values(metrics, name):
    return [row for row in metrics if row['metric_id'] == name]


def test_plan_states_cost_and_blocks_without_a_fresh_ledger_family(amplifier_request, fake_ledger):
    plan = amplifier.analysis_plan(amplifier_request)
    assert plan['admission'] == 'blocked'
    assert [row['code'] for row in plan['blockers']] == ['FRESH_BUDGET_REQUIRED']
    estimate = plan['resource_estimate']
    assert estimate['native_launches'] == 1 and estimate['source_rhs'] == 10 and estimate['dc_points'] == 1
    assert estimate['observed_reference']['is_guarantee'] is False
    # A ledger of another campaign (the spent T1 family) does not authorise this adapter.
    other = amplifier.analysis_plan(amplifier_request, ledger_allocation=fake_ledger({'t1_trial': 38}).allocation)
    assert other['admission'] == 'blocked'
    fresh = amplifier.analysis_plan(amplifier_request,
                                    ledger_allocation=fake_ledger({amplifier.FAMILY: 4}).allocation)
    assert fresh['blockers'] == [] and fresh['admission'] == 'admitted_exploratory'
    assert fresh['evidence_domain'] == 'device_circuit'


def test_unsupported_physics_is_blocked_with_its_reason(amplifier_request, fake_ledger):
    allocation = fake_ledger({amplifier.FAMILY: 4}).allocation
    outside = dict(amplifier_request, analysis={'kind': 'small_signal', 'frequencies_hz': [60e9, 77e9]})
    assert [row['code'] for row in amplifier.analysis_plan(outside, ledger_allocation=allocation)['blockers']] == [
        'BAND_OUTSIDE_MODEL_SCOPE']
    power = dict(amplifier_request, analysis={'kind': 'nonlinear_power', 'frequencies_hz': [60e9]})
    with pytest.raises(ValueError,match='Nonlinear analysis requires'):
        amplifier.analysis_plan(power, ledger_allocation=allocation)


def test_evaluate_never_reaches_the_native_boundary_without_authorisation(amplifier_request, fake_ledger, monkeypatch,
                                                                          tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError('native boundary reached without an authorised ledger family')

    monkeypatch.setattr(amplifier.native_boundary, 'run_reference_fixture', forbidden)
    for ledger in (None, fake_ledger({'t1_trial': 38})):
        with pytest.raises(Blocked) as caught:
            amplifier.evaluate(amplifier_request, tmp_path / 'run', ledger=ledger)
        assert caught.value.blockers[0]['code'] == 'FRESH_BUDGET_REQUIRED'
    assert not (tmp_path / 'run').exists()


@pytest.mark.parametrize('change', [{'cq_ff': 61.0}, {'vcc_v': 1.6}, {'vbias_v': True}, {'lq_ph': float('nan')},
                                    {'width_um': 3.0}])
def test_parameters_outside_the_retained_bounds_are_rejected(amplifier_request, change):
    request = dict(amplifier_request, parameters=dict(amplifier_request['parameters'], **change))
    with pytest.raises(ValueError):
        amplifier.analysis_plan(request)
    with pytest.raises(ValueError):
        amplifier.component(request)


def test_component_names_who_owns_every_terminal_and_return(amplifier_request):
    record = amplifier.component(dict(amplifier_request, channel_id='ch_05'))
    terminals = {row['name']: row for row in record['terminals']}
    assert set(terminals) == {'rf_in', 'rf_out', 'vcc', 'vbias', 'emitter_return', 'substrate'}
    for name in ('rf_in', 'rf_out'):
        port = terminals[name]
        assert port['return_net'] == '0' and port['owner'] == 'ideal_fixture'
        assert 'No physical return conductor' in port['note'] and port['reference_impedance_ohm'] == 50.0
    device = record['devices'][0]
    assert device['owner'] == 'compact_model' and device['terminal_order'] == ['c', 'b', 'e', 'bn']
    assert device['layout'] is None and all(row['owner'] == 'ideal_fixture' for row in record['elements'])
    assert record['channel_id'] == 'ch_05' and record['topology']['stages'] == 1
    # The request's matching values are the ones in the circuit, in SI units.
    values = {row['id']: row['value'] for row in record['elements']}
    assert values['CQ'] == pytest.approx(40e-15) and values['LQ'] == pytest.approx(100e-12)


def test_converged_but_unstable_network_fails_a_stability_requirement(requirement):
    rule = requirement('amplifier.mu', 'ge', {'value': 1.05, 'unit': '1', 'quantity_kind': 'linear_amplitude_ratio'})
    stable = amplifier.metrics_from_network([60e9], STABLE, DC)
    unstable = amplifier.metrics_from_network([60e9], UNSTABLE, DC)
    assert _values(stable, 'amplifier.k_factor')[0]['value']['value'] > 1
    assert _values(unstable, 'amplifier.k_factor')[0]['value']['value'] < 1
    expected=amplifier.expected_metric_cases({'analysis':{'frequencies_hz':[60e9]}},rule['metric'])
    assert records.requirement_evaluation(rule, stable,expected_cases=expected)['outcome'] == 'pass'
    assert records.requirement_evaluation(rule, unstable,expected_cases=expected)['outcome'] == 'fail'
    gain = _values(stable, 'amplifier.transducer_gain_db')[0]
    assert gain['value']['value'] == pytest.approx(20 * np.log10(abs(3.0 + 1.0j)))
    assert gain['evidence_domain'] == 'device_circuit'


def test_undefined_stability_and_null_transmission_are_invalid_not_numbers(requirement):
    unilateral = np.array([[[0.2, 0.0], [3.0, 0.3]]], dtype=complex)
    metrics = amplifier.metrics_from_network([60e9], unilateral, DC)
    k = _values(metrics, 'amplifier.k_factor')[0]
    assert k['value'] is None and k['validity'] == 'invalid' and k['reason_code'] == 'STABILITY_UNDEFINED'
    assert _values(metrics, 'amplifier.reverse_transmission_db')[0]['reason_code'] == 'ZERO_MAGNITUDE'
    rule = requirement('amplifier.k_factor', 'ge',
                       {'value': 1.0, 'unit': '1', 'quantity_kind': 'linear_amplitude_ratio'})
    expected=amplifier.expected_metric_cases({'analysis':{'frequencies_hz':[60e9]}},rule['metric'])
    assert records.requirement_evaluation(rule, metrics,expected_cases=expected)['outcome'] == 'inconclusive'
    dead = np.array([[[0.2, 0.01], [0.0, 0.3]]], dtype=complex)
    phase = _values(amplifier.metrics_from_network([60e9], dead, DC), 'amplifier.s21_phase_rad')[0]
    assert phase['validity'] == 'invalid' and phase['reason_code'] == 'TRANSMISSION_NULL'
    # Power metrics are absent, not zero.
    assert _values(metrics, 'amplifier.pae')[0]['validity'] == 'unavailable'


def test_model_limit_violation_invalidates_rf_metrics_but_keeps_the_dc_evidence():
    violated = dict(DC, model_limit_violations=['VCE outside admitted 0.4-1.6 V interval'], VCE_V=1.7)
    metrics = amplifier.metrics_from_network([60e9], STABLE, violated)
    gain = _values(metrics, 'amplifier.transducer_gain_db')[0]
    assert gain['validity'] == 'invalid' and gain['reason_code'] == 'MODEL_LIMIT_VIOLATION'
    vce = _values(metrics, 'amplifier.vce_v')[0]
    assert vce['validity'] == 'valid' and vce['value']['value'] == 1.7


def test_replay_recovers_the_retained_network_in_port_order_without_a_launch(amplifier_request, retained_run,
                                                                           monkeypatch, tmp_path):
    frequencies = amplifier_request['analysis']['frequencies_hz']
    # Deliberately asymmetric and frequency dependent so a transpose or a reordered sample is visible.
    s = np.array([[[0.1 + 0.01j * n, 0.02j], [2.0 + 0.2 * n - 1.0j, 0.3 - 0.02j * n]] for n in range(5)])
    retained_run(tmp_path / 'run', amplifier_request['parameters'], frequencies, s)
    monkeypatch.setattr(amplifier.native_boundary, 'run_reference_fixture',
                        lambda *a, **k: pytest.fail('replay must not launch'))
    monkeypatch.setattr(amplifier.native_boundary, 'native_executable',
                        lambda: pytest.fail('replay must not discover an executable'))
    result = amplifier.replay(amplifier_request, tmp_path / 'run')
    network = result['network']
    recovered = np.array([[[complex(z['re'], z['im']) for z in row] for row in matrix] for matrix in network['s']])
    assert np.allclose(recovered, s, rtol=0, atol=1e-12)
    assert network['port_order'] == ['rf_in', 'rf_out'] and network['wave_definition'] == 'rms_real_reference_power'
    assert result['execution']['native_launches'] == 0 and result['execution']['native'] is None
    assert result['evidence']['domain'] == 'device_circuit' and result['evidence']['physical_qualified'] is False
    assert result['operating_point']['Pdc_total_W'] == pytest.approx(1.4 * 0.017 + 1.10 * 1e-4)
    assert result['evidence']['model_limits_passed'] is True
    yaml_io.dumps(result)  # finite, serialisable

    other = dict(amplifier_request, parameters=dict(amplifier_request['parameters'], cq_ff=45.0))
    with pytest.raises(ValueError, match='Retained deck differs'):
        amplifier.replay(other, tmp_path / 'run')


def test_authorised_evaluate_charges_its_own_family_and_labels_the_evidence(amplifier_request, retained_run,
                                                                           fake_ledger, monkeypatch, tmp_path):
    frequencies = amplifier_request['analysis']['frequencies_hz']
    s = np.repeat(STABLE, 5, axis=0)
    calls = []

    def stand_in(fixture, freqs, run_dir, *, ledger, family, timeout_seconds, case, **kwargs):
        # In-process stand-in for the native launch: it writes what a completed run retains.
        calls.append({'family': family, 'timeout': timeout_seconds, 'case': case, 'frequencies': list(freqs)})
        retained_run(run_dir, amplifier_request['parameters'], freqs, s, vce=1.7)
        response = amplifier.native_boundary.read_reference_response(fixture, freqs, run_dir)
        return dict(response, solver={'engine': 'stand-in', 'native_executed': False})

    monkeypatch.setattr(amplifier.native_boundary, 'run_reference_fixture', stand_in)
    result = amplifier.evaluate(amplifier_request, tmp_path / 'run', ledger=fake_ledger({amplifier.FAMILY: 2}))
    assert calls == [{'family': 'array_amplifier', 'timeout': 120, 'case': 'rev_0001:pa_ch_05',
                      'frequencies': frequencies}]
    # The stand-in operating point has VCE = 1.7 V: the run completes, the evidence is invalid.
    assert result['job_state'] == 'succeeded' and result['evidence']['model_limits_passed'] is False
    assert all(row['validity'] == 'invalid' for row in result['metrics']
               if row['metric_id'] == 'amplifier.transducer_gain_db')
    assert result['architecture'] == 'monolithic_on_die' and result['design_revision_id'] == 'rev_0001'
