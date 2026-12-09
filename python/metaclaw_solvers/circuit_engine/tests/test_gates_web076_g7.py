"""Deterministic retained-evidence fixtures for WEB-076 G7."""
from dataclasses import replace
import cmath
import math

import pytest

from metaclaw_solvers.circuit_engine import gates_web076_g7 as gate


def _point(drive_dbm, gain_db=10, phase_deg=179.75):
    available = 10 ** (drive_dbm / 10 - 3)
    output = cmath.rect(math.sqrt(50 * available * 10 ** (gain_db / 10)), math.radians(phase_deg))
    return gate.DrivePoint(
        drive_dbm, (1 + 1j) * math.sqrt(available), (0.4 + 0.1j) * math.sqrt(available),
        {1: output, 2: 0.1j * output, 3: -0.01 * output, 4: 0j, 5: 0.001 * output},
        {'V1': 0.025, 'V3': -0.002},
        {'VBE_V': (0.85, 0.92), 'VCE_V': (1.2, 1.5), 'collector_current_A': (0.01, 0.02),
         'junction_temperature_C': (25, 45)}, 0.001,
    )


@pytest.fixture
def evidence():
    setup = gate.SweepSetup('amp-rev', 'passive-rev', 50e9, 50, (-50., -40., -30.),
                            ('V1', 'V3'), (1e9, 250e9))
    points = tuple(_point(drive, gain) for drive, gain in zip(setup.drive_dbm, (10, 9.5, 8.5)))
    sweep = gate.NativeSweep('tran1', setup, 'ngspice-47', True, True, points,
                             maximum_step_s=1e-13, settling_cycles=128)
    repeat = replace(sweep, run_id='tran2', points=(points[-1],), maximum_step_s=5e-14, settling_cycles=256)
    reference = gate.SmallSignalRun('ac1', setup, True, -50., _point(-50, phase_deg=-179.75).output_harmonics_rms_v[1])
    return setup, sweep, repeat, reference


def _by_id(result, check_id):
    return next(row for row in result['checks'] if row['id'] == check_id)


def test_metrics_sign_conventions_and_bracketed_compression(evidence):
    result = gate.evaluate(*evidence)
    assert result['status'] == 'pass'
    assert result['method'] == 'transient'
    assert result['p1dB_available_dBm'] == pytest.approx(-35)
    assert result['p1dB_status'] == 'crossing_interpolated'
    assert _by_id(result, 'g7.low_drive_phase')['value'] == pytest.approx(0.5)
    point = result['points'][0]
    assert point['available_source_power_W'] == pytest.approx(1e-8)
    assert point['net_input_fundamental_W'] == pytest.approx(0.5e-8)
    assert point['output_fundamental_W'] == pytest.approx(1e-7)
    assert point['dc_total_delivered_W'] == pytest.approx(0.023)
    assert point['fundamental_efficiency'] == pytest.approx(1e-7 / 0.023)
    assert point['fundamental_PAE'] == pytest.approx((1e-7 - 0.5e-8) / 0.023)
    assert point['output_harmonic_power_W'] == pytest.approx({1: 1e-7, 2: 1e-9, 3: 1e-11, 4: 0, 5: 1e-13}, abs=1e-20)


def test_no_extrapolation(evidence):
    setup, sweep, repeat, ac = evidence
    end = _point(-30., 9.25)
    result = gate.evaluate(setup, replace(sweep, points=(*sweep.points[:-1], end)),
                           replace(repeat, points=(end,)), ac)
    assert result['status'] == 'pass'
    assert result['p1dB_available_dBm'] is None
    assert result['p1dB_status'] == 'not reached in the simulated valid range'


def test_genuine_crossing_can_land_on_sample(evidence):
    setup, sweep, repeat, ac = evidence
    result = gate.evaluate(setup, replace(sweep, points=(sweep.points[0], _point(-40, 9), sweep.points[-1])),
                           repeat, ac)
    assert result['p1dB_available_dBm'] == pytest.approx(-40)


@pytest.mark.parametrize('index,name', [(1, 'sweep'), (2, 'refined'), (3, 'small_signal')])
def test_missing_runs_block(evidence, index, name):
    inputs = list(evidence)
    inputs[index] = None
    assert gate.evaluate(*inputs) == {'status': 'blocked', 'missing_runs': (name,)}


@pytest.mark.parametrize('index,change', [
    (1, {'native_complete': False}), (1, {'converged': False}),
    (2, {'converged': False}), (3, {'native_complete': False}),
])
def test_incomplete_runs_expose_no_metrics(evidence, index, change):
    inputs = list(evidence)
    inputs[index] = replace(inputs[index], **change)
    result = gate.evaluate(*inputs)
    assert result['status'] == 'fail'
    assert 'points' not in result


@pytest.mark.parametrize('passive_band', [(1e9, 100e9), (51e9, 500e9)])
def test_passive_band_must_cover_carrier_and_harmonics(evidence, passive_band):
    setup, *runs = evidence
    setup = replace(setup, passive_band_hz=passive_band)
    result = gate.evaluate(setup, *(replace(run, setup=setup) for run in runs))
    assert result['status'] == 'blocked'
    assert result['required_frequency_hz'] == (50e9, 250e9)


@pytest.mark.parametrize('highest,status', [(300e9, 'blocked'), (350e9, 'pass')])
def test_hb_refinement_extends_required_coverage(evidence, highest, status):
    setup, sweep, repeat, ac = evidence
    setup = replace(setup, passive_band_hz=(1e9, highest))
    sweep = replace(sweep, setup=setup, engine_id='Xyce-7.10', hb_order=5, maximum_step_s=None, settling_cycles=None)
    repeat = replace(sweep, run_id=repeat.run_id, points=repeat.points, hb_order=7)
    result = gate.evaluate(setup, sweep, repeat, replace(ac, setup=setup))
    assert result['status'] == status
    if status == 'pass':
        assert result['method'] == 'hb'


@pytest.mark.parametrize('change,message', [
    ({'run_id': 'tran1'}, 'separate native'),
    ({'engine_id': 'other'}, 'same identified'),
    ({'maximum_step_s': 1e-13}, 'increased HB order'),
    ({'settling_cycles': 128}, 'increased HB order'),
    ({'hb_order': 6, 'maximum_step_s': None, 'settling_cycles': None}, 'same method'),
    ({'hb_order': 6}, 'declared order'),
])
def test_rejects_incompatible_refinement(evidence, change, message):
    setup, sweep, repeat, ac = evidence
    with pytest.raises(ValueError, match=message):
        gate.evaluate(setup, sweep, replace(repeat, **change), ac)


@pytest.mark.parametrize('index,updates,match', [
    (0, {'drive_dbm': (-30, -50)}, 'frozen G7 setup'),
    (0, {'phasor_convention': 'peak'}, 'frozen G7 setup'),
    (0, {'supply_ids': ('V1', 'V1')}, 'frozen G7 setup'),
    (3, {'drive_dbm': -40.}, 'low drive'),
])
def test_rejects_invalid_declared_setup_and_drive(evidence, index, updates, match):
    inputs = list(evidence)
    inputs[index] = replace(inputs[index], **updates)
    with pytest.raises(ValueError, match=match):
        gate.evaluate(*inputs)


def test_rejects_stale_circuit_and_incomplete_sweep(evidence):
    setup, sweep, repeat, ac = evidence
    with pytest.raises(ValueError, match='Run setup differs'):
        gate.evaluate(setup, sweep, repeat, replace(ac, setup=replace(setup, circuit_revision='stale')))
    with pytest.raises(ValueError, match='frozen sweep'):
        gate.evaluate(setup, replace(sweep, points=sweep.points[:-1]), repeat, ac)
    with pytest.raises(ValueError, match='driven resolution repeat'):
        gate.evaluate(setup, sweep, replace(repeat, points=(sweep.points[0],)), ac)


@pytest.mark.parametrize('changes', [
    {'settling_relative_change': 0.01},
    {'dc_supply_power_w': {'V1': 0.002, 'V3': -0.002}},
    {'input_current_into_rms_a': -1e-6},
    {'device_extrema': {'VBE_V': (0.85, 0.97), 'VCE_V': (1.2, 1.7), 'collector_current_A': (0.01, 0.03),
                        'junction_temperature_C': (25, 126)}},
])
def test_invalid_operating_points_suppress_efficiency_and_compression(evidence, changes):
    setup, sweep, repeat, ac = evidence
    point = replace(sweep.points[-1], **changes)
    result = gate.evaluate(setup, replace(sweep, points=(*sweep.points[:-1], point)), repeat, ac)
    assert result['status'] == 'fail'
    assert result['points'][-1]['fundamental_PAE'] is None
    assert result['points'][-1]['fundamental_efficiency'] is None
    assert result['p1dB_status'] == 'not evaluated'
    if 'device_extrema' in changes:
        assert len(result['points'][-1]['model_limit_violations']) == 4


@pytest.mark.parametrize('changes,message', [
    ({'output_harmonics_rms_v': {1: 1j}}, 'five declared'),
    ({'input_voltage_rms_v': complex(1, math.inf)}, 'finite RMS'),
    ({'dc_supply_power_w': {'V1': 0.01, 'V4': 0.01}}, 'every declared DC supply'),
    ({'settling_relative_change': math.nan}, 'settling comparison'),
    ({'input_voltage_rms_v': 1e308, 'input_current_into_rms_a': 1e308}, 'representable'),
])
def test_refuses_malformed_native_quantities(evidence, changes, message):
    setup, sweep, repeat, ac = evidence
    point = replace(sweep.points[-1], **changes)
    with pytest.raises(ValueError, match=message):
        gate.evaluate(setup, sweep, replace(repeat, points=(point,)), ac)


def test_phase_and_magnitude_fail_independently(evidence):
    setup, sweep, repeat, ac = evidence
    nominal = sweep.points[0].output_harmonics_rms_v[1]
    for changed, failed in ((nominal * 1.02, 'magnitude'),
                            (nominal * cmath.exp(1j * math.radians(1.5)), 'phase')):
        result = gate.evaluate(setup, sweep, repeat, replace(ac, output_rms_v=changed))
        assert result['status'] == 'fail'
        assert _by_id(result, f'g7.low_drive_{failed}')['status'] == 'fail'
        assert len([row for row in result['checks'] if row['status'] == 'fail']) == 1


def test_null_reference_blocks(evidence):
    setup, sweep, repeat, ac = evidence
    assert gate.evaluate(setup, sweep, repeat, replace(ac, output_rms_v=0j))['status'] == 'blocked'


def test_refinement_must_agree_at_matched_drive(evidence):
    setup, sweep, repeat, ac = evidence
    result = gate.evaluate(setup, sweep, replace(repeat, points=(_point(-30, 8.8),)), ac)
    assert result['status'] == 'fail'
    assert _by_id(result, 'g7.refined_gain')['value'] == pytest.approx(0.3)
    assert result['p1dB_available_dBm'] is None


def test_transient_steps_must_resolve_reported_harmonics(evidence):
    setup, sweep, repeat, ac = evidence
    with pytest.raises(ValueError, match='highest reported harmonic'):
        gate.evaluate(setup, replace(sweep, maximum_step_s=2e-12), repeat, ac)
