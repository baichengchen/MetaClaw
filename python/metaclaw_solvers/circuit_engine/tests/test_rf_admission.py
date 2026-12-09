"""Independent RF identities and refusal controls; no native engine required."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from metaclaw_solvers.circuit_engine import rf_admission as rf
from metaclaw_solvers.circuit_engine.contracts import ACAnalysis, CircuitRunResult, OPAnalysis


def _hybrid_pi(frequency):
    w = 2*np.pi*np.asarray(frequency, dtype=np.float64)
    gpi, go, gm, cpi, cmu = .01, .001, .2, 150e-15, 10e-15
    y = np.empty((len(w), 2, 2), dtype=np.complex128)
    y[:, 0, 0] = gpi+1j*w*(cpi+cmu)
    y[:, 0, 1] = -1j*w*cmu
    y[:, 1, 0] = gm-1j*w*cmu
    y[:, 1, 1] = go+1j*w*cmu
    return y


def _from_s(s):
    s = np.asarray(s, dtype=np.complex128)
    eye = np.eye(2, dtype=np.complex128)
    return (eye-s) @ np.linalg.inv(eye+s)/50


def test_hybrid_pi_current_gain_mason_and_rollett_identities():
    f = np.array([1e7, 1e9, 40e9, 60e9, 100e9])
    w = 2*np.pi*f
    y = _hybrid_pi(f)
    result = rf.rf_metrics(y)
    expected_h = (.2-1j*w*10e-15)/(.01+1j*w*160e-15)
    expected_k = (2*.01*.001+(w*10e-15)**2)/(w*10e-15*np.sqrt(.2**2+(w*10e-15)**2))
    np.testing.assert_allclose(result['h21'], expected_h, rtol=1e-13)
    np.testing.assert_allclose(result['u'], .2**2/(4*.01*.001), rtol=1e-13)
    np.testing.assert_allclose(result['k'], expected_k, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(result['k_y'], expected_k, rtol=1e-13)
    # A mistaken real-of-product in Mason's denominator destroys this invariant.
    wrong_u = abs(y[:, 1, 0]-y[:, 0, 1])**2/(4*(.01*.001-(y[:, 0, 1]*y[:, 1, 0]).real))
    assert abs(wrong_u[-1]-result['u'][-1]) > .5*result['u'][-1]


def test_scattering_matches_independent_scalar_wave_equations():
    y = _hybrid_pi([40e9, 60e9])
    result = rf.rf_metrics(y)
    a, b, c, d = y[:, 0, 0], y[:, 0, 1], y[:, 1, 0], y[:, 1, 1]
    denominator = (1+50*a)*(1+50*d)-2500*b*c
    expected = np.empty_like(y)
    expected[:, 0, 0] = ((1-50*a)*(1+50*d)+2500*b*c)/denominator
    expected[:, 0, 1] = -100*b/denominator
    expected[:, 1, 0] = -100*c/denominator
    expected[:, 1, 1] = ((1+50*a)*(1-50*d)+2500*b*c)/denominator
    np.testing.assert_allclose(result['s'], expected, rtol=1e-13, atol=1e-14)
    assert not np.allclose(expected, expected.swapaxes(-1, -2))


def test_source_currents_and_nonorthogonal_drive_columns():
    y = _hybrid_pi([40e9, 60e9])
    voltage = np.array([[[1+.2j, .3], [-.2j, 2]], [[.5, -.4j], [.2+.1j, 1]]])
    source = -(y @ voltage)
    np.testing.assert_allclose(rf.admittance_from_columns(voltage, source), y, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(rf.admittance_from_columns(voltage[:, :, ::-1], source[:, :, ::-1]), y,
                               rtol=1e-13, atol=1e-15)
    reversed_current = rf.admittance_from_columns(voltage, -source)
    np.testing.assert_allclose(reversed_current, -y, rtol=1e-13, atol=1e-15)
    assert np.all(rf.rf_metrics(reversed_current)['g22_s'] < 0)


@pytest.mark.parametrize('voltage,current', [
    (np.zeros((1, 2, 2)), np.zeros((1, 2, 2))),
    (np.array([[[1, 0], [0, 1e-12]]]), np.zeros((1, 2, 2))),
    (np.eye(2)[None], np.zeros((2, 2, 2))),
    (np.eye(2), np.eye(2)),
    (np.array([[[np.nan, 0], [0, 1]]]), np.eye(2)[None]),
])
def test_incomplete_or_singular_excitation_is_rejected(voltage, current):
    with pytest.raises(ValueError):
        rf.admittance_from_columns(voltage, current)


def test_passive_off_state_sanity_detects_negative_conductance_mutation():
    y = np.array([[[.015+.02j, -.005-.01j], [-.005-.01j, .025+.03j]]])
    result = rf.rf_metrics(y)
    expected_min = (.04-np.sqrt(.01**2+4*.005**2))/2
    assert result['min_hermitian_y_s'][0] == pytest.approx(expected_min, rel=1e-13)
    assert result['max_singular_s'][0] < 1
    assert result['g22_s'][0] == pytest.approx(.025)
    y[:, 1, 1] -= .1
    mutation = rf.rf_metrics(y)
    assert mutation['min_hermitian_y_s'][0] < 0
    assert mutation['max_singular_s'][0] > 1
    assert mutation['g22_s'][0] < 0


def test_mag_matches_published_mathworks_example():
    # MathWorks powergain documentation: this example has MAG=41.5032 (linear).
    s = np.array([[[.61*np.exp(1j*np.deg2rad(165)), .05*np.exp(1j*np.deg2rad(42))],
                   [3.72*np.exp(1j*np.deg2rad(59)), .45*np.exp(-1j*np.deg2rad(48))]]])
    result = rf.rf_metrics(_from_s(s))
    assert result['stable'][0]
    assert result['mag'][0] == pytest.approx(41.5032, abs=5e-5)
    s[:, 0, 1] *= 1.2
    unstable = rf.rf_metrics(_from_s(s))
    assert unstable['k'][0] < 1
    assert not unstable['stable'][0]
    assert np.isnan(unstable['mag'][0])
    assert unstable['msg_diagnostic'][0] == pytest.approx(62.)


def test_k_above_one_without_determinant_condition_is_not_stable():
    s = np.array([[[2., .1], [.1, 2.]]])
    result = rf.rf_metrics(_from_s(s))
    assert result['k'][0] > 1
    assert abs(result['delta'][0]) > 1
    assert not result['stable'][0]
    assert np.isnan(result['mag'][0])


def test_nonpositive_mason_denominator_is_not_coerced_to_gain():
    y = np.array([[[.01, .002j], [.2, -.001]]])
    result = rf.rf_metrics(y)
    assert np.isnan(result['u'][0])


def test_unity_crossing_uses_bracketed_log_interpolation():
    assert rf.unity_crossing([1e9, 2e9, 8e9, 32e9], [4., 2., .5, .125]) == pytest.approx(4e9)
    assert rf.unity_crossing([1e9, 2e9, 4e9], [2., 1., .5]) == 2e9


@pytest.mark.parametrize('gain', [
    [8, 4, 2], [.8, .4, .2], [.5, 1, 2], [2, 1, 1],
    [1, .5, .25], [4, 2, 1], [2, .5, 2], [2, np.nan, .5], [2, 0, .5], [2, -1, .5],
])
def test_unity_crossing_refuses_extrapolation_or_ambiguous_gain(gain):
    with pytest.raises(ValueError):
        rf.unity_crossing([1e9, 2e9, 4e9], gain)


@pytest.mark.parametrize('frequency', [[2, 1], [1, 1], [0, 1], [-1, 1], [1, np.inf], [1, 2+1j]])
def test_frequency_axis_refuses_invalid_native_samples(frequency):
    with pytest.raises(ValueError):
        rf.frequency_axis(frequency, 2)


def test_summary_requires_exact_spots_and_distinguishes_extrapolation():
    f = np.array([1e9, 40e9, 60e9, 1e12])
    summary, metrics = rf.summarize(f, _hybrid_pi(f))
    assert summary['ft_40ghz_extrapolated_hz'] == pytest.approx(40e9*abs(metrics['h21'][1]))
    assert summary['fmax_40ghz_extrapolated_hz'] == pytest.approx(40e9*np.sqrt(1000.))
    assert summary['fmax_u_unity_hz'] is None
    assert 'bracketed' in summary['fmax_u_unity_hz_reason']
    with pytest.raises(ValueError, match='Exact 40/60'):
        rf.summarize(f*np.array([1, 1.001, 1, 1]), _hybrid_pi(f))


def test_summary_does_not_bridge_a_mag_instability_gap():
    f = np.array([1e9, 40e9, 50e9, 60e9, 100e9])
    s = np.zeros((5, 2, 2), dtype=np.complex128)
    s[:, 0, 1] = .1
    s[:, 1, 0] = [2., 1.5, 11., .5, .25]
    summary, metrics = rf.summarize(f, _from_s(s))
    assert np.isnan(metrics['mag'][2])
    assert summary['fmax_mag_unity_hz'] is None


def test_valid_segment_crossing_retains_observed_crossing_after_undefined_region():
    f = np.array([1, 2, 4, 8, 32], dtype=np.float64)*1e9
    assert rf.valid_segment_crossing(f, [np.nan, np.inf, 4, 2, .5]) == pytest.approx(16e9)
    assert rf.valid_segment_crossing([1, 2, 4, 8], [np.nan, 2, 1, .5]) == 4.


@pytest.mark.parametrize('gap', [np.nan, np.inf, None, 0., -1.])
def test_valid_segment_crossing_never_bridges_invalid_gain(gap):
    assert rf.valid_segment_crossing([1, 2, 4, 8, 16], [4, 2, gap, .5, .25]) is None


@pytest.mark.parametrize('gain', [
    [2, .5, 2, .5],
    [2, .5, np.nan, 2, .5],
    [2, .5, 2, .5, np.nan, 2, .5],
    [2, .5, np.nan, 2, .5, 2, .5],
])
def test_valid_segment_crossing_rejects_global_ambiguity(gain):
    assert rf.valid_segment_crossing(np.arange(1, len(gain)+1), gain) is None


def test_valid_segment_crossing_missing_or_isolated_gain_has_no_bandwidth():
    assert rf.valid_segment_crossing([1, 2, 3, 4, 5], [None, np.nan, np.inf, 0, -1]) is None
    assert rf.valid_segment_crossing([1, 2, 3], [np.nan, 1, np.nan]) is None
    with pytest.raises(ValueError):
        rf.valid_segment_crossing([], [])


@pytest.mark.parametrize('ambient,rise', [(125., .1), (-40., -.1)])
def test_self_heated_out_of_range_junction_skips_all_ac(tmp_path, monkeypatch, ambient, rise):
    calls = []
    with TemporaryDirectory(prefix='rf-thermal-', dir=tmp_path) as directory:
        job = rf.AdmissionRun(Path(directory)/'job')

        def solve(engine, library, bias, analysis, **kwargs):
            calls.append(analysis.kind)
            assert isinstance(analysis, OPAnalysis), 'Thermally invalid device must not reach AC'
            return {'i(vc)': np.array([-.001]), 'i(vb)': np.array([-1e-6]),
                    'v(xq.t)': np.array([rise])}

        monkeypatch.setattr(job, 'solve', solve)
        row, data = job.characterize('ngspice', Path(directory)/'model.lib', rf.Bias(.85, temperature_c=ambient))
        assert row['legal_on_state_current'] is True
        assert row['junction_temperature_c'] == pytest.approx(ambient+rise)
        assert row['junction_within_documented_range'] is False
        assert 'Self-heated junction' in row['excluded_reason']
        assert data is None
        assert calls == ['op']
        assert not list(job.root.glob('*.npz'))


def test_junction_at_upper_boundary_reaches_ac(tmp_path, monkeypatch):
    class ACReached(Exception):
        pass

    with TemporaryDirectory(prefix='rf-thermal-', dir=tmp_path) as directory:
        job = rf.AdmissionRun(Path(directory)/'job')

        def solve(engine, library, bias, analysis, **kwargs):
            if isinstance(analysis, ACAnalysis):
                raise ACReached
            return {'i(vc)': np.array([-.001]), 'i(vb)': np.array([-1e-6]),
                    'v(xq.t)': np.array([98.])}

        monkeypatch.setattr(job, 'solve', solve)
        with pytest.raises(ACReached):
            job.characterize('ngspice', Path(directory)/'model.lib', rf.Bias(.85))


@pytest.mark.parametrize('bias', [
    rf.Bias(.65, .4, 1, -40), rf.Bias(.96, 1.6, 10, 125), rf.Bias(.85, sw_nqs=1),
])
def test_documented_bias_endpoints_are_accepted(bias):
    bias.validate()


@pytest.mark.parametrize('change', [
    {'vbe_v': .64}, {'vbe_v': .961}, {'vbe_v': np.nan}, {'vce_v': .39},
    {'vce_v': 1.61}, {'temperature_c': -41}, {'temperature_c': 126},
    {'nx': 0}, {'nx': 11}, {'nx': 4.0}, {'nx': True}, {'sw_nqs': 2}, {'sw_nqs': True},
])
def test_bias_domain_mutations_are_rejected(change):
    with pytest.raises(ValueError):
        rf.Bias(**({'vbe_v': .85} | change)).validate()


def test_off_state_is_explicit_and_current_limit_is_strict():
    rf.Bias(0.).validate(off_state=True)
    with pytest.raises(ValueError):
        rf.Bias(0.).validate()
    with pytest.raises(ValueError):
        rf.Bias(.85).validate(off_state=True)
    b = rf.Bias(.85)
    assert b.legal_current(.01199)
    for current in (0., -.001, .012, .013, np.nan, np.inf):
        assert not b.legal_current(current)


def test_fixture_preserves_model_ports_and_nqs_dialect(tmp_path):
    b = rf.Bias(.85, sw_nqs=1)
    ng = rf.fixture(b, tmp_path/'ngspice/models/cornerHBT.lib', drive=0)
    xy = rf.fixture(b, tmp_path/'xyce/models/cornerHBT.lib', drive=1)
    assert ng.devices[2].pins == ('c', 'b', '0', '0')
    assert dict(ng.devices[2].parameters) == {'Nx': 4, 'sw_nqs': 1}
    assert dict(xy.devices[2].parameters) == {'Nx': 4}
    assert ng.devices[0].ac == (1., 0.) and ng.devices[1].ac is None
    assert xy.devices[0].ac is None and xy.devices[1].ac == (1., 0.)
    assert ng.libraries[0][1] == 'hbt_typ'


@pytest.fixture
def rejected_xyce(tmp_path):
    with TemporaryDirectory(prefix='rf-admission-', dir=tmp_path) as directory:
        root = Path(directory)
        warnings = ''.join(
            'Netlist warning in file input.lib at or near line 10\n'
            f'No model parameter {rating} found for model NPN13G2_NX_VBIC of type NPN,\n'
            'parameter ignored.\n' for rating in ('VBE_MAX', 'VBC_MAX', 'VCE_MAX'))
        topology = ('C level 1 (Capacitor) 1\nQ level 12 (VBIC 1.3 4T) 1\n'
                    'R level 1 (Resistor) 2\nV level 1 (Independent Voltage Source) 2\n'
                    'Total Devices 6\nEnd of Xyce(TM) Simulation\n')
        native = root/'native.log'
        native.write_text(warnings+topology, encoding='utf-8')
        ac = root/'circuit.cir.FD.prn'
        ac.write_text('Index FREQ Re(I(VB)) Im(I(VB))\n0 6e10 -0.002 0.003\n'
                      'End of Xyce(TM) Simulation\n', encoding='ascii')
        op = root/'circuit.cir.prn'
        op.write_text('Index I(VC)\n0 -0.001\nEnd of Xyce(TM) Simulation\n', encoding='ascii')
        yield CircuitRunResult('failed', raw_artifacts={'native.log': str(native),
            'circuit.cir.FD.prn': str(ac), 'circuit.cir.prn': str(op)}, provenance={'exit_code': 0})


def test_reviewed_xyce_warnings_allow_diagnosis_without_admission(rejected_xyce):
    data = rf.diagnostic_xyce_table(rejected_xyce, ACAnalysis(60e9, 60e9, 1, 'lin'))
    assert data['frequency'][0] == 60e9
    assert data['i(vb)'][0] == pytest.approx(-.002+.003j)
    op = rf.diagnostic_xyce_table(rejected_xyce, OPAnalysis())
    assert op['i(vc)'][0] == -.001
    assert rejected_xyce.state == 'failed'


@pytest.mark.parametrize('before,after', [
    ('VBE_MAX', 'TD'),
    ('Total Devices 6', 'Total Devices 7'),
    ('Q level 12 (VBIC 1.3 4T) 1', 'Q level 12 (VBIC 1.3 4T) 2'),
    ('End of Xyce(TM) Simulation', 'Run stopped'),
    ('Total Devices 6', 'Total Devices 6\nWARNING: fallback model'),
    ('Total Devices 6', 'Total Devices 6\nError: numerical problem'),
    ('Total Devices 6', 'Total Devices 6\nparameter ignored'),
])
def test_xyce_additional_warning_or_changed_topology_is_refused(rejected_xyce, before, after):
    path = Path(rejected_xyce.raw_artifacts['native.log'])
    path.write_text(path.read_text(encoding='utf-8').replace(before, after), encoding='utf-8')
    with pytest.raises(ValueError):
        rf.diagnostic_xyce_table(rejected_xyce, OPAnalysis())


@pytest.mark.parametrize('state,exit_code', [('accepted', 0), ('failed', 1), ('timeout', 0)])
def test_xyce_diagnostic_requires_completed_rejected_run(rejected_xyce, state, exit_code):
    rejected_xyce.state = state
    rejected_xyce.provenance['exit_code'] = exit_code
    with pytest.raises(ValueError):
        rf.diagnostic_xyce_table(rejected_xyce, OPAnalysis())


def test_xyce_truncated_native_table_is_refused(rejected_xyce):
    path = Path(rejected_xyce.raw_artifacts['circuit.cir.prn'])
    path.write_text('Index I(VC)\n0 -0.001\n', encoding='ascii')
    with pytest.raises(ValueError, match='completion footer'):
        rf.diagnostic_xyce_table(rejected_xyce, OPAnalysis())


_REQUIRED_ASSESSMENTS = {
    'ngspice_sweep_complete': (17, '==', 17),
    'published_ft_minimum': (350e9, '>=', 300e9),
    'published_fmax_minimum': (450e9, '>=', 400e9),
    'positive_output_conductance_60ghz': (.001, '>', 0.),
    'positive_dc_output_conductance': (.0001, '>', 0.),
    'k_identity': (1e-12, '<=', 1e-8),
    'off_state_passivity_s': (.999, '<=', 1+1e-6),
    'off_state_passivity_y': (1e-10, '>=', -1e-10),
    'refined_s_60ghz': (1e-9, '<=', 1e-6),
    'refined_unity_crossings': (1e-4, '<=', 1e-3),
    'dialect_engine_complex_s': (.005, '<=', .01),
    'dialect_engine_current': (.001, '<=', .01),
    'ngspice_warning_free': (True, 'bool', True),
    'temperature_parameter_verified': (True, 'bool', True),
    'dialect_comparison_coverage': (True, 'bool', True),
}


def _passing_assessments():
    return [rf.check('rf.'+name, value, comparator, threshold, 'Synthetic assessment for decision unit test')
            for name, (value, comparator, threshold) in _REQUIRED_ASSESSMENTS.items()]


def test_complete_prerequisites_are_eligible_without_promoting_central_admission():
    decision = rf.admission_decision(_passing_assessments())
    assert decision['eligible_for_scoped_demo'] is True
    assert decision['blocking_assessments'] == []
    assert 'proposal only' in decision['scope']


@pytest.mark.parametrize('name', tuple(_REQUIRED_ASSESSMENTS))
def test_each_missing_failed_or_blocked_prerequisite_prevents_eligibility(name):
    target = 'rf.'+name
    for state in ('missing', 'fail', 'blocked'):
        rows = _passing_assessments()
        if state == 'missing':
            rows = [row for row in rows if row['id'] != target]
        else:
            next(row for row in rows if row['id'] == target)['status'] = state
        decision = rf.admission_decision(rows)
        assert decision['eligible_for_scoped_demo'] is False
        assert target in decision['blocking_assessments']


def test_absent_assessment_set_never_passes_vacuously():
    decision = rf.admission_decision([])
    assert decision['eligible_for_scoped_demo'] is False
    assert set(decision['blocking_assessments']) >= {'rf.'+name for name in _REQUIRED_ASSESSMENTS}


def test_same_file_portability_and_conditional_stability_are_not_model_validity_gates():
    rows = _passing_assessments()+[
        rf.check('rf.same_file_xyce_admission', False, 'bool', True, 'Dialect-only diagnostic'),
        rf.check('rf.unconditional_stability_60ghz', False, 'bool', True, 'Amplifier stabilization required'),
    ]
    decision = rf.admission_decision(rows)
    assert decision['eligible_for_scoped_demo'] is True
    assert decision['blocking_assessments'] == []


@pytest.mark.parametrize('failed_duplicate_last', [False, True])
def test_duplicate_assessments_cannot_overwrite_failed_evidence(failed_duplicate_last):
    rows = _passing_assessments()
    duplicate = dict(rows[0], status='fail')
    rows.insert(len(rows) if failed_duplicate_last else 0, duplicate)
    decision = rf.admission_decision(rows)
    assert decision['eligible_for_scoped_demo'] is False
    assert 'duplicate_assessment_ids' in decision['blocking_assessments']


def test_missing_numerical_measurement_is_a_failed_assessment():
    rows = _passing_assessments()
    target = 'rf.refined_unity_crossings'
    missing = rf.check(target, None, '<=', 1e-3, 'Native crossing absent')
    assert missing['status'] == 'fail'
    rows = [missing if row['id'] == target else row for row in rows]
    decision = rf.admission_decision(rows)
    assert decision['eligible_for_scoped_demo'] is False
    assert target in decision['blocking_assessments']


@pytest.mark.parametrize('value', [None, np.nan, np.inf, -.01, .1])
def test_declared_pass_cannot_hide_missing_or_failed_measured_value(value):
    rows = _passing_assessments()
    target = 'rf.published_ft_minimum' if value == -.01 else 'rf.refined_s_60ghz'
    next(row for row in rows if row['id'] == target)['value'] = value
    decision = rf.admission_decision(rows)
    assert decision['eligible_for_scoped_demo'] is False
    assert target in decision['blocking_assessments']


@pytest.mark.parametrize('missing', ['value', 'comparator', 'threshold', 'status'])
def test_incomplete_assessment_cannot_pass_by_label(missing):
    rows = _passing_assessments()
    target = 'rf.refined_s_60ghz'
    del next(row for row in rows if row['id'] == target)[missing]
    decision = rf.admission_decision(rows)
    assert decision['eligible_for_scoped_demo'] is False
    assert target in decision['blocking_assessments']


def test_boolean_assessment_requires_true_not_truthy_number():
    rows = _passing_assessments()
    target = 'rf.temperature_parameter_verified'
    next(row for row in rows if row['id'] == target)['value'] = 1
    decision = rf.admission_decision(rows)
    assert decision['eligible_for_scoped_demo'] is False
    assert target in decision['blocking_assessments']


def test_vbic_identical_group_exponents_have_different_native_defaults():
    ng = rf.vbic_resistance_exponents('ngspice', {'XRB': .7, 'XRC': .3, 'xre': -.2})
    xy = rf.vbic_resistance_exponents('xyce', {'xrb': .7, 'xrc': .3, 'xre': -.2})
    assert ng == dict(xre=-.2, xrs=0., xrbx=.7, xrcx=.3, xrbi=0., xrci=0., xrbp=0.)
    assert xy == dict(xre=-.2, xrs=0., xrbx=.7, xrcx=.3, xrbi=.7, xrci=.3, xrbp=.3)
    assert ng != xy


def test_vbic_explicit_intrinsic_exponents_restore_semantic_equivalence():
    parameters = dict(xrb=.9, xrc=.245, xrbi=.9, xrci=.245, xrbp=.245)
    assert rf.vbic_resistance_exponents('ngspice', parameters) == rf.vbic_resistance_exponents('xyce', parameters)
    # Dropping just the intrinsic-base override reintroduces the discrepancy.
    del parameters['xrbi']
    assert rf.vbic_resistance_exponents('ngspice', parameters)['xrbi'] == 0.
    assert rf.vbic_resistance_exponents('xyce', parameters)['xrbi'] == .9


@pytest.mark.parametrize('engine,parameters', [
    ('unknown', {}), ('ngspice', {'xrbi': np.nan}), ('xyce', {'xrci': np.inf}),
    ('xyce', {'xrb': True}), ('ngspice', {'XRB': .7, 'xrb': .7}),
    ('ngspice', {'xrb': .7, 'xrbx': .2}), ('ngspice', {'xrc': .3, 'xrcx': .2}),
    ('xyce', {'unrecognized': 1.}), ('ngspice', {3: .7}),
    ('xyce', {'xrb': '0.7'}), ('ngspice', {'xrc': None}),
])
def test_vbic_exponents_refuse_ambiguous_or_nonfinite_parameters(engine, parameters):
    with pytest.raises(ValueError):
        rf.vbic_resistance_exponents(engine, parameters)


def test_xyce_explicit_external_exponent_is_not_an_alias_collision():
    value = rf.vbic_resistance_exponents('xyce', {'xrb': .7, 'xrbx': .2})
    assert value['xrbx'] == .2
    assert value['xrbi'] == .7


@pytest.fixture
def vbic_scratch(tmp_path):
    with TemporaryDirectory(prefix='vbic-unit-', dir=tmp_path) as directory:
        yield Path(directory)


def _synthetic_vbic_library(root):
    # Deliberately invented values; no foundry model contents are embedded.
    source = root/'source'
    source.mkdir()
    library = source/'cornerHBT.lib'
    library.write_text('* Synthetic fixture licence\n.LIB hbt_typ\n.param scale=1\n'
                       '.include sg13g2_hbt_mod.lib\n.ENDL hbt_typ\n'
                       '.LIB unrelated\n.param scale=2\n.ENDL unrelated\n', encoding='ascii')
    card = source/'sg13g2_hbt_mod.lib'
    card.write_text('* Synthetic fixture licence\n.subckt npn13G2 c b e s\n'
                    '.param nx=1\n+ selft=1\nQprobe c b e s model\n'
                    '.model npn13G2_NX_vbic npn\n+ level = 9\n+ vce_max = 2\n'
                    '+ td = 1e-12\n+ xrb = .7\nRprobe s 0 100\n.ends npn13G2\n'
                    '.subckt npn13G2_5t c b e s t\n.model other npn\n+ td = 2e-12\n'
                    '.ends npn13G2_5t\n', encoding='ascii')
    return library, card


def test_vbic_copy_retains_source_licences_ratings_and_other_wrappers(vbic_scratch):
    library, card = _synthetic_vbic_library(vbic_scratch)
    original_library, original_card = library.read_bytes(), card.read_bytes()
    destination = vbic_scratch/'variant'
    target = rf.copy_vbic_diagnostic_library(library, destination, {'td': 0., 'xrbi': .7})
    text = (destination/card.name).read_text()
    assert library.read_bytes() == original_library and card.read_bytes() == original_card
    assert target.read_text().startswith('* Synthetic fixture licence\n')
    assert text.startswith('* Synthetic fixture licence\n')
    assert '+ vce_max = 2' in text and '+ level = 9' in text
    assert '+ td = 0' in text and '+ xrbi =' in text
    assert text.split('.subckt npn13G2_5t', 1)[1].splitlines() == original_card.decode().split('.subckt npn13G2_5t', 1)[1].splitlines()
    assert '.LIB unrelated' not in target.read_text()
    assert (destination/'variant.json').is_file()


@pytest.mark.parametrize('override', [
    {'level': 12}, {'tnom': 20}, {'vbe_max': 0}, {'vbc_max': 0}, {'vce_max': 0},
    {'td': np.nan}, {'td': np.inf}, {'td': True}, {'td': '0\n.end'},
    {'td\n.end': 0.}, {'absent': 0.}, {'selft': 0.},
])
def test_vbic_copy_refuses_rating_mutation_injection_and_nonmodel_overrides(vbic_scratch, override):
    library, card = _synthetic_vbic_library(vbic_scratch)
    original = card.read_bytes()
    with pytest.raises(ValueError):
        rf.copy_vbic_diagnostic_library(library, vbic_scratch/'variant', override)
    assert card.read_bytes() == original
    assert not (vbic_scratch/'variant').exists()


@pytest.mark.parametrize('target', ['same', 'child', 'existing'])
def test_vbic_copy_refuses_source_tree_and_existing_destination(vbic_scratch, target):
    library, card = _synthetic_vbic_library(vbic_scratch)
    destination = {'same': library.parent, 'child': library.parent/'scratch',
                   'existing': vbic_scratch/'existing'}[target]
    if target == 'existing':
        destination.mkdir()
    with pytest.raises((ValueError, FileExistsError)):
        rf.copy_vbic_diagnostic_library(library, destination, {'td': 0.})
    assert '+ td = 1e-12' in card.read_text()


@pytest.mark.parametrize('mutation', ['no_nominal', 'duplicate_nominal', 'extra_include', 'duplicate_parameter', 'missing_wrapper'])
def test_vbic_copy_refuses_ambiguous_input_structure(vbic_scratch, mutation):
    library, card = _synthetic_vbic_library(vbic_scratch)
    if mutation == 'no_nominal':
        library.write_text(library.read_text().replace('hbt_typ', 'other'))
    elif mutation == 'duplicate_nominal':
        library.write_text(library.read_text()+'.LIB hbt_typ\n.include sg13g2_hbt_mod.lib\n.ENDL hbt_typ\n')
    elif mutation == 'extra_include':
        library.write_text(library.read_text().replace('.ENDL hbt_typ', '.include extra.lib\n.ENDL hbt_typ'))
    elif mutation == 'duplicate_parameter':
        card.write_text(card.read_text().replace('+ td = 1e-12', '+ td = 1e-12\n+ td = 3e-12'))
    else:
        card.write_text(card.read_text().replace('.subckt npn13G2 c', '.subckt absent c'))
    with pytest.raises(ValueError):
        rf.copy_vbic_diagnostic_library(library, vbic_scratch/'variant', {'td': 0.})


def _vbic_grid(root, biases=(rf.Bias(.85, sw_nqs=1), rf.Bias(.94, sw_nqs=1))):
    rows = []
    y = _hybrid_pi([40e9, 60e9])
    for i, bias in enumerate(biases):
        for engine in ('ngspice', 'xyce'):
            path = root/f'{i}-{engine}.npz'
            np.savez(path, frequency_hz=[40e9, 60e9], y=y, s=np.zeros_like(y))
            rows.append(dict(engine=engine, bias=rf.asdict(bias), collector_current_a=.001*(i+1), arrays=str(path)))
    return rows, list(biases)


def test_vbic_complete_grid_recomputes_s_and_never_grants_admission(vbic_scratch):
    rows, biases = _vbic_grid(vbic_scratch)
    result = rf.compare_vbic_spot_grid(rows[::-1], biases)
    assert result['numerical_pass'] is True
    assert result['max_complex_s_delta'] == 0.
    assert result['threshold'] == .01
    assert result['attempted_biases'] == result['paired_biases'] == 2
    assert result['exclusions'] == []
    assert result['rf_model_admitted'] is False


def test_vbic_phase_only_failure_cannot_hide_behind_equal_cached_s(vbic_scratch):
    rows, biases = _vbic_grid(vbic_scratch)
    s = rf.rf_metrics(_hybrid_pi([40e9, 60e9]))['s']
    shifted = s*np.exp(.04j)
    np.testing.assert_allclose(abs(shifted), abs(s), rtol=1e-14)
    np.savez(rows[1]['arrays'], frequency_hz=[40e9, 60e9], y=_from_s(shifted), s=np.zeros_like(s))
    result = rf.compare_vbic_spot_grid(rows, biases)
    assert result['max_complex_s_delta'] == pytest.approx(np.max(abs(shifted-s)))
    assert result['max_complex_s_delta'] > .01
    assert result['numerical_pass'] is False


@pytest.mark.parametrize('mutation', ['missing_row', 'duplicate_row', 'wrong_engine', 'changed_vce', 'changed_nqs',
                                     'missing_array', 'legal_mismatch', 'nan_current', 'inf_current'])
def test_vbic_grid_refuses_unpaired_or_failed_operating_points(vbic_scratch, mutation):
    rows, biases = _vbic_grid(vbic_scratch)
    if mutation == 'missing_row':
        rows.pop()
    elif mutation == 'duplicate_row':
        rows.append(rows[0])
    elif mutation == 'wrong_engine':
        rows[0]['engine'] = 'unknown'
    elif mutation in ('changed_vce', 'changed_nqs'):
        rows[0]['bias']['vce_v' if mutation == 'changed_vce' else 'sw_nqs'] = 1.1 if mutation == 'changed_vce' else 0
    elif mutation == 'missing_array':
        del rows[0]['arrays']
    elif mutation == 'legal_mismatch':
        rows[0]['collector_current_a'] = .012
    else:
        # Both engines failing one bias must not silently admit the remaining bias.
        for row in rows[:2]:
            row['collector_current_a'] = np.nan if mutation == 'nan_current' else np.inf
    with pytest.raises(ValueError):
        rf.compare_vbic_spot_grid(rows, biases)


@pytest.mark.parametrize('frequency,y', [
    ([40e9], _hybrid_pi([40e9])), ([40e9, 61e9], _hybrid_pi([40e9, 61e9])),
    ([60e9, 40e9], _hybrid_pi([60e9, 40e9])), ([40e9, 60e9], np.ones((1, 2, 2))),
    ([40e9, 60e9], np.full((2, 2, 2), np.nan)), ([40e9, 60e9], np.ones((2, 3, 3))),
])
def test_vbic_grid_refuses_incomplete_frequency_and_admittance_arrays(vbic_scratch, frequency, y):
    rows, biases = _vbic_grid(vbic_scratch)
    np.savez(rows[0]['arrays'], frequency_hz=frequency, y=y)
    with pytest.raises(ValueError):
        rf.compare_vbic_spot_grid(rows, biases)


def test_vbic_grid_excludes_only_paired_illegal_current_and_retains_reason(vbic_scratch):
    rows, biases = _vbic_grid(vbic_scratch)
    for row in rows[2:]:
        row['collector_current_a'] = .012
        del row['arrays']
    result = rf.compare_vbic_spot_grid(rows, biases)
    assert result['numerical_pass'] and result['paired_biases'] == 1
    assert len(result['exclusions']) == 1
    assert result['exclusions'][0]['currents_a'] == [.012, .012]
    assert result['exclusions'][0]['bias'] == rf.asdict(biases[1])
    for row in rows[:2]:
        row['collector_current_a'] = .012
    with pytest.raises(ValueError, match='No paired legal'):
        rf.compare_vbic_spot_grid(rows, biases)


@pytest.mark.parametrize('expected', [[], [rf.Bias(.85), rf.Bias(.85)]])
def test_vbic_grid_refuses_empty_or_duplicate_expected_grid(expected):
    with pytest.raises(ValueError):
        rf.compare_vbic_spot_grid([], expected)


@pytest.mark.parametrize('engine', ['ngspice', 'xyce'])
def test_vbic_spot_characterization_uses_complete_native_columns(vbic_scratch, monkeypatch, engine):
    job = rf.AdmissionRun(vbic_scratch/'job')
    calls = []
    y = _hybrid_pi([40e9, 60e9])

    def solve(actual_engine, library, bias, analysis, **kwargs):
        assert actual_engine == engine
        assert kwargs['diagnostic'] is (engine == 'xyce')
        assert kwargs['reltol'] == 1e-11
        calls.append((analysis.kind, kwargs.get('drive')))
        job.counter += 1
        if isinstance(analysis, OPAnalysis):
            return {'i(vc)': np.array([-.002]), 'i(vb)': np.array([-1e-6]), 'v(xq.t)': np.array([10.])}
        i = [40e9, 60e9].index(analysis.start_hz)
        assert analysis.start_hz == analysis.stop_hz and analysis.points == 1
        drive = kwargs['drive']
        voltage = np.eye(2)[:, drive]
        current = -y[i] @ voltage
        return {'frequency': np.array([analysis.start_hz]), 'v(b)': voltage[:1], 'v(c)': voltage[1:],
                'i(vb)': current[:1], 'i(vc)': current[1:]}

    monkeypatch.setattr(job, 'solve', solve)
    row = rf.characterize_vbic_spots(job, engine, vbic_scratch/'unused.lib', rf.Bias(.85), reltol=1e-11)
    assert calls == [('op', None), ('ac', 0), ('ac', 1), ('ac', 0), ('ac', 1)]
    assert row['collector_current_a'] == .002 and row['legal_current']
    assert row['diagnostic_only'] is (engine == 'xyce')
    with np.load(row['arrays']) as data:
        np.testing.assert_allclose(data['y'], y, atol=1e-15)
        np.testing.assert_allclose(data['s'], rf.rf_metrics(y)['s'], atol=1e-15)


@pytest.mark.parametrize('failure', ['overcurrent', 'hot', 'wrong_frequency'])
def test_vbic_spot_characterization_refuses_invalid_state_before_publishing_arrays(vbic_scratch, monkeypatch, failure):
    job = rf.AdmissionRun(vbic_scratch/'job')
    calls = []

    def solve(engine, library, bias, analysis, **kwargs):
        calls.append(analysis.kind)
        if isinstance(analysis, OPAnalysis):
            return {'i(vc)': np.array([-.012 if failure == 'overcurrent' else -.001]),
                    'i(vb)': np.array([-1e-6]), 'v(xq.t)': np.array([99. if failure == 'hot' else 0.])}
        return {'frequency': np.array([41e9]), 'i(vb)': np.array([0.])}

    monkeypatch.setattr(job, 'solve', solve)
    if failure == 'overcurrent':
        row = rf.characterize_vbic_spots(job, 'ngspice', vbic_scratch/'unused.lib', rf.Bias(.85))
        assert not row['legal_current'] and 'excluded_reason' in row and 'arrays' not in row
    else:
        with pytest.raises(ValueError):
            rf.characterize_vbic_spots(job, 'ngspice', vbic_scratch/'unused.lib', rf.Bias(.85))
    assert calls == (['op', 'ac'] if failure == 'wrong_frequency' else ['op'])
    assert not list(job.root.glob('*.npz'))


@pytest.mark.parametrize('engine,bias', [('unknown', rf.Bias(.85)), ('ngspice', rf.Bias(.85, sw_nqs=1))])
def test_vbic_spot_refuses_unknown_dialect_or_silently_dropped_delay_switch(vbic_scratch, engine, bias):
    job = rf.AdmissionRun(vbic_scratch/'job')
    with pytest.raises(ValueError):
        rf.characterize_vbic_spots(job, engine, vbic_scratch/'missing.lib', bias)
    assert job.counter == 0


def test_vbic_spot_refuses_nonfinite_op_instead_of_marking_it_overcurrent(vbic_scratch, monkeypatch):
    job = rf.AdmissionRun(vbic_scratch/'job')
    monkeypatch.setattr(job, 'solve', lambda *args, **kwargs: {
        'i(vc)': np.array([np.nan]), 'i(vb)': np.array([0.])})
    with pytest.raises(ValueError, match='Finite native OP'):
        rf.characterize_vbic_spots(job, 'ngspice', vbic_scratch/'missing.lib', rf.Bias(.85))
    assert not list(job.root.glob('*.npz'))


R6_SPOTS = (40e9, 58e9, 60e9, 62e9)


def _r6_spot_grid(root):
    biases = [rf.Bias(.85, sw_nqs=1), rf.Bias(.90, sw_nqs=1)]
    rows = []
    y = _hybrid_pi(R6_SPOTS)
    for i, bias in enumerate(biases):
        for engine in ('ngspice', 'xyce'):
            path = root/f'r6-{i}-{engine}.npz'
            np.savez(path, frequency_hz=R6_SPOTS, y=y, s=np.zeros_like(y))
            rows.append(dict(engine=engine, bias=rf.asdict(bias), collector_current_a=.002,
                             arrays=str(path)))
    return rows, biases


def test_r6_spots_report_each_frequency_and_exact_worst_complex_entry(vbic_scratch):
    rows, biases = _r6_spot_grid(vbic_scratch)
    original = rf.rf_metrics(_hybrid_pi(R6_SPOTS))['s']
    expected = []
    for i, row in enumerate((rows[1], rows[3])):
        s = original.copy()
        for j in range(len(R6_SPOTS)):
            # Each frequency has a different winning bias/entry and phase error.
            entry = (j % 2, (j//2) % 2)
            shift = .02 if i == j % 2 else .003
            s[j][entry] *= np.exp(1j*shift)
            if i == j % 2:
                expected.append((j, biases[i], entry, abs(s[j][entry]-original[j][entry])))
        np.testing.assert_allclose(abs(s), abs(original), rtol=1e-14)
        np.savez(row['arrays'], frequency_hz=R6_SPOTS, y=_from_s(s), s=original)
    result = rf.compare_vbic_spot_grid(rows, biases, frequency_hz=R6_SPOTS)
    assert result['frequency_hz'] == list(R6_SPOTS)
    assert result['paired_biases'] == 2 and result['rf_model_admitted'] is False
    for j, bias, entry, delta in expected:
        worst = result['per_frequency'][j]
        assert worst['frequency_hz'] == R6_SPOTS[j]
        assert worst['worst_bias'] == rf.asdict(bias)
        assert worst['worst_s_index'] == list(entry)
        assert worst['max_complex_s_delta'] == pytest.approx(delta, abs=1e-14)
    assert result['max_complex_s_delta'] == pytest.approx(max(v[-1] for v in expected))


@pytest.mark.parametrize('frequency', [
    [40e9, 60e9], [40e9, 58e9, 60e9], [40e9, 58e9, 60e9, 63e9],
    [40e9, 60e9, 58e9, 62e9], [40e9, 58e9, 58e9, 62e9],
])
def test_r6_spots_refuse_missing_or_changed_locked_frequency(vbic_scratch, frequency):
    rows, biases = _r6_spot_grid(vbic_scratch)
    np.savez(rows[1]['arrays'], frequency_hz=frequency, y=_hybrid_pi(frequency))
    with pytest.raises(ValueError):
        rf.compare_vbic_spot_grid(rows, biases, frequency_hz=R6_SPOTS)


def test_r6_spots_refuse_dropped_frozen_bias_even_if_remaining_points_match(vbic_scratch):
    rows, biases = _r6_spot_grid(vbic_scratch)
    with pytest.raises(ValueError, match='Full paired bias grid'):
        rf.compare_vbic_spot_grid(rows[2:], biases, frequency_hz=R6_SPOTS)


def test_r6_spots_phase_error_above_unchanged_threshold_fails(vbic_scratch):
    rows, biases = _r6_spot_grid(vbic_scratch)
    s = rf.rf_metrics(_hybrid_pi(R6_SPOTS))['s']
    shifted = s.copy()
    shifted[-1] *= np.exp(.04j)
    np.testing.assert_allclose(abs(shifted), abs(s), rtol=1e-14)
    np.savez(rows[1]['arrays'], frequency_hz=R6_SPOTS, y=_from_s(shifted), s=s)
    result = rf.compare_vbic_spot_grid(rows, biases, frequency_hz=R6_SPOTS)
    assert result['threshold'] == .01 and result['numerical_pass'] is False
    assert result['per_frequency'][-1]['max_complex_s_delta'] > .01
    assert result['per_frequency'][-1]['worst_bias']['vbe_v'] == .85


@pytest.mark.parametrize('frequency', [[], [0.], [-1.], [np.nan], [np.inf], [40e9+1j],
                                       [60e9, 40e9], [40e9, 40e9], [[40e9]]])
def test_r6_spots_refuse_invalid_requested_grid_before_execution(vbic_scratch, frequency):
    job = rf.AdmissionRun(vbic_scratch/'job')
    with pytest.raises(ValueError):
        rf.characterize_vbic_spots(job, 'xyce', vbic_scratch/'unused.lib', rf.Bias(.85),
                                  frequency_hz=frequency, diagnostic=False)
    assert job.counter == 0
    with pytest.raises(ValueError):
        rf.compare_vbic_spot_grid([], [rf.Bias(.85)], frequency_hz=frequency)


@pytest.mark.parametrize('engine', ['ngspice', 'xyce'])
def test_r6_native_spots_retain_both_columns_without_diagnostic_fallback(vbic_scratch, monkeypatch, engine):
    job = rf.AdmissionRun(vbic_scratch/'job')
    calls = []
    y = _hybrid_pi(R6_SPOTS)
    voltage = np.array([[1+.1j, -.2j], [.15, .8-.1j]], dtype=np.complex128)

    def solve(actual_engine, library, bias, analysis, **kwargs):
        assert actual_engine == engine and kwargs['diagnostic'] is False
        assert kwargs['reltol'] == 1e-11
        job.counter += 1
        if isinstance(analysis, OPAnalysis):
            calls.append(('op', None, None))
            return {'i(vc)': np.array([-.002]), 'i(vb)': np.array([-1e-6]), 'v(xq.t)': np.array([8.])}
        i = R6_SPOTS.index(analysis.start_hz)
        drive = kwargs['drive']
        calls.append(('ac', analysis.start_hz, drive))
        assert analysis.stop_hz == analysis.start_hz and analysis.points == 1
        v = voltage[:, drive]
        current = -y[i] @ v
        return {'frequency': np.array([analysis.start_hz]), 'v(b)': v[:1], 'v(c)': v[1:],
                'i(vb)': current[:1], 'i(vc)': current[1:]}

    monkeypatch.setattr(job, 'solve', solve)
    row = rf.characterize_vbic_spots(job, engine, vbic_scratch/engine/'unused.lib',
                                    rf.Bias(.85, sw_nqs=1), reltol=1e-11,
                                    frequency_hz=R6_SPOTS, diagnostic=False)
    assert calls == [('op', None, None)]+[('ac', f, drive) for f in R6_SPOTS for drive in (0, 1)]
    assert row['diagnostic_only'] is False and row['legal_current'] is True
    with np.load(row['arrays']) as data:
        np.testing.assert_array_equal(data['frequency_hz'], R6_SPOTS)
        np.testing.assert_allclose(data['y'], y, atol=1e-15)
        np.testing.assert_allclose(data['voltage'], np.broadcast_to(voltage, (4, 2, 2)), atol=1e-15)
        np.testing.assert_allclose(data['source_current'], -(y @ voltage), atol=1e-15)


def test_r6_native_failure_does_not_publish_arrays(vbic_scratch, monkeypatch):
    job = rf.AdmissionRun(vbic_scratch/'job')
    def solve(*args, **kwargs):
        assert kwargs['diagnostic'] is False
        raise RuntimeError('unreviewed native warning')
    monkeypatch.setattr(job, 'solve', solve)
    with pytest.raises(RuntimeError, match='unreviewed native warning'):
        rf.characterize_vbic_spots(job, 'xyce', vbic_scratch/'unused.lib', rf.Bias(.85),
                                  frequency_hz=R6_SPOTS, diagnostic=False)
    assert not list(job.root.glob('*.npz'))


@pytest.mark.parametrize('diagnostic', [1, 'false', None])
def test_r6_spots_refuse_ambiguous_diagnostic_policy(vbic_scratch, diagnostic):
    job = rf.AdmissionRun(vbic_scratch/'job')
    with pytest.raises(ValueError):
        rf.characterize_vbic_spots(job, 'xyce', vbic_scratch/'unused.lib', rf.Bias(.85),
                                  frequency_hz=R6_SPOTS, diagnostic=diagnostic)
    assert job.counter == 0


def _frozen_r6_manifest():
    return dict(frequencies_hz=[58e9, 60e9, 62e9],
                bias=dict(vce_v=1.2, vbe_v=.85, emitter_v=0., substrate_v=0., Nx=4, sw_nqs=0),
                corner='hbt_typ', temperature_c=27.,
                device=dict(model='npn13G2', Nx=4, Ny=1, pdk_id='IHP-SG13G2',
                            terminals=['c', 'b', 'e', 'bn'],
                            bias=dict(vce_v=1.2, vbe_v=.85, emitter_v=0., substrate_v=0.),
                            corner='hbt_typ', temperature_c=27., sw_nqs=0),
                zref_ohm=50., source_impedance_ohm=50., output_termination_ohm=50.,
                harmonic_count=0, wave_convention='power-rms:+jwt')


def test_r6_protocol_preserves_frozen_target_and_declares_compatibility_difference():
    manifest = _frozen_r6_manifest()
    policy = rf.r6_band_protocol(manifest)
    assert manifest == _frozen_r6_manifest()
    assert policy['frozen_target_bias'] == manifest['bias']
    assert policy['locked_r6_frequencies_hz'] == manifest['frequencies_hz']
    assert policy['frequency_hz'] == list(R6_SPOTS)
    assert policy['frozen_target_bias']['sw_nqs'] == 0
    compatibility = policy['compatibility']
    assert compatibility['ngspice_sw_nqs'] == 1
    assert compatibility['matched_td_s'] == 2.8e-13
    assert compatibility['overrides_both_dialects'] == dict(xrbi=.9, xrci=.245, xrbp=.245)
    assert compatibility['self_heating'] is True
    assert 'sw_nqs=0' in compatibility['target_disposition']
    assert 'sw_nqs=1' in compatibility['target_disposition']
    assert .85 in policy['vbe_v'] and .96 in policy['vbe_v']
    assert policy['threshold'] == .01 and policy['refined_reltol'] < policy['reltol']
    assert set(policy['experimental']) == {'electrothermal', 'low frequency', 'transient/HB/noise',
                                           'corners', 'temperature range', 'measured-silicon validation'}


@pytest.mark.parametrize('mutation', [
    'missing_frequency', 'changed_frequency', 'reordered_frequency', 'vbe', 'vce', 'nx',
    'nqs', 'emitter', 'substrate', 'missing_bias_field', 'extra_bias_field', 'corner', 'temperature',
])
def test_r6_protocol_refuses_changed_or_incomplete_frozen_target(mutation):
    manifest = _frozen_r6_manifest()
    if mutation == 'missing_frequency':
        manifest['frequencies_hz'].pop()
    elif mutation == 'changed_frequency':
        manifest['frequencies_hz'][0] = 57e9
    elif mutation == 'reordered_frequency':
        manifest['frequencies_hz'].reverse()
    elif mutation in ('vbe', 'vce', 'nx', 'nqs', 'emitter', 'substrate'):
        name, value = {'vbe': ('vbe_v', .84), 'vce': ('vce_v', 1.3), 'nx': ('Nx', 5),
                       'nqs': ('sw_nqs', 1), 'emitter': ('emitter_v', .01),
                       'substrate': ('substrate_v', .01)}[mutation]
        manifest['bias'][name] = value
    elif mutation == 'missing_bias_field':
        del manifest['bias']['substrate_v']
    elif mutation == 'extra_bias_field':
        manifest['bias']['unreviewed'] = 1
    elif mutation == 'corner':
        manifest['corner'] = 'hbt_fast'
    else:
        manifest['temperature_c'] = 28.
    with pytest.raises(ValueError, match='frozen R6'):
        rf.r6_band_protocol(manifest)


@pytest.mark.parametrize('name,value', [
    ('model', 'npn13G2_5t'), ('Nx', 5), ('Ny', 2), ('pdk_id', 'another-PDK'),
    ('terminals', ['b', 'c', 'e', 'bn']), ('terminals', ['c', 'b', 'e']),
    ('corner', 'hbt_fast'), ('temperature_c', 28.), ('sw_nqs', 1),
])
def test_r6_protocol_refuses_nested_device_identity_inconsistency(name, value):
    manifest = _frozen_r6_manifest()
    manifest['device'][name] = value
    with pytest.raises(ValueError, match='Frozen R6 device'):
        rf.r6_band_protocol(manifest)


@pytest.mark.parametrize('name', ['vce_v', 'vbe_v', 'emitter_v', 'substrate_v'])
def test_r6_protocol_refuses_nested_bias_inconsistency(name):
    manifest = _frozen_r6_manifest()
    manifest['device']['bias'][name] += .01
    with pytest.raises(ValueError, match='Frozen R6 device'):
        rf.r6_band_protocol(manifest)


@pytest.mark.parametrize('name', ['device', 'zref_ohm', 'source_impedance_ohm',
                                  'output_termination_ohm', 'harmonic_count', 'wave_convention'])
def test_r6_protocol_refuses_missing_device_or_reference_binding(name):
    manifest = _frozen_r6_manifest()
    del manifest[name]
    with pytest.raises(ValueError, match='Frozen R6 device'):
        rf.r6_band_protocol(manifest)


@pytest.mark.parametrize('name,value', [
    ('zref_ohm', 75.), ('source_impedance_ohm', 75.), ('output_termination_ohm', 75.),
    ('harmonic_count', 1), ('wave_convention', 'power-rms:-jwt'),
    ('wave_convention', 'voltage-peak:+jwt'),
])
def test_r6_protocol_refuses_changed_references_harmonics_and_wave_convention(name, value):
    manifest = _frozen_r6_manifest()
    manifest[name] = value
    with pytest.raises(ValueError, match='Frozen R6 device'):
        rf.r6_band_protocol(manifest)


@pytest.mark.parametrize('opt_in', [False, True])
def test_r6_job_routes_explicit_xyce_policy_and_retains_warning_provenance(vbic_scratch, monkeypatch, opt_in):
    calls = []
    provenance = dict(soa_monitoring_lost=opt_in, soa_warning_texts=['retained native diagnostic'] if opt_in else [])
    vectors = {'i(vc)': np.array([-.002])}
    class Adapter:
        def __init__(self, root, *, allow_npn13g2_soa_warnings):
            calls.append(allow_npn13g2_soa_warnings)
        def run(self, spec):
            assert spec.engine == 'xyce' and spec.temperature_k == 300.15
            return CircuitRunResult('accepted', nodes=vectors, provenance=provenance)
    monkeypatch.setattr(rf, 'XyceAdapter', Adapter)
    job = rf.AdmissionRun(vbic_scratch/'job', allow_npn13g2_soa_warnings=opt_in)
    data = job.solve('xyce', vbic_scratch/'unused.lib', rf.Bias(.85), OPAnalysis())
    np.testing.assert_array_equal(data['i(vc)'], vectors['i(vc)'])
    assert calls == [opt_in]
    assert job.runs[0]['state'] == 'accepted' and job.runs[0]['diagnostic_only'] is False
    assert job.runs[0]['provenance'] == provenance
    assert rf.json.loads((job.root/'runs.json').read_text())[0]['provenance'] == provenance


@pytest.mark.parametrize('opt_in', [False, True])
def test_r6_job_failed_policy_never_uses_diagnostic_fallback_without_request(vbic_scratch, monkeypatch, opt_in):
    class Adapter:
        def __init__(self, root, **kwargs):
            assert kwargs['allow_npn13g2_soa_warnings'] is opt_in
        def run(self, spec):
            return CircuitRunResult('failed', diagnostics={'code': 'native_warning'},
                                    provenance={'exit_code': 0})
    monkeypatch.setattr(rf, 'XyceAdapter', Adapter)
    monkeypatch.setattr(rf, 'diagnostic_xyce_table', lambda *args: pytest.fail('Unexpected diagnostic fallback'))
    job = rf.AdmissionRun(vbic_scratch/'job', allow_npn13g2_soa_warnings=opt_in)
    with pytest.raises(RuntimeError, match='native_warning'):
        job.solve('xyce', vbic_scratch/'unused.lib', rf.Bias(.85), OPAnalysis(), diagnostic=False)
    assert job.runs[0]['state'] == 'failed' and job.runs[0]['diagnostic_only'] is False
    assert rf.json.loads((job.root/'runs.json').read_text())[0]['state'] == 'failed'


def test_r6_job_xyce_opt_in_does_not_change_ngspice_policy(vbic_scratch, monkeypatch):
    class Adapter:
        def __init__(self, root):
            pass
        def run(self, spec):
            assert spec.engine == 'ngspice'
            return CircuitRunResult('failed', diagnostics={'code': 'native_warning'})
    monkeypatch.setattr(rf, 'NgspiceAdapter', Adapter)
    job = rf.AdmissionRun(vbic_scratch/'job', allow_npn13g2_soa_warnings=True)
    with pytest.raises(RuntimeError, match='native_warning'):
        job.solve('ngspice', vbic_scratch/'unused.lib', rf.Bias(.85), OPAnalysis())
    assert job.runs[0]['state'] == 'failed'


@pytest.mark.parametrize('opt_in', [1, 'true', None])
def test_r6_job_refuses_ambiguous_soa_opt_in_before_creating_output(vbic_scratch, opt_in):
    with pytest.raises(ValueError):
        rf.AdmissionRun(vbic_scratch/'job', allow_npn13g2_soa_warnings=opt_in)
    assert not (vbic_scratch/'job').exists()
