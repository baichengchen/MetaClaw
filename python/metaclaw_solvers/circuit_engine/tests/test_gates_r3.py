"""Independent R3 spectral/error-budget controls; native adapter tests are separate."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

from metaclaw_solvers.circuit_engine import gates_r3 as gate


@pytest.fixture
def owned_root():
    root = Path('tmp/harp/handover/test-fixtures/L29')
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='gate-', dir=root) as directory:
        yield Path(directory)


def test_check_ids_and_thresholds_match_predeclared_contract():
    requirements = json.loads(Path('docs/harp/contracts/GATE_REQUIREMENTS.json').read_text(encoding='utf-8'))
    assert gate.CHECK_IDS == tuple(requirements['gates']['R3']['required_checks'])
    assert gate.ORDERS[:4] == (3, 5, 9, 15)


def test_hb_coefficients_have_correct_resistor_power_without_peak_phasor_conversion():
    f = np.arange(-3, 4, dtype=np.float64)*1e3
    c = np.array([.01j, -.02, .2j, .4, -.2j, -.02, -.01j])
    result = SimpleNamespace(state='accepted', diagnostics={}, vectors={'frequency': f, 'v(out)': c})
    p = gate.spectral_powers(result, 1e3, 'v(out)', 50., 3)
    np.testing.assert_allclose(p, [.4**2/50, 2*.2**2/50, 2*.02**2/50, 2*.01**2/50])
    result.state = 'failed'
    with pytest.raises(ValueError, match='Accepted'):
        gate.spectral_powers(result, 1e3, 'v(out)', 50., 3)


@pytest.mark.parametrize('mutation', ['missing', 'zero', 'unordered', 'nonfinite'])
def test_native_spectrum_never_fills_missing_or_unresolved_harmonics(mutation):
    f = np.arange(-3, 4, dtype=np.float64)*1e3
    c = np.ones(7, dtype=np.complex128)
    if mutation == 'missing':
        f, c = f[:-1], c[:-1]
    elif mutation == 'zero':
        c[-1] = 0
    elif mutation == 'unordered':
        f[2] = f[1]
    else:
        c[-1] = np.nan
    result = SimpleNamespace(state='accepted', diagnostics={}, vectors={'frequency': f, 'v(out)': c})
    with pytest.raises(ValueError):
        gate.spectral_powers(result, 1e3, 'v(out)', 50., 3)


def decreasing_ladder():
    powers = []
    for index, order in enumerate(gate.ORDERS):
        exact = 1/(1+np.arange(order+1, dtype=np.float64))**2
        powers.append(exact*10**(.1*(.1**index)/10))
    return powers


def order_reference():
    return 1/(1+np.arange(gate.HARMONICS+1, dtype=np.float64))**2


def test_harmonic_order_metric_retains_every_bin_and_all_coarse_changes():
    measured = gate.order_metrics(gate.ORDERS, decreasing_ladder(), order_reference())
    assert measured['every_harmonic_decreasing']
    assert measured['every_harmonic_has_two_changes']
    assert measured['finest_maximum_change_db'] <= .05
    assert len(measured['successive_db_by_harmonic']['0']) == len(gate.ORDERS)-1
    assert len(measured['successive_db_by_harmonic']['15']) == 3


@pytest.mark.parametrize('mutation', ['finest', 'penultimate', 'missing_order', 'wrong_length', 'wrong_reference'])
def test_harmonic_refinement_detects_plateau_threshold_miss_or_incomplete_inputs(mutation):
    rows, orders = decreasing_ladder(), gate.ORDERS
    reference = order_reference()
    if mutation == 'finest':
        rows[-1][15] *= 10**(.1/10)
    elif mutation == 'penultimate':
        rows[-3][15] *= 10**(.1/10)
    elif mutation == 'missing_order':
        orders, rows = orders[1:], rows[1:]
    elif mutation == 'wrong_length':
        rows[1] = rows[1][:-1]
    else:
        reference = reference[:-1]
    if mutation in ('missing_order', 'wrong_length', 'wrong_reference'):
        with pytest.raises(ValueError):
            gate.order_metrics(orders, rows, reference)
    else:
        measured = gate.order_metrics(orders, rows, reference)
        assert measured['last_two_significant_maximum_change_db'] > .05
        if mutation == 'penultimate':
            assert measured['finest_significant_maximum_change_db'] < .05


def test_r3_a1_significance_matches_transient_exactly_and_always_includes_dc():
    reference = order_reference()
    reference[0] = reference[1]*1e-30
    reference[4:7] = reference[1]*np.array([1e-6, 1e-6*(1-1e-10), 1e-20])
    measured = gate.order_metrics(gate.ORDERS, decreasing_ladder(), reference)
    transient = gate.transient_metrics(reference, [reference]*3, [0.]*3)
    assert measured['compared_harmonics'] == transient['compared_harmonics']
    assert 0 in measured['compared_harmonics'] and 4 in measured['compared_harmonics']
    assert 5 not in measured['compared_harmonics'] and 6 not in measured['compared_harmonics']
    np.testing.assert_array_equal(measured['reference_power_w'], reference)


@pytest.mark.parametrize('mutation,order_status,aft_status', [
    ('coarse_wobble', 'pass', 'pass'), ('finest_0.1_db', 'fail', 'fail'),
    ('finest_0.02_db', 'pass', 'fail'), ('penultimate_0.1_db', 'fail', 'pass'),
    ('minus_200_dbc', 'pass', 'pass'), ('tiny_dc', 'fail', 'fail'),
    ('exact_cut', 'fail', 'fail')])
def test_r3_a1_actual_checks_use_reference_significance_and_two_step_plateau(
        owned_root, monkeypatch, mutation, order_status, aft_status):
    suite = gate.R3Suite(owned_root/'suite')
    rows, reference = decreasing_ladder(), order_reference()
    if mutation == 'coarse_wobble':
        rows[3][2] *= 10**(.5/10)
    elif mutation == 'finest_0.1_db':
        rows[-1][15] *= 10**(.1/10)
    elif mutation == 'finest_0.02_db':
        rows[-1][15] *= 10**(.02/10)
    elif mutation == 'penultimate_0.1_db':
        rows[-3][15] *= 10**(.1/10)
    else:
        harmonic = 0 if mutation == 'tiny_dc' else 15
        relative = 1e-20 if mutation == 'minus_200_dbc' else (1e-30 if harmonic == 0 else 1e-6)
        reference[harmonic] = reference[1]*relative
        for row in rows:
            if len(row) > harmonic:
                row[harmonic] = reference[harmonic]
        rows[-1][harmonic] *= 10**(.1/10)
    suite.measurements['refined_transient'] = {fixture.name: dict(reference_power_w=reference.tolist())
        for fixture in suite.fixtures}
    suite.measurements['engine_probe'] = {name: dict(status='supported',
        provenance={'version_text': 'XyceNF Release 7.10.0'}, raw_artifacts={'native.log': 'test-only.log'})
        for name in ('op', 'dc', 'ac', 'tran', 'hb')}
    monkeypatch.setattr(suite, 'solve', lambda fixture: rows)
    monkeypatch.setattr(gate, 'spectral_powers', lambda result, *args: result)
    suite.measure(gate.CHECK_IDS[1], '<=', .05, suite.convergence)
    def output_only(fixture, order, **options):
        count = options['hb_num_time_points']
        return SimpleNamespace(spectra={'hb_td:time': np.arange(count)}, powers=reference)
    monkeypatch.setattr(suite, 'run_hb', output_only)
    monkeypatch.setattr(gate, 'spectral_powers', lambda result, *args: result.powers)
    suite.measure(gate.CHECK_IDS[3], '<=', .01, suite.aft)
    assert [row['status'] for row in suite.checks] == [order_status, aft_status]
    assert all('R3-A1' in row['detail'] for row in suite.checks)
    for row in suite.measurements['harmonic_order'].values():
        assert len(row['finest_per_harmonic_change_db']) == gate.HARMONICS+1
        assert len(row['successive_db_by_harmonic']['0']) == len(gate.ORDERS)-1
        if mutation == 'minus_200_dbc':
            assert 15 not in row['compared_harmonics']
            assert row['finest_per_harmonic_change_db'][15] > .09
        if mutation == 'coarse_wobble':
            assert not row['every_harmonic_decreasing']
    for row in suite.measurements['aft']['output_reconstruction_only'].values():
        assert row['saved_points'] == [257, 513, 1025]
        assert row['successive_harmonic_change_db'] == [0., 0.]


@pytest.mark.parametrize('mutation', ['unbound_engine', 'unbound_version', 'unprobed_version'])
def test_r3_a1_engine_without_collocation_binding_stays_blocked(owned_root, monkeypatch, mutation):
    suite = gate.R3Suite(owned_root/'suite')
    suite.measurements['engine_probe'] = {name: dict(status='supported',
        provenance={'version_text': 'XyceNF Release 7.10.0'}, raw_artifacts={'native.log': 'test-only.log'})
        for name in ('op', 'dc', 'ac', 'tran', 'hb')}
    suite.measurements['harmonic_order'] = {fixture.name: gate.order_metrics(
        gate.ORDERS, decreasing_ladder(), order_reference()) for fixture in suite.fixtures}
    if mutation == 'unbound_engine':
        monkeypatch.setitem(gate.CAPABILITIES, 'engine', 'unbound-engine')
    elif mutation == 'unbound_version':
        monkeypatch.setitem(gate.CAPABILITIES, 'version', 'Unbound engine version')
    else:
        suite.measurements['engine_probe']['hb']['provenance']['version_text'] = 'Unbound engine version'
    monkeypatch.setattr(suite, 'run_hb', lambda fixture, order, **options:
        SimpleNamespace(spectra={'hb_td:time': np.arange(options['hb_num_time_points'])}))
    monkeypatch.setattr(gate, 'spectral_powers', lambda *args: order_reference())
    suite.measure(gate.CHECK_IDS[3], '<=', .01, suite.aft)
    assert suite.checks[0]['status'] == 'blocked'
    assert suite.checks[0]['value'] is None
    assert 'R3-A1' in suite.checks[0]['detail']
    assert 'no documented collocation binding' in suite.checks[0]['detail']
    assert not gate.aft_admitted(suite.measurements['aft'])


def test_r3_a1_reference_runs_before_affected_checks_without_changing_artifact_order(owned_root, monkeypatch):
    suite = gate.R3Suite(owned_root/'suite')
    called = []
    def operation(name):
        def run():
            called.append(name)
            return True if name in ('probe', 'unsupported', 'model_identity') else 0., 'test-only', {}
        return run
    for name in ('probe', 'convergence', 'reference', 'aft', 'tolerance', 'unsupported', 'model_identity'):
        monkeypatch.setattr(suite, name, operation(name))
    checks = suite.execute()
    assert called == ['probe', 'reference', 'convergence', 'aft', 'tolerance', 'unsupported', 'model_identity']
    assert [row['id'] for row in checks] == list(gate.CHECK_IDS)
    assert all(row['status'] == 'pass' for row in checks)


def reference_inputs():
    power = np.array([.01, .1, .01, .001, 1e-9], dtype=np.float64)
    refs = [power*10**(value/10) for value in (.02, .002, 0.)]
    return power, refs, [1e-8, 1e-9, 1e-10]


def test_refined_transient_compares_all_significant_bins_including_dc():
    hb, refs, drifts = reference_inputs()
    measured = gate.transient_metrics(hb, refs, drifts)
    assert gate.reference_matches(measured)
    assert measured['compared_harmonics'] == [0, 1, 2, 3]
    assert len(measured['harmonic_error_db']) == len(hb)


@pytest.mark.parametrize('mutation', ['distortion', 'startup', 'unrefined', 'not_decreasing', 'unreported'])
def test_transient_reference_cannot_hide_error_unsettled_state_or_spectral_coverage(mutation):
    hb, refs, drifts = reference_inputs()
    full = refs[-1]
    if mutation == 'distortion':
        hb[3] *= 10**(.201/10)
    elif mutation == 'startup':
        drifts[-1] = 1e-6
    elif mutation == 'unrefined':
        refs[-2][3] *= 10**(.011/10)
    elif mutation == 'not_decreasing':
        refs[0] = refs[1].copy()
    else:
        full = np.r_[full, refs[-1][1]*1e-5]
    measured = gate.transient_metrics(hb, refs, drifts, full_reference_power=full)
    assert not gate.reference_matches(measured)


@pytest.mark.parametrize('values', [[0., 1.], [np.nan, 1.], [-1., 1.], []])
def test_no_floors_or_fabricated_resolved_power(values):
    with pytest.raises(ValueError):
        gate.db_changes(values, values)


def test_output_grid_sweep_cannot_masquerade_as_internal_aft_refinement():
    record = dict(output_grid_sizes=[257, 513, 1025], finest_internal_harmonic_change_db=0.)
    assert not gate.aft_admitted(record)
    record.update(internal_aft_grid_control_probed=True, internal_aft_grid_sizes=[255, 510, 1020])
    assert gate.aft_admitted(record)
    record['finest_internal_harmonic_change_db'] = .010001
    assert not gate.aft_admitted(record)


def test_tenfold_tolerance_refinement_uses_db_and_rejects_a_small_weak_bin_change():
    a = np.array([1., .1, 1e-20])
    b = a.copy()
    b[-1] *= 10**(.010001/10)
    assert max(gate.db_changes(a, a)) == 0
    assert max(gate.db_changes(a, b)) > .01


def test_model_identity_uses_actual_literal_cards_and_rejects_changed_ideality():
    deck = gate.serialize(gate.fixtures()[0].circuit)
    assert gate.same_models(deck, deck)
    assert not gate.same_models(deck, deck.replace('N=1.2', 'N=1.3'))
    assert not gate.same_models('no model', 'no model')


def test_capability_admission_needs_every_native_probe_version_and_raw_files():
    records = {name: dict(status='supported', provenance={'version_text': 'XyceNF Release 7.10.0'},
        raw_artifacts={'native.log': 'test-only.log'}) for name in ('op', 'dc', 'ac', 'tran', 'hb')}
    assert gate.engine_probe_matches(records)
    for key, value in [('status', 'failed'), ('provenance', {'version_text': '7.9'}), ('raw_artifacts', {})]:
        mutation = deepcopy(records)
        mutation['hb'][key] = value
        assert not gate.engine_probe_matches(mutation)


def test_unsupported_modes_need_structured_refusal_without_launch_or_numeric_results():
    row = dict(state='unsupported', diagnostics={'code': 'unsupported_analysis'}, no_numbers=True, no_launch=True)
    assert gate.unsupported_matches([row])
    for key, value in [('state', 'accepted'), ('diagnostics', {'code': 'native_failed'}),
                       ('no_numbers', False), ('no_launch', False)]:
        assert not gate.unsupported_matches([dict(row, **{key: value})])
    assert not gate.unsupported_matches([])


def test_shared_writer_preserves_miss_exception_and_explicit_aft_blocker(owned_root):
    suite = gate.R3Suite(owned_root/'suite')
    suite.measure(gate.CHECK_IDS[1], '<=', .05, lambda: (.051, 'native miss', {}))
    suite.measure(gate.CHECK_IDS[2], '<=', .2, lambda: (0., 'unsettled', {
        'extra_conditions': [('period settled', False)]}))
    suite.measure(gate.CHECK_IDS[3], '<=', .01, lambda: (None, 'output grid only', {'blocked': 'no internal grid control'}))
    def unavailable():
        raise RuntimeError('native spectrum missing')
    suite.measure(gate.CHECK_IDS[4], '<=', .01, unavailable)
    assert [row['status'] for row in suite.checks] == ['fail', 'fail', 'blocked', 'fail']
    assert (suite.raw/(gate.CHECK_IDS[4]+'.failure.txt')).is_file()


def test_retained_native_failure_does_not_relaunch(owned_root, monkeypatch):
    suite = gate.R3Suite(owned_root/'suite')
    fixture = suite.fixtures[0]
    suite.errors[fixture.name] = 'unconverged native HB'
    monkeypatch.setattr(suite, 'run_hb', lambda *args, **kwargs: pytest.fail('Unexpected native retry'))
    for _ in range(2):
        with pytest.raises(RuntimeError, match='unconverged'):
            suite.solve(fixture)
