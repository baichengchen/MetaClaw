"""R4 negative controls plus a small real ngspice driven shooting integration."""
from pathlib import Path
from types import SimpleNamespace
import tempfile

import numpy as np
import pytest

from metaclaw_solvers.circuit_engine import pss
from metaclaw_solvers.circuit_engine.netlist import Device, Netlist, Subcircuit
from metaclaw_solvers.circuit_engine.gates_r4 import (
    CHECK_IDS, R4Suite, diode_fixture, probe_recorded, comparison_metrics,
    reference_matches, refinement_metrics, autonomous_explicit)
from metaclaw_solvers.circuit_engine.gate_artifacts import check


@pytest.fixture
def owned_root():
    root = Path('tmp/harp/handover/test-fixtures/L16')
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='pss-', dir=root) as directory:
        yield Path(directory)


def native_flow(root, circuit=None, drives=None, **kwargs):
    return pss.NgspiceFlow(circuit or diode_fixture(),
        drives if drives is not None else (pss.SineDrive('V1', 0., 1.2, 1e3),), 1e-3, root, **kwargs)


class KnownFlow:
    """Independent stable scalar linear ODE with a known periodic trajectory."""
    states = (pss.StateVariable('voltage', 'C1', 'out'),)
    period_s, approximate_charges = 1., False

    def __init__(self, mode='normal'):
        self.mode, self.runs = mode, []

    def transient(self, initial, max_step_s, periods=1, **kwargs):
        t = np.linspace(0., periods, 4097*periods, dtype=np.float64)
        exact = .5+.1*np.sin(2*np.pi*t)
        v = exact+(float(initial[0])-.5)*np.exp(-t)
        if self.mode == 'singular': v = float(initial[0])+t
        if self.mode == 'hidden' and periods == 2: v += .01*(t/2)*np.sin(np.pi*t)**2
        receipt = {'state': 'accepted'}
        self.runs.append(receipt)
        return {'time': t, 'v(out)': v}, receipt

    def state_at(self, vectors, at_s):
        return np.array([np.interp(at_s, vectors['time'], vectors['v(out)'])], dtype=np.float64)


def test_newton_solves_known_flow_and_records_corrections():
    result = pss.shooting_newton(KnownFlow(), [.1], 1/512)
    assert result.state == 'accepted', result.diagnostics
    assert abs(result.initial[0]-.5) < 1e-8
    assert len(result.history) >= 2 and len(result.runs) >= 4
    assert result.diagnostics['closure'] < 1e-6
    assert result.diagnostics['continuous_state_closure'] < 1e-6


@pytest.mark.parametrize('mode,expected', [('singular', 'Jacobian'), ('hidden', 'Continuous-period')])
def test_singular_map_and_unobserved_continuation_drift_are_refused(mode, expected):
    result = pss.shooting_newton(KnownFlow(mode), [.5], 1/512)
    assert result.state == 'failed'
    assert expected in result.diagnostics['message']
    assert not result.vectors and not result.initial.size and not result.final.size


@pytest.mark.parametrize('changes', [dict(max_iterations=0), dict(tolerance=1e-3),
    dict(waveform_tolerance=.1), dict(state_scales=[0.]), dict(finite_difference=float('nan'))])
def test_invalid_or_loosened_admission_parameters_never_publish(changes):
    result = pss.shooting_newton(KnownFlow(), [.1], 1/512, **changes)
    assert result.state == 'failed' and not result.vectors and not result.runs


def test_iteration_and_total_wall_bounds():
    result = pss.shooting_newton(KnownFlow(), [.1], 1/512, wall_seconds=1e-12)
    assert result.state == 'timeout' and not result.vectors
    # A nonlinear map needs more than one correction; an unclosed iterate stays failed.
    flow = KnownFlow()
    original = flow.transient
    def nonlinear(initial, step, periods=1, **kwargs):
        vectors, receipt = original(initial, step, periods, **kwargs)
        vectors['v(out)'] += .2*(initial[0]-.5)**2*vectors['time']
        return vectors, receipt
    flow.transient = nonlinear
    result = pss.shooting_newton(flow, [.1], 1/512, max_iterations=1)
    assert result.state == 'failed' and 'iteration limit' in result.diagnostics['message']
    assert not result.vectors


def test_native_timeout_state_is_preserved_by_shooting():
    flow = KnownFlow()
    def timed_out(*args, **kwargs):
        receipt = {'state': 'timeout', 'message': 'owned native deadline'}
        flow.runs.append(receipt)
        return {}, receipt
    flow.transient = timed_out
    result = pss.shooting_newton(flow, [.1], 1/512)
    assert result.state == 'timeout' and not result.vectors


def test_restart_compiler_has_owned_sine_ic_and_uic(owned_root):
    flow = native_flow(owned_root)
    deck, _ = flow.deck([.25], 1e-3/1024, 2)
    assert 'SIN(0 1.2 1000 0 0 0)' in deck and ' uic\n' in deck
    assert '.ic v(out)=0.25' in deck
    assert len(flow.states) == 1 and flow.states[0].name == 'C1'
    assert 'CJO=0' in deck.upper() and 'TT=0' in deck.upper()


def test_local_subcircuit_sources_are_never_rewritten(owned_root):
    circuit = Netlist('Local source name collision', ('in', 'out'), (
        Device('V1', ('in', '0'), dc=0.), Device('R1', ('in', 'out'), value=1e3),
        Device('C1', ('out', '0'), value=1e-6)), subcircuits=(
            Subcircuit('unused', ('p', 'q'), (Device('V1', ('p', 'q'), dc=.23),)),))
    flow = native_flow(owned_root, circuit)
    deck, _ = flow.deck([.1], 1e-6)
    assert deck.count('SIN(') == 1
    assert 'V1 p q DC 0.23000000000000001' in deck


def test_floating_capacitor_inductor_and_redundant_cap_states(owned_root):
    circuit = Netlist('Floating C and inductor restart', ('in', 'a', 'b'), (
        Device('V1', ('in', '0'), dc=1.), Device('R1', ('in', 'a'), value=10.),
        Device('C1', ('a', 'b'), value=1e-6), Device('C2', ('a', 'b'), value=2e-6),
        Device('R2', ('b', '0'), value=10.), Device('L1', ('a', '0'), value=1e-3)))
    flow = native_flow(owned_root, circuit, (pss.SineDrive('V1', 1., .1, 1e3),))
    assert [(s.kind, s.name) for s in flow.states] == [('voltage', 'C1'), ('current', 'l1')]
    deck, _ = flow.deck([.2, .003], 1e-6)
    assert 'IC=0.003' in deck and '.ic v(a)=0.099' in deck and 'v(b)=-0.099' in deck
    data = {'time': np.array([0., 1.]), 'v(a)': np.array([.3, .4]),
            'v(b)': np.array([.1, .1]), 'i(l1)': np.array([.002, .003])}
    np.testing.assert_allclose(flow.state_at(data, 1.), [.3, .003])


@pytest.mark.parametrize('drives', [(), (pss.SineDrive('V1', 0., 1., 1234.),),
    (pss.SineDrive('Vmissing', 0., 1., 1e3),), (pss.SineDrive('V1', 0., 1., 1e3),)*2])
def test_missing_autonomous_incommensurate_and_duplicate_drive_refused(owned_root, drives):
    with pytest.raises(ValueError): native_flow(owned_root, drives=drives)


def test_invalid_restart_or_transient_extent_refused(owned_root):
    flow = native_flow(owned_root)
    for state, step, periods in [([float('nan')], 1e-6, 1), ([.1, .2], 1e-6, 1),
                                 ([.1], -1e-6, 1), ([.1], 1e-6, 10001)]:
        with pytest.raises(ValueError): flow.deck(state, step, periods)


def test_sampling_rejects_partial_unsorted_and_nonfinite_raw():
    t = np.linspace(0., 1., 128)
    vectors = {'time': t, 'v(out)': np.sin(2*np.pi*t)}
    assert pss.sample_period(vectors, 1., points=64)[1].shape == (1, 64)
    for mutation in ({'time': t[:-5], 'v(out)': vectors['v(out)'][:-5]},
                     {'time': t[::-1], 'v(out)': vectors['v(out)']},
                     {'time': t, 'v(out)': np.full(128, np.nan)}):
        with pytest.raises(ValueError): pss.sample_period(mutation, 1., points=64)


def test_harmonic_power_normalization_and_startup_negative_control():
    t = np.arange(4096)/4096
    wave = 2.+3.*np.sin(2*np.pi*t)+.5*np.cos(4*np.pi*t)
    power = pss.harmonic_powers(wave, 50., 7)
    np.testing.assert_allclose(power[:3], [4/50, 9/100, .25/100], rtol=1e-12)
    assert pss.relative_closure([1.], [1.+1e-7]) < 1e-6
    assert pss.relative_closure([.1], [.2]) > 1e-6
    assert check(CHECK_IDS[4], pss.relative_closure([1.], [1.]), '>', 1e-6, 'periodic is not startup')['status'] == 'fail'
    assert check(CHECK_IDS[1], pss.relative_closure([.1], [.2]), '<=', 1e-6, 'startup cannot be PSS')['status'] == 'fail'


def test_long_reference_requires_own_closure_and_all_harmonics():
    t = np.arange(4096)/4096
    wave = np.array([.3+sum(.1/k*np.sin(2*np.pi*k*t) for k in range(1, 8))])
    measured = comparison_metrics(wave, wave, wave)
    assert reference_matches(measured)
    assert not reference_matches({**measured, 'reference_period_change': 1e-6})
    assert not reference_matches({**measured, 'waveform_relative_error': .002})
    assert not reference_matches({**measured, 'harmonic_power_db_error': .201})
    changed = wave+.001*np.sin(14*np.pi*t)
    assert comparison_metrics(changed, wave, wave)['harmonic_power_db_error'] > .2


def test_nonconverging_harmonics_and_too_few_refinements_fail():
    converging = np.array([[1., 1.+e, .5+e] for e in (.08, .02, .005, .00125)])
    assert refinement_metrics(converging)['decreasing']
    assert not refinement_metrics(converging[::-1])['decreasing']
    assert not refinement_metrics(np.ones((4, 3)))['decreasing']
    with pytest.raises(ValueError): refinement_metrics(converging[:3])
    # A large converging harmonic must not hide a small diverging harmonic.
    masked = np.array([[1., (1.+a)**2, (1.+b)**2] for a, b in
                       zip((.08, .02, .005, .00125), (.0001, .0002, .0004, .0008))])
    assert not refinement_metrics(masked)['decreasing']


def test_mixed_units_require_scales_and_cannot_hide_current_closure():
    class MixedFlow(KnownFlow):
        states = (pss.StateVariable('voltage', 'C1', 'out'), pss.StateVariable('current', 'l1'))
        def state_at(self, vectors, at_s):
            return np.array([1., 2e-9])
    flow = MixedFlow()
    result = pss.shooting_newton(flow, [1., 1e-9], 1/512)
    assert result.state == 'failed' and 'state_scales' in result.diagnostics['message']
    assert not result.runs
    result = pss.shooting_newton(flow, [1., 1e-9], 1/512, state_scales=[1., 1e-9], max_iterations=1)
    assert result.history[0]['closure'] < 1e-6
    assert result.history[0]['scaled_closure'] > .1


def test_probe_requires_real_settings_version_and_complete_receipt_files(owned_root):
    for name in ('circuit.cir', 'version.log', 'native.log', 'receipt.json'):
        (owned_root/name).write_text('retained probe evidence', encoding='ascii')
    receipt = dict(native_pss=True, state='timeout', wall_limit_seconds=60., pss_command='pss 1000 .02 out 256 7 20 .001 uic',
                   version_text='ngspice-47', raw_directory=str(owned_root))
    assert probe_recorded(receipt)
    for patch in (dict(native_pss=False), dict(wall_limit_seconds=15.), dict(wall_limit_seconds=121.),
                  dict(version_text='partial banner'), dict(pss_command='tran 1e-6 .02')):
        assert not probe_recorded({**receipt, **patch})
    (owned_root/'receipt.json').unlink()
    assert not probe_recorded(receipt)


def test_autonomous_noise_hb_pac_cannot_silently_be_promoted():
    assert autonomous_explicit(pss.CAPABILITIES)
    for key in ('autonomous_pss', 'periodic_noise', 'hb', 'pac'):
        assert not autonomous_explicit({**pss.CAPABILITIES, key: 'supported'})


def test_native_version_failure_and_deadline_expose_no_partial_vectors(owned_root, monkeypatch):
    flow = native_flow(owned_root/'version')
    monkeypatch.setattr(pss.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stdout='ngspice-46', stderr=''))
    vectors, receipt = flow.transient([.1], 1e-6)
    assert receipt['state'] == 'failed' and not vectors
    assert 'Engine must identify' in receipt['message']
    assert (Path(receipt['raw_directory'])/'work').is_dir()
    vectors, receipt = flow.transient([.1], 1e-6, wall_seconds=1e-12)
    assert receipt['state'] == 'timeout' and not vectors


@pytest.mark.parametrize('state,step,periods', [([float('nan')], 1e-6, 1), ([.1], float('inf'), 1), ([.1], 1e-6, float('nan'))])
def test_invalid_native_requests_keep_structured_failure_receipts(owned_root, state, step, periods):
    vectors, receipt = native_flow(owned_root).transient(state, step, periods)
    assert receipt['state'] == 'failed' and not vectors
    assert (Path(receipt['raw_directory'])/'receipt.json').is_file()


def test_real_native_diode_shooting_reference_and_startup(owned_root):
    assert pss.NGSPICE.is_file(), 'R4 requires the admitted ngspice executable'
    flow = native_flow(owned_root, options={'reltol': 1e-7, 'trtol': 3.})
    solution = pss.shooting_newton(flow, [.1], 1e-3/1024, samples=4096)
    assert solution.state == 'accepted', solution.diagnostics
    assert solution.diagnostics['closure'] <= 1e-6
    vectors, receipt = flow.transient([0.], 1e-3/2048, 16)
    assert receipt['state'] == 'accepted', receipt
    _, previous = pss.sample_period(vectors, 1e-3, 14, 4096, ('v(out)',))
    _, reference = pss.sample_period(vectors, 1e-3, 15, 4096, ('v(out)',))
    _, wave = pss.sample_period(solution.vectors, 1e-3, 1, 4096, ('v(out)',))
    assert reference_matches(comparison_metrics(wave, reference, previous))
    first, second = (flow.state_at(vectors, p*1e-3) for p in (1, 2))
    assert pss.relative_closure(first, second) > 1e-6
    assert all(not (Path(r['raw_directory'])/'work').exists() for r in flow.runs if r['state'] == 'accepted')


def test_native_rlc_inductor_restart_matches_independent_ode(owned_root):
    from scipy.integrate import solve_ivp
    circuit = Netlist('Series RLC restart reference', ('in', 'mid', 'out'), (
        Device('V1', ('in', '0'), dc=1.), Device('R1', ('in', 'mid'), value=100.),
        Device('L1', ('mid', 'out'), value=.01), Device('C1', ('out', '0'), value=1e-6)))
    flow = native_flow(owned_root, circuit, (pss.SineDrive('V1', 1., .1, 1e3),))
    vectors, receipt = flow.transient([.2, .003], 1e-3/2048)
    assert receipt['state'] == 'accepted', receipt
    expected = solve_ivp(lambda t, x: [x[1]/1e-6,
        (1.+.1*np.sin(2*np.pi*1e3*t)-100*x[1]-x[0])/.01], (0., 1e-3), [.2, .003],
        rtol=1e-11, atol=1e-14).y[:, -1]
    np.testing.assert_allclose(flow.state_at(vectors, 1e-3), expected, rtol=1e-5, atol=1e-9)
    solution = pss.shooting_newton(flow, [.9, .0001], 1e-3/2048, state_scales=[1., .001])
    assert solution.state == 'accepted', solution.diagnostics


def test_native_partial_raw_and_cancelled_runs_publish_no_values(owned_root, monkeypatch):
    flow = native_flow(owned_root/'partial')
    monkeypatch.setattr(pss, 'parse_raw', lambda path: {'v(out)': np.array([.1])})
    vectors, receipt = flow.transient([.1], 1e-6)
    assert receipt['state'] == 'failed' and not vectors
    assert 'Complete finite time-domain data' in receipt['message']
    cancelled = native_flow(owned_root/'cancel', cancel_check=lambda: True)
    vectors, receipt = cancelled.transient([.1], 1e-6)
    assert receipt['state'] == 'failed' and not vectors
    assert receipt['diagnostic'] == 'InterruptedError'


def test_runner_emits_exact_ids_via_shared_check_even_on_failures(owned_root, monkeypatch):
    suite = R4Suite(owned_root/'gate')
    def fail(): raise RuntimeError('deliberate negative fixture')
    for name in ('probe', 'closure', 'reference', 'refinement', 'startup', 'optional_ihp'):
        monkeypatch.setattr(suite, name, fail)
    checks = suite.execute()
    assert tuple(c['id'] for c in checks) == CHECK_IDS
    assert [c['status'] for c in checks] == ['fail']*5+['pass']
    assert (suite.raw/'measurements.json').is_file()
