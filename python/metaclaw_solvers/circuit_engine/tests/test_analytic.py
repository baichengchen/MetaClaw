import numpy as np
import pytest
from scipy.constants import Boltzmann, elementary_charge

from metaclaw_solvers.circuit_engine.analytic import (
    rc_transfer, rlc_transfer, fit_rc_pole, fit_rlc_resonance, kcl_scaled_residual,
    rc_pulse_response, rlc_pulse_response, refinement_metrics, diode_conductance, two_port_scattering,
)


def test_complex_poles_and_component_mutations():
    f = np.geomspace(1e2, 1e8, 401)
    fp = 1/(2*np.pi*1e3*1e-9)
    f0 = 1/(2*np.pi*np.sqrt(1e-6*1e-9))
    assert abs(fit_rc_pole(f, rc_transfer(f))/fp-1) < 1e-10
    assert abs(fit_rlc_resonance(f, rlc_transfer(f))/f0-1) < 1e-10
    assert abs(fit_rc_pole(f, rc_transfer(f, C=1.1e-9))/fp-1) > .005
    assert abs(fit_rlc_resonance(f, rlc_transfer(f, C=1.1e-9))/f0-1) > .005
    assert max(abs(rc_transfer(f)-rc_transfer(f, C=1.1e-9))) > .01
    assert max(abs(rlc_transfer(f)-rlc_transfer(f, C=1.1e-9))) > .01
    with pytest.raises(ValueError):
        fit_rc_pole(f, np.ones_like(f))


def test_kcl_independent_branch_laws_and_wrong_sign():
    nodes = {'in': 1., 'out': .5}
    current = (nodes['in']-nodes['out'])/1000
    branches = [('in', 'out', current), ('out', '0', nodes['out']/1000), ('in', '0', -current)]
    assert kcl_scaled_residual(nodes, branches) == 0
    assert kcl_scaled_residual(nodes, branches[:-1]+[('in', '0', current)]) == 1
    with pytest.raises(ValueError):
        kcl_scaled_residual(nodes, [('missing', '0', 1.)])


def test_pulse_reference_has_correct_finite_rise_fall_and_repetition():
    tau, rise, fall, width, period = 1e-6, 2e-7, 3e-7, 3e-6, 10e-6
    delay = 1e-6
    times = np.array([0., delay, delay+rise, delay+rise+width, delay+rise+width+fall, delay+period])
    actual = rc_pulse_response(times, pulse=(0., 1., delay, rise, fall, width, period))
    at_rise = 1-tau/rise*(1-np.exp(-rise/tau))
    at_fall_start = 1+(at_rise-1)*np.exp(-width/tau)
    at_fall_end = tau/fall+(at_fall_start-1-tau/fall)*np.exp(-fall/tau)
    at_next = at_fall_end*np.exp(-(period-rise-width-fall)/tau)
    assert np.allclose(actual, [0., 0., at_rise, at_fall_start, at_fall_end, at_next], atol=2e-14)
    changed = rc_pulse_response(times, C=1.1e-9, pulse=(0., 1., delay, rise, fall, width, period))
    assert max(abs(actual-changed)) > .01
    with pytest.raises(ValueError):
        rc_pulse_response(times, pulse=(0., 1., 0., 0., fall, width, period))


def test_refinement_rejects_plateau_and_low_order_mutations():
    steps = [1., .5, .25]
    assert refinement_metrics(steps, [.1, .025, .00625])['observed_order'] == 2.
    assert refinement_metrics(steps, [.1, .025, .00625])['monotone']
    assert not refinement_metrics(steps, [.1, .1, .01])['monotone']
    assert refinement_metrics(steps, [.1, .09, .08])['observed_order'] < .9
    with pytest.raises(ValueError):
        refinement_metrics([1., .5], [.1, .01])


@pytest.mark.parametrize('resistance', [10., 2*np.sqrt(1e-6/1e-9), 100.])
def test_rlc_pulse_closed_form_against_independent_ode(resistance):
    from scipy.integrate import solve_ivp
    L, C = 1e-6, 1e-9
    pulse = (0., 1., 1e-8, 2e-8, 3e-8, 3e-7, 1e-6)
    low, high, delay, rise, fall, width, period = pulse
    def source(t):
        if t < delay:
            return low
        phase = (t-delay) % period
        if phase <= rise:
            return low+(high-low)*phase/rise
        if phase <= rise+width:
            return high
        if phase <= rise+width+fall:
            return high-(high-low)*(phase-rise-width)/fall
        return low
    t = np.linspace(0., 1.8e-6, 200)
    ode = solve_ivp(lambda t, y: [y[1], (source(t)-y[0]-resistance*C*y[1])/(L*C)],
                    (0., t[-1]), [0., 0.], t_eval=t, rtol=1e-10, atol=1e-10, max_step=1e-9)
    actual = rlc_pulse_response(t, R=resistance, pulse=pulse)
    assert np.max(abs(actual-ode.y[0])) < 2e-7
    mutated = rlc_pulse_response(t, R=resistance, C=1.1e-9, pulse=pulse)
    assert np.max(abs(mutated-ode.y[0])) > .01


def test_diode_reference_temperature_and_ideality_mutations():
    i, n, temperature = 1e-3, 1.2, 300.15
    expected = i/(n*Boltzmann*temperature/elementary_charge)
    assert diode_conductance(i, n, temperature) == pytest.approx(expected)
    assert abs(diode_conductance(i, 1.1*n, temperature)/expected-1) > .01
    with pytest.raises(ValueError):
        diode_conductance(i, n, -1.)


def _series_resistor_samples(resistance, refs):
    z1, z2 = refs
    denom = resistance+z1+z2
    expected = np.array([[(resistance+z2-z1)/denom, 2*np.sqrt(z1*z2)/denom],
                         [2*np.sqrt(z1*z2)/denom, (resistance+z1-z2)/denom]])
    # Solve the voltage-source terminations independently of the wave inverse.
    currents = np.array([[2*np.sqrt(z1)/denom, -2*np.sqrt(z2)/denom],
                         [-2*np.sqrt(z1)/denom, 2*np.sqrt(z2)/denom]])
    voltages = np.diag(2*np.sqrt(refs))-np.asarray(refs)[:, None]*currents
    return voltages, currents, expected


def test_unequal_reference_two_port_and_power_balance():
    refs, resistance = np.array([25., 75.]), 10.
    v, i, expected = _series_resistor_samples(resistance, refs)
    actual = two_port_scattering(v, i, refs)
    assert np.allclose(actual, expected, atol=1e-14)
    loss = 1-np.sum(abs(actual)**2, axis=0)
    assert np.allclose(loss, resistance*abs(i[0])**2, atol=1e-14)
    assert np.allclose(two_port_scattering(v*np.sqrt(2), i*np.sqrt(2), refs, 'peak'), expected)
    assert np.allclose(two_port_scattering(np.stack([v, v]), np.stack([i, i]), refs), [expected, expected])
    assert max(abs(two_port_scattering(v, -i, refs)-expected).ravel()) > .01
    assert max(abs(two_port_scattering(v[::-1], i, refs)-expected).ravel()) > .01


@pytest.mark.parametrize('refs', [(0., 50.), (-1., 50.), (np.inf, 50.), (25+0j, 75), [True, True]])
def test_reference_impedance_refusals(refs):
    v, i, _ = _series_resistor_samples(10., np.array([25., 75.]))
    with pytest.raises(ValueError):
        two_port_scattering(v, i, refs)


def test_incomplete_or_singular_excitation_refusal():
    with pytest.raises(ValueError):
        two_port_scattering(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        two_port_scattering(np.ones((2, 1)), np.ones((2, 1)))
