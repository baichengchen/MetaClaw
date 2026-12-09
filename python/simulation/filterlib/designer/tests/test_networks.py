"""Closed-form TEM and independent scikit-rf chain-parameter checks."""
import numpy as np
import numpy.typing  # scikit-rf 2.0.1 expects this attribute during import.
import pytest

from simulation.filterlib.designer.contracts import ContractError
from simulation.filterlib.designer.networks import (
    abcd_to_s, cascade, group_delay_s, passivity_max_singular_value,
    reciprocity_error, s_to_abcd, series_z_abcd, shunt_y_abcd, stub_abcd, tline_abcd)


def test_matched_line_closed_form_and_delay():
    f = np.linspace(1e6, 1e9, 401)
    delay = .7e-9
    matrix = tline_abcd(50, 1j*2*np.pi*f*delay, 1)
    s = abcd_to_s(matrix, 50)
    np.testing.assert_allclose(s[:, 0, 0], 0, atol=2e-16)
    np.testing.assert_allclose(s[:, 1, 0], np.exp(-1j*2*np.pi*f*delay), atol=4e-16)
    np.testing.assert_allclose(group_delay_s(f, s[:, 1, 0]), delay, rtol=2e-12)


def test_quarterwave_transformer_closed_form():
    # A quarter-wave 100-ohm line terminated in 50 ohms presents 200 ohms.
    chain = tline_abcd(100, 1j*np.pi/2, 1)
    a, b, c, d = chain[0].ravel()
    np.testing.assert_allclose((a*50+b)/(c*50+d), 200, atol=1e-12)
    s = abcd_to_s(chain, 50)
    np.testing.assert_allclose(s[0, 0, 0], .6, atol=1e-15)
    np.testing.assert_allclose(s[0, 1, 0], -.8j, atol=1e-15)


def _lossless_network():
    w = np.linspace(.01, 20, 501)
    return cascade(series_z_abcd(1j*w*12), tline_abcd(80, 1j*w, .2), shunt_y_abcd(1j*w*.005))


def test_lossless_energy_unitarity_and_reciprocity():
    s = abcd_to_s(_lossless_network(), 50)
    np.testing.assert_allclose(abs(s[:, 0, 0])**2+abs(s[:, 1, 0])**2, 1, atol=1e-14)
    np.testing.assert_allclose(np.swapaxes(s.conj(), 1, 2) @ s, np.broadcast_to(np.eye(2), s.shape), atol=1e-14)
    assert passivity_max_singular_value(s) <= 1+1e-14
    assert reciprocity_error(s) < 1e-14


def test_lossy_matched_line_and_roundtrip():
    gamma = np.array([.1+1j, .2+2j, .3+3j])
    chain = tline_abcd(50, gamma, .5)
    s = abcd_to_s(chain, 50)
    np.testing.assert_allclose(s[:, 1, 0], np.exp(-gamma*.5), atol=3e-16)
    np.testing.assert_allclose(s_to_abcd(s, 50), chain, atol=2e-14)
    assert passivity_max_singular_value(s) < 1


def test_l12_01_unresolved_lossy_line_determinant_rejects():
    # REVIEW_L12.md reproducer: the physical transmission is exp(-40), but
    # binary64 ABCD entries no longer retain its reciprocal determinant.
    # Returning reverse gain or imposing reciprocity would both be incorrect.
    with pytest.raises(ContractError, match="ill-conditioned.*determinant"):
        abcd_to_s(tline_abcd(50, 40+0j, 1), 50)


def _passive_line_s(zc, gamma_length, z0):
    # Independent multiple-reflection closed form using only exp(-gamma*l),
    # which is stable even when the ABCD determinant is unresolvable.
    r = (zc-z0)/(zc+z0)
    q = np.exp(-gamma_length)
    denominator = 1-r*r*q*q
    reflection = r*(1-q*q)/denominator
    transmission = (1-r*r)*q/denominator
    return np.array([[[reflection, transmission], [transmission, reflection]]])


@pytest.mark.parametrize("seed", range(8))
def test_passive_long_lossy_line_property_returns_passive_or_rejects(seed):
    rng = np.random.default_rng(seed)
    accepted = rejected = 0
    # Explicit ordinary and severe losses prevent a vacuous all-rejected
    # property. Random impedance mismatch, length and phase exercise scaling.
    for attenuation in np.r_[0., .01, .1, 1., 2., rng.uniform(0, 700, 75)]:
        z0 = 10**rng.uniform(0, 3)
        zc = z0*10**rng.uniform(-1.5, 1.5)
        length = 10**rng.uniform(-3, 3)
        gamma = (attenuation+1j*rng.uniform(-1e3, 1e3))/length
        expected = _passive_line_s(zc, gamma*length, z0)
        assert passivity_max_singular_value(expected) <= 1+1e-9
        try:
            s = abcd_to_s(tline_abcd(zc, gamma, length), z0)
        except ContractError as exc:
            assert "ill-conditioned" in str(exc)
            rejected += 1
        else:
            assert passivity_max_singular_value(s) <= 1+1e-9
            np.testing.assert_allclose(s, expected, atol=2e-12, rtol=2e-10)
            accepted += 1
    assert accepted >= 5
    assert rejected >= 60


@pytest.mark.parametrize("count,loss_per_section", [(2, 20.), (8, 5.), (40, 1.)])
def test_lossy_line_cascade_cannot_return_reverse_gain(count, loss_per_section):
    section = tline_abcd(50, loss_per_section+.2j, 1)
    with pytest.raises(ContractError, match="ill-conditioned.*determinant"):
        abcd_to_s(cascade(*(section for _ in range(count))), 50)


def test_ill_conditioned_frequency_rejects_entire_conversion():
    with pytest.raises(ContractError, match="frequency index 1"):
        abcd_to_s(tline_abcd(50, [.1+1j, 40+0j], 1), 50)


@pytest.mark.parametrize("reverse", [0., .2])
def test_passive_nonreciprocal_and_unilateral_transmissions_are_preserved(reverse):
    s = np.array([[[0., reverse], [.7, 0.]]], complex)
    actual = abcd_to_s(s_to_abcd(s, 50), 50)
    np.testing.assert_allclose(actual, s, atol=2e-15)
    assert passivity_max_singular_value(actual) <= 1+1e-9
    assert reciprocity_error(actual) == pytest.approx(.7-reverse)


@pytest.mark.parametrize("kind", ["series", "shunt"])
def test_large_noncancelling_chain_is_not_rejected_as_lossy_line(kind):
    chain = series_z_abcd(1e200) if kind == "series" else shunt_y_abcd(1e200)
    actual = abcd_to_s(chain, 50)
    assert passivity_max_singular_value(actual) <= 1+1e-9
    np.testing.assert_allclose(actual[:, 0, 1], actual[:, 1, 0], rtol=1e-14)


def test_near_cancelling_scattering_denominator_rejects():
    matrix = np.array([[[1., 0.], [0., -1.+1e-12]]])
    with pytest.raises(ContractError, match="ill-conditioned.*denominator"):
        abcd_to_s(matrix, 50)


def test_nonreciprocal_chain_determinant_is_preserved():
    matrix = np.array([[[2, 0], [0, 1]]], complex)
    s = abcd_to_s(matrix, 50)
    np.testing.assert_allclose(s[0], [[1/3, 4/3], [2/3, -1/3]])
    np.testing.assert_allclose(s_to_abcd(s, 50), matrix, atol=1e-14)
    assert passivity_max_singular_value(s) > 1
    assert reciprocity_error(s) == pytest.approx(2/3)


def test_scikit_rf_independent_conversion_and_cascade():
    skrf = pytest.importorskip("skrf", reason="scikit-rf is optional; no dependency is installed by tests")
    chain = _lossless_network()
    np.testing.assert_allclose(abcd_to_s(chain, 75), skrf.network.a2s(chain, 75), atol=2e-14)
    np.testing.assert_allclose(s_to_abcd(abcd_to_s(chain, 75), 75), skrf.network.s2a(abcd_to_s(chain, 75), 75), atol=2e-12)
    frequency = skrf.Frequency.from_f([1e9, 2e9], unit="hz")
    first = skrf.Network(frequency=frequency, s=abcd_to_s(series_z_abcd([1j, 2j]), 50), z0=50)
    second = skrf.Network(frequency=frequency, s=abcd_to_s(shunt_y_abcd([.01j, .02j]), 50), z0=50)
    combined = cascade(series_z_abcd([1j, 2j]), shunt_y_abcd([.01j, .02j]))
    np.testing.assert_allclose(abcd_to_s(combined, 50), (first ** second).s, atol=1e-14)


@pytest.mark.parametrize("termination,connection", [("open", "series"), ("short", "series"), ("open", "shunt"), ("short", "shunt")])
def test_stubs_against_lossless_input_reactances(termination, connection):
    theta = np.array([.1, .4, .7, 1.1])
    z = 60
    expected_z = 1j*z*np.tan(theta) if termination == "short" else -1j*z/np.tan(theta)
    chain = stub_abcd(z, 1j*theta, 1, termination=termination, connection=connection)
    if connection == "series":
        np.testing.assert_allclose(chain[:, 0, 1], expected_z, atol=3e-14)
    else:
        np.testing.assert_allclose(chain[:, 1, 0], 1/expected_z, atol=1e-16)
    s = abcd_to_s(chain, 50)
    assert passivity_max_singular_value(s) <= 1+2e-14
    assert reciprocity_error(s) < 1e-14


def test_group_delay_masks_stopband_and_unwraps_separate_segments():
    f = np.arange(9.)
    transmission = np.exp(-1j*2*np.pi*f*.1)
    transmission[3:5] = [0, 1e-5j]
    delay = group_delay_s(f, transmission)
    np.testing.assert_allclose(delay[np.r_[0:3, 5:9]], .1, atol=2e-16)
    assert np.all(np.isnan(delay[3:5]))
    assert np.isnan(group_delay_s([1], [1])[0])
    assert np.isnan(group_delay_s([1, 2, 3], [0, 1, 0])[1])


def test_broadcast_and_empty_cascade():
    np.testing.assert_allclose(cascade(), np.eye(2)[None])
    assert cascade(series_z_abcd(1j), shunt_y_abcd([1j, 2j])).shape == (2, 2, 2)
    assert tline_abcd([50, 60], 1j, 0).shape == (2, 2, 2)


@pytest.mark.parametrize("operation", [
    lambda: tline_abcd(0, 1j, 1), lambda: tline_abcd(50, [1j, 2j], -1),
    lambda: tline_abcd([50, 60], [1j, 2j, 3j], 1),
    lambda: series_z_abcd([np.inf]), lambda: shunt_y_abcd([[1]]),
    lambda: abcd_to_s(np.eye(2), 50), lambda: abcd_to_s(np.eye(2)[None], 0),
    lambda: abcd_to_s(np.zeros((1, 2, 2)), 50), lambda: s_to_abcd(np.zeros((1, 2, 2)), 50),
    lambda: cascade(np.ones((2, 2, 2)), np.ones((3, 2, 2))),
    lambda: group_delay_s([1, 1], [1, 1]), lambda: group_delay_s([1, 2], [1]),
    lambda: group_delay_s([1, 2], [1, 1], min_magnitude=-1),
    lambda: stub_abcd(50, 1j, 1, termination="matched"),
    lambda: stub_abcd(50, 1j, 0, termination="short"),
    lambda: stub_abcd(50, 1j, 0, termination="open", connection="series")])
def test_invalid_network_inputs_reject(operation):
    with pytest.raises(ContractError):
        operation()
