"""Independent table/SciPy checks for RF ladder normalization."""
import numpy as np
import pytest
from scipy import signal

from simulation.filterlib.designer.contracts import ContractError
from simulation.filterlib.designer.prototypes import (
    butterworth_g, chebyshev_g, lowpass_prototype_omega, minimum_order)


@pytest.mark.parametrize("order,expected", [
    (1, (1, 2, 1)), (2, (1, np.sqrt(2), np.sqrt(2), 1)),
    (3, (1, 1, 2, 1, 1)), (5, (1, .618034, 1.618034, 2, 1.618034, .618034, 1))])
def test_butterworth_published_tables(order, expected):
    # Pozar ch. 8, unit-cutoff maximally flat prototype table.
    np.testing.assert_allclose(butterworth_g(order), expected, atol=5e-7, rtol=0)


@pytest.mark.parametrize("order,expected", [
    (2, (1, 1.4029, .7071, 1.9841)),
    (3, (1, 1.5963, 1.0967, 1.5963, 1)),
    (4, (1, 1.6703, 1.1926, 2.3661, .8419, 1.9841))])
def test_chebyshev_half_db_published_tables(order, expected):
    # Matthaei/Young/Jones and Pozar 0.5 dB Chebyshev prototype tables.
    np.testing.assert_allclose(chebyshev_g(order, .5), expected, atol=5e-5, rtol=0)


def _ladder_transmission(g, omega):
    # Independent loaded voltage-divider calculation, including nonunit load.
    result = []
    for w in omega:
        matrix = np.eye(2, dtype=complex)
        for k, element in enumerate(g[1:-1], 1):
            component = np.array([[1, 1j*w*element], [0, 1]]) if k % 2 else np.array([[1, 0], [1j*w*element, 1]])
            matrix = matrix @ component
        a, b, c, d = matrix.ravel()
        result.append(2*np.sqrt(g[0]*g[-1])/(a*g[-1]+b+c*g[0]*g[-1]+d*g[0]))
    return np.asarray(result)


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 8, 12])
def test_butterworth_ladder_magnitude_against_scipy(order):
    w = np.r_[0, np.geomspace(.01, 10, 250)]
    b, a = signal.butter(order, 1, analog=True)
    _, reference = signal.freqs(b, a, w)
    np.testing.assert_allclose(abs(_ladder_transmission(butterworth_g(order), w)), abs(reference), atol=2e-12, rtol=2e-11)


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 8, 12])
@pytest.mark.parametrize("ripple", [.01, .1, .5, 3])
def test_chebyshev_ladder_magnitude_against_scipy(order, ripple):
    w = np.r_[0, np.geomspace(.01, 10, 250)]
    b, a = signal.cheby1(order, ripple, 1, analog=True)
    _, reference = signal.freqs(b, a, w)
    np.testing.assert_allclose(abs(_ladder_transmission(chebyshev_g(order, ripple), w)), abs(reference), atol=3e-11, rtol=3e-10)


@pytest.mark.parametrize("prototype,reference", [("butterworth", signal.buttord), ("chebyshev", signal.cheb1ord)])
@pytest.mark.parametrize("ap,attenuation,ratio", [(.1, 20, 1.2), (.5, 30, 2), (1, 60, 1.5), (3, 40, 3), (.01, 90, 10)])
def test_minimum_order_against_scipy(prototype, reference, ap, attenuation, ratio):
    expected, _ = reference(1, ratio, ap, attenuation, analog=True)
    assert minimum_order(prototype, passband_ripple_db=ap, stop_attenuation_db=attenuation, omega_ratio=ratio) == expected


def test_bandpass_transform_geometric_symmetry_and_edges():
    low, high = 5.7e9, 5.9e9
    center = np.sqrt(low*high)
    frequencies = np.array([low, center, high, 5.4e9])
    omega = lowpass_prototype_omega("bandpass", frequencies, f1_hz=low, f2_hz=high)
    np.testing.assert_allclose(omega[:3], [-1, 0, 1], atol=1e-13)
    mirror = lowpass_prototype_omega("bandpass", center**2/frequencies, f1_hz=low, f2_hz=high)
    np.testing.assert_allclose(omega, -mirror, atol=1e-13)


def test_low_high_and_bandstop_transform_closed_forms():
    np.testing.assert_allclose(lowpass_prototype_omega("lowpass", [0, 2, 4], fc_hz=2), [0, 1, 2])
    np.testing.assert_allclose(lowpass_prototype_omega("highpass", [1, 2, 4], fc_hz=2), [2, 1, .5])
    np.testing.assert_allclose(lowpass_prototype_omega("bandstop", [1, 2, 4], f1_hz=1, f2_hz=4), [-1, np.inf, 1])
    assert np.isposinf(lowpass_prototype_omega("highpass", [0], fc_hz=1)[0])
    assert np.isneginf(lowpass_prototype_omega("bandpass", [0], f1_hz=1, f2_hz=4)[0])


@pytest.mark.parametrize("order", [0, -1, 1.2, True])
def test_invalid_orders_reject(order):
    with pytest.raises(ContractError):
        butterworth_g(order)
    with pytest.raises(ContractError):
        chebyshev_g(order, .5)


@pytest.mark.parametrize("ripple", [0, -1, np.nan, np.inf, True])
def test_invalid_chebyshev_ripple_rejects(ripple):
    with pytest.raises(ContractError):
        chebyshev_g(3, ripple)


@pytest.mark.parametrize("prototype,ap,attenuation,ratio", [
    ("elliptic", 1, 30, 2), ("butterworth", 0, 30, 2), ("chebyshev", 1, 1, 2),
    ("chebyshev", 1, 30, 1), ("chebyshev", 1, np.inf, 2)])
def test_invalid_order_specification_rejects(prototype, ap, attenuation, ratio):
    with pytest.raises(ContractError):
        minimum_order(prototype, passband_ripple_db=ap, stop_attenuation_db=attenuation, omega_ratio=ratio)


@pytest.mark.parametrize("filter_class,frequencies,kwargs", [
    ("lowpass", [-1], {"fc_hz": 1}), ("lowpass", [], {"fc_hz": 1}),
    ("highpass", [1], {"fc_hz": 0}), ("bandpass", [1], {"f1_hz": 2, "f2_hz": 1}),
    ("bandstop", [1], {}), ("notch", [1], {}), ("lowpass", [np.nan], {"fc_hz": 1})])
def test_invalid_transform_rejects(filter_class, frequencies, kwargs):
    with pytest.raises(ContractError):
        lowpass_prototype_omega(filter_class, frequencies, **kwargs)
