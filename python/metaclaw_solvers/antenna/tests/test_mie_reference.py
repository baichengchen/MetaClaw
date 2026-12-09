"""Analytical unit/reference cases, not device-performance evidence."""

import math

import pytest

from metaclaw_solvers.antenna.mie_reference import sphere_cross_sections


def at_size(x, eps):
    return sphere_cross_sections(x / (2 * math.pi), 299_792_458.0, eps)


def test_published_bohren_sphere_reference():
    # Prahl's documented Bohren sample: m=1.55, lambda=.6328, radius=.525.
    result = at_size(2 * math.pi * .525 / .6328, 1.55**2)
    assert result.scattering_efficiency == pytest.approx(3.1054255, abs=5e-8)
    assert result.extinction_efficiency == pytest.approx(3.1054255, abs=5e-8)
    assert abs(result.absorption_m2) < 1e-14


def test_published_passive_small_sphere_reference():
    # Opposite time-convention from miepython: m=1.5+0.1j here is passive.
    result = at_size(.067, (1.5 + .1j)**2)
    assert result.extinction_efficiency == pytest.approx(.0133882, abs=5e-8)
    assert result.scattering_efficiency == pytest.approx(.0000048, abs=5e-8)
    assert result.absorption_m2 > 0


def test_rayleigh_limit_independent_asymptote():
    x, eps = .005, 1.44
    result = at_size(x, eps)
    rayleigh = 8 / 3 * x**4 * abs((eps - 1) / (eps + 2))**2
    assert result.scattering_efficiency == pytest.approx(rayleigh, rel=2e-5)


def test_no_contrast_and_maxwell_scale_invariance():
    assert at_size(.5, 1).extinction_m2 == 0
    a = sphere_cross_sections(.005, 2.45e9, 1.44 + .02j)
    b = sphere_cross_sections(.01, 1.225e9, 1.44 + .02j)
    assert b.scattering_m2 == pytest.approx(4 * a.scattering_m2, rel=1e-13)
    assert b.extinction_m2 == pytest.approx(4 * a.extinction_m2, rel=1e-13)


@pytest.mark.parametrize("radius,frequency,eps", [
    (0, 1e9, 2), (.01, float('nan'), 2), (.01, 1e9, 2-.1j),
    (.01, 1e9, -1), (.01, 1e9, 1e8j), (True, 1e9, 2),
    (.01, 1e9, True), (.01, 1e9, complex('nan')), (1, 1e20, 2),
])
def test_reject_unsupported_reference(radius, frequency, eps):
    with pytest.raises(ValueError):
        sphere_cross_sections(radius, frequency, eps)


@pytest.mark.parametrize("radius", [1e-200, 1e200])
def test_reject_unrepresentable_area_even_when_size_parameter_is_valid(radius):
    frequency = .25 * 299_792_458 / (2 * math.pi) / radius
    with pytest.raises(ValueError, match="area"):
        sphere_cross_sections(radius, frequency, 1.44 + .02j)
