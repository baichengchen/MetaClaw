"""Independent analytic and direct-angular controls for the W03 oracle."""
import numpy as np
import pytest
from scipy.integrate import quad

from metaclaw_solvers.flexible_antenna.wire import EPSILON_0, FREQUENCY_HZ, RADIUS_M
from metaclaw_solvers.flexible_antenna.wire_validation import circumference_green, straight_pair_reference


@pytest.mark.parametrize('separation', [.1*RADIUS_M, RADIUS_M, 10*RADIUS_M])
def test_elliptic_static_average_matches_direct_angular_integral(separation):
    # A smooth nonzero axial separation permits a direct scalar angular oracle.
    reference = quad(lambda angle: 1/np.sqrt(separation**2+2*RADIUS_M**2*(1-np.cos(angle))),
                     0, 2*np.pi, epsabs=1e-7, epsrel=1e-11)[0]/(8*np.pi**2)
    assert circumference_green(separation, RADIUS_M, 0).real == pytest.approx(reference, rel=1e-11)


def test_static_coincidence_retains_logarithmic_singularity():
    assert np.isinf(circumference_green(0, RADIUS_M, 0).real)
    values = [circumference_green(d, RADIUS_M, 0).real for d in (1e-6, 1e-9, 1e-12)]
    assert values[0] < values[1] < values[2]


def test_reduced_self_integral_has_known_static_limit():
    # At sufficiently low frequency, the exact scalar self integral is analytic.
    length, radius, frequency = .0005, RADIUS_M, 1.
    _, charge, _ = straight_pair_reference(length, 0, frequency_hz=frequency)
    recovered = charge[0, 0]*1j*(2*np.pi*frequency)*EPSILON_0*length**2
    exact = 2*(length*np.arcsinh(length/radius)-np.hypot(length, radius)+radius)/(4*np.pi)
    assert recovered.real == pytest.approx(exact, rel=1e-10)
    assert abs(recovered.imag) < 1e-10*exact


def test_circumference_panel_integral_is_finite_reciprocal_and_refines():
    self_vector, self_charge, _ = straight_pair_reference(.0005, 0, kernel='circumference')
    assert np.isfinite(self_vector).all() and np.isfinite(self_charge).all()
    for kernel in ('reduced', 'circumference'):
        forward = straight_pair_reference(.0005, .0005, kernel=kernel, angular_order=32)
        reverse = straight_pair_reference(.0005, -.0005, kernel=kernel, angular_order=64, rtol=1e-11)
        np.testing.assert_allclose(forward[0], reverse[0].T, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(forward[1], reverse[1].T, rtol=1e-9, atol=1e-9)


def test_centerline_reference_refuses_coincident_supports():
    with pytest.raises(ValueError, match='strictly separated'):
        straight_pair_reference(.0005, 0, kernel='centerline')


def test_dynamic_average_matches_direct_complex_angular_integral():
    d, k = RADIUS_M/3, 2*np.pi*FREQUENCY_HZ*np.sqrt(1.25663706212e-6*EPSILON_0)
    def value(angle):
        r = np.sqrt(d*d+2*RADIUS_M**2*(1-np.cos(angle)))
        return np.exp(-1j*k*r)/r/(8*np.pi**2)
    direct = quad(lambda t: value(t).real, 0, 2*np.pi, epsrel=1e-11)[0]+1j*quad(
        lambda t: value(t).imag, 0, 2*np.pi, epsrel=1e-11)[0]
    assert circumference_green(d, RADIUS_M, k) == pytest.approx(direct, rel=1e-11)
