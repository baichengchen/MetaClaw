import numpy as np
import pytest
from scipy.integrate import quad

from metaclaw_solvers.flexible_antenna.quadrature import (
    static_triangle_integrals, radiation_integrals, triangle_samples, triangle_rule,
)


TRIANGLE = np.asarray([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])


def test_static_scalar_first_moment_gradient_match_independent_regular_integration():
    point = np.array([[.2, .3, .5]])
    scalar, moment, gradient = static_triangle_integrals(point, TRIANGLE)

    def integrate(function):
        return quad(lambda u: quad(lambda v: function(np.array([u, v, 0.])), 0, 1-u,
                                  epsabs=1e-12, epsrel=1e-12)[0], 0, 1, epsabs=1e-12, epsrel=1e-12)[0]

    r = point[0]
    expected_scalar = integrate(lambda source: 1/np.linalg.norm(r-source))
    expected_moment = [integrate(lambda source: source[i]/np.linalg.norm(r-source)) for i in range(3)]
    expected_gradient = [integrate(lambda source: -(r-source)[i]/np.linalg.norm(r-source)**3) for i in range(3)]
    np.testing.assert_allclose(scalar[0, 0], expected_scalar, rtol=2e-12)
    np.testing.assert_allclose(moment[0, 0], expected_moment, atol=2e-12)
    np.testing.assert_allclose(gradient[0, 0], expected_gradient, atol=2e-12)


def test_self_scalar_matches_independent_duffy_fans_without_kernel_clamp():
    point = np.array([.2, .3, 0.])
    vertices = TRIANGLE[0]
    expected = 0.
    for i in range(3):
        a, b = vertices[i]-point, vertices[(i+1) % 3]-point
        area2 = np.linalg.norm(np.cross(a, b))
        expected += quad(lambda v: area2/np.linalg.norm((1-v)*a+v*b), 0, 1,
                         epsabs=1e-13, epsrel=1e-13)[0]
    scalar, _, gradient = static_triangle_integrals(point[None], TRIANGLE)
    np.testing.assert_allclose(scalar[0, 0], expected, rtol=2e-13)
    assert gradient[0, 0, 2] == 0.0


def test_one_sided_static_normal_jump_is_four_pi_inside_panel():
    points = np.array([[.2, .3, 1e-8], [.2, .3, -1e-8]])
    gradient = static_triangle_integrals(points, TRIANGLE)[2]
    np.testing.assert_allclose(gradient[0, 0, 2]-gradient[1, 0, 2], -4*np.pi, rtol=1e-7)


def test_helmholtz_remainder_and_gradient_match_independent_regular_gauss():
    point = np.array([[.2, .3, .5]])
    k = 2.0-.1j
    scalar, moment, gradient = radiation_integrals(point, TRIANGLE, k, order=16)
    source, weights = triangle_samples(TRIANGLE, 28)
    delta = point[0]-source[0]
    r = np.linalg.norm(delta, axis=1)
    kernel = np.exp(-1j*k*r)/(4*np.pi*r)
    g = -(1+1j*k*r)[:, None]*kernel[:, None]*delta/r[:, None]**2
    np.testing.assert_allclose(scalar[0, 0], weights[0]@kernel, rtol=1e-11)
    np.testing.assert_allclose(moment[0, 0], np.einsum("q,qc->c", weights[0]*kernel, source[0]), atol=2e-12)
    np.testing.assert_allclose(gradient[0, 0], weights[0]@g, atol=2e-12)


def test_coplanar_and_far_moments_are_translation_covariant():
    points = np.array([[.2, .3, 0.], [3., 2., 1.]])
    translation = np.array([.31, -.22, .47])
    first = static_triangle_integrals(points, TRIANGLE)
    second = static_triangle_integrals(points+translation, TRIANGLE+translation)
    np.testing.assert_allclose(second[0], first[0], atol=3e-14)
    np.testing.assert_allclose(second[1], first[1]+translation*first[0][..., None], atol=3e-14)
    np.testing.assert_allclose(second[2], first[2], atol=3e-14)


def test_edge_observation_rejected_and_rule_domain_checked():
    with pytest.raises(ValueError, match="edge"):
        static_triangle_integrals(np.array([[.5, 0., 0.]]), TRIANGLE)
    with pytest.raises(ValueError):
        triangle_rule(1)
    with pytest.raises(ValueError):
        radiation_integrals(np.array([[.2, .3, .1]]), TRIANGLE, 1+.1j)


def test_native_kernel_agrees_with_python_reference_when_explicitly_available():
    from metaclaw_solvers.flexible_antenna.surface_native import native_library
    if native_library() is None:
        pytest.skip("optional native acceleration is not configured")
    triangles = np.concatenate((TRIANGLE, TRIANGLE+np.array([.1, -.2, .00025])))
    points = np.array([[.2, .3, .5], [.2, .3, 0.], [.2, .3, .000125], [3., 2., 1.]])
    native = radiation_integrals(points, triangles, 2.-.1j, order=8)
    reference = radiation_integrals(points, triangles, 2.-.1j, order=8, use_native=False)
    for observed, expected in zip(native, reference):
        np.testing.assert_allclose(observed, expected, rtol=3e-12, atol=3e-14)


def test_explicit_native_load_failure_cannot_silently_enable_fallback(monkeypatch, tmp_path):
    from metaclaw_solvers.flexible_antenna import surface_native
    monkeypatch.setattr(surface_native, "_LOOKED", False)
    monkeypatch.setattr(surface_native, "_LIBRARY", None)
    monkeypatch.setenv("METACLAW_SURFACE_NATIVE_DLL", str(tmp_path/"missing.dll"))
    for _ in range(2):
        with pytest.raises(FileNotFoundError, match="configured"):
            surface_native.native_library()

