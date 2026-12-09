"""Independent Maxwell ODE, volume energy and conforming 1D FEM controls."""

import math

import numpy as np
import pytest
from scipy.linalg import expm

from metaclaw_solvers.rfic_inverse.conductor_sheet60 import PlanarConductor

EPS0 = 8.8541878188e-12
MU0 = 1.25663706127e-6


def slab(**kwargs):
    values = dict(frequency_hz=60e9, thickness_m=1e-6, conductivity_S_m=5.8e7,
                  epsilon_F_m=EPS0, mu_H_m=MU0)
    values.update(kwargs)
    return PlanarConductor(**values)


def ode_currents(s, faces):
    # Independent first-order Maxwell initial-value fundamental matrix.
    w = 2 * np.pi * s.frequency_hz
    gamma = s.conductivity_S_m + w * s.epsilon_F_m * s.loss_tangent + 1j * w * s.epsilon_F_m
    transfer = expm(np.array([[0, -1j*w*s.mu_H_m], [-gamma, 0]]) * s.thickness_m)
    h0 = (faces[1] - transfer[0, 0] * faces[0]) / transfer[0, 1]
    ht = transfer[1, 0] * faces[0] + transfer[1, 1] * h0
    return np.array([h0, -ht])


@pytest.mark.parametrize("thickness", [1e-9, 40e-9, .4e-6, 1e-6])
@pytest.mark.parametrize("faces", [[1, 1], [1, -1], [1+.4j, -.6+.8j]])
def test_maxwell_ode_independent(thickness, faces):
    s = slab(thickness_m=thickness)
    np.testing.assert_allclose(s.currents_A_m(faces), ode_currents(s, faces), rtol=4e-11, atol=2e-10)


@pytest.mark.parametrize("loss", [0., .25])
@pytest.mark.parametrize("thickness", [.02e-6, .4e-6, 1e-6])
def test_independent_volume_loss_and_boundary_fields(thickness, loss):
    s = slab(thickness_m=thickness, epsilon_F_m=13*EPS0, loss_tangent=loss)
    faces = np.array([1+.2j, -.3+.7j])
    points, weights = np.polynomial.legendre.leggauss(128)
    z = (points+1)*thickness/2
    e, _ = s.fields(z, faces)
    loss_density = s.conductivity_S_m + 2*np.pi*s.frequency_hz*s.epsilon_F_m*loss
    volume_loss = loss_density * np.dot(weights, abs(e)**2) * thickness/2
    expected = np.real(np.vdot(faces, ode_currents(s, faces)))
    assert volume_loss == pytest.approx(expected, rel=3e-12)
    assert s.accepted_power_W_m2(faces) == pytest.approx(expected, rel=3e-12)
    boundary_e, boundary_h = s.fields([0., thickness], faces)
    np.testing.assert_allclose(boundary_e, faces, rtol=2e-14)
    np.testing.assert_allclose([boundary_h[0], -boundary_h[1]], ode_currents(s, faces), rtol=3e-12)


def fem_boundary_map(s, count):
    # Linear finite-element weak form of -E''+q^2 E=0. The consistent mass
    # matrix and Schur elimination are independent of the hyperbolic map.
    h = s.thickness_m / count
    w = 2*np.pi*s.frequency_hz
    q2 = 1j*w*s.mu_H_m * (s.conductivity_S_m + 1j*w*s.epsilon_F_m)
    local = np.array([[1., -1.], [-1., 1.]])/h + q2*h/6*np.array([[2., 1.], [1., 2.]])
    matrix = np.zeros((count+1, count+1), dtype=complex)
    for i in range(count):
        matrix[i:i+2, i:i+2] += local
    boundary, interior = [0, count], list(range(1, count))
    reduced = matrix[np.ix_(boundary, boundary)] - matrix[np.ix_(boundary, interior)] @ np.linalg.solve(
        matrix[np.ix_(interior, interior)], matrix[np.ix_(interior, boundary)])
    return reduced / (1j*w*s.mu_H_m)


def test_independent_local_normal_subgrid_schur_convergence():
    s = slab()
    errors = [np.linalg.norm(fem_boundary_map(s, n)-s.admittance_S()) / np.linalg.norm(s.admittance_S())
              for n in [16, 32, 64, 128]]
    assert all(3.8 < a/b < 4.2 for a, b in zip(errors, errors[1:]))
    assert errors[-1] < 2e-4


def test_passivity_reciprocity_and_complex_phase():
    s = slab()
    y = s.admittance_S()
    np.testing.assert_array_equal(y, y.T)
    assert np.linalg.eigvalsh((y+y.conj().T)/2).min() > 0
    np.testing.assert_allclose(s.impedance_ohm() @ y, np.eye(2), atol=4e-16)
    faces = np.array([.3-.8j, -1+.7j])
    theta = np.exp(1.37j)
    np.testing.assert_allclose(s.currents_A_m(theta*faces), theta*s.currents_A_m(faces), rtol=4e-15)
    assert s.accepted_power_W_m2(theta*faces) == pytest.approx(s.accepted_power_W_m2(faces), rel=4e-15)
    wave_s = s.scattering(math.sqrt(MU0/EPS0))
    assert np.linalg.eigvalsh(np.eye(2)-wave_s.conj().T@wave_s).min() > 0


@pytest.mark.parametrize("thickness", [.04e-6, .4e-6, 1e-6])
def test_complex_poynting_including_reactive_energy(thickness):
    s = slab(thickness_m=thickness)
    faces = np.array([.8+.4j, -.7+.1j])
    gauss, weights = np.polynomial.legendre.leggauss(128)
    e, h = s.fields((gauss+1)*thickness/2, faces)
    integral = np.dot(weights, np.conj(s.gamma_S_m)*abs(e)**2 +
                      1j*s.omega*s.mu_H_m*abs(h)**2) * thickness/2
    boundary = np.dot(faces, np.conj(ode_currents(s, faces)))
    np.testing.assert_allclose(integral, boundary, rtol=4e-12, atol=1e-12)


def test_wave_scattering_satisfies_boundary_and_absorbed_power():
    s = slab(thickness_m=.4e-6)
    reference = math.sqrt(MU0/EPS0)
    a = np.array([1+.7j, -.3+.4j])
    b = s.scattering(reference) @ a
    faces = math.sqrt(reference)*(a+b)
    current = (a-b)/math.sqrt(reference)
    np.testing.assert_allclose(current, ode_currents(s, faces), rtol=3e-11, atol=1e-12)
    assert s.accepted_power_W_m2(faces) == pytest.approx(
        np.vdot(a, a).real - np.vdot(b, b).real, rel=3e-11)


def test_thin_sheet_limit_keeps_both_faces_and_internal_inductance():
    s = slab(frequency_hz=1e6, thickness_m=1e-7)
    j = s.currents_A_m([1., 1.])
    sheet_z = 1 / sum(j)
    assert sheet_z.real == pytest.approx(1/(s.conductivity_S_m*s.thickness_m), rel=1e-10)
    assert sheet_z.imag == pytest.approx(s.omega*s.mu_H_m*s.thickness_m/12, rel=1e-5)
    # Direct parity application remains accurate when matrix subtraction loses
    # the tiny even channel in the presence of the huge odd channel.
    tiny = slab(frequency_hz=1., thickness_m=1e-12)
    np.testing.assert_allclose(tiny.currents_A_m([1., 1.]), [2.9e-5, 2.9e-5], rtol=1e-12)


def test_opaque_limit_is_stable_without_overflow():
    s = slab(thickness_m=.01)
    expected_eta = np.sqrt(1j*s.omega*s.mu_H_m/s.gamma_S_m)
    np.testing.assert_allclose(s.impedance_ohm(), np.eye(2)*expected_eta, rtol=3e-15, atol=1e-15)
    e, h = s.fields([0., .005, .01], [1., 0.])
    assert np.isfinite(e).all() and np.isfinite(h).all()
    assert e[1] == 0 and e[2] == 0


def test_one_micron_opposite_face_coupling_is_not_zero():
    s = slab()
    y = s.admittance_S()
    assert .045 < abs(y[0, 1]/y[0, 0]) < .055
    assert s.scope()["native_boundary_implemented"] is False
    assert s.scope()["physical_geometry_qualified"] is False


@pytest.mark.parametrize("key,value", [("frequency_hz", 0), ("thickness_m", -1),
    ("conductivity_S_m", 0), ("epsilon_F_m", np.nan), ("mu_H_m", np.inf),
    ("loss_tangent", -.01), ("frequency_hz", True), ("thickness_m", 1j),
    ("frequency_hz", 1e308), ("thickness_m", 1e-320)])
def test_invalid_materials_and_unrepresentable_scales_refuse(key, value):
    with pytest.raises(ValueError):
        slab(**{key: value})


@pytest.mark.parametrize("key", ["frequency_hz", "thickness_m", "conductivity_S_m", "epsilon_F_m", "mu_H_m", "loss_tangent"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_numpy_complex_material_values_cannot_discard_imaginary_part(key, dtype):
    with pytest.raises(ValueError):
        slab(**{key: dtype(1+2j)})


@pytest.mark.parametrize("faces", [[1], [1, 2, 3], [1, np.nan], [[1], [2]]])
def test_invalid_face_drives_refuse(faces):
    with pytest.raises(ValueError):
        slab().currents_A_m(faces)


@pytest.mark.parametrize("points", [[-1e-6], [1.01e-6], [np.nan], [[0]], [0j]])
def test_invalid_sample_positions_refuse(points):
    with pytest.raises(ValueError):
        slab().fields(points, [1, 1])
