"""Physics and admission checks for the bounded discrete-dipole nucleus.

Fixtures are isolated dielectric scattering problems, not smart-glasses RF
results. Independent continuum validation lives in the Mie benchmark suite.
"""

import math

import numpy as np
import pytest

from metaclaw_solvers.antenna.dipole_volume import (
    DipoleVolumeConvergenceError,
    DipoleVolumeError,
    HARD_MAX_DIPOLES,
    VACUUM_LIGHT_SPEED_M_S,
    VACUUM_PERMITTIVITY_F_M,
    solve_dipole_volume,
)


FREQUENCY = 2.4e9
VOLUME = (0.002) ** 3


def _solve(positions=((0.0, 0.0, 0.0),), eps=1.44, **kwargs):
    return solve_dipole_volume(positions, VOLUME, eps, FREQUENCY, **kwargs)


def test_empty_and_zero_contrast_are_true_zero_scattering():
    empty = _solve(positions=[])
    vacuum = _solve(positions=[[0, 0, 0], [0.004, 0, 0]], eps=1.0)
    assert empty.dipole_moments_cm.shape == (0, 3)
    assert vacuum.dipole_count == 2
    assert vacuum.active_dipole_count == 0
    for result in (empty, vacuum):
        assert result.extinction_cross_section_m2 == 0
        assert result.scattering_cross_section_m2 == 0
        assert result.absorption_cross_section_m2 == 0
        assert result.power_balance_relative_error == 0
        assert not np.any(result.dipole_moments_cm)
    np.testing.assert_array_equal(vacuum.local_electric_field_v_m, [[1, 0, 0], [1, 0, 0]])


def test_single_lossless_dipole_matches_analytic_radiation_and_optical_theorem():
    result = _solve()
    k = 2 * math.pi * FREQUENCY / VACUUM_LIGHT_SPEED_M_S
    alpha_static = 3 * VOLUME * (1.44 - 1) / (1.44 + 2)
    alpha = alpha_static / (1 - 1j * k**3 * alpha_static / (6 * math.pi))
    expected_scattering = k**4 * abs(alpha) ** 2 / (6 * math.pi)
    assert result.scattering_cross_section_m2 == pytest.approx(expected_scattering, rel=2e-13)
    assert result.extinction_cross_section_m2 == pytest.approx(k * alpha.imag, rel=2e-13)
    assert result.absorption_cross_section_m2 == 0.0
    assert result.power_balance_relative_error < 1e-12
    assert result.dipole_moments_cm.dtype == np.complex128
    assert result.dipole_moments_cm[0, 0] == pytest.approx(VACUUM_PERMITTIVITY_F_M * alpha, rel=2e-13)
    assert not result.dipole_moments_cm.flags.writeable


def test_passive_loss_is_positive_and_is_not_counted_as_radiation():
    result = _solve(positions=[[0, 0, 0], [0.004, 0, 0]], eps=1.44 + 0.02j)
    assert result.extinction_cross_section_m2 > result.scattering_cross_section_m2 > 0
    assert result.absorption_cross_section_m2 > 0
    assert result.extinction_cross_section_m2 == pytest.approx(
        result.scattering_cross_section_m2 + result.absorption_cross_section_m2,
        rel=2e-10,
    )
    assert result.relative_residual < 1e-12


def test_complex_field_linearity_preserves_cross_sections():
    geometry = [[0, 0, 0], [0.004, 0.002, 0.002], [-0.002, 0.004, 0.001]]
    original = _solve(geometry, eps=1.7 + 0.04j)
    amplitude = 2.0 - 3.0j
    scaled = _solve(geometry, eps=1.7 + 0.04j, incident_amplitude_v_m=amplitude)
    np.testing.assert_allclose(scaled.dipole_moments_cm, amplitude * original.dipole_moments_cm, rtol=2e-13, atol=1e-35)
    np.testing.assert_allclose(scaled.local_electric_field_v_m, amplitude * original.local_electric_field_v_m, rtol=2e-13, atol=1e-14)
    for name in ("extinction_cross_section_m2", "scattering_cross_section_m2", "absorption_cross_section_m2"):
        assert getattr(scaled, name) == pytest.approx(getattr(original, name), rel=2e-13)


def test_rigid_rotation_of_geometry_and_wave_rotates_dipoles():
    geometry = np.array([[0, 0, 0], [0.004, 0.002, 0.002], [-0.002, 0.004, 0.001]])
    axis = np.array([1.0, 2.0, -1.0]) / math.sqrt(6)
    theta = 0.731
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rotation = np.eye(3) * math.cos(theta) + (1 - math.cos(theta)) * np.outer(axis, axis) + math.sin(theta) * skew
    initial = _solve(geometry, eps=[1.4, 1.6 + 0.01j, 2.0])
    rotated = _solve(geometry @ rotation.T, eps=[1.4, 1.6 + 0.01j, 2.0], incident_direction=rotation @ [0, 0, 1], polarization=rotation @ [1, 0, 0])
    np.testing.assert_allclose(rotated.dipole_moments_cm, initial.dipole_moments_cm @ rotation.T, rtol=1e-12, atol=1e-35)
    assert rotated.scattering_cross_section_m2 == pytest.approx(initial.scattering_cross_section_m2, rel=2e-12)
    assert rotated.absorption_cross_section_m2 == pytest.approx(initial.absorption_cross_section_m2, rel=2e-12)


def test_translation_changes_absolute_plane_wave_phase_only():
    geometry = np.array([[0, 0, 0], [0.004, 0.001, 0.002]])
    translation = np.array([0.07, -0.1, 0.125])
    initial = _solve(geometry)
    shifted = _solve(geometry + translation)
    phase = np.exp(1j * 2 * math.pi * FREQUENCY / VACUUM_LIGHT_SPEED_M_S * translation[2])
    np.testing.assert_allclose(shifted.dipole_moments_cm, phase * initial.dipole_moments_cm, rtol=1e-12, atol=1e-35)
    assert shifted.scattering_cross_section_m2 == pytest.approx(initial.scattering_cross_section_m2, rel=2e-12)


def test_circular_polarization_has_same_isolated_isotropic_response():
    linear = _solve()
    circular = _solve(polarization=np.array([1.0, 1.0j, 0.0]) / math.sqrt(2))
    assert circular.scattering_cross_section_m2 == pytest.approx(linear.scattering_cross_section_m2, rel=2e-13)


def test_distinct_materials_and_cell_volumes_are_supported():
    result = solve_dipole_volume([[0, 0, 0], [0.004, 0, 0]], [VOLUME, VOLUME / 8], [1.44, 1.8 + 0.03j], FREQUENCY)
    assert result.active_dipole_count == 2
    assert result.absorption_cross_section_m2 > 0
    assert result.power_balance_relative_error < 1e-10


def test_vacuum_probe_cell_sees_the_analytic_dipole_near_field():
    distance = 0.01
    result = _solve([[0, 0, 0], [0, 0, distance]], eps=[1.44, 1.0])
    k = 2 * math.pi * FREQUENCY / VACUUM_LIGHT_SPEED_M_S
    q = result.dipole_moments_cm[0, 0] / VACUUM_PERMITTIVITY_F_M
    # On the z axis an x-directed electric dipole has this transverse field.
    scattered_x = np.exp(1j * k * distance) / (4 * math.pi * distance**3) * ((k * distance)**2 + 1j * k * distance - 1) * q
    assert result.local_electric_field_v_m[1, 0] == pytest.approx(np.exp(1j * k * distance) + scattered_x, rel=1e-13)
    assert not np.any(result.dipole_moments_cm[1])


def test_unrepresentable_absolute_wave_phase_is_refused():
    with pytest.raises(DipoleVolumeError, match="absolute incident phase"):
        _solve([[0, 0, 1e308]])


def test_far_field_quadrature_refuses_underresolved_interference():
    geometry = [[0, -0.025, 0], [0, 0.025, 0]]
    with pytest.raises(DipoleVolumeConvergenceError, match="quadrature insufficient"):
        _solve(geometry, quadrature_order=2)
    result = _solve(geometry, quadrature_order=16)
    assert result.quadrature_relative_error < 1e-10
    assert result.power_balance_relative_error < 1e-10


@pytest.mark.parametrize("eps", [0.9, 4.1, -2.0, 1.5 - 0.001j, 2 + 1.01j, 1e8j, np.nan, np.inf, True, [True], np.array([True])])
def test_rejects_unadmitted_or_nonfinite_material(eps):
    with pytest.raises(DipoleVolumeError):
        _solve(eps=eps)


@pytest.mark.parametrize("volume", [0, -VOLUME, np.nan, np.inf, 1 + 0j, True, [True], np.array([True])])
def test_rejects_invalid_volumes(volume):
    with pytest.raises(DipoleVolumeError):
        solve_dipole_volume([[0, 0, 0]], volume, 1.44, FREQUENCY)


@pytest.mark.parametrize("frequency", [0, -1, np.nan, np.inf, 1j, True])
def test_rejects_invalid_frequency(frequency):
    with pytest.raises(DipoleVolumeError):
        solve_dipole_volume([[0, 0, 0]], VOLUME, 1.44, frequency)


@pytest.mark.parametrize("wave", [
    {"incident_direction": [0, 0, 2]},
    {"incident_direction": [0, 0, 1j]},
    {"incident_direction": [0, np.nan, 1]},
    {"polarization": [0, 0, 1]},
    {"polarization": [2, 0, 0]},
    {"polarization": [1, 0]},
    {"incident_amplitude_v_m": 0},
    {"incident_amplitude_v_m": np.inf},
])
def test_rejects_invalid_incident_wave(wave):
    with pytest.raises(DipoleVolumeError):
        _solve(**wave)


@pytest.mark.parametrize("geometry", [
    [[0, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [0.001, 0, 0]],
    [[0, 0, 0], [10, 0, 0]],
    [[0, np.nan, 0]],
    [[0, 1j, 0]],
    [[0, 0]],
])
def test_rejects_invalid_geometry(geometry):
    with pytest.raises(DipoleVolumeError):
        _solve(geometry)


def test_rejects_unresolved_cells_even_before_the_dense_solve():
    with pytest.raises(DipoleVolumeError, match="cell phase"):
        solve_dipole_volume([[0, 0, 0]], 0.02**3, 2.0, FREQUENCY)


def test_oversized_sized_input_refused_before_array_conversion():
    class Oversized:
        def __len__(self):
            return HARD_MAX_DIPOLES + 1

        def __array__(self, *_args, **_kwargs):
            raise AssertionError("the resource check must precede array conversion")

    with pytest.raises(DipoleVolumeError, match="dense reference limit"):
        _solve(Oversized())


def test_user_cannot_raise_hard_resource_limit():
    with pytest.raises(DipoleVolumeError, match="max_dipoles"):
        _solve(max_dipoles=HARD_MAX_DIPOLES + 1)


@pytest.mark.parametrize("order", [0, 1, 65, 2.5, True])
def test_quadrature_bounds_are_checked(order):
    with pytest.raises(DipoleVolumeError, match="quadrature_order"):
        _solve(quadrature_order=order)
