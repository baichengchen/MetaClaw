import numpy as np
import pytest

from metaclaw_solvers.flexible_antenna.mie_reference import sphere_reference, C0, ETA0


DIRECTIONS = np.array([[1., 2, 3], [-2, 1, 3], [3, -2, 1]])/np.sqrt(14)


def test_matched_sphere_recovers_complex_incident_fields_inside_and_outside():
    points = np.concatenate((.005*DIRECTIONS, .015*DIRECTIONS))
    result = sphere_reference(points, epsilon_r=1)
    electric = np.zeros((6, 3), complex)
    magnetic = np.zeros_like(electric)
    electric[:, 0] = np.exp(-2j*np.pi*2.4e9/C0*points[:, 2])
    magnetic[:, 1] = electric[:, 0]/ETA0
    np.testing.assert_allclose(result["E_total_v_per_m"], electric, atol=2e-14)
    np.testing.assert_allclose(result["H_total_a_per_m"], magnetic, atol=2e-16)
    assert result["scattering_cross_section_m2"] < 1e-30


@pytest.mark.parametrize("ka", [.5, 1.])
@pytest.mark.parametrize("epsilon", [2.2, 2.2-.022j])
def test_series_order_boundary_continuity_and_passivity(ka, epsilon):
    radius = ka*C0/(2*np.pi*2.4e9)
    points = np.concatenate((.5*radius*DIRECTIONS, 1.5*radius*DIRECTIONS))
    low = sphere_reference(points, radius_m=radius, epsilon_r=epsilon, terms=12)
    high = sphere_reference(points, radius_m=radius, epsilon_r=epsilon, terms=16)
    for name in ("E_total_v_per_m", "H_total_a_per_m"):
        np.testing.assert_allclose(low[name], high[name], rtol=1e-10, atol=1e-13)
    boundary = np.concatenate(((1-1e-8)*radius*DIRECTIONS, (1+1e-8)*radius*DIRECTIONS))
    result = sphere_reference(boundary, radius_m=radius, epsilon_r=epsilon, terms=16)
    e_in, e_out = np.split(result["E_total_v_per_m"], 2)
    h_in, h_out = np.split(result["H_total_a_per_m"], 2)
    np.testing.assert_allclose(np.cross(DIRECTIONS, e_in), np.cross(DIRECTIONS, e_out), atol=5e-8)
    np.testing.assert_allclose(np.sum(DIRECTIONS*e_in, axis=1)*epsilon,
                               np.sum(DIRECTIONS*e_out, axis=1), atol=5e-8)
    np.testing.assert_allclose(h_in, h_out, atol=5e-10)
    assert result["absorption_cross_section_m2"] >= -1e-18
    if complex(epsilon).imag < 0:
        assert result["absorption_cross_section_m2"] > 0
    else:
        assert abs(result["absorption_cross_section_m2"]) < 1e-18


def test_invalid_reference_inputs_rejected():
    with pytest.raises(ValueError, match="passive"):
        sphere_reference([[.02, 0, 0]], epsilon_r=2.2+.01j)
    with pytest.raises(ValueError, match="origin"):
        sphere_reference([[0, 0, 0]])
