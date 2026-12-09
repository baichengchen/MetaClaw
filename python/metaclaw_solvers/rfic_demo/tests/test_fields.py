"""Focused gates 4–5 and the field portion of causal gate 3.

The sphere quadrature integrates evaluated complex E x H*, independently of
the radiation-resistance expression used as its normalization reference.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from metaclaw_solvers.rfic_demo.circuit import solve_circuit, unpack_complex
from metaclaw_solvers.rfic_demo.contracts import default_project
from metaclaw_solvers.rfic_demo.fields import (
    C0_M_S,
    EFFECTIVE_LENGTH_M,
    ETA0_OHM,
    compute_field,
    evaluate_fields,
)


FREQUENCY = 2.45e9
CURRENT = complex(0.003817007615232982, 0.0)


def _project() -> dict:
    return {
        "analysis": {"carrier_Hz": FREQUENCY, "phasor_convention": "peak_exp_positive_jwt"},
        "parts": {"ANT1": {"effective_length_m": 0.006}},
        "field": {
            "model": "hertzian_free_space_v1",
            "tilt_deg": 0.0,
            "plane": "xz",
            "extent_m": [-0.4, 0.4, -0.4, 0.4],
            "grid_shape": [129, 129],
            "exclusion_radius_m": 0.012,
        },
    }


def _sphere_power(current: complex, tilt: float) -> float:
    cos_theta, weights = np.polynomial.legendre.leggauss(48)
    phi = np.arange(64) * (2.0 * math.pi / 64.0)
    ct, azimuth = np.meshgrid(cos_theta, phi, indexing="ij")
    sin_theta = np.sqrt(1.0 - ct**2)
    radial = np.stack((sin_theta * np.cos(azimuth), sin_theta * np.sin(azimuth), ct), axis=-1)
    radius = 3.0 * C0_M_S / FREQUENCY
    fields = evaluate_fields(radius * radial, current, FREQUENCY, tilt)
    outward = np.sum(fields["S_average_W_m2"] * radial, axis=-1)
    return float(np.sum(outward * weights[:, None]) * radius**2 * 2.0 * math.pi / 64.0)


def test_gate4_spherical_flux_normalization_and_pattern() -> None:
    k = 2.0 * math.pi * FREQUENCY / C0_M_S
    rrad = ETA0_OHM * (k * EFFECTIVE_LENGTH_M) ** 2 / (6.0 * math.pi)
    expected_power = 0.5 * abs(CURRENT) ** 2 * rrad
    measured_power = _sphere_power(CURRENT, 0.0)
    assert measured_power == pytest.approx(expected_power, rel=0.01)

    radius = 3.0 * C0_M_S / FREQUENCY
    points = radius * np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [2**-0.5, 0.0, 2**-0.5]])
    fields = evaluate_fields(points, CURRENT, FREQUENCY)
    flux = np.sum(fields["S_average_W_m2"] * points / radius, axis=-1)
    assert flux[0] == pytest.approx(0.0, abs=1e-20)
    assert flux[1] > 0 and flux[1] > flux[2]
    assert flux[2] / flux[1] == pytest.approx(0.5, rel=1e-12)
    # The axial radiation null is not an assertion that axial near E is zero.
    assert np.linalg.norm(fields["E_V_m"][0]) > 0

    broadside = evaluate_fields([[0.3, 0.0, 0.0]], CURRENT, FREQUENCY)
    e_peak = float(np.linalg.norm(broadside["E_V_m"][0]))
    mean_flux = float(broadside["S_average_W_m2"][0, 0])
    assert e_peak == pytest.approx(0.1172697040269173, rel=1e-10)
    assert mean_flux == pytest.approx(1.832894157887802e-5, rel=1e-10)
    print(json.dumps({
        "gate": 4,
        "quadrature": "48-point Gauss-Legendre x 64 uniform azimuth",
        "radius_m": radius,
        "integrated_power_W": measured_power,
        "reference_power_W": expected_power,
        "relative_error": abs(measured_power / expected_power - 1.0),
        "axial_flux_W_m2": float(flux[0]),
        "broadside_flux_W_m2": float(flux[1]),
        "broadside_0_3_m_E_peak_V_m": e_peak,
        "broadside_0_3_m_S_W_m2": mean_flux,
    }))


def test_gate5_retarded_phase_and_rotated_response() -> None:
    wavelength = C0_M_S / FREQUENCY
    field = evaluate_fields([[3 * wavelength, 0, 0], [3.25 * wavelength, 0, 0]], CURRENT, FREQUENCY)
    phase_difference = float(np.angle(field["E_V_m"][1, 2] / field["E_V_m"][0, 2]))
    assert phase_difference == pytest.approx(-math.pi / 2.0, abs=0.02)

    # R_y(90 degrees) sends z to x and x to -z. Both the observation points
    # and the complex field vectors must rotate, not only the flux magnitude.
    rotation = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    points = np.array([[0.3, 0.0, 0.0], [0.0, 0.0, 0.3], [0.07, 0.04, 0.11]])
    original = evaluate_fields(points, CURRENT, FREQUENCY)
    rotated = evaluate_fields(points @ rotation.T, CURRENT, FREQUENCY, 90.0)
    np.testing.assert_allclose(rotated["E_V_m"], original["E_V_m"] @ rotation.T, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(rotated["H_A_m"], original["H_A_m"] @ rotation.T, rtol=1e-12, atol=1e-17)
    power0 = _sphere_power(CURRENT, 0.0)
    power90 = _sphere_power(CURRENT, 90.0)
    assert power90 == pytest.approx(power0, rel=0.01)
    print(json.dumps({
        "gate": 5,
        "phase_difference_rad": phase_difference,
        "target_rad": -math.pi / 2.0,
        "phase_error_rad": abs(phase_difference + math.pi / 2.0),
        "power_0_deg_W": power0,
        "power_90_deg_W": power90,
        "rotated_power_relative_error": abs(power90 / power0 - 1.0),
        "vector_rotation_max_error_V_m": float(np.max(np.abs(rotated["E_V_m"] - original["E_V_m"] @ rotation.T))),
    }))


def test_gate3_complex_drive_scaling_and_zero_excitation() -> None:
    points = np.array([[0.3, 0.0, 0.0], [0.0, 0.0, 0.3], [0.05, 0.07, 0.09], [0, 0, 0]])
    base = evaluate_fields(points, CURRENT, FREQUENCY)
    multiplier = math.sqrt(10.0) * np.exp(0.7j)
    changed = evaluate_fields(points, multiplier * CURRENT, FREQUENCY)
    off = evaluate_fields(points, 0j, FREQUENCY)
    for key in ("E_V_m", "H_A_m"):
        np.testing.assert_allclose(changed[key], multiplier * base[key], rtol=1e-12, atol=1e-17)
        assert np.count_nonzero(off[key]) == 0
    np.testing.assert_allclose(changed["S_average_W_m2"], 10.0 * base["S_average_W_m2"], rtol=1e-12, atol=1e-18)
    assert np.count_nonzero(off["S_average_W_m2"]) == 0

    # End-to-end causal input comes from fresh compiled MNA solves, including
    # the full complex detuned current; the field never reads gain directly.
    project = default_project()
    baseline_circuit = solve_circuit(project)
    baseline = compute_field(project, unpack_complex(baseline_circuit["selected"]["feed_current_peak_A"]))
    project["parts"]["AMP1"]["matched_gain_dB"] = 20.0
    gain_circuit = solve_circuit(project)
    gain = compute_field(project, unpack_complex(gain_circuit["selected"]["feed_current_peak_A"]))
    for key in ("E_V_m", "H_A_m"):
        np.testing.assert_allclose(gain["arrays"][key], math.sqrt(10.0) * baseline["arrays"][key], rtol=1e-3, atol=1e-17)
    project["parts"]["TX1"]["enabled"] = False
    off_circuit = solve_circuit(project)
    off_plane = compute_field(project, unpack_complex(off_circuit["selected"]["feed_current_peak_A"]))
    assert np.count_nonzero(off_plane["arrays"]["E_V_m"]) == 0
    assert np.count_nonzero(off_plane["arrays"]["H_A_m"]) == 0
    print(json.dumps({
        "gate": "3-field-link",
        "fresh_mna_runs": 3,
        "field_amplitude_ratio": float(np.max(np.abs(gain["arrays"]["E_V_m"])) / np.max(np.abs(baseline["arrays"]["E_V_m"]))),
        "radiated_power_ratio": gain_circuit["selected"]["radiated_power_W"] / baseline_circuit["selected"]["radiated_power_W"],
        "rf_off_nonzero_E_samples": int(np.count_nonzero(off_plane["arrays"]["E_V_m"])),
        "rf_off_nonzero_H_samples": int(np.count_nonzero(off_plane["arrays"]["H_A_m"])),
    }))


def test_fixed_meter_grid_mask_transport_and_cancellation() -> None:
    project = _project()
    result = compute_field(project, CURRENT)
    arrays = result["arrays"]
    transport = result["transport"]
    assert arrays["E_V_m"].shape == (129, 129, 3)
    assert arrays["H_A_m"].dtype == np.complex128
    assert not arrays["valid_mask"][64, 64]
    assert arrays["valid_mask"][64, 66]
    assert np.count_nonzero(~arrays["valid_mask"]) == 9
    assert np.count_nonzero(arrays["E_V_m"][~arrays["valid_mask"]]) == 0
    assert np.isfinite(arrays["E_V_m"]).all()
    assert len(transport["ez_real_V_m"]) == 129 * 129
    json.dumps(transport, allow_nan=False)
    np.testing.assert_array_equal(np.array(transport["ez_real_V_m"]).reshape(129, 129), arrays["E_V_m"][..., 2].real)
    changed = _project()
    changed["analysis"]["carrier_Hz"] = 3e9
    next_result = compute_field(changed, CURRENT * math.sqrt(10.0))
    np.testing.assert_array_equal(next_result["arrays"]["x_m"], arrays["x_m"])
    assert next_result["transport"]["default_scale_V_m"] == transport["default_scale_V_m"]
    assert transport["default_scale_V_m"] > 0
    with pytest.raises(InterruptedError, match="cancelled"):
        compute_field(project, CURRENT, lambda: True)


@pytest.mark.parametrize("current, frequency, tilt", [(complex(float("nan"), 0), FREQUENCY, 0), (CURRENT, float("inf"), 0), (CURRENT, FREQUENCY, float("nan"))])
def test_nonfinite_driver_rejected(current: complex, frequency: float, tilt: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        evaluate_fields([[0.3, 0.0, 0.0]], current, frequency, tilt)
