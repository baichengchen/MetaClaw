"""Critic fixtures from proposal section 2.4 and 6/M0, reproduced from physics (not hard-coded)."""
from __future__ import annotations

import math

import pytest

from metaclaw_core.unit_cell import critic as c

E03_PITCH_MM = 2.3360451272727274
E03_PORT_OFFSET_MM = 0.9733521363636364
E03_FREQUENCIES = [69.3, 71.225, 73.15, 75.075, 77.0, 78.925, 80.85, 82.775, 84.7]
E03_S11_PHASE_DEG = [127.900388596945, 116.264205193976, 103.636725179134, 89.8602411357441, 74.8090271152447,
                     58.4282531043982, 40.7821897456717, 22.0940289716179, 2.74459969910495]
E03_CUBE_EDGE_MM = 1.9467042727272728


def test_wavelength_and_constants():
    assert c.wavelength_mm(60) == pytest.approx(4.9965, abs=1e-3)
    assert c.NEPER_TO_DB == pytest.approx(8.686, abs=1e-3)
    with pytest.raises(ValueError):
        c.wavelength_mm(0)


def test_r2_half_wave_pitch_quarter_wave_offset_fixture():
    lam = c.wavelength_mm(77.0)
    at_f0 = c.evanescent_attenuation_db(lam / 2, lam / 2, lam / 4, 77.0)
    at_1p1 = c.evanescent_attenuation_db(lam / 2, lam / 2, lam / 4, 77.0 * 1.1)
    assert at_f0["attenuation_db"] == pytest.approx(23.6, abs=0.05)
    assert at_1p1["attenuation_db"] == pytest.approx(22.8, abs=0.05)
    assert (at_f0["m"], at_f0["n"]) in {(1, 0), (-1, 0), (0, 1), (0, -1)}


def test_r2_e03_fails_proposed_floor_and_needs_1p71_mm():
    verdict = c.rule_r2_evanescent_attenuation(pitch_x_mm=E03_PITCH_MM, port_offset_mm=E03_PORT_OFFSET_MM, f_max_ghz=84.7,
                                               floor_db=30.0, frequencies_ghz=[69.3],
                                               floor_source=c.PROPOSED_R2_FLOOR_SOURCE)
    per = verdict["results"]["per_frequency"]
    assert per[0]["attenuation_db"] == pytest.approx(19.1, abs=0.05)
    assert per[-1]["attenuation_db"] == pytest.approx(17.1, abs=0.05)
    assert verdict["verdict"] == "require_change"
    assert verdict["results"]["required_offset_mm"] == pytest.approx(1.71, abs=0.005)
    assert "owner decision 3" in verdict["inputs"]["floor_source"]
    assert "sha256" not in str(verdict)


def test_r2_without_declared_floor_is_not_evaluable_not_pass():
    verdict = c.rule_r2_evanescent_attenuation(pitch_x_mm=E03_PITCH_MM, port_offset_mm=E03_PORT_OFFSET_MM, f_max_ghz=84.7,
                                               floor_db=None)
    assert verdict["verdict"] == "not_evaluable"
    assert verdict["results"]["attenuation_at_fmax_db"] == pytest.approx(17.1, abs=0.05)
    assert "30" in verdict["explanation"] and "owner decision 3" in verdict["explanation"]


def test_r2_28ghz_half_wave_pitch_example():
    lam = c.wavelength_mm(28.0)
    verdict = c.rule_r2_evanescent_attenuation(pitch_x_mm=lam / 2, port_offset_mm=lam / 4, f_max_ghz=30.8, floor_db=30.0)
    assert verdict["results"]["required_offset_mm"] == pytest.approx(3.52, abs=0.005)
    assert verdict["results"]["required_offset_mm"] / lam == pytest.approx(0.329, abs=0.001)


def test_r2_rejects_when_an_excluded_order_propagates():
    lam = c.wavelength_mm(28.0)
    verdict = c.rule_r2_evanescent_attenuation(pitch_x_mm=1.5 * lam, port_offset_mm=lam, f_max_ghz=28.0, floor_db=30.0)
    assert verdict["verdict"] == "reject" and verdict["results"]["propagating_order_present"]


def test_r1_grating_limit_fixture_and_rejection():
    assert c.grating_free_pitch_limit_mm(28.5, 30.0) == pytest.approx(7.01, abs=0.005)
    ok = c.rule_r1_grating_orders(pitch_x_mm=7.0, pitch_y_mm=7.0, f_max_ghz=28.5, roster=[{"theta_deg": 30, "phi_deg": 0}])
    assert ok["verdict"] == "pass" and ok["results"]["propagating_orders"] == []
    bad = c.rule_r1_grating_orders(pitch_x_mm=7.05, pitch_y_mm=7.05, f_max_ghz=28.5, roster=[{"theta_deg": 30, "phi_deg": 0}])
    assert bad["verdict"] == "reject" and bad["results"]["propagating_orders"]
    # E03 at normal incidence: pitch 0.66 lambda at 84.7 GHz stays specular-only.
    e03 = c.rule_r1_grating_orders(pitch_x_mm=E03_PITCH_MM, pitch_y_mm=E03_PITCH_MM, f_max_ghz=84.7)
    assert e03["verdict"] == "pass"


def test_r4_te1_cutoff_fixture():
    assert c.te1_cutoff_ghz(1.524, 3.55) == pytest.approx(30.8, abs=0.05)
    # Proposal quotes 57.8 GHz for 0.813 mm; the formula gives 57.73 (rounding in the proposal).
    assert c.te1_cutoff_ghz(0.813, 3.55) == pytest.approx(57.73, abs=0.01)
    reject = c.rule_r4_te1_cutoff(thickness_mm=1.524, eps_r=3.55, f_max_ghz=30.8)
    assert reject["verdict"] == "reject" and "necessary, not sufficient" in reject["validity_envelope"]
    assert c.rule_r4_te1_cutoff(thickness_mm=0.813, eps_r=3.55, f_max_ghz=30.8)["verdict"] == "pass"
    assert math.isinf(c.te1_cutoff_ghz(1.0, 1.0))


def test_r7_sweep_type_rules():
    assert c.rule_r7_sweep_type(sweep_type="Fast", has_floquet_port=True)["verdict"] == "reject"
    assert c.rule_r7_sweep_type(sweep_type="Interpolating", has_floquet_port=True)["verdict"] == "reject"
    assert c.rule_r7_sweep_type(sweep_type="Interpolating", has_floquet_port=True,
                                hfss_screen_tier_available=True)["verdict"] == "pass"
    assert c.rule_r7_sweep_type(sweep_type="Discrete", has_floquet_port=True)["verdict"] == "pass"
    assert c.rule_r7_sweep_type(sweep_type="Fast", has_floquet_port=False)["verdict"] == "pass"


def test_r9_e03_phase_length_inside_geometric_bounds():
    bounds = (E03_CUBE_EDGE_MM, E03_CUBE_EDGE_MM * math.sqrt(2.55))
    assert bounds[0] == pytest.approx(1.95, abs=0.005) and bounds[1] == pytest.approx(3.11, abs=0.005)
    verdict = c.rule_r9_phase_length(frequencies_ghz=E03_FREQUENCIES, reflection_phase_deg=E03_S11_PHASE_DEG,
                                     reference_frequency_ghz=77.0, geometric_bounds_mm=bounds, reference_plane="scatterer_top",
                                     family="hollow_cube_unit_cell")
    assert verdict["verdict"] == "pass"
    assert verdict["results"]["phase_length_mm"] == pytest.approx(2.52, abs=0.005)
    assert verdict["results"]["group_length_mm"] == pytest.approx(3.39, abs=0.01)
    assert verdict["results"]["dispersion"] == "normal"


def test_r9_flags_when_no_branch_fits_and_is_advisory_for_metal():
    verdict = c.rule_r9_phase_length(frequencies_ghz=E03_FREQUENCIES, reflection_phase_deg=E03_S11_PHASE_DEG,
                                     reference_frequency_ghz=77.0, geometric_bounds_mm=(0.6, 0.7),
                                     reference_plane="scatterer_top", family="printed_square_patch")
    assert verdict["verdict"] == "advisory_flag" and verdict["results"]["advisory"] is True


def test_r3_envelope_and_e03_window():
    metal = c.rule_r3_guided_mode_resonance(family="printed_square_patch", pitch_mm=5.0, substrate_index=1.88, f_max_ghz=30.8)
    assert metal["verdict"] == "not_applicable" and metal["applicable"] is False
    cube = c.rule_r3_guided_mode_resonance(family="hollow_cube_unit_cell", pitch_mm=E03_PITCH_MM,
                                           substrate_index=math.sqrt(2.55), f_max_ghz=84.7)
    assert cube["results"]["gmr_onset_ghz"] == pytest.approx(80.4, abs=0.05)
    oblique = c.rule_r3_guided_mode_resonance(family="hollow_cube_unit_cell", pitch_mm=E03_PITCH_MM,
                                              substrate_index=math.sqrt(2.55), f_max_ghz=84.7, theta_max_deg=30)
    assert oblique["results"]["gmr_onset_ghz"] == pytest.approx(61.2, abs=0.05)


def test_presolve_orchestration_and_hard_violations():
    lam = c.wavelength_mm(77.0)
    verdicts = c.presolve_verdicts(pitch_x_mm=E03_PITCH_MM, pitch_y_mm=E03_PITCH_MM, port_offset_mm=E03_PORT_OFFSET_MM,
                                   f_max_ghz=84.7, sweep_type="Discrete", floor_db=30.0)
    assert set(verdicts) == {"R1", "R2", "R7"} and c.hard_violations(verdicts) == ["R2"]
    clean = c.presolve_verdicts(pitch_x_mm=E03_PITCH_MM, pitch_y_mm=E03_PITCH_MM, port_offset_mm=lam, f_max_ghz=84.7,
                                sweep_type="Discrete", floor_db=30.0)
    assert c.hard_violations(clean) == []
    lam28 = c.wavelength_mm(28.0)
    patch = c.presolve_verdicts(pitch_x_mm=lam28 / 2, pitch_y_mm=lam28 / 2, port_offset_mm=3.6, f_max_ghz=30.8,
                                sweep_type="Discrete", floor_db=30.0, laminate=(0.813, 3.55))
    assert c.hard_violations(patch) == [] and patch["R4"]["verdict"] == "pass"
    thick = c.presolve_verdicts(pitch_x_mm=lam28 / 2, pitch_y_mm=lam28 / 2, port_offset_mm=3.6, f_max_ghz=30.8,
                                sweep_type="Fast", floor_db=30.0, laminate=(1.524, 3.55))
    assert c.hard_violations(thick) == ["R4", "R7"]
    every = {k: v for k, v in verdicts.items()}
    for verdict in every.values():
        assert verdict["schema"] == "metaclaw.unit-cell-rule-verdict/1" and verdict["formula_id"].endswith(".v1")
        assert verdict["validity_envelope"] and verdict["explanation"]
