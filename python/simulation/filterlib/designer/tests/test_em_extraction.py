"""Closed-form/SciPy extraction checks; synthetic sweeps are not native evidence."""
from copy import deepcopy
import math

import numpy as np
import pytest
from scipy import signal

from simulation.filterlib.designer import em_extraction as em
from simulation.filterlib.designer.contracts import Evaluation, pack_s_matrix


F0 = 6e9
Q = 300.
F = np.linspace(5.7e9, 6.3e9, 3001)


def _rlc(f=F, q=Q):
    """Independent SciPy analog series-RLC bandpass transfer function."""
    omega0 = 2 * np.pi * F0
    _, h = signal.freqs([omega0 / q, 0.], [1., omega0 / q, omega0 ** 2], 2 * np.pi * f)
    return .01 * h


def _extract(f=F, s=None, **kwargs):
    settings = {"amplitude_floor": 1e-8, "time_window_s": 1e-6}
    settings.update(kwargs)
    return em.resonance(f, _rlc(f) if s is None else s, **settings)


def test_single_resonance_matches_independent_series_rlc_bandwidth():
    result = _extract()
    assert result["accepted"]
    assert result["status"] == "EXTRACTED"
    assert result["f0_hz"] == F0
    assert result["loaded_q"] == pytest.approx(Q, rel=2e-4)
    root = math.sqrt(4 + 1 / Q ** 2)
    assert result["half_power_low_hz"] == pytest.approx(F0 * (root - 1 / Q) / 2, abs=2000)
    assert result["half_power_high_hz"] == pytest.approx(F0 * (root + 1 / Q) / 2, abs=2000)
    assert result["amplitude_decay_time_s"] == pytest.approx(Q / (math.pi * F0), rel=2e-4)
    assert result["peak_db"] == pytest.approx(-40)


def test_complex_background_is_subtracted_before_half_power():
    background = .004 * np.exp(-2j * np.pi * F * 100e-12)
    result = _extract(s=_rlc() + background, background=background)
    assert result["accepted"]
    assert result["background_subtracted"]
    assert result["loaded_q"] == pytest.approx(Q, rel=2e-4)


@pytest.mark.parametrize("settings,message", [
    ({"amplitude_floor": None}, "noise floor"),
    ({"amplitude_floor": .002}, "ten times"),
    ({"time_window_s": None}, "duration"),
    ({"time_window_s": 1e-9}, "too short"),
])
def test_missing_or_inadequate_noise_and_window_fail_closed(settings, message):
    result = _extract(**settings)
    assert not result["accepted"]
    assert any(message in reason for reason in result["reasons"])
    assert result["loaded_q"] > 0  # Diagnostic estimate remains labelled unqualified.


def test_strong_peak_is_not_weak_feed_evidence():
    result = _extract(s=20 * _rlc())
    assert not result["accepted"]
    assert any("weak-feed" in reason for reason in result["reasons"])


def test_underresolved_linewidth_fails_closed():
    f = np.linspace(5.7e9, 6.3e9, 41)
    result = _extract(f=f)
    assert not result["accepted"]
    assert any("under-resolved" in reason for reason in result["reasons"])


def test_two_peaks_are_not_a_single_resonance():
    s = .01 / (1 + 1j * (F - 5.9e9) / 2e6) + .01 / (1 + 1j * (F - 6.1e9) / 2e6)
    result = _extract(s=s)
    assert not result["accepted"]
    assert result["peak_count"] == 2
    assert result["loaded_q"] is None


def test_missing_halfpower_crossing_fails_closed():
    f = np.linspace(5.995e9, 6.005e9, 101)
    result = _extract(f=f)
    assert not result["accepted"]
    assert any("half-power crossings" in reason for reason in result["reasons"])


def test_non_lorentzian_single_peak_fails_closed():
    s = .01 * np.exp(-((F - F0) / 12e6) ** 4)
    result = _extract(s=s)
    assert not result["accepted"]
    assert any("Lorentzian" in reason for reason in result["reasons"])


def _fano(f=F, *, f0=6.03e9, linewidth=40e6):
    u = (f - np.mean(f)) / (f[-1] - f[0])
    return .007 + .002j + (.003 - .001j) * u + (.01 - .004j) / (1 + 2j * (f - f0) / linewidth)


def test_complex_pole_separates_known_affine_fano_background_diagnostically():
    result = em.fit_complex_pole(F, _fano(), amplitude_floor=1e-8, time_window_s=1e-6)
    assert result["diagnostic_fit_accepted"]
    assert result["f0_hz"] == pytest.approx(6.03e9, abs=10)
    assert result["linewidth_hz"] == pytest.approx(40e6, rel=1e-6)
    assert result["loaded_q"] == pytest.approx(6.03e9 / 40e6, rel=1e-6)
    assert result["heldout_relative_max_residual"] < 1e-8
    assert not result["accepted"] and not result["calibration_accepted"]
    assert result["background_b0"] == pytest.approx([.007, .002], abs=1e-8)


def test_complex_pole_deterministic_noisy_heldout_validation():
    rng = np.random.default_rng(631)
    s = _fano() + 1e-6 * (rng.normal(size=len(F)) + 1j * rng.normal(size=len(F)))
    result = em.fit_complex_pole(F, s, amplitude_floor=5e-6, time_window_s=1e-6)
    assert result["diagnostic_fit_accepted"]
    assert result["f0_hz"] == pytest.approx(6.03e9, abs=10000)
    assert result["heldout_frequency_indices"] == list(range(1, len(F), 4))
    assert result["heldout_relative_max_residual"] < 1e-3
    assert not result["calibration_accepted"]


def test_complex_pole_rejects_two_resolved_modes():
    s = _fano(f0=5.9e9, linewidth=20e6) + .01 / (1 + 2j * (F - 6.1e9) / 30e6)
    result = em.fit_complex_pole(F, s, amplitude_floor=1e-8, time_window_s=1e-6)
    assert not result["diagnostic_fit_accepted"]
    assert any("residual exceeds" in reason for reason in result["reasons"])


@pytest.mark.parametrize("settings,message", [
    ({"amplitude_floor": None}, "noise floor"),
    ({"amplitude_floor": .01}, "ten times"),
    ({"time_window_s": None}, "duration"),
    ({"time_window_s": 1e-9}, "too short"),
])
def test_complex_pole_keeps_noise_window_rejections(settings, message):
    options = {"amplitude_floor": 1e-8, "time_window_s": 1e-6}
    options.update(settings)
    result = em.fit_complex_pole(F, _fano(), **options)
    assert not result["diagnostic_fit_accepted"]
    assert any(message in reason for reason in result["reasons"])
    assert not result["calibration_accepted"]


def test_complex_pole_cannot_fit_too_few_points_or_zero_signal():
    with pytest.raises(ValueError, match="21"):
        em.fit_complex_pole(F[:10], _fano()[:10])
    with pytest.raises(ValueError, match="nonzero"):
        em.fit_complex_pole(F, np.zeros_like(F))


def test_complex_pole_does_not_invent_resonance_in_affine_background():
    s = .01 + .002j + (F - F0) / 1e9 * (.002 + .001j)
    result = em.fit_complex_pole(F, s, amplitude_floor=0., time_window_s=1e-6)
    assert not result["diagnostic_fit_accepted"]
    assert any("contrast" in reason for reason in result["reasons"])


@pytest.mark.parametrize("f,s", [
    ([1, 2, 3, 4], [1, 2, 3, 4]),
    ([1, 2, 2, 3, 4], [1, 2, 3, 4, 5]),
    ([0, 1, 2, 3, 4], [1, 2, 3, 4, 5]),
    ([1, 2, 3, 4, math.inf], [1, 2, 3, 4, 5]),
    ([1, 2, 3, 4, 5], [1, 2, 3, 4, complex(math.nan, 0)]),
])
def test_invalid_sweeps_raise(f, s):
    with pytest.raises(ValueError):
        em.resonance(f, s)


@pytest.mark.parametrize("settings", [
    {"min_points_per_linewidth": True}, {"min_points_per_linewidth": 2},
    {"min_points_per_linewidth": 4.5}, {"max_peak_db": -10},
    {"required_amplitude_decay": 1}, {"required_amplitude_decay": 0},
    {"max_lorentzian_error": .2}, {"amplitude_floor": -1},
    {"amplitude_floor": [1, 2]}, {"background": [1, 2]},
])
def test_invalid_extraction_controls_raise(settings):
    with pytest.raises(ValueError):
        _extract(**settings)


@pytest.mark.parametrize("k", [.001, .03, .2, .9])
def test_coupling_recovers_independent_coupled_inductor_eigenvalues(k):
    # Equal L,C resonators with mutual inductance M=kL have eigenvalues 1/(LC(1±k)).
    f_low = F0 / math.sqrt(1 + k)
    f_high = F0 / math.sqrt(1 - k)
    assert em.coupling_from_modes(f_low, f_high) == pytest.approx(k, rel=1e-12)


def test_coupling_is_scale_invariant_without_square_overflow():
    assert em.coupling_from_modes(1e250, 2e250) == pytest.approx(.6)


@pytest.mark.parametrize("low,high", [(0, 1), (-1, 1), (1, 1), (2, 1), (1, math.inf), (True, 2)])
def test_invalid_mode_frequencies_raise(low, high):
    with pytest.raises(ValueError):
        em.coupling_from_modes(low, high)


def _mode(f0, width=1e6):
    return {"accepted": True, "quantity": "loaded_resonance", "f0_hz": f0,
            "linewidth_hz": width, "frequency_uncertainty_hz": 1e4}


def test_resolved_coupling_has_intrinsic_linewidth_guard():
    result = em.coupling_from_resonances(_mode(5.9e9), _mode(6.1e9),
                                         identically_tuned=True, intrinsic_q=300)
    assert result["accepted"]
    assert result["coupling_magnitude"] == pytest.approx((6.1 ** 2 - 5.9 ** 2) / (6.1 ** 2 + 5.9 ** 2))
    assert result["coupling_sign"] is None


@pytest.mark.parametrize("settings,message", [
    ({"identically_tuned": False}, "Identical"),
    ({"intrinsic_q": None}, "Independent intrinsic"),
    ({"intrinsic_q": 10}, "k > 1/Q0"),
])
def test_coupling_rejects_missing_or_failed_physical_premise(settings, message):
    options = {"identically_tuned": True, "intrinsic_q": 300}
    options.update(settings)
    result = em.coupling_from_resonances(_mode(5.9e9), _mode(6.1e9), **options)
    assert not result["accepted"]
    assert any(message in reason for reason in result["reasons"])


def test_overlapping_modes_and_failed_peak_are_not_curve_data():
    lower, upper = _mode(5.99e9, 30e6), _mode(6.01e9, 30e6)
    lower["accepted"] = False
    result = em.coupling_from_resonances(lower, upper, identically_tuned=True, intrinsic_q=10000)
    assert not result["accepted"]
    assert any("overlap" in reason for reason in result["reasons"])
    assert any("accepted isolated-peak" in reason for reason in result["reasons"])


def test_tapped_qe_rate_balance_with_independent_known_losses():
    # Known Qi=1000, Qe1=50, Qe2=5000 produce QL=1/(.001+.02+.0002).
    result = em.external_q_from_loaded_q(1 / (.001 + .02 + .0002), intrinsic_q=1000,
                                        other_external_q=5000,
                                        independent_evidence={"intrinsic_q": "test-closed-form-intrinsic",
                                                              "other_external_q": "test-closed-form-output"})
    assert result["accepted"]
    assert result["external_q"] == pytest.approx(50)


@pytest.mark.parametrize("settings", [
    {}, {"intrinsic_q": 1000}, {"other_external_q": 5000},
    {"intrinsic_q": 1000, "other_external_q": 5000},
    {"intrinsic_q": 1000, "other_external_q": 5000,
     "independent_evidence": {"intrinsic_q": "same", "other_external_q": "same"}},
    {"intrinsic_q": 10, "other_external_q": 5000,
     "independent_evidence": {"intrinsic_q": "one", "other_external_q": "two"}},
])
def test_tapped_qe_is_not_identified_from_loaded_q_alone(settings):
    result = em.external_q_from_loaded_q(50, **settings)
    assert not result["accepted"]


def _reflection(f=F, qe=Q, delay=100e-12):
    # Parallel LC with external conductance G: normalized susceptance Qe*(f/f0-f0/f).
    b = qe * (f / F0 - F0 / f)
    return (1 - 1j * b) / (1 + 1j * b) * np.exp(-2j * np.pi * f * delay)


def _qe(**kwargs):
    settings = {"reference_delay_s": 100e-12, "lossless_single_port": True,
                "amplitude_floor": 1e-8, "time_window_s": 1e-6}
    settings.update(kwargs)
    return em.external_q_from_reflection(F, _reflection(), **settings)


def test_singly_loaded_external_q_matches_parallel_lc_exact_phase():
    result = _qe()
    assert result["accepted"]
    assert result["f0_hz"] == F0
    assert result["external_q"] == pytest.approx(Q, rel=5e-4)
    assert result["reflection_delay_s"] == pytest.approx(4 * Q / (2 * math.pi * F0), rel=5e-4)


@pytest.mark.parametrize("settings,message", [
    ({"reference_delay_s": None}, "launch/reference delay"),
    ({"lossless_single_port": False}, "independently established"),
    ({"lossless_single_port": 1}, "independently established"),
    ({"amplitude_floor": None}, "noise floor"),
    ({"amplitude_floor": .2}, "ten times"),
    ({"time_window_s": None}, "duration"),
    ({"time_window_s": 1e-9}, "too short"),
])
def test_external_q_missing_premises_fail_closed(settings, message):
    result = _qe(**settings)
    assert not result["accepted"]
    assert any(message in reason for reason in result["reasons"])


def test_external_q_lossy_reflection_is_not_assumed_external_only():
    result = em.external_q_from_reflection(F, .95 * _reflection(), reference_delay_s=100e-12,
                                          lossless_single_port=True, amplitude_floor=1e-8,
                                          time_window_s=1e-6)
    assert not result["accepted"]
    assert any("magnitude" in reason for reason in result["reasons"])


def test_external_q_underresolved_phase_fails_closed():
    f = np.linspace(5.7e9, 6.3e9, 101)
    result = em.external_q_from_reflection(f, _reflection(f), reference_delay_s=100e-12,
                                          lossless_single_port=True, amplitude_floor=1e-8,
                                          time_window_s=1e-6)
    assert not result["accepted"]
    assert any("under-resolved" in reason for reason in result["reasons"])


def _evaluation(s):
    return Evaluation(engine="test:closed_form", engine_version="1", fidelity="circuit",
                      design_revision="math-test", status="completed", frequencies_hz=(1e9, 2e9),
                      s_matrix=pack_s_matrix(s), badge="circuit_only")


def test_power_balance_lossless_reciprocal_two_port():
    s = np.zeros((2, 2, 2), complex)
    s[:, 0, 0] = s[:, 1, 1] = .6j
    s[:, 1, 0] = s[:, 0, 1] = .8
    result = em.port_power_balance(_evaluation(s))
    assert np.max(np.abs(result["unaccounted_fraction_by_incident_port"])) < 1e-15
    assert result["radiation_fraction"] is None


def test_power_balance_keeps_active_residual_and_does_not_claim_radiation():
    s = np.zeros((2, 2, 2), complex)
    s[:, 1, 0] = 1.1
    s[:, 0, 1] = .8
    result = em.port_power_balance(_evaluation(s))
    assert result["minimum"] == pytest.approx(-.21)
    assert result["maximum"] == pytest.approx(.36)
    assert result["radiation_fraction"] is None


def test_power_balance_malformed_packed_matrix_has_precise_refusal():
    evaluation = _evaluation(np.zeros((2, 2, 2), complex))
    from dataclasses import replace
    with pytest.raises(ValueError, match="packed two-port"):
        em.port_power_balance(replace(evaluation, s_matrix=((0.,),)))


CTX = {"stack": {"eps_r": 3.66, "height_m": .000762},
       "corner": "square", "mesh_m": .0001, "port_calibration": "test-only"}


def _point(x, y, evidence):
    return {"x": x, "y": y, "evidence": evidence, "accepted": True,
            "fidelity": "full_wave_harp", "context": deepcopy(CTX)}


def _curve(**kwargs):
    # Pure metadata fixtures, not retained or claimed as actual native characterizations.
    settings = {"context": CTX, "held_out": [_point(.002, .02, "synthetic-test-holdout")]}
    settings.update(kwargs)
    return em.build_curve("gap_to_k", [_point(.001, .03, "synthetic-test-left"),
                                       _point(.003, .01, "synthetic-test-right")], **settings)


def test_monotonic_curve_has_bounded_interpolation_and_heldout_residual():
    curve = _curve()
    assert curve["status"] == "CALIBRATED"
    assert curve["max_relative_residual"] == pytest.approx(0, abs=1e-15)
    assert em.query_curve(curve, .0025, context=CTX) == pytest.approx(.015)
    assert em.query_curve(curve, .001, context=CTX) == pytest.approx(.03)


def test_no_native_characterization_is_fabricated_by_default():
    assert all(item["status"] == "UNAVAILABLE" and not item["samples"]
               for item in em.CHARACTERIZATION_DATA.values())


def test_retained_unqualified_native_diagnostics_cannot_be_used_as_curve_samples():
    data = em.L11_DIAGNOSTICS
    assert data["calibration_accepted"] is False
    with pytest.raises(ValueError, match="accepted extraction"):
        em.build_curve("length_to_frequency", data["length_to_frequency"]["points"], context=CTX)
    with pytest.raises(ValueError, match="schema"):
        em.query_curve(data["length_to_frequency"], .015, context=CTX)


def test_frequency_curve_uses_a_stricter_bandwidth_relevant_residual_gate():
    points = [_point(.014, 6.4e9, "synthetic-frequency-left"),
              _point(.016, 5.6e9, "synthetic-frequency-right")]
    good = em.build_curve("length_to_frequency", points, context=CTX,
                          held_out=[_point(.015, 6e9, "synthetic-frequency-holdout")])
    assert good["relative_residual_tolerance"] == .002
    assert em.invert_curve(good, 6e9, context=CTX) == pytest.approx(.015)
    bad = em.build_curve("length_to_frequency", points, context=CTX,
                         held_out=[_point(.015, 5.98e9, "synthetic-frequency-holdout")])
    assert bad["status"] == "UNVALIDATED"
    with pytest.raises(ValueError, match="held-out"):
        em.query_curve(bad, .015, context=CTX)
    with pytest.raises(ValueError, match="0.002"):
        em.build_curve("length_to_frequency", points, context=CTX, max_relative_residual=.05)


@pytest.mark.parametrize("x", [.0009, .0031])
def test_curve_extrapolation_rejected(x):
    with pytest.raises(ValueError, match="extrapolation"):
        em.query_curve(_curve(), x, context=CTX)


def test_curve_context_cannot_be_reused_for_another_mesh():
    context = deepcopy(CTX)
    context["mesh_m"] = .0002
    with pytest.raises(ValueError, match="context"):
        em.query_curve(_curve(), .002, context=context)


def test_forged_status_does_not_admit_missing_holdout():
    curve = _curve(held_out=[])
    assert curve["status"] == "UNVALIDATED"
    curve["status"] = "CALIBRATED"
    with pytest.raises(ValueError, match="held-out"):
        em.query_curve(curve, .002, context=CTX)


def test_failed_holdout_does_not_admit_forged_passing_residual():
    curve = _curve(held_out=[_point(.002, .03, "synthetic-test-holdout")])
    assert curve["status"] == "UNVALIDATED"
    curve["status"] = "CALIBRATED"
    curve["max_relative_residual"] = 0.
    curve["held_out_relative_residuals"] = [0.]
    with pytest.raises(ValueError, match="held-out"):
        em.query_curve(curve, .002, context=CTX)


@pytest.mark.parametrize("settings", [
    {"held_out": [_point(.002, .02, "synthetic-test-left")]},
    {"held_out": [_point(.004, .02, "synthetic-test-holdout")]},
    {"held_out": [_point(.001, .02, "synthetic-test-holdout")]},
    {"max_relative_residual": .1}, {"max_relative_residual": math.inf},
    {"max_relative_residual": True}, {"direction": "unknown"}, {"context": {}},
])
def test_invalid_curve_validation_controls_rejected(settings):
    with pytest.raises(ValueError):
        _curve(**settings)


@pytest.mark.parametrize("points", [
    [_point(.001, .03, "left")],
    [_point(.001, .03, "left"), _point(.001, .01, "right")],
    [_point(.001, .01, "left"), _point(.003, .03, "right")],
    [_point(.001, .01, "left"), _point(.003, .01, "right")],
    [{"x": .001, "y": .03, "accepted": False, "evidence": "left", "fidelity": "full_wave_harp"},
     _point(.003, .01, "right")],
    [{"x": .001, "y": .03, "accepted": True, "evidence": "left", "fidelity": "circuit"},
     _point(.003, .01, "right")],
])
def test_invalid_or_non_native_curve_samples_rejected(points):
    with pytest.raises(ValueError):
        em.build_curve("gap_to_k", points, context=CTX)


def test_tap_curve_requires_declared_direction():
    points = [_point(.001, 100, "synthetic-test-left"), _point(.003, 20, "synthetic-test-right")]
    with pytest.raises(ValueError, match="direction"):
        em.build_curve("tap_to_qe", points, context=CTX)
    result = em.build_curve("tap_to_qe", points, context=CTX, direction="decreasing")
    assert result["status"] == "UNVALIDATED"


def test_gap_curve_can_describe_one_increasing_mixed_coupling_branch():
    result = em.build_curve("gap_to_k", [_point(.001, .01, "synthetic-test-left"),
                                        _point(.003, .03, "synthetic-test-right")],
                            context=CTX, direction="increasing",
                            held_out=[_point(.002, .02, "synthetic-test-holdout")])
    assert result["status"] == "CALIBRATED"
    assert em.query_curve(result, .0025, context=CTX) == pytest.approx(.025)


def test_forged_top_level_context_is_rejected_by_sample_contexts():
    curve = _curve()
    curve["context"]["corner"] = "mitred"
    with pytest.raises(ValueError, match="sample context"):
        em.query_curve(curve, .002, context=curve["context"])


def test_layout_inverse_curve_returns_gap_without_extrapolation():
    assert em.invert_curve(_curve(), .015, context=CTX) == pytest.approx(.0025)
    with pytest.raises(ValueError, match="extrapolation"):
        em.invert_curve(_curve(), .04, context=CTX)


def test_layout_inverse_cannot_bypass_validation():
    with pytest.raises(ValueError, match="held-out"):
        em.invert_curve(_curve(held_out=[]), .015, context=CTX)


@pytest.mark.parametrize("kind,points", [
    ("gap_to_k", [_point(.001, 1.2, "synthetic-test-left"), _point(.003, 1.1, "synthetic-test-right")]),
    ("tap_to_qe", [_point(.001, 20, "synthetic-test-left"), _point(.003, 5, "synthetic-test-right")]),
])
def test_curve_rejects_unphysical_coupling_or_outside_narrowband_q(kind, points):
    with pytest.raises(ValueError):
        em.build_curve(kind, points, context=CTX, direction="decreasing")
