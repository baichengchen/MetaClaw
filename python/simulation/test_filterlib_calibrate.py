"""No-launch unit tests for filterlib.calibrate_couplings.

AEDT is never imported or launched: everything here exercises the pure
probe-geometry builders (validated against the pinned geometry schema via
filterlib.hfss_validate.validate_geometry_dict), the peak-pair -> k math,
the group-delay -> Qe math, the exponential fit, calib JSON round-trip,
and the realization.CALIB patching hook.
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from filterlib import calibrate_couplings as cc
from filterlib import hfss_validate as hv
from filterlib import realization


# ---------------------------------------------------------------------------
# Probe geometry validity (pinned schema)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("orientation", ["magnetic", "mixed", "electric"])
@pytest.mark.parametrize("gap_mm", [0.15, 0.428, 0.60])
def test_two_resonator_probe_passes_pinned_schema(orientation, gap_mm) -> None:
    geom = cc.two_resonator_probe(gap_mm, orientation)
    validated = hv.validate_geometry_dict(copy.deepcopy(geom))
    assert validated["schema"] == "metaclaw.filter-geometry/1.0"
    edges = [p["edge"] for p in geom["ports"]]
    assert edges == ["west", "east"]


@pytest.mark.parametrize("orientation", ["magnetic", "mixed", "electric"])
def test_probe_feed_gap_is_fixed_across_resonator_gap_sweep(orientation) -> None:
    observed = []
    for gap in (0.15, 0.25, 0.50):
        geom = cc.two_resonator_probe(gap, orientation)
        probe = geom["meta"]["probe"]
        observed.append(probe["probe_gap_mm"])
        assert probe["probe_gap_mm"] == pytest.approx(cc.PROBE_FEED_GAP_MM)
    assert observed == pytest.approx([cc.PROBE_FEED_GAP_MM] * 3)


@pytest.mark.parametrize("gap", [0.0, -0.1, float("nan"), float("inf")])
def test_probe_feed_gap_rejects_nonpositive_or_nonfinite_gap(gap) -> None:
    with pytest.raises(ValueError, match="finite positive"):
        cc.probe_feed_gap_mm(gap)


def test_probe_resonator_matches_realization_sizing() -> None:
    """Probe resonators must use the exact sizing chain realization uses."""
    sub = dict(realization.DEFAULT_SUBSTRATE)
    f0 = 2.44e9
    dims = cc.resonator_dims(f0, sub)
    w = realization.microstrip_synth_width(50.0, sub["er"], sub["h_mm"])
    lam = realization.guided_wavelength_mm(f0, w, sub["er"], sub["h_mm"])
    assert dims["w_mm"] == pytest.approx(w)
    assert dims["strip_length_mm"] == pytest.approx(lam / 2.0)
    assert dims["side_mm"] == pytest.approx(w + (lam / 2.0 + 0.5) / 4.0)
    # Flagship cross-check: 50-ohm width on RO4350B is ~1.0734 mm (the
    # flagship geometry's port width).
    assert dims["w_mm"] == pytest.approx(1.073358, abs=5e-4)


def test_two_resonator_probe_gap_is_geometric() -> None:
    """The edge-to-edge distance between the two resonators equals gap_mm."""
    gap = 0.25
    # magnetic: vertical stack -> min y of res_b minus max y of res_a
    geom = cc.two_resonator_probe(gap, "magnetic")
    shapes = {s["id"]: np.asarray(s["points_mm"], float) for s in geom["shapes"]}
    assert shapes["res_b"][:, 1].min() - shapes["res_a"][:, 1].max() == pytest.approx(gap, abs=1e-6)
    # electric/mixed: horizontal -> min x of res_b minus max x of res_a
    for orient in ("mixed", "electric"):
        geom = cc.two_resonator_probe(gap, orient)
        shapes = {s["id"]: np.asarray(s["points_mm"], float) for s in geom["shapes"]}
        assert shapes["res_b"][:, 0].min() - shapes["res_a"][:, 0].max() == pytest.approx(gap, abs=1e-6)


def test_two_resonator_probe_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="orientation"):
        cc.two_resonator_probe(0.2, "diagonal")
    with pytest.raises(ValueError, match="gap_mm"):
        cc.two_resonator_probe(-0.1, "magnetic")


def test_qe_probe_passes_pinned_schema_and_taps_directly() -> None:
    geom = cc.qe_probe(cc.FLAGSHIP_TAP_MM)
    hv.validate_geometry_dict(copy.deepcopy(geom))
    shapes = {s["id"]: np.asarray(s["points_mm"], float) for s in geom["shapes"]}
    # direct tap: feed_in right edge touches the resonator west edge
    assert shapes["feed_in"][:, 0].max() == pytest.approx(shapes["res1"][:, 0].min(), abs=1e-9)
    # monitor line detached by the documented gap
    assert shapes["feed_out"][:, 0].min() - shapes["res1"][:, 0].max() == pytest.approx(
        cc.QE_MONITOR_GAP_MM, abs=1e-6)
    # tap sits on the upper half of the west side (flagship res1 convention)
    y_tap = geom["ports"][0]["y_mm"]
    res_y0, res_y1 = shapes["res1"][:, 1].min(), shapes["res1"][:, 1].max()
    assert y_tap == pytest.approx(res_y1 - cc.FLAGSHIP_TAP_MM, abs=1e-6)
    assert y_tap > (res_y0 + res_y1) / 2.0


def test_qe_probe_rejects_off_side_tap() -> None:
    with pytest.raises(ValueError, match="tap_mm"):
        cc.qe_probe(0.0)
    with pytest.raises(ValueError, match="tapped side"):
        cc.qe_probe(1e6)


# ---------------------------------------------------------------------------
# Peak-pair -> k math on synthetic two-peak data
# ---------------------------------------------------------------------------

def _lorentzian_pair_db(f, f1, f2, q=800.0, ripple=0.0):
    """|S21| in dB of two high-Q resonances plus optional slow ripple."""
    def lor(f0):
        return 1.0 / (1.0 + (2.0 * q * (f - f0) / f0) ** 2)
    mag = 1e-4 + lor(f1) + lor(f2)
    db = 10.0 * np.log10(mag)
    if ripple:
        db = db + ripple * np.sin(2.0 * np.pi * (f - f[0]) / (f[-1] - f[0]) * 6.0)
    return db


def test_k_from_peak_pair_formula() -> None:
    f1, f2 = 2.36e9, 2.52e9
    k = cc.k_from_peak_pair(f1, f2)
    assert k == pytest.approx((f2**2 - f1**2) / (f2**2 + f1**2))
    # order-independent, positive
    assert cc.k_from_peak_pair(f2, f1) == pytest.approx(k)
    with pytest.raises(ValueError):
        cc.k_from_peak_pair(-1.0, 2.0e9)


def test_find_peak_pair_recovers_synthetic_peaks_with_ripple() -> None:
    f = np.linspace(0.85 * 2.44e9, 1.15 * 2.44e9, 801)
    f1_true, f2_true = 2.36e9, 2.52e9
    s21_db = _lorentzian_pair_db(f, f1_true, f2_true, ripple=0.4)
    peaks = cc.find_peak_pair(f, s21_db)
    df = f[1] - f[0]
    assert peaks["f1_hz"] == pytest.approx(f1_true, abs=df)
    assert peaks["f2_hz"] == pytest.approx(f2_true, abs=df)
    k = cc.k_from_peak_pair(peaks["f1_hz"], peaks["f2_hz"])
    k_true = (f2_true**2 - f1_true**2) / (f2_true**2 + f1_true**2)
    assert k == pytest.approx(k_true, rel=0.02)


def test_find_peak_pair_raises_on_single_peak() -> None:
    f = np.linspace(2.0e9, 2.9e9, 801)
    s21_db = _lorentzian_pair_db(f, 2.44e9, 2.44e9)  # merged modes
    with pytest.raises(ValueError, match="two"):
        cc.find_peak_pair(f, s21_db)


# ---------------------------------------------------------------------------
# Qe from S11 group delay on synthetic data
# ---------------------------------------------------------------------------

def test_qe_from_group_delay_recovers_known_qe() -> None:
    """Lossless singly loaded resonator: S11 = exp(-2j*atan(2*Qe*df/f0))
    has tau_max = 4*Qe/omega0 exactly at resonance."""
    qe_true, f0 = 11.73, 2.44e9
    f = np.linspace(0.85 * f0, 1.15 * f0, 801)
    delta = (f - f0) / f0
    phase = -2.0 * np.arctan(2.0 * qe_true * delta)
    s11 = np.exp(1j * phase)
    out = cc.qe_from_s11_group_delay(f, s11.real, s11.imag, smooth_window=5)
    assert out["qe"] == pytest.approx(qe_true, rel=0.02)
    assert out["f_res_hz"] == pytest.approx(f0, rel=0.005)


def test_qe_from_group_delay_rejects_flat_response() -> None:
    f = np.linspace(2.0e9, 2.9e9, 101)
    s11 = np.full_like(f, 0.99)  # no phase motion -> no resonance
    with pytest.raises(ValueError, match="no resonance|positive"):
        cc.qe_from_s11_group_delay(f, s11, np.zeros_like(f))


# ---------------------------------------------------------------------------
# Exponential fit on synthetic noisy data
# ---------------------------------------------------------------------------

def test_fit_k_exponential_recovers_constants_with_noise() -> None:
    rng = np.random.default_rng(42)
    k0_true, alpha_true, h = 0.19, 2.1, 0.508
    gaps = np.array([0.15, 0.181, 0.25, 0.35, 0.50])
    ks = k0_true * np.exp(-alpha_true * gaps / h)
    ks_noisy = ks * np.exp(rng.normal(0.0, 0.01, gaps.size))
    fit = cc.fit_k_exponential(gaps, ks_noisy, h)
    assert fit["k0"] == pytest.approx(k0_true, rel=0.05)
    assert fit["alpha"] == pytest.approx(alpha_true, rel=0.05)
    assert fit["r2"] > 0.99
    assert len(fit["residuals"]) == gaps.size
    for r in fit["residuals"]:
        assert r["ratio"] == pytest.approx(1.0, abs=0.05)


def test_fit_k_exponential_exact_data_r2_is_one() -> None:
    h = 0.508
    gaps = [0.2, 0.3, 0.5]
    ks = [0.1 * math.exp(-1.5 * g / h) for g in gaps]
    fit = cc.fit_k_exponential(gaps, ks, h)
    assert fit["r2"] == pytest.approx(1.0, abs=1e-12)
    assert fit["k0"] == pytest.approx(0.1)
    assert fit["alpha"] == pytest.approx(1.5)


def test_assess_k_fit_accepts_only_high_quality_monotone_data() -> None:
    h = 0.508
    gaps = [0.15, 0.25, 0.35, 0.50]
    ks = [0.2 * math.exp(-1.9 * gap / h) for gap in gaps]
    assessment = cc.assess_k_fit(gaps, ks, h)
    assert assessment["accepted"] is True
    assert assessment["strictly_decreasing"] is True
    assert assessment["r2"] == pytest.approx(1.0)
    assert assessment["max_relative_residual"] == pytest.approx(0.0, abs=1e-12)


def test_assess_k_fit_rejects_nonmonotone_measurements_even_with_good_r2() -> None:
    assessment = cc.assess_k_fit(
        [0.15, 0.181, 0.25],
        [0.220, 0.221, 0.120],
        0.508,
    )
    assert assessment["r2"] > 0.90
    assert assessment["accepted"] is False
    assert assessment["strictly_decreasing"] is False
    assert any("not strictly decreasing" in reason for reason in assessment["rejection_reasons"])


def test_assess_k_fit_rejects_large_point_residual() -> None:
    h = 0.508
    gaps = [0.15, 0.25, 0.35, 0.50]
    ks = np.array([0.2 * math.exp(-1.9 * gap / h) for gap in gaps])
    ks[1] *= 0.80
    assessment = cc.assess_k_fit(gaps, ks, h)
    assert assessment["accepted"] is False
    assert assessment["max_relative_residual"] > cc.MAX_CALIBRATION_RELATIVE_RESIDUAL


def test_fit_k_exponential_requires_three_points() -> None:
    with pytest.raises(ValueError, match=">= 3"):
        cc.fit_k_exponential([0.2, 0.3], [0.05, 0.03], 0.508)
    with pytest.raises(ValueError, match="> 0"):
        cc.fit_k_exponential([0.2, 0.3, 0.4], [0.05, -0.03, 0.02], 0.508)
    with pytest.raises(ValueError, match="h_mm"):
        cc.fit_k_exponential([0.2, 0.3, 0.4], [0.05, 0.03, 0.02], 0.0)
    with pytest.raises(ValueError, match="monotonically decaying"):
        cc.fit_k_exponential([0.2, 0.3, 0.4], [0.02, 0.03, 0.05], 0.508)


# ---------------------------------------------------------------------------
# calib JSON round-trip + apply_calibration patching
# ---------------------------------------------------------------------------

def _sample_calib() -> dict:
    return {
        "magnetic": {
            "k0": 0.201, "alpha": 1.85, "r2": 0.998,
            "points": [{"gap_mm": 0.181, "k_extracted": 0.104,
                        "f1": 2.31e9, "f2": 2.56e9}],
        },
        "electric": {
            "k0": 0.31, "alpha": 3.1, "r2": 0.995,
            "points": [{"gap_mm": 0.428, "k_extracted": 0.017,
                        "f1": 2.42e9, "f2": 2.462e9}],
        },
        "qe": {"tap_mm": 0.8058, "qe_extracted": 12.4},
        "provenance": {"date": "2026-08-15", "hfss_version": "2024.2",
                       "substrate": dict(realization.DEFAULT_SUBSTRATE),
                       "resonator_dims": {"side_mm": 10.46}},
    }


def test_calib_json_roundtrip(tmp_path) -> None:
    calib = _sample_calib()
    path = tmp_path / "calib_hfss.json"
    path.write_text(json.dumps(calib, indent=2), encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == calib
    assert loaded["magnetic"]["points"][0]["f1"] == pytest.approx(2.31e9)


def test_apply_calibration_patches_and_returns_old() -> None:
    calib = _sample_calib()
    snapshot = {k: dict(v) for k, v in realization.CALIB.items()}
    try:
        old = cc.apply_calibration(calib)
        assert old == snapshot
        assert realization.CALIB["magnetic"]["k0"] == pytest.approx(0.201)
        assert realization.CALIB["magnetic"]["alpha"] == pytest.approx(1.85)
        assert realization.CALIB["electric"]["k0"] == pytest.approx(0.31)
        # unprobed orientation untouched
        assert realization.CALIB["mixed"] == snapshot["mixed"]
        # the patched model is live in coupling_vs_gap
        k = realization.coupling_vs_gap(0.2, "magnetic", None)
        assert k == pytest.approx(0.201 * math.exp(-1.85 * 0.2 / 0.508))
        # restoring via apply_calibration(old) round-trips
        cc.apply_calibration(old)
        assert realization.CALIB == snapshot
    finally:
        for name, vals in snapshot.items():
            realization.CALIB[name].update(vals)


def test_apply_calibration_rejects_invalid_values() -> None:
    snapshot = {k: dict(v) for k, v in realization.CALIB.items()}
    try:
        with pytest.raises(ValueError, match="invalid"):
            cc.apply_calibration({"magnetic": {"k0": -1.0, "alpha": 2.0}})
        with pytest.raises(ValueError, match="invalid"):
            cc.apply_calibration({"magnetic": {"k0": 0.2, "alpha": 0.0}})
    finally:
        for name, vals in snapshot.items():
            realization.CALIB[name].update(vals)


def test_apply_calibration_ignores_entries_without_fit() -> None:
    snapshot = {k: dict(v) for k, v in realization.CALIB.items()}
    try:
        old = cc.apply_calibration({
            "magnetic": {"points": [], "fit_skipped": "only 2 good points"},
            "qe": {"tap_mm": 0.8, "qe_extracted": 12.0},
        })
        assert old == snapshot
        assert realization.CALIB == snapshot
    finally:
        for name, vals in snapshot.items():
            realization.CALIB[name].update(vals)


def test_campaign_sweep_is_wide_enough_for_strong_split_modes() -> None:
    """The original ±15% sweep missed the lower live magnetic mode."""
    assert cc.SWEEP_SPAN >= 0.25
    assert (1.0 - cc.SWEEP_SPAN) * cc.DEFAULT_F0_HZ < 2.063e9


def test_complete_flagship_orientation_cli_and_validation(tmp_path) -> None:
    args = cc.parse_args([
        "--run",
        "--mainline-orientations",
        "magnetic",
        "mixed",
    ])
    assert args.mainline_orientations == ["magnetic", "mixed"]

    with pytest.raises(ValueError, match="unsupported values"):
        cc.run_campaign(
            out_root=tmp_path,
            mainline_orientations=("magnetic", "diagonal"),
            skip_qe=True,
        )


def test_cli_fails_when_campaign_completed_but_promotion_was_rejected(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(
        cc,
        "run_campaign",
        lambda **kwargs: {
            "campaign_acceptance": {
                "passed": False,
                "required_orientations": ["electric", "magnetic", "mixed"],
                "accepted_orientations": ["electric", "mixed"],
                "missing_or_rejected_orientations": ["magnetic"],
                "qe_required": True,
                "qe_accepted": True,
            }
        },
    )
    assert cc.main(["--run", "--out-root", str(tmp_path)]) == 1


def test_cli_succeeds_only_on_explicit_campaign_acceptance(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(
        cc,
        "run_campaign",
        lambda **kwargs: {
            "campaign_acceptance": {
                "passed": True,
                "required_orientations": ["electric", "magnetic"],
                "accepted_orientations": ["electric", "magnetic"],
                "missing_or_rejected_orientations": [],
                "qe_required": True,
                "qe_accepted": True,
            }
        },
    )
    assert cc.main(["--run", "--out-root", str(tmp_path)]) == 0
