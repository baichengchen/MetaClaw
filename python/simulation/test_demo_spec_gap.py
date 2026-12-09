"""Tests for the spec-gap demonstration helpers (Act 1 of the superiority demo)."""

from __future__ import annotations

import numpy as np
import pytest

from demo_spec_gap import dip_features, meets_s_spec, ml_estimate_fill, NOISE_VAR


def test_dip_features_finds_synthetic_dip():
    freq = np.linspace(55e9, 70e9, 151)
    s11_db = -3.0 - 17.0 * np.exp(-((freq - 62e9) ** 2) / (2 * (0.4e9) ** 2))
    feats = dip_features(s11_db, freq)
    assert abs(feats["dip_freq_hz"] - 62e9) < 0.15e9
    assert abs(feats["dip_depth_db"] - 20.0) < 0.5


def test_meets_s_spec_accepts_and_rejects():
    good = {"dip_freq_hz": 60.1e9, "dip_depth_db": 14.0}
    shallow = {"dip_freq_hz": 60.1e9, "dip_depth_db": 6.0}
    detuned = {"dip_freq_hz": 63.0e9, "dip_depth_db": 20.0}
    spec = {"dip_freq_hz": 60e9, "freq_tol_hz": 1e9, "min_depth_db": 10.0}
    assert meets_s_spec(good, spec) is True
    assert meets_s_spec(shallow, spec) is False
    assert meets_s_spec(detuned, spec) is False


def test_ml_estimate_recovers_truth_from_noiseless_data():
    """With zero noise the ML estimate must recover the true fill permittivity."""
    design = {
        "front_layers": [(9.8, 0.0001, 0.3e-3)],
        "back_layers": [(9.8, 0.0001, 0.3e-3)],
    }
    freq = np.linspace(55e9, 70e9, 151)
    from capsule_layered_model import capsule_stack

    true_epsr = 3.2
    s11, s21 = capsule_stack(design, fill_epsr=true_epsr, fill_tand=0.02, freq_hz=freq)
    measurement = np.concatenate([s11, s21])
    est = ml_estimate_fill(design, measurement, freq, fill_tand=0.02)
    assert abs(est - true_epsr) < 1e-4
