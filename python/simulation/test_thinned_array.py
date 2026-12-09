"""Tests for the agent-driven thinned-array synthesizer (thinned_array.py).

Validation strategy: the full (unthinned) uniform circular aperture is a
closed-form reference -- first sidelobe at -17.57 dB, directivity
4*pi*A/lambda^2, HPBW ~ 1.02*lambda/D -- which exercises the whole FFT
pipeline (occupancy grid -> zero-padded FFT -> visible-disk masking ->
main-beam exclusion -> SLL/directivity/HPBW extraction) against theory.
The optimizer tests then check budget, improvement over the random-fill
baseline, determinism, and pattern symmetry.
"""

import math

import numpy as np
import pytest

from thinned_array import (
    FIDELITY_NOTE,
    evaluate_pattern,
    generate_candidate_lattice,
    synthesize,
)


# ---------------------------------------------------------------------------
# FFT pipeline vs closed-form circular-aperture theory
# ---------------------------------------------------------------------------

class TestFullApertureTheory:
    @pytest.fixture(scope="class")
    def full_pattern(self):
        lattice = generate_candidate_lattice(50.0, 0.5, "circular")
        return len(lattice), evaluate_pattern(lattice)

    def test_peak_sll_matches_airy(self, full_pattern):
        """Uniform circular aperture first sidelobe: -17.57 dB (Airy)."""
        _, pat = full_pattern
        assert abs(pat.peak_sll_db - (-17.57)) <= 0.6

    def test_directivity_matches_aperture_formula(self, full_pattern):
        """D = 4*pi*A_eff/lambda^2 with A_eff = N*d^2 for the site lattice."""
        n_sites, pat = full_pattern
        theory_dbi = 10 * math.log10(4 * math.pi * n_sites * 0.25)
        assert abs(pat.directivity_dbi - theory_dbi) <= 1.0

    def test_hpbw_matches_theory(self, full_pattern):
        """HPBW ~ 1.02*lambda/D radians for the uniform circular aperture."""
        _, pat = full_pattern
        theory_deg = math.degrees(1.02 / 50.0)
        assert abs(pat.hpbw_u_deg - theory_deg) <= 0.1 * theory_deg
        assert abs(pat.hpbw_v_deg - theory_deg) <= 0.1 * theory_deg

    def test_peak_equals_element_count(self, full_pattern):
        n_sites, pat = full_pattern
        assert pat.peak_mag == pytest.approx(n_sites, rel=1e-9)


def test_pattern_symmetric_for_unsteered_symmetric_aperture():
    """Symmetric occupancy, no steer -> |AF(u,v)| == |AF(-u,-v)| exactly.

    On the fftshifted even-length grid, index 0 holds the unpaired -Nyquist
    row/column, so the mirror comparison runs over indices 1..N-1.
    """
    lattice = generate_candidate_lattice(20.0, 0.5, "circular")
    pat = evaluate_pattern(lattice)
    core = pat.mag[1:, 1:]
    np.testing.assert_allclose(core, core[::-1, ::-1],
                               atol=1e-6 * pat.peak_mag, rtol=0)


# ---------------------------------------------------------------------------
# Synthesizer behavior
# ---------------------------------------------------------------------------

def test_thinned_result_respects_element_budget():
    spec = {"aperture_diameter_lambda": 16, "n_elements": 300,
            "move_budget": 200, "seed": 3, "n_fft": 2048, "opt_n_fft": 1024,
            "include_full_reference": False}
    res = synthesize(spec)
    assert res.positions_lambda.shape == (300, 2)
    assert res.metrics["n_elements"] == 300
    # every element sits on a candidate site inside the aperture
    r = np.hypot(res.positions_lambda[:, 0], res.positions_lambda[:, 1])
    assert np.all(r <= 8.0 + 1e-9)


def test_element_count_capped_at_candidate_sites_and_logged():
    spec = {"aperture_diameter_lambda": 12, "n_elements": 10 ** 6,
            "move_budget": 50, "seed": 0, "n_fft": 2048,
            "include_full_reference": False}
    res = synthesize(spec)
    n_sites = res.metrics["n_candidate_sites"]
    assert res.positions_lambda.shape == (n_sites, 2)
    assert any(e.get("event") == "capped" for e in res.design_log)
    # full fill -> optimizer cannot swap anything
    assert res.metrics["optimizer"]["stop_reason"] == "skipped"


def test_optimizer_beats_random_fill_baseline_by_1db():
    """Greedy swaps must land >= 1 dB below the random-fill peak SLL."""
    res = synthesize({"aperture_diameter_lambda": 20, "fill_fraction": 0.5,
                      "move_budget": 2500, "seed": 1})
    m = res.metrics
    assert m["peak_sll_db"] <= m["baseline_random"]["peak_sll_db"] - 1.0
    # improvement figure is consistent with the two SLL numbers (each field
    # is independently rounded to 3 decimals, hence the 2e-3 tolerance)
    assert m["sll_improvement_vs_random_db"] == pytest.approx(
        m["baseline_random"]["peak_sll_db"] - m["peak_sll_db"], abs=2e-3)
    # accepted improvements were logged (interpretable loop)
    accepts = [e for e in res.design_log if e.get("event") == "accept"]
    assert len(accepts) == m["optimizer"]["moves_accepted"] > 0
    for entry in accepts[:5]:
        assert entry["ctrl_sll_after_db"] < entry["ctrl_sll_before_db"]


def test_determinism_same_seed_same_positions():
    spec = {"aperture_diameter_lambda": 14, "fill_fraction": 0.5,
            "move_budget": 400, "seed": 7, "n_fft": 2048, "opt_n_fft": 1024,
            "include_full_reference": False}
    r1 = synthesize(dict(spec))
    r2 = synthesize(dict(spec))
    np.testing.assert_array_equal(r1.positions_lambda, r2.positions_lambda)
    assert r1.metrics["peak_sll_db"] == r2.metrics["peak_sll_db"]


def test_fidelity_note_present_in_metrics_and_design_log():
    """Honest framing: array-factor-level scope must be stated everywhere."""
    res = synthesize({"aperture_diameter_lambda": 12, "fill_fraction": 0.5,
                      "move_budget": 60, "seed": 2, "n_fft": 2048,
                      "opt_n_fft": 1024, "include_full_reference": False})
    assert res.metrics["fidelity"] == FIDELITY_NOTE
    assert "mutual coupling" in res.metrics["fidelity"].lower()
    assert any(e.get("event") == "fidelity" and e.get("note") == FIDELITY_NOTE
               for e in res.design_log)


def test_grid_spacing_above_half_lambda_rejected():
    with pytest.raises(ValueError):
        generate_candidate_lattice(10.0, 0.6)
    lattice = generate_candidate_lattice(10.0, 0.5)
    with pytest.raises(ValueError):
        evaluate_pattern(lattice, grid_spacing_lambda=0.6)
