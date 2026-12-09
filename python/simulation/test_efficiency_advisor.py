"""Tests for the efficiency advisor module.

Run: python -m pytest test_efficiency_advisor.py -v
  or: python test_efficiency_advisor.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure imports resolve
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.efficiency_advisor import recommend, ENGINE_PROFILES


def test_basic_structure():
    """Recommend returns all expected keys."""
    r = recommend("millimirror", {}, ["tmm", "hfss"])
    assert "strategy" in r
    assert "complexity" in r
    assert "prior" in r
    assert "residual_bits" in r
    assert "reasoning" in r
    assert "dual_analysis" in r
    assert "summary" in r
    print("[PASS] basic_structure")


def test_h_increases_with_frequency():
    """Higher frequency → higher design complexity."""
    h_vals = []
    for freq in [5.5, 24, 60, 160]:
        r = recommend("millimirror", {"frequency_ghz": freq}, ["tmm", "hfss"])
        h_vals.append(r["complexity"]["H"])
    for i in range(len(h_vals) - 1):
        assert h_vals[i] <= h_vals[i + 1], f"H should increase: {h_vals}"
    print(f"[PASS] h_increases_with_frequency: {h_vals}")


def test_v_bounded_by_h():
    """Prior value V should never exceed H."""
    for sk in ["millimirror", "rflens", "pmsat", "automs"]:
        r = recommend(sk, {}, ["tmm", "hfss"])
        assert r["prior"]["V"] <= r["complexity"]["H"], f"V > H for {sk}"
    print("[PASS] v_bounded_by_h")


def test_residual_positive():
    """Residual bits should always be positive."""
    for sk in ["millimirror", "rflens", "unknown_skill"]:
        r = recommend(sk, {}, ["tmm", "hfss"])
        assert r["residual_bits"] > 0, f"residual <= 0 for {sk}"
    print("[PASS] residual_positive")


def test_multi_fidelity_cheaper_than_hfss_only():
    """Multi-fidelity should cost fewer tokens than HFSS-only for non-trivial tasks."""
    for sk in ["millimirror", "rflens", "pmsat"]:
        r_mf = recommend(sk, {}, ["tmm", "openems", "hfss"])
        r_hf = recommend(sk, {}, ["hfss"])
        assert r_mf["dual_analysis"]["total_tokens"] <= r_hf["dual_analysis"]["total_tokens"], \
            f"MF not cheaper for {sk}: {r_mf['dual_analysis']['total_tokens']} > {r_hf['dual_analysis']['total_tokens']}"
    print("[PASS] multi_fidelity_cheaper_than_hfss_only")


def test_strategy_ordered_by_cost():
    """Strategy phases should go from cheap to expensive engines."""
    r = recommend("millimirror", {}, ["tmm", "openems", "hfss"])
    costs = [ENGINE_PROFILES[s["engine"]]["token_cost"] for s in r["strategy"]]
    for i in range(len(costs) - 1):
        assert costs[i] <= costs[i + 1], f"Strategy not ordered by cost: {costs}"
    print(f"[PASS] strategy_ordered_by_cost: {[s['engine'] for s in r['strategy']]}")


def test_tmm_only_for_trivial():
    """TMM-only skill (metabioliq) should not escalate to HFSS."""
    r = recommend("metabioliq_60ghz", {}, ["tmm", "hfss"])
    engines = [s["engine"] for s in r["strategy"]]
    assert "hfss" not in engines, f"HFSS allocated for trivial task: {engines}"
    print(f"[PASS] tmm_only_for_trivial: {engines}")


def test_reasoning_profiles():
    """Reasoning recommendations should include fine-tuned model analysis."""
    r = recommend("millimirror", {}, ["tmm", "openems", "hfss"])
    for phase in r["reasoning"]["phases"]:
        # Each phase should have token-optimal and time-optimal picks
        assert "token_optimal" in phase, f"Missing token_optimal in {phase['phase']}"
        assert "time_optimal" in phase, f"Missing time_optimal in {phase['phase']}"
        assert "all_profiles" in phase, f"Missing all_profiles in {phase['phase']}"
        # Token-optimal should have positive effective rate
        assert phase["token_optimal"]["effective_rate"] > 0
        # Fine-tuned models should appear in the analysis
        profile_models = [p["model"] for p in phase["all_profiles"]]
        has_ft = any("ft" in m for m in profile_models)
        assert has_ft, f"No fine-tuned model in top profiles: {profile_models}"
    print("[PASS] reasoning_profiles")


def test_unknown_skill_still_works():
    """Unknown skill should produce valid recommendations with minimal prior."""
    r = recommend("nonexistent_skill_xyz", {"frequency_ghz": 77}, ["tmm", "hfss"])
    assert r["prior"]["V_template"] == 0.0
    assert r["prior"]["V_paper"] == 0.0
    assert len(r["strategy"]) >= 1
    print(f"[PASS] unknown_skill: H={r['complexity']['H']}, V={r['prior']['V']}")


def test_all_skills():
    """Run advisor on all 15 skills — none should crash."""
    import os
    skills_dir = Path(__file__).resolve().parent / "skills"
    results = {}
    for f in sorted(os.listdir(skills_dir)):
        if not f.endswith(".json"):
            continue
        sk = f[:-5]
        r = recommend(sk, {}, list(ENGINE_PROFILES.keys()))
        results[sk] = {
            "H": r["complexity"]["H"],
            "V": r["prior"]["V"],
            "residual": r["residual_bits"],
            "tokens": r["dual_analysis"]["total_tokens"],
            "strategy": " -> ".join(s["engine"] for s in r["strategy"]),
        }
    print(f"[PASS] all_skills ({len(results)} skills)")
    for sk, info in results.items():
        print(f"  {sk:>20}: H={info['H']:5.1f} V={info['V']:5.1f} res={info['residual']:5.1f} tok={info['tokens']:>10,} | {info['strategy']}")


def test_dual_analysis_consistency():
    """Token and time costs should be consistent with strategy."""
    r = recommend("millimirror", {}, ["tmm", "openems", "hfss"])
    expected_tokens = sum(s["token_cost"] for s in r["strategy"])
    expected_time = sum(s["time_s"] for s in r["strategy"])
    assert r["dual_analysis"]["total_tokens"] == expected_tokens
    assert abs(r["dual_analysis"]["total_time_s"] - expected_time) < 0.1
    print(f"[PASS] dual_analysis_consistency: {expected_tokens} tokens, {expected_time}s")


if __name__ == "__main__":
    tests = [
        test_basic_structure,
        test_h_increases_with_frequency,
        test_v_bounded_by_h,
        test_residual_positive,
        test_multi_fidelity_cheaper_than_hfss_only,
        test_strategy_ordered_by_cost,
        test_tmm_only_for_trivial,
        test_reasoning_profiles,
        test_unknown_skill_still_works,
        test_all_skills,
        test_dual_analysis_consistency,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"[FAIL] {t.__name__}: {e}")
            failed += 1
    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    if failed:
        sys.exit(1)
