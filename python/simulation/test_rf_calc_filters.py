"""Tests for filter_synthesis bandpass/bandstop completion and ladder_abcd_sparams.

Regression expectations for the Butterworth lowpass were snapshotted from the
pre-edit rf_calc.py on 2026-08-15 (before bandpass/bandstop support was added)
and hardcoded below.
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

from rf_calc import filter_synthesis, ladder_abcd_sparams, calculate

F0_HZ = 1e9
FBW = 0.1  # 10% fractional bandwidth


def _db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-30))


def _cheby_bandpass():
    """3rd-order 0.1 dB-ripple Chebyshev bandpass at 1 GHz, 10% FBW."""
    return filter_synthesis("bandpass", "chebyshev", order=3, freq_ghz=1.0,
                            z0=50.0, ripple_db=0.1, bw_ghz=0.1)


def _band_edges(f0_hz, fbw):
    """Exact band edges of the lowpass->bandpass mapping (w' = +/-1)."""
    root = math.sqrt(1.0 + fbw**2 / 4.0)
    return f0_hz * (root - fbw / 2.0), f0_hz * (root + fbw / 2.0)


# ------------------------------------------------------------------
# Bandpass synthesis
# ------------------------------------------------------------------

def test_bandpass_emits_components():
    r = _cheby_bandpass()
    assert "error" not in r, f"Unexpected error: {r}"
    comps = r["components"]
    assert len(comps) == 3, f"Expected 3 resonators, got {comps}"
    assert [c["type"] for c in comps] == ["shunt_parallel_lc", "series_lc", "shunt_parallel_lc"]
    for c in comps:
        assert c["value_nH"] > 0 and c["value_pF"] > 0
        # every L-C resonator must tune to f0
        f_res = 1.0 / (2 * math.pi * math.sqrt(c["value_nH"] * 1e-9 * c["value_pF"] * 1e-12))
        assert abs(f_res - F0_HZ) / F0_HZ < 1e-3, f"{c} resonates at {f_res/1e9:.4f} GHz"
    assert r["bw_ghz"] == 0.1
    assert abs(r["fbw"] - FBW) < 1e-9


def test_bandpass_s21_near_zero_db_at_center():
    r = _cheby_bandpass()
    s = ladder_abcd_sparams(r["components"], np.array([F0_HZ]))
    s21_db = _db(s["S21"])[0]
    assert s21_db > -0.2, f"|S21(f0)| = {s21_db:.3f} dB, expected > -0.2 dB"


def test_bandpass_rejection_at_0p8_f0():
    r = _cheby_bandpass()
    s = ladder_abcd_sparams(r["components"], np.array([0.8 * F0_HZ]))
    s21_db = _db(s["S21"])[0]
    assert s21_db < -20.0, f"|S21(0.8*f0)| = {s21_db:.2f} dB, expected < -20 dB"


def test_bandpass_ripple_bounded_in_band():
    r = _cheby_bandpass()
    f1, f2 = _band_edges(F0_HZ, FBW)
    f = np.linspace(f1 * 1.001, f2 * 0.999, 301)
    s = ladder_abcd_sparams(r["components"], f)
    s21_db = _db(s["S21"])
    # equal-ripple: in-band insertion loss bounded by the 0.1 dB ripple
    # (small margin for the 4-decimal component rounding)
    assert s21_db.min() >= -0.15, f"worst in-band IL {s21_db.min():.4f} dB exceeds ripple bound"
    assert s21_db.max() <= 0.01, f"|S21| above 0 dB: {s21_db.max():.6f} (non-passive?)"
    # S11 dip depth per 0.1 dB ripple: |S11|^2 <= 1 - 10^(-0.01) -> <= -16.42 dB
    s11_db = _db(s["S11"])
    assert s11_db.max() <= -16.0, f"in-band |S11| max {s11_db.max():.2f} dB, expected <= -16 dB"
    # lossless two-port: energy conservation
    total = np.abs(s["S11"])**2 + np.abs(s["S21"])**2
    assert np.max(np.abs(total - 1.0)) < 1e-6


# ------------------------------------------------------------------
# Butterworth lowpass regression (snapshot of pre-edit output)
# ------------------------------------------------------------------

def test_lowpass_butterworth_regression_n3():
    r = filter_synthesis("lowpass", "butterworth", 3, 1.0, 50.0)
    comps = r["components"]
    assert r["g_values"] == [1.0, 1.0, 2.0, 1.0, 1.0]
    assert comps[0]["type"] == "shunt_capacitor" and comps[0]["value_pF"] == 3.1831
    assert comps[1]["type"] == "series_inductor" and comps[1]["value_nH"] == 15.9155
    assert comps[2]["type"] == "shunt_capacitor" and comps[2]["value_pF"] == 3.1831
    assert [c["element"] for c in comps] == ["C1", "L1", "C2"]


def test_lowpass_butterworth_regression_n5():
    r = filter_synthesis("lowpass", "butterworth", 5, 2.4, 50.0)
    vals = [(c["type"], c.get("value_pF", c.get("value_nH"))) for c in r["components"]]
    assert vals == [
        ("shunt_capacitor", 0.8197),
        ("series_inductor", 5.365),
        ("shunt_capacitor", 2.6526),
        ("series_inductor", 5.365),
        ("shunt_capacitor", 0.8197),
    ]


def test_lowpass_ladder_response_sanity():
    r = filter_synthesis("lowpass", "butterworth", 3, 1.0, 50.0)
    f = np.array([0.1e9, 1.0e9, 3.0e9])
    s = ladder_abcd_sparams(r["components"], f)
    s21_db = _db(s["S21"])
    assert s21_db[0] > -0.05                      # deep passband: ~0 dB
    assert abs(s21_db[1] - (-3.0103)) < 0.1       # Butterworth cutoff: -3 dB
    assert s21_db[2] < -25.0                      # N=3 at 3*fc: ~-28.6 dB


# ------------------------------------------------------------------
# Bandstop
# ------------------------------------------------------------------

def test_bandstop_notch_depth_and_passband():
    r = filter_synthesis("bandstop", "butterworth", 3, 1.0, 50.0, bw_ghz=0.1)
    assert "error" not in r, f"Unexpected error: {r}"
    comps = r["components"]
    assert [c["type"] for c in comps] == ["shunt_series_lc", "series_parallel_lc", "shunt_series_lc"]
    s = ladder_abcd_sparams(comps, np.array([0.7 * F0_HZ, F0_HZ, 1.4 * F0_HZ]))
    s21_db = _db(s["S21"])
    assert s21_db[1] < -30.0, f"|S21(f0)| = {s21_db[1]:.2f} dB, expected < -30 dB notch"
    assert s21_db[0] > -0.5 and s21_db[2] > -0.5, f"passband recovery failed: {s21_db}"


# ------------------------------------------------------------------
# Validation / error paths
# ------------------------------------------------------------------

def test_band_filters_require_bw_ghz():
    for ftype in ("bandpass", "bandstop"):
        assert "error" in filter_synthesis(ftype, "chebyshev", 3, 1.0, bw_ghz=None)
        assert "error" in filter_synthesis(ftype, "butterworth", 3, 1.0, bw_ghz=0.0)
        assert "error" in filter_synthesis(ftype, "butterworth", 3, 1.0, bw_ghz=-0.1)
        assert "error" in filter_synthesis(ftype, "butterworth", 3, 1.0, bw_ghz=float("nan"))
        assert "error" in filter_synthesis(ftype, "butterworth", 3, 1.0, bw_ghz=2.5)  # >= 2*f0


def test_unknown_filter_type_errors():
    assert "error" in filter_synthesis("allpass", "butterworth", 3, 1.0)


def _expect_value_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{fn} did not raise ValueError")


def test_ladder_rejects_bad_input():
    _expect_value_error(lambda: ladder_abcd_sparams(
        [{"element": "X1", "type": "gyrator"}], np.array([1e9])))
    _expect_value_error(lambda: ladder_abcd_sparams(
        [{"element": "L1", "type": "series_inductor"}], np.array([1e9])))
    lp = filter_synthesis("lowpass", "butterworth", 3, 1.0)
    _expect_value_error(lambda: ladder_abcd_sparams(
        lp["components"], np.array([0.0, 1e9])))


# ------------------------------------------------------------------
# Natural-language routing
# ------------------------------------------------------------------

def _interpreted_filter(monkeypatch, parameters):
    import json
    from simulation import rf_calculator_interpreter as interpreter
    original = interpreter.interpret_calculation
    model_reply = json.dumps({'calculator': 'filter_synthesis', 'params': parameters, 'questions': []})
    monkeypatch.setattr(interpreter, 'interpret_calculation', lambda query: original(query, caller=lambda *_: model_reply))


def test_calculate_routes_bandpass_with_bandwidth(monkeypatch):
    _interpreted_filter(monkeypatch, {'filter_type':'bandpass','response':'chebyshev','order':3,'freq_ghz':1.0,'bw_ghz':0.1})
    r = calculate("3rd order chebyshev bandpass filter at 1 ghz with 100 mhz bandwidth")
    assert r.get("filter_type") == "bandpass"
    assert r.get("response") == "chebyshev"
    assert r.get("order") == 3
    assert r.get("freq_ghz") == 1.0
    assert abs(r.get("bw_ghz") - 0.1) < 1e-9
    assert r["components"], "bandpass routing returned no components"


def test_calculate_routes_bandstop_notch(monkeypatch):
    _interpreted_filter(monkeypatch, {'filter_type':'bandstop','response':'butterworth','order':3,'freq_ghz':2.4,'bw_ghz':0.24})
    r = calculate("design a third-order Butterworth notch filter at 2.4 GHz with 240 MHz bandwidth")
    assert r.get("filter_type") == "bandstop"
    assert r.get("freq_ghz") == 2.4
    assert abs(r.get("bw_ghz") - 0.24) < 1e-9 
    assert r["components"]


def test_calculate_lowpass_routing_unchanged(monkeypatch):
    _interpreted_filter(monkeypatch, {'filter_type':'lowpass','response':'butterworth','order':3,'freq_ghz':2.4})
    r = calculate("3rd order butterworth lowpass at 2.4 GHz")
    assert r.get("filter_type") == "lowpass"
    assert r.get("order") == 3
    assert r.get("freq_ghz") == 2.4
    assert len(r["components"]) == 3


if __name__ == "__main__":
    fns = [v for k, v in list(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {fn.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
