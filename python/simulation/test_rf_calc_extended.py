"""Tests for new RF calculators added in CLA-1."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rf_calc import (array_factor, beam_pattern_cut, shannon_capacity,
                      doppler_shift, ris_phase_profile, itu_indoor_path_loss,
                      two_ray_path_loss, thermal_noise_sensitivity,
                      fmcw_range_resolution, fmcw_velocity_resolution)


def test_shannon_capacity():
    r = shannon_capacity(1e6, 10)  # 1 MHz, 10 dB SNR
    assert 3.0e6 < r["capacity_bps"] < 3.6e6, f"Expected ~3.46 Mbps, got {r}"
    r2 = shannon_capacity(20e6, 20)  # 20 MHz, 20 dB SNR
    assert r2["capacity_bps"] > 100e6


def test_doppler():
    r = doppler_shift(10.0, 30.0, 0)  # 10 GHz, 30 m/s, head-on
    expected = 10e9 * 30 / 3e8  # ~1000 Hz
    assert abs(r["doppler_hz"] - expected) < 5, f"Got {r}"
    # zero velocity
    r0 = doppler_shift(77.0, 0.0)
    assert r0["doppler_hz"] == 0.0


def test_fmcw_range_resolution():
    r = fmcw_range_resolution(1.0)  # 1 GHz BW -> 0.15 m
    assert abs(r["range_resolution_m"] - 0.15) < 0.01, f"Got {r}"
    r2 = fmcw_range_resolution(4.0)  # 4 GHz BW -> 0.0375 m
    assert abs(r2["range_resolution_m"] - 0.0375) < 0.001


def test_fmcw_velocity_resolution():
    r = fmcw_velocity_resolution(77.0, 100.0, 128)  # 77 GHz, 100us, 128 chirps
    assert r["velocity_resolution_mps"] > 0
    assert r["max_unambiguous_velocity_mps"] > r["velocity_resolution_mps"]


def test_array_factor():
    r = array_factor(8, 0.5, 0.0, 0.0)
    assert r["AF_dB"] > 17  # 8 elements -> ~18 dB


def test_beam_pattern_cut():
    r = beam_pattern_cut(16, 0.5, 0.0)
    assert "angles_deg" in r and "AF_dB" in r
    assert len(r["angles_deg"]) == len(r["AF_dB"])
    # broadside max should be near 0 deg
    max_idx = r["AF_dB"].index(max(r["AF_dB"]))
    assert abs(r["angles_deg"][max_idx]) <= 5


def test_ris_phase_profile():
    r = ris_phase_profile(4, 4, 0.5, 0, 0, 30, 0)  # steer to 30 deg
    assert "element_indices" in r
    assert len(r["element_indices"]) == 16
    # check phases are in valid range
    for el in r["element_indices"]:
        assert -360 <= el["phase_deg"] <= 360


def test_itu_indoor():
    r = itu_indoor_path_loss(2.4, 10.0, model="office")
    assert 50 < r["path_loss_db"] < 100
    r2 = itu_indoor_path_loss(60.0, 5.0, model="office")
    assert r2["path_loss_db"] > r["path_loss_db"]  # higher freq = more loss


def test_two_ray():
    r = two_ray_path_loss(2.4, 100.0, 2.0, 1.5)
    assert "path_loss_db" in r
    assert r["path_loss_db"] > 0


def test_thermal_sensitivity():
    r = thermal_noise_sensitivity(1e6, 5, 10)  # 1 MHz BW, 5dB NF, 10dB SNR
    assert r["min_signal_dbm"] < -90  # should be around -99 dBm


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
