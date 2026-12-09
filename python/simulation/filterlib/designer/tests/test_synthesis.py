"""Electrical seeds against published prototype tables and resonance slopes."""
from dataclasses import replace
import math

import numpy as np
import pytest

from simulation.filterlib.designer.contracts import ContractError, FilterRequirement, SynthesisResult
from simulation.filterlib.designer.synthesis import synthesize


def _band(filter_class="bandpass", fbw=2/58):
    f0 = 5.8e9
    lo = f0*(math.sqrt(4+fbw*fbw)-fbw)/2
    return FilterRequirement(filter_class, lo, lo+fbw*f0, ripple_db=.5)


@pytest.mark.parametrize("topology", ["hairpin_bandpass", "parallel_coupled_bandpass"])
def test_5g8_200mhz_chebyshev_published_table_coupling(topology):
    s = synthesize(_band(), topology, "chebyshev", 3)
    # Matthaei/Pozar 0.5 dB N=3 table rounded to four decimal places.
    np.testing.assert_allclose(s.g_values, [1, 1.5963, 1.0967, 1.5963, 1], atol=5e-5)
    assert s.center_hz == pytest.approx(5.8e9)
    assert s.fractional_bandwidth == pytest.approx(200e6/5.8e9)
    np.testing.assert_allclose(s.couplings, [.02606158492, .02606158492], rtol=4e-5)
    assert s.qe_in == pytest.approx(46.2927, rel=4e-5)
    assert s.qe_out == pytest.approx(46.2927, rel=4e-5)


def test_parallel_inverters_and_quarterwave_sections_from_table():
    s = synthesize(_band(), "parallel_coupled_bandpass", "chebyshev", 3)
    # Independently rounded-table numerical J/Y0 targets.
    expected = [math.sqrt(math.pi*(2/58)/(2*1.5963)),
                math.pi*(2/58)/(2*math.sqrt(1.5963*1.0967))]
    values = s.electrical["sections"]
    np.testing.assert_allclose([v["j_z0"] for v in values],
                               [*expected, expected[1], expected[0]], rtol=4e-5)
    assert len(values) == 4
    for v in values:
        assert v["z0e_ohm"] > v["z0o_ohm"] > 0
        assert v["theta_rad"] == math.pi/2
        assert v["j_siemens"]*50 == pytest.approx(v["j_z0"])
    assert s.electrical["resonator_theta_rad"] == math.pi


def test_hairpin_matrix_signed_adjacency_and_external_load():
    s = synthesize(_band(), "hairpin_bandpass", "chebyshev", 4)
    m = np.asarray(s.electrical["coupling_matrix_normalized"])
    np.testing.assert_allclose(m, m.T)
    assert np.all(m[np.abs(np.subtract.outer(np.arange(4), np.arange(4))) != 1] == 0)
    np.testing.assert_allclose(np.diag(m, 1), np.array(s.couplings)/s.fractional_bandwidth)
    assert s.qe_out == pytest.approx(s.g_values[-2]*s.g_values[-1]/s.fractional_bandwidth)


def test_lowpass_uses_impedance_scaled_pozar_short_line_seed():
    r = FilterRequirement("lowpass", passband_high_hz=2.45e9, ripple_db=.5, port_z0_ohm=75)
    s = synthesize(r, "stepped_impedance_lowpass", "butterworth", 3)
    assert s.cutoff_hz == 2.45e9 and s.center_hz is None
    assert s.electrical["z_high_ohm"] == 180
    assert s.electrical["z_low_ohm"] == 30
    np.testing.assert_allclose([v["theta_rad"] for v in s.electrical["sections"]], [1/2.4, .8, 1/2.4])
    assert any("pi/4" in w for w in s.validity_warnings)
    assert s.ripple_db == 0
    assert "ignores" in " ".join(s.assumptions)


@pytest.mark.parametrize("topology,kind", [("stepped_impedance_lowpass", "lowpass"), ("stub_bandstop", "bandstop")])
def test_even_order_chebyshev_retains_nonunit_termination(topology, kind):
    r = FilterRequirement("lowpass", passband_high_hz=2.45e9, ripple_db=.5) if kind == "lowpass" else _band(kind)
    s = synthesize(r, topology, "chebyshev", 4)
    assert s.electrical["load_transformer_turns_ratio"]**2 == pytest.approx(s.g_values[-1])
    assert any("transformer" in w for w in s.validity_warnings)


def test_one_stub_slope_matches_bandstop_lumped_resonator():
    s = synthesize(_band("bandstop", .05), "stub_bandstop", "butterworth", 1)
    stub = s.electrical["stubs"][0]
    assert stub["z0_ohm"] == pytest.approx(2*50/(math.pi*.05))
    assert stub["termination"] == "open"
    assert stub["theta_rad"] == math.pi/2
    # d Zin/d omega for a quarter-wave open stub = j*pi*Zstub/(2*omega0).
    # Series LC in the dual BS shunt arm: L=Z0/(FBW*g1*omega0).
    slope_stub = math.pi*stub["z0_ohm"]/(2*2*math.pi*s.center_hz)
    slope_lc = 2*50/(.05*2*2*math.pi*s.center_hz)
    assert slope_stub == pytest.approx(slope_lc)
    assert not s.electrical["connecting_lines"]


@pytest.mark.parametrize("topology", ["hairpin_bandpass", "parallel_coupled_bandpass", "stub_bandstop"])
def test_wide_bandwidth_seed_exposes_validity_warning(topology):
    s = synthesize(_band("bandstop" if topology == "stub_bandstop" else "bandpass", .4), topology, "butterworth", 3)
    assert any("20%" in w for w in s.validity_warnings)
    assert s.equations and s.assumptions
    assert SynthesisResult.from_dict(s.to_dict()) == s


@pytest.mark.parametrize("topology,prototype,order", [
    ("unknown", "butterworth", 3), ("hairpin_bandpass", "elliptic", 3),
    ("hairpin_bandpass", "butterworth", 0), ("hairpin_bandpass", "butterworth", True),
    ("hairpin_bandpass", "butterworth", 2.5), ("stub_bandstop", "butterworth", 3),
    ("stepped_impedance_lowpass", "butterworth", 3),
])
def test_unsupported_combinations_reject(topology, prototype, order):
    with pytest.raises(ContractError):
        synthesize(_band(), topology, prototype, order)


def test_zero_ripple_chebyshev_rejects_but_butterworth_ignores_it():
    r = replace(_band(), ripple_db=0)
    with pytest.raises(ContractError, match="ripple_db"):
        synthesize(r, "hairpin_bandpass", "chebyshev", 3)
    assert synthesize(r, "hairpin_bandpass", "butterworth", 3).ripple_db == 0
