"""Independent SciPy/scikit-rf references, physical invariants, and edge gates."""
from dataclasses import replace
import math

import numpy as np
import numpy.typing
import pytest
from scipy import signal
from scipy.optimize import brentq

from simulation.filterlib.designer.analytic import response
from simulation.filterlib.designer.contracts import (
    ContractError, Evaluation, FilterRequirement, Substrate, unpack_s_matrix,
)
from simulation.filterlib.designer.synthesis import synthesize
from simulation.filterlib.designer.networks import group_delay_s


def _synthesis(topology, prototype="chebyshev", order=3, fbw=.034482758620689655):
    if topology == "stepped_impedance_lowpass":
        r = FilterRequirement("lowpass", passband_high_hz=2.45e9, ripple_db=.5,
                              substrate=Substrate("RO4350B", 3.48, .0037, .8e-3))
    else:
        f0 = 5.8e9
        lo = f0*(math.sqrt(4+fbw**2)-fbw)/2
        r = FilterRequirement("bandstop" if topology == "stub_bandstop" else "bandpass",
                              lo, lo+fbw*f0, ripple_db=.5)
    return synthesize(r, topology, prototype, order)


@pytest.mark.parametrize("topology", ["stepped_impedance_lowpass", "parallel_coupled_bandpass", "hairpin_bandpass", "stub_bandstop"])
@pytest.mark.parametrize("prototype", ["butterworth", "chebyshev"])
@pytest.mark.parametrize("order", [1, 2, 3, 6])
def test_every_analytic_network_is_lossless_passive_reciprocal(topology, prototype, order):
    syn = _synthesis(topology, prototype, order)
    fref = syn.center_hz or syn.cutoff_hz
    f = np.unique(np.r_[np.linspace(0, 4*fref, 801), fref])
    ev = response(syn, f, 50)
    s = unpack_s_matrix(ev.s_matrix)
    np.testing.assert_allclose(s @ s.conj().transpose(0, 2, 1),
                               np.broadcast_to(np.eye(2), s.shape), atol=5e-11)
    np.testing.assert_allclose(s[:, 0, 1], s[:, 1, 0], atol=3e-11)
    assert ev.passivity_max_singular_value <= 1+3e-11
    assert ev.reciprocity_observed <= 3e-11
    assert ev.engine == "analytic:filterlib.designer"
    assert (ev.fidelity, ev.badge, ev.status) == ("analytic", "synthesized", "completed")
    assert ev.warnings and "Ideal" in ev.warnings[-1]
    assert Evaluation.from_dict(ev.to_dict()) == ev


@pytest.mark.parametrize("prototype", ["butterworth", "chebyshev"])
@pytest.mark.parametrize("order", [1, 2, 3, 4, 7])
def test_hairpin_coupling_matrix_matches_scipy_analog_prototype(prototype, order):
    syn = _synthesis("hairpin_bandpass", prototype, order)
    omega = np.linspace(-3, 3, 301)
    x = (omega*syn.fractional_bandwidth+np.sqrt((omega*syn.fractional_bandwidth)**2+4))/2
    ev = response(syn, syn.center_hz*x, 50)
    s = unpack_s_matrix(ev.s_matrix)
    zpk = signal.butter(order, 1, analog=True, output="zpk") if prototype == "butterworth" else signal.cheby1(order, .5, 1, analog=True, output="zpk")
    _, ref = signal.freqs_zpk(*zpk, worN=omega)
    np.testing.assert_allclose(abs(s[:, 1, 0]), abs(ref), atol=2e-13, rtol=2e-12)
    # A constant inverter phase is conventional; phase slope must match the
    # independent causal SciPy prototype, not merely its magnitude.
    np.testing.assert_allclose(s[:, 1, 0]/s[150, 1, 0], ref/ref[150], atol=3e-12)


def test_single_hairpin_causal_complex_response_and_positive_delay():
    syn = _synthesis("hairpin_bandpass", "butterworth", 1)
    f = np.linspace(.99, 1.01, 1001)*syn.center_hz
    omega = (f/syn.center_hz-syn.center_hz/f)/syn.fractional_bandwidth
    s = unpack_s_matrix(response(syn, f, 50).s_matrix)
    np.testing.assert_allclose(s[:, 1, 0], -1/(1+1j*omega), atol=3e-15)
    delay = group_delay_s(f, s[:, 1, 0])
    assert np.all(delay > 0)
    assert delay[500] == pytest.approx(1/(np.pi*syn.center_hz*syn.fractional_bandwidth), rel=1e-6)


def test_2g45_ro4350b_stepped_lpf_actual_tem_cutoff_close_to_butterworth():
    syn = _synthesis("stepped_impedance_lowpass", "butterworth", 3)
    f = np.array([0, .1*2.45e9, 2.45e9, 1.5*2.45e9])
    s = unpack_s_matrix(response(syn, f, 50).s_matrix)
    loss_db = -20*np.log10(abs(s[:, 1, 0]))
    # Actual distributed response is not overwritten by a target curve. For
    # this stated stack and seed the ripple/-3 dB edge tolerance is 0.20 dB.
    assert loss_db[0] == pytest.approx(0, abs=1e-12)
    assert loss_db[2] == pytest.approx(10*np.log10(2), abs=.20)
    assert loss_db[3] > loss_db[2]
    assert "shift" in " ".join(syn.validity_warnings)
    def edge_residual(ratio):
        transmission = unpack_s_matrix(response(syn, [ratio*syn.cutoff_hz], 50).s_matrix)[0, 1, 0]
        return -20*np.log10(abs(transmission))-10*np.log10(2)

    crossing = brentq(edge_residual, .8, 1.2)
    assert crossing == pytest.approx(1, abs=.02)  # -3.0103 dB edge within 2%.


def test_stepped_lpf_matches_independent_skrf_physical_line_cascade():
    skrf = pytest.importorskip("skrf")
    syn = _synthesis("stepped_impedance_lowpass", "chebyshev", 4)
    f = np.linspace(1e6, 4e9, 311)
    frequency = skrf.Frequency.from_f(f, unit="Hz")
    reference = None
    for section in syn.electrical["sections"]:
        media = skrf.media.DefinedGammaZ0(frequency, z0_port=50, z0=section["z0_ohm"],
                                         gamma=1j*section["theta_rad"]*f/syn.cutoff_hz)
        line = media.line(1, unit="m")
        reference = line if reference is None else reference ** line
    turns = syn.electrical["load_transformer_turns_ratio"]
    transformer = np.broadcast_to(np.diag([turns, 1/turns]), (len(f), 2, 2))
    reference = reference ** skrf.Network(frequency=frequency, a=transformer, z0=50)
    np.testing.assert_allclose(unpack_s_matrix(response(syn, f, 50).s_matrix), reference.s, atol=2e-13)


def test_parallel_coupled_network_matches_independent_skrf_impedance_twoports():
    skrf = pytest.importorskip("skrf")
    syn = _synthesis("parallel_coupled_bandpass")
    f = np.linspace(.9, 1.1, 301)*syn.center_hz
    frequency = skrf.Frequency.from_f(f, unit="Hz")
    reference = None
    for section in syn.electrical["sections"]:
        theta = section["theta_rad"]*f/syn.center_hz
        z = np.empty((len(f), 2, 2), complex)
        z[:, 0, 0] = z[:, 1, 1] = -.5j*(section["z0e_ohm"]+section["z0o_ohm"])/np.tan(theta)
        z[:, 0, 1] = z[:, 1, 0] = -.5j*(section["z0e_ohm"]-section["z0o_ohm"])/np.sin(theta)
        network = skrf.Network(frequency=frequency, z=z, z0=50)
        reference = network if reference is None else reference ** network
    np.testing.assert_allclose(unpack_s_matrix(response(syn, f, 50).s_matrix), reference.s, atol=8e-13)


@pytest.mark.parametrize("prototype", ["butterworth", "chebyshev"])
@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_stub_network_approaches_independent_scipy_bandstop_at_narrow_band(prototype, order):
    syn = _synthesis("stub_bandstop", prototype, order, fbw=.001)
    f = syn.center_hz*np.array([.998, .999, .9995, 1.0005, 1.001, 1.002])
    edges = np.array(syn.electrical["band_edges_hz"])/syn.center_hz
    zpk = signal.butter(order, edges, btype="bandstop", analog=True, output="zpk") if prototype == "butterworth" else signal.cheby1(order, .5, edges, btype="bandstop", analog=True, output="zpk")
    _, reference = signal.freqs_zpk(*zpk, worN=f/syn.center_hz)
    actual = unpack_s_matrix(response(syn, f, 50).s_matrix)
    # Error is from the declared local resonance/inverter approximation.
    np.testing.assert_allclose(abs(actual[:, 1, 0]), abs(reference), atol=.0025)


def test_single_open_stub_matches_closed_form_at_notch_and_off_resonance():
    syn = _synthesis("stub_bandstop", "butterworth", 1, .1)
    f = syn.center_hz*np.array([.8, .9, 1., 1.1, 1.2])
    zstub = syn.electrical["stubs"][0]["z0_ohm"]
    theta = np.pi*f/(2*syn.center_hz)
    expected = 2/(2+1j*50/zstub*np.tan(theta))
    s = unpack_s_matrix(response(syn, f, 50).s_matrix)
    np.testing.assert_allclose(s[:, 1, 0], expected, atol=2e-15)
    assert abs(s[2, 1, 0]) < 1e-12


def test_hairpin_reference_impedance_renormalization_matches_skrf():
    skrf = pytest.importorskip("skrf")
    syn = _synthesis("hairpin_bandpass", order=4)
    f = np.linspace(.9, 1.1, 201)*syn.center_hz
    reference = skrf.Network(frequency=skrf.Frequency.from_f(f, unit="Hz"),
                              s=unpack_s_matrix(response(syn, f, 50).s_matrix), z0=50)
    reference.renormalize(75)
    ev = response(syn, f, 75)
    np.testing.assert_allclose(unpack_s_matrix(ev.s_matrix), reference.s, atol=3e-13)
    assert ev.reference_impedance_ohm == 75


@pytest.mark.parametrize("frequencies", [[], [-1, 0], [1, 1], [2, 1], [np.inf], [np.nan], [[1, 2]], [1+2j]])
def test_invalid_axes_reject(frequencies):
    with pytest.raises(ContractError, match="frequencies_hz"):
        response(_synthesis("hairpin_bandpass"), frequencies, 50)


@pytest.mark.parametrize("impedance", [0, -50, np.inf, True, [50]])
def test_invalid_references_reject(impedance):
    with pytest.raises(ContractError, match="z0_ohm"):
        response(_synthesis("hairpin_bandpass"), [5.8e9], impedance)


@pytest.mark.parametrize("change", [
    {"topology": "unsupported"}, {"electrical": {}}, {"g_values": (1, 2)},
    {"g_values": (1, 1, -1, 1, 1)}, {"filter_class": "highpass"},
    {"couplings": ()}, {"qe_out": 0},
])
def test_malformed_synthesis_rejects_without_prototype_fallback(change):
    with pytest.raises(ContractError):
        response(replace(_synthesis("hairpin_bandpass"), **change), [5.8e9], 50)
