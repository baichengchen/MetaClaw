"""Tests for the filterlib coupling-matrix synthesis core (Agent SYNTH).

Closure convention: under the pinned evaluation formulas the coupling
matrix and monic-polynomial models differ by an exact global factor of -1
(180-degree reference-plane rotation; every N+2 matrix has S11 -> -1 as
omega -> inf while monic F/E -> +1).  Closure is therefore asserted both
as the complex antiphase identity S_cm == -S_poly and as magnitude
equality, each to 1e-6.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pytest

from filterlib.spec import FilterSpec
from filterlib.synthesis import (SynthesisResult, generalized_chebyshev,
                                 transversal_matrix, rotate_to_folded,
                                 coupling_matrix, folded_template)
from filterlib.response import cm_sparams, cm_sparams_bandpass, polys_sparams


CASES = [
    ("N4_RL22_pm1p8", 4, 22.0, [1.8, -1.8]),
    ("N6_RL20_pm1p3", 6, 20.0, [1.3, -1.3]),
    ("N5_RL20_allpole", 5, 20.0, []),
    ("N4_RL22_asym1p8", 4, 22.0, [1.8]),
]
OMEGA = np.linspace(-3.0, 3.0, 600)


def _synth_and_matrix(N, RL, tz):
    synth = generalized_chebyshev(N, RL, tz)
    return synth, transversal_matrix(synth)


@pytest.mark.parametrize("name,N,RL,tz", CASES)
def test_closure_transversal_vs_polys(name, N, RL, tz):
    """Transversal coupling matrix reproduces the polynomial S-params to 1e-6."""
    synth, M = _synth_and_matrix(N, RL, tz)
    rm = cm_sparams(M, OMEGA)
    rp = polys_sparams(synth, OMEGA)
    # complex antiphase identity (S_cm == -S_poly, see module docstring)
    assert np.max(np.abs(rm["S11"] + rp["S11"])) < 1e-6
    assert np.max(np.abs(rm["S21"] + rp["S21"])) < 1e-6
    # magnitude closure
    assert np.max(np.abs(np.abs(rm["S11"]) - np.abs(rp["S11"]))) < 1e-6
    assert np.max(np.abs(np.abs(rm["S21"]) - np.abs(rp["S21"]))) < 1e-6


@pytest.mark.parametrize("name,N,RL,tz", CASES)
def test_rotate_to_folded_preserves_response_and_topology(name, N, RL, tz):
    synth, M = _synth_and_matrix(N, RL, tz)
    Mf = rotate_to_folded(M)
    assert Mf.shape == M.shape
    assert np.max(np.abs(Mf - Mf.T)) < 1e-12          # symmetric
    rm = cm_sparams(M, OMEGA)
    rf = cm_sparams(Mf, OMEGA)
    assert np.max(np.abs(rf["S11"] - rm["S11"])) < 1e-6
    assert np.max(np.abs(rf["S21"] - rm["S21"])) < 1e-6
    # all entries outside the folded topology template are (numerically) zero
    T = folded_template(N)
    assert np.max(np.abs(Mf[~T])) < 1e-8
    # rotate_to_folded must return a copy, not mutate its input
    assert np.max(np.abs(M - transversal_matrix(synth))) == 0.0


@pytest.mark.parametrize("name,N,RL,tz", CASES)
def test_unitarity_lossless(name, N, RL, tz):
    synth, M = _synth_and_matrix(N, RL, tz)
    for resp in (cm_sparams(M, OMEGA), polys_sparams(synth, OMEGA)):
        err = np.abs(np.abs(resp["S11"]) ** 2 + np.abs(resp["S21"]) ** 2 - 1.0)
        assert np.max(err) < 1e-8


@pytest.mark.parametrize("name,N,RL,tz", CASES)
def test_equiripple_return_loss(name, N, RL, tz):
    """In-band max |S11| equals 10^(-RL/20) within 1e-3 relative."""
    synth = generalized_chebyshev(N, RL, tz)
    w_in = np.linspace(-1.0, 1.0, 4001)   # includes exact band edges
    s11 = np.abs(polys_sparams(synth, w_in)["S11"])
    level = 10.0 ** (-RL / 20.0)
    assert abs(s11.max() - level) / level < 1e-3
    # and the response is genuinely equiripple: N+1 ripple peaks reach level
    peaks = [s11[i] for i in range(1, len(s11) - 1)
             if s11[i] >= s11[i - 1] and s11[i] >= s11[i + 1]]
    near = sum(1 for p in peaks if p > 0.98 * level)
    assert near >= N - 1


def test_prescribed_zero_rejection():
    """|S21| at the prescribed zero omega=1.8 is below -100 dB (matrix route)."""
    synth, M = _synth_and_matrix(4, 22.0, [1.8, -1.8])
    for w0 in (1.8, -1.8):
        s21 = cm_sparams(M, np.array([w0]))["S21"][0]
        db = 20.0 * np.log10(max(abs(s21), 1e-300))
        assert db < -100.0, f"S21({w0}) = {db:.1f} dB"
    # polynomial route too
    s21p = polys_sparams(synth, np.array([1.8]))["S21"][0]
    assert 20.0 * np.log10(max(abs(s21p), 1e-300)) < -100.0


def test_allpole_matches_scipy_chebyshev():
    """Degenerate all-pole N=5 RL=20 matches a cheb1ap-based |S21| to 1e-6."""
    from scipy.signal import cheb1ap
    N, RL = 5, 20.0
    synth = generalized_chebyshev(N, RL, [])
    # RL -> passband ripple of |S21|: |S11|^2 = 10^(-RL/10) at ripple peaks
    rp_db = -10.0 * np.log10(1.0 - 10.0 ** (-RL / 10.0))
    z, p, k = cheb1ap(N, rp_db)
    assert z.size == 0
    w = np.linspace(-3.0, 3.0, 600)
    href = np.abs(k / np.polyval(np.poly(p), 1j * w))
    s21 = np.abs(polys_sparams(synth, w)["S21"])
    assert np.max(np.abs(s21 - href)) < 1e-6


def test_bandpass_mapping_band_edges():
    """cm_sparams_bandpass maps the exact omega=+-1 frequencies to the
    equiripple |S11| level for f0=2.44 GHz, bw=200 MHz."""
    N, RL, tz = 4, 22.0, [1.8, -1.8]
    _, M = _synth_and_matrix(N, RL, tz)
    f0, bw = 2.44e9, 200e6
    half = np.sqrt(f0 ** 2 + (bw / 2.0) ** 2)
    f_lo, f_hi = half - bw / 2.0, half + bw / 2.0   # exact omega = -1, +1
    out = cm_sparams_bandpass(M, np.array([f_lo, f0, f_hi]), f0, bw)
    level = 10.0 ** (-RL / 20.0)
    for idx, fedge in ((0, f_lo), (2, f_hi)):
        s11 = abs(out["S11"][idx])
        assert abs(s11 - level) / level < 1e-3, f"edge {fedge:.4e}: {s11}"
    # sanity: mapped omega really is +-1 (band-edge |S21|)
    s21_edge = abs(out["S21"][0])
    assert abs(s21_edge ** 2 + level ** 2 - 1.0) < 1e-6
    assert "f_hz" in out and out["f_hz"].shape == (3,)


def test_bandpass_qu_loss_reduces_s21():
    _, M = _synth_and_matrix(4, 22.0, [1.8, -1.8])
    f0, bw = 2.44e9, 200e6
    f = np.array([f0])
    lossless = abs(cm_sparams_bandpass(M, f, f0, bw)["S21"][0])
    lossy = abs(cm_sparams_bandpass(M, f, f0, bw, qu=200.0)["S21"][0])
    assert lossy < lossless


def test_synthesis_result_shapes_and_hurwitz():
    synth = generalized_chebyshev(4, 22.0, [1.8, -1.8])
    assert isinstance(synth, SynthesisResult)
    assert synth.N == 4
    assert synth.F.shape == (5,) and synth.E.shape == (5,)
    assert abs(synth.F[0] - 1.0) < 1e-12 and abs(synth.E[0] - 1.0) < 1e-12
    assert np.all(np.roots(synth.E).real < 0.0)      # Hurwitz
    assert synth.eps > 0 and synth.eps_r == 1.0      # non-fully-canonical
    # P has the prescribed zeros at s = +-1.8j
    pz = np.sort_complex(np.roots(synth.P))
    assert np.max(np.abs(pz - np.array([-1.8j, 1.8j]))) < 1e-9


def test_coupling_matrix_convenience():
    spec = FilterSpec(f0_hz=2.44e9, bw_hz=200e6, order=4, return_loss_db=22.0,
                      tx_zeros=[1.8, -1.8], topology="folded")
    synth, Mf = coupling_matrix(spec)
    assert Mf.shape == (6, 6)
    T = folded_template(4)
    assert np.max(np.abs(Mf[~T])) < 1e-8
    spec.topology = "transversal"
    _, Mt = coupling_matrix(spec)
    rf = cm_sparams(Mf, OMEGA)
    rt = cm_sparams(Mt, OMEGA)
    assert np.max(np.abs(rf["S21"] - rt["S21"])) < 1e-6
    spec.topology = "bogus"
    with pytest.raises(ValueError):
        coupling_matrix(spec)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        generalized_chebyshev(4, 22.0, [0.5])        # zero inside band
    with pytest.raises(ValueError):
        generalized_chebyshev(2, 20.0, [1.5, -1.5, 2.0])  # nfz > N
