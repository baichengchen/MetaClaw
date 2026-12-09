"""Hydra-6 physical PCB realization on the Filter Studio branched-microstrip engine (FIL-005).

The recorded Hydra-6 case (:mod:`filterlib.parallel_paths`) is a circuit-exact
six-mode, three-path coupling matrix: f0 = 2.44 GHz, BW = 200 MHz, ideal return
loss 20 dB, normalized zeros [-2.4, -1.35, 1.55, 2.8], three two-mode paths with
detuned modes, unequal source/load feeds and signed interpath couplings.  This
module turns that requirement into a *physical* three-path edge-coupled
microstrip design on the user-approved PLA stackup (1.0 mm, 60 um copper,
er 2.70, tan d 0.009, 50 ohm terminals) whose response is computed by
:mod:`filterlib.branched_studio` / :mod:`filterlib.branched_network` from the
drawn widths, gaps and lengths and the substrate loss.  No assumed unloaded Q
and no target coupling matrix enters the physical response.

Contents:

* :func:`case` - the recorded requirement frozen as numbers (zero frequencies
  in Hz from the narrowband mapping, passband edges, stackup, ports, bounds).
* :func:`derived_mask` - the development mask derived from the recorded circuit
  projected with the stackup's material-implied uniform Q (user acceptance
  values are unspecified; the derivation and rounding rules are explicit).
* :func:`circuit_targets` / :func:`hydra_pcb_targets` - the exact circuit fit on
  the *drawable* three-path graph and its conversion to resonant frequencies,
  couplings, external Qs, feed shares and signs.
* :func:`studio_spec` / :func:`preset` - the Filter Studio spec carrying the
  requirement as a ``seed`` hint (band, RL, zeros); :func:`matrix_seed_rows`
  converts the fitted matrix into physical dimensions through the engine's own
  design relations.  The seed is only a start; the forward model is the truth.
* :func:`canonical_hfss_geometry` / :func:`prepare_hfss_simir` - projection of a
  drawn candidate onto the canonical planar HFSS SimIR schema (prepared, never
  launched here).

Physical topology decision (F02 of the lane record): the recorded circuit graph
pins all three pairwise y-mode couplings Ay-By, Ay-Cy, By-Cy.  A single-layer
row layout can draw at most two interpath lines (adjacent rows only, one tap per
resonator).  Every drawable edge set was fitted with free coupling values; the
outcome and the retained edge set are recorded in ``PHYSICAL_CROSS_COUPLINGS``
and ``TOPOLOGY_DECISION`` below.
"""
from __future__ import annotations

import copy
import math
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from . import branched_network as bn
from .parallel_paths import (CrossCoupling, ThreePathResult, ThreePathSynthesisError, make_three_path_topology,
                             synthesize_three_path)
from .response import cm_sparams_bandpass
from .spec import FilterSpec
from .synthesis import generalized_chebyshev, transversal_matrix

__all__ = [
    "SEED_KIND", "PRESET_ID", "PHYSICAL_TECHNOLOGY", "PHYSICAL_CROSS_COUPLINGS", "TOPOLOGY_DECISION", "case",
    "omega_to_hz", "hz_to_omega", "material_q", "derived_mask", "circuit_targets", "hydra_pcb_targets", "studio_spec",
    "preset", "matrix_seed_rows", "seed_design", "physical_design_payload", "canonical_hfss_geometry",
    "prepare_hfss_simir",
]

# Technology value a legacy /api/filter/design request selects for this physical route (shared app.py patch).
PHYSICAL_TECHNOLOGY = "microstrip_parallel_paths"

SEED_KIND = "hydra6_three_path"
PRESET_ID = "hydra6-three-path-pcb-2g44"
STOP_OMEGA = 3.0                 # stopband windows run from |omega| = 3 inward
GUARD_FRACTION_OF_BW = 1.0 / 40  # 5 MHz at BW = 200 MHz: the sampled null itself is never required
DB_STEP = 0.5
FRACTION_STEP = 0.01
SWEEP_POINTS = 201
NODE_LABELS = ("S", "Ax", "Ay", "Bx", "By", "Cx", "Cy", "L")

# Recorded requirement (filterlib.parallel_paths.hydra6_spec) and working stackup (branched_studio.SUBSTRATES[1]).
CASE = {"f0_hz": 2.44e9, "bw_hz": 200e6, "return_loss_db": 20.0, "tx_zeros": (-2.4, -1.35, 1.55, 2.8),
        "z0_ohm": 50.0, "order": 6}
PLA_SUBSTRATE = {"id": "pla-1.0", "er": 2.70, "h_mm": 1.0, "tan_d": 0.009, "t_um": 60.0, "sigma_s_per_m": 5.8e7}
RECORDED_CROSS = ((2, 4, +0.2838156675243346), (2, 6, -0.2034286500669322), (4, 6, -0.5720057886111216))

# Physical (drawable) interpath lines: filled from the F02 fit enumeration.  Each entry is a Studio cross coupling
# between (path, resonator) pairs; circuit node = 1 + 2*path + resonator.
PHYSICAL_CROSS_COUPLINGS: tuple[dict[str, Any], ...] = (
    {"a": {"path": 0, "resonator": 1}, "b": {"path": 1, "resonator": 1}},   # Ay-By
    {"a": {"path": 1, "resonator": 0}, "b": {"path": 2, "resonator": 1}},   # Bx-Cy
)
TOPOLOGY_DECISION: dict[str, Any] = {
    "rule": ("every drawable single-layer edge set (at most two interpath lines, adjacent rows only, one tap per "
             "resonator) fitted with free coupling values by parallel_paths.synthesize_three_path; an exact set "
             "(dense complex residual < 1e-6) becomes the physical topology, otherwise the best drawable set is "
             "delivered with the unrealized circuit edges and the residual reported"),
    "status": "exact drawable graph found",
    "physical_edges": ["Ay-By", "Bx-Cy"],
    "middle_row": "path B",
    "circuit_exact_residual": 8.758653510864653e-14,
    "recorded_edges_not_drawn": ["Ay-Cy", "By-Cy"],
    "note": ("the recorded circuit pins the y-y triple Ay-By, Ay-Cy, By-Cy; the same response is reproduced "
             "circuit-exactly on the drawable graph {Ay-By, Bx-Cy} with free coupling values, detuned modes and "
             "unequal feeds, so every physical edge is retained and no circuit requirement is dropped; the "
             "fitted couplings differ from the recorded pins because the graph differs (see the lane record)"),
}
# Circuit-exact N+2 matrix of the recorded response on the drawable graph {Ay-By, Bx-Cy}
# (synthesize_three_path, 6 starts, seed 0; node order S, Ax, Ay, Bx, By, Cx, Cy, L).
_RETAINED_MATRIX: np.ndarray | None = np.array([
    [0.0, 0.7257821198163183, 0.0, -0.5852344024663135, 0.0, -0.3458103487716704, 0.0, 0.0],
    [0.7257821198163183, 0.4833978477468734, 0.4090342443223931, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.4090342443223931, 0.1655132802632482, 0.0, -0.6102961790449968, 0.0, 0.0, -0.18357175906601986],
    [-0.5852344024663135, 0.0, 0.0, -0.814228125327847, 0.4384510169709189, 0.0, -0.03131959775477901, 0.0],
    [0.0, 0.0, -0.6102961790449968, 0.4384510169709189, 0.2934724120273634, 0.0, 0.0, -0.8695338680873648],
    [-0.3458103487716704, 0.0, 0.0, 0.0, 0.0, 0.16774081370223107, -1.1452176221196313, 0.0],
    [0.0, 0.0, 0.0, -0.03131959775477901, 0.0, -1.1452176221196313, -0.18494521434276168, -0.44615697922950665],
    [0.0, 0.0, -0.18357175906601986, 0.0, -0.8695338680873648, 0.0, -0.44615697922950665, 0.0],
], dtype=float)
_RETAINED_MATRIX.setflags(write=False)
_FIT_CACHE: dict[tuple, ThreePathResult] = {}
_FIT_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Band convention and frozen case
# ---------------------------------------------------------------------------

def omega_to_hz(omega: float, f0_hz: float, bw_hz: float) -> float:
    """Inverse of the narrowband mapping omega = (f0/bw)(f/f0 - f0/f) used by ``response.cm_sparams_bandpass``."""
    a = float(omega) * float(bw_hz) / float(f0_hz)
    return float(f0_hz) * (a + math.sqrt(a * a + 4.0)) / 2.0


def hz_to_omega(f_hz: float, f0_hz: float, bw_hz: float) -> float:
    f0, bw = float(f0_hz), float(bw_hz)
    return (f0 / bw) * (float(f_hz) / f0 - f0 / float(f_hz))


def _band(f0_hz: float, bw_hz: float) -> tuple[float, float]:
    return omega_to_hz(-1.0, f0_hz, bw_hz), omega_to_hz(1.0, f0_hz, bw_hz)


def case() -> dict[str, Any]:
    """The recorded Hydra-6 requirement as frozen numbers (no physical result is involved)."""
    f0, bw = CASE["f0_hz"], CASE["bw_hz"]
    lo, hi = _band(f0, bw)
    return {
        "f0_hz": f0, "bw_hz": bw, "return_loss_db": CASE["return_loss_db"], "order": CASE["order"],
        "tx_zeros": list(CASE["tx_zeros"]), "z0_ohm": CASE["z0_ohm"],
        "band_convention": "omega = (f0/bw) * (f/f0 - f0/f)  [filterlib.response.cm_sparams_bandpass]",
        "zero_frequencies_hz": [omega_to_hz(z, f0, bw) for z in CASE["tx_zeros"]],
        "passband_hz": [lo, hi],
        "modes": list(NODE_LABELS[1:-1]), "paths": [["Ax", "Ay"], ["Bx", "By"], ["Cx", "Cy"]],
        "recorded_cross_couplings": [{"nodes": [i, j], "labels": [NODE_LABELS[i], NODE_LABELS[j]], "value": v}
                                     for i, j, v in RECORDED_CROSS],
        "physical_cross_couplings": [copy.deepcopy(c) for c in PHYSICAL_CROSS_COUPLINGS],
        "substrate": dict(PLA_SUBSTRATE),
        "ports": ("two 50 ohm terminations at the board-edge ends of 5.0 mm 50 ohm microstrip feed lines "
                  "(P1 west edge, P2 east edge); the feeds are part of the modelled network"),
        "geometry_bounds": {"width_mm": [0.15, 3.0], "gap_mm": [0.10, 3.0], "cross_line_width_mm": [0.15, 0.6],
                            "tap_segment_mm": [1.0, 8.0], "section_length_quarter_wave_scale": [0.75, 1.25],
                            "clearance_mm": 0.3, "board_margin_mm": 2.0,
                            "note": ("engine model bounds; a PLA printable minimum gap/width is not recorded in the "
                                     "repository (unresolved), so every candidate reports its minimum gap and width")},
    }


# ---------------------------------------------------------------------------
# Material-implied Q and derived development mask
# ---------------------------------------------------------------------------

def material_q(substrate: Mapping[str, Any], f0_hz: float, z0_ohm: float = 50.0) -> dict[str, float]:
    """Unloaded Q of a z0 microstrip strip on this stackup from the engine's own attenuation formulas.

    Qu = beta / (2 alpha) with dielectric plus smooth-copper loss (``branched_network.microstrip_attenuation``);
    ``q_dielectric`` uses the dielectric term alone.  Used only to derive the development mask.
    """
    sub = bn.Substrate.from_mapping({k: v for k, v in substrate.items() if k != "label" and k != "id"})
    w = float(bn.microstrip_width_for_impedance(z0_ohm, sub.h_m, sub.er))
    z, ee = bn.microstrip_static(w, sub.h_m, sub.er)
    alpha = float(bn.microstrip_attenuation(f0_hz, w, sub.er, ee, z, z, sub.tan_d, sub.sigma_s_per_m))
    alpha_d = float(bn.microstrip_attenuation(f0_hz, w, sub.er, ee, z, z, sub.tan_d, sub.sigma_s_per_m,
                                              include_conductor_loss=False))
    beta = 2 * math.pi * f0_hz / bn.C0 * math.sqrt(float(ee))
    return {"width_mm": w * 1e3, "q_unloaded": beta / (2 * alpha), "q_dielectric": beta / (2 * alpha_d) if alpha_d > 0 else math.inf}


def _round_looser(value: float, step: float, *, direction: int) -> float:
    """Round to a multiple of ``step`` toward the looser side: direction -1 rounds down, +1 rounds up."""
    return (math.floor(value / step) if direction < 0 else math.ceil(value / step)) * step


def derived_mask(f0_hz: float, bw_hz: float, return_loss_db: float, tx_zeros: Sequence[float],
                 substrate: Mapping[str, Any], z0_ohm: float = 50.0) -> dict[str, Any]:
    """Development mask derived from the recorded spec (user acceptance values unspecified).

    1. The lossless generalized-Chebyshev response (order 6, given RL and zeros) is projected with the stackup's
       material-implied uniform Q (:func:`material_q`) through ``response.cm_sparams_bandpass``; a uniform-Q
       projection depends only on the response, not on the topology, so the transversal matrix is used.
    2. Passband = omega in [-1, 1].  Its S21 floor, S11 ceiling and dissipation ceiling are the projection's
       in-band extremes rounded toward the looser side (0.5 dB / 0.01).
    3. Each stopband window runs from |omega| = 3 to the inner zero on that side moved BW/40 toward the stopband,
       so the sampled null itself is never required; its S21 ceiling is the projection's maximum over the window,
       rounded up to 0.5 dB.  A side without zeros ends at |omega| = 2.
    """
    zeros = [float(z) for z in tx_zeros]
    synth = generalized_chebyshev(6, float(return_loss_db), zeros)
    matrix = transversal_matrix(synth)
    q = material_q(substrate, f0_hz, z0_ohm)["q_unloaded"]
    lo, hi = _band(f0_hz, bw_hz)
    f = np.linspace(omega_to_hz(-STOP_OMEGA - 0.5, f0_hz, bw_hz), omega_to_hz(STOP_OMEGA + 0.5, f0_hz, bw_hz), 24001)
    s = cm_sparams_bandpass(matrix, f, f0_hz, bw_hz, qu=q)
    s21 = 20 * np.log10(np.abs(s["S21"]) + 1e-300)
    s11 = 20 * np.log10(np.abs(s["S11"]) + 1e-300)
    pb = (f >= lo) & (f <= hi)
    dissipated = 1.0 - np.abs(s["S21"][pb]) ** 2 - np.abs(s["S11"][pb]) ** 2
    guard = bw_hz * GUARD_FRACTION_OF_BW
    stopbands = []
    lower = [z for z in zeros if z < 0]
    upper = [z for z in zeros if z > 0]
    windows = [(omega_to_hz(-STOP_OMEGA, f0_hz, bw_hz),
                omega_to_hz(max(lower), f0_hz, bw_hz) - guard if lower else omega_to_hz(-2.0, f0_hz, bw_hz)),
               (omega_to_hz(min(upper), f0_hz, bw_hz) + guard if upper else omega_to_hz(2.0, f0_hz, bw_hz),
                omega_to_hz(STOP_OMEGA, f0_hz, bw_hz))]
    for start, stop in windows:
        sel = (f >= start) & (f <= stop)
        level = float(s21[sel].max())
        stopbands.append({"start_hz": float(start), "stop_hz": float(stop),
                          "max_s21_db": float(_round_looser(level, DB_STEP, direction=+1))})
    passband = {"start_hz": float(lo), "stop_hz": float(hi),
                "min_s21_db": float(_round_looser(float(s21[pb].min()), DB_STEP, direction=-1)),
                "max_s11_db": float(_round_looser(float(s11[pb].max()), DB_STEP, direction=+1)),
                "max_dissipated_fraction": float(min(0.99, _round_looser(float(dissipated.max()), FRACTION_STEP, direction=+1)))}
    return {"mask": {"passbands": [passband], "stopbands": stopbands},
            "basis": {"label": "derived from the recorded spec; user acceptance values unspecified",
                      "material_q": q, "projection_in_band": {"min_s21_db": float(s21[pb].min()),
                                                              "max_s11_db": float(s11[pb].max()),
                                                              "max_dissipated_fraction": float(dissipated.max())},
                      "projection_stopband_levels_db": [float(s21[(f >= a) & (f <= b)].max()) for a, b in windows],
                      "rounding": f"{DB_STEP} dB / {FRACTION_STEP} toward the looser side",
                      "guard_hz": guard, "stop_omega": STOP_OMEGA}}


# ---------------------------------------------------------------------------
# Circuit targets on the drawable graph
# ---------------------------------------------------------------------------

def _node(path: int, resonator: int) -> int:
    return 1 + 2 * int(path) + int(resonator)


def _edges_from_cross(cross: Sequence[Mapping[str, Any]]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted(tuple(sorted((_node(c["a"]["path"], c["a"]["resonator"]),
                                      _node(c["b"]["path"], c["b"]["resonator"])))) for c in cross))


def circuit_targets(f0_hz: float, bw_hz: float, return_loss_db: float, tx_zeros: Sequence[float],
                    cross_couplings: Sequence[Mapping[str, Any]] = PHYSICAL_CROSS_COUPLINGS, *,
                    n_starts: int = 6, seed: int = 0) -> ThreePathResult:
    """Fit the six-mode three-path circuit on the given drawable interpath edges (free coupling values).

    Returns the :class:`ThreePathResult` even when the fit is not circuit-exact (``result.exact`` and
    ``result.residual`` say so); callers report exactness instead of hiding it.  Results are cached per requirement.
    """
    zeros = tuple(float(z) for z in tx_zeros)
    edges = _edges_from_cross(cross_couplings)
    key = (float(f0_hz), float(bw_hz), float(return_loss_db), zeros, edges, int(n_starts), int(seed))
    with _FIT_LOCK:
        cached = _FIT_CACHE.get(key)
    if cached is not None:
        return cached
    spec = FilterSpec(f0_hz=float(f0_hz), bw_hz=float(bw_hz), order=6, return_loss_db=float(return_loss_db),
                      tx_zeros=list(zeros), topology="parallel_3x2_6", technology="lumped", substrate=None, z0=50.0)
    topology = make_three_path_topology((2, 2, 2), [CrossCoupling(e, None, required=True) for e in edges])
    # On the decided physical graph the retained exact matrix is the first start (a continuation start for other
    # zeros or return losses); the optimizer stops at the first circuit-exact start, so the recorded case converges
    # at start 0 and a changed requirement still gets the remaining perturbed/random starts.
    initial = None
    if _RETAINED_MATRIX is not None and edges == _edges_from_cross(PHYSICAL_CROSS_COUPLINGS):
        initial = _RETAINED_MATRIX.copy()
    try:
        result = synthesize_three_path(spec, topology, n_starts=n_starts, seed=seed, initial_matrix=initial,
                                       require_exact=False)
    except ThreePathSynthesisError as exc:      # require_exact=False never raises for inexact fits; kept fail-safe
        result = exc.result
    with _FIT_LOCK:
        _FIT_CACHE[key] = result
    return result


def hydra_pcb_targets(result: ThreePathResult, f0_hz: float, bw_hz: float) -> dict[str, Any]:
    """Convert the fitted N+2 matrix into per-mode and per-path physical targets (mode phase convention kept).

    Per path p with nodes i (first mode) and j (second mode): resonant frequencies f_i = f(omega = -M_ii),
    inter-mode coupling k = FBW*M_ij, external Qs Qe_in = 1/(FBW*M_Si^2), Qe_out = 1/(FBW*M_jL^2), source power
    share M_Si^2 / sum, path sign = sign(M_Si*M_ij*M_jL).  Interpath couplings k = FBW*M_ab with their sign.
    Normalized M values are not physical dimensions; the mapping to dimensions is the engine's (see
    :func:`matrix_seed_rows`).
    """
    M = np.asarray(result.M, dtype=float)
    fbw = float(bw_hz) / float(f0_hz)
    load = M.shape[0] - 1
    source_sq = np.array([M[0, _node(p, 0)] ** 2 for p in range(3)])
    paths = []
    for p in range(3):
        i, j = _node(p, 0), _node(p, 1)
        paths.append({
            "path": p, "modes": [NODE_LABELS[i], NODE_LABELS[j]],
            "resonant_frequency_hz": [omega_to_hz(-M[i, i], f0_hz, bw_hz), omega_to_hz(-M[j, j], f0_hz, bw_hz)],
            "detuning_m": [float(M[i, i]), float(M[j, j])],
            "coupling_k": float(fbw * M[i, j]), "coupling_m": float(M[i, j]),
            "external_q_in": float(1.0 / (fbw * M[0, i] ** 2)), "external_q_out": float(1.0 / (fbw * M[j, load] ** 2)),
            "source_coupling_m": float(M[0, i]), "load_coupling_m": float(M[j, load]),
            "source_power_share": float(source_sq[p] / source_sq.sum()),
            "sign": int(np.sign(M[0, i] * M[i, j] * M[j, load])) or 1,
        })
    cross = []
    for coupling in result.topology.cross_couplings:
        a, b = coupling.nodes
        cross.append({"nodes": [a, b], "labels": [NODE_LABELS[a], NODE_LABELS[b]],
                      "a": {"path": (a - 1) // 2, "resonator": (a - 1) % 2},
                      "b": {"path": (b - 1) // 2, "resonator": (b - 1) % 2},
                      "coupling_m": float(M[a, b]), "coupling_k": float(fbw * M[a, b]), "sign": int(np.sign(M[a, b])) or 1})
    return {"f0_hz": float(f0_hz), "bw_hz": float(bw_hz), "fractional_bandwidth": fbw, "paths": paths,
            "cross_couplings": cross, "circuit_exact": bool(result.exact), "residual": float(result.residual),
            "matrix": M.tolist(), "node_labels": list(NODE_LABELS)}


# ---------------------------------------------------------------------------
# Studio spec and preset
# ---------------------------------------------------------------------------

def _sweep(f0_hz: float, bw_hz: float) -> tuple[float, float]:
    start = math.floor(omega_to_hz(-STOP_OMEGA - 0.5, f0_hz, bw_hz) / 1e7) * 1e7
    stop = math.ceil(omega_to_hz(STOP_OMEGA + 0.5, f0_hz, bw_hz) / 1e7) * 1e7
    return start, stop


def studio_spec(f0_hz: float = CASE["f0_hz"], bw_hz: float = CASE["bw_hz"],
                return_loss_db: float = CASE["return_loss_db"], tx_zeros: Sequence[float] = CASE["tx_zeros"],
                substrate: Mapping[str, Any] | None = None, z0_ohm: float = CASE["z0_ohm"],
                cross_couplings: Sequence[Mapping[str, Any]] = PHYSICAL_CROSS_COUPLINGS,
                points: int = SWEEP_POINTS) -> dict[str, Any]:
    """Normalized Filter Studio spec for a Hydra-6 requirement: derived mask, PLA stackup and the seed hint."""
    from . import branched_studio as studio

    sub = dict(PLA_SUBSTRATE if substrate is None else substrate)
    sub.pop("label", None)
    mask = derived_mask(f0_hz, bw_hz, return_loss_db, tx_zeros, sub, z0_ohm)["mask"]
    start, stop = _sweep(f0_hz, bw_hz)
    spec = {"schema": studio.SPEC_SCHEMA, "f_start_hz": start, "f_stop_hz": stop, "points": int(points), "z0_ohm": float(z0_ohm),
            "substrate": sub,
            "topology": {"kind": "parallel_paths", "paths": 3, "resonators_per_path": [2, 2, 2],
                         "cross_couplings": [copy.deepcopy(c) for c in cross_couplings],
                         "divider": {"mode": "free", "split_percent": None}, "phase": {"mode": "free", "deg": None}},
            "mask": mask,
            "seed": {"kind": SEED_KIND, "f0_hz": float(f0_hz), "bw_hz": float(bw_hz),
                     "return_loss_db": float(return_loss_db), "tx_zeros": [float(z) for z in tx_zeros]}}
    return studio.normalize_spec(spec)


PRESET_SEARCH = {"population": 64, "generations": 1500, "max_seconds": 150.0, "seed": 1, "include_controls": False}
PRESET_CLAIM_LIMITS = (
    "Computed, not built or measured: the response is a quasi-static circuit model of the drawn strip widths, gaps "
    "and lengths on the declared PLA stackup; no full-wave simulation or prototype exists.",
    "The mask is derived from the recorded Hydra-6 specification (band, 20 dB ideal return loss, four zeros) by "
    "projecting the recorded circuit with the stackup's material-implied unloaded Q; the user has not specified "
    "acceptance values for a lossy board.",
    "On 1.0 mm PLA (tan d 0.009) the recorded response itself loses 3.6-9.6 dB in band at the material-implied "
    "Q of about 100; the derived passband floor is therefore -10 dB, not the lossless -0.04 dB.",
    "Only two of the three recorded interpath couplings can be drawn on one copper layer (adjacent rows, one tap "
    "per resonator); the physical topology, the exact circuit fit on that graph and any unrealized circuit edge "
    "are stated in the lane record and in hydra_pcb.TOPOLOGY_DECISION.",
    "Not modelled: three-way junctions, bends, width steps, radiation, dispersion, stray coupling between separate "
    "traces, connector launches and printed-PLA material spread; a PLA printable minimum gap/width is not "
    "recorded, so each candidate reports its smallest gap and width instead.",
    "Native HFSS and measured-board gates remain open; a canonical planar HFSS SimIR export can be prepared from a "
    "candidate (hydra_pcb.prepare_hfss_simir) but was not launched.",
)


def preset() -> dict[str, Any]:
    """The Hydra-6 physical PCB preset entry for ``branched_studio.presets()``."""
    spec = studio_spec()
    band = spec["mask"]["passbands"][0]
    return {
        "id": PRESET_ID,
        "label": "Hydra-6 three-path PCB on printed PLA (2.44 GHz, 200 MHz, four zeros)",
        "description": ("The recorded Hydra-6 requirement (2.44 GHz centre, 200 MHz bandwidth, 20 dB ideal return loss, "
                        "normalized zeros -2.4, -1.35, +1.55, +2.8; six resonant modes in three two-mode paths with "
                        "unequal feeds, detuning and signed interpath couplings) realized as three edge-coupled "
                        "two-resonator microstrip paths between a designable divider and combiner on 1.0 mm printed "
                        "PLA with 60 um copper, with two drawn interpath coupling lines. The search starts from the "
                        "exact circuit fit converted to dimensions and scores the quasi-static response of the drawn "
                        f"copper against a mask derived from the recorded spec ({band['start_hz'] / 1e9:.4f}-"
                        f"{band['stop_hz'] / 1e9:.4f} GHz: S21 >= {band['min_s21_db']:g} dB, S11 <= {band['max_s11_db']:g} dB, "
                        f"at most {100 * band['max_dissipated_fraction']:.0f} % dissipated; stopbands "
                        + "; ".join(f"{b['max_s21_db']:g} dB over {b['start_hz'] / 1e9:.4f}-{b['stop_hz'] / 1e9:.4f} GHz"
                                    for b in spec['mask']['stopbands']) + ")."),
        "spec": spec, "search": dict(PRESET_SEARCH), "claim_limits": list(PRESET_CLAIM_LIMITS),
        "evidence": "docs/roadmap/evidence/2026-09-22/filter-progress.md",
    }


# ---------------------------------------------------------------------------
# Matrix-driven physical seed (uses the engine's own design relations)
# ---------------------------------------------------------------------------

SEED_BANDWIDTH_SCALES = (1.0, 1.15, 1.3)
SEED_TAP_SEGMENT_MM = 4.0
SEED_CROSS_WIDTH_MM = 0.3


def matrix_seed_rows(ctx: Any) -> tuple[list[np.ndarray], list[int]]:
    """Physical design rows for a Studio context whose spec carries a ``hydra6_three_path`` seed hint.

    For every bandwidth scale the fitted matrix is converted through the engine's relations: external Q -> end
    J-inverters (scaled by the path's branch impedance), inter-mode k -> centre inverter, ``_sections_from_inverters``
    -> widths/gaps/lengths, detuning -> resonator length ratio f_center/f_mode applied to the outer half of each
    resonator, source power share -> branch impedance z0/sqrt(share), path sign -> 0/180 degree phase line, cross
    sign -> relative tap-offset sign and cross magnitude -> tap offset from the modal-voltage relation
    sin(beta*offset)^2 = |k|/FBW (capped at the admissible offset).  Cross-line lengths are set to an odd quarter
    wave by the caller (``branched_studio._seed_rows``).  This is a start point only; the forward model is the truth.
    """
    from . import branched_studio as studio

    hint = ctx.spec.get("seed")
    if not hint or hint.get("kind") != SEED_KIND or ctx.kind != "parallel_paths" or ctx.P != 3 or ctx.N != [2, 2, 2]:
        return [], []
    result = circuit_targets(hint["f0_hz"], hint["bw_hz"], hint["return_loss_db"], hint["tx_zeros"],
                             ctx.spec["topology"]["cross_couplings"])
    targets = hydra_pcb_targets(result, hint["f0_hz"], hint["bw_hz"])
    fbw0 = targets["fractional_bandwidth"]
    lmin, lmax = studio.SECTION_LENGTH_SCALE[0] * ctx.lam_q, studio.SECTION_LENGTH_SCALE[1] * ctx.lam_q
    rows: list[np.ndarray] = []
    groups: list[int] = []
    cross_by_pair = {tuple(sorted([(c["a"]["path"], c["a"]["resonator"]), (c["b"]["path"], c["b"]["resonator"])])): c
                     for c in targets["cross_couplings"]}
    for g, scale in enumerate(SEED_BANDWIDTH_SCALES):
        fbw = fbw0 * scale
        x = np.zeros(len(ctx.params))
        for path in targets["paths"]:
            p = path["path"]
            share = path["source_power_share"]
            if ctx.dmode == "free":
                zb = ctx.z0 / math.sqrt(max(share, 1e-6))
                try:
                    wb = float(bn.microstrip_width_for_impedance(zb, ctx.sub.h_m, ctx.sub.er)) * 1e3
                except bn.NetworkModelError:
                    wb = studio.WIDTH_MIN_MM
                wb = min(max(wb, studio.WIDTH_MIN_MM), studio.WIDTH_MAX_MM)
                zb = float(bn.microstrip_static(wb * 1e-3, ctx.sub.h_m, ctx.sub.er)[0])
                x[ctx.index[f"path{p}.branch_width_mm"]] = wb
                x[ctx.index[f"path{p}.branch_length_mm"]] = min(max(float(studio._guided_wavelength_mm(ctx.sub, wb, ctx.f_center)) / 4, lmin), lmax)
            else:
                wb = ctx.fixed_branch_w[p]
                zb = float(bn.microstrip_static(wb * 1e-3, ctx.sub.h_m, ctx.sub.er)[0])
            # External Qs scale with 1/FBW, so the bandwidth scale enters every inverter alike.
            qe_in = path["external_q_in"] / scale
            qe_out = path["external_q_out"] / scale
            k12 = abs(path["coupling_k"]) * scale
            j_in = math.sqrt((math.pi / 2) * (zb / ctx.z0) ** 2 / qe_in)
            j_out = math.sqrt((math.pi / 2) * (zb / ctx.z0) ** 2 / qe_out)
            j_mid = (math.pi / 2) * k12
            w, gap, length = studio._sections_from_inverters(ctx, np.array([j_in, j_mid, j_out]))
            length = np.array(length, dtype=float)
            # Detuning: each resonator's total length scales with f_center / f_mode; the shared centre section is
            # kept and the outer halves take the change.
            ratio = [ctx.f_center / f_mode for f_mode in path["resonant_frequency_hz"]]
            length[0] = (length[0] + length[1]) * ratio[0] - length[1]
            length[2] = (length[1] + length[2]) * ratio[1] - length[1]
            for k in range(3):
                x[ctx.index[f"path{p}.section{k}.width_mm"]] = w[k]
                x[ctx.index[f"path{p}.section{k}.gap_mm"]] = gap[k]
                x[ctx.index[f"path{p}.section{k}.length_mm"]] = min(max(float(length[k]), lmin), lmax)
            if ctx.pmode == "free":
                x[ctx.index[f"path{p}.phase_deg"]] = 180.0 if path["sign"] < 0 else 0.0
        for c, (pa, ra, pb, rb) in enumerate(ctx.cross):
            info = cross_by_pair.get(tuple(sorted([(pa, ra), (pb, rb)])))
            k_abs = abs(info["coupling_k"]) * scale if info else 0.0
            sign = info["sign"] if info else 1
            x[ctx.index[f"cross{c}.line_width_mm"]] = SEED_CROSS_WIDTH_MM
            x[ctx.index[f"cross{c}.line_length_mm"]] = 5.0     # replaced by an odd quarter wave over the route
            for end, (p, r) in enumerate(((pa, ra), (pb, rb))):
                w_seg = (x[ctx.index[f"path{p}.section{r}.width_mm"]] + x[ctx.index[f"path{p}.section{r + 1}.width_mm"]]) / 2
                lam_seg = float(studio._guided_wavelength_mm(ctx.sub, w_seg, ctx.f_center))
                ratio_k = min(k_abs / max(fbw, 1e-9), 1.0)
                offset = math.asin(math.sqrt(ratio_k)) * lam_seg / (2 * math.pi)
                # The tap segment is sized for the wanted offset plus the line's half width and clearance, within
                # the engine's segment bounds; the offset is then capped at the admissible limit.
                seg = min(max(2 * (offset + SEED_CROSS_WIDTH_MM / 2 + studio.CLEARANCE_MM), studio.TAP_SEGMENT_MIN_MM),
                          studio.TAP_SEGMENT_MAX_MM)
                x[ctx.index[f"path{p}.resonator{r}.tap_segment_mm"]] = seg
                limit = float(studio._tap_limit(np.array(seg), np.array(SEED_CROSS_WIDTH_MM)))
                frac = min(offset / limit, 1.0) if limit > 0 else 0.0
                x[ctx.index[f"path{p}.resonator{r}.tap_fraction"]] = frac if end == 0 else sign * frac
                for kk in (r, r + 1):
                    name = f"path{p}.section{kk}.length_mm"
                    x[ctx.index[name]] = max(x[ctx.index[name]] - seg / 2, lmin)
        rows.append(x)
        groups.append(g)
    return rows, groups


def seed_design(spec: Mapping[str, Any], scale_index: int = 0) -> dict[str, float]:
    """The matrix-derived physical seed of a Hydra Studio spec as a named design (no search)."""
    from . import branched_studio as studio

    ctx = studio._context(spec)
    rows, _ = matrix_seed_rows(ctx)
    if not rows:
        raise studio.StudioSpecError("the spec carries no hydra6_three_path seed hint")
    X = studio._fit_cross_lines(ctx, np.clip(np.array(rows), ctx.lo, ctx.hi))
    return studio._design_from_row(ctx, X[int(scale_index)])


# ---------------------------------------------------------------------------
# Legacy /api/filter/design glue (the physical route itself lives in the Studio job API)
# ---------------------------------------------------------------------------

def _legacy_substrate(substrate: Mapping[str, Any] | None) -> dict[str, Any]:
    """Map a legacy filter-spec substrate (er, h_mm, tand, metal_thickness_um) onto the Studio stackup keys."""
    if not substrate:
        return dict(PLA_SUBSTRATE)
    out = {"er": float(substrate["er"]), "h_mm": float(substrate["h_mm"]),
           "tan_d": float(substrate.get("tand", substrate.get("tan_d", PLA_SUBSTRATE["tan_d"]))),
           "t_um": float(substrate.get("metal_thickness_um", substrate.get("t_um", PLA_SUBSTRATE["t_um"]))),
           "sigma_s_per_m": float(substrate.get("sigma_s_per_m", PLA_SUBSTRATE["sigma_s_per_m"]))}
    same = all(abs(out[k] - PLA_SUBSTRATE[k]) < 1e-12 for k in ("er", "h_mm", "tan_d", "t_um"))
    out["id"] = PLA_SUBSTRATE["id"] if same else str(substrate.get("name") or substrate.get("id") or "custom")
    return out


def physical_design_payload(cfg: Mapping[str, Any], *, parse_log: Sequence[str] = ()) -> dict[str, Any]:
    """Response body of the legacy design route for the physical Hydra-6 realization (technology
    ``microstrip_parallel_paths``): the Studio spec, the matrix-derived seed evaluated from its drawn copper, the
    circuit targets and the Studio job request the page hands off to.  No assumed Q, no target-matrix response.

    ``cfg`` is the legacy validated spec (f0_hz, bw_hz, order, return_loss_db, tx_zeros, topology, z0, substrate,
    optional recorded cross_couplings pins).  Raises ``ValueError`` for a requirement the engine rejects.
    """
    from . import branched_studio as studio

    if int(cfg.get("order", 6)) != 6 or str(cfg.get("topology")) != "parallel_3x2_6":
        raise ValueError("the physical Hydra route realizes the six-mode parallel_3x2_6 topology only")
    substrate = _legacy_substrate(cfg.get("substrate"))
    f0, bw, rl = float(cfg["f0_hz"]), float(cfg["bw_hz"]), float(cfg["return_loss_db"])
    zeros = [float(z) for z in cfg.get("tx_zeros") or []]
    z0 = float(cfg.get("z0", 50.0))
    try:
        spec = studio_spec(f0, bw, rl, zeros, substrate, z0)
        design = seed_design(spec)
        candidate = studio.evaluate(spec, design)
        request_spec, search = studio.validate_search_inputs(spec, PRESET_SEARCH)
    except studio.StudioSpecError as exc:
        raise ValueError(f"physical realization rejected: {exc}") from None
    result = circuit_targets(f0, bw, rl, zeros)
    targets = hydra_pcb_targets(result, f0, bw)
    band = spec["mask"]["passbands"][0]
    log = list(parse_log) + [
        "Physical route: three edge-coupled two-resonator microstrip paths between a designable divider and combiner "
        f"on {substrate['id']} (er {substrate['er']:g}, h {substrate['h_mm']:g} mm, tan d {substrate['tan_d']:g}, "
        f"copper {substrate['t_um']:g} um), two drawn interpath lines (Ay-By, Bx-Cy).",
        f"Circuit fit on the drawable graph: {'exact' if result.exact else 'NOT exact'} (dense residual {result.residual:.2e}); "
        "the recorded y-y triple is not needed for this response.",
        f"Derived development mask ({spec['mask']['passbands'][0]['start_hz'] / 1e9:.4f}-{band['stop_hz'] / 1e9:.4f} GHz: "
        f"S21 >= {band['min_s21_db']:g} dB, S11 <= {band['max_s11_db']:g} dB, dissipated <= {band['max_dissipated_fraction']:g}); "
        "user acceptance values are unspecified.",
        f"Seed evaluated from its drawn copper: mask margin {candidate['mask_margin_db']:+.3f} dB, layout "
        f"{'feasible' if candidate['geometry']['layout_feasible'] else 'infeasible'}; the response comes from the "
        "quasi-static network of the drawn widths, gaps and lengths with the substrate loss (no assumed Qu).",
        "Bounded tuning runs as a Filter Studio job (POST /api/filter/studio/jobs with physical.studio_request); "
        "exports come from that job. Not full-wave, not measured.",
    ]
    recorded = cfg.get("cross_couplings")
    return {
        "success": True, "engine": "filterlib", "route": "physical",
        "spec": {**{k: cfg[k] for k in ("f0_hz", "bw_hz", "order", "return_loss_db", "tx_zeros", "topology", "z0") if k in cfg},
                 "technology": PHYSICAL_TECHNOLOGY, "substrate": substrate,
                 "cross_couplings": list(recorded) if recorded else None},
        "physical": {
            "preset_id": PRESET_ID, "studio_spec": request_spec, "candidate": candidate, "targets": targets,
            "topology_decision": copy.deepcopy(TOPOLOGY_DECISION), "case": case(),
            "studio_request": {"spec": request_spec, "search": search},
            "mask_rows": [{"kind": "passband_s21", "name": "S21 floor (derived mask)", "start_hz": band["start_hz"],
                           "stop_hz": band["stop_hz"], "limit_db": band["min_s21_db"]},
                          {"kind": "passband_s11", "name": "S11 ceiling (derived mask)", "start_hz": band["start_hz"],
                           "stop_hz": band["stop_hz"], "limit_db": band["max_s11_db"]}]
                         + [{"kind": "stopband_s21", "name": "S21 stopband ceiling (derived mask)", "start_hz": row["start_hz"],
                             "stop_hz": row["stop_hz"], "limit_db": row["max_s21_db"]} for row in spec["mask"]["stopbands"]],
            "recorded_pins_not_used_by_physical_route": list(recorded) if recorded else [],
        },
        "response": {"f_hz": candidate["frequencies_hz"], "s11_db": candidate["s11_db"], "s21_db": candidate["s21_db"],
                     "s21_phase_deg": candidate["s21_phase_deg"], "z0_ohm": z0, "qu_estimate": None,
                     "source": "quasi-static network of the drawn dimensions and substrate loss; no assumed Q"},
        "ideal_response": None, "geometry": None, "network": None, "evidence": None,
        "design_log": log,
        "fidelity": candidate["fidelity"],
    }


# ---------------------------------------------------------------------------
# Canonical planar HFSS projection (prepared, never launched here)
# ---------------------------------------------------------------------------

def _outline(points: Sequence[Sequence[float]], width: float) -> list[list[float]]:
    """Simple orthogonal outline of a constant-width orthogonal centerline (square corners, flat ends)."""
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        h = width / 2
        if abs(y0 - y1) < 1e-12:
            xa, xb = sorted((x0, x1))
            return [[xa, y0 - h], [xb, y0 - h], [xb, y0 + h], [xa, y0 + h]]
        ya, yb = sorted((y0, y1))
        return [[x0 - h, ya], [x0 + h, ya], [x0 + h, yb], [x0 - h, yb]]
    h = width / 2
    left: list[tuple[float, float]] = []
    right: list[tuple[float, float]] = []

    def normal(a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        n = math.hypot(dx, dy)
        return (-dy / n, dx / n)

    for i, p in enumerate(pts):
        if i == 0:
            nx, ny = normal(pts[0], pts[1])
            left.append((p[0] + nx * h, p[1] + ny * h))
            right.append((p[0] - nx * h, p[1] - ny * h))
        elif i == len(pts) - 1:
            nx, ny = normal(pts[-2], pts[-1])
            left.append((p[0] + nx * h, p[1] + ny * h))
            right.append((p[0] - nx * h, p[1] - ny * h))
        else:
            n1 = normal(pts[i - 1], p)
            n2 = normal(p, pts[i + 1])
            # Orthogonal corner: the offset vertex is the sum of both normals' offsets (miter of a 90-degree turn).
            left.append((p[0] + (n1[0] + n2[0]) * h, p[1] + (n1[1] + n2[1]) * h))
            right.append((p[0] - (n1[0] + n2[0]) * h, p[1] - (n1[1] + n2[1]) * h))
    return [[x, y] for x, y in left + right[::-1]]


def canonical_hfss_geometry(geometry: Mapping[str, Any], *, f0_hz: float, bw_hz: float,
                            substrate_name: str = "PLA") -> dict[str, Any]:
    """Project a Studio candidate geometry onto the canonical planar-filter schema of ``canonical_hfss``.

    Each drawn element becomes one simple orthogonal polygon (strips are rectangles; lines are the outline of their
    centerline), the board is the same outline, both ports become west/east edge ports on the feed lines and the
    substrate carries the stackup constants.  Copper thickness is not representable in that schema (ideal PEC
    sheets), which is one of its declared assumptions.  Nothing is launched.
    """
    from . import branched_studio as studio

    if geometry.get("schema") != studio.GEOMETRY_SCHEMA:
        raise ValueError(f"expected {studio.GEOMETRY_SCHEMA}")
    w, l = float(geometry["board"]["width_mm"]), float(geometry["board"]["height_mm"])
    shapes = []
    for element in geometry["elements"]:
        if element["kind"] == "line":
            points = _outline(element["centerline"], float(element["width_mm"]))
        else:
            (x0, yc), (x1, _) = element["centerline"]
            h = float(element["width_mm"]) / 2
            points = [[x0, yc - h], [x1, yc - h], [x1, yc + h], [x0, yc + h]]
        clipped = [[min(max(round(x, 6), 0.0), w), min(max(round(y, 6), 0.0), l)] for x, y in points]
        shapes.append({"id": element["id"].replace(".", "_"), "type": "polygon", "layer": "top", "points_mm": clipped})
    sub = geometry["substrate"]
    ports = []
    for port in geometry["ports"]:
        edge = "west" if port["direction"] == "-x" else "east"
        ports.append({"id": port["name"], "edge": edge, "x_mm": 0.0 if edge == "west" else w, "y_mm": float(port["y"]),
                      "width_mm": float(port["width_mm"])})
    return {"schema": "metaclaw.filter-geometry/1.0", "units": "mm",
            "board": {"w_mm": w, "l_mm": l},
            "substrate": {"name": substrate_name, "er": float(sub["er"]), "h_mm": float(sub["h_mm"]),
                          "tand": float(sub["tan_d"]), "metal_thickness_um": float(sub["t_um"])},
            "shapes": shapes, "ports": ports, "meta": {"f0_hz": float(f0_hz), "bw_hz": float(bw_hz)}}


def prepare_hfss_simir(spec: Mapping[str, Any], candidate: Mapping[str, Any], *, created_at: str,
                       sweep_points: int = 21) -> dict[str, Any]:
    """Prepare (do not launch) the canonical planar HFSS SimIR of a Hydra candidate's drawn copper."""
    from .canonical_hfss import build_filter_simir

    hint = spec.get("seed") or {}
    geometry = canonical_hfss_geometry(candidate["geometry"], f0_hz=float(hint.get("f0_hz", CASE["f0_hz"])),
                                       bw_hz=float(hint.get("bw_hz", CASE["bw_hz"])),
                                       substrate_name=str(spec["substrate"].get("id", "substrate")))
    prepared = build_filter_simir(geometry, conductor_model="ideal_pec_sheet", created_at=created_at,
                                  sweep_points=sweep_points)
    prepared["launched"] = False
    prepared["note"] = ("prepared canonical planar SimIR of the drawn copper; native execution needs a seat "
                        "allocation, license and the managed HFSS route; no solver ran here")
    return prepared
