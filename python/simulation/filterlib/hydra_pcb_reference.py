"""Independent same-geometry component-model reference for Filter Studio candidates (scikit-rf assembly).

The reference reads a candidate's *exported CAD copper* (YAML export, or DXF plus the spec) through
``branched_studio.read_candidate_geometry`` - never the engine's internal batch state, the candidate's stored design
record or its stored responses - and assembles the same physical network a second way:

* scattering-parameter assembly with ``skrf.circuit.Circuit`` (ideal multi-port junction nodes at the divider,
  combiner and cross-line taps) instead of the engine's nodal-admittance stamps and Kron reduction;
* single microstrip lines from ``skrf.media.MLine`` quasi-static Hammerstad-Jensen impedance and effective
  permittivity (scikit-rf's own implementation, dispersion and frequency-dependent dielectric models off);
* coupled sections as an explicit even/odd superposition of two ``DefinedGammaZ0`` mode lines into a four-port
  whose two open terminals are closed by open-end stubs through the circuit solver (the engine eliminates them in
  closed form);
* the published Kirschning-Jansen even/odd modal values, the Hammerstad open-end extension and the dielectric plus
  smooth-copper attenuation from the scalar :mod:`filterlib.planar_coupled` closed forms (the same equations the
  engine vectorizes; they are the component model itself and are shared on purpose).

Label: independent component-model implementation of the same geometry, material and ports.  It is not a
full-wave simulation and not a measurement; agreement establishes that the engine assembles and evaluates the
declared quasi-static model correctly, not that a printed board behaves this way.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from . import planar_coupled as pc

__all__ = ["REFERENCE_ID", "reference_sparameters", "compare_with_engine"]

REFERENCE_ID = "scikit-rf-circuit-even-odd-reference-1"
FEED_MM = 5.0


def _skrf():
    import numpy.typing  # noqa: F401  (scikit-rf expects numpy.typing to be importable)
    import skrf
    from skrf.circuit import Circuit
    from skrf.media import DefinedGammaZ0, MLine

    return skrf, Circuit, DefinedGammaZ0, MLine


def _width_for_impedance(z_ohm: float, h_m: float, er: float) -> float:
    lo, hi = 0.05 * h_m, 20.0 * h_m
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if pc._single_static(mid, h_m, er)[0] > z_ohm:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _grid(spec: Mapping[str, Any]) -> np.ndarray:
    base = np.linspace(spec["f_start_hz"], spec["f_stop_hz"], spec["points"])
    edges = [b[k] for key in ("passbands", "stopbands") for b in spec["mask"][key] for k in ("start_hz", "stop_hz")]
    return np.unique(np.r_[base, edges])


SINGLE_LINE_MODELS = ("planar_coupled", "mline")


class _Builder:
    def __init__(self, spec: Mapping[str, Any], single_line_model: str = "planar_coupled"):
        skrf, Circuit, DefinedGammaZ0, MLine = _skrf()
        self.skrf, self.Circuit, self.DefinedGammaZ0, self.MLine = skrf, Circuit, DefinedGammaZ0, MLine
        if single_line_model not in SINGLE_LINE_MODELS:
            raise ValueError(f"single_line_model must be one of {SINGLE_LINE_MODELS}")
        self.single_line_model = single_line_model
        sub = spec["substrate"]
        self.er, self.h, self.t = float(sub["er"]), float(sub["h_mm"]) * 1e-3, float(sub["t_um"]) * 1e-6
        self.tand, self.sigma = float(sub["tan_d"]), float(sub.get("sigma_s_per_m", 5.8e7))
        self.z0 = float(spec["z0_ohm"])
        self.f = _grid(spec)
        self.frequency = skrf.Frequency.from_f(self.f, unit="hz")
        band = max(spec["mask"]["passbands"], key=lambda b: b["stop_hz"] - b["start_hz"])
        self.f_center = math.sqrt(band["start_hz"] * band["stop_hz"])
        self.w_ref = _width_for_impedance(self.z0, self.h, self.er)
        _, ee_ref = pc._single_static(self.w_ref, self.h, self.er)
        self.lam_g = pc.C0 / (self.f_center * math.sqrt(ee_ref))
        self.count = 0
        self.networks: list = []

    def _name(self, stem: str) -> str:
        self.count += 1
        return f"{stem}_{self.count}"

    def line(self, width_m: float, length_m: float, stem: str):
        """Lossy microstrip two-port on a ``DefinedGammaZ0`` medium.

        ``single_line_model="planar_coupled"`` takes the quasi-static impedance and effective permittivity from the
        scalar Hammerstad-Jensen closed form of :mod:`filterlib.planar_coupled`; ``"mline"`` takes them from
        scikit-rf's own ``MLine`` implementation (dispersion and frequency-dependent dielectric models off), whose
        constants differ from the engine's at the 1e-8 ohm level - a difference the resonant network amplifies to
        about 1e-6 in S, which is why it is a diagnostic variant rather than the primary reference.  The dielectric
        plus smooth-copper attenuation is the ``planar_coupled`` closed form in both cases.
        """
        if self.single_line_model == "mline":
            ml = self.MLine(frequency=self.frequency, z0_port=self.z0, w=width_m, h=self.h, t=None, ep_r=self.er,
                            disp="none", diel="frequencyinvariant", tand=0.0, rho=None)
            z = np.broadcast_to(np.real(np.atleast_1d(ml.z0)), self.f.shape)
            ee = np.broadcast_to(np.real(np.atleast_1d(ml.ep_reff)), self.f.shape)
        else:
            z_s, ee_s = pc._single_static(width_m, self.h, self.er)
            z = np.full(self.f.shape, z_s)
            ee = np.full(self.f.shape, ee_s)
        alpha = pc._attenuation(self.f, width_m, self.er, ee, z, z, self.tand, self.sigma, True)
        beta = 2 * np.pi * self.f / pc.C0 * np.sqrt(ee)
        media = self.DefinedGammaZ0(frequency=self.frequency, z0_port=self.z0, z0=z, gamma=alpha + 1j * beta)
        net = media.line(length_m, unit="m", name=self._name(stem))
        self.networks.append(net)
        return net

    def open_stub(self, width_m: float, stem: str):
        """One-port open-end model: a short open stub of the Hammerstad extension on the strip's own line."""
        z, ee = pc._single_static(width_m, self.h, self.er)
        alpha = pc._attenuation(self.f, width_m, self.er, np.full(self.f.shape, ee), np.full(self.f.shape, z),
                                np.full(self.f.shape, z), self.tand, self.sigma, True)
        beta = 2 * np.pi * self.f / pc.C0 * math.sqrt(ee)
        media = self.DefinedGammaZ0(frequency=self.frequency, z0_port=self.z0, z0=z, gamma=alpha + 1j * beta)
        extension = pc.open_end_extension(width_m, self.h, self.er)
        net = media.line(extension, unit="m") ** media.open()
        net.name = self._name(stem)
        self.networks.append(net)
        return net

    def coupled_four_port(self, width_m: float, gap_m: float, length_m: float, stem: str):
        """Even/odd superposition four-port; ports (0: a-left, 1: a-right, 2: b-left, 3: b-right)."""
        modal = pc.coupled_line_modal(width_m, gap_m, self.f, h_m=self.h, er=self.er, t_m=0.0)
        ze, zo, ee, eo = (np.broadcast_to(np.asarray(modal[k], dtype=float), self.f.shape)
                          for k in ("ze", "zo", "eps_even", "eps_odd"))
        z_avg = (ze + zo) / 2
        ae = pc._attenuation(self.f, width_m, self.er, ee, ze, z_avg, self.tand, self.sigma, True)
        ao = pc._attenuation(self.f, width_m, self.er, eo, zo, z_avg, self.tand, self.sigma, True)
        even = self.DefinedGammaZ0(frequency=self.frequency, z0_port=self.z0, z0=ze,
                                   gamma=ae + 1j * 2 * np.pi * self.f / pc.C0 * np.sqrt(ee)).line(length_m, unit="m").s
        odd = self.DefinedGammaZ0(frequency=self.frequency, z0_port=self.z0, z0=zo,
                                  gamma=ao + 1j * 2 * np.pi * self.f / pc.C0 * np.sqrt(eo)).line(length_m, unit="m").s
        s = np.empty(self.f.shape + (4, 4), dtype=complex)
        through = (even + odd) / 2
        coupled = (even - odd) / 2
        s[:, 0:2, 0:2] = through
        s[:, 2:4, 2:4] = through
        s[:, 0:2, 2:4] = coupled
        s[:, 2:4, 0:2] = coupled
        net = self.skrf.Network(frequency=self.frequency, s=s, z0=self.z0, name=self._name(stem))
        self.networks.append(net)
        return net

    def port(self, name: str):
        return self.Circuit.Port(self.frequency, name, z0=self.z0)


def reference_sparameters(spec: Mapping[str, Any], design: Mapping[str, Any],
                          single_line_model: str = "planar_coupled") -> dict[str, Any]:
    """Complex two-port S-parameters of a Studio design assembled independently with scikit-rf.

    ``design`` must be the physical design read back from exported CAD (``read_candidate_geometry``); this function
    reads only the design's dimension keys and the spec's substrate, ports, grid and topology.
    """
    b = _Builder(spec, single_line_model)
    topo = spec["topology"]
    if topo["kind"] != "parallel_paths":
        raise ValueError("the reference assembles parallel_paths designs")
    P = topo["paths"]
    N = list(topo["resonators_per_path"])
    cross = [(c["a"]["path"], c["a"]["resonator"], c["b"]["path"], c["b"]["resonator"]) for c in topo["cross_couplings"]]
    taps = {(pa, ra): i for i, (pa, ra, pb, rb) in enumerate(cross)}
    taps.update({(pb, rb): i for i, (pa, ra, pb, rb) in enumerate(cross)})
    dmode, pmode = topo["divider"]["mode"], topo["phase"]["mode"]
    if dmode != "free" or pmode != "free":
        raise ValueError("the reference covers free divider and phase modes")
    p1, p2 = b.port("P1"), b.port("P2")
    feed_in = b.line(b.w_ref, FEED_MM * 1e-3, "feed_in")
    feed_out = b.line(b.w_ref, FEED_MM * 1e-3, "feed_out")
    connections: list[list[tuple[Any, int]]] = [[(p1, 0), (feed_in, 0)], [(p2, 0), (feed_out, 1)]]
    j1 = [(feed_in, 1)]
    j2 = [(feed_out, 0)]
    tap_nodes: dict[tuple[int, int], list[tuple[Any, int]]] = {}
    for p in range(P):
        wb = float(design[f"path{p}.branch_width_mm"]) * 1e-3
        lb = float(design[f"path{p}.branch_length_mm"]) * 1e-3
        branch_in = b.line(wb, lb, f"path{p}_branch_in")
        j1.append((branch_in, 0))
        head = (branch_in, 1)
        phase_len = max(float(design[f"path{p}.phase_deg"]), 0.0) / 360.0 * b.lam_g
        if phase_len > 0:
            phase = b.line(b.w_ref, phase_len, f"path{p}_phase")
            connections.append([head, (phase, 0)])
            head = (phase, 1)
        n = N[p] + 1
        for k in range(n):
            w = float(design[f"path{p}.section{k}.width_mm"]) * 1e-3
            g = float(design[f"path{p}.section{k}.gap_mm"]) * 1e-3
            length = float(design[f"path{p}.section{k}.length_mm"]) * 1e-3
            section = b.coupled_four_port(w, g, length, f"path{p}_section{k}")
            open_a = b.open_stub(w, f"path{p}_section{k}_open_a")
            open_b = b.open_stub(w, f"path{p}_section{k}_open_b")
            # Diagonal section: in at a-left (0), out at b-right (3); a-right (1) and b-left (2) are open ends.
            connections.append([head, (section, 0)])
            connections.append([(section, 1), (open_a, 0)])
            connections.append([(section, 2), (open_b, 0)])
            head = (section, 3)
            if k < n - 1 and (p, k) in taps:
                seg = float(design[f"path{p}.resonator{k}.tap_segment_mm"]) * 1e-3
                offset = float(design[f"path{p}.resonator{k}.tap_offset_mm"]) * 1e-3
                w_next = float(design[f"path{p}.section{k + 1}.width_mm"]) * 1e-3
                w_seg = (w + w_next) / 2
                first = b.line(w_seg, max(seg / 2 + offset, 1e-12), f"path{p}_tap{k}_a")
                second = b.line(w_seg, max(seg / 2 - offset, 1e-12), f"path{p}_tap{k}_b")
                connections.append([head, (first, 0)])
                tap_nodes[(p, k)] = [(first, 1), (second, 0)]
                head = (second, 1)
        branch_out = b.line(wb, lb, f"path{p}_branch_out")
        connections.append([head, (branch_out, 0)])
        j2.append((branch_out, 1))
    for c, (pa, ra, pb, rb) in enumerate(cross):
        wc = float(design[f"cross{c}.line_width_mm"]) * 1e-3
        lc = float(design[f"cross{c}.line_length_mm"]) * 1e-3
        line = b.line(wc, lc, f"cross{c}")
        tap_nodes[(pa, ra)].append((line, 0))
        tap_nodes[(pb, rb)].append((line, 1))
    connections.append(j1)
    connections.append(j2)
    connections.extend(tap_nodes.values())
    circuit = b.Circuit(connections)
    s = circuit.network.s
    return {"reference": REFERENCE_ID, "single_line_model": single_line_model, "frequencies_hz": b.f, "s": s,
            "z0_ohm": b.z0, "elements": len(b.networks),
            "label": ("independent component-model implementation (scikit-rf Circuit assembly, even/odd coupled "
                      "four-ports closed by open-end stubs, "
                      + ("scikit-rf MLine" if single_line_model == "mline" else "planar_coupled scalar")
                      + " single-line constants, planar_coupled closed forms); not full-wave, not measured")}


def engine_touchstone(spec: Mapping[str, Any], candidate: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies and complex (F, 2, 2) S-matrix from the engine's Touchstone export of a candidate."""
    from . import branched_studio as studio

    body, _, _ = studio.export_candidate(spec, candidate, "s2p")
    rows = [line.split() for line in body.decode("ascii").splitlines() if line and not line.startswith(("!", "#"))]
    data = np.array([[float(v) for v in r] for r in rows])
    f_engine = data[:, 0]
    engine = np.empty((f_engine.size, 2, 2), dtype=complex)
    engine[:, 0, 0] = data[:, 1] + 1j * data[:, 2]
    engine[:, 1, 0] = data[:, 3] + 1j * data[:, 4]
    engine[:, 0, 1] = data[:, 5] + 1j * data[:, 6]
    engine[:, 1, 1] = data[:, 7] + 1j * data[:, 8]
    return f_engine, engine


def compare_with_engine(spec: Mapping[str, Any], design: Mapping[str, Any], *, tolerance: float = 1e-6,
                        single_line_model: str = "planar_coupled") -> dict[str, Any]:
    """Compare the reference assembly of a read-back design with the engine's Touchstone of that same design.

    The engine side is ``evaluate(spec, design)`` exported as Touchstone, so both sides see identical dimensions;
    the six-decimal CAD rounding between an original candidate and its read-back design is a separate,
    separately reported effect (``read_candidate_geometry`` round trips).
    """
    from . import branched_studio as studio

    f_engine, engine = engine_touchstone(spec, studio.evaluate(spec, design))
    ref = reference_sparameters(spec, design, single_line_model)
    if ref["frequencies_hz"].shape != f_engine.shape or np.max(np.abs(ref["frequencies_hz"] - f_engine)) > 1e-3:
        raise ValueError("the reference and engine frequency grids differ")
    delta = np.abs(ref["s"] - engine)
    return {"reference": ref["reference"], "single_line_model": single_line_model, "label": ref["label"],
            "points": int(f_engine.size), "max_abs_delta": float(delta.max()),
            "max_abs_delta_by_parameter": {"S11": float(delta[:, 0, 0].max()), "S21": float(delta[:, 1, 0].max()),
                                           "S12": float(delta[:, 0, 1].max()), "S22": float(delta[:, 1, 1].max())},
            "tolerance": float(tolerance), "within_tolerance": bool(delta.max() <= tolerance),
            "engine_reciprocity_max_abs": float(np.max(np.abs(engine[:, 0, 1] - engine[:, 1, 0]))),
            "reference_reciprocity_max_abs": float(np.max(np.abs(ref["s"][:, 0, 1] - ref["s"][:, 1, 0])))}
