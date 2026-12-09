"""Lossy distributed circuits derived from the canonical drawn parameters.

exp(+j omega t), power waves at equal real references. L1 supplies isolated
dispersive lines, losses and ABCD math. K-J quasi-static coupled four-ports
are reduced with their physical open terminals, or stamped into the hairpin
nodal network. These component circuits are neither EM nor calibrated reduced
models. Radiation, material dispersion and unmodelled coupling are omitted.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..branched_network import (NodalNetwork, Substrate as NetworkSubstrate,
                               coupled_lines_y4)
from ..planar_coupled import _attenuation, coupled_section_s, width_step_abcd
from . import microstrip as ms
from .analytic import _join, _through
from .contracts import (ContractError, Evaluation, FilterPhysicalDesign, ModelDomainError,
                        Substrate, pack_s_matrix)
from .drc import check
from .layout import (_check_square_corner, _hairpin_corner_shortening,
                     _layout_options, _metadata, _shoulder_extension, regenerate)
from .networks import (abcd_to_s, passivity_max_singular_value, reciprocity_error,
                       shunt_y_abcd, tline_abcd)


def _substrate(design):
    dielectric = [layer for layer in design.stackup if layer.kind == "dielectric"]
    if len(dielectric) != 1 or dielectric[0].z_bottom_m != 0:
        raise ContractError("circuit supports exactly one dielectric above z=0 ground")
    layer = dielectric[0]
    meta = _metadata(design)
    roughness = meta["requirement"]["substrate"]["roughness_rms_m"]
    # Substrate/1 requires sigma>0; for a physical PEC its geometry uses this
    # harmless positive value, with conductor attenuation explicitly disabled.
    sigma = design.conductivity_s_per_m if design.conductivity_s_per_m is not None else 5.8e7
    sub = Substrate(design.substrate_id, layer.eps_r, layer.tan_delta,
                    layer.z_top_m, design.copper_thickness_m, sigma, roughness)
    sub.validate()
    if sub.tan_delta > .1:
        raise ContractError("circuit small-loss model requires tan_delta <= 0.1")
    return sub


def _propagation(width, sub, f, pec):
    z, ee = ms.microstrip_z0_eeff(width, sub, f)
    if pec:
        if sub.eps_r == 1:
            if sub.tan_delta:
                raise ContractError("eps_r=1 requires tan_delta=0")
            alpha = np.zeros_like(f)
        else:
            zstatic, estatic = ms.microstrip_z0_eeff(width, sub, 0.)
            alpha = _attenuation(f, width, sub.eps_r, np.full_like(f, estatic),
                                 np.full_like(f, zstatic), np.full_like(f, zstatic),
                                 sub.tan_delta, sub.conductivity_s_per_m, False)
    else:
        loss = ms.line_attenuation(width, sub, f)
        alpha = loss["alpha_c"] + loss["alpha_d"]
    return np.asarray(z), alpha + 2j * math.pi * f / ms.C0 * np.sqrt(ee)


def _line(width, length, sub, f, z0, pec):
    z, gamma = _propagation(width, sub, f, pec)
    return abcd_to_s(tline_abcd(z, gamma, length), z0)


def _shoulder(width1, width2, sub, f, z0):
    delta = _shoulder_extension(width1, width2, sub)
    z, ee = ms.microstrip_z0_eeff(max(width1, width2), sub, 0.)
    cap = math.sqrt(ee) / (ms.C0 * z) * delta
    return abcd_to_s(shunt_y_abcd(2j * math.pi * f * cap), z0)


def _hairpin(design, sub, f, z0, pec, warnings):
    """Distributed U circuits, not a coupling matrix replay of synthesis.

    Each adjacent pair of parallel outer arms is an explicit K-J four-port
    over their actual overlap. Bases, excess arms and feeds are dispersive
    lines; each tip has its own open-end extension. The selected corner's
    signed length correction is allocated to the two outer base segments:
    mitres subtract their geometric shortening; squares add w/8 per corner
    as a phase/loss-equivalent isolated line (area rule, not a fitted C).
    Physical bottom-to-top terminal order is (base_i,tip_i,base_j,tip_j)
    for uniform U arms. Alternating orientation requires reversing actual
    terminals and a different pair extraction; it is rejected, not imitated
    by changing the sign of the uniform coupling magnitude.
    Intra-U and non-adjacent coupling are neglected and reported.
    """
    p = design.parameters
    n = sum(key.startswith("l_res_") for key in p)
    w, span = p["w_res_m"], p["span_m"]
    opts = _layout_options(design.topology, _metadata(design).get("options"))
    corner_half = _hairpin_corner_shortening(w, opts["corner_style"])
    if opts["corner_style"] == "square":
        for i in range(1, n+1):
            _check_square_corner(w, p[f"l_res_{i}_m"], sub, f)
    arms = [(p[f"l_res_{i}_m"] - span + 2*corner_half)/2 for i in range(1, n+1)]
    network = NodalNetwork(f, z0_ohm=z0)
    ns = NetworkSubstrate(sub.eps_r, sub.height_m*1e3, sub.tan_delta,
                          sub.copper_thickness_m*1e6, sub.conductivity_s_per_m)

    def line(name, a, b, width, length):
        if length <= 0:
            raise ContractError(f"{name}: nonpositive distributed line length")
        z, gamma = _propagation(width, sub, f, pec)
        network.add_abcd(name, a, b, tline_abcd(z, gamma, length))

    for i in range(n):
        locations = [(0., f"r{i}_left_base"), (span, f"r{i}_right_base")]
        if i == 0:
            locations.append((span/2-p["tap_in_m"], "tap_in"))
        if i == n-1:
            locations.append((span/2+p["tap_out_m"], "tap_out"))
        locations.sort()
        for j, ((x1, a), (x2, b)) in enumerate(zip(locations, locations[1:])):
            length = x2-x1 - (corner_half if j == 0 else 0) - (corner_half if j == len(locations)-2 else 0)
            line(f"r{i}_base_{j}", a, b, w, length)
        for side in ("left", "right"):
            if side == "left" and i > 0 or side == "right" and i < n-1:
                continue
            line(f"r{i}_{side}_arm", f"r{i}_{side}_base", f"r{i}_{side}_tip", w, arms[i])

    for i in range(n-1):
        gap, overlap = p[f"gap_{i+1}_{i+2}_m"], min(arms[i], arms[i+1])
        modal = ms.coupled_even_odd(w, gap, sub, f)
        if not modal["thickness_correction_applied"]:
            warnings.append(f"hairpin pair {i+1}/{i+2}: thickness_correction_applied=False.")
        ends = []
        for r, side in ((i, "right"), (i+1, "left")):
            base, tip = f"r{r}_{side}_base", f"r{r}_{side}_tip"
            end = tip if abs(arms[r]-overlap) < 1e-15 else f"r{r}_{side}_overlap_end"
            ends += [base, end]
            if end != tip:
                line(f"r{r}_{side}_remainder", end, tip, w, arms[r]-overlap)
        y = coupled_lines_y4(f, w, gap, overlap, ns,
                             thickness_model="planar_coupled", conductor_loss=not pec)
        network.add_y(f"pair_{i}", ends, y, kind="coupled_microstrip_four_port")

    z, gamma = _propagation(w, sub, f, pec)
    yend = np.tanh(gamma * ms.open_end_extension_m(w, sub)) / z
    for i in range(n):
        for side in ("left", "right"):
            network.add_y(f"end_{i}_{side}", (f"r{i}_{side}_tip",), yend[:, None, None])

    # Feed dimensions are measured from the actual drawn centreline paths.
    wfeed = p["w_feed_m"]
    yfeed = design.ports[0].reference_plane_xy_m[1]
    def points(role):
        return [xy for poly in design.conductors if poly.role == role for xy in poly.points]
    first, last = points("resonator_1"), points(f"resonator_{n}")
    base = min(xy[1] for xy in first)+w/2
    def centre(vertices):
        xs = [xy[0] for xy in vertices]
        return (min(xs)+max(xs))/2
    xin = centre(first)-p["tap_in_m"]
    xout = centre(last)+p["tap_out_m"]
    bx = design.ports[1].reference_plane_xy_m[0]
    for label, horizontal, tap in (("in", xin, "tap_in"), ("out", bx-xout, "tap_out")):
        line(f"feed_{label}_h", f"port_{label}", f"bend_{label}", wfeed, horizontal)
        line(f"feed_{label}_v", f"bend_{label}", tap, wfeed, base-yfeed)
    network.set_ports("port_in", "port_out")
    if opts["corner_style"] == "square":
        warnings.append("Square corners: first-order area-equivalent excess isolated-line length w/8 per bend, included in phase and attenuation; extra C'=sqrt(eps_eff)/(c*Z) and L' are represented by that line, not a calibrated lumped bend capacitance. Bend radiation/current crowding and tap tee discontinuities neglected.")
    else:
        warnings.append("Mitres use centre-line shortening only; bend capacitance, tap tee discontinuities and feed loading correction neglected.")
    warnings += ["Hairpin distributed adjacent-arm four-port network; intra-U, non-adjacent and base-to-base coupling neglected.",
                 "Uniform orientation: physical bottom-to-top four-port terminals (base_i,tip_i,base_j,tip_j); exp(+j*omega*t), mixed electric/magnetic phase retained. Seed k is a magnitude, not a forced signed matrix element.",
                 "Hairpin seed gap/k and tap/Qe design curves require EM characterization; circuit can differ from the ideal coupling-matrix response."]
    return network.solve().s


def response(design: FilterPhysicalDesign, frequencies_hz) -> Evaluation:
    """Evaluate this drawn layout as circuit_only, with observed invariants.

    Positive finite increasing frequencies are required; finite-metal L1
    skin-depth and geometry domains still apply. DRC errors or a mismatch
    between polygons/ports and their parameterized drawing reject. Arbitrary
    polygon edits have no extracted network and never replay the seed.
    """
    started = time.perf_counter()
    if not isinstance(design, FilterPhysicalDesign):
        raise ContractError("response requires a FilterPhysicalDesign")
    try:
        if np.iscomplexobj(frequencies_hz) or np.asarray(frequencies_hz).dtype.kind == "b":
            raise ValueError("non-real frequencies")
        f = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
    except (TypeError, ValueError) as exc:
        raise ContractError("frequencies_hz must be a positive real axis") from exc
    if f.ndim != 1 or not f.size or not np.all(np.isfinite(f)) or np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ContractError("frequencies_hz must be positive, finite, nonempty and strictly increasing")
    if not design.revision:
        raise ContractError("circuit response requires a finalized design")
    FilterPhysicalDesign.from_dict(design.to_dict())
    regenerated = regenerate(design, {})
    for key in ("parameters", "board_outline", "conductors", "ports", "topology", "synthesis_ref"):
        if getattr(regenerated, key) != getattr(design, key):
            raise ContractError(f"drawn {key} differs from the parameterized layout; circuit extraction unavailable")
    violations = [v for v in check(design) if v["severity"] == "error"]
    if violations:
        raise ContractError("DRC rejects circuit layout: " + "; ".join(v["rule"]+": "+v["message"] for v in violations))
    if design.vias:
        raise ContractError("circuit model for vias is not implemented")
    sub, p = _substrate(design), design.parameters
    z0 = design.ports[0].z0_ohm
    if design.ports[1].z0_ohm != z0 or not math.isfinite(z0) or z0 <= 0:
        raise ContractError("circuit requires equal positive real port references")
    pec = design.conductivity_s_per_m is None
    warnings = ["Component circuit only: radiation, surface waves, connectors and dielectric material dispersion neglected."]
    if pec:
        warnings.append("idealised: no conductor loss")
    topology = design.topology
    if topology not in ("hairpin_bandpass", "stepped_impedance_lowpass", "parallel_coupled_bandpass", "stub_bandstop"):
        raise ContractError(f"unsupported circuit topology {topology!r}")
    try:
        if topology == "hairpin_bandpass":
            s = _hairpin(design, sub, f, z0, pec, warnings)
        else:
            s = _line(p["w_feed_m"], p["l_feed_m"], sub, f, z0, pec)
            if topology == "stepped_impedance_lowpass":
                n = sum(key.startswith("l_section_") for key in p)
                previous = p["w_feed_m"]
                for i in range(1, n+1):
                    w = p[f"w_section_{i}_m"]
                    s = _join(s, _shoulder(previous, w, sub, f, z0))
                    s = _join(s, _line(w, p[f"l_section_{i}_m"], sub, f, z0, pec))
                    previous = w
                s = _join(s, _shoulder(previous, p["w_feed_m"], sub, f, z0))
                warnings.append("First-order open-shoulder shunt capacitance at width steps; inductive current crowding and higher step modes neglected. Not geometry calibrated.")
            elif topology == "parallel_coupled_bandpass":
                nsections = sum(key.startswith("l_coupled_") for key in p)
                previous = p["w_feed_m"]
                for i in range(nsections):
                    w, gap, length = (p[f"{key}_coupled_{i}_m"] for key in ("w", "gap", "l"))
                    # L1 performs domain admission and supplies the thickness
                    # flag before the existing four-port reduction is used.
                    modal = ms.coupled_even_odd(w, gap, sub, f)
                    if not modal["thickness_correction_applied"]:
                        warnings.append(f"coupled_{i}: thickness_correction_applied=False; zero-thickness modal impedance approximation.")
                    step = width_step_abcd(previous, w, f, h_m=sub.height_m, er=sub.eps_r)
                    s = _join(s, abcd_to_s(step, z0))
                    section = coupled_section_s(w, gap, length, f, h_m=sub.height_m, er=sub.eps_r,
                                                t_m=sub.copper_thickness_m, tan_delta=sub.tan_delta,
                                                conductivity_s_m=sub.conductivity_s_per_m, z0_ohm=z0,
                                                include_conductor_loss=not pec, include_open_ends=True)
                    s = _join(s, section)
                    previous = w
                s = _join(s, abcd_to_s(width_step_abcd(previous, p["w_feed_m"], f,
                                                      h_m=sub.height_m, er=sub.eps_r), z0))
                warnings += ["Coupled modes are quasi-static K-J with unequal velocities; modal dispersion and inter-section/non-adjacent coupling neglected.",
                             "Width-step parasitics below ratio 1.5 omitted by the existing bounded step model; four-conductor junction parasitics neglected."]
            elif topology == "stub_bandstop":
                n = sum(key.startswith("l_stub_") for key in p)
                for i in range(1, n+1):
                    w = p[f"w_stub_{i}_m"]
                    z, gamma = _propagation(w, sub, f, pec)
                    length = p[f"l_stub_{i}_m"] + ms.open_end_extension_m(w, sub)
                    # sinh/cosh form gives a finite exact quarter-wave limit.
                    c, y = np.cosh(gamma*length), z0/z*np.sinh(gamma*length)
                    den = 2*c+y
                    block = np.empty((f.size, 2, 2), complex)
                    block[:, 0, 0] = block[:, 1, 1] = -y/den
                    block[:, 0, 1] = block[:, 1, 0] = 2*c/den
                    s = _join(s, block)
                    if i < n:
                        s = _join(s, _line(p["w_feed_m"], p[f"spacing_{i}_m"], sub, f, z0, pec))
                warnings.append("Stub open-end extension included; tee excess capacitance, mutual stub coupling and junction width corrections neglected.")
            s = _join(s, _line(p["w_feed_m"], p["l_feed_m"], sub, f, z0, pec))
    except (ValueError, np.linalg.LinAlgError) as exc:
        # Inputs are validated above, so failures here are this geometry's model limits.
        if isinstance(exc, ModelDomainError):
            raise
        if isinstance(exc, ContractError):
            raise ModelDomainError(str(exc)) from exc
        raise ModelDomainError(f"distributed circuit rejected: {exc}") from exc
    if not np.all(np.isfinite(s)):
        raise ContractError("distributed circuit produced nonfinite S parameters")
    if topology in ("parallel_coupled_bandpass", "hairpin_bandpass") and sub.roughness_rms_m:
        warnings.append("Coupled-arm conductor model assumes smooth metal; modal roughness correction is unavailable.")
    return Evaluation("circuit:filterlib.designer", "1", "circuit", design.revision, "completed",
                      tuple(float(x) for x in f), pack_s_matrix(s), z0,
                      runtime_s={"evaluate": time.perf_counter()-started}, badge="circuit_only",
                      warnings=tuple(warnings), reciprocity_observed=reciprocity_error(s),
                      passivity_max_singular_value=passivity_max_singular_value(s)).validate()
