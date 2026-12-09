"""Release-A electrical seeds, not inverse EM or manufactured-filter guarantees.

Series-first g values follow Matthaei, Young & Jones and Pozar, ch. 8.
Coupled-line inverters use Pozar's parallel-coupled-line construction; hairpin
k/Qe use Hong & Lancaster's nearest-neighbour narrowband model. The open-stub
seed matches a bandstop-transformed dual ladder locally about resonance with
quarter-wave impedance inverters (Matthaei ch. 12). See PHYSICS.md for the
derivation and the distinction between quarter-wave sections and half-wave
resonators. Narrowband seeds warn above FBW=0.2, without asserting accuracy.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .contracts import ContractError, FilterRequirement, SynthesisResult
from .prototypes import butterworth_g, chebyshev_g

_CLASSES = {
    "stepped_impedance_lowpass": "lowpass",
    "parallel_coupled_bandpass": "bandpass",
    "hairpin_bandpass": "bandpass",
    "stub_bandstop": "bandstop",
}


def synthesize(requirement: FilterRequirement, topology: str, prototype: str,
               order: int) -> SynthesisResult:
    """Create a deterministic SI electrical seed for one supported topology.

    Butterworth cutoff is its -3.0103 dB prototype edge; Chebyshev cutoff is
    its ripple edge. Distributed approximations can shift either edge. The
    caller must examine the returned warnings and evaluated response. No
    substrate, geometrical feasibility, loss, or stopband compliance is inferred.
    """
    if not isinstance(requirement, FilterRequirement):
        raise ContractError("requirement must be a FilterRequirement")
    # Ripple has no meaning for Butterworth. Validate every applicable field
    # without imposing the shared contract's Chebyshev-only positive ripple.
    (replace(requirement, ripple_db=0.1) if prototype == "butterworth" else requirement).validate()
    if topology not in _CLASSES:
        raise ContractError(f"unsupported Release-A topology: {topology!r}")
    if requirement.filter_class != _CLASSES[topology]:
        raise ContractError(f"{topology} requires filter_class={_CLASSES[topology]}")
    if prototype == "butterworth":
        g = butterworth_g(order)
        ripple = 0.0
    elif prototype == "chebyshev":
        ripple = float(requirement.ripple_db)
        g = chebyshev_g(order, ripple)
    else:
        raise ContractError(f"unsupported prototype: {prototype!r}")
    order = len(g)-2
    z0 = float(requirement.port_z0_ohm)
    assumptions = [
        "Lossless electrical synthesis; substrate losses and physical dimensions are not evaluated.",
        "g0=1; g1..gN are alternating series-L/shunt-C lowpass elements; gN+1 is the load resistance ratio.",
        ("Butterworth uses a -3.01029995664 dB normalized cutoff and ignores requirement.ripple_db."
         if prototype == "butterworth" else
         "Chebyshev type I uses requirement.ripple_db at the normalized ripple edge."),
    ]
    equations = [
        ("g_i=2 sin((2i-1) pi/(2N)), g0=gN+1=1 (Butterworth)."
         if prototype == "butterworth" else
         "beta=2 asinh(1/sqrt(10^(Rp/10)-1)); gamma=sinh(beta/(2N)); "
         "g1=2 a1/gamma; gi=4 a[i-1] ai/(b[i-1] g[i-1]); "
         "ai=sin((2i-1)pi/(2N)); bi=gamma^2+sin(i*pi/N)^2; "
         "gN+1=1 for odd N, coth(beta/4)^2 for even N."),
    ]
    warnings: list[str] = []
    electrical: dict = {"port_z0_ohm": z0, "load_transformer_turns_ratio": math.sqrt(g[-1])}
    center = fbw = cutoff = None
    couplings = None
    qe_in = qe_out = None
    if topology == "stepped_impedance_lowpass":
        cutoff = float(requirement.passband_high_hz)
        high, low = 2.4*z0, 0.4*z0
        sections = tuple({
            "index": i, "kind": "high_z_series_l" if i % 2 else "low_z_shunt_c",
            "z0_ohm": high if i % 2 else low,
            "theta_rad": gi*z0/high if i % 2 else gi*low/z0,
        } for i, gi in enumerate(g[1:-1], 1))
        electrical.update(z_high_ohm=high, z_low_ohm=low, sections=sections,
                          reference_frequency_hz=cutoff)
        equations += ["L_i=g_i Z0/omega_c (odd i); C_i=g_i/(Z0 omega_c) (even i).",
                      "theta_i=g_i Z0/Zhigh (odd i); theta_i=g_i Zlow/Z0 (even i); theta(f)=theta_i*f/fc."]
        assumptions.append("Chosen impedances: Zhigh=2.4*Z0 and Zlow=0.4*Z0; physical width feasibility is a later gate.")
        warnings.append("Short-line L/C seed; TEM sections retain parasitic L and C, so cutoff/ripple can shift. No edge retuning is applied.")
        if any(s["theta_rad"] > math.pi/4 for s in sections):
            warnings.append("At least one section exceeds beta*l=pi/4 at cutoff; the short-line approximation is outside its recommended range.")
    else:
        lo, hi = float(requirement.passband_low_hz), float(requirement.passband_high_hz)
        center = math.sqrt(lo)*math.sqrt(hi)
        fbw = (hi-lo)/center
        if not math.isfinite(fbw) or fbw <= 0:
            raise ContractError("band edges must give a finite positive fractional bandwidth")
        electrical.update(reference_frequency_hz=center, band_edges_hz=(lo, hi))
        equations.append("f0=sqrt(f1*f2); FBW=(f2-f1)/f0; x=f/f0 (geometric centre).")
        if fbw > 0.2:
            warnings.append("FBW exceeds 20%; narrowband synthesis accuracy is not established. Inspect the actual ideal network response and require EM calibration.")
        if topology in ("parallel_coupled_bandpass", "hairpin_bandpass"):
            couplings = tuple(fbw/math.sqrt(g[i]*g[i+1]) for i in range(1, order))
            qe_in, qe_out = g[0]*g[1]/fbw, g[-2]*g[-1]/fbw
            equations.append("k[i,i+1]=FBW/sqrt(g_i*g_i+1); Qe_in=g0*g1/FBW; Qe_out=gN*gN+1/FBW.")
        if topology == "parallel_coupled_bandpass":
            jz = [math.sqrt(math.pi*fbw/(2*g[0]*g[1]))]
            jz += [math.pi*fbw/(2*math.sqrt(g[i]*g[i+1])) for i in range(1, order)]
            jz.append(math.sqrt(math.pi*fbw/(2*g[-2]*g[-1])))
            sections = tuple({"index": i, "j_siemens": v/z0, "j_z0": v,
                              "z0e_ohm": z0*(1+v+v*v), "z0o_ohm": z0*(1-v+v*v),
                              "theta_rad": math.pi/2} for i, v in enumerate(jz))
            electrical.update(sections=sections, resonator_theta_rad=math.pi,
                              load_transformer_turns_ratio=1.0)
            equations += ["J01*Z0=sqrt(pi*FBW/(2*g0*g1)); JN,N+1*Z0=sqrt(pi*FBW/(2*gN*gN+1)).",
                          "Ji,i+1*Z0=pi*FBW/(2*sqrt(gi*gi+1)); Z0e,o=Z0*(1 +/- J*Z0+(J*Z0)^2).",
                          "N+1 coupled sections have theta(f0)=pi/2; N composite resonators have theta(f0)=pi."]
            assumptions.append("Ideal TEM even/odd modes have equal phase velocity; diagonal terminals form the two-port and the other two are open.")
            warnings.append("Parallel-coupled J-inverter seed is a narrowband approximation, not an exact Chebyshev distributed response; spurious passbands are retained.")
        elif topology == "hairpin_bandpass":
            matrix = [[0.0]*order for _ in range(order)]
            for i, k in enumerate(couplings):
                matrix[i][i+1] = matrix[i+1][i] = k/fbw
            electrical.update(coupling_matrix_normalized=tuple(tuple(row) for row in matrix),
                              resonator_theta_rad=math.pi, resonator_z0_ohm=z0,
                              load_transformer_turns_ratio=1.0)
            equations.append("M[i,i+1]=k[i,i+1]/FBW; r_in,out=1/(FBW*Qe_in,out); Omega=(x-1/x)/FBW.")
            assumptions.append("Synchronous half-wave hairpins; signed positive nearest-neighbour coupling only, no cross coupling or bend/feed parasitics.")
            warnings.append("k and Qe specify electrical targets only; gap/tap mapping requires characterized geometries and is not closed form.")
        else:
            stubs = tuple({"index": i, "termination": "open", "connection": "shunt",
                           "z0_ohm": 4*z0/(math.pi*fbw*gi), "theta_rad": math.pi/2}
                          for i, gi in enumerate(g[1:-1], 1))
            lines = tuple({"index": i, "z0_ohm": z0, "theta_rad": math.pi/2}
                          for i in range(1, order))
            electrical.update(stubs=stubs, connecting_lines=lines)
            equations += ["Dual bandstop ladder: Y_i or Z_i/Z0^2=-j*g_i*FBW/(Z0*(x-1/x)).",
                          "Open stub Y=j*tan(pi*x/2)/Zstub ~ -j*4/(pi*Zstub*(x-1/x)); Zstub_i=4*Z0/(pi*FBW*g_i).",
                          "Connecting line: Zc=Z0, theta(f0)=pi/2; at f0 it inverts impedance, converting alternate ladder arms to shunt stubs."]
            assumptions.append("Bandstop passband_low/high denote the two passband edges bounding the rejected notch, not a passed interval.")
            warnings += ["Quarter-wave open-stub seed uses only local resonance slope matching and ideal impedance inverters; specified bandwidth/ripple are approximate.",
                         "Narrow stopbands may require impractically high stub impedance; no geometric or manufacturing feasibility is implied."]
    if g[-1] != 1 and topology in ("stepped_impedance_lowpass", "stub_bandstop"):
        assumptions.append("Even-order Chebyshev includes an ideal output transformer of turns sqrt(gN+1) to an equal Z0 port; physical matching is not synthesized.")
        warnings.append("An ideal end transformer is required for the even-order Chebyshev termination; a bare trace layout does not implement it.")
    def finite_values(value):
        if isinstance(value, dict):
            return all(finite_values(v) for v in value.values())
        if isinstance(value, (tuple, list)):
            return all(finite_values(v) for v in value)
        return math.isfinite(value) if isinstance(value, (float, int)) else True

    if not finite_values(electrical) or not finite_values((couplings, qe_in, qe_out)):
        raise ContractError("electrical synthesis exceeds the finite numerical range")
    return SynthesisResult(filter_class=requirement.filter_class, prototype=prototype,
                           order=order, ripple_db=ripple, g_values=g, center_hz=center,
                           fractional_bandwidth=fbw, cutoff_hz=cutoff, couplings=couplings,
                           qe_in=qe_in, qe_out=qe_out, electrical=electrical,
                           equations=tuple(equations), assumptions=tuple(assumptions),
                           validity_warnings=tuple(warnings), topology=topology)
