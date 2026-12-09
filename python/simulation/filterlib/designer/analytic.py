"""Ideal electrical responses of the synthesized network, never drawn copper.

Pozar chs. 2/4/8: lossless TEM two-ports, open stubs, and diagonal-terminal
coupled lines with their unused terminals open. Hairpins use the synchronous
nearest-neighbour coupling matrix of Hong & Lancaster: real symmetric M,
external damping only, and the exact bandpass prototype frequency map. S uses
exp(+j omega t), power waves and equal positive real reference impedances.
No radiation, dispersion, bend/tee, substrate, ohmic or dielectric loss is
included. Distributed periodicity and synthesis approximation errors remain.
"""
from __future__ import annotations

import math
import time
from numbers import Integral
from collections.abc import Mapping

import numpy as np

from .contracts import (ContractError, Evaluation, SynthesisResult, pack_s_matrix,
                        revision_id)
from .networks import (abcd_to_s, passivity_max_singular_value, reciprocity_error,
                       tline_abcd)

ENGINE_VERSION = "1"


def _positive(value, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContractError(f"{name} must be a finite positive real scalar") from exc
    if isinstance(value, (bool, np.bool_)) or np.ndim(value) or not math.isfinite(result) or result <= 0:
        raise ContractError(f"{name} must be a finite positive real scalar")
    return result


def _through(count: int) -> np.ndarray:
    out = np.zeros((count, 2, 2), complex)
    out[:, 0, 1] = out[:, 1, 0] = 1
    return out


def _join(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Two-port Redheffer product avoids cancellation in deep-stopband ABCD."""
    den = 1-a[:, 1, 1]*b[:, 0, 0]
    singular = np.abs(den) <= 4*np.finfo(float).eps
    disconnected = (np.maximum(np.abs(a[:, 0, 1]), np.abs(a[:, 1, 0])) < 1e-14)
    disconnected &= (np.maximum(np.abs(b[:, 0, 1]), np.abs(b[:, 1, 0])) < 1e-14)
    if np.any(singular & ~disconnected):
        raise ContractError("ideal network has an unresolved internal cascade singularity")
    safe = np.where(singular, 1, den)
    out = np.empty_like(a)
    out[:, 0, 0] = a[:, 0, 0]+a[:, 0, 1]*b[:, 0, 0]*a[:, 1, 0]/safe
    out[:, 1, 1] = b[:, 1, 1]+b[:, 1, 0]*a[:, 1, 1]*b[:, 0, 1]/safe
    out[:, 0, 1] = a[:, 0, 1]*b[:, 0, 1]/safe
    out[:, 1, 0] = b[:, 1, 0]*a[:, 1, 0]/safe
    # At a commensurate-line pole, disconnected reflectors retain their
    # exterior reflections; trapped internal modes cannot transmit power.
    out[singular, 0, 0], out[singular, 1, 1] = a[singular, 0, 0], b[singular, 1, 1]
    out[singular, 0, 1] = out[singular, 1, 0] = 0
    return out


def _line(zc: float, theta: np.ndarray, z0: float) -> np.ndarray:
    return abcd_to_s(tline_abcd(zc, 1j*theta, 1.0), z0)


def _open_stub(zc: float, theta: np.ndarray, z0: float) -> np.ndarray:
    # Multiply by cos(theta) to evaluate the quarter-wave short limit without
    # introducing infinite ABCD elements or clipping a physical notch.
    c, s = np.cos(theta), 1j*z0/zc*np.sin(theta)
    den = 2*c+s
    out = np.empty((theta.size, 2, 2), complex)
    out[:, 0, 0] = out[:, 1, 1] = -s/den
    out[:, 0, 1] = out[:, 1, 0] = 2*c/den
    return out


def _coupled(ze: float, zo: float, theta: np.ndarray, z0: float) -> np.ndarray:
    """Open-diagonal TEM pair: Z11=-j*(Ze+Zo)/2*cot(theta).

    Z12=-j*(Ze-Zo)/2*csc(theta). Scale the Z-to-S solve by sin(theta)
    so uncoupled/open limits remain evaluable at integer half wavelengths.
    """
    if ze <= zo:
        raise ContractError("parallel-coupled sections require z0e_ohm > z0o_ohm")
    z_scaled = np.empty((theta.size, 2, 2), complex)
    z_scaled[:, 0, 0] = z_scaled[:, 1, 1] = -.5j*(ze+zo)*np.cos(theta)
    z_scaled[:, 0, 1] = z_scaled[:, 1, 0] = -.5j*(ze-zo)
    reference = z0*np.sin(theta)[:, None, None]*np.eye(2)
    try:
        return np.linalg.solve(z_scaled+reference, z_scaled-reference)
    except np.linalg.LinAlgError as exc:
        raise ContractError("coupled-line scattering conversion is singular") from exc


def _renormalize(s: np.ndarray, old_z0: float, new_z0: float) -> np.ndarray:
    r, ident = new_z0/old_z0, np.eye(2)
    return np.linalg.solve((1+r)*ident+(1-r)*s, (1-r)*ident+(1+r)*s)


def _hairpin(synthesis: SynthesisResult, f: np.ndarray, z0: float, design_z0: float) -> np.ndarray:
    n = synthesis.order
    fbw = _positive(synthesis.fractional_bandwidth, "fractional_bandwidth")
    f0 = _positive(synthesis.center_hz, "center_hz")
    qe_in, qe_out = _positive(synthesis.qe_in, "qe_in"), _positive(synthesis.qe_out, "qe_out")
    if synthesis.couplings is None or len(synthesis.couplings) != n-1:
        raise ContractError("hairpin requires exactly order-1 nearest-neighbour couplings")
    k = np.asarray(synthesis.couplings, dtype=float)
    if not np.all(np.isfinite(k)):
        raise ContractError("hairpin couplings must be finite signed real values")
    m = np.zeros((n, n))
    m[np.arange(n-1), np.arange(1, n)] = k/fbw
    m[np.arange(1, n), np.arange(n-1)] = k/fbw
    w = np.zeros((n, 2))
    w[0, 0], w[-1, 1] = math.sqrt(1/(fbw*qe_in)), math.sqrt(1/(fbw*qe_out))
    s = np.broadcast_to(np.eye(2, dtype=complex), (f.size, 2, 2)).copy()
    valid = f > 0
    x = f[valid]/f0
    omega = (x-1/x)/fbw
    # exp(+j omega t): the real detuning has a negative sign so a passive
    # pole produces decreasing transmission phase and positive delay.
    a = -omega[:, None, None]*np.eye(n)+m+1j*(w @ w.T)
    try:
        s[valid] -= 2j*(w.T @ np.linalg.solve(a, np.broadcast_to(w, (len(x), n, 2))))
    except np.linalg.LinAlgError as exc:
        raise ContractError("hairpin coupling matrix has an undamped singular mode") from exc
    return _renormalize(s, design_z0, z0)


def response(synthesis: SynthesisResult, frequencies_hz, z0_ohm) -> Evaluation:
    """Evaluate one synthesized lossless network as analytic/synthesized.

    The real nonnegative Hz axis must be nonempty and strictly increasing.
    Equal real output references may differ from the synthesis impedance;
    results are then power-wave renormalized, without redesigning the filter.
    Malformed electrical documents reject, without substituting a prototype.
    """
    start = time.perf_counter()
    if not isinstance(synthesis, SynthesisResult):
        raise ContractError("synthesis must be a SynthesisResult")
    try:
        raw = np.asarray(frequencies_hz)
        if np.iscomplexobj(raw):
            raise ValueError("complex frequencies")
        f = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
    except (TypeError, ValueError) as exc:
        raise ContractError("frequencies_hz must be a real nonnegative Hz axis") from exc
    if f.ndim != 1 or not f.size or not np.all(np.isfinite(f)) or np.any(f < 0) or np.any(np.diff(f) <= 0):
        raise ContractError("frequencies_hz must be finite, nonnegative, nonempty and strictly increasing")
    z0 = _positive(z0_ohm, "z0_ohm")
    if isinstance(synthesis.order, bool) or not isinstance(synthesis.order, Integral) or synthesis.order < 1:
        raise ContractError("synthesis.order must be a positive integer")
    if synthesis.prototype not in ("butterworth", "chebyshev"):
        raise ContractError("unsupported synthesis prototype")
    if not isinstance(synthesis.g_values, (tuple, list)) or len(synthesis.g_values) != synthesis.order+2:
        raise ContractError("synthesis requires order+2 g-values including terminations")
    for g in synthesis.g_values:
        _positive(g, "g-value")
    e, topology = synthesis.electrical, synthesis.topology
    if not isinstance(e, Mapping):
        raise ContractError("electrical synthesis must be a mapping")
    try:
        design_z0 = _positive(e["port_z0_ohm"], "electrical.port_z0_ohm")
        if topology == "hairpin_bandpass":
            if synthesis.filter_class != "bandpass":
                raise ContractError("hairpin_bandpass requires a bandpass synthesis")
            s = _hairpin(synthesis, f, z0, design_z0)
            idealization = "Ideal synchronous nearest-neighbour hairpin coupling matrix; no nonlocal coupling, bends, physical feeds or losses."
        else:
            s = _through(f.size)
            fref = _positive(e["reference_frequency_hz"], "electrical.reference_frequency_hz")
            if topology == "stepped_impedance_lowpass":
                if synthesis.filter_class != "lowpass" or len(e["sections"]) != synthesis.order:
                    raise ContractError("stepped_impedance_lowpass requires lowpass and order sections")
                for section in e["sections"]:
                    zc, theta = _positive(section["z0_ohm"], "section.z0_ohm"), _positive(section["theta_rad"], "section.theta_rad")
                    s = _join(s, _line(zc, theta*f/fref, z0))
                idealization = "Ideal TEM stepped-impedance lines; finite electrical lengths retained, no width-step parasitics or material losses."
            elif topology == "parallel_coupled_bandpass":
                if synthesis.filter_class != "bandpass" or len(e["sections"]) != synthesis.order+1:
                    raise ContractError("parallel_coupled_bandpass requires bandpass and order+1 sections")
                for section in e["sections"]:
                    ze, zo = _positive(section["z0e_ohm"], "section.z0e_ohm"), _positive(section["z0o_ohm"], "section.z0o_ohm")
                    theta = _positive(section["theta_rad"], "section.theta_rad")*f/fref
                    s = _join(s, _coupled(ze, zo, theta, z0))
                idealization = "Ideal TEM parallel-coupled sections with equal even/odd phase velocity, open unused terminals and no fringing or material losses."
            elif topology == "stub_bandstop":
                if synthesis.filter_class != "bandstop" or len(e["stubs"]) != synthesis.order or len(e["connecting_lines"]) != synthesis.order-1:
                    raise ContractError("stub_bandstop requires bandstop, order stubs and order-1 connecting lines")
                for i, stub in enumerate(e["stubs"]):
                    if stub["termination"] != "open" or stub["connection"] != "shunt":
                        raise ContractError("stub_bandstop supports shunt open stubs only")
                    zc, theta = _positive(stub["z0_ohm"], "stub.z0_ohm"), _positive(stub["theta_rad"], "stub.theta_rad")
                    s = _join(s, _open_stub(zc, theta*f/fref, z0))
                    if i < synthesis.order-1:
                        line = e["connecting_lines"][i]
                        zc, theta = _positive(line["z0_ohm"], "line.z0_ohm"), _positive(line["theta_rad"], "line.theta_rad")
                        s = _join(s, _line(zc, theta*f/fref, z0))
                idealization = "Ideal TEM quarter-wave shunt open stubs and connecting lines; no tee/open-end fringing or material losses."
            else:
                raise ContractError(f"unsupported analytic topology: {topology!r}")
            turns = _positive(e["load_transformer_turns_ratio"], "load_transformer_turns_ratio")
            transformer = np.array([[[turns, 0.0], [0.0, 1/turns]]], complex)
            s = _join(s, np.broadcast_to(abcd_to_s(transformer, z0), s.shape))
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, ContractError):
            raise
        raise ContractError(f"invalid or incomplete {topology!r} electrical synthesis: {exc}") from exc
    if not np.all(np.isfinite(s)):
        raise ContractError("analytic network produced nonfinite scattering values")
    return Evaluation(engine="analytic:filterlib.designer", engine_version=ENGINE_VERSION,
                      fidelity="analytic", design_revision=revision_id(synthesis.to_dict()),
                      status="completed", frequencies_hz=tuple(float(x) for x in f),
                      s_matrix=pack_s_matrix(s), reference_impedance_ohm=z0,
                      runtime_s={"evaluate": time.perf_counter()-start}, badge="synthesized",
                      qualifications=("ANALYTIC_SUPPORTED",),
                      warnings=(*synthesis.validity_warnings, idealization),
                      reciprocity_observed=reciprocity_error(s),
                      passivity_max_singular_value=passivity_max_singular_value(s)).validate()
