"""RF Calculator Suite — core computation engine for common RF engineering calculations.

Every function takes physical parameters and returns results with units.
Designed to be called from the web API and chained by the LLM.

Usage::

    from rf_calc import (
        microstrip_impedance, impedance_matching, link_budget,
        noise_figure_cascade, filter_synthesis, ladder_abcd_sparams,
        free_space_path_loss, skin_depth, wavelength_freq, radar_range,
        s_param_convert,
    )
"""

from __future__ import annotations
import math
from metaclaw_core.rf_transmission_lines import (
    grounded_coplanar_waveguide, synthesize_grounded_coplanar_waveguide,
    parse_grounded_cpw_query,
)
import cmath
from typing import Any, Dict, List, Optional, Tuple, Union

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
C0 = 299792458.0       # speed of light m/s
MU0 = 4e-7 * math.pi   # permeability of free space H/m
EPS0 = 8.854187817e-12  # permittivity of free space F/m
Z0_FREE = 376.73        # free-space impedance ohm
K_BOLTZMANN = 1.380649e-23  # J/K
T0 = 290.0              # reference temperature K

# ---------------------------------------------------------------------------
# Substrate material database
# ---------------------------------------------------------------------------
SUBSTRATES: Dict[str, Dict[str, float]] = {
    "FR4":            {"eps_r": 4.4,  "tan_d": 0.020, "h_mm": 1.6},
    "Rogers RO4003C": {"eps_r": 3.55, "tan_d": 0.0027, "h_mm": 0.508},
    "Rogers RO4350B": {"eps_r": 3.66, "tan_d": 0.0037, "h_mm": 0.508},
    "Rogers RT5880":  {"eps_r": 2.20, "tan_d": 0.0009, "h_mm": 0.787},
    "Rogers RO3003":  {"eps_r": 3.00, "tan_d": 0.0013, "h_mm": 0.508},
    "F4B":            {"eps_r": 2.65, "tan_d": 0.002,  "h_mm": 3.0},
    "Alumina":        {"eps_r": 9.8,  "tan_d": 0.0001, "h_mm": 0.635},
    "PLA":            {"eps_r": 2.55, "tan_d": 0.01,   "h_mm": 1.0},
    "ABS":            {"eps_r": 2.9,  "tan_d": 0.005,  "h_mm": 2.0},
}

METALS: Dict[str, float] = {  # conductivity S/m
    "copper": 5.8e7, "aluminum": 3.77e7, "gold": 4.1e7,
    "silver": 6.3e7, "steel": 1.45e6, "tin": 8.7e6,
}


# ===================================================================
# 1. Transmission Line Calculators
# ===================================================================

def microstrip_impedance(w_mm: float, h_mm: float, eps_r: float, t_mm: float = 0.035,
                          freq_ghz: float = 1.0) -> Dict[str, float]:
    """Microstrip characteristic impedance and effective permittivity.

    Uses Hammerstad-Jensen equations with frequency dispersion (Kirschning-Jansen).

    Args:
        w_mm: Trace width in mm
        h_mm: Substrate height in mm
        eps_r: Substrate relative permittivity
        t_mm: Copper thickness in mm
        freq_ghz: Operating frequency in GHz

    Returns:
        Dict with Z0, eps_eff, wavelength_mm, phase_velocity, loss_db_per_mm
    """
    w = w_mm / 1000  # convert to metres
    h = h_mm / 1000
    t = t_mm / 1000
    u = w / h

    # Effective width correction for finite thickness
    if t > 0:
        delta_w = (t / math.pi) * (1 + math.log(4 * math.e / math.sqrt((t/h)**2 + (t/(w * math.pi + 1.1 * t * math.pi))**2)))
        u_eff = u + delta_w / h
    else:
        u_eff = u

    # Hammerstad-Jensen: eps_eff (static)
    a = 1 + (1/49) * math.log((u_eff**4 + (u_eff/52)**2) / (u_eff**4 + 0.432)) + (1/18.7) * math.log(1 + (u_eff/18.1)**3)
    b = 0.564 * ((eps_r - 0.9) / (eps_r + 3))**0.053
    eps_eff = (eps_r + 1) / 2 + (eps_r - 1) / 2 * (1 + 10 / u_eff)**(-a * b)

    # Z0 (static)
    f_u = 6 + (2 * math.pi - 6) * math.exp(-(30.666 / u_eff)**0.7528)
    z0 = (Z0_FREE / (2 * math.pi * math.sqrt(eps_eff))) * math.log(f_u / u_eff + math.sqrt(1 + (2/u_eff)**2))

    # Wavelength and phase velocity
    wavelength = C0 / (freq_ghz * 1e9 * math.sqrt(eps_eff))
    v_phase = C0 / math.sqrt(eps_eff)

    # Conductor loss (approximate)
    rs = math.sqrt(math.pi * freq_ghz * 1e9 * MU0 / 5.8e7)  # surface resistance (copper)
    alpha_c = rs / (z0 * w) if w > 0 else 0  # Np/m
    # Dielectric loss
    tan_d = 0.02  # default, override with substrate
    alpha_d = (math.pi * freq_ghz * 1e9 * math.sqrt(eps_eff) * tan_d) / C0 * (eps_r / eps_eff) * ((eps_eff - 1) / (eps_r - 1)) if eps_r > 1 else 0
    total_loss_db_per_mm = (alpha_c + alpha_d) * 8.686 / 1000  # dB/mm

    return {
        "Z0_ohm": round(z0, 2),
        "eps_eff": round(eps_eff, 4),
        "wavelength_mm": round(wavelength * 1000, 3),
        "phase_velocity_mps": round(v_phase, 0),
        "loss_db_per_mm": round(total_loss_db_per_mm, 6),
        "w_mm": w_mm, "h_mm": h_mm, "eps_r": eps_r, "freq_ghz": freq_ghz,
    }


def microstrip_width(z0_target: float, h_mm: float, eps_r: float,
                      t_mm: float = 0.035) -> Dict[str, float]:
    """Compute microstrip width for a target impedance.

    Iterative solution using bisection on microstrip_impedance().
    """
    lo, hi = 0.01, 100.0  # mm
    for _ in range(100):
        mid = (lo + hi) / 2
        result = microstrip_impedance(mid, h_mm, eps_r, t_mm)
        if result["Z0_ohm"] > z0_target:
            lo = mid
        else:
            hi = mid
        if abs(result["Z0_ohm"] - z0_target) < 0.01:
            break
    result["target_Z0"] = z0_target
    return result


# ===================================================================
# 2. Impedance Matching (Smith Chart)
# ===================================================================

def impedance_matching(z_load: complex, z0: float = 50.0, freq_ghz: float = 1.0,
                        topology: str = "L") -> Dict[str, Any]:
    """Return an L seed and its actual rounded-element circuit response.

    Only L topology is implemented. The complex-load seed is not guaranteed
    to match; the reported reflection evaluates its emitted components in
    source-to-load order. No process, parasitic or broadband claim is made.
    Equal load/reference resistance remains outside this legacy synthesizer.
    """
    if topology != "L":
        return {"error": "Only L matching is implemented; Pi, Tee and stub synthesis are unsupported"}
    if (type(z_load) not in (int, float, complex)
            or type(z0) not in (int, float) or type(freq_ghz) not in (int, float)
            or not math.isfinite(z0) or z0 <= 0
            or not math.isfinite(freq_ghz) or freq_ghz <= 0):
        return {"error": "Finite complex load, positive real reference and positive GHz frequency required"}
    z_load = complex(z_load)
    if not math.isfinite(z_load.real) or not math.isfinite(z_load.imag) or z_load.real <= 0:
        return {"error": "Load must have finite reactance and positive finite resistance"}
    if z_load.real == z0:
        return {"error": "This L seed does not support equal load and reference resistances"}
    omega = 2 * math.pi * freq_ghz * 1e9
    r_l = z_load.real
    x_l = z_load.imag
    try:
        gamma_before = (z_load - z0) / (z_load + z0)
        q = math.sqrt(max(r_l, z0) / min(r_l, z0) - 1)
        if r_l > z0:
            x_series = z0 * q - x_l
            x_shunt = -r_l / q
        else:
            # Shunt at the high-resistance SOURCE side, followed by series C
            # (or L if the load's capacitive reactance requires it).
            x_series = -q * r_l - x_l
            x_shunt = z0 / q

        def part(placement, reactance):
            if reactance == 0:
                return None  # An exact series through needs no element.
            if reactance > 0:
                return {"type": placement+"_inductor", "reactance_ohm": round(reactance, 2),
                        "value_nH": round(reactance / omega * 1e9, 3)}
            return {"type": placement+"_capacitor", "reactance_ohm": round(reactance, 2),
                    "value_pF": round(-1e12 / (omega * reactance), 3)}

        series, shunt = part("series", x_series), part("shunt", x_shunt)
        components = [p for p in ([series, shunt] if r_l > z0 else [shunt, series]) if p is not None]
        # Evaluate the reported rounded values, not the unsnapped reactances.
        zin = z_load
        for element in reversed(components):
            if "value_nH" in element:
                value = element["value_nH"]
                impedance = 1j * omega * value * 1e-9
            else:
                value = element["value_pF"]
                if value <= 0 or not math.isfinite(value):
                    raise ValueError("Rounded capacitor is outside this calculator's resolution")
                impedance = 1 / (1j * omega * value * 1e-12)
            if value <= 0 or not math.isfinite(value):
                raise ValueError("Rounded component is outside this calculator's resolution")
            zin = zin + impedance if element["type"].startswith("series") else 1 / (1/zin + 1/impedance)
        gamma_after = (zin-z0)/(zin+z0)
        if not all(math.isfinite(v) for v in (omega, zin.real, zin.imag, gamma_after.real, gamma_after.imag)):
            raise ValueError("Nonfinite emitted-network response")
        before = abs(gamma_before)
        after = abs(gamma_after)
        result = {
        "z_load": {"R": r_l, "X": x_l},
        "z0": z0,
        "freq_ghz": freq_ghz,
        "topology": topology,
        "components": components,
        "s11_before_db": 20*math.log10(before) if before else None,
        "vswr_before": (1+before)/(1-before) if before < 1 else None,
        "s11_after_db": 20*math.log10(after) if after else None,
        "reflection_after": {"real": gamma_after.real, "imag": gamma_after.imag},
        "input_impedance_after_ohm": {"real": zin.real, "imag": zin.imag},
        "zero_reflection_after": after == 0,
        "Q_factor": q,
        "response_scope": "generated_rounded_lumped_components_at_requested_frequency",
        "physical_qualified": False,
        "limitations": ["Complex-load seed is not guaranteed to match; inspect actual returned reflection",
                        "Ideal lumped components at one frequency; no process, loss or broadband qualification"],
        }
        return result
    except (ValueError, OverflowError, ZeroDivisionError) as exc:
        return {"error": "L seed cannot be represented in the supported numerical domain: "+str(exc)}


# ===================================================================
# 3. Link Budget / Free-Space Path Loss
# ===================================================================

def free_space_path_loss(freq_ghz: float, distance_m: float) -> Dict[str, float]:
    """Free-space path loss (Friis equation)."""
    if distance_m <= 0 or freq_ghz <= 0:
        return {"error": "frequency and distance must be positive"}
    wavelength = C0 / (freq_ghz * 1e9)
    fspl_linear = (4 * math.pi * distance_m / wavelength) ** 2
    fspl_db = 10 * math.log10(fspl_linear)
    return {
        "fspl_db": round(fspl_db, 2),
        "freq_ghz": freq_ghz,
        "distance_m": distance_m,
        "wavelength_mm": round(wavelength * 1000, 3),
    }


def link_budget(tx_power_dbm: float, tx_gain_dbi: float, rx_gain_dbi: float,
                freq_ghz: float, distance_m: float,
                cable_loss_db: float = 0, fade_margin_db: float = 0,
                misc_loss_db: float = 0) -> Dict[str, float]:
    """Complete link budget calculation."""
    fspl = free_space_path_loss(freq_ghz, distance_m)["fspl_db"]
    eirp = tx_power_dbm + tx_gain_dbi - cable_loss_db
    rx_power = eirp - fspl + rx_gain_dbi - misc_loss_db
    margin = rx_power - fade_margin_db

    return {
        "tx_power_dbm": tx_power_dbm,
        "eirp_dbm": round(eirp, 2),
        "fspl_db": round(fspl, 2),
        "rx_power_dbm": round(rx_power, 2),
        "link_margin_db": round(margin, 2),
        "freq_ghz": freq_ghz,
        "distance_m": distance_m,
    }


# ===================================================================
# 4. Noise Figure Cascade (Friis)
# ===================================================================

def noise_figure_cascade(stages: List[Dict[str, float]]) -> Dict[str, Any]:
    """Cascaded noise figure and gain using Friis formula.

    Each stage: {"name": "LNA", "gain_db": 15, "nf_db": 1.2}
    Optional: "ip3_dbm" for IP3 cascade.
    """
    if not stages:
        return {"error": "no stages provided"}

    results = []
    total_gain_linear = 1.0
    total_nf_linear = 1.0

    for i, stage in enumerate(stages):
        gain_db = stage.get("gain_db", 0)
        nf_db = stage.get("nf_db", 0)
        gain_lin = 10 ** (gain_db / 10)
        nf_lin = 10 ** (nf_db / 10)

        if i == 0:
            total_nf_linear = nf_lin
        else:
            total_nf_linear += (nf_lin - 1) / total_gain_linear

        total_gain_linear *= gain_lin
        total_gain_db = 10 * math.log10(total_gain_linear)
        total_nf_db = 10 * math.log10(total_nf_linear)

        results.append({
            "stage": i + 1,
            "name": stage.get("name", f"Stage {i+1}"),
            "gain_db": gain_db,
            "nf_db": nf_db,
            "cumulative_gain_db": round(total_gain_db, 2),
            "cumulative_nf_db": round(total_nf_db, 2),
        })

    # Noise temperature and sensitivity
    total_nf_db = 10 * math.log10(total_nf_linear)
    noise_temp = T0 * (total_nf_linear - 1)

    return {
        "stages": results,
        "total_gain_db": round(10 * math.log10(total_gain_linear), 2),
        "total_nf_db": round(total_nf_db, 2),
        "noise_temperature_K": round(noise_temp, 1),
    }


# ===================================================================
# 5. Filter Synthesis
# ===================================================================

def filter_synthesis(filter_type: str = "lowpass", response: str = "butterworth",
                      order: int = 3, freq_ghz: float = 1.0, z0: float = 50.0,
                      ripple_db: float = 0.5,
                      bw_ghz: Optional[float] = 0.1) -> Dict[str, Any]:
    """Synthesize LC filter component values.

    Lowpass/highpass denormalize the prototype g-values directly.  Bandpass
    and bandstop use the standard lowpass-to-bandpass / lowpass-to-bandstop
    transformations (Pozar, "Microwave Engineering", Table 8.6) with
    w0 = 2*pi*f0 and fractional bandwidth FBW = bw_ghz/freq_ghz:

    - bandpass:  prototype shunt C(g) -> shunt parallel L-C
                     (C = g/(FBW*w0*Z0),  L = FBW*Z0/(w0*g));
                 prototype series L(g) -> series L-C
                     (L = g*Z0/(w0*FBW), C = FBW/(w0*g*Z0)).
    - bandstop:  prototype shunt C(g) -> series L-C branch to ground
                     (L = Z0/(w0*FBW*g), C = g*FBW/(w0*Z0));
                 prototype series L(g) -> parallel L-C in the series arm
                     (L = g*Z0*FBW/w0,   C = 1/(w0*FBW*g*Z0)).

    Args:
        filter_type: "lowpass", "highpass", "bandpass", "bandstop"
        response: "butterworth" or "chebyshev"
        order: Filter order (1-9)
        freq_ghz: Cutoff frequency (lowpass/highpass) or center frequency
            (bandpass/bandstop)
        z0: System impedance
        ripple_db: Passband ripple (Chebyshev only)
        bw_ghz: Bandwidth in GHz (required for bandpass/bandstop; must be
            positive and smaller than 2*freq_ghz)

    Returns:
        Dict with g_values and a components list.  Each component dict is
        tagged with a "type" understood by ladder_abcd_sparams():
        series_inductor / series_capacitor / shunt_inductor /
        shunt_capacitor (single elements, lowpass/highpass) and
        shunt_parallel_lc / series_lc / shunt_series_lc /
        series_parallel_lc (L-C resonator arms, bandpass/bandstop, with
        both value_nH and value_pF present).
        On invalid input returns {"error": "..."}.
    """
    valid_types = ("lowpass", "highpass", "bandpass", "bandstop")
    if filter_type not in valid_types:
        return {"error": f"Unknown filter_type: {filter_type} (expected one of {', '.join(valid_types)})"}
    if freq_ghz is None or not isinstance(freq_ghz, (int, float)) or not math.isfinite(freq_ghz) or freq_ghz <= 0:
        return {"error": "freq_ghz must be a positive number (GHz)"}
    fbw = None
    if filter_type in ("bandpass", "bandstop"):
        if (bw_ghz is None or not isinstance(bw_ghz, (int, float))
                or not math.isfinite(bw_ghz) or bw_ghz <= 0):
            return {"error": f"{filter_type} synthesis requires bw_ghz: a positive bandwidth in GHz"}
        if bw_ghz >= 2 * freq_ghz:
            return {"error": f"{filter_type} synthesis requires bw_ghz < 2*freq_ghz "
                             f"(got bw_ghz={bw_ghz}, freq_ghz={freq_ghz})"}
        fbw = bw_ghz / freq_ghz

    omega_c = 2 * math.pi * freq_ghz * 1e9

    # Normalized prototype values (g-values)
    if response == "butterworth":
        g = [1.0]  # g0
        for k in range(1, order + 1):
            g.append(2 * math.sin((2*k - 1) * math.pi / (2 * order)))
        g.append(1.0)  # g_{n+1}
    elif response == "chebyshev":
        eps = math.sqrt(10 ** (ripple_db / 10) - 1)
        beta = math.log(1/math.tanh(ripple_db / (40 * math.log10(math.e)))) if ripple_db > 0 else 1
        gamma = math.sinh(beta / (2 * order))
        g = [1.0]
        a_prev = 1.0
        for k in range(1, order + 1):
            a_k = math.sin((2*k - 1) * math.pi / (2 * order))
            b_k = gamma**2 + math.sin(k * math.pi / order)**2
            if k == 1:
                g.append(2 * a_k / gamma)
            else:
                g.append(4 * a_prev * a_k / (b_prev * g[-1]))
            a_prev = a_k
            b_prev = b_k
        # Even-order Chebyshev load termination: g_{n+1} = coth^2(beta/4)
        # (Pozar Table 8.4 / Matthaei-Young-Jones; e.g. 1.9841 for 0.5 dB N=2).
        g.append(1.0 if order % 2 == 1 else (1.0 / math.tanh(beta / 4))**2)
    else:
        return {"error": f"Unknown response: {response}"}

    # Denormalize to physical values
    components = []
    for k in range(1, order + 1):
        if filter_type == "lowpass":
            if k % 2 == 1:  # shunt C
                c_val = g[k] / (z0 * omega_c)
                components.append({"element": f"C{(k+1)//2}", "type": "shunt_capacitor",
                                    "value_pF": round(c_val * 1e12, 4), "g_value": round(g[k], 4)})
            else:  # series L
                l_val = g[k] * z0 / omega_c
                components.append({"element": f"L{k//2}", "type": "series_inductor",
                                    "value_nH": round(l_val * 1e9, 4), "g_value": round(g[k], 4)})
        elif filter_type == "highpass":
            if k % 2 == 1:  # series C
                c_val = 1 / (z0 * omega_c * g[k])
                components.append({"element": f"C{(k+1)//2}", "type": "series_capacitor",
                                    "value_pF": round(c_val * 1e12, 4)})
            else:  # shunt L
                l_val = z0 / (omega_c * g[k])
                components.append({"element": f"L{k//2}", "type": "shunt_inductor",
                                    "value_nH": round(l_val * 1e9, 4)})
        elif filter_type == "bandpass":
            if k % 2 == 1:  # prototype shunt C -> shunt parallel L-C resonator
                c_val = g[k] / (z0 * omega_c * fbw)
                l_val = fbw * z0 / (omega_c * g[k])
                components.append({"element": f"LC{k}", "type": "shunt_parallel_lc",
                                    "value_nH": round(l_val * 1e9, 4),
                                    "value_pF": round(c_val * 1e12, 4),
                                    "g_value": round(g[k], 4)})
            else:  # prototype series L -> series L-C resonator
                l_val = g[k] * z0 / (omega_c * fbw)
                c_val = fbw / (z0 * omega_c * g[k])
                components.append({"element": f"LC{k}", "type": "series_lc",
                                    "value_nH": round(l_val * 1e9, 4),
                                    "value_pF": round(c_val * 1e12, 4),
                                    "g_value": round(g[k], 4)})
        elif filter_type == "bandstop":
            if k % 2 == 1:  # prototype shunt C -> series L-C branch to ground
                l_val = z0 / (omega_c * fbw * g[k])
                c_val = g[k] * fbw / (omega_c * z0)
                components.append({"element": f"LC{k}", "type": "shunt_series_lc",
                                    "value_nH": round(l_val * 1e9, 4),
                                    "value_pF": round(c_val * 1e12, 4),
                                    "g_value": round(g[k], 4)})
            else:  # prototype series L -> parallel L-C in the series arm
                l_val = g[k] * z0 * fbw / omega_c
                c_val = 1.0 / (omega_c * fbw * g[k] * z0)
                components.append({"element": f"LC{k}", "type": "series_parallel_lc",
                                    "value_nH": round(l_val * 1e9, 4),
                                    "value_pF": round(c_val * 1e12, 4),
                                    "g_value": round(g[k], 4)})

    result = {
        "filter_type": filter_type,
        "response": response,
        "order": order,
        "freq_ghz": freq_ghz,
        "z0_ohm": z0,
        "ripple_db": ripple_db if response == "chebyshev" else None,
        "g_values": [round(v, 4) for v in g],
        "components": components,
    }
    if filter_type in ("bandpass", "bandstop"):
        result["bw_ghz"] = bw_ghz
        result["fbw"] = round(fbw, 6)
    return result


def ladder_abcd_sparams(components: List[Dict[str, Any]], f_hz,
                        z0: float = 50.0) -> Dict[str, Any]:
    """S-parameters of an LC ladder by cascading ABCD matrices.

    Args:
        components: list of component dicts in ladder order (port 1 first),
            as emitted by filter_synthesis() / impedance_matching().  Each
            dict needs "type" plus "value_nH" and/or "value_pF":
            - series_inductor, series_capacitor: single series element
            - shunt_inductor, shunt_capacitor: single shunt element
            - series_lc: series L-C in the series arm (bandpass)
            - shunt_parallel_lc: parallel L-C to ground (bandpass)
            - shunt_series_lc: series L-C to ground (bandstop)
            - series_parallel_lc: parallel L-C in the series arm (bandstop)
        f_hz: frequency array in Hz (positive values only)
        z0: reference impedance for both ports

    Returns:
        {"f_hz": ndarray, "S11": complex ndarray, "S21": complex ndarray}

    Note: resonant branches that would present an exact short/open at
    resonance are regularized with a negligible parasitic (1e-9 ohm series
    R / 1e-12 S shunt G) so the response stays finite on any frequency grid.
    """
    import numpy as np

    f = np.atleast_1d(np.asarray(f_hz, dtype=float))
    if f.size == 0:
        raise ValueError("f_hz must contain at least one frequency")
    if np.any(f <= 0) or not np.all(np.isfinite(f)):
        raise ValueError("f_hz must contain only positive finite frequencies (Hz)")
    w = 2.0 * np.pi * f

    def _henries(comp: Dict[str, Any]) -> Any:
        val = comp.get("value_nH")
        if val is None or val <= 0:
            raise ValueError(f"component {comp.get('element', comp.get('type'))!r} "
                             "needs a positive value_nH")
        return val * 1e-9

    def _farads(comp: Dict[str, Any]) -> Any:
        val = comp.get("value_pF")
        if val is None or val <= 0:
            raise ValueError(f"component {comp.get('element', comp.get('type'))!r} "
                             "needs a positive value_pF")
        return val * 1e-12

    # Running cascade [A B; C D], initialized to identity.
    A = np.ones(f.shape, dtype=complex)
    B = np.zeros(f.shape, dtype=complex)
    C = np.zeros(f.shape, dtype=complex)
    D = np.ones(f.shape, dtype=complex)

    EPS_R = 1e-9    # ohm, regularizes series-resonant (short-at-resonance) branches
    EPS_G = 1e-12   # siemens, regularizes parallel-resonant (open-at-resonance) branches

    for comp in components:
        ctype = comp.get("type")
        Z = None  # series-arm impedance
        Y = None  # shunt-arm admittance
        if ctype == "series_inductor":
            Z = 1j * w * _henries(comp)
        elif ctype == "series_capacitor":
            Z = 1.0 / (1j * w * _farads(comp))
        elif ctype == "series_lc":
            Z = 1j * w * _henries(comp) + 1.0 / (1j * w * _farads(comp))
        elif ctype == "series_parallel_lc":
            Z = 1.0 / (1j * w * _farads(comp) + 1.0 / (1j * w * _henries(comp)) + EPS_G)
        elif ctype == "shunt_capacitor":
            Y = 1j * w * _farads(comp)
        elif ctype == "shunt_inductor":
            Y = 1.0 / (1j * w * _henries(comp))
        elif ctype == "shunt_parallel_lc":
            Y = 1j * w * _farads(comp) + 1.0 / (1j * w * _henries(comp))
        elif ctype == "shunt_series_lc":
            Y = 1.0 / (1j * w * _henries(comp) + 1.0 / (1j * w * _farads(comp)) + EPS_R)
        else:
            raise ValueError(f"Unknown component type: {ctype!r}")

        if Z is not None:   # cascade with [1 Z; 0 1]
            B = A * Z + B
            D = C * Z + D
        else:               # cascade with [1 0; Y 1]
            A = A + B * Y
            C = C + D * Y

    den = A + B / z0 + C * z0 + D
    s11 = (A + B / z0 - C * z0 - D) / den
    s21 = 2.0 / den
    return {"f_hz": f, "S11": s11, "S21": s21}


# ===================================================================
# 6. Utility Calculations
# ===================================================================

def wavelength_freq(freq_ghz: Optional[float] = None, wavelength_mm: Optional[float] = None,
                     eps_r: float = 1.0) -> Dict[str, float]:
    """Frequency ↔ wavelength conversion with optional dielectric."""
    v = C0 / math.sqrt(eps_r)
    if freq_ghz is not None:
        wl = v / (freq_ghz * 1e9)
        return {"freq_ghz": freq_ghz, "wavelength_mm": round(wl * 1000, 4),
                "wavelength_m": round(wl, 6), "eps_r": eps_r}
    elif wavelength_mm is not None:
        f = v / (wavelength_mm / 1000)
        return {"freq_ghz": round(f / 1e9, 6), "wavelength_mm": wavelength_mm,
                "wavelength_m": round(wavelength_mm / 1000, 6), "eps_r": eps_r}
    return {"error": "provide freq_ghz or wavelength_mm"}


def skin_depth(freq_ghz: float, metal: str = "copper") -> Dict[str, float]:
    """Skin depth calculation."""
    sigma = METALS.get(metal, 5.8e7)
    f = freq_ghz * 1e9
    delta = 1 / math.sqrt(math.pi * f * MU0 * sigma)
    return {
        "skin_depth_um": round(delta * 1e6, 3),
        "skin_depth_mm": round(delta * 1e3, 6),
        "freq_ghz": freq_ghz,
        "metal": metal,
        "conductivity_S_m": sigma,
    }


def radar_range(pt_w: float, gt_dbi: float, gr_dbi: float, freq_ghz: float,
                rcs_m2: float, snr_min_db: float = 13, bw_hz: float = 1e6,
                nf_db: float = 5, losses_db: float = 3) -> Dict[str, float]:
    """Radar range equation (monostatic)."""
    wavelength = C0 / (freq_ghz * 1e9)
    gt = 10 ** (gt_dbi / 10)
    gr = 10 ** (gr_dbi / 10)
    snr_min = 10 ** (snr_min_db / 10)
    nf = 10 ** (nf_db / 10)
    losses = 10 ** (losses_db / 10)

    noise_power = K_BOLTZMANN * T0 * bw_hz * nf
    numerator = pt_w * gt * gr * wavelength**2 * rcs_m2
    denominator = (4 * math.pi)**3 * noise_power * snr_min * losses
    r_max = (numerator / denominator) ** 0.25

    return {
        "max_range_m": round(r_max, 1),
        "max_range_km": round(r_max / 1000, 3),
        "pt_w": pt_w, "freq_ghz": freq_ghz, "rcs_m2": rcs_m2,
        "wavelength_m": round(wavelength, 6),
    }


def vswr_return_loss(vswr: Optional[float] = None, return_loss_db: Optional[float] = None,
                      gamma: Optional[float] = None) -> Dict[str, float]:
    """Convert between VSWR, return loss, and reflection coefficient."""
    if vswr is not None:
        g = (vswr - 1) / (vswr + 1)
    elif return_loss_db is not None:
        g = 10 ** (-return_loss_db / 20)
    elif gamma is not None:
        g = abs(gamma)
    else:
        return {"error": "provide vswr, return_loss_db, or gamma"}

    rl = -20 * math.log10(max(g, 1e-12))
    v = (1 + g) / (1 - g) if g < 0.999 else 999
    mismatch_loss = -10 * math.log10(1 - g**2) if g < 0.999 else 999

    return {
        "vswr": round(v, 3),
        "return_loss_db": round(rl, 2),
        "gamma": round(g, 5),
        "mismatch_loss_db": round(mismatch_loss, 3),
        "reflected_power_pct": round(g**2 * 100, 2),
    }


def dbm_watts(dbm: Optional[float] = None, watts: Optional[float] = None) -> Dict[str, float]:
    """Convert between dBm and Watts."""
    if dbm is not None:
        w = 10 ** ((dbm - 30) / 10)
        return {"dbm": dbm, "watts": w, "milliwatts": w * 1000,
                "dBW": round(dbm - 30, 2)}
    elif watts is not None:
        d = 10 * math.log10(watts) + 30
        return {"dbm": round(d, 2), "watts": watts, "milliwatts": watts * 1000,
                "dBW": round(d - 30, 2)}
    return {"error": "provide dbm or watts"}


def thermal_noise(bw_hz: float, temp_k: float = 290.0, nf_db: float = 0) -> Dict[str, float]:
    """Thermal noise power (kTBF)."""
    nf_lin = 10 ** (nf_db / 10)
    noise_w = K_BOLTZMANN * temp_k * bw_hz * nf_lin
    noise_dbm = 10 * math.log10(noise_w) + 30
    # Classic -174 dBm/Hz reference
    noise_floor = -174 + 10 * math.log10(bw_hz) + nf_db

    return {
        "noise_power_dbm": round(noise_dbm, 2),
        "noise_floor_dbm": round(noise_floor, 2),
        "bandwidth_hz": bw_hz,
        "temperature_K": temp_k,
        "nf_db": nf_db,
    }


# ===================================================================
# 7. Phased Array / Beamforming
# ===================================================================

def array_factor(n_elements: int, spacing_wl: float, theta_steer_deg: float,
                 theta_scan_deg: float) -> Dict:
    """Single element-to-element phase delay + total AF magnitude at one scan angle.

    AF(theta) = sum_{n=0}^{N-1} exp(j*n*k*d*(sin(theta) - sin(theta_steer)))
    k = 2*pi, d = spacing_wl (in wavelengths)

    Returns AF_magnitude, AF_dB at theta_scan_deg, plus brief arrays for polar plot.
    """
    k = 2 * math.pi
    d = spacing_wl
    theta_s = math.radians(theta_steer_deg)
    theta_r = math.radians(theta_scan_deg)
    psi = k * d * (math.sin(theta_r) - math.sin(theta_s))
    af_mag = abs(sum(cmath.exp(1j * n * psi) for n in range(n_elements)))
    af_db = 20 * math.log10(max(af_mag, 1e-12))
    return {
        "n_elements": n_elements,
        "spacing_wl": spacing_wl,
        "theta_steer_deg": theta_steer_deg,
        "theta_scan_deg": theta_scan_deg,
        "AF_magnitude": round(af_mag, 4),
        "AF_dB": round(af_db, 2),
        "AF_max_linear": n_elements,
        "AF_max_dB": round(20 * math.log10(n_elements), 2),
    }


def beam_pattern_cut(n_elements: int, spacing_wl: float, theta_steer_deg: float,
                     angles_deg: Optional[List[float]] = None) -> Dict:
    """Full beam pattern cut from -90 to +90 degrees.

    Returns arrays of angles and AF_dB suitable for a polar / bar chart.
    """
    if angles_deg is None:
        angles_deg = list(range(-90, 91))
    k = 2 * math.pi
    d = spacing_wl
    theta_s = math.radians(theta_steer_deg)
    af_linear = []
    af_db_list = []
    for theta_deg in angles_deg:
        theta = math.radians(theta_deg)
        psi = k * d * (math.sin(theta) - math.sin(theta_s))
        af = abs(sum(cmath.exp(1j * n * psi) for n in range(n_elements)))
        af_linear.append(round(af, 4))
        af_db_list.append(round(20 * math.log10(max(af, 1e-12)), 2))
    return {
        "n_elements": n_elements,
        "spacing_wl": spacing_wl,
        "theta_steer_deg": theta_steer_deg,
        "angles_deg": list(angles_deg),
        "AF_linear": af_linear,
        "AF_dB": af_db_list,
        "AF_max_dB": round(20 * math.log10(n_elements), 2),
    }


# ===================================================================
# 8. Shannon Capacity
# ===================================================================

def shannon_capacity(bandwidth_hz: float, snr_db: float) -> Dict:
    """Shannon channel capacity: C = B * log2(1 + SNR)."""
    snr_linear = 10 ** (snr_db / 10)
    capacity_bps = bandwidth_hz * math.log2(1 + snr_linear)
    return {
        "capacity_bps": round(capacity_bps, 1),
        "capacity_mbps": round(capacity_bps / 1e6, 4),
        "capacity_gbps": round(capacity_bps / 1e9, 6),
        "spectral_efficiency_bps_hz": round(math.log2(1 + snr_linear), 4),
        "bandwidth_hz": bandwidth_hz,
        "snr_db": snr_db,
        "snr_linear": round(snr_linear, 4),
    }


# ===================================================================
# 9. Doppler Shift
# ===================================================================

def doppler_shift(freq_ghz: float, velocity_mps: float, angle_deg: float = 0) -> Dict:
    """Doppler shift fd = f * v * cos(angle) / c."""
    doppler_hz = freq_ghz * 1e9 * velocity_mps * math.cos(math.radians(angle_deg)) / C0
    wavelength = C0 / (freq_ghz * 1e9) if freq_ghz > 0 else 0
    return {
        "doppler_hz": round(doppler_hz, 4),
        "doppler_khz": round(doppler_hz / 1e3, 6),
        "shifted_freq_ghz": round(freq_ghz + doppler_hz / 1e9, 9),
        "wavelength_m": round(wavelength, 6),
        "freq_ghz": freq_ghz,
        "velocity_mps": velocity_mps,
        "angle_deg": angle_deg,
    }


# ===================================================================
# 10. RIS Phase Profile
# ===================================================================

def ris_phase_profile(n_rows: int, n_cols: int, spacing_wl: float,
                      theta_in_deg: float, phi_in_deg: float,
                      theta_out_deg: float, phi_out_deg: float) -> Dict:
    """Compute required phase shift per RIS element for anomalous reflection.

    Phase at element (m,n):
    = k*d*(sin(th_in)*cos(ph_in) - sin(th_out)*cos(ph_out))*m
    + k*d*(sin(th_in)*sin(ph_in) - sin(th_out)*sin(ph_out))*n
    """
    k = 2 * math.pi
    d = spacing_wl
    sin_ti, cos_ti = math.sin(math.radians(theta_in_deg)), math.cos(math.radians(theta_in_deg))
    sin_pi, cos_pi = math.sin(math.radians(phi_in_deg)), math.cos(math.radians(phi_in_deg))
    sin_to, cos_to = math.sin(math.radians(theta_out_deg)), math.cos(math.radians(phi_out_deg))
    sin_po, cos_po = math.sin(math.radians(phi_out_deg)), math.cos(math.radians(phi_out_deg))

    dx = k * d * (sin_ti * cos_pi - math.sin(math.radians(theta_out_deg)) * math.cos(math.radians(phi_out_deg)))
    dy = k * d * (sin_ti * sin_pi - math.sin(math.radians(theta_out_deg)) * math.sin(math.radians(phi_out_deg)))

    phases_rad = []
    phases_deg = []
    element_indices = []
    for m in range(n_rows):
        row_rad = []
        row_deg = []
        for n in range(n_cols):
            phi_mn = dx * m + dy * n
            # Wrap to [-pi, pi]
            phi_mn = (phi_mn + math.pi) % (2 * math.pi) - math.pi
            phi_mn_deg = math.degrees(phi_mn)
            row_rad.append(round(phi_mn, 5))
            row_deg.append(round(phi_mn_deg, 3))
            element_indices.append({
                "row": m, "col": n,
                "phase_rad": round(phi_mn, 5),
                "phase_deg": round(phi_mn_deg, 3),
            })
        phases_rad.append(row_rad)
        phases_deg.append(row_deg)

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "spacing_wl": spacing_wl,
        "theta_in_deg": theta_in_deg,
        "phi_in_deg": phi_in_deg,
        "theta_out_deg": theta_out_deg,
        "phi_out_deg": phi_out_deg,
        "phases_rad": phases_rad,
        "phases_deg": phases_deg,
        "element_indices": element_indices,
    }


# ===================================================================
# 11. ITU-R P.1238 Indoor Path Loss
# ===================================================================

def itu_indoor_path_loss(freq_ghz: float, distance_m: float,
                          n_floors: int = 0, model: str = "InH") -> Dict:
    """ITU-R P.1238 indoor path loss model.

    PL = 20*log10(f_MHz) + N*log10(d) + Lf(n) - 28
    N: distance power loss coefficient (28 residential, 30 office, 22 commercial)
    Lf: floor penetration factor
    """
    f_mhz = freq_ghz * 1000
    model_lower = model.lower()
    if "resid" in model_lower:
        N = 28
        Lf_base = 4.0
    elif "comm" in model_lower:
        N = 22
        Lf_base = 6.0
    else:  # office / InH default
        N = 30
        Lf_base = 9.0

    Lf = Lf_base * n_floors if n_floors > 0 else 0.0
    if distance_m <= 0:
        distance_m = 0.01

    pl = 20 * math.log10(f_mhz) + N * math.log10(distance_m) + Lf - 28
    return {
        "path_loss_db": round(pl, 2),
        "model": model,
        "freq_ghz": freq_ghz,
        "freq_mhz": f_mhz,
        "distance_m": distance_m,
        "N_coefficient": N,
        "floor_loss_db": round(Lf, 2),
        "n_floors": n_floors,
    }


# ===================================================================
# 12. Two-Ray Ground Reflection
# ===================================================================

def two_ray_path_loss(freq_ghz: float, distance_m: float,
                       ht_m: float, hr_m: float) -> Dict:
    """Two-ray ground reflection model.

    Breakpoint d_bp = 4 * ht * hr / lambda
    d > d_bp: PL = 40*log10(d) - 20*log10(ht) - 20*log10(hr)
    d <= d_bp: FSPL
    """
    wavelength = C0 / (freq_ghz * 1e9) if freq_ghz > 0 else 0.1
    d_bp = 4 * ht_m * hr_m / wavelength if wavelength > 0 else 0

    uses_two_ray = distance_m > d_bp
    if uses_two_ray and d_bp > 0:
        pl = 40 * math.log10(max(distance_m, 0.01)) - 20 * math.log10(ht_m) - 20 * math.log10(hr_m)
    else:
        fspl_lin = (4 * math.pi * distance_m / wavelength) ** 2 if wavelength > 0 else 1
        pl = 10 * math.log10(max(fspl_lin, 1e-30))

    return {
        "path_loss_db": round(pl, 2),
        "breakpoint_m": round(d_bp, 2),
        "uses_two_ray": uses_two_ray,
        "freq_ghz": freq_ghz,
        "distance_m": distance_m,
        "ht_m": ht_m,
        "hr_m": hr_m,
        "wavelength_m": round(wavelength, 6),
    }


# ===================================================================
# 13. Thermal Noise Sensitivity
# ===================================================================

def thermal_noise_sensitivity(bandwidth_hz: float, nf_db: float,
                               snr_min_db: float) -> Dict:
    """Minimum detectable signal = kTB + NF + SNR_min (all in dB).

    Noise floor = -174 dBm/Hz + 10*log10(BW) + NF
    Min signal = Noise floor + SNR_min
    """
    noise_floor_dbm = -174 + 10 * math.log10(bandwidth_hz) + nf_db
    min_signal_dbm = noise_floor_dbm + snr_min_db
    return {
        "min_signal_dbm": round(min_signal_dbm, 2),
        "noise_floor_dbm": round(noise_floor_dbm, 2),
        "bandwidth_hz": bandwidth_hz,
        "nf_db": nf_db,
        "snr_min_db": snr_min_db,
        "thermal_noise_density_dbm_hz": -174,
    }


# ===================================================================
# 14. FMCW Radar Resolutions
# ===================================================================

def fmcw_range_resolution(bandwidth_ghz: float) -> Dict:
    """FMCW range resolution = c / (2 * BW)."""
    bw_hz = bandwidth_ghz * 1e9
    range_res = C0 / (2 * bw_hz) if bw_hz > 0 else 0
    return {
        "range_resolution_m": round(range_res, 6),
        "bandwidth_ghz": bandwidth_ghz,
        "bandwidth_hz": bw_hz,
    }


def fmcw_velocity_resolution(center_freq_ghz: float, chirp_duration_us: float,
                               n_chirps: int = 1) -> Dict:
    """FMCW velocity (Doppler) resolution = lambda / (2 * T_total).

    T_total = chirp_duration_us * n_chirps
    Max unambiguous velocity = lambda / (4 * chirp_duration)
    """
    wavelength = C0 / (center_freq_ghz * 1e9) if center_freq_ghz > 0 else 0
    t_chirp = chirp_duration_us * 1e-6
    t_total = t_chirp * n_chirps
    vel_res = wavelength / (2 * t_total) if t_total > 0 else 0
    max_vel = wavelength / (4 * t_chirp) if t_chirp > 0 else 0
    return {
        "velocity_resolution_mps": round(vel_res, 4),
        "velocity_resolution_kmph": round(vel_res * 3.6, 4),
        "max_unambiguous_velocity_mps": round(max_vel, 4),
        "max_unambiguous_velocity_kmph": round(max_vel * 3.6, 4),
        "wavelength_m": round(wavelength, 6),
        "center_freq_ghz": center_freq_ghz,
        "chirp_duration_us": chirp_duration_us,
        "n_chirps": n_chirps,
        "T_total_us": round(t_total * 1e6, 3),
    }


def friis_transmission(tx_power_dbm: float, gt_dbi: float, gr_dbi: float,
                       freq_ghz: float, distance_m: float,
                       ris_gain_db: float = 0.0) -> Dict[str, Any]:
    """Friis transmission equation with optional RIS gain.

    Pr = Pt + Gt + Gr - FSPL + RIS_gain

    Args:
        tx_power_dbm: Transmitter power (dBm)
        gt_dbi: TX antenna gain (dBi)
        gr_dbi: RX antenna gain (dBi)
        freq_ghz: Frequency (GHz)
        distance_m: TX-RX distance (m)
        ris_gain_db: Additional RIS passive gain (dB), default 0

    Returns:
        Dict with rx_power_dbm, fspl_db, margin_over_sensitivity, etc.
    """
    wavelength = C0 / (freq_ghz * 1e9)
    fspl = 20 * math.log10(4 * math.pi * distance_m / wavelength) if distance_m > 0 else 0
    rx_power = tx_power_dbm + gt_dbi + gr_dbi - fspl + ris_gain_db
    # Typical -70 dBm sensitivity for WiFi, -90 for cellular
    margin_wifi = rx_power - (-70)
    margin_cell = rx_power - (-90)
    return {
        "rx_power_dbm": round(rx_power, 2),
        "fspl_db": round(fspl, 2),
        "tx_power_dbm": tx_power_dbm,
        "gt_dbi": gt_dbi,
        "gr_dbi": gr_dbi,
        "ris_gain_db": ris_gain_db,
        "total_gain_db": round(gt_dbi + gr_dbi + ris_gain_db, 2),
        "total_loss_db": round(fspl, 2),
        "wavelength_m": round(wavelength, 6),
        "freq_ghz": freq_ghz,
        "distance_m": distance_m,
        "margin_over_wifi_sensitivity_db": round(margin_wifi, 2),
        "margin_over_cellular_sensitivity_db": round(margin_cell, 2),
    }


def ris_element_gain(n_rows: int, n_cols: int, spacing_wl: float = 0.5,
                     element_efficiency: float = 0.8) -> Dict[str, Any]:
    """Calculate RIS passive beamforming gain.

    For ideal focusing: G_ris = (4π * N * d² * η) / λ²
    Simplified: G_ris ≈ N² * η  (for N elements, each contributing coherently)
    In practice for large RIS: G_ris_dB ≈ 10*log10(N² * η)

    Args:
        n_rows: Number of rows
        n_cols: Number of columns
        spacing_wl: Element spacing in wavelengths
        element_efficiency: Per-element efficiency (0-1)

    Returns:
        Dict with gain_db, n_elements, aperture info
    """
    N = n_rows * n_cols
    # Ideal coherent combining: G = N^2 * η (power gain)
    gain_linear = N * N * element_efficiency
    gain_db = 10 * math.log10(gain_linear) if gain_linear > 0 else 0
    # Aperture area in wavelengths²
    aperture_wl2 = n_rows * spacing_wl * n_cols * spacing_wl
    directivity_db = 10 * math.log10(4 * math.pi * aperture_wl2) if aperture_wl2 > 0 else 0
    return {
        "gain_db": round(gain_db, 2),
        "directivity_db": round(directivity_db, 2),
        "n_elements": N,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "aperture_wl2": round(aperture_wl2, 2),
        "element_efficiency": element_efficiency,
        "gain_linear": round(gain_linear, 1),
    }


# ===================================================================
# All calculators registry (for API dispatch)
# ===================================================================

CALCULATORS = {
    "grounded_coplanar_waveguide": {"fn": grounded_coplanar_waveguide, "desc": "Grounded coplanar waveguide Z0 and effective permittivity (width, gap, height in mm)"},
    "grounded_coplanar_synthesis": {"fn": synthesize_grounded_coplanar_waveguide, "desc": "Synthesize grounded coplanar width or gap for a target impedance"},
    "microstrip_impedance": {"fn": microstrip_impedance, "desc": "Microstrip trace impedance from width, height, εr"},
    "microstrip_width": {"fn": microstrip_width, "desc": "Microstrip width for target impedance"},
    "impedance_matching": {"fn": impedance_matching, "desc": "L-network seed with evaluated rounded-component reflection"},
    "free_space_path_loss": {"fn": free_space_path_loss, "desc": "FSPL from frequency and distance"},
    "link_budget": {"fn": link_budget, "desc": "Complete RF link budget"},
    "noise_figure_cascade": {"fn": noise_figure_cascade, "desc": "Friis cascaded noise figure"},
    "filter_synthesis": {"fn": filter_synthesis, "desc": "LC filter component synthesis (lowpass/highpass/bandpass/bandstop)"},
    "wavelength_freq": {"fn": wavelength_freq, "desc": "Frequency ↔ wavelength conversion"},
    "skin_depth": {"fn": skin_depth, "desc": "Skin depth in metals at frequency"},
    "radar_range": {"fn": radar_range, "desc": "Monostatic radar range equation"},
    "vswr_return_loss": {"fn": vswr_return_loss, "desc": "VSWR ↔ return loss ↔ Γ conversion"},
    "dbm_watts": {"fn": dbm_watts, "desc": "dBm ↔ Watts conversion"},
    "thermal_noise": {"fn": thermal_noise, "desc": "Thermal noise floor (kTBF)"},
    "array_factor": {"fn": array_factor, "desc": "Phased array factor magnitude at a scan angle"},
    "beam_pattern_cut": {"fn": beam_pattern_cut, "desc": "Full beam pattern cut -90 to +90 deg (AF_dB array)"},
    "shannon_capacity": {"fn": shannon_capacity, "desc": "Shannon channel capacity C = B*log2(1+SNR)"},
    "doppler_shift": {"fn": doppler_shift, "desc": "Doppler frequency shift fd = f*v*cos(θ)/c"},
    "ris_phase_profile": {"fn": ris_phase_profile, "desc": "RIS element phase profile for anomalous reflection"},
    "itu_indoor_path_loss": {"fn": itu_indoor_path_loss, "desc": "ITU-R P.1238 indoor path loss model"},
    "two_ray_path_loss": {"fn": two_ray_path_loss, "desc": "Two-ray ground reflection path loss model"},
    "thermal_noise_sensitivity": {"fn": thermal_noise_sensitivity, "desc": "Minimum detectable signal = kTB + NF + SNR_min"},
    "fmcw_range_resolution": {"fn": fmcw_range_resolution, "desc": "FMCW radar range resolution = c/(2*BW)"},
    "fmcw_velocity_resolution": {"fn": fmcw_velocity_resolution, "desc": "FMCW Doppler velocity resolution and max unambiguous velocity"},
    "friis_transmission": {"fn": friis_transmission, "desc": "Friis transmission equation Pr = Pt + Gt + Gr - FSPL + RIS_gain"},
    "ris_element_gain": {"fn": ris_element_gain, "desc": "RIS passive beamforming gain G = N² * η"},
}


# ===================================================================
# Shared language-model interpretation interface
# ===================================================================


def calculate(query: str) -> Dict[str, Any]:
    """Interpret free text using the configured LM, then call a fixed calculator.

    The explicit grounded-CPW grammar remains deterministic and model-free.
    Structured forms call the shared catalogue executor directly. No model
    response is evaluated as Python or used as a numerical result.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > 4000:
        raise ValueError("Enter a calculator request of at most 4000 characters.")
    cpw_result = parse_grounded_cpw_query(query)
    if cpw_result is not None:
        return cpw_result
    from simulation.rf_calculator_interpreter import interpret_calculation
    return interpret_calculation(query)
