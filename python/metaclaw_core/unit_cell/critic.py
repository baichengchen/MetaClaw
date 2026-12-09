"""Unit-cell critic rules R1, R2, R3, R4, R7 and R9 as plain functions.

Each rule returns a verdict mapping (schema ``metaclaw.unit-cell-rule-verdict/1``)
with a formula id, its validity envelope, the numeric inputs it used and a
numeric explanation. Rules never fail open: outside their envelope they report
``not_applicable``; without a caller-declared threshold they report
``not_evaluable`` (the proposal's proposed floors are cited as proposals only,
because owner decisions 3 and 7 are unresolved).

Conventions: c0 = 299.792458 mm GHz; free-space wavelength lambda0 = c0 / f_GHz
in mm; k0 = 2 pi / lambda0 in rad/mm. Square or rectangular lattices with
orthogonal lattice vectors; normal-incidence roster unless a roster is given.
No hash of the inputs is computed (owner rule); the inputs are recorded verbatim.

Sources: Ansys HFSS Floquet Ports (2024 R2) for the evanescent-order model;
Wang and Magnusson (1993) for the guided-mode-resonance window; the grounded
slab TE1 cutoff f_c = c / (4 h sqrt(eps_r - 1)) from standard grounded-slab
waveguide theory (Pozar).
"""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

from .contracts import RULE_VERDICT_SCHEMA

C0_MM_GHZ = 299.792458
NEPER_TO_DB = 20.0 / math.log(10.0)  # 8.685889638...
CRITIC_POLICY_VERSION = "unit-cell-critic/1"

PROPOSED_R2_FLOOR_DB = 30.0  # proposal section 2.4; owner decision 3 unresolved
PROPOSED_R2_FLOOR_SOURCE = "proposal 2026-09-14 section 2.4 (owner decision 3 unresolved; not an approved policy)"


def wavelength_mm(frequency_ghz: float) -> float:
    if not (isinstance(frequency_ghz, (int, float)) and math.isfinite(frequency_ghz) and frequency_ghz > 0):
        raise ValueError("frequency_ghz must be a positive finite number")
    return C0_MM_GHZ / float(frequency_ghz)


def k0_rad_per_mm(frequency_ghz: float) -> float:
    return 2.0 * math.pi / wavelength_mm(frequency_ghz)


def _positive(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _verdict(rule: str, formula_id: str, envelope: str, *, applicable: bool, verdict: str, inputs: dict[str, Any],
             results: dict[str, Any], explanation: str, action: str) -> dict[str, Any]:
    return {"schema": RULE_VERDICT_SCHEMA, "policy_version": CRITIC_POLICY_VERSION, "rule": rule,
            "formula_id": formula_id, "validity_envelope": envelope, "applicable": applicable, "verdict": verdict,
            "inputs": inputs, "results": results, "explanation": explanation, "action": action}


def _roster(roster: Sequence[Any] | None) -> list[tuple[float, float]]:
    if roster is None:
        return [(0.0, 0.0)]
    out = []
    for entry in roster:
        if isinstance(entry, dict):
            theta, phi = entry.get("theta_deg"), entry.get("phi_deg", 0.0)
        else:
            theta, phi = entry
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (theta, phi)) or not 0 <= theta < 90:
            raise ValueError("incidence roster entries need 0 <= theta_deg < 90 and a finite phi_deg")
        out.append((float(theta), float(phi)))
    return out


def transverse_wavenumbers(pitch_x_mm: float, pitch_y_mm: float, frequency_ghz: float, *, theta_deg: float = 0.0,
                           phi_deg: float = 0.0, order_range: int = 3) -> list[dict[str, Any]]:
    """|k_t,mn| for Floquet orders of an orthogonal lattice at one incidence."""
    k0 = k0_rad_per_mm(frequency_ghz)
    kx0 = k0 * math.sin(math.radians(theta_deg)) * math.cos(math.radians(phi_deg))
    ky0 = k0 * math.sin(math.radians(theta_deg)) * math.sin(math.radians(phi_deg))
    rows = []
    for m in range(-order_range, order_range + 1):
        for n in range(-order_range, order_range + 1):
            kx = kx0 + 2.0 * math.pi * m / pitch_x_mm
            ky = ky0 + 2.0 * math.pi * n / pitch_y_mm
            rows.append({"m": m, "n": n, "kt_rad_per_mm": math.hypot(kx, ky)})
    return rows


# --- R1 grating orders --------------------------------------------------------

def grating_free_pitch_limit_mm(f_max_ghz: float, theta_max_deg: float, exit_index: float = 1.0) -> float:
    """Specular-only pitch bound p < lambda_min / (n_exit + sin theta_max)."""
    lam = wavelength_mm(f_max_ghz)
    if not 0 <= theta_max_deg < 90:
        raise ValueError("theta_max_deg must be in [0, 90)")
    return lam / (_positive("exit_index", exit_index) + math.sin(math.radians(theta_max_deg)))


def rule_r1_grating_orders(*, pitch_x_mm: float, pitch_y_mm: float, f_max_ghz: float,
                           roster: Sequence[Any] | None = None, exit_indices: Sequence[float] = (1.0,),
                           specular_only: bool = True) -> dict[str, Any]:
    """Count propagating (m, n) orders in each exit medium at f_max over the roster."""
    px, py = _positive("pitch_x_mm", pitch_x_mm), _positive("pitch_y_mm", pitch_y_mm)
    points = _roster(roster)
    k0 = k0_rad_per_mm(f_max_ghz)
    theta_max = max(theta for theta, _ in points)
    propagating: list[dict[str, Any]] = []
    for index in exit_indices:
        n_exit = _positive("exit_index", index)
        for theta, phi in points:
            for row in transverse_wavenumbers(px, py, f_max_ghz, theta_deg=theta, phi_deg=phi):
                if (row["m"], row["n"]) != (0, 0) and row["kt_rad_per_mm"] < k0 * n_exit:
                    propagating.append({"m": row["m"], "n": row["n"], "theta_deg": theta, "phi_deg": phi,
                                        "exit_index": n_exit})
    limits = {str(index): grating_free_pitch_limit_mm(f_max_ghz, theta_max, index) for index in exit_indices}
    worst_pitch = max(px, py)
    verdict = "reject" if (propagating and specular_only) else "pass"
    explanation = (f"At f_max {f_max_ghz:g} GHz (lambda {wavelength_mm(f_max_ghz):.4f} mm) with theta_max {theta_max:g} deg, "
                   f"{len(propagating)} non-specular order(s) propagate; specular-only campaigns need pitch below "
                   f"{min(limits.values()):.4f} mm (largest pitch {worst_pitch:.4f} mm).")
    return _verdict("R1", "R1.grating_orders.v1", "all families; orthogonal lattice vectors", applicable=True,
                    verdict=verdict, inputs={"pitch_x_mm": px, "pitch_y_mm": py, "f_max_ghz": f_max_ghz,
                                             "roster": [{"theta_deg": t, "phi_deg": p} for t, p in points],
                                             "exit_indices": list(exit_indices), "specular_only": specular_only},
                    results={"propagating_orders": propagating, "pitch_limit_mm_by_exit_index": limits,
                             "largest_pitch_mm": worst_pitch},
                    explanation=explanation, action="reject" if verdict == "reject" else "none")


# --- R2 evanescent attenuation at the port -----------------------------------

def evanescent_attenuation_db(pitch_x_mm: float, pitch_y_mm: float, distance_mm: float, frequency_ghz: float, *,
                              theta_deg: float = 0.0, phi_deg: float = 0.0, exit_index: float = 1.0,
                              roster_orders: Sequence[tuple[int, int]] = ((0, 0),)) -> dict[str, Any]:
    """One-way attenuation A_mn = 8.686 sqrt(|k_t,mn|^2 - (k0 n)^2) d of the weakest excluded order."""
    k = k0_rad_per_mm(frequency_ghz) * _positive("exit_index", exit_index)
    weakest: dict[str, Any] | None = None
    for row in transverse_wavenumbers(pitch_x_mm, pitch_y_mm, frequency_ghz, theta_deg=theta_deg, phi_deg=phi_deg):
        if (row["m"], row["n"]) in set(map(tuple, roster_orders)):
            continue
        kt = row["kt_rad_per_mm"]
        if kt <= k:
            candidate = {"m": row["m"], "n": row["n"], "alpha_rad_per_mm": 0.0, "attenuation_db": 0.0, "propagating": True}
        else:
            alpha = math.sqrt(kt * kt - k * k)
            candidate = {"m": row["m"], "n": row["n"], "alpha_rad_per_mm": alpha,
                         "attenuation_db": NEPER_TO_DB * alpha * distance_mm, "propagating": False}
        if weakest is None or candidate["attenuation_db"] < weakest["attenuation_db"]:
            weakest = candidate
    assert weakest is not None
    return {"frequency_ghz": frequency_ghz, **weakest}


def rule_r2_evanescent_attenuation(*, pitch_x_mm: float, pitch_y_mm: float | None = None, port_offset_mm: float,
                                   f_max_ghz: float, floor_db: float | None, frequencies_ghz: Sequence[float] = (),
                                   roster: Sequence[Any] | None = None, exit_index: float = 1.0,
                                   roster_orders: Sequence[tuple[int, int]] = ((0, 0),),
                                   floor_source: str | None = None) -> dict[str, Any]:
    """Require the weakest excluded Floquet order to decay by at least ``floor_db`` at f_max.

    ``floor_db`` is caller-declared. When it is None the rule reports
    ``not_evaluable`` and still records the attenuation numbers, so the
    proposal's 30 dB value can be quoted without being applied as approved.
    """
    px = _positive("pitch_x_mm", pitch_x_mm)
    py = _positive("pitch_y_mm", pitch_y_mm) if pitch_y_mm is not None else px
    d = _positive("port_offset_mm", port_offset_mm)
    points = _roster(roster)
    per_frequency = []
    for frequency in list(frequencies_ghz) + [f_max_ghz]:
        worst = None
        for theta, phi in points:
            row = evanescent_attenuation_db(px, py, d, frequency, theta_deg=theta, phi_deg=phi, exit_index=exit_index,
                                            roster_orders=roster_orders)
            if worst is None or row["attenuation_db"] < worst["attenuation_db"]:
                worst = row
        per_frequency.append(worst)
    at_fmax = per_frequency[-1]
    envelope = "air port region above a periodic lattice with orthogonal lattice vectors"
    inputs = {"pitch_x_mm": px, "pitch_y_mm": py, "port_offset_mm": d, "f_max_ghz": f_max_ghz,
              "frequencies_ghz": list(frequencies_ghz), "floor_db": floor_db,
              "floor_source": floor_source or ("caller" if floor_db is not None else "unspecified"),
              "roster": [{"theta_deg": t, "phi_deg": p} for t, p in points], "exit_index": exit_index,
              "roster_orders": [list(o) for o in roster_orders]}
    results: dict[str, Any] = {"per_frequency": per_frequency, "attenuation_at_fmax_db": at_fmax["attenuation_db"],
                               "weakest_order": [at_fmax["m"], at_fmax["n"]], "propagating_order_present": at_fmax["propagating"]}
    if at_fmax["propagating"]:
        return _verdict("R2", "R2.evanescent_attenuation.v1", envelope, applicable=True, verdict="reject", inputs=inputs,
                        results=results, explanation="An excluded Floquet order propagates at f_max; no port offset can "
                        "attenuate it. Add it to the mode roster or reduce the pitch (R1).", action="reject")
    if floor_db is None:
        return _verdict("R2", "R2.evanescent_attenuation.v1", envelope, applicable=True, verdict="not_evaluable",
                        inputs=inputs, results=results,
                        explanation=f"Weakest excluded order ({at_fmax['m']},{at_fmax['n']}) decays {at_fmax['attenuation_db']:.2f} dB "
                        f"over {d:.4f} mm at {f_max_ghz:g} GHz. No attenuation floor was declared (proposal proposes "
                        f"{PROPOSED_R2_FLOOR_DB:g} dB one way; owner decision 3 unresolved), so no pass/fail is issued.",
                        action="declare floor_db")
    floor = _positive("floor_db", floor_db)
    required = floor / (NEPER_TO_DB * at_fmax["alpha_rad_per_mm"])
    results.update({"floor_db": floor, "margin_db": at_fmax["attenuation_db"] - floor,
                    "required_offset_mm": required, "required_offset_lambda0": required / wavelength_mm(f_max_ghz)})
    if at_fmax["attenuation_db"] >= floor:
        verdict, action = "pass", "none"
    else:
        verdict, action = "require_change", "raise port_offset and deembed to required_offset_mm, or add the order to the roster"
    explanation = (f"Weakest excluded order ({at_fmax['m']},{at_fmax['n']}) decays {at_fmax['attenuation_db']:.2f} dB over "
                   f"{d:.4f} mm at {f_max_ghz:g} GHz against a {floor:g} dB floor ({inputs['floor_source']}); "
                   f"{floor:g} dB needs {required:.4f} mm ({results['required_offset_lambda0']:.3f} lambda0 at f_max).")
    return _verdict("R2", "R2.evanescent_attenuation.v1", envelope, applicable=True, verdict=verdict, inputs=inputs,
                    results=results, explanation=explanation, action=action)


# --- R3 guided-mode-resonance window (heuristic) -----------------------------

DIELECTRIC_FAMILIES = frozenset({"hollow_cube_unit_cell", "grounded_slab_anchor", "all_dielectric"})
PATTERNED_METAL_FAMILIES = frozenset({"printed_square_patch", "strip_grating_anchor", "split_ring", "cross", "cut_wire",
                                      "jerusalem_cross"})


def rule_r3_guided_mode_resonance(*, family: str, pitch_mm: float, substrate_index: float, f_max_ghz: float,
                                  theta_max_deg: float = 0.0) -> dict[str, Any]:
    """Heuristic GMR onset f_gmr = c / (p (n_g + sin theta_max)); densify above it.

    Valid only for all-dielectric and unpatterned grounded-slab families. For
    patterned metal, loaded surface waves can exceed the substrate index, so
    the rule reports not_applicable and densification comes from native data.
    """
    p = _positive("pitch_mm", pitch_mm)
    n_g = _positive("substrate_index", substrate_index)
    envelope = "all-dielectric and unpatterned grounded-slab families only (Wang and Magnusson 1993 bound)"
    inputs = {"family": family, "pitch_mm": p, "substrate_index": n_g, "f_max_ghz": f_max_ghz,
              "theta_max_deg": theta_max_deg}
    if family in PATTERNED_METAL_FAMILIES or family not in DIELECTRIC_FAMILIES:
        return _verdict("R3", "R3.gmr_window.v1", envelope, applicable=False, verdict="not_applicable", inputs=inputs,
                        results={}, explanation="Patterned-metal (or unknown) family: loaded surface waves are not bounded by "
                        "the substrate index; densify from native data instead.", action="none")
    onset = C0_MM_GHZ / (p * (n_g + math.sin(math.radians(theta_max_deg))))
    onset_normal = C0_MM_GHZ / (p * n_g)
    grating_onset = C0_MM_GHZ / p
    inside = onset <= f_max_ghz
    return _verdict("R3", "R3.gmr_window.v1", envelope, applicable=True, verdict="warn" if inside else "pass",
                    inputs=inputs, results={"gmr_onset_ghz": onset, "gmr_onset_normal_ghz": onset_normal,
                                            "grating_onset_ghz": grating_onset, "window_reaches_band": inside},
                    explanation=f"Guided-mode-resonance window from about {onset:.1f} GHz (normal incidence {onset_normal:.1f} GHz) "
                    f"up to the grating onset {grating_onset:.1f} GHz with bulk index {n_g:.4f}; band top {f_max_ghz:g} GHz.",
                    action="densify the sweep above gmr_onset_ghz" if inside else "none")


# --- R4 grounded-laminate TE1 cutoff ----------------------------------------

def te1_cutoff_ghz(thickness_mm: float, eps_r: float) -> float:
    """f_c = c / (4 h sqrt(eps_r - 1)); infinite for eps_r <= 1 (no TE1 surface wave)."""
    h = _positive("thickness_mm", thickness_mm)
    if not (isinstance(eps_r, (int, float)) and math.isfinite(eps_r) and eps_r >= 1):
        raise ValueError("eps_r must be a finite number >= 1")
    if eps_r == 1:
        return math.inf
    return C0_MM_GHZ / (4.0 * h * math.sqrt(eps_r - 1.0))


def rule_r4_te1_cutoff(*, thickness_mm: float, eps_r: float, f_max_ghz: float) -> dict[str, Any]:
    """Reject when the grounded-slab TE1 cutoff falls at or below f_max (TM0 always exists)."""
    fc = te1_cutoff_ghz(thickness_mm, eps_r)
    verdict = "reject" if fc <= f_max_ghz else "pass"
    return _verdict("R4", "R4.grounded_slab_te1_cutoff.v1",
                    "grounded dielectric slab; necessary, not sufficient, for patterned metal (TM0 always exists)",
                    applicable=True, verdict=verdict,
                    inputs={"thickness_mm": thickness_mm, "eps_r": eps_r, "f_max_ghz": f_max_ghz},
                    results={"te1_cutoff_ghz": fc, "margin_ghz": (fc - f_max_ghz) if math.isfinite(fc) else math.inf},
                    explanation=(f"TE1 cutoff {fc:.2f} GHz for h {thickness_mm:g} mm at eps_r {eps_r:g}; band top {f_max_ghz:g} GHz "
                                 + ("is at or above the cutoff, so a TE1 surface wave can exist in the band." if verdict == "reject"
                                    else "is below the cutoff.")),
                    action="reduce thickness or eps_r, or lower f_max" if verdict == "reject" else "none")


# --- R7 sweep type -----------------------------------------------------------

def rule_r7_sweep_type(*, sweep_type: str, has_floquet_port: bool,
                       hfss_screen_tier_available: bool = False) -> dict[str, Any]:
    """Fast is refused with a Floquet port; Interpolating until an hfss_screen tier exists."""
    inputs = {"sweep_type": sweep_type, "has_floquet_port": has_floquet_port,
              "hfss_screen_tier_available": hfss_screen_tier_available}
    envelope = "all Floquet kinds (Ansys HFSS Floquet Ports, 2024 R2: sweep types supported with Floquet ports)"
    if sweep_type == "Fast" and has_floquet_port:
        return _verdict("R7", "R7.sweep_type.v1", envelope, applicable=True, verdict="reject", inputs=inputs, results={},
                        explanation="Fast sweep is not supported with a Floquet port; use Discrete.", action="reject")
    if sweep_type == "Interpolating" and not hfss_screen_tier_available:
        return _verdict("R7", "R7.sweep_type.v1", envelope, applicable=True, verdict="reject", inputs=inputs, results={},
                        explanation="Interpolating sweep is refused until an hfss_screen tier exists (M4).", action="reject")
    if sweep_type not in ("Discrete", "Interpolating", "Fast"):
        return _verdict("R7", "R7.sweep_type.v1", envelope, applicable=True, verdict="reject", inputs=inputs, results={},
                        explanation=f"Unknown sweep type {sweep_type!r}.", action="reject")
    return _verdict("R7", "R7.sweep_type.v1", envelope, applicable=True, verdict="pass", inputs=inputs, results={},
                    explanation=f"{sweep_type} sweep accepted.", action="none")


# --- R9 phase-length plausibility (post-solve, zero seat) -------------------

def unwrap_degrees(phases_deg: Sequence[float]) -> list[float]:
    out = [float(phases_deg[0])]
    for value in phases_deg[1:]:
        delta = (float(value) - out[-1] + 180.0) % 360.0 - 180.0
        out.append(out[-1] + delta)
    return out


def rule_r9_phase_length(*, frequencies_ghz: Sequence[float], reflection_phase_deg: Sequence[float],
                         reference_frequency_ghz: float, geometric_bounds_mm: tuple[float, float],
                         reference_plane: str, family: str = "dielectric",
                         max_branches: int = 8) -> dict[str, Any]:
    """De-embedded phase length and group length against geometric bounds.

    Model: reflection from an effective short at electrical distance L behind
    the reference plane, R = -exp(-j 2 k0 L), so 180 deg - phase = 2 k0 L
    (mod 360). The branch whose L lies inside [L_min, L_max] (air-equivalent
    to bulk-index path) is reported; group length L_g = c tau / 2 with
    tau = -d(phase)/d(omega) from a central difference around the reference.
    Advisory for resonant metal families.
    """
    freqs = [float(f) for f in frequencies_ghz]
    if len(freqs) != len(reflection_phase_deg) or len(freqs) < 3 or freqs != sorted(freqs):
        raise ValueError("R9 needs at least three increasing frequencies with one phase each")
    if reference_frequency_ghz not in freqs:
        raise ValueError("reference_frequency_ghz must be one of the swept frequencies")
    low, high = geometric_bounds_mm
    if not 0 < low <= high:
        raise ValueError("geometric_bounds_mm must be 0 < L_min <= L_max")
    index = freqs.index(reference_frequency_ghz)
    phase = float(reflection_phase_deg[index])
    k0 = k0_rad_per_mm(reference_frequency_ghz)
    branches = []
    for k in range(max_branches):
        length = math.radians((180.0 - phase) % 360.0 + 360.0 * k) / (2.0 * k0)
        branches.append({"branch": k, "phase_length_mm": length, "inside_bounds": low <= length <= high})
    inside = [b for b in branches if b["inside_bounds"]]
    unwrapped = unwrap_degrees(reflection_phase_deg)
    lo, hi = max(index - 1, 0), min(index + 1, len(freqs) - 1)
    dphi_domega = math.radians(unwrapped[hi] - unwrapped[lo]) / (2.0 * math.pi * (freqs[hi] - freqs[lo]) * 1e9)
    tau_s = -dphi_domega
    group_length_mm = C0_MM_GHZ * 1e9 * tau_s / 2.0  # c in mm/s times tau, halved for the round trip
    advisory = family in PATTERNED_METAL_FAMILIES
    results = {"branches": branches, "phase_length_mm": inside[0]["phase_length_mm"] if inside else None,
               "group_length_mm": group_length_mm, "group_delay_s": tau_s,
               "dispersion": "normal" if group_length_mm >= (inside[0]["phase_length_mm"] if inside else 0) else "anomalous",
               "bounds_mm": [low, high], "advisory": advisory}
    if inside:
        verdict = "pass"
        explanation = (f"Phase length {inside[0]['phase_length_mm']:.2f} mm at {reference_frequency_ghz:g} GHz (reference at {reference_plane}) "
                       f"inside geometric bounds {low:.2f} to {high:.2f} mm; group length {group_length_mm:.2f} mm ({results['dispersion']} dispersion).")
    else:
        verdict = "flag"
        explanation = (f"No phase-length branch at {reference_frequency_ghz:g} GHz lies inside {low:.2f} to {high:.2f} mm "
                       f"(nearest {min(branches, key=lambda b: min(abs(b['phase_length_mm'] - low), abs(b['phase_length_mm'] - high)))['phase_length_mm']:.2f} mm); "
                       "open a diagnosis record (de-embed sign or reference plane).")
    if advisory:
        verdict = "advisory_" + verdict
    return _verdict("R9", "R9.phase_length.v1", "anchors and dielectric families; advisory for resonant metal families",
                    applicable=True, verdict=verdict,
                    inputs={"frequencies_ghz": freqs, "reflection_phase_deg": [float(p) for p in reflection_phase_deg],
                            "reference_frequency_ghz": reference_frequency_ghz, "geometric_bounds_mm": [low, high],
                            "reference_plane": reference_plane, "family": family},
                    results=results, explanation=explanation, action="flag for diagnosis" if "flag" in verdict else "none")


# --- pre-solve orchestration ---------------------------------------------------

def presolve_verdicts(*, pitch_x_mm: float, pitch_y_mm: float, port_offset_mm: float, f_max_ghz: float,
                      sweep_type: str, floor_db: float | None, roster: Sequence[Any] | None = None,
                      laminate: tuple[float, float] | None = None, floor_source: str | None = None,
                      frequencies_ghz: Sequence[float] = ()) -> dict[str, dict[str, Any]]:
    """Run R1, R2, R7 and (with a laminate) R4 on one request; returns verdicts by rule id."""
    verdicts = {
        "R1": rule_r1_grating_orders(pitch_x_mm=pitch_x_mm, pitch_y_mm=pitch_y_mm, f_max_ghz=f_max_ghz, roster=roster),
        "R2": rule_r2_evanescent_attenuation(pitch_x_mm=pitch_x_mm, pitch_y_mm=pitch_y_mm, port_offset_mm=port_offset_mm,
                                             f_max_ghz=f_max_ghz, floor_db=floor_db, roster=roster,
                                             floor_source=floor_source, frequencies_ghz=frequencies_ghz),
        "R7": rule_r7_sweep_type(sweep_type=sweep_type, has_floquet_port=True),
    }
    if laminate is not None:
        thickness_mm, eps_r = laminate
        verdicts["R4"] = rule_r4_te1_cutoff(thickness_mm=thickness_mm, eps_r=eps_r, f_max_ghz=f_max_ghz)
    return verdicts


def hard_violations(verdicts: dict[str, dict[str, Any]]) -> list[str]:
    """Rule ids whose verdict blocks SimIR emission (reject or require_change)."""
    return [rule for rule, verdict in sorted(verdicts.items()) if verdict["verdict"] in ("reject", "require_change")]


__all__ = [
    "C0_MM_GHZ", "CRITIC_POLICY_VERSION", "NEPER_TO_DB", "PROPOSED_R2_FLOOR_DB", "PROPOSED_R2_FLOOR_SOURCE",
    "evanescent_attenuation_db", "grating_free_pitch_limit_mm", "hard_violations", "k0_rad_per_mm",
    "presolve_verdicts", "rule_r1_grating_orders", "rule_r2_evanescent_attenuation", "rule_r3_guided_mode_resonance",
    "rule_r4_te1_cutoff", "rule_r7_sweep_type", "rule_r9_phase_length", "te1_cutoff_ghz", "transverse_wavenumbers",
    "unwrap_degrees", "wavelength_mm",
]
