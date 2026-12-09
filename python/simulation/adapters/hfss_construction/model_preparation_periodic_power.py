"""Bounded E/H Fourier and power observables for prepared periodic HFSS cells.

This is postprocessing of exported fields, not a PDE solver or native launch.
For exp(+j*omega*t), a +Z traveling wave has exp(-j*kz*z); the evanescent
branch is kz=-j*alpha. Physical Fourier amplitudes use a separately declared
global basis. They never establish the saved native TE00/TM00 phasor mapping.
"""
from __future__ import annotations

import math
from typing import Any, Mapping


SCHEMA = "metaclaw.hfss.periodic-field-power/1"
AGGREGATE_SCHEMA = "metaclaw.hfss.periodic-two-plane-power/1"
C0_M_S = 299792458.0
ETA0_OHM = 376.730313668
MAX_SAMPLES_PER_PLANE = 1_000_000
MAX_MODE_SAMPLE_PRODUCTS = 50_000_000
EDGE_RELATIVE_TOLERANCE = 1e-6
GRID_RELATIVE_TOLERANCE = 1e-10
GRAZING_RELATIVE_MARGIN = 1e-10
SOURCE_PURITY_POLICY = "L1_sum_abs_unexpected_incoming_E_modal_amplitudes_over_expected_00_peak_E"


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError("Periodic field-power: " + reason)


def _spec(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return value.get("original_spec", value)


def _finite_positive(value: Any, name: str) -> float:
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, "finite positive " + name + " required")
    return float(value)


def _grid_axis(values, period_mm: float, name: str):
    import numpy as np
    axis = np.asarray(values, dtype=float)
    require(axis.ndim == 1 and len(axis) >= 4 and np.isfinite(axis).all(), "finite ordered " + name + " coordinates required")
    differences = np.diff(axis)
    require((differences > 0).all(), "strictly increasing " + name + " grid required")
    step = float(differences[0])
    tolerance = max(1e-12, period_mm * GRID_RELATIVE_TOLERANCE)
    require(np.max(np.abs(differences - step)) <= tolerance, "uniform " + name + " grid required")
    require(abs(float(axis[0]) + period_mm / 2) <= tolerance, name + " grid must start at exact cell minimum")
    closed = abs(float(axis[-1] - axis[0]) - period_mm) <= tolerance
    half_open = abs(float(axis[-1] - axis[0]) + step - period_mm) <= tolerance
    require(closed != half_open, name + " grid must cover one exact periodic cell")
    return axis, closed


def _complex_pair(value: complex) -> list[float]:
    return [float(value.real), float(value.imag)]


def _prepare_plane(spec, x_mm, y_mm, electric, magnetic):
    import numpy as np
    lx = _finite_positive(spec["geometry"]["lx_mm"], "Lx")
    ly = _finite_positive(spec["geometry"]["ly_mm"], "Ly")
    x, closed_x = _grid_axis(x_mm, lx, "X")
    y, closed_y = _grid_axis(y_mm, ly, "Y")
    e, h = np.asarray(electric, dtype=complex), np.asarray(magnetic, dtype=complex)
    require(e.shape == h.shape == (len(y), len(x), 3), "common (Ny,Nx,3) full complex E/H arrays required")
    require(np.isfinite(e).all() and np.isfinite(h).all(), "finite E/H data required; no interpolation/filling of missing samples")
    require(len(x)*len(y) <= MAX_SAMPLES_PER_PLANE, "plane exceeds bounded sample budget")
    edge_errors = {}
    for field, values in (("E", e), ("H", h)):
        scale = max(float(np.max(np.abs(values))), 1e-300)
        if closed_x:
            error = float(np.max(np.abs(values[:, -1, :] - values[:, 0, :])) / scale)
            require(error <= EDGE_RELATIVE_TOLERANCE, "inconsistent zero-phase periodic X field edges")
            edge_errors[field+"_x"] = error
        if closed_y:
            error = float(np.max(np.abs(values[-1, :, :] - values[0, :, :])) / scale)
            require(error <= EDGE_RELATIVE_TOLERANCE, "inconsistent zero-phase periodic Y field edges")
            edge_errors[field+"_y"] = error
    # Duplicate periodic endpoints carry no additional quadrature weight.
    if closed_x:
        x, e, h = x[:-1], e[:, :-1, :], h[:, :-1, :]
    if closed_y:
        y, e, h = y[:-1], e[:-1, :, :], h[:-1, :, :]
    modes = spec.get("modes_per_port")
    require(isinstance(modes, list) and 2 <= len(modes) <= 4096, "explicit retained polarized mode roster required")
    triples = [(row.get("m"), row.get("n"), row.get("polarization")) for row in modes]
    require(all(type(m) is int and type(n) is int and p in ("TE", "TM") for m, n, p in triples), "integer m/n and TE/TM required")
    require(len(set(triples)) == len(triples), "duplicate polarized Fourier order")
    require(triples[:2] == [(0, 0, "TE"), (0, 0, "TM")], "exact leading TE00/TM00 roster required")
    max_m, max_n = max(abs(row[0]) for row in triples), max(abs(row[1]) for row in triples)
    require(len(x) >= max(16, 4*max_m+4) and len(y) >= max(16, 4*max_n+4), "undersampled retained Fourier orders")
    require(len(modes)*len(x)*len(y) <= MAX_MODE_SAMPLE_PRODUCTS, "Fourier mode/sample product exceeds bounded work budget")
    return x, y, e, h, lx, ly, modes, edge_errors


def decompose_plane(specification: Mapping[str, Any], *, frequency_ghz: float, port: str,
                    plane_z_mm: float, x_mm, y_mm, electric_v_m, magnetic_a_m,
                    incident_column: str, incident_power_w: float = 1.0) -> dict[str, Any]:
    """Decompose a full complex air-plane export into forward/backward waves.

    Tangential E/H determine both directions independently. At (m,n)=(0,0),
    the independent global basis is TE E=+Y and TM E=+X for +Z, -X for -Z.
    This is an explicitly chosen mathematical convention, not an assignment
    inferred from an HFSS native mode label. Evanescent amplitudes are V/m
    under this same generalized E-vector convention and carry no real power.
    """
    import numpy as np
    spec = _spec(specification)
    require(spec.get("model_kind") == "two_sided_unbacked_periodic_screen", "periodic unbacked screen input required")
    require(spec.get("time_convention") == "exp(+j*omega*t)", "exact exp(+j*omega*t) convention required")
    require(port in ("P1", "P2"), "P1/P2 air plane required")
    require(incident_column in ("P1_X00", "P1_Y00", "P2_X00", "P2_Y00"), "fixed global X/Y fundamental incident column required")
    frequency_ghz = _finite_positive(frequency_ghz, "frequency")
    power_in = _finite_positive(incident_power_w, "incident power")
    require(type(plane_z_mm) in (int, float) and math.isfinite(plane_z_mm), "finite actual sampling z required")
    if port == "P1":
        require(.5 < plane_z_mm < spec["ports"]["P1_z_mm"], "P1 diagnostic plane must be in the top air offset")
    else:
        require(spec["ports"]["P2_z_mm"] < plane_z_mm < -.5, "P2 diagnostic plane must be in the bottom air offset")
    x, y, e, h, lx, ly, modes, edges = _prepare_plane(spec, x_mm, y_mm, electric_v_m, magnetic_a_m)
    area = lx*ly*1e-6
    expected_e = math.sqrt(2*ETA0_OHM*power_in/area)
    expected_h = expected_e/ETA0_OHM
    k0 = 2*math.pi*(frequency_ghz*1e9)/C0_M_S
    mu_omega = ETA0_OHM*k0
    global_z_flux = float(.5*area*np.mean(np.real(np.cross(e, np.conjugate(h))[:, :, 2])))
    require(math.isfinite(global_z_flux), "nonfinite independent E/H Poynting flux")
    cache = {}
    for m, n in {(row["m"], row["n"]) for row in modes}:
        kx, ky = 2*math.pi*m/(lx*1e-3), 2*math.pi*n/(ly*1e-3)
        kt = math.hypot(kx, ky)
        require(abs(k0*k0-kt*kt) > GRAZING_RELATIVE_MARGIN*k0*k0, "exact/near grazing modal normalization prohibited")
        kz = complex(np.sqrt(complex(k0*k0-kt*kt)))
        if kz.imag > 0:
            kz = -kz
        u = np.array([kx/kt, ky/kt, 0.]) if kt else np.array([1., 0., 0.])
        v = np.array([-u[1], u[0], 0.])
        kernel = np.exp(1j*(ky*y[:, None]*1e-3+kx*x[None, :]*1e-3))
        ef = np.mean(e*kernel[:, :, None], axis=(0, 1))
        hf = np.mean(h*kernel[:, :, None], axis=(0, 1))
        et, ep = complex(np.dot(ef, u)), complex(np.dot(ef, v))
        ht, hp = complex(np.dot(hf, u)), complex(np.dot(hf, v))
        te_plus, te_minus = .5*(ep-mu_omega/kz*ht), .5*(ep+mu_omega/kz*ht)
        tm_plus, tm_minus = .5*(k0/kz*et+ETA0_OHM*hp), .5*(-k0/kz*et+ETA0_OHM*hp)
        ez = -kt/k0*(tm_plus+tm_minus)
        hz = kt/mu_omega*(te_plus+te_minus)
        cache[(m, n)] = {"kz": kz, "TE": (te_plus, te_minus), "TM": (tm_plus, tm_minus),
                          "ez_residual": abs(ef[2]-ez)/expected_e,
                          "hz_residual": abs(hf[2]-hz)/expected_h}
    rows = []
    signed_modal_power = incoming_power = outgoing_power = forbidden_power = unexpected_l1 = 0.
    chosen_incoming = None
    for index, mode in enumerate(modes, 1):
        state = cache[(mode["m"], mode["n"])]
        plus, minus = state[mode["polarization"]]
        propagating = state["kz"].imag == 0.
        factor = area/(2*ETA0_OHM)*state["kz"].real/k0 if propagating else 0.
        p_plus, p_minus = factor*abs(plus)**2, factor*abs(minus)**2
        incoming, outgoing = (minus, plus) if port == "P1" else (plus, minus)
        p_in, p_out = (p_minus, p_plus) if port == "P1" else (p_plus, p_minus)
        selected = (incident_column.startswith(port+"_") and mode["m"] == mode["n"] == 0 and
                    mode["polarization"] == ("TM" if incident_column[3] == "X" else "TE"))
        if selected:
            chosen_incoming = abs(incoming)/expected_e
        else:
            unexpected_l1 += abs(incoming)/expected_e
        incoming_power += p_in
        outgoing_power += p_out
        signed_modal_power += p_plus-p_minus
        forbidden = mode.get("forbidden_for_ideal_00_input") is True
        if forbidden:
            forbidden_power += p_out
        rows.append({"native_roster_index_for_order_identity_only": index, "m": mode["m"], "n": mode["n"],
                     "polarization": mode["polarization"], "kz_per_m_re_im": _complex_pair(state["kz"]),
                     "propagating_real_power": propagating,
                     "E_amplitude_plus_z_v_m_re_im": _complex_pair(plus), "E_amplitude_minus_z_v_m_re_im": _complex_pair(minus),
                     "incoming_E_amplitude_over_expected_00_re_im": _complex_pair(incoming/expected_e),
                     "outgoing_E_amplitude_over_expected_00_re_im": _complex_pair(outgoing/expected_e),
                     "incoming_real_power_w": p_in if propagating else None,
                     "outgoing_real_power_w": p_out if propagating else None,
                     "forbidden_channel_retained": forbidden})
    return {"schema": SCHEMA, "port": port, "plane_z_mm": plane_z_mm, "frequency_ghz": frequency_ghz,
            "incident_column": incident_column, "incident_power_w": power_in,
            "expected_00_peak_e_v_m": expected_e,
            "spatial_phase_convention": "exp(-j*(kx*x+ky*y+kz*z)) under exp(+j*omega*t)",
            "evanescent_plus_z_branch": "kz=-j*alpha; field amplitude, no real-power contribution",
            "fundamental_global_basis": "TE:+Y both propagation directions; TM:+X for+Z,-X for-Z",
            "native_floquet_basis_phase_qualified": False,
            "incoming_propagating_power_w": incoming_power, "outgoing_propagating_power_w": outgoing_power,
            "outgoing_forbidden_propagating_power_w": forbidden_power,
            "independent_global_z_poynting_power_w": global_z_flux,
            "modal_global_z_power_w": signed_modal_power,
            "modal_independent_flux_disagreement_over_incident_power": abs(global_z_flux-signed_modal_power)/power_in,
            "source_purity_policy": SOURCE_PURITY_POLICY,
            "unexpected_incoming_normalized_amplitude_L1": unexpected_l1,
            "selected_incoming_amplitude_magnitude_over_expected": chosen_incoming,
            "selected_incoming_phase_calibration_qualified": False,
            "longitudinal_consistency_max_relative": max(max(state["ez_residual"], state["hz_residual"]) for state in cache.values()),
            "grid": {"nx": len(x), "ny": len(y), "periodic_endpoint_relative_errors": edges,
                     "duplicate_endpoints_excluded_from_quadrature": bool(edges),
                     "edge_tolerance_frozen": EDGE_RELATIVE_TOLERANCE,
                     "grid_tolerance_frozen": GRID_RELATIVE_TOLERANCE},
            "modes": rows, "scientifically_validated": False, "analyze_calls": 0}


def aggregate_planes(top: Mapping[str, Any], bottom: Mapping[str, Any], *, material_absorption_w: float | None = None) -> dict[str, Any]:
    """Combine independent plane decompositions into R/T/absorption/purity."""
    require(top.get("schema") == bottom.get("schema") == SCHEMA and top.get("port") == "P1" and bottom.get("port") == "P2",
            "ordered P1 top/P2 bottom field-power receipts required")
    for key in ("frequency_ghz", "incident_column", "incident_power_w", "source_purity_policy"):
        require(top.get(key) == bottom.get(key), "plane incident source/frequency/normalization differs")
    require(top["source_purity_policy"] == SOURCE_PURITY_POLICY, "frozen conservative L1 incoming-amplitude policy required")
    require([(m["m"], m["n"], m["polarization"]) for m in top["modes"]] ==
            [(m["m"], m["n"], m["polarization"]) for m in bottom["modes"]], "retained plane modal rosters differ")
    power = top["incident_power_w"]
    reflection, transmission = (top, bottom) if top["incident_column"].startswith("P1_") else (bottom, top)
    r, t = reflection["outgoing_propagating_power_w"]/power, transmission["outgoing_propagating_power_w"]/power
    absorption = None
    if material_absorption_w is not None:
        require(type(material_absorption_w) in (int, float) and math.isfinite(material_absorption_w) and material_absorption_w >= 0,
                "nonnegative finite material absorption integral required")
        absorption = material_absorption_w/power
    return {"schema": AGGREGATE_SCHEMA, "frequency_ghz": top["frequency_ghz"], "incident_column": top["incident_column"],
            "total_propagating_R": r, "total_propagating_T": t, "residual_absorption": 1-r-t,
            "volume_absorption": absorption,
            "volume_residual_absorption_difference": None if absorption is None else absorption-(1-r-t),
            "source_purity_policy": SOURCE_PURITY_POLICY,
            "aggregate_unexpected_incoming_normalized_amplitude_L1": top["unexpected_incoming_normalized_amplitude_L1"]+bottom["unexpected_incoming_normalized_amplitude_L1"],
            "forbidden_outgoing_propagating_power_over_incident": (top["outgoing_forbidden_propagating_power_w"]+bottom["outgoing_forbidden_propagating_power_w"])/power,
            "modal_independent_flux_disagreement_over_incident_max": max(top["modal_independent_flux_disagreement_over_incident_power"],bottom["modal_independent_flux_disagreement_over_incident_power"]),
            "native_floquet_basis_phase_qualified": False, "scientifically_validated": False, "analyze_calls": 0}
