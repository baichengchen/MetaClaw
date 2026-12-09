"""Vector-polarized radiative sources and scalar Rayleigh–Sommerfeld transmission.

This is a local planar thin-mask approximation, not a full Maxwell solve. The
finite sheet adds a transmitted-minus-background field to the untruncated bare
source, preserving spillover. No opaque aperture stop is implicit. All dimensions
are SI, phases use exp(+j omega t), outgoing waves exp(-j k R).
"""
from __future__ import annotations

import copy
import math
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np

from metaclaw_core.lens_contract import (C0, CANDIDATE_SCHEMA, MINIMIZED_METRICS, RESULT_SCHEMA,
                                         family_model, validate_candidate, validate_scene)

# What each objective metric is bound to; carried into every result so a number
# never appears without its observation plane, polarization and reference.
METRIC_BINDINGS = {
    "target_intensity": "beam-weighted relative |E|^2 summed over all polarization components of the Tx illumination at the requested goal points (records[].metrics.requested_focus_m, world frame); identical unit-L2 excitation normalization, no per-candidate renormalization",
    "receive_sensitivity": "beam-weighted relative |E|^2 of the reciprocal Rx excitation at the requested goal points",
    "two_way_sensitivity": "beam-weighted relative |h_rx . h_tx|^2 at the requested goal points; weak isotropic point scatterer with identity polarization dyadic, receive combiner conjugated",
    "target_enhancement_dB": "10 log10(target_intensity / same-excitation bare target intensity)",
    "two_way_enhancement_dB": "10 log10(two_way_sensitivity / same-excitation bare two-way sensitivity)",
    "focus_position_error_m": "distance from the nearest requested goal point to the largest sampled Tx |E|^2 on the declared observation grid (scene.observation, unchanged plane); a boundary maximum is not a focus",
    "spot_size_m": "twice the intensity-weighted RMS radius inside the requested focal disk on the fixed 17x17 transverse diagnostic plane through each goal point (plane normal = goal.direction, span = 3 radii)",
    "focal_region_fraction": "sampled intensity inside the requested focal disk divided by the intensity on the whole diagnostic plane; not system efficiency",
    "sidelobe_ratio": "largest sampled intensity outside the focal disk over the largest inside it, on the diagnostic plane",
    "local_slab_transmission_fraction": "incident-intensity-weighted local |t|^2 over transmissive lenses; analytical auxiliary, not solved flux",
    "local_slab_reflection_fraction": "incident-intensity-weighted local |Gamma|^2 over reflective lenses; analytical auxiliary, not solved flux",
}


def rotation_matrix(angles: list[float]) -> np.ndarray:
    x, y, z = np.deg2rad(angles)
    cx, cy, cz, sx, sy, sz = np.cos(x), np.cos(y), np.cos(z), np.sin(x), np.sin(y), np.sin(z)
    return np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array(
        [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])


def transform_points(points: np.ndarray, transform: dict) -> np.ndarray:
    return np.asarray(points, dtype=float) @ rotation_matrix(transform["rotation_deg"]).T + transform["position_m"]


def _local_elements(aperture: dict) -> np.ndarray:
    if aperture["kind"] == "custom":
        return np.array([e["position_m"] for e in aperture["elements"]], dtype=float)
    nx, ny = aperture["counts"]
    if aperture["kind"] == "single":
        nx = ny = 1
    elif aperture["kind"] == "ula":
        ny = 1
    xx, yy = np.meshgrid((np.arange(nx)-(nx-1)/2)*aperture["pitch_m"][0],
                         (np.arange(ny)-(ny-1)/2)*aperture["pitch_m"][1])
    return np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))


def aperture_elements(aperture: dict) -> np.ndarray:
    """Return physical element world positions; single is the one-element case."""
    return transform_points(_local_elements(aperture), aperture["transform"])


def excitation_weights(aperture: dict, state: dict, frequency: float,
                       reference_frequency: float | None = None, receive: bool = False) -> np.ndarray:
    positions = aperture_elements(aperture)
    n = len(positions)
    ref = frequency if reference_frequency is None else reference_frequency
    fphase = frequency if state["phase_model"] == "true_time_delay" else ref
    k = 2*np.pi*fphase/C0
    if state["kind"] == "explicit":
        pair = np.asarray(state["weights"], dtype=float)
        if pair.shape != (n, 2):
            raise ValueError(f"Explicit excitation requires {n} complex weight pairs")
        weights = pair[:, 0] + 1j*pair[:, 1]
        if receive:
            weights = weights.conj()  # explicit weights are c in c^H v
        if state["phase_model"] == "true_time_delay":
            raise ValueError("Explicit complex phasors do not uniquely define time delays; use focus/steer TTD")
    else:
        if state["kind"] == "focus":
            distances = np.linalg.norm(positions - np.asarray(state["focus_m"]), axis=1)
            phase = k*(distances-distances[0])
        elif state["kind"] == "steer":
            phase = -k*(positions-positions[0]) @ np.asarray(state["direction"])
        else:
            local_normal = rotation_matrix(aperture["transform"]["rotation_deg"])[:, 2]
            phase = -k*(positions-positions[0]) @ local_normal
        weights = np.exp(1j*phase)
    if state["taper"] == "hann" and n > 2:
        local = _local_elements(aperture)
        taper = np.ones(n)
        for axis in (0, 1):
            extent = np.ptp(local[:, axis])
            if extent > 0:
                taper *= 0.5*(1+np.cos(2*np.pi*(local[:, axis]-np.mean(local[:, axis]))/(extent+aperture["pitch_m"][axis]*2)))
        weights *= taper
    bits = state["phase_bits"]
    if bits:
        step = 2*np.pi/(2**bits)
        weights = np.abs(weights)*np.exp(1j*np.round(np.angle(weights)/step)*step)
    norm = np.linalg.norm(weights)
    if norm <= 1e-15:
        raise ValueError("Excitation weights must contain nonzero power")
    return weights/norm


def _response(aperture: dict, frequency: float) -> complex:
    rows = aperture.get("frequency_response", [])
    if rows:
        rows = sorted(rows, key=lambda r: r["frequency_Hz"])
        x = np.array([r["frequency_Hz"] for r in rows])
        if frequency < x[0] or frequency > x[-1] or len(set(x)) != len(x):
            raise ValueError("Complex element response must cover every requested frequency without extrapolation")
        values = np.array([complex(*r["response"]) for r in rows])
        return complex(np.interp(frequency, x, values.real), np.interp(frequency, x, values.imag))
    return complex(*aperture.get("response", [1, 0]))


def source_fields(spec: dict, aperture_key: str, beam: dict, points: Any, frequency: float) -> np.ndarray:
    """Complex [points,3] radiative E in relative units; no reactive/coupled fields.

    The scalar isotropic model carries a fixed polarization vector. Cosine and
    radiative dipole models project each physical element's polarization onto its
    propagation transverse plane. Rx is a reciprocal sensitivity excitation,
    with explicit receive weights interpreted as c in c^H v.
    """
    aperture = spec[aperture_key]
    weights = excitation_weights(aperture, beam[aperture_key], frequency,
                                 spec["reference_frequency_Hz"], aperture_key == "rx")
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    out = np.empty((len(points), 3), dtype=complex)
    for start in range(0, len(points), 2048):
        out[start:start+2048] = source_basis(aperture, points[start:start+2048], frequency) @ weights
    return out


def source_basis(aperture: dict, points: Any, frequency: float) -> np.ndarray:
    """Unweighted physical element fields [P,3,N], reusable across beam weights."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    positions = aperture_elements(aperture)
    k = 2*np.pi*frequency/C0
    out = np.zeros((len(points), 3, len(positions)), dtype=complex)
    world_rotation = rotation_matrix(aperture["transform"]["rotation_deg"])
    common_response = _response(aperture, frequency)
    for index, position in enumerate(positions):
        element = aperture["elements"][index] if aperture["kind"] == "custom" else {}
        rot = world_rotation @ rotation_matrix(element.get("rotation_deg", [0, 0, 0]))
        pol = rot @ np.asarray(element.get("polarization", aperture["polarization"]))
        delta = points-position
        radius = np.linalg.norm(delta, axis=1)
        if np.any(radius < C0/frequency*1e-4):
            raise ValueError("An observation/lens point coincides with a source; radiative model is singular")
        direction = delta/radius[:, None]
        response = common_response*complex(*element.get("response", [1, 0]))*np.exp(-1j*k*radius)/radius
        if aperture["element_model"] == "isotropic_scalar":
            out[:, :, index] = response[:, None]*pol
        else:
            transverse = pol[None, :] - direction*(direction @ pol)[:, None]
            if aperture["element_model"] == "cosine":
                response *= np.maximum(direction @ rot[:, 2], 0)
            out[:, :, index] = response[:, None]*transverse
    return out


def lens_grid(lens: dict, order: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Midpoint samples in each exact rectangular cell; no padded opaque stop."""
    nx, ny = lens["grid_shape"]
    sx, sy = lens["size_m"]
    xx, yy = np.meshgrid((np.arange(nx*order)+0.5)*sx/(nx*order)-sx/2,
                         (np.arange(ny*order)+0.5)*sy/(ny*order)-sy/2)
    local = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    cell_x = np.tile(np.arange(nx*order)//order, ny*order)
    cell_y = np.repeat(np.arange(ny*order)//order, nx*order)
    cell = cell_y*nx+cell_x
    if lens["shape"] == "circle":
        centers_x = (cell_x+0.5)*sx/nx-sx/2
        centers_y = (cell_y+0.5)*sy/ny-sy/2
        active = (centers_x/(sx/2))**2+(centers_y/(sy/2))**2 <= 1
    else:
        active = np.ones(len(cell), dtype=bool)
    return transform_points(local[active], lens["transform"]), cell[active], active, sx*sy/(nx*ny*order**2)


def goal_points(spec: dict, beam: dict) -> tuple[np.ndarray, np.ndarray]:
    goal = beam["goal"]
    points = np.asarray(goal["points_m"], dtype=float)
    weights = np.asarray(goal["weights"], dtype=float)
    if goal["kind"] in ("collimation", "scan_coverage"):
        # Directional reference probes are explicit finite-range measurements;
        # angular directivity requires a separate full-sphere power integral.
        origin = np.asarray(spec["observation"]["origin_m"], dtype=float)
        if goal.get("reference", "world") != "world":
            lens = next(l for l in spec["lenses"] if l["id"] == goal["reference"])
            origin = np.asarray(lens["transform"]["position_m"])
        return (origin+_goal_direction(spec, beam)*spec["observation"]["range_m"][1])[None, :], np.ones(1)
    if goal["kind"] == "region":
        radius = goal["radius_m"]
        # Equal area square quadrature: explicit region, never one optimized sample.
        offsets = np.array([[x, y, 0] for y in (-radius*2/3, 0, radius*2/3)
                            for x in (-radius*2/3, 0, radius*2/3)])
        points = (points[:, None, :]+offsets).reshape(-1, 3)
        weights = np.repeat(weights/9, 9)
    if goal.get("reference", "world") != "world":
        lens = next(l for l in spec["lenses"] if l["id"] == goal["reference"])
        points = transform_points(points, lens["transform"])
    return points, weights/weights.sum()


def _goal_direction(spec: dict, beam: dict) -> np.ndarray:
    direction = np.asarray(beam["goal"]["direction"], dtype=float)
    if beam["goal"].get("reference", "world") != "world":
        lens = next(l for l in spec["lenses"] if l["id"] == beam["goal"]["reference"])
        direction = rotation_matrix(lens["transform"]["rotation_deg"]) @ direction
    return direction


def phase_seed(spec: dict, lens: dict) -> np.ndarray:
    """Conjugate-phase seed; identical form for transmission and for reflection back to the source side."""
    points, cells, _, _ = lens_grid(lens)
    count = math.prod(lens["grid_shape"])
    phasors = np.zeros(len(points), dtype=complex)
    reference = spec["reference_frequency_Hz"]
    k = 2*np.pi*reference/C0
    reflective = lens["interaction"] == "reflective"
    normal = rotation_matrix(lens["transform"]["rotation_deg"])[:, 2]
    position = np.asarray(lens["transform"]["position_m"], dtype=float)
    for beam in spec["beams"]:
        for side in ("tx", "rx"):
            if lens["applies_to"] not in (side, "both"):
                continue
            inc = source_fields(spec, side, beam, points, reference)
            # Co-polar tangential component; null cells do not select an unstable phase.
            tangent = rotation_matrix(lens["transform"]["rotation_deg"])[:, 0]
            scalar = inc @ tangent
            if np.max(np.abs(scalar), initial=0) < 1e-12:
                tangent = rotation_matrix(lens["transform"]["rotation_deg"])[:, 1]
                scalar = inc @ tangent
            active = np.abs(scalar) > np.max(np.abs(scalar), initial=0)*1e-10
            goals, weights = goal_points(spec, beam)
            if beam["goal"]["kind"] in ("collimation", "scan_coverage"):
                direction = _goal_direction(spec, beam)
                if reflective and direction @ normal >= -1e-9:
                    raise ValueError(f"Reflective lens '{lens['id']}' can only collimate back toward the source side; the requested "
                                     "direction has a non-negative component along the lens normal (transmission side)")
                kernel_phase = k*(points @ direction)
                target = np.exp(-1j*(np.angle(scalar)+kernel_phase))
            else:
                if reflective and np.any((goals-position) @ normal >= -1e-9):
                    raise ValueError(f"Reflective lens '{lens['id']}' focus/region points must lie on the source side of the lens plane "
                                     "(lens local z < 0); a metal-backed lens redirects power back toward its illumination")
                radius = np.linalg.norm(goals[:, None, :]-points[None, :, :], axis=2)
                if np.min(radius) < 1e-9:
                    raise ValueError("Focus may not lie on the lens synthesis sample")
                target = np.sum(np.sqrt(weights)[:, None]*np.exp(1j*(k*radius-np.angle(scalar))), axis=0)
            phasors += beam.get("weight", 1)*np.where(active, target, 0)
    phase = np.zeros(count)
    phase[cells] = np.angle(phasors)+lens.get("phase_offset_rad", 0)
    return phase


def slab_transmission(thickness: Any, frequency: float, material: dict) -> np.ndarray:
    """Air/slab/air E transmission relative to identical air path, including loss.

    Normal-incidence coherent Fresnel multiple reflections; local columns ignore
    edge coupling, refraction and nonnormal response. Im(n)<=0 is passive for +jwt.
    """
    height = np.asarray(thickness, dtype=float)
    n = np.sqrt(complex(material["epsilon_r"], -material["epsilon_r"]*material["loss_tangent"]))
    k = 2*np.pi*frequency/C0
    r = (n-1)/(n+1)
    travel = np.exp(-1j*k*n*height)
    return (1-r*r)*travel/(1-r*r*travel*travel)*np.exp(1j*k*height)


def slab_transmission_index(thickness: Any, frequency: float, index: Any) -> np.ndarray:
    """Air/slab/air transmission for a per-cell complex refractive index (Im(n) <= 0 passive)."""
    height = np.asarray(thickness, dtype=float)
    n = np.asarray(index, dtype=complex)
    k = 2*np.pi*frequency/C0
    r = (n-1)/(n+1)
    travel = np.exp(-1j*k*n*height)
    return (1-r*r)*travel/(1-r*r*travel*travel)*np.exp(1j*k*height)


def grounded_slab_reflection(thickness: Any, frequency: float, material: dict, *, reference: str = "pec_plane") -> np.ndarray:
    """Normal-incidence reflection from a lossy dielectric slab of thickness h on a PEC backing.

    Z_in = j eta_d tan(k_d h), k_d = k n, eta_d = eta0/n, n = sqrt(eps_r (1 - j tan d)), Im(n) <= 0.
    Gamma_face = (Z_in - eta0)/(Z_in + eta0) = -(r + P)/(1 + r P) with r = (n-1)/(n+1), P = exp(-2 j k n h).
    exp(+j omega t): h -> 0 gives -1 (bare PEC); a lossless quarter-wave slab gives +1;
    |Gamma_face| = 1 lossless and < 1 lossy. reference="pec_plane" multiplies by exp(+2 j k h),
    the thin-sheet coefficient at the flat PEC plane for a dielectric extending h toward the
    source through the same air path (the analogue of the air-path reference in slab_transmission).
    """
    height = np.asarray(thickness, dtype=float)
    n = np.sqrt(complex(material["epsilon_r"], -material["epsilon_r"]*material["loss_tangent"]))
    k = 2*np.pi*frequency/C0
    r = (n-1)/(n+1)
    P = np.exp(-2j*k*n*height)
    face = -(r+P)/(1+r*P)
    if reference == "face":
        return face
    if reference != "pec_plane":
        raise ValueError("reference must be face or pec_plane")
    return face*np.exp(2j*k*height)


def effective_permittivity(material: dict, infill: Any) -> np.ndarray:
    """Complex effective permittivity from the user-declared model; never extrapolated."""
    model = material["effective_permittivity"]
    fraction = np.asarray(infill, dtype=float)
    bulk = complex(material["epsilon_r"], -material["epsilon_r"]*material["loss_tangent"])
    kind = model["model"]
    if kind == "linear_volume_average":
        return 1+fraction*(bulk-1)
    if kind == "maxwell_garnett":
        host = 1.0
        return host*(1+3*fraction*(bulk-host)/(bulk+2*host-fraction*(bulk-host)))
    rows = model["table"]
    grid = np.array([row["infill_fraction"] for row in rows], dtype=float)
    if np.any(fraction < grid[0]-1e-12) or np.any(fraction > grid[-1]+1e-12):
        raise ValueError("Infill fraction lies outside the tabulated effective-permittivity domain; no extrapolation")
    eps = np.interp(fraction, grid, [row["epsilon_r"] for row in rows])
    tand = np.interp(fraction, grid, [row["loss_tangent"] for row in rows])
    return eps*(1-1j*tand)


def unit_cell_transmission(table: dict, state_index: Any, frequency: float) -> np.ndarray:
    """Characterized complex S21 per selected state, linearly interpolated inside the declared grid only."""
    grid = np.asarray(table["frequency_grid_Hz"], dtype=float)
    if frequency < grid[0]-1e-6 or frequency > grid[-1]+1e-6:
        raise ValueError(f"Frequency {frequency:g} Hz lies outside the unit-cell table domain {grid[0]:g}-{grid[-1]:g} Hz; no extrapolation")
    values = np.array([[complex(*pair) for pair in state["transmission"]] for state in table["states"]])
    if len(grid) == 1:
        per_state = values[:, 0]
    else:
        per_state = np.array([complex(np.interp(frequency, grid, row.real), np.interp(frequency, grid, row.imag)) for row in values])
    return per_state[np.asarray(state_index, dtype=int)]


def surface_response(lens: dict, frequency: float) -> np.ndarray:
    """Local complex coefficient per cell: transmission t, or reflection Gamma for a reflective lens."""
    family, reflective = lens["family"], lens["interaction"] == "reflective"
    if family == "ideal_phase_sheet":
        return np.exp(1j*np.asarray(lens["phase_rad"], dtype=float))
    if family == "dielectric_thickness":
        if reflective:
            return grounded_slab_reflection(lens["thickness_m"], frequency, lens["material"])
        return slab_transmission(lens["thickness_m"], frequency, lens["material"])
    if family == "metal_zone_plate":
        return np.asarray(lens["mask"], dtype=float).astype(complex)
    if family == "dielectric_grin":
        eps = effective_permittivity(lens["material"], lens["infill_fraction"])
        return slab_transmission_index(lens["thickness_m"], frequency, np.sqrt(eps))
    if family == "transmitarray":
        return unit_cell_transmission(lens["cell_table"], lens["state_index"], frequency)
    raise ValueError("Unknown lens family")


def physical_depth(lens: dict) -> float:
    """Extent of the physical structure along the lens normal beyond its reference plane."""
    if lens["family"] in ("ideal_phase_sheet", "metal_zone_plate"):
        return 0.0
    return float(max(lens["thickness_m"], default=0.0))


def _select_levels(desired: np.ndarray, responses: np.ndarray, active: np.ndarray) -> tuple[np.ndarray, dict]:
    """Nearest-phase realizable level per cell after a global piston search.

    The seed's constant is arbitrary, so choosing it at synthesis to minimise the
    circular realization error is a design decision; it is not a per-candidate
    score renormalization and it never changes evaluated fields afterwards.
    """
    phases = np.angle(responses)
    best = None
    for piston in np.linspace(-np.pi, np.pi, 72, endpoint=False):
        error = np.angle(np.exp(1j*(phases[None, :]-(desired[:, None]+piston))))
        index = np.argmin(np.abs(error), axis=1)
        chosen = np.abs(error[np.arange(len(desired)), index])
        rms = float(np.sqrt(np.mean(chosen[active]**2))) if active.any() else 0.0
        if best is None or rms < best[0]-1e-15:
            best = (rms, float(piston), index, chosen)
    rms, piston, index, chosen = best
    ordered = np.sort(phases)
    gaps = np.diff(np.append(ordered, ordered[0]+2*np.pi)) if len(ordered) > 1 else np.array([2*np.pi])
    return index, {"realizable_levels": int(len(responses)), "maximum_phase_gap_rad": float(np.max(gaps)),
                   "piston_rad": piston, "rms_error_rad": rms,
                   "max_error_rad": float(np.max(chosen[active])) if active.any() else 0.0,
                   "amplitude_min": float(np.min(np.abs(responses[index][active]))) if active.any() else None,
                   "amplitude_mean": float(np.mean(np.abs(responses[index][active]))) if active.any() else None}


def realize_reflective_thickness(phase: np.ndarray, lens: dict, frequency: float, active: np.ndarray) -> tuple[np.ndarray, dict]:
    """Invert arg Gamma(h) on its first monotone branch, quantized to thickness_step_m."""
    lo, hi, step = lens["min_thickness_m"], lens["max_thickness_m"], lens["thickness_step_m"]
    material = lens["material"]
    n = np.sqrt(complex(material["epsilon_r"], -material["epsilon_r"]*material["loss_tangent"]))
    fine = C0/frequency/(64*max(abs(n), 1.0))
    count = int(math.ceil((hi-lo)/fine))+1 if hi > lo else 1
    if count > 262144:
        fine, count = (hi-lo)/262143, 262144
    heights = lo+fine*np.arange(count)
    heights[-1] = min(heights[-1], hi)
    unwrapped = np.unwrap(np.angle(grounded_slab_reflection(heights, frequency, material)))
    drop = unwrapped[0]-unwrapped
    # First monotone branch: the phase decreases with height (exp(+j omega t))
    # until it has wrapped once. Beyond it the map is multivalued, and for a
    # very lossy thick slab the front-face term eventually dominates.
    # Half-wave plateaus (P = +1) are nearly stationary but still monotone; only a
    # genuine turn-back of more than 0.05 rad above the running minimum ends the branch.
    reversal = np.flatnonzero(unwrapped-np.minimum.accumulate(unwrapped) > 0.05)
    beyond = np.flatnonzero(drop >= 2*np.pi)
    stop = min([len(heights)-1, *(([reversal[0]] if len(reversal) else [])), *(([beyond[0]] if len(beyond) else []))])
    branch_end = float(heights[stop])
    drop = drop[:stop+1]
    levels = lo+step*np.arange(int(math.floor((min(hi, branch_end)-lo)/step+1e-9))+1)
    levels = levels[levels <= min(hi, branch_end)+1e-12]
    if not len(levels):
        levels = np.array([lo])
    responses = grounded_slab_reflection(levels, frequency, material)
    index, info = _select_levels(phase, responses, active)
    info.update({"method": "arg Gamma(h) inverted on the first monotone branch, quantized to thickness_step_m",
                 "branch_end_thickness_m": branch_end, "phase_span_rad": float(min(np.max(drop), 2*np.pi)),
                 "thickness_levels": [float(v) for v in levels]})
    return levels[index], info


def realize_grin_infill(phase: np.ndarray, lens: dict, frequency: float, active: np.ndarray) -> tuple[np.ndarray, dict]:
    model = lens["material"]["effective_permittivity"]
    lo, hi = model["infill_fraction_range"]
    step = model["infill_step"]
    levels = lo+step*np.arange(int(math.floor((hi-lo)/step+1e-9))+1)
    levels = np.clip(levels, lo, hi)
    if abs(levels[-1]-hi) > 1e-12:
        levels = np.append(levels, hi)
    eps = effective_permittivity(lens["material"], levels)
    responses = slab_transmission_index(np.full(len(levels), lens["slab_thickness_m"]), frequency, np.sqrt(eps))
    index, info = _select_levels(phase, responses, active)
    info.update({"method": f"nearest realizable transmission phase over quantized infill levels through the {model['model']} effective permittivity at fixed slab_thickness_m",
                 "mixing_model": model["model"], "mixing_model_status": model["status"],
                 "infill_levels": [float(v) for v in levels],
                 "epsilon_r_eff_range": [float(np.min(eps.real)), float(np.max(eps.real))]})
    return levels[index], info


def realize_transmitarray_states(phase: np.ndarray, lens: dict, frequency: float, active: np.ndarray) -> tuple[np.ndarray, dict]:
    table = lens["cell_table"]
    responses = unit_cell_transmission(table, np.arange(len(table["states"])), frequency)
    index, info = _select_levels(phase, responses, active)
    info.update({"method": "per-cell state whose characterized transmission phase is nearest the required phase (after a global piston)",
                 "table_id": table["id"], "table_status": table["status"], "state_ids": [state["id"] for state in table["states"]]})
    return index, info


def zone_plate_mask(phase: np.ndarray, lens: dict, active: np.ndarray) -> np.ndarray:
    """Classic binary Fresnel (Soret) zones from the actual incident phase and target.

    The seed difference to the reference (centre) cell equals k times the extra
    source-cell-target path, so zone n spans n lambda/2 of extra path: even zones
    (starting with the central one) are open, odd zones opaque, i.e. open where
    sin(seed - seed_reference) >= 0. phase_offset_rad shifts the boundaries; the
    result is exact per cell centre, i.e. a pixelated zone plate.
    """
    nx, ny = lens["grid_shape"]
    reference_cell = (ny//2)*nx+nx//2
    offset = float(lens.get("phase_offset_rad", 0.0))
    open_cells = np.sin(phase-phase[reference_cell]+offset) >= 0
    mask = np.where(open_cells, 1, 0)
    mask[~active] = 1
    return mask


def check_transmitarray_domain(spec: dict, lens: dict) -> dict:
    """Reject illumination outside the table's incidence/polarization validity; no extrapolation."""
    table = lens["cell_table"]
    validity = table["validity"]
    points, _, _, _ = lens_grid(lens)
    rotation = rotation_matrix(lens["transform"]["rotation_deg"])
    normal, axis = rotation[:, 2], rotation @ np.asarray(validity["polarization"]["axis_local"], dtype=float)
    theta_max = validity["incidence_theta_deg"][1]
    minimum = validity["polarization"]["minimum_copolar_fraction"]
    report = {"incidence_model": "angle between the lens normal and the ray from each aperture's mean element position (phase-centre approximation) to each cell",
              "maximum_incidence_deg": 0.0, "minimum_copolar_fraction": 1.0}
    for side in ("tx", "rx"):
        if lens["applies_to"] not in (side, "both"):
            continue
        centre = aperture_elements(spec[side]).mean(axis=0)
        direction = points-centre
        cosine = (direction @ normal)/np.linalg.norm(direction, axis=1)
        theta = float(np.max(np.degrees(np.arccos(np.clip(np.abs(cosine), 0, 1)))))
        report["maximum_incidence_deg"] = max(report["maximum_incidence_deg"], theta)
        if theta > theta_max+1e-9:
            raise ValueError(f"Incidence angle {theta:.2f} deg from the {side} aperture phase centre onto transmitarray '{lens['id']}' exceeds the "
                             f"characterized validity {theta_max:g} deg; no extrapolation (move the lens or supply a table characterized at this incidence)")
        for beam in spec["beams"]:
            inc = source_fields(spec, side, beam, points, spec["reference_frequency_Hz"])
            tangential = inc-normal[None, :]*(inc @ normal)[:, None]
            total = float(np.sum(np.abs(tangential)**2))
            fraction = float(np.sum(np.abs(tangential @ axis)**2))/total if total > 0 else 0.0
            report["minimum_copolar_fraction"] = min(report["minimum_copolar_fraction"], fraction)
            if fraction < minimum-1e-12:
                raise ValueError(f"Co-polar fraction {fraction:.3f} of the {side} illumination along the characterized cell axis of '{lens['id']}' "
                                 f"(beam {beam['id']}) is below the table's declared minimum {minimum:g}; polarization validity is not met")
    return report


def uniform_control(candidate: dict) -> dict:
    """Uniform-material / fully open / single-state control at the same pose; a baseline, not a proposal."""
    uniform = copy.deepcopy(candidate)
    uniform["id"] = "uniform-control"
    for lens in uniform["lenses"]:
        count = len(lens["phase_rad"])
        lens["phase_rad"] = [0.]*count
        family = lens["family"]
        if family == "dielectric_thickness":
            lens["thickness_m"] = [lens["min_thickness_m"]]*count
        elif family == "metal_zone_plate":
            lens["mask"] = [1]*count
        elif family == "dielectric_grin":
            lens["infill_fraction"] = [lens["material"]["effective_permittivity"]["infill_fraction_range"][1]]*count
        elif family == "transmitarray":
            lens["state_index"] = [0]*count
        lens["synthesis"] = {"kind": "uniform_control", "note": "uniform-material / open-screen / single-state control at the candidate pose"}
    return uniform


def compile_candidate(spec: dict, candidate: dict | None = None) -> dict:
    spec = validate_scene(spec)
    for lens in spec["lenses"]:
        if lens["family"] == "transmitarray":
            check_transmitarray_domain(spec, lens)
    if candidate is None and spec.get("initial_candidate") is not None:
        # A retained physical design is a seed, never an invitation to regenerate
        # its cell map from a newly edited goal, array or frequency selection.
        candidate = validate_candidate(spec, spec["initial_candidate"])
        candidate["seed_candidate_id"] = candidate["id"]
        candidate["id"] = "lens-candidate-"+uuid.uuid4().hex[:12]
        for declared, realized in zip(spec["lenses"], candidate["lenses"]):
            realized["transform"] = copy.deepcopy(declared["transform"])
        candidate["initialization"] = "retained physical cell map; scene lens poses applied without resynthesis"
    if candidate is None:
        candidate = {"schema": CANDIDATE_SCHEMA, "id": "lens-candidate-"+uuid.uuid4().hex[:12],
                     "optimized_variables": [], "locked_variables": ["frequencies_Hz", "material"], "lenses": []}
        reference = spec["reference_frequency_Hz"]
        for lens in spec["lenses"]:
            item = copy.deepcopy(lens)
            phase = phase_seed(spec, lens)
            _, cells, _, _ = lens_grid(lens)
            active = np.zeros(len(phase), dtype=bool)
            active[cells] = True
            item["phase_rad"] = phase.tolist()
            family, interaction = lens["family"], lens["interaction"]
            synthesis: dict[str, Any] = {"family": family, "interaction": interaction, "reference_frequency_Hz": reference,
                                         "seed": "conjugate incident/target phase at the reference frequency"}
            if family == "dielectric_thickness" and interaction == "transmissive":
                delta = math.sqrt(lens["material"]["epsilon_r"])-1
                lo, hi = lens["min_thickness_m"], lens["max_thickness_m"]
                if delta <= 1e-12:
                    height = np.full(len(phase), lo)
                else:
                    slope = 2*np.pi*reference/C0*delta
                    height = np.mod(-phase-slope*lo, 2*np.pi)/slope+lo
                step = lens["thickness_step_m"]
                height = np.clip(np.round(height/step)*step, lo, hi)
                item["thickness_m"] = height.tolist()
                synthesis["method"] = "closed-form (sqrt(eps_r)-1) k h phase-to-height map, quantized to thickness_step_m"
            elif family == "dielectric_thickness":
                height, info = realize_reflective_thickness(phase, lens, reference, active)
                item["thickness_m"] = height.tolist()
                synthesis.update(info)
            elif family == "metal_zone_plate":
                item["thickness_m"] = [0.0]*len(phase)
                mask = zone_plate_mask(phase, lens, active)
                item["mask"] = [int(v) for v in mask]
                synthesis.update({"method": "classic binary Fresnel zones from the actual incident phase and target: open where sin(phase - phase(reference cell) + phase_offset_rad) >= 0, i.e. even half-wavelength path zones open",
                                  "reference_cell": int((lens["grid_shape"][1]//2)*lens["grid_shape"][0]+lens["grid_shape"][0]//2),
                                  "open_cells": int(np.sum(mask[active])), "opaque_cells": int(np.sum(active)-np.sum(mask[active]))})
            elif family == "dielectric_grin":
                item["thickness_m"] = [float(lens["slab_thickness_m"])]*len(phase)
                infill, info = realize_grin_infill(phase, lens, reference, active)
                item["infill_fraction"] = [float(v) for v in infill]
                synthesis.update(info)
            elif family == "transmitarray":
                total = float(lens["cell_table"]["stackup"]["total_thickness_m"])
                item["thickness_m"] = [total]*len(phase)
                states, info = realize_transmitarray_states(phase, lens, reference, active)
                item["state_index"] = [int(v) for v in states]
                synthesis.update(info)
            else:
                item["thickness_m"] = [0.0]*len(phase)
                synthesis["method"] = "ideal phase specification; no physical realization"
            item["synthesis"] = synthesis
            item["model"] = family_model(family, interaction)
            candidate["lenses"].append(item)
    else:
        # An explicit or retained candidate is adopted exactly; its model class is
        # reported from provenance rather than written into the retained record.
        candidate = copy.deepcopy(candidate)
    return validate_candidate(spec, candidate)


def transmission(lens: dict, frequency: float) -> np.ndarray:
    """Compatibility name: the local per-cell coefficient (t, or Gamma for reflective lenses)."""
    return surface_response(lens, frequency)


def observation_points(spec: dict) -> tuple[np.ndarray, list[int]]:
    obs = spec["observation"]
    if obs.get("points_m"):
        return np.asarray(obs["points_m"], dtype=float), [len(obs["points_m"]), 1]
    nx, ny = obs["grid_shape"]
    lateral = np.linspace(*obs["lateral_m"], nx)
    vertical = np.linspace(*(obs["lateral_m"] if obs["plane"] == "xy" else obs["range_m"]), ny)
    xx, yy = np.meshgrid(lateral, vertical)
    points = np.zeros((nx*ny, 3))
    if obs["plane"] == "xy":
        points[:, 0], points[:, 1], points[:, 2] = xx.ravel(), yy.ravel(), obs["offset_m"]
    elif obs["plane"] == "xz":
        points[:, 0], points[:, 1], points[:, 2] = xx.ravel(), obs["offset_m"], yy.ravel()
    else:
        points[:, 0], points[:, 1], points[:, 2] = obs["offset_m"], xx.ravel(), yy.ravel()
    return points+np.asarray(obs["origin_m"]), [nx, ny]


def _cancel(cancelled: Callable | None) -> None:
    if cancelled is not None and cancelled():
        raise InterruptedError("Lens evaluation cancelled")


def propagate_correction(points: np.ndarray, surface: np.ndarray, delta_field: np.ndarray,
                         normal: np.ndarray, area: float, frequency: float,
                         cancelled: Callable | None = None) -> np.ndarray:
    """Rayleigh–Sommerfeld first integral with midpoint area quadrature, chunked."""
    k = 2*np.pi*frequency/C0
    result = np.zeros((len(points), delta_field.shape[1]), dtype=complex)
    for start in range(0, len(points), 128):
        _cancel(cancelled)
        delta = points[start:start+128, None, :]-surface[None, :, :]
        radius = np.linalg.norm(delta, axis=2)
        if np.any(radius < C0/frequency*1e-4):
            raise ValueError("Observation cannot coincide with a transmission sample")
        height = delta @ normal
        cosine = np.maximum(height, 0)/radius
        kernel = np.exp(-1j*k*radius)*(1/radius+1j*k)*cosine/(2*np.pi*radius)*area
        result[start:start+128] = kernel @ delta_field
    return result


def analytical_fields(spec: dict, candidate: dict, points: Any, frequency: float, beam: dict,
                      cancelled: Callable | None = None) -> dict:
    points = np.asarray(points, dtype=float)
    fields: dict[str, Any] = {}
    for side in ("tx", "rx"):
        bare = source_fields(spec, side, beam, points, frequency)
        field = bare.copy()
        for lens in candidate["lenses"]:
            if lens["applies_to"] not in (side, "both"):
                continue
            surface, cells, _, area = lens_grid(lens, spec["solver"]["quadrature_order"])
            normal = rotation_matrix(lens["transform"]["rotation_deg"])[:, 2]
            position = np.asarray(lens["transform"]["position_m"], dtype=float)
            source_distance = (aperture_elements(spec[side])-position) @ normal
            depth = physical_depth(lens)
            response = surface_response(lens, frequency)[cells]
            if lens["interaction"] == "reflective":
                # The dielectric extends `depth` from the PEC plane toward the source;
                # the reflected wave leaves toward -normal and is added to the direct field.
                if np.max(source_distance) >= -depth-1e-8:
                    raise ValueError(f"Reflection requires every source in front of reflective lens '{lens['id']}' "
                                     f"(lens local z < -{depth:.6g} m, beyond its dielectric)")
                if np.any((points-position) @ normal >= -depth-1e-8):
                    raise ValueError(f"Observation/target points at or behind the front face of reflective lens '{lens['id']}' are "
                                     f"shadowed/undefined in this one-way model: place every point on the source side (lens local z < -{depth:.6g} m)")
                incident = source_fields(spec, side, beam, surface, frequency)
                tangential = incident-normal[None, :]*(incident @ normal)[:, None]
                field += propagate_correction(points, surface, response[:, None]*tangential, -normal, area, frequency, cancelled)
            else:
                if np.max(source_distance) >= -1e-8:
                    raise ValueError("Transmission requires every source behind the lens local +z plane")
                if np.any((points-position) @ normal < depth-1e-8):
                    raise ValueError("One-way analytical lens observations must be beyond the complete physical dielectric thickness")
                incident = source_fields(spec, side, beam, surface, frequency)
                field += propagate_correction(points, surface, (response-1)[:, None]*incident, normal, area, frequency, cancelled)
        fields[side] = field
        fields["bare_"+side] = bare
    fields["evidence"] = {"solver": "analytical", "method": "finite-delta-sheet-rayleigh-sommerfeld-v1",
                          "phasor": "exp(+j omega t)", "full_wave": False,
                          "quadrature_order": spec["solver"]["quadrature_order"],
                          "reflective_lenses": [lens["id"] for lens in candidate["lenses"] if lens["interaction"] == "reflective"]}
    return fields


def analytical_basis(spec: dict, candidate: dict, side: str, points: np.ndarray, frequency: float) -> np.ndarray:
    """Per-port transfer at a small target-probe set, retaining polarization."""
    basis = source_basis(spec[side], points, frequency)
    n = basis.shape[-1]
    for lens in candidate["lenses"]:
        if lens["applies_to"] not in (side, "both"):
            continue
        surface, cells, _, area = lens_grid(lens, spec["solver"]["quadrature_order"])
        incident = source_basis(spec[side], surface, frequency)
        normal = rotation_matrix(lens["transform"]["rotation_deg"])[:, 2]
        response = surface_response(lens, frequency)[cells]
        if lens["interaction"] == "reflective":
            tangential = incident-normal[None, :, None]*np.einsum("scn,c->sn", incident, normal)[:, None, :]
            delta, direction = response[:, None, None]*tangential, -normal
        else:
            delta, direction = (response-1)[:, None, None]*incident, normal
        basis += propagate_correction(points, surface, delta.reshape(len(surface), 3*n), direction, area, frequency).reshape(len(points), 3, n)
    return basis


def _complex(values: np.ndarray) -> dict:
    return {"real": np.asarray(values).real.tolist(), "imag": np.asarray(values).imag.tolist()}


def _intensity(field: np.ndarray) -> np.ndarray:
    return np.sum(np.abs(field)**2, axis=-1)


def _radar(tx: np.ndarray, rx: np.ndarray) -> np.ndarray:
    # Reciprocal transfer, scalar isotropic weak point scatterer with identity
    # polarization scattering dyadic. Propagation occurs exactly once per leg.
    return np.abs(np.sum(tx*rx, axis=-1))**2


def estimate_cost(spec: dict) -> dict:
    spec = validate_scene(spec)
    points, _ = observation_points(spec)
    quadrature = spec["solver"]["quadrature_order"]
    surface_samples = sum(math.prod(l["grid_shape"])*quadrature**2 for l in spec["lenses"])
    states = len(spec["frequencies_Hz"])*len(spec["beams"])
    voxels = int(np.prod(np.ceil((np.array(spec["solver"]["domain_max_m"])-spec["solver"]["domain_min_m"])/spec["solver"]["voxel_size_m"])))
    return {"observation_points": len(points), "frequency_beam_states": states,
            "surface_samples": surface_samples,
            "analytical_kernel_pairs": len(points)*surface_samples*states*2,
            "field_storage_bytes": len(points)*states*4*3*16,
            "analytical_chunk_bytes": 128*surface_samples*64,
            "full_wave_domain_voxels_upper_bound": voxels,
            "full_wave_dense_matrix_bytes_upper_bound": (3*voxels)**2*16,
            "observation_range_changes_physical_bank": False,
            "limits": {"observation_points": 50000, "frequency_count": 21, "beam_count": 16}}


def _field_metrics(points: np.ndarray, fields: dict, goal_fields: dict, weights: np.ndarray) -> dict:
    tx, rx = _intensity(fields["tx"]), _intensity(fields["rx"])
    peak = int(np.argmax(tx))
    target = _intensity(goal_fields["tx"])
    target_bare = _intensity(goal_fields["bare_tx"])
    target_radar = _radar(goal_fields["tx"], goal_fields["rx"])
    target_radar_bare = _radar(goal_fields["bare_tx"], goal_fields["bare_rx"])
    weighted = float(weights @ target)
    bare = float(weights @ target_bare)
    radar = float(weights @ target_radar)
    radar_bare = float(weights @ target_radar_bare)
    return {"target_intensity": weighted, "bare_target_intensity": bare,
            "target_enhancement_dB": float(10*np.log10(max(weighted, 1e-30)/max(bare, 1e-30))),
            "two_way_sensitivity": radar, "bare_two_way_sensitivity": radar_bare,
            "two_way_enhancement_dB": float(10*np.log10(max(radar, 1e-30)/max(radar_bare, 1e-30))),
            "receive_sensitivity": float(weights @ _intensity(goal_fields["rx"])),
            "target_point_intensity": target.tolist(), "target_point_two_way": target_radar.tolist(),
            "sampled_peak_m": points[peak].tolist(), "sampled_peak_intensity": float(tx[peak]),
            "sampled_peak_rx_intensity": float(np.max(rx)),
            "received_power_W": None, "gain_dBi": None, "SNR_dB": None,
            "normalization": "same unit L2 aperture weights, relative E squared; no absolute source calibration"}


def _diagnostic_points(spec: dict, beam: dict, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normal = _goal_direction(spec, beam)
    anchor = np.array([1., 0, 0]) if abs(normal[0]) < 0.9 else np.array([0., 1, 0])
    axis_x = np.cross(normal, anchor)
    axis_x /= np.linalg.norm(axis_x)
    axis_y = np.cross(normal, axis_x)
    extent = beam["goal"]["radius_m"]*3
    xx, yy = np.meshgrid(np.linspace(-extent, extent, 17), np.linspace(-extent, extent, 17))
    offsets = xx.ravel()[:, None]*axis_x+yy.ravel()[:, None]*axis_y
    return (centers[:, None, :]+offsets).reshape(-1, 3), np.linalg.norm(offsets, axis=1)


def _diagnostic_metrics(intensity: np.ndarray, radii: np.ndarray, radius: float, weights: np.ndarray) -> dict:
    samples = intensity.reshape(len(weights), len(radii))
    inside = radii <= radius
    outside = ~inside
    fractions, spot, sidelobes = [], [], []
    for values in samples:
        region = values[inside]
        power = max(float(region.sum()), 1e-30)
        fractions.append(float(region.sum()/max(values.sum(), 1e-30)))
        spot.append(float(2*np.sqrt((region @ radii[inside]**2)/power)))
        sidelobes.append(float(np.max(values[outside])/max(np.max(region), 1e-30)))
    return {"spot_size_m": float(weights @ spot), "focal_region_fraction": float(weights @ fractions),
            "sidelobe_ratio": float(weights @ sidelobes),
            "diagnostic_sampling": {"shape": [17, 17], "span_radius_multiple": 3,
                                    "spot_definition": "twice intensity-weighted RMS radius inside requested focal disk",
                                    "region_definition": "sample intensity sum in disk / sum on diagnostic plane; not system efficiency",
                                    "sidelobe_definition": "peak outside requested focal disk / peak inside, on diagnostic plane"}}


def objective_status(spec: dict, metrics: dict) -> tuple[list[dict], dict]:
    """Gate C: each declared objective with its aggregated value and met / not_met / unspecified status.

    A missing numeric target is `unspecified`, never a pass. The binding text
    names the observation plane, polarization handling and reference already
    fixed by the scene; no plane is moved and no candidate is renormalized.
    """
    observation = spec["observation"]
    binding_context = {"observation": {"plane": observation["plane"], "origin_m": observation["origin_m"], "range_m": observation["range_m"],
                                       "lateral_m": observation["lateral_m"], "offset_m": observation.get("offset_m", 0.0),
                                       "grid_shape": observation["grid_shape"], "explicit_points": len(observation.get("points_m", []))},
                       "polarization": {"tx_local": spec["tx"]["polarization"], "rx_local": spec["rx"]["polarization"],
                                        "handling": "all complex Cartesian components summed for intensity; receive combiner conjugated"},
                       "reference": "identical unit-L2 aperture excitation per beam; relative |E|^2 units; bare comparison uses the same excitation"}
    rows, declared, met = [], 0, 0
    for objective in spec["optimization"].get("objectives", []):
        key = objective["metric"]
        sense = objective.get("sense", "minimize" if key in MINIMIZED_METRICS else "maximize")
        value = float(metrics[key])
        target = objective.get("target")
        if target is None:
            status = "unspecified"
        else:
            declared += 1
            satisfied = value <= target if sense == "minimize" else value >= target
            met += int(satisfied)
            status = "met" if satisfied else "not_met"
        rows.append({"metric": key, "sense": sense, "weight": objective.get("weight", 1.0), "value": value,
                     "target": None if target is None else float(target), "target_status": status,
                     "aggregation": spec["optimization"]["aggregation"], "binding": METRIC_BINDINGS[key], **binding_context})
    summary = {"declared_targets": declared, "met": met, "not_met": declared-met, "unspecified": len(rows)-declared,
               "overall": "unspecified" if not declared else ("met" if met == declared else "not_met"),
               "rule": "overall is met only when every declared numeric target is met; objectives without a target are unspecified and never count as a pass"}
    return rows, summary


def evaluate(spec: dict, candidate: dict | None = None, fidelity: str = "analytical", *,
             progress: Callable | None = None, cancelled: Callable | None = None,
             cancel: Callable | None = None, cache: dict | None = None,
             run_id: str | None = None, fresh_evaluation: bool = False) -> dict:
    """Authoritative immutable result for CLI, runtime, numerical search and UI."""
    started = time.monotonic()
    spec = validate_scene(spec)
    candidate = compile_candidate(spec, candidate)
    # A named lens frame belongs to the actual evaluated physical candidate.
    # Search may supply candidate-only pose variables; resolve these before
    # target coordinates, diagnostics, evidence scene and hybrid reevaluation.
    for declared, realized in zip(spec["lenses"], candidate["lenses"]):
        declared["transform"] = copy.deepcopy(realized["transform"])
    cancelled = cancelled or cancel
    if fidelity not in ("analytical", "pngf", "hybrid"):
        raise ValueError("Unknown lens evaluator fidelity")
    if fidelity in ("pngf", "hybrid") and any(o["metric"] == "local_slab_transmission_fraction" for o in spec["optimization"]["objectives"]):
        raise ValueError("Local slab transmission is an analytical auxiliary and cannot be a PNGF/Hybrid physical-flux objective")
    if fidelity == "hybrid":
        analytical = evaluate(spec, candidate, "analytical", progress=progress, cancelled=cancelled,
                              fresh_evaluation=fresh_evaluation)
        result = evaluate(spec, candidate, "pngf", progress=progress, cancelled=cancelled, cache=cache, run_id=run_id,
                          fresh_evaluation=fresh_evaluation)
        result["analytical_metrics"] = analytical["metrics"]
        result["fidelity"] = "hybrid"
        result["provenance"]["hybrid_candidate_identical"] = True
        return result
    points, shape = observation_points(spec)
    cost = estimate_cost(spec)
    if cost["field_storage_bytes"]+cost["analytical_chunk_bytes"] > spec["optimization"]["max_memory_mb"]*1024**2:
        raise ValueError("Requested field storage/chunk estimate exceeds the explicit memory budget; sampling was not reduced")
    if fidelity == "pngf":
        from .pngf import evaluate_fields

        def evaluator(points_: np.ndarray, frequency_: float, beam_: dict) -> dict:
            return evaluate_fields(spec, candidate, points_, frequency_, beam_, cancel=cancelled, cache=cache,
                                   fresh_solution=fresh_evaluation)
    else:
        def evaluator(points_: np.ndarray, frequency_: float, beam_: dict) -> dict:
            return analytical_fields(spec, candidate, points_, frequency_, beam_, cancelled)
    records, surfaces = [], []
    total = len(spec["beams"])*len(spec["frequencies_Hz"])
    for beam in spec["beams"]:
        goal, goal_weights = goal_points(spec, beam)
        diagnostic, diagnostic_radii = _diagnostic_points(spec, beam, goal)
        for frequency in spec["frequencies_Hz"]:
            _cancel(cancelled)
            # Include exact requested targets in the same computation, independent
            # of plot sampling/viewport and never replace them with the nearest pixel.
            both = evaluator(np.concatenate((points, goal, diagnostic)), frequency, beam)
            fields = {k: both[k][:len(points)] for k in ("tx", "rx", "bare_tx", "bare_rx")}
            target_fields = {k: both[k][len(points):len(points)+len(goal)] for k in fields}
            metric = _field_metrics(points, fields, target_fields, goal_weights)
            metric.update(_diagnostic_metrics(_intensity(both["tx"][len(points)+len(goal):]), diagnostic_radii,
                                              beam["goal"]["radius_m"], goal_weights))
            metric["requested_focus_m"] = goal.tolist()
            metric["focus_position_error_m"] = float(np.min(np.linalg.norm(goal-np.asarray(metric["sampled_peak_m"]), axis=1)))
            # A largest sampled value is not necessarily a localized focus. In
            # particular a boundary maximum gives no observed interior peak.
            if spec["observation"].get("points_m"):
                peak_status = "unstructured_probes_no_peak_localization"
            else:
                peak_index = int(np.argmax(_intensity(fields["tx"])))
                ix, iy = peak_index % shape[0], peak_index // shape[0]
                if ix in (0, shape[0]-1) or iy in (0, shape[1]-1):
                    peak_status = "maximum_on_observation_boundary_no_interior_focus_identified"
                elif metric["focus_position_error_m"] > beam["goal"]["radius_m"]:
                    peak_status = "interior_peak_outside_requested_focal_region"
                else:
                    peak_status = "sampled_interior_peak_in_requested_region_not_convergence_qualified"
            metric["sampled_peak_status"] = peak_status
            if beam["goal"]["kind"] in ("collimation", "scan_coverage"):
                metric["objective_note"] = "Requested directional finite-range samples; no far-field directivity/gain claim"
            record = {"beam_id": beam["id"], "frequency_Hz": frequency, "candidate_id": candidate["id"],
                      "points_m": points.tolist(), "grid_shape": shape, "metrics": metric,
                      "observation": {"points_m": points.tolist(), "shape": shape},
                      "fields": {"tx_bare": _complex(fields["bare_tx"]), "tx_lens": _complex(fields["tx"]),
                                 "rx_bare": _complex(fields["bare_rx"]), "rx_lens": _complex(fields["rx"])},
                      "intensity": {"tx_bare": _intensity(fields["bare_tx"]).tolist(), "tx_lens": _intensity(fields["tx"]).tolist(),
                                    "rx_bare": _intensity(fields["bare_rx"]).tolist(), "rx_lens": _intensity(fields["rx"]).tolist()},
                      "relative_radar": {"bare": _radar(fields["bare_tx"], fields["bare_rx"]).tolist(),
                                         "lens": _radar(fields["tx"], fields["rx"]).tolist()},
                      "target_fields": {k: _complex(v) for k, v in target_fields.items()},
                      "weights": {side: _complex(excitation_weights(spec[side], beam[side], frequency,
                                                                    spec["reference_frequency_Hz"], side == "rx")) for side in ("tx", "rx")},
                      "evidence": both["evidence"]}
            if fidelity == "analytical":
                tx_basis = analytical_basis(spec, candidate, "tx", goal, frequency)
                rx_basis = analytical_basis(spec, candidate, "rx", goal, frequency)
            else:
                if "basis_tx" not in both or "basis_rx" not in both:
                    raise ValueError("PNGF evaluator must retain per-port target transfer bases")
                tx_basis = both["basis_tx"][len(points):len(points)+len(goal)]
                rx_basis = both["basis_rx"][len(points):len(points)+len(goal)]
            channel = {"representation": "factorized polarization transfer", "tx_basis": _complex(tx_basis),
                       "rx_basis": _complex(rx_basis), "points_m": goal.tolist(),
                       "definition": "H[q,r,t] = sum_p B_rx[q,p,r] B_tx[q,p,t]; receive c^H H w",
                       "target_scattering": "relative weak isotropic point scatterer, identity polarization dyadic",
                       "shape": [len(goal), rx_basis.shape[-1], tx_basis.shape[-1]]}
            if len(goal)*rx_basis.shape[-1]*tx_basis.shape[-1] <= 65536:
                channel["matrix"] = _complex(np.einsum("qpr,qpt->qrt", rx_basis, tx_basis))
            record["target_channel"] = channel
            records.append(record)
            local_transmitted, local_reflected = [], []
            for lens in candidate["lenses"]:
                surf, cells, _, _ = lens_grid(lens)
                t = surface_response(lens, frequency)
                reflective = lens["interaction"] == "reflective"
                inc_tx = source_fields(spec, "tx", beam, surf, frequency)
                inc_rx = source_fields(spec, "rx", beam, surf, frequency)
                desired = np.asarray(lens["phase_rad"])
                if lens["family"] == "metal_zone_plate":
                    realization_rms = None
                else:
                    errors = np.angle(t[cells]*np.exp(-1j*desired[cells]))
                    # Global phase is immaterial: report circular residual after a piston fit.
                    errors = np.angle(np.exp(1j*(errors-np.angle(np.mean(np.exp(1j*errors))))))
                    realization_rms = float(np.sqrt(np.mean(errors**2)))
                model = family_model(lens["family"], lens["interaction"])
                surface_record = {"lens_id": lens["id"], "beam_id": beam["id"], "frequency_Hz": frequency,
                                  "points_m": surf.tolist(), "cell_indices": cells.tolist(),
                                  "incident_tx": _complex(inc_tx), "incident_rx": _complex(inc_rx),
                                  "response_kind": "reflection" if reflective else "transmission",
                                  ("reflection" if reflective else "transmission"): _complex(t),
                                  "phase_realization_rms_rad": realization_rms,
                                  ("local_reflected_power_fraction" if reflective else "local_transmitted_power_fraction"): float(np.mean(np.abs(t[cells])**2)),
                                  "not_system_efficiency": True, "fidelity": "analytical",
                                  "family": lens["family"], "interaction": lens["interaction"],
                                  "approximation_class": model.get("approximation_class"),
                                  "realization_class": model.get("realization_class"),
                                  "qualification": lens["cell_table"]["status"] if lens["family"] == "transmitarray" else model.get("qualification"),
                                  "model": ("local-slab auxiliary; not solved PNGF flux" if lens["family"] == "dielectric_thickness"
                                            else "local cell-response auxiliary; not solved PNGF flux")}
                if lens["family"] == "metal_zone_plate":
                    surface_record["realization_note"] = "binary amplitude mask; no phase realization error is defined"
                    surface_record["mask"] = list(lens["mask"])
                if lens["family"] == "dielectric_grin":
                    surface_record["infill_fraction"] = list(lens["infill_fraction"])
                if lens["family"] == "transmitarray":
                    surface_record["state_index"] = list(lens["state_index"])
                surfaces.append(surface_record)
                incident_power = _intensity(inc_tx)
                fraction = float(incident_power @ (abs(t[cells])**2)/max(incident_power.sum(), 1e-30))
                (local_reflected if reflective else local_transmitted).append(fraction)
            metric["local_slab_transmission_fraction"] = float(np.mean(local_transmitted)) if local_transmitted else 1.0
            metric["local_slab_reflection_fraction"] = float(np.mean(local_reflected)) if local_reflected else 0.0
            if progress:
                progress({"completed": len(records), "total": total, "beam_id": beam["id"], "frequency_Hz": frequency})
    aggregation = spec["optimization"]["aggregation"]
    record_weights = np.array([next(b.get("weight", 1) for b in spec["beams"] if b["id"] == r["beam_id"]) for r in records], dtype=float)
    if not record_weights.sum():
        raise ValueError("At least one beam must carry positive objective weight")
    record_weights /= record_weights.sum()
    metrics = {}
    for key in ("target_intensity", "bare_target_intensity", "two_way_sensitivity", "bare_two_way_sensitivity", "receive_sensitivity",
                "target_enhancement_dB", "two_way_enhancement_dB", "focus_position_error_m", "spot_size_m",
                "focal_region_fraction", "sidelobe_ratio", "local_slab_transmission_fraction", "local_slab_reflection_fraction"):
        values = np.array([r["metrics"][key] for r in records])
        if aggregation == "worst_case":
            metrics[key] = float(np.max(values) if key in MINIMIZED_METRICS else np.min(values))
        else:
            metrics[key] = float(record_weights @ values)
    objectives, summary = objective_status(spec, metrics)
    limits = ["Radiative aperture sources omit mutual coupling and reactive near fields.",
              "Relative unit excitation normalization is not calibrated watts, gain, SNR or detection range.",
              "Radar output assumes a weak isotropic point scatterer with identity polarization dyadic; direct coupling is separate.",
              "Material data are user assumptions at 60 GHz, held constant across the requested band unless replaced.",
              "A sampled field maximum is not a converged continuum focus."]
    if fidelity == "analytical":
        limits.extend(["Scalar Rayleigh–Sommerfeld propagation applies independently to vector components in a homogeneous half-space.",
                       "Normal-incidence local slab transmission omits nonlocal diffraction inside thickness steps, back reaction and lens-source coupling.",
                       "Phase seed and scalar transmission are approximations, not a fabricated-device validation."])
    for lens in candidate["lenses"]:
        model = family_model(lens["family"], lens["interaction"])
        if model.get("omitted"):
            limits.append(f"Lens {lens['id']} ({lens['family']}, {lens['interaction']}): {model['approximation_class']}. Omitted: {model['omitted']}.")
        if lens["family"] == "ideal_phase_sheet":
            limits.append(f"Lens {lens['id']} is an ideal phase prescription; it has no fabrication geometry and cannot be qualified.")
        if lens["family"] == "transmitarray":
            limits.append(f"Lens {lens['id']} uses unit-cell table '{lens['cell_table']['id']}' with declared status "
                          f"{lens['cell_table']['status']}; this evaluator carries that status and does not verify a characterization campaign.")
    control_classes = {"lenses": {lens["id"]: family_model(lens["family"], lens["interaction"]).get("realization_class") for lens in candidate["lenses"]},
                       "qualification_labels": {lens["id"]: (f"unit-cell table {lens['cell_table']['id']}: {lens['cell_table']['status']}" if lens["family"] == "transmitarray"
                                                             else family_model(lens["family"], lens["interaction"]).get("qualification")) for lens in candidate["lenses"]},
                       "mechanical_feed_changes": "lens/aperture pose variables and array excitation weights are mechanical or feed changes evaluated against one fixed passive lens",
                       "electronic_tuning": {"supported": False, "reason": "No electronically tunable cell model is characterized; every beam state shares one passive lens and differs only by array excitation."}}
    return {"schema": RESULT_SCHEMA, "run_id": run_id or "lens-run-"+uuid.uuid4().hex[:12],
            "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "candidate_id": candidate["id"], "fidelity": fidelity, "scene": copy.deepcopy(spec),
            "candidate": copy.deepcopy(candidate), "records": records, "surfaces": surfaces,
            "metrics": metrics, "objectives": objectives, "target_summary": summary,
            "constraints": {"feasible": True, "violations": []},
            "normalization": {"kind": "relative", "excitation": "sum |w|^2 = 1 per aperture",
                              "field_units": "relative E", "intensity_units": "relative |E|^2",
                              "radar_units": "relative |h_rx h_tx|^2", "db_convention": "10log10 intensity ratio",
                              "comparison_reference": "identical bare excitation, no per-plane renormalization"},
            "metric_fidelity": {"local_slab_transmission_fraction": "analytical auxiliary only; not solved full-wave flux",
                                "local_slab_reflection_fraction": "analytical auxiliary only; not solved full-wave flux",
                                "fields": fidelity},
            "provenance": {"evaluator": "metaclaw_solvers.lens", "model_revision": "lens-radiative-rs-v2-families",
                           "candidate_binding": "stored complete scene and physical candidate",
                           "scientific_validation": False, "calibrated": False,
                           "fresh_evaluation": bool(fresh_evaluation), "candidate_result_cache_used": False,
                           "control_classes": control_classes,
                           "elapsed_seconds": time.monotonic()-started, "estimate": cost},
            "convergence": {"checked": False, "required": "repeat with doubled surface quadrature and refined observation probes"},
            "limitations": limits}
