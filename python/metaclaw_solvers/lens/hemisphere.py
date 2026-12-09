"""Stream a hemispherical shell through an explicitly scalar surface model.

The physical shell is described by an inner sphere, quantized radial thickness,
and a closed rim. The quadrature below uses one inner-surface point per patch;
it does not solve the outer wall, rim, lateral steps or vector Maxwell fields.
"""
from __future__ import annotations

from copy import deepcopy
import math
import time
import uuid

import numpy as np

from metaclaw_core.hemisphere_contract import (
    C0, CANDIDATE_SCHEMA, RESULT_SCHEMA, patch_count, ring_layout,
    validate_coefficients, validate_scene,
)
from .analytical import slab_transmission


LIMITATIONS = [
    "Scalar Kirchhoff surface correction with a normal-incidence local slab; not a vector Maxwell or native full-wave solve.",
    "One exact-area midpoint per irregular spherical patch does not establish patch quadrature convergence.",
    "The designed shell has an open mounting aperture and a rim wall; the scalar integral models only its inner hemisphere.",
    "Stepped outer-surface normals, lateral walls, seams, multiple scattering, coupling and source back reaction are omitted.",
    "The assumed 60 GHz PLA permittivity and loss are unmeasured; phase-to-thickness and structural properties are unqualified.",
    "Free-space propagation omits 60 GHz atmospheric loss, weather, blockage and multipath.",
    "Sparse axial probes and target-point intensity do not establish an axial 3 km focus or link performance.",
]


def compile_candidate(scene, values=None, control="design"):
    if control not in {"design", "uniform", "bare"}:
        raise ValueError("Unsupported hemisphere control")
    values = validate_coefficients(scene, list(scene["design"]["coefficients_rad"] if values is None else values))
    return {"schema": CANDIDATE_SCHEMA, "id": "hemisphere-candidate-" + uuid.uuid4().hex[:12],
            "representation": "quantized_hemisphere_shell_height_function",
            "control": control, "coefficients_rad": values}


def _validate_candidate(scene, candidate):
    if (not isinstance(candidate, dict) or set(candidate) != {"schema", "id", "representation", "control", "coefficients_rad"}
            or candidate.get("schema") != CANDIDATE_SCHEMA
            or candidate.get("representation") != "quantized_hemisphere_shell_height_function"
            or candidate.get("control") not in {"design", "uniform", "bare"}
            or not isinstance(candidate.get("id"), str) or not 1 <= len(candidate["id"]) <= 200):
        raise ValueError("Invalid hemispherical shell candidate")
    validate_coefficients(scene, candidate.get("coefficients_rad"))


def patch_geometry(scene, indices):
    """Compute ordered patch centres, exact inner areas and outward normals.

    Integer patch IDs are prefix[j] + k for ring j and azimuthal sector k.
    Each patch spans a full polar interval and a sector interval; unequal
    sectors in adjacent rings create physical T junctions but no gaps.
    """
    counts, offsets = ring_layout(scene)
    raw = np.asarray(indices)
    if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.bool_):
        raise ValueError("Patch IDs must be a one-dimensional integer array")
    ids = raw.astype(np.int64, copy=False)
    if np.any(ids < 0) or np.any(ids >= offsets[-1]):
        raise ValueError("Patch IDs must be a one-dimensional in-range array")
    j = np.searchsorted(np.asarray(offsets, dtype=np.int64), ids, side="right") - 1
    k = ids - np.asarray(offsets, dtype=np.int64)[j]
    sectors = np.asarray(counts, dtype=np.int64)[j]
    dtheta = (math.pi / 2) / len(counts)
    theta_low = j * dtheta
    theta_high = (j + 1) * dtheta
    # The midpoint in cos(theta) is an equal-area representative latitude.
    theta = np.arccos((np.cos(theta_low) + np.cos(theta_high)) / 2)
    phi = 2 * math.pi * (k + 0.5) / sectors
    phi_low = 2 * math.pi * k / sectors
    phi_high = 2 * math.pi * (k + 1) / sectors
    sin_theta = np.sin(theta)
    normals = np.column_stack((sin_theta * np.cos(phi), sin_theta * np.sin(phi), np.cos(theta)))
    radius = scene["shell"]["inner_radius_m"]
    points = np.asarray(scene["center_m"], dtype=np.float64) + radius * normals
    areas = radius * radius * (2 * math.pi / sectors) * (np.cos(theta_low) - np.cos(theta_high))
    return {"points_m": points, "normals": normals, "areas_m2": areas,
            "ring": j, "sector": k, "theta_rad": theta, "phi_rad": phi,
            "theta_low_rad": theta_low, "theta_high_rad": theta_high,
            "phi_low_rad": phi_low, "phi_high_rad": phi_high}


def thicknesses(scene, candidate, geometry):
    """Quantize a geometrical phase seed into radial shell thickness.

    This seed uses the assumed normal-incidence optical slope. A characterized
    angle/polarization response is required before physical realization.
    """
    _validate_candidate(scene, candidate)
    n = len(geometry["points_m"])
    low = scene["realization"]["min_thickness_m"]
    if candidate["control"] == "bare":
        return np.zeros(n, dtype=np.float64)
    if candidate["control"] == "uniform":
        return np.full(n, low, dtype=np.float64)
    q = geometry["points_m"]
    source = np.asarray(scene["source_m"], dtype=np.float64)
    target = np.asarray(scene["target_m"], dtype=np.float64)
    k0 = 2 * math.pi * scene["frequency_Hz"] / C0
    path = np.linalg.norm(q - source, axis=1) + np.linalg.norm(target - q, axis=1)
    reference = np.linalg.norm(target - source)
    theta, phi = geometry["theta_rad"], geometry["phi_rad"]
    u = np.sin(theta) ** 2
    c = candidate["coefficients_rad"]
    phase = k0 * (path - reference) + c[0] + c[1] * u + c[2] * u * u + c[3] * u * np.cos(2 * phi)
    slope = k0 * (math.sqrt(scene["material"]["epsilon_r"]) - 1)
    raw = low + np.remainder(-phase - slope * low, 2 * math.pi) / slope
    high = scene["realization"]["max_thickness_m"]
    step = scene["realization"]["thickness_step_m"]
    max_step = math.floor((high - low) / step + 1e-10)
    return low + np.clip(np.rint((raw - low) / step), 0, max_step) * step


def geometry_preview(scene, candidate, *, sample_rings=17, sectors_per_ring=32):
    counts, offsets = ring_layout(scene)
    rings = np.unique(np.rint(np.linspace(0, len(counts) - 1, min(len(counts), sample_rings))).astype(np.int64))
    ids = []
    for j in rings:
        ks = np.unique(np.rint(np.linspace(0, counts[j] - 1, min(counts[j], sectors_per_ring))).astype(np.int64))
        ids.extend((offsets[j] + ks).tolist())
    geometry = patch_geometry(scene, ids)
    return {"sample_ring_count": len(rings), "points_m": geometry["points_m"].tolist(),
            "thickness_m": thicknesses(scene, candidate, geometry).tolist(), "patch_ids": ids,
            "semantics": "bounded samples of the radial shell; not a reduced solver mesh"}


def _complex(values):
    array = np.asarray(values)
    return {"real": array.real.tolist(), "imag": array.imag.tolist()}


def evaluate(scene, candidate=None, *, cancelled=None, progress=None, use_symmetry=True):
    """Evaluate the complete scalar surface, grouping admitted axial terms.

    Every requested probe is retained. Non-axial probes use the original full
    patch sum; exact axial ring grouping changes algebraic work, not fidelity.
    ``use_symmetry=False`` retains the original algorithm for diagnostics.
    """
    if type(use_symmetry) is not bool:
        raise ValueError("use_symmetry must be boolean")
    scene = validate_scene(scene)
    candidate = deepcopy(candidate) if candidate is not None else compile_candidate(scene)
    _validate_candidate(scene, candidate)
    started = time.monotonic()
    deadline = started + scene["optimization"]["max_seconds"]

    def stopped():
        return time.monotonic() >= deadline or bool(cancelled and cancelled())

    if stopped():
        raise InterruptedError("Hemispherical radome cancelled or wall-time budget exhausted")
    total = patch_count(scene)
    chunk = scene["solver"]["patch_chunk_size"]
    points = np.asarray(scene["target_m"], dtype=np.float64) + np.asarray(scene["observation"]["offsets_m"], dtype=np.float64)
    source = np.asarray(scene["source_m"], dtype=np.float64)
    k0 = 2 * math.pi * scene["frequency_Hz"] / C0
    bare_dist = np.linalg.norm(points - source, axis=1)
    bare = np.exp(-1j * k0 * bare_dist) / bare_dist
    sums = np.zeros(len(points), dtype=np.complex128)
    compensation = np.zeros(len(points), dtype=np.complex128)
    transmitted_area = area_total = 0.0
    geometry_seconds = probe_seconds = 0.0
    evaluated = 0
    last_progress = -math.inf
    axial_indices = []
    axial_result = None
    symmetry_seconds = 0.0
    symmetry_reason = "disabled for diagnostic" if not use_symmetry else "geometry or illumination is not axisymmetric"
    center = np.asarray(scene["center_m"], dtype=np.float64)
    target = np.asarray(scene["target_m"], dtype=np.float64)
    if (use_symmetry and candidate["control"] != "bare"
            and np.array_equal(source[:2], center[:2])
            and np.array_equal(target[:2], center[:2])
            and candidate["coefficients_rad"][3] == 0):
        axial_indices = [i for i, offset in enumerate(scene["observation"]["offsets_m"])
                         if offset[0] == 0 and offset[1] == 0]
        axial_scene = deepcopy(scene)
        axial_scene["observation"]["offsets_m"] = [scene["observation"]["offsets_m"][i] for i in axial_indices]
        # Lazy import avoids the geometry helper dependency cycle. A guarded
        # quantization ambiguity preserves the original complete patch sum.
        from .hemisphere_symmetry import evaluate_axial
        tick = time.monotonic()
        try:
            axial_result = evaluate_axial(axial_scene, candidate, cancelled=stopped)
        except ValueError as exc:
            if "quantization boundary" not in str(exc):
                raise
            axial_indices = []
            symmetry_reason = str(exc)
        else:
            symmetry_reason = "exact ring grouping of admitted axial probes"
        symmetry_seconds = time.monotonic() - tick
    full_indices = [i for i in range(len(points)) if i not in axial_indices]
    if candidate["control"] != "bare":
        for start in range(0, total if full_indices else 0, chunk):
            if stopped():
                raise InterruptedError("Hemispherical radome cancelled or wall-time budget exhausted")
            stop = min(start + chunk, total)
            tick = time.monotonic()
            geom = patch_geometry(scene, np.arange(start, stop, dtype=np.int64))
            q, normals, area = geom["points_m"], geom["normals"], geom["areas_m2"]
            thickness = thicknesses(scene, candidate, geom)
            transmission = slab_transmission(thickness, scene["frequency_Hz"], scene["material"])
            incoming_vector = q - source
            incoming_distance = np.linalg.norm(incoming_vector, axis=1)
            incoming_cosine = np.einsum("ij,ij->i", incoming_vector, normals) / incoming_distance
            incident = np.exp(-1j * k0 * incoming_distance) / incoming_distance
            delta = (transmission - 1) * incident * area
            transmitted_area += float(np.sum(np.abs(transmission) ** 2 * area))
            area_total += float(np.sum(area))
            geometry_seconds += time.monotonic() - tick
            tick = time.monotonic()
            for index in full_indices:
                observer = points[index]
                if stopped():
                    raise InterruptedError("Hemispherical radome cancelled or wall-time budget exhausted")
                v = observer - q
                distance = np.linalg.norm(v, axis=1)
                outgoing_cosine = np.einsum("ij,ij->i", v, normals) / distance
                green = np.exp(-1j * k0 * distance) / (4 * math.pi * distance)
                kernel = green * ((1 / incoming_distance + 1j * k0) * incoming_cosine +
                                  (1 / distance + 1j * k0) * outgoing_cosine)
                term = np.sum(kernel * delta, dtype=np.complex128)
                updated = sums[index] + term
                compensation[index] += ((sums[index] - updated) + term if abs(sums[index]) >= abs(term)
                                        else (term - updated) + sums[index])
                sums[index] = updated
            probe_seconds += time.monotonic() - tick
            evaluated = stop
            now = time.monotonic()
            if progress and (now - last_progress >= 0.5 or stop == total):
                progress({"phase": "hemisphere_evaluate", "patches_completed": stop,
                          "total_patches": total, "probe_count": len(points),
                          "elapsed_seconds": now - started})
                last_progress = now
        if axial_result is not None and not full_indices:
            # All physical terms were represented by multiplicity, while only
            # one representative per ring was actually evaluated per probe.
            evaluated = total
            transmitted_area = axial_result["local_slab_transmission_fraction"]
            area_total = 1.0
            if progress:
                progress({"phase": "hemisphere_evaluate", "patches_completed": total,
                          "total_patches": total, "probe_count": len(points),
                          "evaluated_ring_count": axial_result["evaluation"]["evaluated_ring_count"],
                          "elapsed_seconds": time.monotonic() - started})
    if stopped():
        raise InterruptedError("Hemispherical radome cancelled or wall-time budget exhausted")
    field = bare + sums + compensation
    if axial_result is not None:
        values = axial_result["observation"]["lens"]
        field[axial_indices] = np.asarray(values["real"]) + 1j * np.asarray(values["imag"])
    if not np.isfinite(field).all():
        raise ValueError("Nonfinite scalar field")
    intensity, bare_intensity = float(abs(field[0]) ** 2), float(abs(bare[0]) ** 2)
    metrics = {"target_intensity": intensity, "bare_target_intensity": bare_intensity,
               "target_enhancement_dB": float(10 * np.log10(max(intensity / bare_intensity, 1e-300))),
               "local_slab_transmission_fraction": transmitted_area / area_total if area_total else 1.0}
    return {"schema": RESULT_SCHEMA, "scene": scene, "source_scene": deepcopy(scene),
            "candidate": candidate, "candidate_id": candidate["id"], "fidelity": "analytical",
            "metrics": metrics, "observation": {"points_m": points.tolist(),
                                               "bare": _complex(bare), "lens": _complex(field)},
            "evaluation": {"physical_patch_count": total, "evaluated_patch_count": evaluated,
                           "evaluated_patch_count_semantics": "Physical midpoint terms represented, including exact ring multiplicity; actual work is recorded under symmetry",
                           "probe_count": len(points), "surface_rule": "spherical_ring_exact_area_midpoint",
                           "full_surface_evaluated": evaluated == total, "full_wave": False,
                           "elapsed_seconds": time.monotonic() - started,
                           "geometry_wall_seconds": geometry_seconds, "probe_wall_seconds": probe_seconds,
                           "symmetry_wall_seconds": symmetry_seconds,
                           "symmetry": {"axial_probe_indices": axial_indices,
                                        "full_patch_probe_indices": full_indices if candidate["control"] != "bare" else [],
                                        "reason": symmetry_reason,
                                        "evaluated_ring_count": axial_result["evaluation"]["evaluated_ring_count"] if axial_result else 0,
                                        "full_patch_geometry_samples": total if full_indices and candidate["control"] != "bare" else 0,
                                        "probe_kernel_samples": ((len(full_indices) * total + len(axial_indices) * axial_result["evaluation"]["evaluated_ring_count"])
                                                                 if axial_result else len(full_indices) * total) if candidate["control"] != "bare" else 0,
                                        "scope": "Same scalar midpoint surface sum; no Maxwell or continuum qualification"},
                           "baseline_shortcut": "bare point source; no shell integral" if candidate["control"] == "bare" else None,
                           "max_patch_chunk": min(chunk, total) if full_indices and candidate["control"] != "bare" else 0,
                           "complex_dtype": "complex128"},
            "geometry_preview": geometry_preview(scene, candidate),
            "normalization": "Same unit scalar point-source amplitude exp(-ikR)/R for all candidates and controls",
            "provenance": {"model": "hemisphere-kirchhoff-local-slab-v2",
                           "phasor": "exp(+j omega t), outgoing exp(-j k R)",
                           "scientific_validation": False, "calibrated": False,
                           "candidate_binding": "complete scene and compact quantized shell thickness function"},
            "limitations": list(LIMITATIONS)}
