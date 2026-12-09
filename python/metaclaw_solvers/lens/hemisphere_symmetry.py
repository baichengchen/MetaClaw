"""Exact ring grouping of the existing scalar hemisphere midpoint sum.

This kernel accepts axial illumination, an axial thickness target,
zero astigmatism and axial probes. The runtime uses it only for admitted probes.
It is not a vector Maxwell solver or a new physical approximation. All limitations of the
original scalar model remain. Off-axis probes are rejected rather than removed.
"""
from __future__ import annotations

from copy import deepcopy
import math
import time

import numpy as np

from metaclaw_core.hemisphere_contract import C0, ring_layout, validate_scene
from .analytical import slab_transmission
from .hemisphere import LIMITATIONS, _validate_candidate, compile_candidate, patch_geometry, thicknesses


def _check_quantization_margin(scene, candidate, geometry):
    """Reject discontinuous height choices near a floating-point phase boundary.

    This conservative scale-aware admission margin is not an interval-arithmetic
    proof. The grouping theorem concerns real arithmetic; this guard prevents
    routine roundoff from silently selecting different thicknesses around a ring.
    """
    if candidate["control"] != "design":
        return
    q = geometry["points_m"]
    source, target = np.asarray(scene["source_m"]), np.asarray(scene["target_m"])
    k = 2 * math.pi * scene["frequency_Hz"] / C0
    path = np.linalg.norm(q - source, axis=1) + np.linalg.norm(target - q, axis=1)
    reference = np.linalg.norm(target - source)
    u = np.sin(geometry["theta_rad"])**2
    c = candidate["coefficients_rad"]
    phase = k * (path - reference) + c[0] + c[1] * u + c[2] * u**2
    slope = k * (math.sqrt(scene["material"]["epsilon_r"]) - 1)
    scale = 1 + k * (np.linalg.norm(scene["center_m"]) + np.linalg.norm(source) +
                     np.linalg.norm(target) + scene["shell"]["inner_radius_m"] + reference) + sum(abs(x) for x in c)
    margin = 1024 * np.finfo(float).eps * scale
    wrapped = np.remainder(-phase - slope * scene["realization"]["min_thickness_m"], 2 * math.pi)
    units = wrapped / (slope * scene["realization"]["thickness_step_m"])
    near_seam = np.minimum(wrapped, 2 * math.pi - wrapped) <= margin
    near_round = abs(units - (np.floor(units) + 0.5)) <= margin / (slope * scene["realization"]["thickness_step_m"])
    if np.any(near_seam | near_round):
        raise ValueError("A design ring is too close to a thickness quantization boundary for stable grouping")


def evaluate_axial(scene, candidate=None, *, cancelled=None):
    """Return the same axial scalar sum using one representative per polar ring.

    Exactness refers to grouping equal terms in the stated discrete midpoint
    model, up to floating-point roundoff; no continuum convergence is implied.
    Original scene/candidate values are retained without mutation.
    """
    scene = validate_scene(scene)
    candidate = deepcopy(candidate) if candidate is not None else compile_candidate(scene)
    _validate_candidate(scene, candidate)
    center = np.asarray(scene["center_m"], dtype=float)
    source = np.asarray(scene["source_m"], dtype=float)
    target = np.asarray(scene["target_m"], dtype=float)
    offsets = np.asarray(scene["observation"]["offsets_m"], dtype=float)
    if not np.array_equal(source[:2], center[:2]) or not np.array_equal(target[:2], center[:2]):
        raise ValueError("Ring reduction requires source and thickness target on the symmetry axis")
    if np.any(offsets[:, :2] != 0):
        raise ValueError("Ring reduction requires every requested observation on the symmetry axis")
    if candidate["coefficients_rad"][3] != 0:
        raise ValueError("Ring reduction requires zero azimuthal astigmatism")
    started = time.perf_counter()
    deadline = started + scene["optimization"]["max_seconds"]

    def check_stop():
        if time.perf_counter() >= deadline or (cancelled is not None and cancelled()):
            raise InterruptedError("Axial ring reduction cancelled or wall-time budget exhausted")

    check_stop()
    counts, prefix = ring_layout(scene)
    # Conservative array/workspace bound; not an OS memory measurement.
    estimated_bytes = 4096 * len(counts) + 1024**2
    if estimated_bytes > scene["optimization"]["max_memory_mb"] * 1024**2:
        raise ValueError("Axial ring workspace exceeds the declared memory budget")
    points = target + offsets
    k = 2 * math.pi * scene["frequency_Hz"] / C0
    bare_distance = np.linalg.norm(points - source, axis=1)
    bare = np.exp(-1j * k * bare_distance) / bare_distance
    field = bare.copy()
    transmission_fraction = 1.0
    samples = 0
    if candidate["control"] != "bare":
        geometry = patch_geometry(scene, np.asarray(prefix[:-1], dtype=np.int64))
        _check_quantization_margin(scene, candidate, geometry)
        q, normals = geometry["points_m"], geometry["normals"]
        # Every wedge of a ring has this scalar integrand and the same area.
        area = geometry["areas_m2"] * np.asarray(counts, dtype=float)
        t = slab_transmission(thicknesses(scene, candidate, geometry), scene["frequency_Hz"], scene["material"])
        incoming = q - source
        distance_in = np.linalg.norm(incoming, axis=1)
        cosine_in = np.einsum("ij,ij->i", incoming, normals) / distance_in
        incident = np.exp(-1j * k * distance_in) / distance_in
        weighted = (t - 1) * incident * area
        for index, observer in enumerate(points):
            check_stop()
            outgoing = observer - q
            distance_out = np.linalg.norm(outgoing, axis=1)
            cosine_out = np.einsum("ij,ij->i", outgoing, normals) / distance_out
            green = np.exp(-1j * k * distance_out) / (4 * math.pi * distance_out)
            terms = green * ((1 / distance_in + 1j * k) * cosine_in +
                             (1 / distance_out + 1j * k) * cosine_out) * weighted
            field[index] += complex(math.fsum(terms.real), math.fsum(terms.imag))
        transmission_fraction = float(np.sum(abs(t)**2 * area) / np.sum(area))
        samples = len(counts)
    check_stop()
    if not np.isfinite(field).all():
        raise ValueError("Nonfinite axial scalar field")
    return {
        "schema": "metahz.hemisphere-symmetry-evaluation/1",
        "scene": scene, "candidate": candidate,
        "observation": {"points_m": points.tolist(),
                        "lens": {"real": field.real.tolist(), "imag": field.imag.tolist()},
                        "bare": {"real": bare.real.tolist(), "imag": bare.imag.tolist()}},
        "local_slab_transmission_fraction": transmission_fraction,
        "evaluation": {"represented_patch_count": prefix[-1], "polar_ring_count": len(counts),
                       "evaluated_ring_count": samples, "probe_count": len(points),
                       "elapsed_seconds": time.perf_counter() - started,
                       "array_workspace_estimate_bytes": estimated_bytes,
                       "exactness": "real-arithmetic ring-grouping identity; conservative floating-point guard, not an interval certificate",
                       "full_wave": False, "continuum_convergence_established": False},
        "limitations": list(LIMITATIONS),
    }
