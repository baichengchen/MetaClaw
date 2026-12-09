"""Material-resolved current through a straight finite rectangular feed.

This separate observation revision does not alter native constitutive samples
or the RT0 total-current observer. E tangential to a material interface is shared
by its mixed transverse dual face. Integrating an individual material therefore
uses that material's admittance times its own area, exactly once. The complement
is retained: summed material currents must equal the complete native dual flux.

Only sections whose bracketing primal intervals have an invariant transverse
material partition are supported. This is a numerical reconstruction assumption,
not a semiconductor terminal model or independent field qualification.
"""
from __future__ import annotations

import itertools
import math
import numpy as np
from scipy import sparse

from .field_observations60 import _axes, component_shapes
from .maxwell_solve import project_twofold

SCHEMA = "metaclaw.rfic60-material-feed-current/1"


def _positive(value, name, *, zero=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (not zero and value == 0)):
        raise ValueError("Finite " + name + " required")
    return float(value)


def _bodies(scene, omega, epsilon0):
    geometry = scene["numerical_geometry"]
    if geometry.get("units") != "um" or scene.get("units") != "um":
        raise ValueError("Explicit canonical micrometre geometry required")
    if scene.get("partition", {}).get("bn", {}).get("exclusion_volume") is not None:
        raise ValueError("Compact exclusions are outside this material-feed observer")
    bodies = []
    seen = set()
    for body in geometry["conductors"] + geometry["background_volumes"]:
        name = body["object_id"]
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("Unique material object identities required")
        seen.add(name)
        if np.iscomplexobj(body["outer_um"]):
            raise ValueError("Real material geometry required")
        xy = np.asarray(body["outer_um"], float)
        if (xy.shape != (4, 2) or not np.isfinite(xy).all() or body.get("holes_um")
                or len(set(xy[:, 0])) != 2 or len(set(xy[:, 1])) != 2
                or len({tuple(p) for p in xy}) != 4
                or any(np.count_nonzero(b-a) != 1 for a, b in zip(xy, np.roll(xy, -1, axis=0)))):
            raise ValueError("Exact simple rectangular material prisms required")
        z = body["z_min_um"]
        if type(z) not in (int, float) or not math.isfinite(z):
            raise ValueError("Finite physical material height required")
        thickness = _positive(body["thickness_um"], "material thickness")
        epsilon = _positive(body["relative_permittivity"], "relative permittivity")
        sigma = _positive(body["conductivity_S_m"], "conductivity", zero=True)
        tangent = _positive(body.get("loss_tangent", 0.), "loss tangent", zero=True)
        if epsilon < 1:
            raise ValueError("Passive reviewed material permittivity required")
        low = np.r_[xy.min(axis=0), z] * 1e-6
        high = np.r_[xy.max(axis=0), z+thickness] * 1e-6
        bodies.append((name, low, high, sigma+omega*epsilon0*epsilon*tangent+1j*omega*epsilon0*epsilon))
    return bodies


def _partition(support_low, support_high, bodies, selected, axis, vacuum, charge):
    """Independent exact box tiling, including a vacuum complement.

    Identical constitutive values along the normal support establish the narrow
    shared tangential-E reconstruction. Selected-object membership must also be
    constant along that support; equal materials do not merge terminal identity.
    """
    touching = [row for row in bodies if np.all(np.minimum(support_high, row[2]) > np.maximum(support_low, row[1]))]
    cuts = []
    for q in range(3):
        cuts.append(np.unique([support_low[q], support_high[q]] + [v for row in touching
            for v in (row[1][q], row[2][q]) if support_low[q] < v < support_high[q]]))
    count = math.prod(len(c)-1 for c in cuts)
    charge(count)
    uv = [q for q in range(3) if q != axis]
    selected_integral = 0j
    other_integral = 0j
    selected_area = 0.
    for a, b in itertools.product(range(len(cuts[uv[0]])-1), range(len(cuts[uv[1]])-1)):
        index = [0, 0, 0]
        index[uv[0]], index[uv[1]] = a, b
        material = None
        for k in range(len(cuts[axis])-1):
            index[axis] = k
            point = np.array([(cuts[q][index[q]]+cuts[q][index[q]+1])/2 for q in range(3)])
            owners = [row for row in touching if np.all(point > row[1]) and np.all(point < row[2])]
            if len(owners) > 1:
                raise ValueError("Overlapping physical material ownership in feed support")
            current = (owners[0][0] == selected, owners[0][3]) if owners else (False, vacuum)
            if material is None:
                material = current
            elif current != material:
                raise ValueError("Feed support crosses a normal material or selected-object transition")
        area = (cuts[uv[0]][a+1]-cuts[uv[0]][a])*(cuts[uv[1]][b+1]-cuts[uv[1]][b])
        if material[0]:
            selected_area += area
            selected_integral += area*material[1]
        else:
            other_integral += area*material[1]
    return selected_integral, other_integral, selected_area


def feed_operators(scene, retained_scene, axes_m, physical_epsr, frequency_hz, *,
                   object_id, axis, position_m, normal_sign, epsilon0_F_m,
                   memory_budget_bytes=512*2**20, max_partition_cells=100000, checkpoint=None):
    """Build signed material/complement/full-support and old masked-J operators.

    The cut is the selected prism's complete transverse cross-section, at the
    given unchanged physical position. Both source scenes must match exactly.
    Artifact provenance is still an importer obligation; equality is not native
    evidence. ``normal_sign`` explicitly defines outward/into orientation.
    """
    if scene != retained_scene:
        raise ValueError("Retained native candidate differs from requested physical geometry")
    if not isinstance(scene.get("candidate_id"), str) or not scene["candidate_id"]:
        raise ValueError("Explicit candidate identity required")
    if type(axis) is not int or axis not in (0, 1, 2) or type(normal_sign) is not int or normal_sign not in (-1, 1):
        raise ValueError("Explicit Cartesian cut axis and signed normal required")
    if type(position_m) not in (int, float) or not math.isfinite(position_m):
        raise ValueError("Finite unchanged cut position required")
    if type(memory_budget_bytes) is not int or memory_budget_bytes <= 0 or type(max_partition_cells) is not int or max_partition_cells <= 0:
        raise ValueError("Finite observer memory and partition limits required")
    axes = _axes(axes_m)
    centers = [(a[:-1]+a[1:])/2 for a in axes]
    shapes = component_shapes(axes)[0]
    offsets = np.r_[0, np.cumsum([math.prod(s) for s in shapes])]
    n = int(offsets[-1])
    if 16*n > memory_budget_bytes:
        raise MemoryError("Material-feed constitutive array exceeds explicit memory budget")
    eps = np.asarray(physical_epsr, complex)
    if eps.shape != (n,) or not np.isfinite(eps).all() or np.any(eps.real < 1) or np.any(eps.imag > 0):
        raise ValueError("Complete passive native unstretched constitutive array required")
    omega = 2*math.pi*_positive(frequency_hz, "frequency")
    vacuum = 1j*omega*_positive(epsilon0_F_m, "source vacuum permittivity")
    bodies = _bodies(scene, omega, epsilon0_F_m)
    target = [row for row in bodies if row[0] == object_id]
    if len(target) != 1 or object_id not in {b["object_id"] for b in scene["numerical_geometry"]["conductors"]}:
        raise ValueError("An existing unique finite conductor feed is required")
    _, low, high, _ = target[0]
    if not low[axis] < position_m < high[axis]:
        raise ValueError("Cut must lie strictly inside the selected straight feed")
    uv = [q for q in range(3) if q != axis]
    if any(low[q] < centers[q][0] or high[q] > centers[q][-1] for q in uv):
        raise ValueError("Selected feed leaves complete transverse native dual support")
    c = centers[axis]
    j = int(np.searchsorted(c, position_m, side="right")-1)
    if not 0 <= j < len(c)-1:
        raise ValueError("Cut leaves complete normal native support")
    fraction = (position_m-c[j])/(c[j+1]-c[j])
    spans = [np.flatnonzero(np.minimum(centers[q][1:], high[q]) > np.maximum(centers[q][:-1], low[q])) for q in uv]
    terms = []
    count = 0
    def charge(extra):
        nonlocal count
        count += extra
        if count > max_partition_cells:
            raise MemoryError("Material-feed partition exceeds explicit work bound")
        if checkpoint:
            checkpoint()
    largest_error = 0.
    area = 0.
    for a, b in itertools.product(*spans):
        for step, weight in ((0, 1-fraction), (1, fraction)):
            if weight == 0:
                continue
            ix = [0, 0, 0]
            ix[axis], ix[uv[0]], ix[uv[1]] = j+step, int(a), int(b)
            sl = np.array([axes[q][ix[q]] if q == axis else centers[q][ix[q]] for q in range(3)])
            sh = np.array([axes[q][ix[q]+1] if q == axis else centers[q][ix[q]+1] for q in range(3)])
            selected, other, selected_area = _partition(sl, sh, bodies, object_id, axis, vacuum, charge)
            face_area = math.prod(sh[q]-sl[q] for q in uv)
            key = int(offsets[axis]+ix[0]+shapes[axis][0]*(ix[1]+shapes[axis][1]*ix[2]))
            native = vacuum*eps[key]*face_area
            error = abs(selected+other-native)/max(abs(native), abs(selected+other), 1e-300)
            largest_error = max(largest_error, error)
            if error > 1e-10:
                raise ValueError("Canonical material partition differs from native constitutive sample")
            area += weight*selected_area
            terms.append((key, normal_sign*weight*selected, normal_sign*weight*other,
                          normal_sign*weight*native, normal_sign*weight*vacuum*eps[key]*selected_area))
            if 16*n+256*len(terms)+1024*len(bodies) > memory_budget_bytes:
                raise MemoryError("Material-feed operators exceed explicit memory budget")
    expected_area = math.prod(high[q]-low[q] for q in uv)
    if not math.isclose(area, expected_area, rel_tol=1e-12, abs_tol=0):
        raise ValueError("Native support does not cover the entire selected feed cross-section")
    operators = {}
    for column, name in enumerate(("selected_material", "complement_materials", "full_native_dual_support", "historical_masked_average_J"), 1):
        operators[name] = sparse.csr_matrix(([row[column] for row in terms],
            (np.zeros(len(terms), int), [row[0] for row in terms])), shape=(1, n))
    return operators, {
        "schema": SCHEMA, "candidate_id": scene["candidate_id"], "object_id": object_id,
        "axis": axis, "position_m": position_m, "normal_sign": normal_sign,
        "cross_section_area_m2": area, "epsilon0_F_m": epsilon0_F_m,
        "frequency_hz": frequency_hz, "partition_cells": count,
        "maximum_constitutive_partition_relative_error": largest_error,
        "retained_candidate_equal": True,
        "assumption": "Shared tangential E within each exactly partitioned transverse dual support; normal material partition invariant across each bracketing primal interval",
        "scientific_validation_verified": False, "physical_eligibility": False,
    }


def observe_feed(operators, state_high, state_low, *, memory_budget_bytes=512*2**20, checkpoint=None):
    """Project every admitted material operator using both native field states."""
    expected = {"selected_material", "complement_materials", "full_native_dual_support", "historical_masked_average_J"}
    if set(operators) != expected:
        raise ValueError("Complete material/complement/native/masked operators required")
    hi = np.asarray(state_high, complex)
    lo = np.asarray(state_low, complex)
    if hi.ndim != 2 or not hi.shape[1] or hi.shape != lo.shape or not np.isfinite(hi).all() or not np.isfinite(lo).all():
        raise ValueError("Complete finite same-source high/low states required")
    if type(memory_budget_bytes) is not int or 48*hi.size > memory_budget_bytes:
        raise MemoryError("Material-current projection exceeds explicit memory budget")
    if any(not sparse.isspmatrix_csr(op) or not op.has_canonical_format or not op.has_sorted_indices
           or op.shape != (1, hi.shape[0]) or not np.isfinite(op.data).all() for op in operators.values()):
        raise ValueError("Canonical sparse material operators and native state dimensions required")
    total = operators["full_native_dual_support"]
    if not np.any(total.data) or not np.any(operators["selected_material"].data):
        raise ValueError("Nonzero complete native and selected material supports required")
    difference = operators["selected_material"]+operators["complement_materials"]-total
    if difference.nnz:
        denominators = np.abs(total[:, difference.indices].toarray().ravel())
        if np.any(np.abs(difference.data) > 1e-10*denominators):
            raise ValueError("Material operators no longer sum to complete native flux")
    return {name: project_twofold(op, hi, lo, checkpoint=checkpoint)[0]
            for name, op in operators.items()}
