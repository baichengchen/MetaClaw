"""Artificial bulk-electrode planning and independent complex field observations.

No GDS is changed and no solver is dispatched. These numerical contracts never
grant physical eligibility or verify the provenance of caller-supplied arrays.
Production semiconductor admission remains in contract60/pngf60, unchanged.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import itertools
import math
import numpy as np

from .contract60 import validate_scene, _box_overlap_volume
from .coupling60 import candidate_binding

SCHEMA = "metahz.rfic60-artificial-bulk-calibration/1"
SURFACE_SCHEMA = "metahz.rfic60-box-flux-surface/1"
NORMALIZATION_SCHEMA = "metahz.rfic60-field-normalization-check/1"
CUTS = {"Q1": ("BN", "E", "Q1_BN"), "RSTAB": ("BN", "MINUS0", "RSTAB_BN"),
        "TAP": ("SUB", "TIE", "TAP_SUB")}
FACE_NAMES = ("x-", "x+", "y-", "y+", "z-", "z+")


def _real(value, name, *, nonnegative=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(name + " must be a finite real value")
    return float(value)


def _array(value, shape, name, *, real=False):
    if real and np.iscomplexobj(value):
        raise ValueError(name + " must be real")
    result = np.asarray(value, dtype=float if real else complex)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(name + " has incomplete or nonfinite samples")
    return result


def _bounds(value, count, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2*count:
        raise ValueError(name + " needs complete lower/upper bounds")
    result = [_real(x, name) for x in value]
    if any(result[q] >= result[q+count] for q in range(count)):
        raise ValueError(name + " has nonpositive extent")
    return result


def prospective_descriptor(scene, footprint_selections, *, created_at, halo_um=.5,
                           depth_um=1., conductivity_S_m=5.8e7):
    """Freeze candidate-informed engineering boxes; feed geometry stays pending.

    Selections bind exact layout indices, IDs and layers: flattened GDS IDs may
    repeat across layers or polygons. Their envelope is a declared approximation,
    never a source-defined bulk boundary.
    No prospective descriptor can be submitted directly to a native solver.
    """
    validate_scene(scene)
    if not isinstance(created_at, str):
        raise ValueError("Prospective timestamp requires an explicit timezone")
    timestamp = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise ValueError("Prospective timestamp requires an explicit timezone")
    if (halo_um not in (0., .5, 1.) or isinstance(halo_um, bool)
            or depth_um not in (.5, 1., 2.) or isinstance(depth_um, bool)):
        raise ValueError("Use the predeclared halo/depth alternatives")
    conductivity = _real(conductivity_S_m, "Artificial conductivity", nonnegative=True)
    if conductivity == 0:
        raise ValueError("Artificial electrode must have finite positive conductivity")
    if not isinstance(footprint_selections, dict) or set(footprint_selections) != set(CUTS):
        raise ValueError("Separate Q1, RSTAB and TAP footprint selections required")
    original_devices = scene["partition"].get("devices", [])
    devices = {d["id"]: d for d in original_devices}
    if len(devices) != len(original_devices):
        raise ValueError("Original compact device IDs must be unique")
    shapes = scene.get("layout", {}).get("flattened_shapes", [])
    if not isinstance(shapes, list):
        raise ValueError("Exact original flattened layout list required")
    if scene.get("domain") is None:
        raise ValueError("Finite parent physical domain required")
    domain = scene["domain"]["bounds_um"]
    electrodes = []
    for identifier, (terminal, reference, node) in CUTS.items():
        device = devices.get(identifier, {})
        if (device.get("ownership") != "unchanged_pdk_compact" or device.get("fields_in_interior") is not False
                or terminal not in device.get("terminals", {}) or reference not in device["terminals"]):
            raise ValueError("Unchanged compact ownership and original terminals required: " + identifier)
        selections = footprint_selections[identifier]
        if not isinstance(selections, list) or not selections:
            raise ValueError("Explicit indexed compact footprint selections required")
        selected = []; seen = set()
        for selection in selections:
            if not isinstance(selection, dict) or set(selection) != {"layout_index", "object_id", "layer_id"}:
                raise ValueError("Footprint selection requires exact layout index, object ID and layer")
            index = selection["layout_index"]
            if type(index) is not int or not 0 <= index < len(shapes) or index in seen:
                raise ValueError("Footprint layout indices must be in range and unique")
            shape = shapes[index]; seen.add(index)
            if (shape.get("id") != selection["object_id"] or shape.get("layer_id") != selection["layer_id"]
                    or not isinstance(selection["layer_id"], str) or not selection["layer_id"]
                    or shape.get("instance_id") != identifier or shape["id"] not in device["object_ids"]
                    or shape.get("ownership") != "compact_device"):
                raise ValueError("Footprint selection differs from the exact compact-owned layout object")
            selected.append(shape)
        xy = np.asarray([p for s in selected for p in s["outer_um"]], float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError("Finite source footprint coordinates required")
        lo, hi = xy.min(axis=0)-halo_um, xy.max(axis=0)+halo_um
        bounds = [*lo.tolist(), -float(depth_um), *hi.tolist(), 0.]
        if any(bounds[q] < domain[q] or bounds[q+3] > domain[q+3] for q in range(3)):
            raise ValueError("Artificial exclusion escapes the parent domain")
        if any(_box_overlap_volume(body, bounds) > 0 for body in scene["numerical_geometry"]["conductors"]):
            raise ValueError("Artificial exclusion overlaps EM-owned material")
        if any(all(bounds[q] < old["bounds_um"][q+3] and old["bounds_um"][q] < bounds[q+3]
                   for q in range(3)) for old in electrodes):
            raise ValueError("Separate compact electrodes overlap")
        backgrounds = [body["object_id"] for body in scene["numerical_geometry"]["background_volumes"]
                       if _box_overlap_volume(body, bounds) > 0]
        if not backgrounds:
            raise ValueError("Artificial bulk exclusion must intersect explicit exterior material")
        electrodes.append(dict(id="CAL_"+node, device_id=identifier, native_terminal=terminal,
            source_logical_node=device["terminals"][terminal], physical_node=node,
            reference_native_terminal=reference, reference_physical_node=device["terminals"][reference],
            representation="artificial_finite_solid_electrode_not_PDK_metal", bounds_um=bounds,
            source_footprint_objects=deepcopy(selected), background_replaced_once=backgrounds,
            material=dict(conductivity_S_m=conductivity, relative_permittivity=1., relative_permeability=1.,
                          dielectric_loss_S_m=0., solve_inside=True),
            assumption="Source footprint envelope plus engineering halo/depth; not a semiconductor measurement",
            compact_overlap_status="Unqualified: engineering volume replacement does not prove Rsub/Csub ownership separation",
            feed_geometry=None, control_surface=None))
    return dict(schema=SCHEMA, scope="artificial_bulk_electrode_calibration_only", created_at=created_at,
        binding=candidate_binding(scene), original_compact_devices=deepcopy(scene["partition"]["devices"]),
        assumption_parameters=dict(halo_um=float(halo_um), depth_um=float(depth_um), conductivity_S_m=conductivity),
        predeclared_alternatives=dict(halo_um=[0., .5, 1.], depth_um=[.5, 1., 2.]),
        footprint_selections=deepcopy(footprint_selections), numerical_electrodes=electrodes,
        status="prospective_feed_and_observation_geometry_pending", native_execution_allowed=False,
        physical_eligibility=False, native_evidence_verified=False, gds_changes=[],
        pending=["Exact finite feed/return sheets and disjoint closed control surfaces",
                 "Independent field normalization, total flux and power observations",
                 "Finite allocation, mesh/material/boundary sensitivity and measured-fixture qualification"])


def validate_descriptor(record, scene):
    """Recompute the complete prospective record, including untouched models."""
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise ValueError("Explicit artificial calibration descriptor required")
    parameters = record.get("assumption_parameters")
    if not isinstance(parameters, dict) or set(parameters) != {"halo_um", "depth_um", "conductivity_S_m"}:
        raise ValueError("Complete declared engineering parameters required")
    expected = prospective_descriptor(scene, record.get("footprint_selections"),
        created_at=record.get("created_at", ""), **parameters)
    if record != expected:
        raise ValueError("Calibration descriptor differs from parent binding, compact models or engineering geometry")
    return deepcopy(record)


def box_control_surface(bounds_m, *, feed_face, feed_uv_bounds_m):
    """Partition all six outward box faces, including one explicit feed patch.

    UV are the ascending two global axes other than the face-normal axis. The
    feed rectangle and up to four exterior rectangles tile that face exactly.
    """
    b = _bounds(bounds_m, 3, "Control box")
    if feed_face not in FACE_NAMES:
        raise ValueError("One explicit oriented feed face required")
    feed = _bounds(feed_uv_bounds_m, 2, "Feed patch")
    patches = []
    for face in FACE_NAMES:
        axis = "xyz".index(face[0]); sign = -1 if face[1] == "-" else 1
        uv = [q for q in range(3) if q != axis]
        rectangle = [b[uv[0]], b[uv[1]], b[uv[0]+3], b[uv[1]+3]]
        regions = [(rectangle, "exterior")]
        if face == feed_face:
            if any(feed[q] < rectangle[q] or feed[q+2] > rectangle[q+2] for q in range(2)):
                raise ValueError("Feed patch escapes its control face")
            a, c, d, e = rectangle; u, v, w, z = feed
            regions = [([a,c,u,e], "exterior"), ([w,c,d,e], "exterior"),
                       ([u,c,w,v], "exterior"), ([u,z,w,e], "exterior"), (feed, "feed")]
        normal = [0., 0., 0.]; normal[axis] = float(sign)
        for index, (rect, role) in enumerate(regions):
            if rect[0] >= rect[2] or rect[1] >= rect[3]:
                continue
            patches.append(dict(id=face+"/"+str(index), face=face, role=role, axis=axis,
                coordinate_m=b[axis+(3 if sign > 0 else 0)], uv_axes=uv,
                uv_bounds_m=list(rect), normal=normal,
                area_m2=(rect[2]-rect[0])*(rect[3]-rect[1])))
    return dict(schema=SURFACE_SCHEMA, bounds_m=b, feed_face=feed_face,
                feed_uv_bounds_m=feed, patches=patches)


def _surface(surface):
    if not isinstance(surface, dict) or surface.get("schema") != SURFACE_SCHEMA:
        raise ValueError("Complete closed box observation surface required")
    expected = box_control_surface(surface["bounds_m"], feed_face=surface["feed_face"],
                                   feed_uv_bounds_m=surface["feed_uv_bounds_m"])
    if "material_breaks_m" in surface:
        expected = _material_partition(expected, surface["material_breaks_m"])
    if surface != expected:
        raise ValueError("Control surface has missing, reversed, overlapping or modified patches")
    return expected


def _material_partition(surface, boundaries):
    if not isinstance(boundaries,list) or len(boundaries)!=3 or any(not isinstance(row,list) for row in boundaries):
        raise ValueError("Three explicit material-axis break lists required")
    breaks = []
    for row in boundaries:
        values = [_real(x,"Material surface break") for x in row]
        if values != sorted(set(values)):
            raise ValueError("Material surface breaks must be ordered and unique")
        breaks.append(values)
    result = deepcopy(surface); patches=[]
    for patch in surface["patches"]:
        axes=patch["uv_axes"]; bounds=patch["uv_bounds_m"]
        cuts=[[bounds[k],*[x for x in breaks[axis] if bounds[k]<x<bounds[k+2]],bounds[k+2]]
              for k,axis in enumerate(axes)]
        for i,j in itertools.product(range(len(cuts[0])-1),range(len(cuts[1])-1)):
            piece=deepcopy(patch)
            piece["id"]=patch["id"]+f"/{i}/{j}"
            piece["uv_bounds_m"]=[cuts[0][i],cuts[1][j],cuts[0][i+1],cuts[1][j+1]]
            piece["area_m2"]=(cuts[0][i+1]-cuts[0][i])*(cuts[1][j+1]-cuts[1][j])
            patches.append(piece)
    result.update(patches=patches,material_breaks_m=breaks)
    return result


def partition_control_surface(surface, material_breaks_m):
    """Split complete face tiles at exact material jumps without changing area."""
    base=_surface(surface)
    if "material_breaks_m" in base:
        raise ValueError("Control surface material partition is already frozen")
    return _material_partition(base,material_breaks_m)


def surface_quadrature(surface, *, order=4):
    """Independent tensor Gauss points/weights for each rectangular patch."""
    surface = _surface(surface)
    if type(order) is not int or not 1 <= order <= 32:
        raise ValueError("Finite quadrature order 1..32 required")
    x, w = np.polynomial.legendre.leggauss(order)
    result = {}
    for p in surface["patches"]:
        b = p["uv_bounds_m"]; uv = p["uv_axes"]
        axes = [b[q]+(x+1)*(b[q+2]-b[q])/2 for q in range(2)]
        points = np.zeros((order*order, 3)); points[:, p["axis"]] = p["coordinate_m"]
        points[:, uv[0]] = np.repeat(axes[0], order); points[:, uv[1]] = np.tile(axes[1], order)
        weights = np.outer(w, w).ravel()*p["area_m2"]/4
        result[p["id"]] = dict(points_m=points, weights_m2=weights)
    return result


def verify_normalization(record):
    """Check a declared fixed conversion against independent complex V/I.

    No scale or phase is fitted. Inputs are raw/reference measurements, not a
    verified=True label. Their physical provenance is a separate native gate.
    """
    if not isinstance(record, dict) or set(record) != {"amplitude", "convention", "raw_voltage_V",
            "raw_current_A", "reference_voltage_rms_V", "reference_current_rms_A"}:
        raise ValueError("Independent raw and RMS reference V/I normalization samples required")
    if record["amplitude"] not in ("peak", "rms") or record["convention"] != "exp_positive_j_omega_t":
        raise ValueError("Unknown native phase or peak/RMS convention is not admitted")
    scale = 1/math.sqrt(2) if record["amplitude"] == "peak" else 1.
    residuals = []; identified = None
    shape = np.asarray(record["raw_voltage_V"]).shape
    if len(shape) != 2 or not all(shape):
        raise ValueError("Independent normalization samples need frequency/source columns")
    for raw, ref in (("raw_voltage_V", "reference_voltage_rms_V"), ("raw_current_A", "reference_current_rms_A")):
        a, b = _array(record[raw], shape, raw), _array(record[ref], shape, ref)
        identified = abs(b) > 0 if identified is None else identified | (abs(b) > 0)
        denominator = np.maximum(np.maximum(abs(a*scale), abs(b)), np.finfo(float).tiny)
        residuals.append(abs(a*scale-b)/denominator)
    if not identified.all():
        raise ValueError("Every frequency/source column needs a nonzero normalization reference")
    maximum = float(np.max(residuals))
    if maximum > 1e-10:
        raise ValueError("Declared field normalization does not match independent complex V/I")
    return dict(schema=NORMALIZATION_SCHEMA, amplitude_to_rms=scale, maximum_relative_error=maximum,
                numerical_conversion_verified=True, native_evidence_verified=False,
                original_calibration=deepcopy(record))


def observe_surface(surface, frequencies_hz, source_ids, samples, *, normalization):
    """Integrate complex exterior conduction+displacement and Poynting flux.

    E/H have shape [frequency, source, quadrature point, xyz]. All material data
    are one-sided exterior values per point. Conductivity excludes the separately
    supplied dielectric_loss_S_m, so dielectric loss is counted exactly once.
    """
    surface = _surface(surface)
    if np.iscomplexobj(frequencies_hz):
        raise ValueError("Frequency samples must be real")
    f = np.asarray(frequencies_hz, float)
    if f.ndim != 1 or not len(f) or not np.isfinite(f).all() or np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError("Direct finite increasing frequency set required")
    if (not isinstance(source_ids, (list, tuple)) or not source_ids or len(set(source_ids)) != len(source_ids)
            or any(not isinstance(s, str) or not s for s in source_ids)):
        raise ValueError("Unique explicit source columns required")
    if not isinstance(samples, dict) or set(samples) != {p["id"] for p in surface["patches"]}:
        raise ValueError("Every closed/feed surface patch must have independent field samples")
    norm = verify_normalization(normalization); scale = norm["amplitude_to_rms"]
    shape = (len(f), len(source_ids)); rows = {}
    if np.asarray(normalization["raw_voltage_V"]).shape != shape:
        raise ValueError("Normalization must cover every frequency/source column")
    for p in surface["patches"]:
        s = samples[p["id"]]; count = len(s["weights_m2"])
        if not count:
            raise ValueError("Nonempty surface quadrature required")
        weights = _array(s["weights_m2"], (count,), "Surface weights", real=True)
        points = _array(s["points_m"], (count, 3), "Surface coordinates", real=True)
        if np.any(weights <= 0) or not math.isclose(float(weights.sum()), p["area_m2"], rel_tol=1e-12, abs_tol=0.):
            raise ValueError("Surface weights do not integrate the exact patch area")
        if not np.allclose(points[:,p["axis"]], p["coordinate_m"], rtol=0, atol=1e-15):
            raise ValueError("Observation points are not on the declared one-sided surface")
        for q, axis in enumerate(p["uv_axes"]):
            if np.any(points[:,axis] < p["uv_bounds_m"][q]) or np.any(points[:,axis] > p["uv_bounds_m"][q+2]):
                raise ValueError("Observation points escape the declared patch")
        e = _array(s["E"], (*shape, count, 3), "Complex E")*scale
        h = _array(s["H"], e.shape, "Complex H")*scale
        sigma, loss, eps = [_array(s[key], (count,), key, real=True) for key in
                           ("conductivity_S_m", "dielectric_loss_S_m", "epsilon_real_F_m")]
        if np.any(sigma < 0) or np.any(loss < 0) or np.any(eps <= 0):
            raise ValueError("Passive explicit exterior material values required")
        en = e @ np.asarray(p["normal"])
        conduction = np.sum(en*(sigma+loss)*weights, axis=-1)
        displacement = np.sum(en*(2j*np.pi*f[:,None,None])*eps*weights, axis=-1)
        power = np.sum((np.cross(e, h.conj()) @ np.asarray(p["normal"]))*weights, axis=-1)
        if not all(np.isfinite(v).all() for v in (conduction, displacement, conduction+displacement, power)):
            raise ValueError("Nonfinite integrated surface observation")
        rows[p["id"]] = dict(role=p["role"], conduction_and_dielectric_loss_A=conduction,
            displacement_A=displacement, total_A=conduction+displacement, complex_power_out_VA=power)
    exterior = sum(r["total_A"] for r in rows.values() if r["role"] == "exterior")
    feed = -sum(r["total_A"] for r in rows.values() if r["role"] == "feed")
    closed = exterior-feed
    current_scale = np.maximum(sum(abs(r["total_A"]) for r in rows.values()), np.finfo(float).tiny)
    exterior_power = sum(r["complex_power_out_VA"] for r in rows.values() if r["role"] == "exterior")
    feed_power = -sum(r["complex_power_out_VA"] for r in rows.values() if r["role"] == "feed")
    return dict(schema="metahz.rfic60-bulk-flux-observation/1", frequencies_hz=f.copy(), source_ids=list(source_ids),
        patches=rows, exterior_current_out_A=exterior, feed_current_into_A=feed, closed_total_current_A=closed,
        current_balance_relative_error=abs(closed)/current_scale, current_balance_scale_A=current_scale,
        feed_complex_power_into_VA=feed_power, exterior_complex_power_out_VA=exterior_power,
        complex_power_into_control_volume_VA=feed_power-exterior_power,
        normalization=norm, physical_eligibility=False, native_evidence_verified=False,
        scope="Numerical observations only; no source provenance, Maxwell residual or physical qualification")


def observe_volume_loss(electric_field, weights_m3, conductivity_S_m, dielectric_loss_S_m, *, normalization):
    """Independent nonmagnetic RMS real volume dissipation [frequency, source]."""
    norm = verify_normalization(normalization)
    e = np.asarray(electric_field, complex)
    if e.ndim != 4 or e.shape[-1] != 3 or not all(e.shape) or not np.isfinite(e).all():
        raise ValueError("Complete complex volume E samples required")
    if np.asarray(normalization["raw_voltage_V"]).shape != e.shape[:2]:
        raise ValueError("Normalization must cover every frequency/source column")
    count = e.shape[-2]
    w, sigma, loss = [_array(v, (count,), name, real=True) for v, name in
        ((weights_m3,"Volume weights"),(conductivity_S_m,"Conductivity"),(dielectric_loss_S_m,"Dielectric loss"))]
    if np.any(w <= 0) or np.any(sigma < 0) or np.any(loss < 0):
        raise ValueError("Positive volume weights and passive loss coefficients required")
    power = np.sum(np.sum(abs(e*norm["amplitude_to_rms"])**2, axis=-1)*(sigma+loss)*w, axis=-1)
    if not np.isfinite(power).all():
        raise ValueError("Nonfinite volume power")
    return power


def power_balance(surface_observation, volume_loss_W):
    """Real Poynting inflow equals enclosed loss; imaginary power is retained."""
    feed = np.asarray(surface_observation["feed_complex_power_into_VA"], complex)
    outward = _array(surface_observation["exterior_complex_power_out_VA"], feed.shape, "Exterior power")
    loss = _array(volume_loss_W, feed.shape, "Volume dissipation", real=True)
    if not np.isfinite(feed).all() or np.any(loss < 0):
        raise ValueError("Finite passive power observations required")
    mismatch = feed.real-outward.real-loss
    scale = np.maximum(abs(feed.real)+abs(outward.real)+loss, np.finfo(float).tiny)
    return dict(real_power_mismatch_W=mismatch, relative_error=abs(mismatch)/scale,
                scale_W=scale, reactive_power_into_VAR=(feed-outward).imag,
                physical_eligibility=False, native_evidence_verified=False)
