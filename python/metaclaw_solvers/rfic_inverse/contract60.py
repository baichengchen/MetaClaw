"""Shared physical 60 GHz input contract, not evidence of a successful solve.

Geometry is in micrometres. RMS power waves use exp(+j omega t), with port
currents entering the passive domain. Unresolved physical boundaries may be
saved for development, but cannot be submitted as qualified native input.
"""
from __future__ import annotations

from copy import deepcopy
import math

STUDY_ID = "ihp_sg13g2_60ghz_sft_pngf_v1"
SCHEMA = "metahz.rfic-physical60/1"
SPEC_SCHEMA = "metahz.rfic-physical60-specification/1"


def _number(value, name, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def _vector(value, size, name):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{name} must have {size} coordinates")
    return [_number(x, name) for x in value]


def frozen_specification(*, created_at):
    """Freeze requested targets now; unresolved coverage is not silently admitted."""
    from datetime import datetime
    parsed = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Specification timestamp requires an explicit timezone")
    return dict(
        schema=SPEC_SCHEMA, study_id=STUDY_ID, created_at=created_at,
        target_status="frozen_before_search", deliverable="physical_small_signal_amplifier",
        operating_band_hz=[58_000_000_000, 62_000_000_000],
        optimization_frequencies_hz=[int(x * 1e9) for x in (58, 59, 60, 61, 62)],
        final_frequencies_hz=[55_000_000_000 + i * 50_000_000 for i in range(201)],
        reported_point_provenance_required=True,
        targets=dict(gain_min_dB=10., s11_max_dB=-10., s22_max_dB=-10.,
                     mu_min=1.05, mu_prime_min=1.05, dc_power_max_W=.040),
        reference_ohm=[50., 50.], temperature_C=27.,
        stability=dict(investigation_band_hz=[100_000_000, 100_000_000_000],
                       device_characterization_coverage_hz=[100_000_000, 65_000_000_000],
                       admitted_evaluation_frequencies_hz=[], status="pending_joint_admission",
                       reason="Device measurements do not establish passive EM or low-frequency validity"),
        footprint=dict(status="frozen_design_envelope", envelope_um=[0., 0., 240., 180.],
                       physical_checks_scope="Each candidate requires its own DRC/LVS evidence; no family-wide qualification"),
        tolerances=dict(refinement_levels_min=3, adjacent_complex_s_max=.01,
                        adjacent_gain_dB_max=.2, hfss_delta_s_max=.01,
                        hfss_consecutive_passes_min=2, cross_solver_complex_s_max=.03,
                        cross_solver_gain_dB_max=.5, transmission_phase_deg_max=5.,
                        transmission_phase_floor_dB=-30., passive_power_relative_max=.02,
                        complex_field_relative_l2_max=.10),
        field_comparison=dict(status="pending_probe_mask_and_floor_freeze"),
        planning_allocation=dict(seed_candidates_max=3, feedback_rounds_max=12,
                                 proposals_per_round_max=4, finalists_max=3,
                                 compute_authorized=False,
                                 admission="Measured throughput and an independent finite ledger required"),
        active_physics="Unchanged IHP npn13G2 native compact model coupled to full passive Maxwell extraction",
        source_results_inherited=False, optimization_started=False,
    )


def validate_specification(specification):
    """Keep the adopted targets and reporting coverage identical across consumers.

    Joint stability and field admission are independent evidence gates. This
    structural check cannot grant either gate, or turn an edited final grid
    into the requested 201-point characterization.
    """
    if (not isinstance(specification, dict) or specification.get('schema') != SPEC_SCHEMA
            or specification.get('study_id') != STUDY_ID
            or specification.get('target_status') != 'frozen_before_search'
            or not isinstance(specification.get('created_at'), str)):
        raise ValueError('Frozen physical60 specification required')
    frozen = frozen_specification(created_at=specification['created_at'])
    for key in ('targets', 'reference_ohm', 'operating_band_hz', 'optimization_frequencies_hz',
                'final_frequencies_hz', 'reported_point_provenance_required', 'temperature_C',
                'tolerances', 'deliverable', 'active_physics'):
        if specification.get(key) != frozen[key]:
            raise ValueError('Adopted frozen physical60 specification changed: ' + key)
    for key in ('stability', 'field_comparison'):
        if not isinstance(specification.get(key), dict) or not isinstance(specification[key].get('status'), str):
            raise ValueError('Explicit physical60 admission state required: ' + key)
    return specification


def _rings(body, identity):
    for ring in [body.get("outer_um"), *body.get("holes_um", [])]:
        if not isinstance(ring, list) or len(ring) < 3:
            raise ValueError(f"{identity}: polygon ring needs at least three vertices")
        points = [_vector(p, 2, identity) for p in ring]
        area2 = sum(a[0]*b[1]-a[1]*b[0] for a, b in zip(points, points[1:]+points[:1]))
        if abs(area2) < 1e-15:
            raise ValueError(f"{identity}: degenerate polygon")


def _planar_aperture(aperture, identity):
    if not isinstance(aperture, list) or len(aperture) < 3:
        raise ValueError(f"{identity}: aperture requires polygon vertices")
    points = [_vector(point, 3, identity) for point in aperture]
    origin = points[0]
    normal = None
    for a, b in zip(points[1:], points[2:]):
        u = [a[k]-origin[k] for k in range(3)]
        v = [b[k]-origin[k] for k in range(3)]
        n = [u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]]
        length = math.sqrt(sum(x*x for x in n))
        if length > 1e-12:
            normal = [x/length for x in n]
            break
    if normal is None:
        raise ValueError(f"{identity}: degenerate aperture")
    if any(abs(sum(normal[k]*(p[k]-origin[k]) for k in range(3))) > 1e-8 for p in points):
        raise ValueError(f"{identity}: nonplanar aperture")


def _contains_contact(body, point):
    if not body["z_min_um"]-1e-8 <= point[2] <= body["z_min_um"]+body["thickness_um"]+1e-8:
        return False
    def inside(ring):
        x,y=point[:2]; odd=False
        for a,b in zip(ring,ring[1:]+ring[:1]):
            cross=(b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0])
            if abs(cross)<1e-8 and min(a[0],b[0])-1e-8<=x<=max(a[0],b[0])+1e-8 and min(a[1],b[1])-1e-8<=y<=max(a[1],b[1])+1e-8:
                return True
            if (a[1]>y)!=(b[1]>y) and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:odd=not odd
        return odd
    return inside(body["outer_um"]) and not any(inside(hole) for hole in body.get("holes_um",[]))


def _source_references(value, name):
    # These identify the engineering source; they are not calibration proof.
    if not isinstance(value, list) or not value or any(not isinstance(x, str) or not x.strip() for x in value):
        raise ValueError(name + " requires concrete source_evidence references")


def _box_overlap_volume(body, bounds):
    """Exact polygon/axis-aligned-box intersection volume, including holes."""
    height = min(body["z_min_um"] + body["thickness_um"], bounds[5]) - max(body["z_min_um"], bounds[2])
    if height <= 0:
        return 0.

    def area(ring):
        points = [list(p) for p in ring]
        for axis, edge, sign in ((0, bounds[0], 1), (0, bounds[3], -1),
                                 (1, bounds[1], 1), (1, bounds[4], -1)):
            clipped = []
            for a, b in zip(points, points[1:] + points[:1]):
                inside_a, inside_b = sign * (a[axis] - edge) >= 0, sign * (b[axis] - edge) >= 0
                if inside_a != inside_b:
                    fraction = (edge - a[axis]) / (b[axis] - a[axis])
                    clipped.append([a[k] + fraction * (b[k] - a[k]) for k in range(2)])
                if inside_b:
                    clipped.append(b)
            points = clipped
        return abs(sum(a[0]*b[1] - a[1]*b[0] for a, b in zip(points, points[1:] + points[:1]))) / 2

    outer_area = area(body["outer_um"])
    filled_area = outer_area - sum(area(h) for h in body.get("holes_um", []))
    # Independently clipped coincident rings may differ by roundoff.
    return (0. if filled_area <= 1e-12 * outer_area else filled_area) * height


def _validate_bulk_boundary(scene, ports, background, domain):
    """Validate declared compact ownership; no physical qualification is inferred."""
    bulk = scene["partition"].get("bn")
    if bulk is None:
        return []
    if not isinstance(bulk, dict):
        raise ValueError("Shared BN boundary must be an explicit mapping")
    aperture, exclusion = bulk.get("physical_aperture"), bulk.get("exclusion_volume")
    pending = []
    if aperture is None or exclusion is None:
        pending.append("Shared BN bulk interface and compact exclusion volume unresolved")
    if aperture is not None:
        if not isinstance(aperture, dict) or set(aperture) != {"port_id", "source_evidence"}:
            raise ValueError("BN physical_aperture requires a canonical port_id and source_evidence")
        _source_references(aperture["source_evidence"], "BN physical_aperture")
        port = next((p for p in ports if p["id"] == aperture["port_id"]), None)
        node = bulk.get("node")
        if not isinstance(node, str) or not node or port is None or port["positive_node"] != node:
            raise ValueError("BN physical_aperture must bind the existing positive BN terminal port")
        if port.get("aperture_um") is None or port.get("integration_line_um") is None:
            pending.append("Shared BN port aperture and signed integration line unresolved")
    if exclusion is not None:
        expected = {"units", "bounds_um", "object_ids", "ownership", "source_evidence"}
        if not isinstance(exclusion, dict) or set(exclusion) != expected:
            raise ValueError("BN exclusion_volume requires an explicit finite ownership box")
        if exclusion["units"] != "um" or exclusion["ownership"] != "compact_model":
            raise ValueError("BN exclusion units or compact_model ownership differ")
        _source_references(exclusion["source_evidence"], "BN exclusion_volume")
        bounds = _vector(exclusion["bounds_um"], 6, "BN exclusion bounds")
        if any(bounds[k] >= bounds[k+3] for k in range(3)):
            raise ValueError("BN exclusion volume has nonpositive extent")
        if domain is None:
            pending.append("Shared BN exclusion requires the explicit simulation domain")
        elif any(bounds[k] < domain["bounds_um"][k] or bounds[k+3] > domain["bounds_um"][k+3] for k in range(3)):
            raise ValueError("BN exclusion volume escapes the simulation domain")
        by_id = {b["object_id"]: b for b in background}
        ids = exclusion["object_ids"]
        if (not isinstance(ids, list) or not ids or any(not isinstance(x, str) or x not in by_id for x in ids)
                or len(ids) != len(set(ids))):
            raise ValueError("BN exclusion must name unique existing background object_ids")
        if any(_box_overlap_volume(by_id[x], bounds) <= 0 for x in ids):
            raise ValueError("BN exclusion must intersect every named background volume")
        if any(_box_overlap_volume(body, bounds) > 0 for body in scene["numerical_geometry"]["conductors"]):
            raise ValueError("BN compact exclusion intersects EM-owned conductor material")
        if any(_box_overlap_volume(body, bounds) > 0 and body["object_id"] not in ids for body in background):
            raise ValueError("BN exclusion omits intersecting background object_ids")
    return pending


def _validate_scene(scene, *, native_purpose=None):
    """Validate shared compiler input without converting missing proof into success."""
    if not isinstance(scene, dict) or scene.get("schema") != SCHEMA:
        raise ValueError("Unsupported physical60 scene schema")
    if scene.get("study_id") != STUDY_ID or scene.get("units") != "um":
        raise ValueError("Physical60 study or geometry units differ")
    calibration_scope=scene.get("calibration_scope")
    if calibration_scope is not None:
        if calibration_scope != "artificial_electrode_passive_control_only":
            raise ValueError("Unknown physical calibration scope")
        if native_purpose in ("search","verification"):
            raise ValueError("Artificial electrode controls cannot enter amplifier search or verification")
        if scene.get("partition",{}).get("devices") or scene.get("partition",{}).get("bn") is not None:
            raise ValueError("Passive electrode control cannot contain active compact devices or claim a BN boundary")
    for name in ("candidate_id", "family_id", "revision"):
        if not isinstance(scene.get(name), str) or not scene[name].strip():
            raise ValueError(f"Missing {name}")
    if scene.get("parent_candidate_id") == scene["candidate_id"]:
        raise ValueError("Candidate cannot be its own parent")
    for name in ("parameters", "lineage", "technology", "bias", "layout", "partition"):
        if not isinstance(scene.get(name), dict):
            raise ValueError(f"Missing {name} mapping")
    numerical = scene.get("numerical_geometry", {})
    if numerical.get("units") != "um":
        raise ValueError("Numerical geometry requires explicit micrometre units")
    bodies = numerical.get("conductors")
    if not isinstance(bodies, list) or not bodies:
        raise ValueError("Physical scene contains no passive conductors")
    identifiers = set()
    for body in bodies:
        identity = body.get("object_id")
        if not isinstance(identity, str) or not identity or identity in identifiers:
            raise ValueError("Conductor identities must be present and unique")
        identifiers.add(identity)
        _number(body.get("z_min_um"), identity)
        _number(body.get("thickness_um"), identity, positive=True)
        _number(body.get("conductivity_S_m"), identity, positive=True)
        _number(body.get("relative_permittivity"), identity, positive=True)
        _rings(body, identity)
    by_id = {body["object_id"]: body for body in bodies}
    background = numerical.get("background_volumes", [])
    if not isinstance(background, list):
        raise ValueError("Background volumes require an explicit list")
    all_identifiers = set(identifiers)
    for body in background:
        identity = body.get("object_id")
        if not isinstance(identity, str) or not identity or identity in all_identifiers:
            raise ValueError("Background volume identities must be present and unique")
        all_identifiers.add(identity)
        _rings(body, identity)
        _number(body.get("z_min_um"), identity)
        for key in ("thickness_um", "relative_permittivity", "relative_permeability"):
            _number(body.get(key), identity+" "+key, positive=True)
        for key in ("conductivity_S_m", "loss_tangent"):
            if _number(body.get(key), identity+" "+key) < 0:
                raise ValueError(identity+": passive background loss cannot be negative")
    ports = scene.get("ports")
    if not isinstance(ports, list) or not ports:
        raise ValueError("Physical scene requires terminal partition ports")
    seen = set()
    pending = []
    for port in ports:
        identity = port.get("id")
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError("Port identities must be present and unique")
        seen.add(identity)
        if not port.get("positive_node") or not port.get("negative_node") or port["positive_node"] == port["negative_node"]:
            raise ValueError(f"{identity}: distinct signed terminal nodes required")
        _number(port.get("reference_ohm"), identity, positive=True)
        if port.get("normalization") != "rms_power_waves" or port.get("current_direction") != "into_passive":
            raise ValueError(f"{identity}: unsupported port convention")
        for side in ("positive", "negative"):
            ids = port.get(side+"_object_ids")
            if not isinstance(ids, list) or any(x not in identifiers for x in ids):
                raise ValueError(f"{identity}: unknown {side} physical conductor")
            if not ids:
                pending.append(f"{identity}: unresolved {side} physical contact")
        aperture = port.get("aperture_um")
        if aperture is None:
            pending.append(f"{identity}: finite aperture unresolved")
        else:
            _planar_aperture(aperture, identity)
        line = port.get("integration_line_um")
        if line is None:
            pending.append(f"{identity}: signed integration line unresolved")
        else:
            if not isinstance(line, list) or len(line) != 2:
                raise ValueError(f"{identity}: signed line requires two endpoints")
            a, b = [_vector(p, 3, identity) for p in line]
            if a == b:
                raise ValueError(f"{identity}: zero-length integration line")
            for side, endpoint in (("negative", a), ("positive", b)):
                if not any(_contains_contact(by_id[obj], endpoint) for obj in port[side+"_object_ids"]):
                    raise ValueError(f"{identity}: {side} integration endpoint misses its physical contact")
        if not port.get("reference_plane"):
            pending.append(f"{identity}: physical reference plane unresolved")
        elif not isinstance(port["reference_plane"],dict):
            raise ValueError(f"{identity}: reference plane must be a physical mapping")
        qualification = port.get("qualification", {})
        if native_purpose != "qualification" and (qualification.get("status") != "passed" or not qualification.get("evidence")):
            pending.append(f"{identity}: port calibration not qualified")
    domain = scene.get("domain")
    if domain is None:
        pending.append("Full simulation domain and boundary unresolved")
    else:
        bounds = _vector(domain.get("bounds_um"), 6, "Domain bounds")
        if any(bounds[i] >= bounds[i+3] for i in range(3)):
            raise ValueError("Domain has nonpositive extent")
        if domain.get("boundary") != "radiation":
            raise ValueError("Unsupported physical domain boundary")
        for body in bodies+background:
            points=body["outer_um"]
            extent=[min(p[0] for p in points),min(p[1] for p in points),body["z_min_um"],
                    max(p[0] for p in points),max(p[1] for p in points),body["z_min_um"]+body["thickness_um"]]
            if any(extent[k]<bounds[k]-1e-8 or extent[k+3]>bounds[k+3]+1e-8 for k in range(3)):
                raise ValueError(body["object_id"]+": physical object escapes the simulation domain")
    bulk_pending = _validate_bulk_boundary(scene, ports, background, domain)
    qualification = scene.get("qualification", {})
    blockers = qualification.get("blockers")
    if not isinstance(blockers, list) or any(not isinstance(x, str) or not x for x in blockers):
        raise ValueError("Qualification requires explicit text blockers")
    if native_purpose != "qualification":pending.extend(blockers)
    if native_purpose is not None:
        if "background_volumes" not in numerical:
            pending.append("Explicit background volumes or an explicit vacuum list required")
        pending.extend(bulk_pending)
        if scene.get("geometry_status")=="recompilation_required":
            pending.append("Edited candidate requires recompilation before any native dispatch")
    if native_purpose in ("search","verification"):
        if qualification.get("status") != "qualified" or not qualification.get("evidence"):
            pending.append("Complete same-candidate physical qualification absent")
        elif qualification.get("candidate_id") != scene["candidate_id"]:
            pending.append("Physical qualification belongs to a different or unspecified candidate")
        for port in ports:
            if port.get("qualification",{}).get("candidate_id") != scene["candidate_id"]:
                pending.append(port["id"]+": port qualification is not bound to this candidate")
    if native_purpose is not None:
        if pending:
            raise ValueError("Native physical60 input unqualified: " + "; ".join(dict.fromkeys(pending)))
    return deepcopy(scene)


def validate_scene(scene, *, require_native=False):
    """Validate saved geometry; legacy native admission means qualified search."""
    if isinstance(scene, dict) and scene.get("revision") in ("ihp-sg13g2-60ghz-physical-compiler-v2","ihp-sg13g2-60ghz-local-access-v1"):
        validate_layout_identities(scene)
    return _validate_scene(scene, native_purpose="search" if require_native else None)


def validate_layout_identities(scene):
    """Require unambiguous ownership for revised layouts without rewriting v1."""
    shapes = scene.get("layout", {}).get("flattened_shapes")
    if not isinstance(shapes, list) or not shapes:
        raise ValueError("Revised candidate needs its complete flattened layout")
    ids = [shape.get("id") for shape in shapes]
    if any(not isinstance(identity, str) or not identity for identity in ids) or len(set(ids)) != len(ids):
        raise ValueError("Revised layout identities must be present and unique")
    devices = scene.get("partition", {}).get("devices", [])
    roster = {device["id"] for device in devices}
    if len(roster) != len(devices):
        raise ValueError("Revised compact device identities must be unique")
    for device in devices:
        expected = [shape["id"] for shape in shapes
                    if shape.get("ownership") == "compact_device" and shape.get("instance_id") == device["id"]]
        if not expected or device.get("object_ids") != expected:
            raise ValueError("Compact ownership must bind its exact unique layout object roster")
    if any(shape.get("instance_id") not in roster for shape in shapes if shape.get("ownership") == "compact_device"):
        raise ValueError("Every compact layout object needs its owning device")
    return dict(layout_objects=len(shapes), unique_layout_objects=len(set(ids)), compact_devices=len(devices))


def validate_native_inputs(scene, *, purpose):
    """Admit complete calibration input without requiring its future result.

    Qualification jobs still need real materials, contacts, apertures and the
    compact/bulk boundary. Search and verification additionally need prior
    same-candidate qualification. This function never creates evidence.
    """
    if purpose not in {"qualification","search","verification"}:
        raise ValueError("Explicit qualification, search or verification purpose required")
    if isinstance(scene, dict) and scene.get("revision") in ("ihp-sg13g2-60ghz-physical-compiler-v2","ihp-sg13g2-60ghz-local-access-v1"):
        validate_layout_identities(scene)
    return _validate_scene(scene, native_purpose=purpose)


def invalidate_descendant(parent, *, candidate_id, parameters=None, bias=None):
    """An edit retains design lineage but never inherits result/verification proof."""
    validate_scene(parent)
    if not candidate_id or candidate_id == parent["candidate_id"]:
        raise ValueError("Physical or bias edit requires a new candidate identity")
    child = deepcopy(parent)
    child.update(candidate_id=candidate_id, parent_candidate_id=parent["candidate_id"])
    if parameters is not None:
        child["parameters"] = deepcopy(parameters)
    if bias is not None:
        child["bias"] = deepcopy(bias)
    for key in ("results", "fields", "verification", "native_receipts", "coupled_results", "construction_check"):
        child.pop(key, None)
    child["geometry_status"]="recompilation_required"
    for port in child["ports"]:
        port["qualification"]=dict(status="pending",evidence=[])
    child["qualification"] = dict(status="unqualified", blockers=[
        "Edited candidate requires recompilation, candidate-bound physical checks and fresh coupled results"])
    child["lineage"] = dict(source="explicit_edit", parent_candidate_id=parent["candidate_id"])
    return child
