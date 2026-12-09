"""Plan boundary assignments from measured geometry, then retain native evidence.

This module owns no Desktop and never solves. Geometry is measured after Boolean
operations; source tags and lazy face selectors survive into the plan. Padding
checks apply to surrounding radiation regions, not to a waveguide wall or cell.
"""
from __future__ import annotations

import copy
import math

from . import intent


_METRES = {"m": 1.0, "cm": 0.01, "mm": 0.001, "um": 1e-6,
           "nm": 1e-9, "in": 0.0254}
_HERTZ = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12}
_SIDES = ("x_neg", "y_neg", "z_neg", "x_pos", "y_pos", "z_pos")
_DOMAIN_TARGETS = {"domain", "open_space", "background", "region"}


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _bounds(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 6:
        raise ValueError(f"{label} must contain six measured coordinates")
    result = [_number(v, label) for v in value]
    if any(result[i] > result[i + 3] for i in range(3)):
        raise ValueError(f"{label} contains reversed extents")
    return result


def _union(objects):
    return [min(o["bounds"][i] for o in objects) for i in range(3)] + [
        max(o["bounds"][i + 3] for o in objects) for i in range(3)]


def _scalar(simir, value, dimension):
    if isinstance(value, dict) and set(value) == {"parameter_id"}:
        matches = [p for p in simir.get("parameters", [])
                   if str(p.get("id", "")).casefold() == str(value["parameter_id"]).casefold()
                   and p.get("dimension") == dimension]
        if len(matches) != 1:
            raise ValueError(f"Boundary {dimension} parameter must resolve uniquely")
        value = matches[0].get("value")
    return _number(value, "Boundary " + dimension)


def _frequency(simir):
    # Same first valid study frequency convention as the existing backend.
    for study in simir.get("studies", []):
        quantity = study.get("frequency", {})
        if quantity.get("unit") not in _HERTZ:
            continue
        frequency = _scalar(simir, quantity.get("value"), "frequency") * _HERTZ[quantity["unit"]]
        if frequency > 0:
            return frequency
    return None


def _length(simir, value, units):
    source_unit = units
    if isinstance(value, dict) and "value" in value:
        source_unit, value = value.get("unit", units), value["value"]
    if isinstance(value, dict) and "parameter_id" in value:
        declarations = [p for p in simir.get("parameters", [])
                        if str(p.get("id", "")).casefold() == str(value["parameter_id"]).casefold()]
        if len(declarations) != 1:
            raise ValueError("Boundary length parameter must resolve uniquely")
        source_unit = declarations[0].get("unit")
    if source_unit not in _METRES:
        raise ValueError(f"Unsupported boundary length unit {source_unit!r}")
    result = _scalar(simir, value, "length") * _METRES[source_unit] / _METRES[units]
    if result < 0:
        raise ValueError("Boundary padding cannot be negative")
    return result


def _padding(simir, properties, units, frequency):
    """Return declared uniform padding, without supplying a physics default."""
    for key in ("padding", "air_padding", "port_offset", "offset", "distance"):
        if key in properties:
            return _length(simir, properties[key], units), key
    wavelengths = None
    basis = None
    for key in ("padding_wavelengths", "offset_wavelengths", "air_padding_wavelengths"):
        if key in properties:
            wavelengths, basis = _number(properties[key], key), key
            break
    if wavelengths is None and properties.get("quarter_wavelength_padding_requested") is True:
        wavelengths, basis = 0.25, "quarter_wavelength_padding_requested"
    if wavelengths is None:
        return None, "native_open_region"
    if wavelengths < 0 or frequency is None:
        raise ValueError("Wavelength padding requires a nonnegative factor and declared positive study frequency")
    return wavelengths * 299_792_458.0 / frequency / _METRES[units], basis


def _envelope(bounds, padding):
    return [bounds[i] - padding[_SIDES[i]] for i in range(3)] + [
        bounds[i + 3] + padding[_SIDES[i + 3]] for i in range(3)]


def plan_boundaries(simir, measured_geometry):
    """Pure plan over actual native object extents; never infer from filenames.

    ``face_ids`` are optional. Large imported solids keep lazy selectors until
    the backend resolves the faces needed by a declared boundary. An exterior
    wall's ``exclude_nodes`` selects port openings; it does not remove those
    nodes from the surrounding radiation-region enclosure calculation.
    """
    units = measured_geometry.get("model_units")
    if units not in _METRES or units != simir.get("units", {}).get("length"):
        raise ValueError("Measured geometry and source must use the same supported length unit")
    objects = copy.deepcopy(measured_geometry.get("objects", []))
    if not objects:
        raise ValueError("Boundary planning requires measured source geometry")
    names, targets = set(), {}
    for obj in objects:
        name, node_id = obj.get("name"), obj.get("node_id")
        if not name or not node_id or name in names:
            raise ValueError("Measured objects require unique native names and source node identities")
        names.add(name)
        obj["bounds"] = _bounds(obj.get("bounds"), f"Object {name!r} bounds")
        targets.setdefault(str(node_id).casefold(), []).append(obj)
    bounds, frequency = _union(objects), _frequency(simir)
    planned = []
    for boundary in simir.get("boundaries", []):
        kind, target = str(boundary.get("kind", "")).casefold(), str(boundary.get("target", ""))
        properties = copy.deepcopy(boundary.get("properties", {}))
        surrounding = kind == "radiation" and target.casefold() in _DOMAIN_TARGETS and properties.get("all_sides") is True
        assigned = targets.get(target.casefold(), [])
        route = ("surrounding_radiation_region" if surrounding else "periodic_faces" if kind == "periodic"
                 else "targeted_radiation" if kind == "radiation" else "perfect_boundary")
        record = {"boundary_id": boundary.get("id"), "kind": kind, "target": target,
                  "route": route, "properties": properties, "target_objects": copy.deepcopy(assigned),
                  "excluded_port_objects": {node: copy.deepcopy(targets.get(str(node).casefold(), []))
                                            for node in properties.get("exclude_nodes", [])}}
        if surrounding:
            uniform, basis = _padding(simir, properties, units, frequency)
            padding = {side: uniform for side in _SIDES} if uniform is not None else None
            record.update(enclosed_object_names=sorted(names), padding_basis=basis,
                          requested_padding=padding,
                          required_bounds=_envelope(bounds, padding) if padding is not None else list(bounds))
        planned.append(record)
    return {"schema": "metaclaw.hfss-boundary-plan/1.0", "model_units": units,
            "intent": intent.plan(simir), "study_frequency_hz": frequency,
            "source_bounds": bounds, "source_objects": objects, "boundaries": planned,
            "enclosure_scope": "All measured retained source objects, including source airboxes and carriers"}


def verify_enclosure(plan, boundary, actual_bounds):
    """Check measured region against source bounds and any declared padding."""
    actual = _bounds(actual_bounds, "Native region bounds")
    source, required = plan["source_bounds"], boundary["required_bounds"]
    tolerance = max(1e-9, max(required[i + 3] - required[i] for i in range(3)) * 1e-8)
    missing = [side for i, side in enumerate(_SIDES)
               if (actual[i] > required[i] + tolerance if i < 3 else actual[i] < required[i] - tolerance)]
    if missing:
        raise RuntimeError(f"Native region for {boundary['boundary_id']!r} does not enclose its required geometry/padding on {missing}")
    actual_padding = {side: source[i] - actual[i] if i < 3 else actual[i] - source[i]
                      for i, side in enumerate(_SIDES)}
    return {"boundary_id": boundary["boundary_id"], "native_bounds": actual,
            "required_bounds": required, "actual_padding": actual_padding,
            "tolerance_model_units": tolerance, "enclosure_verified": True}


def apply(hfss, simir, backend, context):
    """Apply the established native helpers and bind regions to measured bounds."""
    h, frames, units, objects = backend, context["frames"], context["length_unit"], context["objects"]
    with context["phase"]("boundary_plan"):
        plan = plan_boundaries(simir, context["measured_geometry"])
    report = {"boundary_plan": plan}
    records = []
    for kind in ("pec", "pmc"):
        for selector, args in (("exterior", (hfss, simir, frames, units, objects)),
                               ("targeted_side", (hfss, simir, frames, units, objects)),
                               ("targeted_object", (hfss, simir, objects))):
            name = (f"create_exterior_{kind}_boundaries" if selector == "exterior"
                    else f"create_targeted_{kind}_{selector.removeprefix('targeted_')}_boundaries")
            with context["phase"](f"boundary:{kind}:{selector}"):
                records.extend(getattr(h, name)(*args))
    report["perfect_boundaries"] = h.require_disjoint_perfect_native_assignments(records)
    with context["phase"]("solver_domain"):
        declared = [study.get('solver_hints', {}).get('hfss_domain_node') for study in simir.get('studies', [])]
        explicit = any(item is not None for item in declared)
        if explicit:
            if not declared or not all(isinstance(item, str) and item for item in declared) or len(set(declared)) != 1:
                raise ValueError('Every study must bind the same explicit HFSS computational-domain node')
            node_id = declared[0]
            source = [node for node in simir.get('nodes', []) if node.get('id') == node_id]
            if len(source) != 1 or source[0].get('geometry', {}).get('kind') != 'box' or node_id not in objects:
                raise ValueError('Explicit HFSS domain must identify one constructed source box')
            assignments = h.assignment_names(objects[node_id])
            if len(assignments) != 1:
                raise ValueError('Explicit HFSS domain must resolve to one native solid')
            domain = hfss.modeler[assignments[0]]
            actual = _bounds(list(domain.bounding_box), 'Explicit native domain bounds')
            tolerance = max(1e-9, max(abs(value) for value in actual) * 1e-8)
            if any(abs(actual[i]-plan['source_bounds'][i]) > tolerance for i in range(6)):
                raise RuntimeError('Explicit computational domain does not exactly enclose the retained source geometry')
        else:
            domain = h.create_solver_domain(hfss, simir, frames, units)
        context["domain"] = domain
        report["solver_domain"] = None
        if domain is not None:
            native_bounds = _bounds(list(domain.bounding_box), "Native solver domain bounds")
            report["solver_domain"] = {"name": domain.name, "bounds": native_bounds,
                                       'reused_declared_node': declared[0] if explicit else None}
            padding = h.solver_domain_padding(simir, frames, units)
            # This checks the declared cell extent/port offsets, not an antenna
            # radiation clearance. Zero padding on periodic sides is retained.
            if padding is not None:
                required = {"boundary_id": "solver_domain", "required_bounds": _envelope(plan["source_bounds"], padding)}
                report["solver_domain"]["measured_extent_check"] = verify_enclosure(plan, required, native_bounds)
                report["solver_domain"]["padding"] = padding
    with context["phase"]("open_region_boundaries"):
        opened = h.create_open_region_boundaries(hfss, simir)
        requested = {record["boundary_id"]: record for record in plan["boundaries"]
                     if record["route"] == "surrounding_radiation_region"}
        if len(opened) != len(requested) or {record["boundary_id"] for record in opened} != set(requested):
            raise RuntimeError("Native open-region records do not match the source boundary requests")
        for record in opened:
            record["measured_enclosure"] = verify_enclosure(plan, requested[record["boundary_id"]], record["region_bounding_box"])
        report["open_region_boundaries"] = opened
    with context["phase"]("targeted_radiation_boundaries"):
        report["targeted_radiation_boundaries"] = h.create_targeted_radiation_boundaries(hfss, simir, frames, units, objects)
    with context["phase"]("periodic_boundaries"):
        report["periodic_boundaries"] = h.create_periodic_boundaries(hfss, simir, frames, units, domain)
    return report
