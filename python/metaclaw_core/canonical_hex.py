"""Parametric MetaHawk reference wall in the existing canonical construction IR.

This module has no solver, file, model-service or native-application side effects.
It builds ``metaclaw.canonical_simulation/1.0`` rather than a second CAD schema.
The preview evaluates that record's planar box/CSG graph; it is not a stored mesh.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping


DEFAULTS = {
    "aperture_mm": 3.330127018922193,
    "wall_mm": 1.0,
    "thickness_mm": 1.0,
    "eps_r": 3.0,
    "mu_r": 1.0,
    "conductivity_s_m": 10.0,
    "loss_tangent": 0.0,
    "adaptive_frequency_ghz": 80.0,
    "sweep_start_ghz": 77.0,
    "sweep_stop_ghz": 85.0,
    "sweep_step_ghz": 0.1,
}
UNITS = {"length": "mm", "frequency": "GHz", "angle": "deg", "time": "ns",
         "conductivity": "S/m", "density": "kg/m^3", "electricField": "V/m",
         "impedance": "ohm", "power": "W"}
FUNCTIONAL_IDS = ("PortTop", "PortBottom", "PeriodicXPrimary", "PeriodicXSecondary",
                  "PeriodicYPrimary", "PeriodicYSecondary")


def normalize_request(request: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(request, Mapping) or set(request) - set(DEFAULTS):
        raise ValueError("Unknown MetaHawk design parameter")
    values = dict(DEFAULTS)
    values.update(request)
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        values[name] = float(value)
    for name, low, high in [("aperture_mm", .2, 100), ("wall_mm", .02, 10),
                            ("thickness_mm", .02, 10), ("eps_r", .01, 1000), ("mu_r", .01, 1000),
                            ("conductivity_s_m", 0, 1e9), ("loss_tangent", 0, 100),
                            ("adaptive_frequency_ghz", .1, 1000), ("sweep_start_ghz", .1, 1000),
                            ("sweep_stop_ghz", .1, 1000), ("sweep_step_ghz", .001, 100)]:
        if not low <= values[name] <= high:
            raise ValueError(f"{name} is outside the supported range [{low}, {high}]")
    start, stop, step = (values[name] for name in ("sweep_start_ghz", "sweep_stop_ghz", "sweep_step_ghz"))
    intervals = (stop - start) / step
    if stop <= start or not 1 <= intervals <= 1000 or abs(intervals - round(intervals)) > 1e-7:
        raise ValueError("Sweep must have 2–1001 uniformly spaced points and exact endpoints")
    if not start <= values["adaptive_frequency_ghz"] <= stop:
        raise ValueError("Adaptive frequency must lie inside the declared sweep")
    return values


def _ref(name):
    return {"parameterId": name}


def _scalar(name, unit="1"):
    return {"representation": "scalar", "value": _ref(name), "unit": unit}


def build_metahawk_hex(request: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Compile dimensions/materials/study values into the canonical CSG graph.

    The nominal reference geometry is one hexagonal loop, two side tabs and
    top/bottom half-wall trims. Backing is intentionally absent. All derived
    quantities are recomputed for every request, not selected from a file catalog.
    """
    p = normalize_request({} if request is None else request)
    aperture, wall, height = (p[name] for name in ("aperture_mm", "wall_mm", "thickness_mm"))
    nominal = (aperture + wall) / math.sqrt(3)
    outer_r, inner_r = nominal + wall / math.sqrt(3), aperture / math.sqrt(3)
    half_x, half_y = nominal + outer_r / 2, (aperture + wall) / 2
    air_x, air_y = 2 * half_x + .01, 2 * half_y + .01
    all_values = {**p, "sweep_points": float(round((p["sweep_stop_ghz"] - p["sweep_start_ghz"]) / p["sweep_step_ghz"]) + 1),
                  "nominal_side_mm": nominal, "outer_radius_mm": outer_r, "inner_radius_mm": inner_r,
                  "cell_width_mm": 2 * half_x, "cell_height_mm": 2 * half_y,
                  "air_width_mm": air_x, "air_height_mm": air_y,
                  "port_top_z_mm": 15., "port_bottom_z_mm": -15.,
                  "reference_top_z_mm": height, "reference_bottom_z_mm": 0., "renormalize": 0.,
                  "minimum_passes": 2., "minimum_converged_passes": 2.,
                  "maximum_passes": 12., "percent_refinement": 30., "basis_order": 1.}
    parameters = []
    for name, value in all_values.items():
        dimension = "length" if name.endswith("_mm") else "frequency" if name.endswith("_ghz") else "conductivity" if name == "conductivity_s_m" else "dimensionless"
        parameters.append({"id": name, "dimension": dimension, "value": value})
    geometry = []

    def translate(x, y, z):
        return {"kind": "translate", "vector": [x, y, z], "unit": "mm", "basis": "project"}

    def rotate(axis, angle):
        return {"kind": "rotate_axis_angle", "axis": axis, "angle": angle, "unit": "deg",
                "basis": "project", "pivot": [0., 0., 0.], "pivotUnit": "mm"}

    def box(name, size, center, angle=0):
        transforms = ([rotate([0., 0., 1.], float(angle))] if angle else []) + [translate(*center)]
        geometry.append({"id": name, "kind": "primitive", "definition": {"primitive": "box", "size": size, "unit": "mm"},
                         "materialId": "CondPLA", "constructionOnly": True, "transforms": transforms})

    def boolean(name, operation, operands, final=False):
        geometry.append({"id": name, "kind": "boolean", "operation": operation, "operands": operands,
                         "materialId": "CondPLA", "keepOperands": False, "constructionOnly": not final})

    for prefix, radius in [("Outer", outer_r), ("Inner", inner_r)]:
        for i, angle in enumerate((0, 60, 120)):
            box(f"{prefix}Slab{i}", [2 * radius, math.sqrt(3) * radius, height], [0., 0., height / 2], angle)
        boolean(prefix + "Hex", "intersect", [f"{prefix}Slab{i}" for i in range(3)])
    boolean("HexRing", "subtract", ["OuterHex", "InnerHex"])
    tab_length = outer_r / 2
    box("LeftTab", [tab_length, wall, height], [-nominal - tab_length / 2, 0., height / 2])
    box("RightTab", [tab_length, wall, height], [nominal + tab_length / 2, 0., height / 2])
    boolean("RingWithTabs", "union", ["HexRing", "LeftTab", "RightTab"])
    # Intersection with this envelope is exactly the reference's top/bottom
    # half-wall trimming. Retaining its box as the blank also gives a tight
    # independent bounding box before the native CSG result exists.
    box("ClipEnvelope", [2 * half_x, 2 * half_y, height], [0., 0., height / 2])
    boolean("HexWall", "intersect", ["ClipEnvelope", "RingWithTabs"], final=True)
    geometry.append({"id": "AirDomain", "kind": "primitive", "definition": {"primitive": "box", "size": [air_x, air_y, 30.], "unit": "mm"}, "materialId": "Air"})

    selections = [{"id": name, "version": "1.0", "entityKind": "face", "entityDimension": 2,
                   "scope": "geometry", "ownerGeometryIds": ["AirDomain"], "expectedCardinality": 1,
                   "selector": {"kind": "axis_extremum", "axis": axis, "extremum": extremum,
                                "coordinateFrame": "project", "tolerance": {"value": 1e-6, "unit": "mm"}}}
                  for name, axis, extremum in [("PortTop", "z", "maximum"), ("PortBottom", "z", "minimum"),
                       ("PeriodicXPrimary", "x", "minimum"), ("PeriodicXSecondary", "x", "maximum"),
                       ("PeriodicYPrimary", "y", "minimum"), ("PeriodicYSecondary", "y", "maximum")]]

    validity = {"minimum": min(p["adaptive_frequency_ghz"], p["sweep_start_ghz"]),
                "maximum": max(p["adaptive_frequency_ghz"], p["sweep_stop_ghz"]), "unit": "GHz"}
    materials = [{"id": "CondPLA", "name": "Conductive PLA", "kind": "conductor", "electromagnetic": {
        "relativePermittivity": _scalar("eps_r"), "relativePermeability": _scalar("mu_r"),
        "conductivity": _scalar("conductivity_s_m", "S/m"), "electricLossTangent": _scalar("loss_tangent"),
        "frequencyValidity": validity}}, {"id": "Air", "name": "Air", "kind": "dielectric", "electromagnetic": {
        "relativePermittivity": {"representation": "scalar", "value": 1., "unit": "1"},
        "relativePermeability": {"representation": "scalar", "value": 1., "unit": "1"},
        "conductivity": {"representation": "scalar", "value": 0., "unit": "S/m"},
        "electricLossTangent": {"representation": "scalar", "value": 0., "unit": "1"}, "frequencyValidity": validity}}]
    excitations = [{"id": "FloquetTop", "kind": "floquet_port", "apertureSelectionId": "PortTop", "referenceImpedance": {"value": 50., "unit": "ohm"}, "modes": ["TE", "TM"], "propagationDirection": [0., 0., -1.]},
                   {"id": "FloquetBottom", "kind": "floquet_port", "apertureSelectionId": "PortBottom", "referenceImpedance": {"value": 50., "unit": "ohm"}, "modes": ["TE", "TM"], "propagationDirection": [0., 0., 1.]}]
    boundaries = [{"id": "PeriodicX", "kind": "periodic", "primarySelectionId": "PeriodicXPrimary", "secondarySelectionId": "PeriodicXSecondary", "phaseShift": {"value": 0., "unit": "deg"}},
                  {"id": "PeriodicY", "kind": "periodic", "primarySelectionId": "PeriodicYPrimary", "secondarySelectionId": "PeriodicYSecondary", "phaseShift": {"value": 0., "unit": "deg"}}]
    common = {"kind": "frequency_domain_em", "geometryIds": ["HexWall", "AirDomain"],
              "excitationIds": ["FloquetTop", "FloquetBottom"], "boundaryIds": ["PeriodicX", "PeriodicY"],
              "monitorIds": [], "outputs": ["s_parameters"]}
    adaptive = {**deepcopy(common), "id": "AdaptiveStudy", "frequencies": {"kind": "single", "value": _ref("adaptive_frequency_ghz"), "unit": "GHz"},
                "mesh": {"maxElementSize": {"value": wall / 3, "unit": "mm"}, "adaptivePasses": 12, "convergenceDelta": .01}}
    sweep = {**deepcopy(common), "id": "SweepStudy", "frequencies": {"kind": "linear", "start": _ref("sweep_start_ghz"), "stop": _ref("sweep_stop_ghz"), "points": int(all_values["sweep_points"]), "unit": "GHz"}}
    return {"schema": {"name": "metaclaw.canonical_simulation", "version": "1.0"}, "id": "MetaHawkHexWall",
            "units": dict(UNITS), "coordinateSystem": "right_handed_z_up", "parameters": parameters,
            "materials": materials, "geometry": geometry, "selections": selections, "excitations": excitations, "boundaries": boundaries,
            "monitors": [], "studies": [adaptive, sweep]}


def request_from_canonical(model: Mapping[str, Any]) -> dict[str, float]:
    """Require this exact family graph; a name alone cannot admit changed CAD."""
    if not isinstance(model, Mapping) or model.get("id") != "MetaHawkHexWall":
        raise ValueError("Canonical model is not the MetaHawk hex-wall family")
    rows = model.get("parameters")
    if not isinstance(rows, list):
        raise ValueError("Canonical parameter roster is absent")
    values = {row.get("id"): row.get("value") for row in rows if isinstance(row, Mapping)}
    if not set(DEFAULTS) <= set(values):
        raise ValueError("Canonical MetaHawk request parameters are incomplete")
    request = normalize_request({name: values[name] for name in DEFAULTS})
    if _family_structure(model) != _family_structure(build_metahawk_hex(request)):
        raise ValueError("Canonical MetaHawk graph/material/study definitions differ from its parameters")
    return request


def _family_structure(model):
    """Compare this family without treating canonical collection order as CAD.

    This is an admission comparison, not a new serialization or identity format.
    Transforms and subtraction operands retain their ordered semantics.
    """
    result = deepcopy(dict(model))
    for collection in ("parameters", "materials", "geometry", "selections", "excitations", "boundaries", "monitors", "studies"):
        rows = result.get(collection, [])
        result[collection] = sorted(rows, key=lambda row: row["id"])
    for node in result["geometry"]:
        if node["kind"] == "boolean" and node["operation"] in ("union", "intersect"):
            node["operands"] = sorted(node["operands"])
    for study in result["studies"]:
        for key in ("geometryIds", "excitationIds", "boundaryIds", "monitorIds", "outputs"):
            study[key] = sorted(study[key])
    return result


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _sub(a, b):
    return [a[0] - b[0], a[1] - b[1]]


def _area(points):
    return sum(_cross(a, b) for a, b in zip(points, points[1:] + points[:1])) / 2


def _canonical_wall_outline(model):
    """Evaluate the actual planar canonical box/CSG graph into boundary loops.

    Split primitive edges at every crossing, retain exactly those separating the
    CSG interior from exterior, then join directed loops. This dependency-free
    implementation handles the bounded linear geometry used by this family.
    """
    nodes = {row["id"]: row for row in model["geometry"]}
    leaves = {}
    heights = []
    def collect(key):
        node = nodes[key]
        if node["kind"] == "boolean":
            for child in node["operands"]:
                collect(child)
            return
        definition = node["definition"]
        if definition["primitive"] != "box":
            raise ValueError("Planar preview requires box primitives")
        sx, sy, sz = definition["size"]
        points = [[-sx / 2, -sy / 2], [sx / 2, -sy / 2], [sx / 2, sy / 2], [-sx / 2, sy / 2]]
        z0, z1 = -sz / 2, sz / 2
        for transform in node.get("transforms", []):
            if transform["kind"] == "rotate_axis_angle" and transform["axis"] == [0., 0., 1.] and transform["pivot"] == [0., 0., 0.]:
                angle = math.radians(transform["angle"])
                co, si = math.cos(angle), math.sin(angle)
                points = [[co * x - si * y, si * x + co * y] for x, y in points]
            elif transform["kind"] == "translate":
                x, y, z = transform["vector"]
                points = [[a + x, b + y] for a, b in points]
                z0, z1 = z0 + z, z1 + z
            else:
                raise ValueError("Unsupported planar preview transform")
        leaves[key] = points
        heights.append((z0, z1))
    collect("HexWall")
    if any(abs(z0 - heights[0][0]) > 1e-10 or abs(z1 - heights[0][1]) > 1e-10 for z0, z1 in heights):
        raise ValueError("Wall CSG operands must share their full extrusion interval")
    scale = max(1., *(abs(v) for polygon in leaves.values() for point in polygon for v in point))
    epsilon = scale * 1e-8
    def inside(key, point):
        node = nodes[key]
        if node["kind"] == "primitive":
            polygon = leaves[key]
            return all(_cross(_sub(b, a), _sub(point, a)) >= -1e-12 for a, b in zip(polygon, polygon[1:] + polygon[:1]))
        args = [inside(child, point) for child in node["operands"]]
        return any(args) if node["operation"] == "union" else all(args) if node["operation"] == "intersect" else args[0] and not any(args[1:])
    segments = [(a, b) for polygon in leaves.values() for a, b in zip(polygon, polygon[1:] + polygon[:1])]
    cuts = [[0., 1.] for _ in segments]
    for i, (a, b) in enumerate(segments):
        r = _sub(b, a)
        norm = r[0] ** 2 + r[1] ** 2
        for j, (c, d) in enumerate(segments[:i]):
            q, s = _sub(c, a), _sub(d, c)
            det = _cross(r, s)
            if abs(det) > 1e-12:
                t, u = _cross(q, s) / det, _cross(q, r) / det
                if -1e-10 <= t <= 1 + 1e-10 and -1e-10 <= u <= 1 + 1e-10:
                    cuts[i].append(min(1., max(0., t)))
                    cuts[j].append(min(1., max(0., u)))
            elif abs(_cross(q, r)) < 1e-10:
                norm_s = s[0] ** 2 + s[1] ** 2
                for point in (c, d):
                    delta = _sub(point, a)
                    t = (delta[0] * r[0] + delta[1] * r[1]) / norm
                    if -1e-10 <= t <= 1 + 1e-10:
                        cuts[i].append(min(1., max(0., t)))
                for point in (a, b):
                    delta = _sub(point, c)
                    u = (delta[0] * s[0] + delta[1] * s[1]) / norm_s
                    if -1e-10 <= u <= 1 + 1e-10:
                        cuts[j].append(min(1., max(0., u)))
    edges = set()
    def key(point):
        return tuple(round(x, 10) for x in point)
    for (a, b), values in zip(segments, cuts):
        direction = _sub(b, a)
        length = math.hypot(*direction)
        normal = [-direction[1] / length * epsilon, direction[0] / length * epsilon]
        raw_values = sorted(values)
        values = [raw_values[0]]
        for value in raw_values[1:]:
            if value - values[-1] > 1e-11:
                values.append(value)
        for t, u in zip(values, values[1:]):
            if u - t < 1e-10:
                continue
            midpoint = [a[k] + direction[k] * (t + u) / 2 for k in (0, 1)]
            left = inside("HexWall", [midpoint[k] + normal[k] for k in (0, 1)])
            right = inside("HexWall", [midpoint[k] - normal[k] for k in (0, 1)])
            if left == right:
                continue
            start = key([a[k] + direction[k] * t for k in (0, 1)])
            end = key([a[k] + direction[k] * u for k in (0, 1)])
            edges.add((start, end) if left else (end, start))
    following = {}
    for a, b in edges:
        if a in following and following[a] != b:
            raise ValueError("Ambiguous planar CSG boundary junction")
        following[a] = b
    loops = []
    while following:
        start = min(following)
        current, points = start, []
        for _ in range(len(edges) + 1):
            points.append(list(current))
            if current not in following:
                raise ValueError("Open planar CSG boundary")
            current = following.pop(current)
            if current == start:
                break
        else:
            raise ValueError("Planar CSG boundary did not close")
        changed = True
        while changed and len(points) > 3:
            changed = False
            for i in range(len(points)):
                if abs(_cross(_sub(points[i], points[i - 1]), _sub(points[(i + 1) % len(points)], points[i]))) < 1e-8:
                    points.pop(i)
                    changed = True
                    break
        loops.append(points)
    outer = [loop for loop in loops if _area(loop) > 0]
    holes = [loop for loop in loops if _area(loop) < 0]
    if len(outer) != 1 or len(holes) != 1:
        raise ValueError("Reference wall requires one connected exterior and one aperture")
    return outer[0], holes, heights[0]


def preview_from_canonical(model: Mapping[str, Any]) -> dict[str, Any]:
    p = request_from_canonical(model)
    exterior, holes, z = _canonical_wall_outline(model)
    xs, ys = [point[0] for point in exterior], [point[1] for point in exterior]
    bounds = [min(xs), min(ys), z[0], max(xs), max(ys), z[1]]
    solid = {"name": "HexWall", "material": "CondPLA", "exterior_xy_mm": exterior,
             "holes_xy_mm": holes, "z_mm": list(z), "bounds_mm": bounds,
             "volume_mm3": (_area(exterior) + sum(_area(hole) for hole in holes)) * (z[1] - z[0])}
    return {"kind": "reference_hex_cell", "units": "mm", "bounds_mm": bounds,
            "hole_flat_to_flat_mm": p["aperture_mm"], "web_mm": p["wall_mm"], "thickness_mm": p["thickness_mm"],
            "screen_polygons": [solid], "hex_angles_deg": [0, 60, 120, 180, 240, 300], "one_connected_motif": True}


def describe_metahawk_hex(model: Mapping[str, Any]) -> dict[str, Any]:
    p = request_from_canonical(model)
    return {"hole_flat_to_flat_mm": p["aperture_mm"], "web_mm": p["wall_mm"], "thickness_mm": p["thickness_mm"],
            "material": {"eps_r_real": p["eps_r"], "mu_r": p["mu_r"], "conductivity_s_m": p["conductivity_s_m"], "additional_loss_tangent": p["loss_tangent"]},
            "requested_modes_per_port": 2, "setup_state": "em_definitions_with_pending_global_xy_basis",
            "geometry": preview_from_canonical(model),
            "study": {"solution_type": "DrivenModal", "adaptive_frequency_ghz": p["adaptive_frequency_ghz"],
                      "sweep_start_ghz": p["sweep_start_ghz"], "sweep_stop_ghz": p["sweep_stop_ghz"], "sweep_step_ghz": p["sweep_step_ghz"],
                      "sweep_kind": "Discrete", "boundary": "periodic_xy", "port_type": "two_sided_floquet", "modes_per_port": 2}}
