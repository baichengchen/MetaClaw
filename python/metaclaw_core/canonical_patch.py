"""Pure approximate rectangular-patch initialization in canonical simulation v1.

No file, model, solver or application effects. The conventional thin-substrate
transmission-line/fringing equations initialize dimensions; they do not certify
resonance, matching, bandwidth, radiation or manufacturing suitability.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping


C0 = 299_792_458.0
TOOL = "patch.create_design"
MODEL_ID = "RectangularMicrostripPatch"
DEFAULTS = dict(zip((
    "frequency_ghz", "sweep_start_ghz", "sweep_stop_ghz", "sweep_step_ghz",
    "substrate_eps_r", "substrate_loss_tangent", "substrate_thickness_mm",
    "metal_thickness_mm", "metal_conductivity_s_m", "feed_length_mm",
    "feed_width_mm", "ground_margin_mm", "air_padding_mm", "reference_impedance_ohm",
), (60., 55., 65., .5, 3., .005, .1, .018, 58_000_000., .5, .2, .5, 1.5, 50.)))
RANGES = {
    "frequency_ghz": (.1, 1000.), "sweep_start_ghz": (.1, 1000.),
    "sweep_stop_ghz": (.1, 1000.), "sweep_step_ghz": (.001, 100.),
    "substrate_eps_r": (1., 25.), "substrate_loss_tangent": (0., .1),
    "substrate_thickness_mm": (.001, 10.), "metal_thickness_mm": (.0001, 1.),
    "metal_conductivity_s_m": (1e5, 1e9), "feed_length_mm": (.001, 100.),
    "feed_width_mm": (.001, 100.), "ground_margin_mm": (.001, 100.),
    "air_padding_mm": (.001, 1000.), "reference_impedance_ohm": (50., 50.),
}
UNITS = {"length": "mm", "frequency": "GHz", "angle": "deg", "time": "ns",
         "conductivity": "S/m", "density": "kg/m^3", "electricField": "V/m",
         "impedance": "ohm", "power": "W"}
ASSUMPTIONS = [
    "Conventional homogeneous isotropic nonmagnetic dielectric and thin-substrate transmission-line/fringing initial sizing.",
    "The seed requires W/h >= 1 and h/min(W,L) <= 0.1; finite ground, edge feeding, loss and metal thickness are not fitted into the resonance estimate.",
    "Feed width is explicit; 50-ohm port reference is not proof that the feed line or antenna is matched.",
    "Constant user-declared substrate and metal properties are not inferred foundry or fabrication data.",
    "Source equations: docs/rfic-studio/array4x4/specification/commands/06_ANTENNA_AND_APERTURE.md section 5.",
]


def normalize_request(request: Mapping[str, Any] | None = None) -> dict[str, float]:
    if request is None:
        request = {}
    if not isinstance(request, Mapping) or set(request) - set(DEFAULTS):
        raise ValueError("Unknown rectangular-patch design parameter")
    result = {**DEFAULTS, **request}
    for name, value in result.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        low, high = RANGES[name]
        if not low <= value <= high:
            raise ValueError(f"{name} is outside the supported range [{low}, {high}]")
        result[name] = float(value)
    start, stop, step = (result[k] for k in ("sweep_start_ghz", "sweep_stop_ghz", "sweep_step_ghz"))
    intervals = (stop - start) / step
    if stop <= start or not 1 <= intervals <= 1000 or abs(intervals - round(intervals)) > 1e-7:
        raise ValueError("Sweep must have 2–1001 uniformly spaced points and exact endpoints")
    if not start <= result["frequency_ghz"] <= stop:
        raise ValueError("Adaptive frequency must lie inside the declared sweep")
    _sizing(result)
    return result


def _sizing(p):
    h, er = p["substrate_thickness_mm"], p["substrate_eps_r"]
    wavelength = C0 * 1e-6 / p["frequency_ghz"]  # millimetres
    width = wavelength / 2 * math.sqrt(2 / (er + 1))
    effective = (er + 1) / 2 + (er - 1) / 2 / math.sqrt(1 + 12 * h / width)
    extension = .412 * h * ((effective + .3) * (width / h + .264)) / ((effective - .258) * (width / h + .8))
    length = wavelength / (2 * math.sqrt(effective)) - 2 * extension
    if not all(math.isfinite(v) and v > 0 for v in (width, effective, extension, length)):
        raise ValueError("Patch initializer did not produce finite positive dimensions")
    if width / h < 1 or h / min(width, length) > .1:
        raise ValueError("Patch initializer requires W/h >= 1 and thin substrate h/min(W,L) <= 0.1")
    if p["metal_thickness_mm"] > h:
        raise ValueError("Metal thickness must not exceed substrate thickness for this seed")
    if p["feed_width_mm"] > width:
        raise ValueError("Edge feed must not be wider than the patch")
    return {"patch_width_mm": width, "patch_length_mm": length,
            "effective_permittivity": effective, "fringing_extension_mm": extension}


def _ref(name):
    return {"parameterId": name}


def _scalar(value, unit="1"):
    return {"representation": "scalar", "value": value, "unit": unit}


def build_rectangular_patch(request: Mapping[str, Any] | None = None) -> dict[str, Any]:
    p = normalize_request(request)
    sized = _sizing(p)
    width, length = sized["patch_width_mm"], sized["patch_length_mm"]
    h, t, feed, margin, air = (p[k] for k in ("substrate_thickness_mm", "metal_thickness_mm", "feed_length_mm", "ground_margin_mm", "air_padding_mm"))
    ground_width, ground_length = width + 2 * margin, length + feed + 2 * margin
    values = {**p, **sized, "ground_width_mm": ground_width, "ground_length_mm": ground_length,
              "ground_center_y_mm": -feed / 2, "feed_cut_y_mm": -length / 2 - feed,
              "renormalize": 1., "deembed": 0., "drive_power_w": 1., "phase_deg": 0.,
              "sweep_points": float(round((p["sweep_stop_ghz"] - p["sweep_start_ghz"]) / p["sweep_step_ghz"]) + 1)}
    parameters = []
    for name, value in values.items():
        dimension = ("length" if name.endswith("_mm") else "frequency" if name.endswith("_ghz") else
                     "conductivity" if name.endswith("_s_m") else "impedance" if name.endswith("_ohm") else
                     "power" if name.endswith("_w") else "angle" if name.endswith("_deg") else "dimensionless")
        row = {"id": name, "dimension": dimension, "value": value}
        if name == "fringing_extension_mm":
            row["description"] = "Approximate transmission-line/fringing seed; not a solved resonance or matched antenna."
        parameters.append(row)
    geometry = []
    def translated(center):
        return {"kind": "translate", "vector": list(center), "unit": "mm", "basis": "project"}
    def box(name, material, size, center):
        geometry.append({"id": name, "kind": "primitive", "definition": {"primitive": "box", "size": list(size), "unit": "mm"},
                         "materialId": material, "transforms": [translated(center)]})
    box("ground", "MetalMaterial", [ground_width, ground_length, t], [0., -feed / 2, -t / 2])
    box("substrate", "SubstrateMaterial", [ground_width, ground_length, h], [0., -feed / 2, h / 2])
    box("patch", "MetalMaterial", [width, length, t], [0., 0., h + t / 2])
    box("feed", "MetalMaterial", [p["feed_width_mm"], feed, t], [0., -length / 2 - feed / 2, h + t / 2])
    box("AirDomain", "Air", [ground_width + 2 * air, ground_length + 2 * air, h + 2 * t + 2 * air], [0., -feed / 2, h / 2])
    geometry.append({"id": "P1Sheet", "kind": "primitive", "definition": {"primitive": "sheet", "size": [_ref("feed_width_mm"), _ref("substrate_thickness_mm")], "unit": "mm"},
                     "transforms": [{"kind": "rotate_axis_angle", "axis": [1., 0., 0.], "angle": 90., "unit": "deg", "basis": "project", "pivot": [0., 0., 0.], "pivotUnit": "mm"}, translated([0., values["feed_cut_y_mm"], h / 2])]})
    validity = {"minimum": _ref("sweep_start_ghz"), "maximum": _ref("sweep_stop_ghz"), "unit": "GHz"}
    def material(identity, name, kind, er, sigma, loss):
        return {"id": identity, "name": name, "kind": kind, "electromagnetic": {
            "relativePermittivity": _scalar(er), "relativePermeability": _scalar(1.),
            "conductivity": _scalar(sigma, "S/m"), "electricLossTangent": _scalar(loss),
            "frequencyValidity": deepcopy(validity)}}
    materials = [material("SubstrateMaterial", "User-declared homogeneous substrate", "dielectric", _ref("substrate_eps_r"), 0., _ref("substrate_loss_tangent")),
                 material("MetalMaterial", "User-declared finite-conductivity metal", "conductor", 1., _ref("metal_conductivity_s_m"), 0.),
                 material("Air", "Ideal vacuum exterior", "dielectric", 1., 0., 0.)]
    selections = [{"id": "AirFace" + axis.upper() + end.title(), "version": "1.0", "entityKind": "face", "entityDimension": 2,
                   "scope": "geometry", "ownerGeometryIds": ["AirDomain"], "expectedCardinality": 1,
                   "selector": {"kind": "axis_extremum", "axis": axis, "extremum": end, "coordinateFrame": "project", "tolerance": {"value": 1e-6, "unit": "mm"}}}
                  for axis in ("x", "y", "z") for end in ("minimum", "maximum")]
    excitation = {"id": "P1", "kind": "lumped_port", "sheetGeometryId": "P1Sheet",
                  "referenceImpedance": {"value": _ref("reference_impedance_ohm"), "unit": "ohm"},
                  "drivePower": {"value": _ref("drive_power_w"), "unit": "W"}, "phase": {"value": _ref("phase_deg"), "unit": "deg"},
                  "integrationLine": {"start": [0., _ref("feed_cut_y_mm"), 0.], "end": [0., _ref("feed_cut_y_mm"), _ref("substrate_thickness_mm")], "unit": "mm"}}
    common = {"kind": "frequency_domain_em", "geometryIds": ["substrate", "ground", "patch", "feed", "AirDomain", "P1Sheet"],
              "excitationIds": ["P1"], "boundaryIds": ["Radiation"], "monitorIds": [], "outputs": ["s_parameters"]}
    studies = [{**deepcopy(common), "id": "AdaptiveStudy", "frequencies": {"kind": "single", "value": _ref("frequency_ghz"), "unit": "GHz"},
                "mesh": {"maxElementSize": {"value": min(h, p["feed_width_mm"], length, width) / 3, "unit": "mm"}, "adaptivePasses": 12, "convergenceDelta": .01}},
               {**deepcopy(common), "id": "SweepStudy", "frequencies": {"kind": "linear", "start": _ref("sweep_start_ghz"), "stop": _ref("sweep_stop_ghz"), "points": int(values["sweep_points"]), "unit": "GHz"}}]
    return {"schema": {"name": "metaclaw.canonical_simulation", "version": "1.0"}, "id": MODEL_ID,
            "units": dict(UNITS), "coordinateSystem": "right_handed_z_up", "parameters": parameters,
            "materials": materials, "geometry": geometry, "selections": selections, "excitations": [excitation],
            "boundaries": [{"id": "Radiation", "kind": "radiation", "targetSelectionIds": [s["id"] for s in selections]}],
            "monitors": [], "studies": studies}


def _family_structure(model):
    result = deepcopy(dict(model))
    for key in ("parameters", "materials", "geometry", "selections", "excitations", "boundaries", "monitors", "studies"):
        result[key] = sorted(result.get(key, []), key=lambda row: row["id"])
    for row in result["studies"]:
        for key in ("geometryIds", "excitationIds", "boundaryIds", "monitorIds", "outputs"):
            row[key] = sorted(row[key])
    for row in result["boundaries"]:
        row["targetSelectionIds"] = sorted(row["targetSelectionIds"])
    return result


def _same_record(left, right):
    """Exact family semantics, allowing numeric spelling but never bool=1."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(_same_record(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same_record(a, b) for a, b in zip(left, right))
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isfinite(left) and math.isfinite(right) and left == right
    return type(left) is type(right) and left == right


def request_from_canonical(model: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(model, Mapping) or model.get("id") != MODEL_ID:
        raise ValueError("Canonical model is not the rectangular-patch family")
    rows = model.get("parameters")
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) or "id" not in row for row in rows):
        raise ValueError("Canonical patch parameter roster is invalid")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Canonical patch parameters contain duplicate IDs")
    values = {row["id"]: row.get("value") for row in rows}
    if not set(DEFAULTS) <= set(values):
        raise ValueError("Canonical patch request parameters are incomplete")
    request = normalize_request({name: values[name] for name in DEFAULTS})
    try:
        equal = _same_record(_family_structure(model), _family_structure(build_rectangular_patch(request)))
    except (KeyError, TypeError, ValueError):
        equal = False
    if not equal:
        raise ValueError("Canonical patch graph/material/port/study definitions differ from its parameters")
    return request


def _value(model, value):
    if isinstance(value, Mapping):
        if set(value) != {"parameterId"}:
            raise ValueError("Unsupported canonical scalar")
        rows = [row for row in model["parameters"] if row["id"] == value["parameterId"]]
        if len(rows) != 1:
            raise ValueError("Canonical scalar must resolve once")
        value = rows[0]["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Canonical scalar must be finite")
    return float(value)


def box_bounds(model, identity):
    node, = [g for g in model["geometry"] if g["id"] == identity]
    if node["kind"] != "primitive" or node["definition"]["primitive"] != "box" or len(node["transforms"]) != 1 or node["transforms"][0]["kind"] != "translate":
        raise ValueError("Patch body must be an axis-aligned translated canonical box")
    size = [_value(model, v) for v in node["definition"]["size"]]
    center = [_value(model, v) for v in node["transforms"][0]["vector"]]
    return [center[i] - size[i] / 2 for i in range(3)] + [center[i] + size[i] / 2 for i in range(3)]


def _material_facts(model, identity):
    item, = [m for m in model["materials"] if m["id"] == identity]
    em = item["electromagnetic"]
    return {"id": identity, "name": item["name"], **{out: _value(model, em[prop]["value"]) for prop, out in
            (("relativePermittivity", "eps_r_real"), ("relativePermeability", "mu_r"), ("conductivity", "conductivity_s_m"), ("electricLossTangent", "additional_loss_tangent"))}}


def describe_rectangular_patch(model: Mapping[str, Any]) -> dict[str, Any]:
    p = request_from_canonical(model)
    nodes = {g["id"]: g for g in model["geometry"]}
    solids = [{"name": role, "role": role, "material": nodes[role]["materialId"], "bounds_mm": box_bounds(model, role)}
              for role in ("substrate", "ground", "patch", "feed")]
    bounds = [min(s["bounds_mm"][i] for s in solids) for i in range(3)] + [max(s["bounds_mm"][i + 3] for s in solids) for i in range(3)]
    source, = model["excitations"]
    line = [[_value(model, v) for v in source["integrationLine"][key]] for key in ("start", "end")]
    sheet = nodes[source["sheetGeometryId"]]
    width, height = [_value(model, v) for v in sheet["definition"]["size"]]
    cx, cy, cz = [_value(model, v) for v in sheet["transforms"][1]["vector"]]
    vertices = [[cx - width / 2, cy, cz - height / 2], [cx + width / 2, cy, cz - height / 2],
                [cx + width / 2, cy, cz + height / 2], [cx - width / 2, cy, cz + height / 2]]
    def conductor_at(point):
        found = [s["name"] for s in solids if s["material"] == "MetalMaterial" and all(s["bounds_mm"][i] - 1e-12 <= point[i] <= s["bounds_mm"][i + 3] + 1e-12 for i in range(3))]
        if len(found) != 1:
            raise ValueError("Patch integration endpoint must bind one finite conductor")
        return found[0]
    values = {row["id"]: row["value"] for row in model["parameters"]}
    adaptive, = [s for s in model["studies"] if s["id"] == "AdaptiveStudy"]
    sweep, = [s for s in model["studies"] if s["id"] == "SweepStudy"]
    port = {"name": source["id"], "kind": "lumped_face", "plane": "ZX", "vertices_mm": vertices, "integration_line_mm": line,
            "signal": conductor_at(line[1]), "reference": conductor_at(line[0]),
            "reference_impedance_ohm": _value(model, source["referenceImpedance"]["value"]),
            "renormalize": values["renormalize"] == 1., "deembed": values["deembed"] == 1.,
            "power_w": _value(model, source["drivePower"]["value"]), "phase_deg": _value(model, source["phase"]["value"])}
    dimensions = {k: p[k] for k in ("substrate_thickness_mm", "metal_thickness_mm", "feed_length_mm", "feed_width_mm", "ground_margin_mm", "air_padding_mm")}
    dimensions.update(patch_width_mm=_value(model, nodes["patch"]["definition"]["size"][0]),
                      patch_length_mm=_value(model, nodes["patch"]["definition"]["size"][1]),
                      ground_width_mm=_value(model, nodes["ground"]["definition"]["size"][0]),
                      ground_length_mm=_value(model, nodes["ground"]["definition"]["size"][1]))
    return {"geometry": {"kind": "printed_patch", "units": "mm", "bounds_mm": bounds, "solids": solids,
                         "air_region": {"name": "AirDomain", "bounds_mm": box_bounds(model, "AirDomain")}, "port": port},
            "materials": {"substrate": _material_facts(model, "SubstrateMaterial"), "metal": _material_facts(model, "MetalMaterial"), "air": _material_facts(model, "Air")},
            "dimensions": dimensions,
            "initializer": {"method": "transmission_line_fringing_seed", "effective_permittivity": values["effective_permittivity"],
                            "fringing_extension_mm": values["fringing_extension_mm"], "approximation": "Analytical initial dimensions; resonance and matching unvalidated.",
                            "assumptions": list(ASSUMPTIONS), "qualified": False},
            "study": {"solution_type": "DrivenModal", "adaptive_frequency_ghz": _value(model, adaptive["frequencies"]["value"]),
                      "sweep_start_ghz": _value(model, sweep["frequencies"]["start"]), "sweep_stop_ghz": _value(model, sweep["frequencies"]["stop"]),
                      "sweep_step_ghz": p["sweep_step_ghz"], "sweep_points": sweep["frequencies"]["points"],
                      "sweep_kind": "Discrete", "boundary": "radiation", "port_type": "single_lumped_port", "reference_impedance_ohm": port["reference_impedance_ohm"]},
            "setup_state": "unsolved_analytical_seed", "requested_modes_per_port": 1}
