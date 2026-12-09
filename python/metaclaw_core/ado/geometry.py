"""Bounded planar construction, independent of solver preparation and inference.

This compiler constructs continuous rectangles with explicit physical units.
It deliberately does not equate preview pixels with Yee edges. Only a registered
solver adapter can confer discretized/simulation readiness.
"""
from __future__ import annotations

import ast
import copy
import html
import math
import re
from typing import Any

from .defaults import DEFAULTS

TRANSFORM = "cartesian_xyz_right_handed_theta_from_positive_z_phi_from_positive_x"
FABRICATION_FIELDS = ("minimum_metal_width_m", "minimum_gap_m", "minimum_protected_region_clearance_m")
IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,79}\Z")


def issue(code: str, path: str, reason: str, unit: str | None = None) -> dict:
    result = {"code": code, "path": path, "reason": reason}
    if unit:
        result["unit"] = unit
    return result


def closed(value: Any, required: set[str], optional: set[str], path: str) -> dict:
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - optional:
        raise ValueError(f"{path}: missing or unknown fields; required {sorted(required)}, optional {sorted(optional)}")
    return value


def number(value: Any, path: str, low: float = -1e6, high: float = 1e6) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{path}: finite number in [{low}, {high}] required")
    return float(value)


def ident(value: Any, path: str) -> str:
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError(f"{path}: bounded identifier required")
    return value


def bounded_list(value: Any, path: str, maximum: int) -> list:
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(f"{path}: list of at most {maximum} entries required")
    return value


def bounds(value: Any, path: str) -> tuple[float, float, float, float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{path}: [x, y, width, height] in metres required")
    x, y, w, h = (number(v, path, -1, 1) for v in value)
    if w <= 0 or h <= 0:
        raise ValueError(f"{path}: positive width and height required")
    return x, y, w, h


def expression(source: str, lookup, expected_dimension: int) -> float:
    """Evaluate arithmetic with length exponents, no eval/calls/indexing/powers."""
    if not isinstance(source, str) or len(source) > 256:
        raise ValueError("expression: bounded arithmetic string required")
    tree = ast.parse(source, mode="eval")
    if len(list(ast.walk(tree))) > 64:
        raise ValueError("expression: node limit exceeded")

    def visit(node, depth=0):
        if depth > 16:
            raise ValueError("expression: dependency depth exceeded")
        if isinstance(node, ast.Constant):
            return number(node.value, "expression constant"), 0
        if isinstance(node, ast.Name):
            return lookup(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value, dim = visit(node.operand, depth + 1)
            return (-value if isinstance(node.op, ast.USub) else value), dim
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, da = visit(node.left, depth + 1)
            b, db = visit(node.right, depth + 1)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if da != db:
                    raise ValueError("expression: incompatible dimensions")
                return number(a + b if isinstance(node.op, ast.Add) else a - b, "expression"), da
            if isinstance(node.op, ast.Mult):
                return number(a * b, "expression"), da + db
            if b == 0:
                raise ValueError("expression: division by zero")
            return number(a / b, "expression"), da - db
        raise ValueError("expression: unsupported syntax")

    value, dimension = visit(tree.body)
    if dimension != expected_dimension:
        raise ValueError("expression: wrong physical dimension")
    return number(value, "expression result")


def parameter_values(parameters: list, overrides: dict | None = None) -> tuple[dict, dict]:
    registry = {}
    for parameter in bounded_list(parameters, "parameters", 64):
        closed(parameter, {"id", "label", "description", "unit", "dtype", "initial_value", "lower_bound", "upper_bound", "group_id", "frozen"},
               {"dependent_expression", "allowed_values", "affected_geometry_ids", "source_of_bound"}, "parameter")
        key = ident(parameter["id"], "parameter.id")
        if not key.isidentifier() or key in registry:
            raise ValueError("parameter: duplicate/non-expression identifier")
        if parameter["unit"] not in {"m", "1"} or parameter["dtype"] not in {"continuous", "integer", "categorical"}:
            raise ValueError("parameter: unsupported unit or type")
        if type(parameter["frozen"]) is not bool:
            raise ValueError("parameter.frozen: boolean required")
        ident(parameter["group_id"], "parameter.group_id")
        for field in ("label", "description"):
            if not isinstance(parameter[field], str) or not 1 <= len(parameter[field]) <= 512:
                raise ValueError(f"parameter.{field}: meaningful bounded text required")
        registry[key] = parameter
    changes = overrides or {}
    if not isinstance(changes, dict) or changes.keys() - registry.keys():
        raise ValueError("parameters: unknown override")
    resolved, visiting = {}, set()

    def resolve(key):
        if key in resolved:
            return resolved[key], 1 if registry[key]["unit"] == "m" else 0
        if key not in registry or key in visiting or len(visiting) >= 16:
            raise ValueError("parameters: unknown dependency, cycle or depth limit")
        visiting.add(key)
        p = registry[key]
        if p["frozen"] and key in changes and changes[key] != p["initial_value"]:
            raise ValueError("parameters: frozen value changed")
        value = changes.get(key, p["initial_value"])
        if p.get("dependent_expression"):
            if key in changes:
                raise ValueError("parameters: dependent value cannot be overridden")
            value = expression(p["dependent_expression"], resolve, 1 if p["unit"] == "m" else 0)
        if p["dtype"] == "categorical":
            if p["unit"] != "1" or value not in bounded_list(p.get("allowed_values"), "allowed_values", 64):
                raise ValueError("parameters: invalid categorical value")
            # Categories are labels, never arithmetic inputs.
            if not isinstance(value, str):
                raise ValueError("parameters: categories must be strings")
        else:
            lo, hi = number(p["lower_bound"], key), number(p["upper_bound"], key)
            value = number(value, key, lo, hi)
            if p["dtype"] == "integer" and value != int(value):
                raise ValueError("parameters: integer required")
        visiting.remove(key)
        resolved[key] = value
        return value, 1 if p["unit"] == "m" else 0

    for key in sorted(registry):
        resolve(key)
    return resolved, registry


def validate_request(value: dict) -> dict:
    allowed = {"goal", "model", "material_configuration_id", "feed_configuration_id", "reference_plane", "coordinate_transform", "fabrication", "automatic_handoff_authorized", "duration_seconds", "candidates_per_review", "population_size"}
    closed(value, {"goal"}, allowed - {"goal"}, "request")
    result = copy.deepcopy(value)
    if not isinstance(result["goal"], str) or not 1 <= len(result["goal"].strip()) <= 8000:
        raise ValueError("goal: 1..8000 characters required")
    for field in ("model", "material_configuration_id", "feed_configuration_id", "reference_plane", "coordinate_transform"):
        result.setdefault(field, None)
        if result[field] is not None and (not isinstance(result[field], str) or not 1 <= len(result[field]) <= 256):
            raise ValueError(f"{field}: bounded text or null required")
    result.setdefault("automatic_handoff_authorized", False)
    if type(result["automatic_handoff_authorized"]) is not bool:
        raise ValueError("automatic_handoff_authorized: boolean required")
    result.setdefault("duration_seconds", DEFAULTS.total_active_seconds)
    number(result["duration_seconds"], "duration_seconds", DEFAULTS.minimum_active_seconds, DEFAULTS.maximum_active_seconds)
    result.setdefault("candidates_per_review", DEFAULTS.logical_batch_size)
    if type(result["candidates_per_review"]) is not int or not 1 <= result["candidates_per_review"] <= 1024:
        raise ValueError("candidates_per_review: integer 1..1024 required")
    result.setdefault("population_size", None)
    if result["population_size"] is not None and (type(result["population_size"]) is not int or result["population_size"] < result["candidates_per_review"] + DEFAULTS.elite_count):
        raise ValueError("population_size: integer at least candidates_per_review + 2, or null required")
    result.setdefault("fabrication", {**dict.fromkeys(FABRICATION_FIELDS), "forbidden_regions": None})
    fab = closed(result["fabrication"], set(FABRICATION_FIELDS) | {"forbidden_regions"}, set(), "fabrication")
    for field in FABRICATION_FIELDS:
        if fab[field] is not None:
            number(fab[field], "fabrication." + field, 1e-12, .05)
    if fab["forbidden_regions"] is not None:
        for region in bounded_list(fab["forbidden_regions"], "forbidden_regions", 64):
            bounds(region, "forbidden_region")
    return result


def eligible_configurations(library: list) -> list:
    """Trusted registry selection, not permission to turn raw materials into layers."""
    eligible = []
    for config in bounded_list(library, "configuration library", 1000):
        if not isinstance(config, dict) or config.get("approved") is not True:
            continue
        try:
            validate_configuration(config)
        except (ValueError, TypeError, KeyError):
            continue
        eligible.append(copy.deepcopy(config))
    return sorted(eligible, key=lambda x: x["id"])


def validate_configuration(config: dict, *, execution: bool = True) -> None:
    """Admit a deliberately narrow trusted single-plane library contract."""
    required = {"id", "label", "approved", "representation", "property_provenance", "frequency_validity_hz", "assembly_bounds_m", "feed_configuration_id", "reference_plane", "loss_model", "layers", "fixed_rectangles", "protected_regions", "editable_regions", "nets"}
    closed(config, required, {"notes"}, "registered configuration")
    notes = config.get("notes", [])
    if not (isinstance(notes, str) and len(notes) <= 8000 or isinstance(notes, list) and len(notes) <= 64 and all(isinstance(note, str) and len(note) <= 2000 for note in notes)):
        raise ValueError("configuration notes require bounded text or a text list")
    ident(config["id"], "configuration.id")
    ident(config["feed_configuration_id"], "feed_configuration_id")
    if config["approved"] is not True or config["representation"] != "planar_rectangles":
        raise ValueError("configuration is not approved for planar rectangles")
    for field in ("label", "property_provenance", "reference_plane"):
        if not isinstance(config[field], str) or not 1 <= len(config[field]) <= 2000:
            raise ValueError("configuration lacks physical provenance or reference plane")
    f = config["frequency_validity_hz"]
    if not isinstance(f, list) or len(f) != 2 or any(type(x) is not int or x <= 0 for x in f) or f[0] >= f[1]:
        raise ValueError("configuration frequency validity requires an ordered positive interval")
    if execution and (f[0] > 2400000000 or f[1] < 7125000000):
        raise ValueError("configuration frequency validity does not cover every band")
    assembly = config["assembly_bounds_m"]
    if not isinstance(assembly, list) or len(assembly) != 3:
        raise ValueError("assembly_bounds_m requires three SI dimensions")
    for dimension, limit in zip(assembly, (.05, .05, .005)):
        number(dimension, "assembly dimension", 1e-12, limit if execution else 10)
    loss = closed(config["loss_model"], {"conductor", "included", "omitted"}, set(), "loss_model")
    if loss["conductor"] != "PEC" or not isinstance(loss["included"], list) or not isinstance(loss["omitted"], list):
        raise ValueError("Only explicitly disclosed PEC conductor modeling is supported")
    layers = bounded_list(config["layers"], "layers", 1)
    if len(layers) != 1:
        raise ValueError("Only one registered planar conductive layer is supported")
    layer = closed(layers[0], {"id", "z_m", "thickness_m", "material_id", "relative_permittivity", "loss_tangent", "property_provenance"}, set(), "layer")
    ident(layer["id"], "layer.id")
    ident(layer["material_id"], "layer.material_id")
    z = number(layer["z_m"], "layer.z_m", 0, assembly[2])
    thickness = number(layer["thickness_m"], "layer.thickness_m", 1e-12, assembly[2])
    if z + thickness > assembly[2] or not isinstance(layer["property_provenance"], str) or not layer["property_provenance"]:
        raise ValueError("layer exceeds assembly or lacks provenance")
    number(layer["relative_permittivity"], "layer.relative_permittivity", 1e-12, 1e6)
    number(layer["loss_tangent"], "layer.loss_tangent", 0, 1e6)
    nets = bounded_list(config["nets"], "nets", 32)
    if len(nets) < 2 or len(set(nets)) != len(nets):
        raise ValueError("fixed signal and return nets must be declared separately")
    for net in nets:
        ident(net, "net")
    fixed = bounded_list(config["fixed_rectangles"], "fixed_rectangles", 128)
    if not fixed or any(not isinstance(r, dict) for r in fixed) or set(r.get("net_id") for r in fixed) != set(nets):
        raise ValueError("every fixed net requires an explicit physical structure")
    for r in fixed:
        closed(r, {"id", "layer_id", "net_id", "bounds_m"}, set(), "fixed rectangle")
        ident(r["id"], "fixed.id")
        if r["layer_id"] != layer["id"] or r["net_id"] not in nets:
            raise ValueError("fixed structure references unknown layer or net")
        x, y, w, h = bounds(r["bounds_m"], "fixed rectangle")
        if x < 0 or y < 0 or x + w > assembly[0] or y + h > assembly[1]:
            raise ValueError("fixed structure exceeds registered assembly envelope")
    for key in ("protected_regions", "editable_regions"):
        regions = bounded_list(config[key], key, 64)
        if not regions:
            raise ValueError("explicit protected feed/return and editable regions are required")
        for region in regions:
            closed(region, {"bounds_m"}, {"allowed_net_id"} if key == "protected_regions" else set(), key)
            x, y, w, h = bounds(region["bounds_m"], key)
            if x < 0 or y < 0 or x + w > assembly[0] or y + h > assembly[1]:
                raise ValueError("registered region exceeds the assembly envelope")
            if region.get("allowed_net_id") is not None and region["allowed_net_id"] not in nets:
                raise ValueError("protected-region contact refers to an unknown fixed net")


def physical_blockers(request: dict, library: list) -> tuple[list, dict | None]:
    blockers = []
    for field in FABRICATION_FIELDS:
        if request["fabrication"][field] is None:
            blockers.append(issue("SETUP_INCOMPLETE", "fabrication." + field, "An explicit per-job fabrication limit is required.", "m"))
    if request["fabrication"]["forbidden_regions"] is None:
        blockers.append(issue("SETUP_INCOMPLETE", "fabrication.forbidden_regions", "Supply a list; [] explicitly declares no additional forbidden regions.", "m"))
    selected = next((c for c in eligible_configurations(library) if c["id"] == request["material_configuration_id"]), None)
    if selected is None:
        blockers.append(issue("SETUP_INCOMPLETE", "material_configuration_id", "Select an approved registered layer/feed configuration; raw material records alone are insufficient."))
    for field in ("feed_configuration_id", "reference_plane"):
        if request[field] is None or selected and selected[field] != request[field]:
            blockers.append(issue("SETUP_INCOMPLETE", field, "The fixed feed and reference plane must match the approved configuration."))
    if request["coordinate_transform"] != TRANSFORM:
        blockers.append(issue("SETUP_INCOMPLETE", "coordinate_transform", "Declare the supported right-handed Cartesian/spherical transform explicitly."))
    if not request["model"]:
        blockers.append(issue("SETUP_INCOMPLETE", "model", "Select an installed local Ollama model."))
    return blockers, selected


def _distance(a, b):
    ax, ay, aw, ah = a["bounds_m"]
    bx, by, bw, bh = b["bounds_m"]
    return math.hypot(max(ax - bx - bw, bx - ax - aw, 0), max(ay - by - bh, by - ay - ah, 0))


def _connected(a, b):
    ax, ay, aw, ah = a["bounds_m"]
    bx, by, bw, bh = b["bounds_m"]
    overlap_x = min(ax + aw, bx + bw) - max(ax, bx)
    overlap_y = min(ay + ah, by + bh) - max(ay, by)
    return overlap_x >= 0 and overlap_y >= 0 and max(overlap_x, overlap_y) > 0


def _contact_width(a, b):
    """Conservative aperture for a contact between two axis-aligned rectangles."""
    ax, ay, aw, ah = a["bounds_m"]
    bx, by, bw, bh = b["bounds_m"]
    return max(min(ax + aw, bx + bw) - max(ax, bx),
               min(ay + ah, by + bh) - max(ay, by))


def compile_geometry(spec: dict, request: dict, library: list, overrides: dict | None = None) -> dict:
    closed(spec, {"schema_version", "units", "coordinate_transform", "material_configuration_id", "parameters", "primitives", "isolated_regions", "topology_regions", "hypothesis"}, set(), "geometry")
    if spec["schema_version"] != "ado.geometry.v1" or spec["units"] != "m" or spec["coordinate_transform"] != TRANSFORM:
        raise ValueError("geometry: unsupported version, units or transform")
    if not isinstance(spec["hypothesis"], str) or len(spec["hypothesis"]) > 2000:
        raise ValueError("geometry.hypothesis: bounded text required")
    blockers, config = physical_blockers(request, library)
    if spec["material_configuration_id"] != request["material_configuration_id"]:
        raise ValueError("geometry: background selection differs from request")
    values, registry = parameter_values(spec["parameters"], overrides)
    rectangles, ids = [], set()
    layers = {layer["id"]: layer for layer in config["layers"]} if config else {}
    for primitive in bounded_list(spec["primitives"], "primitives", 128):
        closed(primitive, {"id", "operation", "layer_id", "net_id", "x", "y", "width", "height"}, set(), "primitive")
        key = ident(primitive["id"], "primitive.id")
        if key in ids:
            raise ValueError("primitive: duplicate ID")
        ids.add(key)
        if primitive["operation"] != "rectangle":
            raise ValueError("EXTENSION_APPROVAL_REQUIRED: only registered planar rectangle construction is implemented")
        ident(primitive["net_id"], "net_id")
        if config and primitive["layer_id"] not in layers:
            raise ValueError("primitive: unknown registered layer")
        dimensions = []
        for field in ("x", "y", "width", "height"):
            value = primitive[field]
            if isinstance(value, str):
                def lookup(name):
                    if name not in values or isinstance(values[name], str):
                        raise ValueError("expression: unknown/nonnumeric parameter")
                    return values[name], 1 if registry[name]["unit"] == "m" else 0
                value = expression(value, lookup, 1)
            dimensions.append(number(value, field, -.05, .05))
        x, y, width, height = bounds(dimensions, key)
        if x < 0 or y < 0 or x + width > .05 or y + height > .05:
            raise ValueError("geometry: complete assembly exceeds 50 x 50 mm envelope")
        rectangles.append({"id": key, "layer_id": primitive["layer_id"], "net_id": primitive["net_id"], "bounds_m": [x, y, width, height], "fixed": False})
    if not rectangles:
        blockers.append(issue("SETUP_INCOMPLETE", "geometry.primitives", "At least one editable physical rectangle is required."))
    isolated = {}
    for region in bounded_list(spec["isolated_regions"], "isolated_regions", 32):
        closed(region, {"id", "net_id", "bounds_m", "max_components"}, set(), "isolated region")
        ident(region["id"], "isolated.id")
        net = ident(region["net_id"], "isolated.net_id")
        bounds(region["bounds_m"], "isolated.bounds_m")
        if type(region["max_components"]) is not int or not 1 <= region["max_components"] <= 32 or net in isolated:
            raise ValueError("isolated: duplicate net or invalid component count")
        isolated[net] = region
        if config and net in config["nets"]:
            raise ValueError("isolated regions cannot redefine fixed signal/return net connectivity")
    for region in bounded_list(spec["topology_regions"], "topology_regions", 32):
        closed(region, {"id", "bounds_m", "operators", "max_changed_fraction"}, set(), "topology region")
        ident(region["id"], "topology.id")
        bounds(region["bounds_m"], "topology.bounds_m")
        if not isinstance(region["operators"], list) or not region["operators"] or set(region["operators"]) - {"add_rectangle", "remove_rectangle"}:
            raise ValueError("topology: unsupported declared operation")
        number(region["max_changed_fraction"], "max_changed_fraction", 0, .01)
    if config:
        fixed = copy.deepcopy(config["fixed_rectangles"])
        for rectangle in fixed:
            bounds(rectangle["bounds_m"], "fixed bounds")
            rectangle["fixed"] = True
        all_rectangles = fixed + rectangles
        if len({r["id"] for r in all_rectangles}) != len(all_rectangles):
            raise ValueError("geometry: editable and fixed IDs collide")
        declared_nets = set(config.get("nets", [])) | isolated.keys()
        if any(r["net_id"] not in declared_nets for r in all_rectangles):
            raise ValueError("geometry: undeclared net or isolated element")
        width_limit = request["fabrication"]["minimum_metal_width_m"]
        gap = request["fabrication"]["minimum_gap_m"]
        clearance = request["fabrication"]["minimum_protected_region_clearance_m"]
        if width_limit is not None and any(min(r["bounds_m"][2:]) < width_limit for r in fixed):
            raise ValueError("geometry: a fixed metal structure violates the explicit fabrication width")
        for r in rectangles:
            x, y, w, h = r["bounds_m"]
            if not any(a <= x <= x + w <= a + c and b <= y <= y + h <= b + d
                       for a, b, c, d in (region["bounds_m"] for region in config["editable_regions"])):
                raise ValueError("geometry: editable metal escaped registered physical domain")
            if width_limit is not None and min(r["bounds_m"][2:]) < width_limit:
                raise ValueError("geometry: minimum metal width violated")
            regions = [{"bounds_m": b} for b in request["fabrication"]["forbidden_regions"] or []]
            regions += [p for p in config["protected_regions"] if p.get("allowed_net_id") != r["net_id"]]
            if any(_connected(r, p) or (clearance is not None and _distance(r, p) < clearance) for p in regions):
                raise ValueError("geometry: forbidden or protected feed/return clearance violated")
            if r["net_id"] in isolated:
                x, y, w, h = r["bounds_m"]
                a, b, c, d = isolated[r["net_id"]]["bounds_m"]
                if not a <= x <= x + w <= a + c or not b <= y <= y + h <= b + d:
                    raise ValueError("geometry: isolated metal escaped its declared region")
        for index, a in enumerate(all_rectangles):
            for b in all_rectangles[index + 1:]:
                if a["layer_id"] == b["layer_id"]:
                    separation = _distance(a, b)
                    if a["net_id"] != b["net_id"] and separation == 0:
                        raise ValueError("geometry: cross-net short")
                    if _connected(a, b) and width_limit is not None and _contact_width(a, b) + 1e-12 < width_limit:
                        raise ValueError("geometry: metal connection width violates the fabrication minimum")
                    if not _connected(a, b) and gap is not None and separation < gap:
                        raise ValueError("geometry: minimum gap violated between separate metal regions")
        for net in sorted(declared_nets):
            nodes = [r for r in all_rectangles if r["net_id"] == net]
            count = 0
            while nodes:
                count += 1
                stack = [nodes.pop()]
                while stack:
                    node = stack.pop()
                    adjacent = [r for r in nodes if r["layer_id"] == node["layer_id"] and _connected(node, r)]
                    stack.extend(adjacent)
                    nodes = [r for r in nodes if r not in adjacent]
            if count > isolated.get(net, {}).get("max_components", 1):
                raise ValueError("geometry: undeclared island or split net")
        rectangles = all_rectangles
    return {"schema_version": "ado.compiled-geometry.v1", "geometry": copy.deepcopy(spec), "parameter_values": values,
            "rectangles": rectangles, "blockers": blockers, "continuous_geometry_valid": not blockers,
            "solver_geometry_ready": False, "quantization": None,
            "limitations": ["Continuous planar rectangle checks only; no Yee-edge mapping or fabrication certification.",
                            "No unqualified general-geometry compiler may start PNGF search."]}


def preview_svg(compiled: dict) -> str:
    shapes = []
    for r in compiled["rectangles"]:
        x, y, w, h = (v * 1000 for v in r["bounds_m"])
        label = html.escape(r["id"], quote=True)
        colour = "#64748b" if r["fixed"] else "#d97706"
        shapes.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{colour}" stroke="#111827" stroke-width="0.08"><title>{label}</title></rect>')
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-2 -2 54 58" role="img" aria-label="ADO continuous geometry draft in millimetres"><rect width="50" height="50" fill="#f8fafc" stroke="#94a3b8" stroke-width="0.1"/>' + ''.join(shapes) + '<text x="0" y="53" font-size="1.5">50 × 50 mm envelope · unverified geometry draft</text></svg>'


def extension_proposal(capability: str) -> dict:
    return {"schema_version": "ado.extension.v1", "status": "EXTENSION_APPROVAL_REQUIRED", "missing_capability": capability,
            "execution_enabled": False, "blockers": [issue("BLOCKED_CAPABILITY", "extension.sandbox", "No qualified no-network/no-credentials process sandbox is registered. Approval alone cannot enable execution.")]}


def geometry_schema() -> dict:
    """One bounded native Ollama schema; application validation remains mandatory."""
    scalar = {"anyOf": [{"type": "number"}, {"type": "string"}]}
    parameter_properties = {k: {"type": "string"} for k in ("id", "label", "description", "group_id")}
    parameter_properties.update({"unit": {"enum": ["m", "1"]}, "dtype": {"const": "continuous"}, "initial_value": {"type": "number"}, "lower_bound": {"type": "number"}, "upper_bound": {"type": "number"}, "frozen": {"type": "boolean"}})
    primitive_properties = {k: {"type": "string"} for k in ("id", "layer_id", "net_id")}
    primitive_properties.update({"operation": {"const": "rectangle"}, **{k: scalar for k in ("x", "y", "width", "height")}})
    properties = {"schema_version": {"const": "ado.geometry.v1"}, "units": {"const": "m"}, "coordinate_transform": {"const": TRANSFORM},
                  "material_configuration_id": {"type": "string"}, "hypothesis": {"type": "string", "maxLength": 2000},
                  "parameters": {"type": "array", "minItems": 1, "maxItems": 64, "items": {"type": "object", "properties": parameter_properties, "required": list(parameter_properties), "additionalProperties": False}},
                  "primitives": {"type": "array", "minItems": 1, "maxItems": 128, "items": {"type": "object", "properties": primitive_properties, "required": list(primitive_properties), "additionalProperties": False}},
                  "isolated_regions": {"type": "array", "maxItems": 0}, "topology_regions": {"type": "array", "maxItems": 0}}
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
