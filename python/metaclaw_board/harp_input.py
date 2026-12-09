"""Process-free translation to HARP layout-EM request and result shapes."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from .harp_cost import CELL_STEPS_PER_S_AT_16_THREADS, device_ordinal


MAX_NATIVE_FREQUENCIES = 32
BOARD_INPUT_SCHEMA = "metahz.layout-em-input/2"
STACK_INPUT_SCHEMA = "metahz.layout-em-input/4"

# What a plan reports beside its request (HARP-040): the geometry the region preparation changed
# or found before the native input was written. Rows keep the solver frame of layers_ortho.json.
PLAN_DIAGNOSTICS_SCHEMA = "metaclaw.board-harp-plan-diagnostics/1"
INPUT_SCHEMAS = (BOARD_INPUT_SCHEMA, STACK_INPUT_SCHEMA)
# Bounds of a caller's region margin: below the lower one the solve region holds no reference
# copper beside the trace; the upper one is a typing guard, not a board limit.
REGION_MARGIN_MM = (0.05, 50.0)
_DIAGNOSTIC_ROWS = ("port_displacements", "barrel_displacements", "dropped_slivers", "reference_openings")


def plan_diagnostics(layers, schema):
    """The net diagnostics of one prepared region as plain data; nothing is recomputed here."""
    require(schema in INPUT_SCHEMAS, f"Unsupported HARP layout input schema {schema!r}")
    require(layers.get("input_schema", BOARD_INPUT_SCHEMA) == schema,
            "Prepared region was rastered for a different HARP input schema")
    margin = layers.get("margin")
    require(isinstance(margin, (int, float)) and not isinstance(margin, bool) and math.isfinite(margin)
            and margin > 0, "Prepared region has no positive margin")
    out = {"schema": PLAN_DIAGNOSTICS_SCHEMA, "units": "mm", "frame": "solver", "net": layers.get("net"),
           "input_schema": schema, "region_margin_mm": float(margin)}
    for key in _DIAGNOSTIC_ROWS:
        rows = layers.get(key, [])
        require(isinstance(rows, list) and all(isinstance(row, dict) for row in rows),
                f"Prepared region {key} must be a list of objects")
        out[key] = rows
    raster = layers.get("ortho_raster", {})
    out["raster"] = {"merge_below_mm": raster.get("merge_below_mm"),
                     "authored_line_displacements": len(raster.get("authored_line_displacements", []))}
    for key in ("reference_covers_extent", "reference_trace_coverage", "reference_extent_coverage"):
        out[key] = layers.get(key, {})
    return out


def native_identity(schema):
    """The leading fields of every native layout-EM input (/2 and /4).

    The project id and revision are part of every native request the recorded
    references were made with, so they stay fixed; this is their one source line.
    """
    return {
        "schema": schema, "project_id": "board-kit", "project_revision": 0,
    }


KIT_SETTINGS = ("dielectric_loss", "solve_band_hz", "merge_below_mm", "cell_steps_per_s_at_16_threads",
                "cell_steps_per_s_cuda", "decay_window_factor")

def throughput(settings):
    """The measured 16-thread cell-step rate the cost estimate scales from."""
    return settings.get("cell_steps_per_s_at_16_threads", CELL_STEPS_PER_S_AT_16_THREADS)

class BridgeError(ValueError):
    """An input, native execution, or result was refused."""

def require(condition, message):
    if not condition:
        raise BridgeError(message)

def finite(value, name, low, high):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and low <= value <= high,
            f"{name} must be finite and in [{low}, {high}]")
    return float(value)

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def geometry(polygons, name):
    parts = []
    for rings in polygons:
        require(bool(rings), f"{name}: polygon has no exterior")
        coords = np.asarray([p for ring in rings for p in ring], dtype=float)
        require(coords.ndim == 2 and coords.shape[1] == 2 and np.isfinite(coords).all(),
                f"{name}: finite 2D coordinates required")
        require(np.abs(coords).max() <= 1000, f"{name}: coordinates exceed native range")
        poly = Polygon(rings[0], rings[1:])
        require(poly.is_valid and poly.area > 0, f"{name}: invalid polygon")
        parts.append(poly)
    return unary_union(parts)

def polygon_points(poly):
    require(not poly.interiors, "HARP layout polygons cannot contain holes")
    points = list(poly.exterior.coords)[:-1]
    # Remove only exactly collinear vertices, preserving the authored boundary.
    points = [p for i, p in enumerate(points)
              if not (points[i - 1][0] == p[0] == points[(i + 1) % len(points)][0]
                      or points[i - 1][1] == p[1] == points[(i + 1) % len(points)][1])]
    require(4 <= len(points) <= 64, "HARP layout polygon needs 4..64 vertices")
    require(all((a[0] == b[0]) != (a[1] == b[1])
                for a, b in zip(points, points[1:] + points[:1])),
            "HARP layout requires nonzero orthogonal polygon edges")
    return points

def frequency_plan(job, band=None):
    """Native frequencies: the shared solve band when it covers the request, else the request.

    One shared band per route lets every request inside it (viewer, gate, tests)
    reuse a single cached native solve per region; the adapter interpolates.
    """
    plan = job["frequency"]
    low = finite(plan["f_min"], "f_min", 1e6, 100e9)
    high = finite(plan["f_max"], "f_max", low, 100e9)
    count = plan["n_points"]
    require(type(count) is int and count >= 1, "Frequency count must be a positive integer")
    require(count == 1 or high > low, "Multiple frequencies must be strictly increasing")
    require(count != 1 or high == low, "One frequency cannot cover a nonzero band")
    if band is not None:
        require(isinstance(band, (list, tuple)) and len(band) == 2, "solve_band_hz must be [f_min, f_max]")
        band_low = finite(band[0], "solve_band_hz f_min", 1e6, 100e9)
        band_high = finite(band[1], "solve_band_hz f_max", band_low, 100e9)
        require(band_high > band_low, "solve_band_hz must span a nonzero band")
        if band_low <= low and high <= band_high:
            return np.linspace(band_low, band_high, MAX_NATIVE_FREQUENCIES), True
    return np.linspace(low, high, min(count, MAX_NATIVE_FREQUENCIES)), False

def rings(poly):
    """Serialize the /2 orthogonal rings without a duplicate closing vertex."""
    out = []
    for ring in [poly.exterior, *poly.interiors]:
        points = list(ring.coords)[:-1]
        points = [p for i, p in enumerate(points)
                  if not (points[i - 1][0] == p[0] == points[(i + 1) % len(points)][0]
                          or points[i - 1][1] == p[1] == points[(i + 1) % len(points)][1])]
        require(4 <= len(points) <= 1024, "HARP /2 ring needs 4..1024 vertices")
        require(all((a[0] == b[0]) != (a[1] == b[1])
                    for a, b in zip(points, points[1:] + points[:1])),
                "HARP layout requires nonzero orthogonal polygon edges")
        out.append(points)
    require(len(out) <= 65, "HARP /2 allows at most 64 holes per polygon")
    return out

def native_settings(settings, frequencies):
    factor = finite(settings.get("decay_window_factor", 2.5), "decay_window_factor", 1, 100)
    settings = {key: value for key, value in settings.items() if key not in KIT_SETTINGS}
    device = settings.setdefault("device", "cpu")
    try:
        device_ordinal(device)
    except ValueError as exc:
        raise BridgeError(str(exc)) from exc
    # First recover the previous window, including its pulse/75% safeguard.
    # Extend only the time after the complete pulse, not the pulse itself.
    # The 0.6 ns CPU runs failed the native tail gate; 2.5x is a duration
    # choice, never a relaxation of that gate or a convergence guarantee.
    centre = (frequencies[0] + frequencies[-1]) / 2
    width = max(frequencies[-1] - frequencies[0], centre / 2)
    pulse_ns = 12 / (2 * math.pi * width) * 1e9
    previous_ns = max(finite(settings["duration_ns"], "duration_ns", 0.1, 100),
                      (pulse_ns + 0.3) / 0.75)
    settings["duration_ns"] = pulse_ns + factor * (previous_ns - pulse_ns)
    return settings

def _common_input(job, layers, warnings):
    """Validate the wrapper contract and retain raster-displacement evidence."""
    require(layers.get("units") == "mm" and layers.get("frame") == "solver",
            "Expected mm geometry in the solver frame")
    require(job.get("excite") == "all", "HARP bridge requires excite: all")
    require(job.get("boundary") == {"x": "open", "y": "open", "z_top": "open",
                                    "z_bottom": "open", "absorber": "pml"},
            "HARP layout supports open boundaries with PML only")
    warnings = warnings if warnings is not None else []
    for move in layers.get("port_displacements", []):
        warnings.append(f"Port {move['name']} moved {move['distance_mm']:.12g} mm on its original pad "
                        f"to the common raster; delta (x, y) = {move['delta_mm']} mm in solver frame")
    # Recorded by the region preparation (solvers/harp.py, HARP-040): via barrels moved to the common
    # raster and floating slivers too narrow for any raster cell. Both change the solved geometry.
    barrels = [move for move in layers.get("barrel_displacements", []) if isinstance(move, dict)]
    if barrels:
        largest = max(float(move["distance_mm"]) for move in barrels)
        nets = ", ".join(sorted({str(move["net"]) for move in barrels}))
        warnings.append(f"Common raster moved {len(barrels)} via barrel{'s' if len(barrels) != 1 else ''} "
                        f"of net{'s' if ',' in nets else ''} {nets} by at most {largest:.12g} mm in solver frame")
    slivers = [row for row in layers.get("dropped_slivers", []) if isinstance(row, dict)]
    if slivers:
        area = sum(float(row["area_mm2"]) for row in slivers)
        where = ", ".join(sorted({f"{row['net']} on {row['layer']}" for row in slivers}))
        warnings.append(f"Dropped {len(slivers)} floating copper sliver{'s' if len(slivers) != 1 else ''} "
                        f"({area:.6g} mm^2 in total; {where}) too narrow for the minimum raster interval; "
                        "they touch no via post or port aperture")
    raster = layers.get("ortho_raster", {})
    shifts = raster.get("authored_line_displacements", [])
    if shifts:
        largest = max(abs(s["to_mm"] - s["from_mm"]) for s in shifts)
        below = raster.get("merge_below_mm")
        closer = f" closer than {below:g} mm to a kept line" if below else ""
        islands = "the other copper islands" if slivers else "copper islands"
        warnings.append(f"Common raster coalesced {len(shifts)} authored coordinates{closer} "
                        f"by at most {largest:.12g} mm; "
                        f"{islands}, holes and same-layer net separation retained")
    if raster.get("merge_fallback_from_mm") is not None:
        warnings.append(f"Merging authored lines closer than {raster['merge_fallback_from_mm']:g} mm changed "
                        f"copper topology; merged only those closer than {raster['merge_below_mm']:g} mm")


def _native_sweep(job, settings, warnings):
    band = settings.get("solve_band_hz")
    frequencies, shared = frequency_plan(job, band)
    plan = job["frequency"]
    if not np.array_equal(frequencies, np.linspace(plan["f_min"], plan["f_max"], plan["n_points"])):
        where = f"the shared band {band[0]:g}..{band[1]:g} Hz" if shared else "the requested band"
        warnings.append(f"HARP solved {len(frequencies)} frequency points spanning {where}; "
                        "the adapter interpolates to the requested points")
    if band is not None and not shared:
        warnings.append(f"Requested band lies outside solve_band_hz {band[0]:g}..{band[1]:g} Hz; solved the requested band")
    resolved_settings = native_settings(settings, frequencies)
    if resolved_settings["duration_ns"] > settings["duration_ns"]:
        warnings.append(f"Raised HARP duration to {resolved_settings['duration_ns']:.6g} ns to include the source pulse and decay window")
    return frequencies, resolved_settings


def _v4_stackup(rows, loss_mode, warnings):
    """Collapse finite-thickness copper onto the adjacent /4 dielectric planes."""
    require(isinstance(rows, list), "HARP /4 stack must be a list")
    copper = []
    dielectrics = []
    for row in rows:
        require(isinstance(row, dict), "HARP /4 stack rows must be objects")
        if row.get("kind") == "copper":
            require(isinstance(row.get("name"), str) and row["name"],
                    "HARP /4 copper layers require a name")
            copper.append({**row,
                           "z0": finite(row.get("z0"), f"{row['name']} z0", -1000, 1000),
                           "z1": finite(row.get("z1"), f"{row['name']} z1", -1000, 1000)})
        elif row.get("kind") == "dielectric":
            name = row.get("name", "dielectric")
            dielectrics.append({**row,
                                "z0": finite(row.get("z0"), f"{name} z0", -1000, 1000),
                                "z1": finite(row.get("z1"), f"{name} z1", -1000, 1000)})
        else:
            raise BridgeError("HARP /4 stack rows must be copper or dielectric")
    require(len(copper) >= 2 and dielectrics, "HARP /4 requires at least two copper layers and one dielectric")
    require(len({row["name"] for row in copper}) == len(copper), "HARP /4 copper layer names must be unique")
    dielectrics.sort(key=lambda row: row["z0"])

    def touching(face, z, description):
        matches = [row for row in copper
                   if math.isclose(row[face], z, abs_tol=1e-9, rel_tol=0)]
        require(len(matches) == 1, f"HARP /4 {description} must touch exactly one copper layer")
        return matches[0]

    native = []
    ordered = []
    source = {}
    previous = None
    for index, dielectric in enumerate(dielectrics):
        require(dielectric["z1"] > dielectric["z0"], "HARP /4 dielectric thickness must be positive")
        below = touching("z1", dielectric["z0"], "dielectric lower face")
        above = touching("z0", dielectric["z1"], "dielectric upper face")
        require(below["name"] != above["name"], "HARP /4 dielectric must separate distinct copper layers")
        if index == 0:
            native.append({"kind": "copper", "id": below["name"]})
            ordered.append(below["name"])
            source[below["name"]] = below
        else:
            require(previous == below["name"],
                    "HARP /4 stack must alternate contiguous copper and dielectric layers")
        loss = finite(dielectric.get("tan_d"), "loss tangent", 0, 0.2)
        if loss_mode == "lossless" and loss:
            warnings.append(f"Lossless HARP dielectric: dropped loss tangent {loss:g} from {dielectric.get('name', 'dielectric')}")
            loss = 0.0
        native.append({"kind": "dielectric",
                       "thickness_mm": dielectric["z1"] - dielectric["z0"],
                       "epsilon_r": finite(dielectric.get("eps_r"), "epsilon_r", 1, 30),
                       "loss_tangent": loss})
        native.append({"kind": "copper", "id": above["name"]})
        ordered.append(above["name"])
        source[above["name"]] = above
        previous = above["name"]
    require(set(ordered) == {row["name"] for row in copper},
            "HARP /4 stack contains copper outside the alternating dielectric stack")
    return native, ordered, source


def build_v4(job, layers, ports, settings, warnings=None):
    """Build a native multilayer ``metahz.layout-em-input/4`` request."""
    warnings = warnings if warnings is not None else []
    _common_input(job, layers, warnings)
    require(len(ports) == 2, "HARP layout requires exactly two 50-ohm ports")
    require(all(p.get("z0") == 50 for p in ports), "HARP layout requires two 50-ohm ports")
    net = job["net"]
    require(layers.get("net") == net and all(p.get("net") == net for p in ports), "Job net mismatch")
    mode = settings.get("dielectric_loss", "lossless")
    require(mode in ("lossless", "per_frequency"), "dielectric_loss must be lossless or per_frequency")
    stackup, layer_order, stack_source = _v4_stackup(layers.get("stack"), mode, warnings)
    layer_index = {name: index for index, name in enumerate(layer_order)}
    copper = layers.get("copper")
    require(isinstance(copper, dict), "HARP /4 copper layers are required")
    require(set(copper) <= set(layer_order), "HARP /4 copper artwork names a layer outside the stack")
    extent = geometry(layers["extent"], "extent")
    require(not extent.is_empty, "Empty job extent")
    rectangle = box(*extent.bounds)
    if not extent.equals(rectangle):
        warnings.append("HARP uses the extent's bounding rectangle for its multilayer dielectric stack; copper outlines and holes are retained")

    polygons = []
    owners = []
    metal_by_layer = {}
    for layer in layer_order:
        by_net = copper.get(layer, {})
        require(isinstance(by_net, dict), f"HARP /4 copper for {layer} must be grouped by net")
        layer_metal = []
        for copper_net, source_polygons in by_net.items():
            artwork = geometry(source_polygons, f"{layer} copper")
            if artwork.is_empty:
                continue
            require(rectangle.covers(artwork), "Copper extends outside the substrate bounds")
            parts = list(artwork.geoms) if artwork.geom_type == "MultiPolygon" else [artwork]
            for part in parts:
                require(part.geom_type == "Polygon", f"{layer} copper must contain polygons only")
                boundaries = rings(part)
                identifier = f"L{layer_index[layer]}_{len(polygons)}"
                polygons.append({"id": identifier, "layer_id": layer,
                                 "points_mm": boundaries[0], "holes_mm": boundaries[1:]})
                owners.append((layer, copper_net, identifier, part))
                layer_metal.append(part)
        metal_by_layer[layer] = unary_union(layer_metal)
    require(1 <= len(polygons) <= 256, "HARP /4 supports 1..256 polygons")

    native_ports = []
    for index, port in enumerate(ports):
        signal = port.get("layer")
        reference = port.get("ref_layer")
        require(signal in layer_index and reference in layer_index and signal != reference,
                f"Port {port.get('name', index + 1)} requires distinct copper layers from the /4 stack")
        signal_row, reference_row = stack_source[signal], stack_source[reference]
        if layer_index[signal] > layer_index[reference]:
            expected_signal, expected_reference = signal_row["z0"], reference_row["z1"]
        else:
            expected_signal, expected_reference = signal_row["z1"], reference_row["z0"]
        require(math.isclose(finite(port.get("z_signal"), "z_signal", -1000, 1000), expected_signal,
                             abs_tol=1e-9, rel_tol=0)
                and math.isclose(finite(port.get("z_reference"), "z_reference", -1000, 1000), expected_reference,
                                 abs_tol=1e-9, rel_tol=0),
                f"Port {port.get('name', index + 1)} heights do not match its /4 copper faces")
        x = finite(port.get("x"), "port x", -1000, 1000)
        y = finite(port.get("y"), "port y", -1000, 1000)
        width = finite(port.get("width"), "port width", 0.05, 100)
        axis = port.get("axis", "x")
        require(axis in ("x", "y"), "Port axis must be x or y")
        aperture = (LineString([(x, y - width / 2), (x, y + width / 2)]) if axis == "x"
                    else LineString([(x - width / 2, y), (x + width / 2, y)]))
        matches = [identifier for owner_layer, owner_net, identifier, part in owners
                   if owner_layer == signal and owner_net == net and part.covers(aperture)]
        require(len(matches) == 1,
                f"Port {port.get('name', index + 1)} aperture must lie fully on one selected-net polygon")
        reference_metal = metal_by_layer.get(reference)
        require(reference_metal is not None and not reference_metal.is_empty
                and reference_metal.covers(aperture),
                f"Port {port.get('name', index + 1)} has no reference copper beneath its aperture")
        native_ports.append({"id": f"P{index + 1}", "kind": "pad", "polygon_id": matches[0],
                             "at_mm": [x, y], "width_mm": width, "axis": axis,
                             "layer_id": signal, "reference_layer_id": reference,
                             "reference_ohms": 50.0})

    barrels = []
    for source in layers.get("barrels", []):
        require(isinstance(source, dict) and {"net", "x", "y", "drill", "layers"} <= source.keys(),
                "Barrels require net, x, y, drill and layers")
        barrel_layers = source["layers"]
        require(isinstance(barrel_layers, (list, tuple)) and len(barrel_layers) >= 2
                and set(barrel_layers) <= set(layer_order),
                "A /4 barrel must span at least two known copper layers")
        ordered_indices = sorted({layer_index[name] for name in barrel_layers})
        from_layer, to_layer = layer_order[ordered_indices[0]], layer_order[ordered_indices[-1]]
        require(from_layer != to_layer, "A /4 barrel requires distinct endpoint layers")
        x = finite(source["x"], "barrel x", -1000, 1000)
        y = finite(source["y"], "barrel y", -1000, 1000)
        size = finite(source["drill"], "barrel drill", 0.01, 100)
        footprint = box(x - size / 2, y - size / 2, x + size / 2, y + size / 2)
        require(rectangle.covers(footprint), "Barrel extends outside the substrate bounds")
        for endpoint in (from_layer, to_layer):
            endpoint_metal = geometry(copper.get(endpoint, {}).get(source["net"], []),
                                      f"{endpoint} barrel contact")
            require(not endpoint_metal.is_empty and endpoint_metal.covers(footprint),
                    f"Barrel does not land fully on {endpoint} net {source['net']}")
        barrels.append({"id": f"V{len(barrels) + 1}", "at_mm": [x, y], "size_mm": size,
                        "from_layer": from_layer, "to_layer": to_layer})
    require(len(barrels) <= 256, "HARP /4 allows at most 256 barrels")
    if barrels:
        warnings.append("Via barrels are ideal square solid PEC posts of the recorded drill width; hollow plating is not modeled")

    frequencies, resolved_settings = _native_sweep(job, settings, warnings)
    xmin, ymin, xmax, ymax = extent.bounds
    return {"schema": "metaclaw.layout-em-request/1", "input": {
        **native_identity(STACK_INPUT_SCHEMA),
        "conductor_model": "pec", "polygons": polygons, "stackup": stackup,
        "bounds_mm": [xmin, xmax, ymin, ymax], "ports": native_ports, "barrels": barrels,
        "frequencies_hz": frequencies.tolist(), "settings": resolved_settings}}


def map_job(job, layers, ports, settings, warnings=None, *, schema=BOARD_INPUT_SCHEMA):
    """Map geometry without alteration, retaining /2 as the default contract."""
    require(schema in (BOARD_INPUT_SCHEMA, STACK_INPUT_SCHEMA),
            f"Unsupported HARP layout input schema {schema!r}")
    if schema == STACK_INPUT_SCHEMA:
        return build_v4(job, layers, ports, settings, warnings)
    warnings = warnings if warnings is not None else []
    _common_input(job, layers, warnings)
    require(len(ports) == 2, "HARP layout requires exactly two 50-ohm ports")
    require(all(p.get("z0") == 50 for p in ports), "HARP layout requires two 50-ohm ports")
    signal = {p["layer"] for p in ports}
    reference = {p["ref_layer"] for p in ports}
    require(len(signal) == len(reference) == 1 and None not in reference and signal != reference,
            "HARP layout requires one signal layer and one reference layer")
    signal, reference = next(iter(signal)), next(iter(reference))
    net = job["net"]
    copper = layers["copper"]
    require(layers["net"] == net and all(p["net"] == net for p in ports), "Job net mismatch")
    require(all(layer == signal for layer, nets in copper.items() if net in nets),
            "HARP /2 supports one signal layer; the selected net changes layers")
    extent = geometry(layers["extent"], "extent")
    require(not extent.is_empty, "Empty job extent")
    refs = layers.get("reference_nets", [])
    require(bool(refs) and reference in copper and signal in copper,
            "Signal and reference copper are required")
    require(set(copper[reference]) <= set(refs), "Unexpected reference-layer copper")
    require(set(copper[signal]) <= {net, *refs}, "Unexpected signal-layer copper")
    ground = unary_union([geometry(p, "reference copper") for p in copper[reference].values()])
    require(not ground.is_empty, "Reference layer has no copper")
    zs = finite(ports[0]["z_signal"], "z_signal", -1000, 1000)
    zr = finite(ports[0]["z_reference"], "z_reference", -1000, 1000)
    height = finite(zs - zr, "signal height above reference", 0.05, 20)
    require(all(p["z_signal"] == zs and p["z_reference"] == zr for p in ports),
            "All ports must use the same signal and reference heights")
    stack = layers["stack"]
    heights = {s["name"]: s for s in stack if s["kind"] == "copper"}
    for layer in sorted(set(copper) - {signal, reference}):
        covered = layers.get("reference_covers_extent", {}).get(reference, ground.covers(extent))
        trace_cover = layers.get("reference_trace_coverage", {}).get(reference)
        if trace_cover is None:
            trace = geometry(copper[signal][net], "selected trace")
            trace_cover = ground.intersection(trace).area / trace.area
        missing_trace = max(0.0, min(1.0, 1 - trace_cover))
        if missing_trace < 1e-12:  # area arithmetic on otherwise coincident boundaries
            missing_trace = 0.0
        extent_cover = layers.get("reference_extent_coverage", {}).get(reference, ground.intersection(extent).area / extent.area)
        require(layer in heights and heights[layer]["z1"] <= zr and covered,
                f"Cannot drop {layer}: extra copper must be below a reference covering the region; "
                f"{missing_trace:.6g} ({100 * missing_trace:.3f}%) of the selected trace area "
                f"lacks reference copper on {reference}; reference covers {100 * extent_cover:.3f}% of the region")
        warnings.append(f"Dropped copper layer {layer} below {reference}; reference copper covers the region")
    dielectrics = [s for s in stack if s["kind"] == "dielectric"
                   and s["z1"] > zr and s["z0"] < zs]
    require(len(dielectrics) == 1, "HARP layout supports exactly one homogeneous dielectric slab")
    dielectric = dielectrics[0]
    require(math.isclose(dielectric["z0"], zr, abs_tol=1e-9, rel_tol=0)
            and math.isclose(dielectric["z1"], zs, abs_tol=1e-9, rel_tol=0),
            "Dielectric slab must fill the signal-to-reference gap")
    for name, z, face in ((signal, zs, "z0"), (reference, zr, "z1")):
        layer = next((s for s in stack if s["name"] == name and s["kind"] == "copper"), None)
        require(layer is not None and math.isclose(layer[face], z, abs_tol=1e-9, rel_tol=0),
                f"Port height does not match {name} copper face")
    rectangle = box(*extent.bounds)
    polygons, owners = [], []
    for native_layer, by_net in (("signal", copper[signal]), ("ground", copper[reference])):
        for copper_net, source in by_net.items():
            artwork = geometry(source, f"{native_layer} copper")
            require(rectangle.covers(artwork), "Copper extends outside the substrate bounds")
            parts = list(artwork.geoms) if artwork.geom_type == "MultiPolygon" else [artwork]
            for part in parts:
                if part.is_empty:
                    continue
                boundaries = rings(part)
                identifier = f"{native_layer}_{len(polygons)}"
                polygons.append({"id": identifier, "layer": native_layer,
                                 "points_mm": boundaries[0], "holes_mm": boundaries[1:]})
                if native_layer == "signal" and copper_net == net:
                    owners.append((identifier, part))
    require(1 <= len(polygons) <= 256, "HARP /2 supports 1..256 polygons")
    native_ports = []
    for i, port in enumerate(ports):
        x = finite(port["x"], "port x", -1000, 1000)
        y = finite(port["y"], "port y", -1000, 1000)
        width = finite(port["width"], "port width", 0.05, 100)
        axis = port.get("axis", "x")
        require(axis in ("x", "y"), "Port axis must be x or y")
        aperture = (LineString([(x, y - width / 2), (x, y + width / 2)]) if axis == "x"
                    else LineString([(x - width / 2, y), (x + width / 2, y)]))
        matches = [identifier for identifier, part in owners if part.covers(aperture)]
        require(len(matches) == 1,
                f"Port {port['name']} aperture must lie fully on one selected-net polygon")
        require(ground.covers(aperture), f"Port {port['name']} has no reference copper beneath its aperture")
        native_ports.append({"id": f"P{i + 1}", "kind": "pad", "polygon_id": matches[0], "at_mm": [x, y],
                             "width_mm": width, "axis": axis, "reference_ohms": 50.0})
    vias = []
    for barrel in layers.get("barrels", []):
        require(isinstance(barrel, dict) and {"net", "x", "y", "drill", "layers"} <= barrel.keys(),
                "Reference barrels require net, x, y, drill and layers")
        require(barrel["net"] != net, "Selected net changes layers through a barrel; HARP /2 is planar only")
        require(barrel["net"] in refs and {signal, reference} <= set(barrel["layers"]),
                "A reference barrel must join the signal and reference layers")
        size = finite(barrel["drill"], "barrel drill", 0.01, 100)
        footprint = box(barrel["x"] - size / 2, barrel["y"] - size / 2,
                        barrel["x"] + size / 2, barrel["y"] + size / 2)
        for layer in (signal, reference):
            metal = geometry(copper[layer].get(barrel["net"], []), f"{layer} via contact")
            require(metal.covers(footprint), f"Reference barrel does not land fully on {layer} reference copper")
        vias.append({"id": f"via_{len(vias)}", "at_mm": [barrel["x"], barrel["y"]], "size_mm": size})
    require(len(vias) <= 256, "HARP /2 allows at most 256 reference vias")
    if vias:
        warnings.append("Reference barrels are ideal square solid PEC posts of the recorded drill width; hollow plating is not modeled")
    loss = finite(dielectric["tan_d"], "loss tangent", 0, 0.2)
    mode = settings.get("dielectric_loss", "lossless")
    require(mode in ("lossless", "per_frequency"), "dielectric_loss must be lossless or per_frequency")
    if mode == "lossless" and loss:
        warnings.append(f"Lossless HARP dielectric: dropped loss tangent {loss:g} from {dielectric['name']}")
        loss = 0.0
    if not extent.equals(rectangle):
        warnings.append("HARP uses the extent's bounding rectangle for its homogeneous dielectric slab; copper outlines and holes are retained")
    frequencies, resolved_settings = _native_sweep(job, settings, warnings)
    xmin, ymin, xmax, ymax = extent.bounds
    return {"schema": "metaclaw.layout-em-request/1", "input": {
        **native_identity(BOARD_INPUT_SCHEMA),
        "conductor_model": "pec", "polygons": polygons, "ports": native_ports, "vias": vias,
        "substrate": {"bounds_mm": [xmin, xmax, ymin, ymax], "thickness_mm": height,
                      "epsilon_r": finite(dielectric["eps_r"], "epsilon_r", 1, 30),
                      "loss_tangent": loss},
        "frequencies_hz": frequencies.tolist(), "settings": resolved_settings}}

def result_data(result, frequencies, *, unwrap_phase=False, include_group_delay=False):
    """Read admitted native samples and add display data without changing raw S.

    Source-input port records are preserved when present. Older native results
    without those records retain explicit positional identities (index 1, 2),
    without inventing source names or geometry.
    """
    from .s_parameters import display_components
    require(result.get("schema") == "metaclaw.layout-em-result/1"
            and result.get("status") == "completed", "HARP result schema/status mismatch")
    data = result["dataset"]
    require(data.get("schema") == "metahz.layout-em-dataset/2"
            and data.get("engine") == "harp_fdtd", "HARP dataset schema/engine mismatch")
    require(data.get("reference_ohms") == [50, 50], "HARP result reference impedance mismatch")
    require(data.get("wave_convention") == "power-rms:+jwt", "HARP result wave convention mismatch")
    require(data.get("frequencies_hz") == list(frequencies), "HARP result frequency plan mismatch")
    S = np.array([[[complex(z["re"], z["im"]) for z in row] for row in matrix]
                  for matrix in data["s"]])
    require(S.shape == (len(frequencies), 2, 2) and np.isfinite(S).all(),
            "HARP returned a nonfinite or incorrectly shaped S matrix")
    ports = data.get("ports", data.get("source_input", {}).get("ports"))
    if ports is None:
        ports = [{"index": 1}, {"index": 2}]
    display = display_components(frequencies, S, ports,
        unwrap_phase=unwrap_phase, include_group_delay=include_group_delay)
    return {**data, "ports": ports, "display": display}, S

def failed_checks(data):
    """Name each failed native measurement without changing its value or limit."""
    checks = data["convergence"]
    pairs = (("mesh_max_complex_s_delta", "mesh_limit"),
             ("time_window_max_complex_s_delta", "time_window_limit"),
             ("boundary_max_complex_s_delta", "boundary_limit"),
             ("field_energy_tail_ratio", "field_energy_tail_limit"),
             ("reciprocity_max_complex_s_delta", "reciprocity_limit"),
             ("incident_condition_max", "incident_condition_limit"))
    warnings = [f"HARP check failed: {value}={checks[value]:.12g}, limit={checks[limit]:.12g}"
                for value, limit in pairs if checks[value] > checks[limit]]
    passive = data["passivity"]
    if not passive["passed"]:
        warnings.append(f"HARP check failed: max_singular_value={passive['max_singular_value']:.12g}, "
                        f"limit={passive['limit']:.12g}")
    return warnings
