"""Deterministic, process-free subdivision for the frozen HARP-044 route.

Coordinates remain in the input millimetre frame.  Planning does not execute
the field solver and does not establish convergence or physical validity.
"""
from __future__ import annotations

from copy import deepcopy
import math

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union


TOL = 1e-9
_INPUT_KEYS = {
    "schema", "project_id", "project_revision", "conductor_model", "polygons",
    "substrate", "ports", "frequencies_hz", "settings", "vias",
}
_SETTINGS_KEYS = {
    "max_cell_mm", "duration_ns", "air_padding_mm", "pml_cells", "cpu_threads",
    "max_wall_s", "memory_limit_mb", "parallel_runs", "device",
}


def _need(condition, sentence):
    if not condition:
        raise ValueError(sentence)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _keys(value, required, optional=()):
    return (isinstance(value, dict) and required <= value.keys()
            and value.keys() <= required | set(optional))


def _point(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(_number(x) and abs(x) <= 1000 for x in value))


def _identifier(value):
    return (isinstance(value, str) and 1 <= len(value) <= 100
            and all(c.isascii() and (c.isalnum() or c in "_.:-") for c in value))


def _shape(bounds):
    return box(bounds[0], bounds[2], bounds[1], bounds[3])


def _bounds(geometry):
    a, b, c, d = geometry.bounds
    return [a, c, b, d]


def _parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if not hasattr(geometry, "geoms"):
        return []
    return [p for g in geometry.geoms for p in _parts(g) if p.area > TOL * TOL]


def _sort_parts(geometry):
    return sorted(_parts(geometry), key=lambda p: (*p.bounds, p.area))


def _covered(outer, inner):
    return outer.buffer(TOL, join_style=2).covers(inner)


def _aperture(port):
    x, y = port["at_mm"]
    half = port["width_mm"] / 2
    return (LineString([(x, y - half), (x, y + half)]) if port["axis"] == "x"
            else LineString([(x - half, y), (x + half, y)]))


def _ring(points):
    _need(isinstance(points, list) and 4 <= len(points) <= 1024
          and all(_point(p) for p in points),
          "Each conductor ring needs 4 to 1024 finite two-dimensional vertices.")
    _need(all((a[0] == b[0]) != (a[1] == b[1])
              for a, b in zip(points, points[1:] + points[:1])),
          "Conductor rings must have nonzero orthogonal edges.")
    polygon = Polygon(points)
    _need(polygon.is_valid and polygon.area >= 5e-9,
          "Conductor rings must be simple and have positive area.")
    return polygon


def _validate(request):
    _need(_keys(request, {"schema", "input"})
          and request["schema"] == "metaclaw.layout-em-request/1",
          "A complete layout-EM request wrapper is required.")
    source = request["input"]
    _need(_keys(source, _INPUT_KEYS, {"field_capture"})
          and source["schema"] == "metahz.layout-em-input/2"
          and source["conductor_model"] == "pec",
          "A planar PEC layout-EM input version 2 is required.")
    _need(_identifier(source["project_id"])
          and type(source["project_revision"]) is int and 0 <= source["project_revision"] <= 2147483647,
          "The project identity and nonnegative revision are required.")
    substrate = source["substrate"]
    _need(_keys(substrate, {"bounds_mm", "thickness_mm", "epsilon_r", "loss_tangent"}),
          "The substrate requires bounds, thickness, permittivity and loss tangent.")
    bounds = substrate["bounds_mm"]
    _need(isinstance(bounds, list) and len(bounds) == 4
          and all(_number(x) and abs(x) <= 1000 for x in bounds)
          and bounds[0] < bounds[1] and bounds[2] < bounds[3],
          "Substrate bounds must be finite and have positive dimensions.")
    _need(_number(substrate["thickness_mm"]) and 0.05 <= substrate["thickness_mm"] <= 20
          and _number(substrate["epsilon_r"]) and 1 <= substrate["epsilon_r"] <= 30
          and _number(substrate["loss_tangent"]) and 0 <= substrate["loss_tangent"] <= 0.2,
          "Substrate material values must be finite and in the native range.")
    settings = source["settings"]
    _need(_keys(settings, _SETTINGS_KEYS - {"parallel_runs", "device"}, {"parallel_runs", "device"}),
          "Native settings contain missing or unknown fields.")
    _need(all(_number(v) for k, v in settings.items() if k != "device")
          and ("device" not in settings or isinstance(settings["device"], str)),
          "Native settings must contain finite numbers and a string device.")
    _need(all(low <= settings[key] <= high for key, low, high in
              (("max_cell_mm", 0.025, 5), ("duration_ns", .1, 100),
               ("air_padding_mm", .5, 100), ("max_wall_s", 1, 604800)))
          and type(settings["pml_cells"]) is int and 4 <= settings["pml_cells"] <= 16
          and all(type(settings.get(key, 0)) is int and 0 <= settings.get(key, 0) <= 18446744073709551615
                  for key in ("cpu_threads", "memory_limit_mb", "parallel_runs"))
          and (settings["memory_limit_mb"] == 0 or settings["memory_limit_mb"] >= 64),
          "Native settings must be within the supported numeric ranges.")
    device = settings.get("device", "cpu")
    _need(device in ("cpu", "cuda") or (device.startswith("cuda:") and device[5:].isascii()
                                       and device[5:].isdigit()),
          "The device must be cpu, cuda or a nonnegative cuda ordinal.")
    frequencies = source["frequencies_hz"]
    _need(isinstance(frequencies, list) and 1 <= len(frequencies) <= 41
          and all(_number(f) and 1e6 <= f <= 1e11 for f in frequencies)
          and all(a < b for a, b in zip(frequencies, frequencies[1:])),
          "Frequencies must be finite, increasing and within the native range.")
    polygons = source["polygons"]
    _need(isinstance(polygons, list) and 1 <= len(polygons) <= 256,
          "One to 256 conductor polygons are required.")
    owners, signal, ground = {}, [], []
    extent = _shape(bounds)
    for row in polygons:
        _need(_keys(row, {"id", "layer", "points_mm", "holes_mm"})
              and _identifier(row["id"]) and row["id"] not in owners
              and row["layer"] in ("signal", "ground")
              and isinstance(row["holes_mm"], list) and len(row["holes_mm"]) <= 64,
              "Conductor polygons require unique identifiers and admitted fields.")
        shell = _ring(row["points_mm"])
        holes = [_ring(r) for r in row["holes_mm"]]
        geometry = Polygon(row["points_mm"], row["holes_mm"])
        _need(geometry.is_valid and geometry.area > 0
              and all(shell.contains(h) and shell.boundary.disjoint(h) for h in holes)
              and extent.covers(geometry),
              "Conductor polygons and holes must be valid and inside substrate bounds.")
        owners[row["id"]] = (row["layer"], geometry)
        (signal if row["layer"] == "signal" else ground).append(geometry)
    _need(bool(signal) and bool(ground), "Signal and ground copper are both required.")
    S, G = unary_union(signal), unary_union(ground)
    ports = source["ports"]
    _need(isinstance(ports, list) and len(ports) >= 2, "At least two ordered ports are required.")
    for index, port in enumerate(ports, 1):
        _need(_keys(port, {"id", "polygon_id", "at_mm", "width_mm", "axis", "kind"},
                    {"reference_ohms", "line_mode"})
              and port["id"] == f"P{index}" and port["axis"] in ("x", "y")
              and port["kind"] in ("pad", "edge_gap") and _point(port["at_mm"])
              and _number(port["width_mm"]) and 0.05 <= port["width_mm"] <= 100
              and _number(port.get("reference_ohms", 50)) and port.get("reference_ohms", 50) > 0
              and _identifier(port["polygon_id"])
              and port["polygon_id"] in owners and owners[port["polygon_id"]][0] == "signal",
              "Ports require ordered identifiers, signal owners and positive real reference impedances.")
        if "line_mode" in port:
            mode = port["line_mode"]
            _need(_keys(mode, {"plane_offset_mm", "probe_spacing_mm"})
                  and all(_number(mode[k]) and mode[k] > 0 for k in mode)
                  and mode["plane_offset_mm"] > mode["probe_spacing_mm"],
                  "Line-mode ports require positive spacing smaller than the plane offset.")
        aperture = _aperture(port)
        owner = owners[port["polygon_id"]][1]
        _need(_covered(owner, aperture) and _covered(G, aperture),
              "Every port aperture must lie on its signal polygon with ground below.")
        _need(port["kind"] != "edge_gap" or _covered(owner.boundary, aperture),
              "An edge-gap port must span an authored signal edge.")
    _need(all(_aperture(a).distance(_aperture(b)) > TOL
              for i, a in enumerate(ports) for b in ports[i + 1:]),
          "Port apertures must not touch or overlap.")
    vias = source["vias"]
    _need(isinstance(vias, list) and len(vias) <= 256, "At most 256 vias are permitted.")
    via_shapes, via_ids = [], set()
    for via in vias:
        _need(_keys(via, {"id", "at_mm", "size_mm"}) and _identifier(via["id"])
              and via["id"] not in via_ids and _point(via["at_mm"])
              and _number(via["size_mm"]) and 0.01 <= via["size_mm"] <= 100,
              "Vias require unique identifiers, finite positions and admitted sizes.")
        x, y = via["at_mm"]
        radius = via["size_mm"] / 2
        geometry = box(x - radius, y - radius, x + radius, y + radius)
        _need(_covered(S, geometry) and _covered(G, geometry),
              "Every via must land on signal and ground copper.")
        _need(all(not owners[p["polygon_id"]][1].intersects(geometry) for p in ports),
              "A via must not short any port-owning signal polygon to ground.")
        _need(all(not _aperture(p).intersects(geometry) for p in ports),
              "A via must not touch a port aperture.")
        via_ids.add(via["id"])
        via_shapes.append(geometry)
    return source, S, G, via_shapes


def _serialize_ring(ring, limits=None):
    def coordinate(value, axis):
        result = round(value, 9)
        if limits is not None:
            lower, upper = limits[2 * axis:2 * axis + 2]
            result = min(upper, max(lower, result))
        return result or 0.0

    points = [(coordinate(x, 0), coordinate(y, 1)) for x, y in list(ring.coords)[:-1]]
    points = [p for i, p in enumerate(points)
              if not (points[i - 1][0] == p[0] == points[(i + 1) % len(points)][0]
                      or points[i - 1][1] == p[1] == points[(i + 1) % len(points)][1])]
    _need(4 <= len(points) <= 1024, "An emitted ring exceeds the native vertex limits.")
    # Canonical orientation and start vertex make GEOS traversal irrelevant.
    variants = []
    for sequence in (points, list(reversed(points))):
        start = min(range(len(sequence)), key=lambda i: sequence[i])
        variants.append(sequence[start:] + sequence[:start])
    return [list(p) for p in min(variants)]


def _emit(geometry, layer, limits=None):
    result = []
    for index, polygon in enumerate(_sort_parts(geometry)):
        _need(len(polygon.interiors) <= 64, "An emitted polygon exceeds the native hole limit.")
        result.append({"id": f"{layer}_{index}", "layer": layer,
                       "points_mm": _serialize_ring(polygon.exterior, limits),
                       "holes_mm": sorted(_serialize_ring(r, limits) for r in polygon.interiors)})
    return result


def _grid_error(source, *, extra_x=(), extra_y=()):
    """Native admission counts authored coordinates and inserted probe planes."""
    coordinates = [list(source["substrate"]["bounds_mm"][:2]),
                   list(source["substrate"]["bounds_mm"][2:])]
    coordinates[0].extend(extra_x)
    coordinates[1].extend(extra_y)
    for polygon in source["polygons"]:
        for ring in [polygon["points_mm"], *polygon["holes_mm"]]:
            for point in ring:
                for axis in range(2):
                    coordinates[axis].append(point[axis])
    for port in source["ports"]:
        for axis in range(2):
            coordinates[axis].append(port["at_mm"][axis])
        transverse = 1 if port["axis"] == "x" else 0
        coordinates[transverse].extend(port["at_mm"][transverse] + sign * port["width_mm"] / 2
                                       for sign in (-1, 1))
    for via in source["vias"]:
        for axis in range(2):
            coordinates[axis].extend(via["at_mm"][axis] + sign * via["size_mm"] / 2
                                     for sign in (-1, 1))
    for values in coordinates:
        unique = []
        for value in sorted(values):
            if not unique or value - unique[-1] >= TOL:
                unique.append(value)
        if any(b - a < 0.01 - TOL for a, b in zip(unique, unique[1:])):
            return "the emitted request creates a native coordinate interval below 0.01 mm"
    return None


def _rect(axis, lo, hi, cross_lo, cross_hi):
    return box(lo, cross_lo, hi, cross_hi) if axis == "x" else box(cross_lo, lo, cross_hi, hi)


def _candidates(source, S, G, via_shapes, ported, reasons):
    h = source["substrate"]["thickness_mm"]
    out = []
    unported = S.difference(ported)
    for axis_index, axis in enumerate(("x", "y")):
        coordinates = set()
        for part in _parts(S):
            for ring in (part.exterior, *part.interiors):
                coordinates.update(p[axis_index] for p in ring.coords)
        coordinates.update(p["at_mm"][axis_index] for p in source["ports"])
        for via in source["vias"]:
            coordinates.update(via["at_mm"][axis_index] + sign * via["size_mm"] / 2
                               for sign in (-1, 1))
        values = sorted(coordinates)
        cross_min, cross_max = (S.bounds[1], S.bounds[3]) if axis == "x" else (S.bounds[0], S.bounds[2])
        port_planes = {p["at_mm"][axis_index] for p in source["ports"]}
        spans = []
        for lo, hi in zip(values, values[1:]):
            tag = f"The {axis} slab {lo:.12g} to {hi:.12g} mm"
            mid = (lo + hi) / 2
            line = (LineString([(mid, cross_min - 1), (mid, cross_max + 1)]) if axis == "x"
                    else LineString([(cross_min - 1, mid), (cross_max + 1, mid)]))
            section = ported.intersection(line)
            if section.geom_type != "LineString" or section.length <= TOL:
                reason = ("it belongs to an unported signal island"
                          if section.is_empty and S.intersection(line).length > TOL
                          else "its cross-section is not exactly one signal interval")
                reasons.append(tag + " was not taken because " + reason + ".")
                continue
            cross_lo, cross_hi = ((section.bounds[1], section.bounds[3]) if axis == "x"
                                  else (section.bounds[0], section.bounds[2]))
            rectangle = _rect(axis, lo, hi, cross_lo, cross_hi)
            if not _covered(ported, rectangle):
                reasons.append(tag + " was not taken because its full rectangle is not signal copper.")
                continue
            u = max(h, cross_hi - cross_lo)
            widened = _rect(axis, lo, hi, cross_lo - u, cross_hi + u)
            # Ignore unported copper only if it stays outside the full guard
            # strip. Zero-area contacts at a slab face cannot break the strip.
            if not unported.is_empty and unported.intersection(widened).area > TOL * TOL:
                reasons.append(tag + " was not taken because other signal copper enters its guard strip.")
                continue
            cross = (cross_lo, cross_hi)
            if spans and spans[-1][1] == lo and spans[-1][2] == cross and lo not in port_planes:
                spans[-1] = (spans[-1][0], hi, cross)
            else:
                spans.append((lo, hi, cross))

        for lo, hi, (cross_lo, cross_hi) in spans:
            tag = f"The {axis} corridor {lo:.12g} to {hi:.12g} mm"
            w = cross_hi - cross_lo
            rectangle = _rect(axis, lo, hi, cross_lo, cross_hi)
            u, stub = max(h, w), max(w, 2 * h)
            # Frozen attempt-2 rule. The reference plane remains clear of the
            # discontinuity; the lumped launch is farther along the removed run.
            lattice = lambda x: round(math.ceil(x / .01 - 1e-10) * .01, 9)
            step = source["settings"]["max_cell_mm"]
            d = lattice(max(6 * h, 4 * w))
            s = lattice(max(2 * step, 299792458000 / (
                100 * max(source["frequencies_hz"]) * math.sqrt(source["substrate"]["epsilon_r"]))))
            clearance = lattice(max(3 * u, s + 2 * step))
            widened = _rect(axis, lo, hi, cross_lo - u, cross_hi + u)
            failures = []
            if not _covered(G, widened):
                failures.append("ground does not cover the widened rectangle")
            if any(v.intersects(widened) for v in via_shapes):
                failures.append("a via intersects the widened rectangle")
            if any(lo < p["at_mm"][axis_index] < hi for p in source["ports"]):
                failures.append("a port lies strictly inside the slab")
            if hi - lo - 2 * (clearance + d) < 2 * u - TOL:
                failures.append("the length after both launch offsets is below 2u")
            if not _covered(_shape(source["substrate"]["bounds_mm"]), widened):
                failures.append("the widened rectangle is outside the substrate bounds")
            if not 0.05 <= w <= 100:
                failures.append("the cut aperture width is outside the native range")
            if failures:
                reasons.extend(tag + " was not taken because " + reason + "." for reason in failures)
                continue
            out.append({"axis": axis, "width_mm": w, "length_mm": hi - lo - 2 * clearance,
                        "rect_mm": _bounds(rectangle), "u_mm": u, "d_mm": d, "s_mm": s,
                        "stub_mm": stub, "clearance_mm": clearance,
                        "lo": lo + clearance + d, "hi": hi - clearance - d, "cross_lo": cross_lo,
                        "cross_hi": cross_hi, "tag": tag})
    return sorted(out, key=lambda r: (r["rect_mm"][0], r["rect_mm"][2], r["axis"], r["rect_mm"][1:]))


class _Replan(Exception):
    def __init__(self, runs, reason):
        self.runs, self.reason = runs, reason


def _box_requests(source, S, G, ported, islands, candidates):
    removed = unary_union([_rect(r["axis"], r["lo"], r["hi"], r["cross_lo"], r["cross_hi"])
                           for r in candidates])
    pieces = _sort_parts(ported.difference(removed))
    cut_specs = []
    for index, run in enumerate(candidates, 1):
        for end, coordinate in enumerate((run["lo"], run["hi"])):
            center = (run["cross_lo"] + run["cross_hi"]) / 2
            at = [coordinate, center] if run["axis"] == "x" else [center, coordinate]
            matched = [i for i, p in enumerate(pieces) if _covered(p, Point(at))]
            if len(matched) != 1:
                raise _Replan([index - 1], "a cut does not have exactly one retained signal piece")
            stub_end = coordinate + (run["stub_mm"] if end == 0 else -run["stub_mm"])
            stub = _rect(run["axis"], min(coordinate, stub_end), max(coordinate, stub_end),
                         run["cross_lo"], run["cross_hi"])
            plane_at = list(at)
            plane_at[0 if run["axis"] == "x" else 1] += -run["d_mm"] if end == 0 else run["d_mm"]
            cut_specs.append({"run_index": index - 1, "piece": matched[0], "end": end,
                              "plane_at_mm": plane_at,
                              "stub": stub, "stub_end": stub_end,
                              "port": {"id": "", "polygon_id": "", "at_mm": at,
                                       "axis": run["axis"], "width_mm": run["width_mm"],
                                       "kind": "pad", "reference_ohms": 50.0,
                                       "line_mode": {"plane_offset_mm": run["d_mm"],
                                                     "probe_spacing_mm": run["s_mm"]}},
                              "id": f"C{2 * index - 1 + end}"})
    boxes, cuts = [], []
    original_bounds = source["substrate"]["bounds_mm"]
    for piece_index, piece in enumerate(pieces):
        attached = [c for c in cut_specs if c["piece"] == piece_index]
        nearby = [c["run_index"] for c in attached]
        originals = [p for p in source["ports"] if _covered(piece, Point(p["at_mm"]))]
        ports = originals + [c["port"] for c in attached]
        if len(ports) < 2:
            raise _Replan(nearby, "an open end would become a box with fewer than two native ports")
        copper = unary_union([piece, *[c["stub"] for c in attached]])
        margin = max(5 * source["substrate"]["thickness_mm"], 2 * max(p["width_mm"] for p in ports), 0.5)
        chosen = []
        while True:
            b = _bounds(copper)
            limits = [max(original_bounds[0], b[0] - margin), min(original_bounds[1], b[1] + margin),
                      max(original_bounds[2], b[2] - margin), min(original_bounds[3], b[3] + margin)]
            extra = [island for i, island in enumerate(islands) if i not in chosen
                     and _shape(_bounds(island)).intersects(_shape(limits))]
            if not extra:
                break
            chosen.extend(i for i, island in enumerate(islands) if any(island is e for e in extra))
            copper = unary_union([copper, *extra])
        for cut in attached:
            axis_index = 0 if cut["port"]["axis"] == "x" else 2
            side = axis_index + (1 if cut["end"] == 0 else 0)
            desired = cut["stub_end"] + (margin if cut["end"] == 0 else -margin)
            desired = round(round(desired / .01) * .01, 9)
            limits[side] = min(original_bounds[side], desired) if cut["end"] == 0 else max(original_bounds[side], desired)
            remaining = abs(limits[side] - cut["stub_end"])
            if remaining < margin / 2 - TOL:
                raise _Replan([cut["run_index"]], "less than half the required margin remains beyond a stub end")
        if not _covered(_shape(limits), copper):
            raise _Replan(nearby, "the frozen stub-end bound would clip retained signal copper")
        for i, a in enumerate(ports):
            for j, b in enumerate(ports[i + 1:], i + 1):
                if _aperture(a).distance(_aperture(b)) <= TOL:
                    adjacent = [attached[k - len(originals)]["run_index"]
                                for k in (i, j) if k >= len(originals)]
                    raise _Replan(adjacent or nearby, "two box port apertures would touch or overlap")
        for i, a in enumerate(attached):
            for b in attached[i + 1:]:
                ra, rb = candidates[a["run_index"]], candidates[b["run_index"]]
                if math.dist(a["port"]["at_mm"], b["port"]["at_mm"]) < 2 * max(ra["u_mm"], rb["u_mm"]) - TOL:
                    raise _Replan([a["run_index"], b["run_index"]], "two cuts in one box are closer than 2u")
        try:
            polygons = _emit(copper, "signal", limits) + _emit(G.intersection(_shape(limits)), "ground", limits)
            _need(len(polygons) <= 256 and any(p["layer"] == "ground" for p in polygons),
                  "An emitted box exceeds the native polygon limit or has no ground.")
        except ValueError as exc:
            raise _Replan(nearby, str(exc)) from exc
        bid = f"B{len(boxes) + 1}"
        request = deepcopy({"schema": "metaclaw.layout-em-request/1", "input": source})
        target = request["input"]
        target["polygons"] = polygons
        target["substrate"]["bounds_mm"] = limits
        target["vias"] = [deepcopy(v) for v in source["vias"]
                          if box(v["at_mm"][0] - v["size_mm"] / 2, v["at_mm"][1] - v["size_mm"] / 2,
                                 v["at_mm"][0] + v["size_mm"] / 2, v["at_mm"][1] + v["size_mm"] / 2).intersects(_shape(limits))]
        mapping, target["ports"] = [], []
        for index, port in enumerate(ports, 1):
            row = deepcopy(port)
            row["id"] = f"P{index}"
            owner = next((p for p in polygons if p["layer"] == "signal"
                          and _covered(Polygon(p["points_mm"], p["holes_mm"]), _aperture(port))), None)
            if owner is None:
                raise _Replan(nearby, "an emitted box cannot retain a complete port aperture")
            row["polygon_id"] = owner["id"]
            target["ports"].append(row)
            if index <= len(originals):
                mapping.append({"port": row["id"], "external": port["id"]})
            else:
                cut = attached[index - len(originals) - 1]
                mapping.append({"port": row["id"], "cut": cut["id"]})
                cuts.append({"id": cut["id"], "run": f"R{cut['run_index'] + 1}", "box": bid,
                             "port": row["id"], "at_mm": row["at_mm"], "axis": row["axis"],
                             "plane_at_mm": list(cut["plane_at_mm"])})
        try:
            _validate(request)
        except ValueError as exc:
            raise _Replan(nearby, str(exc)) from exc
        probe_coordinates = [[], []]
        for cut in attached:
            axis = 0 if cut["port"]["axis"] == "x" else 1
            plane = cut["plane_at_mm"][axis]
            spacing = cut["port"]["line_mode"]["probe_spacing_mm"]
            probe_coordinates[axis].extend((plane - spacing, plane, plane + spacing))
        if error := _grid_error(target, extra_x=probe_coordinates[0], extra_y=probe_coordinates[1]):
            raise _Replan(nearby, error)
        boxes.append({"id": bid, "request": request, "ports": mapping})
    return boxes, sorted(cuts, key=lambda c: int(c["id"][1:]))


def split(request: dict) -> dict:
    """Return a conservative hybrid plan, or one unchanged box if no cut remains."""
    source, S, G, via_shapes = _validate(request)
    ported_parts, islands = [], []
    for part in _sort_parts(S):
        (ported_parts if any(_covered(part, Point(p["at_mm"])) for p in source["ports"])
         else islands).append(part)
    ported = unary_union(ported_parts)
    reasons = []
    candidates = _candidates(source, S, G, via_shapes, ported, reasons)
    while candidates:
        try:
            boxes, cuts = _box_requests(source, S, G, ported, islands, candidates)
            break
        except _Replan as exc:
            indexes = exc.runs or list(range(len(candidates)))
            drop = min(indexes, key=lambda i: (candidates[i]["length_mm"], i))
            reasons.append(candidates[drop]["tag"] + " was not taken because " + exc.reason.rstrip(".") + ".")
            del candidates[drop]
    if not candidates:
        boxes = [{"id": "B1", "request": deepcopy(request),
                  "ports": [{"port": p["id"], "external": p["id"]} for p in source["ports"]]}]
        cuts = []
    runs = []
    for index, candidate in enumerate(candidates, 1):
        run = {k: candidate[k] for k in ("axis", "width_mm", "length_mm", "rect_mm", "u_mm", "d_mm", "s_mm", "clearance_mm")}
        run.update({"id": f"R{index}", "cuts": [f"C{2 * index - 1}", f"C{2 * index}"]})
        runs.append(run)
        reasons.append(candidate["tag"] + f" was taken as {run['id']} with a {run['length_mm']:.12g} mm run between mode planes.")
    bounds = source["substrate"]["bounds_mm"]
    return {"schema": "metaclaw.board-hybrid-plan/2",
            "parameters": {"thickness_mm": source["substrate"]["thickness_mm"],
                           "plane_clearance_u": 3, "minimum_removed_run_u": 2, "stub_minimum_h": 2,
                           "plane_offset_minimum_h": 6, "plane_offset_minimum_w": 4,
                           "probe_spacing_minimum_max_cells": 2, "probe_spacing_wavelength_fraction": .01,
                           "coordinate_lattice_mm": .01,
                           "margin_minimum_h": 5, "margin_minimum_w": 2, "margin_floor_mm": 0.5,
                           "containment_tolerance_mm": TOL, "duration_start_ns": 0.3,
                           "duration_max_doublings": 4, "G1": 0.02, "G2": 0.05,
                           "original_bounds_mm": deepcopy(bounds),
                           "original_substrate_area_mm2": (bounds[1] - bounds[0]) * (bounds[3] - bounds[2])},
            "runs": runs, "cuts": cuts, "boxes": boxes,
            "external_ports": [p["id"] for p in source["ports"]], "reasons": reasons}


def full_reference(request: dict) -> dict:
    """Copy the full reference job without modifying its geometry or settings."""
    return deepcopy(request)


def summary(plan: dict) -> dict:
    """Count jobs and compare summed box substrate area with the original area."""
    total = sum((b[1] - b[0]) * (b[3] - b[2]) for b in
                (row["request"]["input"]["substrate"]["bounds_mm"] for row in plan["boxes"]))
    original = plan["parameters"]["original_substrate_area_mm2"]
    return {"runs": len(plan["runs"]), "cuts": len(plan["cuts"]), "boxes": len(plan["boxes"]),
            "external_ports": len(plan["external_ports"]),
            "total_run_length_mm": sum(r["length_mm"] for r in plan["runs"]),
            "total_box_area_mm2": total, "original_substrate_area_mm2": original,
            "box_area_fraction": total / original}
