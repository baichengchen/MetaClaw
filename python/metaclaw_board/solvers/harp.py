"""Prepare HARP job geometry and align ports without launching a solver."""
from __future__ import annotations

import dataclasses
import itertools
import json
import math
from pathlib import Path

from shapely.ops import nearest_points, unary_union
from shapely.geometry import LineString, Point, Polygon, box

from .. import geom, ortho
from ..region import describe, write_job


DEFAULT_MERGE_BELOW_MM = 0.02
# HARP's frozen minimum raster interval. Nothing here admits a smaller one: features that
# would need it are moved onto a shared line (ports on their pad, via posts by less than
# this distance), dropped when they are floating copper narrower than it, or refused by name.
MIN_INTERVAL_MM = 0.01


def _mm(value):
    return f"{value:.9g}"


def _port_lines(port, axis):
    x, y, half = port.x, port.y, port.width / 2
    return ([x], [y - half, y, y + half]) if axis == "x" else ([x - half, x, x + half], [y])

def _aperture(port, axis):
    x, y = _port_lines(port, axis)
    return LineString([(x[0], y[0]), (x[-1], y[-1])])

def _spaced(values):
    previous = None
    for value in sorted(set(values)):
        if previous is not None:
            gap = value - previous
            if gap < 1e-9:
                continue
            if gap < MIN_INTERVAL_MM:
                return False
        previous = value
    return True


def _close_pair(tagged, wanted=None):
    """First pair of labelled lines that are distinct and closer than the minimum interval.

    ``tagged`` holds ``(coordinate, label)``. With ``wanted``, only a pair with at least
    one label for which ``wanted(label)`` is true is returned.
    """
    ordered = sorted(tagged, key=lambda item: item[0])
    kept = None
    for value, label in ordered:
        if kept is not None:
            gap = value - kept[0]
            if gap < 1e-9:
                continue
            if gap < MIN_INTERVAL_MM and (wanted is None or wanted(kept[1]) or wanted(label)):
                return kept, (value, label), gap
        kept = (value, label)
    return None


def _port_label(port, axis, d, index):
    part = ("aperture line", "aperture low edge", "aperture centre", "aperture high edge")
    lines = _port_lines(port, axis)[d]
    name = part[0] if len(lines) == 1 else part[1 + index]
    return (f"port {port.name} {name} (centre ({_mm(port.x)}, {_mm(port.y)}) mm, "
            f"width {_mm(port.width)} mm, axis {axis})")


def _port_tagged(ports, axes, d):
    return [(value, _port_label(port, axis, d, index))
            for port, axis in zip(ports, axes)
            for index, value in enumerate(_port_lines(port, axis)[d])]


def _align_ports(board, ports, axes, required, labels=None):
    """Find the nearest compatible raster positions without leaving pad copper.

    Keep aperture width rigid. Only a sub-0.01 mm conflict may move a centre;
    candidate coordinates coincide with another port feature or a fixed bound.
    Searching the two ports together avoids moving a full-width aperture when
    the other pad can accommodate the shared line instead. ``labels`` names
    each required line, in the order of ``required``, for the refusal sentence.
    """
    features = [_port_lines(p, a) for p, a in zip(ports, axes)]
    anchors = [[*required[d], *(v for f in features for v in f[d])] for d in (0, 1)]
    choices = []
    for port, axis, lines in zip(ports, axes, features):
        pad = next((geom.pad_polygon(fp, p) for fp in board.footprints for p in fp.pads
                    if f"pin:{fp.ref}.{p.number}" == port.name and p.net == port.net), None)
        if pad is None and port.kind == "port":
            # WEB-041: a placed port may move along its own net's copper on its layer, as a pin port on its pad.
            pad = geom.copper(board, nets=[port.net]).get(port.layer, {}).get(port.net)
        coordinates = []
        for d, center in enumerate((port.x, port.y)):
            candidates = {center}
            for offset in (v - center for v in lines[d]):
                candidates.update(v - offset for v in anchors[d]
                                  if abs(v - offset - center) < MIN_INTERVAL_MM)
            coordinates.append(sorted(candidates, key=lambda v: (abs(v - center), v)))
        candidates = []
        for x, y in itertools.product(*coordinates):
            moved = dataclasses.replace(port, x=x, y=y)
            if (x, y) == (port.x, port.y) or (pad is not None and pad.buffer(1e-9).covers(_aperture(moved, axis))):
                candidates.append(moved)
        choices.append(candidates)
    best, distance = None, math.inf
    for candidate in itertools.product(*choices):
        cost = sum((p.x - q.x) ** 2 + (p.y - q.y) ** 2 for p, q in zip(candidate, ports))
        if cost >= distance:
            continue
        lines = [_port_lines(p, a) for p, a in zip(candidate, axes)]
        if all(_spaced([*required[d], *(v for f in lines for v in f[d])]) for d in (0, 1)):
            best, distance = candidate, cost
    if best is None:
        raise ValueError("Port raster conflict below 0.01 mm cannot be resolved while keeping each "
                         "aperture on its original pad copper" + _port_reason(ports, axes, required, labels))
    return list(best)


def _port_reason(ports, axes, required, labels):
    """Name the two lines that conflict, in board (KiCad) coordinates, and what to change."""
    for d, name in enumerate("xy"):
        fixed = [(value, label) for value, label in
                 zip(required[d], labels[d] if labels else itertools.repeat("a required raster line"))]
        found = _close_pair([*fixed, *_port_tagged(ports, axes, d)], lambda label: label.startswith("port "))
        if found is None:
            continue
        (low, low_label), (high, high_label), gap = found
        return (f": on the {name} axis, {low_label} at {name} = {_mm(low)} mm is {_mm(gap)} mm from "
                f"{high_label} at {name} = {_mm(high)} mm (board coordinates), and no aperture can move "
                f"onto a shared line without leaving its pad. Remedy: in the board, move one of the two "
                f"features so that these {name} coordinates are equal or at least 0.01 mm apart "
                f"(placing both on a 0.01 mm grid does it), or use a pad at least 0.02 mm wider than "
                f"the aperture so that the port can move")
    return ""


def _barrel_offsets(barrel):
    """HARP requires post edges, not its centre. A centre line would split an
    otherwise valid narrow post into sub-0.01 mm features."""
    half = barrel["drill"] / 2
    return ((-half, "low edge"), (0.0, "centre"), (half, "high edge")) if barrel["drill"] >= 0.02 \
        else ((-half, "low edge"), (half, "high edge"))


def _barrel_label(barrel, part):
    return (f"{barrel['net']} via {part} (via at ({_mm(barrel['x'])}, {_mm(barrel['y'])}) mm, "
            f"drill {_mm(barrel['drill'])} mm)")


def _align_barrels(barrels, fixed):
    """Put every via post on raster lines at least 0.01 mm apart, moving a post by less than that.

    Two stitching vias whose coordinates differ by a few micrometres on one axis each ask
    for their own post edges, which are then closer than HARP's minimum interval although
    the vias themselves may be millimetres apart. Such a via is moved, on that axis only
    and by less than 0.01 mm, so that its lines coincide with lines already kept: the
    solve-region edges and other ``fixed`` lines first, then the vias before it in
    coordinate order. A via that conflicts with nothing keeps its exact position.

    ``fixed`` is ``(x lines, y lines)`` of ``(coordinate, label)``. Returns the barrels in
    their original order and the kept ``(x, y)`` labelled lines including the posts.
    """
    kept = [list(fixed[0]), list(fixed[1])]
    moved = [dict(barrel) for barrel in barrels]
    order = sorted(range(len(barrels)), key=lambda i: (barrels[i]["x"], barrels[i]["y"], i))
    for index in order:
        barrel = barrels[index]
        offsets = _barrel_offsets(barrel)
        for d, key in enumerate("xy"):
            center = barrel[key]
            values = [value for value, _ in kept[d]]
            shifts = {0.0}
            for offset, _ in offsets:
                shifts.update(value - (center + offset) for value in values
                              if abs(value - (center + offset)) < MIN_INTERVAL_MM)
            chosen = next((shift for shift in sorted(shifts, key=lambda s: (abs(s), s))
                           if _spaced([*values, *(center + shift + offset for offset, _ in offsets)])), None)
            if chosen is None:
                own = [(center + offset, _barrel_label(barrel, part)) for offset, part in offsets]
                mine = {label for _, label in own}
                found = _close_pair([*kept[d], *own], mine.__contains__) or _close_pair([*kept[d], *own])
                (low, low_label), (high, high_label), gap = found
                raise ValueError(
                    f"Via raster conflict below 0.01 mm: on the {key} axis, {low_label} at {key} = {_mm(low)} mm "
                    f"is {_mm(gap)} mm from {high_label} at {key} = {_mm(high)} mm (board coordinates), and "
                    f"no move of the via below 0.01 mm puts all of its post lines on shared raster lines. "
                    f"Remedy: in the board, move or remove one of the two features so that these {key} "
                    f"coordinates are equal or at least 0.01 mm apart (placing vias on a 0.01 mm grid does "
                    f"it), or select a smaller margin so that the via lies outside the solve region")
            moved[index][key] = center + chosen
            kept[d].extend((center + chosen + offset, _barrel_label(barrel, part)) for offset, part in offsets)
    return moved, kept


def _align_features(board, region, axes, bounds):
    """Aligned ports and via posts for one common raster, or a refusal that names the conflict.

    Vias are first reconciled among themselves, and the ports then take the positions the
    posts leave them on their pads, as before. When a port cannot reach a post line on its
    pad, the ports are placed first and the posts are aligned to them instead.
    """
    edges = ([(bounds[0], "the solve-region low x edge"), (bounds[2], "the solve-region high x edge")],
             [(bounds[1], "the solve-region low y edge"), (bounds[3], "the solve-region high y edge")])
    split = lambda lines: tuple([[item[k] for item in lines[d]] for d in (0, 1)] for k in (0, 1))
    try:
        barrels, kept = _align_barrels(region.barrels, edges)
        values, labels = split(kept)
        return _align_ports(board, region.ports, axes, values, labels), barrels
    except ValueError:
        values, labels = split(edges)
        # A conflict among the ports and the region edges alone is the ports' own; it is raised here.
        ports = _align_ports(board, region.ports, axes, values, labels)
        with_ports = tuple([*edges[d], *_port_tagged(ports, axes, d)] for d in (0, 1))
        barrels, _ = _align_barrels(region.barrels, with_ports)
        return ports, barrels


def _post(barrel):
    half = barrel["drill"] / 2
    return box(barrel["x"] - half, barrel["y"] - half, barrel["x"] + half, barrel["y"] + half)


def _drop_slivers(by_layer, selected, keep):
    """Remove floating copper that is everywhere narrower than the minimum interval.

    An island that vanishes when eroded by half of 0.01 mm has no place where one raster
    cell fits, so no common raster of intervals of at least 0.01 mm can keep it; zone
    filling and the cut at the solve-region edge leave such fragments. It is dropped only
    when it belongs to another net than the selected one and touches no via post and no
    port aperture (``keep``). Wider copper, gaps and holes are never changed here.
    Returns the layers and one record per dropped island, in board coordinates.
    """
    out, dropped = {}, []
    for layer, nets in by_layer.items():
        out[layer] = {}
        for net, geometry in nets.items():
            polygons = ortho._polys(geometry)
            if layer == "__extent__" or net == selected or len(polygons) < 2:
                out[layer][net] = geometry
                continue
            retained = []
            for polygon in polygons:
                # Mean width (area over half the outline) is a cheap bound before the erosion.
                narrow = (2 * polygon.area < MIN_INTERVAL_MM * polygon.length
                          and polygon.buffer(-MIN_INTERVAL_MM / 2).is_empty
                          and not any(polygon.intersects(shape) for shape in keep))
                if narrow:
                    dropped.append({"layer": layer, "net": net, "area_mm2": polygon.area,
                                    "bounds_mm": list(polygon.bounds)})
                else:
                    retained.append(polygon)
            if not retained:                      # never remove a net's last copper on a layer
                out[layer][net] = geometry
                dropped = [row for row in dropped if (row["layer"], row["net"]) != (layer, net)]
            else:
                out[layer][net] = unary_union(retained) if len(retained) != len(polygons) else geometry
    return out, dropped


def _covers(reference, extent):
    """Whether reference copper covers the solve region as far as any raster can show.

    An exact cover, or an uncovered remainder that is everywhere narrower than the minimum
    interval: boundary arithmetic leaves zero-area remainders where the copper was cut by
    this very outline. An opening in which a 0.01 mm cell fits is never covered.
    """
    return reference.covers(extent) or extent.difference(reference).buffer(-MIN_INTERVAL_MM / 2).is_empty


def _box_text(bounds):
    x0, y0, x1, y1 = bounds
    return (f"x {_mm(x0)}..{_mm(x1)} mm, y {_mm(y0)}..{_mm(y1)} mm "
            f"({_mm(x1 - x0)} x {_mm(y1 - y0)} mm)")


def _topology_reason(by_layer, step, extra_x, extra_y, merge, max_halvings=3):
    """Name the copper feature that the finest admitted common raster cannot keep.

    Repeats the last attempt of ``ortho.orthogonalize_layers_checked`` (finest step not
    below 0.01 mm, authored lines merged below at most 0.01 mm) and compares each layer
    with its artwork. Returns text for the refusal, or an empty string.
    """
    geoms = [g for nets in by_layer.values() for g in nets.values() if g is not None and not g.is_empty]
    x0, y0, x1, y1 = unary_union(geoms).bounds
    xs, ys = ortho._axis_lines(geoms, digits=None)
    steps = [step / 2 ** k for k in range(max_halvings + 1) if step / 2 ** k >= MIN_INTERVAL_MM]
    if not steps:
        return ""
    fine, merge = steps[-1], min(merge, MIN_INTERVAL_MM)
    try:
        X = ortho._shared_lines(xs, extra_x, x0, x1, fine, MIN_INTERVAL_MM, merge)
        Y = ortho._shared_lines(ys, extra_y, y0, y1, fine, MIN_INTERVAL_MM, merge)
    except ValueError:
        return ""
    at = f"at the finest admitted raster ({_mm(fine)} mm step, 0.01 mm minimum interval)"
    wide = _mm(2 * fine)
    outline = by_layer.get("__extent__", {}).get("extent")

    def cut(shape):
        # Copper is clipped by the solve-region outline; a fragment on that outline is the cut's.
        if outline is None or shape.distance(outline.boundary) > 2 * fine:
            return ""
        return ("; this copper lies on the solve-region outline, where the region cut it, so a slightly "
                "different margin for the region also removes it")
    for layer, nets in by_layer.items():
        where = "the solve-region outline" if layer == "__extent__" else f"layer {layer}"
        result = ortho._on_raster(nets, X, Y)
        for net, geometry in nets.items():
            if geometry is None or geometry.is_empty:
                continue
            name = "the outline" if layer == "__extent__" else f"net {net}"
            original, actual = ortho._polys(geometry), ortho._polys(result.get(net))
            touching = [[b for b in actual if b.intersects(a)] for a in original]
            for polygon, found in zip(original, touching):
                if not found:
                    return (f": on {where}, a copper island of {name} at {_box_text(polygon.bounds)}, "
                            f"area {_mm(polygon.area)} mm2 (board coordinates), disappears {at}. Remedy: "
                            f"remove that copper fragment in the board (for a zone, raise its minimum "
                            f"island area or refill it), or make it at least {wide} mm wide{cut(polygon)}")
            for polygon, found in zip(original, touching):
                if len(found) > 1:
                    neck = min(found, key=lambda p: p.area)
                    return (f": on {where}, a copper island of {name} at {_box_text(polygon.bounds)} "
                            f"(board coordinates) separates into {len(found)} pieces {at}; the smallest "
                            f"piece is at {_box_text(neck.bounds)}. Remedy: widen the narrow copper neck "
                            f"that joins that piece to at least {wide} mm, or remove the piece{cut(neck)}")
            for piece in actual:
                joined = [a for a in original if a.intersects(piece)]
                if len(joined) > 1:
                    first, second = joined[0], joined[1]
                    near = nearest_points(first, second)
                    return (f": on {where}, two copper islands of {name} separated by a gap of "
                            f"{_mm(first.distance(second))} mm near ({_mm(near[0].x)}, {_mm(near[0].y)}) mm "
                            f"(board coordinates) join {at}. Remedy: widen that gap to at least {wide} mm, "
                            f"or join the two islands in the board")
            before = [hole for p in original for hole in p.interiors]
            after = sum(len(p.interiors) for p in actual)
            if after != len(before) and before:
                hole = min(before, key=lambda ring: Polygon(ring).area)
                change = "closes" if after < len(before) else "is divided"
                return (f": on {where}, a hole in {name} copper, the smallest at {_box_text(hole.bounds)} "
                        f"(board coordinates), {change} {at}: {len(before)} holes become {after}. Remedy: "
                        f"make every hole and every copper strip between holes at least {wide} mm wide")
            if after != len(before):
                piece = next(p for p in actual if p.interiors)
                return (f": on {where}, {name} copper gains a hole at {_box_text(piece.interiors[0].bounds)} "
                        f"(board coordinates) {at}. Remedy: close the notch or slot there, or widen it "
                        f"to at least {wide} mm")
        names = list(result)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if result[a].intersects(result[b]):
                    near = nearest_points(nets[a], nets[b])
                    return (f": on {where}, net {a} and net {b}, separated by a gap of "
                            f"{_mm(nets[a].distance(nets[b]))} mm near ({_mm(near[0].x)}, {_mm(near[0].y)}) mm "
                            f"(board coordinates), touch {at}. Remedy: widen that clearance to at least "
                            f"{wide} mm, or make both edges axis-aligned so that they stay on raster lines")
    return ""


# The two native layout inputs. /2 is planar: one signal layer over one reference layer.
BOARD_INPUT_SCHEMA = "metahz.layout-em-input/2"
STACK_INPUT_SCHEMA = "metahz.layout-em-input/4"
# Native bounds of one conductor polygon, the same in /2 and /4.
MAX_RING_VERTICES = 1024
MAX_POLYGON_HOLES = 64


def _input_schema(caps):
    """The native input the caller plans for; /2 unless ``caps["input_schema"]`` names /4."""
    schema = caps.get("input_schema", BOARD_INPUT_SCHEMA)
    if schema not in (BOARD_INPUT_SCHEMA, STACK_INPUT_SCHEMA):
        raise ValueError(f"Unsupported HARP layout input schema {schema!r}; use {BOARD_INPUT_SCHEMA} "
                         f"or {STACK_INPUT_SCHEMA}")
    return schema


def _planar_pair(region):
    """The one signal and one reference layer of a /2 plan, or None when the ports do not give one."""
    signal = {port.layer for port in region.ports}
    reference = {port.ref_layer for port in region.ports}
    if len(signal) != 1 or len(reference) != 1 or None in reference or signal == reference:
        return None
    return next(iter(signal)), next(iter(reference))


def _reference_openings(region, reference):
    """Openings of the reference copper inside the solve region, in board coordinates.

    An opening is a part of the region without reference copper in which a 0.01 mm cell
    fits (the rule of ``_covers``). Each row gives its centre (a point inside the opening),
    bounds, area and distance from the selected net's copper; nearest first, then largest.
    """
    nets = region.copper.get(reference, {})
    ground = unary_union([g for net, g in nets.items() if net in region.ref_nets])
    traces = [by_net[region.net] for by_net in region.copper.values() if region.net in by_net]
    trace = unary_union(traces) if traces else None
    rows = []
    for opening in ortho._polys(region.extent.difference(ground)):
        if opening.buffer(-MIN_INTERVAL_MM / 2).is_empty:
            continue
        centre = opening.representative_point()
        rows.append({"layer": reference, "center_mm": [centre.x, centre.y], "bounds_mm": list(opening.bounds),
                     "area_mm2": opening.area,
                     "distance_to_trace_mm": 0.0 if trace is None else opening.distance(trace)})
    return sorted(rows, key=lambda row: (row["distance_to_trace_mm"], -row["area_mm2"]))


def _opening_text(row):
    x, y = row["center_mm"]
    distance = row["distance_to_trace_mm"]
    where = "beneath the selected trace" if distance < 1e-9 else f"{_mm(distance)} mm from the selected trace"
    return f"centre ({_mm(x)}, {_mm(y)}) mm, {_box_text(row['bounds_mm'])}, area {_mm(row['area_mm2'])} mm2, {where}"


def _planar_reason(region, faces):
    """Why the copper layers other than signal and reference cannot be left out of a /2 plan.

    /2 solves one signal layer over one reference layer. Leaving out another copper layer
    changes nothing only when that layer lies below a reference that has no opening in the
    solve region: through an opening the field of the trace reaches the layers below, which
    is a multilayer problem. ``faces`` maps a copper layer to its top face z in mm. Returns
    the refusal text naming each opening with a remedy, or an empty string.
    """
    pair = _planar_pair(region)
    if pair is None:
        return ""
    signal, reference = pair
    extra = sorted(set(region.copper) - {signal, reference})
    if not extra or reference not in faces:
        return ""
    stack = (f"request the multilayer input {STACK_INPUT_SCHEMA}, which solves "
             f"{', '.join(layer for layer in faces if layer in region.copper)} together")
    above = [layer for layer in extra if layer not in faces or faces[layer] > faces[reference]]
    if above:
        layer = above[0]
        return (f"Cannot drop {layer}: {BOARD_INPUT_SCHEMA} solves signal layer {signal} over reference layer "
                f"{reference} only, and copper layer {layer} (top face z = {_mm(faces.get(layer, math.nan))} mm) "
                f"is not below {reference} (top face z = {_mm(faces[reference])} mm), so the reference does not "
                f"screen it from the trace. Its copper in the solve region is at "
                f"{_box_text(unary_union(list(region.copper[layer].values())).bounds)} (board coordinates). "
                f"Remedy: {stack}")
    openings = _reference_openings(region, reference)
    if not openings:
        return ""
    refs = ", ".join(net for net in region.copper.get(reference, {}) if net in region.ref_nets) or "none"
    first = openings[0]
    x, y = first["center_mm"]
    total = sum(row["area_mm2"] for row in openings)
    text = (f"Cannot drop {extra[0]}: {BOARD_INPUT_SCHEMA} solves signal layer {signal} over reference layer "
            f"{reference} only, and leaves out {', '.join(extra)} only when {reference} copper (net {refs}) "
            f"has no opening in the solve region. {reference} has {len(openings)} "
            f"opening{'s' if len(openings) != 1 else ''} there, {_mm(total)} mm2 of the region's "
            f"{_mm(region.extent.area)} mm2 (board coordinates): " + "; ".join(
                f"opening {index + 1}: {_opening_text(row)}" for index, row in enumerate(openings[:4])))
    if len(openings) > 4:
        text += f"; and {len(openings) - 4} more"
    nearest = first["distance_to_trace_mm"]
    if nearest < 1e-9:
        narrow = (f"the opening at ({_mm(x)}, {_mm(y)}) mm lies beneath the selected trace, so no narrower "
                  f"solve region excludes it; alternatively close that opening in the {reference} pour")
    else:
        narrow = (f"narrow the solve region to exclude the opening at ({_mm(x)}, {_mm(y)}) mm: a region margin "
                  f"below {_mm(nearest)} mm leaves out every opening (the margin is {_mm(region.margin)} mm); "
                  f"or close the openings in the {reference} pour")
    return f"{text}. Remedy: {stack}; or {narrow}"


def _ring_points(ring):
    """Vertices of one orthogonal ring as the native request counts them: no closing or collinear vertex."""
    points = list(ring.coords)[:-1]
    return [p for i, p in enumerate(points)
            if not (points[i - 1][0] == p[0] == points[(i + 1) % len(points)][0]
                    or points[i - 1][1] == p[1] == points[(i + 1) % len(points)][1])]


def _vertices(geometry):
    return sum(len(_ring_points(ring)) for polygon in ortho._polys(geometry)
               for ring in [polygon.exterior, *polygon.interiors])


def _ring_reason(copper, layers, region, step, schema=BOARD_INPUT_SCHEMA):
    """Name the copper polygon of the common raster that exceeds a native per-polygon bound.

    ``copper`` is the copper on the common raster in board coordinates and ``layers`` the
    layers the request keeps. An orthogonal raster turns every slanted or curved edge into a
    staircase with two vertices for each raster line it crosses, so a long slanted trace, and
    the reference copper cut by the solve-region outline that follows it, can exceed 1024
    vertices although the artwork has a few hundred. The text says how many vertices the
    artwork had and how many lie on the region outline. Returns the refusal for the ring
    with the most vertices above 1024, else for the polygon with the most holes above 64,
    else an empty string.
    """
    tag = schema.rsplit("/", 1)[-1]
    rings, holes = [], []
    for layer in layers:
        for net, geometry in copper.get(layer, {}).items():
            for polygon in ortho._polys(geometry):
                for index, ring in enumerate([polygon.exterior, *polygon.interiors]):
                    points = _ring_points(ring)
                    if len(points) > MAX_RING_VERTICES:
                        rings.append((len(points), layer, net, index, ring, polygon, points))
                if len(polygon.interiors) > MAX_POLYGON_HOLES:
                    holes.append((len(polygon.interiors), layer, net, polygon))
    same = (f"{BOARD_INPUT_SCHEMA} and {STACK_INPUT_SCHEMA} have the same bound, so changing the input "
            f"does not remove this refusal")
    if rings:
        rings.sort(key=lambda row: -row[0])
        count, layer, net, index, ring, polygon, points = rings[0]
        part = "outline" if index == 0 else f"hole {index}"
        artwork = _vertices(region.copper.get(layer, {}).get(net))
        outline = region.extent.boundary
        on_outline = sum(1 for point in points if outline.distance(Point(point)) <= 2 * step)
        others = "".join(f"; {other[1]} net {other[2]} has a ring of {other[0]}" for other in rings[1:4])
        if len(rings) > 4:
            others += f"; and {len(rings) - 4} more"
        if 2 * on_outline >= count:
            cause = (f"{on_outline} of them are the staircase of the solve-region outline, which follows net "
                     f"{region.net} at the region margin of {_mm(region.margin)} mm and is not axis-aligned, "
                     f"so the reference copper cut by it is not either")
        else:
            cause = "they are the staircase of its slanted or curved edges"
        return (f"HARP /{tag} ring needs 4..{MAX_RING_VERTICES} vertices: on layer {layer}, the {part} of a "
                f"copper polygon of net {net} has {count} vertices on the common raster, at "
                f"{_box_text(ring.bounds)} (board coordinates), polygon area {_mm(polygon.area)} mm2; the "
                f"artwork of net {net} on {layer} has {artwork} vertices in the region, and {cause}: an "
                f"orthogonal raster makes two vertices for each raster line a slanted or curved edge "
                f"crosses{others}. Remedy: in the board, route net {region.net} on horizontal and vertical "
                f"segments (short 45 degree corners only), so that the trace and the region outline that "
                f"follows it stay on raster lines; or plan a shorter section of the net, about "
                f"{100 * MAX_RING_VERTICES // count}% of this length. A narrower region margin does "
                f"not shorten the staircase. {same}")
    if holes:
        count, layer, net, polygon = max(holes, key=lambda row: row[0])
        return (f"HARP /{tag} allows at most {MAX_POLYGON_HOLES} holes per polygon: on layer {layer}, a copper "
                f"polygon of net {net} at {_box_text(polygon.bounds)} (board coordinates), area "
                f"{_mm(polygon.area)} mm2, has {count} holes on the common raster. Remedy: narrow the solve "
                f"region so that it holds less of this copper (the region margin is {_mm(region.margin)} mm), "
                f"or fill holes of that pour in the board (clearance holes, thermal reliefs) down to "
                f"{MAX_POLYGON_HOLES}. {same}")
    return ""


def _ends(layers):
    return layers[:1] + layers[-1:] if len(layers) > 1 else layers


def _barrel_reason(copper, barrels, layers_of, outline, step, schema):
    """Name the via whose ideal square post does not lie on its net's copper at an end layer.

    ``layers_of(barrel)`` gives the layers the native input requires the post to land on.
    """
    tag = schema.rsplit("/", 1)[-1]
    for barrel in barrels:
        post = _post(barrel)
        for layer in layers_of(barrel):
            metal = copper.get(layer, {}).get(barrel["net"])
            if metal is not None and metal.covers(post):
                continue
            missing = post if metal is None else post.difference(metal)
            edge = post.distance(outline)
            cut = (f" The post is {_mm(edge)} mm from the solve-region outline, where the region cut the "
                   f"copper, so a slightly different region margin also removes the conflict."
                   if edge <= 2 * step else "")
            return (f"HARP /{tag} via does not land fully on {layer} net {barrel['net']}: the via at "
                    f"({_mm(barrel['x'])}, {_mm(barrel['y'])}) mm, drill {_mm(barrel['drill'])} mm, is solved "
                    f"as a square post at {_box_text(post.bounds)} (board coordinates), and "
                    f"{_mm(missing.area)} mm2 of that post at {_box_text(missing.bounds)} has no "
                    f"{barrel['net']} copper on {layer} on the common raster.{cut} Remedy: in the board, "
                    f"connect the via to {barrel['net']} copper on {layer} that covers the whole "
                    f"{_mm(barrel['drill'])} mm square (a solid zone connection or a pad at least "
                    f"{_mm(barrel['drill'] * math.sqrt(2))} mm across), or narrow the solve region so that "
                    f"the via lies outside it")
    return ""


def prepare(board, region, freqs, job_dir, caps, settings=None):
    """Write layers.json, ports.json, job.json and, for an orthogonal-only route, layers_ortho.json.

    ``caps["input_schema"]`` names the native input the plan is for (default /2). A /2 plan is
    refused here, before any file is written, when a copper layer cannot be left out of it, and
    any plan is refused when a rastered polygon exceeds a native bound; each refusal names the
    feature, its board coordinates and a remedy.
    """
    schema = _input_schema(caps)
    pair, openings = _planar_pair(region), []
    if caps.get("orthogonal_only", True):
        if schema == BOARD_INPUT_SCHEMA:
            reason = _planar_reason(region, {name: board.layer(name).z1 for name in board.copper_layers})
            if reason:
                raise ValueError(reason)
        elif pair is not None:
            openings = _reference_openings(region, pair[1])
    extra = {"solver": "harp", "capabilities": caps}
    if settings is not None:
        extra["harp_settings"] = settings
    job_dir = write_job(board, region, job_dir, freqs, extra=extra)
    if caps.get("orthogonal_only", True):
        widths = [t.width for t in board.tracks if t.net == region.net] or [0.3]
        step = min(0.2, max(0.02, min(widths) / 3))
        axes = []
        px, py = [], []
        for p in region.ports:
            if p.kind == "port" and p.connects.get("axis") in ("x", "y"):
                axes.append(p.connects["axis"])        # a placed port that names its axis keeps it
                continue
            tracks = [t for t in board.tracks if t.net == p.net and t.layer == p.layer]
            nearest = min(tracks, key=lambda t: min((x - p.x) ** 2 + (y - p.y) ** 2
                                                   for x, y in (t.start, t.end)), default=None)
            axis = "y" if nearest and abs(nearest.end[1] - nearest.start[1]) > abs(nearest.end[0] - nearest.start[0]) else "x"
            axes.append(axis)
        # The extent and every copper layer share exactly the same raster.
        # Sampling the extent too keeps its approximation coincident with ground.
        by_layer = dict(region.copper, __extent__={"extent": region.extent})
        bounds = unary_union([g for nets in by_layer.values() for g in nets.values()]).bounds
        aligned, barrels = _align_features(board, region, axes, bounds)
        for barrel in barrels:
            for offset, _ in _barrel_offsets(barrel):
                px.append(barrel["x"] + offset)
                py.append(barrel["y"] + offset)
        px.extend([bounds[0], bounds[2]])
        py.extend([bounds[1], bounds[3]])
        for p, axis in zip(aligned, axes):
            x, y = _port_lines(p, axis)
            px.extend(x)
            py.extend(y)
        by_layer, slivers = _drop_slivers(
            by_layer, region.net,
            [*(_post(b) for b in barrels), *(_aperture(p, a) for p, a in zip(aligned, axes))])
        # Authored lines closer than this to a kept line are coalesced; 0 disables it.
        merge = (settings or {}).get("merge_below_mm", DEFAULT_MERGE_BELOW_MM)
        try:
            copper, info = ortho.orthogonalize_layers_checked(by_layer, step, extra_x=px, extra_y=py,
                                                           merge_below_mm=merge)
        except ValueError as refusal:
            if not str(refusal).startswith("Common raster changes"):
                raise
            raise ValueError(str(refusal) + _topology_reason(by_layer, step, px, py, merge)) from refusal
        extent = copper.pop("__extent__")["extent"]
        kept = pair if schema == BOARD_INPUT_SCHEMA and pair is not None else tuple(copper)
        reason = _ring_reason(copper, kept, region, step, schema)
        if not reason and schema == STACK_INPUT_SCHEMA:
            # /2 leaves via landing to the request mapper, as before; /4 is refused here with the place.
            order = [name for name in board.copper_layers if name in copper]
            reason = _barrel_reason(copper, barrels, lambda barrel: _ends(
                [name for name in order if name in barrel["layers"]]), region.extent.boundary, step, schema)
        if reason:
            raise ValueError(reason)
        d = describe(board, dataclasses.replace(region, copper=copper, extent=extent, ports=aligned,
                                                barrels=barrels), solver_frame=True)
        d["barrel_displacements"] = [
            {"net": old["net"], "drill_mm": old["drill"], "from_mm": [old["x"], -old["y"]],
             "to_mm": [new["x"], -new["y"]], "delta_mm": [new["x"] - old["x"], old["y"] - new["y"]],
             "distance_mm": math.hypot(new["x"] - old["x"], new["y"] - old["y"])}
            for old, new in zip(region.barrels, barrels) if (old["x"], old["y"]) != (new["x"], new["y"])]
        d["dropped_slivers"] = [
            dict(row, bounds_mm=[row["bounds_mm"][0], -row["bounds_mm"][3], row["bounds_mm"][2], -row["bounds_mm"][1]])
            for row in slivers]
        d["input_schema"] = schema
        d["reference_openings"] = [
            dict(row, center_mm=[row["center_mm"][0], -row["center_mm"][1]],
                 bounds_mm=[row["bounds_mm"][0], -row["bounds_mm"][3], row["bounds_mm"][2], -row["bounds_mm"][1]])
            for row in openings]
        d["port_displacements"] = [
            {"name": old.name, "from_mm": [old.x, -old.y], "to_mm": [new.x, -new.y],
             "delta_mm": [new.x - old.x, old.y - new.y], "distance_mm": math.hypot(new.x - old.x, new.y - old.y)}
            for old, new in zip(region.ports, aligned) if (old.x, old.y) != (new.x, new.y)]
        # describe() rounds display geometry to micrometres. The native mesher
        # needs identical floating coordinates for coincident port/grid lines.
        def exact_rings(geometry):
            return [[[[x, -y] for x, y in ring.coords]
                     for ring in [polygon.exterior, *polygon.interiors]]
                    for polygon in ortho._polys(geometry)]
        d["extent"] = exact_rings(extent)
        d["copper"] = {layer: {net: exact_rings(g) for net, g in nets.items()}
                       for layer, nets in copper.items()}
        d["reference_covers_extent"] = {
            layer: _covers(unary_union([g for net, g in nets.items() if net in region.ref_nets]), region.extent)
            for layer, nets in region.copper.items()}
        trace = unary_union([nets[region.net] for nets in region.copper.values() if region.net in nets])
        for key, area in (("reference_trace_coverage", trace), ("reference_extent_coverage", region.extent)):
            d[key] = {
                layer: min(1.0, max(0.0, unary_union([g for net, g in nets.items() if net in region.ref_nets])
                                   .intersection(area).area / area.area))
                for layer, nets in region.copper.items()}
        ports = d.pop("ports")
        for port, axis in zip(ports, axes):
            port["axis"] = axis
        (Path(job_dir) / "ports.json").write_text(json.dumps(ports, indent=1))
        d["ortho"] = {layer: {key: value for key, value in info.items()
                               if key not in ("x_lines", "y_lines", "authored_line_displacements")} for layer in copper}
        d["ortho_raster"] = dict(info, y_lines=sorted(-y for y in info["y_lines"]),
            authored_line_displacements=[dict(s, from_mm=-s["from_mm"], to_mm=-s["to_mm"])
                                         if s["axis"] == "y" else s for s in info["authored_line_displacements"]])
        (Path(job_dir) / "layers_ortho.json").write_text(json.dumps(d))
    return Path(job_dir)
