"""Lightweight component and via descriptions in the KiCad board frame (mm).

This module reads the already parsed board. It does not merge copper, infer
connectivity, or invent a body outline when a footprint has no geometry.
"""
from __future__ import annotations

import math

from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from . import geom
from .board import _nums, arc_points


def _graphic(node):
    """Return supported footprint artwork in its local coordinate frame."""
    start, end = _nums(node.find("start")), _nums(node.find("end"))
    if node.head == "fp_line" and len(start) >= 2 and len(end) >= 2:
        shape = LineString([start[:2], end[:2]])
    elif node.head == "fp_rect" and len(start) >= 2 and len(end) >= 2:
        shape = box(min(start[0], end[0]), min(start[1], end[1]),
                    max(start[0], end[0]), max(start[1], end[1]))
    elif node.head == "fp_circle":
        center = _nums(node.find("center"))
        if len(center) < 2 or len(end) < 2:
            return None
        shape = Point(center[:2]).buffer(math.dist(center[:2], end[:2]), 32)
    elif node.head == "fp_arc":
        mid = _nums(node.find("mid"))
        if min(len(start), len(mid), len(end)) < 2:
            return None
        shape = LineString(arc_points(start[:2], mid[:2], end[:2]))
    elif node.head == "fp_poly":
        points = []
        pts = node.find("pts")
        for point in pts.find_all("xy") if pts is not None else []:
            numbers = _nums(point)
            if len(numbers) >= 2:
                points.append(numbers[:2])
        if len(points) < 3:
            return None
        shape = Polygon(points).buffer(0)
    else:
        return None
    stroke = node.find("stroke")
    widths = _nums(stroke.find("width")) if stroke is not None else _nums(node.find("width"))
    return shape.buffer(widths[0] / 2) if widths and widths[0] > 0 else shape


def _identifiers(board):
    """The id of every footprint, in board order (a repeated or missing uuid gets its index)."""
    out, used = [], set()
    for index, fp in enumerate(board.footprints):
        identifier = fp.uuid or f"component-{index}"
        if identifier in used:
            identifier = f"{identifier}-{index}"
        used.add(identifier)
        out.append(identifier)
    return out


def _row(fp, node, identifier):
    """The description of one footprint (``node`` is its tree node)."""
    pads, apertures = [], []
    shapes = []
    for pad in fp.pads:
        shape = geom.pad_polygon(fp, pad)
        if not shape.is_empty:
            shapes.append(shape)
        row = {"number": pad.number, "net": pad.net,
               "layers": list(pad.layers),
               "position": list(geom.pad_center(fp.x, fp.y, fp.angle, pad.x, pad.y)),
               "rotation": pad.angle, "size": [pad.w, pad.h],
               "drill": pad.drill, "kind": pad.kind, "shape": pad.shape}
        # An unnumbered pad without copper is a paste or mask opening (the sub-apertures of an
        # exposed pad): not a pin, so it is listed apart from the pads (live-probe problem 10).
        (apertures if not pad.number and not pad.layers and pad.kind != "np_thru_hole" else pads).append(row)
    copper = [(p, geom.pad_polygon(fp, p)) for p in fp.pads if p.layers and p.number]
    for row in apertures:
        point = Point(row["position"])
        # The numbered copper pad the opening lies on (the exposed pad), if any.
        row["of_pad"] = next((p.number for p, shape in copper if shape.covers(point)), None)
    for graphic in node.items:
        if getattr(graphic, "head", None) not in {
                "fp_line", "fp_rect", "fp_circle", "fp_arc", "fp_poly"}:
            continue
        shape = _graphic(graphic)
        if shape is not None and not shape.is_empty:
            shape = affinity.rotate(shape, -fp.angle, origin=(0, 0))
            shapes.append(affinity.translate(shape, fp.x, fp.y))
    bounds = unary_union(shapes).bounds if shapes else (fp.x, fp.y, fp.x, fp.y)
    outline = geom.svg_path(box(*bounds)) if bounds[0] < bounds[2] and bounds[1] < bounds[3] else ""
    return {"id": identifier, "reference": fp.ref, "value": fp.value,
            "footprint_name": node.vals()[0] if node.vals() else "",
            "layer": fp.side, "position": [fp.x, fp.y], "rotation": fp.angle,
            "bbox": list(bounds), "outline": outline, "pads": pads, "apertures": apertures,
            "two_pad_nets": [p.net for p in fp.pads] if len(fp.pads) == 2 else None}


def components(board):
    """Every footprint, including its body/pad bounds and absolute pad positions.

    ``two_pad_nets`` preserves pad order, so equal nets and unconnected sides
    remain explicit. The footprint name is the library identifier in source;
    component reference and value are independent fields.
    """
    nodes = board.root.find_all("footprint")
    return [_row(fp, nodes[index], identifier)
            for index, (fp, identifier) in enumerate(zip(board.footprints, _identifiers(board)))]


def component(board, identity):
    """The ``components`` row whose id is ``identity`` (the first one), or None; only that footprint is measured."""
    for index, identifier in enumerate(_identifiers(board)):
        if identifier == identity:
            return _row(board.footprints[index], board.root.find_all("footprint")[index], identifier)
    return None


def vias(board):
    """Every via, with the complete inclusive span of copper layers."""
    rows = []
    used = set()
    for index, via in enumerate(board.vias):
        identifier = via.uuid or f"via-{index}"
        if identifier in used:
            identifier = f"{identifier}-{index}"
        used.add(identifier)
        rows.append({"id": identifier, "position": [via.x, via.y], "drill": via.drill,
                     "pad_size": via.size, "layers": list(geom.via_layers(board, via)),
                     "net": via.net})
    return rows
