"""Board items to polygons (KiCad frame: mm, x right, y down)."""
from __future__ import annotations

import math
from threading import RLock

from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

from .board import arc_points

QS = 8          # segments per quarter circle


def pad_center(fx, fy, f_angle, px, py):
    """Board position of a pad. Verified rule: rotate the stored offset counter-clockwise on screen."""
    c, s = math.cos(math.radians(f_angle)), math.sin(math.radians(f_angle))
    return fx + px * c + py * s, fy - px * s + py * c


def pad_polygon(fp, pad):
    w, h = pad.w, pad.h
    if pad.shape == "circle" or (pad.shape == "oval" and abs(w - h) < 1e-9):
        g = Point(0, 0).buffer(w / 2, QS)
    elif pad.shape == "oval":
        d = abs(w - h) / 2
        line = LineString([(-d, 0), (d, 0)]) if w > h else LineString([(0, -d), (0, d)])
        g = line.buffer(min(w, h) / 2, QS)
    elif pad.shape == "roundrect":
        r = min(pad.rratio * min(w, h), min(w, h) / 2 - 1e-6)
        g = box(-w / 2 + r, -h / 2 + r, w / 2 - r, h / 2 - r).buffer(r, QS) if r > 0 else box(-w / 2, -h / 2, w / 2, h / 2)
    elif pad.shape == "custom" and pad.polys:
        g = unary_union([Polygon(p).buffer(0) for p in pad.polys] + [box(-w / 2, -h / 2, w / 2, h / 2)])
    else:
        g = box(-w / 2, -h / 2, w / 2, h / 2)
    # The pad angle in the file is absolute; counter-clockwise on a y-down screen is negative here.
    g = affinity.rotate(g, -pad.angle, origin=(0, 0))
    cx, cy = pad_center(fp.x, fp.y, fp.angle, pad.x, pad.y)
    return affinity.translate(g, cx, cy)


def track_points(t):
    return arc_points(t.start, t.mid, t.end) if t.mid else [t.start, t.end]


def track_polygon(t):
    return LineString(track_points(t)).buffer(t.width / 2, QS)


def track_length(t):
    pts = track_points(t)
    return sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))


def via_layers(board, via):
    order = board.copper_layers
    idx = sorted(order.index(l) for l in via.layers if l in order)
    return order[idx[0]:idx[-1] + 1] if idx else list(order)


def copper(board, nets=None, clip=None, merge=True):
    """Copper per layer and net: {layer: {net: geometry}}. nets filters, clip is a polygon."""
    want = set(nets) if nets is not None else None
    out = {l: {} for l in board.copper_layers}

    def add(layer, net, g):
        if layer not in out or (want is not None and net not in want):
            return
        if clip is not None:
            if not g.intersects(clip):
                return
            g = g.intersection(clip)
        if not g.is_empty:
            out[layer].setdefault(net, []).append(g)

    for t in board.tracks:
        if want is None or t.net in want:
            add(t.layer, t.net, track_polygon(t))
    for v in board.vias:
        if want is None or v.net in want:
            disc = Point(v.x, v.y).buffer(v.size / 2, QS)
            for l in via_layers(board, v):
                add(l, v.net, disc)
    for fp in board.footprints:
        pad_geoms = []
        for p in fp.pads:
            if not p.layers or (want is not None and p.net not in want and not fp.polys):
                continue
            g = pad_polygon(fp, p)
            pad_geoms.append((p, g))
            for l in p.layers:
                add(l, p.net, g)
        for layer, pts in fp.polys:          # copper drawn inside a footprint takes the net of the pad it touches
            g = Polygon([pad_center(fp.x, fp.y, fp.angle, x, y) for x, y in pts]).buffer(0)
            net = next((p.net for p, pg in pad_geoms if layer in p.layers and pg.intersects(g)), "")
            add(layer, net, g)
    for f in board.fills:
        if want is None or f.net in want:
            add(f.layer, f.net, Polygon(f.pts).buffer(0))
    if merge:
        for l in out:
            out[l] = {n: unary_union(gs) for n, gs in out[l].items()}
    return out


class CopperIndex:
    """``copper(board)`` (all nets, no clip, merged), computed layer by layer on demand.

    ``merged(layer)`` equals ``copper(board)[layer]`` and ``paths(layer)`` its
    drawing rows: the same polygons go to ``unary_union`` in the same order.
    ``base`` is the index of a board that shares item objects with this one
    (``Board.from_tree`` with that board as ``base``): polygons of shared
    items, and the union and path of a net whose polygons on a layer are all
    the very same objects, are taken over from it instead of computed again.
    """

    def __init__(self, board, base=None):
        self.layers = list(board.copper_layers)
        self._base = base if base is not None and base.layers == self.layers else None
        known = self._base._parts if self._base is not None else {}
        self._parts = {}                               # id(item) -> (item, ((layer, net, polygon), ...))
        self._buckets = {layer: {} for layer in self.layers}
        self._rows = {}                                # layer -> {net: (polygons, union, path or None)}
        self._lock = RLock()
        for kind, items in (("track", board.tracks), ("via", board.vias), ("footprint", board.footprints),
                            ("fill", board.fills)):
            for item in items:
                hit = known.get(id(item))
                parts = hit[1] if hit is not None and hit[0] is item else tuple(self._measure(board, kind, item))
                self._parts[id(item)] = (item, parts)
                for layer, net, g in parts:
                    self._buckets[layer].setdefault(net, []).append(g)

    def _measure(self, board, kind, item):
        """The polygons one item adds, in the order ``copper`` adds them."""
        out = []

        def add(layer, net, g):
            if layer in self._buckets and not g.is_empty:
                out.append((layer, net, g))
        if kind == "track":
            add(item.layer, item.net, track_polygon(item))
        elif kind == "via":
            disc = Point(item.x, item.y).buffer(item.size / 2, QS)
            for layer in via_layers(board, item):
                add(layer, item.net, disc)
        elif kind == "footprint":
            pad_geoms = []
            for p in item.pads:
                if not p.layers:
                    continue
                g = pad_polygon(item, p)
                pad_geoms.append((p, g))
                for layer in p.layers:
                    add(layer, p.net, g)
            for layer, pts in item.polys:
                g = Polygon([pad_center(item.x, item.y, item.angle, x, y) for x, y in pts]).buffer(0)
                net = next((p.net for p, pg in pad_geoms if layer in p.layers and pg.intersects(g)), "")
                add(layer, net, g)
        else:
            add(item.layer, item.net, Polygon(item.pts).buffer(0))
        return out

    def _layer(self, layer):
        with self._lock:
            rows = self._rows.get(layer)
            if rows is None:
                old = self._base._rows.get(layer, {}) if self._base is not None else {}
                rows = {}
                for net, polygons in self._buckets[layer].items():
                    hit = old.get(net)
                    if hit is not None and len(hit[0]) == len(polygons) and all(
                            a is b for a, b in zip(hit[0], polygons)):
                        rows[net] = hit                # the same polygons in the same order: the same union
                    else:
                        rows[net] = (polygons, unary_union(polygons), None)
                self._rows[layer] = rows
                if len(self._rows) == len(self.layers):
                    self._base = None                  # nothing more to take over
            return rows

    def merged(self, layer):
        """{net: geometry} of ``layer``, as ``copper(board)[layer]``."""
        return {net: row[1] for net, row in self._layer(layer).items()}

    def paths(self, layer):
        """[(net, SVG path)] of the nets with copper on ``layer``, sorted by net."""
        with self._lock:
            rows = self._layer(layer)
            out = []
            for net in sorted(rows):
                polygons, union, path = rows[net]
                if union.is_empty:
                    continue
                if path is None:
                    path = svg_path(union)
                    rows[net] = (polygons, union, path)
                out.append((net, path))
            return out


def outline(board, fallback=None):
    lines = []
    for e in board.edges:
        if e[0] == "line":
            lines.append(LineString([e[1], e[2]]))
        elif e[0] == "arc":
            lines.append(LineString(arc_points(e[1], e[2], e[3])))
        elif e[0] == "rect":
            lines.append(box(min(e[1][0], e[2][0]), min(e[1][1], e[2][1]), max(e[1][0], e[2][0]), max(e[1][1], e[2][1])).exterior)
        elif e[0] == "circle":
            lines.append(Point(e[1]).buffer(math.dist(e[1], e[2]), 32).exterior)
        elif e[0] == "poly" and len(e[1]) >= 3:
            lines.append(Polygon(e[1]).exterior)
    faces = list(polygonize(unary_union(lines))) if lines else []
    if faces:
        return max(faces, key=lambda p: p.area)
    if fallback is not None and not fallback.is_empty:
        return fallback.envelope.buffer(1.0, join_style=2)
    return box(0, 0, 100, 100)


def _edge_lines(edges):
    """Edge.Cuts primitives (``board.edges`` tuples) as line work."""
    lines = []
    for e in edges:
        if e[0] == "line":
            lines.append(LineString([e[1], e[2]]))
        elif e[0] == "arc":
            lines.append(LineString(arc_points(e[1], e[2], e[3])))
        elif e[0] == "rect":
            lines.append(box(min(e[1][0], e[2][0]), min(e[1][1], e[2][1]),
                             max(e[1][0], e[2][0]), max(e[1][1], e[2][1])).exterior)
        elif e[0] == "circle":
            lines.append(Point(e[1]).buffer(math.dist(e[1], e[2]), 32).exterior)
        elif e[0] == "poly" and len(e[1]) >= 3:
            lines.append(Polygon(e[1]).exterior)
    return lines


def footprint_edges(board):
    """Edge.Cuts graphics drawn inside footprints (slots, cut-out footprints), in the board frame.

    The same primitive tuples as ``board.edges``. ``board.edges`` holds only the board's own
    top-level graphics; the outline the simulation uses (``outline``) is unchanged by these.
    """
    from .board import _nums
    out = []
    for fp, node in zip(board.footprints, board.root.find_all("footprint")):
        c, s = math.cos(math.radians(fp.angle)), math.sin(math.radians(fp.angle))

        def place(point):                   # the footprint transform pad_center uses
            return fp.x + point[0] * c + point[1] * s, fp.y - point[0] * s + point[1] * c

        for g in node.items:
            head = getattr(g, "head", None)
            if head not in ("fp_line", "fp_arc", "fp_rect", "fp_circle", "fp_poly"):
                continue
            layer = g.find("layer")
            if layer is None or layer.vals()[:1] != ["Edge.Cuts"]:
                continue
            start, end = tuple(_nums(g.find("start"))[:2]), tuple(_nums(g.find("end"))[:2])
            if head == "fp_line" and len(start) == 2 and len(end) == 2:
                out.append(("line", place(start), place(end)))
            elif head == "fp_arc" and g.find("mid") is not None:
                out.append(("arc", place(start), place(tuple(_nums(g.find("mid"))[:2])), place(end)))
            elif head == "fp_rect" and len(start) == 2 and len(end) == 2:
                corners = [(start[0], start[1]), (end[0], start[1]), (end[0], end[1]), (start[0], end[1])]
                out.append(("poly", [place(p) for p in corners]))
            elif head == "fp_circle" and g.find("center") is not None:
                out.append(("circle", place(tuple(_nums(g.find("center"))[:2])), place(end)))
            elif head == "fp_poly":
                pts = g.find("pts")
                points = [tuple(_nums(p)[:2]) for p in (pts.find_all("xy") if pts is not None else [])]
                if len(points) >= 3:
                    out.append(("poly", [place(p) for p in points]))
    return out


def outline_faces(board):
    """The board material bounded by every Edge.Cuts loop, holes included (even-odd nesting).

    Board-level and footprint Edge.Cuts are both read. A loop inside the board is a cut-out;
    a loop inside a cut-out is material again. Returns a Polygon or MultiPolygon (possibly
    empty when the board has no closed Edge.Cuts loop).
    """
    lines = _edge_lines(list(board.edges) + footprint_edges(board))
    faces = list(polygonize(unary_union(lines))) if lines else []
    region = Polygon()
    for face in faces:
        # polygonize tiles the enclosed plane; the exclusive-or of the face exteriors
        # leaves material at even nesting depth and cut-outs at odd depth.
        region = region.symmetric_difference(Polygon(face.exterior))
    return region


def outline_json(board):
    """Board document fields for the outline with its cut-outs (see board_json).

    ``outline_faces``: every material face as {"outer": SVG path of its boundary, "holes":
    [SVG path of each cut-out]}, largest first. ``outline_holes``: the cut-outs of the
    largest face, the one the ``outline`` field draws.
    """
    region = outline_faces(board)
    polygons = [] if region.is_empty else ([region] if region.geom_type == "Polygon" else
                                           [g for g in region.geoms if g.geom_type == "Polygon"])
    polygons.sort(key=lambda p: -p.area)
    faces = [{"outer": svg_path(Polygon(p.exterior)), "holes": [svg_path(Polygon(r)) for r in p.interiors]}
             for p in polygons]
    return {"outline_faces": faces, "outline_holes": faces[0]["holes"] if faces else []}


def rings(g):
    """Polygon or multipolygon as a list of polygons, each a list of rings, each a list of [x, y]."""
    if g.is_empty:
        return []
    polys = [g] if g.geom_type == "Polygon" else [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]
    return [[[[round(x, 6), round(y, 6)] for x, y in r.coords] for r in [p.exterior, *p.interiors]] for p in polys]


def svg_path(g, nd=3):
    parts = []
    for poly in rings(g):
        for ring in poly:
            parts.append("M" + "L".join(f"{round(x, nd)} {round(y, nd)}" for x, y in ring[:-1]) + "Z")
    return "".join(parts)
