"""A board as named solid parts: the ``metaclaw.brep-model/1`` document of its copper and stack (SOL-004).

Frame and units: millimetres; x is KiCad's x, y is minus KiCad's y (KiCad draws y
down), z points up from the bottom face of the lowest copper layer, as the parsed
stack (``Board.stack``) gives it. This is the right-handed frame the board's HARP
input calls ``solver``.

Parts:

- one conductor part per (net, copper layer), ``cu.<layer>.<net>``: the net's merged
  copper on that layer, exactly the polygons the layer drawings and the HARP region use
  (``geom.copper``; tracks, pads, via lands, zone fills, copper graphics), extruded over
  the layer's copper thickness. A polygon with holes is ``difference(prism, hole
  prisms)``; several islands of one net on one layer are one part, a ``union`` of their
  prisms, so the part count is the number of (net, layer) pairs.
- one dielectric part per dielectric stack layer, ``die.<layer>``: the board outline with
  its cut-outs, extruded over that layer's thickness.
- one conductor part per via barrel, ``via.<net>.<id>`` (``include_vias``): a solid
  cylinder of the drill diameter between the outer faces of the via's first and last
  copper layers.

Materials: copper is the catalogue's ``copper``. A dielectric whose material text
resolves to a catalogue dielectric with the same numbers (``materials.EPS_TOLERANCE``,
``TAN_TOLERANCE``) uses that catalogue id; otherwise it gets the board-local material
``board_<layer>`` carrying the board's own numbers, and the index names the catalogue id
and the differences. The board file's numbers are never replaced.

The model is plain data, the same keys ``metaclaw_core.geometry.model.BrepModel.to_dict``
writes; ``BrepModel.from_dict`` reads it. The geometry package is not imported here
(the board worker's closure carries only the material catalogue).
"""
from __future__ import annotations

import difflib
import math
import re

from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from . import geom
from . import materials as M

SCHEMA = "metaclaw.board-brep/1"
MODEL_SCHEMA = "metaclaw.brep-model/1"
MAX_PARTS = 256                     # default bound on the parts of one document
MAX_PARTS_LIMIT = 4096              # the largest max_parts a request may ask for
MAX_VERTICES = 200_000              # polygon vertices over all parts of one document
HOLE_MARGIN_MM = 0.001              # a hole prism reaches this far beyond its slab on both faces
FRAME = {"units": "mm", "x": "KiCad x", "y": "minus KiCad y", "z": "up from the bottom face of the lowest copper layer",
         "right_handed": True, "name": "solver"}
PART_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class BrepRefused(ValueError):
    """The request cannot be built as asked; the message says how to narrow it."""


def _clean(text, empty="nonet"):
    """``text`` with every character outside ``[A-Za-z0-9_.-]`` as ``_``; leading/trailing ``._-`` removed."""
    out = re.sub(r"[^A-Za-z0-9_.-]", "_", str(text)).strip("._-")
    return out or empty


def part_id(prefix, name, taken):
    """A part id ``<prefix>.<name>`` (sanitised, at most 64 characters) not in ``taken``; adds it to ``taken``.

    A collision (two names that sanitise alike, or a cut name) gets ``-2``, ``-3``, ... The
    same board and options always give the same ids.
    """
    base = f"{prefix}.{_clean(name)}"[:64].rstrip("._-")
    identity, n = base, 1
    while identity in taken:
        n += 1
        suffix = f"-{n}"
        identity = base[:64 - len(suffix)].rstrip("._-") + suffix
    taken.add(identity)
    return identity


def _polygons(g):
    """The polygons of a shapely geometry (Polygon, MultiPolygon or collection), empty ones left out."""
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [p for item in getattr(g, "geoms", []) for p in _polygons(item)]


def _ring(coords):
    """A closed ring's points (model frame), 6 decimals, without the closing or a repeated vertex."""
    out = []
    for x, y in list(coords)[:-1]:
        point = [round(x, 6) + 0.0, round(y, 6) + 0.0]
        if not out or out[-1] != point:
            out.append(point)
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def _prism(points, z0, height):
    return {"op": "prism", "points": points, "z0": z0, "height": height}


def _solid(g, z0, height):
    """(shape, vertex count) of a planar region extruded from ``z0`` by ``height``; (None, 0) when empty."""
    items, vertices = [], 0
    for poly in _polygons(g):
        # Negating y mirrors the polygon; orient it counter-clockwise in the model frame.
        mirrored = orient(Polygon([(x, -y) for x, y in poly.exterior.coords],
                                  [[(x, -y) for x, y in r.coords] for r in poly.interiors]), 1.0)
        outer = _ring(mirrored.exterior.coords)
        if len(outer) < 3:
            continue
        holes = [h for h in (_ring(r.coords) for r in mirrored.interiors) if len(h) >= 3]
        vertices += len(outer) + sum(len(h) for h in holes)
        shape = _prism(outer, z0, height)
        if holes:
            shape = {"op": "difference", "base": shape, "tools": [
                _prism(h, round(z0 - HOLE_MARGIN_MM, 9), round(height + 2 * HOLE_MARGIN_MM, 9)) for h in holes]}
        items.append(shape)
    if not items:
        return None, 0
    return (items[0] if len(items) == 1 else {"op": "union", "items": items}), vertices


def _bounds(g, z0, z1):
    """[xmin, ymin, zmin, xmax, ymax, zmax] in the model frame of a KiCad-frame region and its z range."""
    x0, y0, x1, y1 = g.bounds
    return [round(x0, 6), round(-y1, 6) + 0.0, round(z0, 9), round(x1, 6), round(-y0, 6) + 0.0, round(z1, 9)]


def _board(board_or_app):
    """(board, copper provider) of a ``Board`` or a ``service.App`` (whose editor's copper index is reused)."""
    board = getattr(board_or_app, "board", board_or_app)
    editor = getattr(board_or_app, "editor", None)
    revision = getattr(board_or_app, "revision", None)
    if editor is not None and revision is not None and hasattr(editor, "copper"):
        return board, editor.copper(revision).merged
    return board, None


def _choose(given, known, what, plural):
    """``given`` checked against ``known`` (None: all of them); unknown names are refused with the closest."""
    if given is None:
        return list(known)
    if not isinstance(given, (list, tuple)) or not all(isinstance(v, str) for v in given) or not given:
        raise BrepRefused(f"{plural} must be a nonempty list of names")
    for value in given:
        if value not in known:
            close = difflib.get_close_matches(value, list(known), 3, 0.5)
            raise BrepRefused(f"{what} {value!r} is not on this board" + (
                f"; closest: {', '.join(close)}" if close else f"; the board has: {', '.join(list(known)[:12])}"))
    return list(dict.fromkeys(given))


def _material(stack_row, layer_name, used):
    """(material id, model record, source) for one dielectric stack row; ``used`` maps local ids to their layer."""
    ident = stack_row["catalogue_id"]
    if ident and stack_row["matches_catalogue"]:
        return ident, M.catalogue.model_record(ident), "catalogue"
    record = {"epsilon_r": stack_row["eps_r"], "mu_r": 1.0, "loss_tangent": stack_row["loss_tangent"]}
    base = "board_" + _clean(layer_name, "dielectric").replace(".", "_").replace("-", "_").lower()[:52]
    local, n = base, 1
    while used.get(local, layer_name) != layer_name:
        n += 1
        local = f"{base}_{n}"
    used[local] = layer_name
    return local, record, "board file"


def _objects(board, net, layer):
    """The board objects the copper of ``net`` on ``layer`` was built from: track and via ids, pads, fill count."""
    tracks = [t.uuid for t in board.tracks if t.net == net and t.layer == layer]
    vias = [v.uuid for v in board.vias if v.net == net and layer in geom.via_layers(board, v)]
    pads = [f"{fp.ref or '?'}.{p.number or '?'}" for fp in board.footprints for p in fp.pads
            if p.net == net and layer in p.layers]
    fills = sum(1 for f in board.fills if f.net == net and f.layer == layer)
    return {"tracks": tracks, "vias": vias, "pads": pads, "fills": fills}


def board_model(board_or_app, *, layers=None, nets=None, include_dielectric=True, include_vias=True,
                max_parts=MAX_PARTS, bounded=True):
    """(model, index): the board's named parts as a ``metaclaw.brep-model/1`` dict and its index.

    ``layers`` and ``nets`` narrow the copper parts and via barrels to those copper
    layers and nets (dielectric layers are all kept when ``include_dielectric``).
    ``index`` = ``{"parts": {part id: {kind, net, layer, layers, object_ids, material,
    material_source, catalogue_id, differences, bounds_mm, area_mm2, thickness_mm, z_mm,
    islands, holes}}, "by_net": {net: [part ids]}, "by_layer": {layer: [part ids]},
    "counts": {...}}``. More than ``max_parts`` parts, or more than ``MAX_VERTICES``
    polygon vertices, is refused (``BrepRefused``) with what to narrow. ``bounded=False``
    lifts both bounds for callers that read only the index (the assistant tools).
    """
    cat = M.require()
    board, provider = _board(board_or_app)
    if type(max_parts) is not int or not 1 <= max_parts <= MAX_PARTS_LIMIT:
        raise BrepRefused(f"max_parts must be an integer from 1 to {MAX_PARTS_LIMIT}")
    chosen_layers = _choose(layers, board.copper_layers, "copper layer", "layers")
    all_nets = list(dict.fromkeys(["", *board.nets()]))
    chosen_nets = _choose(nets, [n for n in all_nets if n], "net", "nets") if nets is not None else None
    if provider is None:
        copper = geom.copper(board, nets=chosen_nets)
        provider = copper.__getitem__
    stack = {row["name"]: row for row in M.stack_materials(board)["layers"]}
    want = set(chosen_nets) if chosen_nets is not None else None
    pairs = []
    for layer in chosen_layers:
        for net, g in sorted(provider(layer).items()):
            if (want is None or net in want) and not g.is_empty:
                pairs.append((layer, net, g))
    vias = [v for v in board.vias if (want is None or v.net in want)
            and set(geom.via_layers(board, v)) & set(chosen_layers)] if include_vias else []
    dielectrics = [s for s in board.stack if s.kind == "dielectric"] if include_dielectric else []
    total = len(pairs) + len(vias) + len(dielectrics)
    if bounded and total > max_parts:
        raise BrepRefused(
            f"These options give {total} parts ({len(pairs)} copper net/layer parts, {len(dielectrics)} dielectric "
            f"layers, {len(vias)} via barrels), more than max_parts {max_parts}. Narrow it: pass nets (one or a few "
            f"net names), layers (copper layer names), or include_vias false; or raise max_parts (at most "
            f"{MAX_PARTS_LIMIT}).")
    if total == 0:
        raise BrepRefused("These options select no copper, via or dielectric on this board")
    model = {"schema": MODEL_SCHEMA, "name": _clean(board.path.stem, "board"), "units": "mm",
             "materials": {}, "parts": []}
    index = {"parts": {}, "by_net": {}, "by_layer": {}}
    taken, vertices = set(), 0

    def add(identity, shape, role, material, row):
        model["parts"].append({"id": identity, "role": role, "material": material, "shape": shape})
        index["parts"][identity] = row
        if row.get("net") is not None:
            index["by_net"].setdefault(row["net"], []).append(identity)
        for name in row.get("layers") or [row["layer"]]:
            index["by_layer"].setdefault(name, []).append(identity)

    if pairs or vias:
        model["materials"]["copper"] = cat.model_record("copper")
    for layer, net, g in pairs:
        s = board.layer(layer)
        shape, count = _solid(g, round(s.z0, 9), s.thickness)
        if shape is None:
            continue
        vertices += count
        identity = part_id(f"cu.{layer}", net, taken)
        polys = _polygons(g)
        add(identity, shape, "conductor", "copper", {
            "kind": "copper", "net": net, "layer": layer, "layers": [layer], "object_ids": _objects(board, net, layer),
            "material": "copper", "material_source": "catalogue", "catalogue_id": "copper", "differences": {},
            "bounds_mm": _bounds(g, s.z0, s.z1), "area_mm2": g.area, "thickness_mm": s.thickness,
            "z_mm": [round(s.z0, 9), round(s.z1, 9)], "islands": len(polys),
            "holes": sum(len(p.interiors) for p in polys)})
        if bounded and vertices > MAX_VERTICES:
            raise BrepRefused(f"The copper of these parts has more than {MAX_VERTICES} polygon vertices; narrow it "
                              "with nets or layers")
    for v in vias:
        spans = geom.via_layers(board, v)
        top, bottom = board.layer(spans[0]), board.layer(spans[-1])
        z0, z1 = min(top.z0, bottom.z0), max(top.z1, bottom.z1)
        r = v.drill / 2
        if r <= 0 or z1 <= z0:
            continue
        identity = part_id(f"via.{_clean(v.net)}", (v.uuid or f"{v.x}_{v.y}")[:8], taken)
        add(identity, {"op": "cylinder", "base": [round(v.x, 6), round(-v.y, 6) + 0.0, round(z0, 9)], "radius": r,
                       "height": round(z1 - z0, 9), "axis": "z"}, "conductor", "copper", {
            "kind": "via", "net": v.net, "layer": f"{spans[0]}-{spans[-1]}", "layers": list(spans),
            "object_ids": {"tracks": [], "vias": [v.uuid], "pads": [], "fills": 0}, "material": "copper",
            "material_source": "catalogue", "catalogue_id": "copper", "differences": {},
            "bounds_mm": [round(v.x - r, 6), round(-v.y - r, 6), round(z0, 9), round(v.x + r, 6), round(-v.y + r, 6),
                          round(z1, 9)],
            "area_mm2": math.pi * r * r, "thickness_mm": round(z1 - z0, 9), "z_mm": [round(z0, 9), round(z1, 9)],
            "drill_mm": v.drill, "islands": 1, "holes": 0})
    outline_note = None
    if dielectrics:
        region = geom.outline_faces(board)
        if region.is_empty:
            spread = unary_union([g for _, _, g in pairs]) if pairs else None
            region = geom.outline(board, fallback=spread)
            outline_note = ("The file has no closed Edge.Cuts outline: the dielectric uses "
                            + ("the copper's bounding box grown by 1 mm." if spread is not None and not spread.is_empty
                               else "a 100 mm square at the origin."))
        local = {}
        for s in dielectrics:
            row = stack[s.name]
            material, record, source = _material(row, s.name, local)
            model["materials"][material] = record
            shape, count = _solid(region, round(s.z0, 9), s.thickness)
            if shape is None:
                continue
            vertices += count
            identity = part_id("die", s.name, taken)
            add(identity, shape, "dielectric", material, {
                "kind": "dielectric", "net": None, "layer": s.name, "layers": [s.name], "object_ids": {},
                "material": material, "material_source": source, "catalogue_id": row["catalogue_id"],
                "material_text": row["material_text"], "eps_r": s.eps_r, "loss_tangent": s.tan_d,
                "values_from": row["values_from"], "differences": row["differences"],
                "bounds_mm": _bounds(region, s.z0, s.z1), "area_mm2": region.area, "thickness_mm": s.thickness,
                "z_mm": [round(s.z0, 9), round(s.z1, 9)], "islands": len(_polygons(region)),
                "holes": sum(len(p.interiors) for p in _polygons(region))})
        if bounded and vertices > MAX_VERTICES:
            raise BrepRefused(f"These parts have more than {MAX_VERTICES} polygon vertices; narrow it with nets or "
                              "layers, or include_dielectric false")
    kinds = [row["kind"] for row in index["parts"].values()]
    index["counts"] = {"parts": len(kinds), "copper": kinds.count("copper"), "via": kinds.count("via"),
                       "dielectric": kinds.count("dielectric"), "vertices": vertices}
    index["outline_note"] = outline_note
    return model, index


def limitations(board, index):
    """Plain sentences naming what the document does not represent."""
    out = ["Not represented: footprint and component bodies, solder mask, silkscreen, paste and Edge.Cuts slots "
           "inside footprints other than as outline cut-outs.",
           "Copper is each net's merged flat copper on each layer (tracks, pads, via lands, zone fills, copper "
           "graphics) as the layer drawings use it; arcs and round pads are polygons with 8 segments per quarter "
           "circle, coordinates rounded to 1 nm.",
           "Via barrels are solid copper cylinders of the drill diameter between the outer faces of their first and "
           "last layers; plating thickness, through-hole pad barrels and the drilled holes in pads and dielectric "
           "are not represented. A barrel overlaps its via lands, which are part of the copper parts.",
           "Each dielectric layer is one homogeneous slab: the board outline with its cut-outs over that layer's "
           "thickness. Copper sits in its own z range between dielectrics; it is not embedded in prepreg.",
           "Material numbers are frequency-independent constants. Nothing here was solved or checked by a field "
           "solver; the HARP request still uses PEC copper and one homogeneous substrate."]
    if board.unfilled_zones:
        out.append(f"{board.unfilled_zones} zone(s) have no fill in the file and are not represented; refill the "
                   "zones in KiCad first.")
    if board.stack_assumed:
        out.append("The file gives no complete stackup; the stack and its FR4 numbers are assumed.")
    if index.get("outline_note"):
        out.append(index["outline_note"])
    return out


def model_document(board_or_app, *, board_id=None, revision=None, layers=None, nets=None, include_dielectric=True,
                   include_vias=True, max_parts=MAX_PARTS):
    """``{schema: metaclaw.board-brep/1, board_id, revision, units, frame, model, index, stack, limitations}``.

    ``model`` is the ``metaclaw.brep-model/1`` dict of ``board_model`` with the same options;
    ``stack`` the stack rows of ``materials.stack_materials``.
    """
    board, _ = _board(board_or_app)
    model, index = board_model(board_or_app, layers=layers, nets=nets, include_dielectric=include_dielectric,
                               include_vias=include_vias, max_parts=max_parts)
    stack = M.stack_materials(board)
    return {"schema": SCHEMA, "board_id": board_id,
            "revision": revision if revision is not None else getattr(board_or_app, "revision", None),
            "units": "mm", "frame": dict(FRAME), "model": model, "index": index, "stack": stack,
            "limitations": limitations(board, index)}
