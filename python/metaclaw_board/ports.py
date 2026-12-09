"""Explicit 50-ohm port objects of a board (WEB-041, owner decision 2026-12-02).

A board created from a draft has no component pads, so the planners need ports that the user or the
assistant places: a lumped port on a track end, or on another pad-less copper point, of one net, with
its ground reference named as a net on another copper layer. No part is invented for it.

Each port is one text item of the board's own KiCad text, on the User.Comments layer (``Cmts.User``)::

    (gr_text "metaclaw.port/1 name=P1 net=RF layer=F.Cu width_mm=2.9 reference_net=GND reference_layer=B.Cu z0_ohm=50"
        (at 3 10 0) (layer "Cmts.User") (uuid "...") (effects (font (size 0.5 0.5) (thickness 0.08))
        (justify left bottom)))

The text's anchor ``(at x y)`` is the port position (KiCad frame, mm, y down); the fields after the
schema word are ``key=value`` pairs in the order above, with an optional ``axis=x|y`` last. KiCad 10
opens such a board, shows the text on the comments layer and keeps it when it saves the board
(kicad-cli 10.0.8, ``pcb drc --refill-zones --save-board``, checked 2026-12-01): moving the text in
KiCad moves the port. A board-level ``(property ...)`` is not kept by that save, which is why a text
item carries the port. A text on another layer, or one that does not start with the schema word, is
an ordinary text and never a port.

Nothing here edits a file: ``editing.Editor`` adds, changes and removes ports through the edit
engine's candidates and revisions (``add_port``, ``edit_port``, ``remove_port``).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

TEXT_SCHEMA = "metaclaw.port/1"
LAYER = "Cmts.User"
ROW_SCHEMA = "metaclaw.board-port/1"
DEFAULT_Z0_OHM = 50.0
Z0_RANGE = (1.0, 1000.0)
WIDTH_RANGE = (0.05, 100.0)          # the native port aperture bounds (harp_input)
AXES = ("x", "y")
MAX_PORTS = 32                       # the analytical model's port bound
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,31}\Z")
NET = re.compile(r"[^\s\"=]{1,200}\Z")
FIELDS = ("name", "net", "layer", "width_mm", "reference_net", "reference_layer", "z0_ohm")
OPTIONAL = ("axis",)
TOL = 1e-6


class PortTextError(ValueError):
    """A port text that does not follow ``metaclaw.port/1``; the message names the field."""


@dataclass
class PortObject:
    id: str                    # uuid of the text item
    name: str
    net: str
    layer: str
    x: float
    y: float
    width: float
    z0: float
    reference_net: str
    reference_layer: str
    axis: str | None = None
    error: str | None = None   # the text could not be read; the port is listed, never used

    def json(self):
        return {"id": self.id, "name": self.name, "net": self.net, "layer": self.layer,
                "position_mm": [self.x, self.y], "width_mm": self.width, "z0_ohm": self.z0,
                "reference": {"net": self.reference_net, "layer": self.reference_layer}, "axis": self.axis}


def fmt(value):
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def is_port_text(layer, text):
    return layer == LAYER and isinstance(text, str) and (text == TEXT_SCHEMA or text.startswith(TEXT_SCHEMA + " "))


def _number(fields, key, low, high):
    try:
        value = float(fields[key])
    except (KeyError, ValueError):
        raise PortTextError(f"{key} must be a number") from None
    if not math.isfinite(value) or not low <= value <= high:
        raise PortTextError(f"{key} must be from {fmt(low)} to {fmt(high)}")
    return value


def parse_fields(text):
    """The fields of a ``metaclaw.port/1`` text, checked for form (not against a board)."""
    words = text.split(" ")
    if words[0] != TEXT_SCHEMA:
        raise PortTextError(f"a port text starts with {TEXT_SCHEMA}")
    fields = {}
    for word in words[1:]:
        key, sep, value = word.partition("=")
        if not sep or not value:
            raise PortTextError(f"port field {word!r} is not key=value")
        if key not in FIELDS + OPTIONAL:
            raise PortTextError(f"unknown port field {key}")
        if key in fields:
            raise PortTextError(f"port field {key} is repeated")
        fields[key] = value
    missing = [key for key in FIELDS if key not in fields]
    if missing:
        raise PortTextError("port text lacks " + ", ".join(missing))
    if not NAME.fullmatch(fields["name"]):
        raise PortTextError("name must start with a letter and use at most 32 letters, digits and _.-")
    for key in ("net", "reference_net", "layer", "reference_layer"):
        if not NET.fullmatch(fields[key]):
            raise PortTextError(f"{key} must be a name without spaces, quotes or =")
    out = {"name": fields["name"], "net": fields["net"], "layer": fields["layer"],
           "width": _number(fields, "width_mm", *WIDTH_RANGE), "z0": _number(fields, "z0_ohm", *Z0_RANGE),
           "reference_net": fields["reference_net"], "reference_layer": fields["reference_layer"],
           "axis": fields.get("axis")}
    if out["axis"] is not None and out["axis"] not in AXES:
        raise PortTextError("axis must be x or y")
    return out


def format_text(name, net, layer, width, reference_net, reference_layer, z0=DEFAULT_Z0_OHM, axis=None):
    """The ``metaclaw.port/1`` text of one port; ``parse_fields`` reads it back exactly."""
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise PortTextError("name must start with a letter and use at most 32 letters, digits and _.-")
    for key, value in (("net", net), ("layer", layer), ("reference_net", reference_net),
                       ("reference_layer", reference_layer)):
        if not isinstance(value, str) or not NET.fullmatch(value):
            raise PortTextError(f"{key} must be a name without spaces, quotes or =")
    text = (f"{TEXT_SCHEMA} name={name} net={net} layer={layer} width_mm={fmt(width)} "
            f"reference_net={reference_net} reference_layer={reference_layer} z0_ohm={fmt(z0)}")
    if axis is not None:
        text += f" axis={axis}"
    parse_fields(text)                      # never write a text this module would not read
    return text


def read(text, at, identity):
    """The port of one text item on ``LAYER`` (``at`` its anchor numbers); a malformed text keeps its error."""
    x, y = (at + [0.0, 0.0])[:2] if at else (0.0, 0.0)
    try:
        f = parse_fields(text)
    except PortTextError as exc:
        name = next((w[5:] for w in text.split(" ") if w.startswith("name=")), "") or identity[:8]
        return PortObject(identity, name, "", "", x, y, 0.0, DEFAULT_Z0_OHM, "", "", None, str(exc))
    return PortObject(identity, f["name"], f["net"], f["layer"], x, y, f["width"], f["z0"],
                      f["reference_net"], f["reference_layer"], f["axis"])


def node_text(identity, x, y, text, id_key="uuid"):
    """One ``gr_text`` item (LF line ends, KiCad 10's layout) for ``edit.Document.parse_block``."""
    from .sexpr import quote
    return (f"(gr_text {quote(text)}\n\t\t(at {fmt(x)} {fmt(y)} 0)\n\t\t(layer \"{LAYER}\")\n"
            f"\t\t({id_key} \"{identity}\")\n\t\t(effects\n\t\t\t(font\n\t\t\t\t(size 0.5 0.5)\n"
            "\t\t\t\t(thickness 0.08)\n\t\t\t)\n\t\t\t(justify left bottom)\n\t\t)\n\t)")


# ---- geometry and validation ------------------------------------------------------------------

def track_axis(board, net, layer, x, y):
    """The axis harp.prepare gives a port here: that of the nearest track end of the net on the layer."""
    tracks = [t for t in board.tracks if t.net == net and t.layer == layer]
    nearest = min(tracks, key=lambda t: min((px - x) ** 2 + (py - y) ** 2 for px, py in (t.start, t.end)),
                  default=None)
    if nearest is None:
        return "x"
    return "y" if abs(nearest.end[1] - nearest.start[1]) > abs(nearest.end[0] - nearest.start[0]) else "x"


def aperture(x, y, width, axis):
    """The port's aperture line (as solvers.harp._aperture): across the line, ``width`` long."""
    from shapely.geometry import LineString
    half = width / 2
    return (LineString([(x, y - half), (x, y + half)]) if axis == "x"
            else LineString([(x - half, y), (x + half, y)]))


def track_end(board, net, layer, x, y):
    """The track of the net on the layer that ends at (x, y) (within half its width), or None."""
    best = None
    for t in board.tracks:
        if t.net != net or t.layer != layer:
            continue
        for px, py in (t.start, t.end):
            d = math.hypot(px - x, py - y)
            if d <= t.width / 2 + TOL and (best is None or d < best[0]):
                best = (d, t)
    return best[1] if best else None


def known_nets(board):
    """The board's nets, with the nets of zones KiCad has not filled yet (a created board's ground)."""
    return set(board.nets()) | {z.net for z in getattr(board, "zone_outlines", ()) if z.net}


def zone_outlines(board, net, layer):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    shapes = [Polygon(z.pts).buffer(0) for z in getattr(board, "zone_outlines", ())
              if z.net == net and layer in z.layers and len(z.pts) >= 3]
    return unary_union(shapes) if shapes else None


class _Copper:
    """Merged copper of the nets the ports name, computed once per board."""

    def __init__(self, board, nets):
        from . import geom
        self.by_layer = geom.copper(board, nets=sorted(n for n in nets if n))

    def of(self, layer, net):
        return self.by_layer.get(layer, {}).get(net)


def check(board, port, copper=None, others=()):
    """Problems of one port on ``board`` (empty when it is usable) and what was found.

    A port is usable when its text reads, its name is unique, its net and reference net are
    different nets of the board on two different copper layers, its aperture (``width`` across
    the line, along ``axis``) lies on copper of its net, and copper or a zone outline of the
    reference net lies under that aperture on the reference layer. A zone outline that is not
    filled yet counts as reachable: KiCad fills it on the next refill (the port edits refill
    by default while the board has unfilled zones).
    """
    found = {"axis": None, "track": None, "at_track_end": False, "reference_found": None}
    if port.error:
        return [port.error], found
    problems = []
    if not NAME.fullmatch(port.name):
        problems.append("name must start with a letter and use at most 32 letters, digits and _.-")
    if any(o is not port and o.name == port.name for o in others):
        problems.append(f"name {port.name} is used by another port")
    nets = known_nets(board)
    layers = list(board.copper_layers)
    if port.net not in nets:
        problems.append(f"net {port.net} is not on this board")
    if port.reference_net not in nets:
        problems.append(f"reference net {port.reference_net} is not on this board")
    if port.net == port.reference_net:
        problems.append("the reference net must differ from the port's net")
    if port.layer not in layers:
        problems.append(f"layer {port.layer} is not a copper layer of this board ({', '.join(layers)})")
    if port.reference_layer not in layers:
        problems.append(f"reference layer {port.reference_layer} is not a copper layer of this board")
    if port.layer == port.reference_layer:
        problems.append("the reference layer must differ from the port's layer")
    if not WIDTH_RANGE[0] <= port.width <= WIDTH_RANGE[1]:
        problems.append(f"width_mm must be from {fmt(WIDTH_RANGE[0])} to {fmt(WIDTH_RANGE[1])}")
    if not Z0_RANGE[0] <= port.z0 <= Z0_RANGE[1]:
        problems.append(f"z0_ohm must be from {fmt(Z0_RANGE[0])} to {fmt(Z0_RANGE[1])}")
    if any(o is not port and not o.error and o.layer == port.layer
           and math.hypot(o.x - port.x, o.y - port.y) < TOL for o in others):
        problems.append("another port is at the same point on the same layer")
    if problems:
        return problems, found
    axis = port.axis or track_axis(board, port.net, port.layer, port.x, port.y)
    found["axis"] = axis
    end = track_end(board, port.net, port.layer, port.x, port.y)
    found["track"], found["at_track_end"] = (end.uuid if end else None), end is not None
    copper = copper or _Copper(board, {port.net, port.reference_net})
    line = aperture(port.x, port.y, port.width, axis)
    metal = copper.of(port.layer, port.net)
    if metal is None or not metal.buffer(TOL).covers(line):
        problems.append(f"the port's {fmt(port.width)} mm aperture (axis {axis}) at ({fmt(port.x)}, {fmt(port.y)}) "
                        f"mm is not fully on copper of {port.net} on {port.layer}")
    ground = copper.of(port.reference_layer, port.reference_net)
    if ground is not None and ground.buffer(TOL).covers(line):
        found["reference_found"] = "copper"
    else:
        outline = zone_outlines(board, port.reference_net, port.reference_layer)
        if outline is not None and outline.buffer(TOL).covers(line):
            found["reference_found"] = "zone_outline"
        else:
            problems.append(f"no copper or zone of {port.reference_net} on {port.reference_layer} lies under the "
                            "port's aperture")
    return problems, found


def rows(board):
    """One ``metaclaw.board-port/1`` row per port object of the board, in name order, with its problems."""
    ports = list(getattr(board, "ports", ()))
    if not ports:
        return []
    copper = _Copper(board, {n for p in ports if not p.error for n in (p.net, p.reference_net)})
    out = []
    for port in sorted(ports, key=lambda p: (p.name, p.id)):
        problems, found = check(board, port, copper, ports)
        row = {"schema": ROW_SCHEMA, **port.json(), **found, "usable": not problems, "problems": problems}
        if found["reference_found"] == "zone_outline":
            row["note"] = (f"the {port.reference_net} zone on {port.reference_layer} is not filled yet; "
                           "an edit with zones refill fills it")
        out.append(row)
    return out


def usable(board, net):
    """The usable port objects of ``net``, in name order, with their axis: [(PortObject, axis)]."""
    ports = list(getattr(board, "ports", ()))
    mine = [p for p in ports if p.net == net]
    if not mine:
        return [], []
    copper = _Copper(board, {n for p in mine if not p.error for n in (p.net, p.reference_net)})
    good, bad = [], []
    for port in sorted(mine, key=lambda p: (p.name, p.id)):
        problems, found = check(board, port, copper, ports)
        (bad if problems else good).append((port, found["axis"], problems))
    return [(p, axis) for p, axis, _ in good], [(p, problems) for p, _, problems in bad]
