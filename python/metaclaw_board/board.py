"""Version-tolerant reader for KiCad board files (.kicad_pcb, KiCad 6 to 10).

Reads only what the simulation path needs. Token names that changed between
KiCad versions (tstamp/uuid, fp_text/property, the three forms of net) are
handled here and nowhere else.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import ports as port_objects
from .sexpr import Atom, Node, parse


@dataclass
class Track:
    uuid: str
    net: str
    layer: str
    width: float
    start: tuple
    end: tuple
    mid: tuple | None = None          # set for arcs


@dataclass
class Via:
    uuid: str
    net: str
    x: float
    y: float
    size: float
    drill: float
    layers: tuple


@dataclass
class Pad:
    ref: str
    number: str
    net: str
    kind: str
    shape: str
    x: float
    y: float
    angle: float
    w: float
    h: float
    layers: tuple
    drill: float = 0.0
    rratio: float = 0.25
    polys: list = field(default_factory=list)     # custom pad polygons, pad-local


@dataclass
class Footprint:
    uuid: str
    ref: str
    value: str
    x: float
    y: float
    angle: float
    side: str
    pads: list = field(default_factory=list)
    polys: list = field(default_factory=list)     # (layer, points) copper graphics, footprint-local


@dataclass
class Fill:
    net: str
    layer: str
    pts: list


@dataclass
class ZoneOutline:
    """The outline of a zone as drawn, filled or not (WEB-041: a port's reference may be a zone KiCad has not filled yet)."""
    uuid: str
    net: str
    layers: tuple
    pts: list


@dataclass
class StackLayer:
    name: str
    kind: str                 # copper | dielectric | other
    thickness: float
    material: str = ""
    eps_r: float = 1.0
    tan_d: float = 0.0
    z0: float = 0.0
    z1: float = 0.0


def _nums(node):
    """Numeric atoms of a node, in order. Skips words such as 'locked'."""
    out = []
    if node is None:
        return out
    for a in node.items[1:]:
        if isinstance(a, Atom) and not a.quoted:
            try:
                out.append(float(a.text))
            except ValueError:
                pass
    return out


def arc_points(start, mid, end, err=0.005):
    """Points along the circular arc through three points, chord error <= err (mm)."""
    (x1, y1), (x2, y2), (x3, y3) = start, mid, end
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-12:
        return [start, end]
    ux = ((x1 * x1 + y1 * y1) * (y2 - y3) + (x2 * x2 + y2 * y2) * (y3 - y1) + (x3 * x3 + y3 * y3) * (y1 - y2)) / d
    uy = ((x1 * x1 + y1 * y1) * (x3 - x2) + (x2 * x2 + y2 * y2) * (x1 - x3) + (x3 * x3 + y3 * y3) * (x2 - x1)) / d
    r = math.hypot(x1 - ux, y1 - uy)
    a1, a2, a3 = (math.atan2(y - uy, x - ux) for x, y in (start, mid, end))
    two_pi = 2 * math.pi
    sweep = (a3 - a1) % two_pi
    if (a2 - a1) % two_pi > sweep:            # mid is not on the counter-clockwise path
        sweep -= two_pi
    step = 2 * math.acos(max(-1.0, 1 - err / r)) if r > err else math.pi / 4
    n = max(2, int(math.ceil(abs(sweep) / max(step, 1e-6))))
    return [(ux + r * math.cos(a1 + sweep * i / n), uy + r * math.sin(a1 + sweep * i / n)) for i in range(n + 1)]


class Board:
    def __init__(self, path, text=None):
        """Read ``path``; ``text`` supplies the exact file content instead (edit revisions)."""
        self._load(path, *parse(Path(path).read_text(encoding="utf-8") if text is None else text))

    @classmethod
    def from_tree(cls, path, root, tail="", base=None):
        """Board read from an already parsed tree (``sexpr.parse``); the tree is read, never changed.

        ``base`` is a board whose tree shares top-level nodes with this one (an
        edited ``Document.fork``): the items it read from a node that is the
        very same object are taken over instead of being read again, when the
        net table and the copper layers are equal. Everything else is read.
        """
        self = cls.__new__(cls)
        self._load(path, root, tail, base)
        return self

    def _load(self, path, root, tail, base=None):
        self.path = Path(path)
        self.root, self.tail = root, tail
        if self.root.head != "kicad_pcb":
            raise ValueError(f"{path} is not a KiCad board file")
        v = self.root.find("version")
        self.version = int(v.vals()[0]) if v is not None else 0
        self._nets = {}
        for n in self.root.find_all("net"):
            vals = n.vals()
            if len(vals) >= 2 and vals[0].lstrip("-").isdigit():
                self._nets[int(vals[0])] = vals[1]
        self.copper_layers = self._copper_layers()
        self.stack, self.stack_assumed = self._stackup()
        self.tracks, self.vias, self.footprints, self.fills, self.edges = [], [], [], [], []
        self.unfilled_zones = 0
        self.ports, self.zone_outlines = [], []       # WEB-041 port objects (ports.py) and zone outlines
        self._by_node = {}            # id(top-level node) -> (node, the items read from it)
        reuse = {}
        if (base is not None and base._nets == self._nets and list(base.copper_layers) == list(self.copper_layers)):
            reuse = base._by_node
        self._read_items(reuse)

    # ---- helpers -------------------------------------------------------
    def _net_of(self, node):
        n = node.find("net")
        if n is None:
            nn = node.find("net_name")
            return nn.vals()[0] if nn is not None and nn.vals() else ""
        atoms = [a for a in n.items[1:] if isinstance(a, Atom)]
        if not atoms:
            return ""
        if len(atoms) >= 2:
            return atoms[1].value
        a = atoms[0]
        if a.quoted:
            return a.value
        try:
            return self._nets.get(int(a.text), "")
        except ValueError:
            return a.value

    @staticmethod
    def _uuid(node):
        for key in ("uuid", "tstamp"):
            c = node.find(key)
            if c is not None and c.vals():
                return c.vals()[0]
        return ""

    @staticmethod
    def _pts(node):
        out = []
        pts = node.find("pts")
        if pts is None:
            return out
        for c in pts.items[1:]:
            if not isinstance(c, Node):
                continue
            if c.head == "xy":
                x, y = _nums(c)[:2]
                out.append((x, y))
            elif c.head == "arc":
                s, m, e = (tuple(_nums(c.find(k))[:2]) for k in ("start", "mid", "end"))
                out.extend(arc_points(s, m, e))
        return out

    def _copper_layers(self):
        names = []
        layers = self.root.find("layers")
        for l in (layers.items[1:] if layers is not None else []):
            if isinstance(l, Node) and len(l.items) > 1 and isinstance(l.items[1], Atom):
                name = l.items[1].value
                if name.endswith(".Cu"):
                    names.append(name)

        def key(n):
            if n == "F.Cu":
                return 0
            if n == "B.Cu":
                return 10 ** 6
            m = re.match(r"In(\d+)\.Cu", n)
            return int(m.group(1)) if m else 10 ** 5
        return sorted(names, key=key) or ["F.Cu", "B.Cu"]

    def _expand_layers(self, names):
        out = []
        for n in names:
            if n in ("*.Cu", "F&B.Cu"):
                out.extend(self.copper_layers if n == "*.Cu" else ["F.Cu", "B.Cu"])
            elif n.endswith(".Cu"):
                out.append(n)
        return tuple(dict.fromkeys(out))

    def _stackup(self):
        stack, assumed = [], False
        setup = self.root.find("setup")
        su = setup.find("stackup") if setup is not None else None
        if su is not None:
            for l in su.find_all("layer"):
                name = l.vals()[0] if l.vals() else ""
                typ = (l.find("type").vals() or [""])[0].lower() if l.find("type") is not None else ""
                th = sum(_nums(t)[0] for t in l.find_all("thickness") if _nums(t))
                kind = "copper" if "copper" in typ else "dielectric" if typ in ("core", "prepreg") else "other"
                mat = (l.find("material").vals() or [""])[0] if l.find("material") is not None else ""
                eps = (_nums(l.find("epsilon_r")) or [4.5 if kind == "dielectric" else 1.0])[0]
                tan = (_nums(l.find("loss_tangent")) or [0.02 if kind == "dielectric" else 0.0])[0]
                if kind != "other":
                    stack.append(StackLayer(name, kind, th or (0.035 if kind == "copper" else 0.2), mat, eps, tan))
        if sum(1 for s in stack if s.kind == "copper") != len(self.copper_layers) or not stack:
            assumed = True
            n = len(self.copper_layers)
            gen = self.root.find("general")
            total = (_nums(gen.find("thickness")) or [1.6])[0] if gen is not None and gen.find("thickness") is not None else 1.6
            die = max(0.05, (total - n * 0.035) / max(1, n - 1))
            stack = []
            for i, name in enumerate(self.copper_layers):
                stack.append(StackLayer(name, "copper", 0.035))
                if i < n - 1:
                    stack.append(StackLayer(f"dielectric {i + 1}", "dielectric", die, "FR4", 4.5, 0.02))
        z = 0.0
        for s in reversed(stack):               # z = 0 at the bottom face of the lowest copper
            s.z0, s.z1 = z, z + s.thickness
            z = s.z1
        return stack, assumed

    def _pad(self, p, ref):
        atoms = [a.value for a in p.items[1:] if isinstance(a, Atom)]
        number, kind, shape = (atoms + ["", "", ""])[:3]
        at = _nums(p.find("at"))
        size = _nums(p.find("size")) or [0.0, 0.0]
        drill = (_nums(p.find("drill")) or [0.0])[0]
        layers = self._expand_layers(p.find("layers").vals() if p.find("layers") is not None else [])
        rr = (_nums(p.find("roundrect_rratio")) or [0.25])[0]
        polys = []
        prim = p.find("primitives")
        if prim is not None:
            for g in prim.find_all("gr_poly"):
                pts = self._pts(g)
                if len(pts) >= 3:
                    polys.append(pts)
        return Pad(ref, number, self._net_of(p), kind, shape, at[0], at[1], at[2] if len(at) > 2 else 0.0,
                   size[0], size[1] if len(size) > 1 else size[0], layers, drill, rr, polys)

    def _read_items(self, reuse=None):
        lists = ("tracks", "vias", "footprints", "fills", "edges", "ports", "zone_outlines")
        for c in self.root.items[1:]:
            if not isinstance(c, Node):
                continue
            hit = reuse.get(id(c)) if reuse else None
            if hit is not None and hit[0] is c:
                for name, items in zip(lists, hit[1]):
                    getattr(self, name).extend(items)
                self.unfilled_zones += hit[2]
                self._by_node[id(c)] = hit
                continue
            marks = [len(getattr(self, name)) for name in lists] + [self.unfilled_zones]
            self._read_item(c)
            self._by_node[id(c)] = (c, tuple(getattr(self, name)[mark:] for name, mark in zip(lists, marks)),
                                    self.unfilled_zones - marks[-1])

    def _read_item(self, c):
        """Read one top-level node into the item lists."""
        h = c.head
        if h == "segment":
            self.tracks.append(Track(self._uuid(c), self._net_of(c), c.find("layer").vals()[0],
                                     _nums(c.find("width"))[0], tuple(_nums(c.find("start"))[:2]),
                                     tuple(_nums(c.find("end"))[:2])))
        elif h == "arc":
            self.tracks.append(Track(self._uuid(c), self._net_of(c), c.find("layer").vals()[0],
                                     _nums(c.find("width"))[0], tuple(_nums(c.find("start"))[:2]),
                                     tuple(_nums(c.find("end"))[:2]), tuple(_nums(c.find("mid"))[:2])))
        elif h == "via":
            at = _nums(c.find("at"))
            lay = self._expand_layers(c.find("layers").vals()) if c.find("layers") is not None else ()
            self.vias.append(Via(self._uuid(c), self._net_of(c), at[0], at[1], (_nums(c.find("size")) or [0.6])[0],
                                 (_nums(c.find("drill")) or [0.3])[0], lay or (self.copper_layers[0], self.copper_layers[-1])))
        elif h == "footprint":
            self._footprint(c)
        elif h == "zone":
            if c.find("keepout") is not None:
                return
            nn = c.find("net_name")
            net = nn.vals()[0] if nn is not None and nn.vals() else self._net_of(c)
            fps = c.find_all("filled_polygon")
            if not fps:
                self.unfilled_zones += 1
            outline = c.find("polygon")
            if outline is not None:
                zone_layers = c.find("layers")
                names = (zone_layers.vals() if zone_layers is not None
                         else c.find("layer").vals()[:1] if c.find("layer") is not None else [])
                pts = self._pts(outline)
                if len(pts) >= 3:
                    self.zone_outlines.append(ZoneOutline(self._uuid(c), net, self._expand_layers(names), pts))
            for fp in fps:
                pts = self._pts(fp)
                if len(pts) >= 3 and fp.find("layer") is not None:
                    self.fills.append(Fill(net, fp.find("layer").vals()[0], pts))
        elif h == "gr_text":
            layer = c.find("layer").vals()[0] if c.find("layer") is not None else ""
            text = (c.vals() or [""])[0]
            if port_objects.is_port_text(layer, text):
                self.ports.append(port_objects.read(text, _nums(c.find("at")), self._uuid(c)))
                return
            cache = c.find("render_cache")
            # KiCad stores outline-font glyphs in absolute board coordinates,
            # including their rotation and holes (linked contours).
            if layer.endswith(".Cu") and cache is not None:
                for polygon in cache.find_all("polygon"):
                    pts = self._pts(polygon)
                    if len(pts) >= 3:
                        self.fills.append(Fill(self._net_of(c), layer, pts))
        elif h in ("gr_line", "gr_arc", "gr_rect", "gr_circle", "gr_poly"):
            layer = c.find("layer").vals()[0] if c.find("layer") is not None else ""
            if layer == "Edge.Cuts":
                if h == "gr_line":
                    self.edges.append(("line", tuple(_nums(c.find("start"))[:2]), tuple(_nums(c.find("end"))[:2])))
                elif h == "gr_arc" and c.find("mid") is not None:
                    self.edges.append(("arc", tuple(_nums(c.find("start"))[:2]), tuple(_nums(c.find("mid"))[:2]),
                                       tuple(_nums(c.find("end"))[:2])))
                elif h == "gr_rect":
                    self.edges.append(("rect", tuple(_nums(c.find("start"))[:2]), tuple(_nums(c.find("end"))[:2])))
                elif h == "gr_circle":
                    self.edges.append(("circle", tuple(_nums(c.find("center"))[:2]), tuple(_nums(c.find("end"))[:2])))
                elif h == "gr_poly":
                    self.edges.append(("poly", self._pts(c)))
            elif layer.endswith(".Cu") and h == "gr_poly":
                pts = self._pts(c)
                if len(pts) >= 3:
                    self.fills.append(Fill(self._net_of(c), layer, pts))

    def _footprint(self, f):
        at = _nums(f.find("at"))
        ref = value = ""
        for pr in f.find_all("property"):
            v = pr.vals()
            if len(v) >= 2 and v[0] == "Reference":
                ref = v[1]
            elif len(v) >= 2 and v[0] == "Value":
                value = v[1]
        for t in f.find_all("fp_text"):
            v = t.vals()
            if len(v) >= 2 and v[0] == "reference":
                ref = ref or v[1]
            elif len(v) >= 2 and v[0] == "value":
                value = value or v[1]
        fp = Footprint(self._uuid(f), ref, value, at[0], at[1], at[2] if len(at) > 2 else 0.0,
                       f.find("layer").vals()[0] if f.find("layer") is not None else "F.Cu")
        for p in f.find_all("pad"):
            fp.pads.append(self._pad(p, ref))
        for g in f.find_all("fp_poly"):
            layer = g.find("layer").vals()[0] if g.find("layer") is not None else ""
            pts = self._pts(g)
            if layer.endswith(".Cu") and len(pts) >= 3:
                fp.polys.append((layer, pts))
        self.footprints.append(fp)

    # ---- queries -------------------------------------------------------
    def nets(self):
        names = {t.net for t in self.tracks} | {f.net for f in self.fills}
        names |= {p.net for fp in self.footprints for p in fp.pads}
        return sorted(n for n in names if n)

    def layer(self, name):
        return next(s for s in self.stack if s.name == name)

    def between(self, a, b):
        """Dielectric between the facing faces of copper layers a and b: (height, eps_r, tan_d)."""
        la, lb = self.layer(a), self.layer(b)
        lo, hi = (la, lb) if la.z0 < lb.z0 else (lb, la)
        die = [s for s in self.stack if s.kind == "dielectric" and s.z0 >= lo.z1 - 1e-9 and s.z1 <= hi.z0 + 1e-9]
        h = hi.z0 - lo.z1
        if not die or h <= 0:
            return max(h, 1e-3), 4.5, 0.02
        t = sum(s.thickness for s in die)
        eps = t / sum(s.thickness / s.eps_r for s in die)       # slabs in series
        tan = sum(s.thickness * s.tan_d for s in die) / t
        return h, eps, tan
