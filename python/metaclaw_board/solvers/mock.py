"""Mock field solver: the selected net as a graph of ideal transmission lines.

It exists to exercise the whole pipeline without HARP. It has no coupling, no
radiation and no discontinuity models, so use it for plumbing and sanity only.
Each track uses the line model of :mod:`metaclaw_board.coplanar` when its
measured same-layer ground (``profiles``) is given, else microstrip/stripline.
"""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Point

from .. import geom
from ..coplanar import estimate
from ..stackup import C0, microstrip, stripline


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def _key(layer, p):
    return (layer, round(p[0], 3), round(p[1], 3))


def line_params(region, layer, width, profile=None, zones="fixed"):
    """(Z0 ohm, eps_eff, tan_d). ``profile`` is a :class:`coplanar.Profile` of the track (optional)."""
    info = region.ref_of.get(layer) or {"kind": "microstrip", "h": 1.0, "eps_r": 4.5, "tan_d": 0.02}
    if profile is not None:
        row = estimate(region, layer, width, profile, zones)
        return row["z0_ohm"], row["eps_eff"], info.get("tan_d", 0.0)
    if info.get("kind") == "stripline":
        z, ee = stripline(width, info["b"], info["eps_r"])
    else:
        z, ee = microstrip(width, info["h"], info["eps_r"])
    return z, ee, info.get("tan_d", 0.0)


def solve(board, region, freqs, profiles=None):
    """Returns (S of shape (F, N, N), meta). Port order is region.ports.

    ``profiles`` maps track uuid to its measured same-layer ground
    (``impedance.segment_profiles``); tracks without one use the strip alone.
    """
    profiles = profiles or {}
    net = region.net
    uf = _UF()
    tracks = [t for t in board.tracks if t.net == net]
    vias = [v for v in board.vias if v.net == net]
    pts = {}
    for t in tracks:
        pts.setdefault(t.layer, []).extend([(t.start, t.width), (t.end, t.width)])
    for v in vias:
        for l in geom.via_layers(board, v):
            pts.setdefault(l, []).append(((v.x, v.y), v.size))
            uf.union(_key(l, (v.x, v.y)), ("via", v.uuid or (v.x, v.y)))
    for port in region.ports:                       # WEB-041: a placed port is a point of its net's copper
        if port.kind == "port":
            pts.setdefault(port.layer, []).append(((port.x, port.y), port.width))
            uf.union(_key(port.layer, (port.x, port.y)), ("port", port.name))
    for l, lst in pts.items():                      # ends that overlap each other are one node
        for i, (p, wp) in enumerate(lst):
            for q, wq in lst[i + 1:]:
                if math.dist(p, q) <= min(wp, wq) / 2:
                    uf.union(_key(l, p), _key(l, q))
    pieces = []
    for t in tracks:
        a, b = t.start, t.end
        L = math.dist(a, b)
        if t.mid is not None or L < 1e-9:
            if geom.track_length(t) > 1e-9:
                pieces.append((t.layer, _key(t.layer, a), _key(t.layer, b), t.width, geom.track_length(t), t.uuid))
            continue
        cuts = {0.0: a, 1.0: b}
        for p, _ in pts.get(t.layer, []):           # a track end on the body of this track makes a T
            s = ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / (L * L)
            d = abs((p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])) / L
            if d <= t.width / 2 + 1e-6 and min(s, 1 - s) * L > 1e-3 and 0 < s < 1:
                q = (a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s)
                cuts[round(s, 9)] = q
                uf.union(_key(t.layer, q), _key(t.layer, p))
        order = sorted(cuts)
        for s0, s1 in zip(order, order[1:]):
            pieces.append((t.layer, _key(t.layer, cuts[s0]), _key(t.layer, cuts[s1]), t.width, (s1 - s0) * L, t.uuid))
    pad_node = {}
    for fp in board.footprints:
        for p in fp.pads:
            if p.net != net or not p.layers:
                continue
            node = ("pad", fp.ref or fp.uuid, p.number)
            pad_node[(fp.ref, p.number)] = node
            g = geom.pad_polygon(fp, p).buffer(0.01)
            for l in p.layers:
                for q, _ in pts.get(l, []):
                    if g.contains(Point(q)):
                        uf.union(node, _key(l, q))
    port_nodes = []
    for port in region.ports:
        if port.kind == "port":
            port_nodes.append(uf.find(("port", port.name)))
            continue
        ref, num = port.name.split(":", 1)[1].rsplit(".", 1)
        port_nodes.append(uf.find(pad_node.get((ref, num), ("pad", ref, num))))
    index = {}
    for n in port_nodes + [uf.find(k) for pc in pieces for k in pc[1:3]]:
        index.setdefault(n, len(index))
    f = np.maximum(np.asarray(freqs, dtype=float), 1.0)
    Y = np.zeros((len(f), len(index), len(index)), dtype=complex)
    Y[:, np.arange(len(index)), np.arange(len(index))] = 1e-12
    lines = []
    for layer, ka, kb, w, length, uuid in pieces:
        a, b = index[uf.find(ka)], index[uf.find(kb)]
        if a == b:
            continue
        z0, ee, tan = line_params(region, layer, w, profiles.get(uuid))
        gl = 1j * 2 * np.pi * f * math.sqrt(ee) / C0 * (1 - 0.5j * tan) * (length * 1e-3)
        yd, yo = 1 / (z0 * np.tanh(gl)), -1 / (z0 * np.sinh(gl))
        Y[:, a, a] += yd
        Y[:, b, b] += yd
        Y[:, a, b] += yo
        Y[:, b, a] += yo
        model = estimate(region, layer, w, profiles.get(uuid))["model"]
        lines.append({"layer": layer, "width": w, "length": round(length, 4), "z0": round(z0, 2), "eps_eff": round(ee, 3),
                      "segment": uuid, "model": model})
    p = [index[n] for n in port_nodes]
    Z = np.linalg.inv(Y)[:, p][:, :, p]
    zr = np.array([port.z0 for port in region.ports], dtype=float)
    sq = np.sqrt(zr)
    eye = np.eye(len(p))
    Zn = Z / sq[None, :, None] / sq[None, None, :]
    S = (Zn - eye) @ np.linalg.inv(Zn + eye)
    return S, {"solver": "mock", "nodes": len(index), "lines": lines}
