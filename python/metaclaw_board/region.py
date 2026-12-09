"""Cut a piece of the board out around one net and decide where its ports go."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from shapely.geometry import Point
from shapely.ops import unary_union

from . import geom
from . import ports as port_objects

REF_NAME = re.compile(r"^/?(.*/)?[ADPR]?(GND|VSS|GROUND)[A-Z0-9_]*$", re.I)


def _natural(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def guess_reference(board):
    """Reference nets: names that look like ground, else the net with the largest zone fill."""
    named = [n for n in board.nets() if REF_NAME.match(n)]
    if named:
        return sorted(named)
    area = {}
    for f in board.fills:
        a = abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(f.pts, f.pts[1:] + f.pts[:1]))) / 2
        area[f.net] = area.get(f.net, 0.0) + a
    return [max(area, key=area.get)] if area else []


@dataclass
class Port:
    index: int
    name: str
    kind: str
    net: str
    layer: str
    x: float
    y: float
    width: float
    z0: float
    ref_layer: str | None
    connects: dict = field(default_factory=dict)


@dataclass
class Region:
    net: str
    ref_nets: list
    margin: float
    extent: object                      # shapely polygon, KiCad frame
    copper: dict                        # layer -> net -> geometry, clipped to the extent
    sig_layers: list
    ref_of: dict                        # signal layer -> {"kind", "layer", "h", "eps_r", "tan_d", "b"}
    ports: list
    barrels: list
    warnings: list
    hash: str = ""


def extract(board, net, reference=None, margin=None, z0=50.0):
    if net not in board.nets():
        raise KeyError(f"net {net!r} is not on this board")
    # WEB-041: explicit port objects of this net replace the ports found on component pads. Only an
    # imported board without port objects keeps the pad ports (and its region identity) unchanged.
    placed, unusable = port_objects.usable(board, net)
    ref_nets = list(reference) if reference else guess_reference(board)
    if placed and not reference:
        ref_nets = sorted(set(ref_nets) | {p.reference_net for p, _ in placed} - {net})
    if net in ref_nets:
        raise ValueError(f"{net} is a reference net. Pick a signal trace.")
    warnings = []
    tracks = [t for t in board.tracks if t.net == net]
    sel = geom.copper(board, nets=[net])
    G = unary_union([g for layer in sel.values() for g in layer.values()])
    if G.is_empty:
        raise ValueError(f"net {net!r} has no copper")
    sig_layers = [l for l in board.copper_layers if net in sel[l]]
    wmax = max([t.width for t in tracks] or [0.3])
    others = lambda l: [o for o in board.copper_layers if o != l]
    h0 = max((min((board.between(l, o)[0] for o in others(l)), default=1.0) for l in sig_layers), default=1.0)
    m = float(margin) if margin else max(5 * h0, 2 * wmax, 0.5)
    E = G.buffer(m, 8).intersection(geom.outline(board, fallback=G))
    if E.is_empty:
        E = G.buffer(m, 8)
    refc = geom.copper(board, nets=ref_nets, clip=E) if ref_nets else {l: {} for l in board.copper_layers}
    copper = {}
    for l in board.copper_layers:
        d = {}
        if net in sel[l]:
            d[net] = sel[l][net].intersection(E)
        d.update(refc[l])
        if d:
            copper[l] = d

    ref_of = {}
    for l in sig_layers:
        A = sel[l][net]
        zl = board.layer(l).z0
        found = {}
        for o in sorted(others(l), key=lambda o: board.between(l, o)[0]):
            if not refc[o]:
                continue
            cover = unary_union(list(refc[o].values())).intersection(A).area / max(A.area, 1e-12)
            side = "below" if board.layer(o).z0 < zl else "above"
            if cover >= 0.5 and side not in found:
                found[side] = (o, round(cover, 3))
        if not found:
            near = min(others(l), key=lambda o: board.between(l, o)[0], default=None)
            h, eps, tan = board.between(l, near) if near else (1.0, 4.5, 0.02)
            ref_of[l] = {"kind": "microstrip", "layer": None, "h": h, "eps_r": eps, "tan_d": tan, "cover": 0.0}
            warnings.append({"type": "no_reference", "layer": l,
                             "hint": "no reference copper covers this trace; check the reference nets or zone fills"})
            continue
        side = "below" if "below" in found else "above"
        o, cover = found[side]
        h, eps, tan = board.between(l, o)
        info = {"kind": "microstrip", "layer": o, "h": h, "eps_r": eps, "tan_d": tan, "cover": cover}
        if len(found) == 2:
            lo, hi = board.layer(found["below"][0]), board.layer(found["above"][0])
            info.update(kind="stripline", b=hi.z0 - lo.z1, layer_above=found["above"][0])
        ref_of[l] = info

    ends = [(t.layer, p) for t in tracks for p in (t.start, t.end)]
    by_part = {}
    for fp in board.footprints:
        for p in fp.pads:
            if p.net != net or not p.layers:
                continue
            g = geom.pad_polygon(fp, p).buffer(0.01)
            touched = any(l in p.layers and g.contains(Point(q)) for l, q in ends)
            by_part.setdefault(fp.ref or fp.uuid, []).append((not touched, _natural(p.number), fp, p))
    ports = []
    for key in ([] if placed or unusable else sorted(by_part, key=_natural)):
        _, _, fp, p = sorted(by_part[key], key=lambda a: a[:2])[0]       # one port per part: the pad a track reaches
        cx, cy = geom.pad_center(fp.x, fp.y, fp.angle, p.x, p.y)
        layer = next((l for l in p.layers if l in sig_layers), p.layers[0])
        other = [q.net for q in fp.pads if q.net != net]
        ports.append(Port(len(ports) + 1, f"pin:{fp.ref}.{p.number}", "pin", net, layer, round(cx, 6), round(cy, 6),
                          min(p.w, p.h), z0, (ref_of.get(layer) or {}).get("layer"),
                          {"part": fp.ref, "value": fp.value, "pads": len(fp.pads),
                           "other_net": other[0] if len(fp.pads) == 2 and other else None}))
    for p, axis in placed:
        connects = {"port": p.name, "id": p.id, "reference_net": p.reference_net}
        if p.axis:
            connects["axis"] = p.axis
        ports.append(Port(len(ports) + 1, f"port:{p.name}", "port", net, p.layer, round(p.x, 6), round(p.y, 6),
                          p.width, p.z0, p.reference_layer, connects))
    for p, problems in unusable:
        warnings.append({"type": "port_unusable", "port": p.name,
                         "hint": f"port {p.name} is not used: " + "; ".join(problems)})
    barrels = [{"net": v.net, "x": v.x, "y": v.y, "drill": v.drill, "layers": list(geom.via_layers(board, v))}
               for v in board.vias if (v.net == net or v.net in ref_nets) and E.contains(Point(v.x, v.y))]
    if any(b["net"] == net for b in barrels):
        warnings.append({"type": "has_barrels", "hint": "this net changes layers through vias; a planar-only field route cannot take it"})
    if len(ports) < 2:
        warnings.append({"type": "few_ports", "hint": "fewer than two usable ports are placed on this net, so there is no through path to show"
                         if placed or unusable else "fewer than two parts touch this net, so there is no through path to show"})
    if len(ports) > 8:
        warnings.append({"type": "many_ports", "hint": f"{len(ports)} ports mean {len(ports)} field runs"})
    if board.unfilled_zones:
        warnings.append({"type": "zones_not_filled", "hint": "refill zones with kicad-cli pcb drc --refill-zones --save-board"})
    if board.stack_assumed:
        warnings.append({"type": "stackup_assumed", "hint": "the board file has no stackup; FR-4 defaults are in use"})
    region = Region(net, ref_nets, m, E, copper, sig_layers, ref_of, ports, barrels, warnings)
    region.hash = hashlib.sha256(json.dumps(describe(board, region), sort_keys=True).encode()).hexdigest()[:16]
    return region


def describe(board, region, solver_frame=False):
    """The region as plain data. With solver_frame, y is negated so that z points up in a right-handed frame."""
    sy = -1.0 if solver_frame else 1.0

    def poly(g):
        return [[[[x, sy * y] for x, y in ring] for ring in p] for p in geom.rings(g)]
    return {
        "units": "mm", "frame": "solver" if solver_frame else "kicad", "net": region.net,
        "reference_nets": region.ref_nets, "margin": region.margin, "extent": poly(region.extent),
        "stack": [asdict(s) for s in board.stack],
        "copper": {l: {n: poly(g) for n, g in d.items()} for l, d in region.copper.items()},
        "barrels": [{**b, "y": sy * b["y"]} for b in region.barrels],
        "reference_of": region.ref_of,
        "ports": [{**asdict(p), "y": sy * p.y,
                   "z_signal": board.layer(p.layer).z0, "z_reference": board.layer(p.ref_layer).z1 if p.ref_layer else None}
                  for p in region.ports],
    }


def write_job(board, region, outdir, freqs, extra=None):
    """Write layers.json, ports.json and job.json for a field solver. Returns the directory."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    d = describe(board, region, solver_frame=True)
    ports = d.pop("ports")
    (out / "layers.json").write_text(json.dumps(d))
    (out / "ports.json").write_text(json.dumps(ports, indent=1))
    job = {"hash": region.hash, "board": str(board.path), "net": region.net,
           "frequency": {"f_min": float(freqs[0]), "f_max": float(freqs[-1]), "n_points": len(freqs)},
           "boundary": {"x": "open", "y": "open", "z_top": "open", "z_bottom": "open", "absorber": "pml"},
           "excite": "all", "warnings": region.warnings}
    job.update(extra or {})
    (out / "job.json").write_text(json.dumps(job, indent=1))
    return out
