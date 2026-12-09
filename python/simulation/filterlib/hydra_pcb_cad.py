"""Hydra-6 PCB copper audit, topology-from-copper check and KiCad round trip (FIL-005).

:mod:`filterlib.hydra_pcb` realizes the Hydra-6 three-path filter as drawn microstrip copper on the PLA stackup,
and :mod:`filterlib.branched_studio` reads its YAML/DXF exports back.  This module adds the checks that look at
the *copper itself* rather than at the engine's design record:

* :func:`audit_copper` - every polygon is a closed, simple, positive-area orthogonal outline inside the board;
  the copper splits into the six galvanic nets of a three-path, two-cross-line board (input, output, Ax, Cx,
  Ay+By, Bx+Cy); the clearance between nets is at least the engine's coupled-gap floor; every close approach of
  two nets that is *not* one of the drawn coupled sections is listed as an unmodelled proximity.
* :func:`coupling_graph` / :func:`topology_check` - the resonator graph extracted from copper only (galvanic
  islands with the cross lines removed are the nodes; long facing edges within the coupled-gap range are
  edge couplings; each cross line is a galvanic edge between the two islands it lands on) is tested for
  labelled graph isomorphism against the Ay-By + Bx-Cy Hydra-6 graph of ``hydra_pcb.TOPOLOGY_DECISION``.
* :func:`kicad_pcb_text` / :func:`read_kicad_pcb` - a KiCad ``.kicad_pcb`` board (PLA stackup, F.Cu copper as
  filled polygons on their nets, B.Cu ground, Edge.Cuts outline, one group per DXF-style copper layer name) and
  a reader that reconstructs the design from that copper through ``branched_studio.read_candidate_geometry``.
  The reader also checks the nets: each galvanic F.Cu island carries exactly one net and no net spans two islands.
* :func:`kicad_cli_check` - when a local ``kicad-cli`` exists, KiCad itself loads the board, runs DRC (no
  unconnected item on the true board; copper reaching the edge is expected only for the two edge-launched feeds
  and the ground) and writes Gerbers; the F.Cu Gerber regions are compared with the drawn polygons.  KiCad 10 DRC
  is not net or clearance evidence for graphic copper: it does not test clearance between two copper graphic
  shapes, and it merges touching graphic copper whatever its net (a polygon moved to another net was reported in
  4 of 74 cases, and not repeatably).  Net evidence is :func:`read_kicad_pcb`; clearance is :func:`audit_copper`.
* :func:`response_metrics` - passivity, reciprocity, insertion/return loss, dissipation and sampled nulls of the
  geometry-derived engine response.

Evidence level: software / structural checks of the drawn copper and the quasi-static component model.  Nothing
here is full-wave or measured, and an unmodelled proximity is a reported model limit, not a solved coupling.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import branched_studio as studio

__all__ = [
    "KICAD_FORMAT_VERSION", "EXPECTED_NETS", "audit_copper", "coupling_graph", "expected_graph", "topology_check",
    "kicad_pcb_text", "kicad_project_text", "read_kicad_pcb", "find_kicad_cli", "kicad_cli_check",
    "parse_gerber_regions", "response_metrics",
]

KICAD_FORMAT_VERSION = 20240108   # KiCad 8 board format; KiCad 9/10 load and upgrade it
KICAD_ORIGIN_MM = (20.0, 20.0)   # board lower-left corner on the KiCad sheet (KiCad y grows downward)
COORD_DECIMALS = 6               # KiCad stores nanometres: six decimals in mm are exact
GERBER_TOL_MM = 2e-6             # Gerber 4.6 mm coordinates resolve 1 nm; allow two
NODE_ORDER = ("S", "Ax", "Ay", "Bx", "By", "Cx", "Cy", "L")
PATH_LETTERS = ("A", "B", "C")
# Galvanic nets of a drawn three-path board with cross lines Ay-By and Bx-Cy.
EXPECTED_NETS = ("IN", "OUT", "RES_AX", "RES_CX", "RES_AY_BY", "RES_BX_CY")
_EPS = 1e-9


# ---------------------------------------------------------------------------
# Rectangles and galvanic islands
# ---------------------------------------------------------------------------

def _rect(points: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return min(xs), max(xs), min(ys), max(ys)


def _polygon_checks(points: Sequence[Sequence[float]]) -> list[str]:
    """Defects of one copper outline: open/short rings, self-intersection, zero area, non-orthogonal edges."""
    from shapely.geometry import LinearRing, Polygon

    problems: list[str] = []
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) < 4:
        return [f"{len(pts)} vertices"]
    if not all(math.isfinite(v) for p in pts for v in p):
        return ["nonfinite vertex"]
    ring = LinearRing(pts)
    if not ring.is_simple:
        problems.append("self-intersecting outline")
    poly = Polygon(pts)
    if not poly.is_valid:
        problems.append("invalid polygon")
    if poly.area <= _EPS:
        problems.append("zero area")
    for a, b in zip(pts, pts[1:] + pts[:1]):
        if abs(a[0] - b[0]) > _EPS and abs(a[1] - b[1]) > _EPS:
            problems.append("non-orthogonal edge")
            break
    return problems


def _touch(a: tuple[float, float, float, float], b: tuple[float, float, float, float], tol: float = 1e-7) -> bool:
    """Closed rectangles share area or a boundary segment (corner-only contact is not a galvanic joint)."""
    ox = min(a[1], b[1]) - max(a[0], b[0])
    oy = min(a[3], b[3]) - max(a[2], b[2])
    return ox >= -tol and oy >= -tol and (ox > tol or oy > tol)


def _islands(rects: Sequence[tuple[float, float, float, float]], members: Iterable[int]) -> list[list[int]]:
    """Connected components (union-find) of the given rectangle indices under galvanic contact."""
    idx = sorted(members)
    parent = {i: i for i in idx}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for n, i in enumerate(idx):
        for j in idx[n + 1:]:
            if _touch(rects[i], rects[j]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in idx:
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def _facing(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float] | None:
    """(gap, facing length) of two disjoint axis-aligned rectangles that face each other along one axis."""
    ox = min(a[1], b[1]) - max(a[0], b[0])
    oy = min(a[3], b[3]) - max(a[2], b[2])
    if ox > _EPS and oy < -_EPS:
        return -oy, ox
    if oy > _EPS and ox < -_EPS:
        return -ox, oy
    return None


def _min_distance(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    dx = max(0.0, max(a[0], b[0]) - min(a[1], b[1]))
    dy = max(0.0, max(a[2], b[2]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def _quarter_wave_mm(substrate: Mapping[str, Any], f0_hz: float) -> float:
    """Guided quarter wave from the quasi-TEM average permittivity (er + 1) / 2; used only as a length scale."""
    eeff = (float(substrate["er"]) + 1.0) / 2.0
    return 299792458.0 / (f0_hz * math.sqrt(eeff)) / 4.0 * 1e3


def _terminal(rects, island, board, ports) -> str | None:
    w = float(board["width_mm"])
    for port in ports:
        for i in island:
            x0, x1, y0, y1 = rects[i]
            if abs(float(port["x"]) - (0.0 if port["x"] < w / 2 else w)) > 1e-6:
                continue
            on_edge = (abs(x0 - float(port["x"])) < 1e-6) or (abs(x1 - float(port["x"])) < 1e-6)
            if on_edge and y0 - 1e-6 <= float(port["y"]) <= y1 + 1e-6:
                return "S" if port["name"] == "P1" else "L"
    return None


# ---------------------------------------------------------------------------
# Coupling graph from copper
# ---------------------------------------------------------------------------

def coupling_graph(geometry: Mapping[str, Any], *, f0_hz: float, max_gap_mm: float = studio.GAP_MAX_MM,
                   min_facing_fraction: float = 0.5):
    """Resonator coupling graph of drawn copper (``networkx.Graph``).

    Nodes are the galvanic islands left when the cross-coupling lines are removed; the islands touching the P1/P2
    port points are the terminals ``S``/``L``.  An *edge coupling* joins two islands whose facing edges are no
    farther apart than ``max_gap_mm`` over at least ``min_facing_fraction`` of a guided quarter wave (a coupled
    section, as opposed to an incidental approach).  A *line* edge joins the two islands a cross line lands on.
    Only copper rectangles, their layer role ``cross_coupling`` (a CAD layer in the DXF/KiCad exports) and the
    port points are read.
    """
    import networkx as nx

    polygons = list(geometry["polygons"])
    rects = [_rect(p["points"]) for p in polygons]
    cross = [i for i, p in enumerate(polygons) if p["role"] == "cross_coupling"]
    body = [i for i in range(len(polygons)) if i not in set(cross)]
    islands = _islands(rects, body)
    owner = {i: n for n, isl in enumerate(islands) for i in isl}
    substrate = geometry.get("substrate") or {}
    min_facing = min_facing_fraction * _quarter_wave_mm(substrate, f0_hz) if substrate else 8.0
    g = nx.Graph()
    for n, isl in enumerate(islands):
        g.add_node(n, terminal=_terminal(rects, isl, geometry["board"], geometry["ports"]), polygons=len(isl))
    best: dict[tuple[int, int], tuple[float, float]] = {}
    for a in body:
        for b in body:
            na, nb = owner[a], owner[b]
            if a >= b or na == nb:
                continue
            face = _facing(rects[a], rects[b])
            if face is None or face[0] > max_gap_mm + _EPS:
                continue
            key = (min(na, nb), max(na, nb))
            gap, length = face
            old = best.get(key)
            if old is None or length > old[1]:
                best[key] = (gap, length)
    for (na, nb), (gap, length) in best.items():
        if length >= min_facing:
            g.add_edge(na, nb, kind="edge", gap_mm=gap, facing_mm=length)
    for line in _islands(rects, cross):
        landed = sorted({owner[j] for i in line for j in body if _touch(rects[i], rects[j])})
        g.graph.setdefault("cross_landings", []).append(landed)
        if len(landed) == 2:
            g.add_edge(landed[0], landed[1], kind="line", polygons=len(line))
    g.graph["min_facing_mm"] = min_facing
    g.graph["max_gap_mm"] = max_gap_mm
    return g


def expected_graph(cross_edges: Sequence[tuple[str, str]] = (("Ay", "By"), ("Bx", "Cy"))):
    """The Hydra-6 three-path graph: S-{Ax,Bx,Cx}, xy within each path, {Ay,By,Cy}-L, plus the cross lines."""
    import networkx as nx

    g = nx.Graph()
    for name in NODE_ORDER:
        g.add_node(name, terminal=name if name in ("S", "L") else None)
    for p in PATH_LETTERS:
        g.add_edge("S", f"{p}x", kind="edge")
        g.add_edge(f"{p}x", f"{p}y", kind="edge")
        g.add_edge(f"{p}y", "L", kind="edge")
    for a, b in cross_edges:
        g.add_edge(a, b, kind="line")
    return g


def topology_check(geometry: Mapping[str, Any], *, f0_hz: float,
                   cross_edges: Sequence[tuple[str, str]] = (("Ay", "By"), ("Bx", "Cy"))) -> dict[str, Any]:
    """Labelled isomorphism of the copper graph with the expected Hydra-6 graph, plus the node mapping found."""
    import networkx as nx
    from networkx.algorithms import isomorphism as iso

    drawn = coupling_graph(geometry, f0_hz=f0_hz)
    target = expected_graph(cross_edges)
    matcher = iso.GraphMatcher(target, drawn, node_match=iso.categorical_node_match("terminal", None),
                               edge_match=iso.categorical_edge_match("kind", None))
    mappings = list(matcher.isomorphisms_iter())
    edges = [{"a": a, "b": b, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()}}
             for a, b, d in sorted(drawn.edges(data=True))]
    mapping = {k: int(v) for k, v in mappings[0].items()} if mappings else None
    return {"schema": "metaclaw.hydra-pcb.topology-check/1", "isomorphic": bool(mappings),
            "isomorphisms": len(mappings), "mapping": mapping, "drawn_nodes": drawn.number_of_nodes(),
            "drawn_edges": edges, "expected_edges": sorted(tuple(sorted(e)) for e in target.edges()),
            "cross_landings": drawn.graph.get("cross_landings", []),
            "rule": f"edge coupling: facing copper within {drawn.graph['max_gap_mm']:g} mm over at least "
                    f"{drawn.graph['min_facing_mm']:.3f} mm (half a guided quarter wave); line: a cross line's "
                    "two landing islands; nodes: galvanic islands without the cross lines",
            "networkx": nx.__version__}


# ---------------------------------------------------------------------------
# Copper audit
# ---------------------------------------------------------------------------

def audit_copper(geometry: Mapping[str, Any], *, f0_hz: float, min_clearance_mm: float = studio.GAP_MIN_MM,
                 proximity_mm: float | None = None) -> dict[str, Any]:
    """Structural DRC of drawn copper read from its polygons (see the module docstring)."""
    polygons = list(geometry["polygons"])
    board = geometry["board"]
    w, h = float(board["width_mm"]), float(board["height_mm"])
    rects = [_rect(p["points"]) for p in polygons]
    defects = []
    for i, poly in enumerate(polygons):
        for problem in _polygon_checks(poly["points"]):
            defects.append({"polygon": i, "role": poly["role"], "problem": problem})
        x0, x1, y0, y1 = rects[i]
        if x0 < -1e-6 or y0 < -1e-6 or x1 > w + 1e-6 or y1 > h + 1e-6:
            defects.append({"polygon": i, "role": poly["role"], "problem": "outside the board outline"})
    nets = _islands(rects, range(len(polygons)))
    owner = {i: n for n, isl in enumerate(nets) for i in isl}
    graph = coupling_graph(geometry, f0_hz=f0_hz)
    sub = geometry.get("substrate") or {}
    if proximity_mm is None:
        proximity_mm = 3.0 * float(sub.get("h_mm", 1.0))
    clearance = math.inf
    worst_pair = None
    designed = []          # long facing runs inside the coupled-gap range = drawn coupled sections
    proximities: dict[tuple[int, int], dict[str, Any]] = {}
    min_facing = graph.graph["min_facing_mm"]
    for a in range(len(polygons)):
        for b in range(a + 1, len(polygons)):
            if owner[a] == owner[b]:
                continue
            d = _min_distance(rects[a], rects[b])
            if d < clearance:
                clearance, worst_pair = d, (a, b)
            if d > proximity_mm:
                continue
            face = _facing(rects[a], rects[b])
            is_section = (face is not None and face[1] >= min_facing and face[0] <= studio.GAP_MAX_MM + _EPS
                          and "cross_coupling" not in (polygons[a]["role"], polygons[b]["role"]))
            if is_section:
                designed.append((a, b))
                continue
            key = (a, b)
            proximities[key] = {"polygons": [a, b], "roles": [polygons[a]["role"], polygons[b]["role"]],
                                "paths": [polygons[a].get("path"), polygons[b].get("path")],
                                "distance_mm": round(d, 6), "facing_mm": round(face[1], 6) if face else 0.0}
    prox = sorted(proximities.values(), key=lambda r: (r["distance_mm"], -r["facing_mm"]))
    passed = (not defects and len(nets) == len(EXPECTED_NETS) and clearance >= min_clearance_mm - 1e-9)
    return {"schema": "metaclaw.hydra-pcb.copper-audit/1", "passed": passed, "polygons": len(polygons),
            "defects": defects, "nets": len(nets), "expected_nets": len(EXPECTED_NETS),
            "net_polygon_counts": [len(n) for n in nets], "min_clearance_mm": round(clearance, 6),
            "min_clearance_rule_mm": min_clearance_mm,
            "min_clearance_pair_roles": [polygons[i]["role"] for i in worst_pair] if worst_pair else None,
            "coupled_section_facings": len(designed), "proximity_threshold_mm": proximity_mm,
            "unmodelled_proximities": prox,
            "unmodelled_min_distance_mm": prox[0]["distance_mm"] if prox else None,
            "note": "Unmodelled proximities are close approaches between different nets that are not drawn coupled "
                    "sections (cross lines passing resonators, ends of collinear strips, adjacent rows). The "
                    "quasi-static engine models none of them; they bound the model, they are not solved couplings."}


def net_names(geometry: Mapping[str, Any], *, f0_hz: float) -> list[str]:
    """One galvanic net name per polygon (``IN``, ``OUT``, ``RES_AX`` ...) from the copper topology."""
    polygons = list(geometry["polygons"])
    rects = [_rect(p["points"]) for p in polygons]
    check = topology_check(geometry, f0_hz=f0_hz)
    nets = _islands(rects, range(len(polygons)))
    names = [""] * len(polygons)
    if not check["isomorphic"]:
        for n, isl in enumerate(nets):
            for i in isl:
                names[i] = f"NET{n + 1}"
        return names
    cross = {i for i, p in enumerate(polygons) if p["role"] == "cross_coupling"}
    body = [i for i in range(len(polygons)) if i not in cross]
    islands = _islands(rects, body)
    inverse = {v: k for k, v in check["mapping"].items()}
    label_of_body = {i: inverse[n] for n, isl in enumerate(islands) for i in isl}
    for isl in nets:
        labels = sorted({label_of_body[i] for i in isl if i in label_of_body}, key=NODE_ORDER.index)
        name = {"S": "IN", "L": "OUT"}.get(labels[0], "RES_" + "_".join(x.upper() for x in labels))
        for i in isl:
            names[i] = name
    return names


# ---------------------------------------------------------------------------
# KiCad export and readback
# ---------------------------------------------------------------------------

def _q(text: str) -> str:
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _uuid(seed: str, *parts: Any) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "metaclaw-hydra-pcb/" + seed + "/" + "/".join(map(str, parts))))


def _fmt(v: float) -> str:
    text = f"{v:.{COORD_DECIMALS}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def kicad_pcb_text(spec: Mapping[str, Any], candidate: Mapping[str, Any]) -> str:
    """A KiCad ``.kicad_pcb`` board of the candidate's copper on the spec's stackup.

    F.Cu: one filled polygon per drawn copper polygon (file order preserved), each on its galvanic net and in a
    group named like the DXF layer (``TOP_RESONATOR_PATH0`` ...).  B.Cu: the continuous ground under the board on
    net ``GND``.  Edge.Cuts: the board rectangle.  Stackup: copper thickness, PLA core thickness, er and tan d.
    """
    geometry = candidate["geometry"]
    if geometry.get("layout_feasible") is False:
        raise studio.StudioSpecError("a layout-infeasible candidate's copper does not realize its modelled lengths")
    sub = studio.normalize_spec(spec)["substrate"]
    f0 = float(studio._context(spec).f_center)
    board = geometry["board"]
    w, h = float(board["width_mm"]), float(board["height_mm"])
    ox, oy = KICAD_ORIGIN_MM
    names = net_names(geometry, f0_hz=f0)
    net_list = ["GND"] + [n for n in EXPECTED_NETS if n in names] + sorted(set(names) - set(EXPECTED_NETS))
    net_id = {n: i + 1 for i, n in enumerate(net_list)}
    seed = str(candidate.get("id", "candidate"))
    t_mm = float(sub["t_um"]) / 1000.0

    def xy(x: float, y: float) -> str:
        return f"(xy {_fmt(ox + x)} {_fmt(oy + h - y)})"

    out = [f'(kicad_pcb (version {KICAD_FORMAT_VERSION}) (generator "metaclaw_hydra_pcb") (generator_version "1")',
           '  (general (thickness ' + _fmt(float(sub["h_mm"]) + 2 * t_mm) + ') (legacy_teardrops no))',
           '  (paper "A4")',
           f'  (title_block (title "Hydra-6 three-path microstrip filter") (comment 1 {_q("candidate " + seed)}))',
           '  (layers', '    (0 "F.Cu" signal)', '    (31 "B.Cu" signal)', '    (36 "B.SilkS" user "B.Silkscreen")',
           '    (37 "F.SilkS" user "F.Silkscreen")', '    (38 "B.Mask" user)', '    (39 "F.Mask" user)',
           '    (44 "Edge.Cuts" user)', '    (49 "F.Fab" user)', '  )',
           '  (setup', '    (stackup',
           f'      (layer "F.Cu" (type "copper") (thickness {_fmt(t_mm)}))',
           f'      (layer "dielectric 1" (type "core") (thickness {_fmt(float(sub["h_mm"]))}) (material {_q(sub["id"])})'
           f' (epsilon_r {_fmt(float(sub["er"]))}) (loss_tangent {_fmt(float(sub["tan_d"]))}))',
           f'      (layer "B.Cu" (type "copper") (thickness {_fmt(t_mm)}))',
           '      (copper_finish "None") (dielectric_constraints no))',
           '    (pad_to_mask_clearance 0)', '    (allow_soldermask_bridges_in_footprints no)', '  )',
           '  (net 0 "")']
    out += [f"  (net {net_id[n]} {_q(n)})" for n in net_list]
    out.append(f'  (gr_rect (start {_fmt(ox)} {_fmt(oy)}) (end {_fmt(ox + w)} {_fmt(oy + h)}) '
               f'(stroke (width 0.05) (type default)) (fill none) (layer "Edge.Cuts") (uuid {_q(_uuid(seed, "edge"))}))')
    out.append(f'  (gr_rect (start {_fmt(ox)} {_fmt(oy)}) (end {_fmt(ox + w)} {_fmt(oy + h)}) '
               f'(stroke (width 0) (type default)) (fill solid) (layer "B.Cu") (net {net_id["GND"]}) '
               f'(uuid {_q(_uuid(seed, "ground"))}))')
    groups: dict[str, list[str]] = {}
    for i, poly in enumerate(geometry["polygons"]):
        pid = _uuid(seed, "poly", i)
        groups.setdefault(studio._dxf_layer(poly), []).append(pid)
        pts = " ".join(xy(float(x), float(y)) for x, y in poly["points"])
        out.append(f'  (gr_poly (pts {pts}) (stroke (width 0) (type solid)) (fill solid) (layer "F.Cu") '
                   f'(net {net_id[names[i]]}) (uuid {_q(pid)}))')
    for name, members in groups.items():
        out.append(f'  (group {_q(name)} (uuid {_q(_uuid(seed, "group", name))}) (members {" ".join(_q(m) for m in members)}))')
    out.append(")")
    return "\n".join(out) + "\n"


def kicad_project_text(min_clearance_mm: float = studio.GAP_MIN_MM) -> str:
    """Minimal ``.kicad_pro`` so KiCad's DRC uses the engine's coupled-gap floor as the net clearance."""
    return json.dumps({
        "board": {"design_settings": {"rules": {"min_clearance": min_clearance_mm, "min_copper_edge_clearance": 0.0,
                                                "min_track_width": 0.1}}},
        "meta": {"filename": "hydra6.kicad_pro", "version": 1},
        "net_settings": {"classes": [{"name": "Default", "clearance": min_clearance_mm, "track_width": 0.2,
                                      "via_diameter": 0.6, "via_drill": 0.3}], "meta": {"version": 3}},
    }, indent=2) + "\n"


_TOKEN = re.compile(r'\(|\)|"(?:[^"\\]|\\.)*"|[^\s()]+')


def _sexpr(text: str) -> list[Any]:
    stack: list[list[Any]] = [[]]
    for tok in _TOKEN.findall(text):
        if tok == "(":
            stack.append([])
        elif tok == ")":
            if len(stack) < 2:
                raise studio.StudioSpecError("unbalanced KiCad S-expression")
            done = stack.pop()
            stack[-1].append(done)
        elif tok.startswith('"'):
            stack[-1].append(tok[1:-1].replace('\\"', '"').replace("\\\\", "\\"))
        else:
            stack[-1].append(tok)
    if len(stack) != 1 or len(stack[0]) != 1:
        raise studio.StudioSpecError("unbalanced KiCad S-expression")
    return stack[0][0]


def _child(node: list[Any], name: str) -> list[Any] | None:
    return next((c for c in node[1:] if isinstance(c, list) and c and c[0] == name), None)


def _children(node: list[Any], name: str) -> list[list[Any]]:
    return [c for c in node[1:] if isinstance(c, list) and c and c[0] == name]


def read_kicad_pcb(body: bytes | str, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Reconstruct and verify the physical design from a ``.kicad_pcb`` written by :func:`kicad_pcb_text`.

    Reads only the Edge.Cuts rectangle, the F.Cu polygons (file order), their group names (the copper layer
    names) and their nets; converts them to board coordinates and passes the copper through the same verified
    reconstruction as a DXF (``branched_studio.read_candidate_geometry``).  The stackup in the file must match the
    supplied spec.
    """
    text = body.decode("utf-8") if isinstance(body, bytes) else str(body)
    root = _sexpr(text)
    if not root or root[0] != "kicad_pcb":
        raise studio.StudioSpecError("not a KiCad board")
    spec_n = studio.normalize_spec(spec)
    sub = spec_n["substrate"]
    stack = _child(_child(root, "setup") or ["setup"], "stackup") or ["stackup"]
    found = {}
    for layer in _children(stack, "layer"):
        for key in ("thickness", "epsilon_r", "loss_tangent"):
            c = _child(layer, key)
            if c is not None:
                found[(layer[1], key)] = float(c[1])
    want = {("dielectric 1", "thickness"): float(sub["h_mm"]), ("dielectric 1", "epsilon_r"): float(sub["er"]),
            ("dielectric 1", "loss_tangent"): float(sub["tan_d"]), ("F.Cu", "thickness"): float(sub["t_um"]) / 1e3}
    for key, value in want.items():
        if key not in found or abs(found[key] - value) > 1e-9:
            raise studio.StudioSpecError(f"the board stackup {key} does not match the spec")
    edge = [r for r in _children(root, "gr_rect") if (_child(r, "layer") or [None, None])[1] == "Edge.Cuts"]
    if len(edge) != 1:
        raise studio.StudioSpecError("the board has no single Edge.Cuts rectangle")
    (sx, sy), (ex, ey) = [tuple(float(v) for v in (_child(edge[0], k) or [k, 0, 0])[1:3]) for k in ("start", "end")]
    x0, y_top, y_bot = min(sx, ex), min(sy, ey), max(sy, ey)
    nets = {c[1]: c[2] for c in _children(root, "net")}
    group_of = {}
    for grp in _children(root, "group"):
        for member in (_child(grp, "members") or ["members"])[1:]:
            group_of[member] = grp[1]
    polygons = []
    net_names_read = []
    for poly in _children(root, "gr_poly"):
        if (_child(poly, "layer") or [None, None])[1] != "F.Cu":
            continue
        pid = (_child(poly, "uuid") or [None, None])[1]
        layer = group_of.get(pid)
        if layer is None or not layer.startswith("TOP_"):
            raise studio.StudioSpecError("an F.Cu polygon is outside every copper group")
        pts = [[float(p[1]) - x0, y_bot - float(p[2])] for p in (_child(poly, "pts") or ["pts"])[1:] if p[0] == "xy"]
        polygons.append((layer, pts))
        net = _child(poly, "net")
        net_names_read.append(nets.get(net[1], "") if net else "")
    # KiCad 10 DRC merges touching graphic copper whatever its net, so it reports a polygon put on another
    # net in only 4 of 74 single-polygon moves (measured 2026-11-29). The nets are therefore checked here:
    # every galvanic island of F.Cu copper carries exactly one named net, and no net spans two islands.
    islands = _islands([_rect(pts) for _, pts in polygons], range(len(polygons)))
    island_nets = [{net_names_read[i] for i in island} for island in islands]
    if any(len(found) != 1 or "" in found for found in island_nets):
        raise studio.StudioSpecError("touching F.Cu polygons carry different or missing nets")
    if len({next(iter(found)) for found in island_nets}) != len(islands):
        raise studio.StudioSpecError("one net spans separate F.Cu copper islands")
    geometry = {"board": {"width_mm": max(sx, ex) - x0, "height_mm": y_bot - y_top},
                "polygons": [{"role": "", "path": None, "points": pts} for _, pts in polygons]}
    dxf_lines = ["0", "SECTION", "2", "ENTITIES"]
    shapes = [("BOARD", [[0, 0], [geometry["board"]["width_mm"], 0],
                          [geometry["board"]["width_mm"], geometry["board"]["height_mm"]],
                          [0, geometry["board"]["height_mm"]]])] + polygons
    for layer, pts in shapes:
        dxf_lines += ["0", "LWPOLYLINE", "8", layer, "90", str(len(pts)), "70", "1"]
        for px, py in pts:
            dxf_lines += ["10", repr(float(px)), "20", repr(float(py))]
    dxf_lines += ["0", "ENDSEC", "0", "EOF"]
    report = studio.read_candidate_geometry("\n".join(dxf_lines) + "\n", "dxf", spec_n)
    report.update({"format": "kicad_pcb", "nets_read": sorted(set(net_names_read)),
                   "source": "KiCad Edge.Cuts rectangle, F.Cu polygons, their groups and the spec only"})
    return report


# ---------------------------------------------------------------------------
# KiCad itself: load, DRC and Gerber regions
# ---------------------------------------------------------------------------

def find_kicad_cli() -> str | None:
    """A local ``kicad-cli`` (``METACLAW_KICAD_CLI``, PATH, then the per-user/system KiCad installs)."""
    env = os.environ.get("METACLAW_KICAD_CLI")
    if env and Path(env).is_file():
        return env
    found = shutil.which("kicad-cli")
    if found:
        return found
    roots = [Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "KiCad", Path("C:/Program Files/KiCad")]
    for root in roots:
        if root.is_dir():
            for version in sorted(root.iterdir(), reverse=True):
                exe = version / "bin" / "kicad-cli.exe"
                if exe.is_file():
                    return str(exe)
    return None


def parse_gerber_regions(text: str) -> list[list[tuple[float, float]]]:
    """Filled regions (G36 ... G37) of an RS-274X file in mm; arcs are refused (the board has none)."""
    fmt = re.search(r"%FSLAX(\d)(\d)Y(\d)(\d)\*%", text)
    if not fmt or "%MOMM*%" not in text:
        raise studio.StudioSpecError("expected a metric Gerber with a coordinate format statement")
    scale = 10.0 ** int(fmt.group(2))
    regions: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] | None = None
    x = y = 0.0
    for raw in re.split(r"\*", re.sub(r"%[^%]*%", "", text)):
        cmd = raw.strip()
        if not cmd:
            continue
        if cmd.startswith("G36"):
            current = []
            continue
        if cmd.startswith("G37"):
            if current:
                regions.append(current)
            current = None
            continue
        if cmd.startswith(("G02", "G03", "G75")):
            raise studio.StudioSpecError("arc segments are not expected in this board's copper")
        m = re.match(r"(?:G0?1)?(?:X(-?\d+))?(?:Y(-?\d+))?D0?([123])$", cmd)
        if not m:
            continue
        if m.group(1) is not None:
            x = int(m.group(1)) / scale
        if m.group(2) is not None:
            y = int(m.group(2)) / scale
        if current is not None:
            if m.group(3) == "2" and current:
                regions.append(current)
                current = []
            current.append((x, y))
    return regions


def _ring(points: Sequence[Sequence[float]], ox: float, oy: float) -> list[tuple[float, float]]:
    pts = [(float(p[0]) - ox, float(p[1]) - oy) for p in points]
    if len(pts) > 1 and max(abs(pts[0][0] - pts[-1][0]), abs(pts[0][1] - pts[-1][1])) < 1e-9:
        pts = pts[:-1]
    return sorted(set(pts))


def _match_rings(drawn: Sequence[Sequence[tuple[float, float]]], plotted: Sequence[Sequence[tuple[float, float]]],
                 tol: float) -> tuple[int, float]:
    """(unmatched drawn rings, worst vertex error of the matched rings): greedy one-to-one match on vertex sets."""
    free = list(range(len(plotted)))
    worst = 0.0
    unmatched = 0
    for ring in drawn:
        best, best_err = None, math.inf
        for j in free:
            other = plotted[j]
            if len(other) != len(ring):
                continue
            err = max(max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(ring, other))
            if err < best_err:
                best, best_err = j, err
        if best is None or best_err > tol:
            unmatched += 1
            continue
        free.remove(best)
        worst = max(worst, best_err)
    return unmatched + len(free), worst


EDGE_LAUNCH_NETS = ("IN", "OUT", "GND")


def _drc_expected(violation: Mapping[str, Any]) -> bool:
    """Copper reaching the board edge is the design for the two edge-launched feeds and the full-board ground."""
    if violation.get("type") != "copper_edge_clearance":
        return False
    copper = [i.get("description", "") for i in violation.get("items", []) if "Edge.Cuts" not in i.get("description", "")]
    return bool(copper) and all(any(f"[{n}]" in d for n in EDGE_LAUNCH_NETS) for d in copper)


def kicad_cli_check(spec: Mapping[str, Any], candidate: Mapping[str, Any], *, kicad_cli: str | None = None,
                    workdir: str | os.PathLike | None = None, timeout_s: float = 180.0,
                    board_text: str | None = None) -> dict[str, Any]:
    """Let KiCad load the exported board, run its DRC and plot Gerbers; compare F.Cu regions with the copper.

    Returns ``{"available": False}`` when no ``kicad-cli`` exists.  The temporary tree is removed unless
    ``workdir`` is given.  ``board_text`` replaces the exported board (used to prove that DRC sees defects).
    """
    exe = kicad_cli or find_kicad_cli()
    if not exe:
        return {"available": False, "reason": "kicad-cli not found"}
    own_tmp = workdir is None
    root = Path(tempfile.mkdtemp(prefix="hydra6-kicad-")) if own_tmp else Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    try:
        board = root / "hydra6.kicad_pcb"
        board.write_text(board_text if board_text is not None else kicad_pcb_text(spec, candidate), encoding="utf-8")
        (root / "hydra6.kicad_pro").write_text(kicad_project_text(), encoding="utf-8")
        version = subprocess.run([exe, "version"], capture_output=True, text=True, timeout=timeout_s).stdout.strip()
        drc_path = root / "drc.json"
        drc = subprocess.run([exe, "pcb", "drc", "--format", "json", "--severity-all", "--units", "mm",
                              "-o", str(drc_path), str(board)], capture_output=True, text=True, timeout=timeout_s)
        gerber_dir = root / "gerber"
        gerber_dir.mkdir(exist_ok=True)
        plot = subprocess.run([exe, "pcb", "export", "gerbers", "--layers", "F.Cu,B.Cu,Edge.Cuts", "--no-protel-ext",
                               "-o", str(gerber_dir), str(board)], capture_output=True, text=True, timeout=timeout_s)
        if not drc_path.is_file() or plot.returncode != 0:
            return {"available": True, "kicad_version": version, "loaded": False,
                    "drc_returncode": drc.returncode, "plot_returncode": plot.returncode,
                    "stderr": (drc.stderr + plot.stderr)[-2000:]}
        report = json.loads(drc_path.read_text(encoding="utf-8"))
        violations = [v for v in report.get("violations", [])]
        by_type: dict[str, int] = {}
        for v in violations:
            by_type[v.get("type", "?")] = by_type.get(v.get("type", "?"), 0) + 1
        files = {p.name: p for p in gerber_dir.iterdir()}
        fcu = next((p for n, p in files.items() if "F_Cu" in n), None)
        edge = next((p for n, p in files.items() if "Edge_Cuts" in n), None)
        regions = parse_gerber_regions(fcu.read_text(encoding="ascii")) if fcu else []
        edge_pts = re.findall(r"X(-?\d+)Y(-?\d+)D0?[12]", edge.read_text(encoding="ascii")) if edge else []
        exs = [int(a) / 1e6 for a, _ in edge_pts]
        eys = [int(b) / 1e6 for _, b in edge_pts]
        gx0, gy0 = (min(exs), min(eys)) if exs else (0.0, 0.0)
        # The Edge.Cuts stroke is plotted on its centreline, so its extreme coordinates are the board corners.
        drawn = [_ring(p["points"], 0.0, 0.0) for p in candidate["geometry"]["polygons"]]
        plotted = [_ring(r, gx0, gy0) for r in regions]
        unmatched, worst = _match_rings(drawn, plotted, GERBER_TOL_MM)
        board_w = (max(exs) - gx0) if exs else 0.0
        board_h = (max(eys) - gy0) if eys else 0.0
        geometry = candidate["geometry"]
        return {"schema": "metaclaw.hydra-pcb.kicad-check/1", "available": True, "kicad_version": version,
                "loaded": True, "drc_violations": len(violations), "drc_by_type": by_type,
                "drc_expected_edge_launch": sum(1 for v in violations if _drc_expected(v)),
                "drc_unexpected": [{"type": v.get("type"), "items": [i.get("description") for i in v.get("items", [])]}
                                   for v in violations if not _drc_expected(v)],
                "drc_unconnected": len(report.get("unconnected_items", [])),
                "drc_schematic_parity": len(report.get("schematic_parity", [])),
                "gerber_regions": len(regions), "drawn_polygons": len(drawn), "unmatched_regions": unmatched,
                "max_vertex_error_mm": worst,
                "board_error_mm": max(abs(board_w - float(geometry["board"]["width_mm"])),
                                      abs(board_h - float(geometry["board"]["height_mm"]))),
                "workdir": None if own_tmp else str(root)}
    finally:
        if own_tmp:
            shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Lossy response metrics
# ---------------------------------------------------------------------------

def response_metrics(spec: Mapping[str, Any], candidate: Mapping[str, Any], *,
                     passband_hz: Sequence[float] | None = None) -> dict[str, Any]:
    """Physical checks of the candidate's geometry-derived complex S-matrix (engine Touchstone export)."""
    from . import hydra_pcb
    from .hydra_pcb_reference import engine_touchstone

    f, s = engine_touchstone(spec, candidate)
    sv = np.linalg.svd(s, compute_uv=False)
    absorbed = 1.0 - np.sum(np.abs(s[:, :, 0]) ** 2, axis=1)
    s21 = np.abs(s[:, 1, 0])
    s11 = np.abs(s[:, 0, 0])
    seed = (studio.normalize_spec(spec).get("seed") or {})
    f0 = float(seed.get("f0_hz", hydra_pcb.CASE["f0_hz"]))
    bw = float(seed.get("bw_hz", hydra_pcb.CASE["bw_hz"]))
    lo, hi = passband_hz or hydra_pcb._band(f0, bw)
    band = (f >= lo - 1.0) & (f <= hi + 1.0)
    db = 20 * np.log10(np.maximum(s21, 1e-300))
    nulls = [float(f[i]) for i in range(1, len(f) - 1) if db[i] < db[i - 1] and db[i] < db[i + 1] and db[i] < -30.0]
    zeros = [hydra_pcb.omega_to_hz(z, f0, bw) for z in seed.get("tx_zeros", hydra_pcb.CASE["tx_zeros"])]
    sub = studio.normalize_spec(spec)["substrate"]
    return {"points": int(f.size), "passband_hz": [lo, hi],
            "max_singular_value": float(sv.max()), "passive": bool(sv.max() <= 1.0 + 1e-12),
            "reciprocity_max_abs": float(np.max(np.abs(s[:, 1, 0] - s[:, 0, 1]))),
            "min_absorbed_fraction": float(absorbed.min()),
            "inband_min_insertion_loss_db": float(-db[band].max()),
            "inband_max_insertion_loss_db": float(-db[band].min()),
            "inband_min_return_loss_db": float(-20 * np.log10(s11[band].max())),
            "inband_max_dissipated_fraction": float(absorbed[band].max()),
            "sampled_nulls_hz": nulls, "recorded_zeros_hz": zeros,
            "null_depth_db": [float(db[list(f).index(n)]) for n in nulls],
            "material_q": hydra_pcb.material_q(sub, f0)}
