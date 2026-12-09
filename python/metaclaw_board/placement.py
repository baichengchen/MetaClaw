"""Mounting-hole placement solver: one hole per straight outline edge (demo 3).

Candidates lie on a line parallel to each edge at the inset

    inset = max(copper-or-hole radius + copper edge clearance, hole courtyard radius)

so the drill/pad keeps the edge rule and the screw-head courtyard stays on the
board. Each candidate is measured with :func:`checks.hole_checks`; a candidate is
legal when every check passes. Per edge the legal candidate with the largest
minimum slack (measured gap minus its rule) over components, copper of nets other
than ground, pads and other holes is chosen; ties go to the candidate nearest the
edge midpoint. Holes already chosen on earlier edges count as holes, pads and
courtyards for later edges. An edge with no legal candidate is refused with the
checks of its best candidate.

Ground copper policy (``ground_copper``):

* ``clear`` (default for a non-plated hole): ground copper needs the hole clearance
  like any other copper. With ``zones="refill"`` ground zone fills are not obstacles
  because KiCad refills them around the hole with each zone's own clearance; the
  refilled fills are then measured on the candidate revision. Ground tracks, vias
  and pads must already clear.
* ``bond`` (default for a plated pad on the ground net): the plated pad may sit in
  and join ground copper; copper of every other net needs the copper clearance.
"""
from __future__ import annotations

import math

from shapely.geometry import Point

from . import checks

SCORED = ("hole_to_copper", "hole_to_pad", "hole_to_hole", "hole_to_component")


def straight_edges(outline, tolerance=1e-6):
    """Maximal straight runs of the outline's exterior as ((x0, y0), (x1, y1)) pairs."""
    pts = list(outline.exterior.coords)[:-1]
    if len(pts) < 3:
        return []

    def collinear(a, b, c):
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        return abs(cross) <= tolerance * max(1.0, math.dist(a, b) * math.dist(b, c))

    keep = [p for i, p in enumerate(pts) if not collinear(pts[i - 1], p, pts[(i + 1) % len(pts)])]
    return [(keep[i], keep[(i + 1) % len(keep)]) for i in range(len(keep))]


def inset_for(spec, rules):
    return max(max(spec["copper_radius_mm"], spec["drill_mm"] / 2) + rules["copper_edge_clearance_mm"],
               spec["courtyard_radius_mm"])


def slack(rows, policy):
    names = SCORED + (("hole_to_ground_copper",) if policy == "clear" else ())
    values = []
    for row in rows:
        if row["check"] in names:
            if row["measured_mm"] is None:
                values.append(checks.SEARCH_MM)
            elif row["rule_mm"] is not None:
                values.append(row["measured_mm"] - row["rule_mm"])
    return min(values) if values else checks.SEARCH_MM


def _search(scene, outline, edge, spec, ground_copper, skip_fills, inset, levels, step_mm, margin_mm, placed,
            memo=None):
    """Best candidate on one edge: (score, x, y, rows, t, depth), counts.

    ``memo`` ({(x, y): [inside the outline at the inset, scene measurement]}) keeps what does
    not depend on the holes already placed, for the searches of one :func:`place` call.
    """
    memo = {} if memo is None else memo
    a, b = edge
    length = math.dist(a, b)
    d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
    normal = (-d[1], d[0])
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    if not outline.contains(Point(mid[0] + normal[0] * 1e-3, mid[1] + normal[1] * 1e-3)):
        normal = (d[1], -d[0])
    count = int(length // step_mm)
    best, considered, legal = None, 0, 0
    for depth in levels:
        for k in range(count + 1):
            t = k * step_mm + (length - count * step_mm) / 2
            x = round(a[0] + d[0] * t + normal[0] * depth, 6)
            y = round(a[1] + d[1] * t + normal[1] * depth, 6)
            entry = memo.get((x, y))
            if entry is None:
                p = Point(x, y)
                entry = memo[(x, y)] = [not (not outline.contains(p) or outline.boundary.distance(p) < inset - 1e-6),
                                        None]
            if not entry[0]:
                continue
            considered += 1
            if entry[1] is None:
                entry[1] = checks.hole_measure(scene, x, y, spec, ground_copper, skip_fills)
            rows = checks.hole_rows(entry[1], placed)
            margin = slack(rows, ground_copper)
            ok = all(r["passed"] for r in rows) and margin >= margin_mm - checks.TOL
            legal += ok
            score = (ok, -depth if ok else 0.0, margin, -abs(t - length / 2))
            if best is None or score > best[0]:
                best = (score, x, y, rows, t, depth)
        if best is not None and best[0][0]:
            break
    return best, considered, legal, length


def place(scene, spec, ground_copper, zones, step_mm=0.25, inset_mm=None, edges=None, inset_search_mm=0.0,
          margin_mm=0.0, memo=True):
    """Choose one position per edge.

    Each position is measured against the scene once for the whole call (``memo``;
    False measures it again in every search, with the same result).

    ``inset_search_mm`` > 0 also tries deeper insets, in ``step_mm`` steps up to that much
    beyond the base inset; the smallest inset with a legal candidate wins, then the largest
    minimum slack at that inset. Edges are decided most-constrained first (fewest legal
    candidates when no new hole is placed yet), so short edges near corners are not
    blocked by a neighbour chosen earlier; the report keeps the outline's edge order.
    """
    if type(step_mm) not in (int, float) or not 0.05 <= step_mm <= 5:
        raise ValueError("step_mm must be in [0.05, 5] mm")
    if type(margin_mm) not in (int, float) or not 0 <= margin_mm <= 10:
        raise ValueError("margin_mm must be in [0, 10] mm")
    if type(inset_search_mm) not in (int, float) or not 0 <= inset_search_mm <= 50:
        raise ValueError("inset_search_mm must be in [0, 50] mm")
    outline = scene.outline
    all_edges = straight_edges(outline)
    minimum = inset_for(spec, scene.rules)
    inset = minimum if inset_mm is None else inset_mm
    if type(inset) not in (int, float) or inset < minimum - 1e-9 or inset > 100:
        raise ValueError(f"inset_mm {inset_mm} must be at least the minimum {minimum:.4f} mm for this hole and rules")
    chosen_edges = list(range(len(all_edges))) if edges is None else list(edges)
    for index in chosen_edges:
        if not 0 <= index < len(all_edges):
            raise ValueError(f"Edge {index} does not exist; the outline has {len(all_edges)} straight edges")
    if len(set(chosen_edges)) != len(chosen_edges):
        raise ValueError("edges contains a duplicate index")
    skip_fills = zones == "refill" and ground_copper == "clear"
    levels = [inset + j * step_mm for j in range(int(round(inset_search_mm / step_mm)) + 1)]
    args = (spec, ground_copper, skip_fills, inset, levels, step_mm, margin_mm)
    seen = {} if memo else None
    alone = {i: _search(scene, outline, all_edges[i], *args, [], seen)[2] for i in chosen_edges}
    order = sorted(chosen_edges, key=lambda i: (alone[i], i))
    placed, rows = [], {}
    for index in order:
        a, b = all_edges[index]
        best, considered, legal, length = _search(scene, outline, all_edges[index], *args, placed, seen)
        ok = best is not None and best[0][0]
        row = {"edge": index, "start_mm": list(a), "end_mm": list(b), "length_mm": round(length, 6),
               "inset_mm": round(best[5] if ok else inset, 6), "candidates": considered, "legal": legal,
               "legal_alone": alone[index], "decided": order.index(index) + 1}
        if ok:
            placed.append({"x": best[1], "y": best[2], "spec": spec, "id": f"edge-{index}",
                           "label": f"new hole on edge {index}"})
            row.update(position_mm=[best[1], best[2]], min_slack_mm=round(best[0][2], 6),
                       along_edge_mm=round(best[4], 6), checks=best[3], refused=False)
        else:
            failing = [r for r in best[3] if not r["passed"]] if best else []
            row.update(position_mm=None, refused=True, checks=best[3] if best else [],
                       refusal=("no candidate fits inside the outline at this inset" if best is None else
                                "no legal position on this edge; best candidate fails: " + "; ".join(
                                    f"{r['check']} {r['measured_mm']} mm < {r['rule_mm']} mm"
                                    f" ({(r['nearest'] or {}).get('label', 'n/a')})" for r in failing)))
        rows[index] = row
    return {"edges": [rows[i] for i in chosen_edges], "edge_count": len(all_edges), "placed": len(placed),
            "inset_mm": round(inset, 6), "step_mm": step_mm, "inset_search_mm": inset_search_mm,
            "margin_mm": margin_mm, "ground_copper": ground_copper, "zones": zones,
            "rule": "legal = every hole check passes with at least margin_mm slack; most-constrained edge first; "
                    "smallest legal inset first; then the largest minimum slack over components, non-ground "
                    "copper, pads and holes; ties nearest the edge midpoint"}
