"""Same-layer ground beside a track segment, and the line model it implies.

A track that runs between same-layer ground copper with a reference plane
under it is a grounded (conductor-backed) coplanar waveguide (GCPW); without
that ground it is a microstrip. This module measures the ground gap on each
side of one track segment from the board's own copper (:func:`measure`) and
picks the closed form for a given width (:func:`estimate`).

Measurement
    The segment centreline is sampled every ``SAMPLE_MM`` (``MIN_SAMPLES`` to
    ``MAX_SAMPLES`` samples, the two ends excluded). At each sample a ray
    leaves each copper edge along the normal; the distance to the first
    same-layer copper of a ground net (zone fills as filled, tracks, vias, pads,
    footprint and graphic copper) is that side's local gap. Rays reach
    ``GROUND_LIMIT_H * h + RAY_EXTRA_MM``. Sides are named left and right
    looking from the segment start to its end on the board view (KiCad frame,
    y down).

Representative gap per side
    The median of the local gaps, a ray with no ground counting as infinite.
    A side therefore has ground when at least half of the segment sees ground
    within the limit, and one stitching via does not decide the whole
    segment. The minimum local gap and the covered fraction are reported too.

Gap after a width change (``mode``)
    The width grows symmetrically by ``dw`` per side. Fixed ground (tracks,
    vias, pads, and pours when ``mode`` is ``fixed``) keeps its place, so its gap
    becomes ``gap - dw``. With ``refill`` KiCad re-pours ground zones around the
    new track, and :class:`Pour` predicts that fill in two dimensions from the
    zone's present fill within ``WINDOW_MM`` of the segment:

    1. the knockout of every changed track of the net (this segment and the
       ``others`` changed by the same edit) is its copper grown by the zone's
       clearance to the net (``checks.Rules.clearance``, the rule KiCad's fill
       applies); copper inside the new knockouts is removed;
    2. a narrower track frees the band between its old and new knockouts
       (the old one grown by ``REFILL_TOL_MM``); the band is poured inside the
       zone outline, the board edge clearance and the clearance knockouts of
       other-net copper;
    3. copper thinner than the zone's ``min_thickness`` near the change is
       removed (KiCad deflates and re-inflates the fill by half of it);
    4. an island left near the change with no same-net pad, via, track or other
       zone touching it is removed as the zone's ``island_removal_mode`` says
       (always, never, or below ``island_area_min``); a piece reaching the edge
       of the window is kept, since its connection lies outside.

    The local gaps are then cast on that fill from the new copper edge. A pour
    edge that sat at its clearance is thus re-poured at that clearance, other
    edges keep their place, and pour that becomes an island or too thin
    disappears, as in KiCad. A :class:`Profile` measured without a scene (and
    widths whose rays would leave the window) uses the one-dimensional rule
    instead: a pour edge within ``REFILL_TOL_MM`` of its clearance follows the
    track at the clearance, any other edge keeps its place but never comes
    closer than the clearance. Not modelled: thermal relief spokes, zone
    priority against other-net zones, keepout areas and hatched fills.

Model choice
    * stripline reference: stripline (same-layer ground beside it is noted, not modelled);
    * no reference plane found: microstrip estimate (noted);
    * ground on both sides within ``GROUND_LIMIT_H`` h, gaps symmetric (larger at
      most ``SYMMETRY_RATIO`` times the smaller, or within ``SYMMETRY_ABS_MM``):
      :func:`stackup.grounded_cpw` with the mean of the two gaps, unless that
      value is above the microstrip value; side ground can only add
      capacitance, and the closed form runs above microstrip from a gap of
      about 1.6 h because it ignores the strip's air fringing to the backing
      plane, so the microstrip value is used there and the note says so;
    * ground on one side only, or unequal gaps: microstrip, noted as not
      modelled (no asymmetric formula is used);
    * no ground within the limit: microstrip.

The asymmetry rule can make Z0 jump up as a width grows (two gaps that stop
matching), so the width solver's bisection then returns one crossing of the
target within its bracket.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import threading

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.ops import unary_union

from . import geom
from .stackup import grounded_cpw, microstrip, stripline

GROUND_LIMIT_H = 3.0          # side ground counts when its gap is at most 3 h
RAY_EXTRA_MM = 1.0            # rays see 1 mm further, for gaps that close when the track widens
SAMPLE_MM = 0.05
MIN_SAMPLES, MAX_SAMPLES = 8, 400
SYMMETRY_RATIO = 1.25
SYMMETRY_ABS_MM = 0.01
REFILL_TOL_MM = 0.02          # a pour edge this close to its clearance is clearance-bound
WINDOW_MM = 10.0              # zone fill kept around a segment for the refill prediction
KICAD_EPSILON_MM = 0.001      # KiCad deflates/inflates by half the minimum thickness less 1 um
CONNECT_SEARCH_MM = 5.0       # largest copper radius searched when testing an island's connection
MIN_GAP_MM = 1e-3             # a closed gap (overlap) is evaluated at 1 um
RAY_BOX_MM = 0.01             # ground is clipped to the box of a ray set grown by this before the rays are cast
RAY_THREADS = 8               # one ray set is cast in up to this many parts side by side (None: one part)
RAY_PART_MIN = 12             # ... each of at least this many rays
_RAY_POOL = None
_RAY_POOL_LOCK = threading.Lock()


def _ray_pool():
    global _RAY_POOL
    with _RAY_POOL_LOCK:
        if _RAY_POOL is None:
            _RAY_POOL = ThreadPoolExecutor(max_workers=RAY_THREADS, thread_name_prefix="board-rays")
        return _RAY_POOL
MODES = ("fixed", "refill")
SIDES = ("left", "right")
GCPW = "grounded coplanar waveguide"
MICROSTRIP = "microstrip"
STRIPLINE = "stripline"
SHORT = {GCPW: "GCPW", MICROSTRIP: "MS", STRIPLINE: "SL"}
DEFAULT_REFERENCE = {"kind": "microstrip", "layer": None, "h": 1.0, "eps_r": 4.5, "tan_d": 0.02}


def _polygons(geometry):
    if geometry is None or geometry.is_empty:
        return []
    return [g for g in getattr(geometry, "geoms", [geometry]) if g.geom_type == "Polygon" and not g.is_empty]


def _hits(geometry, starts, ends):
    """Distance from each start to the first point of ``geometry`` on the ray to its end; inf when none."""
    if geometry is None or geometry.is_empty:
        return np.full(len(starts), np.inf)
    rays = shapely.linestrings(np.stack([starts, ends], axis=1))
    if RAY_BOX_MM is not None and len(starts):
        # Same per-ray GEOS intersection on less copper: only ground inside the rays' box can meet a ray.
        ends_all = np.concatenate([starts, ends])
        (x0, y0), (x1, y1) = ends_all.min(axis=0) - RAY_BOX_MM, ends_all.max(axis=0) + RAY_BOX_MM
        geometry = shapely.intersection(geometry, shapely.box(x0, y0, x1, y1))
        if geometry.is_empty:
            return np.full(len(starts), np.inf)
    parts = min(RAY_THREADS or 1, len(rays) // RAY_PART_MIN)
    if parts > 1:
        # Each ray's intersection is its own GEOS call on the same geometry; casting the set in
        # parts on threads gives the array the single call gives.
        pieces = np.array_split(rays, parts)
        later = [_ray_pool().submit(shapely.intersection, piece, geometry) for piece in pieces[1:]]
        inter = np.concatenate([shapely.intersection(pieces[0], geometry)] + [f.result() for f in later])
    else:
        inter = shapely.intersection(rays, geometry)
    dist = shapely.distance(shapely.points(starts), inter)
    return np.where(shapely.is_empty(inter) | ~np.isfinite(dist), np.inf, dist)


def changed_key(others):
    """Hashable identity of ``others`` (uuid and new width of each changed track)."""
    return tuple(sorted((o[0], round(float(o[3]), 9)) for o in others))


class Pour:
    """Ground zone fill within ``WINDOW_MM`` of one segment, refilled after width changes (module docstring)."""

    def __init__(self, scene, layer, net, segment, core, window_mm=WINDOW_MM):
        self.scene, self.layer, self.net, self.segment, self.core = scene, layer, net, segment, core
        self.window = core.buffer(window_mm, 16)
        self.edge = self.window.exterior
        groups = {}
        for item in scene.near(layer, core, window_mm):
            if item.kind != "zone_fill" or item.net not in scene.ground or item.net == net:
                continue
            zid = item.id.split("#")[0]
            group = groups.setdefault(zid, {"net": item.net, "local": item.local, "parts": []})
            group["parts"].append(item.core.intersection(self.window))
        settings = getattr(scene, "zone_settings", None) or {}
        self.zones = []
        for zid, group in sorted(groups.items()):
            zs = settings.get(zid, {})
            outline = zs.get("outline")
            self.zones.append({
                "id": zid, "net": group["net"], "local": group["local"],
                "rule": scene.rules.clearance(net, group["net"], group["local"])[0],
                "fill": unary_union(group["parts"]),
                "min_thickness": float(zs.get("min_thickness", 0.25)),
                "island_removal_mode": int(zs.get("island_removal_mode", 0)),
                "island_area_min": float(zs.get("island_area_min", 0.0)),
                "outline": outline.intersection(self.window) if outline is not None else None})
        try:
            inner = scene.outline.buffer(-scene.rules["copper_edge_clearance_mm"], 16)
        except (AttributeError, KeyError, TypeError):
            inner = None
        self.inner = inner.intersection(self.window) if inner is not None else None

    def _connected(self, piece, zone):
        """True when same-net copper (pad, via, track, graphic) or another zone of the net touches ``piece``."""
        for item in self.scene.near(self.layer, piece, CONNECT_SEARCH_MM):
            if item.net != zone["net"]:
                continue
            if item.kind == "zone_fill":
                if item.id.split("#")[0] != zone["id"] and piece.intersects(item.core):
                    return True
            elif piece.distance(item.core) <= item.radius + 1e-6:
                return True
        return False

    def _pourable(self, zone, area, changed_ids):
        """Part of ``area`` the zone may fill: inside its outline and the board edge clearance, clear of other nets."""
        if zone["outline"] is not None:
            area = area.intersection(zone["outline"])
        if self.inner is not None:
            area = area.intersection(self.inner)
        if area.is_empty:
            return area
        blocks = []
        for item in self.scene.near(self.layer, area, CONNECT_SEARCH_MM):
            if item.net == zone["net"] or item.id in changed_ids:
                continue
            rule = self.scene.rules.clearance(item.net, zone["net"], max(item.local, zone["local"]))[0]
            if area.distance(item.core) <= item.radius + rule:
                blocks.append(item.core.buffer(item.radius + rule, 16))
        return area.difference(unary_union(blocks)) if blocks else area

    def refilled(self, width_before, width, others=()):
        """Predicted ground fill (shapely geometry or None) when this segment is ``width`` mm wide.

        ``others``: (track uuid, centreline, width before, width after) of the
        other tracks of the net that the same edit changes.
        """
        changes = [(self.segment, self.core, width_before, width)] + [tuple(o) for o in others]
        ids = {c[0] for c in changes}
        out = []
        for zone in self.zones:
            rule = zone["rule"]
            after = unary_union([c.buffer(w1 / 2 + rule, 16) for _, c, _, w1 in changes])
            before = unary_union([c.buffer(w0 / 2 + rule, 16) for _, c, w0, _ in changes])
            fill = zone["fill"]
            freed = before.buffer(REFILL_TOL_MM, 16).difference(after)
            if freed.area > 1e-9:
                fill = fill.union(self._pourable(zone, freed, ids))
            fill = fill.difference(after)
            touched = before.union(after)
            t = zone["min_thickness"]
            half = t / 2 - KICAD_EPSILON_MM
            if half > 0 and not fill.is_empty:
                local = fill.intersection(touched.buffer(3 * t, 16))
                opened = local.buffer(-half, 16).buffer(half, 16)
                thin = [g for g in _polygons(local.difference(opened).intersection(touched.buffer(1.5 * t, 16)))
                        if g.area > 1e-6]
                if thin:
                    fill = fill.difference(unary_union(thin))
            near = touched.buffer(1.5 * max(t, 0.0) + 1e-3, 16)
            mode = zone["island_removal_mode"]
            for piece in _polygons(fill):
                if (mode == 1 or not piece.intersects(near) or piece.distance(self.edge) < 1e-6
                        or (mode == 2 and piece.area >= zone["island_area_min"])
                        or self._connected(piece, zone)):
                    out.append(piece)
        return unary_union(out) if out else None


@dataclass
class Profile:
    """Local ground gaps along one segment, measured at its own width."""
    segment: str
    net: str
    layer: str
    width: float
    length: float
    samples: int
    limit_mm: float
    reach_mm: float
    fixed: dict          # side -> local gaps (mm, inf where no fixed ground)
    zones: dict          # side -> [(clearance rule mm, local gaps)]
    scene: object = field(default=None, repr=False, compare=False)     # for the refill prediction (Pour)
    core: object = field(default=None, repr=False, compare=False)      # segment centreline
    centre: object = field(default=None, repr=False, compare=False)    # sample points (n x 2)
    normal: object = field(default=None, repr=False, compare=False)    # right-hand unit normals (n x 2)
    _pour: object = field(default=None, init=False, repr=False, compare=False)
    _rays: object = field(default_factory=OrderedDict, init=False, repr=False, compare=False)
    # A profile may be shared by plans and worker threads: ``_rays`` memoizes a pure function of
    # (width, changed neighbours), so sharing changes no value; the lock keeps the memo consistent.
    _lock: object = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def pour(self):
        """The :class:`Pour` beside this segment, built on first use; None without a scene."""
        if self._pour is None and self.scene is not None and self.core is not None:
            pour = Pour(self.scene, self.layer, self.net, self.segment, self.core)
            with self._lock:
                if self._pour is None:
                    self._pour = pour
        return self._pour

    def models_refill(self):
        """True when a refill is predicted in 2D (:class:`Pour`) rather than by the 1D rule."""
        pour = self.pour() if self.centre is not None else None
        return bool(pour is not None and pour.zones)

    def _refill_rays(self, width, others):
        """Local gaps to the predicted refilled pour per side; None where the 2D prediction does not apply."""
        if not self.models_refill() or width / 2 + self.reach_mm + 0.05 > WINDOW_MM:
            return None
        key = (round(float(width), 9), changed_key(others))
        with self._lock:
            rays = self._rays.get(key)
            if rays is not None:
                self._rays.move_to_end(key)
                return rays
        geometry = self._pour.refilled(self.width, width, others)
        half = width / 2
        rays = {side: _hits(geometry, self.centre + sign * half * self.normal,
                            self.centre + sign * (half + self.reach_mm) * self.normal)
                for side, sign in (("left", -1.0), ("right", 1.0))}
        with self._lock:
            rays = self._rays.setdefault(key, rays)
            self._rays.move_to_end(key)
            while len(self._rays) > 512:
                self._rays.popitem(last=False)
        return rays

    def gaps(self, width, mode="fixed", others=(), refill="pour"):
        """Local gaps per side when the segment is ``width`` mm wide.

        With ``mode`` ``refill``: ``others`` are the other tracks of the net that
        the same edit changes, as (uuid, centreline, width before, width after);
        ``refill`` ``pour`` uses the 2D :class:`Pour` prediction where it
        applies, ``rule`` the one-dimensional clearance rule alone.
        """
        if mode not in MODES:
            raise ValueError(f"zones mode must be one of {', '.join(MODES)}")
        dw = (width - self.width) / 2
        rays = self._refill_rays(width, others) if mode == "refill" and refill == "pour" else None
        out = {}
        for side in SIDES:
            parts = [self.fixed[side] - dw]
            if rays is not None:
                parts.append(rays[side])
            else:
                for rule, g0 in self.zones[side]:
                    if mode == "refill":
                        parts.append(np.where(g0 <= rule + REFILL_TOL_MM, rule, np.maximum(rule, g0 - dw)))
                    else:
                        parts.append(g0 - dw)
            out[side] = np.min(np.vstack(parts), axis=0)
        return out

    def json(self):
        return {"segment": self.segment, "layer": self.layer, "width_mm": self.width,
                "length_mm": round(self.length, 6), "samples": self.samples,
                "ground_limit_mm": round(self.limit_mm, 6), "ray_reach_mm": round(self.reach_mm, 6)}


def _shape(item):
    return item.core.buffer(item.radius, 16) if item.radius > 0 else item.core


def measure(scene, region, layer, track):
    """:class:`Profile` of ``track`` on ``layer`` from the ground copper of ``scene``; None for a zero-length track.

    Ground nets are ``scene.ground``; the substrate height is the region's
    reference for the layer.
    """
    pts = geom.track_points(track)
    line = LineString(pts)
    length = line.length
    if length < 1e-9:
        return None
    ref = region.ref_of.get(layer) or DEFAULT_REFERENCE
    h = float(ref.get("h") or DEFAULT_REFERENCE["h"])
    limit = GROUND_LIMIT_H * h
    reach = limit + RAY_EXTRA_MM
    half = track.width / 2
    n = min(MAX_SAMPLES, max(MIN_SAMPLES, math.ceil(length / SAMPLE_MM)))
    s = (np.arange(n) + 0.5) / n * length
    eps = min(1e-3, length / (4 * n))
    centre = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    ahead = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(s + eps, length)))
    behind = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(s - eps, 0.0)))
    tangent = ahead - behind
    tangent /= np.maximum(np.hypot(tangent[:, 0], tangent[:, 1]), 1e-15)[:, None]
    right = np.column_stack([-tangent[:, 1], tangent[:, 0]])     # y down: +y is the right-hand side heading +x
    window = line.buffer(half + reach + 0.05, 8)
    fixed, zones = [], {}
    for item in scene.near(layer, line, half + reach + 0.05):
        if item.net not in scene.ground or item.net == track.net:
            continue
        shape = _shape(item)
        if item.kind == "zone_fill":
            rule = scene.rules.clearance(track.net, item.net, item.local)[0]
            zones.setdefault(round(rule, 9), []).append(shape.intersection(window))
        else:
            fixed.append(shape)

    hits = _hits
    fixed_union = unary_union(fixed) if fixed else None
    zone_unions = {rule: unary_union(parts) for rule, parts in zones.items()}
    out_fixed, out_zones = {}, {}
    for side, sign in (("left", -1.0), ("right", 1.0)):
        starts = centre + sign * half * right
        ends = centre + sign * (half + reach) * right
        out_fixed[side] = hits(fixed_union, starts, ends)
        out_zones[side] = [(rule, hits(g, starts, ends)) for rule, g in sorted(zone_unions.items())]
    return Profile(track.uuid, track.net, layer, track.width, length, n, limit, reach, out_fixed, out_zones,
                   scene=scene, core=line, centre=centre, normal=right)


def _round(value, digits=6):
    return None if value is None else round(value, digits)


def estimate(region, layer, width, profile=None, mode="fixed", others=(), refill="pour"):
    """Line estimate of a ``width`` mm segment on ``layer``: model, Z0, eps_eff and the gaps used.

    Without ``profile`` (no board copper measured) it is the strip alone over
    its planes, as before same-layer ground was modelled. ``others`` and
    ``refill`` are passed to :meth:`Profile.gaps`.
    """
    ref = region.ref_of.get(layer) or DEFAULT_REFERENCE
    h, eps_r = ref["h"], ref["eps_r"]
    if ref.get("kind") == "stripline":
        z_strip, e_strip = stripline(width, ref["b"], eps_r)
        model = STRIPLINE
    else:
        z_strip, e_strip = microstrip(width, h, eps_r)
        model = MICROSTRIP
    out = {"model": model, "z0_ohm": z_strip, "eps_eff": e_strip, "tan_d": ref.get("tan_d", 0.0),
           "width_mm": width, "zones": mode, "gap_mm": {"left": None, "right": None},
           "gap_min_mm": {"left": None, "right": None}, "ground_coverage": {"left": 0.0, "right": 0.0},
           "gap_used_mm": None, "ground_limit_mm": None, "strip_z0_ohm": z_strip, "gcpw_z0_ohm": None,
           "model_note": "", "model_reason": "not_measured"}
    if profile is None:
        out["model_note"] = "same-layer ground not measured"
        return out
    limit = profile.limit_mm
    out["ground_limit_mm"] = round(limit, 6)
    gaps = profile.gaps(width, mode, others, refill)
    present = {}
    for side in SIDES:
        local = gaps[side]
        median = float(np.median(local))
        out["gap_mm"][side] = _round(median) if math.isfinite(median) else None
        low = float(local.min())
        out["gap_min_mm"][side] = _round(low) if math.isfinite(low) else None
        out["ground_coverage"][side] = round(float(np.mean(local <= limit)), 3)
        present[side] = math.isfinite(median) and median <= limit
    g = out["gap_mm"]
    sides = [s for s in SIDES if present[s]]
    text = lambda v: f"{v:.3f}".rstrip("0").rstrip(".")
    if not sides:
        out.update(model_reason="no_side_ground",
                   model_note=f"no same-layer ground within {text(limit)} mm (3 h) on either side")
        return out
    if len(sides) == 1:
        out["model_reason"] = "one_side"
        out["model_note"] = (f"same-layer ground on one side only ({sides[0]}, gap {text(g[sides[0]])} mm), "
                             "not modelled")
        return out
    if model == STRIPLINE:
        out.update(model_reason="stripline", model_note="same-layer ground on both sides of a stripline, not modelled")
        return out
    if not ref.get("layer"):
        out.update(model_reason="no_reference",
                   model_note="same-layer ground on both sides but no reference plane found under the trace")
        return out
    lo, hi = sorted((g["left"], g["right"]))
    if not (hi - lo <= SYMMETRY_ABS_MM or (lo > 0 and hi <= SYMMETRY_RATIO * lo)):
        out["model_reason"] = "unequal_gaps"
        out["model_note"] = (f"same-layer ground on both sides with unequal gaps (left {text(g['left'])} mm, "
                             f"right {text(g['right'])} mm); asymmetric coplanar waveguide not modelled")
        return out
    used = max((lo + hi) / 2, MIN_GAP_MM)
    z_cpw, e_cpw = grounded_cpw(width, used, h, eps_r)
    out["gcpw_z0_ohm"] = z_cpw
    closed = " (gap closed: copper would overlap)" if lo <= 0 else ""
    if z_cpw <= z_strip:
        out.update(model=GCPW, z0_ohm=z_cpw, eps_eff=e_cpw, gap_used_mm=_round(used), model_reason="both_sides",
                   model_note=f"same-layer ground on both sides, mean gap {text(used)} mm{closed}")
    else:
        out["model_reason"] = "wide_gaps"
        out["model_note"] = (f"same-layer ground on both sides at {text(used)} mm, but there the GCPW closed form "
                             f"({z_cpw:.2f} ohm) is above microstrip, so microstrip is used")
    return out


REASON_SHORT = {"one_side": "ground 1 side", "unequal_gaps": "unequal gaps", "wide_gaps": "gaps wide",
                "stripline": "side ground", "no_reference": "no plane"}


def short(estimate_row):
    """Compact text: model abbreviation, left|right gaps in mm for GCPW, else why side ground was not used."""
    label = SHORT.get(estimate_row["model"], estimate_row["model"])
    if estimate_row["model"] != GCPW:
        reason = REASON_SHORT.get(estimate_row.get("model_reason"))
        return f"{label} ({reason})" if reason else label
    g = estimate_row["gap_mm"]
    fmt = lambda v: "-" if v is None else f"{v:.2f}".rstrip("0").rstrip(".")
    return f"{label} {fmt(g['left'])}|{fmt(g['right'])}"
