"""Impedance target solver for track segments (demo 1).

The line estimate of a segment is :func:`segment_estimate`, which the selection
details of the service and the assistant tools also use. It is a closed form,
not a field solve, chosen per segment by :mod:`metaclaw_board.coplanar`:

* grounded coplanar waveguide (``stackup.grounded_cpw``) when same-layer
  ground copper lies on both sides within 3 h with matching gaps and a
  reference plane is under the trace;
* otherwise microstrip or stripline from the stack and the reference copper
  found under the trace (``solvers.mock.line_params``), with a note saying why
  (no side ground, one side only, unequal gaps, stripline).

Copper thickness, solder mask and frequency dependence are not modelled.
:func:`line_estimate` and :func:`width_for` without a ``profile`` keep the
strip-only estimate they had before same-layer ground was measured.

Widening a segment between pours narrows its gaps. The width solver uses the
gap that will exist after the edit: with ``zones="refill"`` the pour is
refilled as :class:`coplanar.Pour` predicts (knockouts at the zone's clearance
rule to this net around every track the edit widens, then KiCad's minimum
thickness and island removal), so :func:`solve` repeats the per-segment solve
with the widths its neighbours got until they repeat (``REFILL_PASSES`` at
most); with ``zones="fixed"`` every gap shrinks by the width growth per side,
and the clearance checks refuse a width that violates a rule.
"""
from __future__ import annotations

import math

from shapely.geometry import LineString

from . import checks, coplanar, geom
from .solvers import mock

GRID_MM = 0.001          # widths are applied on a 1 um grid (KiCad stores nm)
MAX_WIDTH_MM = 25.0
MODEL_TEXT = ("per-segment closed-form line estimate: grounded coplanar waveguide where same-layer ground lies on "
              "both sides within 3 h with matching gaps, else microstrip or stripline (metaclaw_board.coplanar); "
              "the same estimate as the selection details; not a field solve")
REFILL_TEXT = ("refilled pour predicted in 2D from the present zone fill: knockouts of every widened track of the net "
               "at the zone clearance, copper thinner than the zone minimum thickness and unconnected islands "
               "removed as KiCad's refill does (metaclaw_board.coplanar.Pour); with kicad-cli the candidate is "
               "read back after KiCad's refill (candidate_readback)")


def segment_estimate(region, layer, width, profile=None, zones="fixed", others=()):
    """Estimate dict of a ``width`` mm segment (see :func:`coplanar.estimate`).

    ``others``: the other tracks of the net changed by the same edit, as
    (uuid, centreline, width before, width after); they shape the refilled pour.
    """
    if profile is None:
        z0, eps_eff, tan_d = mock.line_params(region, layer, width)
        row = coplanar.estimate(region, layer, width)
        row.update(z0_ohm=z0, eps_eff=eps_eff, tan_d=tan_d)
        return row
    return coplanar.estimate(region, layer, width, profile, zones, others)


def line_estimate(region, layer, width, profile=None, zones="fixed", others=()):
    """(Z0 ohm, eps_eff) of a ``width`` mm line on ``layer`` of ``region``.

    ``profile`` (from :func:`segment_profiles`) adds the segment's measured
    same-layer ground; without it the strip-only estimate is returned.
    """
    row = segment_estimate(region, layer, width, profile, zones, others)
    return row["z0_ohm"], row["eps_eff"]


def segment_profiles(scene, region, layer, tracks):
    """{track uuid: coplanar.Profile or None} for ``tracks`` on ``layer``."""
    return {t.uuid: coplanar.measure(scene, region, layer, t) for t in tracks}


REFILL_AGREE_OHM = 0.005       # the 1D refill rule's width is kept when the 2D pour agrees within this


def _bisect(z, target, low, high, layer, tol):
    z_low, z_high = z(low), z(high)
    if not z_high <= target <= z_low:
        raise ValueError(f"Target {target} ohm is outside the line model's range "
                         f"[{z_high:.2f}, {z_low:.2f}] ohm for {low}..{high} mm on {layer}")
    for _ in range(200):
        mid = (low + high) / 2
        if z(mid) > target:
            low = mid
        else:
            high = mid
        if high - low < tol:
            break
    return (low + high) / 2


def width_for(region, layer, target, low=0.01, high=MAX_WIDTH_MM, profile=None, zones="fixed", others=()):
    """Width (mm) whose line estimate equals ``target`` ohm; bisection on the model.

    With a ``profile`` the gaps follow the width as ``zones`` says (see the
    module docstring). With ``refill`` and a 2D pour prediction the bisection
    first runs on the one-dimensional clearance rule; that width is kept when
    the 2D refill (with ``others``) gives the same Z0 within
    ``REFILL_AGREE_OHM``, else the bisection is repeated on the 2D refill
    (to 0.1 um) — pour that the edit leaves as an island or too thin changes
    the line model there.
    """
    z = lambda w: line_estimate(region, layer, w, profile, zones, others)[0]
    if zones != "refill" or profile is None or not profile.models_refill():
        return _bisect(z, target, low, high, layer, 1e-9)
    rule = lambda w: coplanar.estimate(region, layer, w, profile, zones, others, refill="rule")["z0_ohm"]
    try:
        width = _bisect(rule, target, low, high, layer, 1e-9)
    except ValueError:
        width = None
    if width is not None and abs(z(width) - target) <= REFILL_AGREE_OHM:
        return width
    return _bisect(z, target, low, high, layer, 1e-7)


def floor_grid(value):
    return math.floor(value / GRID_MM + 1e-9) * GRID_MM


def ceil_grid(value):
    return math.ceil(value / GRID_MM - 1e-9) * GRID_MM


def _line_fields(row, suffix):
    return {f"model{suffix}": row["model"], f"gap{suffix}_mm": dict(row["gap_mm"]),
            f"gap_used{suffix}_mm": row["gap_used_mm"], f"model_note{suffix}": row["model_note"]}


def _summary_row(row):
    keep = ("model", "z0_ohm", "eps_eff", "width_mm", "zones", "gap_mm", "gap_min_mm", "ground_coverage",
            "gap_used_mm", "ground_limit_mm", "strip_z0_ohm", "gcpw_z0_ohm", "model_note", "model_reason")
    out = {k: row[k] for k in keep}
    for k in ("z0_ohm", "eps_eff", "strip_z0_ohm", "gcpw_z0_ohm"):
        if out[k] is not None:
            out[k] = round(out[k], 3 if k != "eps_eff" else 4)
    return out


def representative(rows, key):
    """The value of ``key`` shared by the greatest total length of ``rows`` (dicts with length_mm)."""
    weight = {}
    for r in rows:
        weight[r[key]] = weight.get(r[key], 0.0) + r["length_mm"]
    return max(weight, key=lambda v: (weight[v], -v))


def solve(board, scene, region, net, layer, target, segments=None, skip=lambda item: False, zones=None,
          profiles=None, pool=None, on_widths=None):
    """Per-segment widths that approach ``target`` ohm while every clearance check passes.

    ``profiles`` ({track uuid: profile} of this scene, from :func:`segment_profiles`) are
    used instead of measuring again; their refill memo is that of a pure function, so
    sharing them changes no value. With ``pool`` (a thread pool) the segments of one
    pass are solved side by side; each depends only on the widths of the previous
    pass, so the result is the one the sequential loop gives. ``on_widths`` is called
    once with [(track uuid, old width, new width)] when the widths are final, before
    the per-segment rows are written (the caller may start work that needs only them).

    Each segment's required width comes from its own line model (see the
    module docstring) with the gaps that exist after the edit (``zones``:
    ``refill`` or ``fixed``, default ``fixed``). The largest width up to that
    requirement that passes :func:`checks.track_checks` is found by binary
    search on the 1 um grid. A narrower requirement is limited by the minimum
    track width rule.
    """
    zones = zones or "fixed"
    if zones not in coplanar.MODES:
        raise ValueError(f"zones must be one of {', '.join(coplanar.MODES)}")
    rows = [t for t in board.tracks if t.net == net and t.layer == layer]
    if segments is not None:
        wanted = set(segments)
        rows = [t for t in rows if t.uuid in wanted]
        missing = wanted - {t.uuid for t in rows}
        if missing:
            raise ValueError(f"Segments not on {net}/{layer}: {', '.join(sorted(missing))}")
    if not rows:
        raise ValueError(f"Net {net!r} has no tracks on {layer}")
    known = profiles or {}
    missing = [t for t in rows if t.uuid not in known]
    profiles = {**{t.uuid: known[t.uuid] for t in rows if t.uuid in known},
                **segment_profiles(scene, region, layer, missing)}
    run = (lambda fn, items: list(pool.map(fn, items))) if pool is not None and len(rows) > 1 else (
        lambda fn, items: [fn(item) for item in items])
    cores = {t.uuid: LineString(geom.track_points(t)) for t in rows}
    baselines = {t.uuid: checks.track_checks(scene, net, layer, t.uuid, cores[t.uuid], t.width, skip=skip)
                 for t in rows}
    chosen = {}                 # written between passes only, read by the tasks of a pass

    def choose(t, required):
        """(new width, outcome) for ``required``: the widest width up to it that passes the clearance checks."""
        hit = chosen.get((t.uuid, required))
        return hit or _choose(scene, net, layer, t, cores[t.uuid], baselines[t.uuid], skip, required)

    def others_of(t, widths):
        # The refilled pour beside a segment depends on every track the edit widens near it.
        if zones != "refill":
            return ()
        c = cores[t.uuid]
        return tuple((o.uuid, cores[o.uuid], o.width, widths[o.uuid]) for o in rows
                     if o.uuid != t.uuid and abs(widths[o.uuid] - o.width) > 1e-12
                     and cores[o.uuid].distance(c) < coplanar.WINDOW_MM)

    # Each pass solves every segment against the widths the previous pass chose
    # for the others, until the widths repeat (refill) or once (fixed pours).
    widths = {t.uuid: t.width for t in rows}
    passes_run = 0
    for passes_run in range(1, REFILL_PASSES + 1):
        def one(t, widths=widths):
            required = width_for(region, layer, target, profile=profiles[t.uuid], zones=zones,
                                 others=others_of(t, widths))
            return required, choose(t, required)
        state = {}
        for t, (required, picked) in zip(rows, run(one, rows)):
            chosen[(t.uuid, required)] = picked
            state[t.uuid] = (required,) + picked
        new_widths = {u: s[1] for u, s in state.items()}
        settled = new_widths == widths
        widths = new_widths
        if settled or zones != "refill":
            break
    if on_widths is not None:
        on_widths([(t.uuid, t.width, widths[t.uuid]) for t in rows])

    def warm(t):
        # The two refill predictions each final row needs, side by side; the rows below read the memo.
        profile, others = profiles[t.uuid], others_of(t, widths)
        if profile is not None and zones == "refill":
            for width in (state[t.uuid][1], state[t.uuid][0]):
                if not (abs(width - t.width) < 1e-12 and not others):
                    profile.gaps(width, zones, others)
    if pool is not None and len(rows) > 1:
        run(warm, rows)
    out = []
    for t in rows:
        profile = profiles[t.uuid]
        others = others_of(t, widths)          # the widths the candidate gets
        required, new, reason = state[t.uuid]
        core, baseline = cores[t.uuid], baselines[t.uuid]
        before = segment_estimate(region, layer, t.width, profile, "fixed")
        old_z = before["z0_ohm"]
        final = checks.track_checks(scene, net, layer, t.uuid, core, new, baseline, skip)
        limit = None
        if reason in ("clearance limited", "cannot widen"):
            # The neighbour that stops the next grid step is the limiting object.
            blocked = checks.track_checks(scene, net, layer, t.uuid, core, round(new + GRID_MM, 6), baseline, skip)
            failing = [c for c in blocked if not c["passed"]]
            limit = [{"check": c["check"], "nearest": c["nearest"], "measured_mm_at_final_width": next(
                f["measured_mm"] for f in final if f["check"] == c["check"]), "rule_mm": c["rule_mm"],
                "rule_source": c["rule_source"]} for c in failing]
        # An unchanged segment keeps its measured gaps unless widened neighbours reshape its
        # refilled pour; a changed one gets the gaps of the edit.
        unchanged = abs(new - t.width) < 1e-12 and not others
        after = before if unchanged else segment_estimate(region, layer, new, profile, zones, others)
        at_required = segment_estimate(region, layer, required, profile, zones, others)
        new_z = after["z0_ohm"]
        row = {"segment": t.uuid, "length_mm": round(geom.track_length(t), 6),
               "old_width_mm": t.width, "new_width_mm": new, "required_width_mm": round(required, 6),
               "old_z0_ohm": round(old_z, 3), "new_z0_ohm": round(new_z, 3),
               "required_z0_ohm": round(at_required["z0_ohm"], 3),
               "outcome": reason, "improved": abs(new - t.width) > 1e-12 and abs(new_z - target) < abs(old_z - target),
               "limited_by": limit, "checks": final}
        row.update(_line_fields(after, ""))
        row.update(_line_fields(before, "_before"))
        row.update(model_required=at_required["model"], gap_after_mm=dict(after["gap_mm"]),
                   line_before=_summary_row(before), line_after=_summary_row(after),
                   line_at_required=_summary_row(at_required),
                   ground=profile.json() if profile is not None else None,
                   refill_neighbours=[o[0] for o in others])
        out.append(row)
    req = representative(out, "required_width_mm")
    z_req = next(r["required_z0_ohm"] for r in out if r["required_width_mm"] == req)
    widths_req = [r["required_width_mm"] for r in out]
    return {"target_ohm": target, "required_width_mm": req, "required_z0_ohm": z_req,
            "required_width_range_mm": [min(widths_req), max(widths_req)],
            "required_width_note": ("each segment has its own required width (its own line model and gaps); "
                                    "required_width_mm is the one shared by the most track length"),
            "reference": region.ref_of.get(layer), "segments": out, "zones": zones,
            "ground_limit_h": coplanar.GROUND_LIMIT_H, "model": MODEL_TEXT,
            "refill_model": REFILL_TEXT if zones == "refill" else None, "refill_passes": passes_run}


REFILL_PASSES = 4


def _choose(scene, net, layer, t, core, baseline, skip, required):
    """(new width, outcome) of segment ``t`` for a ``required`` width (see :func:`solve`)."""

    def passes(w):
        return all(c["passed"] for c in checks.track_checks(scene, net, layer, t.uuid, core, w, baseline, skip))

    # A width that already is one of the two grid values next to the required width is kept: widening
    # rounds up and narrowing rounds down, so without this a plan repeated on its own accepted result
    # would move the segment by one grid step back and forth.
    if (min(abs(t.width - floor_grid(required)), abs(t.width - ceil_grid(required))) < 1e-9
            and t.width >= scene.rules["min_track_width_mm"] - 1e-12):
        return t.width, "target reached"
    if required >= t.width:
        goal = ceil_grid(required)
        if passes(goal):
            new, reason = goal, "target reached"
        elif not passes(t.width + GRID_MM):
            new, reason = t.width, "cannot widen"
        else:
            lo, hi = t.width + GRID_MM, goal         # lo passes, hi fails
            while hi - lo > GRID_MM / 2:
                mid = floor_grid((lo + hi) / 2)
                if mid <= lo + 1e-12:
                    break
                if passes(mid):
                    lo = mid
                else:
                    hi = mid
            new, reason = round(lo, 6), "clearance limited"
    else:
        floor_w = max(floor_grid(required), scene.rules["min_track_width_mm"])
        new = round(floor_w, 6)
        reason = "target reached" if new <= required + GRID_MM else "minimum track width limited"
    return new, reason
