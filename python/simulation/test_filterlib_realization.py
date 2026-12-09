"""Tests for filterlib.realization — microstrip models, empirical
coupling curves, tapped-feed external Q and the open-loop layout
generator (pinned geometry schema)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from filterlib import realization as rz


RO4350B = {
    "name": "RO4350B",
    "er": 3.66,
    "h_mm": 0.508,
    "tand": 0.0037,
    "metal_thickness_um": 35,
}


# ---------------------------------------------------------------------------
# Geometry helpers (test-local)
# ---------------------------------------------------------------------------

def _shoelace(points):
    area = 0.0
    n = len(points)
    for k in range(n):
        x1, y1 = points[k]
        x2, y2 = points[(k + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _orient(p, q, r):
    v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    if abs(v) < 1e-12:
        return 0
    return 1 if v > 0 else -1


def _on_segment(p, q, r):
    return (min(p[0], r[0]) - 1e-12 <= q[0] <= max(p[0], r[0]) + 1e-12 and
            min(p[1], r[1]) - 1e-12 <= q[1] <= max(p[1], r[1]) + 1e-12)


def _segments_touch(a, b, c, d):
    o1, o2 = _orient(a, b, c), _orient(a, b, d)
    o3, o4 = _orient(c, d, a), _orient(c, d, b)
    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and _on_segment(a, c, b):
        return True
    if o2 == 0 and _on_segment(a, d, b):
        return True
    if o3 == 0 and _on_segment(c, a, d):
        return True
    if o4 == 0 and _on_segment(c, b, d):
        return True
    return False


def _polygon_is_simple(points):
    n = len(points)
    edges = [(points[k], points[(k + 1) % n]) for k in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if j == i or (j == (i + 1) % n) or ((j + 1) % n == i):
                continue  # adjacent edges share an endpoint by design
            if _segments_touch(edges[i][0], edges[i][1], edges[j][0], edges[j][1]):
                return False
    return True


def _pt_seg_dist(p, a, b):
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    cx, cy = ax + t * dx, ay + t * dy
    return math.hypot(px - cx, py - cy)


def _seg_seg_dist(a, b, c, d):
    if _segments_touch(a, b, c, d):
        return 0.0
    return min(
        _pt_seg_dist(a, c, d), _pt_seg_dist(b, c, d),
        _pt_seg_dist(c, a, b), _pt_seg_dist(d, a, b),
    )


def _polygon_distance(pts1, pts2):
    n1, n2 = len(pts1), len(pts2)
    best = float("inf")
    for i in range(n1):
        a, b = pts1[i], pts1[(i + 1) % n1]
        for j in range(n2):
            c, d = pts2[j], pts2[(j + 1) % n2]
            best = min(best, _seg_seg_dist(a, b, c, d))
    return best


# ---------------------------------------------------------------------------
# Hammerstad-Jensen microstrip
# ---------------------------------------------------------------------------

def test_50ohm_width_on_ro4350b_in_expected_range():
    w = rz.microstrip_synth_width(50.0, 3.66, 0.508)
    assert 1.0 <= w <= 1.25


def test_width_synthesis_round_trips_z0_within_half_percent():
    for z0 in (30.0, 50.0, 75.0):
        w = rz.microstrip_synth_width(z0, 3.66, 0.508)
        back = rz.microstrip_analysis(w, 3.66, 0.508)["z0"]
        assert abs(back - z0) / z0 < 0.005


def test_eeff_in_plausible_range_for_50ohm_line():
    w = rz.microstrip_synth_width(50.0, 3.66, 0.508)
    eeff = rz.microstrip_analysis(w, 3.66, 0.508)["eeff"]
    assert 2.6 <= eeff <= 3.1
    # a nearby explicit width behaves the same
    eeff_11 = rz.microstrip_analysis(1.1, 3.66, 0.508)["eeff"]
    assert 2.6 <= eeff_11 <= 3.1


def test_guided_wavelength_at_2p44ghz():
    lam = rz.guided_wavelength_mm(2.44e9, 1.1, 3.66, 0.508)
    assert 70.0 <= lam <= 80.0


def test_analysis_rejects_bad_inputs():
    with pytest.raises(ValueError):
        rz.microstrip_analysis(-1.0, 3.66, 0.508)
    with pytest.raises(ValueError):
        rz.guided_wavelength_mm(0.0, 1.0, 3.66, 0.508)


# ---------------------------------------------------------------------------
# Coupling curves
# ---------------------------------------------------------------------------

def test_calib_dict_exposed_with_all_orientations():
    assert set(rz.CALIB) == {"electric", "magnetic", "mixed"}
    for consts in rz.CALIB.values():
        assert consts["k0"] > 0 and consts["alpha"] > 0


@pytest.mark.parametrize("orientation", ["electric", "magnetic", "mixed"])
def test_coupling_at_small_gap_plausible(orientation):
    k = rz.coupling_vs_gap(0.2, orientation, RO4350B)
    assert 0.03 <= k <= 0.09


@pytest.mark.parametrize("orientation", ["electric", "magnetic", "mixed"])
def test_coupling_monotonically_decreasing(orientation):
    gaps = np.linspace(0.1, 3.0, 40)
    ks = [rz.coupling_vs_gap(g, orientation, RO4350B) for g in gaps]
    assert all(k1 > k2 for k1, k2 in zip(ks, ks[1:]))


@pytest.mark.parametrize("orientation", ["electric", "magnetic", "mixed"])
def test_coupling_decays_fast_enough(orientation):
    k_03 = rz.coupling_vs_gap(0.3, orientation, RO4350B)
    k_20 = rz.coupling_vs_gap(2.0, orientation, RO4350B)
    assert k_20 < k_03 / 3.0


@pytest.mark.parametrize("orientation", ["electric", "magnetic", "mixed"])
def test_gap_for_coupling_round_trip(orientation):
    for k_target in (0.01, 0.03, 0.06):
        g = rz.gap_for_coupling(k_target, orientation, RO4350B)
        assert g > 0
        assert rz.coupling_vs_gap(g, orientation, RO4350B) == pytest.approx(
            k_target, rel=1e-6
        )


def test_gap_for_coupling_rejects_unrealizable():
    with pytest.raises(ValueError):
        rz.gap_for_coupling(0.9, "electric", RO4350B)
    with pytest.raises(ValueError):
        rz.gap_for_coupling(-0.1, "mixed", RO4350B)
    with pytest.raises(ValueError):
        rz.coupling_vs_gap(0.5, "diagonal", RO4350B)


# ---------------------------------------------------------------------------
# Tapped-line external Q
# ---------------------------------------------------------------------------

RES = {"side_mm": 10.3, "strip_length_mm": 36.6,
       "z0_res_ohm": 50.0, "feed_z0_ohm": 50.0}


def test_external_q_tap_within_side():
    t = rz.external_q_tap(11.7, RES, RO4350B)
    assert rz.MIN_TRACE_WIDTH_MM <= t <= RES["side_mm"] / 2.0


def test_external_q_tap_monotonic():
    # Higher Qe (weaker coupling) -> tap closer to the strip midpoint
    # (side centre) -> larger distance from the corner.
    taps = [rz.external_q_tap(q, RES, RO4350B) for q in (5.0, 10.0, 20.0, 40.0)]
    assert all(t1 < t2 for t1, t2 in zip(taps, taps[1:]))


def test_external_q_tap_matches_sin2_relation():
    qe = 15.0
    t = rz.external_q_tap(qe, RES, RO4350B)
    d = RES["side_mm"] / 2.0 - t  # distance from strip midpoint
    qe_back = (math.pi / 2.0) * (RES["feed_z0_ohm"] / RES["z0_res_ohm"]) / \
        math.sin(math.pi * d / RES["strip_length_mm"]) ** 2
    assert qe_back == pytest.approx(qe, rel=1e-9)


# ---------------------------------------------------------------------------
# Layout generator — representative folded 4-pole quadruplet
# ---------------------------------------------------------------------------

def _folded_4pole_matrix():
    """Plausible lowpass-normalized folded quadruplet coupling matrix
    (N+2 = 6): mainline M12=M34=0.91, M23=0.70, cross M14=-0.15,
    MS1=ML4=1.02."""
    M = np.zeros((6, 6))

    def sym(i, j, v):
        M[i, j] = M[j, i] = v

    sym(0, 1, 1.02)   # source - res1
    sym(1, 2, 0.91)
    sym(2, 3, 0.70)
    sym(3, 4, 0.91)
    sym(1, 4, -0.15)  # cross coupling -> transmission zeros
    sym(4, 5, 1.02)   # res4 - load
    return M


SPEC = {
    "f0_hz": 2.44e9,
    "bw_hz": 2.0e8,   # FBW = 0.082
    "order": 4,
    "return_loss_db": 20.0,
    "tx_zeros": [1.8, -1.8],
    "topology": "folded",
    "technology": "microstrip_open_loop",
    "substrate": RO4350B,
    "z0": 50.0,
}


@pytest.fixture(scope="module")
def geom():
    return rz.design_open_loop_filter(SPEC, _folded_4pole_matrix())


def test_geometry_schema_fields(geom):
    assert geom["schema"] == "metaclaw.filter-geometry/1.0"
    assert geom["units"] == "mm"
    assert geom["substrate"]["er"] == pytest.approx(3.66)
    assert set(geom["board"]) == {"w_mm", "l_mm"}
    assert geom["board"]["w_mm"] > 0 and geom["board"]["l_mm"] > 0
    for shape in geom["shapes"]:
        assert shape["type"] == "polygon"
        assert shape["layer"] == "top"
        assert len(shape["points_mm"]) >= 3
    assert geom["meta"]["f0_hz"] == pytest.approx(2.44e9)
    assert geom["meta"]["bw_hz"] == pytest.approx(2.0e8)


def test_shape_count_and_ids(geom):
    ids = [s["id"] for s in geom["shapes"]]
    # N resonators + 2 feed lines (or more)
    assert len(ids) >= 4 + 2
    for i in range(1, 5):
        assert f"res{i}" in ids
    assert "feed_in" in ids and "feed_out" in ids


def test_polygons_simple_and_ccw(geom):
    for shape in geom["shapes"]:
        pts = shape["points_mm"]
        assert _shoelace(pts) > 0, f"{shape['id']} not CCW"
        assert _polygon_is_simple(pts), f"{shape['id']} self-intersects"


def test_polygons_inside_board(geom):
    bw, bl = geom["board"]["w_mm"], geom["board"]["l_mm"]
    for shape in geom["shapes"]:
        for x, y in shape["points_mm"]:
            assert -1e-6 <= x <= bw + 1e-6
            assert -1e-6 <= y <= bl + 1e-6


def test_min_gap_between_non_connected_shapes(geom):
    shapes = {s["id"]: s["points_mm"] for s in geom["shapes"]}
    connected = {frozenset(("feed_in", "res1")), frozenset(("feed_out", "res4"))}
    ids = sorted(shapes)
    for a_idx in range(len(ids)):
        for b_idx in range(a_idx + 1, len(ids)):
            a, b = ids[a_idx], ids[b_idx]
            d = _polygon_distance(shapes[a], shapes[b])
            if frozenset((a, b)) in connected:
                assert d <= 1e-6, f"{a}/{b} should touch (feed junction)"
            else:
                assert d >= rz.MIN_GAP_MM - 1e-6, (
                    f"gap {a}/{b} = {d:.4f} mm below fab minimum"
                )


def test_min_trace_width_manufacturable(geom):
    # Feed rectangles are w50 wide; resonator trace width equals the
    # 50-ohm width by construction. Verify via the feed rectangle height.
    feed = next(s for s in geom["shapes"] if s["id"] == "feed_in")
    ys = [p[1] for p in feed["points_mm"]]
    assert max(ys) - min(ys) >= 0.15
    for port in geom["ports"]:
        assert port["width_mm"] >= 0.15


def test_feed_polygons_touch_their_board_edges(geom):
    bw = geom["board"]["w_mm"]
    feed_in = next(s for s in geom["shapes"] if s["id"] == "feed_in")
    feed_out = next(s for s in geom["shapes"] if s["id"] == "feed_out")
    assert min(p[0] for p in feed_in["points_mm"]) == pytest.approx(0.0, abs=1e-9)
    assert max(p[0] for p in feed_out["points_mm"]) == pytest.approx(bw, abs=1e-6)


def test_ports_on_west_and_east_edges(geom):
    ports = {p["id"]: p for p in geom["ports"]}
    assert ports["P1"]["edge"] == "west" and ports["P1"]["x_mm"] == 0.0
    assert ports["P2"]["edge"] == "east"
    assert ports["P2"]["x_mm"] == pytest.approx(geom["board"]["w_mm"])
    for p in ports.values():
        assert 0.0 < p["y_mm"] < geom["board"]["l_mm"]


def test_board_margins_at_least_3h(geom):
    h = RO4350B["h_mm"]
    bw, bl = geom["board"]["w_mm"], geom["board"]["l_mm"]
    for shape in geom["shapes"]:
        if shape["id"].startswith("feed"):
            continue  # feeds intentionally reach the edge
        for x, y in shape["points_mm"]:
            assert x >= 3 * h - 1e-6 and x <= bw - 3 * h + 1e-6
            assert y >= 3 * h - 1e-6 and y <= bl - 3 * h + 1e-6


def test_couplings_report(geom):
    coup = geom["couplings"]
    fbw = SPEC["bw_hz"] / SPEC["f0_hz"]
    kmap = {(i, j): k for i, j, k in coup["k"]}
    assert kmap[(1, 2)] == pytest.approx(fbw * 0.91, rel=1e-3)
    assert kmap[(2, 3)] == pytest.approx(fbw * 0.70, rel=1e-3)
    assert kmap[(3, 4)] == pytest.approx(fbw * 0.91, rel=1e-3)
    assert kmap[(1, 4)] == pytest.approx(fbw * -0.15, rel=1e-3)
    assert coup["qe_in"] == pytest.approx(1.0 / (fbw * 1.02 ** 2), rel=1e-3)
    assert coup["qe_out"] == pytest.approx(coup["qe_in"], rel=1e-6)
    # cross coupling is electric, mainline magnetic/mixed
    assert coup["orientations"]["1-4"] == "electric"
    for pair in ("1-2", "2-3", "3-4"):
        assert coup["orientations"][pair] in ("magnetic", "mixed")
    for gap in coup["gaps_mm"].values():
        assert gap >= rz.MIN_GAP_MM


def test_realized_gaps_invert_coupling_model(geom):
    coup = geom["couplings"]
    for i, j, k in coup["k"]:
        key = f"{i}-{j}"
        if key not in coup["gaps_mm"]:
            continue
        orient = coup["orientations"][key]
        k_model = rz.coupling_vs_gap(coup["gaps_mm"][key], orient, RO4350B)
        assert k_model == pytest.approx(abs(k), rel=2e-3)


def test_design_log_is_human_readable(geom):
    log = geom["design_log"]
    assert isinstance(log, list) and len(log) >= 6
    assert all(isinstance(line, str) and line for line in log)
    joined = " ".join(log)
    assert "Hammerstad-Jensen" in joined
    assert "gap" in joined
    assert "Qe" in joined or "External Q" in joined


def test_design_accepts_object_spec(geom):
    class SpecObj:
        f0_hz = 2.44e9
        bw_hz = 2.0e8
        substrate = RO4350B
        z0 = 50.0

    geom2 = rz.design_open_loop_filter(SpecObj(), _folded_4pole_matrix())
    assert geom2["board"]["w_mm"] == pytest.approx(geom["board"]["w_mm"])
    assert len(geom2["shapes"]) == len(geom["shapes"])
