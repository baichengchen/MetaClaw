"""Grounded coplanar waveguide: the closed form, the measured same-layer gaps and their use.

The closed form is checked against an independent evaluation (complete elliptic
integrals by the arithmetic-geometric mean, not scipy), exact limits, and
monotonicity. Its relation to microstrip at wide gaps is measured and stated,
not assumed: the conformal-mapping form does not tend to microstrip.
"""
import json
import math

import pytest

pytest.importorskip("numpy", reason="Board line models require numpy")
pytest.importorskip("shapely", reason="Board line models require shapely")
pytest.importorskip("scipy", reason="The grounded coplanar waveguide model requires scipy")

from metaclaw_board import assistant_tools as A, checks, coplanar, impedance, region as R
from metaclaw_board.board import Board
from metaclaw_board.service import App, BoardService
from metaclaw_board.stackup import grounded_cpw, k_ratio, microstrip

from . import cpw_boards as CB

H, ER = 0.5, 4.2            # the synthetic stack (edit_boards): 0.5 mm FR-4


# ---- independent evaluation ---------------------------------------------------------

def k_agm(k):
    """K(k) = pi / (2 AGM(1, k')) by the arithmetic-geometric mean (independent of scipy)."""
    a, b = 1.0, math.sqrt((1 - k) * (1 + k))
    for _ in range(100):
        a, b = (a + b) / 2, math.sqrt(a * b)
        if abs(a - b) <= 1e-16 * a:
            break
    return math.pi / (2 * a)


def gcpw_agm(w, gap, h, eps_r):
    a, b = w / 2, w / 2 + gap
    k = a / b
    k1 = math.tanh(math.pi * a / (2 * h)) / math.tanh(math.pi * b / (2 * h))
    kp, k1p = math.sqrt(1 - k * k), math.sqrt(1 - k1 * k1)
    r, r1 = k_agm(k) / k_agm(kp), k_agm(k1) / k_agm(k1p)
    q = r1 / r
    eps_eff = (1 + eps_r * q) / (1 + q)
    return 60 * math.pi / math.sqrt(eps_eff) / (r + r1), eps_eff


@pytest.mark.parametrize("w,gap,h,eps_r", [(0.381, 0.5, 0.57912, 4.2), (0.3, 0.3, 0.5, 4.2), (1.0, 0.2, 0.254, 3.66),
                                           (0.1, 0.05, 0.1, 10.2), (2.0, 1.0, 1.6, 4.5), (0.2, 2.0, 0.2, 2.2)])
def test_closed_form_matches_independent_agm_evaluation(w, gap, h, eps_r):
    z, e = grounded_cpw(w, gap, h, eps_r)
    z_ref, e_ref = gcpw_agm(w, gap, h, eps_r)
    assert z == pytest.approx(z_ref, rel=1e-9) and e == pytest.approx(e_ref, rel=1e-9)


def test_k_ratio_against_scipy_ellipk_and_self_duality():
    from scipy.special import ellipk
    for k in (0.01, 0.2, 0.5, 0.9, 0.999):
        m = k * k
        assert k_ratio(m, 1 - m) == pytest.approx(ellipk(m) / ellipk(1 - m), rel=1e-12)
        assert k_ratio(m, 1 - m) * k_ratio(1 - m, m) == pytest.approx(1.0, rel=1e-12)
    assert k_ratio(0.5, 0.5) == pytest.approx(1.0, rel=1e-15)


def test_exact_limits():
    # Air everywhere: eps_eff is exactly 1 for any geometry.
    for w, gap in ((0.3, 0.3), (2.0, 0.1), (0.1, 3.0)):
        assert grounded_cpw(w, gap, 0.5, 1.0)[1] == pytest.approx(1.0, abs=1e-12)
    # A remote backing plane leaves classic CPW on a thick substrate: eps_eff (1 + eps_r) / 2 and, for
    # k = a / b = 1/sqrt(2) (self-dual, K(k) = K(k')), Z0 = 30 pi / sqrt(eps_eff).
    w = 1.0
    gap = w / 2 * (math.sqrt(2) - 1)
    for eps_r in (1.0, 4.2, 10.2):
        z, e = grounded_cpw(w, gap, 1e4, eps_r)
        assert e == pytest.approx((1 + eps_r) / 2, rel=1e-6)
        assert z == pytest.approx(30 * math.pi / math.sqrt((1 + eps_r) / 2), rel=1e-6)


def test_numerically_safe_at_extreme_moduli():
    # Very wide strip (k1' underflows, asymptotic branch) is finite and continuous with the direct branch.
    values = [grounded_cpw(w, 0.2, 0.05, 4.2)[0] for w in (8.0, 12.0, 16.0, 20.0, 25.0)]
    assert all(math.isfinite(v) and v > 0 for v in values) and values == sorted(values, reverse=True)
    # Very narrow strip in a wide slot (k near 0) is finite.
    z, e = grounded_cpw(0.01, 20.0, 0.5, 4.2)
    assert math.isfinite(z) and 1 < e < 4.2
    with pytest.raises(ValueError):
        grounded_cpw(0.3, 0.0, 0.5, 4.2)


def test_monotone_in_width_and_gap():
    widths = [0.05 * i for i in range(1, 60)]
    gaps = [0.05 * i for i in range(1, 40)]
    for gap in (0.1, 0.3, 1.0):
        z = [grounded_cpw(w, gap, H, ER)[0] for w in widths]
        assert all(a > b for a, b in zip(z, z[1:]))
    for w in (0.1, 0.3, 1.0):
        z = [grounded_cpw(w, g, H, ER)[0] for g in gaps]
        assert all(a < b for a, b in zip(z, z[1:]))


def test_wide_gap_relation_to_microstrip_is_measured():
    """The closed form does not tend to microstrip at wide gaps: eps_eff tends to eps_r.

    Measured on this formula (eps_r 2.2 to 10.2, w/h 0.2 to 4): it equals the
    Hammerstad microstrip value at a gap of 1.58 h to 1.70 h, lies below it at
    smaller gaps and above it at larger gaps; at a gap of 50 h it is 7 % to 18 %
    above microstrip for w/h 0.1 to 10 (eps_r 4.2). The model therefore never
    uses it above the microstrip value.
    """
    for eps_r in (2.2, 3.66, 4.2, 10.2):
        for u in (0.2, 0.5, 1.0, 2.0, 4.0):
            zm = microstrip(u * H, H, eps_r)[0]
            assert grounded_cpw(u * H, 1.5 * H, H, eps_r)[0] < zm < grounded_cpw(u * H, 1.75 * H, H, eps_r)[0]
    for u in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
        excess = grounded_cpw(u * H, 50 * H, H, ER)[0] / microstrip(u * H, H, ER)[0] - 1
        assert 0.06 < excess < 0.19
    # eps_eff climbs (logarithmically slowly) past the microstrip value toward eps_r.
    eps = [grounded_cpw(0.3, g, H, ER)[1] for g in (10 * H, 100 * H, 1e4)]
    assert eps == sorted(eps) and eps[0] > microstrip(0.3, H, ER)[1] and 3.7 < eps[-1] < ER


# ---- measured gaps on synthetic boards -----------------------------------------------

def _scene(tmp_path, **options):
    path = CB.write(tmp_path, **options)
    board = Board(path)
    region = R.extract(board, "RF")
    scene = checks.Scene(board, checks.design_rules(path), R.guess_reference(board))
    track = next(t for t in board.tracks if t.uuid == CB.RF_SEG)
    return board, region, scene, track, coplanar.measure(scene, region, "F.Cu", track)


def test_symmetric_pour_is_grounded_cpw(tmp_path):
    board, region, scene, track, profile = _scene(tmp_path, gap_top=0.3, gap_bottom=0.3)
    row = coplanar.estimate(region, "F.Cu", 0.3, profile)
    assert row["model"] == coplanar.GCPW and row["model_reason"] == "both_sides"
    assert row["gap_mm"] == {"left": pytest.approx(0.3, abs=1e-6), "right": pytest.approx(0.3, abs=1e-6)}
    assert row["ground_coverage"] == {"left": 1.0, "right": 1.0} and row["ground_limit_mm"] == 1.5
    assert row["z0_ohm"] == pytest.approx(grounded_cpw(0.3, 0.3, H, ER)[0], rel=1e-6)
    assert row["strip_z0_ohm"] == pytest.approx(microstrip(0.3, H, ER)[0]) and row["z0_ohm"] < row["strip_z0_ohm"]
    # Without the measured profile the estimate is the strip alone, as before.
    assert impedance.line_estimate(region, "F.Cu", 0.3)[0] == pytest.approx(microstrip(0.3, H, ER)[0])
    assert coplanar.short(row) == "GCPW 0.3|0.3"


@pytest.mark.parametrize("top,bottom,reason,note", [
    (0.3, None, "one_side", "same-layer ground on one side only (left, gap 0.3 mm), not modelled"),
    (None, 0.4, "one_side", "same-layer ground on one side only (right, gap 0.4 mm), not modelled"),
    (0.3, 0.6, "unequal_gaps", "unequal gaps (left 0.3 mm, right 0.6 mm); asymmetric coplanar waveguide not modelled"),
    (1.2, 1.2, "wide_gaps", "is above microstrip, so microstrip is used"),
    (None, None, "no_side_ground", "no same-layer ground within 1.5 mm (3 h) on either side"),
    (1.6, 1.6, "no_side_ground", "no same-layer ground within 1.5 mm (3 h) on either side")])
def test_other_cases_are_microstrip_and_say_why(tmp_path, top, bottom, reason, note):
    _, region, _, _, profile = _scene(tmp_path, gap_top=top, gap_bottom=bottom)
    row = coplanar.estimate(region, "F.Cu", 0.3, profile)
    assert row["model"] == coplanar.MICROSTRIP and row["model_reason"] == reason and note in row["model_note"]
    assert row["z0_ohm"] == pytest.approx(microstrip(0.3, H, ER)[0])


def test_symmetry_tolerance_uses_the_mean_gap(tmp_path):
    _, region, _, _, profile = _scene(tmp_path, gap_top=0.3, gap_bottom=0.36)
    row = coplanar.estimate(region, "F.Cu", 0.3, profile)
    assert row["model"] == coplanar.GCPW and row["gap_used_mm"] == pytest.approx(0.33, abs=1e-6)
    assert row["z0_ohm"] == pytest.approx(grounded_cpw(0.3, 0.33, H, ER)[0], rel=1e-6)


def test_stitching_via_changes_the_minimum_not_the_representative_gap(tmp_path):
    # A GND via (0.4 mm pad) whose copper edge is 0.1 mm from the track edge, in the upper pour's gap.
    _, region, _, _, profile = _scene(tmp_path, vias=[(30.0, CB.Y - CB.WIDTH / 2 - 0.1 - 0.2)])
    row = coplanar.estimate(region, "F.Cu", 0.3, profile)
    assert 0.1 - 1e-6 <= row["gap_min_mm"]["left"] < 0.12          # nearest sample is within 65 um of the via
    assert row["gap_mm"] == {"left": pytest.approx(0.3, abs=1e-6), "right": pytest.approx(0.3, abs=1e-6)}
    assert row["model"] == coplanar.GCPW and row["ground_coverage"]["left"] == 1.0


def test_gap_after_a_width_change_follows_the_zones_mode(tmp_path):
    _, region, _, _, profile = _scene(tmp_path, gap_top=0.5, gap_bottom=0.5, clearance=0.3)
    fixed = coplanar.estimate(region, "F.Cu", 0.5, profile, "fixed")
    assert fixed["gap_mm"] == {"left": pytest.approx(0.4, abs=1e-6), "right": pytest.approx(0.4, abs=1e-6)}
    # Not clearance-bound (0.5 mm against a 0.3 mm rule): the pour edge stays, never closer than the rule.
    refill = coplanar.estimate(region, "F.Cu", 0.5, profile, "refill")
    assert refill["gap_mm"] == fixed["gap_mm"]
    assert coplanar.estimate(region, "F.Cu", 0.9, profile, "refill")["gap_mm"]["left"] == pytest.approx(0.3)
    assert coplanar.estimate(region, "F.Cu", 0.9, profile, "fixed")["gap_mm"]["left"] == pytest.approx(0.2)
    # Clearance-bound pour: refill re-pours at the rule for any width.
    _, region, _, _, bound = _scene(tmp_path, gap_top=0.3, gap_bottom=0.3, clearance=0.3)
    for w in (0.2, 0.6, 1.0):
        assert coplanar.estimate(region, "F.Cu", w, bound, "refill")["gap_mm"]["right"] == pytest.approx(0.3)
    assert coplanar.estimate(region, "F.Cu", 0.2, bound, "fixed")["gap_mm"]["right"] == pytest.approx(0.35)


# Upper pour: a 0.6 mm strip at the 0.3 mm clearance (edge at y 19.55) whose x 29-31 part is notched to a
# 0.3 mm neck along the track; one GND via at x 10 connects the left part only.
NOTCHED = [(0.5, 18.95), (29, 18.95), (29, 19.25), (31, 19.25), (31, 18.95), (59.5, 18.95), (59.5, 19.55),
           (0.5, 19.55)]


def test_refill_removes_pour_that_becomes_too_thin_or_an_island(tmp_path):
    # Regression (NetJ2_9 1e97c258 on the LMX2820 board): the 1D refill rule re-poured every
    # clearance-bound edge at the clearance, so it kept pour KiCad deletes as an island or below
    # the zone's minimum thickness (0.2 mm here) and reported GCPW where the candidate is microstrip.
    _, region, _, _, profile = _scene(tmp_path, top_polygon=NOTCHED, vias=[(10.0, 19.25)])
    assert coplanar.estimate(region, "F.Cu", 0.3, profile)["model"] == coplanar.GCPW
    # 0.5 mm: the neck is 0.2 mm thick, which the 0.2 mm minimum thickness keeps.
    row = coplanar.estimate(region, "F.Cu", 0.5, profile, "refill")
    assert row["model"] == coplanar.GCPW and row["ground_coverage"]["left"] == 1.0
    assert row["gap_mm"] == {"left": pytest.approx(0.3, abs=1e-6), "right": pytest.approx(0.3, abs=1e-6)}
    # 0.7 mm: the neck (0.1 mm) goes, the part right of it has no connection and goes too.
    row = coplanar.estimate(region, "F.Cu", 0.7, profile, "refill")
    assert row["model"] == coplanar.MICROSTRIP and row["model_reason"] == "one_side"
    assert row["gap_mm"] == {"left": None, "right": pytest.approx(0.3, abs=1e-6)}
    assert 0.45 < row["ground_coverage"]["left"] < 0.5          # x 4..29 of the 4..56 mm track
    # The one-dimensional rule alone (the old prediction) still says GCPW at 0.3 mm.
    rule = coplanar.estimate(region, "F.Cu", 0.7, profile, "refill", refill="rule")
    assert rule["model"] == coplanar.GCPW and rule["gap_mm"]["left"] == pytest.approx(0.3)
    # Fixed pours are not refilled: the strip stays and the gap closes.
    assert coplanar.estimate(region, "F.Cu", 0.7, profile, "fixed")["gap_mm"]["left"] == pytest.approx(0.1)
    # The width solver follows the refilled pour: 50 ohm needs the microstrip width with ground on one side.
    need = impedance.width_for(region, "F.Cu", 50.0, profile=profile, zones="refill")
    at = coplanar.estimate(region, "F.Cu", need, profile, "refill")
    assert at["z0_ohm"] == pytest.approx(50.0, abs=1e-3)


def test_refill_island_rules_follow_the_zone_setting(tmp_path):
    # island_removal_mode 1 (never remove): only the thin neck goes, the unconnected right part stays.
    _, region, scene, _, profile = _scene(tmp_path, top_polygon=NOTCHED, vias=[(10.0, 19.25)],
                                          island_removal_mode=1)
    assert scene.zone_settings[CB.POUR]["island_removal_mode"] == 1
    assert scene.zone_settings[CB.POUR]["min_thickness"] == 0.2
    row = coplanar.estimate(region, "F.Cu", 0.7, profile, "refill")
    assert row["model"] == coplanar.GCPW and 0.9 < row["ground_coverage"]["left"] < 1.0
    # Without the stitching via the left part is an island as well (mode 0, the KiCad default).
    _, region, _, _, profile = _scene(tmp_path, top_polygon=NOTCHED)
    row = coplanar.estimate(region, "F.Cu", 0.7, profile, "refill")
    assert row["ground_coverage"]["left"] == 0.0 and row["model_reason"] == "one_side"


def test_refill_counts_the_other_tracks_the_edit_widens(tmp_path):
    # A second changed track of the net beside the pour (``others``) knocks out more pour.
    from shapely.geometry import LineString
    _, region, _, _, profile = _scene(tmp_path, gap_top=0.3, gap_bottom=0.3, clearance=0.3)
    alone = coplanar.estimate(region, "F.Cu", 0.5, profile, "refill")
    assert alone["model"] == coplanar.GCPW and alone["ground_coverage"]["left"] == 1.0
    # A parallel net track at y 18.6 widened to 0.9 mm: its knockout reaches y 19.35, the segment's own
    # (0.5 mm) reaches 19.45, so over x 10..20 only a 0.1 mm sliver is left, below the 0.2 mm minimum.
    other = ("other", LineString([(10.0, 18.6), (20.0, 18.6)]), 0.2, 0.9)
    joint = coplanar.estimate(region, "F.Cu", 0.5, profile, "refill", others=(other,))
    assert 0.75 < joint["ground_coverage"]["left"] < 0.82 and joint["ground_coverage"]["right"] == 1.0
    assert joint["gap_mm"]["left"] == pytest.approx(0.3, abs=1e-6) and joint["model"] == coplanar.GCPW
    # The prediction for the segment alone is unchanged (the cache is keyed by the changed tracks).
    assert coplanar.estimate(region, "F.Cu", 0.5, profile, "refill")["ground_coverage"]["left"] == 1.0


def test_width_for_uses_the_gap_after_the_edit(tmp_path):
    _, region, _, _, profile = _scene(tmp_path, gap_top=0.3, gap_bottom=0.3, clearance=0.3)
    refill = impedance.width_for(region, "F.Cu", 50.0, profile=profile, zones="refill")
    assert grounded_cpw(refill, 0.3, H, ER)[0] == pytest.approx(50.0, abs=1e-5)
    fixed = impedance.width_for(region, "F.Cu", 50.0, profile=profile, zones="fixed")
    assert grounded_cpw(fixed, 0.3 - (fixed - 0.3) / 2, H, ER)[0] == pytest.approx(50.0, abs=1e-5)
    plain = impedance.width_for(region, "F.Cu", 50.0)
    assert fixed < refill < plain and microstrip(plain, H, ER)[0] == pytest.approx(50.0, abs=1e-5)


def test_solver_reports_model_and_gaps_per_segment(tmp_path):
    board, region, scene, track, profile = _scene(tmp_path, gap_top=0.5, gap_bottom=0.5, clearance=0.3)
    ground = scene.ground
    refill = impedance.solve(board, scene, region, "RF", "F.Cu", 50.0, zones="refill",
                             skip=lambda item: item.kind == "zone_fill" and item.net in ground)
    row = refill["segments"][0]
    need = impedance.width_for(region, "F.Cu", 50.0, profile=profile, zones="refill")
    assert row["required_width_mm"] == pytest.approx(need, abs=1e-6) == refill["required_width_mm"]
    assert row["outcome"] == "target reached" and row["new_width_mm"] == pytest.approx(impedance.ceil_grid(need))
    assert (row["model_before"], row["model"]) == (coplanar.GCPW, coplanar.GCPW)
    assert row["gap_before_mm"] == {"left": pytest.approx(0.5, abs=1e-6), "right": pytest.approx(0.5, abs=1e-6)}
    gap_after = max(0.3, 0.5 - (row["new_width_mm"] - 0.3) / 2)
    assert row["gap_mm"]["left"] == pytest.approx(gap_after, abs=1e-6) and row["new_z0_ohm"] == pytest.approx(50, abs=0.05)
    assert row["old_z0_ohm"] == pytest.approx(grounded_cpw(0.3, 0.5, H, ER)[0], abs=1e-3)
    assert "mean gap" in row["model_note"] and refill["zones"] == "refill"
    # Fixed pours: the 0.3 mm zone clearance stops the widening at 0.3 + 2 * (0.5 - 0.3) mm.
    fixed = impedance.solve(board, scene, region, "RF", "F.Cu", 50.0, zones="fixed")["segments"][0]
    assert fixed["outcome"] == "clearance limited" and fixed["new_width_mm"] == pytest.approx(0.7, abs=1e-9)
    assert fixed["limited_by"][0]["nearest"]["kind"] == "zone_fill" and fixed["limited_by"][0]["rule_mm"] == 0.3
    assert fixed["gap_mm"] == {"left": pytest.approx(0.3, abs=1e-6), "right": pytest.approx(0.3, abs=1e-6)}
    assert fixed["new_z0_ohm"] == pytest.approx(grounded_cpw(0.7, 0.3, H, ER)[0], abs=1e-3)


def test_service_selection_and_estimate_use_the_segment_model(tmp_path):
    path = CB.write(tmp_path, gap_top=0.3, gap_bottom=0.3)
    app = App(path)
    sel = app.selection_json("RF")
    line, seg = sel["lines"][0], sel["segments"][0]
    expected = round(grounded_cpw(0.3, 0.3, H, ER)[0], 2)
    assert line["z0"] == seg["z0"] == expected and line["model"] == seg["model"] == coplanar.GCPW
    assert seg["gap_mm"]["left"] == pytest.approx(0.3, abs=1e-6)
    estimated = app.estimate({"net": "RF", "f_min": 1e9, "f_max": 2e9, "n": 3}, tmp_path)
    assert {(row["z0"], row["model"]) for row in estimated["lines"]} == {(expected, coplanar.GCPW)}


def test_assistant_summaries_name_the_model_and_gaps(tmp_path):
    svc = BoardService(tmp_path / "data", kicad_cli=False)
    up = svc.dispatch("POST", "/api/board/boards", CB.write(tmp_path, gap_top=0.5, gap_bottom=0.5).read_bytes(),
                      "application/octet-stream")

    def tool(name, arguments):
        body = {"tool": name, "arguments": arguments, "selection": {"kind": "net", "id": "RF", "layer": "F.Cu"}}
        return svc.dispatch("POST", f"/api/board/boards/{up['id']}/assistant-call", json.dumps(body).encode(),
                            "application/json")
    details = tool("net_line_details", {"target_ohm": 50})
    z0 = grounded_cpw(0.3, 0.5, H, ER)[0]
    assert f"0.3 mm -> Z0 {A._f(z0, 2)} ohm" in details["summary"] and "GCPW 0.5|0.5" in details["summary"]
    seg = details["result"]["layers"][0]["segments"][0]
    assert seg["model"] == coplanar.GCPW and seg["required_model"] == coplanar.GCPW
    plan = tool("plan_impedance_target", {"target_ohm": 50})
    assert plan["status"] == "ok" and "GCPW 0.5|0.5 -> GCPW 0.3|0.3" in plan["summary"]
    assert "0.3 -> 0.7 mm" in plan["summary"] and "LIMITED by zone fill [GND] on F.Cu" in plan["summary"]
