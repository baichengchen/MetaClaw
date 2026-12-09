"""Hydra-6 PCB copper audit, topology-from-copper, lossy-response physics and KiCad round trip (FIL-005).

Structural/software evidence on the quasi-static component model of the drawn copper; nothing is full-wave or
measured.  The KiCad tests run the local ``kicad-cli`` when one exists and skip otherwise.  No search, GPU or
external electromagnetic solver runs here.
"""
from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from simulation.filterlib import branched_network as bn
from simulation.filterlib import branched_studio as studio
from simulation.filterlib import hydra_pcb
from simulation.filterlib import hydra_pcb_cad as cad
from simulation.filterlib.hydra_pcb_reference import engine_touchstone

F0 = hydra_pcb.CASE["f0_hz"]
READBACK_DIM_TOL = 2e-5   # mm, frozen in the FIL-005 lane record (F01)
READBACK_S_TOL = 1e-5
FIXTURE = Path(__file__).with_name("fixtures") / "hydra6_pcb_searched_design.json"


@pytest.fixture(scope="module")
def spec():
    return hydra_pcb.studio_spec()


@pytest.fixture(scope="module")
def seed_candidate(spec):
    return studio.evaluate(spec, hydra_pcb.seed_design(spec))


@pytest.fixture(scope="module")
def searched(spec):
    if not FIXTURE.is_file():
        pytest.skip("no retained searched Hydra-6 design")
    record = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return record, studio.evaluate(spec, record["design"])


def _move(geometry, index, dx=0.0, dy=0.0):
    g = copy.deepcopy(geometry)
    g["polygons"][index]["points"] = [[x + dx, y + dy] for x, y in g["polygons"][index]["points"]]
    return g


# ---------------------------------------------------------------------------
# Copper audit
# ---------------------------------------------------------------------------

def test_copper_is_simple_inside_the_board_and_splits_into_the_six_hydra_nets(seed_candidate):
    audit = cad.audit_copper(seed_candidate["geometry"], f0_hz=F0)
    assert audit["passed"], audit["defects"]
    assert audit["polygons"] == len(seed_candidate["geometry"]["polygons"]) and not audit["defects"]
    assert audit["nets"] == len(cad.EXPECTED_NETS) == 6
    assert audit["min_clearance_mm"] >= studio.GAP_MIN_MM - 1e-9
    assert audit["coupled_section_facings"] == 9                       # 3 paths x 3 coupled sections
    for row in audit["unmodelled_proximities"]:
        assert row["distance_mm"] <= audit["proximity_threshold_mm"] and row["distance_mm"] >= studio.GAP_MIN_MM - 1e-9


def test_audit_rejects_self_intersection_shorts_and_copper_off_the_board(seed_candidate):
    g = seed_candidate["geometry"]
    bow = copy.deepcopy(g)
    pts = bow["polygons"][5]["points"]
    bow["polygons"][5]["points"] = [pts[0], pts[2], pts[1], pts[3]]
    assert any(d["problem"] == "self-intersecting outline" for d in cad.audit_copper(bow, f0_hz=F0)["defects"])
    off = _move(g, 0, dx=-1.0)
    assert any(d["problem"] == "outside the board outline" for d in cad.audit_copper(off, f0_hz=F0)["defects"])
    # Close a coupled gap: the input strip of path 0 touches its first resonator, which merges two nets.
    rects = studio._rects_from_polygons(g["polygons"])
    first = next(i for i, p in enumerate(g["polygons"]) if p.get("element") == "path0.section0.input")
    second = next(i for i, p in enumerate(g["polygons"]) if p.get("element") == "path0.section0.output")
    gap = rects[second].y0 - rects[first].y1
    shorted = _move(g, first, dy=gap)
    audit = cad.audit_copper(shorted, f0_hz=F0)
    assert not audit["passed"] and audit["nets"] == 5
    assert not cad.topology_check(shorted, f0_hz=F0)["isomorphic"]


# ---------------------------------------------------------------------------
# Topology from copper
# ---------------------------------------------------------------------------

def test_copper_graph_is_isomorphic_to_the_ay_by_plus_bx_cy_hydra_graph(seed_candidate):
    check = cad.topology_check(seed_candidate["geometry"], f0_hz=F0)
    assert check["isomorphic"] and check["isomorphisms"] == 1, check
    assert check["drawn_nodes"] == 8 and len(check["drawn_edges"]) == 11
    kinds = sorted(e["kind"] for e in check["drawn_edges"])
    assert kinds.count("line") == 2 and kinds.count("edge") == 9
    assert hydra_pcb.PHYSICAL_CROSS_COUPLINGS and len(check["cross_landings"]) == 2
    # The unique labelled mapping places each path's two modes on the copper of the path the engine drew.
    graph = cad.coupling_graph(seed_candidate["geometry"], f0_hz=F0)
    rects = [cad._rect(p["points"]) for p in seed_candidate["geometry"]["polygons"]]
    body = [i for i, p in enumerate(seed_candidate["geometry"]["polygons"]) if p["role"] != "cross_coupling"]
    islands = cad._islands(rects, body)
    for label, node in check["mapping"].items():
        if label in ("S", "L"):
            assert graph.nodes[node]["terminal"] == label
            continue
        paths = {seed_candidate["geometry"]["polygons"][i]["path"] for i in islands[node]}
        assert paths == {"ABC".index(label[0])}


def test_other_cross_graphs_and_a_missing_cross_line_are_not_isomorphic(seed_candidate):
    g = seed_candidate["geometry"]
    for other in ([("Ay", "By"), ("Ay", "Cy")], [("Ay", "By"), ("By", "Cy")], [("Ax", "Bx"), ("By", "Cx")],
                  [("Ay", "By")], [("Ay", "By"), ("Bx", "Cy"), ("Ay", "Cy")]):
        assert not cad.topology_check(g, f0_hz=F0, cross_edges=other)["isomorphic"], other
    cut = copy.deepcopy(g)
    cut["polygons"] = [p for p in cut["polygons"] if p.get("element") != "cross1"]
    check = cad.topology_check(cut, f0_hz=F0)
    assert not check["isomorphic"] and len(check["cross_landings"]) == 1


def test_resonator_lines_and_terminals_appear_as_galvanic_nets(seed_candidate):
    names = cad.net_names(seed_candidate["geometry"], f0_hz=F0)
    assert sorted(set(names)) == sorted(cad.EXPECTED_NETS)
    by_element = dict(zip((p.get("element") for p in seed_candidate["geometry"]["polygons"]), names))
    assert by_element["feed_in"] == "IN" and by_element["feed_out"] == "OUT"
    assert by_element["cross0"] == "RES_AY_BY" and by_element["cross1"] == "RES_BX_CY"


# ---------------------------------------------------------------------------
# Lossy response physics of the drawn copper
# ---------------------------------------------------------------------------

def test_geometry_response_is_passive_reciprocal_and_lossy(spec, seed_candidate):
    m = cad.response_metrics(spec, seed_candidate)
    f, s = engine_touchstone(spec, seed_candidate)
    power = np.abs(s[:, 0, 0]) ** 2 + np.abs(s[:, 1, 0]) ** 2
    assert np.all(power <= 1.0 + 1e-12) and m["passive"] and m["max_singular_value"] < 1.0
    assert m["reciprocity_max_abs"] < 1e-12
    assert m["min_absorbed_fraction"] > 0.0 and m["inband_min_insertion_loss_db"] > 0.0
    assert np.max(np.abs(s[:, 1, 1] - s[:, 0, 0])) > 1e-3                 # unequal feeds: not symmetric
    q = m["material_q"]
    # Microstrip dielectric Q: 1/tan d raised by the filling factor, Qd = eeff (er - 1) / (er (eeff - 1) tan d).
    sub = spec["substrate"]
    _, eeff = bn.microstrip_static(q["width_mm"] * 1e-3, sub["h_mm"] * 1e-3, sub["er"])
    eeff = float(eeff)
    q_d = eeff * (sub["er"] - 1) / (sub["er"] * (eeff - 1) * sub["tan_d"])
    assert q["q_dielectric"] == pytest.approx(q_d, rel=1e-3) and q["q_dielectric"] > 1.0 / sub["tan_d"]
    assert 90.0 < q["q_unloaded"] < q["q_dielectric"]                    # copper loss lowers Qu further


def test_lossless_limit_is_unitary_and_loss_grows_with_tan_delta(spec, seed_candidate, monkeypatch):
    design = seed_candidate["design"]
    lossy = spec["substrate"]["tan_d"]
    worse = studio.normalize_spec(dict(copy.deepcopy(spec), substrate=dict(spec["substrate"], tan_d=2 * lossy)))
    a = cad.response_metrics(spec, seed_candidate)
    b = cad.response_metrics(worse, studio.evaluate(worse, design))
    assert b["min_absorbed_fraction"] > a["min_absorbed_fraction"]
    assert b["inband_min_insertion_loss_db"] > a["inband_min_insertion_loss_db"]
    monkeypatch.setattr(bn, "microstrip_attenuation", lambda f, w, er, ee, z, za, tand, sigma, include_conductor_loss=True:
                        np.zeros(np.broadcast(np.asarray(f, dtype=float), np.asarray(ee, dtype=float)).shape))
    _, s = engine_touchstone(spec, studio.evaluate(spec, design))
    sv = np.linalg.svd(s, compute_uv=False)
    assert np.max(np.abs(sv - 1.0)) < 1e-8                                  # no assumed Q anywhere: lossless = unitary


def test_searched_design_meets_the_derived_mask_with_nulls_near_the_recorded_zeros(spec, searched):
    record, cand = searched
    assert cand["geometry"]["layout_feasible"]
    assert math.isclose(cand["mask_margin_db"], record["mask_margin_db"], abs_tol=1e-6)
    m = cad.response_metrics(spec, cand)
    assert m["passive"] and m["reciprocity_max_abs"] < 1e-12
    assert m["inband_max_insertion_loss_db"] == pytest.approx(record["metrics"]["inband_max_insertion_loss_db"], abs=1e-9)
    lo, hi = m["passband_hz"]
    assert m["sampled_nulls_hz"] and all(n < lo or n > hi for n in m["sampled_nulls_hz"])
    for n in m["sampled_nulls_hz"]:
        assert min(abs(n - z) for z in m["recorded_zeros_hz"]) < 0.1e9
    assert cad.audit_copper(cand["geometry"], f0_hz=F0)["passed"]
    assert cad.topology_check(cand["geometry"], f0_hz=F0)["isomorphic"]


# ---------------------------------------------------------------------------
# KiCad export and readback
# ---------------------------------------------------------------------------

def test_kicad_board_reads_back_to_the_same_design_and_response(spec, seed_candidate):
    text = cad.kicad_pcb_text(spec, seed_candidate)
    assert text.startswith("(kicad_pcb (version 20240108)") and text.count("(gr_poly") == len(seed_candidate["geometry"]["polygons"])
    assert '(epsilon_r 2.7) (loss_tangent 0.009)' in text and '(layer "F.Cu" (type "copper") (thickness 0.06))' in text
    assert re.search(r'\(group "TOP_CROSS_COUPLING"', text) and re.search(r'\(group "TOP_RESONATOR_PATH2"', text)
    report = cad.read_kicad_pcb(text, spec)
    assert report["format"] == "kicad_pcb" and report["max_polygon_error_mm"] <= studio.READBACK_POLYGON_TOL_MM
    assert sorted(report["nets_read"]) == sorted(cad.EXPECTED_NETS)
    design = report["design"]
    assert set(design) == set(seed_candidate["design"])
    assert max(abs(design[k] - seed_candidate["design"][k]) for k in design) <= READBACK_DIM_TOL
    _, original = engine_touchstone(spec, seed_candidate)
    _, again = engine_touchstone(spec, studio.evaluate(spec, design))
    assert np.max(np.abs(again - original)) <= READBACK_S_TOL
    assert cad.kicad_pcb_text(spec, seed_candidate) == text                  # deterministic, uuid5 identities


def test_kicad_readback_refuses_moved_copper_and_a_different_stackup(spec, seed_candidate):
    text = cad.kicad_pcb_text(spec, seed_candidate)
    wrong = copy.deepcopy(spec)
    wrong["substrate"]["er"] = 2.75
    with pytest.raises(studio.StudioSpecError, match="stackup"):
        cad.read_kicad_pcb(text, wrong)
    lines = text.splitlines()
    k = next(i for i, line in enumerate(lines) if line.lstrip().startswith("(gr_poly") and "RESONATOR" not in line and i > 30)
    first = re.search(r"\(xy (\S+) (\S+)\)", lines[k])
    lines[k] = lines[k].replace(first.group(0), f"(xy {float(first.group(1)) + 0.05:.6f} {first.group(2)})", 1)
    with pytest.raises(studio.StudioSpecError):
        cad.read_kicad_pcb("\n".join(lines), spec)


kicad_cli = cad.find_kicad_cli()
needs_kicad = pytest.mark.skipif(kicad_cli is None, reason="kicad-cli not installed")


@needs_kicad
def test_kicad_loads_the_board_drc_is_clean_and_gerber_copper_matches(spec, seed_candidate):
    check = cad.kicad_cli_check(spec, seed_candidate, kicad_cli=kicad_cli)
    assert check["available"] and check["loaded"], check
    assert check["drc_unexpected"] == [] and check["drc_unconnected"] == 0
    assert check["drc_violations"] == check["drc_expected_edge_launch"] <= 3   # P1/P2 feeds and ground at the edge
    assert check["gerber_regions"] == check["drawn_polygons"] == len(seed_candidate["geometry"]["polygons"])
    assert check["unmatched_regions"] == 0 and check["max_vertex_error_mm"] <= cad.GERBER_TOL_MM
    assert check["board_error_mm"] <= cad.GERBER_TOL_MM


def _moved_net_boards(spec, candidate):
    """Every board with exactly one F.Cu polygon put on another net (IN, or OUT for an IN polygon)."""
    text = cad.kicad_pcb_text(spec, candidate)
    ids = {name: num for num, name in re.findall(r'\(net (\d+) "([A-Z_]+)"\)', text)}
    names = cad.net_names(candidate["geometry"], f0_hz=F0)
    lines = text.splitlines()
    polys = [i for i, line in enumerate(lines) if line.lstrip().startswith("(gr_poly")]
    assert len(polys) == len(names) == len(candidate["geometry"]["polygons"])
    for i, name in zip(polys, names):
        moved = list(lines)
        to = "OUT" if name == "IN" else "IN"
        moved[i] = moved[i].replace(f"(net {ids[name]})", f"(net {ids[to]})")
        assert moved[i] != lines[i]
        yield name, "\n".join(moved)


def test_kicad_readback_refuses_every_copper_polygon_moved_to_another_net(spec, seed_candidate):
    """The reader checks the nets itself: each galvanic F.Cu island carries one net and no net spans two islands."""
    boards = list(_moved_net_boards(spec, seed_candidate))
    assert len(boards) == len(seed_candidate["geometry"]["polygons"])
    for name, text in boards:
        with pytest.raises(studio.StudioSpecError, match="F.Cu"):
            cad.read_kicad_pcb(text, spec)


@needs_kicad
def test_kicad_drc_is_not_net_evidence_for_touching_graphic_copper(spec, seed_candidate):
    """KiCad 10 loads a mis-netted board, but its DRC merges touching graphic copper whatever the net.

    Measured 2026-11-29 (KiCad 10.0.8): of the 74 single-polygon moves above, one DRC sweep reported an unconnected
    item for 4 only, and the first RES_AX move gave 0 in one run and 1 in another. It also does not test clearance
    between copper graphic shapes. So the unconnected count is recorded, never used as net evidence; net evidence is
    :func:`read_kicad_pcb` and :func:`audit_copper`. KiCad's contribution is loading, edge rules and the Gerber plot.
    """
    name, text = next(item for item in _moved_net_boards(spec, seed_candidate) if item[0] == "RES_AX")
    check = cad.kicad_cli_check(spec, seed_candidate, kicad_cli=kicad_cli, board_text=text)
    assert check["loaded"] and check["drc_unexpected"] == [], check
    assert isinstance(check["drc_unconnected"], int) and check["drc_unconnected"] >= 0
