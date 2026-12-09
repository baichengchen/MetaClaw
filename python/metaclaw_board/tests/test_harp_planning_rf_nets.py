"""HARP-040: the two refusals the board planner gave for the LMX2820 RF output nets, on synthetic boards.

Class A, "Port raster conflict below 0.01 mm...": on the real board every one of the six refused nets
(NetC10_2, NetC15_2, NetC16_2, NetC35_2, NetR30_1, NetR32_1) had two ground stitching vias whose
coordinates differ by 0.0026 to 0.0086 mm on one axis, so their post lines were closer than HARP's
0.01 mm minimum interval. No port was involved; no port move could help. The posts now share lines
(a via moves by less than 0.01 mm) and the move is recorded.

Class B, "Common raster changes copper islands...": on NetC24_2 a ground fragment of 1.9e-05 mm2
(0.0195 x 0.0195 mm, thinner than 0.01 mm everywhere) left by zone filling vanished at every raster.
Such floating reference copper is now dropped and recorded.

What cannot be kept within the frozen 0.01 mm interval is still refused, and the sentence names the
feature, its board coordinates and a remedy. Software checks only: no solver starts.

With classes A and B gone, six nets reached two refusals of the request mapper that named no place:

Class C, "Cannot drop B.Cu...": the board has four copper layers and the /2 input solves F.Cu over
In1.Cu only. Leaving out In2.Cu and B.Cu is exact only under an unbroken reference, and In1.Cu has
openings of 0.22 to 1.61 mm2 inside the solve regions of NetC16_2, NetC24_2, NetC35_2, NetR30_1 and
NetR32_1 (beneath the trace for NetC35_2 and NetR30_1). The planner now refuses before any file is
written and names each opening; a /4 plan carries the openings instead (NetC35_2 plans that way).

Class D, "HARP /2 ring needs 4..1024 vertices": on NetC15_2 the In1.Cu ground has 403 vertices in
the artwork and 6918 on the common raster, every one on the staircase of the solve-region outline,
which follows the slanted trace. The pour is not complex; non-axis-aligned copper is (HARP-039).
/4 has the same bound, and under /4 it also stops NetC16_2 and NetC24_2.
"""

import pytest

pytest.importorskip("numpy", reason="Board library tests require numpy")
pytest.importorskip("shapely", reason="Board library tests require shapely")
import dataclasses
import json
import re
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from metaclaw_board import harp_input as bridge
from metaclaw_board import ortho, region
from metaclaw_board.board import Board
from metaclaw_board.harp_cost import _coordinates, _distinct, estimate
from metaclaw_board.solvers import harp

from .support import settings as harp_settings
from .test_harp_board_raster import offset_board

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "fx_line.kicad_pcb"
CAPS = {"orthogonal_only": True}
FREQUENCIES = [1e8, 2e10]


@pytest.fixture
def line():
    """fx_line: a 0.55 mm trace from (5, 5) to (25, 5) on F.Cu over a B.Cu ground, ports J1 and J2."""
    if not FIXTURE.exists():
        pytest.skip(f"Board fixture is absent: {FIXTURE}")
    board = Board(FIXTURE)
    return board, region.extract(board, "RF")


def via(x, y, drill=0.3):
    return {"net": "GND", "x": x, "y": y, "drill": drill, "layers": ["F.Cu", "B.Cu"]}


def with_vias(cutout, vias, lands=True):
    """Ground vias beside the trace, each row on one F.Cu ground land so the posts land on copper."""
    copper = {layer: dict(nets) for layer, nets in cutout.copper.items()}
    if lands:
        rows = sorted({v["y"] for v in vias})
        copper["F.Cu"]["GND"] = unary_union([box(8, y - 0.4, 12, y + 0.4) for y in rows])
    return dataclasses.replace(cutout, barrels=vias, copper=copper)


def with_ground(cutout, *shapes):
    copper = {layer: dict(nets) for layer, nets in cutout.copper.items()}
    copper["F.Cu"]["GND"] = unary_union(list(shapes))
    return dataclasses.replace(cutout, copper=copper)


def read(job, leaf="layers_ortho.json"):
    return json.loads((Path(job) / leaf).read_text(encoding="utf-8"))


def raw_required(cutout):
    """The required raster lines as the planner collected them before HARP-040: every post line as authored."""
    x0, y0, x1, y1 = unary_union([g for nets in cutout.copper.values() for g in nets.values()]
                                 + [cutout.extent]).bounds
    px, py = [x0, x1], [y0, y1]
    for barrel in cutout.barrels:
        for offset, _ in harp._barrel_offsets(barrel):
            px.append(barrel["x"] + offset)
            py.append(barrel["y"] + offset)
    return px, py


def assert_minimum_interval(raster):
    """The frozen rule itself: no interval of the common raster is below 0.01 mm."""
    assert harp.MIN_INTERVAL_MM == 0.01
    for axis in ("x_lines", "y_lines"):
        assert min(np.diff(raster[axis])) >= 0.01 - 1e-10


# Class A -----------------------------------------------------------------------------------------

# The second via's x relative to the first at x = 10: post lines 0.006 mm apart edge to edge
# (NetC15_2: 0.00628 mm), and a low edge 0.0076 mm from the other via's centre (NetR30_1: 0.00758 mm).
CLASS_A = {"edges 0.006 mm apart": 10.006, "edge 0.0076 mm from a centre": 10.1576}


@pytest.mark.parametrize("case", CLASS_A)
def test_class_a_is_reproduced_by_two_stitching_vias_and_no_port_is_involved(line, case):
    board, cutout = line
    cutout = with_vias(cutout, [via(10, 3.9), via(CLASS_A[case], 6.1)])
    required = raw_required(cutout)
    # The vias are 2.2 mm apart, yet their own lines are closer than the minimum interval.
    assert not harp._spaced(required[0]) and harp._spaced(required[1])
    # The refusal HARP-040 recorded: the port aligner is given lines that no port position can repair.
    with pytest.raises(ValueError, match="^Port raster conflict below 0.01 mm cannot be resolved"):
        harp._align_ports(board, cutout.ports, ["x", "x"], required)
    # The ports alone, against the region edges, have no conflict at all.
    edges = ([required[0][0], required[0][1]], [required[1][0], required[1][1]])
    assert harp._align_ports(board, cutout.ports, ["x", "x"], edges) == cutout.ports


@pytest.mark.parametrize("case", CLASS_A)
def test_class_a_plans_after_the_posts_share_raster_lines(line, tmp_path, case):
    board, cutout = line
    second = CLASS_A[case]
    cutout = with_vias(cutout, [via(10, 3.9), via(second, 6.1)])
    job = harp.prepare(board, cutout, FREQUENCIES, tmp_path / "job", CAPS)
    layers, ports = read(job), read(job, "ports.json")
    assert_minimum_interval(layers["ortho_raster"])
    # One via moved, on x only, by the size of the conflict and by less than the minimum interval.
    (move,) = layers["barrel_displacements"]
    gap = min(abs(second - 10), abs(second - 0.15 - 10))
    assert move["net"] == "GND" and move["drill_mm"] == 0.3
    assert move["from_mm"] == [second, -6.1] and move["delta_mm"][1] == 0
    assert move["distance_mm"] == pytest.approx(gap, abs=1e-9) and move["distance_mm"] < 0.01
    first, moved = layers["barrels"]
    assert (first["x"], first["y"]) == (10, -3.9) and moved["y"] == -6.1
    assert [moved["x"], moved["y"]] == move["to_mm"]
    # No port moved and no port line changed: ports had no part in the conflict.
    assert layers["port_displacements"] == []
    assert [(p["x"], p["y"], p["width"]) for p in ports] == [(p.x, -p.y, p.width) for p in cutout.ports]
    # Every post line is a raster line, and the posts still land on reference copper in the request.
    for barrel in layers["barrels"]:
        assert all(barrel["x"] + offset in layers["ortho_raster"]["x_lines"] for offset in (-0.15, 0, 0.15))
        assert all(barrel["y"] + offset in layers["ortho_raster"]["y_lines"] for offset in (-0.15, 0, 0.15))
    request = bridge.map_job(read(job, "job.json"), layers, ports, harp_settings())
    assert [v["at_mm"] for v in request["input"]["vias"]] == [[b["x"], b["y"]] for b in layers["barrels"]]
    for coordinates in _coordinates(request["input"]):
        assert min(np.diff(_distinct(coordinates))) >= 0.01 - 1e-10
    # The native minimum-feature admission (0.01 mm, unchanged) accepts the request.
    assert estimate(request["input"], strict=False)["grids"]


def test_vias_that_conflict_with_nothing_keep_their_exact_positions(line, tmp_path):
    board, cutout = line
    cutout = with_vias(cutout, [via(10, 3.9), via(10.5, 6.1), via(11.25, 3.9)])
    layers = read(harp.prepare(board, cutout, FREQUENCIES, tmp_path / "job", CAPS))
    assert layers["barrel_displacements"] == [] and layers["dropped_slivers"] == []
    assert [(b["x"], b["y"]) for b in layers["barrels"]] == [(10, -3.9), (10.5, -6.1), (11.25, -3.9)]


def test_a_via_moves_to_a_port_line_when_the_aperture_fills_its_pad(line, tmp_path):
    board, cutout = line
    # The post's high y edge is 0.004 mm from J1's low aperture edge at y = 4.725, and the 0.55 mm
    # aperture fills the 0.55 mm pad, so the port cannot move: the via does, by 0.004 mm.
    cutout = with_vias(cutout, [via(8, 4.571)], lands=False)
    with pytest.raises(ValueError, match="original pad copper"):
        harp._align_ports(board, cutout.ports, ["x", "x"], raw_required(cutout))
    layers = read(harp.prepare(board, cutout, FREQUENCIES, tmp_path / "job", CAPS))
    assert_minimum_interval(layers["ortho_raster"])
    assert layers["port_displacements"] == []
    (move,) = layers["barrel_displacements"]
    assert move["delta_mm"][0] == 0 and abs(move["delta_mm"][1]) == pytest.approx(0.004, abs=1e-9)
    # Solver frame (y negated): the post edge and the aperture edge are one raster line.
    edge = layers["barrels"][0]["y"] - 0.15
    assert edge == pytest.approx(-4.725, abs=1e-9)
    assert min(abs(np.array(layers["ortho_raster"]["y_lines"]) - edge)) <= 1e-9


def test_a_via_that_cannot_share_lines_is_refused_by_name_with_a_remedy(line, tmp_path):
    board, cutout = line
    # A 0.31 mm post 0.001 mm beside a 0.3 mm post: aligning any one of its three lines leaves
    # another within 0.01 mm of a kept line. The 0.01 mm rule is kept; the plan is refused.
    cutout = with_vias(cutout, [via(10, 3.9), via(10.001, 6.1, drill=0.31)])
    with pytest.raises(ValueError) as refused:
        harp.prepare(board, cutout, FREQUENCIES, tmp_path / "job", CAPS)
    text = str(refused.value)
    assert text.startswith("Via raster conflict below 0.01 mm: on the x axis, ")
    assert "GND via low edge (via at (10.001, 6.1) mm, drill 0.31 mm) at x = 9.846 mm" in text
    assert "is 0.004 mm from GND via low edge (via at (10, 3.9) mm, drill 0.3 mm) at x = 9.85 mm" in text
    assert "(board coordinates)" in text
    assert "Remedy: in the board, move or remove one of the two features" in text
    assert "equal or at least 0.01 mm apart" in text and "smaller margin" in text
    assert not (tmp_path / "job" / "layers_ortho.json").exists()


def test_a_real_port_conflict_names_both_ports_the_gap_and_a_remedy(tmp_path):
    # Two pads whose apertures fill them, with y centres 0.00001 mm apart (test_harp_board_raster).
    board, cutout = offset_board(tmp_path, movable=False)
    with pytest.raises(ValueError) as refused:
        harp.prepare(board, cutout, [1e8, 2e10], tmp_path / "job", CAPS)
    text = str(refused.value)
    assert text.startswith("Port raster conflict below 0.01 mm cannot be resolved while keeping each "
                           "aperture on its original pad copper: on the y axis, port pin:J1.1 ")
    assert "port pin:J2.1 aperture" in text and "centre (6, 2.00001) mm, width 0.28 mm, axis x" in text
    assert "is 1e-05 mm from" in text and "(board coordinates)" in text
    assert "Remedy: in the board, move one of the two features" in text
    assert "0.01 mm grid" in text and "pad at least 0.02 mm wider than the aperture" in text


# Class B -----------------------------------------------------------------------------------------

LAND = box(14, 5.8, 16, 6.1)                                             # ordinary ground copper on F.Cu
# A fragment as zone filling leaves it: 0.027 mm long and about 0.0007 mm wide, 9.6e-06 mm2.
SLIVER = Polygon([(15, 6.2), (15.019, 6.2195), (15.0195, 6.219)])


def test_class_b_is_reproduced_by_a_ground_fragment_thinner_than_the_minimum_interval(line, tmp_path,
                                                                                      monkeypatch):
    board, cutout = line
    cutout = with_ground(cutout, LAND, SLIVER)
    assert SLIVER.area < 1.1e-5 and SLIVER.buffer(-0.005).is_empty
    # The raster alone: the refusal HARP-040 recorded for NetC24_2, at every step and threshold.
    layers = dict(cutout.copper, __extent__={"extent": cutout.extent})
    with pytest.raises(ValueError, match="^Common raster changes copper islands, holes or same-layer net "
                                         "separation$"):
        ortho.orthogonalize_layers_checked(layers, 0.55 / 3, merge_below_mm=0.02)
    # The planner without the fragment rule refuses too, and now says which copper and what to do.
    monkeypatch.setattr(harp, "_drop_slivers", lambda by_layer, *_: (by_layer, []))
    with pytest.raises(ValueError) as refused:
        harp.prepare(board, cutout, FREQUENCIES, tmp_path / "job", CAPS)
    text = str(refused.value)
    assert text.startswith("Common raster changes copper islands, holes or same-layer net separation: "
                           "on layer F.Cu, a copper island of net GND at x 15..15.0195 mm, y 6.2..6.2195 mm")
    assert "(0.0195 x 0.0195 mm)" in text and "area 9.625e-06 mm2 (board coordinates), disappears" in text
    assert "0.01 mm minimum interval" in text
    assert "Remedy: remove that copper fragment in the board" in text and "minimum island area" in text


def test_class_b_plans_after_the_floating_fragment_is_dropped_and_recorded(line, tmp_path):
    board, cutout = line
    cutout = with_ground(cutout, LAND, SLIVER)
    job = harp.prepare(board, cutout, FREQUENCIES, tmp_path / "job", CAPS)
    layers, ports = read(job), read(job, "ports.json")
    assert_minimum_interval(layers["ortho_raster"])
    (dropped,) = layers["dropped_slivers"]
    assert (dropped["layer"], dropped["net"]) == ("F.Cu", "GND")
    assert dropped["area_mm2"] == pytest.approx(SLIVER.area)
    assert dropped["bounds_mm"] == pytest.approx([15, -6.2195, 15.0195, -6.2])       # solver frame
    # The ordinary land is kept exactly; only the fragment is gone.
    (land,) = layers["copper"]["F.Cu"]["GND"]
    assert Polygon(land[0]).equals(box(14, -6.1, 16, -5.8))
    assert len(layers["copper"]["F.Cu"]["RF"]) == 1
    request = bridge.map_job(read(job, "job.json"), layers, ports, harp_settings())
    assert estimate(request["input"], strict=False)["grids"]


def test_copper_as_wide_as_the_minimum_interval_is_never_dropped(line, tmp_path):
    board, cutout = line
    island = box(15, 6.2, 15.03, 6.23)                 # 0.03 mm square: three minimum intervals wide
    cutout = with_ground(cutout, LAND, island)
    layers = read(harp.prepare(board, cutout, FREQUENCIES, tmp_path / "job", CAPS))
    assert layers["dropped_slivers"] == []
    assert len(layers["copper"]["F.Cu"]["GND"]) == 2
    kept = min((Polygon(rings[0]) for rings in layers["copper"]["F.Cu"]["GND"]), key=lambda p: p.area)
    assert kept.equals(box(15, -6.23, 15.03, -6.2))


def test_only_floating_copper_of_another_net_is_dropped():
    wide = box(0, 0, 1, 1)
    post = box(15.005, 6.2, 15.015, 6.22)
    by_layer = {"F.Cu": {"RF": unary_union([box(4, 4, 5, 5), SLIVER]), "GND": unary_union([wide, SLIVER])},
                "B.Cu": {"GND": SLIVER}, "__extent__": {"extent": unary_union([wide, SLIVER])}}
    kept, dropped = harp._drop_slivers(by_layer, "RF", [])
    assert [(row["layer"], row["net"]) for row in dropped] == [("F.Cu", "GND")]
    assert kept["F.Cu"]["GND"].equals(wide)
    # The selected net, a net's only copper on a layer and the region outline are never changed.
    assert kept["F.Cu"]["RF"] is by_layer["F.Cu"]["RF"] and kept["B.Cu"]["GND"] is SLIVER
    assert kept["__extent__"]["extent"] is by_layer["__extent__"]["extent"]
    # A fragment under a via post or a port aperture stays, so the plan is refused by name instead.
    kept, dropped = harp._drop_slivers(by_layer, "RF", [post])
    assert dropped == [] and kept["F.Cu"]["GND"] is by_layer["F.Cu"]["GND"]


def test_a_fragment_of_the_selected_net_is_refused_by_name_with_a_remedy(line, tmp_path):
    board, cutout = line
    copper = {layer: dict(nets) for layer, nets in cutout.copper.items()}
    copper["F.Cu"]["RF"] = unary_union([copper["F.Cu"]["RF"], SLIVER])
    with pytest.raises(ValueError) as refused:
        harp.prepare(board, dataclasses.replace(cutout, copper=copper), FREQUENCIES, tmp_path / "job", CAPS)
    text = str(refused.value)
    assert "islands, holes or same-layer net separation: on layer F.Cu, a copper island of net RF at" in text
    assert "disappears at the finest admitted raster (0.0229166667 mm step, 0.01 mm minimum interval)" in text
    assert "Remedy:" in text and "make it at least 0.0458333333 mm wide" in text


def test_a_clearance_the_raster_would_close_is_refused_by_name_with_a_remedy(line, tmp_path):
    board, cutout = line
    # Ground copper whose slanted edge runs 0.004 mm above the trace's top edge at y = 5.275: no
    # raster of 0.01 mm intervals keeps the two nets apart, and the gap is never closed for them.
    ground = Polygon([(14, 5.279), (16, 5.2791), (16, 6.2), (14, 6.2)])
    with pytest.raises(ValueError) as refused:
        harp.prepare(board, with_ground(cutout, ground), FREQUENCIES, tmp_path / "job", CAPS)
    text = str(refused.value)
    assert text.startswith("Common raster changes copper islands, holes or same-layer net separation: "
                           "on layer F.Cu, net RF and net GND, separated by a gap of 0.004 mm near (14, 5.275) mm")
    assert "(board coordinates), touch at the finest admitted raster" in text
    assert "Remedy: widen that clearance to at least 0.0458333333 mm" in text
    assert not (tmp_path / "job" / "layers_ortho.json").exists()


def test_reference_cover_ignores_only_remainders_no_raster_can_show():
    extent = box(0, 0, 4, 2)
    assert harp._covers(extent, extent)
    # A remainder 1e-7 mm wide along the cut (boundary arithmetic) is not an opening.
    assert harp._covers(box(1e-7, 0, 4, 2), extent)
    assert not box(1e-7, 0, 4, 2).covers(extent)
    # An opening in which a 0.01 mm cell fits is one, however small beside the region.
    assert not harp._covers(extent.difference(box(1, 1, 1.02, 1.02)), extent)
    assert not harp._covers(box(0.02, 0, 4, 2), extent)


# Class C -----------------------------------------------------------------------------------------

# Top face z of each copper layer, mm: fx_line's own two and a layer added below its B.Cu reference.
FACES = {"F.Cu": 0.324, "B.Cu": 0.035, "In2.Cu": -0.5}
OPENING = box(14, 5.9, 15, 6.2)                                  # 0.3 mm2, 0.625 mm from the trace edge


def four_layer(cutout, *openings):
    """fx_line with a copper layer added below its B.Cu reference, and openings cut in the reference."""
    copper = {layer: dict(nets) for layer, nets in cutout.copper.items()}
    copper["In2.Cu"] = {"GND": cutout.extent}
    if openings:
        copper["B.Cu"]["GND"] = copper["B.Cu"]["GND"].difference(unary_union(list(openings)))
    return dataclasses.replace(cutout, copper=copper)


def test_class_c_lower_copper_is_left_out_only_under_an_unbroken_reference(line):
    _, cutout = line
    assert harp._planar_pair(cutout) == ("F.Cu", "B.Cu")
    assert harp._planar_reason(cutout, FACES) == ""                          # two layers: nothing to drop
    assert harp._planar_reason(four_layer(cutout), FACES) == ""              # screened: dropped as before
    # A remainder no raster can show (boundary arithmetic) is not an opening.
    assert harp._planar_reason(four_layer(cutout, box(14, 5.9, 15, 5.9000001)), FACES) == ""


def test_class_c_refusal_names_the_opening_its_coordinates_area_layers_and_remedies(line):
    _, cutout = line
    text = harp._planar_reason(four_layer(cutout, OPENING), FACES)
    assert text.startswith("Cannot drop In2.Cu: metahz.layout-em-input/2 solves signal layer F.Cu over "
                           "reference layer B.Cu only, and leaves out In2.Cu only when B.Cu copper (net GND) "
                           "has no opening in the solve region. B.Cu has 1 opening there, 0.3 mm2 of the region's ")
    assert "(board coordinates): opening 1: centre (14.5, 6.05) mm, x 14..15 mm, y 5.9..6.2 mm (1 x 0.3 mm)" in text
    assert "area 0.3 mm2, 0.625 mm from the selected trace" in text
    assert "Remedy: request the multilayer input metahz.layout-em-input/4, which solves F.Cu, B.Cu, In2.Cu together" in text
    assert "narrow the solve region to exclude the opening at (14.5, 6.05) mm" in text
    assert "a region margin below 0.625 mm leaves out every opening (the margin is 1.27 mm)" in text
    assert "close the openings in the B.Cu pour" in text


def test_class_c_an_opening_beneath_the_trace_cannot_be_excluded_by_a_narrower_region(line):
    _, cutout = line
    under, far = box(14, 4.9, 14.5, 5.1), box(20, 6.0, 20.2, 6.2)
    text = harp._planar_reason(four_layer(cutout, far, under), FACES)
    # Nearest first: the opening under the trace leads, the other follows with its distance.
    assert "B.Cu has 2 openings there, 0.14 mm2" in text
    assert ("opening 1: centre (14.25, 5) mm, x 14..14.5 mm, y 4.9..5.1 mm (0.5 x 0.2 mm), area 0.1 mm2, "
            "beneath the selected trace") in text
    assert "opening 2: centre (20.1, 6.1) mm" in text and "0.725 mm from the selected trace" in text
    assert "lies beneath the selected trace, so no narrower solve region excludes it" in text
    assert "metahz.layout-em-input/4" in text and "margin below" not in text


def test_class_c_copper_that_is_not_below_the_reference_is_refused_with_its_heights(line):
    _, cutout = line
    text = harp._planar_reason(four_layer(cutout), dict(FACES, **{"In2.Cu": 0.2}))
    assert text.startswith("Cannot drop In2.Cu: ")
    assert "copper layer In2.Cu (top face z = 0.2 mm) is not below B.Cu (top face z = 0.035 mm)" in text
    assert "(board coordinates). Remedy: request the multilayer input metahz.layout-em-input/4" in text


def test_class_c_is_refused_by_the_planner_before_any_file_is_written(line, tmp_path, monkeypatch):
    board, cutout = line
    real = harp._planar_reason
    monkeypatch.setattr(harp, "_planar_reason", lambda region, faces: real(region, FACES))
    with pytest.raises(ValueError, match="^Cannot drop In2.Cu: .*opening 1: centre .*Remedy: "):
        harp.prepare(board, four_layer(cutout, OPENING), FREQUENCIES, tmp_path / "job", CAPS)
    assert not (tmp_path / "job").exists()
    with pytest.raises(ValueError, match="^Unsupported HARP layout input schema 'metahz.layout-em-input/3'"):
        harp.prepare(board, cutout, FREQUENCIES, tmp_path / "job", dict(CAPS, input_schema="metahz.layout-em-input/3"))


def test_a_two_layer_plan_records_its_input_and_no_opening(line, tmp_path):
    board, cutout = line
    layers = read(harp.prepare(board, cutout, FREQUENCIES, tmp_path / "job", CAPS))
    assert layers["input_schema"] == "metahz.layout-em-input/2" and layers["reference_openings"] == []


def test_a_multilayer_plan_keeps_the_opening_and_records_it(line, tmp_path):
    board, cutout = line
    copper = {layer: dict(nets) for layer, nets in cutout.copper.items()}
    copper["B.Cu"]["GND"] = copper["B.Cu"]["GND"].difference(OPENING)
    cutout = dataclasses.replace(cutout, copper=copper)
    job = harp.prepare(board, cutout, FREQUENCIES, tmp_path / "job", dict(CAPS, input_schema=harp.STACK_INPUT_SCHEMA))
    layers, ports = read(job), read(job, "ports.json")
    assert layers["input_schema"] == "metahz.layout-em-input/4"
    (opening,) = layers["reference_openings"]
    assert opening["layer"] == "B.Cu" and opening["area_mm2"] == pytest.approx(0.3)
    assert opening["center_mm"] == pytest.approx([14.5, -6.05])                       # solver frame
    assert opening["bounds_mm"] == pytest.approx([14, -6.2, 15, -5.9])
    assert opening["distance_to_trace_mm"] == pytest.approx(0.625)
    request = bridge.map_job(read(job, "job.json"), layers, ports, harp_settings(), schema=bridge.STACK_INPUT_SCHEMA)
    assert request["input"]["schema"] == "metahz.layout-em-input/4"
    (ground,) = [p for p in request["input"]["polygons"] if p["layer_id"] == "B.Cu"]
    (hole,) = ground["holes_mm"]
    assert Polygon(hole).equals(box(14, -6.2, 15, -5.9))


# Class D -----------------------------------------------------------------------------------------

def comb(teeth, x0=7.0, y0=5.8, pitch=0.05):
    """A ground land with rectangular teeth on axis-aligned edges: 4 * teeth + 2 vertices."""
    points = [(x0, y0)]
    for k in range(teeth):
        left = x0 + k * pitch
        points += [(left, y0 + 0.2), (left, y0 + 0.3), (left + pitch / 2, y0 + 0.3), (left + pitch / 2, y0 + 0.2)]
    points += [(x0 + teeth * pitch, y0 + 0.2), (x0 + teeth * pitch, y0)]
    return Polygon(points)


def test_class_d_ring_bound_is_counted_as_the_native_request_counts_it():
    assert harp.MAX_RING_VERTICES == 1024 and harp.MAX_POLYGON_HOLES == 64
    square = Polygon([(0, 0), (1, 0), (2, 0), (2, 1), (0, 1)])                 # one collinear vertex
    assert len(harp._ring_points(square.exterior)) == 4
    for teeth in (255, 256):
        assert len(harp._ring_points(comb(teeth).exterior)) == 4 * teeth + 2
    assert len(bridge.rings(comb(255))[0]) == 1022
    with pytest.raises(bridge.BridgeError, match=r"^HARP /2 ring needs 4\.\.1024 vertices$"):
        bridge.rings(comb(256))


def test_class_d_refusal_names_layer_net_count_bounds_cause_and_remedy(line):
    _, cutout = line
    cutout = with_ground(cutout, comb(256))
    assert harp._ring_reason(with_ground(cutout, comb(255)).copper, ("F.Cu", "B.Cu"), cutout, 0.02) == ""
    text = harp._ring_reason(cutout.copper, ("F.Cu", "B.Cu"), cutout, 0.02)
    assert text.startswith("HARP /2 ring needs 4..1024 vertices: on layer F.Cu, the outline of a copper polygon "
                           "of net GND has 1026 vertices on the common raster, at x 7..19.8 mm, y 5.8..6.1 mm")
    assert "(board coordinates), polygon area" in text
    assert "the artwork of net GND on F.Cu has 1026 vertices in the region" in text
    assert "they are the staircase of its slanted or curved edges" in text
    assert "Remedy: in the board, route net RF on horizontal and vertical segments" in text
    assert "plan a shorter section of the net, about 99% of this length" in text
    assert "A narrower region margin does not shorten the staircase" in text
    assert "metahz.layout-em-input/2 and metahz.layout-em-input/4 have the same bound" in text
    # A layer the request does not keep is not counted, and /4 names itself.
    assert harp._ring_reason(cutout.copper, ("B.Cu",), cutout, 0.02) == ""
    assert harp._ring_reason(cutout.copper, ("F.Cu",), cutout, 0.02, harp.STACK_INPUT_SCHEMA).startswith(
        "HARP /4 ring needs 4..1024 vertices: on layer F.Cu")


def test_class_d_the_staircase_of_the_region_outline_is_named_as_the_cause(line):
    _, cutout = line
    # Reference copper whose long edge is the straight lower region outline, as a 0.01 mm raster of a
    # slightly slanted outline would leave it: 600 stairs give 1202 vertices from an artwork of 4.
    y0 = cutout.extent.bounds[1]
    stairs = [point for k in range(600) for point in
              ((6 + 0.01 * k, y0 + 0.01 * (k % 2)), (6 + 0.01 * (k + 1), y0 + 0.01 * (k % 2)))]
    raster = {"B.Cu": {"GND": Polygon([*stairs, (12, y0 + 1), (6, y0 + 1)])}, "F.Cu": cutout.copper["F.Cu"]}
    artwork = dataclasses.replace(cutout, copper=dict(cutout.copper, **{"B.Cu": {"GND": box(6, y0, 12, y0 + 1)}}))
    text = harp._ring_reason(raster, ("F.Cu", "B.Cu"), artwork, 0.02)
    assert "on layer B.Cu, the outline of a copper polygon of net GND has 1202 vertices on the common raster" in text
    assert "the artwork of net GND on B.Cu has 4 vertices in the region" in text
    assert ("1200 of them are the staircase of the solve-region outline, which follows net RF at the region "
            "margin of 1.27 mm and is not axis-aligned") in text
    assert "about 85% of this length" in text


def test_class_d_too_many_holes_names_the_polygon_and_a_remedy(line):
    _, cutout = line
    plate = box(0, 0, 14, 1).difference(unary_union([box(0.1 + 0.2 * k, 0.4, 0.2 + 0.2 * k, 0.6) for k in range(65)]))
    text = harp._ring_reason({"F.Cu": {"GND": plate}}, ("F.Cu",), cutout, 0.02)
    assert text.startswith("HARP /2 allows at most 64 holes per polygon: on layer F.Cu, a copper polygon of net GND "
                           "at x 0..14 mm, y 0..1 mm (14 x 1 mm) (board coordinates)")
    assert "has 65 holes on the common raster. Remedy: narrow the solve region" in text
    assert harp._ring_reason({"F.Cu": {"GND": box(0, 0, 14, 1)}}, ("F.Cu",), cutout, 0.02) == ""


def test_class_d_is_refused_by_the_planner_with_the_feature_named(line, tmp_path):
    board, cutout = line
    with pytest.raises(ValueError) as refused:
        harp.prepare(board, with_ground(cutout, comb(256)), FREQUENCIES, tmp_path / "job", CAPS)
    text = str(refused.value)
    assert text.startswith("HARP /2 ring needs 4..1024 vertices: on layer F.Cu, the outline of a copper polygon "
                           "of net GND has 1026 vertices on the common raster, at x 7..19.8 mm, y 5.8..6.1 mm")
    assert "(board coordinates)" in text and "Remedy: " in text
    assert not (tmp_path / "job" / "layers_ortho.json").exists()


def test_a_via_post_off_its_copper_is_refused_with_its_place_and_a_remedy(line):
    _, cutout = line
    post = via(10, 3.9)
    copper = {"F.Cu": {"GND": box(8, 3.5, 10.1, 4.3)}, "B.Cu": {"GND": cutout.extent}}
    outline, ends = cutout.extent.boundary, lambda barrel: ("F.Cu", "B.Cu")
    whole = dict(copper, **{"F.Cu": {"GND": box(8, 3.5, 12, 4.3)}})
    assert harp._barrel_reason(whole, [post], ends, outline, 0.02, harp.STACK_INPUT_SCHEMA) == ""
    text = harp._barrel_reason(copper, [post], ends, outline, 0.02, harp.STACK_INPUT_SCHEMA)
    assert text.startswith("HARP /4 via does not land fully on F.Cu net GND: the via at (10, 3.9) mm, drill 0.3 mm, "
                           "is solved as a square post at x 9.85..10.15 mm, y 3.75..4.05 mm (0.3 x 0.3 mm) "
                           "(board coordinates)")
    assert "0.015 mm2 of that post at x 10.1..10.15 mm, y 3.75..4.05 mm (0.05 x 0.3 mm) has no GND copper on F.Cu" in text
    assert "Remedy: in the board, connect the via to GND copper on F.Cu" in text and "lies outside it" in text
    assert "solve-region outline" not in text                      # 0.295 mm inside the region: not the cut's
    assert harp._ends(["F.Cu", "In1.Cu", "B.Cu"]) == ["F.Cu", "B.Cu"] and harp._ends(["F.Cu"]) == ["F.Cu"]


# The read-only LMX2820 board ------------------------------------------------------------------------

REAL_BOARD = Path("D:/GitHub/metaclaw-board-kit/work/lmx2820/LMX2820.kicad_pcb")
RF_NETS = ("NetC24_2", "NetC10_2", "NetC15_2", "NetC16_2", "NetC35_2", "NetR30_1", "NetR32_1")
BOX = re.compile(r"x -?\d+(\.\d+)?\.\.-?\d+(\.\d+)? mm, y -?\d+(\.\d+)?\.\.-?\d+(\.\d+)? mm")


@pytest.fixture(scope="module")
def lmx2820(tmp_path_factory):
    """The board and one cached planning outcome per (net, input): the service's extract, prepare, map."""
    if not REAL_BOARD.exists():
        pytest.skip(f"Optional read-only LMX2820 board {REAL_BOARD} is absent")
    board, root, done = Board(REAL_BOARD), tmp_path_factory.mktemp("lmx2820"), {}

    def plan(net, schema=harp.BOARD_INPUT_SCHEMA):
        """(request, layers, job folder), or (refusal text, None, job folder)."""
        if (net, schema) not in done:
            folder = root / f"{net}-{schema[-1]}"
            try:
                job = harp.prepare(board, region.extract(board, net), FREQUENCIES, folder,
                                   dict(CAPS, input_schema=schema))
                layers = read(job)
                request = bridge.map_job(read(job, "job.json"), layers, read(job, "ports.json"),
                                         harp_settings(), schema=schema)
                done[net, schema] = (request, layers, folder)
            except ValueError as refusal:                           # BridgeError is a ValueError
                done[net, schema] = (str(refusal), None, folder)
        return done[net, schema]
    return board, plan


@pytest.mark.parametrize("net", RF_NETS)
def test_every_lmx2820_rf_net_plans_or_is_refused_with_feature_coordinates_and_remedy(lmx2820, net):
    _, plan = lmx2820
    outcome, layers, _ = plan(net)
    if layers is not None:
        assert outcome["input"]["schema"] == "metahz.layout-em-input/2" and outcome["input"]["polygons"]
        return
    assert "(board coordinates)" in outcome and "Remedy: " in outcome, outcome
    assert BOX.search(outcome), outcome
    assert re.search(r"on layer (F|In1|In2|B)\.Cu|reference layer In1\.Cu", outcome), outcome


# Measured 2026-11-28 on the board file of 2026-11-11: In1.Cu openings in each /2 solve region
# (count, total mm2, whether one lies beneath the selected trace).
REAL_OPENINGS = {"NetC16_2": (1, 0.217, False), "NetC24_2": (1, 1.468, False), "NetC35_2": (1, 1.605, True),
                 "NetR30_1": (2, 1.871, True), "NetR32_1": (2, 2.232, False)}


@pytest.mark.parametrize("net", REAL_OPENINGS)
def test_lmx2820_reference_openings_are_named_in_the_two_layer_refusal(lmx2820, net):
    board, plan = lmx2820
    count, area, under = REAL_OPENINGS[net]
    outcome, layers, folder = plan(net)
    assert layers is None and outcome.startswith("Cannot drop B.Cu: metahz.layout-em-input/2 solves signal layer "
                                                 "F.Cu over reference layer In1.Cu only")
    assert f"In1.Cu has {count} opening{'s' if count > 1 else ''} there, " in outcome
    openings = harp._reference_openings(region.extract(board, net), "In1.Cu")
    assert len(openings) == count and sum(o["area_mm2"] for o in openings) == pytest.approx(area, abs=2e-3)
    assert all(0.2 < o["area_mm2"] < 2.3 for o in openings)
    for opening in openings:                                        # each opening is in the sentence
        assert f"centre ({harp._mm(opening['center_mm'][0])}, {harp._mm(opening['center_mm'][1])}) mm" in outcome
        assert f"area {harp._mm(opening['area_mm2'])} mm2" in outcome
    assert ("request the multilayer input metahz.layout-em-input/4, which solves F.Cu, In1.Cu, In2.Cu, B.Cu "
            "together") in outcome
    assert ("no narrower solve region excludes it" in outcome) is under
    assert ("a region margin below" in outcome) is not under
    assert not folder.exists()                                      # refused before any file is written


def test_lmx2820_netc35_2_plans_cleanly_as_a_multilayer_request(lmx2820):
    _, plan = lmx2820
    request, layers, _ = plan("NetC35_2", harp.STACK_INPUT_SCHEMA)
    assert layers is not None, request
    assert request["input"]["schema"] == "metahz.layout-em-input/4"
    assert {p["layer_id"] for p in request["input"]["polygons"]} == {"F.Cu", "In1.Cu", "In2.Cu", "B.Cu"}
    (opening,) = layers["reference_openings"]
    assert opening["layer"] == "In1.Cu" and opening["area_mm2"] == pytest.approx(1.605, abs=2e-3)
    assert opening["distance_to_trace_mm"] == 0


def test_lmx2820_netc15_2_ring_refusal_names_the_region_outline_staircase(lmx2820):
    _, plan = lmx2820
    outcome, layers, _ = plan("NetC15_2")
    assert layers is None
    assert outcome.startswith("HARP /2 ring needs 4..1024 vertices: on layer In1.Cu, the outline of a copper "
                              "polygon of net GND has 6918 vertices on the common raster, at x 150.2811..")
    assert "the artwork of net GND on In1.Cu has 403 vertices in the region" in outcome
    assert "6918 of them are the staircase of the solve-region outline, which follows net NetC15_2" in outcome
    assert "F.Cu net NetC15_2 has a ring of 6344" in outcome
    assert "Remedy: in the board, route net NetC15_2 on horizontal and vertical segments" in outcome
    assert "have the same bound" in outcome


@pytest.mark.parametrize("net", ("NetR30_1", "NetR32_1"))
def test_lmx2820_multilayer_via_refusal_names_the_via_cut_by_the_region_outline(lmx2820, net):
    _, plan = lmx2820
    outcome, layers, _ = plan(net, harp.STACK_INPUT_SCHEMA)
    assert layers is None and outcome.startswith("HARP /4 via does not land fully on F.Cu net GND: the via at (")
    assert "(board coordinates)" in outcome and BOX.search(outcome) and "Remedy: " in outcome
    assert "from the solve-region outline, where the region cut the copper" in outcome
