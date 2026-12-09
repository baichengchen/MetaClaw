"""Geometry-only checks of the frozen hybrid route; no retained fixtures needed."""
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from metaclaw_board.hybrid_plan import _serialize_ring, full_reference, split, summary


def _polygon(geometry, identifier, layer):
    return {"id": identifier, "layer": layer,
            "points_mm": [list(p) for p in list(geometry.exterior.coords)[:-1]],
            "holes_mm": [[list(p) for p in list(r.coords)[:-1]] for r in geometry.interiors]}


def request(signal=None, ports=None, ground=None, bounds=None):
    signal = box(4.5, -5.275, 25.5, -4.725) if signal is None else signal
    bounds = [2, 28, -8, 15] if bounds is None else bounds
    ground = box(bounds[0], bounds[2], bounds[1], bounds[3]) if ground is None else ground
    parts = list(signal.geoms) if signal.geom_type == "MultiPolygon" else [signal]
    polygons = [_polygon(p, f"signal_{i}", "signal") for i, p in enumerate(parts)]
    polygons.append(_polygon(ground, "ground_0", "ground"))
    ports = [(5, -5, "x"), (25, -5, "x")] if ports is None else ports
    rows = []
    for index, (x, y, axis) in enumerate(ports, 1):
        owner = next(p["id"] for p in polygons if p["layer"] == "signal"
                     and Polygon(p["points_mm"], p["holes_mm"]).covers(LineString(
                         [(x, y - .275), (x, y + .275)] if axis == "x"
                         else [(x - .275, y), (x + .275, y)])))
        rows.append({"id": f"P{index}", "polygon_id": owner, "at_mm": [x, y], "axis": axis,
                     "width_mm": .55, "kind": "pad", "reference_ohms": 50.0})
    return {"schema": "metaclaw.layout-em-request/1", "input": {
        "schema": "metahz.layout-em-input/2", "project_id": "test_hybrid", "project_revision": 0,
        "conductor_model": "pec", "polygons": polygons, "ports": rows,
        "substrate": {"bounds_mm": bounds, "thickness_mm": .254, "epsilon_r": 3.66, "loss_tangent": 0.0},
        "frequencies_hz": np.linspace(.1e9, 20e9, 32).tolist(), "vias": [],
        "settings": {"max_cell_mm": .0423, "duration_ns": .3, "air_padding_mm": 1,
                     "pml_cells": 8, "cpu_threads": 16, "max_wall_s": 300,
                     "memory_limit_mb": 0, "device": "cuda:0", "parallel_runs": 1}}}


def elbow():
    signal = unary_union([box(0, -.275, 12.275, .275), box(11.725, -.275, 12.275, 12.5)])
    return request(signal, [(.5, 0, "x"), (12, 12, "y")], bounds=[-2, 15, -3, 16])


def requests(plan):
    return [b["request"] for b in plan["boxes"]]


def assert_structure(document):
    assert set(document) == {"schema", "input"}
    source = document["input"]
    assert set(source) <= {"schema", "project_id", "project_revision", "conductor_model", "polygons",
                           "ports", "substrate", "vias", "frequencies_hz", "settings", "field_capture"}
    bounds = source["substrate"]["bounds_mm"]
    extent = box(bounds[0], bounds[2], bounds[1], bounds[3])
    owners = {}
    ground = []
    assert len(source["polygons"]) <= 256
    for row in source["polygons"]:
        assert set(row) == {"id", "layer", "points_mm", "holes_mm"}
        assert len(row["holes_mm"]) <= 64
        geometry = Polygon(row["points_mm"], row["holes_mm"])
        assert geometry.is_valid
        assert extent.covers(geometry)
        for points in [row["points_mm"], *row["holes_mm"]]:
            assert 4 <= len(points) <= 1024
            assert all((a[0] == b[0]) != (a[1] == b[1]) for a, b in zip(points, points[1:] + points[:1]))
        owners[row["id"]] = geometry
        if row["layer"] == "ground":
            ground.append(geometry)
    assert len(source["ports"]) >= 2
    assert [p["id"] for p in source["ports"]] == [f"P{i + 1}" for i in range(len(source["ports"]))]
    for port in source["ports"]:
        x, y = port["at_mm"]
        half = port["width_mm"] / 2
        aperture = LineString([(x, y - half), (x, y + half)] if port["axis"] == "x"
                              else [(x - half, y), (x + half, y)])
        assert owners[port["polygon_id"]].buffer(1e-9).covers(aperture)
        assert unary_union(ground).buffer(1e-9).covers(aperture)


def test_straight_frozen_lengths_and_mappings():
    source = request()
    original = deepcopy(source)
    plan = split(source)
    assert source == original
    assert len(plan["runs"]) == 1
    assert plan["runs"][0]["length_mm"] == pytest.approx(16.7)
    assert len(plan["boxes"]) == 2
    for index, row in enumerate(plan["boxes"], 1):
        assert row["ports"][0] == {"port": "P1", "external": f"P{index}"}
        assert set(row["ports"][1]) == {"port", "cut"}
    assert "lines" not in plan
    assert plan["schema"] == "metaclaw.board-hybrid-plan/2"
    assert plan["runs"][0]["d_mm"] == pytest.approx(2.2)
    assert plan["runs"][0]["s_mm"] == pytest.approx(.09)
    for cut in plan["cuts"]:
        native = next(b for b in plan["boxes"] if b["id"] == cut["box"])
        port = next(p for p in native["request"]["input"]["ports"] if p["id"] == cut["port"])
        assert port["line_mode"] == {"plane_offset_mm": 2.2, "probe_spacing_mm": .09}
        assert math.dist(cut["at_mm"], cut["plane_at_mm"]) == pytest.approx(2.2)
    assert math.dist(plan["cuts"][0]["plane_at_mm"], plan["cuts"][1]["plane_at_mm"]) == pytest.approx(plan["runs"][0]["length_mm"])
    assert full_reference(source) == source
    assert full_reference(source) is not source
    assert summary(plan)["box_area_fraction"] < 1


def test_elbow_two_runs_three_boxes():
    plan = split(elbow())
    assert len(plan["runs"]) == 2
    assert len(plan["boxes"]) == 3
    assert {r["axis"] for r in plan["runs"]} == {"x", "y"}
    assert all(len(b["ports"]) == 2 for b in plan["boxes"])


def test_tee_open_stub_stays_in_junction_box():
    signal = unary_union([box(0, -.275, 24, .275), box(11.725, -.275, 12.275, 10)])
    plan = split(request(signal, [(.5, 0, "x"), (23.5, 0, "x")], bounds=[-2, 27, -3, 13]))
    assert len(plan["runs"]) == 2
    assert len(plan["boxes"]) == 3
    assert all(r["axis"] == "x" for r in plan["runs"])
    assert any("fewer than two native ports" in reason for reason in plan["reasons"])
    assert any(any(Polygon(p["points_mm"], p["holes_mm"]).covers(box(11.725, 8, 12.275, 10))
                       for p in row["request"]["input"]["polygons"] if p["layer"] == "signal")
               for row in plan["boxes"])


def test_ground_slot_disqualifies_whole_affected_slab():
    ground = box(2, -8, 28, 15).difference(box(10, -6, 11, -4))
    plan = split(request(ground=ground))
    assert not plan["runs"]
    assert any("ground does not cover" in reason for reason in plan["reasons"])


def test_parallel_signal_in_guard_strip_disqualifies_shared_cross_sections():
    parallel = unary_union([box(4.5, -5.275, 25.5, -4.725), box(4.5, -4.525, 25.5, -4.225)])
    plan = split(request(parallel))
    assert not plan["runs"]
    assert any("other signal copper enters its guard strip" in reason for reason in plan["reasons"])


def test_distant_copper_vertices_do_not_fragment_one_uniform_corridor():
    main = box(4.5, -5.275, 25.5, -4.725)
    islands = [box(x, 3, x + .4, 3.5) for x in (7, 10, 13, 16, 19, 22)]
    result = split(request(unary_union([main, *islands])))
    assert len(result["runs"]) == 1
    assert result["runs"][0]["length_mm"] == pytest.approx(16.7)


def test_clip_rounding_retains_exact_substrate_face_and_lattice_box_bounds():
    computed_upper = 1.1 - .29 - 2 ** -52
    assert computed_upper < .81 and round(computed_upper, 9) == .81
    ring = box(0, -1, computed_upper, 2).exterior
    assert max(x for x, _ in _serialize_ring(ring, [0, computed_upper, -1, 2])) == computed_upper

    plan = split(request())
    for row, side in zip(plan["boxes"], (1, 0)):
        inp = row["request"]["input"]
        face = inp["substrate"]["bounds_mm"][side]
        assert face == round(round(face / .01) * .01, 9)
        assert any(p[0] == face for polygon in inp["polygons"] if polygon["layer"] == "ground"
                   for p in polygon["points_mm"])
        assert_structure(row["request"])


def test_short_line_returns_original_unchanged():
    source = request(box(0, -.275, 3, .275), [(.5, 0, "x"), (2.5, 0, "x")], bounds=[-2, 5, -3, 3])
    plan = split(source)
    assert plan["runs"] == plan["cuts"] == []
    assert len(plan["boxes"]) == 1
    assert plan["boxes"][0]["request"] == source


@pytest.mark.parametrize("source", [request(), elbow()])
def test_emitted_requests_obey_structure(source):
    plan = split(source)
    for document in requests(plan):
        assert_structure(document)
        assert document["input"]["frequencies_hz"] == source["input"]["frequencies_hz"]
        assert document["input"]["settings"] == source["input"]["settings"]
        assert document["input"]["project_id"] == source["input"]["project_id"]


def test_deterministic_json():
    source = elbow()
    assert json.dumps(split(source), sort_keys=True) == json.dumps(split(deepcopy(source)), sort_keys=True)


def test_unported_island_is_kept_with_intersecting_box_bounds():
    island = box(3.5, -4, 3.8, -3.7)
    source = request(unary_union([box(4.5, -5.275, 25.5, -4.725), island]))
    plan = split(source)
    assert len(plan["runs"]) == 1
    assert any(Polygon(p["points_mm"], p["holes_mm"]).equals(island)
               for row in plan["boxes"] for p in row["request"]["input"]["polygons"]
               if p["layer"] == "signal")


def test_serialized_copper_stays_inside_non_grid_substrate_bounds():
    source = request(bounds=[2.0000000002, 27.9999999998, -7.9999999998, 14.9999999998])
    plan = split(source)
    assert len(plan["runs"]) == 1
    for document in requests(plan):
        assert_structure(document)


@pytest.mark.parametrize("mutation", [
    lambda r: r.update(schema="bad"),
    lambda r: r["input"].update(unknown=1),
    lambda r: r["input"]["ports"][0].update(id="P7"),
    lambda r: r["input"]["ports"][0].update(polygon_id=[]),
    lambda r: r["input"]["settings"].update(pml_cells=2),
    lambda r: r["input"]["settings"].update(duration_ns=0),
    lambda r: r["input"]["polygons"][0]["points_mm"].__setitem__(0, [float("nan"), 2]),
])
def test_malformed_requests_raise_plain_value_error(mutation):
    source = request()
    mutation(source)
    with pytest.raises(ValueError, match=r"\.$"):
        split(source)


def test_via_on_a_port_owning_polygon_is_malformed():
    source = request()
    source["input"]["vias"] = [{"id": "V1", "at_mm": [15, -5], "size_mm": .1}]
    with pytest.raises(ValueError, match="short any port-owning"):
        split(source)


def test_optional_native_input_admission():
    worker = Path("tmp") / "board-kit-harp" / "target-6" / "release" / "metaclaw-layout-em-worker.exe"
    if not worker.exists():
        pytest.skip("The optional native worker is absent.")
    pytest.skip("The native worker has no validate-only request entry point; admission would start a solve.")


def test_external_real_references_are_preserved_in_cut_boxes():
    source = request()
    source["input"]["ports"][0]["reference_ohms"] = 75.
    source["input"]["ports"][1]["reference_ohms"] = 63.
    plan = split(source)
    assert len(plan["runs"]) == 1
    for box in plan["boxes"]:
        for mapping in box["ports"]:
            port = next(p for p in box["request"]["input"]["ports"] if p["id"] == mapping["port"])
            if "external" in mapping:
                expected = next(p for p in source["input"]["ports"] if p["id"] == mapping["external"])
                assert port["reference_ohms"] == expected["reference_ohms"]
            else:
                assert port["reference_ohms"] == 50.


def test_inserted_probe_planes_participate_in_native_interval_admission():
    # The notch is outside the required ground corridor, so the run is uniform.
    # Its x=6.655 edge is nevertheless a global mesh line just 0.005 mm from
    # the fixed x=6.65 mode plane. Native admission includes both coordinates.
    ground = box(2, -8, 28, 15).difference(box(6.655, -3.8, 7.5, 15))
    source = request(ground=ground)
    plan = split(source)
    assert not plan["runs"]
    assert any("coordinate interval below 0.01 mm" in reason for reason in plan["reasons"])
    assert plan["boxes"][0]["request"] == source
