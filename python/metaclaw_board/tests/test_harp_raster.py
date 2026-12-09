"""The HARP artwork shares one physical raster across every copper layer."""

import pytest

pytest.importorskip("numpy", reason="Board library tests require numpy")
pytest.importorskip("shapely", reason="Board library tests require shapely; managed locks are deferred to WP9")
import copy
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import Polygon, box

ROOT = Path(__file__).resolve().parent.parent

from metaclaw_board import ortho, region  # noqa: E402
from metaclaw_board.board import Board  # noqa: E402
from metaclaw_board.solvers import harp  # noqa: E402


def fixture(name):
    path = ROOT / "tests" / "fixtures" / f"{name}.kicad_pcb"
    if not path.exists():
        pytest.skip(f"Board fixture is absent: {path}")
    board = Board(path)
    return board, region.extract(board, "RF")


def test_harp_raster_shared_across_layers_preserves_holes_and_overlaps():
    diagonal = Polygon([(0.1, 0.2), (2.5, 0.5), (2.3, 1.0), (0.2, 0.6)])
    ground = box(0, 0, 3, 2).difference(box(1.4, 1.4, 1.8, 1.8))
    layers = {"signal": {"RF": diagonal}, "ground": {"GND": ground}}
    result, info = ortho.orthogonalize_layers_checked(layers, 0.13)
    assert result["signal"]["RF"].intersection(result["ground"]["GND"]).area > 0
    assert len(result["ground"]["GND"].interiors) == 1
    for nets in result.values():
        for geometry in nets.values():
            for polygon in ortho._polys(geometry):
                for ring in [polygon.exterior, *polygon.interiors]:
                    assert all(x in info["x_lines"] and y in info["y_lines"] for x, y in ring.coords)
    assert min(np.diff(info["x_lines"])) >= 0.01
    assert min(np.diff(info["y_lines"])) >= 0.01


@pytest.mark.parametrize("required", [[0.005], [0.5, 0.505]])
def test_harp_raster_refuses_required_subminimum_features(required):
    with pytest.raises(ValueError, match="Required raster lines.*0.01 mm"):
        ortho.orthogonalize_layers_checked({"signal": {"RF": box(0, 0, 1, 1)}},
                                          0.1, extra_x=required)


def test_harp_raster_refuses_authored_subminimum_features():
    with pytest.raises(ValueError, match="Authored raster features.*0.01 mm"):
        ortho.orthogonalize_layers_checked({"signal": {"RF": box(0, 0, 1, 1)},
                                           "ground": {"GND": box(0.005, 0, 1, 1)}}, 0.1)


def test_harp_raster_merge_threshold_coalesces_authored_lines_onto_kept_lines():
    layers = {"signal": {"RF": box(0, 0, 1, 1)}, "ground": {"GND": box(0.015, 0, 1, 1)}}
    _, merged = ortho.orthogonalize_layers_checked(layers, 0.1, merge_below_mm=0.02)
    assert merged["merge_below_mm"] == 0.02 and merged["merge_fallback_from_mm"] is None
    assert 0.015 not in merged["x_lines"]
    assert merged["authored_line_displacements"] == [{"axis": "x", "from_mm": 0.015, "to_mm": 0.0}]
    for below in (0.01, 0.0):          # 0.015 mm is above both thresholds and above HARP's 0.01 mm
        _, kept = ortho.orthogonalize_layers_checked(layers, 0.1, merge_below_mm=below)
        assert 0.015 in kept["x_lines"] and kept["authored_line_displacements"] == []
    # 0 disables coalescing, so a truly subminimum authored feature is refused again.
    with pytest.raises(ValueError, match="Authored raster features.*0.01 mm"):
        ortho.orthogonalize_layers_checked({"signal": {"RF": box(0, 0, 1, 1)},
                                           "ground": {"GND": box(0.005, 0, 1, 1)}}, 0.1, merge_below_mm=0)
    with pytest.raises(ValueError, match="merge_below_mm"):
        ortho.orthogonalize_layers_checked(layers, 0.1, merge_below_mm=-0.02)


def test_harp_raster_merge_keeps_required_lines_fixed():
    layers = {"signal": {"RF": box(0, 0, 0.515, 1)}, "ground": {"GND": box(0, 0, 1, 1)}}
    result, info = ortho.orthogonalize_layers_checked(layers, 0.1, extra_x=[0.5], merge_below_mm=0.02)
    assert 0.5 in info["x_lines"] and 0.515 not in info["x_lines"]
    assert info["authored_line_displacements"] == [{"axis": "x", "from_mm": 0.515, "to_mm": 0.5}]
    assert result["signal"]["RF"].bounds[2] == 0.5


def test_harp_raster_merge_falls_back_when_it_would_close_a_gap():
    # A 0.015 mm gap between two nets. With one raster step allowed, coalescing below 0.02 mm
    # would short them, so the raster is retried at HARP's 0.01 mm and the fallback is recorded.
    nets = {"RF": box(0, 0, 1, 1), "GND": box(1.015, 0, 2, 1)}
    result, info = ortho.orthogonalize_layers_checked({"signal": nets}, 0.1, merge_below_mm=0.02,
                                                      max_halvings=0)
    assert info["merge_below_mm"] == 0.01 and info["merge_fallback_from_mm"] == 0.02
    assert not result["signal"]["RF"].intersects(result["signal"]["GND"])
    assert info["authored_line_displacements"] == []
    # With finer raster steps allowed, the edge lands on a raster line 0.01 mm away instead,
    # keeping the gap open at the requested threshold.
    result, info = ortho.orthogonalize_layers_checked({"signal": nets}, 0.1, merge_below_mm=0.02)
    assert info["merge_below_mm"] == 0.02 and info["merge_fallback_from_mm"] is None
    assert not result["signal"]["RF"].intersects(result["signal"]["GND"])
    assert [abs(s["to_mm"] - s["from_mm"]) for s in info["authored_line_displacements"]] == pytest.approx([0.01])


def test_harp_prepare_takes_the_merge_threshold_from_settings(tmp_path):
    board, cutout = fixture("fx_line")
    default = harp.prepare(board, cutout, [1e9, 10e9], tmp_path / "default", {"orthogonal_only": True})
    chosen = harp.prepare(board, cutout, [1e9, 10e9], tmp_path / "chosen", {"orthogonal_only": True},
                          {"merge_below_mm": 0.015})
    read = lambda path: json.loads((path / "layers_ortho.json").read_text())["ortho_raster"]
    assert read(default)["merge_below_mm"] == harp.DEFAULT_MERGE_BELOW_MM == 0.02
    assert read(chosen)["merge_below_mm"] == 0.015


def test_harp_raster_canonicalizes_only_numerical_roundoff():
    result, info = ortho.orthogonalize_layers_checked(
        {"signal": {"RF": box(0, 0.3 + 0.1, 1, 1)},
         "ground": {"GND": box(0, 0, 1, 1)}}, 0.1, extra_y=[0.4])
    assert 0.4 in info["y_lines"]
    assert result["signal"]["RF"].bounds[1] == 0.4


def test_harp_raster_refines_until_separate_nets_do_not_touch():
    a = Polygon([(0, 0), (2, 0), (0, 2)])
    b = Polygon([(0.1, 2), (2, 0.1), (2, 2)])
    assert not a.intersects(b)
    result, info = ortho.orthogonalize_layers_checked({"signal": {"A": a, "B": b}}, 0.2)
    assert info["halvings"] > 0
    # Zero intersection area alone would admit edge and point contacts, which
    # become a short when the shared raster is lowered to PEC artwork.
    assert not result["signal"]["A"].intersects(result["signal"]["B"])


@pytest.mark.parametrize("name", ["fx_line", "fx_stub"])
def test_harp_fixture_uses_coincident_raster_and_original_ports(tmp_path, name):
    board, cutout = fixture(name)
    path = harp.prepare(board, cutout, [1e9, 10e9], tmp_path / name, {"orthogonal_only": True})
    data = json.loads((path / "layers_ortho.json").read_text())
    ports = json.loads((path / "ports.json").read_text())
    raster = data["ortho_raster"]
    assert min(np.diff(raster["x_lines"])) >= 0.01
    assert min(np.diff(raster["y_lines"])) >= 0.01
    for nets in data["copper"].values():
        for polygons in nets.values():
            for polygon in polygons:
                for ring in polygon:
                    assert all(x in raster["x_lines"] and y in raster["y_lines"] for x, y in ring)
    for original, port in zip(cutout.ports, ports):
        assert (port["x"], port["y"], port["width"]) == (original.x, -original.y, original.width)
        assert port["axis"] == "x"
        assert port["x"] in raster["x_lines"]
        assert port["y"] - port["width"] / 2 in raster["y_lines"]
        assert port["y"] + port["width"] / 2 in raster["y_lines"]
    extent = Polygon(data["extent"][0][0], data["extent"][0][1:])
    ground = Polygon(data["copper"]["B.Cu"]["GND"][0][0])
    assert ground.equals(extent)
    assert extent.bounds == (cutout.extent.bounds[0], -cutout.extent.bounds[3],
                             cutout.extent.bounds[2], -cutout.extent.bounds[1])


def test_harp_prepare_orients_vertical_pad_apertures(tmp_path):
    board, cutout = fixture("fx_line")
    board = copy.copy(board)
    swap = lambda point: (point[1], point[0])
    board.tracks = [dataclasses.replace(t, start=swap(t.start), end=swap(t.end)) for t in board.tracks]
    cutout = dataclasses.replace(
        cutout, extent=affinity.affine_transform(cutout.extent, [0, 1, 1, 0, 0, 0]),
        copper={layer: {net: affinity.affine_transform(g, [0, 1, 1, 0, 0, 0]) for net, g in nets.items()}
                for layer, nets in cutout.copper.items()},
        ports=[dataclasses.replace(p, x=p.y, y=p.x) for p in cutout.ports])
    path = harp.prepare(board, cutout, [1e9, 10e9], tmp_path / "vertical", {"orthogonal_only": True})
    ports = json.loads((path / "ports.json").read_text())
    data = json.loads((path / "layers_ortho.json").read_text())
    assert all(p["axis"] == "y" for p in ports)
    for p in ports:
        assert p["x"] - p["width"] / 2 in data["ortho_raster"]["x_lines"]
        assert p["x"] + p["width"] / 2 in data["ortho_raster"]["x_lines"]


def test_harp_prepare_includes_via_post_edges_in_common_raster(tmp_path):
    board, cutout = fixture("fx_line")
    barrel = {"net": "GND", "x": 15.0, "y": 5.0, "drill": 0.3, "layers": ["F.Cu", "B.Cu"]}
    cutout = dataclasses.replace(cutout, barrels=[barrel])
    path = harp.prepare(board, cutout, [1e9, 10e9], tmp_path / "via", {"orthogonal_only": True})
    data = json.loads((path / "layers_ortho.json").read_text())
    raster = data["ortho_raster"]
    assert all(barrel["x"] + offset in raster["x_lines"] for offset in (-0.15, 0, 0.15))
    assert all(-barrel["y"] + offset in raster["y_lines"] for offset in (-0.15, 0, 0.15))


def test_harp_prepare_does_not_split_minimum_size_via_at_its_centre(tmp_path):
    board, cutout = fixture("fx_stub")
    barrel = {"net": "GND", "x": 15.08, "y": 12.08, "drill": 0.01,
              "layers": ["F.Cu", "B.Cu"]}
    cutout = dataclasses.replace(cutout, barrels=[barrel])
    path = harp.prepare(board, cutout, [1e9, 10e9], tmp_path / "small_via", {"orthogonal_only": True})
    raster = json.loads((path / "layers_ortho.json").read_text())["ortho_raster"]
    assert barrel["x"] not in raster["x_lines"]
    assert -barrel["y"] not in raster["y_lines"]
    assert all(barrel["x"] + offset in raster["x_lines"] for offset in (-0.005, 0.005))
    assert all(-barrel["y"] + offset in raster["y_lines"] for offset in (-0.005, 0.005))
    assert min(np.diff(raster["x_lines"])) >= 0.01
    assert min(np.diff(raster["y_lines"])) >= 0.01
