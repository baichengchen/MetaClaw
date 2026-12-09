"""Small authored boards exercising manufacturing-scale coordinate offsets."""

import pytest

pytest.importorskip("numpy", reason="Board library tests require numpy")
pytest.importorskip("shapely", reason="Board library tests require shapely; managed locks are deferred to WP9")
import json

import numpy as np
import pytest
from shapely.geometry import LineString, box

from .make_fixtures import board as board_text, seg
from metaclaw_board import geom, ortho, region
from .support import settings as harp_settings
from metaclaw_board.board import Board
from metaclaw_board.solvers import harp
from metaclaw_board import harp_input as bridge
from metaclaw_board.harp_cost import _coordinates, _distinct


def pad(ref, x, y, width, height):
    return f'''(footprint "kit:OFFSET_PAD" (layer "F.Cu") (at {x} {y})
      (fp_text reference "{ref}" (at 0 -1) (layer "F.SilkS"))
      (fp_text value "PORT" (at 0 1) (layer "F.Fab"))
      (pad "1" smd rect (at 0 0) (size {width} {height})
        (layers "F.Cu" "F.Mask") (net 2 "RF")))
'''


def offset_board(tmp_path, movable=True):
    """Two pads, a slightly narrower track, and a ten-nanometre centre offset."""
    first = pad("J1", 2, 2, 0.85, 0.28)
    if movable:
        # The .3556 aperture lies .0022 inside each x edge of this .36 pad.
        second = pad("J2", 6, 2.00001, 0.36, 0.3556)
        tracks = (seg((2, 2), (5.7, 2), 0.2794)
                  + seg((5.7, 2), (6, 2.3), 0.2794)
                  + seg((6, 2.3), (6, 2.00001), 0.2794))
    else:
        # Both apertures exactly fill their pads transversely; neither may
        # move to reconcile the two distinct, subminimum y coordinates.
        second = pad("J2", 6, 2.00001, 0.85, 0.28)
        tracks = seg((2, 2), (6, 2.00001), 0.2794)
    path = tmp_path / "offsets.kicad_pcb"
    path.write_text(board_text(8, 5, first + second + tracks), encoding="utf-8", newline="\n")
    pcb = Board(path)
    return pcb, region.extract(pcb, "RF")


def aperture(port):
    x, y, half = port["x"], port["y"], port["width"] / 2
    points = ([(x, y - half), (x, y + half)] if port["axis"] == "x"
              else [(x - half, y), (x + half, y)])
    return LineString(points)


def prepare_offset_board(tmp_path):
    pcb, cutout = offset_board(tmp_path)
    jobdir = harp.prepare(pcb, cutout, [1e8, 2e10], tmp_path / "job",
                          {"orthogonal_only": True})
    return pcb, cutout, jobdir


def test_harp_board_raster_coalesces_offsets_and_keeps_rigid_pad_ports(tmp_path):
    pcb, cutout, jobdir = prepare_offset_board(tmp_path)
    layers = bridge.read_json(jobdir / "layers_ortho.json")
    ports = bridge.read_json(jobdir / "ports.json")
    original = bridge.read_json(jobdir / "layers.json")
    raster = layers["ortho_raster"]
    # This is a regression for same-net track/pad edges .0003 mm apart.
    signal = bridge.geometry(original["copper"]["F.Cu"]["RF"], "signal")
    _, authored_y = ortho._axis_lines([signal], digits=None)
    assert any(abs((b - a) - 0.0003) < 1e-9
               for a, b in zip(sorted(authored_y), sorted(authored_y)[1:]))
    assert raster["authored_line_displacements"]
    for axis in ("x_lines", "y_lines"):
        assert min(np.diff(raster[axis])) >= 0.01 - 1e-10
    for nets in layers["copper"].values():
        for polygons in nets.values():
            for polygon in polygons:
                for ring in polygon:
                    assert all(x in raster["x_lines"] and y in raster["y_lines"] for x, y in ring)
    assert [p["name"] for p in ports] == [p.name for p in cutout.ports]
    assert [p["width"] for p in ports] == [p.width for p in cutout.ports]
    assert [p["axis"] for p in ports] == ["x", "y"]
    for port in ports:
        fp, source = next((fp, p) for fp in pcb.footprints for p in fp.pads
                          if f"pin:{fp.ref}.{p.number}" == port["name"])
        # Return the solver-frame aperture to KiCad coordinates for the
        # original, un-rasterized pad containment test.
        original_aperture = LineString([(x, -y) for x, y in aperture(port).coords])
        assert geom.pad_polygon(fp, source).buffer(1e-9).covers(original_aperture)
    moves = layers["port_displacements"]
    assert len(moves) == 1 and moves[0]["name"] == "pin:J2.1"
    assert moves[0]["delta_mm"] == pytest.approx([0, 0.00001], abs=1e-12)
    assert moves[0]["distance_mm"] == pytest.approx(0.00001, abs=1e-12)
    assert moves[0]["to_mm"] == [ports[1]["x"], ports[1]["y"]]
    request = bridge.map_job(bridge.read_json(jobdir / "job.json"), layers, ports,
                             harp_settings())
    for coordinates in _coordinates(request["input"]):
        assert min(np.diff(_distinct(coordinates))) >= 0.01 - 1e-10


def test_harp_board_raster_refuses_when_neither_pad_can_accommodate_movement(tmp_path):
    pcb, cutout = offset_board(tmp_path, movable=False)
    with pytest.raises(ValueError, match="original pad copper"):
        harp.prepare(pcb, cutout, [1e8, 2e10], tmp_path / "job", {"orthogonal_only": True})


@pytest.mark.parametrize("same_net", [False, True])
def test_harp_board_raster_never_closes_a_subminimum_copper_gap(same_net):
    left, right = box(0, 0, 1, 1), box(1.005, 0, 2, 1)
    nets = {"RF": left.union(right)} if same_net else {"RF": left, "GND": right}
    with pytest.raises(ValueError, match="islands, holes or same-layer net separation"):
        ortho.orthogonalize_layers_checked({"F.Cu": nets}, 0.1, merge_close=True)


def test_harp_board_raster_default_still_refuses_subminimum_authored_lines():
    with pytest.raises(ValueError, match="Authored raster features.*0.01 mm"):
        ortho.orthogonalize_layers_checked(
            {"F.Cu": {"RF": box(0, 0, 1, 1)}, "B.Cu": {"GND": box(0.005, 0, 1, 1)}}, 0.1)


def test_harp_board_raster_roundoff_deduplication_does_not_chain():
    # Native deduplication compares with the last kept line, so the last of
    # these coordinates cannot disappear through transitive comparisons.
    assert not harp._spaced([0, 0.6e-9, 1.2e-9, 1])
    with pytest.raises(ValueError, match="Required raster lines"):
        ortho.orthogonalize_layers_checked({"F.Cu": {"RF": box(0, 0, 1, 1)}}, 0.1,
                                          extra_x=[0.6e-9, 1.2e-9], merge_close=True)
