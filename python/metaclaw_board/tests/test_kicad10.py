"""KiCad 10 syntax observed in the Altium import, without TI board data."""

import pytest

pytest.importorskip("numpy", reason="Board library tests require numpy")
pytest.importorskip("shapely", reason="Board library tests require shapely; managed locks are deferred to WP9")
from pathlib import Path

import pytest
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parent.parent

from metaclaw_board import geom, region  # noqa: E402
from metaclaw_board.board import Board  # noqa: E402

FX = Path(__file__).parent / "fixtures" / "fx_kicad10.kicad_pcb"


def test_kicad10_identity_and_name_only_nets():
    b = Board(FX)
    assert b.version == 20260206
    assert b.nets() == ["GND", "RF"]
    assert [(p.ref, p.value) for p in b.footprints] == [("J1", "RFOUT"), ("J2", "PORT")]
    assert b.footprints[0].uuid.endswith("000001")
    assert b.tracks[0].uuid.endswith("000003")
    assert b.tracks[1].uuid.endswith("000004")
    assert b.vias[0].uuid.endswith("000005")
    assert all(t.net == "RF" for t in b.tracks)
    assert b.vias[0].net == "GND"
    assert all(p.net == "RF" for f in b.footprints for p in f.pads)
    assert [f.net for f in b.fills] == ["GND", "GND", ""]


def test_kicad10_layer_order_and_real_stackup():
    b = Board(FX)
    assert b.copper_layers == ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    assert not b.stack_assumed
    assert b.between("F.Cu", "In1.Cu") == pytest.approx((0.254, 3.66, 0.0037))
    assert b.layer("B.Cu").z0 == 0
    assert b.layer("F.Cu").z1 == pytest.approx(1.55448)
    assert list(geom.via_layers(b, b.vias[0])) == b.copper_layers


def test_kicad10_polygon_arcs_and_keepouts():
    b = Board(FX)
    assert b.unfilled_zones == 0
    cu = geom.copper(b)
    assert all(cu[layer] for layer in b.copper_layers)
    assert cu["In1.Cu"]["GND"].contains(Point(19, 10))
    assert not cu["In2.Cu"]["GND"].contains(Point(19, 10))
    assert geom.track_length(b.tracks[1]) == pytest.approx(3.14159, abs=0.01)
    assert geom.outline(b).area == 440


def test_kicad10_absolute_pad_rotation_and_matching_padstack():
    b = Board(FX)
    p = b.footprints[0].pads[0]
    assert geom.pad_polygon(b.footprints[0], p).bounds == pytest.approx((4.5, 3, 5.5, 5))
    # Imported front/inner/back overrides equal the base shape, as on LMX2820 J13.2.
    assert b.footprints[1].pads[0].layers == tuple(b.copper_layers)
    cu = geom.copper(b, nets=["RF"])
    assert cu["In1.Cu"]["RF"].area == pytest.approx(cu["B.Cu"]["RF"].area)


def test_copper_outline_font_cache_preserves_absolute_coords_and_holes():
    b = Board(FX)
    glyph = geom.copper(b)["F.Cu"][""]
    assert glyph.area == pytest.approx(3)
    assert glyph.bounds == (11, 11, 13, 13)
    assert glyph.contains(Point(11.25, 12))
    assert not glyph.contains(Point(12, 12))


def test_net_forms_remain_backward_compatible(tmp_path):
    path = tmp_path / "nets.kicad_pcb"
    for token, table in [('(net "RF")', ''), ('(net 2 "RF")', ''), ('(net 2)', '(net 2 "RF")')]:
        text = FX.read_text().replace('(net "RF")', token)
        path.write_text(text.replace('(general', table + '\n(general', 1), encoding="utf-8")
        b = Board(path)
        assert b.tracks[0].net == b.footprints[0].pads[0].net == "RF"


