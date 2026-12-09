"""Component and via descriptions retain source identities and board positions."""
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="Board library tests require numpy")
pytest.importorskip("shapely", reason="Board library tests require shapely; managed locks are deferred to WP9")

from metaclaw_board.board import Board
from metaclaw_board.objects import components, vias

FIXTURES = Path(__file__).parent / "fixtures"


def test_kicad10_objects_include_absolute_pad_geometry_and_full_via_span():
    board = Board(FIXTURES / "fx_kicad10.kicad_pcb")
    rows = components(board)
    assert len(rows) == 2
    first = rows[0]
    assert first["reference"] == "J1"
    assert first["value"] == "RFOUT"
    assert first["footprint_name"] == "kit:PORT"
    assert first["layer"] == "F.Cu"
    assert first["position"] == [5, 5]
    assert first["rotation"] == 90
    assert first["id"].endswith("000001")
    assert first["bbox"] == pytest.approx([4.5, 3, 5.5, 5])
    assert first["outline"].startswith("M")
    assert first["pads"][0] == {
        "number": "1", "net": "RF", "layers": ["F.Cu"], "position": [5, 4],
        "rotation": 90, "size": [2, 1], "drill": 0, "kind": "smd", "shape": "rect"}
    assert first["two_pad_nets"] is None
    assert rows[1]["pads"][0]["layers"] == board.copper_layers
    assert rows[1]["layer"] == "B.Cu"
    assert vias(board) == [{"id": "00000000-0000-0000-0000-000000000005",
                            "position": [10, 10], "drill": 0.4, "pad_size": 1,
                            "layers": ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], "net": "GND"}]


def test_two_pad_component_keeps_each_net_and_outline_only_footprints():
    board = Board(FIXTURES / "fx_two_pad.kicad_pcb")
    rows = components(board)
    assert [row["reference"] for row in rows] == ["R1", "H1", "H2"]
    first = rows[0]
    assert first["two_pad_nets"] == ["RF_IN", "RF_OUT"]
    assert [pad["net"] for pad in first["pads"]] == ["RF_IN", "RF_OUT"]
    assert first["pads"][0]["position"] == pytest.approx([10, 10.8])
    assert first["pads"][1]["position"] == pytest.approx([10, 9.2])
    assert first["bbox"] == pytest.approx([9.375, 8.75, 10.625, 11.25])
    assert rows[1]["pads"] == []
    assert rows[1]["two_pad_nets"] is None
    # Polygonal circle/stroke tessellation is within 0.02 micrometres here.
    assert rows[1]["bbox"] == pytest.approx([18.95, 8.95, 21.05, 11.05], abs=2e-5)
    assert rows[1]["outline"]
    assert rows[2]["bbox"] == [25, 10, 25, 10]
    assert rows[2]["outline"] == ""
    assert len({row["id"] for row in rows}) == 3
    assert vias(board)[0]["net"] == "GND"
    assert vias(board)[0]["layers"] == ["F.Cu", "B.Cu"]


def test_static_two_pad_fixture_is_byte_stable():
    path = FIXTURES / "fx_two_pad.kicad_pcb"
    first = path.read_bytes()
    assert first == path.read_bytes()
    assert b"\r" not in first
    assert first.endswith(b"\n")
    assert components(Board(path)) == components(Board(path))
    assert vias(Board(path)) == vias(Board(path))
