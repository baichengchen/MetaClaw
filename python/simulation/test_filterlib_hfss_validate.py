"""No-launch unit tests for filterlib.hfss_validate.

Covers geometry YAML validation, port-rectangle/airbox arithmetic, and CLI
argument parsing. AEDT is never imported or launched: validate_geometry must
reject bad geometry BEFORE PyAEDT is touched, which is asserted by
monkeypatching the import hook to explode.
"""

from __future__ import annotations

import copy
import json

import pytest
from metaclaw_core import yaml_io

from simulation.filterlib import hfss_validate as hv


def make_throughline() -> dict:
    """40 x 10 mm RO4350B board with a 1.1 mm through trace, ports west/east."""
    return {
        "schema": "metaclaw.filter-geometry/1.0",
        "units": "mm",
        "substrate": {
            "name": "RO4350B",
            "er": 3.66,
            "h_mm": 0.508,
            "tand": 0.0037,
            "metal_thickness_um": 35,
        },
        "board": {"w_mm": 40.0, "l_mm": 10.0},
        "shapes": [
            {
                "id": "through_trace",
                "type": "polygon",
                "layer": "top",
                "points_mm": [[0.0, 4.45], [40.0, 4.45], [40.0, 5.55], [0.0, 5.55]],
            }
        ],
        "ports": [
            {"id": "P1", "edge": "west", "x_mm": 0.0, "y_mm": 5.0, "width_mm": 1.1},
            {"id": "P2", "edge": "east", "x_mm": 40.0, "y_mm": 5.0, "width_mm": 1.1},
        ],
        "meta": {"notes": "50-ohm through line smoke geometry"},
    }


# ---------------------------------------------------------------------------
# Geometry validation
# ---------------------------------------------------------------------------

def test_valid_throughline_passes() -> None:
    geom = hv.validate_geometry_dict(make_throughline())
    assert geom["substrate"]["name"] == "RO4350B"


def test_rejects_non_object_geometry() -> None:
    with pytest.raises(ValueError, match="YAML mapping"):
        hv.validate_geometry_dict(["not", "a", "dict"])


def test_rejects_wrong_schema() -> None:
    geom = make_throughline()
    geom["schema"] = "metaclaw.filter-geometry/2.0"
    with pytest.raises(ValueError, match="schema"):
        hv.validate_geometry_dict(geom)


def test_rejects_wrong_units() -> None:
    geom = make_throughline()
    geom["units"] = "mil"
    with pytest.raises(ValueError, match="units"):
        hv.validate_geometry_dict(geom)


def test_rejects_missing_substrate() -> None:
    geom = make_throughline()
    del geom["substrate"]
    with pytest.raises(ValueError, match="substrate"):
        hv.validate_geometry_dict(geom)


@pytest.mark.parametrize("er", [0.5, 1.0, 250.0, "3.66", None])
def test_rejects_bad_permittivity(er) -> None:
    geom = make_throughline()
    geom["substrate"]["er"] = er
    with pytest.raises(ValueError, match="er"):
        hv.validate_geometry_dict(geom)


def test_rejects_nonpositive_substrate_height() -> None:
    geom = make_throughline()
    geom["substrate"]["h_mm"] = 0.0
    with pytest.raises(ValueError, match="h_mm"):
        hv.validate_geometry_dict(geom)


def test_rejects_negative_loss_tangent() -> None:
    geom = make_throughline()
    geom["substrate"]["tand"] = -0.001
    with pytest.raises(ValueError, match="tand"):
        hv.validate_geometry_dict(geom)


def test_rejects_nonpositive_board_dimension() -> None:
    geom = make_throughline()
    geom["board"]["l_mm"] = -10.0
    with pytest.raises(ValueError, match="l_mm"):
        hv.validate_geometry_dict(geom)


def test_rejects_empty_shapes() -> None:
    geom = make_throughline()
    geom["shapes"] = []
    with pytest.raises(ValueError, match="shapes"):
        hv.validate_geometry_dict(geom)


def test_rejects_polygon_with_too_few_points() -> None:
    geom = make_throughline()
    geom["shapes"][0]["points_mm"] = [[0.0, 4.45], [40.0, 4.45]]
    with pytest.raises(ValueError, match="3 points"):
        hv.validate_geometry_dict(geom)


def test_rejects_non_top_layer_shape() -> None:
    geom = make_throughline()
    geom["shapes"][0]["layer"] = "bottom"
    with pytest.raises(ValueError, match="layer"):
        hv.validate_geometry_dict(geom)


def test_rejects_point_outside_board() -> None:
    geom = make_throughline()
    geom["shapes"][0]["points_mm"][1] = [41.5, 4.45]
    with pytest.raises(ValueError, match="outside the board"):
        hv.validate_geometry_dict(geom)


def test_rejects_zero_area_polygon() -> None:
    geom = make_throughline()
    geom["shapes"][0]["points_mm"] = [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
    with pytest.raises(ValueError, match="zero area"):
        hv.validate_geometry_dict(geom)


def test_rejects_duplicate_shape_ids() -> None:
    geom = make_throughline()
    geom["shapes"].append(copy.deepcopy(geom["shapes"][0]))
    with pytest.raises(ValueError, match="duplicate shape id"):
        hv.validate_geometry_dict(geom)


def test_requires_exactly_two_ports() -> None:
    geom = make_throughline()
    geom["ports"] = geom["ports"][:1]
    with pytest.raises(ValueError, match="exactly 2 ports"):
        hv.validate_geometry_dict(geom)


def test_rejects_unknown_port_edge() -> None:
    geom = make_throughline()
    geom["ports"][0]["edge"] = "up"
    with pytest.raises(ValueError, match="edge"):
        hv.validate_geometry_dict(geom)


def test_rejects_port_coordinate_off_named_edge() -> None:
    geom = make_throughline()
    geom["ports"][0]["x_mm"] = 1.0  # west edge requires x == 0
    with pytest.raises(ValueError, match="requires x_mm == 0"):
        hv.validate_geometry_dict(geom)


def test_rejects_port_strip_beyond_board() -> None:
    geom = make_throughline()
    geom["ports"][0]["y_mm"] = 9.8  # 9.8 + 0.55 > 10.0
    # keep the trace touching the port so only the overhang trips
    geom["shapes"][0]["points_mm"] = [[0.0, 9.0], [40.0, 9.0], [40.0, 10.0], [0.0, 10.0]]
    geom["ports"][1]["y_mm"] = 9.5
    with pytest.raises(ValueError, match="beyond the board edge"):
        hv.validate_geometry_dict(geom)


def test_rejects_port_not_touching_any_shape() -> None:
    geom = make_throughline()
    # trace pulled back from the west edge: port P1 no longer touches metal
    geom["shapes"][0]["points_mm"] = [[2.0, 4.45], [40.0, 4.45], [40.0, 5.55], [2.0, 5.55]]
    with pytest.raises(ValueError, match="touch the board edge"):
        hv.validate_geometry_dict(geom)


def test_load_geometry_missing_file(tmp_path) -> None:
    with pytest.raises(ValueError, match="not found"):
        hv.load_geometry(tmp_path / "nope.json")


def test_load_geometry_invalid_json(tmp_path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid YAML"):
        hv.load_geometry(bad)


@pytest.mark.parametrize("format", ["yaml", "json"])
def test_load_geometry_roundtrip(tmp_path, format) -> None:
    path = tmp_path / f"throughline.{format}"
    codec = yaml_io if format == "yaml" else json
    path.write_text(codec.dumps(make_throughline()), encoding="utf-8")
    geom = hv.load_geometry(path)
    assert geom["board"]["w_mm"] == 40.0


# ---------------------------------------------------------------------------
# Port rectangle arithmetic
# ---------------------------------------------------------------------------

BOARD = {"w_mm": 40.0, "l_mm": 10.0}
H_MM = 0.508


def test_port_sheet_west() -> None:
    spec = hv.port_sheet_spec(
        {"id": "P1", "edge": "west", "x_mm": 0.0, "y_mm": 5.0, "width_mm": 1.1}, BOARD, H_MM
    )
    assert spec["orientation"] == "YZ"
    assert spec["origin"] == pytest.approx([0.0, 5.0 - 0.55, 0.0])
    assert spec["sizes"] == pytest.approx([1.1, H_MM])
    assert spec["integration_line"][0] == pytest.approx([0.0, 5.0, 0.0])
    assert spec["integration_line"][1] == pytest.approx([0.0, 5.0, H_MM])


def test_port_sheet_east() -> None:
    spec = hv.port_sheet_spec(
        {"id": "P2", "edge": "east", "x_mm": 40.0, "y_mm": 5.0, "width_mm": 1.1}, BOARD, H_MM
    )
    assert spec["orientation"] == "YZ"
    assert spec["origin"] == pytest.approx([40.0, 4.45, 0.0])
    assert spec["sizes"] == pytest.approx([1.1, H_MM])
    assert spec["integration_line"][0][0] == pytest.approx(40.0)


def test_port_sheet_south() -> None:
    spec = hv.port_sheet_spec(
        {"id": "P1", "edge": "south", "x_mm": 20.0, "y_mm": 0.0, "width_mm": 2.0}, BOARD, H_MM
    )
    assert spec["orientation"] == "ZX"
    assert spec["origin"] == pytest.approx([19.0, 0.0, 0.0])
    # AEDT cyclic convention for orientation "Y": sizes = [z_size, x_size]
    assert spec["sizes"] == pytest.approx([H_MM, 2.0])
    assert spec["integration_line"][0] == pytest.approx([20.0, 0.0, 0.0])
    assert spec["integration_line"][1] == pytest.approx([20.0, 0.0, H_MM])


def test_port_sheet_north() -> None:
    spec = hv.port_sheet_spec(
        {"id": "P2", "edge": "north", "x_mm": 20.0, "y_mm": 10.0, "width_mm": 2.0}, BOARD, H_MM
    )
    assert spec["orientation"] == "ZX"
    assert spec["origin"] == pytest.approx([19.0, 10.0, 0.0])
    assert spec["sizes"] == pytest.approx([H_MM, 2.0])


def test_port_integration_line_is_vertical_ground_to_trace() -> None:
    for edge, x, y in (("west", 0.0, 5.0), ("east", 40.0, 5.0),
                       ("south", 12.0, 0.0), ("north", 12.0, 10.0)):
        spec = hv.port_sheet_spec(
            {"id": "P", "edge": edge, "x_mm": x, "y_mm": y, "width_mm": 1.0}, BOARD, H_MM
        )
        start, end = spec["integration_line"]
        assert start[:2] == end[:2]  # purely vertical
        assert start[2] == 0.0 and end[2] == pytest.approx(H_MM)


def test_port_sheet_names_are_sanitized() -> None:
    spec = hv.port_sheet_spec(
        {"id": "P 1-in", "edge": "west", "x_mm": 0.0, "y_mm": 5.0, "width_mm": 1.0}, BOARD, H_MM
    )
    assert spec["port_name"] == "P_1_in"


# ---------------------------------------------------------------------------
# Airbox arithmetic
# ---------------------------------------------------------------------------

def test_airbox_gives_lambda_over_8_above_board_at_fstart() -> None:
    air = hv.airbox_spec(BOARD, H_MM, 1e9)
    lambda_mm = hv.C0_MM_PER_S / 1e9
    assert air["above_mm"] >= lambda_mm / 8.0 - 1e-9
    # z extent covers substrate + margins
    z_top = air["origin"][2] + air["sizes"][2]
    assert z_top == pytest.approx(H_MM + air["above_mm"])


def test_airbox_overhangs_port_edges_in_x() -> None:
    # Ports must be interior lumped ports: a flush default-PerfE outer wall
    # shorts trace to ground (observed in the live smoke run).
    air = hv.airbox_spec(BOARD, H_MM, 1e9)
    assert air["origin"][0] < 0.0
    assert air["origin"][0] + air["sizes"][0] > BOARD["w_mm"]


def test_airbox_encloses_board_in_y() -> None:
    air = hv.airbox_spec(BOARD, H_MM, 2.44e9)
    assert air["origin"][1] < 0.0
    assert air["origin"][1] + air["sizes"][1] > BOARD["l_mm"]


def test_airbox_rejects_nonpositive_fstart() -> None:
    with pytest.raises(ValueError, match="fstart"):
        hv.airbox_spec(BOARD, H_MM, 0.0)


# ---------------------------------------------------------------------------
# CLI parsing and pre-launch validation ordering
# ---------------------------------------------------------------------------

def test_parse_args_full() -> None:
    args = hv.parse_args(
        [
            "--geometry", "g.json",
            "--fstart", "1.8e9",
            "--fstop", "3.2e9",
            "--npts", "201",
            "--out", "x.s2p",
            "--version", "2024.2",
        ]
    )
    assert args.geometry == "g.json"
    assert args.fstart == pytest.approx(1.8e9)
    assert args.fstop == pytest.approx(3.2e9)
    assert args.npts == 201
    assert args.out == "x.s2p"
    assert args.version == "2024.2"
    assert args.graphical is False


def test_parse_args_defaults() -> None:
    args = hv.parse_args(["--geometry", "g.json", "--fstart", "1e9", "--fstop", "4e9"])
    assert args.npts == 401
    assert args.out is None
    assert args.project_dir is None
    assert args.cores == 4


def test_parse_args_requires_geometry_and_frequencies() -> None:
    with pytest.raises(SystemExit):
        hv.parse_args(["--fstart", "1e9", "--fstop", "4e9"])
    with pytest.raises(SystemExit):
        hv.parse_args(["--geometry", "g.json"])


def test_validate_geometry_rejects_bad_frequencies_before_aedt(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(hv, "_import_pyaedt", _explode)
    path = tmp_path / "g.json"
    path.write_text(json.dumps(make_throughline()), encoding="utf-8")
    with pytest.raises(ValueError, match="fstart_hz"):
        hv.validate_geometry(path, 4e9, 1e9)
    with pytest.raises(ValueError, match="npts"):
        hv.validate_geometry(path, 1e9, 4e9, npts=1)


def test_validate_geometry_rejects_bad_geometry_before_aedt(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(hv, "_import_pyaedt", _explode)
    geom = make_throughline()
    geom["ports"] = geom["ports"][:1]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(geom), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly 2 ports"):
        hv.validate_geometry(path, 1e9, 4e9, project_dir=tmp_path / "proj")


def test_main_returns_2_for_input_errors(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(hv, "_import_pyaedt", _explode)
    missing = tmp_path / "missing.json"
    rc = hv.main(["--geometry", str(missing), "--fstart", "1e9", "--fstop", "4e9",
                  "--project-dir", str(tmp_path / "proj")])
    assert rc == 2


def _explode():
    raise AssertionError("PyAEDT must not be imported for invalid inputs")
