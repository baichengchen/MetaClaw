"""Tests for filterlib.export — Touchstone round-trip through the repo
parser, SVG well-formedness, minimal-DXF structure and geometry JSON."""

from __future__ import annotations

from metaclaw_core import yaml_io
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from filterlib import export as ex
from touchstone_utils import parse_touchstone


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def sample_sparams():
    rng = np.random.default_rng(20260815)
    f_hz = np.linspace(1.8e9, 3.2e9, 31)
    n = f_hz.size

    def cplx(scale):
        return scale * (rng.uniform(-1, 1, n) + 1j * rng.uniform(-1, 1, n))

    return f_hz, {"S11": cplx(0.6), "S21": cplx(0.6), "S22": cplx(0.6)}


@pytest.fixture()
def sample_geom():
    # tiny hand-made geometry in the pinned schema
    return {
        "schema": "metaclaw.filter-geometry/1.0",
        "units": "mm",
        "substrate": {"name": "RO4350B", "er": 3.66, "h_mm": 0.508,
                      "tand": 0.0037, "metal_thickness_um": 35},
        "board": {"w_mm": 20.0, "l_mm": 15.0},
        "shapes": [
            {"id": "res1", "type": "polygon", "layer": "top",
             "points_mm": [[5.0, 5.0], [12.0, 5.0], [12.0, 10.0], [5.0, 10.0]]},
            {"id": "feed_in", "type": "polygon", "layer": "top",
             "points_mm": [[0.0, 7.0], [5.0, 7.0], [5.0, 8.1], [0.0, 8.1]]},
        ],
        "ports": [
            {"id": "P1", "edge": "west", "x_mm": 0.0, "y_mm": 7.55,
             "width_mm": 1.1},
        ],
        "meta": {"f0_hz": 2.44e9, "bw_hz": 2.0e8, "notes": "unit-test geometry"},
    }


# ---------------------------------------------------------------------------
# Touchstone
# ---------------------------------------------------------------------------

def test_touchstone_round_trip_through_repo_parser(tmp_path, sample_sparams):
    f_hz, S = sample_sparams
    path = tmp_path / "unit.s2p"
    ex.write_touchstone(str(path), f_hz, S, z0=50.0)

    parsed = parse_touchstone(str(path))
    assert parsed["n_ports"] == 2
    assert parsed["option_line_seen"] is True
    assert parsed["parse_errors"] == []
    assert parsed["z0"] == 50.0
    assert parsed["format"] == "RI"
    assert parsed["n_points"] == f_hz.size

    for idx in range(f_hz.size):
        assert parsed["freq_hz"][idx] == pytest.approx(f_hz[idx], rel=1e-12)
        mat = parsed["S_matrices"][idx]  # [[S11, S12], [S21, S22]] as [re, im]
        expected = {
            (0, 0): S["S11"][idx],
            (0, 1): S["S21"][idx],  # reciprocal: S12 = S21
            (1, 0): S["S21"][idx],
            (1, 1): S["S22"][idx],
        }
        for (r, c), val in expected.items():
            assert mat[r][c][0] == pytest.approx(val.real, abs=1e-9)
            assert mat[r][c][1] == pytest.approx(val.imag, abs=1e-9)


def test_touchstone_header_dialect(tmp_path, sample_sparams):
    f_hz, S = sample_sparams
    path = tmp_path / "hdr.s2p"
    ex.write_touchstone(str(path), f_hz, S, z0=75.0)
    text = path.read_text()
    assert "# HZ S RI R 75" in text
    data_lines = [ln for ln in text.splitlines()
                  if ln.strip() and not ln.startswith(("!", "#"))]
    assert len(data_lines) == f_hz.size
    assert all(len(ln.split()) == 9 for ln in data_lines)


def test_touchstone_length_mismatch_rejected(tmp_path, sample_sparams):
    f_hz, S = sample_sparams
    bad = dict(S)
    bad["S21"] = S["S21"][:-2]
    with pytest.raises(ValueError):
        ex.write_touchstone(str(tmp_path / "bad.s2p"), f_hz, bad)


# ---------------------------------------------------------------------------
# SVG
# ---------------------------------------------------------------------------

def test_geometry_svg_is_wellformed_and_sized_to_board(sample_geom):
    svg = ex.geometry_svg(sample_geom, annotate=True)
    root = ET.fromstring(svg)  # raises on malformed XML
    assert root.tag.endswith("svg")
    assert root.attrib["width"] == "20.0000mm"
    assert root.attrib["height"] == "15.0000mm"
    assert root.attrib["viewBox"].split() == ["0", "0", "20.0000", "15.0000"]
    polys = [el for el in root.iter() if el.tag.endswith("polygon")]
    assert len(polys) == len(sample_geom["shapes"])


def test_geometry_svg_annotation_labels(sample_geom):
    svg = ex.geometry_svg(sample_geom, annotate=True)
    root = ET.fromstring(svg)
    texts = [el.text for el in root.iter() if el.tag.endswith("text")]
    joined = " ".join(t for t in texts if t)
    assert "20.00 mm" in joined  # board width dim label
    assert "15.00 mm" in joined  # board length dim label
    assert "res1" in joined
    assert "P1" in joined

    plain = ex.geometry_svg(sample_geom, annotate=False)
    root_plain = ET.fromstring(plain)
    plain_texts = [el for el in root_plain.iter() if el.tag.endswith("text")]
    assert len(plain_texts) < len(
        [el for el in root.iter() if el.tag.endswith("text")]
    )


def test_geometry_svg_from_full_design():
    from filterlib import realization as rz

    M = np.zeros((6, 6))
    for i, j, v in [(0, 1, 1.02), (1, 2, 0.91), (2, 3, 0.70),
                    (3, 4, 0.91), (1, 4, -0.15), (4, 5, 1.02)]:
        M[i, j] = M[j, i] = v
    geom = rz.design_open_loop_filter(
        {"f0_hz": 2.44e9, "bw_hz": 2.0e8}, M
    )
    svg = ex.geometry_svg(geom, annotate=True)
    root = ET.fromstring(svg)
    polys = [el for el in root.iter() if el.tag.endswith("polygon")]
    assert len(polys) == len(geom["shapes"]) >= 6


# ---------------------------------------------------------------------------
# DXF
# ---------------------------------------------------------------------------

def test_write_dxf_minimal_structure(tmp_path, sample_geom):
    path = tmp_path / "geom.dxf"
    ex.write_dxf(str(path), sample_geom)
    text = path.read_text()
    lines = text.splitlines()

    # section skeleton
    assert "SECTION" in lines and "ENDSEC" in lines
    assert "HEADER" in lines and "ENTITIES" in lines
    assert lines[-1] == "EOF"
    assert "$ACADVER" in lines and "AC1015" in lines

    # one LWPOLYLINE per shape plus the board outline
    n_poly = sum(1 for ln in lines if ln == "LWPOLYLINE")
    assert n_poly == len(sample_geom["shapes"]) + 1

    # group-code pairing: each LWPOLYLINE is followed by layer (8) and
    # vertex-count (90) tags
    for idx, ln in enumerate(lines):
        if ln == "LWPOLYLINE":
            assert lines[idx - 1] == "0"
            assert lines[idx + 1] == "8"
            assert lines[idx + 3] == "90"

    # vertex counts match the polygons
    board_plus_shapes = [4] + [len(s["points_mm"]) for s in sample_geom["shapes"]]
    counts = [int(lines[idx + 4]) for idx, ln in enumerate(lines)
              if ln == "LWPOLYLINE"]
    assert counts == board_plus_shapes


def test_dxf_contains_coordinates(tmp_path, sample_geom):
    path = tmp_path / "geom2.dxf"
    ex.write_dxf(str(path), sample_geom)
    text = path.read_text()
    # a known vertex of res1
    assert "12.000000" in text
    assert "10.000000" in text


# ---------------------------------------------------------------------------
# Geometry JSON
# ---------------------------------------------------------------------------

def test_write_geometry_yaml_round_trip(tmp_path, sample_geom):
    path = tmp_path / "geom.yaml"
    ex.write_geometry_yaml(str(path), sample_geom)
    with open(path, "r", encoding="utf-8") as fh:
        back = yaml_io.loads(fh.read())
    assert back == sample_geom


def test_full_design_output_is_json_serializable(tmp_path):
    from filterlib import realization as rz

    M = np.zeros((6, 6))
    for i, j, v in [(0, 1, 1.02), (1, 2, 0.91), (2, 3, 0.70),
                    (3, 4, 0.91), (1, 4, -0.15), (4, 5, 1.02)]:
        M[i, j] = M[j, i] = v
    geom = rz.design_open_loop_filter({"f0_hz": 2.44e9, "bw_hz": 2.0e8}, M)
    path = tmp_path / "design.yaml"
    ex.write_geometry_yaml(str(path), geom)
    with open(path, "r", encoding="utf-8") as fh:
        back = yaml_io.loads(fh.read())
    assert back["schema"] == "metaclaw.filter-geometry/1.0"
    assert back["couplings"]["gaps_mm"] == geom["couplings"]["gaps_mm"]
    assert back["design_log"] == geom["design_log"]
