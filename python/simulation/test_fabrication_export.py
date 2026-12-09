"""Tests for fabrication_export.py — canonical IR → DXF/Gerber/STL."""

import json
import os
import struct
import tempfile
from pathlib import Path

import pytest

from fabrication_export import (
    export_dxf, export_gerber, export_stl, export_all,
    _extract_fab_geometry, Rectangle, Circle, FabLayer,
)

# ─── Test fixtures ───────────────────────────────────────────────────────────

RFLENS_CANONICAL = {
    "physics_domain": "rf",
    "unit_cell": {"width_mm": 24.0, "height_mm": 24.0},
    "layers": [
        {"name": "ground", "role": "metal", "material": "copper", "thickness_mm": 0.035},
        {"name": "lower_substrate", "role": "dielectric", "material": "F4B",
         "thickness_mm": 3.0, "eps_r": 2.65},
        {"name": "spacer", "role": "dielectric", "material": "FR4",
         "thickness_mm": 0.1, "eps_r": 4.2},
        {"name": "upper_substrate", "role": "dielectric", "material": "F4B",
         "thickness_mm": 3.0, "eps_r": 2.65},
        {"name": "patch", "role": "metal", "material": "copper", "thickness_mm": 0.035},
    ],
    "pattern": "patch",
    "pattern_params": {
        "patch_length_mm": 14.0,
        "patch_width_mm": 9.8,
        "slot_type": "C_shaped",
        "slot_size_mm": 4.0,
        "via_diameter_mm": 0.8,
    },
    "frequency": {"center_ghz": 5.5},
    "outputs": ["S11", "S21"],
    "design_flags": {"transmissive": True, "ground_plane": True, "is_unit_cell": True},
}

MILLIMIRROR_CANONICAL = {
    "physics_domain": "rf",
    "unit_cell": {"width_mm": 2.5, "height_mm": 2.5},
    "layers": [
        {"name": "ground", "role": "metal", "material": "copper", "thickness_mm": 0.015},
        {"name": "substrate", "role": "dielectric", "material": "PLA",
         "thickness_mm": 1.0, "eps_r": 2.55},
    ],
    "pattern": "none",
    "pattern_params": {},
    "frequency": {"center_ghz": 60},
    "outputs": ["S11"],
    "design_flags": {"transmissive": False, "ground_plane": True, "is_unit_cell": True},
}

CROSS_DIPOLE_CANONICAL = {
    "physics_domain": "rf",
    "unit_cell": {"width_mm": 5.0, "height_mm": 5.0},
    "layers": [
        {"name": "ground", "role": "metal", "material": "copper", "thickness_mm": 0.035},
        {"name": "substrate", "role": "dielectric", "material": "FR4",
         "thickness_mm": 1.6, "eps_r": 4.2},
        {"name": "top", "role": "metal", "material": "copper", "thickness_mm": 0.035},
    ],
    "pattern": "cross_dipole",
    "pattern_params": {"arm_width_mm": 0.5, "arm_length_mm": 2.0},
    "frequency": {"center_ghz": 28},
    "outputs": ["S11"],
    "design_flags": {"ground_plane": True},
}


# ─── Geometry extraction tests ───────────────────────────────────────────────

class TestGeometryExtraction:
    def test_rflens_geometry(self):
        geom = _extract_fab_geometry(RFLENS_CANONICAL)
        assert geom["cell_w"] == 24.0
        assert geom["cell_h"] == 24.0
        assert geom["pattern"] == "patch"
        assert geom["has_ground"] is True
        assert geom["via_diameter_mm"] == 0.8
        assert geom["transmissive"] is True
        assert len(geom["layer_stack"]) == 5
        assert geom["total_height_mm"] == pytest.approx(6.17, abs=0.01)

    def test_rflens_fab_layers(self):
        geom = _extract_fab_geometry(RFLENS_CANONICAL)
        layer_roles = [fl.role for fl in geom["fab_layers"]]
        assert "copper_bottom" in layer_roles
        assert "copper_top" in layer_roles
        assert "drill" in layer_roles
        assert "outline" in layer_roles

    def test_rflens_has_patch(self):
        geom = _extract_fab_geometry(RFLENS_CANONICAL)
        top = [fl for fl in geom["fab_layers"] if fl.role == "copper_top"][0]
        assert len(top.rectangles) >= 1
        patch = top.rectangles[0]
        assert patch.w == pytest.approx(9.8, abs=0.01)
        assert patch.h == pytest.approx(14.0, abs=0.01)

    def test_rflens_has_cslot(self):
        geom = _extract_fab_geometry(RFLENS_CANONICAL)
        top = [fl for fl in geom["fab_layers"] if fl.role == "copper_top"][0]
        assert len(top.cslots) == 1

    def test_rflens_has_via(self):
        geom = _extract_fab_geometry(RFLENS_CANONICAL)
        drill = [fl for fl in geom["fab_layers"] if fl.role == "drill"][0]
        assert len(drill.circles) >= 1
        assert drill.circles[0].r == pytest.approx(0.4, abs=0.01)

    def test_millimirror_no_via(self):
        geom = _extract_fab_geometry(MILLIMIRROR_CANONICAL)
        drill_layers = [fl for fl in geom["fab_layers"] if fl.role == "drill"]
        assert len(drill_layers) == 0

    def test_cross_dipole_arms(self):
        geom = _extract_fab_geometry(CROSS_DIPOLE_CANONICAL)
        top = [fl for fl in geom["fab_layers"] if fl.role == "copper_top"][0]
        assert len(top.rectangles) == 2  # horizontal + vertical arm


# ─── DXF export tests ────────────────────────────────────────────────────────

class TestDXFExport:
    def test_dxf_creates_file(self, tmp_path):
        out = str(tmp_path / "test.dxf")
        result = export_dxf(RFLENS_CANONICAL, out)
        assert os.path.isfile(result)
        content = open(result).read()
        assert "SECTION" in content
        assert "LINE" in content
        assert "EOF" in content

    def test_dxf_has_lines_and_circles(self, tmp_path):
        out = str(tmp_path / "test.dxf")
        export_dxf(RFLENS_CANONICAL, out)
        content = open(out).read()
        assert content.count("LINE") >= 8  # At least ground + patch
        assert content.count("CIRCLE") >= 1  # Via

    def test_dxf_layer_filter_top(self, tmp_path):
        out = str(tmp_path / "test_top.dxf")
        export_dxf(RFLENS_CANONICAL, out, layer_filter="top")
        content = open(out).read()
        assert "TOP_COPPER" in content
        assert "GROUND" not in content

    def test_dxf_layer_filter_bottom(self, tmp_path):
        out = str(tmp_path / "test_bot.dxf")
        export_dxf(RFLENS_CANONICAL, out, layer_filter="bottom")
        content = open(out).read()
        assert "GROUND" in content

    def test_dxf_millimirror_no_circle(self, tmp_path):
        out = str(tmp_path / "mm.dxf")
        export_dxf(MILLIMIRROR_CANONICAL, out)
        content = open(out).read()
        assert "CIRCLE" not in content


# ─── Gerber export tests ─────────────────────────────────────────────────────

class TestGerberExport:
    def test_gerber_creates_files(self, tmp_path):
        files = export_gerber(RFLENS_CANONICAL, str(tmp_path))
        assert len(files) >= 4  # top, bottom, drill, outline
        for f in files:
            assert os.path.isfile(f)

    def test_gerber_top_has_region(self, tmp_path):
        export_gerber(RFLENS_CANONICAL, str(tmp_path))
        content = open(tmp_path / "top_copper.gbr").read()
        assert "G36" in content  # Region fill start
        assert "G37" in content  # Region fill end
        assert "M02" in content  # End of file

    def test_gerber_drill_has_excellon(self, tmp_path):
        export_gerber(RFLENS_CANONICAL, str(tmp_path))
        content = open(tmp_path / "drill.drl").read()
        assert "M48" in content  # Header
        assert "METRIC" in content
        assert "M30" in content  # End
        assert "T01" in content  # Tool definition


# ─── STL export tests ────────────────────────────────────────────────────────

class TestSTLExport:
    def test_stl_creates_valid_binary(self, tmp_path):
        out = str(tmp_path / "test.stl")
        export_stl(RFLENS_CANONICAL, out)
        assert os.path.isfile(out)

        with open(out, 'rb') as f:
            header = f.read(80)
            n_tris = struct.unpack('<I', f.read(4))[0]
            expected_size = 84 + n_tris * 50
            actual_size = os.path.getsize(out)
            assert actual_size == expected_size

    def test_stl_has_triangles(self, tmp_path):
        out = str(tmp_path / "test.stl")
        export_stl(RFLENS_CANONICAL, out)
        with open(out, 'rb') as f:
            f.seek(80)
            n_tris = struct.unpack('<I', f.read(4))[0]
            assert n_tris > 0
            # Each dielectric layer = 12 tris, each metal layer with geometry
            assert n_tris >= 36  # At least 3 solid layers

    def test_stl_millimirror_smaller(self, tmp_path):
        out1 = str(tmp_path / "rl.stl")
        out2 = str(tmp_path / "mm.stl")
        export_stl(RFLENS_CANONICAL, out1)
        export_stl(MILLIMIRROR_CANONICAL, out2)
        # rflens has 5 layers + via, millimirror has 2 layers, no via
        assert os.path.getsize(out1) > os.path.getsize(out2)


# ─── export_all integration test ─────────────────────────────────────────────

class TestExportAll:
    def test_export_all_rflens(self, tmp_path):
        result = export_all(RFLENS_CANONICAL, str(tmp_path), "rflens_test")
        assert result["name"] == "rflens_test"
        assert "dxf_all" in result["files"]
        assert "dxf_top" in result["files"]
        assert "gerber" in result["files"]
        assert "stl" in result["files"]
        assert result["geometry"]["cell_w_mm"] == 24.0
        assert result["geometry"]["n_layers"] == 5
        assert result["geometry"]["has_vias"] is True

    def test_export_all_from_skill_file(self, tmp_path):
        # Write a minimal skill JSON
        skill = {
            "key": "test_skill",
            "canonical": MILLIMIRROR_CANONICAL,
        }
        skill_path = tmp_path / "test_skill.json"
        skill_path.write_text(json.dumps(skill))

        result = export_all(str(skill_path), str(tmp_path / "out"), "test_skill")
        assert result["geometry"]["pattern"] == "none"
        assert result["geometry"]["has_vias"] is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
