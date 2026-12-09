"""Radome STEP/3MF export on small synthetic caps; needs OpenCASCADE (OCP) and numpy."""
import json
import math
import zipfile

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("OCP")

from metaclaw_core.geometry import radome  # noqa: E402


def small_spec(levels=None):
    """R = 50 mm, 1 mm cells, 40 mm footprint: 30 rings (the last reaches the corner)."""
    levels = levels or [((r * 7) % 9) for r in range(30)]
    return radome.RadomeSpec(
        design_id="test-cap", revision_utc="2026-11-13T18:01:35.296Z", profile="coupling_compensated",
        radius_mm=50.0, arc_mm=1.0, half_mm=20.0, levels=tuple(levels),
        thickness_mm=tuple(0.4 + 0.5 * v for v in levels),
        material={"name": "PLA", "epsilon_r": 2.57, "loss_tangent": 0.015}, frequency_hz=60e9)


def volume(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props, 1e-9, False, False)
    return props.Mass()


def test_bands_merge_equal_rings_and_reach_past_the_corner():
    spec = small_spec([2, 2, 3, 3, 3, 1] + [1] * 24)
    runs = radome.bands(spec)
    assert [round(t, 9) for _, _, t in runs] == [1.4, 1.9, 0.9]
    assert runs[0][0] == 0.0 and runs[1][0] == spec.boundary(2) and runs[2][0] == spec.boundary(5)
    assert runs[-1][1] > spec.corner_theta > runs[-1][0]


def test_design_volume_is_the_column_volume_over_the_footprint_solid_angle():
    # Uniform thickness: V = ((R + t)^3 - R^3) / 3 x the footprint's solid angle, and that solid
    # angle (inner area / R^2) checked against a height-field integral of the inner sphere.
    spec = small_spec([3] * 30)
    x, w = np.polynomial.legendre.leggauss(200)
    xs, ws = 20.0 * x, 20.0 * w
    rho2 = xs[:, None] ** 2 + xs[None, :] ** 2
    area = float(np.einsum("i,j,ij->", ws, ws, 50.0 / np.sqrt(50.0 ** 2 - rho2)))
    assert radome.inner_area(spec) == pytest.approx(area, rel=1e-9)
    assert radome.exact_volume_mm3(spec) == pytest.approx((51.9 ** 3 - 50.0 ** 3) / 3 * area / 50.0 ** 2, rel=1e-9)


@pytest.mark.parametrize("levels", [None, [3] * 30, [r % 9 for r in range(30)], [8] * 21 + [0] * 9])
def test_solid_matches_the_design_volume_and_every_probe(levels):
    spec = small_spec(levels)
    solid = radome.build_solid(spec)
    from OCP.BRepCheck import BRepCheck_Analyzer
    assert BRepCheck_Analyzer(solid).IsValid()
    assert volume(solid) == pytest.approx(radome.exact_volume_mm3(spec), rel=1e-8)
    probe = radome.probe_rays(solid, spec)
    assert probe["failure_count"] == 0, probe["failures"]
    assert probe["ring_middles"] == 30 and probe["ring_boundaries"] > 0
    assert probe["random_inside"] > 3900 and probe["random_outside"] > 0
    assert probe["max_abs_error_mm"] < 1e-9


def test_rim_columns_keep_their_full_thickness():
    # A ray whose inner-sphere point is just inside the footprint leaves at R + t even though its
    # outer point lies beyond the vertical plane x = h.
    spec = small_spec([8] * 30)
    solid = radome.build_solid(spec)
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    intersector = IntCurvesFace_ShapeIntersector()
    intersector.Load(solid, 1e-7)
    x, y = spec.half_mm - 0.01, 3.0
    direction = (x, y, math.sqrt(spec.radius_mm ** 2 - x * x - y * y))
    intersector.Perform(gp_Lin(gp_Pnt(0, 0, 0), gp_Dir(*direction)), 0.0, 200.0)
    hits = sorted(intersector.WParameter(i) for i in range(1, intersector.NbPnt() + 1))
    outer = spec.radius_mm + spec.thickness_mm[0]
    assert hits == pytest.approx([spec.radius_mm, outer], abs=1e-9)
    assert outer * x / spec.radius_mm > spec.half_mm  # beyond a vertical rim


def test_export_writes_checked_step_and_3mf(tmp_path):
    spec = small_spec()
    manifest = radome.export(spec, tmp_path, "cap", deflection_mm=0.01)
    step, mesh = manifest["step"], manifest["three_mf"]
    assert step["valid"] and step["solids"] == 1
    assert abs(step["volume_relative_deviation"]) < radome.VOLUME_TOLERANCE
    assert step["ray_probe"]["failure_count"] == 0 and step["ray_probe"]["ring_middles"] == 30
    assert mesh["closed_and_oriented"] and mesh["outward"] and mesh["euler_characteristic"] == 2
    assert mesh["max_vertex_surface_residual_mm"] < radome.VERTEX_TOLERANCE_MM
    assert mesh["vertices_outside_footprint"] == 0
    assert abs(mesh["volume_mm3"] - manifest["design_volume_mm3"]) <= mesh["volume_bound_mm3"]
    assert mesh["bounds_mm"]["min"][2] == 0.0
    assert mesh["design_frame_bounds_mm"]["min"][2] == pytest.approx(-mesh["z_shift_mm"])
    written = mesh["written_file_check"]
    assert written["closed_and_oriented"] and written["vertices_outside_footprint"] == 0
    assert manifest["frame"]["rim"].startswith("radial")
    assert "PRODUCT('cap'" in (tmp_path / "cap.step").read_text(encoding="ascii", errors="replace")
    with zipfile.ZipFile(tmp_path / "cap.3mf") as package:
        assert package.namelist() == ["[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"]
        model = package.read("3D/3dmodel.model").decode()
    assert 'unit="millimeter"' in model and model.count("<triangle ") == mesh["triangles"]
    record = json.loads((tmp_path / "cap.cad.json").read_text())
    assert record["schema"] == radome.SCHEMA and "sha256" not in json.dumps(record)


def test_mesh_check_detects_a_flipped_triangle_and_bounds_each_surface():
    spec = small_spec()
    shape = radome.build_solid(spec)
    points, triangles, _ = radome.tessellate(shape, 0.02)
    clean = radome.check_mesh(points, triangles, spec)
    assert clean["closed_and_oriented"] and clean["vertices_outside_footprint"] == 0
    flipped = triangles.copy()
    flipped[0] = flipped[0][[0, 2, 1]]
    assert not radome.check_mesh(points, flipped, spec)["closed_and_oriented"]
    # A vertex moved along its ray beyond its column, or off the rim, is caught.
    moved = points.copy()
    moved[0] *= (np.linalg.norm(moved[0]) + 0.5) / np.linalg.norm(moved[0])
    assert radome.check_mesh(moved, triangles, spec)["max_vertex_surface_residual_mm"] > 0.1
    outside = points.copy()
    outside[0] = [spec.half_mm * 1.2, 0.0, math.sqrt(spec.radius_mm ** 2 - (spec.half_mm * 1.2) ** 2) + 0.1]
    assert radome.check_mesh(outside, triangles, spec)["vertices_outside_footprint"] >= 1


def test_vertex_residual_detects_a_wrong_thickness():
    spec = small_spec()
    shape = radome.build_solid(spec)
    points, triangles, _ = radome.tessellate(shape, 0.05)
    wrong = small_spec([v + 1 if r == 3 else v for r, v in enumerate(spec.levels)])
    assert radome.check_mesh(points, triangles, wrong)["max_vertex_surface_residual_mm"] > 0.1


def test_design_reader_refuses_off_axis_targets_and_bad_levels(tmp_path):
    design = {
        "schema": radome.DESIGN_SCHEMA, "id": "d", "revision_utc": "2026-11-13T18:01:35Z", "frequency_Hz": 6e10,
        "cell_arc_m": 0.001, "cap_radius_m": 0.05, "footprint_cells": [40, 40],
        "source_m": [0, 0, 0], "target_m": [0, 0, 3000], "material": {"name": "PLA"},
        "realization": {"min_thickness_m": 0.0004, "max_thickness_m": 0.009, "thickness_step_m": 0.0001},
        "tessellation": {"rule": "polar-rings-square-footprint/1", "ring_count": 3},
        "unit_cell_library": {"level_count": 87},
        "rings": {"compensated": {"levels": [1, 2, 3]}, "focal": {"levels": [0, 0, 0]}}}
    path = tmp_path / "design.json"
    path.write_text(json.dumps(design))
    assert radome.spec_from_design(path).thickness_mm == pytest.approx((0.5, 0.6, 0.7))
    for change in ({"target_m": [10, 0, 3000]}, {"rings": {"compensated": {"levels": [1, 2, 87]}}},
                   {"rings": {"compensated": {"levels": [1, 2]}}}, {"schema": "other"}):
        path.write_text(json.dumps({**design, **change}))
        with pytest.raises(radome.RadomeCadError):
            radome.spec_from_design(path)
