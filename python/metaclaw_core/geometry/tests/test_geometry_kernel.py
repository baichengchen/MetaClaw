"""USD BRep kernel through the service.  Skipped when no interpreter has `usd_brep`;
the STEP cases are skipped when the OpenCASCADE converters are not installed."""
import math
import os
from pathlib import Path

import pytest

from metaclaw_core import geometry as g
from metaclaw_core.geometry import harp_scene, voxel

pytestmark = pytest.mark.skipif(g.geometry_python() is None, reason="no interpreter with usd_brep")
TOOLS = Path(os.environ.get("METACLAW_USD_BREP_TOOLS") or Path(__file__).resolve().parents[4] / ".metaclaw/tools/usd-brep")
needs_step = pytest.mark.skipif(not (TOOLS / "usd_to_occt.exe").is_file(), reason="OpenCASCADE converters not installed")

WIDTH, PAD_R, COPPER, SUBSTRATE = 1.5, 1.2, 0.035, 0.8
CENTRELINE = [(3.0, 3.0), (10.0, 3.0), (15.0, 8.0)]


def strip_disc_overlap(width, radius):
    half = width / 2
    return width * math.sqrt(radius * radius - half * half) + 2 * radius * radius * math.asin(half / radius)


def microstrip():
    model = g.BrepModel("microstrip")
    model.add_material("fr4", epsilon_r=4.4, loss_tangent=0.02)
    model.add_part("ground", g.box((0, 0, -COPPER), (20, 12, COPPER)), role="conductor")
    model.add_part("substrate", g.box((0, 0, 0), (20, 12, SUBSTRATE)), role="dielectric", material="fr4")
    model.add_part("trace", g.union(g.trace(CENTRELINE, WIDTH, SUBSTRATE, COPPER),
                                    g.cylinder((*CENTRELINE[0], SUBSTRATE), PAD_R, COPPER),
                                    g.cylinder((*CENTRELINE[-1], SUBSTRATE), PAD_R, COPPER)), role="conductor")
    return model


def trace_volume():
    length = sum(math.dist(a, b) for a, b in zip(CENTRELINE, CENTRELINE[1:]))
    return (WIDTH * length + 2 * (math.pi * PAD_R ** 2 - strip_disc_overlap(WIDTH, PAD_R) / 2)) * COPPER


def coax():
    model = g.BrepModel("coax")
    model.add_material("ptfe", epsilon_r=2.1, loss_tangent=0.0002)
    model.add_part("ground", g.difference(g.box((-6, -6, 0), (12, 12, 0.5)), g.cylinder((0, 0, -1), 2.05, 2.5)),
                   role="conductor")
    model.add_part("pin", g.cylinder((0, 0, -6), 0.635, 8.5), role="conductor")
    model.add_part("ptfe", g.difference(g.cylinder((0, 0, -6), 2.05, 6.5), g.cylinder((0, 0, -7), 0.635, 8.5)),
                   role="dielectric", material="ptfe")
    model.add_part("shell", g.difference(g.cylinder((0, 0, -6), 3.0, 6.0), g.cylinder((0, 0, -7), 2.05, 8.0)),
                   role="conductor")
    return model


@pytest.fixture(scope="module")
def built_microstrip(tmp_path_factory):
    return g.GeometryService().build(microstrip(), tmp_path_factory.mktemp("microstrip"), chord_mm=0.005)


@pytest.fixture(scope="module")
def built_coax(tmp_path_factory):
    return g.GeometryService().build(coax(), tmp_path_factory.mktemp("coax"), chord_mm=0.005)


def test_microstrip_volumes_match_analytic(built_microstrip):
    parts = {p["id"]: p for p in built_microstrip.parts}
    assert all(p["manifold_solid"] for p in parts.values())
    assert parts["ground"]["volume_mm3"] == pytest.approx(20 * 12 * COPPER, rel=1e-9)
    assert parts["substrate"]["volume_mm3"] == pytest.approx(192.0, rel=1e-9)
    assert parts["trace"]["volume_mm3"] == pytest.approx(trace_volume(), rel=1e-8)
    assert parts["trace"]["faces"] == 9
    assert built_microstrip.usd_path.is_file() and built_microstrip.manifest["units"] == "mm"
    assert built_microstrip.manifest["kernel"] == "usd-brep"


def test_coax_volumes_match_analytic(built_coax):
    parts = {p["id"]: p for p in built_coax.parts}
    assert parts["ground"]["volume_mm3"] == pytest.approx((144 - math.pi * 2.05 ** 2) * 0.5, rel=1e-8)
    assert parts["pin"]["volume_mm3"] == pytest.approx(math.pi * 0.635 ** 2 * 8.5, rel=1e-8)
    assert parts["ptfe"]["volume_mm3"] == pytest.approx(math.pi * (2.05 ** 2 - 0.635 ** 2) * 6.5, rel=1e-8)
    assert parts["shell"]["volume_mm3"] == pytest.approx(math.pi * (9 - 2.05 ** 2) * 6.0, rel=1e-8)


def test_microstrip_voxel_errors_and_scene(built_microstrip):
    model = voxel.voxelize(built_microstrip.parts, built_microstrip.meshes(), cell_mm=0.1,
                           materials=built_microstrip.manifest["materials"], conformal=True)
    rows = {r["id"]: r for r in model.report()}
    assert rows["substrate"]["volume_relative_error"] == pytest.approx(0.0, abs=1e-9)
    assert rows["ground"]["kind"] == rows["trace"]["kind"] == "sheet"
    assert abs(rows["trace"]["volume_relative_error"]) < 0.01
    assert abs(rows["trace"]["conformal_volume_relative_error"]) < 0.002
    assert all(r["odd_crossing_columns"] == 0 for r in rows.values())
    port = harp_scene.LumpedPort("trace", "ground", (3.0, 3.0, SUBSTRATE), (3.0, 3.0, 0.0))
    scene = harp_scene.harp_request(model, scene_id="microstrip", name="microstrip",
                                    frequencies_hz=[1e9, 3e9, 6e9], port=port)["scene"]
    assert len(scene["dielectrics"]) == 1 and 2 <= len(scene["conductors"]) <= 200
    assert scene["ports"][0]["integration_line_m"][0] == pytest.approx([3e-3, 3e-3, 0.8e-3])


def test_coax_voxel_errors_and_radial_port(built_coax):
    model = voxel.voxelize(built_coax.parts, built_coax.meshes(), cell_mm=0.1,
                           materials=built_coax.manifest["materials"], conformal=True)
    rows = {r["id"]: r for r in model.report()}
    assert abs(rows["pin"]["volume_relative_error"]) < 0.07        # staircase, first order in the cell
    assert abs(rows["pin"]["conformal_volume_relative_error"]) < 0.01
    assert abs(rows["shell"]["conformal_volume_relative_error"]) < 0.005
    port = harp_scene.LumpedPort("pin", "shell", (0.0, 0.0, -5.0), (2.5, 0.0, -5.0))
    line = harp_scene.harp_request(model, scene_id="coax", name="coax", frequencies_hz=[1e9],
                                   port=port)["scene"]["ports"][0]["integration_line_m"]
    assert 0.5e-3 <= line[0][0] <= 0.7e-3 and 1.9e-3 <= line[1][0] <= 2.2e-3


def test_bent_wire_and_rotated_parts_build(tmp_path):
    model = g.BrepModel("wire")
    model.add_part("wire", g.wire([(0, 0, 0), (0, 0, 5), (4, 0, 5), (4, 3, 5)], 0.25), role="conductor")
    model.add_part("tilted", g.rotate(g.box((0, 0, 0), (2, 1, 1)), (0, 0, 0), (0, 0, 1), 30.0), role="conductor")
    model.add_part("x_cylinder", g.cylinder((0, 5, 0), 0.5, 3.0, axis="x"), role="conductor")
    built = g.GeometryService().build(model, tmp_path, chord_mm=0.01)
    parts = {p["id"]: p for p in built.parts}
    straight = math.pi * 0.25 ** 2 * 12
    assert parts["wire"]["volume_mm3"] == pytest.approx(straight, rel=1e-4)  # mitred bends keep the volume
    assert parts["tilted"]["volume_mm3"] == pytest.approx(2.0, rel=1e-9)
    low, high = parts["x_cylinder"]["bounds_mm"]
    assert high[0] - low[0] == pytest.approx(3.0, abs=1e-4) and high[1] - low[1] == pytest.approx(1.0, abs=1e-4)


def test_tangent_union_with_a_wrong_volume_is_refused(tmp_path):
    # A sphere of the wire radius on a cylinder end is tangent along a circle; the kernel
    # returns a wrong solid for some such unions, which the volume bounds must catch or the
    # result must be right.
    model = g.BrepModel("tangent")
    model.add_part("joint", g.union(g.cylinder((0, 0, 0), 0.25, 5.0), g.cylinder((0, 0, 5), 0.25, 4.0, axis="x"),
                                    g.sphere((0, 0, 5), 0.25)), role="conductor")
    try:
        built = g.GeometryService().build(model, tmp_path)
    except g.GeometryError as error:
        assert "impossible volume" in str(error) or "failed" in str(error)
    else:
        assert built.parts[0]["volume_mm3"] > math.pi * 0.25 ** 2 * 5.0


def test_kernel_refusal_reaches_the_caller(tmp_path):
    model = g.BrepModel("bad")
    model.add_part("empty", g.intersection(g.box((0, 0, 0), (1, 1, 1)), g.box((5, 5, 5), (1, 1, 1))), role="conductor")
    with pytest.raises(g.GeometryError):
        g.GeometryService().build(model, tmp_path)


@needs_step
def test_step_export_is_valid_and_keeps_faces_and_volume(tmp_path):
    built = g.GeometryService().build(coax(), tmp_path, chord_mm=0.01, step=True)
    assert [r["id"] for r in built.step] == ["ground", "pin", "ptfe", "shell"]
    for row in built.step:
        assert (tmp_path / row["step"]).is_file()
        assert row["opencascade"]["valid"] and row["opencascade"]["faces"] == row["kernel_faces"]
        assert abs(row["volume_relative_deviation"]) < 1e-6


@needs_step
def test_step_import_returns_the_same_solid(tmp_path):
    service = g.GeometryService()
    built = service.build(coax(), tmp_path / "out", chord_mm=0.01, step=True)
    back = service.import_step(tmp_path / "out" / "ground.step", tmp_path / "in")
    (part,) = back.parts
    assert part["faces"] == 7 and part["manifold_solid"]
    assert part["volume_mm3"] == pytest.approx(built.parts[0]["volume_mm3"], rel=1e-8)
    points, triangles = back.meshes()[0]
    assert len(triangles) > 12 and points.shape[1] == 3
