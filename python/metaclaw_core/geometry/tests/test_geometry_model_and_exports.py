"""Model description and mesh exporters: standard library only, no kernel."""
import base64
import json
import math
import struct

import pytest

from metaclaw_core import geometry as g
from metaclaw_core.geometry import mesh_export
from metaclaw_core.geometry.model import SCHEMA, check_shape

CUBE_POINTS = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
CUBE_TRIANGLES = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
PART = {"id": "cube", "role": "conductor", "material": "pec"}


def test_3mf_package_has_the_core_parts_and_the_mesh(tmp_path):
    import zipfile
    path = tmp_path / "cube.3mf"
    written = mesh_export.write_3mf(path, CUBE_POINTS, CUBE_TRIANGLES, name="cube <1>", description="a & b")
    assert written == {"vertices": 8, "triangles": 12, "unit": "millimeter", "decimals": 5}
    with zipfile.ZipFile(path) as package:
        assert package.namelist() == ["[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"]
        assert "3dmanufacturing-3dmodel+xml" in package.read("[Content_Types].xml").decode()
        assert 'Target="/3D/3dmodel.model"' in package.read("_rels/.rels").decode()
        model = package.read("3D/3dmodel.model").decode()
    assert 'unit="millimeter"' in model and mesh_export.THREEMF_CORE in model
    assert 'name="cube &lt;1&gt;"' in model and "a &amp; b" in model
    assert model.count("<vertex ") == 8 and model.count("<triangle ") == 12
    assert '<vertex x="1" y="1" z="0"/>' in model
    again = tmp_path / "again.3mf"
    mesh_export.write_3mf(again, CUBE_POINTS, CUBE_TRIANGLES, name="cube <1>", description="a & b")
    assert again.read_bytes() == path.read_bytes()


@pytest.mark.parametrize("triangles", [[[0, 0, 1]], [[0, 1, 8]], [[-1, 1, 2]], [[0, 1.0, 2]], [[0, True, 2]], []])
def test_3mf_refuses_degenerate_out_of_range_or_non_integer_triangles(tmp_path, triangles):
    with pytest.raises(ValueError):
        mesh_export.write_3mf(tmp_path / "bad.3mf", CUBE_POINTS, triangles)


@pytest.mark.parametrize("change", [
    {"unit": "furlong"}, {"name": "bad\x01name"}, {"description": "x\x0by"},
    {"points": [[0, 0, float("nan")]] + CUBE_POINTS[1:]}, {"points": [[0, 0, float("inf")]] + CUBE_POINTS[1:]},
])
def test_3mf_refuses_bad_units_text_or_coordinates(tmp_path, change):
    arguments = {"points": CUBE_POINTS, "triangles": CUBE_TRIANGLES, **change}
    points, triangles = arguments.pop("points"), arguments.pop("triangles")
    with pytest.raises(ValueError):
        mesh_export.write_3mf(tmp_path / "bad.3mf", points, triangles, **arguments)
    assert not (tmp_path / "bad.3mf").exists()


def polygon_area(points):
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))) / 2


def test_model_round_trip_keeps_parts_and_materials():
    model = g.BrepModel("demo")
    model.add_material("fr4", epsilon_r=4.4, loss_tangent=0.02)
    model.add_part("slab", g.box((0, 0, 0), (2, 3, 0.8)), role="dielectric", material="fr4")
    model.add_part("pin", g.difference(g.cylinder((0, 0, 0), 1, 2), g.cylinder((0, 0, -1), 0.2, 4)), role="conductor")
    again = g.BrepModel.from_dict(json.loads(model.to_json()))
    assert again.to_dict() == model.to_dict()
    assert again.to_dict()["schema"] == SCHEMA


@pytest.mark.parametrize("shape", [
    {"op": "box", "min": [0, 0, 0], "size": [1, 0, 1]},
    {"op": "cylinder", "base": [0, 0, 0], "radius": -1, "height": 1},
    {"op": "cylinder", "base": [0, 0, 0], "radius": 1, "height": 1, "axis": "w"},
    {"op": "prism", "points": [[0, 0], [1, 0]], "z0": 0, "height": 1},
    {"op": "union", "items": []},
    {"op": "rotate", "item": {"op": "sphere", "center": [0, 0, 0], "radius": 1}, "about": [0, 0, 0],
     "axis": [0, 0, 0], "angle_deg": 5},
    {"op": "box", "min": [0, 0, float("nan")], "size": [1, 1, 1]},
    {"op": "loft"},
])
def test_bad_shapes_are_refused(shape):
    with pytest.raises(g.ModelError):
        check_shape(shape)


def test_model_refuses_duplicate_ids_and_undeclared_dielectric_material():
    model = g.BrepModel()
    model.add_part("a", g.box((0, 0, 0), (1, 1, 1)), role="conductor")
    with pytest.raises(g.ModelError):
        model.add_part("a", g.box((0, 0, 0), (1, 1, 1)), role="conductor")
    with pytest.raises(g.ModelError):
        model.add_part("b", g.box((0, 0, 0), (1, 1, 1)), role="dielectric", material="unknown")
    with pytest.raises(g.ModelError):
        model.add_part("bad id", g.box((0, 0, 0), (1, 1, 1)), role="conductor")


def test_mitred_trace_area_is_width_times_centreline_length():
    points = [(3, 3), (10, 3), (15, 8), (15, 12)]
    shape = g.trace(points, 1.5, 0.8, 0.035)
    length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    assert polygon_area(shape["points"]) == pytest.approx(1.5 * length, rel=1e-12)
    assert shape["z0"] == 0.8 and shape["height"] == 0.035


def test_trace_refuses_a_fold_back():
    with pytest.raises(g.ModelError):
        g.trace([(0, 0), (5, 0), (0, 0)], 1.0, 0.0, 0.1)


def test_binary_stl_holds_every_triangle_with_unit_normals(tmp_path):
    path = tmp_path / "cube.stl"
    assert mesh_export.write_stl(path, [(CUBE_POINTS, CUBE_TRIANGLES)], "cube") == 12
    data = path.read_bytes()
    assert len(data) == 84 + 12 * 50
    assert struct.unpack_from("<I", data, 80)[0] == 12
    volume = 0.0
    for index in range(12):
        values = struct.unpack_from("<12f", data, 84 + index * 50)
        normal, a, b, c = values[0:3], values[3:6], values[6:9], values[9:12]
        assert math.isclose(math.sqrt(sum(v * v for v in normal)), 1.0, rel_tol=1e-6)
        volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                   + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6
    assert volume == pytest.approx(1.0)  # outward winding encloses the unit cube


def test_gltf_buffer_matches_its_accessors_and_is_in_metres():
    document = mesh_export.gltf_document([PART], [(CUBE_POINTS, CUBE_TRIANGLES)], "cube")
    assert document["asset"]["version"] == "2.0"
    assert document["nodes"][0]["name"] == "cube" and document["nodes"][0]["extras"]["role"] == "conductor"
    blob = base64.b64decode(document["buffers"][0]["uri"].split(",", 1)[1])
    assert len(blob) == document["buffers"][0]["byteLength"]
    position = document["accessors"][document["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    assert position["count"] == 36 and position["max"] == pytest.approx([1e-3, 1e-3, 1e-3])
    view = document["bufferViews"][position["bufferView"]]
    assert view["byteLength"] == 36 * 12 and view["byteOffset"] + view["byteLength"] <= len(blob)


def test_viewer_json_is_flat_positions_and_indices(tmp_path):
    path = tmp_path / "viewer.json"
    mesh_export.write_viewer_json(path, [PART], [(CUBE_POINTS, CUBE_TRIANGLES)])
    document = json.loads(path.read_text())
    part = document["parts"][0]
    assert document["schema"] == "metaclaw.brep-viewer-mesh/1" and document["units"] == "mm"
    assert len(part["positions"]) == 24 and len(part["indices"]) == 36 and max(part["indices"]) == 7


def test_part_stls_are_named_by_part(tmp_path):
    files = mesh_export.write_part_stls(tmp_path, [PART], [(CUBE_POINTS, CUBE_TRIANGLES)])
    assert files == {"cube": "cube.stl"} and (tmp_path / "cube.stl").stat().st_size == 84 + 600
