"""Fabrication exports are bound to evaluated physical columns and SI poses."""
from copy import deepcopy
import csv
from collections import Counter
import numpy as np
import pytest

from metaclaw_solvers.lens.geometry import triangles, indexed_mesh, mesh_topology, export_geometry, _write_binary_stl
from metaclaw_solvers.lens.analytical import compile_candidate, evaluate, lens_grid
from metaclaw_solvers.lens.test_pngf import tiny_scene


def signed_volume(faces):
    # Translation improves conditioning for millimetre solids far from origin.
    shifted = faces-faces.reshape(-1, 3).mean(axis=0)
    return np.einsum("ij,ij->i", shifted[:, 0], np.cross(shifted[:, 1], shifted[:, 2])).sum()/6


@pytest.mark.parametrize("shape", ["rectangle", "circle"])
@pytest.mark.parametrize("angles", [[0, 0, 0], [17, -32, 71]])
def test_stepped_solid_outward_volume_and_exact_pose(shape, angles):
    spec, candidate = tiny_scene()
    lens = candidate["lenses"][0]
    lens.update(grid_shape=[3, 3], size_m=[.003, .003], thickness_m=[.0002, .0003, .0004]*3, shape=shape)
    lens["transform"] = {"position_m": [.02, -.01, .04], "rotation_deg": angles}
    faces = triangles(lens)
    _, indices, _, area = lens_grid(lens)
    expected = area*sum(lens["thickness_m"][i] for i in indices)
    assert signed_volume(faces) > 0
    np.testing.assert_allclose(signed_volume(faces), expected, rtol=2e-12)
    assert np.linalg.norm(np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0]), axis=1).min() > 0


@pytest.mark.parametrize("stepped", [False, True])
def test_uniform_and_stepped_mesh_are_closed_with_consistent_winding(stepped):
    spec, candidate = tiny_scene()
    if stepped:
        candidate["lenses"][0].update(grid_shape=[3, 3], size_m=[.003, .003],
                                      thickness_m=[.0002, .0003, .0004]*3)
    face = triangles(candidate["lenses"][0])
    edges = Counter()
    orientations = Counter()
    for triangle in np.round(face, 12):
        for a, b in zip(triangle, np.roll(triangle, -1, axis=0)):
            a, b = tuple(a), tuple(b)
            edge = tuple(sorted([a, b]))
            edges[edge] += 1
            orientations[edge] += 1 if a < b else -1
    assert set(edges.values()) == {2}
    assert set(orientations.values()) == {0}


def test_export_exact_geometry_fields_and_no_fabrication_for_ideal_sheet(tmp_path):
    spec, physical = tiny_scene()
    result = evaluate(spec, physical, "analytical")
    export_geometry(tmp_path, result)
    assert result["fabrication_export"]["candidate_id"] == physical["id"]
    assert result["fabrication_export"]["units"] == "mm"
    lines = (tmp_path/"lens.stl").read_text().splitlines()
    vertices = np.array([[float(v) for v in line.split()[1:]] for line in lines if line.strip().startswith("vertex")])
    np.testing.assert_allclose(vertices/1000, triangles(physical["lenses"][0]).reshape(-1, 3), atol=1e-13)
    rows = list(csv.DictReader((tmp_path/"geometry.csv").open()))
    assert rows[0]["candidate_id"] == physical["id"]
    assert float(rows[0]["thickness_m"]) == physical["lenses"][0]["thickness_m"][0]
    ideal_dir = tmp_path/"ideal"
    ideal_dir.mkdir()
    spec["lenses"][0]["family"] = "ideal_phase_sheet"
    result = evaluate(spec, fidelity="analytical")
    export_geometry(ideal_dir, result)
    assert not (ideal_dir/"lens.stl").exists()
    assert not (ideal_dir/"geometry.npz").exists()
    assert "fabrication_export" not in result


def assert_closed_indexed(faces):
    edges = Counter()
    orientation = Counter()
    for a, b, c in faces:
        for left, right in ((a, b), (b, c), (c, a)):
            edge = tuple(sorted((int(left), int(right))))
            edges[edge] += 1
            orientation[edge] += 1 if left < right else -1
    assert set(edges.values()) == {2}
    assert set(orientation.values()) == {0}


def test_indexed_union_shares_boundary_vertices_without_internal_cell_boxes():
    _, candidate = tiny_scene()
    lens = candidate["lenses"][0]
    lens.update(grid_shape=[8, 6], size_m=[.4, .3], thickness_m=[.002]*48)
    points, faces = indexed_mesh(lens)
    # Two connected grid surfaces and four exterior walls; no interior walls.
    assert len(points) == 2*9*7
    assert len(faces) == 4*8*6+4*(8+6)
    assert len(points) < 3*len(faces)/5
    assert_closed_indexed(faces)
    np.testing.assert_allclose(signed_volume(points[faces]), .4*.3*.002, rtol=2e-12)
    assert faces.dtype == np.uint32 and points.dtype == np.float64
    with pytest.raises(ValueError, match="not decimated"):
        indexed_mesh(lens, max_faces=10)


def test_indexed_stepped_circle_keeps_all_height_edge_subdivisions():
    _, candidate = tiny_scene()
    lens = candidate["lenses"][0]
    lens.update(grid_shape=[7, 7], size_m=[.035, .035], shape="circle",
                thickness_m=(.0004+.0002*(np.arange(49)%7)).tolist())
    lens["transform"] = {"position_m": [.2, -.1, .03], "rotation_deg": [17, -32, 71]}
    points, faces = indexed_mesh(lens)
    assert_closed_indexed(faces)
    _, indices, _, area = lens_grid(lens)
    np.testing.assert_allclose(signed_volume(points[faces]), area*sum(lens["thickness_m"][i] for i in indices), rtol=2e-12)


def test_distant_physical_mesh_binary_stl_and_indexed_npz_are_exactly_bound(tmp_path):
    import struct
    spec, candidate = tiny_scene()
    lens = candidate["lenses"][0]
    n = 64
    yy, xx = np.indices((n, n))
    thickness = .0004+.0002*np.floor(((xx-31.5)**2+(yy-31.5)**2)/100)
    lens.update(grid_shape=[n, n], size_m=[.4, .4],
                thickness_m=thickness.ravel().tolist(), phase_rad=[0.]*(n*n))
    spec["distant_focus"] = {"schema": "metahz.lens-distant-focus/v1"}
    result = {"scene": spec, "candidate": candidate, "run_id": "distant-solid-test", "records": []}
    export_geometry(tmp_path, result)
    expected_points, expected_faces = indexed_mesh(lens)
    with np.load(tmp_path/"geometry.npz", allow_pickle=False) as mesh:
        assert mesh["schema"].item() == "metahz.lens-indexed-solid/v1"
        assert mesh["run_id"].item() == result["run_id"]
        assert mesh["candidate_id"].item() == candidate["id"]
        np.testing.assert_array_equal(mesh["vertices_m"], expected_points)
        np.testing.assert_array_equal(mesh["faces"], expected_faces)
        assert np.array_equal(mesh["lens_index"], np.zeros(len(expected_faces), np.uint32))
        assert mesh["lens_ids"].tolist() == [lens["id"]]
    assert_closed_indexed(expected_faces)
    np.testing.assert_allclose(signed_volume(expected_points[expected_faces]), .4*.4/n**2*sum(lens["thickness_m"]), rtol=2e-12)
    raw = (tmp_path/"lens.stl").read_bytes()
    count = struct.unpack("<I", raw[80:84])[0]
    assert count == len(expected_faces) and len(raw) == 84+50*count
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    saved = np.frombuffer(raw, dtype=dtype, offset=84)
    difference = np.max(np.abs(saved["vertices"].astype(float)/1000-expected_points[expected_faces]))
    assert difference < 2e-8
    assert difference <= result["fabrication_export"]["maximum_stl_coordinate_rounding_m"]+1e-16
    np.testing.assert_allclose(np.linalg.norm(saved["normal"], axis=1), 1, atol=1e-7)
    assert not saved["attribute"].any()
    assert result["fabrication_export"]["format"] == "binary"
    assert result["geometry_export"]["geometry_decimated"] is False
    assert (tmp_path/"geometry.npz").stat().st_size < 2_000_000
    assert len(raw) < 8_000_000


def test_exact_diagonal_column_contact_is_reported_without_geometry_repair():
    _, candidate = tiny_scene()
    lens = candidate["lenses"][0]
    lens.update(grid_shape=[2, 2], size_m=[.002, .002], thickness_m=[.0004, .0002, .0002, .0004])
    points, faces = indexed_mesh(lens)
    topology = mesh_topology(faces, len(points))
    assert topology == {"boundary_edge_count": 0, "edge_contact_count": 1,
                        "oriented_boundary_balanced": True, "closed_two_manifold_edges": False}
    np.testing.assert_allclose(signed_volume(points[faces]), .001**2*sum(lens["thickness_m"]), rtol=2e-12)


def test_face_lens_indices_refer_to_original_candidate_lens_order(tmp_path):
    spec, candidate = tiny_scene()
    first = candidate["lenses"][0]
    ideal = deepcopy(first)
    ideal.update(id="ideal-specification", family="ideal_phase_sheet")
    second = deepcopy(first)
    second["id"] = "second-physical"
    second["transform"]["position_m"][0] += .1
    candidate["lenses"] = [first, ideal, second]
    result = {"scene": spec, "candidate": candidate, "run_id": "two-solids", "records": []}
    export_geometry(tmp_path, result)
    with np.load(tmp_path/"geometry.npz", allow_pickle=False) as mesh:
        assert set(mesh["lens_index"].tolist()) == {0, 2}
        assert mesh["lens_ids"].tolist() == [first["id"], ideal["id"], second["id"]]
        for index, lens in ((0, first), (2, second)):
            expected_vertices, expected_faces = indexed_mesh(lens)
            faces = mesh["faces"][mesh["lens_index"] == index]
            np.testing.assert_array_equal(mesh["vertices_m"][faces], expected_vertices[expected_faces])


def test_binary_stl_rejects_float32_coordinate_collapse(tmp_path):
    points = np.array([[1e6, 0, 0], [1e6+1e-5, 0, 0], [1e6, 1e-5, 0]])
    with pytest.raises(ValueError, match="collapse"):
        _write_binary_stl(tmp_path/"collapsed.stl", points, np.array([[0, 1, 2]], np.uint32))
