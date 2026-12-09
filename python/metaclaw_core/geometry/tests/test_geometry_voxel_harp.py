"""Voxelizer and HARP scene emitter on synthetic closed meshes (numpy, no kernel)."""
import itertools

import numpy as np
import pytest

from metaclaw_core.geometry import harp_scene, voxel

BOX_TRIANGLES = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                          [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])


def box_mesh(low, high):
    (x0, y0, z0), (x1, y1, z1) = low, high
    points = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                       [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    return points, BOX_TRIANGLES


def prism_mesh(polygon, z0, z1):
    """Closed mesh of a convex polygon extruded from z0 to z1."""
    n = len(polygon)
    points = np.array([[x, y, z0] for x, y in polygon] + [[x, y, z1] for x, y in polygon], float)
    triangles = []
    for i in range(1, n - 1):
        triangles += [[0, i + 1, i], [n, n + i, n + i + 1]]
    for i in range(n):
        j = (i + 1) % n
        triangles += [[i, j, n + j], [i, n + j, n + i]]
    return points, np.array(triangles)


def record(part_id, role, low, high, material="pec"):
    volume = float(np.prod(np.array(high) - np.array(low)))
    return {"id": part_id, "role": role, "material": material, "volume_mm3": volume}


def test_inside_length_matches_interval_overlap():
    columns = np.array([0, 0, 0, 0, 2, 2])
    values = np.array([0.25, 1.0, 2.5, 3.5, 0.0, 4.0])
    nodes = np.arange(0.0, 5.0)
    length = voxel.inside_length(columns, values, 3, nodes)
    assert np.diff(length, axis=1)[0] == pytest.approx([0.75, 0.0, 0.5, 0.5])
    assert np.diff(length, axis=1)[1] == pytest.approx([0, 0, 0, 0])
    assert np.diff(length, axis=1)[2] == pytest.approx([1, 1, 1, 1])


def test_odd_crossing_columns_are_counted_and_left_empty():
    mask, odd = voxel.inside_mask(np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.9, 1.5, 0.1, 0.9]), 2,
                                  np.array([0.5, 1.5]))
    assert odd == 1 and not mask[0].any() and mask[1].tolist() == [True, False]


def test_aligned_box_is_exact_and_merges_to_one_box():
    low, high = (0.0, 0.0, 0.0), (1.0, 0.6, 0.4)
    model = voxel.voxelize([record("block", "conductor", low, high)], [box_mesh(low, high)], cell_mm=0.1)
    part = model.part("block")
    assert part.kind == "solid" and part.mask.shape == (10, 6, 4) and part.mask.all()
    assert part.volume_mm3 == pytest.approx(0.24)
    assert voxel.boxes(part.mask) == [(0, 10, 0, 6, 0, 4)]


def test_graded_z_puts_layer_faces_on_nodes():
    slab = ((0.0, 0.0, 0.0), (1.0, 1.0, 0.8128))       # substrate thickness off the 0.1 mm grid
    copper = ((0.2, 0.2, 0.8128), (0.8, 0.8, 0.8478))  # 35 um copper on top
    parts = [record("slab", "dielectric", *slab, material="fr4"), record("copper", "conductor", *copper)]
    model = voxel.voxelize(parts, [box_mesh(*slab), box_mesh(*copper)], cell_mm=0.1)
    assert model.z[0] == 0.0 and model.z[-1] == pytest.approx(0.8128)
    assert np.diff(model.z).max() <= 0.1 + 1e-12
    assert model.part("slab").volume_mm3 == pytest.approx(0.8128)
    sheet = model.part("copper")
    assert sheet.kind == "sheet" and model.z[sheet.plane] == pytest.approx(0.8128)
    assert sheet.volume_mm3 == pytest.approx(0.36 * 0.035)


def test_thick_copper_becomes_a_solid_with_its_faces_on_the_grid():
    copper = ((0.0, 0.0, 0.8), (0.5, 0.5, 0.835))
    model = voxel.voxelize([record("copper", "conductor", *copper)], [box_mesh(*copper)], cell_mm=0.025)
    part = model.part("copper")
    assert part.kind == "solid" and part.volume_mm3 == pytest.approx(0.25 * 0.035)


def test_dielectric_never_overlaps_a_conductor():
    slab, pin = ((0, 0, 0), (1, 1, 1)), ((0.4, 0.4, 0.0), (0.6, 0.6, 1.0))
    parts = [record("slab", "dielectric", *slab, material="ptfe"), record("pin", "conductor", *pin)]
    model = voxel.voxelize(parts, [box_mesh(*slab), box_mesh(*pin)], cell_mm=0.1)
    assert not (model.part("slab").mask & model.part("pin").mask).any()
    assert model.part("slab").volume_mm3 == pytest.approx(1.0 - 0.04)


def test_fill_fraction_of_a_box_shifted_by_half_a_cell():
    low, high = (0.05, 0.0, 0.0), (0.45, 0.4, 0.4)
    model = voxel.voxelize([record("block", "conductor", low, high)], [box_mesh(low, high)], cell_mm=0.1,
                           conformal=True, subsamples=4)
    data = model.part("block").conformal
    assert data["fill"].shape == model.part("block").mask.shape == (5, 4, 4)
    assert data["fill"][0, 0, 0] == pytest.approx(0.5) and data["fill"][4, 0, 0] == pytest.approx(0.5)
    assert data["fill"][1:4].min() == pytest.approx(1.0)
    assert data["volume_mm3"] == pytest.approx(0.4 * 0.4 * 0.4, rel=1e-6)
    # x edges are cut in half at both ends; y and z edges on the solid's surface count as inside.
    assert data["edge_x"].shape == (5, 5, 5)
    assert data["edge_x"][0, 0, 0] == pytest.approx(0.5, abs=1e-4)
    assert data["edge_x"][2, 4, 4] == pytest.approx(1.0, abs=1e-4)
    assert data["edge_y"].shape == (6, 4, 5) and data["edge_z"].shape == (6, 5, 4)
    assert data["edge_y"][0].max() == 0.0 and data["edge_y"][1:5].min() == pytest.approx(1.0, abs=1e-4)
    assert data["edge_z"][5].max() == 0.0 and data["edge_z"][1:5].min() == pytest.approx(1.0, abs=1e-4)


def test_fill_fraction_recovers_a_triangular_prism_volume():
    polygon = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    mesh = prism_mesh(polygon, 0.0, 0.5)
    part = {"id": "wedge", "role": "conductor", "material": "pec", "volume_mm3": 0.25}
    model = voxel.voxelize([part], [mesh], cell_mm=0.1, conformal=True, subsamples=8)
    row = model.report()[0]
    assert abs(row["conformal_volume_relative_error"]) < 0.02 < abs(row["volume_relative_error"])
    diagonal_cell = model.part("wedge").conformal["fill"][4, 5, 0]
    assert diagonal_cell == pytest.approx(0.5, abs=0.1)


def test_sheet_conformal_data_gives_area_and_in_plane_edges():
    copper = ((0.05, 0.0, 0.0), (0.45, 0.3, 0.02))
    model = voxel.voxelize([record("copper", "conductor", *copper)], [box_mesh(*copper)], cell_mm=0.1,
                           conformal=True)
    data = model.part("copper").conformal
    assert data["kind"] == "sheet" and data["area_mm2"] == pytest.approx(0.12, rel=1e-6)
    assert data["sheet_fill"].shape == (5, 3) and data["sheet_fill"][0, 0] == pytest.approx(0.5)
    assert data["sheet_edge_x"].shape == (5, 4) and data["sheet_edge_x"][0, 0] == pytest.approx(0.5, abs=1e-4)
    assert data["sheet_edge_y"].shape == (6, 3)
    assert data["sheet_edge_y"][0].max() == 0.0 and data["sheet_edge_y"][1:5].min() == pytest.approx(1.0, abs=1e-4)


def test_conformal_archive_lists_every_array(tmp_path):
    copper = ((0.0, 0.0, 0.0), (0.4, 0.4, 0.3))
    model = voxel.voxelize([record("block", "conductor", *copper)], [box_mesh(*copper)], cell_mm=0.1, conformal=True)
    index = voxel.save_conformal(model, tmp_path / "conformal.npz")
    assert index["schema"] == "metaclaw.brep-conformal-cells/1" and index["cells_xyz"] == [4, 4, 3]
    with np.load(tmp_path / "conformal.npz") as data:
        assert set(data.files) == {"x_nodes_mm", "y_nodes_mm", "z_nodes_mm", "block__fill", "block__edge_x",
                                   "block__edge_y", "block__edge_z"}


def parallel_plate_model(cell=0.1):
    ground, slab, patch = ((0, 0, -0.02), (2, 2, 0.0)), ((0, 0, 0), (2, 2, 0.5)), ((0.5, 0.5, 0.5), (1.5, 1.5, 0.52))
    parts = [record("ground", "conductor", *ground), record("slab", "dielectric", *slab, material="fr4"),
             record("patch", "conductor", *patch)]
    meshes = [box_mesh(*ground), box_mesh(*slab), box_mesh(*patch)]
    materials = {"fr4": {"epsilon_r": 4.4, "mu_r": 1.0, "loss_tangent": 0.02}}
    return voxel.voxelize(parts, meshes, cell_mm=cell, materials=materials)


def test_harp_request_has_exact_nodes_one_port_and_disjoint_dielectrics():
    model = parallel_plate_model()
    port = harp_scene.LumpedPort("patch", "ground", (1.0, 1.0, 0.5), (1.0, 1.0, 0.0))
    request = harp_scene.harp_request(model, scene_id="plates", name="plates", frequencies_hz=[1e9, 2e9], port=port)
    scene = request["scene"]
    assert scene["schema"] == "metaclaw.antenna-scene/1" and scene["units"] == "m"
    axes = [scene["mesh"]["axes_m"][k] for k in "xyz"]
    assert all(all(b > a for a, b in zip(axis, axis[1:])) for axis in axes)
    for item in scene["conductors"] + scene["dielectrics"]:
        for k in range(3):
            assert item["bounds_m"][2 * k] in axes[k] and item["bounds_m"][2 * k + 1] in axes[k]
    assert [c["kind"] for c in scene["conductors"]] == ["sheet", "sheet"]
    assert scene["materials"] == [{"id": "fr4", "epsilon_r": 4.4, "mu_r": 1.0,
                                   "loss": {"kind": "loss_tangent", "tan_delta": 0.02}}]
    for a, b in itertools.combinations(scene["dielectrics"], 2):
        assert not all(min(a["bounds_m"][2 * k + 1], b["bounds_m"][2 * k + 1])
                       - max(a["bounds_m"][2 * k], b["bounds_m"][2 * k]) > 1e-12 for k in range(3))
    (port_record,) = scene["ports"]
    high, low = port_record["integration_line_m"]
    assert high == pytest.approx([1e-3, 1e-3, 0.5e-3]) and low == pytest.approx([1e-3, 1e-3, 0.0])
    assert port_record["positive_conductor_ids"] == ["patch_0"] and port_record["negative_conductor_ids"] == ["ground_0"]
    bounds = port_record["sheet_bounds_m"]
    assert sum(bounds[2 * k] == bounds[2 * k + 1] for k in range(3)) == 1
    pml = scene["mesh"]["pml_cells"]
    assert scene["conductors"][0]["bounds_m"][0] > axes[0][pml]


def test_port_through_a_solid_is_trimmed_to_the_facing_surfaces():
    pin, shell = ((-0.2, -0.2, 0.0), (0.2, 0.2, 1.0)), ((0.8, -0.5, 0.0), (1.2, 0.5, 1.0))
    parts = [record("pin", "conductor", *pin), record("shell", "conductor", *shell)]
    model = voxel.voxelize(parts, [box_mesh(*pin), box_mesh(*shell)], cell_mm=0.1)
    port = harp_scene.LumpedPort("pin", "shell", (0.0, 0.0, 0.5), (1.0, 0.0, 0.5))
    request = harp_scene.harp_request(model, scene_id="gap", name="gap", frequencies_hz=[1e9], port=port)
    high, low = request["scene"]["ports"][0]["integration_line_m"]
    assert high[0] == pytest.approx(0.2e-3) and low[0] == pytest.approx(0.8e-3)


def test_port_errors_are_explicit():
    model = parallel_plate_model()
    with pytest.raises(harp_scene.SceneError, match="one grid axis"):
        harp_scene.harp_request(model, scene_id="s", name="s", frequencies_hz=[1e9],
                                port=harp_scene.LumpedPort("patch", "ground", (1.0, 1.0, 0.5), (1.2, 1.0, 0.0)))
    with pytest.raises(harp_scene.SceneError, match="does not touch"):
        harp_scene.harp_request(model, scene_id="s", name="s", frequencies_hz=[1e9],
                                port=harp_scene.LumpedPort("patch", "ground", (0.2, 0.2, 0.5), (0.2, 0.2, 0.0)))


def test_too_many_boxes_is_refused(monkeypatch):
    model = parallel_plate_model()
    monkeypatch.setattr(harp_scene, "MAX_BOXES", 1)
    with pytest.raises(harp_scene.SceneError, match="exceed"):
        harp_scene.harp_request(model, scene_id="s", name="s", frequencies_hz=[1e9],
                                port=harp_scene.LumpedPort("patch", "ground", (1.0, 1.0, 0.5), (1.0, 1.0, 0.0)))
