"""Original-source versus current saved native pose, without invented history."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_geometry as geometry
from simulation.test_hfss_model_preparation_geometry import (
    source_component_fixture, NativeModeler, construction_hfss, clipboard_lock, fixture as geometry_fixture,
)


@pytest.fixture
def scene(monkeypatch):
    canonical, mapping, previous = source_component_fixture()
    asset = canonical["geometry_assets"][0]
    asset["path"] = "D:/original/screen.stl"
    asset["source_triangle_count"] = 36
    source = {**mapping["assets"][0]["source_geometry"], "triangle_count": 36,
              "bounds_mm": [[0., 0., 0.], [3., 1., 1.]], "volume_mm3": 3.}
    monkeypatch.setattr(geometry, "source_stl_summary", lambda path: deepcopy(source))
    observed = {key: deepcopy(previous[key]) for key in ("schema", "units", "analyze_calls", "native_inventory", "material_readback")}
    observed.update(objects=deepcopy(previous["assets"][0]["objects"]),
                    component_probes=deepcopy(previous["assets"][0]["component_probes"]), nonphysical_object_names=[])
    return SimpleNamespace(canonical=canonical, source=source, observed=observed)


def audit(scene):
    expected = geometry.expected_saved_geometry(scene.canonical)
    return geometry.verify_saved_geometry_pose(scene.canonical, expected, scene.observed)


def test_current_pose_proof_never_reconstructs_historical_import_or_transform_execution(scene):
    result = audit(scene)
    assert result["accepted"] is True and result["current_installed_pose_verified"] is True
    assert result["historical_transform_execution_recorded"] is False
    assert result["historical_import_flags_recorded"] is False
    assert result["connected_components_verified"] is True and result["connected_component_verification_pending"] is False
    assert result["mapped_object_count"] == 1 and result["mapped_connected_solid_count"] == 3
    assert result["geometry_records"] == [{"name": "compound", "material": "mh81_conductive_pla", "model": True, "solve_inside": True}]
    assert len(result["source_connected_volume_matches"]["screen"]) == 3
    mapped = result["asset_mapping"]["assets"][0]
    assert mapped["expected_transform_matrix4x4"] == scene.canonical["geometry_assets"][0]["transform_matrix4x4"]
    assert "applied_transform_count" not in mapped and "native_transform_trace" not in mapped
    assert result["assets"][0]["native_face_count"] == 2 and result["assets"][0]["source_triangle_count"] == 36
    assert result["assets"][0]["face_count_equality_required"] is False
    assert result["solved"] is False and result["qualified"] is False and result["analyze_calls"] == 0


def test_source_pose_uses_canonical_matrix_and_not_print_or_native_history_order(scene):
    matrix = [[1.,0.,0.,10.], [0.,-1.,0.,0.], [0.,0.,-1.,0.], [0.,0.,0.,1.]]
    asset = scene.canonical["geometry_assets"][0]
    asset["transform_matrix4x4"] = matrix
    asset["expected_bounds_mm"] = geometry.transformed_bounds(asset["source_bounds_mm"], matrix)
    body = scene.observed["objects"][0]
    body["bounds_mm"] = geometry.transformed_bounds(body["bounds_mm"], matrix)
    for piece in scene.observed["component_probes"][0]["components"]:
        piece["bounds_mm"] = geometry.transformed_bounds(piece["bounds_mm"], matrix)
    scene.observed["component_probes"][0]["components"].reverse()
    result = audit(scene)
    assert result["physical_bounds_mm"] == asset["expected_bounds_mm"]
    assert result["expected_physical_bounds_mm"] == asset["expected_bounds_mm"]


@pytest.mark.parametrize("failure", ["volume", "bounds", "model", "inside", "material", "component_volume",
    "component_bounds", "component_count", "cleanup", "extra", "missing", "face_count", "sheet"])
def test_current_pose_rejects_all_source_role_component_and_coverage_counterexamples(scene,failure):
    body = scene.observed["objects"][0]
    probe = scene.observed["component_probes"][0]
    if failure == "volume": body["volume_mm3"] = 2.
    elif failure == "bounds": body["bounds_mm"][1][0] = 2.
    elif failure == "model": body["model"] = False
    elif failure == "inside": body["solve_inside"] = False
    elif failure == "material": body["material"] = "vacuum"
    elif failure == "component_volume":
        probe["components"][0]["volume_mm3"], probe["components"][1]["volume_mm3"] = .8, 1.2
    elif failure == "component_bounds": probe["components"][1]["bounds_mm"] = deepcopy(probe["components"][0]["bounds_mm"])
    elif failure == "component_count": probe["component_count"] = 2
    elif failure == "cleanup": probe["cleanup_verified"] = False
    elif failure == "extra": scene.observed["native_inventory"]["extra"] = "solid"
    elif failure == "missing": scene.observed["objects"] = []
    elif failure == "face_count": body["face_count"] = 0
    else: body["object_type"] = scene.observed["native_inventory"]["compound"] = "sheet"
    with pytest.raises(ValueError): audit(scene)


def test_two_coincident_same_role_assets_cannot_have_invented_unique_native_ownership(scene):
    duplicate = deepcopy(scene.canonical["geometry_assets"][0])
    duplicate["asset_id"] = "ambiguous_duplicate"
    scene.canonical["geometry_assets"].append(duplicate)
    with pytest.raises(ValueError, match="ownership.*ambiguous"):
        audit(scene)


def test_a_whole_native_object_cannot_mix_components_from_distinct_source_assets(scene):
    second = deepcopy(scene.canonical["geometry_assets"][0])
    second.update(asset_id="separate_asset")
    second["transform_matrix4x4"][0][3] = 20.
    second["expected_bounds_mm"] = [[20.,0.,0.],[23.,1.,1.]]
    scene.canonical["geometry_assets"].append(second)
    body = scene.observed["objects"][0]
    body.update(volume_mm3=6., bounds_mm=[[0.,0.,0.],[23.,1.,1.]])
    probe = scene.observed["component_probes"][0]
    shifted = deepcopy(probe["components"])
    for piece in shifted:
        piece["bounds_mm"] = geometry.transformed_bounds(piece["bounds_mm"], second["transform_matrix4x4"])
    probe["components"].extend(shifted)
    probe["component_count"] = 6
    with pytest.raises(ValueError, match="ownership.*missing"):
        audit(scene)


def test_all_native_objects_of_one_multicomponent_asset_are_retained(scene):
    original = scene.observed["objects"][0]
    pieces = scene.observed["component_probes"][0]["components"]
    scene.observed["objects"], scene.observed["component_probes"], scene.observed["native_inventory"] = [], [], {}
    for index, piece in enumerate(pieces):
        body = {**deepcopy(original), "object_name": "piece" + str(index), "object_id": index + 1,
                "bounds_mm": deepcopy(piece["bounds_mm"]), "volume_mm3": piece["volume_mm3"]}
        scene.observed["objects"].append(body)
        scene.observed["native_inventory"][body["object_name"]] = "solid"
        scene.observed["component_probes"].append({"components": [deepcopy(piece)], "component_count": 1,
            "cleanup_verified": True, "originals_modified": False})
    result = audit(scene)
    assert result["mapped_object_count"] == result["mapped_connected_solid_count"] == 3
    assert result["asset_mapping"]["assets"][0]["object_names"] == ["piece0", "piece1", "piece2"]


def test_geometry_records_follow_source_asset_order_without_claiming_historical_native_order(scene):
    second = deepcopy(scene.canonical["geometry_assets"][0])
    second["asset_id"] = "second"
    second["transform_matrix4x4"][0][3] = 20.
    second["expected_bounds_mm"] = [[20.,0.,0.],[23.,1.,1.]]
    scene.canonical["geometry_assets"].append(second)
    body = deepcopy(scene.observed["objects"][0])
    body.update(object_name="current_name_for_second", object_id=2,
                bounds_mm=deepcopy(second["expected_bounds_mm"]))
    probe = deepcopy(scene.observed["component_probes"][0])
    for piece in probe["components"]:
        piece["bounds_mm"] = geometry.transformed_bounds(piece["bounds_mm"], second["transform_matrix4x4"])
    scene.observed["objects"].insert(0, body)
    scene.observed["component_probes"].insert(0, probe)
    scene.observed["native_inventory"] = {"current_name_for_second": "solid", "compound": "solid"}
    result = audit(scene)
    assert [record["name"] for record in result["geometry_records"]] == ["compound", "current_name_for_second"]
    assert result["geometry_record_order"] == "canonical_asset_then_current_native_inventory_order"


@pytest.mark.parametrize("field,value", [("format","step"), ("length_unit","m"),
    ("source_triangle_count",35), ("expected_connected_solids",2), ("expected_volume_mm3",2.)])
def test_source_expectation_fails_closed_before_native_observations(scene,field,value):
    scene.canonical["geometry_assets"][0][field] = value
    with pytest.raises(ValueError): geometry.expected_saved_geometry(scene.canonical)


@pytest.mark.parametrize("field", ["model", "native_material", "expected_transform_matrix4x4", "bounds_tolerance_mm"])
def test_source_expectation_cannot_override_canonical_role_transform_or_tolerances(scene,field):
    expected = geometry.expected_saved_geometry(scene.canonical)
    row = expected["assets"][0]
    if field == "model": row[field] = False
    elif field == "native_material": row[field] = "vacuum"
    elif field == "bounds_tolerance_mm": row[field] = 100.
    else: row[field][0][3] = 10.
    with pytest.raises(ValueError, match="expectation differs"):
        geometry.verify_saved_geometry_pose(scene.canonical, expected, scene.observed)


def test_native_audit_reads_only_originals_and_disposable_geometry_without_material_or_pose_setters(scene):
    native = NativeModeler()
    native.objects["PreparationAir"] = {"id": 77, "bounds": [-8.,-8.,-8.,11.,9.,9.], "volume": 100., "parts": 1}
    original = deepcopy(native.objects)
    result = geometry.audit_saved_geometry_pose(construction_hfss(native), scene.canonical,
                                               nonphysical_object_names=["PreparationAir"])
    assert native.objects == original
    assert result["unmapped_native_objects"] == ["PreparationAir"]
    assert result["current_installed_pose_verified"] is True
    assert result["assets"][0]["component_probes"][0]["cleanup_verified"] is True


def test_pending_tpu_saved_role_must_bind_exact_native_identity_without_promoting_it(scene):
    canonical, _, previous = geometry_fixture("tpu")
    scene.canonical["materials"] = canonical["materials"]
    scene.canonical["geometry_assets"][0].update(material_role="tpu", model=False)
    scene.observed["material_readback"] = previous["material_readback"]
    scene.observed["objects"][0].update(material=geometry.PENDING_TPU, model=False,
        saved_attribute_readback=deepcopy(previous["assets"][0]["objects"][0]["saved_attribute_readback"]))
    result = audit(scene)
    assert result["geometry_records"][0]["model"] is False and result["geometry_records"][0]["solve_inside"] is True
    scene.observed["objects"][0]["saved_attribute_readback"]["native_object_id"] = 999
    with pytest.raises(ValueError, match="saved attributes"):
        audit(scene)
