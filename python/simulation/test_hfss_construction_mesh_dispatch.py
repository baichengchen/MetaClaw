"""Refuse oversized geometry before a native import, copy, or scene edit."""
from pathlib import Path

import pytest

from simulation.adapters.hfss_construction import geometry, model_preparation_geometry
from simulation.adapters.hfss_construction.backend import load_backend
from simulation.test_hfss_construction_geometry_session import boolean_input, geometry_context
from simulation.test_hfss_construction_mesh_budget import mesh_scratch, write_prism
from simulation.test_hfss_model_preparation_asset_cache import environment, import_asset
from simulation.test_hfss_model_preparation_finite_reference_geometry import scenario, run


@pytest.fixture
def oversized(mesh_scratch):
    path = mesh_scratch / "dense.stl"
    assert write_prism(path, 5, 2_000) == 20_010
    return path


def test_canonical_scene_checks_all_staged_sources_before_native_access(oversized):
    # A STEP preceding the STL must never reach the backend for this scene.
    canonical = {"schema": "metaclaw.hfss_model_preparation/1", "geometry_assets": [
        {"asset_id": "first", "format": "step", "path": "first.step"},
        {"asset_id": "second", "format": "stl", "path": "source.stl"},
    ]}
    with pytest.raises(ValueError, match="20010 STL triangles"):
        model_preparation_geometry.prepare_geometry(object(), canonical, backend=object(),
                                                    asset_paths={"source.stl": str(oversized)})


def test_generic_scene_checks_late_stl_before_building_first_primitive(oversized):
    scene = boolean_input()
    scene["nodes"].append({"id": "import", "geometry": {
        "kind": "imported_asset", "asset": {"format": "STL", "path": oversized.name}}})
    context = geometry_context(scene, oversized.parent)
    with pytest.raises(ValueError, match="20010 STL triangles"):
        geometry.apply(object(), scene, object(), context)
    assert context["observed_phases"] == []


def test_standalone_helper_refuses_without_accessing_modeler(oversized):
    asset = {"format": "stl", "path": oversized.name, "import_options": {"length_unit": "mm"}}
    node = {"id": "dense", "geometry": {"kind": "imported_asset", "asset": asset}}
    with pytest.raises(ValueError, match="20010 STL triangles"):
        load_backend().create_imported_cad(object(), node, {}, {}, "mm", {}, oversized.parent)


def test_cold_cache_refuses_before_any_native_import(environment):
    cache = environment.make()
    write_prism(environment.first, 5, 2_000)
    with pytest.raises(ValueError, match="20010 STL triangles"):
        import_asset(cache, environment)
    assert environment.backend.calls == 0
    assert not environment.support.bodies and not environment.target.bodies


def test_reference_replacement_refuses_before_deleting_donor_objects(scenario):
    case = scenario("FINITE_DMP00", "FINITE_DMP01")
    attachment = case.canonical["geometry_assets"][-1]
    write_prism(Path(case.paths[attachment["path"]]), 5, 2_000)
    before = set(case.hfss.modeler.objects)
    with pytest.raises(ValueError, match="20010 STL triangles"):
        run(case)
    assert set(case.hfss.modeler.objects) == before
    assert case.hfss.modeler.events == case.backend.events == []
