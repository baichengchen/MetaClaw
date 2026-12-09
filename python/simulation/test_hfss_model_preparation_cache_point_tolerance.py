"""Explicit source-only raw import experiment; no AEDT process is launched."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from simulation.adapters.hfss_construction import data_protocol
from simulation.adapters.hfss_construction import model_preparation as worker
from simulation.adapters.hfss_construction import model_preparation_cli as cli
from simulation.test_hfss_model_preparation_asset_cache import environment, clipboard_lock, import_asset
from simulation.test_hfss_model_preparation_cache_integration import source_contracts, construct
from simulation.test_hfss_model_preparation_import_diagnostic import support, staging_fixture


ORDINARY = {"healing": False, "input_file_unit": "mm", "reduce_stl": False, "merge_planar_faces": False}
RAW = {**ORDINARY, "point_coincidence_tolerance": 1e-9}


def raw_backend(environment, monkeypatch, *, object_type="solid"):
    """Mimic the authoritative callback boundary and observe the actual modeler call."""
    original = environment.backend.create_imported_cad
    calls = []
    def registered(app, node, frames, materials, unit, simir, input_directory, *, native_importer):
        def native(path, **options):
            assert Path(path) == Path(node["geometry"]["asset"]["path"])
            calls.append(deepcopy(options))
            result = original(app, node, frames, materials, unit, simir, input_directory)
            for name in result["imported_names"]:
                app.bodies[name]["object_type"] = object_type
            return True
        monkeypatch.setattr(app.modeler, "import_3d_cad", native, raising=False)
        proof = native_importer(app, node, Path(node["geometry"]["asset"]["path"]), deepcopy(ORDINARY))
        return {"imported_names": proof["assignment"], "verified": True, "alternate_construction": proof,
                "import_call": deepcopy(ORDINARY)}
    monkeypatch.setattr(environment.backend, "create_imported_cad", registered)
    return calls


def test_explicit_raw_tolerance_reaches_native_call_key_and_evidence_without_altering_geometry_gates(environment, monkeypatch):
    actual_calls = raw_backend(environment, monkeypatch)
    cache = environment.make(point_coincidence_tolerance=1e-9)
    first = import_asset(cache, environment)
    second = import_asset(cache, environment)
    assert actual_calls == [RAW] and second["cache_hit"] is True
    assert first["source_connected_components_verified"] is True
    assert first["actual_import_call"] == first["copy_event"]["actual_import_call"] == RAW
    assert first["native_import_interpretation"] == {"point_coincidence_tolerance": 1e-9, "units_documented": False}
    entry = next(iter(cache.entries.values()))
    assert entry["import_call"] == RAW and ("point_coincidence_tolerance", 1e-9) in entry["key"][2]
    assert entry["registration"]["alternate_construction"]["actual_import_call"] == RAW
    assert entry["registration"]["alternate_construction"]["source_geometry_equivalence_verified"] is False
    assert entry["component_comparison"] and entry["objects"][0]["volume_mm3"] == pytest.approx(1/6)
    assert first["target_material_assignment_pending"] and first["target_one_time_transform_pending"]
    assert first["ordinary_target_reopen_validation_still_required"]


def test_default_path_keeps_the_existing_backend_signature_import_key_and_receipt_shape(environment):
    cache = environment.make()
    result = import_asset(cache, environment)
    assert environment.backend.calls == 1
    assert next(iter(cache.entries.values()))["import_call"] == ORDINARY
    assert "native_import_interpretation" not in result and "actual_import_call" not in result
    assert "actual_import_call" not in result["copy_event"]


@pytest.mark.parametrize("value", [False, True, 0, 1, 1e-6, 1e-8, "1e-9", float("nan"), float("inf"), {}])
def test_other_raw_tolerances_refuse_before_any_import(environment, value):
    with pytest.raises(RuntimeError, match="explicit diagnostic raw point"):
        environment.make(point_coincidence_tolerance=value)
    assert environment.backend.calls == 0 and not environment.support.bodies and not environment.target.bodies


@pytest.mark.parametrize("selection", [None, 1e-9])
def test_canonical_importer_arguments_cannot_smuggle_in_a_raw_tolerance(environment, selection):
    cache = environment.make(point_coincidence_tolerance=selection)
    with pytest.raises(RuntimeError, match="preserve exact"):
        import_asset(cache, environment, options=RAW)
    assert not environment.support.bodies and not environment.target.bodies


def test_selected_raw_tolerance_still_rejects_a_native_sheet_and_retains_the_real_inventory(environment, monkeypatch):
    calls = raw_backend(environment, monkeypatch, object_type="sheet")
    cache = environment.make(point_coincidence_tolerance=1e-9)
    with pytest.raises(RuntimeError, match="positive-solid inventory") as failure:
        import_asset(cache, environment)
    diagnostic = failure.value.hfss_cache_cold_import_diagnostic
    assert calls == [RAW] and diagnostic["import_call"] == RAW
    assert set(diagnostic["native_inventory_before_cleanup"].values()) == {"sheet"}
    assert diagnostic["native_equivalence_verified"] is False and diagnostic["cleanup_verified"] is True
    assert not environment.target.bodies and not cache.entries


@pytest.mark.parametrize("extended", [False, True])
def test_common_constructor_forwards_raw_tolerance_only_for_the_extended_source_probe(source_contracts, extended):
    state = source_contracts
    state.config["native_diagnostic"] = {"kind": "native_source_cache_probe", "asset_id": "NW_LOWER"}
    if extended:
        state.config["native_diagnostic"].update(point_coincidence_tolerance=1e-9,
            source_coordinate_frame="identity", verify_native_facets=True)
    original = deepcopy(state.config)
    result = construct(state)
    assert state.config == original
    assert ("point_coincidence_tolerance" in result.kwargs) is extended
    if extended:
        assert result.kwargs["point_coincidence_tolerance"] == 1e-9


def staged_source_probe(support):
    compilation, modules, _, original = staging_fixture(support)
    root = support.root / "raw-source-probe"
    cli.stage_snapshot(compilation, root, module_directory=modules, helper_source="pass\n", native_asset_cache=True)
    path = root / "runtime/prep-config.yaml"
    config = data_protocol.loads(path.read_bytes())
    canonical = json.loads(original.read_text())
    descriptor = {"kind": "native_source_cache_probe", "asset_id": canonical["geometry_assets"][0]["asset_id"]}
    config["native_diagnostic"] = descriptor
    return root, path, config, descriptor


@pytest.mark.parametrize("extended", [False, True])
def test_snapshot_accepts_only_the_explicit_descriptor_forms_before_native_launch(support, extended):
    root, path, config, descriptor = staged_source_probe(support)
    if extended:
        descriptor.update(point_coincidence_tolerance=1e-9, source_coordinate_frame="identity", verify_native_facets=True)
    path.write_text(data_protocol.dumps(config), encoding="utf-8")
    assert worker.validate_snapshot_config(root)["native_diagnostic"] == descriptor
    assert not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("change", ["partial", "extra", "bool", "string", "default_tolerance", "wrong_frame", "unverified_facets"])
def test_descriptor_drift_is_rejected_before_desktop_or_geometry_creation(support, change):
    root, path, config, descriptor = staged_source_probe(support)
    descriptor.update(point_coincidence_tolerance=1e-9, source_coordinate_frame="identity", verify_native_facets=True)
    if change == "partial": descriptor.pop("verify_native_facets")
    elif change == "extra": descriptor["heal"] = False
    elif change == "bool": descriptor["point_coincidence_tolerance"] = True
    elif change == "string": descriptor["point_coincidence_tolerance"] = "1e-9"
    elif change == "default_tolerance": descriptor["point_coincidence_tolerance"] = 1e-6
    elif change == "wrong_frame": descriptor["source_coordinate_frame"] = "assembly"
    elif change == "unverified_facets": descriptor["verify_native_facets"] = False
    path.write_text(data_protocol.dumps(config), encoding="utf-8")
    with pytest.raises(RuntimeError, match="source-cache diagnostic descriptor"):
        worker.validate_snapshot_config(root)
    assert not list(root.rglob("*.aedt"))
