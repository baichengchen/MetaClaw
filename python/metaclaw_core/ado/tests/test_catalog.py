"""Catalog selection is structural metadata, never a numerical result."""
import copy
import json
from pathlib import Path

import pytest

from metaclaw_core.ado.catalog import RegisteredCatalog, planar_choices, surface_choice
from metaclaw_core.ado.geometry import eligible_configurations, validate_request
from metaclaw_core.ado.service import AdoService
from metaclaw_core.ado.tests.test_setup_service import library_fixture, request_fixture, geometry_fixture


def contract_fixture():
    # Retained native input metadata only; no RF arrays are used by this test.
    fixture = Path(__file__).resolve().parents[4] / "demos/metaRayBan_antenna/site/tests/fixtures/metamaterial-surface3d-v3-native-result.json"
    return json.loads(fixture.read_text(encoding="utf-8"))["contract"]


def provider_fixture():
    return {"contracts": [contract_fixture()], "source_endpoint": "http://127.0.0.1:8794/surface3d/status"}


def test_real_registered_assembly_is_visible_without_qualifying_ado(tmp_path):
    service = AdoService(tmp_path, catalog_provider=provider_fixture)
    entry, = service.materials()["configurations"]
    assert entry["assembly_bounds_m"] == [.02, .02, .006]
    assert entry["registered_sweep_hz"] == [1000000000, 7000000000]
    assert entry["registered_frequency_count"] == 121
    assert entry["material_regions"][0]["relative_permittivity"] == 4.3
    assert entry["material_regions"][1]["relative_permittivity"] == 2.65
    assert entry["reference_plane"] == "physical_gap"
    assert entry["approved"] is False and entry["ado_search_ready"] is False
    assert entry["geometry_setup_compatible"] is False
    assert {b["code"] for b in entry["execution_blockers"]} >= {
        "ASSEMBLY_ENVELOPE_EXCEEDED", "BANK_FREQUENCY_COVERAGE_INCOMPLETE", "GEOMETRY_REPRESENTATION_UNSUPPORTED", "BLOCKED_CAPABILITY"}
    assert "frequency_validity_hz" not in entry
    assert entry["physical_contract"] == contract_fixture()


def test_selection_saves_exact_snapshot_and_keeps_fabrication_unknown(tmp_path):
    service = AdoService(tmp_path, catalog_provider=provider_fixture)
    entry, = service.materials()["configurations"]
    request = {k: entry[k] for k in ("feed_configuration_id", "reference_plane")}
    request.update(goal="Retain registered assembly for review", material_configuration_id=entry["id"])
    setup = service.create_setup(request)
    assert setup["configuration_snapshot"] == entry
    assert all(v is None for v in setup["request"]["fabrication"].values())
    assert not any(b["path"] == "material_configuration_id" and b["code"] == "SETUP_INCOMPLETE" for b in setup["blockers"])
    assert any(b["code"] == "ASSEMBLY_ENVELOPE_EXCEEDED" for b in setup["blockers"])
    exported = service.store.package(setup["id"])
    assert exported["state"]["configuration_snapshot"]["physical_contract"] == contract_fixture()
    proposed = service.setup_action(setup["id"], "propose", {"revision": setup["revision"]})
    assert proposed["model_receipts"] == [] and proposed["geometry"] is None
    run = service.setup_action(setup["id"], "launch", {"revision": proposed["revision"]})
    assert run["status"] == "BLOCKED_CAPABILITY" and run["worker_status"] == "NOT_DISPATCHED"
    assert run["setup"]["configuration_snapshot"] == entry


def test_identity_survives_restart_but_changes_for_exact_contract_or_connection(tmp_path):
    state = provider_fixture()
    service = AdoService(tmp_path, catalog_provider=lambda: state)
    first, = service.materials()["configurations"]
    second, = AdoService(tmp_path, catalog_provider=lambda: copy.deepcopy(state)).materials()["configurations"]
    assert first["id"] == second["id"]
    state["contracts"][0]["port"]["reference_impedance_ohm"] = 75
    changed, = service.materials()["configurations"]
    assert changed["id"] != first["id"]
    state["source_endpoint"] = "http://127.0.0.1:8796/surface3d/status"
    other, = service.materials()["configurations"]
    assert other["id"] not in {first["id"], changed["id"]}


def test_disconnected_registration_cannot_replace_or_discard_saved_snapshot(tmp_path):
    state = provider_fixture()
    service = AdoService(tmp_path, catalog_provider=lambda: state)
    entry, = service.materials()["configurations"]
    setup = service.create_setup({"goal": "Keep input", "material_configuration_id": entry["id"],
                                  "feed_configuration_id": entry["feed_configuration_id"], "reference_plane": entry["reference_plane"]})
    state["contracts"] = []
    refreshed = service.setup_action(setup["id"], "validate", {"revision": setup["revision"]})
    assert refreshed["configuration_snapshot"] == entry
    assert any(b["code"] == "CONFIGURATION_UNAVAILABLE" for b in refreshed["blockers"])
    request = {**refreshed["request"], "material_configuration_id": "another_unavailable_configuration"}
    changed = service.setup_action(setup["id"], "update", {"revision": refreshed["revision"], "request": request})
    assert changed["configuration_snapshot"] is None


def test_planar_catalog_selection_is_separate_from_execution_admission():
    original = library_fixture()
    choices, failures = planar_choices(original)
    assert not failures and choices[0]["geometry_setup_compatible"]
    assert eligible_configurations(original) == original
    original[0]["frequency_validity_hz"] = [1000000000, 7000000000]
    original[0]["assembly_bounds_m"][2] = .006
    choices, failures = planar_choices(original)
    assert not failures and len(choices) == 1
    assert not choices[0]["geometry_setup_compatible"] and not eligible_configurations(original)


@pytest.mark.parametrize("change", ["schema", "nan", "missing_port", "reversed_region", "frequencies", "native_type"])
def test_malformed_worker_metadata_is_not_a_selectable_configuration(tmp_path, change):
    state = provider_fixture()
    contract = state["contracts"][0]
    if change == "schema": contract["schema"] = "unknown"
    if change == "nan": contract["material_boxes"][0][6] = float("nan")
    if change == "missing_port": contract["port"].pop("reference_plane")
    if change == "reversed_region": contract["material_boxes"][0][0] = 100
    if change == "frequencies": contract["native_definition"]["frequencies_hz"] = [1, 1]
    if change == "native_type": contract["native_definition"] = []
    result = AdoService(tmp_path, catalog_provider=lambda: state).materials()
    assert result["configurations"] == []
    assert result["blockers"][0]["code"] == "CONFIGURATION_SOURCE_UNAVAILABLE"


def test_registered_surface_never_enters_approved_planar_compiler(tmp_path):
    entry, = AdoService(tmp_path, catalog_provider=provider_fixture).materials()["configurations"]
    assert eligible_configurations([entry]) == []
    assert entry["feed_configuration_id"].startswith(entry["id"])


def test_worker_failure_preserves_independent_configured_planar_library(tmp_path):
    def unavailable(): raise OSError("Worker offline")
    result = AdoService(tmp_path, library=library_fixture(), catalog_provider=unavailable).materials()
    assert result["configurations"][0]["id"] == "synthetic_fixture"
    assert result["blockers"][0]["code"] == "CONFIGURATION_SOURCE_UNAVAILABLE"


def test_saved_planar_physics_is_pinned_across_library_change_and_proposal(tmp_path):
    class NoModel:
        def propose(self, **kwargs): pytest.fail("Changed physical context must block inference")
    service = AdoService(tmp_path, library=library_fixture(), model_client=NoModel())
    setup = service.create_setup(request_fixture())
    setup = service.setup_action(setup["id"], "update", {"revision": setup["revision"], "geometry": geometry_fixture()})
    original = copy.deepcopy(setup["configuration_snapshot"])
    service.library[0]["layers"][0]["relative_permittivity"] = 9.0
    for action in ("validate", "propose"):
        setup = service.setup_action(setup["id"], action, {"revision": setup["revision"]})
        assert setup["configuration_snapshot"] == original
        assert setup["compiled"] is None and setup["preview_svg"] is None
        assert any(b["code"] == "CONFIGURATION_CHANGED" for b in setup["blockers"])
    with pytest.raises(ValueError, match="unresolved"):
        service.setup_action(setup["id"], "approve", {"revision": setup["revision"]})
    with pytest.raises(ValueError, match="geometry must be an object"):
        service.setup_action(setup["id"], "update", {"revision": setup["revision"], "geometry": []})
    assert service.store.get(setup["id"])["revision"] == setup["revision"]
    fresh = service.create_setup(request_fixture())
    assert fresh["configuration_snapshot"]["layers"][0]["relative_permittivity"] == 9.0


@pytest.mark.parametrize("field,value", [("notes", {}), ("fixed_rectangles", [None])])
def test_malformed_planar_entries_do_not_break_other_catalog_choices(field, value):
    invalid = copy.deepcopy(library_fixture()[0])
    invalid[field] = value
    entries, rejected = planar_choices([invalid, *library_fixture()])
    assert len(entries) == len(rejected) == 1
