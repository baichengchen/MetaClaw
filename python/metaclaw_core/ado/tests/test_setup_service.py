"""Synthetic geometry and transport fixtures; no electromagnetic evidence."""
import copy
import json
import pytest

from metaclaw_core.ado.geometry import (TRANSFORM, compile_geometry, eligible_configurations,
    expression, parameter_values, preview_svg, validate_request)
from metaclaw_core.ado.ollama import ModelIntervention, OllamaClient
from metaclaw_core.ado.persistence import ArtifactStore, RevisionConflict, decode, encode
from metaclaw_core.ado.service import AdoService


def library_fixture():
    return [{"id": "synthetic_fixture", "label": "SYNTHETIC_TEST_ONLY", "approved": True,
        "representation": "planar_rectangles", "property_provenance": "synthetic test fixture only",
        "frequency_validity_hz": [2400000000, 7125000000], "assembly_bounds_m": [.05, .05, .002],
        "feed_configuration_id": "fixed_test_feed", "reference_plane": "test_terminal",
        "loss_model": {"conductor": "PEC", "included": ["fixture dielectric"], "omitted": ["conductor loss"]},
        "layers": [{"id": "top", "z_m": 0.0, "thickness_m": .001, "material_id": "fixture_material",
                    "relative_permittivity": 2.0, "loss_tangent": .001, "property_provenance": "test only"}],
        "fixed_rectangles": [{"id": "signal", "layer_id": "top", "net_id": "signal", "bounds_m": [.001, .001, .001, .001]},
                             {"id": "return", "layer_id": "top", "net_id": "return", "bounds_m": [.003, .001, .001, .001]}],
        "protected_regions": [{"bounds_m": [.002, .001, .001, .001]}],
        "editable_regions": [{"bounds_m": [0, 0, .05, .05]}], "nets": ["signal", "return"]}]


def request_fixture():
    return validate_request({"goal": "Synthetic geometry test; no RF claim", "model": "test-local",
        "material_configuration_id": "synthetic_fixture", "feed_configuration_id": "fixed_test_feed", "reference_plane": "test_terminal",
        "coordinate_transform": TRANSFORM, "fabrication": {"minimum_metal_width_m": .0002, "minimum_gap_m": .0002,
        "minimum_protected_region_clearance_m": .0001, "forbidden_regions": []}})


def geometry_fixture():
    return {"schema_version": "ado.geometry.v1", "units": "m", "coordinate_transform": TRANSFORM,
        "material_configuration_id": "synthetic_fixture", "hypothesis": "Synthetic connectivity check; not an antenna result",
        "parameters": [{"id": "radiator_length", "label": "Radiator length", "description": "Editable strip length",
            "unit": "m", "dtype": "continuous", "initial_value": .01, "lower_bound": .005, "upper_bound": .02,
            "group_id": "radiator", "frozen": False}],
        "primitives": [{"id": "strip", "operation": "rectangle", "layer_id": "top", "net_id": "signal",
                        "x": .001, "y": .002, "width": .0008, "height": "radiator_length"}],
        "isolated_regions": [], "topology_regions": []}


def test_constructed_geometry_is_deterministic_and_has_no_solver_readiness():
    args = (geometry_fixture(), request_fixture(), library_fixture())
    first = compile_geometry(*args)
    assert first == compile_geometry(*args)
    assert first["continuous_geometry_valid"]
    assert not first["solver_geometry_ready"] and first["quantization"] is None
    assert len(first["rectangles"]) == 3
    assert '<svg' in preview_svg(first) and 'mm' in preview_svg(first)
    altered = compile_geometry(*args, overrides={"radiator_length": .02})
    assert altered["rectangles"][-1]["bounds_m"][-1] == .02


@pytest.mark.parametrize("source", ["__import__('os')", "x[0]", "x**2", "[x]", "x.__class__", "lambda: x", "x / 0"])
def test_expression_is_bounded_inert_data(source):
    with pytest.raises((ValueError, SyntaxError)):
        expression(source, lambda name: (.01, 1), 1)


def test_dimensions_and_parameter_cycles_are_rejected():
    with pytest.raises(ValueError, match="dimensions"):
        expression("length + 3", lambda key: (.01, 1), 1)
    assert expression("length / 2", lambda key: (.01, 1), 1) == .005
    p = geometry_fixture()["parameters"]
    p[0]["dependent_expression"] = "radiator_length"
    with pytest.raises(ValueError, match="cycle"):
        parameter_values(p)


@pytest.mark.parametrize("change", ["width", "island", "gap", "envelope", "unknown_net", "unknown_layer", "unsupported", "override"])
def test_invalid_geometry_fails_before_mapping(change):
    geometry = geometry_fixture()
    shape = geometry["primitives"][0]
    if change == "width": shape["width"] = .0001
    if change == "island": shape["y"] = .01
    if change == "gap": shape["x"] = .0019
    if change == "envelope": shape["x"] = .0498
    if change == "unknown_net": shape["net_id"] = "invented"
    if change == "unknown_layer": shape["layer_id"] = "invented"
    if change == "unsupported": shape["operation"] = "python"
    overrides = {"radiator_length": .03} if change == "override" else None
    with pytest.raises(ValueError):
        compile_geometry(geometry, request_fixture(), library_fixture(), overrides)


def test_undeclared_islands_cannot_weaken_fixed_nets():
    geometry = geometry_fixture()
    geometry["isolated_regions"] = [{"id": "floating", "net_id": "signal", "bounds_m": [0, 0, .05, .05], "max_components": 9}]
    with pytest.raises(ValueError, match="fixed signal"):
        compile_geometry(geometry, request_fixture(), library_fixture())


@pytest.mark.parametrize("change", ["fixed_outside", "layer_height", "missing_material", "frequency", "unapproved"])
def test_library_data_requires_physical_completeness(change):
    library = library_fixture()
    config = library[0]
    if change == "fixed_outside": config["fixed_rectangles"][0]["bounds_m"][0] = .06
    if change == "layer_height": config["layers"][0]["z_m"] = .004
    if change == "missing_material": del config["layers"][0]["relative_permittivity"]
    if change == "frequency": config["frequency_validity_hz"][1] = 7000000000
    if change == "unapproved": config["approved"] = False
    assert eligible_configurations(library) == []


def test_missing_inputs_export_a_usable_draft_and_block_without_model_or_solver(tmp_path):
    service = AdoService(tmp_path)
    draft = service.create_setup({"goal": "Design the requested antenna"})
    assert draft["status"] == "SETUP_INCOMPLETE"
    assert {b["path"] for b in draft["blockers"]} >= {"fabrication.minimum_gap_m", "material_configuration_id", "geometry"}
    run = service.setup_action(draft["id"], "launch", {"revision": draft["revision"]})
    assert run["status"] == "BLOCKED_CAPABILITY" and not run["timer_started"]
    assert run["active_elapsed_seconds"] == 0 and run["worker_status"] == "NOT_DISPATCHED"
    package = service.store.package(run["id"])
    assert package["scientific_status"] == "UNVERIFIED"
    assert any(name.endswith("summary.md") for name in package["artifacts"])
    destination = service.store.export_directory(run["id"], tmp_path / "export")
    assert (destination / "events.yaml").stat().st_size > 0
    assert service.store.replay(run["id"])["final_state"] == run


def test_revision_conflict_and_setup_approval_binding(tmp_path):
    service = AdoService(tmp_path, library=library_fixture())
    draft = service.create_setup(request_fixture())
    updated = service.setup_action(draft["id"], "update", {"revision": 1, "geometry": geometry_fixture()})
    assert updated["status"] == "GEOMETRY_READY_AWAITING_REVIEW"
    with pytest.raises(RevisionConflict):
        service.setup_action(draft["id"], "approve", {"revision": 1})
    approved = service.setup_action(draft["id"], "approve", {"revision": 2})
    assert approved["approved_revision"] == approved["revision"]
    changed = service.setup_action(draft["id"], "update", {"revision": 3, "geometry": geometry_fixture()})
    assert changed["approved_revision"] is None


def test_explicit_duration_edit_preserves_zero_unstarted_timer(tmp_path):
    service = AdoService(tmp_path)
    setup = service.create_setup({"goal": "fixture"})
    run = service.setup_action(setup["id"], "launch", {"revision": 1})
    edited = service.run_action(run["id"], "duration", {"revision": 1, "duration_seconds": 3600})
    assert edited["remaining_seconds"] == 3600 and not edited["timer_started"]
    assert edited["user_events"][-1]["actor"] == "user"
    assert service.run_action(run["id"], "retry", {"revision": 2})["status"] == "BLOCKED_CAPABILITY"


def test_model_failure_is_saved_with_prior_draft_and_no_retry(tmp_path):
    class Broken:
        calls = 0
        def propose(self, **kwargs):
            self.calls += 1
            raise ModelIntervention("MODEL_UNAVAILABLE", "fixture unavailable")
    model = Broken()
    service = AdoService(tmp_path, model_client=model, library=library_fixture())
    setup = service.create_setup(request_fixture())
    result = service.setup_action(setup["id"], "propose", {"revision": 1})
    assert model.calls == 1 and result["status"] == "SETUP_MODEL_INTERVENTION"
    assert result["model_receipts"][-1]["automatic_retries"] == 0


@pytest.mark.parametrize("reply", [[], {}, {"message": "bad"}, {"message": {}}, {"message": {"content": "{}"}, "done": True, "done_reason": "length"}, {"message": {"content": {}}, "done": True, "done_reason": "stop"}])
def test_malformed_native_model_output_is_typed_intervention(reply):
    def transport(path, body, timeout):
        return {"models": [{"name": "fixture"}]} if path == "/api/tags" else reply
    client = OllamaClient("http://localhost:11434", synthetic_transport=True, transport=transport)
    with pytest.raises(ModelIntervention):
        client.propose(role="search", model="fixture", evidence={}, schema={})


def test_model_is_local_installed_and_timeout_includes_catalog():
    calls = []
    def transport(path, body, timeout):
        calls.append((path, timeout))
        return {"models": [{"name": "fixture"}]} if path == "/api/tags" else {"done": True, "done_reason": "stop", "message": {"content": "{}"}}
    client = OllamaClient("http://127.0.0.1:11434", synthetic_transport=True, transport=transport)
    client.propose(role="search", model="fixture", evidence={}, schema={}, timeout_seconds=.2)
    assert all(t <= .2 for _, t in calls)
    with pytest.raises(ModelIntervention, match="installed"):
        client.propose(role="search", model="not-installed", evidence={}, schema={})
    with pytest.raises(ModelIntervention, match="local"):
        OllamaClient("https://example.com")


def test_checkpoint_duplicate_keys_and_path_traversal_are_rejected(tmp_path):
    with pytest.raises(ValueError): decode('{"revision":1,"revision":2}')
    store = ArtifactStore(tmp_path)
    with pytest.raises(ValueError): store.save("setup", {"id": "../../escape"}, None, "CREATE")
    with pytest.raises(ValueError): store.save("setup", {"id": "safe"}, None, "CREATE", {"../outside.json": {}})
    with pytest.raises(KeyError): store.get("safe")


def test_real_advisor_schema_and_authorization_are_one_closed_operation():
    from metaclaw_core.ado.contracts import ProposalContext, Stage
    from metaclaw_core.ado.ollama import OllamaAdvisor
    context = ProposalContext("ado-state-5", Stage.PARAMETER_SEARCH, frozenset({"batch-1"}))
    proposal = {"schema_version": "ado.action.v1", "state_revision": context.state_revision, "stage": context.stage.value,
                "operation": "CONTINUE", "evidence_ids": ["batch-1"], "hypothesis": "Hold the same strategy for the second comparison batch",
                "expected_metric_id": "matching", "experiment_rule_id": "TWO_BATCH_COMPARE_V1", "explanation": "A bounded experiment is pending."}
    calls, receipts = [], []
    def transport(path, body, timeout):
        if path == "/api/tags":
            return {"models": [{"name": "fixture"}]}
        calls.append(body)
        return {"done": True, "done_reason": "stop", "message": {"content": encode(proposal)}}
    advisor = OllamaAdvisor(OllamaClient("http://localhost:11434", synthetic_transport=True, transport=transport), "fixture", receipt_sink=receipts.append)
    assert advisor.review({"decision_index": 8}, context, 20) == proposal
    assert "format" not in calls[0]
    assert decode(calls[0]["messages"][1]["content"])["response_schema"]["properties"]["operation"] == {"const": "CONTINUE"}
    assert receipts[0]["prompt_version"] == "ado.search.v2"
    assert calls[0]["stream"] is False and receipts[0]["automatic_retries"] == 0
    restored = OllamaAdvisor(OllamaClient("http://localhost:11434", synthetic_transport=True, transport=transport), "fixture")
    restored.review({"decision_index": 8}, context, 20)
    assert calls[0]["options"]["seed"] == calls[1]["options"]["seed"]
    proposal["shell"] = "forbidden"
    with pytest.raises(ValueError, match="unknown fields"):
        advisor.review({"decision_index": 9}, context, 20)


def test_repeat_launch_cannot_reuse_stale_revision(tmp_path):
    service = AdoService(tmp_path)
    setup = service.create_setup({"goal": "fixture"})
    service.setup_action(setup["id"], "launch", {"revision": 1})
    with pytest.raises(RevisionConflict):
        service.setup_action(setup["id"], "launch", {"revision": 1})


@pytest.mark.parametrize("batch,population,expected,origin", [(32, None, 48, "existing_repository"), (64, None, 66, "spec_default"), (16, 100, 100, "user")])
def test_population_is_distinct_from_review_batch_and_records_origin(tmp_path, batch, population, expected, origin):
    service = AdoService(tmp_path)
    setup = service.create_setup({"goal": "Population configuration test", "candidates_per_review": batch, "population_size": population})
    run = service.setup_action(setup["id"], "launch", {"revision": setup["revision"]})
    assert run["resolved_config"]["population_size"] == expected
    assert run["resolved_config"]["logical_batch_size"] == batch
    assert dict(run["resolved_config"]["origins"])["population_size"] == origin
    assert run["status"] == "BLOCKED_CAPABILITY" and not run["timer_started"]


@pytest.mark.parametrize("population", [True, 33, 34.0, "64", -1])
def test_invalid_population_rejected_before_setup_is_saved(population):
    with pytest.raises(ValueError, match="population_size"):
        validate_request({"goal": "Population validation", "candidates_per_review": 32, "population_size": population})


def test_narrow_shared_connection_is_not_a_valid_fabrication_width():
    geometry = geometry_fixture()
    geometry["primitives"][0]["x"] = .00021
    with pytest.raises(ValueError, match="connection width"):
        compile_geometry(geometry, request_fixture(), library_fixture())


@pytest.mark.parametrize("region", ["editable_regions", "protected_regions"])
def test_registered_regions_must_fit_actual_assembly_not_just_demo_envelope(region):
    library = library_fixture()
    library[0]["assembly_bounds_m"] = [.005, .005, .002]
    library[0]["editable_regions"] = [{"bounds_m": [0, 0, .005, .005]}]
    library[0][region][0]["bounds_m"] = [0, 0, .05, .05]
    assert eligible_configurations(library) == []
    assert not compile_geometry(geometry_fixture(), request_fixture(), library)["continuous_geometry_valid"]


def test_nontext_ollama_content_leaves_saved_intervention_not_generating(tmp_path):
    def transport(path, body, timeout):
        return {"models": [{"name": "test-local"}]} if path == "/api/tags" else {"done": True, "done_reason": "stop", "message": {"content": {}}}
    service = AdoService(tmp_path, model_client=OllamaClient("http://localhost:11434", synthetic_transport=True, transport=transport), library=library_fixture())
    setup = service.create_setup(request_fixture())
    result = service.setup_action(setup["id"], "propose", {"revision": setup["revision"]})
    assert result["status"] == "SETUP_MODEL_INTERVENTION"
    assert service.store.get(setup["id"])["status"] == "SETUP_MODEL_INTERVENTION"
    assert result["model_receipts"][-1]["failure"]["code"] == "MODEL_OUTPUT_INVALID"
