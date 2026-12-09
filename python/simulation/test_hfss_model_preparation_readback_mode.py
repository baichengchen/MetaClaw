"""One retained native-file proof versus legacy dual proof, without AEDT."""
from copy import deepcopy
from pathlib import Path

import pytest

from simulation.adapters.hfss_construction import data_protocol
from simulation.adapters.hfss_construction import model_preparation as transaction
from simulation.adapters.hfss_construction import model_preparation_cli as cli
from simulation.adapters.hfss_construction import model_preparation_geometry as geometry
from simulation.test_hfss_model_preparation_transaction import model_transaction, ProjectHandle
from simulation.test_hfss_model_preparation_import_diagnostic import support, staging_fixture


def retained_only(state, destination=None):
    return transaction.prepare_one(state.app, state.canonical, state.root / "model.aedt",
        desktop=state.desktop, hfss_factory=state.factory, backend=object(),
        asset_paths={"original": "staged"}, delivery_path=destination or state.root / "retained/model.aedt",
        native_readback_mode="retained_only")


def test_retained_only_saves_both_paths_then_closes_and_freshly_verifies_retained_once(model_transaction,monkeypatch):
    state = model_transaction
    original = deepcopy(state.canonical)
    calls = []
    readback = geometry.readback_geometry
    def observe(*args, **kwargs):
        calls.append(kwargs)
        return {**readback(*args, **kwargs), "connected_components_verified": True}
    monkeypatch.setattr(geometry, "readback_geometry", observe)
    result = retained_only(state)
    source, destination = state.root / "model.aedt", state.root / "retained/model.aedt"
    assert [e[0] for e in state.events] == ["validate", "prepare_geometry", "prepare_em", "save", "save",
        "close", "open", "bind", "read_geometry", "read_em", "close"]
    assert [e[1] for e in state.events if e[0] == "save"] == [str(source.resolve()), str(destination.resolve())]
    assert [e[1] for e in state.events if e[0] == "open"] == [str(destination.resolve())]
    assert len(state.apps) == 1 and state.apps[0] is not state.app and not state.desktop.GetProjectList()
    assert result["accepted"] is True and result["native_readback_mode"] == "retained_only"
    assert result["working_native_readback_performed"] is False
    assert all(key not in result for key in ("reopened_geometry", "reopened_em", "reopened_draft_registry",
                                             "reopened_native_project_path"))
    assert result["native_created"] and result["native_saved"] and result["native_reopened"]
    assert result["native_closed_before_reopen"] and result["reopened_project_closed"]
    assert result["retained_native_closed_before_reopen"] and result["retained_project_closed"]
    assert result["retained_native_reopen_verified"] and result["retained_native_saved"]
    assert result["retained_native_project_path"] == str(destination.resolve())
    assert result["retained_geometry"]["connected_components_verified"] is True
    assert len(calls) == 1 and calls[0].get("verify_connected_components", True) is True
    assert [e[2] for e in state.events if e[0] == "read_em"] == [str(destination.resolve())]
    assert state.canonical == original and result["analyze_calls"] == 0
    assert result["solved"] is False and result["qualified"] is False and not any(result["authorizations"].values())


@pytest.mark.parametrize("mode", [None, False, 0, "unknown", [], {}])
def test_unknown_mode_rejects_before_any_native_or_construction_access(model_transaction,mode):
    state = model_transaction
    with pytest.raises(RuntimeError, match="Unsupported native readback mode"):
        transaction.prepare_one(None, state.canonical, state.root / "model.aedt", desktop=None,
            hfss_factory=None, backend=None, native_readback_mode=mode)
    assert state.events == []


@pytest.mark.parametrize("invalid", ["missing", "relative", "extension", "existing", "same"])
def test_retained_only_requires_new_distinct_absolute_delivery_before_native_access(model_transaction,invalid):
    state = model_transaction
    destination = state.root / "retained/model.aedt"
    if invalid == "missing": destination = None
    elif invalid == "relative": destination = Path("relative.aedt")
    elif invalid == "extension": destination = destination.with_suffix(".json")
    elif invalid == "same": destination = state.root / "model.aedt"
    else:
        destination.parent.mkdir()
        destination.write_bytes(b"preserve existing retained bytes")
    with pytest.raises(RuntimeError):
        transaction.prepare_one(None, state.canonical, state.root / "model.aedt", desktop=None,
            hfss_factory=None, backend=None, delivery_path=destination, native_readback_mode="retained_only")
    assert state.events == []
    if invalid == "existing": assert destination.read_bytes() == b"preserve existing retained bytes"


@pytest.mark.parametrize("fault", ["save", "initial_close", "reopen", "stale_wrapper", "wrong_project",
    "wrong_design", "reopened_geometry", "reopened_em", "unexpected_native", "final_close"])
def test_retained_only_failure_never_promotes_saved_file_to_verified_preparation(model_transaction,fault):
    state = model_transaction
    state.selected["fault"] = state.desktop.fault = fault
    with pytest.raises(Exception) as caught:
        retained_only(state)
    report = caught.value.preparation_receipt
    assert report["accepted"] is False and report["full_contract_verified"] is False
    assert report["native_readback_mode"] == "retained_only" and report["working_native_readback_performed"] is False
    assert report.get("retained_native_reopen_verified", False) is False
    assert "reopened_geometry" not in report and "reopened_em" not in report
    assert report["error"] and report["traceback"] and report["analyze_calls"] == 0


@pytest.mark.parametrize("fault", ["false", "empty", "wrong_saved_path"])
def test_retained_only_save_as_failure_or_wrong_final_identity_is_not_accepted(model_transaction,fault):
    state = model_transaction
    save, count = state.app.save_project, []
    def save_target(path):
        count.append(path)
        if len(count) == 2 and fault == "false": return False
        result = save(path)
        if len(count) == 2 and fault == "empty": Path(path).write_bytes(b"")
        return result
    state.app.save_project = save_target
    if fault == "wrong_saved_path":
        factory = state.factory
        def bind(**kwargs):
            app = factory(**kwargs)
            app.oproject = ProjectHandle(kwargs["project"], state.root / "wrong")
            return app
        state.factory = bind
    with pytest.raises(Exception) as caught:
        retained_only(state)
    report = caught.value.preparation_receipt
    assert report["native_saved"] is True and report["accepted"] is False
    assert report["retained_native_reopen_verified"] is False
    assert (state.root / "model.aedt").read_bytes() == b"FAKE_NATIVE_TEST_ONLY"
    assert sum(e[0] == "read_geometry" for e in state.events) == 0


def test_retained_only_mode_cap_draft_checks_only_final_empty_rf_registry(model_transaction):
    state = model_transaction
    state.selected["geometry_only"] = True
    report = retained_only(state)
    assert report["accepted"] is True and report["full_contract_verified"] is False
    assert report["retained_draft_registry"]["boundaries"] == report["retained_draft_registry"]["setups"] == []
    assert "reopened_draft_registry" not in report and "retained_em" not in report
    assert report["readiness"]["native_setup_definitions_verified"] is False
    assert not any(e[0] in {"prepare_em", "read_em"} for e in state.events)


@pytest.mark.parametrize("fault", ["draft_boundaries", "draft_excitations", "draft_setups"])
def test_retained_only_draft_still_rejects_unexpected_native_rf_definitions(model_transaction,fault):
    state = model_transaction
    state.selected["geometry_only"] = True
    state.desktop.fault = fault
    with pytest.raises(RuntimeError) as caught:
        retained_only(state)
    assert caught.value.preparation_receipt["accepted"] is False


@pytest.mark.parametrize("mode", [None, False, 0, "bad", []])
def test_snapshot_mode_validation_rejects_bad_values_without_native_import(support,mode):
    compilation, modules, _, _ = staging_fixture(support)
    root = support.root / "readback-mode"
    cli.stage_snapshot(compilation, root, module_directory=modules, helper_source="pass\n")
    path = root / "runtime/prep-config.yaml"
    config = data_protocol.loads(path.read_bytes())
    config["native_readback_mode"] = mode
    path.write_text(data_protocol.dumps(config), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Unsupported native readback mode"):
        transaction.validate_snapshot_config(root)
    assert not list(root.rglob("*.aedt"))


def test_snapshot_retained_only_requires_delivery_for_every_case(support):
    compilation, modules, _, _ = staging_fixture(support)
    root = support.root / "readback-delivery"
    cli.stage_snapshot(compilation, root, module_directory=modules, helper_source="pass\n")
    path = root / "runtime/prep-config.yaml"
    config = data_protocol.loads(path.read_bytes())
    config["native_readback_mode"] = "retained_only"
    del config["cases"][0]["retained_project_path"]
    path.write_text(data_protocol.dumps(config), encoding="utf-8")
    with pytest.raises(RuntimeError, match="requires a retained delivery path"):
        transaction.validate_snapshot_config(root)
    assert not list(root.rglob("*.aedt"))
