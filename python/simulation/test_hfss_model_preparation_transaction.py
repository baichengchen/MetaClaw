"""No-launch prepare-only transaction and actual native-call boundary guards."""
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation as transaction
from simulation.adapters.hfss_construction import model_preparation_em as em
from simulation.adapters.hfss_construction import model_preparation_geometry as geometry
from simulation.adapters.hfss_construction import units
from simulation.adapters.hfss_construction import batch_worker, dataset_export
from simulation.adapters.hfss_construction import model_preparation_contract as contract
from simulation.adapters.hfss_construction import model_preparation_draft_metadata as metadata


class FakeNativeWrapper:
    def __init__(self):
        self.objectID = 123
        self.forwarded = []

    def __Invoke__(self, name, arguments):
        self.forwarded.append((name, arguments))
        return (name, arguments)


@pytest.mark.parametrize("method", ["Analyze", "ANALYZEALL", "AnalyzeSetup", "AnalyzeInBatch",
    "AnalyzeSomethingFuture", "Solve", "SolveSetup", "SolveAll", "SolveInBatch",
    "SolveOptimetricsSetup", "GenerateMesh", "RunHPCAndAnalysis"])
def test_no_analyze_guard_blocks_native_call_before_original_dll_boundary(method):
    stream, native = io.StringIO(), FakeNativeWrapper()
    trace = transaction.NativeCallTrace(stream)
    trace.case_id = "UC_BASELINE"
    with trace.installed(FakeNativeWrapper):
        with pytest.raises(transaction.PrepareOnlyViolation):
            native.__Invoke__(method, ("DO_NOT_RECORD_ARGUMENT",))
    assert native.forwarded == []
    assert trace.summary()["analyze_calls"] == 0
    assert len(trace.summary()["blocked_analysis_attempts"]) == 1
    recorded = json.loads(stream.getvalue())
    assert recorded["method"] == method and recorded["case_id"] == "UC_BASELINE"
    assert "DO_NOT_RECORD_ARGUMENT" not in stream.getvalue()


@pytest.mark.parametrize("method", ["GetName", "GetPropertyValue", "CreateBox", "Import",
    "EditFloquetPort", "AssignFloquetPort", "EditSources", "InsertSetup", "SaveAs", "OpenProject", "CloseProject"])
def test_prepare_native_guard_forwards_only_allowed_operations_and_counts_them(method):
    stream, native = io.StringIO(), FakeNativeWrapper()
    trace = transaction.NativeCallTrace(stream)
    original = FakeNativeWrapper.__Invoke__
    with trace.installed(FakeNativeWrapper):
        assert native.__Invoke__(method, (1, 2)) == (method, (1, 2))
        assert native.__Invoke__(method, ()) == (method, ())
    assert FakeNativeWrapper.__Invoke__ is original
    assert native.forwarded == [(method, (1, 2)), (method, ())]
    assert trace.summary()["native_method_counts"][method] == 2
    assert trace.summary()["blocked_analysis_attempts"] == []


def test_native_guard_restores_exact_invocation_method_on_exception_and_refuses_nested_install():
    original = FakeNativeWrapper.__Invoke__
    first, second = transaction.NativeCallTrace(io.StringIO()), transaction.NativeCallTrace(io.StringIO())
    with pytest.raises(RuntimeError, match="fixture failure"):
        with first.installed(FakeNativeWrapper):
            with pytest.raises(RuntimeError, match="already installed"):
                with second.installed(FakeNativeWrapper):
                    pytest.fail("Nested native hook was admitted")
            raise RuntimeError("fixture failure")
    assert FakeNativeWrapper.__Invoke__ is original


class ProjectHandle:
    def __init__(self, name, path=None):
        self.name, self.closed = name, False
        self.path = Path(path) if path is not None else Path.cwd()

    def GetName(self):
        if self.closed:
            raise RuntimeError("GetName called on closed native project")
        return self.name

    def GetPath(self):
        if self.closed:
            raise RuntimeError("GetPath called on closed native project")
        return str(self.path)


class FakeDesktop:
    port = 50052
    aedt_process_id = 100

    def __init__(self, events, fault=None):
        self.odesktop, self.events, self.fault = self, events, fault
        self.projects = {"initial": ProjectHandle("initial")}
        self.close_count = 0
        self.open_count = 0

    def GetProjectList(self):
        return list(self.projects)

    def CloseProject(self, name):
        self.events.append(("close", name))
        self.close_count += 1
        if self.fault == "initial_close" and self.close_count == 1:
            return
        if self.fault == "final_close" and self.close_count == 2:
            return
        if self.fault == "retained_close" and self.close_count == 3:
            return
        if self.fault == "retained_final_close" and self.close_count == 4:
            return
        self.projects.pop(name).closed = True

    def OpenProject(self, path):
        self.events.append(("open", str(path)))
        self.open_count += 1
        if self.fault == "reopen":
            return None
        if self.fault == "retained_working_reopen" and self.open_count == 2:
            return None
        if self.fault == "retained_reopen" and self.open_count == 3:
            return None
        assert Path(path).is_file()
        handle = ProjectHandle(Path(path).stem, Path(path).parent)
        self.projects[handle.name] = handle
        return handle


class FakeHfss:
    def __init__(self, desktop, events, project="initial", *, fresh=False):
        self.desktop_class, self.events, self.fresh = desktop, events, fresh
        self.modeler = SimpleNamespace(object_names=[])
        self.oproject = desktop.projects[project]
        self.odesign = SimpleNamespace(GetName=lambda: "CaseModel")
        self.solution_type = "DrivenModal"
        self.oboundary = SimpleNamespace(GetBoundaries=lambda: ["unexpected"] if desktop.fault == "draft_boundaries" else [],
                                         GetExcitations=lambda: ["P1:1"] if desktop.fault == "draft_excitations" else [])
        self.oanalysis = SimpleNamespace(GetSetups=lambda: ["Pilot81"] if desktop.fault == "draft_setups" else [])

    def save_project(self, path):
        self.events.append(("save", str(path)))
        if self.desktop_class.fault == "save":
            return False
        if self.desktop_class.fault == "retained_save" and self.fresh:
            return False
        empty = self.desktop_class.fault == "empty_save" or self.desktop_class.fault == "retained_empty_save" and self.fresh
        Path(path).write_bytes(b"" if empty else b"FAKE_NATIVE_TEST_ONLY")
        old_name = self.oproject.name
        self.oproject.name = Path(path).stem
        self.oproject.path = Path(path).parent
        self.desktop_class.projects[self.oproject.name] = self.desktop_class.projects.pop(old_name)
        return True

    def analyze_setup(self, *args, **kwargs):
        raise AssertionError("Analyze must never be reached by the preparation transaction")


@pytest.fixture
def model_transaction(monkeypatch):
    root = Path(__file__).parents[2] / "tmp"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hfss-prep-transaction-", dir=root) as folder:
        events, apps, selected = [], [], {"fault": None, "geometry_only": False, "phase_pending": False}
        desktop = FakeDesktop(events)
        app = FakeHfss(desktop, events)
        canonical = {"model_id": "FG_BASELINE", "readiness": {"native_created": False,
            "native_reopen_verified": False, "setup_ready": False, "solve_ready": False,
            "material_ready": False, "solve_blockers": ["electrical_contacts_pending", "tpu_rf_pending"]}}
        mapping = {"assets": [{"asset_id": "guard", "object_names": ["whole1", "whole2"]}]}
        def validate(value):
            assert value == canonical
            events.append(("validate", value["model_id"]))
        def prepare_geometry(hfss, value, **options):
            assert hfss is app and value is canonical
            assert options["asset_paths"] == {"original": "staged"}
            events.append(("prepare_geometry", id(hfss)))
            if selected["fault"] == "geometry": raise RuntimeError("construction geometry failed")
            return {"asset_mapping": deepcopy(mapping), "accepted": True}
        def prepare_em(hfss, value, names, **options):
            assert hfss is app and value is canonical
            assert names == ["whole1", "whole2"]
            events.append(("prepare_em", id(hfss)))
            if selected["fault"] == "em": raise RuntimeError("construction EM failed")
            return {"accepted": True, "native_source_names": ["source"], "region": {"name": "PreparationAir"},
                    "basis_phase_calibration_pending": selected["phase_pending"]}
        def read_geometry(hfss, value, read_mapping, **options):
            assert hfss is apps[-1] and hfss is not app and hfss.fresh
            assert read_mapping == mapping and value is canonical
            events.append(("read_geometry", id(hfss)))
            if selected["fault"] == "reopened_geometry": raise RuntimeError("independent geometry failed")
            if selected["fault"] == "retained_geometry" and sum(e[0] == "read_geometry" for e in events) == 2:
                raise RuntimeError("independent retained geometry failed")
            unmapped = ([] if selected["fault"] == "missing_exterior" else ["PreparationAir", "unexpected_solid"]
                        if selected["fault"] == "unexpected_native" or selected["fault"] == "retained_unexpected_native"
                        and sum(e[0] == "read_geometry" for e in events) == 2 else ["PreparationAir"])
            if selected["geometry_only"]: unmapped = []
            return {"accepted": True, "unmapped_native_objects": unmapped}
        def read_em(hfss, value, construction, **options):
            assert hfss is apps[-1] and hfss is not app and hfss.fresh
            assert construction["accepted"] is True and Path(options["project_path"]).is_file()
            events.append(("read_em", id(hfss), str(options["project_path"])))
            if selected["fault"] == "reopened_em": raise RuntimeError("independent EM failed")
            if selected["fault"] == "retained_em" and sum(e[0] == "read_em" for e in events) == 2:
                raise RuntimeError("independent retained EM failed")
            return {"accepted": True}
        def factory(**kwargs):
            events.append(("bind", deepcopy(kwargs)))
            binding_count = sum(e[0] == "bind" for e in events)
            if selected["fault"] == "stale_wrapper":
                return app
            if selected["fault"] == "stale_delivery_working" and binding_count == 2:
                return apps[0]
            if selected["fault"] == "stale_retained_wrapper" and binding_count == 3:
                return apps[-1]
            fresh = FakeHfss(desktop, events, kwargs["project"], fresh=True)
            if selected["fault"] == "wrong_project":
                fresh.oproject = ProjectHandle("unrelated")
            if selected["fault"] == "wrong_design":
                fresh.odesign = SimpleNamespace(GetName=lambda: "WrongDesign")
            if selected["fault"] == "wrong_working_native_path" and binding_count == 2:
                fresh.oproject = ProjectHandle(kwargs["project"], Path(folder) / "wrong")
            if selected["fault"] == "wrong_retained_native_path" and binding_count == 3:
                fresh.oproject = ProjectHandle(kwargs["project"], Path(folder))
            if selected["fault"] == "wrong_retained_design" and binding_count == 3:
                fresh.odesign = SimpleNamespace(GetName=lambda: "WrongDesign")
            apps.append(fresh)
            return fresh
        monkeypatch.setattr(transaction, "validate_preparation_contract", validate)
        monkeypatch.setattr(geometry, "prepare_geometry", prepare_geometry)
        monkeypatch.setattr(geometry, "readback_geometry", read_geometry)
        monkeypatch.setattr(em, "prepare_em", prepare_em)
        monkeypatch.setattr(em, "readback_em", read_em)
        def support(value):
            requested = value.get("requested_floquet_modes_per_port", 114)
            unsupported = [{"feature": "explicit_floquet_modes_per_port", "requested": requested, "native_limit": 100,
                            "native_error": "The number of modes for a FloquetPort must be between 1 and 100.",
                            "truncation_or_version_substitution_allowed": False}] if selected["geometry_only"] else []
            return {"complete_em_setup_supported": not selected["geometry_only"], "unsupported_features": unsupported}
        monkeypatch.setattr(em, "assess_v242_em_support", support)
        def write_notes(hfss,value,asset_mapping,**options):
            assert selected['geometry_only'] and value is canonical and asset_mapping==mapping
            events.append(('write_notes',id(hfss)))
            return {'native_notes_written':True,'setup_ready':False}
        def read_notes(hfss,value,asset_mapping,*,project_path):
            assert selected['geometry_only'] and hfss is apps[-1] and hfss is not app
            assert value is canonical and asset_mapping==mapping and Path(project_path).is_file()
            events.append(('read_notes',str(project_path)))
            if selected['fault']=='notes':raise RuntimeError('saved Notes differ')
            return {'verified':True,'setup_ready':False,'native_ports_created':False}
        monkeypatch.setattr(metadata,'write_blocked_draft_metadata',write_notes)
        monkeypatch.setattr(metadata,'verify_blocked_draft_metadata',read_notes)
        monkeypatch.setattr(units, "set_native_length_unit", lambda modeler, unit: {"native_length_unit": unit})
        yield SimpleNamespace(root=Path(folder), events=events, apps=apps, selected=selected, desktop=desktop,
                              app=app, canonical=canonical, factory=factory)


def execute(state, *, delivery=None):
    return transaction.prepare_one(state.app, state.canonical, state.root / "model.aedt",
        desktop=state.desktop, hfss_factory=state.factory, backend=object(), asset_paths={"original": "staged"},
        delivery_path=delivery)


def test_prepare_saves_closes_reopens_then_uses_fresh_native_readbacks(model_transaction):
    state = model_transaction
    before = deepcopy(state.canonical)
    report = execute(state)
    assert report["accepted"] is True
    assert report["native_created"] is True and report["native_saved"] is True and report["native_reopened"] is True
    assert report["native_closed_before_reopen"] is True and report["reopened_project_closed"] is True
    stages = [e[0] for e in state.events]
    assert stages == ["validate", "prepare_geometry", "prepare_em", "save", "close", "open", "bind", "read_geometry", "read_em", "close"]
    assert state.desktop.GetProjectList() == []
    assert state.canonical == before
    binding = next(e[1] for e in state.events if e[0] == "bind")
    assert binding["version"] == "2024.2" and binding["new_desktop"] is False
    assert binding["aedt_process_id"] == state.desktop.aedt_process_id and binding["port"] == state.desktop.port
    assert binding["project"] == "model" and binding["design"] == "CaseModel"
    assert report["analyze_calls"] == 0 and report["solved"] is False and report["converged"] is False
    assert report["qualified"] is False and not any(report["authorizations"].values())
    assert report["readiness"]["native_created"] is True and report["readiness"]["native_reopen_verified"] is True
    assert report["readiness"]["setup_ready"] is False and report["readiness"]["material_ready"] is False
    assert report["readiness"]["native_setup_definitions_verified"] is True
    assert report["readiness"]["solve_ready"] is False
    assert report["readiness"]["solve_blockers"] == before["readiness"]["solve_blockers"]


def test_controller_interruption_preserves_saved_construction_mapping(model_transaction, monkeypatch):
    state = model_transaction

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt("controller interrupted during native readback")

    monkeypatch.setattr(geometry, "readback_geometry", interrupted)
    with pytest.raises(KeyboardInterrupt):
        execute(state)
    checkpoint = batch_worker.read_data(state.root / "preparation-checkpoint.yaml")
    assert (state.root / "model.aedt").is_file()
    assert checkpoint["native_created"] is True
    assert checkpoint["native_saved"] is True
    assert checkpoint["construction_geometry"]["asset_mapping"]["assets"]
    assert checkpoint["construction_em"]["accepted"] is True
    assert checkpoint["accepted"] is False


def test_progress_checkpoint_outage_does_not_cancel_preparation(model_transaction, monkeypatch):
    def held(*args, **kwargs):
        raise batch_worker.EvidenceWriteError("Windows reader holds checkpoint")

    monkeypatch.setattr(batch_worker, "atomic_yaml", held)
    report = execute(model_transaction)
    assert report["accepted"] is True
    assert "Windows reader" in report["checkpoint_publication_error"]


@pytest.mark.parametrize("fault", ["geometry", "em", "save", "empty_save", "initial_close", "reopen",
    "reopened_geometry", "reopened_em", "final_close", "stale_wrapper", "wrong_project", "wrong_design",
    "missing_exterior", "unexpected_native"])
def test_failed_prepare_transaction_retains_exact_stage_and_never_accepts(model_transaction, fault):
    state = model_transaction
    state.selected["fault"] = state.desktop.fault = fault
    with pytest.raises(Exception) as caught:
        execute(state)
    report = caught.value.preparation_receipt
    assert report["accepted"] is False and report["status"] == "preparation_failed"
    assert report["error"] and report["stage"] and report["traceback"]
    assert report["analyze_calls"] == 0 and report["solved"] is False and report["qualified"] is False
    if fault in {"geometry", "em", "save", "empty_save"}:
        assert not any(event[0].startswith("read_") or event[0] == "open" for event in state.events)
    if fault in {"stale_wrapper", "wrong_project", "wrong_design"}:
        assert not any(event[0].startswith("read_") for event in state.events)


@pytest.mark.parametrize("mismatch", ["pid", "port"])
def test_fresh_wrapper_binding_cannot_escape_owned_desktop(mismatch):
    desktop = SimpleNamespace(port=50052, aedt_process_id=100)
    other = SimpleNamespace(port=50053 if mismatch == "port" else 50052,
                            aedt_process_id=101 if mismatch == "pid" else 100)
    with pytest.raises(RuntimeError, match="escaped"):
        transaction._bind_hfss(lambda **kwargs: SimpleNamespace(desktop_class=other), desktop, "model")


def test_retained_destination_is_natively_saved_and_independently_reopened_at_its_exact_path(model_transaction):
    state = model_transaction
    source = state.root / "model.aedt"
    destination = state.root / "retained" / "model.aedt"
    original = deepcopy(state.canonical)
    report = execute(state, delivery=destination)
    assert report["accepted"] is True and state.canonical == original
    assert report["retained_project_path"] == str(destination.resolve())
    assert report["retained_native_project_path"] == str(destination.resolve())
    assert report["reopened_native_project_path"] == str(source.resolve())
    assert report["retained_native_saved"] is True and report["retained_native_reopen_verified"] is True
    assert report["retained_project_bytes"] == destination.stat().st_size > 0
    assert report["retained_geometry"]["accepted"] is True and report["retained_em"]["accepted"] is True
    assert [e[1] for e in state.events if e[0] == "save"] == [str(source.resolve()), str(destination.resolve())]
    assert [e[1] for e in state.events if e[0] == "open"] == [str(source.resolve()), str(source.resolve()), str(destination.resolve())]
    assert [e[2] for e in state.events if e[0] == "read_em"] == [str(source.resolve()), str(destination.resolve())]
    assert len(state.apps) == 3 and len({id(app) for app in state.apps}) == 3
    assert state.desktop.GetProjectList() == []
    assert report["analyze_calls"] == 0 and report["qualified"] is False and not any(report["authorizations"].values())


@pytest.mark.parametrize("fault", ["retained_save", "retained_empty_save", "retained_working_reopen", "retained_reopen",
    "retained_geometry", "retained_em", "retained_close", "retained_final_close", "stale_delivery_working",
    "stale_retained_wrapper", "wrong_working_native_path", "wrong_retained_native_path", "wrong_retained_design",
    "retained_unexpected_native"])
def test_retained_delivery_failures_never_promote_a_file_presence_to_verified_delivery(model_transaction, fault):
    state = model_transaction
    state.selected["fault"] = state.desktop.fault = fault
    destination = state.root / "retained" / "model.aedt"
    with pytest.raises(Exception) as caught:
        execute(state, delivery=destination)
    report = caught.value.preparation_receipt
    assert report["accepted"] is False and report["status"] == "preparation_failed"
    assert report["native_saved"] is True and report["native_reopened"] is True
    assert report["retained_native_reopen_verified"] is False
    assert report["retained_project_path"] == str(destination.resolve())
    assert report["error"] and report["traceback"] and report["stage"].startswith("retained_native_")
    assert report["analyze_calls"] == 0 and report["qualified"] is False and report["solved"] is False
    if fault in {"retained_save", "retained_empty_save", "retained_working_reopen", "stale_delivery_working", "wrong_working_native_path"}:
        assert report["retained_native_saved"] is False
        assert sum(e[0] == "read_geometry" for e in state.events) == 1
    else:
        assert report["retained_native_saved"] is True and destination.is_file()
    if fault in {"wrong_retained_native_path", "wrong_retained_design", "stale_retained_wrapper", "retained_reopen"}:
        assert sum(e[0] == "read_geometry" for e in state.events) == 1


@pytest.mark.parametrize("invalid", ["already_exists", "relative", "wrong_extension"])
def test_retained_delivery_requires_a_new_absolute_aedt_target_without_overwrite(model_transaction, invalid):
    state = model_transaction
    destination = state.root / "retained" / "model.aedt"
    original_bytes = b"PRESERVE_EXISTING_RETAINED_PROJECT"
    if invalid == "already_exists":
        destination.parent.mkdir()
        destination.write_bytes(original_bytes)
    elif invalid == "relative": destination = Path("relative-native-target.aedt")
    else: destination = destination.with_suffix(".json")
    with pytest.raises(RuntimeError, match="new and absolute") as caught:
        execute(state, delivery=destination)
    assert caught.value.preparation_receipt["accepted"] is False
    assert [e[1] for e in state.events if e[0] == "save"] == [str((state.root / "model.aedt").resolve())]
    if invalid == "already_exists": assert destination.read_bytes() == original_bytes


def test_construction_failure_partial_native_checkpoint_stays_failed_and_unverified(model_transaction):
    state = model_transaction
    state.selected["fault"] = "em"
    with pytest.raises(RuntimeError, match="construction EM failed") as caught:
        execute(state)
    report = caught.value.preparation_receipt
    partial = state.root / "partial-model.aedt"
    assert report["accepted"] is False and report["native_saved"] is False
    assert report["partial_native_saved"] is True and partial.is_file()
    assert report["partial_native_project_path"] == str(partial)
    assert report["partial_native_reopen_verified"] is False
    assert report["error"] == "construction EM failed" and report["native_reopened"] is False


@pytest.mark.parametrize("attribute", ["hfss_cache_cold_import_diagnostic", "hfss_source_component_diagnostic",
    "hfss_cache_native_component_diagnostic", "hfss_cache_native_copy_diagnostic"])
def test_native_component_failure_retains_measurements_and_stops_before_em(model_transaction, monkeypatch, attribute):
    state = model_transaction
    measurements = {"expected_volume_mm3": 1.0, "observed_volume_mm3": 1.01,
                    "bounds_tolerance_mm": 1e-4, "accepted": False}
    failure = RuntimeError("native connected-volume mismatch")
    setattr(failure, attribute, measurements)
    def reject_geometry(*args, **kwargs):
        raise failure
    monkeypatch.setattr(geometry, "prepare_geometry", reject_geometry)
    with pytest.raises(RuntimeError, match="native connected-volume mismatch") as caught:
        execute(state)
    receipt = caught.value.preparation_receipt
    assert receipt[attribute] == measurements
    assert receipt["accepted"] is False and receipt["native_reopened"] is False
    assert not any(event[0] == "prepare_em" for event in state.events)


def test_partial_native_checkpoint_never_overwrites_an_existing_failure_artifact(model_transaction):
    state = model_transaction
    state.selected["fault"] = "em"
    partial = state.root / "partial-model.aedt"
    partial.write_bytes(b"PRESERVE_PARTIAL_FAILURE_ARTIFACT")
    with pytest.raises(RuntimeError, match="construction EM failed") as caught:
        execute(state)
    report = caught.value.preparation_receipt
    assert report["accepted"] is False and "already exists" in report["partial_native_checkpoint_error"]
    assert partial.read_bytes() == b"PRESERVE_PARTIAL_FAILURE_ARTIFACT"


def test_material_ready_conductive_pla_can_be_setup_ready_without_changing_solve_authority(model_transaction):
    state = model_transaction
    state.canonical["readiness"]["material_ready"] = True
    state.canonical["readiness"]["solve_blockers"] = ["electrical_contacts_pending"]
    report = execute(state)
    assert report["readiness"]["setup_ready"] is True
    assert report["readiness"]["native_setup_definitions_verified"] is True
    assert report["readiness"]["solve_ready"] is False and report["solved"] is False


def test_mode_cap_prepares_native_geometry_draft_without_truncating_or_building_ports(model_transaction):
    state = model_transaction
    state.selected["geometry_only"] = True
    state.canonical.update(model_id="UC_MODE_CAP_TEST", model_kind=contract.PERIODIC_KIND,
                           requested_floquet_modes_per_port=650,
                           modes_per_port=contract.expected_mode_roster(15.8, 15.8 * 3 ** .5))
    assert len(state.canonical["modes_per_port"]) == 650
    original = deepcopy(state.canonical)
    destination = state.root / "retained" / "model.aedt"
    report = execute(state, delivery=destination)
    assert state.canonical == original and report["accepted"] is True
    assert report["status"] == "native_saved_reopened_geometry_draft"
    assert report["preparation_scope"] == "geometry_only_draft" and report["full_contract_verified"] is False
    assert report["readiness"]["setup_ready"] is False and report["readiness"]["native_setup_definitions_verified"] is False
    assert report["retained_native_reopen_verified"] is True
    assert report["reopened_draft_registry"]["boundaries"] == report["retained_draft_registry"]["excitations"] == []
    assert "construction_em" not in report and "retained_em" not in report
    assert not any(e[0] in {"prepare_em", "read_em"} for e in state.events)
    assert report["unsupported_features"][0]["requested"] == 650 and report["unsupported_features"][0]["native_limit"] == 100
    assert report['blocked_draft_metadata_write']['native_notes_written'] is True
    assert report['reopened_draft_metadata']['verified'] and report['retained_draft_metadata']['verified']
    assert [e[1] for e in state.events if e[0]=='read_notes']==[str(state.root/'model.aedt'),str(destination.resolve())]
    assert sum(e[0]=='write_notes' for e in state.events)==1


def test_geometry_only_saved_notes_failure_never_accepts(model_transaction):
    state=model_transaction;state.selected.update(geometry_only=True,fault='notes')
    with pytest.raises(RuntimeError,match='saved Notes differ') as caught:execute(state)
    assert caught.value.preparation_receipt['accepted'] is False


def test_retained_only_geometry_draft_writes_once_and_freshly_verifies_retained_notes(model_transaction):
    state=model_transaction;state.selected['geometry_only']=True
    result=transaction.prepare_one(state.app,state.canonical,state.root/'model.aedt',desktop=state.desktop,
        hfss_factory=state.factory,backend=object(),asset_paths={'original':'staged'},
        delivery_path=state.root/'retained/model.aedt',native_readback_mode='retained_only')
    assert result['accepted'] and result['retained_draft_metadata']['verified']
    assert 'reopened_draft_metadata' not in result and not result['working_native_readback_performed']
    assert sum(e[0]=='write_notes' for e in state.events)==sum(e[0]=='read_notes' for e in state.events)==1


@pytest.mark.parametrize("fault", ["draft_boundaries", "draft_excitations", "draft_setups"])
def test_geometry_only_draft_rejects_unexpected_em_native_registry(model_transaction, fault):
    state = model_transaction
    state.selected["geometry_only"] = True
    state.selected["fault"] = state.desktop.fault = fault
    with pytest.raises(RuntimeError, match="unexpected boundaries, sources or setups") as caught:
        execute(state)
    assert caught.value.preparation_receipt["accepted"] is False


def test_native_em_definitions_do_not_claim_pending_global_xy_phase_binding(model_transaction):
    state = model_transaction
    state.canonical["readiness"]["material_ready"] = True
    state.selected["phase_pending"] = True
    report = execute(state)
    assert report["accepted"] is True and report["full_contract_verified"] is False
    assert report["preparation_scope"] == "geometry_and_em_definitions"
    assert report["readiness"]["native_setup_definitions_verified"] is True
    assert report["readiness"]["setup_ready"] is False
    assert report["unsupported_features"][0]["feature"] == "fixed_global_xy_floquet_phasor_binding"


@pytest.mark.parametrize("cleanup_fault", [None, "native_analyze", "baseline_race", "release_stage_write_failure",
                                        "release_returns_false", "owned_identity_changed", "wait_timeout"])
def test_owned_snapshot_trace_covers_release_and_preserves_foreign_session(monkeypatch, cleanup_fault):
    """Full worker dispatch under fake modules; no PyAEDT import or native call."""
    scratch = Path(__file__).parents[2] / "tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hfss-prep-owner-", dir=scratch) as folder:
        root, records, native = Path(folder), {}, FakeNativeWrapper()
        runtime = root / "runtime"
        runtime.mkdir()
        (runtime / "case.json").write_text(json.dumps({"model_id": "UC_BASELINE"}), encoding="utf-8")
        (runtime / "helper.py").write_text("def require_windows_result_path_budget(*args): return {}\n", encoding="utf-8")
        config = {"schema": "metaclaw.hfss_model_preparation_snapshot/1", "asset_paths": {},
                  "cases": [{"canonical_path": "case.json", "project_path": "p01/model.aedt"}]}
        manifest = {"files": {"hfss/runner.py": "existing-product-binding-fixture"}}
        release_write_failed = []
        def retain(path, value):
            if (cleanup_fault == "release_stage_write_failure" and value.get("stage") == "owned_desktop_release"
                    and not release_write_failed):
                release_write_failed.append(True)
                raise OSError("fake release-stage disk failure")
            records[Path(path).name] = deepcopy(value)
        monkeypatch.setattr(batch_worker, "atomic_yaml", retain)
        monkeypatch.setattr(batch_worker, "contained", lambda base, relative, **kwargs: Path(base) / relative)
        monkeypatch.setattr(batch_worker, "no_reparse", lambda path: Path(path))
        monkeypatch.setattr(batch_worker, "read_data", lambda path: manifest if Path(path).name == "input-manifest.yaml" else {})
        monkeypatch.setattr(batch_worker, "sha", lambda path: "existing-product-binding-fixture")
        monkeypatch.setattr(batch_worker, "validate_license", lambda config: None)
        monkeypatch.setattr(dataset_export, "validate_license", lambda *args, **kwargs: None)
        monkeypatch.setattr(transaction, "validate_snapshot_config", lambda path: config)
        monkeypatch.setattr(transaction, "__file__", str(runtime / "hfss" / "model_preparation.py"))
        monkeypatch.setattr(transaction, "os", SimpleNamespace(name="nt", environ={}, getpid=os.getpid))
        monkeypatch.setattr(transaction, "sys", SimpleNamespace(version_info=(3, 11, 7)))
        monkeypatch.setattr(transaction.importlib.metadata, "version", lambda name: {"pyaedt": "1.0.1", "pythonnet": "3.1.0"}[name])
        foreign_checks, ownership_checks = [], []
        class Process:
            info = {"name": "ansysedt.exe"}
            def __init__(self, pid): self.pid = pid
            def create_time(self):
                if self.pid == 80001:
                    foreign_checks.append(True)
                    if cleanup_fault == "baseline_race" and len(foreign_checks) > 1:
                        raise psutil.NoSuchProcess("fake baseline exited after pid_exists")
                    return 12.
                return 34.
            def exe(self): return str(transaction.AEDT_EXE)
            def parents(self): return [SimpleNamespace(pid=os.getpid())]
            def wait(self, timeout):
                if cleanup_fault == "wait_timeout": raise psutil.TimeoutExpired("fake owned exit timeout")
                return None
        def owned_process(module, lease):
            ownership_checks.append(True)
            if cleanup_fault == "owned_identity_changed" and len(ownership_checks) > 1:
                raise RuntimeError("fake ownership identity changed before release")
            return Process(lease["pid"])
        monkeypatch.setattr(batch_worker, "owned_process", owned_process)
        psutil = ModuleType("psutil")
        psutil.Process, psutil.pid_exists = Process, lambda pid: True
        psutil.process_iter = lambda fields: pytest.fail("process_iter must not be used")
        from simulation.adapters.hfss_construction import process_scan
        monkeypatch.setattr(process_scan, "native_desktop_pids", lambda **kwargs: [80001])
        psutil.TimeoutExpired = type("TimeoutExpired", (Exception,), {})
        psutil.NoSuchProcess = type("NoSuchProcess", (Exception,), {})
        monkeypatch.setitem(sys.modules, "psutil", psutil)
        class Desktop:
            aedt_process_id, port, aedt_version_id, is_grpc_api = 101, 50052, "2024.2", True
            def __init__(self, **kwargs):
                self.port, self.odesktop = kwargs["port"], self
                assert kwargs["new_desktop"] is True and kwargs["version"] == "2024.2"
            def GetProjectList(self): return []
            def release_desktop(self, **kwargs):
                assert kwargs == {"close_projects": True, "close_on_exit": True}
                native.__Invoke__("AnalyzeAll" if cleanup_fault == "native_analyze" else "QuitApplication", ())
                return cleanup_fault != "release_returns_false"
        settings = SimpleNamespace(**{key: False for key in ("use_grpc_api", "grpc_secure_mode", "grpc_local",
            "grpc_listen_all", "enable_screen_logs", "enable_error_handler", "release_on_exception")})
        packages = ("ansys", "ansys.aedt", "ansys.aedt.core", "ansys.aedt.core.generic", "ansys.aedt.core.internal")
        for name in packages:
            package = ModuleType(name)
            package.__path__ = []
            monkeypatch.setitem(sys.modules, name, package)
        core = sys.modules["ansys.aedt.core"]
        core.Desktop, core.Hfss = Desktop, object()
        settings_module = ModuleType("ansys.aedt.core.generic.settings")
        settings_module.settings = settings
        grpc_module = ModuleType("ansys.aedt.core.internal.grpc_plugin_dll_class")
        grpc_module.AedtObjWrapper = FakeNativeWrapper
        monkeypatch.setitem(sys.modules, settings_module.__name__, settings_module)
        monkeypatch.setitem(sys.modules, grpc_module.__name__, grpc_module)
        monkeypatch.setattr(transaction, "_bind_hfss", lambda *args: SimpleNamespace())
        monkeypatch.setattr(transaction, "_new_bounded_hfss", lambda *args: SimpleNamespace())
        def prepare(*args, **kwargs):
            native.__Invoke__("SaveAs", ())
            return {"accepted": True, "native_saved": True, "native_reopened": True, "analyze_calls": 0}
        monkeypatch.setattr(transaction, "prepare_one", prepare)
        original_invoke = FakeNativeWrapper.__Invoke__
        code = transaction.run_snapshot(root)
        assert FakeNativeWrapper.__Invoke__ is original_invoke
        report = records["prep-report.yaml"]
        assert report["preexisting_aedt_pids"] == [80001]
        assert report["cleanup"]["baseline_untouched"] is (cleanup_fault != "baseline_race")
        assert report["cleanup"]["forced_termination"] is False
        assert not any(name.casefold().startswith("analyze") for name, args in native.forwarded)
        trace = report["native_call_trace"]
        assert trace["analyze_calls"] == 0
        if cleanup_fault == "native_analyze":
            assert code == 1 and report["accepted"] is False
            assert len(trace["blocked_analysis_attempts"]) == 1
            assert trace["blocked_analysis_attempts"][0]["method"] == "AnalyzeAll"
        elif cleanup_fault is None:
            assert code == 0 and report["accepted"] is True
            assert trace["native_method_counts"]["QuitApplication"] == 1
        elif cleanup_fault == "release_stage_write_failure":
            assert report["finished_at"] and report["cleanup"]["owned_process_exited"] is True
            assert trace["native_method_counts"]["QuitApplication"] == 1
            assert release_write_failed
        else:
            assert code == 1 and report["accepted"] is False
            if cleanup_fault == "owned_identity_changed":
                assert "ownership identity changed" in report["cleanup"]["error"]
                assert "QuitApplication" not in trace["native_method_counts"]
            else:
                assert trace["native_method_counts"]["QuitApplication"] == 1
