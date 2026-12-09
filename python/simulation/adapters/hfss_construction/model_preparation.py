"""Owned, preparation-only native transaction for the active HFSS adapter.

The CLI freezes this module and the adapter helper into the existing verified
construction bootstrap. Importing this module never imports PyAEDT or launches
an application. A saved project is accepted only after a fresh native reopen.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import traceback

from . import data_protocol
from .model_preparation_contract import (AUTHORIZATIONS, FINITE_KIND, require_prepare_only_trace,
                                         validate_preparation_contract)


SCHEMA = "metaclaw.hfss_model_preparation_receipt/1"
AEDT_EXE = Path("C:/Program Files/AnsysEM/v242/Win64/ansysedt.exe")
FORBIDDEN_NATIVE_METHODS = frozenset({"analyze", "analyzeall", "analyzesetup", "solvesetup",
                                      "solve", "solveall", "generatemesh", "generate_mesh", "runhpcandanalysis"})


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class PrepareOnlyViolation(RuntimeError):
    pass


class NativeCallTrace:
    """Intercept PyAEDT's actual v1.0.1 gRPC invocation boundary.

    A forbidden method is rejected before invoking the native DLL. The trace
    records native method names, not arguments that might contain local data.
    """
    def __init__(self, stream):
        self.stream, self.calls, self.blocked = stream, Counter(), []
        self.case_id = None
        self.import_timings = []

    def invoke(self, original, native, name, arguments):
        record = {"time": _utc(), "case_id": self.case_id,
                  "object_id": native.objectID, "method": name}
        self.stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.stream.flush()
        if name.casefold() in FORBIDDEN_NATIVE_METHODS or name.casefold().startswith(("analyze", "solve")):
            self.blocked.append(record)
            raise PrepareOnlyViolation("Native analysis is forbidden during model preparation: " + name)
        self.calls[name] += 1
        if name.casefold() != "import":
            return original(native, name, arguments)

        timing = {"case_id": record["case_id"], "object_id": record["object_id"],
                  "started_at": record["time"], "outcome": "in_progress", "elapsed_seconds": None}
        self.import_timings.append(timing)
        started = time.perf_counter()
        outcome = "raised"
        try:
            result = original(native, name, arguments)
            outcome = "returned"
            return result
        finally:
            timing.update(elapsed_seconds=time.perf_counter() - started, outcome=outcome)

    def summary(self):
        return {"boundary": "PyAEDT1.0.1.AedtObjWrapper.__Invoke__",
                "native_method_counts": dict(sorted(self.calls.items())),
                "native_import_timings": deepcopy(self.import_timings),
                "analyze_calls": sum(v for k, v in self.calls.items() if k.casefold().startswith("analyze")),
                "blocked_analysis_attempts": list(self.blocked)}

    @contextmanager
    def installed(self, wrapper_class):
        original = wrapper_class.__Invoke__
        if getattr(original, "_metaclaw_prepare_only", False):
            raise RuntimeError("Native preparation trace already installed")
        def invoke(native, name, arguments):
            return self.invoke(original, native, name, arguments)
        invoke._metaclaw_prepare_only = True
        wrapper_class.__Invoke__ = invoke
        try:
            yield self
        finally:
            wrapper_class.__Invoke__ = original


def _require(ok, message):
    if not ok:
        raise RuntimeError(message)


def validate_coordinated_peer(peer):
    """Validate a frozen identity; this grants no process-control authority."""
    from .batch_worker import no_reparse
    _require(isinstance(peer, dict) and set(peer) == {"run_root", "session"}, "Invalid coordinated peer record")
    path = no_reparse(Path(peer["run_root"]))
    _require(path.is_absolute() and path.is_dir(), "Coordinated peer requires an explicit existing run root")
    session = peer["session"]
    _require(isinstance(session, dict) and all(type(session.get(key)) is int and session[key] > 0
             for key in ("pid", "runner_pid", "port")), "Invalid coordinated peer native identity")
    _require(type(session.get("creation_time")) in (int, float) and math.isfinite(session["creation_time"])
             and session["creation_time"] > 0
             and session.get("version") == "2024.2"
             and Path(session.get("executable", "")).resolve() == AEDT_EXE.resolve(),
             "Coordinated peer is not an identified v242 session")
    return path


def check_baseline_preservation(psutil, baseline, coordinated_peers=()):
    """Accept only intact processes or explicitly declared, normally released peers."""
    from .batch_worker import no_reparse, read_data
    peers = {}
    for peer in coordinated_peers:
        path = validate_coordinated_peer(peer)
        session = peer["session"]
        _require(session["pid"] not in peers, "Duplicate coordinated peer identity")
        peers[session["pid"]] = (path, session)
    failures, released = [], []
    for pid, identity in baseline.items():
        try:
            current_identity = None
            if psutil.pid_exists(pid):
                try:
                    process = psutil.Process(pid)
                    current_identity = {"pid": pid, "creation_time": process.create_time(), "executable": process.exe()}
                except getattr(psutil, "NoSuchProcess", ()):
                    pass  # exited between the presence check and identity query
            if (current_identity is not None and current_identity["creation_time"] == identity["creation_time"]
                    and Path(current_identity["executable"]).resolve() == Path(identity["executable"]).resolve()):
                continue
            _require(pid in peers, "baseline_process_identity_changed_without_declared_peer" if current_identity is not None
                     else "baseline_process_exited_without_declared_peer")
            path, session = peers[pid]
            _require(session["creation_time"] == identity["creation_time"]
                     and Path(session["executable"]).resolve() == Path(identity["executable"]).resolve(),
                     "coordinated_peer_identity_differs_from_baseline")
            report = read_data(no_reparse(path / "prep-report.yaml"))
            cleanup, trace = report.get("cleanup", {}), report.get("native_call_trace", {})
            counts = trace.get("native_method_counts", {})
            _require(report.get("schema") == "metaclaw.hfss_model_preparation_run/1"
                     and report.get("session") == session and bool(report.get("finished_at"))
                     and all(cleanup.get(key) is True for key in
                             ("accepted", "api_returned_true", "owned_process_exited", "baseline_untouched"))
                     and cleanup.get("forced_termination") is False
                     and report.get("analyze_calls") == 0
                     and trace.get("boundary") == "PyAEDT1.0.1.AedtObjWrapper.__Invoke__"
                     and type(report.get("analyze_calls")) is int and type(trace.get("analyze_calls")) is int
                     and trace.get("analyze_calls") == 0 and trace.get("blocked_analysis_attempts") == []
                     and isinstance(counts, dict) and all(isinstance(name, str) and type(count) is int
                        and count >= 0 and name.casefold() not in FORBIDDEN_NATIVE_METHODS
                        and not name.casefold().startswith(("analyze", "solve")) for name, count in counts.items()),
                     "coordinated_peer_normal_owned_release_not_proven")
            released.append({"pid": pid, "run_root": str(path), "session": session,
                             "finished_at": report["finished_at"], "release_verified": True,
                             "original_identity_absent": True, "pid_reuse_observed": current_identity is not None,
                             "current_pid_identity": current_identity, "process_control_authority_granted": False})
        except BaseException as error:
            failures.append({"pid": pid, "reason": str(error)})
    return {"baseline_untouched": not failures, "baseline_preservation_failures": failures,
            "coordinated_peer_releases": released}


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _bind_hfss(factory, desktop, project, design="Model"):
    app = factory(version="2024.2", project=project, design=design,
                  solution_type="DrivenModal", new_desktop=False,
                  non_graphical=True, close_on_exit=False, machine="127.0.0.1",
                  port=desktop.port, aedt_process_id=desktop.aedt_process_id)
    _require(app.desktop_class.aedt_process_id == desktop.aedt_process_id
             and app.desktop_class.port == desktop.port, "HFSS wrapper escaped the owned Desktop")
    return app


def _require_project_path(app, expected):
    native = Path(app.oproject.GetPath()) / (app.oproject.GetName() + ".aedt")
    _require(native.resolve() == Path(expected).resolve(), "Native project path differs from the requested saved location")
    return str(native.resolve())


def _new_bounded_hfss(factory, desktop, path, design="Model"):
    """Name an empty native working project inside the owned short run root."""
    from .batch_worker import no_reparse
    path = Path(path)
    _require(path.is_absolute() and path.suffix.lower() == ".aedt" and not path.exists(),
             "Initial native working project must be new, absolute and .aedt")
    path = no_reparse(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    app = _bind_hfss(factory, desktop, str(path), design)
    _require_project_path(app, path)
    return app


def _verify_geometry_only_registry(app):
    boundaries = list(app.oboundary.GetBoundaries())
    excitations = list(app.oboundary.GetExcitations())
    setups = list(app.oanalysis.GetSetups())
    _require(not boundaries and not excitations and not setups,
             "Geometry-only native draft contains unexpected boundaries, sources or setups")
    return {"boundaries": boundaries, "excitations": excitations, "setups": setups,
            "setup_ready": False, "native_geometry_only_draft": True}


def prepare_one(hfss, canonical, project_path, *, desktop, hfss_factory, backend,
                asset_paths=None, progress=None, delivery_path=None, native_importer=None,
                native_readback_mode="working_and_retained", component_probe_strategy="clipboard_clone",
                native_import_profile=None, owned_run_root=None, reference=None, reference_origin=None):
    """Construct, save, close, reopen and independently inspect one native file."""
    from .model_preparation_geometry import prepare_geometry, readback_geometry
    from .model_preparation_em import prepare_em, readback_em, assess_v242_em_support
    from .model_preparation_draft_metadata import write_blocked_draft_metadata, verify_blocked_draft_metadata
    from .units import set_native_length_unit

    _require(type(native_readback_mode) is str and native_readback_mode in {"working_and_retained", "retained_only"},
             "Unsupported native readback mode")
    _require(type(component_probe_strategy) is str and component_probe_strategy in
             {"clipboard_clone", "native_duplicate_translate"}, "Unsupported native component probe strategy")
    extent_profile=native_import_profile is not None
    _require(not extent_profile or native_import_profile.get("native_model_extent")==100
             and component_probe_strategy=="clipboard_clone" and owned_run_root is not None and native_importer is not None,
             "Explicit qualified extent100 requires the owned source-cache clipboard route")
    probe_options = ({"component_probe_strategy": component_probe_strategy}
                     if component_probe_strategy != "clipboard_clone" else {})
    if native_readback_mode == "retained_only":
        _require(delivery_path is not None, "Retained-only native readback requires a retained delivery path")
        requested_destination = Path(delivery_path)
        _require(requested_destination.is_absolute() and requested_destination.suffix.lower() == ".aedt"
                 and not requested_destination.exists(), "Retained native target must be new and absolute")
        _require(requested_destination.resolve() != Path(project_path).resolve(),
                 "Retained-only native delivery must differ from the working project")
    validate_preparation_contract(canonical)
    native_support = assess_v242_em_support(canonical)
    geometry_only = not native_support["complete_em_setup_supported"]
    project_path = Path(project_path).resolve()
    _require(not project_path.exists(), "Refusing to overwrite a native preparation project")
    _require(project_path.suffix.lower() == ".aedt", "Native project must have .aedt extension")
    if reference is None:
        _require(reference_origin is None and not list(hfss.modeler.object_names),
                 "Preparation requires an empty native design")
    else:
        _require(not geometry_only and not extent_profile and native_importer is None,
                 "Reference reuse requires a supported target without another import profile")
        _require(reference["canonical"].get("model_kind") != "finite_four_rotor_guard_static_scattering"
                 or isinstance(reference.get("guard_source_paths"), dict) and bool(reference["guard_source_paths"]),
                 "Finite guard reuse requires its frozen source payloads")
        from .model_preparation_reference import validate_reference_target
        try:
            validate_reference_target(canonical, reference["canonical"],
                guard_source_paths=reference.get("guard_source_paths"), asset_paths=asset_paths)
        except ValueError as error:
            raise RuntimeError(str(error)) from error
        _require(isinstance(reference_origin, dict)
                 and reference_origin.get("create_only_exact_copy_verified") is True
                 and reference_origin.get("source_modified") is False
                 and reference_origin.get("source_reports_modified") is False,
                 "Reference reuse requires a verified new mutable copy")
        _require_project_path(hfss, reference_origin["working_copy_path"])
        from .model_preparation_geometry import _native_inventory
        _require(_native_inventory(hfss) == reference["preparation_receipt"]["retained_geometry"]["native_inventory"],
                 "Loaded reference stock differs from the complete retained native inventory")
    report = {"schema": SCHEMA, "created_at": _utc(), "case_id": canonical["model_id"],
              "accepted": False, "native_created": False, "native_saved": False,
              "native_reopened": False, "project_path": str(project_path),
              "solved": False, "converged": False, "scientifically_validated": False,
              "qualified": False, "authorizations": dict(AUTHORIZATIONS),
              "native_readback_mode": native_readback_mode, "working_native_readback_performed": False,
              "component_probe_strategy": component_probe_strategy,
              "readiness": deepcopy(canonical["readiness"]), "analyze_calls": 0}
    report.update(preparation_scope="geometry_only_draft" if geometry_only else "geometry_and_em_definitions",
                  full_contract_verified=False, unsupported_features=deepcopy(native_support["unsupported_features"]))
    if reference is not None:
        report["reference_origin"] = {**deepcopy(reference_origin), "native_opened": True}
        report["creation_origin"] = {"kind": "configured_reference_copy_and_geometry_material_swap",
                                     "reference_case_id": reference["canonical"]["model_id"],
                                     "source_modified": False, "source_reports_modified": False}
    def stage(name):
        report["stage"] = name
        # Retain completed construction evidence before a long independent
        # readback. A later controller interruption must not erase the only
        # mapping between an already saved project and its source geometry.
        from .batch_worker import atomic_yaml
        try:
            atomic_yaml(project_path.parent / "preparation-checkpoint.yaml", _plain(report))
        except OSError as error:
            report["checkpoint_publication_error"] = str(error)
        if progress:
            progress(name)
    try:
        stage("units")
        report["native_units"] = set_native_length_unit(hfss.modeler, "mm")
        hfss.solution_type = "DrivenModal"
        if extent_profile:
            from .units import apply_native_model_extent_current
            _require(hfss.save_project(str(project_path)) is True,"Initial owned extent100 target save failed")
            report["native_import_profile"]=deepcopy(native_import_profile)
            report["native_extent_readbacks"]={"initial_owned_target":apply_native_model_extent_current(hfss,100,
                project_path=project_path,owned_run_root=owned_run_root)}
        stage("geometry_materials")
        geometry_options = {"backend": backend, "asset_paths": asset_paths,
                            "defer_connected_component_verification": True, **probe_options}
        if any(asset.get("model") is False for asset in canonical.get("geometry_assets", [])):
            geometry_options["geometry_checkpoint_path"] = project_path.parent / "geometry-only-checkpoint.aedt"
        if native_importer is not None:
            geometry_options["native_importer"] = native_importer
        finite_preparation = None
        if reference is not None and canonical["model_kind"] == "finite_four_rotor_guard_static_scattering":
            from .model_preparation_em import begin_finite_reference
            from .model_preparation_finite_reference_geometry import prepare_finite_reference_geometry
            finite_preparation = begin_finite_reference(hfss, canonical, reference)
            report["construction_geometry"] = prepare_finite_reference_geometry(
                hfss, canonical, reference, preflight=finite_preparation, backend=backend,
                asset_paths=asset_paths,
                geometry_checkpoint_path=geometry_options.get("geometry_checkpoint_path"),
                component_probe_strategy=component_probe_strategy)
            finite_preparation = {**finite_preparation, "post_geometry_project_path":
                report["construction_geometry"]["finite_reference_geometry"]["post_geometry_project_path"]}
        else:
            report["construction_geometry"] = prepare_geometry(hfss, canonical, **geometry_options)
        report["native_created"] = True
        report["readiness"]["native_created"] = True
        names = [name for asset in report["construction_geometry"]["asset_mapping"]["assets"]
                 for name in asset["object_names"]]
        stage("boundaries_sources_mesh_setups_outputs")
        if not geometry_only:
            reuse_options = {"reuse_existing": True, "reference": {
                key: reference[key] for key in ("canonical", "preparation_receipt")
            }} if reference is not None else {}
            if finite_preparation is not None:
                reuse_options["reference"]["finite_preparation"] = finite_preparation
            report["construction_em"] = prepare_em(hfss, canonical, names, backend=backend, **reuse_options)
        else:
            report["blocked_draft_metadata_write"] = write_blocked_draft_metadata(
                hfss, canonical, report["construction_geometry"]["asset_mapping"])
        stage("save")
        _require(hfss.save_project(str(project_path)) is True, "Native SaveAs did not return True")
        _require(project_path.is_file() and project_path.stat().st_size > 0,
                 "Native SaveAs did not create a nonempty AEDT file")
        report.update(native_saved=True, project_bytes=project_path.stat().st_size)
        if extent_profile:
            from .units import observe_native_model_extent
            report["native_extent_readbacks"]["constructed_saved_target"]=observe_native_model_extent(hfss,100,project_path)
        if canonical.get("control", {}).get("kind") == "periodic_empty":
            from .model_preparation_diagnostics import probe_floquet_normalization
            stage("normalization_serialization_diagnostic")
            report["normalization_serialization_diagnostic"] = probe_floquet_normalization(
                hfss, canonical, project_path.parent / "normalization-diagnostic")
            _require(report["normalization_serialization_diagnostic"]["canonical_false_restored"] is True,
                     "Canonical Floquet normalization was not restored after the reversible diagnostic")
        project_name, design_name = hfss.oproject.GetName(), hfss.odesign.GetName()
        expected_extras = ([report["construction_em"]["region"]["name"]] + [
            item["name"] for item in report["construction_em"].get(
                "native_physical_output_definitions", {}).get("sampling_objects", [])]) if not geometry_only else []
        observed = None
        if native_readback_mode == "working_and_retained":
            stage("close")
            desktop.odesktop.CloseProject(project_name)
            _require(project_name not in list(desktop.odesktop.GetProjectList()), "Native project did not close")
            report["native_closed_before_reopen"] = True
            stage("reopen")
            reopened = desktop.odesktop.OpenProject(str(project_path))
            _require(reopened is not None, "Native project did not reopen")
            reopened_name = reopened.GetName()
            observed = _bind_hfss(hfss_factory, desktop, reopened_name, design_name)
            _require(observed is not hfss and observed.oproject.GetName() == reopened_name
                     and observed.odesign.GetName() == design_name, "Fresh reopened HFSS wrapper identity differs")
            report["reopened_native_project_path"] = _require_project_path(observed, project_path)
            if extent_profile:
                report["native_extent_readbacks"]["working_reopen"]=observe_native_model_extent(observed,100,project_path)
            report["native_reopened"] = True
            stage("independent_reopened_readback")
            report["reopened_geometry"] = readback_geometry(observed, canonical,
                report["construction_geometry"]["asset_mapping"], backend=backend, **probe_options)
            if not geometry_only:
                report["reopened_em"] = readback_em(observed, canonical, report["construction_em"],
                                                     project_path=project_path)
            else:
                report["reopened_draft_registry"] = _verify_geometry_only_registry(observed)
                report["reopened_draft_metadata"] = verify_blocked_draft_metadata(observed, canonical,
                    report["construction_geometry"]["asset_mapping"], project_path=project_path)
            _require(report["reopened_geometry"]["unmapped_native_objects"] == sorted(expected_extras),
                     "Unexpected native objects outside the complete asset mapping and exterior region")
            report["native_project_name"] = reopened_name
            desktop.odesktop.CloseProject(reopened_name)
            _require(reopened_name not in list(desktop.odesktop.GetProjectList()), "Reopened project did not close")
            report["reopened_project_closed"] = True
            report["working_native_readback_performed"] = True
        if delivery_path is not None:
            # Both routes use this same native retained SaveAs and fresh
            # retained-project readback. Copy presence is not delivery.
            destination = Path(delivery_path)
            _require(destination.is_absolute() and destination.suffix.lower() == ".aedt"
                     and not destination.exists(), "Retained native target must be new and absolute")
            destination = destination.resolve()
            report.update(retained_project_path=str(destination), retained_native_saved=False,
                          retained_native_reopen_verified=False)
            destination.parent.mkdir(parents=True, exist_ok=True)
            stage("retained_native_save")
            if native_readback_mode == "working_and_retained":
                native = desktop.odesktop.OpenProject(str(project_path))
                _require(native is not None, "Working native project did not reopen for retained delivery")
                working = _bind_hfss(hfss_factory, desktop, native.GetName(), design_name)
                _require(working is not hfss and working is not observed
                         and working.oproject.GetName() == native.GetName()
                         and working.odesign.GetName() == design_name, "Fresh working HFSS wrapper identity differs")
                _require_project_path(working, project_path)
            else:
                working = hfss
                _require_project_path(working, project_path)
            _require(working.save_project(str(destination)) is True and destination.is_file()
                     and destination.stat().st_size > 0, "Retained native save failed")
            report["retained_native_saved"] = True
            saved_name = working.oproject.GetName()
            desktop.odesktop.CloseProject(saved_name)
            _require(saved_name not in list(desktop.odesktop.GetProjectList()), "Retained native project did not close")
            report["retained_native_closed_before_reopen"] = True
            if native_readback_mode == "retained_only":
                report["native_closed_before_reopen"] = True
            stage("retained_native_reopen_readback")
            final_project = desktop.odesktop.OpenProject(str(destination))
            _require(final_project is not None, "Retained native project did not reopen")
            final_name = final_project.GetName()
            final = _bind_hfss(hfss_factory, desktop, final_name, design_name)
            _require(final is not working and final.oproject.GetName() == final_name
                     and final.odesign.GetName() == design_name, "Fresh retained HFSS wrapper identity differs")
            report["retained_native_project_path"] = _require_project_path(final, destination)
            if extent_profile:
                report["native_extent_readbacks"]["retained_reopen"]=observe_native_model_extent(final,100,destination)
            if native_readback_mode == "retained_only":
                report.update(native_reopened=True, native_project_name=final_name)
            report["retained_geometry"] = readback_geometry(final, canonical,
                report["construction_geometry"]["asset_mapping"], backend=backend, **probe_options)
            if not geometry_only:
                report["retained_em"] = readback_em(final, canonical, report["construction_em"], project_path=destination)
            else:
                report["retained_draft_registry"] = _verify_geometry_only_registry(final)
                report["retained_draft_metadata"] = verify_blocked_draft_metadata(final, canonical,
                    report["construction_geometry"]["asset_mapping"], project_path=destination)
            _require(report["retained_geometry"]["unmapped_native_objects"] == sorted(expected_extras),
                     "Unexpected retained native output geometry")
            desktop.odesktop.CloseProject(final_name)
            _require(final_name not in list(desktop.odesktop.GetProjectList()), "Final retained project did not close")
            report["retained_project_closed"] = True
            if native_readback_mode == "retained_only":
                report["reopened_project_closed"] = True
            report.update(retained_project_path=str(destination), retained_native_reopen_verified=True,
                          retained_project_bytes=destination.stat().st_size)
        phase_pending = bool(report.get("construction_em", {}).get("basis_phase_calibration_pending"))
        if phase_pending:
            report["unsupported_features"].append({"feature": "fixed_global_xy_floquet_phasor_binding",
                "status": "pending_independent_native_mapping", "reason":
                "The native TE00/TM00 to fixed global X/Y mapping and phase have not been independently established."})
        report["full_contract_verified"] = not geometry_only and not phase_pending
        report["readiness"].update(native_created=True, native_reopen_verified=True,
            native_setup_definitions_verified=not geometry_only,
            setup_ready=not geometry_only and not phase_pending and canonical["readiness"]["material_ready"])
        report["accepted"] = True
        report["status"] = "native_saved_reopened_geometry_draft" if geometry_only else "native_saved_reopened_verified"
        return _plain(report)
    except BaseException as error:
        report.update(accepted=False, status="preparation_failed", error=str(error), traceback=traceback.format_exc())
        for attribute in ("hfss_cache_cold_import_diagnostic", "hfss_source_component_diagnostic",
                          "hfss_cache_native_component_diagnostic", "hfss_cache_native_copy_diagnostic",
                          "hfss_component_probe_diagnostic", "hfss_reference_reuse_diagnostic",
                          "hfss_finite_reference_geometry_diagnostic", "hfss_finite_reference_em_diagnostic"):
            if hasattr(error, attribute):
                report[attribute] = _plain(getattr(error, attribute))
        try:
            report["native_messages_after_failure"] = list(desktop.odesktop.GetMessages("", "", 0))[-200:]
        except BaseException as diagnostic_error:
            report["native_message_readback_error"] = str(diagnostic_error)
        if canonical.get("model_kind") == FINITE_KIND:
            try:
                from .model_preparation_em import observe_plane_wave_configuration
                report["native_source_observations_after_failure"] = observe_plane_wave_configuration(hfss, canonical)
            except Exception as observation_error:
                report["native_source_observation_error"] = str(observation_error)
        if report.get("native_created") and not project_path.exists():
            partial = project_path.with_name("partial-model.aedt")
            try:
                _require(not partial.exists(), "Partial native checkpoint already exists")
                report["partial_native_saved"] = (hfss.save_project(str(partial)) is True
                    and partial.is_file() and partial.stat().st_size > 0)
                report["partial_native_project_path"] = str(partial)
                report["partial_native_reopen_verified"] = False
            except BaseException as checkpoint_error:
                report["partial_native_checkpoint_error"] = str(checkpoint_error)
        error.preparation_receipt = _plain(report)
        raise


def validate_snapshot_config(root):
    """Read an already-bootstrap-verified configuration without native imports."""
    from .batch_worker import contained, read_data, no_reparse
    root = Path(root).resolve(strict=True)
    runtime = root / "runtime"
    config = read_data(contained(runtime, "prep-config.yaml"))
    _require(config.get("schema") == "metaclaw.hfss_model_preparation_snapshot/1",
             "Unsupported preparation snapshot")
    _require(config.get("analyze_calls_required") == 0 and config.get("solve_requested") is False,
             "Only preparation-only snapshots are admitted")
    cases = config.get("cases")
    _require(isinstance(cases, list) and cases, "A nonempty explicit case roster is required")
    readback_mode = config.get("native_readback_mode", "working_and_retained")
    _require(type(readback_mode) is str and readback_mode in {"working_and_retained", "retained_only"},
             "Unsupported native readback mode")
    component_probe_strategy = config.get("component_probe_strategy", "clipboard_clone")
    _require(type(component_probe_strategy) is str and component_probe_strategy in
             {"clipboard_clone", "native_duplicate_translate"}, "Unsupported native component probe strategy")
    memory_bytes = config.get("preparation_job_committed_memory_limit_bytes", 64 * 1024**3)
    _require(type(memory_bytes) is int and memory_bytes in (64 * 1024**3, 128 * 1024**3),
             "Unsupported native preparation memory limit")
    extended = config.get("extended_native_import_window", False)
    _require(type(extended) is bool, "Extended native-import window requires a Boolean")
    lifetime = config.get("timeout_seconds")
    _require(type(lifetime) is int and 60 <= lifetime <= (259200 if extended else 43200),
             "Unsupported bounded native preparation lifetime")
    order = config.get("case_order", "canonical")
    _require(isinstance(order, str) and order in {"canonical", "source_size_ascending"},
             "Unsupported preparation case order")
    peers = config.get("coordinated_peer_sessions", [])
    _require(isinstance(peers, list) and len(peers) <= 32, "Invalid bounded coordinated peer roster")
    for peer in peers:
        validate_coordinated_peer(peer)
    diagnostic = config.get("native_diagnostic")
    conditioned_faceted = (isinstance(diagnostic, dict) and diagnostic.get("kind") == "faceted_step_source_probe"
        and set(diagnostic) == {"kind", "asset_id", "step_path", "conversion_receipt_path", "facet_evidence_path",
                                "schema_receipt_path", "construction_scale_power"}
        and type(diagnostic["construction_scale_power"]) is int and diagnostic["construction_scale_power"] == 8)
    _require(component_probe_strategy == "clipboard_clone" or diagnostic is None
             or diagnostic.get("kind") == "native_source_cache_probe" or conditioned_faceted,
             "Native component probe strategy is unavailable for this diagnostic route")
    _require(readback_mode != "retained_only" or diagnostic is None,
             "Retained-only native readback does not apply to an alternate diagnostic route")
    cache = config.get("native_asset_cache")
    profile=config.get("native_import_profile")
    reference = config.get("reference_project")
    reference_bundle = None
    if reference is not None:
        _require(diagnostic is None and cache is None and profile is None
                 and not any("reverify_source_path" in case for case in cases),
                 "Reference reuse cannot mix continuation, source cache, diagnostics or import profiles")
        from .model_preparation_reference import load_reference_bundle
        reference_bundle = load_reference_bundle(runtime, reference)
    if profile is not None:
        _require(isinstance(profile,dict) and set(profile)=={"native_model_extent","qualification_path","source_snapshot_path"}
                 and type(profile["native_model_extent"]) is int and profile["native_model_extent"]==100
                 and diagnostic is None and cache is not None and len(cases)==1 and component_probe_strategy=="clipboard_clone"
                 and not any("reverify_source_path" in case for case in cases),"Invalid mixed explicit extent100 physical profile")
        qualification=json.loads(contained(runtime,profile["qualification_path"]).read_text(encoding="utf-8"))
        qualified_source=contained(runtime,profile["source_snapshot_path"])
    if cache is not None:
        policy = {key: value for key, value in cache.items() if key != "permit_byte_identical_aliases"} if isinstance(cache, dict) else None
        _require(isinstance(cache, dict) and all(type(cache.get(key)) is int
                           for key in ("max_assets", "max_native_objects", "max_committed_bytes"))
                 and type(cache.get("permit_byte_identical_aliases", False)) is bool
                 and policy == {"mode": "native_pilot", "max_assets": 16, "max_native_objects": 128,
                                "max_committed_bytes": memory_bytes * 3 // 4}
                 and (diagnostic is None or diagnostic.get("kind") == "native_source_cache_probe"),
                 "Unsupported native asset-cache policy or mixed diagnostic scope")
    if diagnostic is not None:
        _require(diagnostic.get("kind") in {"faceted_step_source_probe", "native_source_cache_probe"} and len(cases) == 1,
                 "Unknown or ambiguous native diagnostic scope")
        if diagnostic["kind"] == "faceted_step_source_probe":
            fields = {"kind", "asset_id", "step_path", "conversion_receipt_path", "facet_evidence_path", "schema_receipt_path"}
            _require(set(diagnostic) == fields or (set(diagnostic) == fields | {"construction_scale_power"}
                     and type(diagnostic["construction_scale_power"]) is int and diagnostic["construction_scale_power"] == 8)
                     or (set(diagnostic) == fields | {"native_model_extent"}
                     and type(diagnostic["native_model_extent"]) is int and diagnostic["native_model_extent"] == 100),
                     "Unsupported faceted-step construction conditioning descriptor")
            for key in ("step_path", "conversion_receipt_path", "facet_evidence_path", "schema_receipt_path"):
                contained(runtime, diagnostic[key])
        else:
            _require(cache is not None, "Native cache probe requires the explicit cache policy")
            legacy_keys = {"kind", "asset_id"}
            extended_keys = legacy_keys | {"point_coincidence_tolerance", "source_coordinate_frame", "verify_native_facets"}
            extent_keys = legacy_keys | {"native_model_extent", "source_coordinate_frame", "verify_native_facets"}
            _require(set(diagnostic) == legacy_keys or (set(diagnostic) == extended_keys
                     and type(diagnostic["point_coincidence_tolerance"]) is float
                     and diagnostic["point_coincidence_tolerance"] == 1e-9
                     and diagnostic["source_coordinate_frame"] == "identity"
                     and diagnostic["verify_native_facets"] is True)
                     or (set(diagnostic) == extent_keys and type(diagnostic["native_model_extent"]) is int
                         and diagnostic["native_model_extent"]==100 and diagnostic["source_coordinate_frame"]=="identity"
                         and diagnostic["verify_native_facets"] is True and component_probe_strategy=="clipboard_clone"),
                     "Unsupported native source-cache diagnostic descriptor")
    seen = set()
    for case in cases:
        _require(readback_mode != "retained_only" or bool(case.get("retained_project_path")),
                 "Retained-only native readback requires a retained delivery path for every case")
        path = contained(runtime, case["canonical_path"])
        canonical = json.loads(path.read_text(encoding="utf-8"))
        validate_preparation_contract(canonical)
        if reference is not None:
            from .model_preparation_reference import validate_reference_target
            try:
                validate_reference_target(canonical, reference_bundle["canonical"],
                    guard_source_paths=reference_bundle.get("guard_source_paths"), asset_paths=config["asset_paths"])
            except ValueError as error:
                raise RuntimeError(str(error)) from error
        if diagnostic is not None:
            selected = [asset for asset in canonical["geometry_assets"]
                        if asset["asset_id"] == diagnostic.get("asset_id")]
            _require(len(selected) == 1 and selected[0]["format"] == "stl",
                     "Diagnostic source asset is absent or is not the declared original STL")
            if diagnostic.get("construction_scale_power") == 8:
                _require(selected[0]["material_role"] == "conductive_pla" and selected[0]["model"] is True,
                         "Conditioned source diagnostic requires explicitly modeled conductive PLA")
                from .model_preparation_faceted_step import validate_faceted_derivative
                bound_source=no_reparse(Path(config["asset_paths"][selected[0]["path"]]))
                _require(bound_source.is_absolute() and bound_source.is_file()
                         and bound_source.resolve(strict=True).is_relative_to(runtime.resolve(strict=True)),
                         "Conditioned source authority escapes the bound runtime")
                conditioned_proof=validate_faceted_derivative(bound_source,
                    contained(runtime, diagnostic["step_path"]),
                    conversion_receipt_path=contained(runtime, diagnostic["conversion_receipt_path"]),
                    facet_evidence_path=contained(runtime, diagnostic["facet_evidence_path"]),
                    independent_schema_receipt_path=contained(runtime, diagnostic["schema_receipt_path"]),
                    source_authority_path=selected[0]["path"], construction_scale_power=8)
                components=conditioned_proof.get("source_components")
                _require(conditioned_proof.get("length_unit")=="mm" and
                         conditioned_proof.get("source_to_construction_scale")==256 and
                         conditioned_proof.get("required_native_model_extent")==10000 and
                         isinstance(components,list) and components and
                         all(isinstance(component.get("bounds_mm"),list) and len(component["bounds_mm"])==2
                             and all(isinstance(corner,list) and len(corner)==3 and
                                     all(type(value) in (int,float) and math.isfinite(value) and abs(value)*256<50000
                                         for value in corner) for corner in component["bounds_mm"]) for component in components),
                         "Conditioned extent10000 native coordinates must remain strictly within50000 millimetre model units")
            elif diagnostic["kind"]=="faceted_step_source_probe" and diagnostic.get("native_model_extent") == 100:
                _require(component_probe_strategy == "clipboard_clone"
                         and selected[0]["material_role"] == "conductive_pla" and selected[0]["model"] is True,
                         "Extent100 source diagnostic requires modeled conductive PLA and clipboard probes")
                from .model_preparation_faceted_step import validate_faceted_derivative
                bound_source=no_reparse(Path(config["asset_paths"][selected[0]["path"]]))
                _require(bound_source.is_absolute() and bound_source.is_file()
                         and bound_source.resolve(strict=True).is_relative_to(runtime.resolve(strict=True)),
                         "Extent100 source authority escapes the bound runtime")
                extent_proof=validate_faceted_derivative(bound_source,contained(runtime,diagnostic["step_path"]),
                    conversion_receipt_path=contained(runtime,diagnostic["conversion_receipt_path"]),
                    facet_evidence_path=contained(runtime,diagnostic["facet_evidence_path"]),
                    independent_schema_receipt_path=contained(runtime,diagnostic["schema_receipt_path"]),
                    source_authority_path=selected[0]["path"])
                components=extent_proof.get("source_components")
                matrix=selected[0].get("transform_matrix4x4")
                _require(extent_proof.get("length_unit")=="mm" and
                         type(extent_proof.get("construction_scale_power",0)) is int
                         and extent_proof.get("construction_scale_power",0)==0
                         and not any(key in extent_proof for key in ("source_to_construction_scale","construction_to_source_scale"))
                         and isinstance(components,list) and components
                         and isinstance(matrix,list) and len(matrix)==4
                         and all(isinstance(row,list) and len(row)==4 and all(type(value) in (int,float) and math.isfinite(value)
                             for value in row) for row in matrix) and matrix[3]==[0,0,0,1],
                         "Extent100 requires the unscaled source proof and exact canonical assembly matrix")
                for component in components:
                    bounds=component.get("bounds_mm")
                    _require(isinstance(bounds,list) and len(bounds)==2
                             and all(isinstance(corner,list) and len(corner)==3 and
                                     all(type(value) in (int,float) and math.isfinite(value) and abs(value)<500
                                         for value in corner) for corner in bounds)
                             and all(bounds[0][axis]<=bounds[1][axis] for axis in range(3)),
                             "Extent100 original source coordinates must remain strictly within500 millimetres")
                    for mask in range(8):
                        point=[bounds[(mask>>axis)&1][axis] for axis in range(3)]
                        placed=[sum(matrix[axis][other]*point[other] for other in range(3))+matrix[axis][3] for axis in range(3)]
                        _require(all(math.isfinite(value) and abs(value)<500 for value in placed),
                                 "Extent100 canonical placed bounds must remain strictly within500 millimetres")
            elif diagnostic["kind"]=="native_source_cache_probe" and diagnostic.get("native_model_extent")==100:
                _require(selected[0]["material_role"]=="conductive_pla" and selected[0]["model"] is True,
                         "Raw extent100 source diagnostic requires modeled conductive PLA")
                from .model_preparation_geometry import source_stl_summary
                bound_source=no_reparse(Path(config["asset_paths"][selected[0]["path"]]))
                _require(bound_source.is_absolute() and bound_source.is_file()
                         and bound_source.resolve(strict=True).is_relative_to(runtime.resolve(strict=True)),
                         "Raw extent100 source authority escapes the bound runtime")
                source_summary=source_stl_summary(bound_source)
                _require(source_summary["length_unit"]=="mm" and source_summary["components"] and
                         all(all(abs(value)<500 for corner in component["bounds_mm"] for value in corner)
                             for component in source_summary["components"]),
                         "Raw extent100 source coordinates must remain strictly within500 millimetres")
        _require(canonical["model_id"] not in seen, "Duplicate model preparation case")
        if profile is not None:
            from .model_preparation_import_profile import validate_extent100_case
            validate_extent100_case(canonical,qualification,qualified_source,asset_paths=config["asset_paths"])
        seen.add(canonical["model_id"])
        target = contained(root, case["project_path"], must_exist=False)
        _require(target.suffix.lower() == ".aedt" and not target.exists(), "Native target exists or has wrong extension")
        reverify_keys = ("reverify_source_path", "reverify_receipt_path", "reverify_provenance_path")
        if any(key in case for key in reverify_keys):
            _require(readback_mode != "retained_only", "Retained-only native readback does not apply to reverification")
            _require(all(key in case for key in reverify_keys) and diagnostic is None and cache is None,
                     "Incomplete or mixed native reverification scope")
            source = contained(runtime, case["reverify_source_path"])
            receipt = read_data(contained(runtime, case["reverify_receipt_path"]))
            provenance = json.loads(contained(runtime, case["reverify_provenance_path"]).read_text(encoding="utf-8"))
            from .model_preparation_reverify import DRAFT_NOTES_MODE,SAVED_MODE
            _require(component_probe_strategy == "clipboard_clone" or
                     (case.get("recovery_mode") == provenance.get("recovery_mode") and
                      provenance.get("recovery_mode") in (DRAFT_NOTES_MODE,SAVED_MODE)),
                     "Native component probe strategy is unavailable for this reverification mode")
            _require(Path(provenance["manifest_bound_project_path"]).resolve() == source.resolve()
                     and Path(provenance["staged_project_path"]).resolve() == (target.parent/"reverify-source.aedt").resolve()
                     and not (target.parent/"reverify-source.aedt").exists(),
                     "Reverification working/payload paths differ from the bound snapshot")
            from .model_preparation_reverify import validate_reverification_source
            validate_reverification_source(canonical, receipt, provenance, asset_paths=config["asset_paths"])
        if case.get("retained_project_path"):
            retained_root = Path(config["retained_project_root"]).resolve()
            retained = no_reparse(Path(case["retained_project_path"]))
            _require(retained.is_absolute() and retained.resolve().is_relative_to(retained_root)
                     and retained.suffix.lower() == ".aedt" and not retained.exists(), "Invalid retained native target")
            _require(retained.resolve() != target.resolve(), "Retained native target must differ from the working project")
    return config


def create_native_asset_cache(config, runtime, desktop, hfss_factory, backend, lease):
    """Create only support geometry in the caller's already-owned Desktop."""
    from .batch_worker import contained
    from .model_preparation_asset_cache import NativeImportedAssetCache
    from .units import set_native_length_unit
    policy = config["native_asset_cache"]
    contracts = {}
    invariant_keys = ("format", "source_bounds_mm", "expected_connected_solids", "expected_volume_mm3",
                      "bounds_tolerance_mm", "volume_relative_tolerance")
    for case in config["cases"]:
        canonical = json.loads(contained(runtime, case["canonical_path"]).read_text(encoding="utf-8"))
        for asset in canonical["geometry_assets"]:
            path = str(Path(config["asset_paths"][asset["path"]]).resolve())
            if path in contracts:
                _require(all(contracts[path].get(key) == asset.get(key) for key in invariant_keys),
                         "Shared source-coordinate cache asset has conflicting geometry contracts")
            else:
                contracts[path] = asset
    support_root = runtime.parent / "native-support"
    support_path = next((support_root / f"cache-{number:03d}.aedt" for number in range(1, len(config["cases"])+2)
                         if not (support_root / f"cache-{number:03d}.aedt").exists()), None)
    _require(support_path is not None, "Native support project path roster exhausted")
    support = _new_bounded_hfss(hfss_factory, desktop, support_path, "SourceGeometry")
    set_native_length_unit(support.modeler, "mm")
    _require(not list(support.modeler.object_names), "Native asset-cache support design is not empty")
    extent_options={}
    if config.get("native_import_profile") is not None:
        from .units import apply_native_model_extent_current
        _require(support.save_project(str(support_path)) is True,"Initial owned extent100 support save failed")
        apply_native_model_extent_current(support,100,project_path=support_path,owned_run_root=runtime.parent)
        extent_options={"native_model_extent":100,"extent_owned_run_root":runtime.parent}
    if (config.get("native_diagnostic") or {}).get("kind")=="native_source_cache_probe" and config["native_diagnostic"].get("native_model_extent")==100:
        from .units import apply_native_model_extent
        _require(len(config["cases"])==1,"Raw extent100 cache requires one explicit source diagnostic")
        apply_native_model_extent(support,100,support_path.with_name("extent100-initial-"+support_path.name))
        source_target=contained(runtime.parent,config["cases"][0]["project_path"],must_exist=False)
        extent_options={"native_model_extent":100,"source_capture_path":source_target.parent/"native-coordinate-captures/source-import.jsonl"}
    return NativeImportedAssetCache(support, backend=backend, owned_session=lease, asset_contracts=contracts,
        max_assets=policy["max_assets"], max_native_objects=policy["max_native_objects"],
        max_committed_bytes=policy["max_committed_bytes"],
        defer_target_component_verification=True,
        **({"component_probe_strategy": config["component_probe_strategy"]}
           if config.get("component_probe_strategy", "clipboard_clone") != "clipboard_clone" else {}),
        **({"point_coincidence_tolerance": config["native_diagnostic"]["point_coincidence_tolerance"]}
           if (config.get("native_diagnostic") or {}).get("kind") == "native_source_cache_probe"
           and "point_coincidence_tolerance" in config["native_diagnostic"] else {}),
        **extent_options,
        failed_source_checkpoint_path=support_path.with_name("failed-" + support_path.name),
        **({"permit_byte_identical_aliases": True} if policy.get("permit_byte_identical_aliases") is True else {}))


def run_snapshot(run_root):
    """Explicit native entrypoint; use only from the sealed construction bootstrap."""
    from .batch_worker import (atomic_yaml, contained, no_reparse, owned_process,
                               read_data, sha, validate_license)
    root = no_reparse(run_root).resolve(strict=True)
    runtime = root / "runtime"
    config = validate_snapshot_config(root)
    _require(Path(__file__).resolve().is_relative_to(runtime), "Preparation worker must run from its bound snapshot")
    manifest_path = contained(runtime, "input-manifest.yaml")
    manifest = read_data(manifest_path)
    license_config = {"root": root, "manifest_path": manifest_path,
                      "entrypoint_sha256": manifest["files"]["hfss/runner.py"]}
    validate_license(license_config)
    _require(os.name == "nt" and sys.version_info[:3] == (3, 11, 7)
             and importlib.metadata.version("pyaedt") == "1.0.1"
             and importlib.metadata.version("pythonnet") == "3.1.0", "Exact admitted native runtime required")
    for key in ("PYAEDT_PROCESS_ID", "PYAEDT_DESKTOP_PORT", "PYAEDT_SCRIPT_OBJECT", "PYAEDT_DOC_GENERATION"):
        _require(not os.environ.get(key), "Unexpected native session redirection: " + key)
    helper_path = contained(runtime, "helper.py")
    module_spec = importlib.util.spec_from_file_location("hfss_model_preparation_backend", helper_path)
    backend = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(backend)
    from .dataset_export import validate_license as require_full_license
    require_full_license(read_data(root / "license.yaml"), run_id=root.name,
                         manifest_sha256=sha(manifest_path), runner_sha256=license_config["entrypoint_sha256"])
    for case in config["cases"]:
        backend.require_windows_result_path_budget(str(root / case["project_path"]), "Model")
        if case.get("retained_project_path"):
            backend.require_windows_result_path_budget(case["retained_project_path"], "Model")
    import psutil
    os.environ["PYAEDT_USE_PRE_GRPC_ARGS"] = "True"
    from ansys.aedt.core import Desktop, Hfss
    from ansys.aedt.core.generic.settings import settings
    from ansys.aedt.core.internal.grpc_plugin_dll_class import AedtObjWrapper
    previous = {name: getattr(settings, name) for name in ("use_grpc_api", "grpc_secure_mode", "grpc_local",
                "grpc_listen_all", "enable_screen_logs", "enable_error_handler", "release_on_exception")}
    settings.use_grpc_api = True
    settings.grpc_secure_mode = settings.grpc_local = settings.grpc_listen_all = False
    settings.enable_screen_logs = settings.enable_error_handler = settings.release_on_exception = False
    settings.aedt_log_file = str(root / "native.log")
    # One bulk snapshot names the Desktops; psutil is asked only about those PIDs.
    from . import process_scan
    baseline = {}
    for pid in process_scan.native_desktop_pids():
        try:
            existing = psutil.Process(pid)
            baseline[pid] = {"creation_time": existing.create_time(), "executable": existing.exe()}
        except getattr(psutil, "NoSuchProcess", ()):
            continue
    report = {"schema": "metaclaw.hfss_model_preparation_run/1", "started_at": _utc(),
              "accepted": False, "status": "starting", "analyze_calls": 0,
              "qualified": False, "authorizations": dict(AUTHORIZATIONS),
              "cases": [], "preexisting_aedt_pids": sorted(baseline)}
    if config.get("native_diagnostic"):
        report.update(diagnostic_only=True, excluded_from_campaign_project_index=True,
                      purpose=config["native_diagnostic"]["kind"])
    def retain(stage=None):
        if stage:
            report["stage"] = stage
        atomic_yaml(root / "prep-report.yaml", _plain(report))
    desktop = lease = trace = trace_scope = trace_stream = cache = None
    original_temp_environment = {name: os.environ.get(name) for name in ("TEMP", "TMP")}
    try:
        trace_stream = (root / "native-call-trace.jsonl").open("x", encoding="utf-8")
        trace = NativeCallTrace(trace_stream)
        trace_scope = trace.installed(AedtObjWrapper)
        trace_scope.__enter__()
        retain("launch_new_owned_desktop")
        native_temp = root / "native-temp"
        no_reparse(native_temp)
        native_temp.mkdir(exist_ok=True)
        no_reparse(native_temp)
        os.environ["TEMP"] = os.environ["TMP"] = str(native_temp)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        validate_license(license_config)
        desktop = Desktop(version="2024.2", new_desktop=True, non_graphical=True,
                              close_on_exit=True, machine="127.0.0.1", port=port)
        process = psutil.Process(desktop.aedt_process_id)
        _require(process.pid not in baseline and Path(process.exe()).resolve() == AEDT_EXE.resolve()
                 and os.getpid() in [p.pid for p in process.parents()], "Desktop is not the newly owned v242 child")
        lease = {"pid": process.pid, "creation_time": process.create_time(), "executable": process.exe(),
                 "runner_pid": os.getpid(), "port": port, "version": str(desktop.aedt_version_id)}
        report["session"] = lease
        atomic_yaml(root / "lease.yaml", lease)
        _require(desktop.port == port and str(desktop.aedt_version_id) == "2024.2"
                 and desktop.is_grpc_api, "Owned native runtime identity mismatch")
        _require(not list(desktop.odesktop.GetProjectList()), "New Desktop has unexpected projects")
        for case in config["cases"]:
            canonical = json.loads(contained(runtime, case["canonical_path"]).read_text(encoding="utf-8"))
            target = root / case["project_path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            trace.case_id = canonical["model_id"]
            retain("create_" + trace.case_id)
            began = time.monotonic()
            try:
                owned_process(psutil, lease)
                if config.get("native_asset_cache") and cache is None:
                    retain("create_support_asset_cache")
                    cache = create_native_asset_cache(config, runtime, desktop, Hfss, backend, lease)
                if case.get("reverify_source_path"):
                    from .model_preparation_reverify import reverify_prepared_one
                    source = contained(runtime, case["reverify_source_path"])
                    working_source = target.parent/"reverify-source.aedt"
                    before = source.stat()
                    with source.open("rb") as incoming, working_source.open("xb") as outgoing:
                        shutil.copyfileobj(incoming, outgoing, length=1024**2)
                    after = source.stat()
                    _require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                             == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
                             and working_source.stat().st_size == before.st_size,
                             "Bound native source changed during working-copy creation")
                    from .model_preparation_reverify import _same_bytes
                    _same_bytes(working_source, source)
                    hfss = _bind_hfss(Hfss, desktop, str(working_source))
                    receipt = reverify_prepared_one(hfss, canonical, target,
                        source_receipt=read_data(contained(runtime, case["reverify_receipt_path"])),
                        source_provenance=json.loads(contained(runtime, case["reverify_provenance_path"]).read_text(encoding="utf-8")),
                        desktop=desktop, hfss_factory=Hfss, backend=backend, asset_paths=config["asset_paths"],
                        progress=retain, delivery_path=case.get("retained_project_path"),
                        **({"component_probe_strategy": config["component_probe_strategy"]}
                           if config.get("component_probe_strategy", "clipboard_clone") != "clipboard_clone" else {}))
                elif config.get("native_diagnostic"):
                    hfss = _new_bounded_hfss(Hfss, desktop, target.parent/"construction.aedt")
                    if config["native_diagnostic"]["kind"] == "native_source_cache_probe":
                        from .model_preparation_cache_diagnostic import prepare_source_cache_diagnostic
                        receipt = prepare_source_cache_diagnostic(hfss, canonical, target,
                            descriptor=config["native_diagnostic"], runtime=runtime, desktop=desktop,
                            hfss_factory=Hfss, backend=backend, asset_paths=config["asset_paths"], progress=retain,
                            native_importer=cache.native_importer, delivery_path=case.get("retained_project_path"),
                            **({"component_probe_strategy": config["component_probe_strategy"]}
                               if config.get("component_probe_strategy", "clipboard_clone") != "clipboard_clone" else {}))
                    else:
                        from .model_preparation_import_diagnostic import prepare_import_diagnostic
                        receipt = prepare_import_diagnostic(hfss, canonical, target,
                            descriptor=config["native_diagnostic"], runtime=runtime, desktop=desktop,
                            hfss_factory=Hfss, backend=backend, asset_paths=config["asset_paths"], progress=retain,
                            delivery_path=case.get("retained_project_path"),
                            **({"component_probe_strategy": config["component_probe_strategy"]}
                               if config.get("component_probe_strategy", "clipboard_clone") != "clipboard_clone" else {}))
                else:
                    reference_options = {}
                    if config.get("reference_project") is not None:
                        from .model_preparation_reference import load_reference_bundle, copy_reference_for_native
                        reference = load_reference_bundle(runtime, config["reference_project"])
                        working = target.parent/"construction.aedt"
                        origin = copy_reference_for_native(reference, working, owned_run_root=root)
                        hfss = _bind_hfss(Hfss, desktop, str(working))
                        reference_options = {"reference": reference, "reference_origin": origin}
                    else:
                        hfss = _new_bounded_hfss(Hfss, desktop, target.parent/"construction.aedt")
                    import_options = {"native_importer": cache.native_importer} if cache is not None else {}
                    if config.get("native_import_profile") is not None:
                        import_options.update(native_import_profile=config["native_import_profile"],owned_run_root=root)
                    receipt = prepare_one(hfss, canonical, target, desktop=desktop,
                                hfss_factory=Hfss, backend=backend, asset_paths=config["asset_paths"], progress=retain,
                                native_readback_mode=config.get("native_readback_mode", "working_and_retained"),
                                component_probe_strategy=config.get("component_probe_strategy", "clipboard_clone"),
                                delivery_path=case.get("retained_project_path"), **import_options, **reference_options)
            except Exception as error:
                receipt = getattr(error, "preparation_receipt", {"schema": SCHEMA,
                    "case_id": canonical["model_id"], "accepted": False, "status": "preparation_failed",
                    "error": str(error), "traceback": traceback.format_exc(), "qualified": False,
                    "authorizations": dict(AUTHORIZATIONS)})
                if cache is not None:
                    receipt["native_asset_cache"] = cache.evidence()
                    try:
                        cache.close()
                    except Exception as cache_error:
                        receipt["native_asset_cache_close_error"] = str(cache_error)
                    cache = None
                for project in list(desktop.odesktop.GetProjectList()):
                    desktop.odesktop.CloseProject(project)
                _require(not list(desktop.odesktop.GetProjectList()), "Failed preparation left native projects open")
            if cache is not None:
                receipt["native_asset_cache"] = cache.evidence()
            receipt["elapsed_seconds"] = time.monotonic() - began
            receipt["native_call_trace"] = trace.summary()
            if receipt.get("recovery_evidence_only") is True:
                # Keep the historical native project and its adjacent receipt
                # unchanged. This attempt delivers new observation evidence.
                recovery_dir = Path(case["retained_project_path"]).parent
                recovery_dir.mkdir(parents=True, exist_ok=True)
                receipt["retained_recovery_receipt_path"] = str(recovery_dir / "receipt.yaml")
                atomic_yaml(recovery_dir / "receipt.yaml", _plain(receipt))
                with (recovery_dir / "CANONICAL.json").open("x", encoding="utf-8") as canonical_stream:
                    json.dump(canonical, canonical_stream, indent=2, allow_nan=False)
                    canonical_stream.write("\n")
            if receipt.get("retained_project_path") and Path(receipt["retained_project_path"]).is_file():
                retained_dir = Path(receipt["retained_project_path"]).parent
                receipt["retained_receipt_path"] = str(retained_dir / "receipt.yaml")
                atomic_yaml(retained_dir / "receipt.yaml", _plain(receipt))
                metadata_name = "DIAGNOSTIC_SOURCE.json" if receipt.get("diagnostic_only") else "CANONICAL.json"
                with (retained_dir / metadata_name).open("x", encoding="utf-8") as canonical_stream:
                    metadata = ({"diagnostic_only": True, "excluded_from_campaign_project_index": True,
                        "selected_asset_id": config["native_diagnostic"]["asset_id"], "parent_canonical": canonical}
                        if receipt.get("diagnostic_only") else canonical)
                    json.dump(metadata, canonical_stream, indent=2, allow_nan=False)
                    canonical_stream.write("\n")
            atomic_yaml(target.parent / "receipt.yaml", _plain(receipt))
            report["cases"].append({"case_id": receipt.get("case_id", canonical["model_id"]), "accepted": receipt["accepted"],
                "preparation_scope": receipt.get("preparation_scope"),
                "full_contract_verified": receipt.get("full_contract_verified", False),
                "unsupported_features": receipt.get("unsupported_features", []),
                "project_path": str(target), "receipt_path": str(target.parent / "receipt.yaml"),
                "retained_project_path": receipt.get("retained_project_path"),
                "retained_receipt_path": receipt.get("retained_receipt_path"),
                "verified_existing_project_path": receipt.get("verified_existing_project_path"),
                "retained_recovery_receipt_path": receipt.get("retained_recovery_receipt_path"),
                "error": receipt.get("error"), "elapsed_seconds": receipt["elapsed_seconds"]})
            retain()
            print(json.dumps(report["cases"][-1]), flush=True)
            _require(not trace.blocked, "Forbidden native analysis was attempted")
        report["native_call_trace"] = trace.summary()
        _require(not trace.blocked and trace.summary()["analyze_calls"] == 0,
                 "Preparation trace contains forbidden analysis")
        report["status"] = "complete" if all(c["accepted"] for c in report["cases"]) else "partial_failed"
    except BaseException as error:
        report.update(status="partial_failed", error=str(error), traceback=traceback.format_exc())
    finally:
        if cache is not None:
            try:
                retain("close_support_asset_cache")
            except BaseException as error:
                report["native_asset_cache_release_stage_evidence_error"] = str(error)
            try:
                cache.close()
                report["native_asset_cache"] = cache.evidence()
            except BaseException as error:
                report.update(status="partial_failed", native_asset_cache_close_error=str(error))
        if trace is not None:
            report["native_call_trace"] = trace.summary()
        try:
            retain("owned_desktop_release")
        except BaseException as error:
            report["release_stage_evidence_error"] = str(error)
        cleanup = {"attempted": desktop is not None, "accepted": desktop is None,
                   "forced_termination": False, "baseline_untouched": False}
        if desktop is not None and lease is not None:
            try:
                process = owned_process(psutil, lease)
                cleanup["api_returned_true"] = desktop.release_desktop(close_projects=True, close_on_exit=True) is True
                try:
                    process.wait(30)
                    cleanup["owned_process_exited"] = True
                except psutil.TimeoutExpired:
                    cleanup["owned_process_exited"] = False
                cleanup["accepted"] = cleanup["api_returned_true"] and cleanup["owned_process_exited"]
            except BaseException as error:
                cleanup["error"] = str(error)
        try:
            cleanup.update(check_baseline_preservation(psutil, baseline, config.get("coordinated_peer_sessions", [])))
        except BaseException as error:
            cleanup.update(baseline_untouched=False, baseline_preservation_error=str(error))
        cleanup["accepted"] = cleanup["accepted"] and cleanup["baseline_untouched"]
        if trace is not None:
            report["native_call_trace"] = trace.summary()
            if trace.blocked:
                report["status"] = "partial_failed"
                cleanup["accepted"] = False
        try:
            if trace_scope is not None:
                trace_scope.__exit__(None, None, None)
        finally:
            try:
                if trace_stream is not None:
                    trace_stream.close()
            finally:
                for name, value in previous.items():
                    setattr(settings, name, value)
                os.environ.pop("PYAEDT_USE_PRE_GRPC_ARGS", None)
                for name, value in original_temp_environment.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
        report["cleanup"] = cleanup
        if not cleanup["accepted"]:
            report["status"] = "partial_failed"
        report["accepted"] = (report["status"] == "complete" and cleanup["accepted"]
            and len(report["cases"]) == len(config["cases"]))
        report["full_contract_verified"] = (report["accepted"]
            and all(case["full_contract_verified"] for case in report["cases"]))
        report["finished_at"] = _utc()
        retain("finished")
    return 0 if report["accepted"] else 1
