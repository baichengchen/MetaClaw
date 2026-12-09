"""Compile, stage and dispatch sealed model-only HFSS preparation snapshots.

The controller does not import PyAEDT or construct a Desktop. Native execution
is exclusively the active adapter's snapshotted preparation worker, after the
existing positive-license gate and standard-library bootstrap have admitted it.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import secrets
import shutil
import stat
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

from metaclaw_core import owned_process
from . import batch_bootstrap, batch_worker, data_protocol
from .model_preparation_contract import (AUTHORIZATIONS, FINITE_KIND, PERIODIC_KIND,
                                         compile_control_contracts,
                                         validate_preparation_contract)


MODULE_NAMES = ("model_preparation_contract.py", "model_preparation_geometry.py",
                "mesh_preflight.py",
                "model_preparation_em.py", "model_preparation.py", "batch_worker.py",
                "units.py", "dataset_export.py", "mesh_operations.py", "unit_sources.py",
                # Shared finite quantity parser imported by the em, exports,
                # unit-source and mesh modules (ADP-009 2026-12-02 repair).
                "quantities.py",
                # Shared bulk ansysedt enumeration (ADP-009 2026-12-03 launch-scan repair).
                "process_scan.py",
                "model_preparation_diagnostics.py", "model_preparation_exports.py",
                "model_preparation_modal_exports.py",
                "model_preparation_periodic_power.py", "model_preparation_faceted_step.py",
                "model_preparation_import_diagnostic.py", "model_preparation_asset_cache.py",
                "model_preparation_reverify.py", "model_preparation_saved_attributes.py",
                "model_preparation_cache_diagnostic.py", "model_preparation_clipboard.py",
                "model_preparation_draft_metadata.py", "model_preparation_import_profile.py",
                "model_preparation_reference.py", "model_preparation_finite_reference.py",
                "model_preparation_finite_reference_geometry.py")
INDEX_NAME = "CANONICAL_INDEX.json"
CONFIG_NAME = "prep-config.yaml"
RECEIPT_NAME = "snapshot-staging.json"
MAX_SECONDS = 43200
EXTENDED_MAX_SECONDS = 259200
PREPARATION_MEMORY_BYTES = 64 * 1024**3


def compile_campaign(campaign_path: str | Path) -> dict:
    """Keep the active adapter as the one preparation admission route."""
    from ..hfss_adapter import HfssPyaedtAdapter
    return HfssPyaedtAdapter().compile_model_preparation(Path(campaign_path))


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode("utf-8")


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _new_file(path: Path, payload: bytes) -> None:
    batch_worker.no_reparse(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _file_identity(path: Path) -> tuple:
    info = path.stat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _copy_new(source: Path, destination: Path) -> None:
    batch_worker.no_reparse(source)
    if not source.is_file():
        raise ValueError(f"Snapshot source is not a regular file: {source}")
    before = _file_identity(source)
    batch_worker.no_reparse(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as incoming, destination.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing, length=1024*1024)
        outgoing.flush()
        os.fsync(outgoing.fileno())
    if before != _file_identity(source) or destination.stat().st_size != before[2]:
        raise RuntimeError(f"Source changed while creating the snapshot: {source}")


def compile_inputs(campaign_path: str | Path, output: str | Path, *, controls: bool = False) -> dict:
    """Create retained canonical files, or reuse an exact immutable compilation."""
    campaign_path = Path(campaign_path).absolute()
    campaign = compile_campaign(campaign_path)
    canonical = list(campaign["cases"])
    if controls:
        periodic = next(case for case in canonical if case["model_kind"] == PERIODIC_KIND and case["condition_id"] == "BASELINE")
        finite = next(case for case in canonical if case["model_kind"] == FINITE_KIND and case["condition_id"] == "BASELINE")
        canonical.extend(compile_control_contracts(periodic, finite))
    output = batch_worker.no_reparse(Path(output).absolute())
    from .model_preparation_em import assess_v242_em_support
    rows = [{"model_id": case["model_id"], "condition_id": case["condition_id"],
             "model_kind": case["model_kind"], "canonical_path": f"canonical/{case['model_id']}.json",
             "is_control": "control" in case, "material_ready": case["readiness"]["material_ready"],
             "unresolved_material_roles": case["readiness"]["unresolved_material_roles"],
             "native_setup_support": assess_v242_em_support(case),
             "native_project_created": False, "native_reopen_verified": False} for case in canonical]
    index = {"schema": "metaclaw.hfss_preparation_canonical_index/1", "source_campaign_path": str(campaign_path),
             "source_created_at": campaign["source_created_at"], "finite_condition_count": 46,
             "periodic_cell_count": 13, "control_count": len(canonical)-59,
             "cases": rows, "requested_checklist_rows": campaign["requested_checklist_rows"],
             "aliases": campaign["aliases"], "native_project_count": 0,
             "analyze_calls_allowed": 0, "qualified": False, "authorizations": AUTHORIZATIONS}
    expected = {row["canonical_path"]: _json_bytes(case) for row, case in zip(rows, canonical)}
    expected[INDEX_NAME] = _json_bytes(index)
    if output.exists():
        if not output.is_dir():
            raise FileExistsError("Canonical output is not a directory")
        for relative, payload in expected.items():
            existing = batch_worker.contained(output, relative)
            if not existing.is_file() or existing.read_bytes() != payload:
                raise FileExistsError("Existing canonical compilation differs; choose a new output directory")
    else:
        output.mkdir(parents=True)
        for relative, payload in expected.items():
            _new_file(output / relative, payload)
    return {"output": str(output), "index": index, "canonical": canonical,
            "index_path": str(output / INDEX_NAME)}


def select_cases(compilation: Mapping[str, Any], selected: Sequence[str] | None = None) -> list[dict]:
    cases = compilation["canonical"]
    if not selected:
        return list(cases)
    if len(set(selected)) != len(selected):
        raise ValueError("Repeated --case identifiers are not allowed")
    lookup = {case["model_id"]: case for case in cases}
    missing = set(selected)-set(lookup)
    if missing:
        raise ValueError("Unknown canonical model ID(s): " + ", ".join(sorted(missing)))
    requested = set(selected)
    return [case for case in cases if case["model_id"] in requested]


def _interrupted_lineage(parent,report,owner_failure_path):
    from .model_preparation_reverify import validate_interrupted_parent
    failure_path=batch_worker.no_reparse(Path(owner_failure_path).absolute()).resolve(strict=True)
    failure=_read_json(failure_path);state=_read_json(batch_worker.no_reparse(failure_path.parent/"STATE.json"))
    jobs=[job for job in state.get("running_jobs",[]) if Path(job.get("run_root","")).resolve()==parent]
    if len(jobs)!=1:raise ValueError("Interrupted parent is absent/ambiguous in the explicit owner state")
    lease=batch_worker.read_data(batch_worker.no_reparse(parent/"lease.yaml"))
    bootstraps={role:batch_worker.read_data(batch_worker.no_reparse(parent/(role+"-bootstrap.yaml")))
                for role in ("worker","supervisor")}
    worker=bootstraps["worker"].get("identity",{})
    actors=[{"role":"owner","pid":failure.get("owner_pid"),"creation_time":failure.get("owner_creation_time"),
             "executable":worker.get("executable")},
            {"role":"controller","pid":jobs[0].get("controller_pid"),"creation_time":None,"executable":None}]
    for role,bootstrap in bootstraps.items():
        identity=bootstrap.get("identity",{})
        actors.append({"role":role,"pid":identity.get("pid"),"creation_time":identity.get("creation_time_ns",0)/1e9,
                       "executable":identity.get("executable")})
    actors.append({"role":"native",**{key:lease.get(key) for key in ("pid","creation_time","executable")}})
    interruption={"schema":"metaclaw.hfss_interrupted_preparation_parent/1","observed_at":_utc(),
        "owner_failure_path":str(failure_path),"owner_failure":failure,"owner_state":state,
        "actor_identities":actors,"controller_creation_time_recorded":False,"parent_native_lease":lease,
        **{role+"_bootstrap":{key:value.get(key) for key in ("schema","accepted","role","identity")}
           for role,value in bootstraps.items()},
        "normal_parent_api_release_verified":False,"historical_interruption_preserved":True}
    validate_interrupted_parent({"parent_run_root":str(parent),"parent_run_report":report,"interrupted_parent":interruption})
    return interruption


def _reverification_sources(cases, parent_root, run_root,*,interrupted=False,owner_failure_path=None,blocked_draft_notes=False):
    """Freeze closed-parent evidence before the standard native bootstrap."""
    parent = batch_worker.no_reparse(Path(parent_root).absolute()).resolve(strict=True)
    report = batch_worker.read_data(batch_worker.no_reparse(parent/"prep-report.yaml"))
    config = batch_worker.read_data(batch_worker.no_reparse(parent/"runtime"/CONFIG_NAME))
    cleanup, trace = report.get("cleanup", {}), report.get("native_call_trace", {})
    interruption=_interrupted_lineage(parent,report,owner_failure_path) if interrupted else None
    if not interrupted and (report.get("schema") != "metaclaw.hfss_model_preparation_run/1" or not report.get("finished_at")
            or cleanup.get("accepted") is not True or cleanup.get("api_returned_true") is not True
            or cleanup.get("owned_process_exited") is not True or cleanup.get("forced_termination") is not False
            or config.get("native_diagnostic") is not None
            or report.get("diagnostic_only") or report.get("excluded_from_campaign_project_index")
            or report.get("analyze_calls") != 0 or trace.get("analyze_calls") != 0
            or trace.get("blocked_analysis_attempts") != []):
        raise ValueError("Reverification requires a closed, normally released zero-analysis physical preparation attempt")
    plan = {row["model_id"]: row for row in config.get("cases", [])}
    observed = {row["case_id"]: row for row in report.get("cases", [])}
    result = {}
    for number, canonical in enumerate(cases, 1):
        model = canonical["model_id"]
        if model not in plan or model not in observed:
            raise ValueError("Closed parent did not attempt selected case: " + model)
        entry = plan[model]
        parent_canonical = _read_json(batch_worker.contained(parent/"runtime", entry["canonical_path"]))
        if parent_canonical != canonical:
            raise ValueError("Reverification canonical differs from the parent preparation")
        working_source = batch_worker.contained(parent, entry["project_path"])
        receipt_path = batch_worker.no_reparse(working_source.parent/"receipt.yaml")
        receipt = batch_worker.read_data(receipt_path)
        source=(batch_worker.no_reparse(Path(receipt.get("retained_project_path","")).absolute())
                if interrupted or blocked_draft_notes else working_source)
        if (receipt.get("schema") != "metaclaw.hfss_model_preparation_receipt/1" or receipt.get("case_id") != model
                or receipt.get("native_created") is not True or receipt.get("native_saved") is not True
                or not isinstance(receipt.get("construction_geometry"), dict)
                or (receipt.get("construction_em") is not None if blocked_draft_notes else not isinstance(receipt.get("construction_em"), dict))
                or not source.is_file() or source.stat().st_size <= 0
                or Path(receipt.get("project_path", "")).resolve() != working_source.resolve()):
            raise ValueError("Parent does not contain a complete created/saved native geometry and EM definition set")
        result[model] = {"source": source, "receipt_path": receipt_path,
            "provenance": {"schema": "metaclaw.hfss_model_preparation_reverification_source/1",
                "parent_run_root": str(parent), "parent_run_report": report, "parent_config": config,
                "parent_case_config": entry, "parent_canonical": parent_canonical,
                "source_project_path": str(source), "design_name": "Model",
                "manifest_bound_project_path": str(run_root/"runtime"/"continuation"/model/"source.aedt"),
                "staged_project_path": str(run_root/"outputs"/f"{number:03d}"/"reverify-source.aedt")}}
        if interrupted:
            from .model_preparation_reverify import INTERRUPTED_MODE,_zero_trace
            _zero_trace(receipt.get("native_call_trace"))
            if (receipt.get("accepted") is not True or receipt.get("stage") not in ("complete","retained_native_reopen_readback") or
                    receipt.get("retained_native_reopen_verified") is not True or
                    receipt.get("retained_native_saved") is not True or report.get("finished_at") or
                    report.get("schema")!="metaclaw.hfss_model_preparation_run/1" or
                    report.get("status")!="starting" or report.get("cleanup") or config.get("native_diagnostic") is not None):
                raise ValueError("Interrupted read-only recovery requires an existing accepted C/J case receipt and unfinished original parent")
            result[model]["provenance"].update(recovery_mode=INTERRUPTED_MODE,
                parent_working_project_path=str(working_source),interrupted_parent=interruption)
        if blocked_draft_notes:
            from .model_preparation_reverify import DRAFT_NOTES_MODE
            from .model_preparation_draft_metadata import blocked_draft_request
            blocked_draft_request(canonical,receipt["construction_geometry"]["asset_mapping"])
            if (receipt.get("accepted") is not True or receipt.get("status")!="native_saved_reopened_geometry_draft" or
                    receipt.get("preparation_scope")!="geometry_only_draft" or receipt.get("full_contract_verified") is not False or
                    receipt.get("native_reopened") is not True or receipt.get("retained_native_saved") is not True or
                    receipt.get("retained_native_reopen_verified") is not True):
                raise ValueError("Notes augmentation requires an independently reopened, accepted geometry-only blocked native draft")
            result[model]["provenance"].update(recovery_mode=DRAFT_NOTES_MODE,parent_working_project_path=str(working_source))
    return result


def _saved_recovery_sources(cases,parent_root,run_root,*,owner_failure_path):
    """Freeze an interrupted saved file without inventing a missing case receipt."""
    parent=batch_worker.no_reparse(Path(parent_root).absolute()).resolve(strict=True)
    report=batch_worker.read_data(batch_worker.no_reparse(parent/"prep-report.yaml"))
    config=batch_worker.read_data(batch_worker.no_reparse(parent/"runtime"/CONFIG_NAME))
    if (report.get("schema")!="metaclaw.hfss_model_preparation_run/1" or report.get("status")!="starting" or
            report.get("finished_at") or report.get("cleanup") or report.get("analyze_calls")!=0 or
            config.get("schema")!="metaclaw.hfss_model_preparation_snapshot/1" or
            config.get("solve_requested") is not False or config.get("analyze_calls_allowed")!=0 or
            config.get("analyze_calls_required")!=0 or config.get("native_diagnostic") is not None or
            report.get("diagnostic_only") or report.get("excluded_from_campaign_project_index")):
        raise ValueError("Saved-source recovery requires an explicitly interrupted physical preparation attempt")
    interruption=_interrupted_lineage(parent,report,owner_failure_path)
    plan={row["model_id"]:row for row in config.get("cases",[])}
    result={}
    for number,canonical in enumerate(cases,1):
        model=canonical["model_id"]
        if model not in plan:raise ValueError("Saved-source recovery case is absent from the parent config")
        entry=plan[model];parent_canonical=_read_json(batch_worker.contained(parent/"runtime",entry["canonical_path"]))
        if parent_canonical!=canonical:raise ValueError("Saved-source recovery canonical differs from the complete parent input")
        working=batch_worker.contained(parent,entry["project_path"])
        if (working.parent/"receipt.yaml").exists():
            raise ValueError("A saved source with a case receipt must use its explicit receipt continuation mode")
        retained=(batch_worker.no_reparse(Path(entry["retained_project_path"]).absolute())
                  if entry.get("retained_project_path") else None)
        source=retained if retained is not None and retained.is_file() else working
        if source.suffix.casefold()!=".aedt" or not source.is_file() or source.stat().st_size<=0:
            raise ValueError("Selected interrupted case has no nonempty saved native project")
        retained_source=source==retained
        if retained_source:
            if (retained.parent/"receipt.yaml").exists():
                raise ValueError("Retained source has an existing receipt; use receipt continuation")
            adjacent_canonical=batch_worker.no_reparse(retained.parent/"CANONICAL.json")
            if adjacent_canonical.exists() and _read_json(adjacent_canonical)!=canonical:
                raise ValueError("Retained saved source has no exact adjacent canonical binding")
        history={"schema":"metaclaw.hfss_unreceipted_saved_source_history/1","case_id":model,
            "source_project_path":str(source),"parent_working_project_path":str(working),
            "source_location":"retained" if retained_source else "working","source_bytes":source.stat().st_size,
            "source_file_identity":list(_file_identity(source)),
            "case_receipt_available":False,"historical_case_terminal_native_trace_available":False,
            "adjacent_retained_canonical_available":retained_source and (source.parent/"CANONICAL.json").is_file(),
            "historical_creation_and_transform_execution_recorded":False,
            "parent_reported_analyze_calls":report["analyze_calls"],"historical_terminal_zero_analyze_verified":False}
        provenance={"schema":"metaclaw.hfss_model_preparation_reverification_source/1",
            "recovery_mode":"interrupted_unreceipted_saved_source","parent_run_root":str(parent),
            "parent_run_report":report,"parent_config":config,"parent_case_config":entry,"parent_canonical":parent_canonical,
            "parent_working_project_path":str(working),"source_project_path":str(source),"design_name":"Model",
            "manifest_bound_project_path":str(run_root/"runtime/continuation"/model/"source.aedt"),
            "staged_project_path":str(run_root/"outputs"/f"{number:03d}"/"reverify-source.aedt"),
            "interrupted_parent":interruption}
        result[model]={"source":source,"source_history":history,"provenance":provenance}
    return result


def _path_budget(project: Path, design_name: str) -> None:
    projected = project.parent / (project.stem+".aedtresults") / (design_name+".results") / "DV16_S15_V99_F99" / "matrixReordering_1x1_CotreeOff_Full.datx"
    if len(str(projected)) > 240:
        raise ValueError("Projected native result path exceeds 240 characters; shorten --run-root")


def _worker_source() -> str:
    return batch_bootstrap.render_preamble("worker") + '''
from hfss_construction.model_preparation_contract import validate_preparation_contract
_preparation_config = data_protocol.object_bytes((runtime/"prep-config.yaml").read_bytes(), "Preparation config")
for _case in _preparation_config["cases"]:
    import json as _preparation_json
    _canonical = _preparation_json.loads(_member(runtime, _case["canonical_path"]).read_text(encoding="utf-8"))
    validate_preparation_contract(_canonical)
if bootstrap_args.preflight_only:
    publish_yaml(run/"preparation-preflight.yaml", {"schema":"metaclaw.hfss_preparation_snapshot_preflight/1",
        "accepted":True, "case_count":len(_preparation_config["cases"]), "native_launched":False, "analyze_calls":0})
else:
    from hfss_construction.model_preparation import run_snapshot
    _preparation_result = run_snapshot(run)
    if type(_preparation_result) is int:
        raise SystemExit(_preparation_result)
'''


def _supervisor_source() -> str:
    # This bounded process is deliberately separate from native session cleanup,
    # which is owned by run_snapshot's proven Desktop lease and finally block.
    return batch_bootstrap.render_preamble("supervisor") + '''
import subprocess as _preparation_subprocess
_preparation_config = data_protocol.object_bytes((runtime/"prep-config.yaml").read_bytes(), "Preparation config")
_preparation_command = [sys.executable, "-I", str(runtime/"hfss/runner.py"), str(run),
    "--manifest-sha256", bootstrap_args.manifest_sha256, "--nonce", bootstrap_args.nonce]
if bootstrap_args.preflight_only:
    _preparation_command.append("--preflight-only")
with (run/"worker.stdout.log").open("xb") as _worker_out, (run/"worker.stderr.log").open("xb") as _worker_err:
    _preparation_child = _preparation_subprocess.run(_preparation_command,
        stdout=_worker_out, stderr=_worker_err, timeout=_preparation_config["timeout_seconds"],
        creationflags=getattr(_preparation_subprocess, "CREATE_NO_WINDOW", 0))
raise SystemExit(_preparation_child.returncode)
'''


def stage_snapshot(compilation: Mapping[str, Any], run_root: str | Path, *,
                   selected: Sequence[str] | None = None, timeout_seconds: int = 21600,
                   module_directory: str | Path | None = None, helper_source: str | None = None,
                   native_diagnostic: Mapping[str, Any] | None = None,
                   coordinated_peer_roots: Sequence[str | Path] = (), native_asset_cache: bool = False,
                   native_cache_byte_aliases: bool = False,
                   reverify_from_attempt: str | Path | None = None,
                   recover_interrupted_from_attempt: str | Path | None = None,
                   recover_saved_from_attempt: str | Path | None = None,
                   augment_blocked_drafts_from_attempt: str | Path | None = None,
                   recovery_owner_failure: str | Path | None = None,
                   native_memory_gib: int = 64, extended_native_import_window: bool = False,
                   case_order: str = "canonical",native_readback_mode: str = "working_and_retained",
                   component_probe_strategy: str = "clipboard_clone", native_model_extent: int | None = None,
                   native_extent_qualification: str | Path | None = None,
                   reference_project: str | Path | None = None,
                   reference_run_report: str | Path | None = None) -> dict:
    """Create a new exact manifest-bound runtime; canonical bytes stay unchanged."""
    if type(extended_native_import_window) is not bool:
        raise ValueError("Extended native-import window requires an explicit Boolean")
    if native_readback_mode not in ("working_and_retained","retained_only"):
        raise ValueError("Native readback mode must be working_and_retained or retained_only")
    if component_probe_strategy not in ("clipboard_clone","native_duplicate_translate"):
        raise ValueError("Component probe strategy must be clipboard_clone or native_duplicate_translate")
    maximum_seconds = EXTENDED_MAX_SECONDS if extended_native_import_window else MAX_SECONDS
    if type(timeout_seconds) is not int or not 60 <= timeout_seconds <= maximum_seconds:
        raise ValueError(f"Snapshot lifetime must be 60-{maximum_seconds} seconds")
    if type(native_memory_gib) is not int or native_memory_gib not in (64, 128):
        raise ValueError("Native preparation memory limit must be exactly 64 or 128 GiB")
    if not isinstance(case_order, str) or case_order not in {"canonical", "source_size_ascending"}:
        raise ValueError("Unknown preparation case order")
    cases = select_cases(compilation, selected)
    if not cases:
        raise ValueError("At least one explicit canonical case is required")
    if case_order == "source_size_ascending":
        def source_cost(case):
            paths = {asset["path"] for asset in case["geometry_assets"]}
            sizes = [batch_worker.no_reparse(Path(path)).stat().st_size for path in paths]
            return max(sizes, default=0), sum(sizes), case["model_id"]
        cases = sorted(cases, key=source_cost)
    cache_probe = native_diagnostic is not None and native_diagnostic.get("kind") == "native_source_cache_probe"
    if type(native_asset_cache) is not bool or (native_asset_cache and native_diagnostic is not None and not cache_probe):
        raise ValueError("Native asset-cache pilot requires explicit Boolean selection without another diagnostic")
    if cache_probe and not native_asset_cache:
        raise ValueError("Native source-cache probe requires the explicit asset-cache pilot")
    if type(native_cache_byte_aliases) is not bool or (native_cache_byte_aliases and not native_asset_cache):
        raise ValueError("Exact-byte alias selection requires the explicit native asset-cache pilot")
    modes=[reverify_from_attempt,recover_interrupted_from_attempt,recover_saved_from_attempt,augment_blocked_drafts_from_attempt]
    if (sum(value is not None for value in modes)>1 or
            (recover_interrupted_from_attempt is None and recover_saved_from_attempt is None)!=(recovery_owner_failure is None)):
        raise ValueError("Choose one continuation mode; interrupted recovery requires the explicit owner failure record")
    continuation_parent=next((value for value in modes if value is not None),None)
    if reference_run_report is not None and reference_project is None:
        raise ValueError("A reference run report requires --reference-project")
    if reference_project is not None:
        if (native_diagnostic is not None or continuation_parent is not None or native_asset_cache
                or native_model_extent is not None or native_extent_qualification is not None):
            raise ValueError("Reference reuse cannot mix continuation, cache, import-profile or diagnostics")
        from .model_preparation_reference import inspect_reference_project, validate_reference_target
        inspected = inspect_reference_project(reference_project, run_report_path=reference_run_report)
        for case in cases:
            validate_reference_target(case, inspected["canonical"],
                guard_source_paths=inspected["guard_source_paths"] or None)
    extent_qualification=None
    if native_model_extent is not None or native_extent_qualification is not None:
        if (type(native_model_extent) is not int or native_model_extent!=100 or native_extent_qualification is None
                or not native_asset_cache or native_diagnostic is not None or continuation_parent is not None
                or component_probe_strategy!="clipboard_clone" or len(cases)!=1):
            raise ValueError("Explicit qualified Square extent100 requires source cache, clipboard probes and one new physical case")
        extent_path=batch_worker.no_reparse(Path(native_extent_qualification)).resolve(strict=True)
        extent_qualification=_read_json(extent_path)
        from .model_preparation_import_profile import validate_extent100_case
        validate_extent100_case(cases[0],extent_qualification,extent_qualification["source_snapshot_path"])
    if native_readback_mode=="retained_only" and (native_diagnostic is not None or continuation_parent is not None):
        raise ValueError("Native retained_only mode applies to new physical construction, not diagnostics or continuation")
    if continuation_parent is not None and (native_diagnostic is not None or native_asset_cache):
        raise ValueError("Reverification cannot mix source construction or support diagnostics")
    if native_diagnostic is not None:
        if native_diagnostic.get("kind") not in {"faceted_step_source_probe", "native_source_cache_probe"} or len(cases) != 1:
            raise ValueError("Only one explicitly selected source asset import diagnostic is admitted")
        assets = [a for a in cases[0]["geometry_assets"] if a["asset_id"] == native_diagnostic.get("asset_id")]
        if len(assets) != 1 or assets[0].get("format") != "stl":
            raise ValueError("Diagnostic requires an exact selected original STL asset")
        if cache_probe:
            legacy = {"kind", "asset_id"}
            interpreted = legacy | {"point_coincidence_tolerance", "source_coordinate_frame", "verify_native_facets"}
            extent_fields=legacy|{"native_model_extent","source_coordinate_frame","verify_native_facets"}
            if set(native_diagnostic) not in (legacy, interpreted,extent_fields):
                raise ValueError("Unknown source-cache diagnostic interpretation")
            if set(native_diagnostic) == interpreted and not (
                    type(native_diagnostic["point_coincidence_tolerance"]) is float
                    and native_diagnostic["point_coincidence_tolerance"] == 1e-9
                    and native_diagnostic["source_coordinate_frame"] == "identity"
                    and native_diagnostic["verify_native_facets"] is True
                    and assets[0]["material_role"] == "conductive_pla" and assets[0]["model"] is True):
                raise ValueError("Only the explicit source-identity raw1e-9 import diagnostic is admitted")
            if set(native_diagnostic)==extent_fields and not (
                    type(native_diagnostic["native_model_extent"]) is int and native_diagnostic["native_model_extent"]==100
                    and native_diagnostic["source_coordinate_frame"]=="identity" and native_diagnostic["verify_native_facets"] is True
                    and assets[0]["material_role"]=="conductive_pla" and assets[0]["model"] is True
                    and component_probe_strategy=="clipboard_clone"):
                raise ValueError("Only the explicit original-STL identity extent100 clipboard probe is admitted")
        else:
            legacy={"kind","asset_id","step_path","conversion_receipt_path","facet_evidence_path","schema_receipt_path"}
            conditioned=legacy|{"construction_scale_power"}
            extent_fields=legacy|{"native_model_extent"}
            if set(native_diagnostic) not in (legacy,conditioned,extent_fields):
                raise ValueError("Unknown faceted derivative diagnostic descriptor")
            if set(native_diagnostic)==conditioned and not (type(native_diagnostic["construction_scale_power"]) is int
                    and native_diagnostic["construction_scale_power"]==8 and assets[0]["material_role"]=="conductive_pla"
                    and assets[0]["model"] is True):
                raise ValueError("Only the exact power8 modeled conductive-PLA construction diagnostic is admitted")
            if set(native_diagnostic)==extent_fields and not (type(native_diagnostic["native_model_extent"]) is int
                    and native_diagnostic["native_model_extent"]==100 and assets[0]["material_role"]=="conductive_pla"
                    and assets[0]["model"] is True and component_probe_strategy=="clipboard_clone"):
                raise ValueError("Only the explicit unscaled native extent100 clipboard diagnostic is admitted")
            if component_probe_strategy!="clipboard_clone" and set(native_diagnostic)!=conditioned:
                raise ValueError("Native duplicate is admitted only for the explicit conditioned faceted diagnostic")
    root = batch_worker.no_reparse(Path(run_root).absolute())
    retained = batch_worker.no_reparse(Path(compilation["output"]).absolute())
    if root == retained or root.is_relative_to(retained) or retained.is_relative_to(root):
        raise ValueError("Active run root and retained canonical output must not overlap")
    if root.exists():
        raise FileExistsError("Run root already exists; preserve prior attempts and use a new short run root")
    continuations = (_saved_recovery_sources(cases,continuation_parent,root,owner_failure_path=recovery_owner_failure)
        if recover_saved_from_attempt is not None else _reverification_sources(cases,continuation_parent,root,
        interrupted=recover_interrupted_from_attempt is not None,owner_failure_path=recovery_owner_failure,
        blocked_draft_notes=augment_blocked_drafts_from_attempt is not None)
        if continuation_parent is not None else {})
    if component_probe_strategy != "clipboard_clone" and continuations:
        from .model_preparation_reverify import DRAFT_NOTES_MODE,SAVED_MODE
        if any(row["provenance"].get("recovery_mode") not in (DRAFT_NOTES_MODE,SAVED_MODE) for row in continuations.values()):
            raise ValueError("Native duplicate readback is admitted only for explicit Notes or unreceipted saved-source recovery")
    peers = []
    if coordinated_peer_roots:
        from .model_preparation import validate_coordinated_peer
        if len(coordinated_peer_roots) > 32:
            raise ValueError("At most 32 explicitly coordinated native peers are permitted")
        for peer_root in coordinated_peer_roots:
            peer_path = batch_worker.no_reparse(Path(peer_root).absolute()).resolve(strict=True)
            session = batch_worker.read_data(batch_worker.no_reparse(peer_path/"lease.yaml"))
            peer = {"run_root": str(peer_path), "session": session}
            validate_coordinated_peer(peer)
            if any(existing["session"]["pid"] == session["pid"] for existing in peers):
                raise ValueError("Duplicate coordinated native peer")
            peers.append(peer)
    # Refuse long result paths before writing source assets or consuming licenses.
    for index, case in enumerate(cases, 1):
        validate_preparation_contract(case)
        _path_budget(root / "outputs" / f"{index:03d}" / "model.aedt", case["model_id"])
    modules = Path(module_directory or Path(__file__).parent)
    sources = {name: batch_worker.no_reparse(modules/name) for name in MODULE_NAMES}
    if not all(path.is_file() for path in sources.values()):
        raise FileNotFoundError("All authoritative model preparation worker modules must exist before staging")
    if helper_source is None:
        from ..hfss_adapter import render_hfss_pyaedt_script
        helper_source = render_hfss_pyaedt_script()
    if not isinstance(helper_source, str) or not helper_source.strip():
        raise ValueError("An explicit active-adapter helper source is required")
    root.mkdir(parents=True)
    runtime = root / "runtime"
    runtime.mkdir()
    for name, source in sources.items():
        _copy_new(source, runtime/"hfss_construction"/name)
    _new_file(runtime/"hfss_construction/__init__.py", b'"""Sealed preparation worker package."""\n')
    _new_file(runtime/"hfss/__init__.py", b'"""Bound native preparation entrypoint."""\n')
    _new_file(runtime/"helper.py", helper_source.encode("utf-8"))
    _new_file(runtime/"hfss/runner.py", _worker_source().encode("utf-8"))
    _new_file(runtime/"run_supervisor.py", _supervisor_source().encode("utf-8"))
    batch_bootstrap.stage_protocol(runtime)
    asset_paths, copied_assets, roster = {}, {}, []
    output = Path(compilation["output"])
    for index, case in enumerate(cases, 1):
        relative = f"canonical/{case['model_id']}.json"
        source = output/relative
        if source.read_bytes() != _json_bytes(case):
            raise RuntimeError("Retained canonical input changed before snapshot staging")
        _copy_new(source, runtime/relative)
        native_id = ("DIAG_CACHE_"+case["model_id"] if cache_probe else
                     "DIAG_FACETED_"+case["model_id"]+"_"+native_diagnostic["asset_id"]
                     if native_diagnostic else case["model_id"])
        roster.append({"model_id": case["model_id"], "canonical_path": relative,
                       "project_path": f"outputs/{index:03d}/model.aedt",
                       "retained_project_path": str(output.parent / "native" / root.name / native_id / "model.aedt")})
        if case["model_id"] in continuations:
            continuation = continuations[case["model_id"]]
            base = "continuation/"+case["model_id"]+"/"
            _copy_new(continuation["source"], runtime/(base+"source.aedt"))
            if "source_history" in continuation:
                _new_file(runtime/(base+"receipt.yaml"),data_protocol.document_bytes(continuation["source_history"]))
            else:_copy_new(continuation["receipt_path"], runtime/(base+"receipt.yaml"))
            _new_file(runtime/(base+"provenance.json"), _json_bytes(continuation["provenance"]))
            roster[-1].update(reverify_source_path=base+"source.aedt", reverify_receipt_path=base+"receipt.yaml",
                              reverify_provenance_path=base+"provenance.json")
            if continuation["provenance"].get("recovery_mode"):
                roster[-1]["recovery_mode"]=continuation["provenance"]["recovery_mode"]
                roster[-1]["verified_existing_project_path"]=str(continuation["source"])
        for asset in case["geometry_assets"]:
            original = asset["path"]
            source_asset = batch_worker.no_reparse(Path(original)).resolve(strict=True)
            key = os.path.normcase(str(source_asset))
            if key not in copied_assets:
                destination = runtime/"assets"/f"{len(copied_assets)+1:04d}{source_asset.suffix.lower()}"
                _copy_new(source_asset, destination)
                copied_assets[key] = str(destination)
            asset_paths[original] = copied_assets[key]
    config = {"schema": "metaclaw.hfss_model_preparation_snapshot/1", "cases": roster,
              "asset_paths": asset_paths, "manifest_path": "input-manifest.yaml", "entrypoint": "hfss/runner.py",
              "helper_path": "helper.py", "timeout_seconds": timeout_seconds,
              "retained_project_root": str(output.parent / "native" / root.name),
              "preparation_job_committed_memory_limit_bytes": native_memory_gib * 1024**3,
              "operation": "prepare_save_reopen_only", "analyze_calls_allowed": 0,
              "native_readback_mode":native_readback_mode,
              "component_probe_strategy":component_probe_strategy,
              "analyze_calls_required": 0, "solve_requested": False,
              "qualified": False, "authorizations": AUTHORIZATIONS}
    if reference_project is not None:
        from .model_preparation_reference import stage_reference_project
        config["reference_project"] = stage_reference_project(reference_project, runtime,
                                                              run_report_path=reference_run_report)
    if extended_native_import_window:
        config["extended_native_import_window"] = True
    if case_order != "canonical":
        config["case_order"] = case_order
    if native_asset_cache:
        config["native_asset_cache"] = {"mode": "native_pilot", "max_assets": 16, "max_native_objects": 128,
                                        "max_committed_bytes": (native_memory_gib * 3 // 4) * 1024**3}
        if native_cache_byte_aliases:
            config["native_asset_cache"]["permit_byte_identical_aliases"] = True
    if extent_qualification is not None:
        _copy_new(extent_path,runtime/"import-profile/qualification.json")
        _copy_new(batch_worker.no_reparse(Path(extent_qualification["source_snapshot_path"])).resolve(strict=True),
                  runtime/"import-profile/qualified-original-source.stl")
        config["native_import_profile"]={"native_model_extent":100,"qualification_path":"import-profile/qualification.json",
            "source_snapshot_path":"import-profile/qualified-original-source.stl"}
    if peers:
        config["coordinated_peer_sessions"] = peers
    if native_diagnostic:
        staged_diagnostic = {"kind": native_diagnostic["kind"], "asset_id": native_diagnostic["asset_id"]}
        if cache_probe and "point_coincidence_tolerance" in native_diagnostic:
            staged_diagnostic.update({key: native_diagnostic[key] for key in
                ("point_coincidence_tolerance", "source_coordinate_frame", "verify_native_facets")})
        if cache_probe and "native_model_extent" in native_diagnostic:
            staged_diagnostic.update({key:native_diagnostic[key] for key in ("source_coordinate_frame","verify_native_facets")})
        if "construction_scale_power" in native_diagnostic:
            staged_diagnostic["construction_scale_power"]=native_diagnostic["construction_scale_power"]
        if "native_model_extent" in native_diagnostic:
            staged_diagnostic["native_model_extent"]=native_diagnostic["native_model_extent"]
        diagnostic_files = () if cache_probe else (
            ("step_path", "source-facets.step"), ("conversion_receipt_path", "conversion-receipt.json"),
            ("facet_evidence_path", "facet-identity.jsonl"), ("schema_receipt_path", "independent-schema-receipt.json"))
        for key, name in diagnostic_files:
            relative = "diagnostic/"+name
            _copy_new(batch_worker.no_reparse(Path(native_diagnostic[key])).resolve(strict=True), runtime/relative)
            staged_diagnostic[key] = relative
        config["native_diagnostic"] = staged_diagnostic
    _new_file(runtime/CONFIG_NAME, data_protocol.document_bytes(config))
    # Existing product-internal snapshot bindings are required by the standard
    # bootstrap. This is the runtime manifest, not a separate delivery audit.
    members = {path.relative_to(runtime).as_posix(): batch_worker.sha(path)
               for path in sorted(runtime.rglob("*")) if path.is_file()}
    manifest = {"schema": "metaclaw.hfss_bound_input_manifest/3.0", "encoding": data_protocol.ENCODING,
                "entrypoint": "hfss/runner.py", "import_root": "hfss", "helper": "helper.py",
                "supervisor_entrypoint": "run_supervisor.py", "files": members,
                "operation": "prepare_save_reopen_only", "analyze_calls_allowed": 0}
    _new_file(runtime/"input-manifest.yaml", data_protocol.document_bytes(manifest))
    receipt = {"schema": "metaclaw.hfss_preparation_snapshot_staging/1", "created_at": _utc(),
               "run_root": str(root), "manifest_path": str(runtime/"input-manifest.yaml"),
               "canonical_index_path": compilation["index_path"], "selected_model_ids": [case["model_id"] for case in cases],
               "case_count": len(cases), "distinct_asset_count": len(copied_assets),
               "canonical_bytes_preserved": True, "native_launched": False, "analyze_calls": 0,
               "qualified": False, "authorizations": AUTHORIZATIONS}
    _new_file(root/RECEIPT_NAME, _json_bytes(receipt))
    return receipt


def _exact_runtime() -> None:
    if sys.version_info[:3] != (3, 11, 7):
        raise RuntimeError("Native preparation requires exact managed CPython 3.11.7")
    for distribution, expected in (("pyaedt", "1.0.1"), ("pythonnet", "3.1.0")):
        actual = importlib.metadata.version(distribution)
        if actual != expected:
            raise RuntimeError(f"Native preparation requires {distribution}=={expected}; installed {actual}")
    if os.name != "nt":
        raise RuntimeError("The admitted preparation runtime requires Windows")


def _owned_job_member_observation(process) -> dict:
    """Diagnostic PID metadata only; the retained Job remains the sole owner."""
    result = {"scope": "owned_job_members_at_query", "control_authority": False,
              "identity_note": "Membership and PID metadata are separate observations; exit or PID reuse is possible.",
              "members": []}
    try:
        import psutil
        pids = process.process_ids()
        result["member_pids"] = pids
        for pid in pids:
            row = {"pid": pid}
            try:
                native = psutil.Process(pid)
                born = native.create_time()
                row.update(creation_time=born, executable=native.exe(), name=native.name())
                row["identity_stable_during_metadata_query"] = native.is_running() and native.create_time() == born
            except (psutil.Error, OSError) as error:
                row["observation_error"] = type(error).__name__ + ": " + str(error)
            result["members"].append(row)
    except Exception as error:
        result["observation_error"] = type(error).__name__ + ": " + str(error)
    return result


def _run_owned_command(command: Sequence[str], root: Path, *, role: str, timeout: int,
                       memory_bytes: int = PREPARATION_MEMORY_BYTES,
                       max_cpu_equivalents: int | None = None) -> int:
    """Reuse the production suspended-before-Job-assignment process owner."""
    if role == 'finite-reference-dispatch':
        if memory_bytes not in (16*1024**3,64*1024**3,128*1024**3):
            raise ValueError('Finite reference dispatch requires its fixed 16 GiB, 64 GiB or CPU-bounded 128 GiB owned-job profile')
        if memory_bytes == 128*1024**3:
            if type(max_cpu_equivalents) is not int or max_cpu_equivalents != 4:
                raise ValueError('128 GiB finite reference requires the four-processor-equivalent CPU hard cap')
        elif max_cpu_equivalents is not None:
            raise ValueError('CPU hard cap is exclusive to the 128 GiB finite reference profile')
    elif max_cpu_equivalents is not None:
        raise ValueError('CPU hard cap is exclusive to the 128 GiB finite reference profile')
    process, receipt, timed_out = None, None, False
    environment = dict(os.environ)
    # Both Python entrypoints use -I, which ignores inherited PYTHONPATH.
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONNOUSERSITE"] = "1"
    with (root/f"{role}.stdout.log").open("xb") as stdout, (root/f"{role}.stderr.log").open("xb") as stderr:
        try:
            cpu_options = {} if max_cpu_equivalents is None else {'max_cpu_equivalents': max_cpu_equivalents}
            process = owned_process.WindowsOwnedProcess(command, cwd=root, env=environment,
                stdout=stdout, stderr=stderr,
                max_memory_bytes=memory_bytes if role in {"preparation-dispatch", "finite-reference-dispatch"} else 1024**3,
                **cpu_options)
            receipt = {"schema": "metaclaw.hfss_preparation_owned_dispatch/1", "role": role,
                       "pid": process.pid, "creation_time": process.creation_time(), "executable": command[0],
                       "created_suspended": process.created_suspended,
                       "assigned_before_resume": process.assigned_before_resume, "resumed": process.resumed,
                       "timeout_seconds": timeout, "max_memory_bytes": memory_bytes if role in {"preparation-dispatch", "finite-reference-dispatch"} else 1024**3,
                       "started_at": _utc(), "accepted": False}
            if max_cpu_equivalents is not None:
                receipt['max_cpu_equivalents'] = max_cpu_equivalents
                receipt['initial_resource_usage'] = process.resource_usage()
            code = process.wait(timeout=timeout)
            deadline = time.monotonic()+15
            tree = process.tree_status()
            while tree["active_processes"] and time.monotonic() < deadline:
                time.sleep(.05)
                tree = process.tree_status()
            receipt.update(returncode=code, tree_before_close=tree, resource_usage=process.resource_usage(),
                           post_root_exit_drain_limit_seconds=15,
                           job_members_before_close=_owned_job_member_observation(process),
                           accepted=code == 0 and tree["active_processes"] == 0,
                           cleanup_required=tree["active_processes"] != 0)
            return code if receipt["accepted"] else (code or 1)
        except subprocess.TimeoutExpired:
            timed_out = True
            if receipt is not None:
                receipt.update(timed_out=True, accepted=False, tree_before_close=process.tree_status(),
                               job_members_before_close=_owned_job_member_observation(process))
            return 124
        finally:
            if process is not None:
                if timed_out:
                    process.terminate()
                    process.wait(timeout=10)
                process.close()
            if receipt is not None:
                receipt["finished_at"] = _utc()
                _new_file(root/f"{role}.owned.yaml", data_protocol.document_bytes(receipt))


def run_snapshot(run_root: str | Path, *, preflight_only: bool = False,
                 license_script: str | Path | None = None, powershell: str = "powershell.exe") -> int:
    """Dispatch one sealed worker after the existing fresh positive-license gate."""
    root = batch_worker.no_reparse(Path(run_root).absolute()).resolve(strict=True)
    runtime = root/"runtime"
    manifest_path = runtime/"input-manifest.yaml"
    manifest = data_protocol.object_bytes(manifest_path.read_bytes(), "Preparation snapshot manifest")
    if manifest.get("schema") != "metaclaw.hfss_bound_input_manifest/3.0":
        raise ValueError("Only sealed generation-3 snapshots are admitted")
    config = data_protocol.object_bytes((runtime/CONFIG_NAME).read_bytes(), "Preparation config")
    memory_bytes = config.get("preparation_job_committed_memory_limit_bytes")
    if type(memory_bytes) is not int or memory_bytes not in (64 * 1024**3, 128 * 1024**3):
        raise ValueError("Bound native job memory limit is unsupported")
    for case in config["cases"]:
        canonical = _read_json(batch_worker.contained(runtime, case["canonical_path"]))
        validate_preparation_contract(canonical)
        _path_budget(batch_worker.contained(root, case["project_path"], must_exist=False), canonical["model_id"])
        if case.get("retained_project_path"):
            _path_budget(batch_worker.no_reparse(Path(case["retained_project_path"])), "Model")
    _exact_runtime()
    identity = batch_worker.sha(manifest_path)
    worker_binding = manifest["files"]["hfss/runner.py"]
    if not preflight_only:
        script = Path(license_script) if license_script else Path(__file__).resolve().parents[4]/"skills/hfss-desktop-pyaedt/scripts/license_gate_v242.ps1"
        if not script.is_file():
            raise FileNotFoundError("The authoritative v242 positive-license gate is unavailable")
        shell_path = shutil.which(powershell)
        if not shell_path:
            raise FileNotFoundError("PowerShell executable for the authoritative license gate is unavailable")
        command = [shell_path, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script),
                   "-OutputPath", str(root/"license.yaml"), "-RunId", root.name,
                   "-InputSha256", identity, "-RunnerSha256", worker_binding]
        result = _run_owned_command(command, root, role="license-gate", timeout=180)
        if result != 0:
            raise RuntimeError("Fresh positive v242 license checkout failed; inspect " + str(root/"license.yaml"))
        batch_worker.validate_license({"root": root, "manifest_path": manifest_path,
                                       "entrypoint_sha256": worker_binding})
    command = [sys.executable, "-I", str(runtime/"run_supervisor.py"), str(root),
               "--manifest-sha256", identity, "--nonce", secrets.token_hex(32)]
    if preflight_only:
        command.append("--preflight-only")
    memory_options = {"memory_bytes": memory_bytes} if memory_bytes != PREPARATION_MEMORY_BYTES else {}
    result = _run_owned_command(command, root, role="preparation-dispatch", timeout=config["timeout_seconds"]+60, **memory_options)
    if result != 0:
        return result
    report_path = root/("preparation-preflight.yaml" if preflight_only else "prep-report.yaml")
    report = data_protocol.object_bytes(report_path.read_bytes(), "Preparation terminal report")
    if report.get("accepted") is not True or report.get("analyze_calls") != 0:
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("compile", "stage", "run"))
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--case", action="append", dest="selected")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=21600)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--peer-attempt-root", action="append", default=[], type=Path)
    parser.add_argument("--native-asset-cache", action="store_true")
    parser.add_argument("--native-cache-byte-aliases", action="store_true")
    parser.add_argument("--native-model-extent",type=int,choices=(100,))
    parser.add_argument("--native-extent-qualification",type=Path)
    parser.add_argument("--reference-project", type=Path,
                        help="Reuse a verified closed periodic control or finite guard stock project.")
    parser.add_argument("--reference-run-report", type=Path,
                        help="Original source-case run report, when retained outside the original run.")
    parser.add_argument("--component-probe-strategy", choices=("clipboard_clone", "native_duplicate_translate"),
                        help="New construction defaults to native_duplicate_translate; recovery defaults to clipboard_clone.")
    parser.add_argument("--reverify-from-attempt", type=Path)
    parser.add_argument("--recover-interrupted-from-attempt", type=Path)
    parser.add_argument("--recover-saved-from-attempt", type=Path)
    parser.add_argument("--augment-blocked-drafts-from-attempt", type=Path)
    parser.add_argument("--recovery-owner-failure", type=Path)
    parser.add_argument("--native-memory-gib", type=int, choices=(64, 128), default=64)
    parser.add_argument("--extended-native-import-window", action="store_true")
    parser.add_argument("--case-order", choices=("canonical", "source_size_ascending"), default="canonical")
    parser.add_argument("--native-readback-mode",choices=("working_and_retained","retained_only"),default="working_and_retained")
    args = parser.parse_args(argv)
    if args.operation in {"stage", "run"} and args.run_root is None:
        parser.error("--run-root is required for stage/run")
    recovery = any((args.reverify_from_attempt, args.recover_interrupted_from_attempt,
                    args.recover_saved_from_attempt, args.augment_blocked_drafts_from_attempt))
    component_probe_strategy = args.component_probe_strategy or (
        "clipboard_clone" if recovery or args.native_model_extent is not None else "native_duplicate_translate")
    if recovery and args.augment_blocked_drafts_from_attempt is None and args.recover_saved_from_attempt is None and component_probe_strategy != "clipboard_clone":
        parser.error("Other recovery modes require component probe strategy clipboard_clone")
    compilation = compile_inputs(args.campaign, args.output, controls=args.controls)
    if args.operation == "compile":
        selected = select_cases(compilation, args.selected)
        print(json.dumps({"canonical_index": compilation["index_path"], "case_count": len(selected),
                          "native_launched": False, "analyze_calls": 0}))
        return 0
    receipt = stage_snapshot(compilation, args.run_root, selected=args.selected, timeout_seconds=args.timeout_seconds,
                             coordinated_peer_roots=args.peer_attempt_root, native_asset_cache=args.native_asset_cache,
                             native_cache_byte_aliases=args.native_cache_byte_aliases,
                             native_model_extent=args.native_model_extent,native_extent_qualification=args.native_extent_qualification,
                             reference_project=args.reference_project, reference_run_report=args.reference_run_report,
                             component_probe_strategy=component_probe_strategy,
                             reverify_from_attempt=args.reverify_from_attempt, native_memory_gib=args.native_memory_gib,
                             recover_interrupted_from_attempt=args.recover_interrupted_from_attempt,
                             augment_blocked_drafts_from_attempt=args.augment_blocked_drafts_from_attempt,
                             recover_saved_from_attempt=args.recover_saved_from_attempt,
                             recovery_owner_failure=args.recovery_owner_failure,
                             extended_native_import_window=args.extended_native_import_window, case_order=args.case_order,
                             native_readback_mode=args.native_readback_mode)
    print(json.dumps({key: receipt[key] for key in ("run_root", "case_count", "distinct_asset_count", "native_launched", "analyze_calls")}))
    if args.operation == "stage":
        return 0
    return run_snapshot(args.run_root, preflight_only=args.preflight_only)


if __name__ == "__main__":
    raise SystemExit(main())
