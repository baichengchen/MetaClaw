"""Stage and copy a closed, verified HFSS stock project.

This module performs no native calls. The existing owned preparation worker
opens only the new mutable copy, imports the requested geometry and invokes
the existing EM lowering in explicit reuse mode.
"""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
import json
from pathlib import Path
import shutil

from .batch_worker import no_reparse, read_data


SCHEMA = "metaclaw.hfss_model_preparation_reference/1"
FILES = {
    "project": "reference/stock.aedt",
    "canonical": "reference/CANONICAL.json",
    "receipt": "reference/receipt.yaml",
    "run_report": "reference/prep-report.yaml",
}


def _require(condition, message):
    if not condition:
        raise ValueError("HFSS reference project: " + message)


def _same_path(first, second):
    return isinstance(first, (str, Path)) and Path(first).resolve() == Path(second).resolve()


def _source_file(path, *, suffix=None):
    path = Path(path)
    _require(path.is_absolute(), "an absolute input path is required")
    path = no_reparse(path).resolve(strict=True)
    _require(path.is_file() and path.stat().st_nlink == 1, "input must be a regular, unlinked file")
    if suffix:
        _require(path.suffix.casefold() == suffix, "input extension differs")
    return path


def _unlocked(project):
    candidates = (Path(str(project) + ".lock"), project.with_suffix(".lock"))
    _require(not any(path.exists() for path in candidates), "reference is locked")


def _identity(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _same_bytes(first, second):
    with first.open("rb") as a, second.open("rb") as b:
        while True:
            aa, bb = a.read(1024 * 1024), b.read(1024 * 1024)
            _require(aa == bb, "create-only copy differs from its source")
            if not aa:
                return


def _copy_new(source, target):
    _require(not target.exists(), "refusing to overwrite a reference copy")
    before = _identity(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    no_reparse(target)
    with source.open("rb") as incoming, target.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
    _require(before == _identity(source), "reference changed while copying")
    _same_bytes(source, target)
    _require(before == _identity(source), "reference changed while checking the copy")


def validate_reference_records(canonical, receipt, run_report, *, source_project):
    """Require retained native evidence, separately from future target proof."""
    from .model_preparation_contract import FINITE_KIND, validate_preparation_contract
    validate_preparation_contract(canonical)
    if canonical.get("model_kind") == FINITE_KIND:
        from .model_preparation_finite_reference import validate_finite_reference_records
        return validate_finite_reference_records(canonical, receipt, run_report, source_project=source_project)
    _require(canonical.get("model_kind") == "two_sided_unbacked_periodic_screen"
             and canonical.get("control", {}).get("kind") == "periodic_empty"
             and canonical.get("geometry_assets") == [],
             "initial reuse supports the configured periodic empty stock only")
    _require(canonical.get("runtime") == {
        "python": "3.11.7", "pyaedt": "1.0.1", "aedt": "2024.2",
        "installation": "v242", "transport": "gRPC", "new_owned_desktop_required": True,
    }, "reference runtime differs from the admitted tuple")
    _require(receipt.get("schema") == "metaclaw.hfss_model_preparation_receipt/1"
             and receipt.get("case_id") == canonical["model_id"]
             and all(receipt.get(key) is True for key in (
                 "accepted", "native_saved", "native_reopened", "retained_native_saved",
                 "retained_native_reopen_verified", "native_closed_before_reopen", "reopened_project_closed"))
             and receipt.get("retained_project_closed", True) is True,
             "reference lacks accepted native save/reopen evidence")
    _require(_same_path(receipt.get("retained_project_path"), source_project)
             and _same_path(receipt.get("retained_native_project_path"), source_project),
             "reference file differs from the retained native readback path")
    geometry = receipt.get("retained_geometry", {})
    em = receipt.get("retained_em", {})
    _require(geometry.get("accepted") is True and geometry.get("mapped_object_count") == 0
             and geometry.get("mapped_connected_solid_count") == 0
             and em.get("native_registry_verified") is True
             and em.get("saved_boundary_source_values_verified") is True
             and em.get("setup_mesh_semantics_verified") is True
             and em.get("saved_report_expression_source_semantics_require_additional_readback") is False
             and isinstance(receipt.get("construction_em"), Mapping),
             "reference geometry/port/setup/mesh readback is incomplete")
    _require(run_report.get("schema") == "metaclaw.hfss_model_preparation_run/1"
             and run_report.get("status") == "complete" and run_report.get("accepted") is True
             and bool(run_report.get("finished_at")), "reference native run is not complete")
    cleanup = run_report.get("cleanup", {})
    _require(all(cleanup.get(key) is True for key in (
                 "accepted", "api_returned_true", "baseline_untouched", "owned_process_exited"))
             and cleanup.get("forced_termination") is False,
             "reference owned session lacks normal release")
    session = run_report.get("session", {})
    _require(session.get("version") == "2024.2"
             and str(session.get("executable", "")).replace("\\", "/").casefold()
                 == "c:/program files/ansysem/v242/win64/ansysedt.exe",
             "reference native executable/version differs")
    cases = [row for row in run_report.get("cases", []) if row.get("case_id") == canonical["model_id"]]
    _require(len(cases) == 1 and cases[0].get("accepted") is True,
             "reference has no unique accepted run case")
    _require(_same_path(cases[0].get("retained_project_path"), source_project)
             and isinstance(receipt.get("project_path"), (str, Path))
             and Path(receipt["project_path"]).is_absolute()
             and _same_path(cases[0].get("project_path"), receipt["project_path"]),
             "reference run case does not bind this retained and working project")
    for document in (canonical, receipt, run_report, geometry, em):
        _require(document.get("qualified") is False,
                 "reference must retain model-only qualification state")
        analysis = document.get("analyze_calls", document.get("analyze_calls_allowed"))
        _require(type(analysis) is int and analysis == 0,
                 "reference includes analysis or lacks a zero-analysis record")
    _require(all(receipt.get(key) is False for key in ("solved", "converged", "scientifically_validated")),
             "reference preparation must not inherit solution claims")
    return {"reference_case_id": canonical["model_id"], "closed_reference_session_verified": True,
            "closed_via_normal_owned_desktop_exit": True,
            "retained_project_closed_observation": receipt.get("retained_project_closed"),
            "basis_phase_qualification": deepcopy(em.get("basis_phase_qualification")),
            "qualified": False, "solved": False, "analyze_calls_allowed": 0}


def _guard_source_layout(canonical):
    from .model_preparation_finite_reference import guard_assets
    result = {}
    for asset in guard_assets(canonical).values():
        if asset["path"] not in result:
            result[asset["path"]] = f"reference/guard_sources/{len(result) + 1:04d}.stl"
    return result


def validate_reference_target(canonical, source_canonical, *, guard_source_paths=None, asset_paths=None):
    from .model_preparation_contract import FINITE_KIND, PERIODIC_KIND
    if source_canonical.get("model_kind") == FINITE_KIND:
        from .model_preparation_finite_reference import guard_assets, validate_finite_target
        result = validate_finite_target(canonical, source_canonical)
        if guard_source_paths is not None:
            old, new = guard_assets(source_canonical), guard_assets(canonical)
            _require(set(guard_source_paths) == {row["path"] for row in old.values()}, "incomplete finite guard source map")
            checked = set()
            for asset_id, target in new.items():
                source = _source_file(guard_source_paths[old[asset_id]["path"]], suffix=".stl")
                _require(asset_paths is None or target["path"] in asset_paths, "target guard is outside bound asset paths")
                requested = _source_file(target["path"] if asset_paths is None else asset_paths[target["path"]], suffix=".stl")
                pair = (str(source), str(requested))
                if pair not in checked:
                    before = (_identity(source), _identity(requested))
                    _same_bytes(source, requested)
                    _require(before == (_identity(source), _identity(requested)), "guard source changed during alias comparison")
                    checked.add(pair)
        return result
    from .model_preparation_em import assess_v242_em_support
    _require(canonical.get("model_kind") == PERIODIC_KIND
             and assess_v242_em_support(canonical)["complete_em_setup_supported"],
             "Reference reuse requires supported periodic target cases; no mode truncation or finite substitution")


def _find_finite_guard_sources(canonical, receipt, report_path):
    """Use original frozen import payloads, or their retained runtime copy."""
    from .model_preparation_finite_reference import guard_assets
    working = Path(receipt["project_path"])
    _require(working.is_absolute() and len(working.parents) >= 3, "stock working project path differs")
    original_runtime = (working.parents[2] / "runtime").resolve()
    imported = {row["asset_id"]: row for row in receipt["construction_geometry"]["asset_mapping"]["assets"]}
    paths = {}
    for asset_id, asset in guard_assets(canonical).items():
        declared = Path(imported[asset_id].get("imported_asset_path", ""))
        _require(declared.is_absolute() and declared.resolve().is_relative_to(original_runtime),
                 "guard import payload is outside its original bound runtime")
        relative = declared.resolve().relative_to(original_runtime)
        retained = report_path.parent / "runtime" / relative
        selected = retained if retained.is_file() else declared
        selected = _source_file(selected, suffix=".stl")
        if asset["path"] in paths:
            _same_bytes(paths[asset["path"]], selected)
        else:
            paths[asset["path"]] = selected
    _require(set(paths) == set(_guard_source_layout(canonical)), "incomplete frozen guard source paths")
    return paths


def inspect_reference_project(project, *, run_report_path=None):
    """Validate the closed source without creating any output or native session."""
    project = _source_file(project, suffix=".aedt")
    _unlocked(project)
    paths = {"project": project,
             "canonical": _source_file(project.parent / "CANONICAL.json", suffix=".json"),
             "receipt": _source_file(project.parent / "receipt.yaml", suffix=".yaml")}
    canonical = json.loads(paths["canonical"].read_text(encoding="utf-8"))
    receipt = read_data(paths["receipt"])
    if run_report_path is None:
        working = Path(receipt.get("project_path", ""))
        _require(working.is_absolute() and len(working.parents) >= 3,
                 "explicit original native run report is required")
        run_report_path = working.parents[2] / "prep-report.yaml"
    paths["run_report"] = _source_file(run_report_path, suffix=".yaml")
    report = read_data(paths["run_report"])
    facts = validate_reference_records(canonical, receipt, report, source_project=project)
    guard_paths = (_find_finite_guard_sources(canonical, receipt, paths["run_report"])
                   if facts.get("reference_kind") == "finite_guard_stock" else {})
    return {"paths": paths, "facts": facts, "canonical": canonical, "guard_source_paths": guard_paths}


def stage_reference_project(project, runtime_root, *, run_report_path=None):
    """Freeze the existing stock and its actual evidence into the sealed input."""
    inspected = inspect_reference_project(project, run_report_path=run_report_path)
    paths, facts = inspected["paths"], inspected["facts"]
    project = paths["project"]
    root = no_reparse(Path(runtime_root))
    _require(root.is_absolute() and root.is_dir(), "existing absolute runtime root required")
    for key, relative in FILES.items():
        _copy_new(paths[key], root / relative)
    guard_layout = _guard_source_layout(inspected["canonical"]) if inspected["guard_source_paths"] else {}
    for original, relative in guard_layout.items():
        _copy_new(inspected["guard_source_paths"][original], root / relative)
    _unlocked(project)
    descriptor = {"schema": SCHEMA, "source_native_project_path": str(project),
            "paths": dict(FILES), "facts": facts,
            "reference_kind": facts.get("reference_kind", "periodic_empty_control"), "source_modified": False,
            "native_launched": False, "source_reports_modified": False}
    if guard_layout:
        descriptor["guard_sources"] = guard_layout
    return descriptor


def load_reference_bundle(runtime_root, descriptor):
    """Read only manifest-contained stock; never open the original project."""
    root = no_reparse(Path(runtime_root)).resolve(strict=True)
    _require(isinstance(descriptor, dict) and descriptor.get("schema") == SCHEMA
             and set(descriptor.get("paths", {})) == set(FILES)
             and descriptor.get("reference_kind") in ("periodic_empty_control", "finite_guard_stock")
             and descriptor.get("source_modified") is False
             and descriptor.get("source_reports_modified") is False,
             "invalid reference descriptor")
    paths = {}
    for key, relative in descriptor["paths"].items():
        _require(relative == FILES[key], "reference payload path differs")
        path = _source_file(root / relative)
        _require(path.is_relative_to(root), "reference payload escapes the bound runtime")
        paths[key] = path
    canonical = json.loads(paths["canonical"].read_text(encoding="utf-8"))
    receipt, report = read_data(paths["receipt"]), read_data(paths["run_report"])
    facts = validate_reference_records(canonical, receipt, report,
                                      source_project=descriptor["source_native_project_path"])
    _require(facts == descriptor.get("facts"), "reference evidence differs from the frozen descriptor")
    _require(descriptor["reference_kind"] == facts.get("reference_kind", "periodic_empty_control"), "reference kind differs from source proof")
    guard_paths = {}
    if descriptor["reference_kind"] == "finite_guard_stock":
        layout = _guard_source_layout(canonical)
        _require(descriptor.get("guard_sources") == layout, "finite guard payload map differs")
        for original, relative in layout.items():
            path = _source_file(root / relative, suffix=".stl")
            _require(path.is_relative_to(root), "finite guard payload escapes the bound runtime")
            guard_paths[original] = str(path)
    else:
        _require("guard_sources" not in descriptor, "periodic stock cannot contain a finite guard payload map")
    bundle = {"project_path": paths["project"], "canonical": canonical,
            "preparation_receipt": receipt, "run_report": report,
            "descriptor": deepcopy(descriptor)}
    if guard_paths:
        bundle["guard_source_paths"] = guard_paths
    return bundle


def copy_reference_for_native(bundle, working_path, *, owned_run_root):
    """Create the one mutable owned copy; the caller then binds it to HFSS."""
    source = _source_file(bundle["project_path"], suffix=".aedt")
    target, root = Path(working_path), no_reparse(Path(owned_run_root)).resolve(strict=True)
    _require(target.is_absolute() and target.suffix.casefold() == ".aedt"
             and target.resolve().is_relative_to(root) and target.resolve() != source,
             "mutable reference copy must stay in the owned run root")
    _copy_new(source, target)
    return {"source_native_project_path": bundle["descriptor"]["source_native_project_path"],
            "bound_snapshot_project_path": str(source), "working_copy_path": str(target),
            "create_only_exact_copy_verified": True, "source_modified": False,
            "source_reports_modified": False, "native_opened": False,
            "qualified": False, "solved": False, "analyze_calls_allowed": 0}
