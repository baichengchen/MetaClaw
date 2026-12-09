"""Pure admission for source-identical finite guard stocks; never launch AEDT."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
import re

from .model_preparation_contract import FINITE_KIND, validate_preparation_contract


GUARDS = tuple(f"{quadrant}_{half}" for quadrant in ("NE", "SW", "NW", "SE") for half in ("LOWER", "UPPER"))
RUNTIME = {"python": "3.11.7", "pyaedt": "1.0.1", "aedt": "2024.2", "installation": "v242",
           "transport": "gRPC", "new_owned_desktop_required": True}


def _require(condition, message):
    if not condition:
        raise ValueError("HFSS finite reference: " + message)


def _same_path(first, second):
    return isinstance(first, (str, Path)) and isinstance(second, (str, Path)) and Path(first).resolve() == Path(second).resolve()


def stock_family(canonical):
    _require(canonical.get("model_kind") == FINITE_KIND and not canonical.get("control"), "finite guard stock required")
    families = {"FINITE_BASELINE": "baseline_stockbridge", "FINITE_DMP00": "damping_clearance"}
    _require(canonical.get("model_id") in families, "stock must be FINITE_BASELINE or FINITE_DMP00")
    return families[canonical["model_id"]]


def guard_assets(canonical):
    assets = canonical.get("geometry_assets", [])
    _require(isinstance(assets, list) and len({a.get("asset_id") for a in assets}) == len(assets), "duplicate or missing asset identifiers")
    guards = {a["asset_id"]: a for a in assets if a.get("asset_id") in GUARDS}
    _require(set(guards) == set(GUARDS), "all eight declared guard assets required")
    for guard in guards.values():
        _require(guard.get("format") == "stl" and guard.get("length_unit") == "mm"
                 and guard.get("expected_connected_solids") == 1 and guard.get("model") is True
                 and guard.get("solve_inside") is True and guard.get("material_role") == "conductive_pla",
                 "guard stock requires original modeled conductive PLA STL solids")
    return guards


def validate_finite_target(target, source):
    """Refuse a different geometry/pose family before any native operation."""
    validate_preparation_contract(target)
    family = stock_family(source)
    _require(target.get("model_kind") == FINITE_KIND and not target.get("control"), "finite non-control target required")
    model = target.get("model_id", "")
    supported = (re.fullmatch(r"FINITE_STB0[0-6]", model) is not None if family == "baseline_stockbridge" else
                 re.fullmatch(r"FINITE_(?:DMP0[0-6]|CLD0[1-6])", model) is not None)
    _require(supported, "target differs from the declared guard stock family")
    old, new = guard_assets(source), guard_assets(target)
    for asset_id in GUARDS:
        _require({k: v for k, v in old[asset_id].items() if k != "path"}
                 == {k: v for k, v in new[asset_id].items() if k != "path"},
                 "inherited guard geometry, material flags or assembly transform differs: " + asset_id)
    for key in ("runtime", "units", "time_convention", "finite", "frequency", "study", "output_definitions"):
        _require(source.get(key) == target.get(key), "target changes the supported finite study/source contract: " + key)
    for role in ("conductive_pla", "air"):
        _require(source["materials"].get(role) == target["materials"].get(role), "inherited material definition differs: " + role)
    return {"family": family, "guard_asset_ids": list(GUARDS), "target_model_id": model}


def validate_finite_reference_records(canonical, receipt, run_report, *, source_project):
    """Accept a verified closed case independently of its still-active owner.

    A live family's accepted case is already saved, independently reopened and
    closed. This does not claim that the original worker/session has completed.
    The new target must independently pass its own final readback and release.
    """
    validate_preparation_contract(canonical)
    family = stock_family(canonical)
    guards = guard_assets(canonical)
    _require(canonical.get("runtime") == RUNTIME, "stock runtime differs")
    _require(receipt.get("schema") == "metaclaw.hfss_model_preparation_receipt/1"
             and receipt.get("case_id") == canonical["model_id"]
             and all(receipt.get(k) is True for k in ("accepted", "native_saved", "native_reopened",
                 "native_closed_before_reopen", "reopened_project_closed", "retained_native_saved",
                 "retained_native_reopen_verified", "retained_project_closed")),
             "stock case lacks complete retained save/reopen/close evidence")
    _require(_same_path(receipt.get("retained_project_path"), source_project)
             and _same_path(receipt.get("retained_native_project_path"), source_project), "stock file differs from native evidence")
    geometry, em = receipt.get("retained_geometry", {}), receipt.get("retained_em", {})
    from .model_preparation_em import expected_nonphysical_object_names
    _require(all(geometry.get(k) is True for k in ("accepted", "connected_components_verified", "full_geometry_verified"))
             and geometry.get("connected_component_verification_pending") is False
             and isinstance(geometry.get("native_inventory"), Mapping)
             and isinstance(geometry.get("unmapped_native_objects"), list)
             and sorted(geometry["unmapped_native_objects"]) == sorted(expected_nonphysical_object_names(canonical)),
             "stock lacks complete original connected geometry proof")
    _require(all(em.get(k) is True for k in ("native_registry_verified", "saved_boundary_source_values_verified",
                 "setup_mesh_semantics_verified"))
             and em.get("saved_report_expression_source_semantics_require_additional_readback") is False
             and isinstance(receipt.get("construction_em"), Mapping), "stock lacks full finite EM definitions")
    mapping = receipt.get("construction_geometry", {}).get("asset_mapping", {}).get("assets")
    _require(isinstance(mapping, list) and [a.get("asset_id") for a in mapping]
             == [a["asset_id"] for a in canonical["geometry_assets"]], "stock source-to-native mapping differs")
    by_id = {a["asset_id"]: a for a in mapping}
    names = []
    for asset_id, spec in guards.items():
        row = by_id[asset_id]
        _require(isinstance(row.get("object_names"), list) and len(row["object_names"]) == 1
                 and row.get("material_role") == spec["material_role"]
                 and row.get("transform_matrix4x4") == spec["transform_matrix4x4"]
                 and row.get("applied_transform_count") == 1 and isinstance(row.get("native_transform_trace"), list),
                 "stock guard lineage differs: " + asset_id)
        names.extend(row["object_names"])
    _require(len(names) == len(set(names)) == 8 and all(geometry["native_inventory"].get(name) == "solid" for name in names),
             "stock guard native inventory differs")
    _require(run_report.get("schema") == "metaclaw.hfss_model_preparation_run/1", "stock run schema differs")
    session = run_report.get("session", {})
    _require(session.get("version") == "2024.2" and str(session.get("executable", "")).replace("\\", "/").casefold()
             == "c:/program files/ansysem/v242/win64/ansysedt.exe", "stock native executable/version differs")
    rows = [r for r in run_report.get("cases", []) if r.get("case_id") == canonical["model_id"]]
    _require(len(rows) == 1 and rows[0].get("accepted") is True
             and _same_path(rows[0].get("project_path"), receipt.get("project_path"))
             and _same_path(rows[0].get("retained_project_path"), source_project), "stock run does not bind this accepted closed case")
    cleanup = run_report.get("cleanup")
    normal = (run_report.get("status") == "complete" and run_report.get("accepted") is True and bool(run_report.get("finished_at"))
        and isinstance(cleanup, Mapping) and all(cleanup.get(k) is True for k in
            ("accepted", "api_returned_true", "baseline_untouched", "owned_process_exited"))
        and cleanup.get("forced_termination") is False)
    active = run_report.get("status") == "starting" and run_report.get("accepted") is False and cleanup is None
    _require(normal or active, "stock owner must be normally complete or an active family with this independently closed case")
    for document in (canonical, receipt, run_report, geometry, em):
        value = document.get("analyze_calls", document.get("analyze_calls_allowed"))
        _require(document.get("qualified") is False and type(value) is int and value == 0, "stock qualification/analysis state differs")
    trace = receipt.get("native_call_trace", {})
    _require(type(trace.get("analyze_calls")) is int and trace["analyze_calls"] == 0
             and trace.get("blocked_analysis_attempts") == []
             and trace.get("boundary") == "PyAEDT1.0.1.AedtObjWrapper.__Invoke__",
             "stock case lacks an actual zero-analysis call prefix")
    _require(all(receipt.get(k) is False for k in ("solved", "converged", "scientifically_validated")), "stock includes solution claims")
    return {"reference_case_id": canonical["model_id"], "reference_kind": "finite_guard_stock", "guard_stock_family": family,
            "source_case_closed_verified": True, "closed_reference_session_verified": normal,
            "closed_via_normal_owned_desktop_exit": normal, "source_owner_release_verified": normal,
            "source_owner_status_at_snapshot": run_report["status"], "retained_project_closed_observation": True,
            "basis_phase_qualification": deepcopy(em.get("basis_phase_qualification")),
            "qualified": False, "solved": False, "analyze_calls_allowed": 0}
