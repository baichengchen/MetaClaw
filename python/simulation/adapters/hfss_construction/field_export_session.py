"""Bound post-solve field exports with scoped source restoration.

No Desktop lifecycle, solve dispatch, authority creation or dataset admission.
The canonical caller owns the solved session and final lifecycle authentication.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace

from metaclaw_core.aedt_edit.document import AedtDocument, BEGIN_RE, END_RE
from . import field_exports, preparation, unit_sources, data_protocol as native_data

SNAPSHOT_SCHEMA = "metaclaw.hfss-postsolve-field-snapshot/2"
SESSION_SCHEMA = "metaclaw.hfss-unit-field-session/2"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value):
    return native_data.document_bytes(value)


def _digest(value):
    return native_data.canonical_sha256(value)


def _bound(record):
    record = dict(record)
    if "byte_count" in record:
        _require("size" not in record or record["size"] == record["byte_count"], "Conflicting file byte counts")
        record["size"] = record["byte_count"]
    return field_exports._file(record)


def _read(record):
    bound = _bound(record)
    raw = Path(bound["path"]).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == bound["sha256"] and len(raw) == bound["size"], "File changed during read")
    return bound, raw


def _write(path, raw):
    path = preparation._root(path)
    preparation._reject_links(path, allow_missing=True)
    _require(path.parent.is_dir() and not path.exists(), "Evidence requires a new file under an existing parent")
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return _bound({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)})


def _outside_runtime(path, binding):
    destination = preparation._root(path)
    preparation._reject_links(destination, allow_missing=True)
    runtime = Path(binding["runtime_manifest_file"]["path"]).parent.resolve()
    _require(not destination.resolve().is_relative_to(runtime), "Evidence must be outside the immutable bound runtime")
    return destination


def _read_hash(record):
    """Canonical intent/arm records supply SHA without a byte count."""
    value = dict(record)
    path = preparation._root(value["path"])
    preparation._reject_links(path)
    if "size" not in value and "byte_count" not in value:
        value["size"] = path.stat().st_size
    return _read(value)


def _run_binding(binding, simir, request):
    value = copy.deepcopy(binding)
    _require(isinstance(value.get("run_id"), str) and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", value["run_id"]), "Run ID required")
    keys=("runtime_manifest_file", "runner_file", "source_file", "request_file")
    if request.get("schema") == field_exports.LEGACY_REQUEST_SCHEMA:
        keys += ("source_original_file",)
    files = {key: _read(value[key]) for key in keys}
    manifest = native_data.loads(files["runtime_manifest_file"][1])
    _require(manifest.get("schema") == "metaclaw.hfss_bound_input_manifest/3.0", "Canonical bound runtime manifest required")
    runtime = Path(files["runtime_manifest_file"][0]["path"]).parent.resolve()
    for key in keys[1:]:
        path = Path(files[key][0]["path"]).resolve()
        _require(path.is_relative_to(runtime), "Snapshot input is outside the bound runtime")
        relative = path.relative_to(runtime).as_posix()
        _require(manifest["files"].get(relative) == files[key][0]["sha256"], "Snapshot input lacks runtime manifest binding")
        if key == "runner_file":
            _require(relative == manifest.get("entrypoint") == "hfss/runner.py", "Canonical runner entrypoint differs")
    _require(Path(files["runtime_manifest_file"][0]["path"]).name == "bound-input-manifest.yaml"
             and Path(files["source_file"][0]["path"]).name == "simir_input.yaml", "Fresh runtime/source YAML members required")
    if "source_original_file" in files:
        original=files["source_original_file"]
        _require(Path(original[0]["path"]).relative_to(runtime).as_posix() == "hfss/retained/source-original.json"
                 and _canonical(native_data.loads(original[1])) == _canonical(simir), "Original physical source proof differs")
    _require(_canonical(native_data.loads(files["source_file"][1])) == _canonical(simir)
             and _canonical(native_data.loads(files["request_file"][1])) == _canonical(request),
             "Source/request arguments differ from actual bound files")
    value.update({key: data[0] for key, data in files.items()})
    manifest_canonical_sha = native_data.canonical_sha256(manifest)
    value.update(bound_input_manifest_sha256=manifest_canonical_sha,
                 runner_sha256=files["runner_file"][0]["sha256"], source_simir_sha256=_digest(simir), request_sha256=_digest(request))
    return value


def _convergence(record, study, backend):
    """Reapply the canonical algorithm to retained observations, not a new gate."""
    policy = backend.setup_evidence_policy_spec(study)
    _require(policy.get("valid") is True and policy.get("present") is True and "MaxDeltaS" in policy["props"],
             "An explicit source DeltaS convergence policy is required")
    _require(record.get("schema") == "metaclaw.hfss_convergence_gate/1.0" and record.get("accepted") is True,
             "Accepted canonical convergence evidence required")
    values = record.get("delta_s_values")
    _require(isinstance(values, list) and values and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values),
             "Actual finite convergence history required")
    _require(type(record.get("adaptive_passes")) is int and isinstance(record.get("fresh_errors"), list), "Malformed convergence observations")
    # This object adapts retained observations to the existing pure evaluator.
    # It is not a native readback or an authenticated solver profile.
    profile = SimpleNamespace(status=record["raw_status"], num_adaptive_passes=record["adaptive_passes"],
        adaptive_pass=SimpleNamespace(steps={str(i): SimpleNamespace(delta_s_max=v) for i, v in enumerate(values)}))
    setup = SimpleNamespace(name=study["id"], get_profile=lambda: {record["profile_key"]: profile})
    checked = backend.strict_convergence_evidence(setup, policy, record["fresh_errors"])
    _require(checked.get("accepted") is True and all(record.get(k) == v for k, v in checked.items()),
             "Retained convergence does not reproduce the canonical source-policy gate")
    return checked


def _dso_artifacts(journal, binding, backend):
    """Bind retained observations to this run; never create or grant authority."""
    artifacts, records = {}, {}
    for role, schema in (("intent", backend.DSO_INTENT_SCHEMA), ("armed", backend.DSO_ARMED_SCHEMA)):
        bound, raw = _read_hash(journal[role + "_artifact"])
        actual = native_data.loads(raw)
        _require(actual == journal[role] and actual.get("schema") == schema
            and actual.get("encoding") == native_data.ENCODING
            and actual.get("transaction_id") == journal["transaction_id"]
            and actual.get("input_manifest_sha256") == binding["bound_input_manifest_sha256"]
            and actual.get("runner_sha256") == binding["runner_sha256"], "DSO intent/arm runtime binding differs")
        artifacts[role], records[role] = bound, actual
    intent, armed = records["intent"], records["armed"]
    transaction = preparation._root(journal["transaction_root"])
    preparation._reject_links(transaction)
    _require(transaction.name == journal["transaction_id"]
        and all(Path(artifacts[role]["path"]).resolve() == (transaction / (role + ".yaml")).resolve() for role in records)
        and armed.get("intent_sha256") == artifacts["intent"]["sha256"], "DSO journal lineage differs")
    attempt = preparation._root(intent["attempt_root"])
    preparation._reject_links(attempt)
    runtime = Path(binding["runtime_manifest_file"]["path"]).parent.resolve()
    _require(runtime.is_relative_to(attempt.resolve()) and runtime != attempt.resolve(), "DSO attempt does not own this runtime")
    _require(armed.get("process_lease_relative_path") == "evidence/contained-runner-lease.yaml", "DSO lease path differs")
    lease_file, raw = _read_hash({"path": str(attempt / "evidence/contained-runner-lease.yaml"), "sha256": armed["process_lease_sha256"]})
    lease = native_data.loads(raw)
    _require(lease.get("schema") == backend.CONTAINED_RUNNER_LEASE_SCHEMA and lease.get("run_id") == binding["run_id"]
        and lease.get("input_manifest_sha256") == binding["bound_input_manifest_sha256"]
        and lease.get("runner_sha256") == binding["runner_sha256"], "DSO contained-runner lease belongs to another run")
    artifacts["contained_runner_lease"] = lease_file
    for role, schema in (("selection", backend.DSO_SELECTION_SCHEMA), ("restore", backend.DSO_RESTORE_SCHEMA)):
        bound, raw = _read(journal[role + "_artifact"])
        actual = native_data.loads(raw)
        expected = attempt / "evidence" / ("hpc-config-" + role + ".yaml")
        _require(Path(bound["path"]).resolve() == expected.resolve() and actual == journal[role]
            and actual.get("schema") == schema and actual.get("accepted") is True
            and actual.get("encoding") == native_data.ENCODING
            and actual.get("transaction_id") == journal["transaction_id"], "Actual DSO selection/restoration artifact differs")
        artifacts[role] = bound
    selection, restore = journal["selection"], journal["restore"]
    _require(isinstance(intent.get("selected_config_name"), str) and bool(intent["selected_config_name"])
        and intent["selected_config_name"] != intent.get("previous_config_name")
        and selection.get("selected_config_name") == selection.get("selected_config_readback") == intent.get("selected_config_name")
        and selection.get("previous_active_config") == restore.get("expected_restored_config") == intent.get("previous_config_name"),
        "Selected/restored DSO names differ from this run's intent")
    return artifacts


def _resources(record, convergence, plan, binding, study, simir, backend):
    expected_args = {"name": study["id"], "cores": 4, "tasks": 1, "gpus": None, "use_auto_settings": False, "blocking": True}
    _require(record.get("schema") == "metaclaw.hfss_resource_solve/1.0" and record.get("accepted") is True
        and record.get("analyze_setup_returned_true") is True and record.get("analyze_setup_arguments") == expected_args,
        "Canonical completed 1-task/4-core/0-GPU resource solve required")
    profile = record["profile"]
    _require(profile.get("accepted") is True and profile.get("bound_input_manifest_sha256") == binding["bound_input_manifest_sha256"]
        and profile.get("runner_sha256") == binding["runner_sha256"], "Resource profile runtime/runner binding differs")
    profile_file, raw = _read(profile)
    checked = backend.assess_fresh_canary_resource_profile(raw, expected_project=plan["request"]["project_name"],
        expected_design=plan["request"]["design_name"], expected_setup=study["id"],
        expected_frequency=backend.study_setup_frequency_expr(study, simir), minimum_adaptive_passes=convergence["minimum_passes"])
    _require(checked.get("accepted") is True and checked.get("observed") == profile.get("observed")
        and checked["observed"]["adaptive_pass_count"] == convergence["adaptive_passes"], "Retained resource profile is not an actual matching solve")
    journal = record["dso_journal"]
    _require(journal.get("host_terminal_required_after_release") is True, "P0 final closure remains required")
    artifacts = {"profile": profile_file, **_dso_artifacts(journal, binding, backend)}
    restore = journal["restore"]
    _require(restore.get("schema") == backend.DSO_RESTORE_SCHEMA
        and isinstance(restore.get("expected_restored_config"), str)
        and restore["expected_restored_config"] == restore.get("restored_config_readback") == restore.get("final_config_readback"),
        "DSO configuration restoration is not verified")
    return artifacts


def write_solve_snapshot(simir, request, *, path, run_binding, project_file, result_artifacts,
                         convergence, resource_solve, analyze_setup_returned_true, backend, allow_legacy_request=False):
    """Retain real post-solve observations; this does not grant launch authority.

    Caller first saves its owned solved project. File records use path/sha256/size.
    run_binding supplies run_id, runtime_manifest_file, runner_file, source_file,
    request_file. Resource evidence is the canonical resource-solve return value.
    """
    _require(analyze_setup_returned_true is True, "Actual successful analyze_setup return required")
    simir, request, resource_solve, convergence = copy.deepcopy((simir, request, resource_solve, convergence))
    plan = field_exports.plan_exports(simir, request, backend=backend, allow_legacy_request=allow_legacy_request)
    binding = _run_binding(run_binding, simir, request)
    study = next(s for s in simir["studies"] if s["id"] == request["study_id"])
    verified_convergence = _convergence(convergence, study, backend)
    resources = _resources(resource_solve, verified_convergence, plan, binding, study, simir, backend)
    project = _bound(project_file)
    _require(Path(project["path"]).suffix.lower() == ".aedt", "Solved AEDT project required")
    _require(isinstance(result_artifacts, list) and result_artifacts, "Actual nonempty solver-result roster required")
    results = [_bound(r) for r in result_artifacts]
    paths = [str(Path(r["path"]).resolve()).casefold() for r in results]
    _require(len(paths) == len(set(paths)) and str(Path(project["path"]).resolve()).casefold() not in paths, "Result artifacts duplicated or replaced by project")
    binding.update(project_file=project, result_artifacts=results)
    snapshot = {"schema": SNAPSHOT_SCHEMA, "encoding": native_data.ENCODING, "run_binding": binding, "source_simir_sha256": _digest(simir),
        "request_sha256": _digest(request), "solution": plan["solution"], "project_file": project, "result_artifacts": results,
        "analyze_setup_returned_true": True, "convergence": verified_convergence, "resource_solve": resource_solve,
        "verified_resource_artifacts": resources, "native_lifecycle_authenticated": False, "host_p0_closure_required": True,
        "training_admitted": False, "scope": "hash-bound postsolve observations; canonical host authenticates lifecycle separately"}
    native_data.require_yaml_path(path)
    retained = _write(_outside_runtime(path, binding), _canonical(snapshot))
    return {"source_simir_sha256": _digest(simir), "solution": plan["solution"], "project_file": project,
        "native_solve_record": retained, "result_artifacts": results, "convergence_json_pointer": "/convergence"}


def validate_solve_snapshot(simir, request, solve_evidence, *, backend, allow_legacy_request=False):
    """Recheck every bound file and canonical convergence/resource observation."""
    plan = field_exports.plan_exports(simir, request, backend=backend, allow_legacy_request=allow_legacy_request)
    evidence = field_exports._solve_binding(solve_evidence, plan)
    _, raw = _read(evidence["native_solve_record"])
    record = native_data.loads(raw)
    _require(record.get("schema") == SNAPSHOT_SCHEMA and record.get("encoding") == native_data.ENCODING and record.get("analyze_setup_returned_true") is True
        and record.get("source_simir_sha256") == _digest(simir) and record.get("request_sha256") == _digest(request)
        and record.get("solution") == plan["solution"] and solve_evidence["convergence_json_pointer"] == "/convergence",
        "Postsolve snapshot scope differs")
    binding = _run_binding(record["run_binding"], simir, request)
    _require(record["project_file"] == binding["project_file"] == evidence["project_file"]
        and record["result_artifacts"] == binding["result_artifacts"] == evidence["result_artifacts"], "Snapshot project/result binding differs")
    study = next(s for s in simir["studies"] if s["id"] == request["study_id"])
    convergence = _convergence(record["convergence"], study, backend)
    resources = _resources(record["resource_solve"], convergence, plan, binding, study, simir, backend)
    _require(resources == record["verified_resource_artifacts"], "Resource artifact bindings changed")
    return record


def _direct(raw):
    assignments, commands = {}, []
    depth = 0
    for line in raw.splitlines():
        if BEGIN_RE.match(line):
            depth += 1
        elif END_RE.match(line):
            depth -= 1
        elif depth == 1 and line.strip():
            text = line.strip().decode("utf-8")
            match = re.fullmatch(r"([A-Za-z][A-Za-z0-9_]*)=(.*)", text)
            if match:
                _require(match[1] not in assignments, "Duplicate saved source property")
                assignments[match[1]] = match[2]
            else:
                commands.append(text)
    return assignments, commands


def saved_source_state(payload, *, design_name, native_port_names):
    """Read the supported literal modal state from an exact saved checkpoint."""
    document = AedtDocument(payload)
    base = ("AnsoftProject", "HFSSModel")
    model, _ = _direct(document.block_bytes(base))
    _require(model.get("Name") == "'" + design_name + "'", "Saved design name differs")
    attrs, commands = _direct(document.block_bytes(base + ("Solutions",)))
    _require(set(attrs) == {"FieldType", "IncludePortPostProcessing", "UsePerElementArrayPower", "UseSpecifiedIncidentPower"}
        and attrs["FieldType"] == "'NoIncidentWave'" and attrs["UseSpecifiedIncidentPower"] == "false"
        and attrs["IncludePortPostProcessing"] in {"true", "false"}
        and attrs["UsePerElementArrayPower"] in {"true", "false"}, "Unsupported saved global source controls")
    ids = {}
    for name in native_port_names.values():
        boundary, _ = _direct(document.block_bytes(base + ("BoundarySetup", "Boundaries", name)))
        _require(boundary.get("BoundType") == "'Lumped Port'" and re.fullmatch(r"[1-9][0-9]*", boundary.get("ID", "")),
                 "Saved source is not an identified lumped port")
        _require(boundary["ID"] not in ids, "Duplicate saved port ID")
        ids[boundary["ID"]] = name
    sources = {}
    pattern = re.compile(r"SourceEntry\(ID=([1-9][0-9]*), Index=0, Terminal=false, Terminated=false, Magnitude='([^']+)', Phase='([^']+)'\)")
    for text in commands:
        match = pattern.fullmatch(text)
        _require(match is not None and match[1] in ids and ids[match[1]] not in sources, "Unsupported/duplicate saved modal source entry")
        power, phase = unit_sources._quantity(match[2], "W"), unit_sources._quantity(match[3], "deg")
        _require(power >= 0, "Negative incident source power")
        sources[ids[match[1]]] = {"magnitude": match[2], "phase": match[3], "power_w": power, "phase_deg": phase, "mode": 1}
    _require(set(sources) == set(native_port_names.values()), "Saved source roster differs")
    return {"sources": sources, "include_port_post_processing": attrs["IncludePortPostProcessing"] == "true",
        "saved_global_controls": attrs, "specify_system_power": False, "global_incident_power_native_getter_available": False}


def _native_identity(hfss, simir, request, project):
    _require(str(hfss.oproject.GetName()) == request["project_name"] and str(hfss.odesign.GetName()) == request["design_name"]
        and str(hfss.odesign.GetDesignType()) == "HFSS" and str(hfss.odesign.GetSolutionType()) in unit_sources._MODAL_TYPES,
        "Caller-owned native project/design/solution changed")
    actual_path = Path(str(hfss.oproject.GetPath())) / (str(hfss.oproject.GetName()) + ".aedt")
    _require(actual_path.resolve() == Path(project["path"]).resolve(), "Caller-owned project path differs")
    plan = unit_sources.plan_unit_lumped_source(simir, source_id=simir["excitations"][0]["id"], native_port_names=request["native_port_names"])
    names, modes, _ = unit_sources._inventory(hfss.odesign, hfss.osolution, plan["sources"])
    return names, modes


def _native_state(hfss, simir, request, project):
    names, modes = _native_identity(hfss, simir, request, project)
    magnitudes = unit_sources._strings(hfss.osolution.GetAllSourceMagnitudes(), "Native magnitudes")
    phases = unit_sources._strings(hfss.osolution.GetAllSourcePhases(), "Native phases")
    post = unit_sources.normalize_port_post_processing(hfss.osolution.GetIncludePortPostProcessing())
    _require(len(names) == len(magnitudes) == len(phases), "Native source state is incomplete")
    sources = {}
    for name, mode, magnitude, phase in zip(names, modes, magnitudes, phases):
        power = unit_sources._quantity(magnitude, "W")
        _require(power >= 0, "Negative native source power")
        sources[name] = {"magnitude": magnitude, "phase": phase, "power_w": power,
            "phase_deg": unit_sources._quantity(phase, "deg"), "mode": int(mode)}
    return {"sources": sources, "include_port_post_processing": post["value"],
        "port_post_processing_readback": post}


def _state_equal(first, second):
    return first["include_port_post_processing"] == second["include_port_post_processing"] and (
        {name: {key: row[key] for key in ("mode", "power_w", "phase_deg")} for name, row in first["sources"].items()}
        == {name: {key: row[key] for key in ("mode", "power_w", "phase_deg")} for name, row in second["sources"].items()})


def label_mapping(bundle, plan, *, root, backend):
    """Check the complete frequency × basis × component product, without admission."""
    _require(bundle.get("status") == "all_requested_bundles_exported" and bundle.get("completed_snapshots") == len(plan["cases"])
        and bundle.get("request_sha256") == plan["request_sha256"] and bundle.get("plan") == plan
        and bundle.get("electric_field_unit") == "V/m" and bundle.get("magnetic_field_unit") == "A/m"
        and bundle.get("phase_sign_or_conjugation_applied") is False, "Incomplete or differently bound export bundle")
    cases = bundle["cases"]
    _require(len(cases) == len(plan["cases"]), "Extra/missing basis case")
    rows, seen = [], set()
    channels = [f"{field}{axis}_{part}" for field in "EH" for axis in "xyz" for part in ("real", "imag")]
    for expected, case in zip(plan["cases"], cases):
        _require(all(case.get(k) == v for k, v in expected.items()) and case["solution"] == plan["solution"], "Frequency/basis case differs")
        _require([r["channel"] for r in case["files"]] == channels and case["semantic_validation"].get("accepted") is True,
                 "Component mapping or field validation differs")
        # Reuse the canonical pure parser to recheck raw samples and the entire
        # retained semantic record. No second grid/finite-value algorithm.
        artifacts = [{**row, "size_bytes": row["size"]} for row in case["files"]]
        semantics = backend.validate_complex_vector_field_export_bundle([r["path"] for r in artifacts],
            plan["field_spec"], plan["request"]["grid"]["unit"], artifacts)
        _require(semantics == case["semantic_validation"], "Field sample/grid/quantity semantic metadata changed")
        for row, measured in zip(case["files"], semantics["files"]):
            actual = _bound(row)
            path = Path(actual["path"]).resolve()
            _require(path.parent == Path(root).resolve() and path not in seen, "Repeated/outside field file")
            seen.add(path)
            field, axis, part = row["channel"][0], row["channel"][1], row["channel"][3:]
            rows.append({**actual, "case_id": case["case_id"], "source_id": case["source_id"], "frequency_hz": case["frequency_hz"],
                "solution": plan["solution"], "channel": row["channel"], "field": field, "component": axis,
                "complex_part": part, "field_unit": "V/m" if field == "E" else "A/m", "basis_incident_power_w": 1.0,
                "basis_phase_deg": 0.0, "all_other_incident_sources_zero": True, "grid": plan["request"]["grid"],
                "point_count": measured["point_count"], "coordinate_preimage_sha256": measured["coordinate_preimage_sha256"],
                "semantic_validation_sha256": _digest(semantics),
                "training_admitted": False})
    _require(len(rows) == plan["scalar_file_count"], "Incomplete field-label product")
    return rows


class FieldSessionFailure(RuntimeError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def export_unit_basis_session(hfss, simir, request, *, output_root, solve_evidence, backend, allow_legacy_request=False):
    """Export an already solved owned design and restore observed baseline in finally.

    Does not save the active project: its pre-export file binding stays immutable.
    No native getter is invented for global incident-power settings. The saved
    checkpoint must explicitly disable system-power scaling; that observation is
    kept separate from fresh power/phase/postprocessing restoration evidence.
    Cancellation is re-raised after best-effort restoration and receipt writing;
    its ``field_session_report`` attribute retains both failure causes.
    """
    began = time.perf_counter()
    simir, request, solve_evidence = copy.deepcopy((simir, request, solve_evidence))
    snapshot = validate_solve_snapshot(simir, request, solve_evidence, backend=backend, allow_legacy_request=allow_legacy_request)
    plan = field_exports.plan_exports(simir, request, backend=backend, allow_legacy_request=allow_legacy_request)
    project, raw = _read(snapshot["project_file"])
    saved = saved_source_state(raw, design_name=request["design_name"], native_port_names=request["native_port_names"])
    baseline = _native_state(hfss, simir, request, project)
    _require(_state_equal(saved, baseline), "Native baseline differs from the saved solved checkpoint")
    root = _outside_runtime(output_root, snapshot["run_binding"])
    preparation._reject_links(root, allow_missing=True)
    _require(root.parent.is_dir() and not root.exists(), "New session output root required")
    root.mkdir()
    checkpoint = _write(root / "pre-export-solved.aedt", raw)
    _write(root / "baseline-source-state.yaml", _canonical({"native": baseline, "saved": saved, "checkpoint": checkpoint}))
    for key, name in (("source_file", "source-input.yaml"), ("request_file", "field-request.yaml")):
        _, payload = _read(snapshot["run_binding"][key])
        _write(root / name, _canonical({"schema":"metaclaw.hfss-field-bound-input-copy/2",
            "encoding":native_data.ENCODING,"role":key,"original":snapshot["run_binding"][key],"payload":native_data.loads(payload)}))
    report = {"schema": SESSION_SCHEMA, "encoding":native_data.ENCODING, "status": "exporting", "run_binding": snapshot["run_binding"],
        "solve_evidence": solve_evidence, "pre_export_checkpoint": checkpoint, "baseline_native": baseline, "baseline_saved": saved,
        "source_simir_sha256": _digest(simir), "request_sha256": _digest(request), "training_admitted": False,
        "native_lifecycle_authenticated": False, "host_p0_closure_required": True, "solve_performed": False,
        "project_saved": False, "global_incident_power_native_getter_available": False,
        "restoration": {"attempted": False}, "failures": []}
    primary_error, interrupt_error = None, None
    try:
        report["exports"] = field_exports.export_unit_basis_fields(hfss, simir, request, output_root=root / "fields",
                                                                  solve_evidence=solve_evidence, backend=backend, allow_legacy_request=allow_legacy_request)
        report["labels"] = label_mapping(report["exports"], plan, root=root / "fields", backend=backend)
    except BaseException as exc:
        primary_error = exc
        if not isinstance(exc, Exception):
            interrupt_error = exc
        report["failures"].append({"stage": "export", "type": type(exc).__name__, "message": str(exc)})
        if hasattr(exc, "report"):
            report["partial_export_report"] = exc.report
    finally:
        try:
            report["restoration"]["attempted"] = True
            # Never edit another project or port roster. Malformed current
            # powers must not prevent restoring the already observed baseline.
            _native_identity(hfss, simir, request, project)
            assignment = {name + ":1": (row["magnitude"], row["phase"]) for name, row in baseline["sources"].items()}
            _require(hfss.edit_sources(assignment, include_port_post_processing=baseline["include_port_post_processing"],
                max_available_power=None, use_incident_voltage=False) is True, "Baseline EditSources did not return True")
            after = _native_state(hfss, simir, request, project)
            _require(_state_equal(baseline, after), "Native baseline restoration readback differs")
            report["restoration"].update(verified=True, native_after=after,
                scope="native literal source magnitudes/phases/modes and port postprocessing; system-power false requested from saved baseline")
        except BaseException as exc:
            report["restoration"].update(verified=False, error=str(exc))
            report["failures"].append({"stage": "restoration", "type": type(exc).__name__, "message": str(exc)})
            if primary_error is None:
                primary_error = exc
            if not isinstance(exc, Exception) and interrupt_error is None:
                interrupt_error = exc
    try:
        validate_solve_snapshot(simir, request, solve_evidence, backend=backend, allow_legacy_request=allow_legacy_request)
        _bound(checkpoint)
        report["bound_solve_files_unchanged"] = True
    except BaseException as exc:
        report["bound_solve_files_unchanged"] = False
        report["failures"].append({"stage": "evidence_recheck", "type": type(exc).__name__, "message": str(exc)})
        if primary_error is None:
            primary_error = exc
        if not isinstance(exc, Exception) and interrupt_error is None:
            interrupt_error = exc
    report.update(status="exports_verified_baseline_restored" if not report["failures"] else "failed_evidence_retained",
                  interrupted=interrupt_error is not None, elapsed_seconds=time.perf_counter() - began)
    try:
        _write(root / "session-report.yaml", _canonical(report))
    except BaseException as exc:
        report["failures"].append({"stage": "report_write", "type": type(exc).__name__, "message": str(exc)})
        report["status"] = "failed_evidence_retained"
        if primary_error is None:
            primary_error = exc
        if not isinstance(exc, Exception) and interrupt_error is None:
            interrupt_error = exc
            report["interrupted"] = True
    if interrupt_error is not None:
        interrupt_error.field_session_report = report
        if primary_error is not interrupt_error:
            raise interrupt_error from primary_error
        raise interrupt_error
    if report["failures"]:
        raise FieldSessionFailure("Unit-field export session failed; separate causes are retained", report) from primary_error
    return report
