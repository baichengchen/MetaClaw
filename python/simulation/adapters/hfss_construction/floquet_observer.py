"""Finite raw Floquet-property diagnostics in a caller-owned native design.

This module neither launches AEDT nor edits, saves, solves, or admits a case.
The caller supplies the already verified owner/project boundary. Cached PyAEDT
BoundaryObject properties are deliberately not a source of native evidence.
"""
import math
import re
import time
from pathlib import Path
from . import data_protocol

SCHEMA = "metaclaw.floquet-raw-property-observation/2"
PLAN_SCHEMA = "metaclaw.floquet-project-observation-plan/2"
INVALID = "__METACLAW_INVALID_FLOQUET_RENORM_PROPERTY_7d01e487__"
CANDIDATES = ("Renorm All Terminals", "Renorm All Modes")
LABELS = ("Name", "Type", "Num Modes", "Deembed", *CANDIDATES, INVALID)


def plan_project(simir, *, source_identity, design_name, native_port_names):
    """Bind every declared Floquet port to one finite project observation.

    This is a read-only request, not a native property mapping. Explicit mode
    counts and renormalization Booleans are required; defaults are not evidence.
    """
    if not isinstance(source_identity, str) or not re.fullmatch(r"[0-9a-f]{64}", source_identity):
        raise ValueError("An exact source identity is required")
    design_name = _name(design_name)
    ports = simir.get("excitations") if isinstance(simir, dict) else None
    if not isinstance(ports, list) or not ports or not isinstance(native_port_names, dict):
        raise ValueError("A nonempty complete source port roster and native map are required")
    result = []
    for port in ports:
        if not isinstance(port, dict) or port.get("kind") != "floquet_port":
            raise ValueError("This project observer requires an all-Floquet source roster")
        ident = _name(port.get("id"))
        waveform = port.get("waveform")
        if not isinstance(waveform, dict):
            raise ValueError("An explicit Floquet waveform is required")
        modes, renormalize = waveform.get("modes"), waveform.get("renormalize")
        if type(modes) is not int or modes < 1 or type(renormalize) is not bool:
            raise ValueError("Explicit positive mode count and renormalization Boolean are required")
        result.append({"source_port_id": ident, "native_port_name": _name(native_port_names.get(ident)),
                       "expected_modes": modes, "source_requested_renormalize": renormalize})
    ids = [port["source_port_id"] for port in result]
    names = [port["native_port_name"] for port in result]
    if len(set(ids)) != len(ids) or len(set(names)) != len(names) or set(native_port_names) != set(ids):
        raise ValueError("Source/native port mapping is duplicated or incomplete")
    return {"schema": PLAN_SCHEMA, "encoding": data_protocol.ENCODING, "source_binding_encoding": data_protocol.ENCODING, "source_identity": source_identity,
            "source_simir_sha256": data_protocol.canonical_sha256(simir), "design_name": design_name,
            "native_port_names": dict(native_port_names), "ports": result,
            "port_count": len(result), "port_getter_count": 19 * len(result),
            "native_launch_authorized_by_plan": False, "training_admitted": False}


def observe_project(odesign, simir, plan, *, assert_ownership, retain_port):
    """Observe all ports in a caller-owned project, retaining each result at once.

    The caller authenticates the project bytes, native lifecycle and report
    storage. A failed identity, callback, or ownership check aborts the project;
    ordinary unsupported getters are retained by ``observe_port``. No project
    setter, save, solve, native launch, or population admission is performed.
    """
    expected = plan_project(simir, source_identity=plan.get("source_identity"),
                            design_name=plan.get("design_name"), native_port_names=plan.get("native_port_names"))
    if plan != expected or not callable(assert_ownership) or not callable(retain_port):
        raise ValueError("Project observation plan or caller callbacks differ")
    records = []
    for port in plan["ports"]:
        report = observe_port(odesign, design_name=plan["design_name"],
                              port_name=port["native_port_name"], source_identity=plan["source_identity"],
                              expected_modes=port["expected_modes"],
                              source_requested_renormalize=port["source_requested_renormalize"],
                              assert_ownership=assert_ownership)
        report["source_simir_sha256"] = plan["source_simir_sha256"]
        report["source_port_id"] = port["source_port_id"]
        # The callback must durably store the result before another port is read.
        receipt = retain_port(report)
        if not isinstance(receipt, dict) or not receipt:
            raise RuntimeError("Caller did not return a retained port receipt")
        records.append({"source_port_id": port["source_port_id"], "native_port_name": port["native_port_name"],
                        "receipt": receipt, "diagnostic_candidates": report["diagnostic_candidates"]})
    return {"schema": "metaclaw.floquet-project-observation/2", "encoding": data_protocol.ENCODING, "plan": plan,
            "ports": records, "observed_port_count": len(records), "port_getter_count": 19 * len(records),
            "all_requested_ports_observed": len(records) == plan["port_count"],
            "renormalization_persistence_verified": False, "native_lifecycle_verified_by_helper": False,
            "training_admitted": False}


def observe_saved_project(odesktop, simir, plan, *, project_path, expected_project_sha256,
                          assert_ownership, retain_port):
    """Open one bound disposable project, observe every port, and close without save.

    The caller owns and licenses the Desktop and binds the complete companion
    workspace. This helper checks the primary file, exact open project identity,
    complete port plan and unchanged primary bytes after close. Failed close or
    ownership requires caller recovery before another project may be opened.
    """
    from .batch_worker import no_reparse, sha
    path = no_reparse(project_path).resolve(strict=True)
    if path.suffix.lower() != '.aedt' or not path.is_file() or sha(path) != expected_project_sha256:
        raise ValueError('Disposable native project hash or type differs')
    expected = plan_project(simir, source_identity=plan.get('source_identity'),
                            design_name=plan.get('design_name'), native_port_names=plan.get('native_port_names'))
    if plan != expected or not callable(assert_ownership) or not callable(retain_port):
        raise ValueError('Saved project observation requires an exact plan and callbacks')
    def guard():
        value = assert_ownership()
        if value is not None and value is not True:
            raise RuntimeError('Caller ownership assertion did not succeed')
    guard()
    if list(odesktop.GetProjectList()):
        raise RuntimeError('Observation requires an empty caller-owned Desktop')
    opened = None
    identified = False
    started = time.perf_counter()
    try:
        guard()
        opened = odesktop.OpenProject(str(path))
        guard()
        if opened is None or str(opened.GetName()) != path.stem:
            raise RuntimeError('Native project open returned another identity')
        actual = Path(str(opened.GetPath())) / (str(opened.GetName()) + '.aedt')
        if actual.resolve(strict=True) != path or list(odesktop.GetProjectList()) != [path.stem]:
            raise RuntimeError('Native project path or open project roster differs')
        identified = True
        guard()
        design = opened.GetDesign(plan['design_name'])
        result = observe_project(design, simir, plan, assert_ownership=guard, retain_port=retain_port)
    finally:
        if identified:
            # Ownership loss is never caught and converted into permission to
            # close a possibly unrelated handle. The outer supervisor recovers.
            guard()
            odesktop.CloseProject(path.stem)
            guard()
            if list(odesktop.GetProjectList()):
                raise RuntimeError('Observed project did not close without save')
    if sha(path) != expected_project_sha256:
        raise RuntimeError('Observed native primary changed during read-only inspection')
    result.update(project_path=str(path), project_sha256=expected_project_sha256,
                  primary_unchanged_after_close=True, project_closed_without_save=True,
                  elapsed_seconds=time.perf_counter() - started)
    return result


def _name(value):
    if not isinstance(value, str) or not value or any(c in value for c in "/\\:") or any(ord(c) < 32 for c in value):
        raise ValueError("Invalid native design/port name")
    return value


def _raw(value, depth=0):
    if depth > 16:
        raise ValueError("Native diagnostic value nesting exceeds limit")
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {"nonfinite_float": str(value)}
    if type(value) in (list, tuple):
        if len(value) > 4096:
            raise ValueError("Native diagnostic sequence exceeds limit")
        return [_raw(item, depth + 1) for item in value]
    raise ValueError("Unsupported native diagnostic type: " + type(value).__module__ + "." + type(value).__qualname__)


def _capture(method, arguments, callback, guard):
    guard()  # Must raise on ownership loss; this is outside the diagnostic catch.
    started = time.perf_counter()
    row = {"method": method, "arguments": arguments, "success": False, "raw_supported": False,
           "raw_python_type": None, "raw_value": None, "exception_type": None, "exception_message": None}
    try:
        value = callback()
        row.update(success=True, raw_python_type=type(value).__name__)
        try:
            row.update(raw_value=_raw(value), raw_supported=True)
        except ValueError as error:
            row["encoding_error"] = str(error)
    except Exception as error:
        row.update(exception_type=type(error).__name__, exception_message=str(error)[:8192])
    row["elapsed_seconds"] = time.perf_counter() - started
    return row


def literal_boolean(row):
    """Return a literal Boolean or None; never coerce 0, None, empty or errors."""
    if row.get("success") is not True or row.get("raw_supported") is not True:
        return None
    value = row.get("raw_value")
    if row.get("raw_python_type") == "bool" and type(value) is bool:
        return value
    if row.get("raw_python_type") == "str" and type(value) is str:
        if value.strip().casefold() == "true":
            return True
        if value.strip().casefold() == "false":
            return False
    return None


def _literal_mode_count(row):
    if row.get("success") is not True or row.get("raw_supported") is not True:
        return None
    value = row.get("raw_value")
    if row.get("raw_python_type") == "int" and type(value) is int and value > 0:
        return value
    if row.get("raw_python_type") == "str" and type(value) is str and re.fullmatch(r"[1-9]\d*", value):
        return int(value)
    return None


def observe_port(odesign, *, design_name, port_name, source_identity, expected_modes,
                 source_requested_renormalize, assert_ownership):
    """Perform the nineteen reviewed port getters, including omitted candidates.

    `assert_ownership` is trusted caller code which raises on lost ownership.
    An identity failure stops before port access. Ordinary getter errors remain
    raw observations, while an ownership failure aborts immediately.
    """
    design_name, port_name = _name(design_name), _name(port_name)
    if (not isinstance(source_identity, str) or not re.fullmatch(r"[0-9a-f]{64}", source_identity)
        or type(expected_modes) is not int or expected_modes < 1 or type(source_requested_renormalize) is not bool
        or not callable(assert_ownership)):
        raise ValueError("Explicit source, mode, Boolean and ownership bindings required")
    def guard():
        result = assert_ownership()
        if result is not None and result is not True:
            raise RuntimeError("Caller ownership assertion did not succeed")

    identity = {}
    for label, getter in (("name", odesign.GetName), ("design_type", odesign.GetDesignType), ("solution_type", odesign.GetSolutionType)):
        guard()
        identity[label] = _raw(getter())
    if (identity["name"] != design_name or identity["design_type"] != "HFSS"
        or identity["solution_type"] not in {"Modal", "DrivenModal", "HFSS Modal Network"}):
        raise ValueError("Caller-owned native design identity differs")
    guard()
    excitations = odesign.GetChildObject("Excitations")
    guard()
    port = excitations.GetChildObject(port_name)
    guard()
    boundary = odesign.GetModule("BoundarySetup")
    server = "BoundarySetup:" + port_name
    rows = []
    def capture(method, args, callback):
        row = _capture(method, args, callback, guard)
        row["object_path"] = ("Excitations/" + port_name if method.startswith("OO_") else
                              "HfssTab/" + server if method.startswith("Design_") else "BoundarySetup")
        rows.append(row)
    for include_readonly in (True, False):
        capture("OO_GetPropNames", [include_readonly], lambda flag=include_readonly: port.GetPropNames(flag))
    capture("OO_GetChildNames", [], port.GetChildNames)
    for label in LABELS:
        capture("OO_GetPropValue", [label], lambda label=label: port.GetPropValue(label))
    capture("Design_GetProperties", ["HfssTab", server], lambda: odesign.GetProperties("HfssTab", server))
    for label in LABELS:
        capture("Design_GetPropertyValue", ["HfssTab", server, label], lambda label=label: odesign.GetPropertyValue("HfssTab", server, label))
    capture("BoundarySetup_GetBoundaryAssignment", [port_name], lambda: boundary.GetBoundaryAssignment(port_name))
    guard()
    report = {"schema": SCHEMA, "encoding": data_protocol.ENCODING, "source_identity": source_identity, "design_identity": identity,
              "port_name": port_name, "expected_modes": expected_modes, "source_requested_renormalize": source_requested_renormalize,
              "calls": rows, "port_getter_count": len(rows), "invalid_label": INVALID,
              "native_launched_by_helper": False, "project_saved": False, "solve_performed": False,
              "source_boolean_used_as_native_truth": False, "population_verified": False, "training_admitted": False,
              "scope": "Raw caller-owned diagnostics; lifecycle and per-case admission are separate."}
    report["diagnostic_candidates"] = evaluate_port(report)
    return report


def evaluate_port(report):
    """Find observable Boolean candidates; this is not persistence admission."""
    if report.get("schema") != SCHEMA or report.get("encoding") != data_protocol.ENCODING:
        raise ValueError("Unknown or incomplete Floquet diagnostic report")
    return _evaluate_port_rows(report)


def _evaluate_port_rows(report):
    if report.get("port_getter_count") != 19 or len(report.get("calls", [])) != 19:
        raise ValueError("Unknown or incomplete Floquet diagnostic report")
    candidates = []
    assignments = [row for row in report["calls"] if row["method"] == "BoundarySetup_GetBoundaryAssignment"]
    if len(assignments) != 1 or assignments[0]["arguments"] != [report["port_name"]]:
        raise ValueError("Floquet assignment getter roster differs")
    assignment = assignments[0]
    faces = assignment["raw_value"]
    assigned = (assignment["success"] is True and assignment["raw_supported"] is True and
                assignment["raw_python_type"] in {"list", "tuple"} and type(faces) is list and len(faces) > 0 and
                all((type(face) is int and face > 0) or (type(face) is str and re.fullmatch(r"[1-9]\d*", face)) for face in faces))
    for method in ("OO_GetPropValue", "Design_GetPropertyValue"):
        selected = [row for row in report["calls"] if row["method"] == method]
        values = {row["arguments"][-1]: row for row in selected}
        if len(selected) != len(LABELS) or set(values) != set(LABELS):
            raise ValueError("Floquet diagnostic property roster differs")
        controls = (assigned and values["Name"]["success"] is True and values["Name"]["raw_value"] == report["port_name"]
                    and values["Type"]["success"] is True and values["Type"]["raw_value"] == "Floquet Port"
                    and _literal_mode_count(values["Num Modes"]) == report["expected_modes"])
        negative = values[INVALID]
        # An invalid label which itself returns a Boolean can camouflage a
        # missing real property. Do not treat that as a successful control.
        negative_discriminates = literal_boolean(negative) is None and (
            negative["success"] is False or negative.get("raw_supported") is True)
        for label in CANDIDATES:
            value = literal_boolean(values[label])
            supported = controls and negative_discriminates and value is not None
            candidates.append({"method": method, "label": label, "identity_controls_passed": controls,
                "invalid_label_discriminated": negative_discriminates, "literal_value": value,
                "observable_candidate": supported,
                "matches_source_control": supported and value is report["source_requested_renormalize"],
                "persistence_verified": False})
    conflict = len({row["literal_value"] for row in candidates if row["observable_candidate"]}) > 1
    for row in candidates:
        row["conflicting_native_readbacks"] = conflict
        if conflict:
            row.update(observable_candidate=False, matches_source_control=False)
    return candidates


def compare_controls(true_report, false_report):
    """Identify matching getter candidates in both controls, never generalize."""
    if (true_report["source_requested_renormalize"] is not True or false_report["source_requested_renormalize"] is not False
        or true_report["source_identity"] == false_report["source_identity"]):
        raise ValueError("Distinct source-bound true/false controls required")
    true_candidates = evaluate_port(true_report)
    false_candidates = evaluate_port(false_report)
    matched = [{"method": a["method"], "label": a["label"]} for a, b in zip(true_candidates, false_candidates, strict=True)
               if a["method"] == b["method"] and a["label"] == b["label"] and a["matches_source_control"] and b["matches_source_control"]]
    return {"schema": "metaclaw.floquet-getter-control-comparison/2", "encoding": data_protocol.ENCODING, "mapping_candidates": matched,
            "requires_reviewed_native_mapping": True, "population_verified": False, "training_admitted": False}


def inspect_original_port(report):
    """Evaluate original captured getters without current/native authority."""
    if report.get('schema') != 'metaclaw.floquet-raw-property-observation/1' or 'encoding' in report:
        raise ValueError('Explicit original Floquet report required')
    return {'schema':'metaclaw.original-floquet-observation-inspection/2', 'encoding':data_protocol.ENCODING,
            'diagnostic_candidates':_evaluate_port_rows(report), 'original_evidence_only':True,
            'current_authorization_granted':False, 'native_calls':False, 'training_admitted':False}


def inspect_original_plan(simir, plan):
    """Verify the exact original source binding without opening any project."""
    import hashlib
    import json
    if plan.get('schema') != 'metaclaw.floquet-project-observation-plan/1' or 'encoding' in plan or 'source_binding_encoding' in plan:
        raise ValueError('Explicit original Floquet plan required')
    expected=plan_project(simir, source_identity=plan.get('source_identity'), design_name=plan.get('design_name'),
                          native_port_names=plan.get('native_port_names'))
    expected.pop('encoding');expected.pop('source_binding_encoding')
    expected['schema']='metaclaw.floquet-project-observation-plan/1'
    expected['source_simir_sha256']=hashlib.sha256(json.dumps(simir,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    if expected != plan:
        raise ValueError('Original Floquet plan binding differs')
    return {'schema':'metaclaw.original-floquet-plan-inspection/2','encoding':data_protocol.ENCODING,
            'source_binding_verified':True,'current_authorization_granted':False,'native_calls':False}
