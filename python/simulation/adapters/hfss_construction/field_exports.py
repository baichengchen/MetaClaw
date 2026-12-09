"""Caller-owned, no-solve frequency/port-basis complex-field export orchestration.

Produces retained raw evidence, never a training-admission or convergence token.
The default backend requires finite Cartesian samples. An explicit masked policy
retains common undefined sample locations without assigning physical domains;
interface sampling, phasor normalization and label admission remain separate.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re
import time

from . import preparation, unit_sources, data_protocol as native_data

LEGACY_REQUEST_SCHEMA = "metaclaw.hfss-unit-field-export-request/1"
REQUEST_SCHEMA = "metaclaw.hfss-unit-field-export-request/2"
REPORT_SCHEMA = "metaclaw.hfss-unit-field-exports/2"
_FREQ = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12}


def _legacy_digest(value):
    """Original immutable request/source identity, never a fresh writer."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _canonical(value):
    return native_data.document_bytes(value)


def _digest(value):
    return native_data.canonical_sha256(value)


def _positive(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("Frequency must be a finite positive number in Hz")
    return float(value)


def _frequency_expression_hz(value):
    match = re.fullmatch(r"([+\-0-9.eE]+)\s*(Hz|kHz|MHz|GHz|THz)", str(value))
    if match is None:
        raise ValueError("Explicit resolved frequency is required; variable frequency expressions need a binding adapter")
    return _positive(float(match[1]) * _FREQ[match[2]])


def plan_exports(simir, request, *, backend, allow_legacy_request=False):
    """Plan every requested frequency times every one-mode lumped source, without IO."""
    legacy = allow_legacy_request is True and request.get("schema") == LEGACY_REQUEST_SCHEMA
    if ((not legacy and (request.get("schema") != REQUEST_SCHEMA or request.get("encoding") != native_data.ENCODING))
            or request.get("source_simir_sha256") != (_legacy_digest(simir) if legacy else _digest(simir))):
        raise ValueError("Field request is not bound to this exact canonical source")
    studies = [study for study in simir.get("studies", []) if study.get("id") == request.get("study_id")]
    if len(studies) != 1:
        raise ValueError("Field request requires one exact source study")
    study = studies[0]
    solution = request.get("solution", "")
    pieces = solution.split(" : ")
    if len(pieces) != 2 or pieces[0] != backend.safe_name(study["id"]):
        raise ValueError("Field solution must name the selected source setup")
    if pieces[1] == "LastAdaptive":
        available = [_frequency_expression_hz(backend.study_setup_frequency_expr(study, simir))]
        declared_field_storage = "adaptive field solution; actual existence checked during export"
    else:
        sweeps = [sweep for sweep in backend.valid_frequency_sweeps_for_study(study) if sweep["name"] == pieces[1]]
        if len(sweeps) != 1 or sweeps[0]["sweep_type"] != "Discrete" or sweeps[0]["save_fields"] is not True:
            raise ValueError("Band fields require an explicit Discrete sweep with saved fields")
        sweep = sweeps[0]
        start, stop = sweep["start_frequency"] * _FREQ[sweep["unit"]], sweep["stop_frequency"] * _FREQ[sweep["unit"]]
        available = [start + (stop-start)*index/(sweep["points"]-1) for index in range(sweep["points"])]
        declared_field_storage = "source Discrete sweep SaveFields=True; actual existence checked during export"
    raw_frequencies = request.get("frequencies_hz")
    if not isinstance(raw_frequencies, list) or not raw_frequencies:
        raise ValueError("An explicit nonempty frequency roster is required")
    frequencies = [_positive(value) for value in raw_frequencies]
    if frequencies != sorted(set(frequencies)):
        raise ValueError("Requested frequencies must be distinct and increasing")
    if any(not any(math.isclose(frequency, candidate, rel_tol=1e-12, abs_tol=0) for candidate in available) for frequency in frequencies):
        raise ValueError("Requested frequency is not a declared saved source solution point")
    for field in ("project_name", "design_name", "grid_scope"):
        if not isinstance(request.get(field), str) or not request[field].strip():
            raise ValueError("Field request requires explicit " + field)
    grid = request.get("grid", {})
    if grid.get("coordinate_system") != "Global" or grid.get("unit") != simir.get("units", {}).get("length"):
        raise ValueError("Current field export requires an explicit Global grid in source model units")
    output = {"kind": "near_field", "format": "volume", "target": "study_target_nodes", "properties": {
        "canonical_grid": {key: copy.deepcopy(grid.get(key)) for key in ("origin", "spacing", "counts", "unit")},
        "coordinate_system": "Global", "grid_type": "Cartesian", "is_vector": False,
        "export_with_sample_points": True, "export_in_si_system": True, "export_field_in_reference": True,
        "quantity": "ComplexVector_EH", "field_contract": backend.HFSS_COMPLEX_VECTOR_FIELD_CONTRACT,
        "channel_order": list(backend.HFSS_COMPLEX_VECTOR_FIELD_CHANNELS)}}
    frames = {frame["id"]: frame for frame in simir.get("frames", [])}
    spec = backend.near_field_volume_output_spec(study, output, simir, frames, grid["unit"])
    if spec is None:
        raise ValueError("Field grid cannot be lowered through the existing complex-vector contract")
    value_policy=request.get('field_value_policy','require_finite')
    if value_policy not in {'require_finite','retain_nan_with_validity_mask'}:
        raise ValueError('Unknown explicit field value policy')
    sources = [port["id"] for port in simir.get("excitations", [])]
    if not sources:
        raise ValueError("Field basis requires source ports")
    basis = [unit_sources.plan_unit_lumped_source(simir, source_id=source, native_port_names=request.get("native_port_names")) for source in sources]
    first_token = basis[0]["sources"][0]["native_token"]
    # The exact one-mode excitation token is the same one used by PyAEDT's
    # HF frequency-network trace builder. No bare-port or multimode fallback.
    probe = f"S({first_token},{first_token})"
    cases = [{"case_id": f"f{fi:04d}_p{pi:04d}", "frequency_hz": frequency,
              "frequency_expression": format(frequency, ".17g") + "Hz", "source_id": source}
             for fi, frequency in enumerate(frequencies) for pi, source in enumerate(sources)]
    return {"schema": REQUEST_SCHEMA, "encoding": native_data.ENCODING,
            "request_binding_encoding": "legacy-json-v1" if legacy else native_data.ENCODING, "request_sha256": _digest(request), "source_simir_sha256": _digest(simir),
            "request": copy.deepcopy(request), "solution": solution, "frequencies_hz": frequencies,
            "sources": sources, "basis": basis, "cases": cases, "field_spec": spec,
            "field_value_policy": value_policy,
            "frequency_probe_expression": probe, "source_declared_frequencies_hz": available,
            "declared_field_storage": declared_field_storage, "snapshot_count": len(cases),
            "scalar_file_count": 12 * len(cases), "training_admitted": False,
            "source_assumptions": copy.deepcopy(simir.get("metadata", {}).get("assumption_ledger", {})),
            "pending_full_label_requirements": copy.deepcopy(simir.get("metadata", {}).get("label_generation_plan", {}))}


def _sequence(value, label):
    if value is None or isinstance(value, (str, bytes)):
        raise RuntimeError(label + " did not return a native sequence")
    return list(value)


def read_solution_frequencies(hfss, plan):
    """Observe solved report frequencies; this does not prove stored fields or convergence."""
    expression = plan["frequency_probe_expression"]
    module = hfss.odesign.GetModule("ReportSetup")
    results = _sequence(module.GetSolutionDataPerVariation(
        "Modal Solution Data", plan["solution"], ["Domain:=", "Sweep"], ["Freq:=", ["All"]], [expression]), "Solution data")
    if len(results) != 1:
        raise RuntimeError("Exactly one native solution variation is required")
    data = results[0]
    if _sequence(data.GetDesignVariableNames(), "Design variables"):
        raise RuntimeError("Parameterized solution variations need an explicit source-variable binding adapter")
    if [str(value) for value in _sequence(data.GetDataExpressions(), "Expressions")] != [expression]:
        raise RuntimeError("Native solution data returned another expression")
    if "Freq" not in [str(value) for value in _sequence(data.GetSweepNames(), "Sweep names")]:
        raise RuntimeError("Native solution has no frequency sweep")
    unit = str(data.GetSweepUnits("Freq"))
    if unit not in _FREQ:
        raise RuntimeError("Native frequency sweep uses an unsupported unit")
    raw = [_positive(value) for value in _sequence(data.GetSweepValues("Freq", False), "Frequency values")]
    si = [_positive(value) for value in _sequence(data.GetSweepValues("Freq", True), "SI frequency values")]
    converted = [value * _FREQ[unit] for value in raw]
    if len(si) != len(raw) or not si or len(set(si)) != len(si) or any(
        not math.isclose(a, b, rel_tol=1e-12, abs_tol=0) for a, b in zip(si, converted)
    ):
        raise RuntimeError("Native frequency units and SI values disagree or contain duplicate points")
    matched = []
    for requested in plan["frequencies_hz"]:
        found = [value for value in si if math.isclose(value, requested, rel_tol=1e-12, abs_tol=0)]
        if len(found) != 1:
            raise RuntimeError("Requested field frequency is absent or ambiguous in actual native solution data")
        matched.append({"requested_hz": requested, "native_hz": found[0]})
    return {"solution": plan["solution"], "expression": expression, "native_unit": unit,
            "native_values": raw, "native_frequency_hz": si, "matched_frequencies": matched,
            "scope": "native_solution_frequency_presence", "convergence_verified": False,
            "stored_field_presence_verified": False}


def _file(record):
    path = preparation._root(record.get("path", ""))
    preparation._reject_links(path)
    digest, size = preparation._binding(record)
    before = path.stat()
    if not path.is_file() or before.st_size != size or preparation._hash_file(path, 1024 * 1024) != digest:
        raise RuntimeError("Retained field evidence file hash or size differs: " + str(path))
    after = path.stat()
    if preparation._copy_identity(before) != preparation._copy_identity(after) or before.st_ctime_ns != after.st_ctime_ns:
        raise RuntimeError("Field evidence file changed while it was checked")
    return {"path": str(path), "sha256": digest, "size": size}


def _json_pointer(document, pointer):
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError("Convergence evidence requires an explicit JSON pointer")
    value = document
    for part in pointer[1:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        value = value[int(key)] if isinstance(value, list) else value[key]
    if not isinstance(value, dict) or not value:
        raise ValueError("Convergence subrecord must be nonempty retained evidence")
    return value


def _solve_binding(evidence, plan):
    if evidence.get("source_simir_sha256") != plan["source_simir_sha256"] or evidence.get("solution") != plan["solution"]:
        raise ValueError("Retained solve evidence belongs to another source or solution")
    project, native = _file(evidence["project_file"]), _file(evidence["native_solve_record"])
    if Path(project["path"]).suffix.lower() != ".aedt":
        raise ValueError("Retained solved project must be AEDT")
    native_raw = Path(native["path"]).read_bytes()
    if hashlib.sha256(native_raw).hexdigest() != native["sha256"]:
        raise RuntimeError("Native solve record changed before convergence extraction")
    document = native_data.object_bytes(native_raw,"retained solve metadata")
    convergence = _json_pointer(document, evidence.get("convergence_json_pointer"))
    artifacts = evidence.get("result_artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("At least one actual retained solver-result artifact is required")
    results = [_file(record) for record in artifacts]
    return {"project_file": project, "native_solve_record": native, "result_artifacts": results,
            "convergence_json_pointer": evidence["convergence_json_pointer"], "convergence_subrecord": convergence,
            "convergence_subrecord_sha256": _digest(convergence), "convergence_independently_verified": False,
            "native_run_authenticated": False, "complete_result_tree_verified": False,
            "scope": "retained_evidence_binding_only; authenticated admission remains separate"}


def _write_new(path, value):
    native_data.require_yaml_path(path)
    with Path(path).open("xb") as stream:
        stream.write(_canonical(value))


class FieldExportFailure(RuntimeError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def export_unit_basis_fields(hfss, simir, request, *, output_root, solve_evidence, backend, allow_legacy_request=False):
    """Export every explicit frequency/source pair in an already solved owned session.

    Convergence evidence is retained, not upgraded. The caller authenticates
    native lifecycle and finalizes mask/phasor/scientific/admission checks later.
    No automatic retry, resume, source restoration or native project save occurs.
    """
    wall_started = time.perf_counter()
    simir, request, solve_evidence = copy.deepcopy((simir, request, solve_evidence))
    plan = plan_exports(simir, request, backend=backend, allow_legacy_request=allow_legacy_request)
    root = preparation._root(output_root)
    preparation._reject_links(root, allow_missing=True)
    if root.exists() or not root.parent.is_dir():
        raise ValueError("Field output must be a new directory under an existing explicit parent")
    binding = _solve_binding(solve_evidence, plan)
    if str(hfss.oproject.GetName()) != request["project_name"] or str(hfss.odesign.GetName()) != request["design_name"]:
        raise RuntimeError("Caller-owned native project/design differs from the field request")
    native_project_path = Path(str(hfss.oproject.GetPath())) / (str(hfss.oproject.GetName()) + ".aedt")
    if native_project_path.resolve() != Path(binding["project_file"]["path"]).resolve():
        raise RuntimeError("Caller-owned project path differs from the retained solved project")
    if str(hfss.odesign.GetDesignType()) != "HFSS" or str(hfss.odesign.GetSolutionType()) not in {"Modal", "DrivenModal", "HFSS Modal Network"}:
        raise RuntimeError("Only an actual HFSS Modal native design is covered")
    from .units import read_native_length_unit, length_units_equivalent
    native_length_unit = read_native_length_unit(hfss.modeler)
    if not length_units_equivalent(native_length_unit, request["grid"]["unit"]):
        raise RuntimeError("Native model length unit differs from the field grid")
    if _sequence(hfss.odesign.GetVariables(), "Native design variables"):
        raise RuntimeError("Parameterized native designs need an explicit source-variable binding adapter")
    root.mkdir(exist_ok=False)
    report = {"schema": REPORT_SCHEMA, "encoding": native_data.ENCODING, "status": "exporting", "request_sha256": plan["request_sha256"],
              "plan": plan, "solve_binding": binding, "cases": [], "training_admitted": False,
              "backend_source_sha256": getattr(backend, "__source_sha256__", None),
              "solve_performed": False, "phase_convention": "native_hfss_unverified",
              "phase_sign_or_conjugation_applied": False, "electric_field_unit": "V/m", "magnetic_field_unit": "A/m",
              "domain_mask_produced": False, "S_matrix_exported": False, "far_field_exported": False,
              "native_model_length_unit": native_length_unit, "source_grid_length_unit": request["grid"]["unit"]}
    _write_new(root / "request.yaml", {"schema":"metaclaw.hfss-field-request-copy/2", "encoding":native_data.ENCODING, "binding_encoding":plan["request_binding_encoding"], "payload":request})
    _write_new(root / "solve-binding.yaml", binding)
    began = time.perf_counter()
    report["preparation_seconds"] = began - wall_started
    try:
        report["native_frequencies"] = read_solution_frequencies(hfss, plan)
        token = hashlib.sha256((plan["request_sha256"] + str(root)).encode()).hexdigest()[:12]
        for case in plan["cases"]:
            started = time.perf_counter()
            report["current_case"] = case["case_id"]
            source = unit_sources.apply_unit_lumped_source(hfss, simir, source_id=case["source_id"], native_port_names=request["native_port_names"])
            _write_new(root/(case['case_id']+'-source-before.yaml'),{'case':case,'native_source_readback':source,'training_admitted':False})
            prefix = root / (token + "_" + case["case_id"])
            paths, semantics = backend.export_complex_vector_field_on_grid(
                hfss, plan["field_spec"], plan["solution"], case["frequency_expression"], prefix, request["grid"]["unit"],
                allow_undefined_samples=plan['field_value_policy']=='retain_nan_with_validity_mask')
            after = unit_sources.readback_unit_lumped_source(hfss, simir, source_id=case["source_id"], native_port_names=request["native_port_names"])
            channels = list(backend.HFSS_COMPLEX_VECTOR_FIELD_CHANNELS)
            if semantics.get("accepted") is not True or semantics.get("channel_order") != channels or len(paths) != 12:
                raise RuntimeError("Native complex-field bundle did not pass its semantic contract")
            files = semantics.get("files", [])
            if [record.get("channel") for record in files] != channels or len(set(paths)) != 12:
                raise RuntimeError("Field bundle channel mapping is missing or duplicated")
            checked = []
            for path, record in zip(paths, files):
                candidate = preparation._root(path)
                if candidate.parent != root or Path(record["path"]) != candidate:
                    raise RuntimeError("Field exporter wrote outside its bound bundle directory")
                file_record = _file({"path": str(candidate), "sha256": record["sha256"], "size": record["size_bytes"]})
                checked.append({**file_record, "channel": record["channel"], "quantity_name": record["quantity_name"]})
            retained = {"schema":"metaclaw.hfss-unit-field-case/2", "encoding":native_data.ENCODING, **case, "solution": plan["solution"], "source_before_export": source, "source_after_export": after,
                        "semantic_validation": semantics, "files": checked, "elapsed_seconds": time.perf_counter()-started,
                        "convergence_subrecord_sha256": binding["convergence_subrecord_sha256"], "training_admitted": False}
            _write_new(root / (case["case_id"] + ".yaml"), retained)
            report["cases"].append(retained)
        report["evidence_after_exports"] = _solve_binding(solve_evidence, plan)
        if report["evidence_after_exports"] != binding:
            raise RuntimeError("Bound solve evidence changed during field export")
        report.update(status="all_requested_bundles_exported", current_case=None,
                      elapsed_seconds=time.perf_counter()-began, total_seconds=time.perf_counter()-wall_started,
                      completed_snapshots=len(report["cases"]))
        _write_new(root / "export-report.yaml", report)
        return report
    except Exception as error:
        report.update(status="failed_partial_evidence_retained", error=str(error), elapsed_seconds=time.perf_counter()-began,
                      total_seconds=time.perf_counter()-wall_started)
        _write_new(root / "export-failure.yaml", report)
        raise FieldExportFailure(str(error), report) from error
