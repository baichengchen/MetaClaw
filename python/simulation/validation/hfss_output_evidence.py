from __future__ import annotations

import csv
import hashlib
from metaclaw_core import yaml_io
from metaclaw_hfss.runtime import native_protocol
from simulation.validation.legacy_hfss_evidence import command_identity as legacy_command_identity
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


_FREQUENCY_FACTORS_HZ = {
    "hz": 1.0,
    "khz": 1.0e3,
    "mhz": 1.0e6,
    "ghz": 1.0e9,
    "thz": 1.0e12,
}
_RUN_MTIME_TOLERANCE_NS = 2_000_000_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_file_attestation(path: Path) -> Dict[str, Any]:
    path = Path(path).resolve()
    record: Dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "size_bytes": 0,
        "sha256": "",
        "mtime_ns": 0,
        "success": False,
        "errors": [],
    }
    if not path.is_file():
        record["errors"].append("file_missing")
        return record
    try:
        stat = path.stat()
        record.update(
            {
                "size_bytes": int(stat.st_size),
                "sha256": sha256_file(path),
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )
        if stat.st_size <= 0:
            record["errors"].append("file_empty")
        record["success"] = not record["errors"]
    except Exception as exc:
        record["errors"].append(f"file_attestation_failed:{exc}")
    return record


def capture_runner_sources(command: Sequence[str], *, legacy: bool = False) -> Dict[str, Any]:
    command_items = [str(item) for item in command]
    script_path = next((Path(item) for item in command_items[1:] if item.lower().endswith(".py")), None)
    input_path = _command_option_path(command_items, "--input")
    project_path = _command_option_path(command_items, "--project")
    runner_source = capture_file_attestation(script_path) if script_path is not None else _missing_record("runner_source")
    simir_source = capture_file_attestation(input_path) if input_path is not None else _missing_record("simir_source")
    command_identity = legacy_command_identity(command_items) if legacy else native_protocol.canonical_sha256(command_items)
    return {
        "success": bool(runner_source.get("success") and simir_source.get("success") and project_path is not None),
        "captured_at_ns": time.time_ns(),
        "command_sha256": command_identity,
        "command_encoding": "legacy-json-v2" if legacy else native_protocol.ENCODING,
        "runner_source": runner_source,
        "simir_source": simir_source,
        "project_path": str(project_path.resolve()) if project_path is not None else "",
    }


def validate_generated_runner_outputs(
    output_manifest_path: Path,
    *,
    expected_patterns: Sequence[str],
    simir: Optional[Mapping[str, Any]],
    execution: Optional[Mapping[str, Any]],
    runner_command: Sequence[str],
    output_dir: Path,
) -> Dict[str, Any]:
    output_manifest_path = Path(output_manifest_path).resolve()
    output_dir = Path(output_dir).resolve()
    if output_manifest_path.suffix.lower() not in {".yaml", ".yml", ".json"}:
        raise ValueError("Unknown HFSS output evidence format")
    execution_map = execution if isinstance(execution, Mapping) else {}
    result: Dict[str, Any] = {
        "attempted": True,
        "success": False,
        "evidence_eligible": False,
        "evidence_mode": str(execution_map.get("evidence_mode") or "unattested"),
        "path": str(output_manifest_path),
        "exists": output_manifest_path.is_file(),
        "exported_files": [],
        "existing_files": [],
        "missing_patterns": [],
        "file_checks": [],
        "errors": [],
        "message": "",
        "attestation": {},
    }
    if not output_manifest_path.is_file():
        result["errors"].append("output_manifest_missing")
        result["message"] = "HFSS output manifest was not created."
        return result

    try:
        manifest = _read_json(output_manifest_path)
    except Exception as exc:
        result["errors"].append(f"output_manifest_parse_failed:{exc}")
        result["message"] = f"HFSS output manifest parse failed: {exc}"
        return result

    if manifest.get("success") is not True or manifest.get("status") != "completed":
        result["errors"].append("output_manifest_not_completed")

    exported_files = [str(item) for item in manifest.get("exported_files", []) if isinstance(item, str)]
    result["exported_files"] = exported_files
    if not exported_files:
        result["errors"].append("no_exported_files")

    run_started_ns = _positive_int(execution_map.get("runner_started_epoch_ns"))
    run_finished_ns = _positive_int(execution_map.get("runner_finished_epoch_ns"))
    results_root = output_manifest_path.parent.resolve()
    output_specs = _output_specs(simir)
    existing_files: List[str] = []
    for raw_path in exported_files:
        path = Path(raw_path)
        if not path.is_absolute():
            path = results_root / path
        path = path.resolve()
        file_check = _validate_export_file(
            path,
            results_root=results_root,
            output_specs=output_specs,
            simir=simir,
            run_started_ns=run_started_ns,
            run_finished_ns=run_finished_ns,
        )
        result["file_checks"].append(file_check)
        if path.is_file():
            existing_files.append(str(path))
    result["existing_files"] = existing_files

    patterns = [str(item) for item in expected_patterns if str(item)]
    missing_patterns = [
        pattern
        for pattern in patterns
        if not any(pattern in Path(path).name or Path(path).name.endswith(pattern) for path in existing_files)
    ]
    result["missing_patterns"] = missing_patterns
    if missing_patterns:
        result["errors"].append("expected_export_patterns_missing")

    failed_files = [check for check in result["file_checks"] if not check.get("success")]
    if failed_files:
        result["errors"].append("export_file_validation_failed")

    attestation = _validate_runner_attestation(
        output_manifest_path=output_manifest_path,
        manifest=manifest,
        simir=simir,
        execution=execution_map,
        runner_command=runner_command,
        output_dir=output_dir,
        file_checks=result["file_checks"],
        run_started_ns=run_started_ns,
        run_finished_ns=run_finished_ns,
    )
    result["attestation"] = attestation
    result["success"] = not result["errors"]
    result["evidence_eligible"] = bool(result["success"] and attestation.get("success"))
    result["message"] = (
        "Expected live exports are present and semantically valid."
        if result["success"]
        else "One or more generated-runner exports failed integrity or semantic validation."
    )
    return result


def evidence_bundle_is_current(export_check: Mapping[str, Any]) -> bool:
    if not (
        export_check.get("success")
        and export_check.get("evidence_eligible")
        and export_check.get("evidence_mode") == "real_subprocess"
    ):
        return False
    attestation = export_check.get("attestation")
    if not isinstance(attestation, Mapping) or not attestation.get("success"):
        return False
    for key in ("runner_source", "simir_source", "runner_report", "output_manifest"):
        record = attestation.get(key)
        if not _record_is_current(record):
            return False
    file_checks = export_check.get("file_checks")
    if not isinstance(file_checks, list) or not file_checks:
        return False
    return all(
        isinstance(item, Mapping)
        and _record_is_current(item)
        and isinstance(item.get("semantic"), Mapping)
        and bool(item.get("semantic", {}).get("success"))
        for item in file_checks
    )


def _validate_export_file(
    path: Path,
    *,
    results_root: Path,
    output_specs: Sequence[Tuple[Mapping[str, Any], Mapping[str, Any]]],
    simir: Optional[Mapping[str, Any]],
    run_started_ns: Optional[int],
    run_finished_ns: Optional[int],
) -> Dict[str, Any]:
    record = capture_file_attestation(path)
    record["inside_results_dir"] = _is_relative_to(path, results_root)
    if not record["inside_results_dir"]:
        record["errors"].append("export_outside_results_dir")
    record["run_bound"] = _mtime_is_run_bound(
        _positive_int(record.get("mtime_ns")),
        run_started_ns,
        run_finished_ns,
    )
    if not record["run_bound"]:
        record["errors"].append("export_not_bound_to_current_run")

    suffix = path.suffix.casefold()
    spec_pair = _match_output_spec(path, output_specs)
    try:
        if suffix == ".csv":
            semantic = _validate_csv(path, spec_pair, simir)
        elif re.fullmatch(r"\.s\d+p", suffix):
            semantic = _validate_touchstone(path, spec_pair, simir)
        elif suffix == ".conv":
            semantic = _validate_convergence(path)
        else:
            semantic = {
                "kind": suffix.lstrip(".") or "unknown",
                "success": bool(record.get("size_bytes", 0) > 0),
                "errors": [] if record.get("size_bytes", 0) > 0 else ["file_empty"],
            }
    except Exception as exc:
        semantic = {"kind": suffix.lstrip(".") or "unknown", "success": False, "errors": [f"parse_failed:{exc}"]}
    record["semantic"] = semantic
    if not semantic.get("success"):
        record["errors"].append("semantic_validation_failed")
    record["success"] = not record["errors"]
    return record


def _validate_csv(
    path: Path,
    spec_pair: Optional[Tuple[Mapping[str, Any], Mapping[str, Any]]],
    simir: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    errors: List[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.reader(handle) if row and any(str(cell).strip() for cell in row)]
    if not rows:
        return {"kind": "csv", "success": False, "errors": ["csv_empty"], "row_count": 0}
    headers = [str(item).strip() for item in rows[0]]
    normalized = [_normalize_column(item) for item in headers]
    data_rows = rows[1:]
    if not data_rows:
        errors.append("csv_header_only")

    required = _required_csv_columns(spec_pair)
    missing = [column for column in required if column not in normalized]
    if missing:
        errors.append("csv_required_columns_missing")

    numeric_rows = 0
    for row_index, row in enumerate(data_rows, start=2):
        if len(row) != len(headers):
            errors.append(f"csv_row_width:{row_index}")
            continue
        valid = True
        for value in row:
            try:
                number = float(str(value).strip())
            except (TypeError, ValueError):
                valid = False
                break
            if not math.isfinite(number):
                valid = False
                break
        if valid:
            numeric_rows += 1
        else:
            errors.append(f"csv_nonfinite_or_nonnumeric_row:{row_index}")
    if data_rows and numeric_rows != len(data_rows):
        errors.append("csv_rows_not_all_finite_numeric")

    band_check = _csv_frequency_band_check(headers, data_rows, spec_pair, simir)
    if band_check.get("checked") and not band_check.get("success"):
        errors.append("csv_frequency_outside_requested_band")
    return {
        "kind": "csv",
        "success": not errors,
        "errors": sorted(set(errors)),
        "headers": headers,
        "required_columns": required,
        "missing_columns": missing,
        "row_count": len(data_rows),
        "finite_numeric_row_count": numeric_rows,
        "frequency_band": band_check,
    }


def _validate_touchstone(
    path: Path,
    spec_pair: Optional[Tuple[Mapping[str, Any], Mapping[str, Any]]],
    simir: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    errors: List[str] = []
    match = re.fullmatch(r"\.s(\d+)p", path.suffix.casefold())
    port_count = int(match.group(1)) if match else 0
    if port_count <= 0:
        errors.append("touchstone_port_count_invalid")

    option_tokens: List[str] = []
    numeric_tokens: List[float] = []
    for raw_line in path.read_text(encoding="utf-8-sig", errors="strict").splitlines():
        line = raw_line.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            if option_tokens:
                errors.append("touchstone_multiple_option_lines")
            option_tokens = line[1:].split()
            continue
        if line.startswith("["):
            continue
        for token in line.split():
            try:
                number = float(token)
            except ValueError:
                errors.append("touchstone_nonnumeric_data")
                continue
            if not math.isfinite(number):
                errors.append("touchstone_nonfinite_data")
            numeric_tokens.append(number)

    if len(option_tokens) < 5:
        errors.append("touchstone_option_line_missing_or_invalid")
        unit = ""
    else:
        unit = option_tokens[0].casefold()
        if unit not in _FREQUENCY_FACTORS_HZ:
            errors.append("touchstone_frequency_unit_invalid")
        if option_tokens[1].casefold() != "s":
            errors.append("touchstone_parameter_not_s")
        if option_tokens[2].casefold() not in {"ri", "ma", "db"}:
            errors.append("touchstone_data_format_invalid")
        if option_tokens[3].casefold() != "r":
            errors.append("touchstone_reference_marker_missing")
        try:
            resistance = float(option_tokens[4])
            if not math.isfinite(resistance) or resistance <= 0:
                errors.append("touchstone_reference_invalid")
        except (TypeError, ValueError):
            errors.append("touchstone_reference_invalid")

    point_width = 1 + 2 * port_count * port_count if port_count > 0 else 0
    frequencies: List[float] = []
    if not numeric_tokens:
        errors.append("touchstone_no_data_rows")
    elif point_width <= 0 or len(numeric_tokens) % point_width:
        errors.append("touchstone_port_count_data_width_mismatch")
    else:
        frequencies = [numeric_tokens[index] for index in range(0, len(numeric_tokens), point_width)]
        if any(right <= left for left, right in zip(frequencies, frequencies[1:])):
            errors.append("touchstone_frequency_not_strictly_monotonic")

    band_check = _frequency_band_check(frequencies, unit, spec_pair, simir)
    if band_check.get("checked") and not band_check.get("success"):
        errors.append("touchstone_frequency_outside_requested_band")
    return {
        "kind": "touchstone",
        "success": not errors,
        "errors": sorted(set(errors)),
        "port_count": port_count,
        "option_line": option_tokens,
        "data_row_count": len(frequencies),
        "frequency_monotonic": bool(frequencies) and all(
            right > left for left, right in zip(frequencies, frequencies[1:])
        ),
        "frequency_band": band_check,
    }


def _validate_convergence(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8-sig", errors="strict")
    errors: List[str] = []
    signal = re.search(r"(?im)^\s*Converged\s*:\s*(Yes|No)\s*$", text)
    if not signal:
        errors.append("convergence_signal_missing")
    rows = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        try:
            pass_number = int(parts[0])
            solved_elements = int(parts[1])
            delta = None if parts[2].casefold() == "n/a" else float(parts[2])
            if pass_number <= 0 or solved_elements <= 0 or (delta is not None and not math.isfinite(delta)):
                raise ValueError("invalid convergence row")
            rows.append({"pass": pass_number, "solved_elements": solved_elements, "delta": delta})
        except (TypeError, ValueError):
            errors.append("convergence_row_invalid")
    if not rows:
        errors.append("convergence_rows_missing")
    return {
        "kind": "convergence",
        "success": not errors,
        "errors": sorted(set(errors)),
        "converged": signal.group(1).casefold() == "yes" if signal else None,
        "pass_count": len(rows),
        "passes": rows,
    }


def _validate_runner_attestation(
    *,
    output_manifest_path: Path,
    manifest: Mapping[str, Any],
    simir: Optional[Mapping[str, Any]],
    execution: Mapping[str, Any],
    runner_command: Sequence[str],
    output_dir: Path,
    file_checks: Sequence[Mapping[str, Any]],
    run_started_ns: Optional[int],
    run_finished_ns: Optional[int],
) -> Dict[str, Any]:
    errors: List[str] = []
    evidence_mode = str(execution.get("evidence_mode") or "unattested")
    if evidence_mode != "real_subprocess":
        errors.append("evidence_mode_not_real_subprocess")

    captured = execution.get("source_attestation")
    captured = captured if isinstance(captured, Mapping) else {}
    legacy = output_manifest_path.suffix.lower() == ".json"
    current_sources = capture_runner_sources(runner_command, legacy=legacy)
    if captured.get("command_sha256") != current_sources["command_sha256"]:
        errors.append("runner_command_binding_changed")
    for key in ("runner_source", "simir_source"):
        before = captured.get(key) if isinstance(captured.get(key), Mapping) else {}
        after = current_sources.get(key) if isinstance(current_sources.get(key), Mapping) else {}
        if not before.get("success") or not after.get("success"):
            errors.append(f"{key}_not_attested")
        elif before.get("sha256") != after.get("sha256") or before.get("size_bytes") != after.get("size_bytes"):
            errors.append(f"{key}_changed_during_run")

    run_report_path = output_manifest_path.parent / ("hfss_run_report.json" if legacy else "hfss_run_report.yaml")
    run_report_record = capture_file_attestation(run_report_path)
    output_manifest_record = capture_file_attestation(output_manifest_path)
    for label, record in (("runner_report", run_report_record), ("output_manifest", output_manifest_record)):
        record["run_bound"] = _mtime_is_run_bound(
            _positive_int(record.get("mtime_ns")), run_started_ns, run_finished_ns
        )
        if not record["run_bound"]:
            record["errors"].append(f"{label}_not_bound_to_current_run")
            record["success"] = False
        if not record.get("success"):
            errors.append(f"{label}_invalid")

    run_report: Dict[str, Any] = {}
    if run_report_record.get("exists"):
        try:
            run_report = _read_json(run_report_path)
        except Exception:
            errors.append("runner_report_parse_failed")
    expected_simir_id = ""
    if isinstance(simir, Mapping):
        metadata = simir.get("metadata") if isinstance(simir.get("metadata"), Mapping) else {}
        expected_simir_id = str(metadata.get("id") or "")
    expected_input = str(current_sources.get("simir_source", {}).get("path") or "")
    expected_project = str(current_sources.get("project_path") or "")
    for label, payload in (("runner_report", run_report), ("output_manifest", manifest)):
        if not legacy:
            expected_schema = "metaclaw.hfss_generated_runner_report/3.0" if label == "runner_report" else "metaclaw.hfss_output_manifest/3.0"
            if payload.get("schema") != expected_schema:
                errors.append(f"{label}_format_generation_invalid")
        elif payload.get("schema") in {"metaclaw.hfss_generated_runner_report/3.0", "metaclaw.hfss_output_manifest/3.0"}:
            errors.append(f"{label}_renamed_current_format")
        if payload.get("success") is not True or payload.get("status") != "completed":
            errors.append(f"{label}_completion_binding_invalid")
        if label == "runner_report" and payload.get("solve") is not True:
            errors.append("runner_report_solve_binding_invalid")
        if expected_simir_id and str(payload.get("simir_id") or "") != expected_simir_id:
            errors.append(f"{label}_simir_binding_invalid")
        if expected_input and not _same_path(payload.get("input"), expected_input):
            errors.append(f"{label}_input_binding_invalid")
        if expected_project and not _same_path(payload.get("project"), expected_project):
            errors.append(f"{label}_project_binding_invalid")

    if not file_checks or any(not item.get("success") for item in file_checks):
        errors.append("export_file_attestation_invalid")
    runner_source = current_sources.get("runner_source", {})
    simir_source = current_sources.get("simir_source", {})
    return {
        "schema_version": 1 if legacy else 3,
        "encoding": "legacy-json-v2" if legacy else native_protocol.ENCODING,
        "success": not errors,
        "evidence_mode": evidence_mode,
        "errors": sorted(set(errors)),
        "runner_source": runner_source,
        "simir_source": simir_source,
        "runner_report": run_report_record,
        "output_manifest": output_manifest_record,
        "runner_report_bindings": {
            "success": not any(error.startswith("runner_report_") for error in errors),
            "simir_id": str(run_report.get("simir_id") or ""),
            "input": str(run_report.get("input") or ""),
            "project": str(run_report.get("project") or ""),
            "solve": run_report.get("solve"),
        },
        "output_manifest_bindings": {
            "success": not any(error.startswith("output_manifest_") for error in errors),
            "simir_id": str(manifest.get("simir_id") or ""),
            "input": str(manifest.get("input") or ""),
            "project": str(manifest.get("project") or ""),
        },
    }


def _output_specs(
    simir: Optional[Mapping[str, Any]],
) -> List[Tuple[Mapping[str, Any], Mapping[str, Any]]]:
    specs: List[Tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    if not isinstance(simir, Mapping):
        return specs
    studies = simir.get("studies") if isinstance(simir.get("studies"), list) else []
    for study in studies:
        if not isinstance(study, Mapping):
            continue
        outputs = study.get("outputs") if isinstance(study.get("outputs"), list) else []
        for output in outputs:
            if isinstance(output, Mapping):
                specs.append((study, output))
    return specs


def _match_output_spec(
    path: Path,
    specs: Sequence[Tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> Optional[Tuple[Mapping[str, Any], Mapping[str, Any]]]:
    suffix = path.suffix.casefold()
    candidates = []
    for pair in specs:
        output = pair[1]
        output_format = str(output.get("format") or "").casefold()
        if suffix == ".csv" and output_format == "csv":
            candidates.append(pair)
        elif re.fullmatch(r"\.s\d+p", suffix) and output_format == "touchstone":
            candidates.append(pair)
    filename_key = _normalize_column(path.stem)
    for pair in candidates:
        output = pair[1]
        props = output.get("properties") if isinstance(output.get("properties"), Mapping) else {}
        report_name = _normalize_column(props.get("report_name") or output.get("target") or "")
        if report_name and report_name in filename_key:
            return pair
    return candidates[0] if len(candidates) == 1 else None


def _required_csv_columns(
    spec_pair: Optional[Tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> List[str]:
    if not spec_pair:
        return []
    output = spec_pair[1]
    props = output.get("properties") if isinstance(output.get("properties"), Mapping) else {}
    required: List[str] = []
    kind = str(output.get("kind") or "").casefold()
    if kind in {"far_field", "farfield"}:
        for value in (
            props.get("primary_sweep") or "Phi",
            props.get("secondary_sweep") or "Theta",
            props.get("expression") or output.get("target") or "GainTotal",
        ):
            key = _normalize_column(value)
            if key and key not in required:
                required.append(key)
    elif kind in {"s_parameters", "sparameter", "sparameters"}:
        required.append("freq")
        expression = _normalize_column(props.get("expression") or output.get("target") or "")
        if expression:
            required.append(expression)
    return required


def _csv_frequency_band_check(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    spec_pair: Optional[Tuple[Mapping[str, Any], Mapping[str, Any]]],
    simir: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    normalized = [_normalize_column(item) for item in headers]
    try:
        index = next(index for index, value in enumerate(normalized) if value in {"freq", "frequency"})
    except StopIteration:
        return {"checked": False, "success": True, "reason": "frequency_column_not_available"}
    unit_match = re.search(r"\[\s*([^\]]+)\s*\]", headers[index])
    unit = unit_match.group(1).strip() if unit_match else ""
    values: List[float] = []
    for row in rows:
        if index >= len(row):
            continue
        try:
            values.append(float(str(row[index]).strip()))
        except (TypeError, ValueError):
            pass
    return _frequency_band_check(values, unit, spec_pair, simir)


def _frequency_band_check(
    values: Sequence[float],
    unit: str,
    spec_pair: Optional[Tuple[Mapping[str, Any], Mapping[str, Any]]],
    simir: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    expectation = _frequency_expectation(spec_pair, simir)
    factor = _FREQUENCY_FACTORS_HZ.get(str(unit).casefold())
    if expectation is None:
        return {"checked": False, "success": True, "reason": "requested_frequency_not_available"}
    if factor is None:
        return {"checked": True, "success": False, "reason": "frequency_unit_not_supported", "unit": unit}
    values_hz = [float(value) * factor for value in values if math.isfinite(float(value))]
    if not values_hz:
        return {"checked": True, "success": False, "reason": "frequency_values_missing"}
    start_hz, stop_hz, mode = expectation
    tolerance = max(1.0, abs(stop_hz) * 1.0e-6)
    within = all(start_hz - tolerance <= value <= stop_hz + tolerance for value in values_hz)
    coverage = True
    if mode == "sweep":
        coverage = min(values_hz) <= start_hz + tolerance and max(values_hz) >= stop_hz - tolerance
    return {
        "checked": True,
        "success": bool(within and coverage),
        "mode": mode,
        "requested_start_hz": start_hz,
        "requested_stop_hz": stop_hz,
        "observed_min_hz": min(values_hz),
        "observed_max_hz": max(values_hz),
        "within_requested_band": within,
        "covers_requested_band": coverage,
    }


def _frequency_expectation(
    spec_pair: Optional[Tuple[Mapping[str, Any], Mapping[str, Any]]],
    simir: Optional[Mapping[str, Any]],
) -> Optional[Tuple[float, float, str]]:
    studies: List[Mapping[str, Any]] = []
    output: Mapping[str, Any] = {}
    if spec_pair:
        studies = [spec_pair[0]]
        output = spec_pair[1]
    elif isinstance(simir, Mapping):
        studies = [item for item in simir.get("studies", []) if isinstance(item, Mapping)]
    for study in studies:
        props = output.get("properties") if isinstance(output.get("properties"), Mapping) else {}
        setup_sweep = str(props.get("setup_sweep") or "")
        if setup_sweep and setup_sweep.casefold() not in {"lastadaptive", "last adaptive"}:
            for key in ("sweeps", "frequency_sweeps"):
                sweeps = study.get(key)
                sweep_items = sweeps if isinstance(sweeps, list) else [sweeps] if isinstance(sweeps, Mapping) else []
                for sweep in sweep_items:
                    if not isinstance(sweep, Mapping) or str(sweep.get("name") or "") != setup_sweep:
                        continue
                    start = _frequency_hz(sweep.get("start"))
                    stop = _frequency_hz(sweep.get("stop"))
                    if start is not None and stop is not None:
                        return start, stop, "sweep"
        point = _frequency_hz(study.get("frequency"))
        if point is not None:
            return point, point, "point"
    return None


def _frequency_hz(value: Any) -> Optional[float]:
    if not isinstance(value, Mapping):
        return None
    try:
        number = float(value.get("value"))
    except (TypeError, ValueError):
        return None
    factor = _FREQUENCY_FACTORS_HZ.get(str(value.get("unit") or "").casefold())
    if factor is None or not math.isfinite(number) or number <= 0:
        return None
    return number * factor


def _record_is_current(value: Any) -> bool:
    if not isinstance(value, Mapping) or not value.get("success"):
        return False
    path = Path(str(value.get("path") or ""))
    expected_hash = str(value.get("sha256") or "")
    expected_size = _positive_int(value.get("size_bytes"))
    if not path.is_file() or len(expected_hash) != 64 or expected_size is None:
        return False
    try:
        return path.stat().st_size == expected_size and sha256_file(path) == expected_hash
    except Exception:
        return False


def _mtime_is_run_bound(
    mtime_ns: Optional[int],
    started_ns: Optional[int],
    finished_ns: Optional[int],
) -> bool:
    if mtime_ns is None or started_ns is None or finished_ns is None or finished_ns < started_ns:
        return False
    return started_ns - _RUN_MTIME_TOLERANCE_NS <= mtime_ns <= finished_ns + _RUN_MTIME_TOLERANCE_NS


def _normalize_column(value: Any) -> str:
    text = re.sub(r"\[[^\]]*\]", "", str(value or ""))
    text = re.sub(r"[^A-Za-z0-9]+", "", text).casefold()
    if text in {"frequency", "freq"}:
        return "freq"
    return text


def _read_json(path: Path) -> Dict[str, Any]:
    payload = yaml_io.read_yaml(Path(path), max_bytes=64 * 1024 * 1024)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return payload


def _command_option_path(command: Sequence[str], option: str) -> Optional[Path]:
    try:
        index = list(command).index(option)
    except ValueError:
        return None
    if index + 1 >= len(command):
        return None
    return Path(str(command[index + 1]))


def _same_path(left: Any, right: Any) -> bool:
    if not str(left or "").strip() or not str(right or "").strip():
        return False
    try:
        return Path(str(left)).resolve() == Path(str(right)).resolve()
    except Exception:
        return False


def _positive_int(value: Any) -> Optional[int]:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def _missing_record(label: str) -> Dict[str, Any]:
    return {
        "path": "",
        "exists": False,
        "size_bytes": 0,
        "sha256": "",
        "mtime_ns": 0,
        "success": False,
        "errors": [f"{label}_missing"],
    }
