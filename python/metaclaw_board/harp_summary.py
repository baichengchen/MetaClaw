"""Summaries of supplied HARP metadata; no process, cache discovery, or kit settings."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import numpy as np

from .s_parameters import display_components


MESH_LEVEL_NAMES = ("base", "half-step", "half-step with 1.5x air and pml+2")

CHECKS = (("mesh_max_complex_s_delta", "mesh_limit", "mesh: base against half-step"),
          ("time_window_max_complex_s_delta", "time_window_limit", "time window"),
          ("boundary_max_complex_s_delta", "boundary_limit", "boundary: 1.5x air and PML + 2"),
          ("field_energy_tail_ratio", "field_energy_tail_limit", "field energy tail"),
          ("reciprocity_max_complex_s_delta", "reciprocity_limit", "reciprocity"),
          ("incident_condition_max", "incident_condition_limit", "incident condition"))

def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

def device_details(meta):
    """Device evidence, including the CPU default in requests predating CUDA."""
    requested = meta.get("device_requested")
    if requested is None and meta.get("evidence"):
        request = _read(Path(meta["evidence"]) / "request.json") or {}
        if "settings" in request.get("input", {}):
            requested = request["input"]["settings"].get("device", "cpu")
    return {"device_requested": requested, "device_name": meta.get("device_name"),
            "device_memory_peak_bytes": meta.get("device_memory_peak_bytes"),
            "device_memory_peak_scope": meta.get("device_memory_peak_scope"),
            "device_runs": list(meta.get("device_runs", [])), "notes": list(meta.get("notes", []))}

def device_label(details):
    requested = details.get("device_requested") or details.get("device")
    if not requested:
        return "device unrecorded"
    if requested == "cpu":
        return "CPU"
    name = details.get("device_name")
    return f"GPU ({requested}" + (f", {name}" if name else "") + ")"

def interpolate(f, S, want):
    """Real and imaginary parts onto ``want``, as the HARP adapter does; no extrapolation."""
    want = np.asarray(want, dtype=float)
    if len(f) == len(want) and np.allclose(f, want, rtol=1e-6):
        return S, False
    if f[0] > want[0] * 1.001 or f[-1] < want[-1] * 0.999:
        raise ValueError(f"HARP result covers {f[0] / 1e9:g}-{f[-1] / 1e9:g} GHz, "
                         f"not the requested {want[0] / 1e9:g}-{want[-1] / 1e9:g} GHz")
    n = S.shape[1]
    out = np.empty((len(want), n, n), dtype=complex)
    for i in range(n):
        for j in range(n):
            out[:, i, j] = np.interp(want, f, S[:, i, j].real) + 1j * np.interp(want, f, S[:, i, j].imag)
    return out, True

def compact_estimate(e):
    if not e:
        return None
    return {"estimated_wall_s": e.get("estimated_wall_s"), "cell_steps": e.get("cell_steps"),
            "device": e.get("device", "cpu"),
            "device_name": e.get("device_name") or (e.get("device_inventory") or {}).get("name"),
            "device_memory_peak_bytes": e.get("device_memory_peak_bytes"),
            "cpu_threads": e.get("cpu_threads"), "number_of_runs": e.get("number_of_runs"),
            "grids": [{"name": g.get("name"), "cells_xyz": g.get("cells_xyz"), "cells": g.get("cells"),
                       "time_steps": g.get("time_steps")} for g in e.get("grids", [])],
            "admissible": e.get("admissible"), "violations": e.get("violations", [])}

def failed_checks(meta):
    """Every native check that failed, with its value and limit."""
    return [c for c in checks(meta) if not c["passed"]]

def checks(meta):
    conv = meta.get("convergence") or {}
    out = [{"name": value, "label": label, "value": conv[value], "limit": conv[limit],
            "passed": conv[value] <= conv[limit]}
           for value, limit, label in CHECKS if value in conv and limit in conv]
    passive = meta.get("passivity") or {}
    if "max_singular_value" in passive:
        out.append({"name": "max_singular_value", "label": "passivity", "value": passive["max_singular_value"],
                    "limit": passive.get("limit"), "passed": bool(passive.get("passed"))})
    return out

def worker_elapsed(meta):
    """The worker's own elapsed seconds from its native result; on a cache hit, those of the original solve."""
    source = meta.get("cache_source") or (Path(meta["evidence"]) / "native" / "result.json" if meta.get("evidence") else None)
    data = (_read(source) or {}).get("dataset", {}) if source else {}
    return data.get("elapsed_seconds")

def summary(meta):
    """What the viewer and the report show about a HARP run."""
    levels = meta.get("mesh_levels") or [{"cells_xyz": c} for c in meta.get("grid_cell_counts", [])]
    mesh = []
    for k, level in enumerate(levels):
        xyz = level.get("cells_xyz") or []
        mesh.append({"name": MESH_LEVEL_NAMES[k] if k < len(MESH_LEVEL_NAMES) else f"level {k + 1}",
                     "cells_xyz": xyz, "cells": level.get("cells", math.prod(xyz) if xyz else None),
                     "time_steps": level.get("time_steps")})
    conv = meta.get("convergence") or {}
    refinement = None
    if "mesh_max_complex_s_delta" in conv:
        refinement = {"delta": conv["mesh_max_complex_s_delta"], "limit": conv.get("mesh_limit")}
    details = device_details(meta)
    return {"solver": "harp", "status": meta.get("status"), "route": meta.get("route"),
            **details, "device_label": device_label(details),
            "harp_version": meta.get("harp_version"), "compiler": meta.get("compiler"),
            "mesh": mesh, "number_of_runs": meta.get("number_of_runs"), "wall_s": meta.get("wall_s"),
            "worker_elapsed_s": meta.get("worker_elapsed_s", worker_elapsed(meta)),
            "converged": meta.get("converged"), "checks": checks(meta), "failed_checks": failed_checks(meta),
            "refinement": refinement, "warnings": list(meta.get("warnings", [])),
            "port_displacements": meta.get("port_displacements", []),
            "largest_authored_line_displacement_mm": meta.get("largest_authored_line_displacement_mm"),
            "cache_hit": meta.get("cache_hit"), "physical_qualified": meta.get("physical_qualified"),
            "circuit_export_ready": meta.get("circuit_export_ready"), "evidence": meta.get("evidence"),
            "estimate": compact_estimate(meta.get("cost_estimate")), "error": meta.get("error")}


def result_summary(meta, frequencies, matrix, ports, *, unwrap_phase=False, include_group_delay=False):
    """Bind supplied native S samples and display components to their run summary.

    No discovery, interpolation or solver execution occurs. Callers supply the
    exact native port order and frequencies; historical ``summary(meta)`` is
    unchanged for metadata-only consumers.
    """
    display = display_components(frequencies, matrix, ports,
        unwrap_phase=unwrap_phase, include_group_delay=include_group_delay)
    s = np.asarray(matrix, dtype=complex)
    return {**summary(meta), "freqs": display["freqs"], "ports": display["ports"],
            "s": np.stack([s.real, s.imag], axis=-1).tolist(), "display": display}


# ---- POST boards/<id>/harp-result (WEB-069) ---------------------------------------------------------------------
RESULT_SCHEMA = "metaclaw.board-harp-result/1"
BOARD_LIMIT_SET_PREFIX = "layout-em-board-limits/"
_DATASET_SCHEMAS = ("metahz.layout-em-dataset/2", "metahz.layout-em-dataset/3")
_NUMBER = r"(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
# The convergence checks of a board limit set: native value key, stored limit key and the phrase that states its
# limit in the limit-set text (rust/metaclaw-harp/src/layout_em/solve.rs BOARD_LIMITS). Labels are those of CHECKS.
_SET_CHECKS = (("mesh_max_complex_s_delta", "mesh_limit", "complex-S mesh"),
               ("time_window_max_complex_s_delta", "time_window_limit", "time-window"),
               ("boundary_max_complex_s_delta", "boundary_limit", "boundary"),
               ("field_energy_tail_ratio", "field_energy_tail_limit", "field-energy tail"),
               ("reciprocity_max_complex_s_delta", "reciprocity_limit", "reciprocity"),
               ("incident_condition_max", "incident_condition_limit", "incident condition"))
_PASSIVITY_PHRASE = "max singular value"
_LABELS = {value: label for value, _limit, label in CHECKS}


def _number(value):
    """A finite non-negative native number, or None; booleans and text are not numbers."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _stated(limit_set, phrase):
    found = re.search(r"(?:^|[:;,]\s*)" + re.escape(phrase) + r" <=\s*" + _NUMBER + r"\s*(?=[,;]|$)", limit_set)
    return float(found.group(1)) if found else None


def stated_limits(limit_set):
    """The limit of each check as the stated limit-set text gives it; None where the text states none."""
    out = {value: _stated(limit_set, phrase) for value, _limit, phrase in _SET_CHECKS}
    out["max_singular_value"] = _stated(limit_set, _PASSIVITY_PHRASE)
    return out


def board_checks(dataset):
    """Every check of the board limit set: its native value, the stated limit and a verdict.

    Fail closed: a check whose value is absent, whose limit the stated set does not give, or whose stored limit
    differs from the stated one has ``passed: None`` (not available), never ``True``. Returns (checks, warnings).
    """
    conv = dataset.get("convergence") if isinstance(dataset.get("convergence"), dict) else {}
    passive = dataset.get("passivity") if isinstance(dataset.get("passivity"), dict) else {}
    limit_set = dataset.get("limit_set") if isinstance(dataset.get("limit_set"), str) else None
    warnings = []
    if limit_set is None:
        stated = None
        warnings.append("The native record states no limit set; no check is judged.")
    elif not limit_set.startswith(BOARD_LIMIT_SET_PREFIX):
        stated = None
        warnings.append(f"The native record's limit set {limit_set.split(':', 1)[0]} is not a board limit set; "
                        "no check is judged.")
    else:
        stated = stated_limits(limit_set)
    rows = [(value, _LABELS[value], conv.get(value), conv.get(limit)) for value, limit, _phrase in _SET_CHECKS]
    rows.append(("max_singular_value", "passivity", passive.get("max_singular_value"), passive.get("limit")))
    out = []
    for name, label, raw_value, raw_stored in rows:
        value = _number(raw_value)
        limit = stated.get(name) if stated else None
        passed = None
        if value is None:
            warnings.append(f"The native record has no {label} value; that check is not available.")
        elif limit is None:
            if stated is not None:
                warnings.append(f"The stated limit set gives no {label} limit; that check is not available.")
        elif raw_stored is not None and _number(raw_stored) != limit:
            warnings.append(f"The native record holds {label} to {raw_stored!r}, not the stated limit {limit:g}; "
                            "that check is not available.")
        else:
            passed = value <= limit
        out.append({"name": name, "label": label, "value": value, "limit": limit, "passed": passed})
    passivity, stored_passive = out[-1], passive.get("passed")
    if passivity["passed"] is not None and type(stored_passive) is bool and stored_passive != passivity["passed"]:
        warnings.append("The native passivity verdict disagrees with its value and the stated limit; "
                        "that check is not available.")
        passivity["passed"] = None
    return out, warnings


def _native_matrix(dataset, frequencies):
    rows = dataset.get("s")
    if not isinstance(rows, list) or len(rows) != len(frequencies):
        raise ValueError("HARP result S samples do not match its frequencies")
    try:
        if any(type(z[part]) not in (int, float) for sample in rows for row in sample for z in row
               for part in ("re", "im")):
            raise ValueError("HARP result S samples are not numbers")
        matrix = np.array([[[complex(z["re"], z["im"]) for z in row] for row in sample] for sample in rows])
    except (TypeError, KeyError) as exc:
        raise ValueError("HARP result S samples are not complex records") from exc
    if matrix.ndim != 3 or matrix.shape[1] != matrix.shape[2] or not 0 < matrix.shape[1] <= 32:
        raise ValueError("HARP result S samples are not square port matrices")
    if not np.isfinite(matrix).all():
        raise ValueError("HARP result S samples are not finite")
    return matrix


def _text_list(value):
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def board_result(payload):
    """Summary of one completed HARP layout result for the board page (``POST boards/<id>/harp-result``).

    Binds the caller's net and job identity, reads the native samples unchanged, adds their display components
    (magnitude in dB and phase) and judges every check against the stated board limit set. The convergence verdict
    is the native one only when every convergence check confirms it; a native pass that a check does not confirm is
    reported as not converged. Nothing is solved, interpolated or discovered.
    """
    if not isinstance(payload, dict) or set(payload) != {"net", "job_id", "client_request_id", "result"}:
        raise ValueError("harp-result takes net, job_id, client_request_id and result")
    for key in ("net", "job_id", "client_request_id"):
        if not isinstance(payload[key], str) or not payload[key] or len(payload[key]) > 256:
            raise ValueError(f"harp-result {key} must be a non-empty string")
    result = payload["result"]
    if (not isinstance(result, dict) or result.get("schema") != "metaclaw.layout-em-result/1"
            or result.get("status") != "completed" or result.get("physical_qualified") is not False):
        raise ValueError("harp-result requires a completed metaclaw.layout-em-result/1")
    dataset = result.get("dataset")
    if (not isinstance(dataset, dict) or dataset.get("schema") not in _DATASET_SCHEMAS
            or dataset.get("engine") != "harp_fdtd"):
        raise ValueError("harp-result requires a HARP layout dataset")
    frequencies = dataset.get("frequencies_hz")
    if (not isinstance(frequencies, list) or not frequencies
            or any(type(f) not in (int, float) or not math.isfinite(f) or f <= 0 for f in frequencies)
            or any(b <= a for a, b in zip(frequencies, frequencies[1:]))):
        raise ValueError("HARP result frequencies must be positive and increasing")
    matrix = _native_matrix(dataset, frequencies)
    source = dataset.get("source_input") if isinstance(dataset.get("source_input"), dict) else {}
    ports = dataset.get("ports", source.get("ports"))
    if ports is None:
        ports = [{"index": i + 1} for i in range(matrix.shape[1])]
    if not isinstance(ports, list) or len(ports) != matrix.shape[1] or not all(isinstance(p, dict) for p in ports):
        raise ValueError("HARP result ports do not match its S samples")

    checks_out, warnings = board_checks(dataset)
    conv = dataset.get("convergence") if isinstance(dataset.get("convergence"), dict) else {}
    native = conv.get("passed")
    confirmed = all(c["passed"] is True for c in checks_out[:len(_SET_CHECKS)])
    if dataset.get("discretization") == "base_only" or type(native) is not bool:
        converged = None
    elif native and not confirmed:
        converged = False
        warnings.append("The native record reports convergence passed, but not every convergence check passes "
                        "the stated limit set; the result is reported as not converged.")
    elif not native and confirmed:
        converged = False
        warnings.append("The native record reports convergence failed although every convergence check passes "
                        "the stated limit set; the native verdict is kept.")
    else:
        converged = native
    if checks_out[-1]["passed"] is False:
        warnings.append("Passivity fails the stated limit; the result is not ready for circuit export.")

    resources = dataset.get("resources") if isinstance(dataset.get("resources"), dict) else {}
    settings = source.get("settings") if isinstance(source.get("settings"), dict) else {}
    runs = resources.get("device_runs")
    levels = [level for level in dataset.get("mesh_levels", []) if isinstance(level, dict)] \
        if isinstance(dataset.get("mesh_levels"), list) else []
    meta = {"status": "completed", "mesh_levels": levels,
            "device_requested": settings.get("device") if isinstance(settings.get("device"), str) else None,
            "device_name": resources.get("device_name") if isinstance(resources.get("device_name"), str) else None,
            "number_of_runs": len(runs) if isinstance(runs, list) and runs else None,
            "worker_elapsed_s": _number(dataset.get("elapsed_seconds")), "converged": converged,
            "physical_qualified": False}
    base = result_summary(meta, frequencies, matrix, ports)
    mesh = [{"name": level["name"],
             "cells_xyz": [n for n in level["cells_xyz"] if type(n) in (int, float) and math.isfinite(n) and n >= 0]
             if isinstance(level["cells_xyz"], list) else [],
             "cells": level["cells"] if type(level["cells"]) is int else None,
             "time_steps": level["time_steps"] if type(level["time_steps"]) is int else None}
            for level in base["mesh"]]
    limit_set = dataset.get("limit_set")
    return {"ok": True, "schema": RESULT_SCHEMA, "net": payload["net"], "job_id": payload["job_id"],
            "client_request_id": payload["client_request_id"], "solver": "harp", "converged": converged,
            "mesh": mesh, "number_of_runs": base["number_of_runs"], "wall_s": None,
            "worker_elapsed_s": base["worker_elapsed_s"], "device_label": base["device_label"],
            "limit_set": limit_set if isinstance(limit_set, str) else None,
            "checks": checks_out, "failed_checks": [c for c in checks_out if c["passed"] is False],
            "warnings": warnings + _text_list(dataset.get("limitations")), "physical_qualified": False,
            "freqs": base["freqs"], "ports": base["ports"], "s": base["s"], "display": base["display"]}
