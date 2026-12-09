"""No-launch design builders composed into the authenticated Flask application.

Native jobs use the existing /api/simulations/run HFSS SimIR engine boundary.
This module cannot bypass its input, installation, license, or evidence gates.
"""
from flask import request
try:
    from .yaml_http import yamlify, yaml_request, yaml_route
except ImportError:
    from yaml_http import yamlify, yaml_request, yaml_route
from datetime import datetime, timezone
import csv
import hashlib
import io
from metaclaw_core import yaml_io
import math
from pathlib import Path
import re

try:
    from .adapters.hfss_adapter import HfssPyaedtAdapter
    from .filterlib.canonical_hfss import build_filter_simir
    from .simir.design_builders import build_hollow_cube_unit_cell
except ImportError:
    from adapters.hfss_adapter import HfssPyaedtAdapter
    from filterlib.canonical_hfss import build_filter_simir
    from simir.design_builders import build_hollow_cube_unit_cell


def prepare_design(builder, *args, **kwargs):
    payload = builder(*args, created_at=datetime.now(timezone.utc).isoformat(), **kwargs)
    payload["compatibility"] = HfssPyaedtAdapter().assess(payload["simir"]).to_dict()
    payload["success"] = True
    payload["native_request"] = {"engine": "hfss_simir", "skill_key": "direct_request", "overrides": {"simir": payload["simir"], "allow_launch": True}}
    return payload


def native_s11_evidence(result):
    """Read only the completed job's hash-bound S11 export, never a caller path.

    CSV integrity and discrete native sampling do not establish adaptive mesh
    convergence. The backend's evidence labels are preserved without promotion.
    """
    if not isinstance(result, dict) or result.get("engine") != "hfss_simir" or result.get("artifact_integrity_observed") is not True or result.get("operational_completion_observed") is not True:
        raise ValueError("No completed, integrity-bound native HFSS export is available")
    root = Path(result["run_dir"]).resolve(strict=True)
    candidates = [(name, item) for name, item in result.get("artifact_evidence", {}).items() if Path(name).suffix.lower() == ".csv" and "design_s11" in Path(name).stem.lower()]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one Design_S11 native CSV export")
    name, evidence = candidates[0]
    path = root / name
    if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root):
        raise ValueError("Native CSV path escapes the retained run")
    for parent in path.parents:
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError("Native CSV parent is a symlink")
    if not 0 < path.stat().st_size <= 2 * 1024 * 1024:
        raise ValueError("Native CSV exceeds the bounded export size")
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != evidence.get("sha256") or len(raw) != evidence.get("size_bytes"):
        raise ValueError("Native CSV bytes changed after solver evidence collection")
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    if not rows or len(rows) > 10002:
        raise ValueError("Native CSV has no bounded sampled trace")
    freq = [(i, re.search(r"Freq\s*\[\s*(Hz|kHz|MHz|GHz)\s*\]", text, re.I)) for i, text in enumerate(rows[0])]
    freq = [(i, match) for i, match in freq if match]
    values = [i for i, text in enumerate(rows[0]) if re.search(r"dB\s*\(\s*S\s*\(", text, re.I)]
    if len(freq) != 1 or len(values) != 1:
        raise ValueError("Native S11 CSV requires one frequency column and one dB(S) column")
    fi, match = freq[0]
    scale = {"hz": 1, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}[match.group(1).lower()]
    samples = []
    for row in rows[1:]:
        if not row or not any(item.strip() for item in row):
            continue
        if len(row) != len(rows[0]):
            raise ValueError("Native CSV contains an incomplete row")
        f, db = float(row[fi]) * scale, float(row[values[0]])
        if not math.isfinite(f) or not math.isfinite(db) or f <= 0 or (samples and f <= samples[-1]["frequencyHz"]):
            raise ValueError("Native CSV requires finite, strictly increasing positive frequencies")
        samples.append({"frequencyHz": f, "s11Db": db})
    if len(samples) < 2:
        raise ValueError("Native sweep contains fewer than two frequency samples")
    input_path = Path(result.get("paths", {}).get("simir_input", ""))
    input_pin = result.get("hashes", {}).get("simir_input", {})
    if input_path.is_symlink() or not input_path.resolve(strict=True).is_relative_to(root) or not 0 < input_path.stat().st_size <= 2 * 1024 * 1024:
        raise ValueError("Native SimIR input is outside the owned bounded run")
    input_raw = input_path.read_bytes()
    if hashlib.sha256(input_raw).hexdigest() != input_pin.get("sha256") or len(input_raw) != input_pin.get("size_bytes"):
        raise ValueError("Native SimIR input hash changed")
    simir = yaml_io.loads(input_raw)
    studies = simir.get("studies", [])
    if len(studies) != 1 or len(studies[0].get("sweeps", [])) != 1:
        raise ValueError("Native design requires one explicit frequency sweep")
    sweep = studies[0]["sweeps"][0]
    if sweep.get("name") != "DesignSweep" or sweep.get("sweep_type") != "Discrete" or type(sweep.get("points")) is not int or sweep["points"] < 2:
        raise ValueError("Native design sweep identity differs")
    scales = {"Hz": 1, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}
    start = sweep["start"]["value"] * scales[sweep["start"]["unit"]]
    stop = sweep["stop"]["value"] * scales[sweep["stop"]["unit"]]
    if len(samples) != sweep["points"] or any(not math.isclose(p["frequencyHz"], start + (stop - start) * i / (len(samples) - 1), rel_tol=1e-8, abs_tol=1) for i, p in enumerate(samples)):
        raise ValueError("Native S11 frequencies differ from the exact requested discrete grid")
    return {"schema": "metaclaw.native-design-s11/1", "success": True, "samples": samples,
            "provenance": {"runId": result.get("execution_id", result.get("run_id")), "input": {"sha256": input_pin["sha256"], "bytes": len(input_raw)}, "artifact": {"name": name, "sha256": sha, "bytes": len(raw)}},
            "nativeSweepObserved": True, "convergenceVerified": result.get("convergence_verified") is True,
            "solverExecutionVerified": result.get("solver_execution_verified") is True,
            "scientificSpecificationValidated": False, "label": "Native HFSS sampled sweep; adaptive convergence is reported separately."}


def register_design_workflow_routes(app, *, read_owned_job=None):
    @app.post("/api/designs/unit-cell")
    @yaml_route
    def api_design_unit_cell():
        try:
            return yamlify(prepare_design(build_hollow_cube_unit_cell, yaml_request(silent=True)))
        except (ValueError, TypeError, KeyError) as exc:
            return yamlify({"success": False, "error": str(exc)[:1024]}), 422

    @app.post("/api/filter/canonical-hfss")
    @yaml_route
    def api_filter_canonical_hfss():
        try:
            data = yaml_request(silent=True)
            if not isinstance(data, dict) or not {"geometry", "conductor_model"} <= set(data) or set(data) - {"geometry", "conductor_model", "sweep_points"}:
                raise ValueError("Provide geometry, conductor_model and optional sweep_points")
            return yamlify(prepare_design(build_filter_simir, data["geometry"], conductor_model=data["conductor_model"], sweep_points=data.get("sweep_points", 21)))
        except (ValueError, TypeError, KeyError) as exc:
            return yamlify({"success": False, "error": str(exc)[:1024]}), 422

    @app.get("/api/designs/native-s11/<job_id>")
    @yaml_route
    def api_design_native_s11(job_id):
        if read_owned_job is None:
            return yamlify({"success": False, "error": "Owned-job reader is not configured"}), 503
        owned = app.make_response(read_owned_job(job_id))
        if owned.status_code != 200:
            return owned
        try:
            return yamlify(native_s11_evidence(yaml_io.loads(owned.get_data()).get("result")))
        except (ValueError, TypeError, KeyError, OSError, UnicodeError) as exc:
            return yamlify({"success": False, "error": str(exc)[:1024]}), 422
