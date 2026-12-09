#!/usr/bin/env python3
"""HARP handover gate status verifier.

Derives docs/harp/STATUS.json from machine-written artifacts in
tmp/harp/handover/artifacts/ and docs/harp/contracts/GATE_REQUIREMENTS.json.
Conforms to docs/harp/contracts/STATUS.schema.json.

Standard library only: json, pathlib, subprocess, datetime, argparse, re, sys, copy.
No third-party dependencies.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_GATES = {
    "G-AUDIT",
    "G-OPERATOR",
    "G-GEOM",
    "G-CPU",
    "G-PORT",
    "G-DUAL",
    "G-RF",
    "G-CUDA",
    "G-CACHE",
    "G-INCR",
    "G-XCHECK",
    "G-DESIGN",
    "G-HYBRID",
    "R0",
    "R1",
    "R2",
    "R3",
    "R4",
    "R5",
    "R6",
    "R7",
}

ALLOWED_TOP_KEYS = {
    "schema",
    "gate",
    "created_at",
    "git_sha",
    "git_dirty",
    "command",
    "environment",
    "wall_seconds",
    "peak_host_bytes",
    "peak_device_bytes",
    "checks",
    "blocked_reason",
}

REQUIRED_TOP_KEYS = {
    "schema",
    "gate",
    "created_at",
    "git_sha",
    "git_dirty",
    "command",
    "environment",
    "checks",
}

ALLOWED_CHECK_KEYS = {
    "id",
    "status",
    "value",
    "threshold",
    "comparator",
    "units",
    "detail",
    "series",
    "raw",
    "covered_by_existing",
}

REQUIRED_CHECK_KEYS = {"id", "status", "detail"}

ALLOWED_CHECK_STATUSES = {"pass", "fail", "blocked", "not_run"}
ALLOWED_COMPARATORS = {"<=", ">=", "==", "<", ">", "bool", "n/a"}
CHECK_ID_PATTERN = re.compile(r"^[a-z0-9_.-]+$")

REQUIRED_ENV_KEYS = {"python", "platform", "device", "precision"}
ALLOWED_ENV_KEYS = {
    "python",
    "numpy",
    "scipy",
    "platform",
    "device",
    "precision",
    "gpu",
    "driver",
}

REQUIRED_REVIEW_KEYS = {
    "schema",
    "gate",
    "artifact",
    "verdict",
    "reviewed_at",
    "reviewer",
    "reason",
}

ALLOWED_REVIEW_KEYS = {
    "schema",
    "gate",
    "artifact",
    "verdict",
    "reviewed_at",
    "reviewer",
    "rerun",
    "reason",
}

ALLOWED_VERDICTS = {"accepted", "rejected"}


def validate_review(
    data: Any, contributing_artifact_paths: set[str], repo_root: Path = REPO_ROOT
) -> tuple[bool, str]:
    """Validate review file according to metahz.harp-gate-review/1."""
    if not isinstance(data, dict):
        return False, "review root must be a JSON object"

    missing = REQUIRED_REVIEW_KEYS - data.keys()
    if missing:
        return False, f"missing required review keys: {sorted(missing)}"

    extra = data.keys() - ALLOWED_REVIEW_KEYS
    if extra:
        return False, f"unexpected review keys: {sorted(extra)}"

    if data.get("schema") != "metahz.harp-gate-review/1":
        return False, f"schema must be 'metahz.harp-gate-review/1', got {data.get('schema')!r}"

    if data.get("gate") not in ALLOWED_GATES:
        return False, f"gate '{data.get('gate')}' is not a recognized gate enum"

    if data.get("verdict") not in ALLOWED_VERDICTS:
        return False, f"verdict must be 'accepted' or 'rejected', got {data.get('verdict')!r}"

    reviewed_at = data.get("reviewed_at")
    if not isinstance(reviewed_at, str):
        return False, "reviewed_at must be a string"
    try:
        dt = datetime.fromisoformat(reviewed_at)
        if dt.tzinfo is None:
            return False, "reviewed_at must include explicit timezone offset"
    except Exception as exc:
        return False, f"reviewed_at is not valid ISO 8601 with offset: {exc}"

    art = data.get("artifact")
    if not isinstance(art, str):
        return False, "artifact must be a string"
    norm_art = art.replace("\\", "/")
    if norm_art not in contributing_artifact_paths:
        return False, f"artifact '{art}' does not match any contributing artifact path"
    # Contributing artifacts have already been validated against their gate folder.
    if Path(norm_art).parent.name != data["gate"]:
        return False, f"review gate '{data['gate']}' does not match artifact gate folder"

    if not isinstance(data.get("reviewer"), str):
        return False, "reviewer must be a string"

    if not isinstance(data.get("reason"), str):
        return False, "reason must be a string"

    if "rerun" in data and data["rerun"] is not None and not isinstance(data["rerun"], str):
        return False, "rerun must be string or null"

    return True, ""


def _contains_nonfinite(data: Any) -> bool:
    if isinstance(data, float):
        return not math.isfinite(data)
    if isinstance(data, dict):
        return any(_contains_nonfinite(value) for value in data.values())
    if isinstance(data, list):
        return any(_contains_nonfinite(value) for value in data)
    return False


def _finite_number(value: Any) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool)) or (
        isinstance(value, float) and math.isfinite(value)
    )


def validate_artifact(data: Any, expected_gate: str | None = None) -> tuple[bool, str]:
    """Validate raw artifact against GATE_ARTIFACT.schema.json constraints."""
    if not isinstance(data, dict):
        return False, "artifact root must be a JSON object"
    if _contains_nonfinite(data):
        return False, "artifact contains a non-finite number"

    missing_top = REQUIRED_TOP_KEYS - data.keys()
    if missing_top:
        return False, f"missing required top-level keys: {sorted(missing_top)}"

    extra_top = data.keys() - ALLOWED_TOP_KEYS
    if extra_top:
        return False, f"unexpected top-level keys: {sorted(extra_top)}"

    if data.get("schema") != "metahz.harp-gate-artifact/1":
        return False, f"schema must be 'metahz.harp-gate-artifact/1', got {data.get('schema')!r}"

    gate = data.get("gate")
    if gate not in ALLOWED_GATES:
        return False, f"gate '{gate}' is not a recognized gate enum"
    if expected_gate and gate != expected_gate:
        return False, f"gate '{gate}' does not match expected gate folder '{expected_gate}'"

    created_at = data.get("created_at")
    if not isinstance(created_at, str):
        return False, "created_at must be a string"
    try:
        dt = datetime.fromisoformat(created_at)
        if dt.tzinfo is None:
            return False, "created_at must include explicit timezone offset"
    except Exception as exc:
        return False, f"created_at is not valid ISO 8601 with offset: {exc}"

    if not isinstance(data.get("git_sha"), str):
        return False, "git_sha must be a string"

    if not isinstance(data.get("git_dirty"), bool):
        return False, "git_dirty must be a boolean"

    if not isinstance(data.get("command"), str):
        return False, "command must be a string"

    env = data.get("environment")
    if not isinstance(env, dict):
        return False, "environment must be an object"
    missing_env = REQUIRED_ENV_KEYS - env.keys()
    if missing_env:
        return False, f"missing required environment keys: {sorted(missing_env)}"
    for k in REQUIRED_ENV_KEYS:
        if not isinstance(env[k], str):
            return False, f"environment.{k} must be a string"
    for opt_str in ("numpy", "scipy"):
        if opt_str in env and not isinstance(env[opt_str], str):
            return False, f"environment.{opt_str} must be a string"
    for opt_null_str in ("gpu", "driver"):
        if opt_null_str in env and env[opt_null_str] is not None and not isinstance(env[opt_null_str], str):
            return False, f"environment.{opt_null_str} must be string or null"

    if "wall_seconds" in data:
        ws = data["wall_seconds"]
        if isinstance(ws, bool) or not isinstance(ws, (int, float)):
            return False, "wall_seconds must be a number"

    for byte_field in ("peak_host_bytes", "peak_device_bytes"):
        if byte_field in data:
            val = data[byte_field]
            if val is not None and (isinstance(val, bool) or not isinstance(val, int)):
                return False, f"{byte_field} must be integer or null"

    if "blocked_reason" in data:
        br = data["blocked_reason"]
        if br is not None and not isinstance(br, str):
            return False, "blocked_reason must be string or null"

    checks = data.get("checks")
    if not isinstance(checks, list) or len(checks) < 1:
        return False, "checks must be a non-empty array"

    seen_check_ids: set[str] = set()
    for i, chk in enumerate(checks):
        if not isinstance(chk, dict):
            return False, f"checks[{i}] must be an object"
        missing_chk = REQUIRED_CHECK_KEYS - chk.keys()
        if missing_chk:
            return False, f"checks[{i}] missing required keys: {sorted(missing_chk)}"
        extra_chk = chk.keys() - ALLOWED_CHECK_KEYS
        if extra_chk:
            return False, f"checks[{i}] unexpected keys: {sorted(extra_chk)}"

        cid = chk.get("id")
        if not isinstance(cid, str) or not CHECK_ID_PATTERN.match(cid):
            return False, f"checks[{i}].id {cid!r} invalid pattern"
        if cid in seen_check_ids:
            return False, f"duplicate check id '{cid}'"
        seen_check_ids.add(cid)

        cstat = chk.get("status")
        if cstat not in ALLOWED_CHECK_STATUSES:
            return False, f"checks[{i}].status {cstat!r} invalid enum"

        if not isinstance(chk.get("detail"), str):
            return False, f"checks[{i}].detail must be a string"

        if "comparator" in chk and chk["comparator"] not in ALLOWED_COMPARATORS:
            return False, f"checks[{i}].comparator {chk['comparator']!r} invalid enum"

        if "units" in chk and not isinstance(chk["units"], str):
            return False, f"checks[{i}].units must be a string"

        if "value" in chk:
            v = chk["value"]
            if v is not None and not isinstance(v, (int, float, bool, str)):
                return False, f"checks[{i}].value invalid type"

        if "threshold" in chk:
            t = chk["threshold"]
            if t is not None and not isinstance(t, (int, float, bool, str)):
                return False, f"checks[{i}].threshold invalid type"

        if "series" in chk and not isinstance(chk["series"], list):
            return False, f"checks[{i}].series must be an array"

        for list_str in ("raw", "covered_by_existing"):
            if list_str in chk:
                lst = chk[list_str]
                if not isinstance(lst, list) or not all(isinstance(x, str) for x in lst):
                    return False, f"checks[{i}].{list_str} must be an array of strings"

    return True, ""


def _inconsistent(status: str, primary_pass: bool, check: dict[str, Any]) -> bool:
    """A recorded status that contradicts its own primary comparison.

    A fail whose primary comparison holds is consistent when the check records
    a failed secondary condition (handover_artifacts.check writes
    'conditions: ...=FAILED' into detail); otherwise it is flagged.
    """
    if status == "pass":
        return not primary_pass
    if status == "fail" and primary_pass:
        return "=FAILED" not in str(check.get("detail", ""))
    return False


def get_git_sha(repo_root: Path = REPO_ROOT) -> str:
    """Read current git rev-parse HEAD."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def get_timestamp_utc() -> str:
    """Return real clock ISO 8601 with milliseconds and explicit Z."""
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _normalize_path(p: Path, repo_root: Path = REPO_ROOT) -> str:
    """Format path relative to repo_root using forward slashes."""
    try:
        return p.resolve().relative_to(repo_root.resolve()).as_posix()
    except (ValueError, RuntimeError):
        return p.as_posix()


def generate_status(
    root: Path | str = "tmp/harp/handover/artifacts",
    requirements_path: Path | str = "docs/harp/contracts/GATE_REQUIREMENTS.json",
    reviews_path: Path | str | None = "docs/harp/reviews",
    repo_root: Path = REPO_ROOT,
    current_head: str | None = None,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Derive status document from requirements, valid artifacts, and coordinator reviews."""
    root_path = Path(root)
    if not root_path.is_absolute():
        root_path = (repo_root / root_path).resolve()

    req_path = Path(requirements_path)
    if not req_path.is_absolute():
        req_path = (repo_root / req_path).resolve()

    if not req_path.exists():
        raise FileNotFoundError(f"Requirements file not found: {req_path}")

    req_data = json.loads(req_path.read_text(encoding="utf-8"))
    gate_defs = req_data.get("gates", {})
    gate_order = req_data.get("order", [])
    gate_optional = req_data.get("optional", [])
    rfic_order = req_data.get("rfic_order", [])
    prereq_map = req_data.get("prerequisites", {})

    all_gates: list[str] = list(gate_order)
    for opt in gate_optional:
        if opt not in all_gates:
            all_gates.append(opt)
    for rfic in rfic_order:
        if rfic not in all_gates:
            all_gates.append(rfic)

    if current_head is None:
        current_head = get_git_sha(repo_root)

    if timestamp_utc is None:
        timestamp_utc = get_timestamp_utc()

    invalid_artifacts: list[dict[str, str]] = []
    intermediate_gates: dict[str, Any] = {}
    all_contributing_artifacts: dict[str, dict[str, Any]] = {}

    # Pass 1: derive check status and identify contributing artifacts
    for gate_name in all_gates:
        gate_def = gate_defs.get(gate_name, {})
        is_defined = gate_def.get("defined", True) and len(gate_def.get("required_checks", [])) > 0
        req_checks: list[str] = gate_def.get("required_checks", [])

        gate_notes: list[str] = []
        gate_evidence: set[str] = set()
        gate_checks_map: dict[str, Any] = {}
        contributing_artifacts: dict[str, dict[str, Any]] = {}

        if not is_defined:
            gate_status = "not_run"
            gate_notes.append("requirements not yet defined")
        else:
            gate_dir = root_path / gate_name
            valid_artifacts: list[dict[str, Any]] = []

            if gate_dir.exists() and gate_dir.is_dir():
                for artifact_file in sorted(gate_dir.glob("*.json")):
                    rel_path = _normalize_path(artifact_file, repo_root)
                    try:
                        raw_data = json.loads(artifact_file.read_text(encoding="utf-8"))
                    except Exception as err:
                        invalid_artifacts.append({"path": rel_path, "reason": f"invalid JSON: {err}"})
                        gate_notes.append(f"invalid artifact ignored: {rel_path} (invalid JSON: {err})")
                        continue

                    ok, reason = validate_artifact(raw_data, expected_gate=gate_name)
                    if not ok:
                        invalid_artifacts.append({"path": rel_path, "reason": reason})
                        gate_notes.append(f"invalid artifact ignored: {rel_path} ({reason})")
                        continue

                    created_dt = datetime.fromisoformat(raw_data["created_at"])
                    valid_artifacts.append({
                        "path": rel_path,
                        "created_dt": created_dt,
                        "git_sha": raw_data["git_sha"],
                        "git_dirty": raw_data["git_dirty"],
                        "data": raw_data,
                    })

            if not valid_artifacts:
                gate_status = "not_run"
                gate_notes.append("no artifacts found")
            else:
                selected_checks: dict[str, dict[str, Any]] = {}
                for cid in req_checks:
                    candidates: list[tuple[datetime, str, dict[str, Any], dict[str, Any]]] = []
                    for art in valid_artifacts:
                        for chk in art["data"].get("checks", []):
                            if chk.get("id") == cid:
                                candidates.append((art["created_dt"], art["path"], art, chk))
                                break

                    if not candidates:
                        selected_checks[cid] = {
                            "status": "missing",
                            "value": None,
                            "threshold": None,
                            "artifact": None,
                            "detail": "check missing from all valid artifacts",
                            "raw": [],
                        }
                    else:
                        candidates.sort(key=lambda c: (c[0], c[1]))
                        _, art_path, art_info, best_chk = candidates[-1]

                        eff_status = best_chk["status"]
                        val = best_chk.get("value")
                        thresh = best_chk.get("threshold")
                        cmp_op = best_chk.get("comparator")

                        # Self-consistency check:
                        # Arithmetic comparisons require finite numeric value/threshold,
                        # or comparator == 'bool', recompute comparison.
                        # If artifact says pass but comparison fails, or says fail but passes:
                        # treat check as fail, never upgrade status.
                        if cmp_op == "bool":
                            computed_pass = (val is True)
                            if _inconsistent(eff_status, computed_pass, best_chk):
                                eff_status = "fail"
                                gate_notes.append(f"inconsistent status for {cid}: value {val} bool is {computed_pass}")
                        elif cmp_op in ("<=", ">=", "==", "<", ">") and eff_status in ("blocked", "not_run"):
                            # An unexecuted check has no measurement to compare and never
                            # claims a pass; it keeps its status (it cannot upgrade a gate).
                            pass
                        elif cmp_op in ("<=", ">=", "==", "<", ">"):
                            if not (_finite_number(val) and _finite_number(thresh)):
                                eff_status = "fail"
                                gate_notes.append(f"malformed comparison for {cid}")
                            else:
                                if cmp_op == "<=":
                                    computed_pass = (val <= thresh)
                                elif cmp_op == ">=":
                                    computed_pass = (val >= thresh)
                                elif cmp_op == "==":
                                    computed_pass = (val == thresh)
                                elif cmp_op == "<":
                                    computed_pass = (val < thresh)
                                elif cmp_op == ">":
                                    computed_pass = (val > thresh)
                                else:
                                    computed_pass = True

                                if _inconsistent(eff_status, computed_pass, best_chk):
                                    eff_status = "fail"
                                    gate_notes.append(
                                        f"inconsistent status for {cid}: value {val} {cmp_op} {thresh} is {computed_pass}"
                                    )

                        selected_checks[cid] = {
                            "status": eff_status,
                            "value": val,
                            "threshold": thresh,
                            "artifact": art_path,
                            "detail": best_chk.get("detail", ""),
                            "raw": best_chk.get("raw", []),
                        }
                        contributing_artifacts[art_path] = art_info
                        gate_evidence.add(art_path)
                        for raw_path in best_chk.get("raw", []):
                            gate_evidence.add(_normalize_path(repo_root / raw_path, repo_root))

                check_statuses = [info["status"] for info in selected_checks.values()]
                if any(s == "fail" for s in check_statuses):
                    gate_status = "fail"
                elif any(s == "blocked" for s in check_statuses):
                    gate_status = "blocked"
                elif any(s in ("not_run", "missing") for s in check_statuses):
                    gate_status = "not_run"
                    missing_ids = [cid for cid, info in selected_checks.items() if info["status"] in ("missing", "not_run")]
                    gate_notes.append(f"missing or unrun required checks: {', '.join(missing_ids)}")
                elif all(s == "pass" for s in check_statuses):
                    gate_status = "pass"
                else:
                    gate_status = "not_run"

                for art_path, art_info in sorted(contributing_artifacts.items()):
                    art_sha = art_info.get("git_sha", "")
                    if current_head != "unknown" and art_sha and art_sha != current_head:
                        gate_notes.append(f"stale: artifact {art_path} git_sha {art_sha[:8]} != HEAD {current_head[:8]}")
                    if art_info.get("git_dirty") is True:
                        gate_notes.append(f"stale: artifact {art_path} git_dirty is true")

                gate_checks_map = {
                    cid: {
                        "status": info["status"],
                        "value": info["value"],
                        "threshold": info["threshold"],
                        "artifact": info["artifact"],
                        "detail": info["detail"],
                    }
                    for cid, info in selected_checks.items()
                }

        all_contributing_artifacts.update(contributing_artifacts)
        intermediate_gates[gate_name] = {
            "is_defined": is_defined,
            "raw_status": gate_status,
            "notes": gate_notes,
            "evidence": gate_evidence,
            "checks_map": gate_checks_map,
            "contributing_artifacts": contributing_artifacts,
        }

    # Pass 2: load and validate coordinator reviews
    invalid_reviews: list[dict[str, str]] = []
    valid_reviews_by_artifact: dict[str, dict[str, Any]] = {}

    if reviews_path is not None:
        rev_dir = Path(reviews_path)
        if not rev_dir.is_absolute():
            rev_dir = (repo_root / rev_dir).resolve()

        if rev_dir.exists() and rev_dir.is_dir():
            for rev_file in sorted(rev_dir.glob("*.json")):
                rel_path = _normalize_path(rev_file, repo_root)
                try:
                    raw_rev = json.loads(rev_file.read_text(encoding="utf-8"))
                except Exception as err:
                    invalid_reviews.append({"path": rel_path, "reason": f"invalid JSON: {err}"})
                    continue

                ok, reason = validate_review(raw_rev, set(all_contributing_artifacts), repo_root=repo_root)
                if not ok:
                    invalid_reviews.append({"path": rel_path, "reason": reason})
                    continue

                art_key = raw_rev["artifact"].replace("\\", "/")
                if raw_rev["gate"] != all_contributing_artifacts[art_key]["data"]["gate"]:
                    invalid_reviews.append({"path": rel_path, "reason": "review gate does not match artifact gate"})
                    continue
                rev_dt = datetime.fromisoformat(raw_rev["reviewed_at"])
                if (
                    art_key not in valid_reviews_by_artifact
                    or rev_dt > valid_reviews_by_artifact[art_key]["reviewed_dt"]
                ):
                    valid_reviews_by_artifact[art_key] = {
                        "data": raw_rev,
                        "reviewed_dt": rev_dt,
                        "verdict": raw_rev["verdict"],
                        "reviewed_at": raw_rev["reviewed_at"],
                        "reason": raw_rev.get("reason", ""),
                        "path": rel_path,
                    }

    # Pass 3: apply coordinator review gating and prerequisite ordering
    gates_output: dict[str, Any] = {}
    computed_statuses: dict[str, str] = {}

    for gate_name in all_gates:
        gdata = intermediate_gates[gate_name]
        gate_status = gdata["raw_status"]
        gate_notes = list(gdata["notes"])
        gate_reviews: list[dict[str, Any]] = []

        if reviews_path is not None and gdata["contributing_artifacts"]:
            contributing_art_paths = sorted(gdata["contributing_artifacts"].keys())
            rejected_reviews: list[tuple[str, str]] = []
            unreviewed_artifacts: list[str] = []

            for art_path in contributing_art_paths:
                if art_path in valid_reviews_by_artifact:
                    r_info = valid_reviews_by_artifact[art_path]
                    if r_info["reviewed_dt"] < gdata["contributing_artifacts"][art_path]["created_dt"]:
                        gate_notes.append(f"review predates artifact {art_path}")
                        unreviewed_artifacts.append(art_path)
                        continue
                    gate_reviews.append({
                        "artifact": art_path,
                        "verdict": r_info["verdict"],
                        "reviewed_at": r_info["reviewed_at"],
                    })
                    if r_info["verdict"] == "rejected":
                        rejected_reviews.append((art_path, r_info["reason"]))
                else:
                    unreviewed_artifacts.append(art_path)

            if rejected_reviews:
                for art_path, r_reason in rejected_reviews:
                    gate_notes.append(f"coordinator rejected {art_path}: {r_reason}")
                if gate_status == "pass":
                    gate_status = "fail"
            elif unreviewed_artifacts:
                gate_notes.append(f"awaiting coordinator review: {', '.join(unreviewed_artifacts)}")
                if gate_status == "pass":
                    gate_status = "not_run"

        # Prerequisite ordering: check earlier gates from order lists and explicit prerequisites map
        prereqs: list[str] = []
        if gate_name in gate_order:
            idx = gate_order.index(gate_name)
            for g in gate_order[:idx]:
                if g not in prereqs:
                    prereqs.append(g)
        elif gate_name in rfic_order and gate_name not in prereq_map:
            # R-series dependencies form a graph (chapter 21: R3 HB and R4 PSS both
            # follow R1); an explicit map entry replaces the sequential default.
            idx = rfic_order.index(gate_name)
            for g in rfic_order[:idx]:
                if g not in prereqs:
                    prereqs.append(g)
        elif gate_name in gate_optional:
            for g in gate_order:
                if g not in prereqs:
                    prereqs.append(g)

        for p in prereq_map.get(gate_name, []):
            if p not in prereqs and p != gate_name:
                prereqs.append(p)

        for p in prereqs:
            if computed_statuses.get(p) != "pass":
                gate_notes.append(f"prerequisite {p} not pass")

        computed_statuses[gate_name] = gate_status

        gate_doc: dict[str, Any] = {
            "status": gate_status,
            "evidence": sorted(gdata["evidence"]),
            "notes": "; ".join(gate_notes),
            "reviews": gate_reviews,
        }
        if gdata["checks_map"]:
            gate_doc["checks"] = gdata["checks_map"]

        gates_output[gate_name] = gate_doc

    rfic_gates_output: dict[str, Any] = {
        g: gates_output[g] for g in rfic_order if g in gates_output
    }

    result_doc: dict[str, Any] = {
        "backend": "harp_v1",
        "git_sha": current_head,
        "timestamp_utc": timestamp_utc,
        "generated_by": "scripts/harp_handover_status.py",
        "requirements": req_data.get("schema", "metahz.harp-gate-requirements/1"),
        "invalid_artifacts": invalid_artifacts,
        "invalid_reviews": invalid_reviews,
        "gates": gates_output,
    }
    if rfic_gates_output:
        result_doc["rfic_gates"] = rfic_gates_output

    return result_doc


def compare_status_docs(existing: dict[str, Any], generated: dict[str, Any]) -> tuple[bool, str]:
    """Compare existing vs generated status.

    Ignores timestamp_utc, the HEAD sha and the informational 'stale: ...' note
    segments, which necessarily change when STATUS.json itself is committed.
    Statuses, checks, evidence, reviews and all other notes must match.
    """
    def normalize(doc: dict[str, Any]) -> dict[str, Any]:
        doc = copy.deepcopy(doc)
        doc.pop("timestamp_utc", None)
        doc.pop("git_sha", None)
        for section in ("gates", "rfic_gates"):
            for gate in doc.get(section, {}).values():
                if isinstance(gate, dict) and isinstance(gate.get("notes"), str):
                    gate["notes"] = "; ".join(p for p in gate["notes"].split("; ") if not p.startswith("stale:"))
        return doc

    e, g = normalize(existing), normalize(generated)
    if e == g:
        return True, ""

    diffs: list[str] = []
    all_keys = sorted(set(e.keys()) | set(g.keys()))
    for k in all_keys:
        if k not in e:
            diffs.append(f"Key '{k}' missing from existing status file")
        elif k not in g:
            diffs.append(f"Key '{k}' unexpected in existing status file")
        elif k in ("gates", "rfic_gates"):
            eg = e.get(k, {})
            gg = g.get(k, {})
            for gk in sorted(set(eg.keys()) | set(gg.keys())):
                if gk not in eg:
                    diffs.append(f"{k}['{gk}'] missing from existing status")
                elif gk not in gg:
                    diffs.append(f"{k}['{gk}'] unexpected in existing status")
                elif eg[gk] != gg[gk]:
                    diffs.append(
                        f"{k}['{gk}'] mismatch:\n  Existing:  {eg[gk]}\n  Generated: {gg[gk]}"
                    )
        elif e[k] != g[k]:
            diffs.append(f"Field '{k}' mismatch: existing={e[k]!r} != generated={g[k]!r}")

    return False, "\n".join(diffs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify HARP handover gate status and generate docs/harp/STATUS.json"
    )
    parser.add_argument(
        "--root",
        default="tmp/harp/handover/artifacts",
        help="Path to artifacts root directory (default: tmp/harp/handover/artifacts)",
    )
    parser.add_argument(
        "--requirements",
        default="docs/harp/contracts/GATE_REQUIREMENTS.json",
        help="Path to gate requirements JSON (default: docs/harp/contracts/GATE_REQUIREMENTS.json)",
    )
    parser.add_argument(
        "--reviews",
        default="docs/harp/reviews",
        help="Path to coordinator reviews directory (default: docs/harp/reviews)",
    )
    parser.add_argument(
        "--write",
        nargs="?",
        const="docs/harp/STATUS.json",
        default=None,
        help="Write STATUS.json to specified path (default if flag given: docs/harp/STATUS.json)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing STATUS.json matches in-memory derivation (exits 1 on mismatch)",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Path to repository root (defaults to parent of scripts/)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT
    target_path = Path(args.write if args.write else "docs/harp/STATUS.json")
    if not target_path.is_absolute():
        target_path = (repo_root / target_path).resolve()

    status_doc = generate_status(
        root=args.root,
        requirements_path=args.requirements,
        reviews_path=args.reviews,
        repo_root=repo_root,
    )

    if args.check:
        if not target_path.exists():
            sys.stderr.write(f"Check failed: {target_path} does not exist\n")
            return 1
        try:
            existing_doc = json.loads(target_path.read_text(encoding="utf-8"))
        except Exception as exc:
            sys.stderr.write(f"Check failed: {target_path} could not be parsed: {exc}\n")
            return 1

        matches, explanation = compare_status_docs(existing_doc, status_doc)
        if not matches:
            sys.stderr.write("Check failed: status file does not match current evaluation:\n")
            sys.stderr.write(f"{explanation}\n")
            return 1
        print(f"Check passed: {target_path} is up to date.")
        return 0

    if args.write:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(status_doc, indent=2) + "\n"
        target_path.write_text(content, encoding="utf-8")
        print(f"Wrote gate status to {target_path}")
    else:
        print(json.dumps(status_doc, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
