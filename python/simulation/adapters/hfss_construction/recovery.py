"""Plan and stage only unattempted work from a terminal failed native batch.

Importing performs no work. Completed, failed, interrupted and uncertain attempted
jobs remain in their original evidence roots. This is a create-only recovery
workpack, not a native retry, license checkout or timeout-policy change.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
from . import data_protocol
from pathlib import Path, PurePosixPath

from . import preparation
from .batch_worker import contained, no_reparse, read_data, sha, validate_inputs, retained_path


def _lines(path):
    if not path.exists():
        return []
    with path.open('rb') as stream:
        raw = stream.read(data_protocol.MAX_BYTES + 1)
    if len(raw) > data_protocol.MAX_BYTES:
        raise ValueError('Completion journal exceeds the native data byte limit')
    if raw and not raw.endswith(b"\n"):
        raise ValueError("Terminal completion journal has an uncommitted partial line")
    if path.suffix == '.yaml':
        if raw and not raw.endswith(b"...\n"):
            raise ValueError("Terminal completion journal has an uncommitted YAML document")
        # Only a column-zero marker commits a document; scalar lines can contain
        # the same text and must not be split or salvaged into separate records.
        documents, pending = [], []
        for line in raw.splitlines(keepends=True):
            pending.append(line)
            if line == b'...\n':
                documents.append(data_protocol.loads(b''.join(pending)))
                pending = []
        if pending:
            raise ValueError('Terminal completion journal has an uncommitted YAML document')
        return documents
    return [data_protocol.loads(line) for line in raw.splitlines() if line.strip()]


def _bound(path, expected):
    if not isinstance(expected, str) or len(expected) != 64 or sha(path) != expected:
        raise ValueError("Recovery source evidence changed: " + str(path))
    return read_data(path)


def plan_failed_worker(run_root, *, manifest_sha256, native_report_sha256, supervisor_report_sha256):
    """Read a closed failed worker, conservatively preserving every attempted job.

    Native journals and even an output directory mark an attempt. Because the
    production worker executes sequentially, all jobs through the greatest such
    index are excluded if an earlier receipt is missing. A caller must additionally
    verify exact owned processes have exited before admitting a future launch.
    """
    root = no_reparse(Path(run_root)).resolve(strict=True)
    runtime = contained(root, "runtime")
    manifest = _bound(contained(runtime, retained_path(runtime/"input-manifest.yaml").name), manifest_sha256)
    native = _bound(contained(root, retained_path(root/"native-report.yaml").name), native_report_sha256)
    supervisor = _bound(contained(root, retained_path(root/"supervisor-report.yaml").name), supervisor_report_sha256)
    if (native.get("phase") != "finished" or supervisor.get("status") != "finished"
            or native.get("status") not in {"supervisor_stopped", "stopped_after_error", "stopped_after_evidence_error"}):
        raise ValueError("Only a terminal failed/interrupted worker is recoverable here")
    if native.get("input_sha256") != manifest_sha256:
        raise ValueError("Native report is not bound to the frozen runtime manifest")
    files = manifest["files"]
    jobs_name = "jobs.yaml" if manifest.get("schema") == "metaclaw.hfss_bound_input_manifest/3.0" else "jobs.json"
    jobs_path = contained(runtime, jobs_name)
    jobs = _bound(jobs_path, files.get(jobs_name))
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Nonempty frozen job roster is required")
    positions = {job["source_identity"]: index for index, job in enumerate(jobs)}
    if len(positions) != len(jobs):
        raise ValueError("Duplicate identities in failed worker")
    attempted = {}
    def mark(identity, reason):
        if identity not in positions:
            raise ValueError("Attempt evidence references a different worker identity")
        attempted.setdefault(identity, []).append(reason)
    for item in native.get("jobs", []):
        mark(item["source_identity"], "native_report:" + item.get("status", "unknown"))
    current = native.get("current_job")
    if current:
        mark(current["source_identity"], "current_job:" + str(current.get("stage")))
        if current.get("index") != positions[current["source_identity"]] + 1:
            raise ValueError("Current-job index differs from the sequential frozen roster")
    journal_path = root / ("completion.yaml" if jobs_name == "jobs.yaml" else "completion.jsonl")
    committed = _lines(journal_path)
    for item in committed:
        mark(item["source_identity"], "completion_journal:" + item.get("status", "unknown"))
    for job in jobs:
        output = contained(root, job["output"], must_exist=False)
        if output.parent.exists():
            mark(job["source_identity"], "output_directory_exists")
        source = contained(runtime, job["input"])
        if files.get(job["input"]) != job["sha256"]:
            raise ValueError("Frozen job input lacks the manifest hash")
    greatest = max((positions[identity] for identity in attempted), default=-1)
    for job in jobs[:greatest + 1]:
        if job["source_identity"] not in attempted:
            mark(job["source_identity"], "conservative_sequential_prefix_receipt_missing")
    pending = [copy.deepcopy(job) for job in jobs if job["source_identity"] not in attempted]
    selected_files = {}
    for job in pending:
        parent = PurePosixPath(job["input"]).parent.as_posix() + "/"
        for relative, digest in files.items():
            if relative.startswith(parent):
                path = contained(runtime, relative)
                selected_files[relative] = {"source_path": str(path), "relative_path": relative,
                                            "sha256": digest, "size": path.stat().st_size}
    # Nothing is inferred about unused bytes or timeout subjects: both stay bound
    # in the old runtime and diagnostics, outside the automatic recovery set.
    return {"schema": "metaclaw.hfss-unattempted-recovery-plan/1", "source_run_root": str(root),
            "source_runtime_root": str(runtime), "manifest_sha256": manifest_sha256,
            "native_report_sha256": native_report_sha256, "supervisor_report_sha256": supervisor_report_sha256,
            "completion_journal_sha256": sha(journal_path) if journal_path.exists() else None,
            "original_job_count": len(jobs), "attempted_job_count": len(attempted), "job_count": len(pending),
            "excluded_attempts": [{"source_identity": job["source_identity"], "input_sha256": job["sha256"],
                                   "reasons": attempted[job["source_identity"]]} for job in jobs if job["source_identity"] in attempted],
            "jobs": pending, "input_files": list(selected_files.values()),
            "failure": {"reason": supervisor.get("reason"), "interrupted_phase": native.get("interrupted_phase"),
                        "limits": supervisor.get("limits"), "cleanup": supervisor.get("cleanup"), "lease": native.get("lease")},
            "native_launch_performed": False, "attempted_jobs_automatically_retried": False,
            "deadline_policy_changed": False, "requires_exact_process_exit_check_before_launch": True}


def _write_new(path, value):
    from .batch_bootstrap import publish_yaml
    publish_yaml(path, value)


def stage_workpack(plan, destination_root):
    """Copy exact old inputs/runtime into a fresh root; rebuild only path bindings.

    The previous authored helper is imported only for its pure path-budget check.
    No Desktop API, license helper, native worker or source-package code is run.
    """
    if plan.get("schema") != "metaclaw.hfss-unattempted-recovery-plan/1" or not plan.get("jobs"):
        raise ValueError("A nonempty unattempted recovery plan is required")
    root = no_reparse(Path(destination_root))
    if not root.is_absolute() or root.exists():
        raise ValueError("Recovery root must be an explicit new absolute path")
    source = Path(plan["source_runtime_root"])
    if root.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(root.resolve()):
        raise ValueError("Recovery and original roots must not overlap")
    fresh = plan_failed_worker(plan["source_run_root"], manifest_sha256=plan["manifest_sha256"],
                               native_report_sha256=plan["native_report_sha256"], supervisor_report_sha256=plan["supervisor_report_sha256"])
    if fresh != plan:
        raise ValueError("Recovery eligibility changed before copying")
    previous_path = retained_path(source / "input-manifest.yaml")
    previous = read_data(previous_path)
    if previous.get("schema") != "metaclaw.hfss_bound_input_manifest/3.0" or previous.get("encoding") != data_protocol.ENCODING:
        raise ValueError("Retained original snapshots permit reconciliation only, not replay or restaging their executable runtime")
    selected = {row["relative_path"]: row for row in plan["input_files"]}
    for relative, digest in previous["files"].items():
        if relative.startswith("inputs/") or relative in {"jobs.yaml", "path-budget-report.yaml"}:
            continue
        path = contained(source, relative)
        selected[relative] = {"source_path": str(path), "relative_path": relative,
                              "sha256": digest, "size": path.stat().st_size}
    receipt = preparation.stage_files(selected.values(), source_root=source, staging_root=root / "runtime")
    runtime = root / "runtime"
    _write_new(runtime / "jobs.yaml", plan["jobs"])
    _write_new(root / "recovery-plan.yaml", plan)
    _write_new(root / "staging-receipt.yaml", receipt)
    helper_name = previous.get("helper", "current-production-runner.py")
    helper_path = contained(runtime, helper_name)
    if sha(helper_path) != previous["files"][helper_name]:
        raise ValueError("Path-budget helper copy differs")
    spec = importlib.util.spec_from_file_location("bound_recovery_path_budget", helper_path)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    budgets = [{"output": job["output"], "design_name": "Model",
                "path_budget": helper.require_windows_result_path_budget(root / job["output"], "Model")}
               for job in plan["jobs"]]
    _write_new(runtime / "path-budget-report.yaml", {"schema": "metaclaw.hfss-worker-path-budgets/1",
                                                    "helper_sha256": sha(helper_path), "jobs": budgets})
    manifest = copy.deepcopy(previous)
    manifest["files"] = {relative: sha(runtime / relative) for relative in selected}
    for relative in ("jobs.yaml", "path-budget-report.yaml"):
        manifest["files"][relative] = sha(runtime / relative)
    _write_new(runtime / "input-manifest.yaml", manifest)
    config = validate_inputs(root)
    result = {"schema": "metaclaw.hfss-unattempted-recovery-stage/1", "run_root": str(root),
              "source_run_root": plan["source_run_root"], "job_count": len(config["jobs"]),
              "source_identities": [job["source_identity"] for job in config["jobs"]],
              "manifest_sha256": sha(config["manifest_path"]), "entrypoint_sha256": config["entrypoint_sha256"],
              "source_manifest_sha256": plan["manifest_sha256"], "staging": receipt,
              "excluded_attempts": plan["excluded_attempts"], "native_launch_performed": False,
              "deadline_policy_changed": False, "attempted_jobs_automatically_retried": False}
    _write_new(root / "recovery-stage.yaml", result)
    return result
