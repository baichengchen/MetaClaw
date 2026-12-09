"""Explicit forced-closure admission for completed generated projects only.

This is separate from clean batch completion. It never edits original reports,
sets release=True, starts/attaches to Desktop, solves, or retries attempted jobs.
The closure receipt is a first file/process snapshot; admission rechecks those
exact bytes and identities before copying and again before index publication.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

from . import generated_cohort as g, data_protocol
from .parallel import canonical_hash
from .recovery import _bound, plan_failed_worker


SCHEMA = "metaclaw.generated-failed-prefix-closure/1"


def source_binding_identity(source, build, *, allow_original=False):
    if (build.get("schema") == "metaclaw.construction-build-only/2.0"
            and build.get("encoding") == data_protocol.ENCODING
            and build.get("source_simir_binding_encoding") == data_protocol.ENCODING):
        return data_protocol.canonical_sha256(source)
    if (allow_original and build.get("schema") == "metaclaw.construction-build-only/1.0"
            and "encoding" not in build and "source_simir_binding_encoding" not in build):
        # Exact original preimage is verification-only under an original manifest.
        return hashlib.sha256(json.dumps(source, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    raise ValueError("Construction source binding generation differs")


def _identity(value):
    if (not isinstance(value, dict) or type(value.get("pid")) is not int or value["pid"] <= 0
            or type(value.get("created")) not in (float, int) or not math.isfinite(value["created"]) or value["created"] <= 0
            or not isinstance(value.get("exe"), str) or not Path(value["exe"]).is_absolute()):
        raise ValueError("Exact PID, creation time and absolute executable identity required")
    return {key: value[key] for key in ("pid", "created", "exe")}


def _process_absent(identity):
    """Read-only exact identity check; PID reuse never targets the new process."""
    import psutil
    identity = _identity(identity)
    try:
        process = psutil.Process(identity["pid"])
        if process.create_time() != identity["created"]:
            return {**identity, "exact_original_exited": True, "pid_reused": True}
        # Even an unexpected executable for the exact creation time fails closed.
        raise ValueError("An exact owned failed-worker process is still alive")
    except psutil.NoSuchProcess:
        return {**identity, "exact_original_exited": True, "pid_reused": False}


def _owner(run, manifest_sha256, coordinator, plan_sha256):
    coordinator = g.no_reparse(coordinator).resolve(strict=True)
    plan = _bound(g.contained(coordinator, g.retained_path(coordinator/"parallel-plan.yaml").name), plan_sha256)
    state = g.read_data(g.contained(coordinator, g.retained_path(coordinator/"parallel-state.yaml").name))
    from .batch_legacy import parallel_plan_identity
    canonical_plan_sha256 = (parallel_plan_identity(plan) if plan.get("schema") == "metaclaw.hfss-parallel-plan/1" else canonical_hash(plan))
    if state.get("plan_sha256") != canonical_plan_sha256:
        raise ValueError("Coordinator state is not bound to its immutable plan")
    def select(rows):
        found = [row for row in rows if Path(row["run_root"]).resolve() == run]
        if len(found) != 1 or found[0].get("manifest_sha256") != manifest_sha256:
            raise ValueError("Failed worker ownership is missing or ambiguous")
        return found[0]
    planned, row = select(plan["workers"]), select(state["workers"])
    if row.get("status") != "batch_failed" or any(row.get(key) != value for key, value in planned.items()):
        raise ValueError("Coordinator failed-worker row differs from its immutable plan")
    return {"coordinator_root": str(coordinator), "plan_sha256": plan_sha256,
            "plan_canonical_sha256": canonical_plan_sha256,
            "worker_process": _identity(row.get("process")), "worker_status": row["status"]}


def _lifecycle(run, manifest_sha256, native_sha256, supervisor_sha256, coordinator, plan_sha256):
    plan = plan_failed_worker(run, manifest_sha256=manifest_sha256,
        native_report_sha256=native_sha256, supervisor_report_sha256=supervisor_sha256)
    native = _bound(g.retained_path(run / "native-report.yaml"), native_sha256)
    supervisor = _bound(g.retained_path(run / "supervisor-report.yaml"), supervisor_sha256)
    if native.get("release") is not None or native.get("status") != "supervisor_stopped":
        raise ValueError("This gate requires original ungraceful supervisor-stopped evidence")
    owner = _owner(run, manifest_sha256, coordinator, plan_sha256)
    native_ids = [_identity(item) for item in supervisor.get("native_identities", [])]
    if not native_ids or not supervisor.get("reason"):
        raise ValueError("Failed native ownership and reason must be explicit")
    cleanup = supervisor.get("cleanup", [])
    client = [item for item in cleanup if item.get("pid") == supervisor.get("client_pid")
              and item.get("created") == supervisor.get("client_creation_time")]
    if len(client) != 1:
        raise ValueError("Exact failed client executable binding is missing")
    client_id = _identity(client[0])
    for identity in [*native_ids, client_id]:
        matches = [item for item in cleanup if _identity(item) == identity]
        if len(matches) != 1 or matches[0].get("action") not in {"terminated_owned_run_process", "already_exited"}:
            raise ValueError("Exact owned process has no successful closure record")
    identities = [*native_ids, client_id, owner["worker_process"]]
    if len({item["pid"] for item in identities}) != len(identities):
        raise ValueError("Owned native, client and supervisor identities must be distinct")
    checks = [_process_absent(item) for item in identities]
    return plan, native, supervisor, owner, identities, checks


def _payload_snapshot(run, rows):
    files = {}
    for identity, record in rows.items():
        output = g.contained(run, record["item"]["output"])
        for path in g._tree_files(output.parent):
            if path.name.lower().endswith(".lock"):
                raise ValueError("Completed project still has a native lock")
            relative = path.relative_to(run).as_posix()
            if relative in files:
                raise ValueError("Completed payload folders overlap")
            files[relative] = {"sha256": g.sha(path), "size": path.stat().st_size}
    return files


def _reviews(run, manifest_sha256, native, audit_path, audit_sha256):
    manifest = _bound(g.retained_path(run / "runtime/input-manifest.yaml"), manifest_sha256)
    audit = _bound(audit_path, audit_sha256)
    if (audit.get("schema") != "metaclaw.generated-native-independent-audit/1"
            or Path(audit.get("run_root", "")).resolve() != run
            or audit.get("manifest_sha256") != manifest_sha256
            or audit.get("native_report_sha256") != g.sha(g.retained_path(run / "native-report.yaml"))):
        raise ValueError("Failed-prefix independent audit runtime/report binding differs")
    for relative, digest in manifest["files"].items():
        if g.sha(g.contained(run / "runtime", relative)) != digest:
            raise ValueError("Failed-prefix runtime bytes changed")
    rows = g._bound_completed_rows(run, audit, manifest, native)
    if not rows:
        raise ValueError("Failed worker has no completed independently audited projects")
    for record in rows.values():
        item, job = record["item"], record["job"]
        digest = item["output_sha256"]
        build = item.get("build", {})
        source = g.read_data(g.contained(run / "runtime", job["input"]))
        canonical = source_binding_identity(source, build, allow_original=manifest.get("schema") == "metaclaw.hfss_bound_input_manifest/2.0" and "encoding" not in manifest)
        if (item.get("saved_sha256") != digest or item.get("sha256_before_fresh_open") != digest
                or build.get("output_sha256") != digest or build.get("save_returned_true") is not True
                or build.get("source_simir_canonical_sha256") != canonical
                or not item.get("reopened", {}).get("designs")
                or item.get("reopened_saved_setup_verification", {}).get("sha256") != digest
                or item["reopened_saved_setup_verification"].get("verified") is not True
                or build.get("saved_setup_verification", {}).get("sha256") != digest
                or build["saved_setup_verification"].get("verified") is not True):
            raise ValueError("Failed-prefix source/save/fresh-reopen snapshots do not agree")
    return manifest, rows


def make_owned_closure(run_root, audit_path, *, manifest_sha256, native_report_sha256,
                       supervisor_report_sha256, audit_sha256, coordinator_root, coordinator_plan_sha256):
    """Return an explicit first snapshot; caller must persist and hash-bind it."""
    run = g.no_reparse(run_root).resolve(strict=True)
    audit_path = g.no_reparse(audit_path).resolve(strict=True)
    plan, native, supervisor, owner, identities, checks = _lifecycle(run, manifest_sha256,
        native_report_sha256, supervisor_report_sha256, coordinator_root, coordinator_plan_sha256)
    manifest, rows = _reviews(run, manifest_sha256, native, audit_path, audit_sha256)
    manifest_member = "runtime/" + g.retained_path(run/"runtime/input-manifest.yaml").name
    evidence = {manifest_member: manifest_sha256,
                **{"runtime/" + path: digest for path, digest in manifest["files"].items()}}
    for name in ("native-report.yaml", "supervisor-report.yaml", "license.yaml", "lease.yaml", "stage-report.yaml", "completion.yaml", "native-report.json", "supervisor-report.json", "license.json", "lease.json", "stage-report.json",
                 "completion.jsonl", "batch.log", "worker.stdout.log", "worker.stderr.log"):
        if (run / name).is_file(): evidence[name] = g.sha(g.contained(run, name))
    return {"schema": SCHEMA, "source_run_root": str(run), "manifest_sha256": manifest_sha256,
        "native_report_sha256": native_report_sha256, "supervisor_report_sha256": supervisor_report_sha256,
        "audit_path": str(audit_path), "audit_sha256": audit_sha256, "owner": owner,
        "original_native_status": native["status"], "original_native_release": native.get("release"),
        "closure_kind": "supervisor_forced_owned_closure", "graceful_desktop_release_claimed": False,
        "failure_reason": supervisor["reason"], "client_returncode": supervisor.get("returncode"),
        "cleanup": supervisor["cleanup"], "owned_processes": identities, "initial_process_checks": checks,
        "initial_snapshot_unix_time": time.time(), "completed_identities": list(rows),
        "completed_count": len(rows), "attempted_count": plan["attempted_job_count"],
        "unattempted_count": plan["job_count"], "payload_files": _payload_snapshot(run, rows),
        "evidence_files": evidence, "original_reports_modified": False, "native_release_fabricated": False,
        "completed_reviews_gate_unchanged": True, "native_launch_performed": False}


def failed_prefix_reviews(closure_path, *, expected_closure_sha256):
    """Recheck exact process absence, no locks, snapshots and independent audit."""
    path = g.no_reparse(closure_path).resolve(strict=True)
    closure = _bound(path, expected_closure_sha256)
    if closure.get("schema") != SCHEMA:
        raise ValueError("Unknown failed-prefix closure schema")
    owner = closure["owner"]
    fresh = make_owned_closure(closure["source_run_root"], closure["audit_path"],
        manifest_sha256=closure["manifest_sha256"], native_report_sha256=closure["native_report_sha256"],
        supervisor_report_sha256=closure["supervisor_report_sha256"], audit_sha256=closure["audit_sha256"],
        coordinator_root=owner["coordinator_root"], coordinator_plan_sha256=owner["plan_sha256"])
    # PID reuse observations and wall time may change; the exact owned identities,
    # original failure, source/audit evidence, completed roster and file bytes may not.
    for key in set(fresh) | set(closure):
        if key not in {"initial_snapshot_unix_time", "initial_process_checks"} and fresh.get(key) != closure.get(key):
            raise ValueError("Failed-prefix closure snapshot changed: " + key)
    if (type(closure.get("initial_snapshot_unix_time")) not in (int, float)
            or not math.isfinite(closure["initial_snapshot_unix_time"]) or closure["initial_snapshot_unix_time"] <= 0
            or closure["initial_snapshot_unix_time"] > fresh["initial_snapshot_unix_time"]
            or len(closure.get("initial_process_checks", [])) != len(closure["owned_processes"])
            or any(check.get("exact_original_exited") is not True or _identity(check) != identity
                   for check, identity in zip(closure["initial_process_checks"], closure["owned_processes"]))):
        raise ValueError("First closure observation is incomplete or invalid")
    run = Path(closure["source_run_root"])
    native = _bound(g.retained_path(run / "native-report.yaml"), closure["native_report_sha256"])
    manifest, rows = _reviews(run, closure["manifest_sha256"], native, Path(closure["audit_path"]), closure["audit_sha256"])
    lifecycle = {"admission": "independently_verified_completed_prefix_after_forced_owned_closure",
        "closure_sha256": expected_closure_sha256, "original_native_status": closure["original_native_status"],
        "original_native_release": closure["original_native_release"], "closure_kind": closure["closure_kind"],
        "failure_reason": closure["failure_reason"], "client_returncode": closure["client_returncode"],
        "graceful_desktop_release_claimed": False, "original_reports_modified": False}
    return {"root": run, "manifest": manifest, "manifest_sha256": closure["manifest_sha256"],
        "native": native, "native_report_sha256": closure["native_report_sha256"],
        "audit_path": Path(closure["audit_path"]), "audit_sha256": closure["audit_sha256"], "rows": rows,
        "closure_path": path, "closure_sha256": expected_closure_sha256, "failed_prefix_lifecycle": lifecycle,
        "closure_external_evidence": [{"source_path": str(g.retained_path(Path(owner["coordinator_root"]) / "parallel-plan.yaml")),
                                       "sha256": owner["plan_sha256"], "retained_name": "failed-prefix-owner-plan.json"}],
        "retention_file_bindings": {**closure["evidence_files"],
                                    **{key: value["sha256"] for key, value in closure["payload_files"].items()}}}


def _recheck_failed_prefix_bundle(bundle):
    fresh = failed_prefix_reviews(bundle["closure_path"], expected_closure_sha256=bundle["closure_sha256"])
    if fresh != bundle:
        raise ValueError("Failed-prefix retention bundle changed")
    return fresh


def retain_failed_prefix(spec_root, spec_manifest_sha256, closure_path, destination_root, *,
                         expected_closure_sha256, allow_pending_floquet_flag=False):
    """Publish only independently accepted completed files, with forced origin."""
    bundle = failed_prefix_reviews(closure_path, expected_closure_sha256=expected_closure_sha256)
    return g._retain_bound_native(spec_root, spec_manifest_sha256, bundle, destination_root,
                                 allow_pending_floquet_flag=allow_pending_floquet_flag)
