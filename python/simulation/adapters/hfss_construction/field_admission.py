"""Hold cooperating construction admissions throughout an exclusive field run.

This is one host gate, not a license, P0 authorization, process supervisor, or
proof that unrelated applications are absent. It uses the coordinator's actual
OS lock. A crash leaves durable ownership in that lock and requires a separate
owned-process closure review; it never silently resumes construction.
"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import re
import tempfile

from .batch_worker import no_reparse, read_data, sha, retained_path
from .parallel import FileLock, PLAN_SCHEMA, STATE_SCHEMA, canonical_hash, utc

SCHEMA = "metaclaw.hfss-field-construction-admission-hold/1"
QUIESCENT = frozenset({"paused", "stopped", "completed", "completed_with_model_errors", "completed_with_batch_errors"})
FINISHED_WORKER = frozenset({"skipped_completed", "completed", "completed_with_model_errors", "batch_failed"})


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("An exact lowercase SHA-256 is required")
    return value


def _file(path):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError("Admission evidence paths must be absolute")
    path = no_reparse(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("Admission evidence must be a regular file")
    return path


def _identity(value):
    if not isinstance(value, dict) or set(value) != {"pid", "created", "exe"}:
        raise ValueError("Exact PID, creation time and executable identity are required")
    if type(value["pid"]) is not int or value["pid"] <= 0:
        raise ValueError("Invalid process ID")
    if type(value["created"]) not in (int, float) or not 0 < value["created"] < float("inf"):
        raise ValueError("Invalid process creation time")
    if not isinstance(value["exe"], str) or not Path(value["exe"]).is_absolute():
        raise ValueError("An absolute process executable is required")
    return dict(value)


def _alive(identity):
    """PID reuse or an unreadable process fails closed; no process is stopped."""
    import psutil
    identity = _identity(identity)
    try:
        process = psutil.Process(identity["pid"])
        if (process.create_time() != identity["created"]
                or os.path.normcase(process.exe()) != os.path.normcase(identity["exe"])):
            raise RuntimeError("Process identity changed during admission/closure review")
        return process.is_running()
    except psutil.NoSuchProcess:
        return False


def verify_drained_controllers(controllers, *, lock_path=None, process_alive=None):
    """Recheck closed snapshots; running, uncertain and unresolved states refuse.

    The caller supplies its complete admitted controller roster. This function
    does not infer that this roster covers arbitrary third-party launchers.
    Each descriptor binds a final state and original plan plus the coordinator
    identity. The held shared lock closes the later queue-admission race.
    """
    process_alive = process_alive or _alive
    lock_path = Path(lock_path) if lock_path else Path(tempfile.gettempdir()) / "metaclaw-hfss-v242-launch.lock"
    if not lock_path.is_absolute():
        raise ValueError("Construction admission lock must be absolute")
    lock_path = no_reparse(lock_path).resolve()
    if not isinstance(controllers, (list, tuple)) or not controllers:
        raise ValueError("An explicit nonempty construction controller roster is required")
    checked, roots = [], set()
    for descriptor in controllers:
        if not isinstance(descriptor, dict) or set(descriptor) != {
            "state_path", "state_sha256", "plan_path", "plan_sha256", "config_path", "config_sha256", "coordinator_process"
        }:
            raise ValueError("Controller descriptor key-set drift")
        state_path, plan_path = _file(descriptor["state_path"]), _file(descriptor["plan_path"])
        config_path = _file(descriptor["config_path"])
        suffix = state_path.suffix
        if (suffix not in {'.yaml', '.json'} or state_path.name != "parallel-state"+suffix or plan_path.name != "parallel-plan"+suffix
                or config_path.name != "launch-config"+suffix or config_path.parent != state_path.parent
                or state_path.parent != plan_path.parent or state_path.parent in roots):
            raise ValueError("Duplicate or mismatched construction controller root")
        roots.add(state_path.parent)
        for path, key in ((state_path, "state_sha256"), (plan_path, "plan_sha256"), (config_path, "config_sha256")):
            if sha(path) != _digest(descriptor[key]):
                raise ValueError("Construction controller evidence changed")
        state, plan = read_data(state_path), read_data(plan_path)
        config = read_data(config_path)
        declared_lock = Path(config.get("launch_lock_path", ""))
        declared_root = Path(config.get("state_root", ""))
        if (not declared_lock.is_absolute() or no_reparse(declared_lock).resolve() != lock_path
                or not declared_root.is_absolute() or no_reparse(declared_root).resolve() != state_path.parent
                or config.get("prepared_plan") != plan):
            raise ValueError("Controller configuration does not bind this exact admission lock, root and plan")
        from .batch_legacy import parallel_plan_identity
        expected_state = STATE_SCHEMA if suffix == '.yaml' else 'metaclaw.hfss-parallel-state/1'
        expected_plan = PLAN_SCHEMA if suffix == '.yaml' else 'metaclaw.hfss-parallel-plan/1'
        plan_identity = canonical_hash(plan) if suffix == '.yaml' else parallel_plan_identity(plan)
        if (state.get("schema") != expected_state or plan.get("schema") != expected_plan
                or state.get("plan_sha256") != plan_identity or state.get("status") not in QUIESCENT
                or state.get("admission_blocked") or not state.get("finished_utc")):
            raise ValueError("Construction controller has not safely drained")
        coordinator = _identity(descriptor["coordinator_process"])
        if process_alive(coordinator):
            raise RuntimeError("Construction coordinator is still alive")
        expected = {row["run_root"]: row for row in plan.get("workers", [])}
        workers = state.get("workers", [])
        if not expected or len(expected) != len(plan["workers"]) or len(workers) != len(expected):
            raise ValueError("Construction worker roster differs from the original plan")
        seen, identities = set(), [coordinator]
        for row in workers:
            root = row.get("run_root")
            if root not in expected or root in seen:
                raise ValueError("Construction worker missing, duplicated or unplanned")
            seen.add(root)
            for key in ("manifest_sha256", "jobs", "entrypoint_sha256"):
                if row.get(key) != expected[root].get(key):
                    raise ValueError("Construction worker source binding changed")
            pending = row.get("status") == "pending" and state["status"] in {"paused", "stopped"}
            if not pending and row.get("status") not in FINISHED_WORKER:
                raise ValueError("Construction worker is active or its admission is unresolved")
            if pending and any(row.get(key) for key in ("process", "desktop_lease", "supervisor_result")):
                raise ValueError("Pending worker contains attempted-process evidence")
            if row.get("process"):
                identities.append(_identity(row["process"]))
            if not pending and row.get("status") != "skipped_completed":
                supervision = row.get("supervisor_result")
                if not isinstance(supervision, dict) or supervision.get("status") != "finished" or not row.get("process"):
                    raise ValueError("Finished worker lacks its final supervisor/process evidence")
                supervisor_path = Path(root) / ("supervisor-report"+suffix)
                if read_data(_file(supervisor_path)) != supervision:
                    raise ValueError("Final supervisor report differs from bound controller state")
                for key in ("native_identities", "cleanup"):
                    if not isinstance(supervision.get(key), list):
                        raise ValueError("Final supervisor process inventory is missing")
                    for record in supervision[key]:
                        identities.append(_identity({part: record[part] for part in ("pid", "created", "exe")}))
                identities.append(_identity({"pid": supervision["client_pid"],
                    "created": supervision["client_creation_time"], "exe": row["process"]["exe"]}))
            native_path = Path(root) / ("native-report"+suffix)
            native = None
            if native_path.exists():
                native_path = _file(native_path)
                if sha(native_path) != _digest(row.get("native_report_sha256")):
                    raise ValueError("Final native report is not bound to the controller state")
                native = read_data(native_path)
                if native.get("input_sha256") != row["manifest_sha256"]:
                    raise ValueError("Native report input binding changed")
            lease = (native or {}).get("lease", row.get("desktop_lease"))
            if row.get("desktop_lease") and lease != row["desktop_lease"]:
                raise ValueError("Native and coordinator leases differ")
            if lease:
                identities.append(_identity({"pid": lease["pid"], "created": lease["creation_time"], "exe": lease["executable"]}))
                # The batch client and supervisor use the same admitted Python.
                if not row.get("process"):
                    raise ValueError("Native lease lacks its admitted supervisor")
                identities.append(_identity({"pid": lease["runner_pid"], "created": lease["runner_creation_time"], "exe": row["process"]["exe"]}))
            for identity in identities:
                if process_alive(identity):
                    raise RuntimeError("Construction process remains alive after drain")
        # Detect a controller restart or changed snapshot while checking leases.
        if (sha(state_path) != descriptor["state_sha256"] or sha(plan_path) != descriptor["plan_sha256"]
                or sha(config_path) != descriptor["config_sha256"]):
            raise ValueError("Construction evidence changed during drain review")
        checked.append({**deepcopy(descriptor), "status": state["status"], "worker_count": len(workers)})
    return checked


class ConstructionAdmissionHold:
    """Explicit acquire/clear lifecycle; closing alone preserves durable blocking.

    Keep this object alive until the external P0 host transaction and its owned
    native process family are closed. It never creates, edits, or removes any
    controller PAUSE/STOP marker. Callers must drain them first.
    """
    def __init__(self, *, run_binding, controllers, lock_path=None, process_alive=None):
        if not isinstance(run_binding, dict) or set(run_binding) != {"run_id", "runtime_manifest_sha256", "runner_sha256"}:
            raise ValueError("Exact field-run binding is required")
        if not isinstance(run_binding["run_id"], str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", run_binding["run_id"]):
            raise ValueError("Invalid field run ID")
        _digest(run_binding["runtime_manifest_sha256"]); _digest(run_binding["runner_sha256"])
        self.run_binding, self.controllers = deepcopy(run_binding), deepcopy(controllers)
        self.lock_path = Path(lock_path) if lock_path else Path(tempfile.gettempdir()) / "metaclaw-hfss-v242-launch.lock"
        if not self.lock_path.is_absolute():
            raise ValueError("Construction admission lock must be absolute")
        self.process_alive = process_alive or _alive
        self.lock, self.receipt = None, None

    def acquire(self):
        if self.lock is not None:
            raise RuntimeError("Field admission hold is already acquired")
        lock = FileLock(self.lock_path).acquire()
        try:
            if lock.read():
                raise RuntimeError("Unresolved durable construction/field admission; closure review required")
            checked = verify_drained_controllers(self.controllers, lock_path=self.lock_path, process_alive=self.process_alive)
            self.receipt = {"schema": SCHEMA, "run_binding": deepcopy(self.run_binding),
                "held_at_utc": utc(), "lock_path": str(self.lock_path), "controllers": checked,
                "construction_admission_held": True, "license_authorized": False,
                "p0_authorized": False, "native_launched": False}
            lock.write(self.receipt)
            self.lock = lock
            return deepcopy(self.receipt)
        except BaseException:
            lock.release()
            raise

    def verify_held(self):
        if self.lock is None or self.lock.read() != self.receipt:
            raise RuntimeError("Field construction-admission ownership changed or is not held")
        return deepcopy(self.receipt)

    def clear_after_closure(self, *, owned_processes, p0_closure):
        """Clear only after separately authenticated host closure and dead leases.

        The enclosing P0 host authenticates this closure record. This guard only
        checks its exact run binding and dead process roster, not its authority.
        Empty lists refuse, so callers cannot call this as a prelaunch shortcut.
        An unlaunched/cancelled attempt uses a separately reviewed lock recovery.
        """
        self.verify_held()
        if (not isinstance(p0_closure, dict) or p0_closure.get("run_binding") != self.run_binding
                or p0_closure.get("owned_family_closed") is not True
                or p0_closure.get("configuration_restored") is not True):
            raise RuntimeError("Matching P0 restoration and owned-family closure are required")
        if not isinstance(owned_processes, (list, tuple)) or not owned_processes:
            raise ValueError("An explicit nonempty owned process roster is required")
        identities = [_identity(item) for item in owned_processes]
        if len({item["pid"] for item in identities}) != len(identities):
            raise ValueError("Duplicate owned process identity")
        if any(self.process_alive(item) for item in identities):
            raise RuntimeError("Owned field processes remain alive")
        verify_drained_controllers(self.controllers, lock_path=self.lock_path, process_alive=self.process_alive)
        self.verify_held()
        result = {"schema": SCHEMA, "run_binding": deepcopy(self.run_binding),
            "released_at_utc": utc(), "owned_processes": identities, "p0_closure": deepcopy(p0_closure),
            "construction_admission_held": False, "p0_closure_authenticated_here": False}
        self.lock.write({})
        self.close()
        return result

    def close(self):
        """Release the OS handle; never erase unresolved durable ownership."""
        if self.lock is not None:
            self.lock.release()
            self.lock = None
