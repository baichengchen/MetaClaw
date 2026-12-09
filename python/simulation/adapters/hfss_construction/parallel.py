"""Bounded concurrent construction of immutable worker batches; inert on import.

Each batch keeps its own existing supervisor and Desktop. This coordinator owns
only admission, launch serialization, durable dispatch, and progress aggregation.
It never solves, restages a sealed batch, or promotes dataset metadata.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from . import data_protocol

from .batch_worker import AEDT_EXE, atomic_yaml, contained, no_reparse, read_data, sha, validate_inputs, validate_license, retained_path

GIB = 1024**3
PLAN_SCHEMA = "metaclaw.hfss-parallel-plan/2"
STATE_SCHEMA = "metaclaw.hfss-parallel-state/2"


def utc():
    return datetime.now(timezone.utc).isoformat()


def canonical_hash(value):
    return data_protocol.canonical_sha256(value)


def resource_limit(max_workers, available_bytes, logical_processors, *, memory_per_worker_gib=16, reserve_gib=32):
    for name, value in (("max_workers", max_workers), ("memory_per_worker_gib", memory_per_worker_gib), ("reserve_gib", reserve_gib)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(name + " must be a positive integer")
    if max_workers > 8 or memory_per_worker_gib < 4 or reserve_gib < 4:
        raise ValueError("At most eight workers and at least four GiB per-worker/host reserve are supported")
    slots = min(max_workers, max(0, int(available_bytes) - reserve_gib * GIB) // (memory_per_worker_gib * GIB),
                max(0, int(logical_processors)) // 4)
    return {"requested_workers": max_workers, "resource_worker_limit": slots,
            "memory_per_worker_gib": memory_per_worker_gib, "reserve_gib": reserve_gib,
            "available_bytes": int(available_bytes), "logical_processors": int(logical_processors),
            "measured_native_peak_memory": False, "license_capacity_inferred": False}


def successful_source_keys(prior_run_roots):
    """Read hash-bound native completions for resume exclusion, not promotion."""
    successes = {}
    for value in prior_run_roots:
        root = no_reparse(Path(value)).resolve(strict=True)
        native = read_data(contained(root, retained_path(root/"native-report.yaml").name))
        manifest_path = contained(root, "runtime/"+retained_path(root/"runtime/input-manifest.yaml").name)
        if sha(manifest_path) != native.get("input_sha256"):
            raise ValueError("Prior run manifest does not match its native evidence")
        manifest = read_data(manifest_path)
        for entry in native.get("jobs", []):
            if entry.get("status") != "built_saved_reopened":
                continue
            path = contained(root, entry["report_path"])
            if sha(path) != entry.get("report_sha256"):
                raise ValueError("Prior completed job report hash mismatch")
            item = read_data(path)
            for key in ("source_identity", "input_sha256", "output", "output_sha256", "status"):
                if item.get(key) != entry.get(key):
                    raise ValueError("Prior compact/full job binding differs")
            input_name = item["input"]
            source = contained(root / "runtime", input_name)
            if manifest["files"].get(input_name) != item["input_sha256"] or sha(source) != item["input_sha256"]:
                raise ValueError("Prior successful source hash is not manifest-bound")
            output = contained(root, item["output"])
            if sha(output) != item["output_sha256"] or not item.get("saved_project_closed") or not item.get("fresh_native_open_returned_project"):
                raise ValueError("Prior native completion lacks bound save/reopen evidence")
            key = (item["source_identity"], item["input_sha256"])
            successes[key] = {"source_identity": key[0], "input_sha256": key[1], "run_root": str(root),
                              "output_sha256": item["output_sha256"], "report_sha256": entry["report_sha256"],
                              "scope": "native_completion_only_not_scientific_or_promotion"}
    return list(successes.values())


def validate_path_budgets(config):
    """Require the bound staging helper's exact output-path admission receipts."""
    relative = config["manifest"].get("path_budget_report", "path-budget-report.yaml")
    if relative not in config["paths"]:
        raise ValueError("Every batch requires a manifest-bound path-budget report")
    report = read_data(config["paths"][relative])
    helper = config["manifest"].get("helper", "current-production-runner.py")
    if report.get("schema") != "metaclaw.hfss-worker-path-budgets/1" or report.get("helper_sha256") != config["manifest"]["files"].get(helper):
        raise ValueError("Path-budget report is not bound to the staged helper")
    rows = report.get("jobs", [])
    if not isinstance(rows, list) or len(rows) != len(config["jobs"]):
        raise ValueError("Path-budget report must cover every job exactly once")
    by_output = {row.get("output"): row for row in rows}
    if len(by_output) != len(rows) or set(by_output) != {job["output"] for job in config["jobs"]}:
        raise ValueError("Path-budget output roster differs from the sealed jobs")
    for job in config["jobs"]:
        row = by_output[job["output"]]; budget = row.get("path_budget", {})
        target = contained(config["root"], job["output"], must_exist=False)
        deep = str(budget.get("projected_deep_result_path", ""))
        if (row.get("design_name") != "Model" or budget.get("design_name") != "Model"
                or budget.get("schema") != "metaclaw.hfss_windows_result_path_gate/1.0"
                or budget.get("accepted") is not True or budget.get("safe_result_path_limit") != 240
                or Path(budget.get("project_path", "")).resolve() != target
                or not Path(deep).is_absolute()
                or not Path(deep).is_relative_to(target.with_suffix(".aedtresults") / "Model.results")
                or not deep or len(deep) != budget.get("projected_deep_result_path_length")
                or len(deep) > 240 or budget.get("headroom") != 240 - len(deep)):
            raise ValueError("Invalid or mismatched per-job Windows result path budget")
    return {"path": relative, "sha256": config["manifest"]["files"][relative], "checked_jobs": len(rows)}


def plan(run_roots, *, max_workers=4, prior_run_roots=(), memory_per_worker_gib=16, reserve_gib=32):
    """Validate fresh immutable batches; completed-source overlaps need restaging."""
    resource_limit(max_workers, (reserve_gib + max_workers * memory_per_worker_gib) * GIB, 4 * max_workers,
                   memory_per_worker_gib=memory_per_worker_gib, reserve_gib=reserve_gib)
    # The persisted prior-root roster is sorted. Read completions in that same
    # order so reconstructing an unchanged plan cannot change its list ordering.
    prior_roots = sorted({str(no_reparse(Path(value)).resolve(strict=True)) for value in prior_run_roots})
    previous = successful_source_keys(prior_roots)
    successful = {(row["source_identity"], row["input_sha256"]) for row in previous}
    roots, identities, keys, workers = [], set(), set(), []
    for value in run_roots:
        root = no_reparse(Path(value)).resolve(strict=True)
        if any(root == other or root.is_relative_to(other) or other.is_relative_to(root) for other in roots):
            raise ValueError("Prepared worker roots must be distinct and non-overlapping")
        roots.append(root)
        config = validate_inputs(root)
        for marker in ("native-report.yaml", "supervisor-report.yaml", "license.yaml", "STOP"):
            if (root / marker).exists():
                raise ValueError("Prepared workers must be fresh; resume uses the existing coordinator state")
        supervisor = config["manifest"].get("supervisor_entrypoint", "run_supervisor.py")
        if supervisor not in config["paths"] or config["paths"][supervisor].suffix != ".py":
            raise ValueError("Each batch needs a bound supervisor entrypoint")
        jobs = [{"source_identity": job["source_identity"], "input_sha256": job["sha256"]} for job in config["jobs"]]
        for job in jobs:
            key = (job["source_identity"], job["input_sha256"])
            if job["source_identity"] in identities or key in keys:
                raise ValueError("A source identity cannot be dispatched to multiple batches")
            identities.add(job["source_identity"]); keys.add(key)
        matched = [job for job in jobs if (job["source_identity"], job["input_sha256"]) in successful]
        if matched and len(matched) != len(jobs):
            raise ValueError("Mixed completed/pending sealed batch: restage only pending source hashes before dispatch")
        workers.append({"run_root": str(root), "manifest_sha256": sha(config["manifest_path"]),
                        "entrypoint_sha256": config["entrypoint_sha256"], "supervisor_entrypoint": supervisor,
                        "supervisor_sha256": config["manifest"]["files"][supervisor],
                        "path_budget": validate_path_budgets(config), "jobs": jobs,
                        "job_count": len(jobs), "skip_completed": bool(matched)})
    if not workers: raise ValueError("At least one prepared batch is required")
    return {"schema": PLAN_SCHEMA, "max_workers": max_workers, "memory_per_worker_gib": memory_per_worker_gib,
            "reserve_gib": reserve_gib, "workers": workers, "job_count": sum(row["job_count"] for row in workers),
            "previous_native_completions": previous,
            "prior_run_roots": sorted({row["run_root"] for row in previous}), "promotion_performed": False,
            "require_two_owned_sessions_before_more_workers": True}


class LockContendedError(RuntimeError):
    """Only an actual nonblocking OS lock conflict; other I/O errors propagate."""


class FileLock:
    """OS lock plus durable launch ownership; crashed admissions stay blocked."""
    def __init__(self, path): self.path, self.stream = Path(path), None

    def acquire(self):
        no_reparse(self.path)
        self.stream = self.path.open("a+b")
        self.stream.seek(0, 2)
        if not self.stream.tell(): self.stream.write(b" "); self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.stream.close(); self.stream = None
            import errno
            if error.errno in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK} or getattr(error, "winerror", None) == 33:
                raise LockContendedError("Another coordinator holds this construction lock") from error
            raise
        return self

    def read(self):
        self.stream.seek(1); raw = self.stream.read()
        return data_protocol.loads(raw) if raw else {}

    def write(self, value):
        self.stream.seek(1); self.stream.truncate(); self.stream.write(data_protocol.document_bytes(value)); self.stream.flush(); os.fsync(self.stream.fileno())

    def release(self):
        if self.stream is not None:
            self.stream.close(); self.stream = None


class Services:
    """Native process operations, instantiated only by an explicit run call."""
    def __init__(self):
        import psutil
        self.psutil = psutil
        self.children = {}

    def resources(self): return self.psutil.virtual_memory().available, self.psutil.cpu_count()

    def alive(self, identity):
        if not identity: return False
        child = self.children.get(identity["pid"])
        if child is not None and child.poll() is not None:
            return False
        try:
            process = self.psutil.Process(identity["pid"])
            if process.create_time() != identity["created"] or Path(process.exe()).resolve() != Path(identity["exe"]).resolve():
                raise RuntimeError("Coordinator process identity was reused or changed")
            return process.is_running()
        except self.psutil.NoSuchProcess: return False

    def spawn(self, args, root, stem):
        environment = dict(os.environ); environment["PYTHONDONTWRITEBYTECODE"] = "1"
        with (root / (stem + ".stdout.log")).open("x", encoding="utf-8") as out, (root / (stem + ".stderr.log")).open("x", encoding="utf-8") as err:
            child = subprocess.Popen(args, cwd=root, env=environment, stdout=out, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
        process = self.psutil.Process(child.pid)
        self.children[child.pid] = child
        return {"pid": process.pid, "created": process.create_time(), "exe": process.exe()}

    def sleep(self): time.sleep(1)


def _read_if_present(path):
    try: return read_data(no_reparse(path))
    except (FileNotFoundError, PermissionError, ValueError): return None


def _event(state_root, event, **fields):
    with (state_root / "dispatch.yaml").open("ab") as stream:
        stream.write(b"---\n" + data_protocol.document_bytes({"utc": utc(), "event": event, **fields}) + b"...\n")
        stream.flush(); os.fsync(stream.fileno())


def _pending_startup_lock(path, row, state, state_root):
    """Yield only a new pending dispatch on contention; keep supervising jobs."""
    try:
        lock = FileLock(path).acquire()
    except LockContendedError:
        started = row.get("startup_lock_wait_started_utc")
        if started is None:
            started = row["startup_lock_wait_started_utc"] = utc()
            _event(state_root, "startup_lock_wait_started", run_root=row["run_root"], timeout_seconds=180)
        elapsed = max(0.0, (datetime.now(timezone.utc) - datetime.fromisoformat(started)).total_seconds())
        row["startup_lock_wait_elapsed_seconds"] = elapsed
        if elapsed >= 180:
            row["startup_lock_wait_error"] = "startup_lock_wait_timeout_180_seconds"
            state["admission_blocked"] = True
            _event(state_root, "startup_lock_wait_timeout", run_root=row["run_root"], elapsed_seconds=elapsed)
        return None
    try:
        started = row.pop("startup_lock_wait_started_utc", None)
        if started is not None:
            elapsed = max(0.0, (datetime.now(timezone.utc) - datetime.fromisoformat(started)).total_seconds())
            row["startup_lock_wait_completed_seconds"] = elapsed
            row.pop("startup_lock_wait_elapsed_seconds", None)
            _event(state_root, "startup_lock_wait_acquired", run_root=row["run_root"], elapsed_seconds=elapsed)
    except BaseException:
        lock.release()
        raise
    return lock


def _stop(root, reason):
    path = contained(root, "STOP", must_exist=False)
    if not path.exists():
        with path.open("x", encoding="utf-8") as stream: stream.write(reason)


def _lease_identity(native, supervision, services):
    """Only this worker's live, exact Desktop/client binding can open admission."""
    lease = (native or {}).get("lease")
    if not lease:
        return None
    identity = {"pid": lease["pid"], "created": lease["creation_time"], "exe": lease["executable"]}
    if Path(identity["exe"]).resolve() != AEDT_EXE.resolve():
        raise RuntimeError("Native lease executable differs from exact v242")
    if not services.alive(identity):
        return None
    if (supervision.get("client_pid") != lease.get("runner_pid")
            or supervision.get("client_creation_time") != lease.get("runner_creation_time")):
        raise RuntimeError("New Desktop lease is not bound to its supervisor")
    return identity


def _release_admission(lock, row):
    """A finishing batch must never release a different batch's admission."""
    if lock is not None and lock.read().get("run_root") == row["run_root"]:
        lock.write({}); lock.release()
        return None
    return lock


def _terminal_status(native, terminal):
    good = terminal.get("status") == "finished" and terminal.get("reason") is None and terminal.get("returncode") == 0
    status = (native or {}).get("status")
    good = good and (native or {}).get("phase") == "finished" and (native or {}).get("release") is True
    return status if good and status in {"completed", "completed_with_model_errors"} else "batch_failed"


def run(prepared_plan, state_root, *, python_executable, powershell_executable, license_gate_path,
        license_gate_sha256, license_module_sha256, resume=False, launch_lock_path=None, _services=None):
    """Execute a prepared plan; license/launch admission is serialized, builds overlap.

    Resume monitors exact already-started supervisors. It never relaunches an
    attempted batch or mutates sealed jobs. Restage pending source hashes into
    new roots after a failed/partially completed batch. STOP requests scoped
    worker stops; PAUSE drains active workers and leaves later batches pending.
    """
    if prepared_plan.get("schema") != PLAN_SCHEMA: raise ValueError("Unknown parallel plan schema")
    resource_limit(prepared_plan["max_workers"], 10**15, 112,
                   memory_per_worker_gib=prepared_plan["memory_per_worker_gib"], reserve_gib=prepared_plan["reserve_gib"])
    if _services is None:
        if os.name != "nt" or sys.version_info[:3] != (3, 11, 7) or importlib.metadata.version("pyaedt") != "1.0.1":
            raise RuntimeError("Parallel construction requires the exact Windows CPython/PyAEDT runtime")
    services = _services or Services()
    state_root = Path(state_root)
    if not state_root.is_absolute(): raise ValueError("Coordinator state root must be absolute")
    for row in prepared_plan["workers"]:
        worker_root = Path(row["run_root"]).resolve(strict=True)
        proposed = no_reparse(state_root).resolve()
        if proposed == worker_root or proposed.is_relative_to(worker_root) or worker_root.is_relative_to(proposed):
            raise ValueError("Coordinator state must be separate from every worker root")
    state_root.mkdir(parents=True, exist_ok=True); state_root = no_reparse(state_root).resolve(strict=True)
    python = no_reparse(Path(python_executable)).resolve(strict=True)
    powershell = no_reparse(Path(powershell_executable)).resolve(strict=True)
    gate = no_reparse(Path(license_gate_path)).resolve(strict=True)
    module = no_reparse(gate.parent / "lib/HfssV242LicenseGate.psm1").resolve(strict=True)
    if sha(gate) != license_gate_sha256 or sha(module) != license_module_sha256: raise ValueError("License gate source binding changed")
    if _services is None and python != Path(sys.executable).resolve(): raise ValueError("Configured worker Python differs from this admitted runtime")
    plan_hash = canonical_hash(prepared_plan)
    state_path = state_root / "parallel-state.yaml"
    coordinator_lock = FileLock(state_root / "coordinator.lock").acquire()
    launch_path = Path(launch_lock_path) if launch_lock_path else Path(tempfile.gettempdir()) / "metaclaw-hfss-v242-launch.lock"
    launch = None
    try:
        if state_path.exists():
            if not resume: raise FileExistsError("Coordinator state exists; explicit resume is required")
            state = read_data(state_path)
            if state.get("plan_sha256") != plan_hash: raise ValueError("Resume plan binding differs")
        else:
            if resume: raise ValueError("No coordinator state to resume")
            # Rebuild the filesystem-only plan before dispatch. A caller cannot
            # forge job partitioning or skip stale/missing path-budget evidence.
            fresh = plan([row["run_root"] for row in prepared_plan["workers"]], max_workers=prepared_plan["max_workers"],
                         prior_run_roots=prepared_plan.get("prior_run_roots", ()),
                         memory_per_worker_gib=prepared_plan["memory_per_worker_gib"], reserve_gib=prepared_plan["reserve_gib"])
            if fresh != prepared_plan:
                raise ValueError("Prepared plan differs from current immutable batch or prior-completion bindings")
            atomic_yaml(state_root / "parallel-plan.yaml", prepared_plan)
            state = {"schema": STATE_SCHEMA, "plan_sha256": plan_hash, "started_utc": utc(), "status": "running",
                     "workers": [{**row, "status": "skipped_completed" if row["skip_completed"] else "pending"} for row in prepared_plan["workers"]],
                     "concurrent_desktop_witness": None, "promotion_performed": False}
            atomic_yaml(state_path, state)
        attempted = {"licensing", "starting", "running", "dispatch_intent"}
        while True:
            active, leases = [], []
            stop = (state_root / "STOP").exists(); pause = (state_root / "PAUSE").exists()
            # Reacquire the interrupted admission before examining a completed
            # gate or ready lease; resume must never launch outside this lock.
            admissions = [row for row in state["workers"] if row["status"] in {"licensing", "starting", "dispatch_intent"}]
            if len(admissions) > 1:
                raise RuntimeError("Coordinator state contains concurrent license admissions")
            if admissions and launch is None:
                launch = FileLock(launch_path).acquire(); held = launch.read()
                expected = {"state_root": str(state_root), "run_root": admissions[0]["run_root"], "plan_sha256": plan_hash}
                if held != expected:
                    raise RuntimeError("Durable launch ownership differs; no admission may be resumed")
            for row in state["workers"]:
                if row["status"] not in attempted: continue
                root = no_reparse(Path(row["run_root"])).resolve(strict=True)
                if sha(root / "runtime/input-manifest.yaml") != row["manifest_sha256"]: raise RuntimeError("Active batch manifest changed")
                if row["status"] == "dispatch_intent":
                    row.update(status="dispatch_uncertain", error="Interrupted between durable intent and process identity; never auto-relaunch")
                    state["admission_blocked"] = True; continue
                if stop: _stop(root, "parallel coordinator STOP")
                native = _read_if_present(root / "native-report.yaml")
                supervision = _read_if_present(root / "supervisor-report.yaml") or {}
                own_lease = _lease_identity(native, supervision, services)
                if native:
                    row.update(native_counts=native.get("counts"), native_phase=native.get("phase"), native_current_job=native.get("current_job"))
                    if own_lease: leases.append({"run_root": str(root), **own_lease})
                if row["status"] == "licensing":
                    if services.alive(row.get("process")):
                        if (datetime.now(timezone.utc) - datetime.fromisoformat(row["license_started_utc"])).total_seconds() > 180:
                            row["license_timeout"] = True
                            state["admission_blocked"] = True
                            state["status"] = "blocked_live_license_process"
                            atomic_yaml(state_path, state)
                            raise RuntimeError("License admission exceeded 180 seconds; exact process retained for diagnosis, no further checkout")
                        active.append(row); continue
                    try:
                        atomic_yaml(root / "license.yaml", read_data(root / "license-gate.yaml"))
                        config = validate_inputs(root); validate_license(config)
                        if stop or pause: raise RuntimeError("Admission paused or stopped after license gate")
                        if sha(gate) != license_gate_sha256 or sha(module) != license_module_sha256: raise RuntimeError("Gate source changed")
                        argv = [str(python), str(config["runtime"] / row["supervisor_entrypoint"]), str(root)]
                        schema = config["manifest"].get("schema")
                        if schema is not None:
                            if (schema != "metaclaw.hfss_bound_input_manifest/3.0" or
                                    config["manifest"].get("entrypoint") != "hfss/runner.py" or
                                    config["manifest"].get("import_root") != "hfss"):
                                raise ValueError("Unsupported native construction bootstrap manifest")
                            row["bootstrap_nonce"] = os.urandom(32).hex()
                            argv += ["--manifest-sha256", row["manifest_sha256"], "--nonce", row["bootstrap_nonce"]]
                        row["status"] = "dispatch_intent"; atomic_yaml(state_path, state)
                        _event(state_root, "supervisor_launch_intent", run_root=str(root), manifest_sha256=row["manifest_sha256"])
                        row["process"] = services.spawn(argv, root, "parallel-supervisor")
                        row.update(status="starting", supervisor_started_utc=utc())
                        atomic_yaml(state_path, state); _event(state_root, "supervisor_started", run_root=str(root), process=row["process"])
                    except Exception as error:
                        uncertain = row["status"] == "dispatch_intent"
                        row.update(status="dispatch_uncertain" if uncertain else "admission_failed", error=str(error))
                        state["admission_blocked"] = True
                        if not uncertain:
                            launch = _release_admission(launch, row)
                elif row["status"] == "starting" and own_lease and services.alive(row.get("process")):
                    # The existing supervisor independently establishes child
                    # ancestry/PID/executable ownership. Require its matching
                    # client identity before admitting another license probe.
                    lease = native["lease"]
                    row.update(status="running", desktop_lease=lease)
                    launch = _release_admission(launch, row)
                    _event(state_root, "owned_desktop_ready", run_root=str(root), lease=lease)
                if row["status"] in {"starting", "running"} and not services.alive(row.get("process")):
                    terminal = _read_if_present(root / "supervisor-report.yaml") or {}
                    row.update(status=_terminal_status(native, terminal),
                               supervisor_result=terminal, finished_utc=utc())
                    if native:
                        row["successful_source_keys"] = successful_source_keys([root])
                        row["native_report_sha256"] = sha(root / "native-report.yaml")
                    if own_lease:
                        state["admission_blocked"] = True
                        row["error"] = "Supervisor finished while its exact native lease remains alive"
                    else:
                        launch = _release_admission(launch, row)
                    _event(state_root, "batch_finished", run_root=str(root), status=row["status"])
                if row["status"] in attempted: active.append(row)
            if len({(lease["pid"], lease["created"]) for lease in leases}) >= 2 and state.get("concurrent_desktop_witness") is None:
                state["concurrent_desktop_witness"] = {"utc": utc(), "leases": leases[:2]}
                _event(state_root, "two_owned_desktops_overlap", leases=leases[:2])
            admission = next((row for row in active if row["status"] in {"licensing", "starting"}), None)
            pending = next((row for row in state["workers"] if row["status"] == "pending"), None)
            capacity = prepared_plan["max_workers"]
            if not state.get("concurrent_desktop_witness"): capacity = min(capacity, 2)
            can_dispatch = pending and not admission and not stop and not pause and not state.get("admission_blocked") and len(active) < capacity
            if can_dispatch:
                available, cpus = services.resources()
                resources = resource_limit(1, available, cpus, memory_per_worker_gib=prepared_plan["memory_per_worker_gib"], reserve_gib=prepared_plan["reserve_gib"])
                state["latest_resources"] = resources
                resources["aggregate_cpu_worker_limit"] = max(0, int(cpus)) // 4
                if resources["resource_worker_limit"] < 1 or len(active) >= resources["aggregate_cpu_worker_limit"]:
                    if not active: state["status"] = "blocked_resources"; break
                else:
                    root = Path(pending["run_root"]); config = validate_inputs(root); validate_path_budgets(config)
                    if sha(config["manifest_path"]) != pending["manifest_sha256"]: raise RuntimeError("Pending manifest changed")
                    if sha(gate) != license_gate_sha256 or sha(module) != license_module_sha256: raise RuntimeError("Gate source changed")
                    launch = _pending_startup_lock(launch_path, pending, state, state_root)
                    if launch is not None:
                        held = launch.read()
                        if held: raise RuntimeError("Unresolved durable launch admission; resume its coordinator first")
                        launch.write({"state_root": str(state_root), "run_root": str(root), "plan_sha256": plan_hash})
                        pending["status"] = "dispatch_intent"; atomic_yaml(state_path, state)
                        _event(state_root, "license_launch_intent", run_root=str(root), manifest_sha256=pending["manifest_sha256"])
                        args = [str(powershell), "-NoProfile", "-File", str(gate), "-OutputPath", str(root / "license-gate.yaml"),
                                "-RunId", root.name, "-InputSha256", pending["manifest_sha256"],
                                "-RunnerSha256", pending["entrypoint_sha256"], "-TimeoutSeconds", "45"]
                        pending.update(process=services.spawn(args, root, "parallel-license"), status="licensing", license_started_utc=utc())
                        atomic_yaml(state_path, state); _event(state_root, "license_started", run_root=str(root), process=pending["process"])
                        active.append(pending)
            state.update(updated_utc=utc(), counts={name: sum(row["status"] == name for row in state["workers"])
                         for name in sorted({row["status"] for row in state["workers"]})},
                         native_job_counts={name: sum((row.get("native_counts") or {}).get(name, 0) for row in state["workers"])
                                            for name in ("completed", "failed", "interrupted", "pending")})
            atomic_yaml(state_path, state)
            if not active and (not pending or stop or pause or state.get("admission_blocked")):
                terminal_state = "completed_with_batch_errors" if any(row["status"] == "batch_failed" for row in state["workers"]) else "completed_with_model_errors" if any(row["status"] == "completed_with_model_errors" for row in state["workers"]) else "completed"
                state["status"] = "stopped" if stop else "paused" if pause else "blocked_admission" if state.get("admission_blocked") else terminal_state
                break
            services.sleep()
        state.update(updated_utc=utc(), finished_utc=utc()); atomic_yaml(state_path, state)
        return state
    except BaseException:
        # Child supervisors remain the process owners. Preserve their identities
        # for resume; never kill unrelated processes or silently retry a launch.
        if 'state' in locals():
            state.update(status="coordinator_interrupted", updated_utc=utc())
            atomic_yaml(state_path, state)
        raise
    finally:
        if launch: launch.release()
        coordinator_lock.release()
