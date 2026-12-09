"""Experimental single-owner AEDT 2024 R2 preparation host and queue client."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import uuid

import psutil

from . import batch_worker


SCHEMA_HOST = "metaclaw.hfss.warm-desktop-host/1"
SCHEMA_RESULT = "metaclaw.hfss.warm-desktop-result/1"
SCHEMA_CODE = "metaclaw.hfss.warm-host-code/1"
DEFAULT_IDLE_SECONDS = 900
DEFAULT_MAX_JOBS = 50
DEFAULT_MAX_LIFETIME_SECONDS = 4 * 3600
DEFAULT_JOB_TIMEOUT_SECONDS = 300
KEEPALIVE_PROJECT = "warm-keepalive"


@dataclass
class WarmContext:
    desktop: object
    lease: dict
    license_receipt: str
    keepalive_names: frozenset[str]
    export_index: int
    code_identity: dict
    helper: object
    verify_code: object


class WarmHostUnavailable(RuntimeError):
    pass


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path, record):
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.writing")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, allow_nan=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _file_record(path):
    status = Path(path).stat()
    return {"sha256": batch_worker.sha(path), "size": status.st_size, "mtime_ns": status.st_mtime_ns}


def _load_host_helper():
    from .backend import load_backend
    return load_backend()


def host_code_identity(*, package_dir=None, python_root=None, package_name=None, core_files=None, helper=None):
    """Hash the host's construction code once at startup (SKL-002 decision 56).

    Covers every module file of this package, the reviewed metaclaw_core edit
    closure a sealed snapshot would carry, and the rendered helper the host
    compiles once. Warm exports bind this digest instead of a code snapshot.
    """
    package = Path(package_dir).resolve() if package_dir else Path(batch_worker.__file__).resolve().parent
    root = Path(python_root).resolve() if python_root else package.parents[2]
    name = package_name or batch_worker.__package__
    if core_files is None:
        from metaclaw_hfss.preparation.construction_package import CORE_EDIT_FILES as core_files
    package_files = sorted(path.resolve().relative_to(root).as_posix() for path in package.glob("*.py"))
    files = {relative: _file_record(root / relative) for relative in package_files}
    for relative in core_files:
        path = root / relative
        if not path.is_file():
            raise RuntimeError("Warm host core module is missing: " + relative)
        files[relative] = _file_record(path)
    helper = helper if helper is not None else _load_host_helper()
    helper_sha256 = helper.__source_sha256__
    digest = hashlib.sha256(json.dumps({"files": {key: value["sha256"] for key, value in sorted(files.items())},
                                        "helper_sha256": helper_sha256},
                                       sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {"schema": SCHEMA_CODE, "package_dir": str(package), "python_root": str(root), "package_name": name,
            "package_files": package_files, "files": files, "helper_sha256": helper_sha256, "sha256": digest}


def verify_code_identity(identity):
    """Cheap per-export check that the startup-verified code is still what runs."""
    changed = "Warm host code changed since startup; restart the host"
    package, root = Path(identity["package_dir"]), Path(identity["python_root"])
    current = sorted(path.resolve().relative_to(root).as_posix() for path in package.glob("*.py"))
    if current != identity["package_files"]:
        raise RuntimeError(changed)
    for relative, record in identity["files"].items():
        try:
            status = (root / relative).stat()
        except FileNotFoundError:
            raise RuntimeError(changed) from None
        if (status.st_size, status.st_mtime_ns) != (record["size"], record["mtime_ns"]):
            raise RuntimeError(changed)
    recorded = {str((root / relative).resolve()).casefold() for relative in identity["files"]}
    for name, module in list(sys.modules.items()):
        if not name.startswith(identity["package_name"] + ".") or not getattr(module, "__file__", None):
            continue
        if str(Path(module.__file__).resolve()).casefold() not in recorded:
            raise RuntimeError("Warm host module loaded from outside its startup code: " + name)
    return identity["sha256"]


def _identity_summary(identity):
    return {"schema": identity["schema"], "sha256": identity["sha256"],
            "helper_sha256": identity["helper_sha256"], "file_count": len(identity["files"])}


def admit_warm_job(run_root, identity):
    """Host pre-job admission: bound inputs and unchanged startup code; no snapshot re-hash."""
    config = batch_worker.validate_warm_inputs(run_root, identity)
    _validate_job(config)
    verify_code_identity(identity)
    return config


def stage_warm(source_path, run_root, *, source_identity, code_identity, repository_root=None):
    """Bind one SimIR and its CAD assets to a warm run root; no code snapshot (decision 56).

    Mirrors the source part of ``construction_package.seal`` for one
    preparation-only v242 source: schema/adapter/construction validation,
    verified copies with hashes, the job roster and the output path budget.
    """
    from metaclaw_hfss.preparation.construction_package import validate_scene
    from metaclaw_hfss.preparation import queue as q
    from metaclaw_hfss.runtime import data_files as data, native_protocol as protocol
    from . import preparation
    from .backend import load_backend
    if not Path(source_path).is_absolute() or not Path(run_root).is_absolute():
        raise ValueError("Warm source and run root must be absolute paths")
    source = Path(source_path).resolve(strict=True)
    root = Path(run_root).absolute()
    repo = Path(repository_root).resolve(strict=True) if repository_root else Path(__file__).resolve().parents[4]
    if root.exists():
        raise FileExistsError("Warm exports need a fresh run root")
    scene = data.read(source)
    validation = validate_scene(scene, source.parent, repo)
    assets = []
    for node in scene.get("nodes", []):
        geometry = node.get("geometry", {})
        if geometry.get("kind") != "imported_asset":
            continue
        relative = geometry["asset"]["path"]
        path = q.bounded(source.parent, relative)
        if relative not in {row["path"] for row in assets}:
            assets.append({"path": relative, "source_relative_path": relative,
                           "sha256": q.sha(path), "size": path.stat().st_size})
    record = {"source_identity": source_identity, "job_id": "0001",
              "selected_input": {"relative_path": source.name, "sha256": q.sha(source), "size": source.stat().st_size},
              "assets": assets}
    plan = preparation.plan([record], source_root=source.parent, staging_root=root / "runtime")
    receipt = preparation.stage(plan)
    runtime = root / "runtime"
    data.write_new(root / "staging-receipt.yaml", receipt)
    data.write_new(root / "source-validation.yaml", validation)
    jobs = plan["jobs"]
    data.write_new(runtime / "jobs.yaml", jobs)
    backend = load_backend()
    budgets = [{"output": job["output"], "design_name": "Model",
                "path_budget": backend.require_windows_result_path_budget(root / job["output"], "Model")}
               for job in jobs]
    if any(row["path_budget"].get("accepted") is not True for row in budgets):
        raise ValueError("Warm output path exceeds the Windows result path budget")
    data.write_new(runtime / "path-budget-report.yaml", {"schema": "metaclaw.hfss-worker-path-budgets/1",
                   "helper_sha256": code_identity["helper_sha256"], "jobs": budgets})
    files = {path.relative_to(runtime).as_posix(): q.sha(path) for path in sorted(runtime.rglob("*")) if path.is_file()}
    data.write_new(runtime / "warm-input-manifest.yaml", {"schema": batch_worker.WARM_MANIFEST_SCHEMA,
                   "encoding": protocol.ENCODING, "preparation_only": True,
                   "code_identity_sha256": code_identity["sha256"], "files": files})
    config = batch_worker.validate_warm_inputs(root, code_identity)
    result = {"worker_root": str(root), "manifest_sha256": q.sha(config["manifest_path"]),
              "source_identity": source_identity, "source_sha256": q.sha(source), "job_count": len(jobs),
              "native_launched": False, "state": "warm_bound_inputs", "preparation_only": True,
              "code_identity_sha256": code_identity["sha256"], "per_export_snapshot_sealed": False}
    data.write_new(root / "package.yaml", result)
    return result


def _same_process(pid, creation_time):
    if type(pid) is not int or pid <= 0 or creation_time is None:
        return False
    try:
        return psutil.Process(pid).create_time() == creation_time
    except psutil.NoSuchProcess:
        return False


def _acquire_lock(path, owner):
    for attempt in range(2):
        try:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(owner, stream)
            return
        except FileExistsError:
            try:
                with path.open(encoding="utf-8") as stream:
                    existing = json.load(stream)
                    modified = os.fstat(stream.fileno()).st_mtime
            except FileNotFoundError:
                if attempt == 0:
                    continue
                raise
            except (ValueError, UnicodeError) as error:
                # A competing owner may still be writing the exclusive file.
                raise RuntimeError("Another warm host owns this directory") from error
            if attempt or _same_process(existing["pid"], existing["creation_time"]):
                raise RuntimeError("Another warm host owns this directory")
            # Concurrent Windows hosts must target the same create-only rename
            # so a second contender cannot move the replacement owner's lock.
            stamp = datetime.fromtimestamp(modified, timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            try:
                path.rename(path.with_name(f"{path.name}.stale-{stamp}"))
            except (FileNotFoundError, FileExistsError):
                pass


def _run_license(output_path):
    repository = Path(__file__).resolve().parents[4]
    script = repository / "skills/hfss-desktop-pyaedt/scripts/license_gate_v242.ps1"
    stamp = output_path.stem.removeprefix("license-")
    command = [
        "powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
        "-File", str(script), "-OutputPath", str(output_path), "-RunId", f"warm-{stamp}",
        "-InputSha256", batch_worker.sha(__file__), "-RunnerSha256", batch_worker.sha(batch_worker.__file__),
    ]
    with (output_path.parent / "host.log").open("a", encoding="utf-8") as log:
        completed = subprocess.run(command, timeout=180, creationflags=subprocess.CREATE_NO_WINDOW,
                                   stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        raise RuntimeError("Warm host licence receipt is not accepted")


def _start_desktop(host_dir):
    if sys.version_info[:3] != (3, 11, 7) or importlib.metadata.version("pyaedt") != "1.0.1":
        raise RuntimeError("Configured CPython/PyAEDT runtime tuple mismatch")
    for key in ("PYAEDT_PROCESS_ID", "PYAEDT_DESKTOP_PORT", "PYAEDT_SCRIPT_OBJECT", "PYAEDT_DOC_GENERATION"):
        if os.environ.get(key):
            raise RuntimeError("Session redirection is present: " + key)
    if batch_worker.sha(batch_worker.AEDT_EXE) != batch_worker.AEDT_SHA256:
        raise RuntimeError("Unexpected AEDT executable build")
    os.environ["PYAEDT_USE_PRE_GRPC_ARGS"] = "True"
    from ansys.aedt.core import Desktop
    from ansys.aedt.core.generic.settings import settings

    settings.use_grpc_api = True
    settings.grpc_secure_mode = settings.grpc_local = settings.grpc_listen_all = False
    settings.enable_screen_logs = settings.enable_error_handler = settings.release_on_exception = False
    settings.desktop_launch_timeout = 60
    settings.aedt_log_file = str(host_dir / "batch.log")
    from . import process_scan
    preexisting = set(process_scan.native_desktop_pids())
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    desktop = Desktop(version="2024.2", new_desktop=True, non_graphical=True,
                      close_on_exit=True, machine="127.0.0.1", port=port)
    process = psutil.Process(desktop.aedt_process_id)
    executable = process.exe()
    if (process.pid in preexisting or Path(executable).resolve() != batch_worker.AEDT_EXE.resolve()
            or os.getpid() not in [p.pid for p in process.parents()]):
        raise RuntimeError("Desktop ownership mismatch")
    if desktop.port != port or str(desktop.aedt_version_id) != "2024.2":
        desktop.release_desktop(close_projects=True, close_on_exit=True)
        raise RuntimeError("Desktop port/version differs from the requested binding")
    return desktop, {"pid": process.pid, "creation_time": process.create_time(), "executable": executable,
                     "port": desktop.port, "version": desktop.aedt_version_id}


def _run_job(run_root, context):
    from . import project_preparation

    with project_preparation.prepare_only_native_calls(run_root):
        return batch_worker.run(run_root, warm=context)


def _validate_job(config):
    if len(config["jobs"]) != 1 or config["runtime_version"] != "2024.2":
        raise ValueError("Generic project CLI requires one v242 construction job")
    if config["manifest"].get("preparation_only") is not True:
        raise ValueError("Worker was not staged with the preparation-only native fence")


def _release_desktop(desktop, lease, *, clock, sleep, poll_seconds):
    result = {"release": False}
    try:
        batch_worker.owned_process(psutil, lease)
        result["release"] = bool(desktop.release_desktop(close_projects=True, close_on_exit=True))
    except psutil.NoSuchProcess:
        pass
    except Exception as error:
        result["release_error"] = str(error)

    try:
        deadline = clock() + 60
        while _same_process(lease["pid"], lease["creation_time"]):
            remaining = deadline - clock()
            if remaining <= 0:
                break
            sleep(min(poll_seconds, remaining))
        if _same_process(lease["pid"], lease["creation_time"]):
            process = batch_worker.owned_process(psutil, lease)
            process.terminate()
            process.wait(timeout=poll_seconds)
    except (psutil.NoSuchProcess, psutil.TimeoutExpired):
        pass
    except Exception as error:
        result["termination_error"] = str(error)
    try:
        result["licence_seat_released_by_process_exit"] = not _same_process(lease["pid"], lease["creation_time"])
    except (psutil.AccessDenied, OSError) as error:
        result.update(licence_seat_released_by_process_exit=False, process_exit_error=str(error))
    return result


def serve(host_dir, *, idle_seconds=DEFAULT_IDLE_SECONDS, max_jobs=DEFAULT_MAX_JOBS,
          max_lifetime_seconds=DEFAULT_MAX_LIFETIME_SECONDS, job_timeout_seconds=DEFAULT_JOB_TIMEOUT_SECONDS,
          keepalive=True, license_runner=None, desktop_factory=None, hfss_factory=None, run_job=None,
          clock=time.monotonic, sleep=time.sleep, poll_seconds=0.2, timer_factory=threading.Timer) -> dict:
    began, started_utc = clock(), _utc()
    host = Path(host_dir)
    if not host.is_absolute():
        raise ValueError("Warm host directory must be absolute")
    queue = host / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    lock = host / "host.lock"
    owner = {"pid": os.getpid(), "creation_time": psutil.Process().create_time()}
    _acquire_lock(lock, owner)

    receipt = host / f"license-{_stamp()}.yaml"
    record = {
        "schema": SCHEMA_HOST, "host_pid": owner["pid"], "host_creation_time": owner["creation_time"],
        "lease": None, "license_receipt": str(receipt), "keepalive_names": [],
        "keepalive_insert_seconds": None, "started_utc": started_utc, "desktop_ready_seconds": None,
        "idle_seconds": idle_seconds, "max_jobs": max_jobs, "max_lifetime_seconds": max_lifetime_seconds,
        "job_timeout_seconds": job_timeout_seconds, "jobs_done": 0, "last_job_utc": None,
        "code_identity": None,
    }
    desktop = None
    lease = None
    stop_reason = None

    def state(value, **fields):
        record.update(state=value, **fields)
        batch_worker.atomic_yaml(host / "host.yaml", record)

    try:
        state("starting")
        (host / "host.log").touch()
        # SKL-002 decision 56: verify and compile the construction code once;
        # every export binds this identity instead of sealing a snapshot.
        helper = _load_host_helper()
        code_identity = host_code_identity(helper=helper)
        batch_worker.atomic_yaml(host / "code-identity.yaml", code_identity)
        record["code_identity"] = _identity_summary(code_identity)
        try:
            (license_runner if license_runner is not None else _run_license)(receipt)
            if batch_worker.read_data(receipt).get("success") is not True:
                raise RuntimeError("Warm host licence receipt is not accepted")
        except Exception as error:
            state("licence_failed", error=str(error))
            raise
        desktop, lease = desktop_factory() if desktop_factory is not None else _start_desktop(host)
        record["lease"] = lease
        names = frozenset()
        if keepalive:
            if hfss_factory is None:
                from ansys.aedt.core import Hfss
                hfss_factory = Hfss
            path = host / "keepalive" / f"{KEEPALIVE_PROJECT}.aedt"
            path.parent.mkdir(exist_ok=True)
            inserting = clock()
            keepalive_hfss = hfss_factory(
                version="2024.2", project=str(path), design="Keepalive", solution_type="DrivenModal",
                non_graphical=True, new_desktop=False, close_on_exit=False, machine="127.0.0.1",
                port=desktop.port, aedt_process_id=desktop.aedt_process_id,
            )
            if (keepalive_hfss.desktop_class.aedt_process_id != lease["pid"]
                    or keepalive_hfss.oproject.GetName() != KEEPALIVE_PROJECT):
                raise RuntimeError("Keepalive project did not bind to the owned Desktop")
            record["keepalive_insert_seconds"] = clock() - inserting
            names = frozenset({KEEPALIVE_PROJECT})
        last_job_end = clock()
        state("ready", keepalive_names=sorted(names), desktop_ready_seconds=last_job_end - began)

        def job_timed_out():
            try:
                try:
                    state("broken", stop_reason="job_timeout")
                finally:
                    batch_worker.owned_process(psutil, lease).terminate()
            finally:
                os._exit(3)

        while True:
            now = clock()
            if (host / "STOP").exists():
                stop_reason = "stop_requested"
            elif record["jobs_done"] >= max_jobs:
                stop_reason = "max_jobs"
            elif now - began >= max_lifetime_seconds:
                stop_reason = "max_lifetime"
            elif now - last_job_end >= idle_seconds:
                stop_reason = "idle_timeout"
            if stop_reason is not None:
                break

            request_path = min(queue.glob("*.request.json"), default=None)
            if request_path is None:
                sleep(poll_seconds)
                continue
            job_id = request_path.name.removesuffix(".request.json")
            claimed_path = queue / f"{job_id}.claimed.json"
            os.replace(request_path, claimed_path)
            state("busy")
            export_index = record["jobs_done"] + 1
            context = WarmContext(desktop, lease, str(receipt), names, export_index, code_identity, helper,
                                  lambda identity=code_identity: verify_code_identity(identity))
            job_began, job_started_utc = clock(), _utc()
            run_root, report, error = None, None, None
            watchdog_lock = threading.Lock()
            finished = threading.Event()

            def on_timeout(lock=watchdog_lock, done=finished):
                with lock:
                    if not done.is_set():
                        job_timed_out()

            timer = timer_factory(job_timeout_seconds, on_timeout)
            timer.start()
            try:
                request = _read_json(claimed_path)
                run_root = Path(request["run_root"])
                if not run_root.is_absolute() or type(request["client_pid"]) is not int:
                    raise ValueError("Warm request requires an absolute run root and integer client pid")
                admit_warm_job(run_root, code_identity)
                with (host / "host.log").open("a", encoding="utf-8") as log, redirect_stdout(log):
                    report = (run_job if run_job is not None else _run_job)(run_root, context)
            except Exception as failure:
                error = str(failure)
            finally:
                with watchdog_lock:
                    finished.set()
                    timer.cancel()

            accepted = bool(report and report.get("status") == "completed" and not report.get("warm_desktop_broken"))
            if not accepted and error is None:
                outcome = report or {}
                error = (outcome.get("warm_close_error") or outcome.get("error")
                         or f"Warm job ended with status {outcome.get('status')}")
            last_job_end, job_finished_utc = clock(), _utc()
            record.update(jobs_done=export_index, last_job_utc=job_finished_utc)
            _atomic_json(queue / f"{job_id}.result.json", {
                "schema": SCHEMA_RESULT, "id": job_id, "run_root": str(run_root) if run_root else None,
                "accepted": accepted, "error": error, "export_index": export_index,
                "job_seconds": last_job_end - job_began, "started_utc": job_started_utc,
                "finished_utc": job_finished_utc,
                "native_report_path": str(run_root / "native-report.yaml") if run_root else None,
                "code_identity_sha256": code_identity["sha256"],
            })
            if not accepted:
                stop_reason = "job_failed"
                break
            state("ready")
    except BaseException as error:
        if record.get("state") != "licence_failed":
            stop_reason = "host_error"
            record["error"] = str(error)
            if desktop is None:
                state("broken", stop_reason=stop_reason)
        raise
    finally:
        try:
            if desktop is not None:
                try:
                    state("releasing", stop_reason=stop_reason)
                finally:
                    release = _release_desktop(desktop, lease, clock=clock, sleep=sleep, poll_seconds=poll_seconds)
                    state("broken" if stop_reason in {"job_failed", "host_error"} else "released",
                          released_utc=_utc(), **release)
        finally:
            lock.unlink()
    return record


def host_status(host_dir) -> dict | None:
    try:
        record = batch_worker.read_data(Path(host_dir) / "host.yaml")
    except FileNotFoundError:
        return None
    lease = record.get("lease") or {}
    try:
        record["alive"] = (_same_process(record.get("host_pid"), record.get("host_creation_time"))
                           and _same_process(lease.get("pid"), lease.get("creation_time")))
    except (psutil.AccessDenied, OSError):
        record["alive"] = False
    return record


def submit(host_dir, run_root, *, timeout_seconds, sleep=time.sleep, clock=time.monotonic) -> dict:
    status = host_status(host_dir)
    if not status or not status["alive"] or status["state"] not in {"ready", "busy"}:
        raise WarmHostUnavailable("Warm Desktop host is unavailable")
    root = Path(run_root)
    if not root.is_absolute():
        raise ValueError("Warm request requires an absolute run root")
    queue = Path(host_dir) / "queue"
    job_id = f"{_stamp()}-{uuid.uuid4().hex}"
    _atomic_json(queue / f"{job_id}.request.json", {"run_root": str(root), "client_pid": os.getpid()})
    result = queue / f"{job_id}.result.json"
    deadline = clock() + timeout_seconds
    while True:
        try:
            return _read_json(result)
        except FileNotFoundError:
            pass
        status = host_status(host_dir)
        if not status or not status["alive"]:
            reason = "Warm Desktop host died while waiting for the export"
        elif clock() >= deadline:
            reason = "Timed out waiting for warm Desktop export"
        else:
            sleep(min(0.2, max(0, deadline - clock())))
            continue
        try:
            return _read_json(result)
        except FileNotFoundError:
            try:
                with (root / "STOP").open("x"):
                    pass
            except FileExistsError:
                pass
            raise RuntimeError(reason) from None


def run_staged_warm(run_root, *, host_dir, timeout_seconds=600) -> dict:
    began = time.perf_counter()
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 86400:
        raise ValueError("Preparation timeout must be an integer in 1..86400 seconds")
    root = batch_worker.no_reparse(Path(run_root)).resolve(strict=True)
    identity = (host_status(host_dir) or {}).get("code_identity")
    if not isinstance(identity, dict) or not isinstance(identity.get("sha256"), str):
        raise WarmHostUnavailable("Warm Desktop host has no startup code identity")
    config = batch_worker.validate_warm_inputs(root, identity)
    _validate_job(config)
    package = batch_worker.read_data(root / "package.yaml")
    if package.get("preparation_only") is not True:
        raise ValueError("Worker was not staged with the preparation-only native fence")
    for name in ("native-report.yaml", "prepare-only-trace.yaml"):
        if (root / name).exists():
            raise FileExistsError("Preparation attempt already exists; use a fresh run root")
    result = submit(host_dir, root, timeout_seconds=timeout_seconds)
    wait_seconds = time.perf_counter() - began
    if result.get("accepted") is not True:
        raise RuntimeError(f"Warm native construction failed: {result.get('error')}")

    native = batch_worker.read_data(root / "native-report.yaml")
    trace = batch_worker.read_data(root / "prepare-only-trace.yaml")
    jobs = native.get("jobs", [])
    native_lease = native.get("lease") or {}
    host_lease = (host_status(host_dir) or {}).get("lease") or {}
    if (native.get("status") != "completed" or native.get("phase") != "finished"
            or native.get("release") is not False or native.get("warm_desktop_retained") is not True
            or native.get("warm_projects_closed") is not True
            or any(key not in host_lease or native_lease.get(key) != host_lease[key] for key in ("pid", "creation_time"))
            or (native.get("warm_desktop") or {}).get("code_identity_sha256") != identity["sha256"]
            or len(jobs) != 1 or jobs[0].get("status") != "built_saved_reopened"
            or trace.get("schema") != "metaclaw.hfss.prepare-only-trace/1" or trace.get("accepted") is not True
            or trace.get("analyze_calls") != 0 or trace.get("blocked_analysis_attempts") != []):
        raise RuntimeError("Native save/reopen/warm retention and zero-analysis evidence did not all pass")
    case = batch_worker.read_data(batch_worker.contained(root, jobs[0]["report_path"]))
    output = batch_worker.contained(root, jobs[0]["output"])
    if (case.get("source_identity") != config["jobs"][0]["source_identity"]
            or case.get("saved_project_closed") is not True or case.get("fresh_native_open_returned_project") is not True
            or case.get("status") != "built_saved_reopened" or not output.is_file() or output.stat().st_size <= 0):
        raise RuntimeError("Per-project native construction/save/fresh-reopen proof is incomplete")
    return {"schema": "metaclaw.hfss.project-preparation-command/1", "accepted": True,
            "status": "prepared_saved_reopened", "project_path": str(output),
            "case_receipt_path": str(root / jobs[0]["report_path"]),
            "native_report_path": str(root / "native-report.yaml"), "analyze_calls": 0,
            "native_reopened": True, "owned_desktop_released": False, "warm_desktop_retained": True,
            "native_launched_this_export": False, "solve_requested": False, "solved": False,
            "scientifically_qualified": False,
            "code_identity_sha256": identity["sha256"], "per_export_snapshot_sealed": False,
            "phases": {"stage_and_submit_wait_seconds": wait_seconds, "worker_startup_seconds": native.get("startup_seconds"),
                       "single_working_design_insert_seconds": (native.get("single_working_design") or {}).get("cold_insert_seconds"),
                       "case_seconds": jobs[0].get("elapsed_seconds"), "worker_total_seconds": native.get("total_seconds"),
                       "host_job_seconds": result["job_seconds"]}}


def export_package_warm(package, output, run_root, *, host_dir, timeout_seconds=600) -> dict:
    from simulation import canonical_project_pipeline

    require = canonical_project_pipeline.require
    require(type(timeout_seconds) is int and 1 <= timeout_seconds <= 600,
            "Native preparation budget exceeds its explicit ceiling")
    target, root = Path(output), Path(run_root)
    require(target.is_absolute() and target.suffix.lower() == ".aedt" and not target.exists(),
            "New absolute AEDT output required")
    receipt_path = Path(str(target) + ".preparation.json")
    require(target.parent.is_dir() and not receipt_path.exists(), "Existing output parent and fresh receipt required")
    require(root.is_absolute() and not root.exists(), "New short absolute native run root required")
    expected = canonical_project_pipeline.recompile(package)
    repository = Path(__file__).resolve().parents[4]
    simir_path = target.with_suffix(".simir.json")
    with simir_path.open("x", encoding="utf-8") as stream:
        json.dump(expected["simir"], stream, allow_nan=False, indent=2)
    status = host_status(host_dir)
    if not status or not status.get("alive") or status.get("state") not in {"ready", "busy"}:
        raise WarmHostUnavailable("Warm Desktop host is unavailable")
    identity = status.get("code_identity")
    if not isinstance(identity, dict) or not isinstance(identity.get("sha256"), str):
        raise WarmHostUnavailable("Warm Desktop host has no startup code identity")
    began = time.perf_counter()
    with redirect_stdout(sys.stderr):
        # SKL-002 decision 56: bind inputs to the host's startup code; no snapshot.
        stage_warm(simir_path, root, source_identity="canonical-project:" + str(target),
                   code_identity=identity, repository_root=repository)
        stage_seconds = time.perf_counter() - began
        native = run_staged_warm(root, host_dir=host_dir, timeout_seconds=timeout_seconds)
    require(native.get("accepted") is True and native.get("status") == "prepared_saved_reopened"
            and native.get("analyze_calls") == 0 and native.get("native_reopened") is True
            and native.get("warm_desktop_retained") is True, "Native preparation proof is incomplete")
    prepared = Path(native["project_path"])
    require(prepared.is_file() and prepared.stat().st_size > 0, "Native project file is absent")
    from metaclaw_core.aedt_edit.document import AedtDocument

    payload = prepared.read_bytes()
    AedtDocument(payload).select(("AnsoftProject", "HFSSModel"))
    temporary = target.with_name("." + target.name + "." + uuid.uuid4().hex + ".publish")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    result = {"schema": "metaclaw.canonical-project-artifact/1", "accepted": True,
              "status": "prepared_saved_reopened", "project_path": str(target), "receipt_path": str(receipt_path),
              "native_launches": 0, "analyze_calls": 0, "mesh_generation_calls": 0,
              "native_open_checked_this_delivery": True, "owned_desktop_released": False,
              "warm_desktop_retained": True, "file_backend": "canonical-hfss-prepare-warm",
              "code_identity_sha256": identity["sha256"], "code_binding": "warm-host-startup",
              "per_export_snapshot_sealed": False,
              "elapsed_seconds": time.perf_counter() - began, "phases": dict(native["phases"], stage_seconds=stage_seconds),
              "native_preparation": native, "limitations": expected.get("limitations", []),
              "canonical_model_id": (expected["canonical"].get("id") or expected["canonical"].get("candidate_id")
                                     or expected["canonical"].get("design_id")),
              "generation": expected.get("generation"), "adapter_options": expected["adapter_options"],
              "solve_requested": False, "scientifically_qualified": False}
    with receipt_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("serve")
    command.add_argument("--host-dir", required=True, type=Path)
    command.add_argument("--idle-seconds", type=int, default=DEFAULT_IDLE_SECONDS)
    command.add_argument("--max-jobs", type=int, default=DEFAULT_MAX_JOBS)
    command.add_argument("--job-timeout-seconds", type=int, default=DEFAULT_JOB_TIMEOUT_SECONDS)
    command.add_argument("--no-keepalive", action="store_true")
    args = parser.parse_args(argv)
    try:
        record = serve(args.host_dir, idle_seconds=args.idle_seconds, max_jobs=args.max_jobs,
                       job_timeout_seconds=args.job_timeout_seconds, keepalive=not args.no_keepalive)
    except Exception as error:
        try:
            record = batch_worker.read_data(args.host_dir / "host.yaml")
        except (OSError, ValueError):
            record = {}
        if record.get("host_pid") != os.getpid() or record.get("state") not in {"licence_failed", "broken"}:
            print(str(error), file=sys.stderr)
            return 1
    print(json.dumps(record, allow_nan=False))
    return 0 if record["state"] == "released" else 1


if __name__ == "__main__":
    raise SystemExit(main())
