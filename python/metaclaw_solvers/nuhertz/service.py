"""Synchronous, serialized native synthesis with a disposable owned worker."""
from __future__ import annotations

from contextlib import contextmanager
from metaclaw_core import yaml_io
import os
from pathlib import Path
import tempfile
import threading
import time

from metaclaw_core.owned_process import popen

from .discovery import INSTALLATION_ROOT, PYTHON_ROOT, discover_runtime
from .native import validate_native_result
from .spec import MAX_INPUT_BYTES, MAX_RESULT_BYTES, NuhertzError, validate_spec

TIMEOUT_SECONDS = 90
MAX_LOG_BYTES = 256 * 1024
WORK_ROOT = INSTALLATION_ROOT / "tmp" / "nuhertz"
_SERVICE_LOCK = threading.Lock()


@contextmanager
def _job_lock():
    if not _SERVICE_LOCK.acquire(blocking=False):
        raise NuhertzError("busy", "Another Nuhertz design is running. Try again when it completes.", 429)
    lock_file = None
    locked = False
    try:
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        # Retain this one-byte lock file. Deleting it would permit two server
        # processes to hold locks on different files with the same pathname.
        lock_file = (WORK_ROOT / "service.lock").open("a+b")
        if lock_file.seek(0, os.SEEK_END) == 0:
            lock_file.write(b"\0")
            lock_file.flush()
        lock_file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError as exc:
            raise NuhertzError("busy", "Another local runtime is using Nuhertz. Try again when it completes.", 429) from exc
        yield
    finally:
        try:
            if lock_file is not None:
                try:
                    if locked:
                        lock_file.seek(0)
                        if os.name == "nt":
                            import msvcrt
                            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            import fcntl
                            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                finally:
                    lock_file.close()
        finally:
            _SERVICE_LOCK.release()


REQUEST_SCHEMA = "metaclaw.nuhertz-worker-request/2.0"
RESULT_SCHEMA = "metaclaw.nuhertz-worker-result/2.0"


def _result_document(result):
    return {"schema": RESULT_SCHEMA, "result": result}


def _run_worker(spec, runtime):
    try:
        request = yaml_io.dumps({"schema": REQUEST_SCHEMA, "spec": spec,
                                 "aedt_version": runtime.aedt_version,
                                 "aedt_root": str(runtime.aedt_root)},
                                max_bytes=MAX_INPUT_BYTES).encode("utf-8")
    except yaml_io.YamlError as exc:
        raise NuhertzError("invalid_spec", "Nuhertz request is not bounded YAML.") from exc
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env[f"ANSYSEM_ROOT{runtime.aedt_version[2:4]}{runtime.aedt_version[-1]}"] = str(runtime.aedt_root)
    command = [str(runtime.python), "-E", "-s", "-u", "-m", "metaclaw_solvers.nuhertz.worker"]
    # File handles allow the shared Windows Job Object launcher to own the
    # process tree before the interpreter begins. Files are removed on exit.
    with tempfile.TemporaryFile(dir=WORK_ROOT) as input_file, \
            tempfile.TemporaryFile(dir=WORK_ROOT) as output_file, \
            tempfile.TemporaryFile(dir=WORK_ROOT) as log_file:
        input_file.write(request)
        input_file.seek(0)
        with popen(command, cwd=PYTHON_ROOT, env=env, stdin=input_file,
                   stdout=output_file, stderr=log_file) as process:
            deadline = time.monotonic() + TIMEOUT_SECONDS
            while True:
                if os.fstat(output_file.fileno()).st_size > MAX_RESULT_BYTES or os.fstat(log_file.fileno()).st_size > MAX_LOG_BYTES:
                    raise NuhertzError("output_limit", "Nuhertz worker exceeded its bounded output limit.", 502)
                return_code = process.poll()
                if return_code is not None:
                    break
                if time.monotonic() >= deadline:
                    raise NuhertzError("timeout", "Nuhertz synthesis exceeded the 90-second deadline; the worker was stopped.", 504)
                time.sleep(.05)
            output_file.seek(0)
            payload = output_file.read(MAX_RESULT_BYTES + 1)
            if len(payload) > MAX_RESULT_BYTES or os.fstat(log_file.fileno()).st_size > MAX_LOG_BYTES:
                raise NuhertzError("output_limit", "Nuhertz worker exceeded its bounded output limit.", 502)
        # Closing process ownership also removes any unexpected descendants.
        try:
            document = yaml_io.loads(payload, max_bytes=MAX_RESULT_BYTES)
            if (type(document) is not dict or set(document) != {"schema", "result"}
                    or document.get("schema") != RESULT_SCHEMA):
                raise ValueError("Worker result envelope is invalid")
            result = document["result"]
        except (ValueError, UnicodeError) as exc:
            raise NuhertzError("native_failure", "Nuhertz worker did not return a valid result. Native initialization or synthesis failed.", 502) from exc
        if type(result) is dict and result.get("success") is False:
            error = result.get("error", {})
            allowed = {"native_failure", "native_result_invalid", "license_unavailable", "runtime_unavailable", "invalid_spec"}
            code = error.get("code") if type(error) is dict else None
            if code in allowed and isinstance(error.get("message"), str) and len(error["message"]) <= 1000:
                raise NuhertzError(code, error["message"], 503 if code in {"license_unavailable", "runtime_unavailable"} else 502)
        if return_code != 0:
            raise NuhertzError("native_failure", "Nuhertz worker exited unsuccessfully; no native result was accepted.", 502)
        return validate_native_result(result, spec, runtime.aedt_version)


def design_filter(raw):
    """Validate, discover and execute exactly one native design request.

    No fallback to the GUI, filterlib, HFSS, or a different Python interpreter.
    Unknown browser fields cannot alter executable selection or process limits.
    """
    spec = validate_spec(raw)
    try:
        with _job_lock():
            runtime = discover_runtime(spec["design_kind"])
            return _run_worker(spec, runtime)
    except NuhertzError:
        raise
    except OSError as exc:
        raise NuhertzError("runtime_unavailable", "The local runtime could not start or supervise the Nuhertz worker.", 503) from exc
