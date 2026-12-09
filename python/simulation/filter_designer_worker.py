"""Persistent JSON-lines transport for the installed Filter Designer service.

The suite supplies numpy/scipy and the source closure beside this module. This
adapter preserves the Flask YAML bodies and service fidelity/provenance rules;
it implements no physics and never imports the Flask composition root.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import importlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
import types
from typing import Any

SCHEMA = "metaclaw.filter-designer-worker/1"
PREFIX = "/api/filter/designer/"
HARP_UNAVAILABLE = "HARP Rust two-port worker is not part of the installed suite"
MAX_LINE_BYTES = 2 * 1024 * 1024
_OWNER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,127}\Z")


def _bundle_origins(root: Path) -> None:
    """Reject missing or externally resolved product sources before import.

    Isolated Python still processes installation-owned .pth files. Every
    product package and its package search locations must belong to this
    bundle, even when an older installed application is importable elsewhere.
    """
    names = ("filterlib", "metaclaw_core", "metaclaw_solvers",
             "filter_designer_service", "filter_designer_store")
    for name in names:
        spec = importlib.util.find_spec(name)
        if spec is None:
            raise ImportError(f"{name} is missing from the Filter Designer package root")
        locations = [spec.origin, *(spec.submodule_search_locations or ())]
        if any(location is None or not Path(location).resolve().is_relative_to(root)
               for location in locations):
            raise ImportError(f"{name} resolves outside the Filter Designer package root")


def _packages() -> None:
    """Bind canonical simulation imports to the validated flat suite layout."""
    root = Path(__file__).resolve().parent
    _bundle_origins(root)
    if "simulation" not in sys.modules:
        package = types.ModuleType("simulation")
        package.__path__ = [str(root)]
        package.__package__ = "simulation"
        package.__spec__ = importlib.machinery.ModuleSpec("simulation", loader=None, is_package=True)
        package.__spec__.submodule_search_locations = package.__path__
        sys.modules["simulation"] = package
    elif any(not Path(location).resolve().is_relative_to(root)
             for location in sys.modules["simulation"].__path__):
        raise ImportError("simulation resolves outside the Filter Designer package root")


class Worker:
    """Dispatch protocol requests through the existing owner-scoped service."""

    def __init__(self, root: Path) -> None:
        # The Rust host supplies the installation-owned data directory via --root.
        # Bind both the service's output paths and the native worker's containment
        # root before either module is imported. Direct source imports keep their
        # development default; an explicit operator override remains authoritative.
        os.environ.setdefault("METACLAW_FILTER_HARP_EXPERIMENT_ROOT", str(root / "harp"))
        _packages()
        importlib.import_module("numpy")
        importlib.import_module("scipy")
        self.api = importlib.import_module("simulation.filter_designer_service")
        self.yaml = importlib.import_module("metaclaw_core.yaml_io")
        _bundle_origins(Path(__file__).resolve().parent)
        self.service = self.api.FilterDesignerService(root)
        # HARP availability is the Rust two-port worker's presence, not a Python solver.
        try:
            importlib.import_module("simulation.filterlib.designer.harp_adapter")._worker_path()
        except (ImportError, OSError):
            self.harp_available = False
        else:
            self.harp_available = True

    def _response(self, request_id: int | None, status: int, payload: Any,
                  *, content_type: str = "application/yaml; charset=utf-8", headers: dict | None = None,
                  raw: bool = False) -> dict:
        if raw:
            body = payload.encode("utf-8") if isinstance(payload, str) else payload
        else:
            body = self.yaml.dumps(self.api._json_safe(payload), max_bytes=64 * 1024 * 1024).encode("utf-8")
        return {"id": request_id, "status": status, "content_type": content_type,
                "headers": {"Cache-Control": "no-store", **({} if raw else {"Vary": "Accept"}),
                            **(headers or {})},
                "body_b64": base64.b64encode(body).decode("ascii")}

    def error(self, request_id: int | None, status: int, message: str) -> dict:
        """Return a YAML error without breaking the JSON-lines stream."""
        return self._response(request_id, status, {"error": message})

    def occupied(self) -> bool:
        """True while any job thread still executes; a terminal state alone is not exit."""
        with self.service._lock:
            jobs = list(self.service._jobs.values())
        return any(job.get("thread") is not None and job["thread"].is_alive() for job in jobs)

    def handle(self, request: Any) -> dict:
        """Validate one envelope and preserve Flask service status mapping."""
        # Host-only probe: the host forwards browser GET/POST only, so this is unreachable from HTTP.
        if (isinstance(request, dict) and request.get("method") == "OCCUPANCY"
                and type(request.get("id")) is int):
            return {"id": request["id"], "status": 200, "content_type": "application/json",
                    "headers": {}, "body_b64": ""}
        required = ("method", "path", "query", "owner", "content_type", "body_b64")
        if (not isinstance(request, dict) or type(request.get("id")) is not int
                or any(not isinstance(request.get(key), str) for key in required)
                or request["method"] not in ("GET", "POST")
                or not _OWNER.fullmatch(request["owner"])):
            return self.error(None, 400, "Invalid worker request")
        request_id = request["id"]
        try:
            raw = base64.b64decode(request["body_b64"], validate=True)
        except (ValueError, binascii.Error):
            return self.error(None, 400, "Invalid worker request body_b64")
        try:
            if len(raw) > self.api.MAX_REQUEST_BYTES:
                raise self.api.DesignerRequestError("Request body is too large", 413)
            return self._dispatch(request_id, request, raw)
        except self.api.DesignerRequestError as exc:
            return self._response(request_id, exc.status, {**exc.extra, "error": str(exc)})
        except Exception:
            traceback.print_exc(file=sys.stderr)
            return self.error(request_id, 503, "Filter Designer worker request failed")

    def _dispatch(self, request_id: int, request: dict, raw: bytes) -> dict:
        path, method, owner = request["path"], request["method"], request["owner"]
        if not path.startswith(PREFIX):
            return self.error(request_id, 404, "Unknown Filter Designer route")
        route = path[len(PREFIX):]
        service = self.service
        if method == "GET" and route == "capabilities":
            result = service.capabilities()
            if not self.harp_available:
                details = {"available": False, "status": "unavailable", "reason": HARP_UNAVAILABLE}
                result["harp"] = details
                for fidelity in result["fidelities"]:
                    if fidelity["fidelity"] == "full_wave_harp":
                        fidelity.update(details)
        elif method == "GET" and route in ("jobs", "runs"):
            result = getattr(service, f"list_{route}")(owner)
        elif method == "GET" and re.fullmatch(r"(jobs|runs)/[^/]+", route):
            kind, item = route.split("/")
            result = getattr(service, "get_job" if kind == "jobs" else "get_run")(item, owner)
        elif method == "POST" and re.fullmatch(r"jobs/[^/]+/cancel", route):
            result = service.cancel_job(route.split("/")[1], owner)
        elif method == "POST" and route in (
                "interpret", "candidates", "synthesize", "layout", "edit", "evaluate", "optimize", "export"):
            payload = self.api.request_body(lambda: raw, len(raw))
            if route == "export":
                body, mime, filename = service.export(payload, owner)
                return self._response(request_id, 200, body, content_type=mime, raw=True,
                                      headers={"Content-Disposition": f'attachment; filename="{filename}"',
                                               "X-Content-Type-Options": "nosniff"})
            action = getattr(service, route)
            result = action(payload, owner) if route in ("evaluate", "optimize") else action(payload)
        else:
            return self.error(request_id, 404, "Unknown Filter Designer route")
        status = result.pop("_status", 200) if isinstance(result, dict) else 200
        return self._response(request_id, status, result)

    def close(self) -> None:
        """Cancel owned work before exit; SQLite connections are per operation."""
        with self.service._lock:
            jobs = list(self.service._jobs.values())
        for job in jobs:
            if job["state"] not in self.api.TERMINAL_JOB_STATES:
                self.service.cancel_job(job["job_id"], job["owner"])
        deadline = time.monotonic() + 10.0
        for job in jobs:
            thread = job.get("thread")
            if thread is not None:
                thread.join(max(0.0, deadline - time.monotonic()))


def main() -> int:
    """Run the isolated suite protocol until stdin EOF (no HTTP listener)."""
    sys.dont_write_bytecode = True
    # Keep even native writes to fd 1 away from the protocol channel.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    def send(value: dict) -> None:
        output.write((json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8"))
        output.flush()

    worker = None
    try:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--root", required=True, type=Path)
        args = parser.parse_args()
        if not args.root.is_absolute():
            raise ValueError("--root must be an absolute data directory")
        worker = Worker(args.root)
    except (Exception, SystemExit) as exc:
        traceback.print_exc(file=sys.stderr)
        send({"schema": SCHEMA, "ready": False, "error": str(exc)})
        return 1
    send({"schema": SCHEMA, "ready": True, "pid": os.getpid()})
    try:
        while True:
            line = sys.stdin.buffer.readline(MAX_LINE_BYTES + 1)
            if not line:
                break
            if len(line) > MAX_LINE_BYTES:
                while not line.endswith(b"\n"):
                    line = sys.stdin.buffer.readline(MAX_LINE_BYTES + 1)
                    if not line:
                        break
                send(worker.error(None, 413, "Worker request line is too large"))
                continue
            try:
                request = json.loads(line.decode("utf-8"),
                                     parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            except (ValueError, UnicodeError, RecursionError):
                send(worker.error(None, 400, "Invalid worker JSON request"))
                continue
            response = worker.handle(request)
            response["occupied"] = worker.occupied()
            send(response)
    finally:
        worker.close()
        output.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
