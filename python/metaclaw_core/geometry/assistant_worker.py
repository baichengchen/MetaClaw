"""JSON-lines worker for model-facing geometry tools (`metaclaw.geometry-worker/1`).

``python -m metaclaw_core.geometry.assistant_worker --root <dir>``

The transport is the Board Studio worker's (``metaclaw_board/worker.py``): one ready
greeting ``{schema, ready, pid}``, then one JSON request per line
``{id, method, path, query, owner, content_type, body_b64}`` answered by one line
``{id, status, content_type, headers, body_b64, occupied}``; the ``OCCUPANCY`` method is
answered at once. Routes (prefix ``/api/geometry/``):

- ``GET  capabilities`` (the body may carry the host's ``host_limits``, as for the board worker)
- ``GET  models``, ``POST models`` ``{name?, document?}``
- ``GET  models/<id>``
- ``POST models/<id>/assistant-tools``, ``POST models/<id>/assistant-call``
- ``POST models/<id>/undo``
- ``POST models/<id>/lower-to-harp-scene`` (SOL-004): the `lower_to_harp_scene` tool arguments;
  replies with a HARP scene request, status ``prepared_not_started`` (nothing is started)

Drafts live under ``--root`` (`drafts.DraftStore`). Nothing here solves or exports a file;
``check_model`` and the lowering may run the CAD kernel in a temporary folder (the lowering
also needs numpy in this interpreter). Standard library only (the
kernel, when used, runs in its own interpreter through `GeometryService`).
"""
from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
from pathlib import Path
import re
import sys
import traceback

from .. import materials
from ..tool_schema import ToolError
from . import assistant_tools as T, drafts

SCHEMA = "metaclaw.geometry-worker/1"
PREFIX = "/api/geometry/"
ASSISTANT_ROUTES = ("assistant-tools", "assistant-call")
LOWER_ROUTE = "lower-to-harp-scene"
MAX_REQUEST_BYTES = 8 << 20
MAX_REQUEST_LINE_BYTES = 12 << 20     # 8 MiB is 11,184,812 bytes of base64, plus a bounded envelope
MAX_RESPONSE_BYTES = 16 << 20
REQUEST_TIMEOUT_SECONDS = 120
_OWNER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,127}\Z")


class RequestError(ValueError):
    """A request the worker refuses with an HTTP status."""

    def __init__(self, message, status=400, kind="ValueError"):
        super().__init__(message)
        self.status, self.kind = status, kind


def _integer(value, what, low, high):
    if type(value) is not int or not low <= value <= high:
        raise RequestError(f"{what} must be an integer from {low} to {high}")
    return value


class GeometryWorkerService:
    """Route dispatch over a draft store; one toolbox per model."""

    HOST_LIMIT_KEYS = {"maximum_request_bytes": MAX_REQUEST_BYTES,
                       "maximum_response_bytes": MAX_RESPONSE_BYTES,
                       "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS}

    def __init__(self, root, service=None):
        root = Path(root)
        if not root.is_absolute():
            raise ValueError("--root must be an absolute data directory")
        root.mkdir(parents=True, exist_ok=True)
        self.root = root.resolve()
        self.store = drafts.DraftStore(self.root)
        self.service = service          # GeometryService (None: the default one)
        self.host_limits = {}

    def limit(self, key):
        """The limit in force: this worker's, lowered to the host's when the host sent one."""
        own, host = self.HOST_LIMIT_KEYS[key], self.host_limits.get(key)
        return own if host is None else min(own, host)

    def admit_host_limits(self, raw, content_type):
        """Read the host's bounds from a capabilities request body (empty: nothing changes)."""
        if not raw:
            return
        limits = self.payload(raw, content_type).get("host_limits")
        if not isinstance(limits, dict) or set(limits) - set(self.HOST_LIMIT_KEYS):
            raise RequestError("host_limits must be an object with keys from: " + ", ".join(self.HOST_LIMIT_KEYS))
        for key, value in limits.items():
            _integer(value, f"host_limits.{key}", 1, 2**63 - 1)
        self.host_limits = dict(limits)

    def toolbox(self, model_id):
        """The toolbox of one stored model (refused unless the model exists)."""
        self.store.load(model_id)
        return T.Toolbox(self.store, model_id, self.service)

    def capabilities(self):
        """The capabilities reply: schema, assistant surface, kernel availability and limits."""
        available, reason = T.Toolbox(self.store, None, self.service).kernel()
        return {"schema": SCHEMA, "ready": True,
                "assistant": {"routes": list(ASSISTANT_ROUTES), "tools_schema": T.TOOLS_SCHEMA,
                              "result_schema": T.RESULT_SCHEMA, "summary_limit": T.SUMMARY_LIMIT,
                              "features": list(T.FEATURES), "schema_text": "ordered",
                              "writes_draft_revisions": True, "solves": False, "exports": False},
                "kernel": {"available": available, "reason": reason},
                "materials": {"schema": materials.SCHEMA, "ids": materials.ids()},
                "drafts": {"schema": drafts.SCHEMA, "history_limit": self.store.history_limit,
                           "model_schema": "metaclaw.brep-model/1", "id_pattern": "^[a-f0-9]{16}$"},
                "routes": ["GET capabilities", "GET models", "POST models", "GET models/<id>",
                           "POST models/<id>/assistant-tools", "POST models/<id>/assistant-call",
                           "POST models/<id>/undo", "POST models/<id>/lower-to-harp-scene"],
                "limits": {"maximum_request_bytes": self.limit("maximum_request_bytes"),
                           "maximum_response_bytes": self.limit("maximum_response_bytes"),
                           "request_timeout_seconds": self.limit("request_timeout_seconds")}}

    @staticmethod
    def payload(raw, content_type):
        """The JSON object of a request body (an empty body is {})."""
        if raw and content_type.split(";", 1)[0].strip().lower() != "application/json":
            raise RequestError("Operations require application/json", 415)
        try:
            value = json.loads(raw or b"{}", parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise RequestError("Invalid JSON operation body") from exc
        if not isinstance(value, dict):
            raise RequestError("Operation body must be an object")
        return value

    def model_reply(self, model_id):
        """{ok, id, name, revision, document, summary} of a model's current draft."""
        draft = self.store.current(model_id)
        summary = T.Toolbox(self.store, model_id, self.service)._model_summary({}, draft)[1]
        return {"ok": True, "id": model_id, "name": draft["name"], "revision": draft["revision"],
                "document": drafts.export(draft), "summary": summary,
                "history": self.store.history(model_id)}

    def lower(self, model_id, payload):
        """POST models/<id>/lower-to-harp-scene: the current draft as a HARP scene request (SOL-004).

        The body holds the `lower_to_harp_scene` tool arguments and is checked against that
        tool's schema. The reply is `scene_lowering.lower_draft`'s, status `prepared_not_started`;
        nothing is started. Refusals: 400 bad arguments or a draft that cannot be lowered,
        503 when the CAD kernel is absent.
        """
        from . import scene_lowering
        from .service import GeometryError, GeometryKernelUnavailable

        box = self.toolbox(model_id)
        schema = next(t for t in T.tool_definitions() if t["name"] == "lower_to_harp_scene")["parameters"]
        errors = T.validate(schema, payload)
        if errors:
            raise RequestError("lower-to-harp-scene was not run: " + "; ".join(errors))
        try:
            return {"ok": True, **box.lower(payload)}
        except ToolError as exc:
            raise RequestError(f"lower-to-harp-scene was not run: {exc}") from exc
        except GeometryKernelUnavailable as exc:
            raise RequestError(f"the CAD kernel is not available: {exc}", 503, "GeometryKernelUnavailable") from exc
        except (scene_lowering.LoweringError, GeometryError) as exc:
            raise RequestError(f"the draft cannot be lowered: {exc}", 400, "LoweringError") from exc

    def dispatch(self, method, path, raw, content_type):
        """Answer one request; refusals raise RequestError."""
        if len(raw) > self.limit("maximum_request_bytes"):
            raise RequestError("Request body is too large", 413)
        if not path.startswith(PREFIX) or any(c in path for c in "?#%\\\x00"):
            raise RequestError("Unknown geometry worker route", 404)
        parts = path[len(PREFIX):].split("/")
        try:
            if method == "GET" and parts == ["capabilities"]:
                self.admit_host_limits(raw, content_type)
                return self.capabilities()
            if parts == ["models"]:
                if method == "GET":
                    return {"ok": True, "models": self.store.list()}
                payload = self.payload(raw, content_type)
                if set(payload) - {"name", "document"}:
                    raise RequestError("models takes name and document only")
                row = self.store.create(payload.get("name"), payload.get("document"))
                return {"ok": True, "id": row["id"], "model": row}
            if len(parts) in (2, 3) and parts[0] == "models":
                model_id = parts[1]
                if not drafts.MODEL_ID.fullmatch(model_id):
                    raise RequestError("Invalid model id", 400)
                if not self.store.path(model_id).is_file():
                    raise RequestError("Model not found", 404, "KeyError")
                if method == "GET" and len(parts) == 2:
                    return self.model_reply(model_id)
                if method == "POST" and len(parts) == 3:
                    payload = self.payload(raw, content_type)
                    operation = parts[2]
                    if operation == "undo":
                        if payload:
                            raise RequestError("undo takes no fields")
                        undone = self.store.undo(model_id)
                        return {**self.model_reply(model_id), **undone}
                    if operation == LOWER_ROUTE:
                        return self.lower(model_id, payload)
                    if operation in ASSISTANT_ROUTES:
                        box = self.toolbox(model_id)
                        try:
                            if operation == "assistant-tools":
                                return box.tools(payload)
                            # Tool outcomes, refusals and bad arguments included, are results for the model.
                            return box.call_payload(payload)
                        except ToolError as exc:
                            raise RequestError(str(exc)) from exc
        except drafts.DraftError as exc:
            status = 409 if str(exc).startswith("nothing to undo") else 400
            raise RequestError(str(exc), status) from exc
        raise RequestError("Unknown geometry worker route", 404)


class Worker:
    """The JSON-lines envelope around `GeometryWorkerService`."""

    def __init__(self, root, service=None):
        self.service = GeometryWorkerService(root, service)

    @staticmethod
    def response(identity, status, payload, limit=MAX_RESPONSE_BYTES):
        """A JSON reply line object; a body above `limit` becomes a 413 error."""
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(body) > limit:
            return Worker.error(identity, 413, "Response body is too large")
        return {"id": identity, "status": status, "content_type": "application/json; charset=utf-8",
                "headers": {"Cache-Control": "no-store", "Vary": "Accept"},
                "body_b64": base64.b64encode(body).decode("ascii"), "occupied": False}

    @staticmethod
    def error(identity, status, message, kind="ValueError"):
        """An error reply line object {error, kind}."""
        return Worker.response(identity, status, {"error": message, "kind": kind})

    def handle(self, request):
        """Answer one decoded request object with one reply object."""
        if (isinstance(request, dict) and request.get("method") == "OCCUPANCY"
                and type(request.get("id")) is int):
            return {"id": request["id"], "status": 200, "content_type": "application/json",
                    "headers": {}, "body_b64": "", "occupied": False}
        required = ("method", "path", "query", "owner", "content_type", "body_b64")
        if (not isinstance(request, dict) or type(request.get("id")) is not int
                or not 0 <= request["id"] <= 2**64 - 1
                or any(not isinstance(request.get(key), str) for key in required)
                or request["method"] not in ("GET", "POST")
                or not _OWNER.fullmatch(request["owner"])):
            return self.error(None, 400, "Invalid worker request")
        identity = request["id"]
        if request["query"]:
            return self.error(identity, 400, "Geometry worker routes do not accept query strings")
        if len(request["path"]) > 8192 or len(request["content_type"]) > 1024:
            return self.error(identity, 400, "Request metadata is too large")
        try:
            raw = base64.b64decode(request["body_b64"], validate=True)
        except (ValueError, binascii.Error):
            return self.error(None, 400, "Invalid worker request body_b64")
        try:
            result = self.service.dispatch(request["method"], request["path"], raw, request["content_type"])
            return self.response(identity, 200, result, self.service.limit("maximum_response_bytes"))
        except RequestError as exc:
            return self.error(identity, exc.status, str(exc), exc.kind)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            return self.error(identity, 400, str(exc).strip("'\""), type(exc).__name__)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            return self.error(identity, 503, "Geometry worker request failed", "WorkerError")


def main(argv=None):
    """Run the worker on stdin/stdout until stdin closes; returns the exit code."""
    sys.dont_write_bytecode = True
    # Keep a private protocol descriptor; everything else written to stdout goes to stderr.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    def send(value):
        output.write((json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8"))
        output.flush()

    try:
        parser = argparse.ArgumentParser(description="JSON-lines worker for model-facing geometry tools.")
        parser.add_argument("--root", required=True, type=Path)
        args = parser.parse_args(argv)
        worker = Worker(args.root)
    except (Exception, SystemExit):
        traceback.print_exc(file=sys.stderr)
        send({"schema": SCHEMA, "ready": False, "error": "Geometry worker initialization failed"})
        output.close()
        return 1
    send({"schema": SCHEMA, "ready": True, "pid": os.getpid()})
    try:
        while True:
            line = sys.stdin.buffer.readline(MAX_REQUEST_LINE_BYTES + 1)
            if not line:
                break
            if len(line) > MAX_REQUEST_LINE_BYTES:
                while not line.endswith(b"\n"):
                    line = sys.stdin.buffer.readline(MAX_REQUEST_LINE_BYTES + 1)
                    if not line:
                        break
                send(worker.error(None, 413, "Worker request line is too large"))
                continue
            try:
                request = json.loads(line.decode("utf-8"), parse_constant=lambda v: (
                    _ for _ in ()).throw(ValueError(v)))
            except (ValueError, UnicodeError, RecursionError):
                send(worker.error(None, 400, "Invalid worker JSON request"))
                continue
            send(worker.handle(request))
    finally:
        output.close()
    return 0


if __name__ == "__main__":
    code = main()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    os._exit(code)
