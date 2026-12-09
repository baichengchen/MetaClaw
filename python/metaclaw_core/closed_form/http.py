"""Optional loopback-only YAML HTTP adapter for the closed numerical API.

This source service is independent of the installed MetaClaw runtime. It serves
no files and executes no expressions, subprocesses, native solvers or network IO.
"""

from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit

from metaclaw_core.yaml_io import YamlError, dumps, loads

from .api import InputError, SCHEMA, describe, evaluate, list_evaluators

PREFIX = "/api/closed-form/v1"
MAX_BODY_BYTES = 16 * 1024


def _request(payload: object) -> dict:
    if type(payload) is not dict or set(payload) != {"evaluator", "inputs"}:
        raise InputError("Request must contain exactly evaluator and inputs")
    return evaluate(payload["evaluator"], payload["inputs"])


class Handler(BaseHTTPRequestHandler):
    """A bounded fixed-route adapter, with no access to filesystem payloads."""

    server_version = "MetaClawClosedForm/1"
    sys_version = ""

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(5.0)

    def log_message(self, format: str, *args: object) -> None:
        # Neither request parameters nor bodies are persisted.
        return

    def _respond(self, status: int, payload: dict) -> None:
        body = dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/yaml; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        origin = getattr(self, "allowed_origin", None)
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _error(self, status: int, message: str) -> None:
        self._respond(status, {"schema": SCHEMA, "error": message})

    def _admit(self) -> bool:
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if len(self.headers.get_all("Host", [])) != 1 or self.headers.get("Host") not in hosts:
            self._error(403, "Host must identify this loopback listener")
            return False
        origins = self.headers.get_all("Origin", [])
        if len(origins) > 1 or (origins and origins[0] not in {"https://metahz.ai", *("http://" + host for host in hosts)}):
            self._error(403, "Origin is not allowed")
            return False
        self.allowed_origin = origins[0] if origins else None
        try:
            split = urlsplit(self.path)
        except ValueError:
            self._error(400, "Malformed route")
            return False
        if split.scheme or split.netloc or split.query or split.fragment:
            self._error(400, "Use a fixed route without query parameters")
            return False
        return True

    def do_GET(self) -> None:
        if not self._admit():
            return
        if self.path == PREFIX + "/evaluators.yaml":
            self._respond(200, {"schema": SCHEMA, "evaluators": list_evaluators()})
            return
        route = PREFIX + "/evaluators/"
        if self.path.startswith(route) and self.path.endswith(".yaml"):
            try:
                self._respond(200, describe(self.path[len(route):-5]))
            except InputError as error:
                self._error(404, str(error))
            return
        self._error(404, "Unknown route")

    def do_POST(self) -> None:
        if not self._admit():
            return
        if self.path != PREFIX + "/evaluate":
            self._error(404, "Unknown route")
            return
        types = self.headers.get_all("Content-Type", [])
        if len(types) != 1 or types[0].lower().replace(" ", "") not in {
            "application/yaml", "application/yaml;charset=utf-8"
        }:
            self._error(415, "Content-Type must be application/yaml, optionally charset=utf-8")
            return
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1:
            self._error(411, "Exactly one Content-Length is required; transfer encodings are unsupported")
            return
        length = lengths[0]
        if not length.isascii() or not length.isdecimal() or len(length) > 7:
            self._error(400, "Invalid Content-Length")
            return
        size = int(length)
        if size > MAX_BODY_BYTES:
            self._error(413, "Request exceeds 16384 bytes")
            return
        try:
            raw = self.rfile.read(size)
            if len(raw) != size:
                self._error(400, "Incomplete request body")
                return
            payload = loads(raw.decode("utf-8"), max_bytes=MAX_BODY_BYTES, max_depth=8, max_nodes=128)
            self._respond(200, _request(payload))
        except (UnicodeError, YamlError):
            self._error(400, "Malformed or unsupported YAML input")
        except InputError as error:
            self._error(422, str(error))
        except TimeoutError:
            self._error(408, "Request body timed out")

    def do_OPTIONS(self) -> None:
        if self._admit():
            if self.path != PREFIX + "/evaluate":
                self._error(404, "Unknown route")
            else:
                self._respond(200, {"methods": ["GET", "POST", "OPTIONS"], "content_type": "application/yaml"})


def make_server(port: int = 8517) -> HTTPServer:
    """Create but do not start a loopback server; port zero supports isolated tests."""
    if type(port) is not int or not 0 <= port <= 65535:
        raise InputError("port must be an integer in [0, 65535]")
    return HTTPServer(("127.0.0.1", port), Handler)
