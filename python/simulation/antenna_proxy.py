"""Bounded antenna-service transport through the paired MetaClaw control plane.

The upstream is an unauthenticated, literal-loopback HTTP service. Its narrow
route vocabulary matches the Antenna Studio Next.js proxy. Browser authorization
belongs to the installed control-auth and configurator bridge, never to CORS
alone. No request may select an upstream host or forward a control credential.

HARP-033: Rust is the only HARP solver. When ``METACLAW_RUST_RUNTIME_URL`` names a
loopback ``metaclaw-studio-runtime``, every ``workspace/*`` request is forwarded to
its ``/api/antenna/live/workspace`` routes with that runtime's own pairing token.
Without it, HARP workspace requests fail closed with a 503 naming the Rust runtime;
the retired Python HARP solver is never used as a fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from contextlib import nullcontext
import http.client
import json
from metaclaw_core.yaml_io import loads, dumps
import os
from pathlib import Path
import re
import socket
import threading
import time
from typing import Callable
from urllib.parse import urlencode, urlsplit

from flask import Flask, Response, request
from werkzeug.exceptions import RequestEntityTooLarge


DEFAULT_ANTENNA_SOLVER_URL = "http://127.0.0.1:8794"
ANTENNA_CLIENT_VERSION = "2"
CLIENT_VERSION_HEADER = "X-Antenna-Client-Version"
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
UPSTREAM_TIMEOUT_SECONDS = 15.0
_SAFE_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_DIGITS = re.compile(r"[0-9]{1,10}\Z")
_LOOPBACK_PAGE_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
RUST_RUNTIME_ENV = "METACLAW_RUST_RUNTIME_URL"
RUST_RUNTIME_TOKEN_ENV = "METACLAW_RUST_RUNTIME_TOKEN"
RUST_WORKSPACE_PREFIX = "/api/antenna/live/workspace/"
RUST_CONTROL_TOKEN_HEADER = "X-MetaClaw-Control-Token"
# The Rust runtime bounds its replies at 16 MiB (64 MiB for a discovery record).
RUST_MAX_RESPONSE_BYTES = 64 * 1024 * 1024
RUST_RUNTIME_REQUIRED = (
    "HARP antenna evaluation runs only in the Rust MetaClaw runtime (metaclaw-studio-runtime). "
    "Start it and set METACLAW_RUST_RUNTIME_URL=http://127.0.0.1:<port> so this runtime forwards "
    "/api/antenna/live/workspace there; the retired Python HARP solver is not used.")
RUST_RUNTIME_UNAVAILABLE = (
    "The Rust MetaClaw runtime (metaclaw-studio-runtime) named by METACLAW_RUST_RUNTIME_URL "
    "is not reachable or refused pairing.")
_ID32 = re.compile(r"[a-f0-9]{32}\Z")
_RUST_PAIRING_LOCK = threading.Lock()


def _failure(status: int, message: str) -> Response:
    # Worker polling also uses this transport outside a Flask request context.
    response = Response(dumps({"status": "unavailable", "error": message, "message": message}),
                        status=status, content_type='application/yaml')
    response.headers["Cache-Control"] = "no-store"
    return response


def allowed_path(parts: list[str], method: str) -> bool:
    """The live service has no catch-all file, command, or arbitrary URL route."""

    if parts and parts[0] == 'flexible':
        from simulation.flexible_antenna_service import allowed_path as flexible_path
        return flexible_path(parts[1:], method)
    if parts and parts[0] == 'workspace':
        from simulation.antenna_workspace import allowed_path as workspace_path
        return workspace_path(parts[1:], method)
    if parts and parts[0] == 'ado':
        if len(parts) > 1 and parts[1] == 'discovery':
            from simulation.harp_discovery_runtime import allowed_path as discovery_path
            return discovery_path(parts[2:], method)
        if len(parts) > 1 and parts[1] == 'metamaterial':
            from simulation.surface3d_ado_runtime import allowed_path as metamaterial_path
            return metamaterial_path(parts[2:], method)
        from metaclaw_core.ado.service import allowed_path as ado_path
        return ado_path(parts[1:], method)
    if parts and parts[0] == 'witwin':
        from metaclaw_solvers.witwin_fdtd.service import allowed_path as witwin_path
        return len(parts) <= 8 and witwin_path(parts[1:], method)
    if not parts or len(parts) > 6 or any(not _SAFE_SEGMENT.fullmatch(part) for part in parts):
        return False
    if parts[0] == 'surface3d':
        rest = parts[1:]
        if rest == ['status']:
            return method == 'GET'
        if rest == ['jobs']:
            return method in {'GET', 'POST'}
        if rest == ['preparations']:
            return method in {'GET', 'POST'}
        if len(rest) < 2 or rest[0] not in {'jobs', 'preparations'} or not re.fullmatch(r'[a-f0-9]{32}', rest[1]):
            return False
        return (method == 'GET' and (len(rest) == 2 or rest[0] == 'jobs' and len(rest) == 3 and rest[2] == 'result')
                or method == 'POST' and len(rest) == 3 and rest[2] == 'cancel')
    if method == "GET" and len(parts) == 1 and parts[0] in {"health", "status", "capabilities"}:
        return True
    if parts[0] == "environments":
        return (method == "GET" and len(parts) == 2) or (
            method == "POST" and (len(parts) == 1 or len(parts) == 3 and parts[2] == "cancel")
        )
    if parts[0] != "jobs":
        return False
    if len(parts) == 4 and parts[2] == "transient":
        return (method in {"GET", "POST"} and re.fullmatch(r"[a-f0-9]{32}", parts[1]) is not None
                and re.fullmatch(r"c[0-9]{6}", parts[3]) is not None)
    if method == "POST":
        return len(parts) == 1 or len(parts) == 3 and parts[2] == "cancel"
    return method == "GET" and (
        len(parts) == 2 or len(parts) == 3 and parts[2] == "events"
        or len(parts) >= 4 and parts[2] == "artifacts"
    )


def rust_workspace_path(parts: list[str], method: str) -> bool:
    """Route vocabulary of metaclaw-studio-runtime under /api/antenna/live/workspace.

    The Rust runtime still validates every route; this bounds what is forwarded.
    """
    if not parts or len(parts) > 4 or any(not _SAFE_SEGMENT.fullmatch(part) for part in parts):
        return False
    head, rest = parts[0], parts[1:]
    get, post = method == "GET", method == "POST"
    if head == "catalog":
        return not rest and get
    if head in ("readiness", "evaluations"):
        return not rest and post
    if head == "evaluation-requests":
        return len(rest) == 1 and get
    if head == "jobs":
        return (len(rest) in (1, 2) and _ID32.fullmatch(rest[0]) is not None
                and (len(rest) == 1 and get or rest[1] == "fields" and get or rest[1] == "cancel" and post))
    if head == "profiles":
        return len(rest) == 2 and (rest[1] == "close" and post or rest[1] == "status" and get)
    if head == "discovery":
        return rest == ["capabilities"] and get
    if head in ("discoveries", "reduced"):
        return len(rest) <= 3 and (get or post) and (head == "discoveries" or bool(rest))
    return False


def _harp_workspace_request(parts: list[str], body) -> bool:
    """Workspace requests that only the HARP owner can serve."""
    return parts[1:2] in (["reduced"], ["profiles"]) or isinstance(body, dict) and body.get("solver") == "harp_v1"


def _upstream_address(value: str) -> tuple[str, int]:
    parsed = urlsplit(value)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1"}
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
        raise ValueError("The local antenna service address is invalid.")
    port = parsed.port if parsed.port is not None else 80
    if not 1 <= port <= 65535:
        raise ValueError("The local antenna service address is invalid.")
    return parsed.hostname, port


def _catalog_query():
    query = {}
    for key, value in request.args.items(multi=True):
        if key in query or not (key == 'limit' and re.fullmatch('[0-9]{1,2}', value) and 1 <= int(value) <= 50
                or key == 'before' and re.fullmatch('[a-f0-9]{32}', value)):
            raise ValueError('Invalid saved-run catalog query')
        query[key] = value
    return query


@dataclass(frozen=True)
class AntennaProxy:
    base_url: str
    required_client_version: str = ANTENNA_CLIENT_VERSION
    timeout_seconds: float = UPSTREAM_TIMEOUT_SECONDS
    connection_factory: Callable[..., http.client.HTTPConnection] = http.client.HTTPConnection
    witwin_base_url: str | None = None
    witwin_handler: Callable | None = None
    ado_handler: Callable | None = None
    workspace_handler: Callable | None = None
    flexible_handler: Callable | None = None
    rust_runtime_url: str | None = None
    harp_requires_rust: bool = False
    rust_session: dict = field(default_factory=dict, compare=False, repr=False)

    def _fetch(self, host: str, port: int, target: str, body: bytes | None, *, method: str | None = None,
               extra_headers: dict | None = None, max_bytes: int = MAX_RESPONSE_BYTES,
               unavailable_message: str = "The GPU antenna service is not connected.") -> Response:
        # HTTPConnection talks directly to the validated IP literal; it never
        # consults HTTP_PROXY, resolves a supplied hostname, or follows redirects.
        connection = self.connection_factory(host, port, timeout=self.timeout_seconds)
        upstream = None
        transport_socket = None
        deadline = time.monotonic() + self.timeout_seconds

        def abort_transport() -> None:
            # A socket read timeout alone can be extended indefinitely by an
            # upstream that dribbles header/body bytes. Close the transport at
            # the absolute deadline as well as checking between body chunks.
            if transport_socket is not None:
                try:
                    transport_socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        deadline_guard = threading.Timer(self.timeout_seconds, abort_transport)
        deadline_guard.daemon = True
        deadline_guard.start()
        try:
            connection.connect()
            transport_socket = connection.sock

            def remaining_time() -> None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("The antenna service request timed out.")
                if transport_socket is not None:
                    transport_socket.settimeout(remaining)

            headers = {"Accept": "*/*" if "/artifacts/" in target else "application/yaml", "Accept-Encoding": "identity", "X-MetaClaw-Data-Format": "yaml-v1"}
            if body is not None:
                headers["Content-Type"] = "application/yaml"
            headers.update(extra_headers or {})
            remaining_time()
            connection.request(method or request.method, target, body=body, headers=headers)
            remaining_time()
            upstream = connection.getresponse()
            if 300 <= upstream.status < 400:
                return _failure(502, "The antenna service returned an unexpected redirect.")
            if not 200 <= upstream.status <= 599:
                return _failure(502, "The antenna service returned an invalid status.")
            length = upstream.getheader("Content-Length")
            if length is not None and (not re.fullmatch(r"[0-9]+", length)
                                       or len(length) > 10 or int(length) > max_bytes):
                return _failure(502, "The antenna service response exceeds the allowed size.")
            if upstream.getheader("Content-Encoding", "identity").lower() != "identity":
                return _failure(502, "The antenna service returned an unsupported content encoding.")
            chunks: list[bytes] = []
            size = 0
            while True:
                remaining_time()
                chunk = upstream.read1(min(64 * 1024, max_bytes + 1 - size))
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    return _failure(502, "The antenna service response exceeds the allowed size.")
                chunks.append(chunk)
            if length is not None and int(length) != size:
                return _failure(502, "The antenna service returned an incomplete response.")
            if "/artifacts/" not in target and upstream.getheader("Content-Type", "").split(";")[0].strip() != "application/yaml":
                return _failure(502, "The antenna worker needs the matching YAML protocol update.")
            # Do not parse/re-serialize immutable artifact JSON. The browser
            # verifies the exact upstream bytes against the manifest hashes.
            return Response(b"".join(chunks), status=upstream.status, headers={
                "Content-Type": upstream.getheader("Content-Type", "application/octet-stream"),
                "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            })
        except (OSError, http.client.HTTPException, ValueError):
            return _failure(503, unavailable_message)
        finally:
            deadline_guard.cancel()
            if upstream is not None:
                upstream.close()
            connection.close()

    def _rust_token(self, host: str, port: int, *, refresh: bool = False) -> str | None:
        """The Rust runtime's own local pairing token (POST /api/pair from its own origin)."""
        explicit = os.environ.get(RUST_RUNTIME_TOKEN_ENV)
        if explicit:
            return explicit
        with _RUST_PAIRING_LOCK:
            if not refresh and self.rust_session.get("token"):
                return self.rust_session["token"]
            self.rust_session.pop("token", None)
            authority = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
            connection = self.connection_factory(host, port, timeout=self.timeout_seconds)
            token = None
            try:
                connection.request("POST", "/api/pair", body=b"", headers={
                    "Origin": "http://" + authority, "Accept": "application/json", "Accept-Encoding": "identity"})
                reply = connection.getresponse()
                data = reply.read(64 * 1024 + 1)
                if reply.status == 200 and len(data) <= 64 * 1024:
                    token = json.loads(data).get("token")
            except (OSError, http.client.HTTPException, ValueError, AttributeError):
                token = None
            finally:
                connection.close()
            if not isinstance(token, str) or not 8 <= len(token) <= 4096:
                return None
            self.rust_session["token"] = token
            return token

    def _forward_rust(self, parts: list[str], body: bytes | None) -> Response:
        """Forward one admitted workspace request to the Rust studio runtime."""
        try:
            host, port = _upstream_address(self.rust_runtime_url or "")
        except ValueError:
            return _failure(503, "METACLAW_RUST_RUNTIME_URL must be http://127.0.0.1:<port> of the Rust MetaClaw runtime.")
        target = RUST_WORKSPACE_PREFIX + "/".join(parts[1:])
        response = _failure(503, RUST_RUNTIME_UNAVAILABLE)
        for refresh in (False, True):
            token = self._rust_token(host, port, refresh=refresh)
            if token is None:
                return _failure(503, RUST_RUNTIME_UNAVAILABLE)
            response = self._fetch(host, port, target, body, method=request.method,
                                   extra_headers={RUST_CONTROL_TOKEN_HEADER: token},
                                   max_bytes=RUST_MAX_RESPONSE_BYTES, unavailable_message=RUST_RUNTIME_UNAVAILABLE)
            # A restarted runtime has a new token; its refusal precedes any dispatch.
            if response.status_code != 403 or os.environ.get(RUST_RUNTIME_TOKEN_ENV):
                break
        return response

    def handle(self, path: str) -> Response:
        parts = path.split("/")
        forward_rust = parts[0] == "workspace" and bool(self.rust_runtime_url)
        if not (rust_workspace_path(parts[1:], request.method) if forward_rust else allowed_path(parts, request.method)):
            return _failure(404, "Unknown antenna service route.")
        if urlsplit(request.host_url).hostname not in _LOOPBACK_PAGE_HOSTS:
            return _failure(403, "The antenna service is reachable only through localhost.")
        if 'artifacts' not in parts:
            from simulation.yaml_http import require_yaml_accept
            require_yaml_accept()
        if request.method == 'POST' and (request.headers.get('Content-Encoding', 'identity').lower() != 'identity'
                or request.mimetype_params.get('charset', 'utf-8').lower() not in {'utf-8', 'utf8'}):
            return _failure(415, 'Use unencoded UTF-8 YAML requests.')
        if parts[0] in ('workspace', 'flexible'):
            if request.headers.get(CLIENT_VERSION_HEADER) != self.required_client_version:
                return _failure(409, 'The antenna page has been updated. Reload this tab.')
            if request.args:
                return _failure(400, 'Workspace routes do not accept query parameters.')
            handler = self.flexible_handler if parts[0] == 'flexible' else self.workspace_handler
            if handler is None and not forward_rust:
                return _failure(503, 'The shared antenna workspace is unavailable.')
            decoded = raw = None
            if request.method == 'POST':
                if request.mimetype != 'application/yaml':
                    return _failure(415, 'A YAML request is required.')
                if not request.headers.get('Origin') and request.headers.get('Sec-Fetch-Site') == 'cross-site':
                    return _failure(403, 'Workspace actions must come from a paired page.')
                try:
                    from metaclaw_core.ado.persistence import decode
                    if request.content_length is not None and request.content_length > MAX_REQUEST_BYTES:
                        raise ValueError('Oversized request')
                    raw = request.stream.read(MAX_REQUEST_BYTES+1)
                    if len(raw) > MAX_REQUEST_BYTES:
                        raise ValueError('Oversized request')
                    decoded = decode(raw.decode('utf-8'))
                    if not isinstance(decoded, dict):
                        raise ValueError('Object required')
                except (ValueError, UnicodeError, RecursionError, RequestEntityTooLarge):
                    return _failure(400, 'A bounded duplicate-free YAML mapping is required.')
            if forward_rust:
                return self._forward_rust(parts, raw)
            if parts[0] == 'workspace' and self.harp_requires_rust and _harp_workspace_request(parts, decoded):
                return _failure(503, RUST_RUNTIME_REQUIRED)
            try:
                if parts[0] == 'flexible':
                    from simulation.control_auth import current_principal_id
                    payload = handler(parts[1:], request.method, decoded, current_principal_id())
                else:
                    payload = handler(parts[1:], request.method, decoded)
                return Response(dumps(payload, max_bytes=MAX_RESPONSE_BYTES),
                                status=202 if request.method == 'POST' and parts == ['workspace', 'evaluations'] else 200,
                                content_type='application/yaml',
                                headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'})
            except KeyError as exc:
                return _failure(404, str(exc))
            except ValueError as exc:
                return _failure(400, str(exc))
            except OSError as exc:
                return _failure(503, str(exc))
        if parts[0] == 'ado':
            from simulation.yaml_http import require_yaml_accept
            require_yaml_accept()
            if request.headers.get(CLIENT_VERSION_HEADER) != self.required_client_version:
                return _failure(409, "The antenna page has been updated. Reload this tab.")
            catalog_read = parts in (['ado', 'metamaterial', 'runs'], ['ado', 'discovery', 'runs']) and request.method == 'GET'
            if request.args and not catalog_read:
                return _failure(400, "ADO routes do not accept query parameters.")
            if self.ado_handler is None:
                return _failure(503, "The ADO runtime is unavailable.")
            decoded = None
            if catalog_read:
                try:
                    decoded = _catalog_query()
                except ValueError:
                    return _failure(400, 'Invalid saved-run catalog query.')
            if request.method == 'POST':
                if request.mimetype != 'application/yaml':
                    return _failure(415, "A YAML request is required.")
                if not request.headers.get('Origin') and request.headers.get('Sec-Fetch-Site') == 'cross-site':
                    return _failure(403, "ADO actions must come from a paired page.")
                try:
                    from metaclaw_core.ado.persistence import decode
                    if request.content_length is not None and request.content_length > MAX_REQUEST_BYTES:
                        raise ValueError('Oversized request')
                    raw = request.stream.read(MAX_REQUEST_BYTES + 1)
                    if len(raw) > MAX_REQUEST_BYTES:
                        raise ValueError('Oversized request')
                    decoded = decode(raw.decode('utf-8'))
                    if not isinstance(decoded, dict):
                        raise ValueError('Object required')
                except (ValueError, UnicodeError, RecursionError, RequestEntityTooLarge):
                    return _failure(400, "A bounded duplicate-free YAML mapping is required.")
            return self.ado_handler(parts[1:], request.method, decoded)
        is_witwin = parts[0] == 'witwin'
        if is_witwin:
            parts = parts[1:]
        needs_version = parts[0] in {"status", "studio", "surface3d"} or (
            parts[0] in {"jobs", "environments"} and not (len(parts) > 2 and parts[2] == "artifacts")
        )
        if needs_version and request.headers.get(CLIENT_VERSION_HEADER) != self.required_client_version:
            return _failure(409, "The antenna page has been updated. Reload this tab to show the current design.")
        if request.method == "POST":
            if not request.headers.get("Origin") and request.headers.get("Sec-Fetch-Site") == "cross-site":
                return _failure(403, "Start and cancel requests must come from a paired page.")
            if request.mimetype != "application/yaml":
                return _failure(415, "A YAML request is required.")
        host, port = None, None
        local_placement = is_witwin and parts in (['studio', 'placement'], ['studio', 'model-placement'])
        if not is_witwin or (self.witwin_base_url is not None and not local_placement):
            try:
                host, port = _upstream_address(self.witwin_base_url if is_witwin else self.base_url)
            except ValueError:
                return _failure(503, "The local antenna service address is invalid.")
        cursor: dict[str, str] = {}
        if parts == ['surface3d', 'jobs'] and request.method == 'GET':
            try:
                cursor = _catalog_query()
            except ValueError:
                return _failure(400, 'Invalid saved-run catalog query.')
        else:
            for key, value in request.args.items(multi=True):
                if (key != "after" or len(parts) < 3 or parts[2] != "events"
                        or not _DIGITS.fullmatch(value) or key in cursor):
                    return _failure(400, "Invalid antenna event cursor.")
                cursor[key] = value
        target = "/" + "/".join(parts) + ("?" + urlencode(cursor) if cursor else "")
        body = None
        decoded = None
        if request.method == "POST":
            try:
                if request.content_length is not None and request.content_length > MAX_REQUEST_BYTES:
                    raise ValueError("Oversized request")
                body = request.stream.read(MAX_REQUEST_BYTES + 1)
                if len(body) > MAX_REQUEST_BYTES:
                    raise ValueError("Oversized request")
                decoded = loads(body, max_bytes=MAX_REQUEST_BYTES)
                if not isinstance(decoded, dict):
                    raise ValueError("Object required")
            except (UnicodeError, ValueError, RecursionError, RequestEntityTooLarge):
                return _failure(400, "A bounded duplicate-free YAML mapping is required.")
        if is_witwin and (self.witwin_base_url is None or local_placement):
            if self.witwin_handler is None:
                return _failure(503, 'The runtime WiTwin handler is unavailable.')
            reply = self.witwin_handler(parts, request.method, decoded, int(cursor.get('after', 0)))
            raw = reply.body if reply.body is not None else dumps(reply.payload, max_bytes=MAX_RESPONSE_BYTES).encode()
            return Response(raw, status=reply.status, content_type=reply.content_type,
                            headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'})
        return self._fetch(host, port, target, body)


def install_antenna_proxy(
    app: Flask, *, base_url: str | None = None,
    connection_factory: Callable[..., http.client.HTTPConnection] = http.client.HTTPConnection,
    witwin_root: Path | None = None, witwin_handler: Callable | None = None,
    witwin_base_url: str | None = None,
    ado_root: Path | None = None, ado_handler: Callable | None = None,
    workspace_root: Path | None = None, workspace_handler: Callable | None = None,
    workspace_adapters: dict | None = None, local_configuration_path: Path | None = None,
    admission_guard: Callable = nullcontext, rust_runtime_url: str | None = None,
) -> AntennaProxy:
    """Register the proxy only behind the runtime authentication and pairing policy."""

    if not app.extensions.get("metaclaw_control_auth") or not app.extensions.get("metaclaw_configurator_bridge"):
        raise ValueError("Install control authentication and the configurator bridge before the antenna proxy.")
    if witwin_handler is None:
        # Import-light owner: installation and GPU work happen only on explicit
        # setup/job requests, in the solver's managed interpreter.
        from metaclaw_solvers.witwin_fdtd.service import WiTwinService
        owner = WiTwinService(witwin_root or Path(__file__).resolve().parents[2]/'.metaclaw/runtime/witwin')
        witwin_handler = owner.dispatch
        app.extensions['metaclaw_witwin_service'] = owner
    if ado_handler is None:
        from simulation.ado_api import AdoRuntime
        ado_owner = AdoRuntime(root=ado_root)
        ado_handler = ado_owner.handle
        app.extensions['metaclaw_ado_service'] = ado_owner
    proxy = AntennaProxy(
        base_url=os.environ.get("ANTENNA_SOLVER_URL", DEFAULT_ANTENNA_SOLVER_URL) if base_url is None else base_url,
        connection_factory=connection_factory,
        witwin_base_url=os.environ.get('WITWIN_SOLVER_URL') if witwin_base_url is None else witwin_base_url,
        witwin_handler=witwin_handler,
        ado_handler=ado_handler,
        workspace_handler=workspace_handler,
        rust_runtime_url=(os.environ.get(RUST_RUNTIME_ENV) if rust_runtime_url is None else rust_runtime_url) or None,
    )
    if workspace_handler is None:
        from simulation.antenna_workspace import AntennaWorkspace
        from simulation.antenna_local import load_local_adapters
        local_root = Path(workspace_root or Path(__file__).resolve().parents[2]/'.metaclaw/runtime/antenna-workspace')
        configured_adapters = load_local_adapters(
            local_configuration_path or os.environ.get('METACLAW_ANTENNA_CONFIG') or
            Path(__file__).resolve().parents[2]/'.metaclaw/runtime/antenna-evaluation.yaml',
            local_root/'local-solvers') if workspace_adapters is None else workspace_adapters
        def worker_request(solver, path, body):
            if solver == 'witwin_maxwell' and proxy.witwin_base_url is None:
                reply = proxy.witwin_handler(path.split('/'), 'GET' if body is None else 'POST', body, 0)
                payload = loads(reply.body, max_bytes=MAX_RESPONSE_BYTES) if reply.body is not None else reply.payload
                status = reply.status
            else:
                host, port = _upstream_address(proxy.witwin_base_url if solver == 'witwin_maxwell' else proxy.base_url)
                response = proxy._fetch(host, port, '/'+path,
                    None if body is None else dumps(body, max_bytes=MAX_REQUEST_BYTES).encode('utf-8'),
                    method='GET' if body is None else 'POST')
                payload, status = loads(response.get_data(), max_bytes=MAX_RESPONSE_BYTES), response.status_code
            if status >= 400:
                raise ValueError(str(payload.get('error') or payload.get('message') or 'Native antenna worker is unavailable'))
            return payload
        workspace_owner = AntennaWorkspace(local_root, transport=worker_request, adapters=configured_adapters)
        harp_owner = configured_adapters.get('harp_v1')
        proxy = replace(proxy, workspace_handler=workspace_owner.dispatch,
                        harp_requires_rust=harp_owner is None or getattr(harp_owner, 'rust_runtime_required', False))
        app.extensions['metaclaw_antenna_workspace'] = workspace_owner
    from simulation.flexible_antenna_service import FlexibleAntennaService
    flexible_owner = FlexibleAntennaService(
        Path(workspace_root).parent / 'flexible-antenna' if workspace_root else
        Path(__file__).resolve().parents[2] / '.metaclaw/runtime/flexible-antenna',
        admission_guard=admission_guard)
    proxy = replace(proxy, flexible_handler=flexible_owner.dispatch)
    app.extensions['metaclaw_flexible_antenna'] = flexible_owner
    app.extensions["metaclaw_antenna_proxy"] = proxy

    @app.route("/api/antenna/live/<path:path>", methods=["GET", "POST"])
    def api_antenna_live(path: str) -> Response:
        return proxy.handle(path)

    # Runtime discovery must bind this route to its installed service owner;
    # the generic antenna endpoint alone does not prove Flexible API support.
    api_antenna_live._metaclaw_antenna_proxy = proxy

    return proxy
