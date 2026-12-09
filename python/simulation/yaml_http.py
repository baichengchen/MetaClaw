"""Explicit YAML transport for project-owned Flask routes.

This module does not replace Flask's request class, JSON provider, security
hooks, or external-provider transports. A route and its clients must opt into
the versioned YAML contract together; see the component README.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from functools import wraps
from numbers import Integral, Real
from decimal import Decimal
from datetime import date
from typing import Any

from flask import Request, Response, has_request_context, request as current_request
from werkzeug.datastructures import Headers
from werkzeug.exceptions import BadRequest, HTTPException, RequestEntityTooLarge
from werkzeug.http import http_date

from metaclaw_core import yaml_io


YAML_MEDIA_TYPE = "application/yaml"
YAML_CONTENT_TYPE = f"{YAML_MEDIA_TYPE}; charset=utf-8"
DEFAULT_MAX_BYTES = 2 * 1024 * 1024


def _positive_limit(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class YamlHttpError(HTTPException):
    """A local transport rejection whose body uses the owned YAML codec."""

    def __init__(self, status: int, error_code: str, message: str) -> None:
        super().__init__(description=message)
        self.code = status
        self.error_code = error_code

    def get_body(self, environ=None, scope=None) -> str:
        return yaml_io.dumps({"error": self.description, "code": self.error_code})

    def get_headers(self, environ=None, scope=None) -> list[tuple[str, str]]:
        return [("Content-Type", YAML_CONTENT_TYPE), ("Vary", "Accept")]


@dataclass(frozen=True)
class YamlRequest:
    """Read one bounded UTF-8 document, normally requiring a mapping body.

    The body stream is consumed once. No unbounded ``get_data`` cache or JSON
    fallback is used. ``allow_legacy_json`` accepts the old media-type marker
    only for an explicitly selected migration boundary; its flow document is
    still parsed by the same owned YAML reader. It never selects JSON output.
    """

    max_bytes: int = DEFAULT_MAX_BYTES
    max_depth: int = yaml_io.MAX_DEPTH
    max_nodes: int = yaml_io.MAX_NODES
    allow_legacy_json: bool = False

    def __post_init__(self) -> None:
        for name in ("max_bytes", "max_depth", "max_nodes"):
            _positive_limit(name, getattr(self, name))
        if not isinstance(self.allow_legacy_json, bool):
            raise ValueError("allow_legacy_json must be a boolean")

    def parse(self, request: Request | None = None, *, require_mapping: bool = True) -> Any:
        req = request if request is not None else current_request
        supported = {YAML_MEDIA_TYPE}
        if self.allow_legacy_json:
            supported.add("application/json")
        charset = req.mimetype_params.get("charset", "utf-8").lower()
        if req.mimetype not in supported or charset not in {"utf-8", "utf8"}:
            raise YamlHttpError(415, "unsupported_media_type", "Use application/yaml with UTF-8 encoding.")
        if req.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise YamlHttpError(415, "unsupported_content_encoding", "Encoded request bodies are not supported.")
        if req.content_length is not None and req.content_length > self.max_bytes:
            raise YamlHttpError(413, "body_too_large", "Request body exceeds the route size limit.")
        try:
            body = req.stream.read(self.max_bytes + 1)
        except RequestEntityTooLarge as exc:
            raise YamlHttpError(413, "body_too_large", "Request body exceeds the runtime size limit.") from exc
        except BadRequest as exc:
            raise YamlHttpError(400, "invalid_body", "Request body could not be read completely.") from exc
        if len(body) > self.max_bytes:
            raise YamlHttpError(413, "body_too_large", "Request body exceeds the route size limit.")
        try:
            value = yaml_io.loads(
                body, max_bytes=self.max_bytes, max_depth=self.max_depth, max_nodes=self.max_nodes
            )
        except yaml_io.YamlError as exc:
            # Parser details can contain submitted values. Do not echo them,
            # credentials, or arbitrary user text into transport errors.
            raise YamlHttpError(400, "invalid_yaml", "Request body is not a valid bounded YAML document.") from exc
        if require_mapping and not isinstance(value, dict):
            raise YamlHttpError(400, "mapping_required", "Request body must be a YAML mapping.")
        return value


def require_yaml_accept(request: Request | None = None) -> None:
    """Reject clients that explicitly exclude the YAML response format."""
    req = request if request is not None else current_request
    if req.headers.get("Accept") and req.accept_mimetypes[YAML_MEDIA_TYPE] <= 0:
        raise YamlHttpError(406, "yaml_not_acceptable", "This route returns application/yaml.")


def yaml_response(
    value: Any,
    status: int = 200,
    headers=None,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_depth: int = yaml_io.MAX_DEPTH,
    max_nodes: int = yaml_io.MAX_NODES,
) -> Response:
    """Build a YAML response without dropping route or middleware headers.

    In a request context, missing Accept and wildcards select YAML; an explicit
    incompatible Accept receives 406, never JSON. Call ``require_yaml_accept``
    before a mutating handler does any work. Invalid output is a programming
    error, not repaired data or a client-input rejection.
    """
    for name, limit in (("max_bytes", max_bytes), ("max_depth", max_depth), ("max_nodes", max_nodes)):
        _positive_limit(name, limit)
    if has_request_context():
        require_yaml_accept()
    body = yaml_io.dumps(value, max_bytes=max_bytes, max_depth=max_depth, max_nodes=max_nodes).encode("utf-8")
    result = Response(body, status=status, headers=Headers(headers), content_type=YAML_CONTENT_TYPE)
    # These describe the newly serialized body, while authentication, origin,
    # cancellation, location and request-correlation headers stay untouched.
    result.headers["Content-Type"] = YAML_CONTENT_TYPE
    result.headers["Content-Length"] = str(len(body))
    result.vary.add("Accept")
    return result


def _http_data(value: Any) -> Any:
    """Normalize declared response containers/scalars, never arbitrary objects.

    Flask previously admitted tuples, float subclasses, dataclasses, Decimal
    strings and HTTP-date strings. Preserve those representations explicitly;
    the YAML codec itself stays strict. NumPy real/integer scalars become exact
    built-in values, while arrays still require the domain's existing exporter.
    """
    if value is None or type(value) in (str, bool, int, float):
        return value
    if isinstance(value, str):
        return str(value)
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, date):
        return http_date(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _http_data(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError('HTTP mapping keys must be strings')
        return {key: _http_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_http_data(item) for item in value]
    raise TypeError(f'Unsupported HTTP data type: {type(value).__name__}')


def yamlify(*args, **kwargs) -> Response:
    """Explicit YAML response constructor for migrated Flask route modules."""
    if args and kwargs:
        raise TypeError('Use either positional response data or keyword fields')
    value = kwargs if kwargs else args[0] if len(args) == 1 else list(args) if args else None
    return yaml_response(_http_data(value), max_bytes=64 * 1024 * 1024)


def yaml_request(*, silent: bool = False, force: bool = False, cache: bool = True):
    """One strict owned request document, with a bounded per-request cache.

    ``silent`` only permits an absent optional body. Invalid YAML, unsupported
    media types and oversized input always fail before a mutating handler runs.
    The retained ``force`` argument never bypasses the media-type contract.
    """
    req = current_request
    if silent and not req.content_length and req.mimetype != YAML_MEDIA_TYPE:
        return None
    if cache and 'metaclaw.yaml.body' in req.environ:
        return req.environ['metaclaw.yaml.body']
    value = YamlRequest().parse(req, require_mapping=False)
    if cache:
        req.environ['metaclaw.yaml.body'] = value
    return value


def yaml_route(function):
    """Negotiate data responses before entering a route that can mutate state."""
    @wraps(function)
    def guarded(*args, **kwargs):
        require_yaml_accept()
        return function(*args, **kwargs)
    return guarded


__all__ = [
    "DEFAULT_MAX_BYTES", "YAML_CONTENT_TYPE", "YAML_MEDIA_TYPE", "YamlHttpError",
    "YamlRequest", "require_yaml_accept", "yaml_response", "yamlify", "yaml_request", "yaml_route",
]
