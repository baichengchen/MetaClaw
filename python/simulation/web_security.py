"""Security controls for MetaClaw's loopback-only Flask control plane.

The Web UI can launch solvers, install packages, operate fabrication devices,
and stop the server.  Binding to ``127.0.0.1`` is useful isolation, but it does
not by itself prevent a malicious web page from submitting requests to the
local service or using DNS rebinding.  This module centralizes the HTTP guard
rails so every current and future route receives the same treatment.
"""

from __future__ import annotations

import os
import secrets
import time
from typing import Callable, Iterable
from urllib.parse import urlsplit

from flask import Flask, Response, current_app, g, request
try:
    from .yaml_http import yamlify, yaml_request, yaml_route
except ImportError:
    from yaml_http import yamlify, yaml_request, yaml_route


DEFAULT_MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_CONFIGURABLE_REQUEST_BYTES = 64 * 1024 * 1024
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_DEFAULT_ALLOWED_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
CROSS_ORIGIN_GRANTS_EXTENSION = "metaclaw_cross_origin_grants"

# A grant receives the raw ``Origin``/``Referer`` candidate of a cross-origin
# mutating request and returns True only when that specific request may
# proceed.  Grants are consulted after the static trusted-origin list and must
# perform their own authentication checks; an exception denies the request.
CrossOriginGrant = Callable[[str], bool]


def register_cross_origin_grant(app: Flask, grant: CrossOriginGrant) -> None:
    """Register a request-time exception to the cross-origin mutation block."""

    if not callable(grant):
        raise TypeError("A cross-origin grant must be callable.")
    grants = app.extensions.setdefault(CROSS_ORIGIN_GRANTS_EXTENSION, [])
    grants.append(grant)


def _cross_origin_grant_allows(candidate: str) -> bool:
    grants = current_app.extensions.get(CROSS_ORIGIN_GRANTS_EXTENSION) or ()
    for grant in grants:
        try:
            if grant(candidate):
                return True
        except Exception:  # noqa: BLE001 - a failing grant must deny, never allow
            current_app.logger.exception("Cross-origin grant raised; denying request")
            return False
    return False


def request_candidate_is_same_origin(candidate: str) -> bool:
    """Whether ``candidate`` (an Origin/Referer value) matches this request's origin."""

    return _same_origin(candidate, request_scheme=request.scheme, request_host=request.host)


def _csv_values(value: str | None) -> set[str]:
    return {part.strip().lower() for part in str(value or "").split(",") if part.strip()}


def _hostname(authority: str) -> str:
    """Return a normalized hostname from a Host-style authority."""

    try:
        parsed = urlsplit(f"//{authority}")
        if parsed.username is not None or parsed.password is not None:
            return ""
        return str(parsed.hostname or "").rstrip(".").lower()
    except ValueError:
        return ""


def _effective_port(scheme: str, port: int | None) -> int | None:
    if port is not None:
        return port
    return {"http": 80, "https": 443}.get(scheme.lower())


def _same_origin(candidate: str, *, request_scheme: str, request_host: str) -> bool:
    try:
        parsed = urlsplit(candidate)
        request_authority = urlsplit(f"//{request_host}")
        if parsed.scheme.lower() not in {"http", "https"}:
            return False
        if parsed.username is not None or parsed.password is not None:
            return False
        return (
            str(parsed.hostname or "").rstrip(".").lower()
            == str(request_authority.hostname or "").rstrip(".").lower()
            and _effective_port(parsed.scheme, parsed.port)
            == _effective_port(request_scheme, request_authority.port)
            and parsed.scheme.lower() == request_scheme.lower()
        )
    except ValueError:
        return False


def _request_limit_from_environment() -> int:
    raw = os.environ.get("METACLAW_MAX_REQUEST_BYTES", "").strip()
    if not raw:
        return DEFAULT_MAX_REQUEST_BYTES
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_REQUEST_BYTES
    if value < 1024 or value > MAX_CONFIGURABLE_REQUEST_BYTES:
        return DEFAULT_MAX_REQUEST_BYTES
    return value


def install_local_web_security(app: Flask) -> None:
    """Install loopback host/origin validation and response hardening.

    Non-browser clients remain supported: requests without ``Origin`` and
    ``Referer`` are accepted if the Host header is trusted.  Additional exact
    hostnames and origins can be supplied with ``METACLAW_ALLOWED_HOSTS`` and
    ``METACLAW_TRUSTED_ORIGINS`` when a deliberate local proxy is used.
    """

    allowed_hosts = _DEFAULT_ALLOWED_HOSTS | _csv_values(os.environ.get("METACLAW_ALLOWED_HOSTS"))
    trusted_origins = _csv_values(os.environ.get("METACLAW_TRUSTED_ORIGINS"))
    app.config["MAX_CONTENT_LENGTH"] = _request_limit_from_environment()

    @app.before_request
    def _protect_local_control_plane() -> Response | None:
        g.metaclaw_request_started = time.perf_counter()
        g.metaclaw_request_id = secrets.token_hex(12)
        # A fresh nonce binds executable inline content to this response only.
        # ``token_urlsafe`` uses the CSP-compatible base64url alphabet and does
        # not require quoting or HTML escaping when rendered as an attribute.
        g.metaclaw_csp_nonce = secrets.token_urlsafe(24)

        supplied_host = _hostname(request.host)
        if supplied_host not in allowed_hosts:
            current_app.logger.warning(
                "Rejected untrusted Host header host=%r path=%s request_id=%s",
                supplied_host,
                request.path,
                g.metaclaw_request_id,
            )
            return yamlify(
                {
                    "success": False,
                    "error": "Untrusted Host header.",
                    "request_id": g.metaclaw_request_id,
                }
            ), 421

        if request.method in _MUTATING_METHODS:
            candidate = request.headers.get("Origin") or request.headers.get("Referer")
            if candidate:
                normalized_candidate = candidate.rstrip("/").lower()
                trusted = normalized_candidate in trusted_origins or _same_origin(
                    candidate,
                    request_scheme=request.scheme,
                    request_host=request.host,
                )
                if not trusted:
                    trusted = _cross_origin_grant_allows(candidate)
                if not trusted:
                    current_app.logger.warning(
                        "Rejected cross-origin mutation origin=%r path=%s request_id=%s",
                        candidate,
                        request.path,
                        g.metaclaw_request_id,
                    )
                    return yamlify(
                        {
                            "success": False,
                            "error": "Cross-origin state-changing requests are not allowed.",
                            "request_id": g.metaclaw_request_id,
                        }
                    ), 403
        return None

    @app.context_processor
    def _security_template_context() -> dict[str, str]:
        """Expose only the current request's CSP nonce to Jinja templates."""

        return {"csp_nonce": str(getattr(g, "metaclaw_csp_nonce", ""))}

    @app.after_request
    def _add_security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        response.headers.setdefault("Origin-Agent-Cluster", "?1")
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
        )
        csp_nonce = str(getattr(g, "metaclaw_csp_nonce", ""))
        # Inline style attributes remain presentation-only legacy surface. They
        # cannot execute script (script-src-attr is denied), and external loads
        # remain constrained by the other fetch directives. Executable inline
        # script and <style> blocks require this response's unique nonce.
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; base-uri 'none'; object-src 'none'; frame-src 'none'; "
            "frame-ancestors 'none'; form-action 'self'; img-src 'self' data: blob:; "
            "connect-src 'self'; font-src 'self'; media-src 'self'; manifest-src 'self'; "
            f"style-src 'self'; style-src-elem 'self' 'nonce-{csp_nonce}'; "
            "style-src-attr 'unsafe-inline'; "
            f"script-src 'self' 'nonce-{csp_nonce}' 'strict-dynamic'; "
            f"script-src-elem 'self' 'nonce-{csp_nonce}' 'strict-dynamic'; "
            "script-src-attr 'none'; "
            "worker-src 'self' blob:"
        )
        if request.path.startswith("/api/") or response.mimetype == "text/html":
            # Avoid persisting authenticated API data or replaying an HTML
            # document whose CSP nonce was generated for an earlier response.
            response.headers["Cache-Control"] = "no-store"
        request_id = getattr(g, "metaclaw_request_id", None)
        if request_id:
            response.headers.setdefault("X-Request-ID", request_id)
        return response

    @app.errorhandler(413)
    def _request_too_large(_: Exception) -> tuple[Response, int]:
        request_id = getattr(g, "metaclaw_request_id", secrets.token_hex(12))
        current_app.logger.warning(
            "Rejected oversized request path=%s limit=%s request_id=%s",
            request.path,
            app.config.get("MAX_CONTENT_LENGTH"),
            request_id,
        )
        return yamlify(
            {
                "success": False,
                "error": "Request body exceeds the configured size limit.",
                "request_id": request_id,
            }
        ), 413


__all__: Iterable[str] = (
    "CROSS_ORIGIN_GRANTS_EXTENSION",
    "CrossOriginGrant",
    "DEFAULT_MAX_REQUEST_BYTES",
    "MAX_CONFIGURABLE_REQUEST_BYTES",
    "install_local_web_security",
    "register_cross_origin_grant",
    "request_candidate_is_same_origin",
)
