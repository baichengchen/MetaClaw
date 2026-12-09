"""Production WSGI serving contract for MetaClaw's local control plane.

MetaClaw drives licensed desktop applications and is deliberately a
single-host product.  The HTTP plane can still serve concurrent UI polling and
API requests, while the durable job lease serializes solver mutations.  This
module keeps that boundary explicit: Waitress is bound only to IPv4 loopback,
proxy headers are never trusted, and every concurrency/resource knob is
bounded before the server starts.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable, Mapping


LOOPBACK_HOST = "127.0.0.1"
DEFAULT_PORT = 8505
DEFAULT_THREADS = 8
DEFAULT_CONNECTION_LIMIT = 128
DEFAULT_BACKLOG = 64
DEFAULT_CHANNEL_TIMEOUT_SECONDS = 30
DEFAULT_CLEANUP_INTERVAL_SECONDS = 15
MAX_REQUEST_HEADER_BYTES = 64 * 1024


class ControlServerConfigurationError(ValueError):
    """Raised when the local WSGI server cannot be configured safely."""


def runtime_directory(
    project_root: Path, *, environ: Mapping[str, str] | None = None
) -> Path:
    """Select persistent runtime state without changing source/resource roots.

    An explicit absolute override isolates development instances from saved
    provider settings, remote presets and the production durable job queue.
    """
    environment = os.environ if environ is None else environ
    configured = str(environment.get("METACLAW_RUNTIME_DIR", "")).strip()
    if not configured:
        return project_root / ".metaclaw" / "runtime"
    directory = Path(configured).expanduser()
    if not directory.is_absolute():
        raise ControlServerConfigurationError("METACLAW_RUNTIME_DIR must be an absolute path.")
    return directory.resolve(strict=False)


@dataclass(frozen=True)
class ControlServerSettings:
    """Bounded Waitress settings for the loopback control plane."""

    host: str
    port: int
    threads: int
    connection_limit: int
    backlog: int
    channel_timeout_seconds: int
    cleanup_interval_seconds: int
    max_request_body_bytes: int


def _bounded_integer(
    environ: Mapping[str, str],
    name: str,
    *,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    raw = str(environ.get(name, "")).strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ControlServerConfigurationError(
            f"{name} must be an integer between {minimum} and {maximum}."
        ) from exc
    if value < minimum or value > maximum:
        raise ControlServerConfigurationError(
            f"{name} must be between {minimum} and {maximum}."
        )
    return value


def settings_from_environment(
    *,
    max_request_body_bytes: int,
    environ: Mapping[str, str] | None = None,
) -> ControlServerSettings:
    """Return a validated local-only server configuration.

    There is intentionally no host environment variable.  A browser-facing
    deployment on a non-loopback interface would expose solver/package/device
    controls and requires a separate authenticated gateway architecture.
    """

    env = os.environ if environ is None else environ
    if not isinstance(max_request_body_bytes, int) or isinstance(
        max_request_body_bytes, bool
    ):
        raise ControlServerConfigurationError(
            "max_request_body_bytes must be an integer."
        )
    if max_request_body_bytes < 1024 or max_request_body_bytes > 64 * 1024 * 1024:
        raise ControlServerConfigurationError(
            "max_request_body_bytes must be between 1024 and 67108864."
        )

    port_value = str(env.get("FLASK_PORT") or env.get("METACLAW_FLASK_PORT") or "").strip()
    if port_value:
        try:
            port = int(port_value)
        except ValueError as exc:
            raise ControlServerConfigurationError(
                "FLASK_PORT must be an integer between 1 and 65535."
            ) from exc
        if port < 1 or port > 65535:
            raise ControlServerConfigurationError(
                "FLASK_PORT must be between 1 and 65535."
            )
    else:
        port = DEFAULT_PORT

    threads = _bounded_integer(
        env,
        "METACLAW_HTTP_THREADS",
        default=DEFAULT_THREADS,
        minimum=4,
        maximum=32,
    )
    connection_limit = _bounded_integer(
        env,
        "METACLAW_HTTP_CONNECTION_LIMIT",
        default=DEFAULT_CONNECTION_LIMIT,
        minimum=threads,
        maximum=512,
    )
    backlog = _bounded_integer(
        env,
        "METACLAW_HTTP_BACKLOG",
        default=DEFAULT_BACKLOG,
        minimum=16,
        maximum=256,
    )
    channel_timeout = _bounded_integer(
        env,
        "METACLAW_HTTP_CHANNEL_TIMEOUT_SECONDS",
        default=DEFAULT_CHANNEL_TIMEOUT_SECONDS,
        minimum=5,
        maximum=120,
    )
    cleanup_interval = _bounded_integer(
        env,
        "METACLAW_HTTP_CLEANUP_INTERVAL_SECONDS",
        default=DEFAULT_CLEANUP_INTERVAL_SECONDS,
        minimum=5,
        maximum=60,
    )

    return ControlServerSettings(
        host=LOOPBACK_HOST,
        port=port,
        threads=threads,
        connection_limit=connection_limit,
        backlog=backlog,
        channel_timeout_seconds=channel_timeout,
        cleanup_interval_seconds=cleanup_interval,
        max_request_body_bytes=max_request_body_bytes,
    )


def serve_local_control_plane(
    application: Any,
    settings: ControlServerSettings,
    *,
    serve_callable: Callable[..., Any] | None = None,
) -> None:
    """Serve ``application`` through Waitress with a closed proxy boundary."""

    if settings.host != LOOPBACK_HOST:
        raise ControlServerConfigurationError(
            "MetaClaw's control plane must bind to IPv4 loopback."
        )
    if serve_callable is None:
        try:
            from waitress import serve as waitress_serve
        except ImportError as exc:  # pragma: no cover - release lock supplies it
            raise RuntimeError(
                "Waitress is required to run the MetaClaw control plane. "
                "Install the checked-in Python lock before starting MetaClaw."
            ) from exc
        serve_callable = waitress_serve

    serve_callable(
        application,
        host=settings.host,
        port=settings.port,
        threads=settings.threads,
        connection_limit=settings.connection_limit,
        backlog=settings.backlog,
        channel_timeout=settings.channel_timeout_seconds,
        cleanup_interval=settings.cleanup_interval_seconds,
        max_request_header_size=MAX_REQUEST_HEADER_BYTES,
        max_request_body_size=settings.max_request_body_bytes,
        expose_tracebacks=False,
        clear_untrusted_proxy_headers=True,
        trusted_proxy=None,
        ident="MetaClaw",
        server_name="localhost",
        url_scheme="http",
    )


__all__ = (
    "ControlServerConfigurationError",
    "ControlServerSettings",
    "LOOPBACK_HOST",
    "MAX_REQUEST_HEADER_BYTES",
    "serve_local_control_plane",
    "settings_from_environment",
)
