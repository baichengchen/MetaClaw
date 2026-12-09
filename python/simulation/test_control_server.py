from __future__ import annotations

import sys
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from control_server import (  # noqa: E402
    ControlServerConfigurationError,
    LOOPBACK_HOST,
    MAX_REQUEST_HEADER_BYTES,
    serve_local_control_plane,
    settings_from_environment,
)


def test_server_settings_are_loopback_only_and_bounded():
    settings = settings_from_environment(
        max_request_body_bytes=4 * 1024 * 1024,
        environ={
            "FLASK_PORT": "8765",
            "METACLAW_HTTP_THREADS": "12",
            "METACLAW_HTTP_CONNECTION_LIMIT": "192",
            "METACLAW_HTTP_BACKLOG": "96",
            "METACLAW_HTTP_CHANNEL_TIMEOUT_SECONDS": "45",
            "METACLAW_HTTP_CLEANUP_INTERVAL_SECONDS": "20",
            # A host override is intentionally ignored.
            "FLASK_HOST": "0.0.0.0",
        },
    )

    assert settings.host == LOOPBACK_HOST
    assert settings.port == 8765
    assert settings.threads == 12
    assert settings.connection_limit == 192
    assert settings.backlog == 96
    assert settings.channel_timeout_seconds == 45
    assert settings.cleanup_interval_seconds == 20


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ({"FLASK_PORT": "0"}, "FLASK_PORT"),
        ({"FLASK_PORT": "not-a-port"}, "FLASK_PORT"),
        ({"METACLAW_HTTP_THREADS": "3"}, "METACLAW_HTTP_THREADS"),
        (
            {"METACLAW_HTTP_CONNECTION_LIMIT": "9999"},
            "METACLAW_HTTP_CONNECTION_LIMIT",
        ),
        ({"METACLAW_HTTP_BACKLOG": "8"}, "METACLAW_HTTP_BACKLOG"),
        (
            {"METACLAW_HTTP_CHANNEL_TIMEOUT_SECONDS": "121"},
            "METACLAW_HTTP_CHANNEL_TIMEOUT_SECONDS",
        ),
    ],
)
def test_server_settings_reject_unsafe_values(environment, message):
    with pytest.raises(ControlServerConfigurationError, match=message):
        settings_from_environment(
            max_request_body_bytes=4 * 1024 * 1024,
            environ=environment,
        )


def test_server_settings_reject_invalid_request_body_budget():
    with pytest.raises(ControlServerConfigurationError, match="max_request_body_bytes"):
        settings_from_environment(max_request_body_bytes=1024**3, environ={})


def test_waitress_contract_disables_proxy_trust_and_tracebacks():
    calls = []

    def fake_serve(application, **kwargs):
        calls.append((application, kwargs))

    application = object()
    settings = settings_from_environment(
        max_request_body_bytes=4 * 1024 * 1024,
        environ={},
    )
    serve_local_control_plane(application, settings, serve_callable=fake_serve)

    assert len(calls) == 1
    observed_application, kwargs = calls[0]
    assert observed_application is application
    assert kwargs["host"] == "127.0.0.1"
    assert kwargs["server_name"] == "localhost"
    assert kwargs["trusted_proxy"] is None
    assert kwargs["clear_untrusted_proxy_headers"] is True
    assert kwargs["expose_tracebacks"] is False
    assert kwargs["max_request_header_size"] == MAX_REQUEST_HEADER_BYTES
    assert kwargs["max_request_body_size"] == 4 * 1024 * 1024


def test_serve_rejects_non_loopback_settings_before_calling_server():
    settings = settings_from_environment(max_request_body_bytes=4096, environ={})
    tampered = type(settings)(**{**settings.__dict__, "host": "0.0.0.0"})
    called = False

    def fake_serve(_application, **_kwargs):
        nonlocal called
        called = True

    with pytest.raises(ControlServerConfigurationError, match="loopback"):
        serve_local_control_plane(object(), tampered, serve_callable=fake_serve)

    assert called is False
