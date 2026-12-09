"""Bounded HTTP response helpers for local and remote LLM transports.

The standard-library ``urllib`` response API otherwise permits an unbounded
``read()``.  A misconfigured or compromised endpoint must not be able to make
the desktop control process retain an arbitrary response in memory.
"""

from __future__ import annotations

from metaclaw_core import external_json
from typing import Any


MAX_LLM_JSON_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_HTTP_ERROR_BODY_BYTES = 4 * 1024
MIN_HTTP_TIMEOUT_MS = 1_000
MAX_HTTP_TIMEOUT_MS = 15 * 60 * 1_000


class BoundedHttpResponseError(RuntimeError):
    """Raised when an HTTP response violates the bounded transport contract."""


def bounded_timeout_seconds(
    raw_value: object,
    *,
    default_ms: int,
    minimum_ms: int = MIN_HTTP_TIMEOUT_MS,
    maximum_ms: int = MAX_HTTP_TIMEOUT_MS,
) -> float:
    """Parse a millisecond timeout without permitting zero or extreme waits."""

    if not all(
        isinstance(value, int) and not isinstance(value, bool)
        for value in (default_ms, minimum_ms, maximum_ms)
    ):
        raise ValueError("HTTP timeout bounds must be integers")
    if minimum_ms < 1 or maximum_ms < minimum_ms:
        raise ValueError("HTTP timeout bounds are invalid")
    if not minimum_ms <= default_ms <= maximum_ms:
        raise ValueError("default HTTP timeout is outside the configured bounds")

    text = str(raw_value or "").strip()
    if not text:
        value_ms = default_ms
    else:
        try:
            value_ms = int(text)
        except ValueError as exc:
            raise ValueError("HTTP timeout must be an integer number of milliseconds") from exc
    if not minimum_ms <= value_ms <= maximum_ms:
        raise ValueError(
            f"HTTP timeout must be between {minimum_ms} and {maximum_ms} milliseconds"
        )
    return value_ms / 1000.0


def read_bounded_bytes(
    response: Any,
    *,
    max_bytes: int,
    label: str = "HTTP response",
) -> bytes:
    """Read at most ``max_bytes`` and reject oversized/malformed payloads."""

    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer")

    headers = getattr(response, "headers", None)
    content_length_raw = headers.get("Content-Length") if headers is not None else None
    if content_length_raw not in (None, ""):
        try:
            content_length = int(str(content_length_raw).strip())
        except ValueError as exc:
            raise BoundedHttpResponseError(f"{label} has an invalid Content-Length") from exc
        if content_length < 0:
            raise BoundedHttpResponseError(f"{label} has an invalid Content-Length")
        if content_length > max_bytes:
            raise BoundedHttpResponseError(
                f"{label} exceeds the {max_bytes}-byte response limit"
            )

    payload = response.read(max_bytes + 1)
    if not isinstance(payload, (bytes, bytearray)):
        raise BoundedHttpResponseError(f"{label} did not return a byte payload")
    payload_bytes = bytes(payload)
    if len(payload_bytes) > max_bytes:
        raise BoundedHttpResponseError(
            f"{label} exceeds the {max_bytes}-byte response limit"
        )
    return payload_bytes


def read_bounded_json_object(
    response: Any,
    *,
    max_bytes: int = MAX_LLM_JSON_RESPONSE_BYTES,
    label: str = "LLM response",
) -> dict[str, Any]:
    """Read strict UTF-8 JSON and require an object at the top level."""

    payload = read_bounded_bytes(response, max_bytes=max_bytes, label=label)
    try:
        document = external_json.loads(payload, max_bytes=max_bytes)
    except (UnicodeDecodeError, ValueError) as exc:
        raise BoundedHttpResponseError(f"{label} is not valid UTF-8 JSON") from exc
    if not isinstance(document, dict):
        raise BoundedHttpResponseError(f"{label} JSON must be an object")
    return document


def read_bounded_error_text(
    response: Any,
    *,
    max_bytes: int = MAX_HTTP_ERROR_BODY_BYTES,
) -> str:
    """Return a bounded, display-safe remote error body."""

    payload = read_bounded_bytes(
        response,
        max_bytes=max_bytes,
        label="HTTP error response",
    )
    decoded = payload.decode("utf-8", errors="replace")
    return "".join(
        character
        if ord(character) >= 0x20 and not 0x7F <= ord(character) <= 0x9F
        else "?"
        for character in decoded
    ).strip()


__all__ = [
    "BoundedHttpResponseError",
    "MAX_HTTP_ERROR_BODY_BYTES",
    "MAX_LLM_JSON_RESPONSE_BYTES",
    "bounded_timeout_seconds",
    "read_bounded_bytes",
    "read_bounded_error_text",
    "read_bounded_json_object",
]
