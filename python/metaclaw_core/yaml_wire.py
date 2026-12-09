"""Bounded YAML transport for owned HTTP peers, independent of web frameworks.

Native evidence files and external vendor protocols do not use this adapter.
The advertised format header is informational; MIME and Accept select the wire.
"""
from __future__ import annotations

from email.message import Message
from numbers import Integral, Real

# Exact-file bootstrap callers may inject the application-owned canonical codec.
# This global is never supplied by request or other wire data.
if 'yaml_io' not in globals():
    from metaclaw_core import yaml_io

MEDIA_TYPE = "application/yaml"
CONTENT_TYPE = MEDIA_TYPE + "; charset=utf-8"
FORMAT_HEADER = "X-MetaClaw-Data-Format"
FORMAT_VERSION = "yaml-v1"
MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class WireError(ValueError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code = status, code

    @property
    def payload(self):
        return {"error": str(self), "code": self.code}


def require_accept(accept: str | None) -> None:
    """Reject an explicit incompatible Accept before a command can mutate state."""
    if not accept or not accept.strip():
        return
    matches = []
    for item in accept.split(","):
        fields = [field.strip().lower() for field in item.split(";")]
        if fields[0] not in {MEDIA_TYPE, "application/*", "*/*"}:
            continue
        quality = 1.0
        try:
            for field in fields[1:]:
                if field.startswith("q="):
                    quality = float(field[2:])
            if not 0 <= quality <= 1:
                quality = 0
        except ValueError:
            quality = 0
        matches.append(({MEDIA_TYPE: 2, "application/*": 1, "*/*": 0}[fields[0]], quality))
    if not matches or max(quality for specificity, quality in matches if specificity == max(row[0] for row in matches)) <= 0:
        raise WireError(406, "not_acceptable", "This endpoint returns application/yaml.")


def require_content_type(content_type: str | None, content_encoding: str = "identity") -> None:
    message = Message()
    message["content-type"] = content_type or ""
    if (message.get_content_type().lower() != MEDIA_TYPE
            or (message.get_content_charset() or "utf-8").lower() not in {"utf-8", "utf8"}):
        raise WireError(415, "unsupported_media_type", "Use application/yaml with UTF-8 encoding.")
    if content_encoding.lower() != "identity":
        raise WireError(415, "unsupported_content_encoding", "Encoded request bodies are not supported.")


def decode_body(raw: bytes, *, content_type: str | None, content_encoding: str = "identity",
                max_bytes: int = 2 * 1024 * 1024, require_mapping: bool = True):
    require_content_type(content_type, content_encoding)
    if len(raw) > max_bytes:
        raise WireError(413, "body_too_large", "Request body exceeds the route size limit.")
    try:
        value = yaml_io.loads(raw, max_bytes=max_bytes)
    except (ValueError, UnicodeError) as exc:
        raise WireError(400, "invalid_yaml", "Request body is not a valid bounded YAML document.") from exc
    if require_mapping and not isinstance(value, dict):
        raise WireError(400, "mapping_required", "Request body must be a YAML mapping.")
    return value


def read_request(headers, stream, *, max_bytes: int):
    """Read a length-delimited stdlib HTTP request without an unbounded cache."""
    require_content_type(headers.get("Content-Type"), headers.get("Content-Encoding", "identity"))
    if headers.get("Transfer-Encoding"):
        raise WireError(415, "unsupported_transfer_encoding", "Transfer-encoded request bodies are not supported.")
    try:
        length = int(headers.get("Content-Length", "0"))
    except ValueError as exc:
        raise WireError(400, "invalid_content_length", "Invalid request body length.") from exc
    if not 0 < length <= max_bytes:
        raise WireError(413, "body_too_large", "Request body exceeds the route size limit.")
    raw = stream.read(length)
    if len(raw) != length:
        raise WireError(400, "incomplete_body", "Request body could not be read completely.")
    return decode_body(raw, content_type=headers.get("Content-Type"), max_bytes=max_bytes)


def _data(value, depth=0):
    # Existing command payloads contain real NumPy scalars/tuples. Normalize
    # those explicit data types, not arrays, arbitrary objects or nonfinite data.
    if depth > yaml_io.MAX_DEPTH:
        raise yaml_io.YamlError("YAML nesting limit exceeded")
    if value is None or type(value) in (str, bool, int, float):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    if isinstance(value, dict):
        return {key: _data(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_data(item, depth + 1) for item in value]
    raise yaml_io.YamlError("Unsupported owned HTTP data type: " + type(value).__name__)


def encode_payload(value, *, max_bytes: int = MAX_RESPONSE_BYTES) -> bytes:
    return yaml_io.dumps(_data(value), max_bytes=max_bytes).encode("utf-8")
