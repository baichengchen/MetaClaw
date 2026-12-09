"""Read-only verification of original canonical project-record/1.0 bytes."""
from __future__ import annotations
import json
from typing import Any

def read_legacy_project(text: str) -> Any:
    return json.loads(text)

def legacy_gateway_json_bytes(value: Any) -> bytes:
    """Canonical bytes for gateway-owned JSON.

    Capability profiles contain no floating-point numbers, so this also
    matches the TypeScript RFC 8785 serializer for the profile binding.  Model
    hashes themselves always come from the solver projectors' tested JCS
    implementations and are never derived with this helper.
    """

    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")

