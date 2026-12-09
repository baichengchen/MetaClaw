"""Structured HFSS API errors; codes match ``metaclaw-contracts::ErrorCode``."""
from __future__ import annotations

from enum import Enum


class ErrorCode(str, Enum):
    INVALID_INPUT = "invalid_input"
    UNSUPPORTED = "unsupported"
    OWNERSHIP_MISMATCH = "ownership_mismatch"
    PROTOCOL_MISMATCH = "protocol_mismatch"
    RESOURCE_UNAVAILABLE = "resource_unavailable"
    NATIVE_FAILURE = "native_failure"
    UNKNOWN_COMPLETION = "unknown_completion"
    CANCELLED = "cancelled"
    CLEANUP_FAILED = "cleanup_failed"
    IO = "io"


class HfssApiError(RuntimeError, ValueError):
    """Typed API failure.

    Native compatibility callers historically raise RuntimeError and host
    callers raise ValueError. Inheriting both keeps every existing handler's
    catch semantics while the code remains machine-readable.
    """

    def __init__(self, code, message):
        self.code = ErrorCode(code)
        self.message = str(message)
        super().__init__(self.message)

    def to_mapping(self):
        return {"code": self.code.value, "message": self.message}


def require(ok, code, message):
    if not ok:
        raise HfssApiError(code, message)
