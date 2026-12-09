"""Strict RFC 8785/JCS serialization shared by canonical solver adapters.

This module owns only the language-level JSON canonicalization and SHA-256
binding contract.  Solver adapters remain responsible for canonical-model
schema validation and semantic array normalization before calling it.  Keeping
those concerns separate prevents a projector from accidentally widening its
supported model surface while still ensuring every Python adapter hashes the
same UTF-8 bytes.

The implementation accepts Python's JSON-native values (with tuples treated as
arrays), rejects non-I-JSON input before serialization, compares object keys as
UTF-16 code units, and renders binary64 numbers using ECMAScript thresholds.
It performs no filesystem or solver operations.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Tuple


DEFAULT_MAX_DEPTH = 128
DEFAULT_MAX_NODES = 2_000_000


@dataclass(frozen=True)
class CanonicalJcsIssue:
    """One fail-closed reason that a value cannot be represented as JCS."""

    path: str
    code: str
    message: str


class CanonicalJcsError(ValueError):
    """Raised when a Python value is not interoperable I-JSON/JCS input."""

    def __init__(self, issue: CanonicalJcsIssue):
        self.issue = issue
        super().__init__(f"{issue.path}: {issue.message}")


def utf16_sort_key(value: str) -> bytes:
    """Return the RFC 8785 object-key ordering representation."""

    return value.encode("utf-16-be", errors="surrogatepass")


def _fail(path: str, code: str, message: str) -> None:
    raise CanonicalJcsError(CanonicalJcsIssue(path, code, message))


def validate_i_json(
    value: Any,
    path: str = "$",
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> None:
    """Reject values that cannot be serialized as bounded interoperable JSON.

    Integers must be exactly representable as IEEE-754 binary64 because JCS is
    defined in terms of ECMAScript numbers.  Reference cycles, unpaired UTF-16
    surrogates, non-string object keys, and non-finite values fail closed.
    """

    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ValueError("max_depth must be a nonnegative integer")
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 1:
        raise ValueError("max_nodes must be a positive integer")

    active: set[int] = set()
    nodes = 0

    def visit(item: Any, item_path: str, depth: int) -> None:
        nonlocal nodes
        nodes += 1
        if depth > max_depth:
            _fail(
                item_path,
                "json_depth",
                f"exceeds the {max_depth}-level JSON nesting limit",
            )
        if nodes > max_nodes:
            _fail(
                item_path,
                "json_size",
                f"exceeds the {max_nodes:,}-value JSON safety limit",
            )

        if isinstance(item, str):
            for index, character in enumerate(item):
                if 0xD800 <= ord(character) <= 0xDFFF:
                    _fail(
                        f"{item_path}[{index}]",
                        "invalid_unicode",
                        "contains an unpaired UTF-16 surrogate",
                    )
            return

        if item is None or isinstance(item, bool):
            return

        if isinstance(item, (int, float)):
            try:
                number = float(item)
            except (OverflowError, TypeError, ValueError):
                number = math.nan
            if not math.isfinite(number):
                _fail(
                    item_path,
                    "non_json_number",
                    "JCS requires a finite IEEE-754 binary64 number",
                )
            if isinstance(item, int) and int(number) != item:
                _fail(
                    item_path,
                    "non_json_number",
                    "integer is not exactly representable as IEEE-754 binary64; "
                    "encode it as a string",
                )
            return

        if isinstance(item, (Mapping, list, tuple)):
            object_id = id(item)
            if object_id in active:
                _fail(
                    item_path,
                    "non_json_cycle",
                    "JSON values cannot contain reference cycles",
                )
            active.add(object_id)
            try:
                if isinstance(item, Mapping):
                    for key, child in item.items():
                        if not isinstance(key, str):
                            _fail(
                                item_path,
                                "non_json_key",
                                "JSON object keys must be strings",
                            )
                        visit(key, f"{item_path}.<key>", depth + 1)
                        visit(child, f"{item_path}.{key}", depth + 1)
                else:
                    for index, child in enumerate(item):
                        visit(child, f"{item_path}[{index}]", depth + 1)
            finally:
                active.remove(object_id)
            return

        _fail(
            item_path,
            "non_json_type",
            f"{type(item).__name__} is not an interoperable JSON value",
        )

    visit(value, path, 0)


def ecmascript_number(value: int | float) -> str:
    """Serialize one finite binary64 number using ECMAScript/JCS spelling."""

    if isinstance(value, bool):
        raise CanonicalJcsError(
            CanonicalJcsIssue("$", "non_json_number", "booleans are not JSON numbers")
        )
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise CanonicalJcsError(
            CanonicalJcsIssue(
                "$",
                "non_json_number",
                "number cannot be represented as IEEE-754 binary64",
            )
        ) from exc
    if not math.isfinite(number):
        raise CanonicalJcsError(
            CanonicalJcsIssue("$", "non_json_number", "JCS forbids NaN and Infinity")
        )
    if isinstance(value, int) and int(number) != value:
        raise CanonicalJcsError(
            CanonicalJcsIssue(
                "$",
                "non_json_number",
                "integer is not exactly representable as IEEE-754 binary64; "
                "encode it as a string",
            )
        )
    if number == 0.0:
        return "0"

    sign = "-" if number < 0.0 else ""
    rendered = repr(abs(number)).lower()
    if "e" in rendered:
        mantissa, exponent_text = rendered.split("e", 1)
        exponent = int(exponent_text)
        integer_part, _, fraction_part = mantissa.partition(".")
        digits = integer_part + fraction_part
        decimal_position = len(integer_part) + exponent
    else:
        integer_part, dot, fraction_part = rendered.partition(".")
        digits = integer_part + (fraction_part if dot else "")
        decimal_position = len(integer_part)

    while len(digits) > 1 and digits[0] == "0":
        digits = digits[1:]
        decimal_position -= 1
    while len(digits) > 1 and digits[-1] == "0":
        digits = digits[:-1]

    if 0 < decimal_position <= 21:
        if decimal_position >= len(digits):
            body = digits + ("0" * (decimal_position - len(digits)))
        else:
            body = digits[:decimal_position] + "." + digits[decimal_position:]
    elif -6 < decimal_position <= 0:
        body = "0." + ("0" * (-decimal_position)) + digits
    else:
        exponent = decimal_position - 1
        coefficient = digits[0] + (("." + digits[1:]) if len(digits) > 1 else "")
        exponent_token = f"+{exponent}" if exponent >= 0 else str(exponent)
        body = f"{coefficient}e{exponent_token}"
    return sign + body


def _serialize_validated(value: Any) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return ecmascript_number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_serialize_validated(item) for item in value) + "]"
    if isinstance(value, Mapping):
        keys = sorted(value.keys(), key=utf16_sort_key)
        return (
            "{"
            + ",".join(
                f"{json.dumps(key, ensure_ascii=False, separators=(',', ':'))}:"
                f"{_serialize_validated(value[key])}"
                for key in keys
            )
            + "}"
        )
    raise AssertionError("validate_i_json accepted an unsupported value")


def jcs_json(
    value: Any,
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> str:
    """Return the exact RFC 8785 canonical JSON string for ``value``."""

    validate_i_json(value, max_depth=max_depth, max_nodes=max_nodes)
    return _serialize_validated(value)


def sha256_jcs(
    value: Any,
    *,
    max_bytes: int | None = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> Tuple[str, str]:
    """Return canonical JSON plus the SHA-256 of its exact UTF-8 bytes."""

    if max_bytes is not None and (
        isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0
    ):
        raise ValueError("max_bytes must be a nonnegative integer or None")
    canonical = jcs_json(value, max_depth=max_depth, max_nodes=max_nodes)
    encoded = canonical.encode("utf-8")
    if max_bytes is not None and len(encoded) > max_bytes:
        _fail(
            "$",
            "canonical_json_bytes",
            f"canonical JSON exceeds {max_bytes} bytes",
        )
    return canonical, hashlib.sha256(encoded).hexdigest()


__all__ = [
    "CanonicalJcsError",
    "CanonicalJcsIssue",
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_MAX_NODES",
    "ecmascript_number",
    "jcs_json",
    "sha256_jcs",
    "utf16_sort_key",
    "validate_i_json",
]
