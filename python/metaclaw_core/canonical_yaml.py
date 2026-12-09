"""Versioned cross-language identity preimages, using the owned YAML writer.

Payload schemas stay unchanged. Numeric identity uses exact finite IEEE754
binary64 bytes, preserving signed zero; non-representable integer input rejects.
"""
from __future__ import annotations

import hashlib
import math
import re
import struct
from typing import Any

from .yaml_io import dumps

CANONICAL_DATA_BINDING = "metaclaw.canonical-data-binding/2"
CANONICAL_MODEL_BINDING = "metaclaw.canonical-model-binding/2"


def canonical_data_yaml(value: Any, kind: str) -> str:
    if not isinstance(kind, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,95}", kind):
        raise ValueError("Invalid canonical binding kind")
    nodes = 0
    active: set[int] = set()

    def text(item: str) -> str:
        if any(0xD800 <= ord(char) <= 0xDFFF for char in item):
            raise ValueError("Canonical binding requires well-formed Unicode")
        return item

    def encode(item: Any, depth: int) -> list[Any]:
        nonlocal nodes
        nodes += 1
        if depth > 64 or nodes > 16384:
            raise ValueError("Canonical binding exceeds its data budget")
        if item is None:
            return ["null"]
        if type(item) is bool:
            return ["boolean", item]
        if type(item) is str:
            return ["string", text(item)]
        if type(item) in (int, float):
            try:
                number = float(item)
            except OverflowError as exc:
                raise ValueError("Canonical binding requires exact finite binary64 values") from exc
            if not math.isfinite(number) or type(item) is int and int(number) != item:
                raise ValueError("Canonical binding requires exact finite binary64 values")
            return ["binary64", struct.pack(">d", number).hex()]
        if type(item) not in (dict, list):
            raise ValueError("Canonical data must use plain mappings and arrays")
        if id(item) in active:
            raise ValueError("Cyclic canonical binding")
        active.add(id(item))
        try:
            if type(item) is list:
                return ["list", [encode(entry, depth + 1) for entry in item]]
            if any(type(key) is not str or key in {"__proto__", "constructor", "prototype"} for key in item):
                raise ValueError("Forbidden canonical mapping key")
            return ["mapping", [[text(key), encode(item[key], depth + 1)] for key in sorted(item)]]
        finally:
            active.remove(id(item))

    return dumps({"schema": CANONICAL_DATA_BINDING, "kind": kind, "value": encode(value, 0)},
                 sort_keys=True, max_depth=256, max_bytes=16 * 1024 * 1024)


def canonical_data_sha256(value: Any, kind: str) -> str:
    return hashlib.sha256(canonical_data_yaml(value, kind).encode("utf-8")).hexdigest()


def normalized_yaml_text(value: Any, *, max_bytes: int | None = None,
                         max_depth: int = 128, max_nodes: int = 2_000_000) -> str:
    """Sorted YAML for versioned records with finite binary64 numeric semantics.

    Numerically equal integers/floats and signed zeros share an identity;
    booleans remain distinct. This is a new encoding, never an original JCS
    signature verifier. It leaves the caller's value unchanged.
    """
    from collections.abc import Mapping
    active: set[int] = set()
    count = 0

    def normalize(item, depth):
        nonlocal count
        count += 1
        if depth > max_depth or count > max_nodes:
            raise ValueError('Canonical YAML exceeds its structure limit')
        if item is None or type(item) is bool:
            return item
        if type(item) is str:
            if any(0xD800 <= ord(char) <= 0xDFFF for char in item):
                raise ValueError('Canonical YAML requires well-formed Unicode')
            return item
        if type(item) in (int, float):
            try:
                number = float(item)
            except OverflowError as exc:
                raise ValueError('Canonical YAML requires finite binary64 numbers') from exc
            if not math.isfinite(number) or type(item) is int and int(number) != item:
                raise ValueError('Canonical YAML requires exact finite binary64 numbers')
            if number == 0:
                return 0
            return int(number) if number.is_integer() and abs(number) < 1e21 else number
        if not isinstance(item, (Mapping, list, tuple)):
            raise ValueError('Canonical YAML requires typed mappings and arrays')
        if id(item) in active:
            raise ValueError('Canonical YAML rejects cycles')
        active.add(id(item))
        try:
            if isinstance(item, Mapping):
                if any(type(key) is not str for key in item):
                    raise ValueError('Canonical YAML mapping keys must be strings')
                return {normalize(key, depth+1): normalize(child, depth+1) for key,child in item.items()}
            return [normalize(child, depth+1) for child in item]
        finally:
            active.remove(id(item))

    return dumps(normalize(value, 0), sort_keys=True,
                 max_bytes=64*1024*1024 if max_bytes is None else max_bytes,
                 max_depth=max_depth, max_nodes=max_nodes)


def normalized_yaml_identity(value: Any, **limits) -> tuple[str, str]:
    canonical = normalized_yaml_text(value, **limits)
    return canonical, hashlib.sha256(canonical.encode('utf-8')).hexdigest()
