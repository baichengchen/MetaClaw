"""Closed data contracts for deterministic AEDT text edits."""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from metaclaw_core.yaml_io import dumps as dump_yaml

from .request_io import StrictYamlError, load_strict_yaml


SCHEMA = "metaclaw.aedt_edit_manifest/2.0"
LEGACY_SCHEMA = "metaclaw.aedt_edit_manifest/1.0"
SUPPORTED_OPERATIONS = frozenset(
    {"replace_text", "replace_block", "insert_before_block_end"}
)
SUPPORTED_ASSERTIONS = frozenset({"text_count", "text_absent"})
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """The edit request is not a closed, supported manifest."""


def _closed_keys(value: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ManifestError(f"{where} contains unsupported fields: {unknown}")


def _absolute_aedt(value: Any, where: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ManifestError(f"{where} must be a non-empty absolute path")
    path = Path(os.path.abspath(value))
    if not Path(value).is_absolute():
        raise ManifestError(f"{where} must be absolute")
    if path.suffix.casefold() != ".aedt":
        raise ManifestError(f"{where} must end in .aedt")
    return path


def _nonempty_text(value: Any, where: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not value and not allow_empty):
        raise ManifestError(f"{where} must be {'a string' if allow_empty else 'non-empty text'}")
    if "\x00" in value:
        raise ManifestError(f"{where} cannot contain NUL")
    return value


def _positive_count(value: Any, where: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{where} must be an integer")
    lower = 0 if allow_zero else 1
    if value < lower:
        raise ManifestError(f"{where} must be >= {lower}")
    return value


@dataclass(frozen=True)
class BlockSelector:
    """A unique direct-child path rooted at ``AnsoftProject``."""

    path: tuple[str, ...]

    @classmethod
    def from_mapping(cls, value: Any, where: str) -> "BlockSelector":
        if not isinstance(value, Mapping):
            raise ManifestError(f"{where} must be an object")
        _closed_keys(value, {"path"}, where)
        raw_path = value.get("path")
        if not isinstance(raw_path, Sequence) or isinstance(raw_path, (str, bytes)):
            raise ManifestError(f"{where}.path must be an array")
        path = tuple(_nonempty_text(item, f"{where}.path") for item in raw_path)
        if not path or path[0] != "AnsoftProject":
            raise ManifestError(f"{where}.path must start with AnsoftProject")
        return cls(path=path)

    def to_mapping(self) -> dict[str, Any]:
        return {"path": list(self.path)}


@dataclass(frozen=True)
class EditOperation:
    operation_id: str
    operation_type: str
    selector: BlockSelector
    old: str | None = None
    new: str | None = None
    expected_count: int | None = None
    replacement: str | None = None
    text: str | None = None

    @classmethod
    def from_mapping(cls, value: Any, index: int) -> "EditOperation":
        where = f"operations[{index}]"
        if not isinstance(value, Mapping):
            raise ManifestError(f"{where} must be an object")
        common = {"id", "type", "selector"}
        operation_type = value.get("type")
        if operation_type not in SUPPORTED_OPERATIONS:
            raise ManifestError(f"{where}.type is unsupported: {operation_type!r}")
        operation_id = _nonempty_text(value.get("id"), f"{where}.id")
        selector = BlockSelector.from_mapping(value.get("selector"), f"{where}.selector")
        if operation_type == "replace_text":
            _closed_keys(value, common | {"old", "new", "expected_count"}, where)
            old = _nonempty_text(value.get("old"), f"{where}.old")
            new = _nonempty_text(value.get("new"), f"{where}.new", allow_empty=True)
            expected = _positive_count(value.get("expected_count"), f"{where}.expected_count")
            return cls(operation_id, operation_type, selector, old, new, expected)
        if operation_type == "replace_block":
            _closed_keys(value, common | {"replacement"}, where)
            replacement = _nonempty_text(value.get("replacement"), f"{where}.replacement")
            return cls(operation_id, operation_type, selector, replacement=replacement)
        _closed_keys(value, common | {"text"}, where)
        text = _nonempty_text(value.get("text"), f"{where}.text")
        return cls(operation_id, operation_type, selector, text=text)

    def to_mapping(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "id": self.operation_id,
            "type": self.operation_type,
            "selector": self.selector.to_mapping(),
        }
        if self.operation_type == "replace_text":
            body.update(old=self.old, new=self.new, expected_count=self.expected_count)
        elif self.operation_type == "replace_block":
            body["replacement"] = self.replacement
        else:
            body["text"] = self.text
        return body


@dataclass(frozen=True)
class EditAssertion:
    assertion_id: str
    assertion_type: str
    selector: BlockSelector
    text: str
    expected_count: int | None = None

    @classmethod
    def from_mapping(cls, value: Any, index: int) -> "EditAssertion":
        where = f"assertions[{index}]"
        if not isinstance(value, Mapping):
            raise ManifestError(f"{where} must be an object")
        assertion_type = value.get("type")
        if assertion_type not in SUPPORTED_ASSERTIONS:
            raise ManifestError(f"{where}.type is unsupported: {assertion_type!r}")
        allowed = {"id", "type", "selector", "text"}
        if assertion_type == "text_count":
            allowed.add("expected_count")
        _closed_keys(value, allowed, where)
        assertion_id = _nonempty_text(value.get("id"), f"{where}.id")
        selector = BlockSelector.from_mapping(value.get("selector"), f"{where}.selector")
        text = _nonempty_text(value.get("text"), f"{where}.text")
        expected = None
        if assertion_type == "text_count":
            expected = _positive_count(
                value.get("expected_count"), f"{where}.expected_count", allow_zero=True
            )
        return cls(assertion_id, assertion_type, selector, text, expected)

    def to_mapping(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "id": self.assertion_id,
            "type": self.assertion_type,
            "selector": self.selector.to_mapping(),
            "text": self.text,
        }
        if self.assertion_type == "text_count":
            body["expected_count"] = self.expected_count
        return body


@dataclass(frozen=True)
class EditManifest:
    source: Path
    expected_source_sha256: str
    target: Path
    operations: tuple[EditOperation, ...]
    assertions: tuple[EditAssertion, ...]
    metadata: Mapping[str, Any]
    schema: str = SCHEMA

    @classmethod
    def from_mapping(cls, value: Any) -> "EditManifest":
        if not isinstance(value, Mapping):
            raise ManifestError("manifest must be an object")
        _closed_keys(
            value,
            {"schema", "source", "target", "operations", "assertions", "metadata"},
            "manifest",
        )
        if value.get("schema") not in (SCHEMA, LEGACY_SCHEMA):
            raise ManifestError(f"schema must be {SCHEMA!r} (or the explicit legacy v1 import)")
        source_value = value.get("source")
        if not isinstance(source_value, Mapping):
            raise ManifestError("source must be an object")
        _closed_keys(source_value, {"path", "sha256"}, "source")
        source = _absolute_aedt(source_value.get("path"), "source.path")
        digest = source_value.get("sha256")
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            raise ManifestError("source.sha256 must be a lowercase SHA-256 digest")
        target_value = value.get("target")
        if not isinstance(target_value, Mapping):
            raise ManifestError("target must be an object")
        _closed_keys(target_value, {"path"}, "target")
        target = _absolute_aedt(target_value.get("path"), "target.path")
        if os.path.normcase(str(source)) == os.path.normcase(str(target)):
            raise ManifestError("source and target must be different paths")
        raw_operations = value.get("operations")
        if not isinstance(raw_operations, Sequence) or isinstance(raw_operations, (str, bytes)):
            raise ManifestError("operations must be an array")
        operations = tuple(
            EditOperation.from_mapping(item, index) for index, item in enumerate(raw_operations)
        )
        if not operations:
            raise ManifestError("operations cannot be empty")
        ids = [item.operation_id for item in operations]
        if len(ids) != len(set(ids)):
            raise ManifestError("operation ids must be unique")
        raw_assertions = value.get("assertions", [])
        if not isinstance(raw_assertions, Sequence) or isinstance(raw_assertions, (str, bytes)):
            raise ManifestError("assertions must be an array")
        assertions = tuple(
            EditAssertion.from_mapping(item, index) for index, item in enumerate(raw_assertions)
        )
        assertion_ids = [item.assertion_id for item in assertions]
        if len(assertion_ids) != len(set(assertion_ids)):
            raise ManifestError("assertion ids must be unique")
        metadata = value.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ManifestError("metadata must be an object")
        # The owned codec rejects ambiguous mappings, non-finite and foreign values.
        try:
            dump_yaml(dict(metadata), sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ManifestError("metadata must contain finite YAML values") from exc
        return cls(source, digest, target, operations, assertions, dict(metadata))

    @classmethod
    def from_yaml_file(cls, path: str | os.PathLike[str]) -> "EditManifest":
        try:
            value = load_strict_yaml(path)
        except StrictYamlError as exc:
            raise ManifestError(f"manifest could not be read: {path}") from exc
        return cls.from_mapping(value)

    @classmethod
    def from_json_file(cls, path: str | os.PathLike[str]) -> "EditManifest":
        """Explicit legacy import; returns v2 without changing the input file."""
        return cls.from_yaml_file(path)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "source": {"path": str(self.source), "sha256": self.expected_source_sha256},
            "target": {"path": str(self.target)},
            "operations": [item.to_mapping() for item in self.operations],
            "assertions": [item.to_mapping() for item in self.assertions],
            "metadata": dict(self.metadata),
        }

    def canonical_bytes(self) -> bytes:
        if self.schema != SCHEMA:
            raise ManifestError("fresh manifest identities require the v2 schema")
        return dump_yaml(self.to_mapping(), sort_keys=True).encode("utf-8")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


def validate_linear_step(start: float, stop: float, step: float) -> int:
    """Return the inclusive point count for an exact linear-step grid."""

    if not all(math.isfinite(value) for value in (start, stop, step)):
        raise ManifestError("sweep values must be finite")
    if step <= 0 or stop < start:
        raise ManifestError("sweep requires stop >= start and step > 0")
    intervals = (stop - start) / step
    rounded = round(intervals)
    if not math.isclose(intervals, rounded, rel_tol=0.0, abs_tol=1e-9):
        raise ManifestError("sweep endpoints are not aligned to the step")
    return rounded + 1
