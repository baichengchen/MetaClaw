"""Versioned, resumable, integrity-checked HDF5 distillation datasets.

Shards are immutable.  A shard is written and fsynced under a temporary name,
marked complete internally, hashed, and atomically renamed before it is added to
the manifest.  If the process dies between rename and manifest commit,
``recover_orphan_shards`` imports the sealed shard on the next run.
"""

from __future__ import annotations

import hashlib
import copy
from metaclaw_core import yaml_io
from .dataset_legacy import canonical_json
import math
import os
import re
import socket
import tempfile
import time
import uuid
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence
from urllib.parse import quote, unquote

import h5py
import numpy as np


DATASET_SCHEMA_VERSION = "metaclaw.multiphysics-distillation/2.0"
LEGACY_DATASET_SCHEMA_VERSION = "metaclaw.multiphysics-distillation/1.0"
DATASET_BINDING = "metaclaw.distillation-yaml/2"
LEGACY_BINDING = "legacy-json-v1"
MAX_METADATA_BYTES = 64 * 1024 * 1024
_SHARD_NAME = re.compile(r"^shard-(\d{6,})\.h5$")
_TERMINAL_SPLITS = ("train", "validation", "test")


class DatasetError(RuntimeError):
    pass


class DatasetValidationError(DatasetError, ValueError):
    pass


class DatasetCorruptionError(DatasetError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _plain_data(value: Any, *, _active=None, _depth=0) -> Any:
    """Normalize the same documented metadata values without a codec round trip."""
    if _depth > 64:
        raise DatasetValidationError("metadata exceeds its depth budget")
    active = set() if _active is None else _active
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _plain_data(value.tolist(), _active=active, _depth=_depth+1)
    if isinstance(value, np.generic):
        return _plain_data(value.item(), _active=active, _depth=_depth+1)
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    if type(value) in (dict, list, tuple):
        if id(value) in active:
            raise DatasetValidationError("metadata contains a cycle")
        active.add(id(value))
        try:
            if isinstance(value, dict):
                if any(not isinstance(key, str) for key in value):
                    raise DatasetValidationError("metadata keys must be strings")
                return {key: _plain_data(item, _active=active, _depth=_depth+1) for key, item in value.items()}
            return [_plain_data(item, _active=active, _depth=_depth+1) for item in value]
        finally:
            active.remove(id(value))
    if value is None or type(value) in (str, bool, int, float):
        return value
    raise DatasetValidationError(f"unsupported metadata type: {type(value).__name__}")


def canonical_yaml(value: Any) -> str:
    try:
        return yaml_io.dumps(_plain_data(value), sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise DatasetValidationError(f"Value is not YAML compatible: {exc}") from exc


def _identity(value: Any, kind: str, binding_format: str = DATASET_BINDING) -> str:
    if binding_format == LEGACY_BINDING:
        document = canonical_json(value)
    elif binding_format == DATASET_BINDING:
        document = canonical_yaml({"encoding": binding_format, "kind": kind, "payload": value})
    else:
        raise DatasetValidationError("unsupported dataset identity binding")
    return hashlib.sha256(document.encode("utf-8")).hexdigest()


def sample_fingerprint(
    problem: Mapping[str, Any],
    template_id: str = "",
    template_version: str = "",
    fidelity: Mapping[str, Any] | None = None,
    inputs: Mapping[str, Any] | None = None,
    *, binding_format: str = DATASET_BINDING,
) -> str:
    """Return the stable identity used for deduplication and resume."""

    if not isinstance(problem, Mapping):
        raise DatasetValidationError("problem must be a mapping")
    identity = {
        "problem": problem,
        "template_id": str(template_id),
        "template_version": str(template_version),
        "fidelity": dict(fidelity or {}),
        "inputs": dict(inputs or {}),
    }
    return _identity(identity, "sample", binding_format)


@dataclass(frozen=True)
class DatasetSample:
    problem: Mapping[str, Any]
    outputs: Mapping[str, Any]
    provenance: Mapping[str, Any]
    geometry_family: str
    template_id: str
    template_version: str
    inputs: Mapping[str, Any] = field(default_factory=dict)
    identity_inputs: Mapping[str, Any] | None = None
    fidelity: Mapping[str, Any] = field(default_factory=dict)
    requested_fidelity: Mapping[str, Any] = field(default_factory=dict)
    scalars: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    sample_id: str | None = None
    binding_format: str = DATASET_BINDING

    def __post_init__(self) -> None:
        if not isinstance(self.problem, Mapping) or not self.problem:
            raise DatasetValidationError("sample.problem must be a nonempty mapping")
        if not isinstance(self.outputs, Mapping) or not self.outputs:
            raise DatasetValidationError("sample.outputs must be a nonempty mapping")
        if not isinstance(self.provenance, Mapping) or not self.provenance:
            raise DatasetValidationError("sample.provenance must be a nonempty mapping")
        for name, value in (
            ("inputs", self.inputs),
            ("fidelity", self.fidelity),
            ("requested_fidelity", self.requested_fidelity),
            ("scalars", self.scalars),
            ("metadata", self.metadata),
        ):
            if not isinstance(value, Mapping):
                raise DatasetValidationError(f"sample.{name} must be a mapping")
        if self.identity_inputs is not None and not isinstance(self.identity_inputs, Mapping):
            raise DatasetValidationError("sample.identity_inputs must be a mapping when supplied")
        for name, value in (
            ("geometry_family", self.geometry_family),
            ("template_id", self.template_id),
            ("template_version", self.template_version),
        ):
            if not str(value).strip():
                raise DatasetValidationError(f"sample.{name} must be nonempty")
        _validate_scalar_mapping(self.scalars, "sample.scalars")
        computed = sample_fingerprint(
            self.problem,
            self.template_id,
            self.template_version,
            self.requested_fidelity,
            self.fingerprint_inputs,
            binding_format=self.binding_format,
        )
        if self.sample_id is not None and self.sample_id != computed:
            raise DatasetValidationError(
                "sample_id does not match the canonical problem/template/fidelity fingerprint"
            )
        canonical_yaml(self.problem)
        canonical_yaml(self.provenance)
        canonical_yaml(self.fidelity)
        canonical_yaml(self.requested_fidelity)
        canonical_yaml(self.fingerprint_inputs)

    @property
    def resolved_sample_id(self) -> str:
        return self.sample_id or sample_fingerprint(
            self.problem,
            self.template_id,
            self.template_version,
            self.requested_fidelity,
            self.fingerprint_inputs,
            binding_format=self.binding_format,
        )

    @property
    def fingerprint_inputs(self) -> Mapping[str, Any]:
        return self.inputs if self.identity_inputs is None else self.identity_inputs


@dataclass(frozen=True)
class SimulationFailure:
    sample_id: str
    classification: str
    message: str
    retryable: bool
    problem_hash: str
    problem: Mapping[str, Any] = field(default_factory=dict)
    backend: str = "comsol"
    attempt: int = 1
    evidence: Mapping[str, Any] = field(default_factory=dict)
    occurred_at: str = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        if not self.sample_id or not self.classification or not self.message:
            raise DatasetValidationError(
                "failure sample_id, classification, and message must be nonempty"
            )
        if self.attempt <= 0:
            raise DatasetValidationError("failure attempt must be positive")
        canonical_yaml(self.to_record())

    def to_record(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "classification": self.classification,
            "message": self.message,
            "retryable": bool(self.retryable),
            "problem_hash": self.problem_hash,
            "problem": dict(self.problem),
            "backend": self.backend,
            "attempt": self.attempt,
            "evidence": dict(self.evidence),
            "occurred_at": self.occurred_at,
        }


@dataclass(frozen=True)
class AppendReport:
    appended: int
    duplicates: int
    shard_paths: tuple[str, ...]
    sample_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "appended": self.appended,
            "duplicates": self.duplicates,
            "shard_paths": list(self.shard_paths),
            "sample_ids": list(self.sample_ids),
        }


@dataclass(frozen=True)
class IntegrityIssue:
    code: str
    message: str
    severity: str = "error"
    path: str | None = None
    shard_id: str | None = None
    sample_id: str | None = None
    binding_format: str = DATASET_BINDING

    def to_dict(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in {
                "code": self.code,
                "message": self.message,
                "severity": self.severity,
                "path": self.path,
                "shard_id": self.shard_id,
                "sample_id": self.sample_id,
            }.items()
            if value is not None
        }


@dataclass(frozen=True)
class IntegrityReport:
    dataset_id: str
    checked_shards: int
    checked_samples: int
    issues: tuple[IntegrityIssue, ...]
    checked_at: str = field(default_factory=_utc_now)

    @property
    def ok(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "ok": self.ok,
            "checked_shards": self.checked_shards,
            "checked_samples": self.checked_samples,
            "checked_at": self.checked_at,
            "issues": [issue.to_dict() for issue in self.issues],
        }


class DistillationDataset:
    """Immutable-shard dataset store with durable indexes and split manifests."""

    def __init__(
        self,
        root: Path | str,
        *,
        dataset_id: str | None = None,
        shard_capacity: int = 64,
        create: bool = True,
    ):
        self.root = Path(root).expanduser().resolve()
        self.legacy = not os.path.lexists(self.root / "manifest.yaml") and os.path.lexists(self.root / "manifest.json")
        self.read_only = self.legacy
        self.schema_version = LEGACY_DATASET_SCHEMA_VERSION if self.legacy else DATASET_SCHEMA_VERSION
        self.binding_format = LEGACY_BINDING if self.legacy else DATASET_BINDING
        self.document_suffix = ".json" if self.legacy else ".yaml"
        self.metadata_suffix = "_json" if self.legacy else "_yaml"
        self.manifest_path = self.root / ("manifest" + self.document_suffix)
        self.index_path = self.root / ("scalar_index.jsonl" if self.legacy else "scalar_index.yaml")
        self.failures_path = self.root / ("failures.jsonl" if self.legacy else "failures.yaml")
        self.shards_dir = self.root / "shards"
        self.splits_dir = self.root / "splits"
        self.lock_path = self.root / ".dataset.lock"
        if shard_capacity <= 0:
            raise DatasetValidationError("shard_capacity must be positive")
        self.shard_capacity = int(shard_capacity)
        if create and not self.read_only:
            self.shards_dir.mkdir(parents=True, exist_ok=True)
            self.splits_dir.mkdir(parents=True, exist_ok=True)
            with _FileLock(self.lock_path):
                if not self.manifest_path.exists():
                    now = _utc_now()
                    manifest = {
                        "schema_version": DATASET_SCHEMA_VERSION,
                        "encoding": DATASET_BINDING,
                        "dataset_id": dataset_id or f"dataset-{uuid.uuid4().hex[:16]}",
                        "created_at": now,
                        "updated_at": now,
                        "host_created": socket.gethostname(),
                        "shard_capacity": self.shard_capacity,
                        "next_shard_index": 0,
                        "sample_count": 0,
                        "failure_count": 0,
                        "shards": [],
                        "splits": {},
                    }
                    _atomic_write_document(self.manifest_path, manifest)
                    _atomic_write_records(self.index_path, [])
                    _atomic_write_records(self.failures_path, [])
                elif dataset_id and self._load_manifest()["dataset_id"] != dataset_id:
                    raise DatasetValidationError(
                        f"Existing dataset ID does not match requested ID {dataset_id!r}"
                    )
        elif not self.manifest_path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {self.manifest_path}")

        manifest = self._load_manifest()
        self.dataset_id = str(manifest["dataset_id"])
        self.shard_capacity = int(manifest.get("shard_capacity", self.shard_capacity))

    def _require_writable(self) -> None:
        if self.read_only:
            raise DatasetValidationError("original dataset generation 1 is read-only; create a distinct generation-2 store")

    def _read_metadata(self, group, name):
        return yaml_io.loads(_read_text_dataset(group[name + self.metadata_suffix]))

    def append(self, samples: Iterable[DatasetSample]) -> AppendReport:
        self._require_writable()
        candidates = list(samples)
        if not candidates:
            return AppendReport(0, 0, (), ())
        if not all(isinstance(sample, DatasetSample) for sample in candidates):
            raise DatasetValidationError("append accepts DatasetSample instances only")

        if any(sample.binding_format != self.binding_format for sample in candidates):
            raise DatasetValidationError("cannot append a sample from a different identity generation")
        with _FileLock(self.lock_path):
            self._recover_orphans_locked()
            manifest = self._load_manifest()
            index_records = self._consistent_index_records(manifest)
            existing = {str(item["sample_id"]) for item in index_records}
            unique: list[DatasetSample] = []
            duplicates = 0
            for sample in candidates:
                sample_id = sample.resolved_sample_id
                if sample_id in existing:
                    duplicates += 1
                    continue
                existing.add(sample_id)
                unique.append(sample)
            if not unique:
                return AppendReport(0, duplicates, (), ())

            new_shards: list[str] = []
            new_ids: list[str] = []
            for offset in range(0, len(unique), self.shard_capacity):
                chunk = unique[offset : offset + self.shard_capacity]
                shard_number = int(manifest["next_shard_index"])
                shard_id = f"shard-{shard_number:06d}"
                final_path = self.shards_dir / f"{shard_id}.h5"
                shard_entry, records = self._write_shard(final_path, shard_id, chunk)
                manifest["shards"].append(shard_entry)
                manifest["next_shard_index"] = shard_number + 1
                manifest["sample_count"] = int(manifest["sample_count"]) + len(records)
                index_records.extend(records)
                new_shards.append(str(final_path))
                new_ids.extend(str(item["sample_id"]) for item in records)

            manifest["updated_at"] = _utc_now()
            _atomic_write_document(self.manifest_path, manifest)
            _atomic_write_records(
                self.index_path,
                sorted(index_records, key=lambda item: str(item["sample_id"])),
            )
            return AppendReport(
                appended=len(unique),
                duplicates=duplicates,
                shard_paths=tuple(new_shards),
                sample_ids=tuple(new_ids),
            )

    def contains(
        self,
        sample_or_problem: str | Mapping[str, Any],
        *,
        template_id: str = "",
        template_version: str = "",
        fidelity: Mapping[str, Any] | None = None,
        inputs: Mapping[str, Any] | None = None,
    ) -> bool:
        sample_id = (
            sample_or_problem
            if isinstance(sample_or_problem, str)
            else sample_fingerprint(
                sample_or_problem,
                template_id,
                template_version,
                fidelity or {},
                inputs or {},
                binding_format=self.binding_format,
            )
        )
        manifest = self._load_manifest()
        return sample_id in {
            str(item["sample_id"]) for item in self._consistent_index_records(manifest)
        }

    def pending(self, samples: Iterable[DatasetSample]) -> list[DatasetSample]:
        manifest = self._load_manifest()
        existing = {
            str(item["sample_id"]) for item in self._consistent_index_records(manifest)
        }
        return [sample for sample in samples if sample.resolved_sample_id not in existing]

    def sample_ids(self, split: str | None = None) -> list[str]:
        """Return stable sample IDs, optionally using a public split manifest."""

        if split is None:
            manifest = self._load_manifest()
            return sorted(
                str(item["sample_id"])
                for item in self._consistent_index_records(manifest)
            )
        normalized = str(split).strip().lower()
        if normalized not in _TERMINAL_SPLITS:
            raise DatasetValidationError(
                f"split must be one of {', '.join(_TERMINAL_SPLITS)}"
            )
        path = self.splits_dir / f"{normalized}{self.document_suffix}"
        if not path.is_file():
            raise FileNotFoundError(f"Split manifest not found: {path}")
        try:
            value = _read_document(path)
        except (OSError, ValueError) as exc:
            raise DatasetCorruptionError(f"Could not read split manifest {path}: {exc}") from exc
        return [str(item) for item in value.get("sample_ids", [])]

    def index_records(self, split: str | None = None) -> list[dict[str, Any]]:
        """Return detached scalar-index records for loaders and API integration."""

        manifest = self._load_manifest()
        records = self._consistent_index_records(manifest)
        if split is not None:
            selected = set(self.sample_ids(split))
            records = [item for item in records if str(item["sample_id"]) in selected]
        return copy.deepcopy(records)

    def manifest_summary(self) -> dict[str, Any]:
        manifest = self._load_manifest()
        return {
            "schema_version": manifest["schema_version"],
            "dataset_id": manifest["dataset_id"],
            "root": str(self.root),
            "created_at": manifest.get("created_at"),
            "updated_at": manifest.get("updated_at"),
            "sample_count": int(manifest.get("sample_count", 0)),
            "failure_count": int(manifest.get("failure_count", 0)),
            "shard_count": len(manifest.get("shards", [])),
            "shard_capacity": int(manifest.get("shard_capacity", self.shard_capacity)),
            "splits": dict(manifest.get("splits", {})),
        }

    def record_failure(self, failure: SimulationFailure) -> None:
        self._require_writable()
        if not isinstance(failure, SimulationFailure):
            raise DatasetValidationError("record_failure accepts SimulationFailure only")
        with _FileLock(self.lock_path):
            records = _read_records(self.failures_path)
            record = failure.to_record()
            record["encoding"] = DATASET_BINDING
            record["failure_id"] = _identity({
                "sample_id": failure.sample_id, "attempt": failure.attempt,
                "occurred_at": failure.occurred_at, "classification": failure.classification,
            }, "failure")
            records.append(record)
            _atomic_write_records(self.failures_path, records)
            manifest = self._load_manifest()
            manifest["failure_count"] = len(records)
            manifest["updated_at"] = _utc_now()
            _atomic_write_document(self.manifest_path, manifest)

    def failures(self, *, sample_id: str | None = None) -> list[dict[str, Any]]:
        records = _read_records(self.failures_path)
        if sample_id is not None:
            records = [item for item in records if item.get("sample_id") == sample_id]
        return records

    def load_sample(self, sample_id: str) -> DatasetSample:
        manifest = self._load_manifest()
        record = next(
            (
                item
                for item in self._consistent_index_records(manifest)
                if item.get("sample_id") == sample_id
            ),
            None,
        )
        if record is None:
            raise KeyError(sample_id)
        shard_path = self.root / str(record["shard"])
        with h5py.File(shard_path, "r") as handle:
            group = handle["samples"][sample_id]
            if not bool(group.attrs.get("complete", False)):
                raise DatasetCorruptionError(f"Sample {sample_id} is not complete")
            self._require_shard_generation(handle)
            problem = self._read_metadata(group, "problem")
            provenance = self._read_metadata(group, "provenance")
            fidelity = self._read_metadata(group, "fidelity")
            requested_fidelity = self._read_metadata(group, "requested_fidelity")
            scalars = self._read_metadata(group, "scalars")
            metadata = self._read_metadata(group, "metadata")
            inputs = _read_hdf5_value(group["inputs"])
            identity_inputs = self._read_metadata(group, "identity_inputs")
            outputs = _read_hdf5_value(group["outputs"])
            return DatasetSample(
                problem=problem,
                outputs=outputs,
                provenance=provenance,
                geometry_family=str(group.attrs["geometry_family"]),
                template_id=str(group.attrs["template_id"]),
                template_version=str(group.attrs["template_version"]),
                inputs=inputs,
                identity_inputs=identity_inputs,
                fidelity=fidelity,
                requested_fidelity=requested_fidelity,
                scalars=scalars,
                metadata=metadata,
                sample_id=sample_id,
                binding_format=self.binding_format,
            )

    def recover_orphan_shards(self) -> int:
        self._require_writable()
        with _FileLock(self.lock_path):
            return self._recover_orphans_locked()

    def build_grouped_splits(
        self,
        ratios: Mapping[str, float] | None = None,
        *,
        seed: int = 0,
        group_key: str = "geometry_family",
    ) -> dict[str, dict[str, Any]]:
        self._require_writable()
        ratios = dict(ratios or {"train": 0.8, "validation": 0.1, "test": 0.1})
        if set(ratios) != set(_TERMINAL_SPLITS):
            raise DatasetValidationError(
                f"ratios must contain exactly {', '.join(_TERMINAL_SPLITS)}"
            )
        if any(not math.isfinite(float(value)) or float(value) < 0 for value in ratios.values()):
            raise DatasetValidationError("split ratios must be finite and nonnegative")
        total_ratio = sum(float(value) for value in ratios.values())
        if total_ratio <= 0:
            raise DatasetValidationError("at least one split ratio must be positive")
        normalized = {key: float(value) / total_ratio for key, value in ratios.items()}

        with _FileLock(self.lock_path):
            manifest = self._load_manifest()
            records = self._consistent_index_records(manifest)
            if not records:
                raise DatasetValidationError("cannot build splits for an empty dataset")
            groups: dict[str, list[dict[str, Any]]] = {}
            for record in records:
                group = str(record.get(group_key) or "").strip()
                if not group:
                    raise DatasetValidationError(
                        f"scalar index record {record.get('sample_id')} lacks {group_key!r}"
                    )
                groups.setdefault(group, []).append(record)

            target = {
                name: normalized[name] * len(records) for name in _TERMINAL_SPLITS
            }
            assigned: dict[str, list[dict[str, Any]]] = {
                name: [] for name in _TERMINAL_SPLITS
            }
            family_assignment: dict[str, str] = {}
            ordered_groups = sorted(
                groups.items(),
                key=lambda item: (
                    -len(item[1]),
                    hashlib.sha256(f"{seed}:{item[0]}".encode("utf-8")).hexdigest(),
                ),
            )
            split_order = sorted(
                _TERMINAL_SPLITS,
                key=lambda name: hashlib.sha256(f"{seed}:{name}".encode("utf-8")).hexdigest(),
            )
            active_splits = [name for name in split_order if normalized[name] > 0]
            # Seed every requested split when there are enough independent groups;
            # otherwise a small dataset can accidentally produce no evaluation set.
            seed_splits = sorted(
                active_splits,
                key=lambda name: (-target[name], split_order.index(name)),
            )
            for group_index, (family, family_records) in enumerate(ordered_groups):
                if group_index < len(seed_splits):
                    selected = seed_splits[group_index]
                else:
                    selected = max(
                        active_splits,
                        key=lambda name: target[name] - len(assigned[name]),
                    )
                assigned[selected].extend(family_records)
                family_assignment[family] = selected

            generated_at = _utc_now()
            result: dict[str, dict[str, Any]] = {}
            for name in _TERMINAL_SPLITS:
                split_records = sorted(
                    assigned[name], key=lambda item: str(item["sample_id"])
                )
                families = sorted(
                    family for family, split in family_assignment.items() if split == name
                )
                split_manifest = {
                    "schema_version": DATASET_SCHEMA_VERSION,
                    "encoding": DATASET_BINDING,
                    "dataset_id": self.dataset_id,
                    "split": name,
                    "generated_at": generated_at,
                    "seed": int(seed),
                    "group_key": group_key,
                    "requested_ratio": normalized[name],
                    "sample_count": len(split_records),
                    "group_count": len(families),
                    "groups": families,
                    "sample_ids": [str(item["sample_id"]) for item in split_records],
                }
                split_manifest["sha256"] = _identity(split_manifest, "split")
                _atomic_write_document(self.splits_dir / f"{name}.yaml", split_manifest)
                result[name] = split_manifest

            for record in records:
                record["split"] = family_assignment[str(record[group_key])]
            _atomic_write_records(
                self.index_path, sorted(records, key=lambda item: str(item["sample_id"]))
            )
            manifest["splits"] = {
                "generated_at": generated_at,
                "seed": int(seed),
                "group_key": group_key,
                "ratios": normalized,
                "paths": {
                    name: str(Path("splits") / f"{name}.yaml")
                    for name in _TERMINAL_SPLITS
                },
            }
            manifest["updated_at"] = generated_at
            _atomic_write_document(self.manifest_path, manifest)
            return result

    def validate_integrity(self) -> IntegrityReport:
        issues: list[IntegrityIssue] = []
        try:
            manifest = self._load_manifest()
        except Exception as exc:
            return IntegrityReport(
                dataset_id=getattr(self, "dataset_id", "unknown"),
                checked_shards=0,
                checked_samples=0,
                issues=(
                    IntegrityIssue(
                        "manifest_invalid",
                        f"Could not read manifest: {type(exc).__name__}: {exc}",
                        path=str(self.manifest_path),
                    ),
                ),
            )

        seen_ids: set[str] = set()
        actual_family_by_id: dict[str, str] = {}
        checked_shards = 0
        checked_samples = 0
        manifest_paths: set[str] = set()
        for entry in manifest.get("shards", []):
            checked_shards += 1
            relative = str(entry.get("path") or "")
            manifest_paths.add(relative.replace("\\", "/"))
            shard_path = self.root / relative
            shard_id = str(entry.get("shard_id") or "")
            if not shard_path.is_file():
                issues.append(
                    IntegrityIssue(
                        "shard_missing",
                        "Manifest references a missing shard",
                        path=str(shard_path),
                        shard_id=shard_id,
                    )
                )
                continue
            expected_checksum = str(entry.get("sha256") or "")
            actual_checksum = _sha256_file(shard_path)
            if actual_checksum != expected_checksum:
                issues.append(
                    IntegrityIssue(
                        "shard_checksum_mismatch",
                        f"Expected {expected_checksum}, got {actual_checksum}",
                        path=str(shard_path),
                        shard_id=shard_id,
                    )
                )
            try:
                with h5py.File(shard_path, "r") as handle:
                    if not self._shard_generation_matches(handle):
                        issues.append(
                            IntegrityIssue(
                                "shard_schema_mismatch",
                                "Shard schema version does not match the dataset schema",
                                path=str(shard_path),
                                shard_id=shard_id,
                            )
                        )
                    if not bool(handle.attrs.get("complete", False)):
                        issues.append(
                            IntegrityIssue(
                                "shard_incomplete",
                                "Shard is not sealed complete",
                                path=str(shard_path),
                                shard_id=shard_id,
                            )
                        )
                    group = handle.get("samples")
                    if not isinstance(group, h5py.Group):
                        raise DatasetCorruptionError("missing samples group")
                    actual_ids = sorted(str(item) for item in group.keys())
                    expected_ids = sorted(str(item) for item in entry.get("sample_ids", []))
                    if actual_ids != expected_ids:
                        issues.append(
                            IntegrityIssue(
                                "shard_sample_index_mismatch",
                                "Shard sample IDs differ from its manifest entry",
                                path=str(shard_path),
                                shard_id=shard_id,
                            )
                        )
                    for sample_id in actual_ids:
                        checked_samples += 1
                        if sample_id in seen_ids:
                            issues.append(
                                IntegrityIssue(
                                    "duplicate_sample",
                                    "Sample occurs in more than one shard",
                                    shard_id=shard_id,
                                    sample_id=sample_id,
                                )
                            )
                        seen_ids.add(sample_id)
                        sample_group = group[sample_id]
                        actual_family_by_id[sample_id] = str(
                            sample_group.attrs.get("geometry_family", "")
                        )
                        if not bool(sample_group.attrs.get("complete", False)):
                            issues.append(
                                IntegrityIssue(
                                    "sample_incomplete",
                                    "Sample group is not marked complete",
                                    shard_id=shard_id,
                                    sample_id=sample_id,
                                )
                            )
                        try:
                            index_record = self._read_metadata(sample_group, "index")
                            if index_record.get("sample_id") != sample_id:
                                raise ValueError("sample ID differs")
                        except Exception as exc:
                            issues.append(
                                IntegrityIssue(
                                    "sample_index_invalid",
                                    f"Embedded scalar index is invalid: {exc}",
                                    shard_id=shard_id,
                                    sample_id=sample_id,
                                )
                            )
            except (OSError, KeyError, DatasetCorruptionError) as exc:
                issues.append(
                    IntegrityIssue(
                        "shard_unreadable",
                        f"HDF5 shard could not be read: {type(exc).__name__}: {exc}",
                        path=str(shard_path),
                        shard_id=shard_id,
                    )
                )

        for path in sorted(self.shards_dir.glob("shard-*.h5")):
            relative = path.relative_to(self.root).as_posix()
            if relative not in manifest_paths:
                issues.append(
                    IntegrityIssue(
                        "orphan_shard",
                        "A sealed or partial shard is not referenced by the manifest",
                        severity="warning",
                        path=str(path),
                    )
                )

        try:
            index_records = _read_records(self.index_path)
            index_ids = [str(item.get("sample_id")) for item in index_records]
            if len(index_ids) != len(set(index_ids)):
                issues.append(
                    IntegrityIssue(
                        "duplicate_scalar_index",
                        "The scalar index contains duplicate sample IDs",
                        path=str(self.index_path),
                    )
                )
            if set(index_ids) != seen_ids:
                issues.append(
                    IntegrityIssue(
                        "scalar_index_mismatch",
                        "Scalar index sample IDs differ from sealed shard sample IDs",
                        path=str(self.index_path),
                    )
                )
        except Exception as exc:
            issues.append(
                IntegrityIssue(
                    "scalar_index_invalid",
                    f"Could not parse scalar index: {type(exc).__name__}: {exc}",
                    path=str(self.index_path),
                )
            )

        self._validate_splits(seen_ids, actual_family_by_id, issues)
        if int(manifest.get("sample_count", -1)) != len(seen_ids):
            issues.append(
                IntegrityIssue(
                    "manifest_sample_count_mismatch",
                    f"Manifest says {manifest.get('sample_count')}; shards contain {len(seen_ids)}",
                    path=str(self.manifest_path),
                )
            )
        return IntegrityReport(
            dataset_id=str(manifest.get("dataset_id") or self.dataset_id),
            checked_shards=checked_shards,
            checked_samples=checked_samples,
            issues=tuple(issues),
        )

    def _load_manifest(self) -> dict[str, Any]:
        try:
            manifest = _read_document(self.manifest_path)
        except (OSError, ValueError) as exc:
            raise DatasetCorruptionError(f"Could not read dataset manifest: {exc}") from exc
        if not isinstance(manifest, dict) or manifest.get("schema_version") != self.schema_version or (manifest.get("encoding") != DATASET_BINDING if not self.legacy else "encoding" in manifest):
            raise DatasetCorruptionError(
                f"Unsupported dataset schema {manifest.get('schema_version') if isinstance(manifest, dict) else type(manifest).__name__!r}"
            )
        if not isinstance(manifest.get("shards"), list):
            raise DatasetCorruptionError("Manifest shards must be a list")
        return manifest

    def _shard_generation_matches(self, handle) -> bool:
        return (str(handle.attrs.get("schema_version", "")) == self.schema_version
                and (str(handle.attrs.get("encoding", "")) == DATASET_BINDING if not self.legacy else "encoding" not in handle.attrs))

    def _require_shard_generation(self, handle) -> None:
        if not self._shard_generation_matches(handle):
            raise DatasetCorruptionError("shard generation differs from the selected dataset")

    def _consistent_index_records(self, manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
        expected_ids = {
            str(sample_id)
            for shard in manifest.get("shards", [])
            for sample_id in shard.get("sample_ids", [])
        }
        try:
            records = _read_records(self.index_path)
        except DatasetCorruptionError:
            records = []
        actual_ids = [str(item.get("sample_id")) for item in records]
        if set(actual_ids) == expected_ids and len(actual_ids) == len(set(actual_ids)):
            return records
        return self._rebuild_index_from_manifest(manifest)

    def _rebuild_index_from_manifest(
        self, manifest: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for entry in manifest.get("shards", []):
            path = self.root / str(entry["path"])
            try:
                with h5py.File(path, "r") as handle:
                    for sample_id in sorted(handle["samples"].keys()):
                        self._require_shard_generation(handle)
                        record = self._read_metadata(handle["samples"][sample_id], "index")
                        records.append(record)
            except (OSError, KeyError, ValueError) as exc:
                raise DatasetCorruptionError(
                    f"Could not rebuild scalar index from {path}: {exc}"
                ) from exc
        return records

    def _write_shard(
        self, final_path: Path, shard_id: str, samples: Sequence[DatasetSample]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if final_path.exists():
            raise DatasetCorruptionError(f"Refusing to overwrite immutable shard {final_path}")
        temp_path = final_path.with_name(f".{final_path.name}.{uuid.uuid4().hex}.tmp")
        records: list[dict[str, Any]] = []
        created_at = _utc_now()
        try:
            with h5py.File(temp_path, "w", libver="latest") as handle:
                handle.attrs["schema_version"] = DATASET_SCHEMA_VERSION
                handle.attrs["encoding"] = DATASET_BINDING
                handle.attrs["dataset_id"] = self.dataset_id
                handle.attrs["shard_id"] = shard_id
                handle.attrs["created_at"] = created_at
                handle.attrs["sample_count"] = len(samples)
                handle.attrs["complete"] = False
                samples_group = handle.create_group("samples", track_order=True)
                for sample in samples:
                    sample_id = sample.resolved_sample_id
                    group = samples_group.create_group(sample_id, track_order=True)
                    group.attrs["complete"] = False
                    group.attrs["sample_id"] = sample_id
                    group.attrs["geometry_family"] = sample.geometry_family
                    group.attrs["template_id"] = sample.template_id
                    group.attrs["template_version"] = sample.template_version
                    group.attrs["completed_at"] = created_at
                    _write_text_dataset(group, "problem_yaml", canonical_yaml(sample.problem))
                    _write_text_dataset(
                        group, "provenance_yaml", canonical_yaml(sample.provenance)
                    )
                    _write_text_dataset(group, "fidelity_yaml", canonical_yaml(sample.fidelity))
                    _write_text_dataset(
                        group,
                        "requested_fidelity_yaml",
                        canonical_yaml(sample.requested_fidelity),
                    )
                    _write_text_dataset(group, "scalars_yaml", canonical_yaml(sample.scalars))
                    _write_text_dataset(group, "metadata_yaml", canonical_yaml(sample.metadata))
                    _write_hdf5_value(group, "inputs", sample.inputs)
                    _write_text_dataset(
                        group,
                        "identity_inputs_yaml",
                        canonical_yaml(sample.fingerprint_inputs),
                    )
                    _write_hdf5_value(group, "outputs", sample.outputs)
                    record = _sample_index_record(
                        sample,
                        shard=final_path.relative_to(self.root).as_posix(),
                        completed_at=created_at,
                    )
                    _write_text_dataset(group, "index_yaml", canonical_yaml(record))
                    group.attrs["complete"] = True
                    records.append(record)
                handle.attrs["complete"] = True
                handle.flush()
            # Windows requires a writable descriptor for a durable FlushFileBuffers call.
            with temp_path.open("r+b") as stream:
                os.fsync(stream.fileno())
            checksum = _sha256_file(temp_path)
            size_bytes = temp_path.stat().st_size
            os.replace(temp_path, final_path)
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

        entry = {
            "shard_id": shard_id,
            "path": final_path.relative_to(self.root).as_posix(),
            "sha256": checksum,
            "size_bytes": size_bytes,
            "sample_count": len(samples),
            "sample_ids": [sample.resolved_sample_id for sample in samples],
            "created_at": created_at,
            "complete": True,
        }
        return entry, records

    def _recover_orphans_locked(self) -> int:
        manifest = self._load_manifest()
        known_paths = {
            str(item.get("path") or "").replace("\\", "/")
            for item in manifest.get("shards", [])
        }
        recovered = 0
        for path in sorted(self.shards_dir.glob("shard-*.h5")):
            relative = path.relative_to(self.root).as_posix()
            if relative in known_paths:
                continue
            match = _SHARD_NAME.match(path.name)
            if not match:
                continue
            try:
                with h5py.File(path, "r") as handle:
                    if not bool(handle.attrs.get("complete", False)):
                        continue
                    if not self._shard_generation_matches(handle):
                        continue
                    if str(handle.attrs.get("dataset_id", "")) != self.dataset_id:
                        continue
                    sample_ids = sorted(str(item) for item in handle["samples"].keys())
                    if not sample_ids or any(
                        not bool(handle["samples"][sample_id].attrs.get("complete", False))
                        for sample_id in sample_ids
                    ):
                        continue
                    created_at = str(handle.attrs.get("created_at", _utc_now()))
                    shard_id = str(handle.attrs.get("shard_id", path.stem))
            except (OSError, KeyError):
                continue
            manifest["shards"].append(
                {
                    "shard_id": shard_id,
                    "path": relative,
                    "sha256": _sha256_file(path),
                    "size_bytes": path.stat().st_size,
                    "sample_count": len(sample_ids),
                    "sample_ids": sample_ids,
                    "created_at": created_at,
                    "complete": True,
                    "recovered_at": _utc_now(),
                }
            )
            manifest["sample_count"] = int(manifest.get("sample_count", 0)) + len(
                sample_ids
            )
            manifest["next_shard_index"] = max(
                int(manifest.get("next_shard_index", 0)), int(match.group(1)) + 1
            )
            known_paths.add(relative)
            recovered += 1
        if recovered:
            manifest["shards"] = sorted(
                manifest["shards"], key=lambda item: str(item["shard_id"])
            )
            manifest["updated_at"] = _utc_now()
            records = self._rebuild_index_from_manifest(manifest)
            _atomic_write_document(self.manifest_path, manifest)
            _atomic_write_records(
                self.index_path, sorted(records, key=lambda item: str(item["sample_id"]))
            )
        return recovered

    def _validate_splits(
        self,
        known_ids: set[str],
        family_by_id: Mapping[str, str],
        issues: list[IntegrityIssue],
    ) -> None:
        family_owners: dict[str, str] = {}
        sample_owners: dict[str, str] = {}
        found_split = False
        for split in _TERMINAL_SPLITS:
            path = self.splits_dir / f"{split}{self.document_suffix}"
            if not path.exists():
                continue
            found_split = True
            try:
                value = _read_document(path)
                split_ids = [str(item) for item in value.get("sample_ids", [])]
                if len(split_ids) != len(set(split_ids)):
                    raise ValueError("sample_ids contains duplicates")
                if value.get("dataset_id") != self.dataset_id:
                    raise ValueError("dataset_id does not match this dataset")
                if value.get("split") != split:
                    raise ValueError("split label does not match the filename")
                if int(value.get("sample_count", -1)) != len(split_ids):
                    raise ValueError("sample_count does not match sample_ids")
                supplied_checksum = str(value.get("sha256") or "")
                checksum_payload = dict(value)
                checksum_payload.pop("sha256", None)
                if value.get("schema_version") != self.schema_version or (value.get("encoding") != DATASET_BINDING if not self.legacy else "encoding" in value):
                    raise ValueError("split identity generation differs from dataset")
                expected_checksum = _identity(checksum_payload, "split", self.binding_format)
                if supplied_checksum != expected_checksum:
                    raise ValueError("split manifest checksum mismatch")
                unknown = set(split_ids).difference(known_ids)
                if unknown:
                    raise ValueError(f"unknown sample IDs: {sorted(unknown)[:3]}")
                actual_families = {
                    str(family_by_id.get(sample_id) or "") for sample_id in split_ids
                }
                if "" in actual_families:
                    raise ValueError("a split sample has no sealed geometry_family")
                declared_families = {str(item) for item in value.get("groups", [])}
                if actual_families != declared_families:
                    raise ValueError(
                        "declared groups differ from sample geometry_family values"
                    )
                if int(value.get("group_count", -1)) != len(actual_families):
                    raise ValueError("group_count does not match recomputed groups")
                for sample_id in split_ids:
                    if sample_id in sample_owners:
                        raise ValueError(
                            f"sample {sample_id} is in both {sample_owners[sample_id]} and {split}"
                        )
                    sample_owners[sample_id] = split
                for family in actual_families:
                    if family in family_owners:
                        raise ValueError(
                            f"geometry group {family!r} leaks across {family_owners[family]} and {split}"
                        )
                    family_owners[family] = split
            except (OSError, ValueError) as exc:
                issues.append(
                    IntegrityIssue(
                        "split_manifest_invalid",
                        f"Split {split} is invalid: {exc}",
                        path=str(path),
                    )
                )
        if found_split and set(sample_owners) != known_ids:
            missing = known_ids.difference(sample_owners)
            issues.append(
                IntegrityIssue(
                    "split_incomplete",
                    f"Split manifests omit {len(missing)} dataset sample(s)",
                    path=str(self.splits_dir),
                )
            )


def _sample_index_record(
    sample: DatasetSample, *, shard: str, completed_at: str
) -> dict[str, Any]:
    geometry_parameters: Mapping[str, Any] = {}
    if isinstance(sample.inputs.get("geometry_parameters"), Mapping):
        geometry_parameters = sample.inputs["geometry_parameters"]
    elif isinstance(sample.problem.get("geometry_parameters"), Mapping):
        geometry_parameters = sample.problem["geometry_parameters"]
    provenance_keys = (
        "backend",
        "comsol_version",
        "model_sha256",
        "result_sha256",
        "log_sha256",
        "solver_mode",
        "precision",
        "git_commit",
        "doe_seed",
        "template_version",
    )
    provenance_index = {
        key: sample.provenance[key]
        for key in provenance_keys
        if key in sample.provenance and _is_scalar(sample.provenance[key])
    }
    return {
        "sample_id": sample.resolved_sample_id,
        "shard": shard,
        "geometry_family": sample.geometry_family,
        "template_id": sample.template_id,
        "template_version": sample.template_version,
        "completed_at": completed_at,
        "scalars": dict(sample.scalars),
        "geometry_parameters": _scalar_subset(geometry_parameters),
        "provenance": provenance_index,
        "fidelity": _scalar_subset(sample.fidelity),
        "requested_fidelity": _scalar_subset(sample.requested_fidelity),
        "evaluation_tags": list(sample.metadata.get("evaluation_tags", []))
        if isinstance(sample.metadata.get("evaluation_tags"), (list, tuple))
        else [],
    }


def _scalar_subset(value: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): item for key, item in value.items() if _is_scalar(item)}


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, bool, int, float, np.generic))


def _validate_scalar_mapping(value: Mapping[str, Any], path: str) -> None:
    for key, item in value.items():
        if not _is_scalar(item):
            raise DatasetValidationError(f"{path}.{key} must be a scalar")
        if isinstance(item, (float, np.floating)) and not math.isfinite(float(item)):
            raise DatasetValidationError(f"{path}.{key} must be finite")


def _write_text_dataset(group: h5py.Group, name: str, value: str) -> None:
    dtype = h5py.string_dtype(encoding="utf-8")
    dataset = group.create_dataset(name, data=value, dtype=dtype)
    dataset.attrs["kind"] = "utf8"


def _read_text_dataset(dataset: h5py.Dataset) -> str:
    value = dataset[()]
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _write_hdf5_value(parent: h5py.Group, name: str, value: Any) -> None:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None:
        group = parent.create_group(name)
        group.attrs["kind"] = "none"
        return
    if isinstance(value, Mapping):
        group = parent.create_group(name, track_order=True)
        group.attrs["kind"] = "mapping"
        for key in sorted(value, key=lambda item: str(item)):
            encoded = quote(str(key), safe="") or "%00"
            _write_hdf5_value(group, encoded, value[key])
        return
    if isinstance(value, (list, tuple)):
        array = np.asarray(value)
        if array.dtype.kind != "O":
            _write_hdf5_array(parent, name, array)
            parent[name].attrs["kind"] = "tuple" if isinstance(value, tuple) else "list_array"
            return
        group = parent.create_group(name, track_order=True)
        group.attrs["kind"] = "tuple" if isinstance(value, tuple) else "list"
        group.attrs["length"] = len(value)
        for index, item in enumerate(value):
            _write_hdf5_value(group, f"{index:08d}", item)
        return
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "O":
            raise DatasetValidationError("Object-dtype arrays cannot be stored safely in HDF5")
        _write_hdf5_array(parent, name, value)
        parent[name].attrs["kind"] = "ndarray"
        return
    if isinstance(value, (str, Path)):
        _write_text_dataset(parent, name, str(value))
        return
    if isinstance(value, (bytes, bytearray)):
        dataset = parent.create_dataset(name, data=np.frombuffer(bytes(value), dtype=np.uint8))
        dataset.attrs["kind"] = "bytes"
        return
    if isinstance(value, (bool, int, float, complex)):
        if isinstance(value, float) and not math.isfinite(value):
            raise DatasetValidationError("Nonfinite floating-point values are not allowed")
        dataset = parent.create_dataset(name, data=value)
        dataset.attrs["kind"] = "scalar"
        return
    raise DatasetValidationError(f"Unsupported HDF5 value type: {type(value).__name__}")


def _write_hdf5_array(parent: h5py.Group, name: str, array: np.ndarray) -> None:
    kwargs: dict[str, Any] = {}
    if array.ndim > 0 and array.size >= 32 and array.dtype.kind not in "SUO":
        kwargs.update(compression="gzip", compression_opts=4, shuffle=True)
    if array.dtype.kind in "SU":
        dtype = h5py.string_dtype(encoding="utf-8")
        parent.create_dataset(name, data=array.astype(object), dtype=dtype)
    else:
        parent.create_dataset(name, data=array, **kwargs)


def _read_hdf5_value(node: h5py.Group | h5py.Dataset) -> Any:
    kind = str(node.attrs.get("kind", ""))
    if isinstance(node, h5py.Dataset):
        value = node[()]
        if kind == "utf8":
            return value.decode("utf-8") if isinstance(value, bytes) else str(value)
        if kind == "bytes":
            return bytes(np.asarray(value, dtype=np.uint8).tolist())
        if isinstance(value, np.ndarray):
            if value.dtype.kind in "SO":
                decode = np.vectorize(
                    lambda item: item.decode("utf-8") if isinstance(item, bytes) else str(item),
                    otypes=[object],
                )
                value = decode(value)
            if kind in {"list_array", "tuple"}:
                result = value.tolist()
                return tuple(result) if kind == "tuple" else result
            return value
        return value.item() if isinstance(value, np.generic) else value
    if kind == "none":
        return None
    if kind == "mapping":
        result: dict[str, Any] = {}
        for key in node.keys():
            decoded = "" if key == "%00" else unquote(key)
            result[decoded] = _read_hdf5_value(node[key])
        return result
    if kind in {"list", "tuple"}:
        values = [_read_hdf5_value(node[key]) for key in sorted(node.keys())]
        return tuple(values) if kind == "tuple" else values
    raise DatasetCorruptionError(f"Unknown HDF5 node kind {kind!r} at {node.name}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_document(path: Path):
    return yaml_io.read_yaml(path, max_bytes=MAX_METADATA_BYTES)


def _atomic_write_document(path: Path, value: Mapping[str, Any]) -> None:
    if path.suffix.lower() != ".yaml":
        raise DatasetValidationError("fresh dataset metadata requires YAML")
    _atomic_write_text(path, canonical_yaml(value))


def _atomic_write_records(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    if path.suffix.lower() != ".yaml":
        raise DatasetValidationError("fresh dataset records require YAML")
    _atomic_write_text(path, yaml_io.dump_all((_plain_data(dict(record)) for record in records), sort_keys=True, max_bytes=MAX_METADATA_BYTES))


def _read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_METADATA_BYTES:
            raise ValueError("record stream must be a bounded regular file")
        with path.open("rb") as stream:
            raw = stream.read(MAX_METADATA_BYTES + 1)
        if len(raw) > MAX_METADATA_BYTES:
            raise ValueError("record stream exceeds its byte limit")
        values = ([yaml_io.loads(line) for line in raw.splitlines() if line.strip()]
                  if path.suffix == ".jsonl" else yaml_io.load_all(raw, max_bytes=MAX_METADATA_BYTES))
        if any(not isinstance(value, dict) for value in values):
            raise ValueError("record stream requires mappings")
        return values
    except (OSError, UnicodeError, ValueError) as exc:
        raise DatasetCorruptionError(f"Could not read dataset records {path}: {exc}") from exc


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


class _FileLock(AbstractContextManager["_FileLock"]):
    def __init__(self, path: Path, *, timeout_seconds: float = 60.0):
        self.path = path
        self.timeout_seconds = timeout_seconds
        self._stream: Any = None

    def __enter__(self) -> "_FileLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("a+b")
        if self._stream.seek(0, os.SEEK_END) == 0:
            self._stream.write(b"0")
            self._stream.flush()
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            try:
                self._lock()
                return self
            except (OSError, BlockingIOError):
                if time.monotonic() >= deadline:
                    self._stream.close()
                    raise TimeoutError(f"Timed out acquiring dataset lock {self.path}")
                time.sleep(0.05)

    def _lock(self) -> None:
        self._stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(self._stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:  # pragma: no cover - exercised on POSIX CI
            import fcntl

            fcntl.flock(self._stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._stream is None:
            return
        try:
            self._stream.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:  # pragma: no cover - exercised on POSIX CI
                import fcntl

                fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)
        finally:
            self._stream.close()
