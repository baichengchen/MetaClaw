"""Strict evaluator ingestion of native Maxwell case exports."""

from __future__ import annotations

import hashlib
import io
from metaclaw_core import yaml_io
from . import data_protocol as data
from pathlib import Path
import stat
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse

from .core import CandidateField, MaxwellLinearProblem, sha256_array
from .dataset import DatasetError, write_experiment_dataset
from .fixtures import CANDIDATE_SOURCES, ExperimentCase


NATIVE_INGEST_SCHEMA = "metaclaw.maxwell-native-ingest-manifest/2.0"
NATIVE_CASE_SCHEMA = "metaclaw.maxwell-native-ingest-case/2.0"
MAX_INGEST_BYTES = 2 * 1024 * 1024 * 1024


class NativeIngestError(ValueError):
    pass


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _valid_sha256(value: Any) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _safe_payload(root: Path, relative: str) -> tuple[Path, bytes]:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise NativeIngestError("ingest path escapes input root")
    candidate = root / path
    cursor = candidate
    while cursor != root:
        if cursor.is_symlink():
            raise NativeIngestError("ingest path contains a symbolic link")
        cursor = cursor.parent
    resolved = candidate.resolve(strict=True)
    if root.resolve() not in resolved.parents:
        raise NativeIngestError("ingest payload resolves outside input root")
    info = resolved.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_INGEST_BYTES:
        raise NativeIngestError("ingest payload is invalid or too large")
    return resolved, resolved.read_bytes()


def _load_arrays(root: Path, entry: Mapping[str, Any]) -> dict[str, np.ndarray]:
    if set(entry) != {"relative_path", "sha256", "size_bytes"}:
        raise NativeIngestError("array payload entry has unexpected fields")
    if not _valid_sha256(entry["sha256"]):
        raise NativeIngestError("array payload hash is invalid")
    path, data = _safe_payload(root, str(entry["relative_path"]))
    if len(data) != int(entry["size_bytes"]) or _sha256_bytes(data) != entry["sha256"]:
        raise NativeIngestError(f"array payload hash/size mismatch: {path.name}")
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            arrays = {key: np.ascontiguousarray(archive[key]) for key in archive.files}
    except Exception as exc:
        raise NativeIngestError("array payload cannot be parsed") from exc
    if any(
        not np.all(np.isfinite(array.real))
        or (np.iscomplexobj(array) and not np.all(np.isfinite(array.imag)))
        for array in arrays.values()
    ):
        raise NativeIngestError("array payload contains non-finite values")
    return arrays


def _matrix(arrays: Mapping[str, np.ndarray], prefix: str):
    format_key = f"{prefix}_format"
    if format_key not in arrays or arrays[format_key].shape != (1,):
        raise NativeIngestError(f"{prefix} format is missing")
    code = int(arrays[format_key][0])
    if code == 0:
        key = f"{prefix}_dense"
        if key not in arrays:
            raise NativeIngestError(f"{prefix} dense payload is missing")
        return arrays[key]
    if code == 1:
        required = {
            f"{prefix}_data",
            f"{prefix}_indices",
            f"{prefix}_indptr",
            f"{prefix}_shape",
        }
        if not required.issubset(arrays):
            raise NativeIngestError(f"{prefix} sparse payload is incomplete")
        shape_array = arrays[f"{prefix}_shape"]
        if shape_array.shape != (2,):
            raise NativeIngestError(f"{prefix} sparse shape is invalid")
        matrix = sparse.csr_matrix(
            (
                arrays[f"{prefix}_data"],
                arrays[f"{prefix}_indices"],
                arrays[f"{prefix}_indptr"],
            ),
            shape=(int(shape_array[0]), int(shape_array[1])),
        )
        matrix.check_format(full_check=True)
        return matrix
    raise NativeIngestError(f"{prefix} format is unsupported")


def _load_manifest(path: Path) -> tuple[dict[str, Any], Path]:
    if path.is_symlink():
        raise NativeIngestError("ingest manifest cannot be a symbolic link")
    resolved = data.require_path(path).resolve(strict=True)
    try:
        value = yaml_io.read_yaml(resolved)
    except Exception as exc:
        raise NativeIngestError("ingest manifest is invalid YAML") from exc
    if not isinstance(value, dict) or value.get("schema") != NATIVE_INGEST_SCHEMA or value.get("encoding") != data.ENCODING:
        raise NativeIngestError("ingest manifest schema is invalid")
    return value, resolved.parent


def load_native_ingest_manifest(path: Path | str) -> tuple[tuple[ExperimentCase, ...], dict[str, Any]]:
    manifest, root = _load_manifest(Path(path))
    cases_value = manifest.get("cases")
    if not isinstance(cases_value, list) or not cases_value:
        raise NativeIngestError("ingest manifest has no cases")
    cases: list[ExperimentCase] = []
    for case_entry in cases_value:
        if not isinstance(case_entry, Mapping) or case_entry.get("schema") != NATIVE_CASE_SCHEMA or case_entry.get("encoding") != data.ENCODING:
            raise NativeIngestError("native case schema is invalid")
        arrays = _load_arrays(root, case_entry.get("arrays", {}))
        metadata = case_entry.get("problem")
        if not isinstance(metadata, Mapping):
            raise NativeIngestError("native problem metadata is invalid")
        required_arrays = {
            "source",
            "constraint_target",
            "projection_weight_diagonal",
            "qoi_vector",
            "reference_field",
        }
        if not required_arrays.issubset(arrays):
            raise NativeIngestError("native case arrays are incomplete")
        problem = MaxwellLinearProblem(
            problem_id=str(case_entry["problem_id"]),
            family=str(case_entry["family"]),
            operator=_matrix(arrays, "operator"),
            constraint_operator=_matrix(arrays, "constraint_operator"),
            source=arrays["source"],
            constraint_target=arrays["constraint_target"],
            projection_weight_diagonal=arrays["projection_weight_diagonal"],
            qoi_vector=arrays["qoi_vector"],
            qoi_scale=float(metadata["qoi_scale"]),
            stability_lower_bound=float(metadata["stability_lower_bound"]),
            constraint_labels=tuple(metadata["constraint_labels"]),
            expected_reciprocal=bool(metadata["expected_reciprocal"]),
            expected_passive=bool(metadata["expected_passive"]),
            phasor_convention=str(metadata["phasor_convention"]),
            passive_quadratic_form_sign=int(
                metadata["passive_quadratic_form_sign"]
            ),
            discretization=dict(metadata["discretization"]),
            evidence_class="external_native",
            metadata={
                "native_ingest_schema": NATIVE_INGEST_SCHEMA,
                "publication_measurement_eligible": True,
            },
        )
        candidate_entries = case_entry.get("candidates")
        if not isinstance(candidate_entries, list) or len(candidate_entries) != len(CANDIDATE_SOURCES):
            raise NativeIngestError("exact six-source candidate inventory is required")
        candidates: list[CandidateField] = []
        for index, candidate_entry in enumerate(candidate_entries):
            if not isinstance(candidate_entry, Mapping):
                raise NativeIngestError("candidate entry is invalid")
            if candidate_entry.get("source_kind") != CANDIDATE_SOURCES[index]:
                raise NativeIngestError("candidate sources are missing or out of order")
            field_key = f"candidate_{index}_field"
            basis_key = f"candidate_{index}_basis"
            if field_key not in arrays:
                raise NativeIngestError("candidate field array is missing")
            candidate = CandidateField(
                candidate_id=str(candidate_entry["candidate_id"]),
                source_kind=str(candidate_entry["source_kind"]),
                field=arrays[field_key],
                correction_basis=arrays.get(basis_key),
                metadata=dict(candidate_entry.get("metadata", {})),
            )
            declared_field_hash = candidate_entry.get("field_sha256")
            if declared_field_hash != sha256_array(candidate.field):
                raise NativeIngestError("candidate field identity mismatch")
            candidates.append(candidate)
        reference_metadata = case_entry.get("reference_metadata")
        if not isinstance(reference_metadata, Mapping):
            raise NativeIngestError("native reference metadata is invalid")
        case = ExperimentCase(
            problem=problem,
            reference_field=arrays["reference_field"],
            candidates=tuple(candidates),
            reference_metadata=dict(reference_metadata),
        )
        cases.append(case)
    ids = [case.problem.problem_id for case in cases]
    if len(ids) != len(set(ids)):
        raise NativeIngestError("native problem ids are not unique")
    if int(manifest.get("case_count", -1)) != len(cases):
        raise NativeIngestError("native ingest case count mismatch")
    identity = {
        "schema": NATIVE_INGEST_SCHEMA,
        "encoding": data.ENCODING,
        "case_count": len(cases),
        "case_ids_sha256": data.identity(ids),
        "manifest_sha256": data.identity(manifest),
    }
    return tuple(cases), identity


def ingest_native_dataset(
    manifest_path: Path | str,
    *,
    public_root: Path | str,
    private_root: Path | str,
    release_id: str,
) -> dict[str, Any]:
    cases, ingest_identity = load_native_ingest_manifest(manifest_path)
    dataset_identity = write_experiment_dataset(
        cases,
        public_root=public_root,
        private_root=private_root,
        release_id=release_id,
        release_class="evaluator_held_native",
    )
    return {
        "schema": "metaclaw.maxwell-native-ingest-result/2.0",
        "ingest_identity": ingest_identity,
        "dataset_identity": dataset_identity,
    }

