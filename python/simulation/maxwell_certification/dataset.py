"""Hash-bound public/private dataset exchange for native experiment campaigns."""

from __future__ import annotations

import hashlib
import io
from metaclaw_core import yaml_io
from . import data_protocol as data
import os
from pathlib import Path
import stat
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse

from .core import CandidateField, MaxwellLinearProblem, canonical_yaml_bytes, identity_yaml
from .fixtures import ExperimentCase


PUBLIC_MANIFEST_SCHEMA = "metaclaw.maxwell-experiment-public-manifest/2.0"
PRIVATE_MANIFEST_SCHEMA = "metaclaw.maxwell-experiment-private-manifest/2.0"
DATASET_IDENTITY_SCHEMA = "metaclaw.maxwell-experiment-dataset-identity/2.0"
MAX_ARRAY_FILE_BYTES = 512 * 1024 * 1024
MAX_NATIVE_ARTIFACT_BYTES = 100 * 1024 * 1024 * 1024
MAX_DIMENSION = 200_000
MAX_DENSE_ENTRIES = 25_000_000


class DatasetError(ValueError):
    pass


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _safe_regular_file(
    root: Path, relative: str, *, maximum_bytes: int = MAX_ARRAY_FILE_BYTES
) -> Path:
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise DatasetError("dataset relative path escapes its root")
    path = root / relative_path
    root_resolved = root.resolve()
    path_resolved = path.resolve(strict=True)
    if root_resolved not in path_resolved.parents:
        raise DatasetError("dataset file resolves outside its root")
    cursor = path
    while cursor != root:
        if cursor.is_symlink():
            raise DatasetError("dataset paths cannot contain symbolic links")
        cursor = cursor.parent
    info = path_resolved.stat()
    if not stat.S_ISREG(info.st_mode):
        raise DatasetError("dataset payload is not a regular file")
    if info.st_size > maximum_bytes:
        raise DatasetError("dataset payload exceeds the configured size limit")
    return path_resolved


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while True:
            block = stream.read(8 * 1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > MAX_NATIVE_ARTIFACT_BYTES:
                raise DatasetError("native artifact exceeds the configured size limit")
            digest.update(block)
    return digest.hexdigest(), size


def _atomic_copy_native(source: Path, destination: Path) -> tuple[str, int]:
    if source.is_symlink():
        raise DatasetError("native artifact source cannot be a symbolic link")
    source = source.resolve(strict=True)
    if not stat.S_ISREG(source.stat().st_mode):
        raise DatasetError("native artifact source is not a regular file")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    temporary = Path(temporary_name)
    digest = hashlib.sha256()
    size = 0
    try:
        with source.open("rb") as incoming, os.fdopen(descriptor, "wb") as outgoing:
            while True:
                block = incoming.read(8 * 1024 * 1024)
                if not block:
                    break
                size += len(block)
                if size > MAX_NATIVE_ARTIFACT_BYTES:
                    raise DatasetError("native artifact exceeds the configured size limit")
                digest.update(block)
                outgoing.write(block)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        if destination.exists():
            raise FileExistsError(destination)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return digest.hexdigest(), size


_FORBIDDEN_PUBLIC_KEYS = {
    "reference_field",
    "reference_metadata",
    "private_case_sha256",
    "native_artifact_source_path",
    "native_artifact_relative_path",
    "native_artifact_sha256",
    "native_wall_seconds",
    "native_peak_memory_bytes",
    "actual_smallest_singular_value",
    "oracle",
}


def _reject_private_public_keys(value: Any, *, path: str = "public") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key) in _FORBIDDEN_PUBLIC_KEYS:
                raise DatasetError(f"private key leaked into {path}: {key}")
            _reject_private_public_keys(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_private_public_keys(child, path=f"{path}[{index}]")


def _atomic_bytes(path: Path, value: bytes) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(path)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _npz_bytes(values: Mapping[str, np.ndarray]) -> bytes:
    stream = io.BytesIO()
    np.savez_compressed(stream, **values)
    return stream.getvalue()


def _problem_metadata(problem: MaxwellLinearProblem) -> dict[str, Any]:
    identity = problem.public_identity()
    array_hash_keys = {
        "operator_sha256",
        "constraint_operator_sha256",
        "source_sha256",
        "constraint_target_sha256",
        "projection_weight_diagonal_sha256",
        "qoi_vector_sha256",
    }
    return {key: value for key, value in identity.items() if key not in array_hash_keys}


def _public_arrays(case: ExperimentCase) -> dict[str, np.ndarray]:
    values: dict[str, np.ndarray] = {
        "source": case.problem.source,
        "constraint_target": case.problem.constraint_target,
        "projection_weight_diagonal": case.problem.projection_weight_diagonal,
        "qoi_vector": case.problem.qoi_vector,
    }
    _encode_matrix(values, "operator", case.problem.operator)
    _encode_matrix(values, "constraint_operator", case.problem.constraint_operator)
    for index, candidate in enumerate(case.candidates):
        values[f"candidate_{index}_field"] = candidate.field
        if candidate.correction_basis is not None:
            values[f"candidate_{index}_basis"] = candidate.correction_basis
    return values


def _encode_matrix(values: dict[str, np.ndarray], prefix: str, matrix: Any) -> None:
    if sparse.issparse(matrix):
        csr = sparse.csr_matrix(matrix, dtype=np.complex128)
        values[f"{prefix}_format"] = np.asarray([1], dtype=np.uint8)
        values[f"{prefix}_data"] = csr.data
        values[f"{prefix}_indices"] = csr.indices
        values[f"{prefix}_indptr"] = csr.indptr
        values[f"{prefix}_shape"] = np.asarray(csr.shape, dtype=np.int64)
    else:
        values[f"{prefix}_format"] = np.asarray([0], dtype=np.uint8)
        values[f"{prefix}_dense"] = np.asarray(matrix, dtype=np.complex128)


def _decode_matrix(arrays: Mapping[str, np.ndarray], prefix: str):
    format_key = f"{prefix}_format"
    if format_key not in arrays or arrays[format_key].shape != (1,):
        raise DatasetError(f"{prefix} matrix format is missing")
    format_code = int(arrays[format_key][0])
    if format_code == 0:
        dense_key = f"{prefix}_dense"
        if dense_key not in arrays:
            raise DatasetError(f"{prefix} dense matrix is missing")
        return np.ascontiguousarray(arrays[dense_key], dtype=np.complex128)
    if format_code == 1:
        keys = {
            f"{prefix}_data",
            f"{prefix}_indices",
            f"{prefix}_indptr",
            f"{prefix}_shape",
        }
        if not keys.issubset(arrays):
            raise DatasetError(f"{prefix} sparse matrix is incomplete")
        shape_values = arrays[f"{prefix}_shape"]
        if shape_values.shape != (2,):
            raise DatasetError(f"{prefix} sparse shape is invalid")
        shape = (int(shape_values[0]), int(shape_values[1]))
        try:
            matrix = sparse.csr_matrix(
                (
                    arrays[f"{prefix}_data"],
                    arrays[f"{prefix}_indices"],
                    arrays[f"{prefix}_indptr"],
                ),
                shape=shape,
            )
        except Exception as exc:
            raise DatasetError(f"{prefix} sparse matrix is invalid") from exc
        matrix.check_format(full_check=True)
        return matrix
    raise DatasetError(f"{prefix} matrix format is unsupported")


def _dataset_identity(
    *,
    release_id: str,
    release_class: str,
    public_manifest_sha256: str,
    private_manifest_sha256: str,
    case_count: int,
    case_ids_sha256: str,
) -> dict[str, Any]:
    body = {
        "schema": DATASET_IDENTITY_SCHEMA,
        "encoding": data.ENCODING,
        "release_id": release_id,
        "release_class": release_class,
        "public_manifest_sha256": public_manifest_sha256,
        "private_manifest_sha256": private_manifest_sha256,
        "case_count": case_count,
        "case_ids_sha256": case_ids_sha256,
    }
    return {**body, "release_digest": identity_yaml(body)}


def write_experiment_dataset(
    cases: Sequence[ExperimentCase],
    *,
    public_root: Path | str,
    private_root: Path | str,
    release_id: str,
    release_class: str = "repository_protocol_calibration",
) -> dict[str, Any]:
    if not release_id:
        raise DatasetError("release_id is required")
    if release_class not in {
        "repository_protocol_calibration",
        "evaluator_held_native",
    }:
        raise DatasetError("unsupported release_class")
    ordered = sorted(cases, key=lambda case: case.problem.problem_id)
    if not ordered:
        raise DatasetError("dataset must contain at least one case")
    ids = [case.problem.problem_id for case in ordered]
    if len(ids) != len(set(ids)):
        raise DatasetError("problem ids must be unique")
    public = Path(public_root).resolve()
    private = Path(private_root).resolve()
    if public == private or public in private.parents or private in public.parents:
        raise DatasetError("public and private roots must be disjoint")
    for root in (public, private):
        if root.exists() and any(root.iterdir()):
            raise DatasetError(f"dataset root is not empty: {root}")
        root.mkdir(parents=True, exist_ok=True)
        if root.is_symlink():
            raise DatasetError("dataset roots cannot be symbolic links")

    public_entries: list[dict[str, Any]] = []
    private_entries: list[dict[str, Any]] = []
    for index, case in enumerate(ordered):
        name = f"case-{index + 1:05d}.npz"
        public_relative = f"cases/{name}"
        private_relative = f"oracles/{name}"
        public_bytes = _npz_bytes(_public_arrays(case))
        private_bytes = _npz_bytes({"reference_field": case.reference_field})
        if len(public_bytes) > MAX_ARRAY_FILE_BYTES or len(private_bytes) > MAX_ARRAY_FILE_BYTES:
            raise DatasetError("dataset payload exceeds the configured size limit")
        _atomic_bytes(public / public_relative, public_bytes)
        _atomic_bytes(private / private_relative, private_bytes)
        public_entries.append(
            {
                "problem_id": case.problem.problem_id,
                "problem_sha256": case.problem.problem_sha256,
                "public_case_sha256": case.public_case_sha256,
                "relative_path": public_relative,
                "payload_sha256": _sha256_bytes(public_bytes),
                "payload_size_bytes": len(public_bytes),
                "problem": _problem_metadata(case.problem),
                "candidates": [candidate.identity() for candidate in case.candidates],
            }
        )
        reference_metadata = dict(case.reference_metadata)
        native_evidence: dict[str, Any] | None = None
        if case.problem.evidence_class == "external_native":
            source_path_value = reference_metadata.pop(
                "native_artifact_source_path", None
            )
            if not isinstance(source_path_value, str) or not source_path_value:
                raise DatasetError(
                    f"external native case lacks native_artifact_source_path: {case.problem.problem_id}"
                )
            artifact_relative = f"native-evidence/{index + 1:05d}.bin"
            artifact_sha, artifact_size = _atomic_copy_native(
                Path(source_path_value), private / artifact_relative
            )
            declared_sha = reference_metadata.get("native_artifact_sha256")
            if declared_sha is not None and declared_sha != artifact_sha:
                raise DatasetError("declared native artifact hash does not match bytes")
            reference_metadata.update(
                {
                    "native_artifact_sha256": artifact_sha,
                    "native_artifact_size_bytes": artifact_size,
                    "native_artifact_verified": True,
                }
            )
            native_evidence = {
                "relative_path": artifact_relative,
                "sha256": artifact_sha,
                "size_bytes": artifact_size,
            }
        stored_case = ExperimentCase(
            problem=case.problem,
            reference_field=case.reference_field,
            candidates=case.candidates,
            reference_metadata=reference_metadata,
        )
        private_entries.append(
            {
                "problem_id": case.problem.problem_id,
                "problem_sha256": case.problem.problem_sha256,
                "relative_path": private_relative,
                "payload_sha256": _sha256_bytes(private_bytes),
                "payload_size_bytes": len(private_bytes),
                "reference_metadata": reference_metadata,
                "private_case_sha256": stored_case.case_sha256,
                "native_evidence": native_evidence,
            }
        )
    case_ids_sha256 = identity_yaml(ids)
    public_manifest = {
        "schema": PUBLIC_MANIFEST_SCHEMA,
        "encoding": data.ENCODING,
        "release_id": release_id,
        "release_class": release_class,
        "case_count": len(ordered),
        "case_ids_sha256": case_ids_sha256,
        "cases": public_entries,
    }
    _reject_private_public_keys(public_manifest)
    private_manifest = {
        "schema": PRIVATE_MANIFEST_SCHEMA,
        "encoding": data.ENCODING,
        "release_id": release_id,
        "release_class": release_class,
        "case_count": len(ordered),
        "case_ids_sha256": case_ids_sha256,
        "cases": private_entries,
    }
    public_bytes = canonical_yaml_bytes(public_manifest)
    private_bytes = canonical_yaml_bytes(private_manifest)
    identity = _dataset_identity(
        release_id=release_id,
        release_class=release_class,
        public_manifest_sha256=_sha256_bytes(public_bytes),
        private_manifest_sha256=_sha256_bytes(private_bytes),
        case_count=len(ordered),
        case_ids_sha256=case_ids_sha256,
    )
    _atomic_bytes(public / "public-manifest.yaml", public_bytes + b"\n")
    _atomic_bytes(private / "private-manifest.yaml", private_bytes + b"\n")
    _atomic_bytes(public / "release-identity.yaml", canonical_yaml_bytes(identity) + b"\n")
    _atomic_bytes(private / "release-identity.yaml", canonical_yaml_bytes(identity) + b"\n")
    return identity


def _load_npz(path: Path, expected_sha256: str, expected_size: int) -> Mapping[str, np.ndarray]:
    data = path.read_bytes()
    if len(data) != expected_size or _sha256_bytes(data) != expected_sha256:
        raise DatasetError(f"dataset payload hash/size mismatch: {path.name}")
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            arrays = {name: np.ascontiguousarray(archive[name]) for name in archive.files}
    except Exception as exc:
        raise DatasetError(f"invalid dataset array archive: {path.name}") from exc
    total_entries = sum(int(array.size) for array in arrays.values())
    if total_entries > MAX_DENSE_ENTRIES:
        raise DatasetError("dataset arrays exceed the configured dense-entry limit")
    return arrays


def _read_data(path: Path) -> tuple[dict[str, Any], bytes]:
    data = path.read_bytes()
    try:
        value = yaml_io.loads(data)
    except Exception as exc:
        raise DatasetError(f"invalid YAML: {path.name}") from exc
    if not isinstance(value, dict):
        raise DatasetError(f"YAML mapping required: {path.name}")
    return value, canonical_yaml_bytes(value)


def load_experiment_dataset(
    public_root: Path | str,
    private_root: Path | str,
) -> tuple[tuple[ExperimentCase, ...], dict[str, Any]]:
    public = Path(public_root).resolve(strict=True)
    private = Path(private_root).resolve(strict=True)
    if public == private or public in private.parents or private in public.parents:
        raise DatasetError("public and private roots must be disjoint")
    if any((folder/name).exists() for folder in (public, private)
           for name in ('public-manifest.json', 'private-manifest.json', 'release-identity.json')):
        raise DatasetError('Original or mixed dataset is read-only; use explicit original metadata inspection')
    public_manifest_path = _safe_regular_file(public, "public-manifest.yaml")
    private_manifest_path = _safe_regular_file(private, "private-manifest.yaml")
    public_identity_path = _safe_regular_file(public, "release-identity.yaml")
    private_identity_path = _safe_regular_file(private, "release-identity.yaml")
    public_manifest, public_canonical = _read_data(public_manifest_path)
    private_manifest, private_canonical = _read_data(private_manifest_path)
    public_identity, _ = _read_data(public_identity_path)
    private_identity, _ = _read_data(private_identity_path)
    for document, schema in ((public_manifest, PUBLIC_MANIFEST_SCHEMA), (private_manifest, PRIVATE_MANIFEST_SCHEMA),
                             (public_identity, DATASET_IDENTITY_SCHEMA), (private_identity, DATASET_IDENTITY_SCHEMA)):
        data.current(document, schema)
    if public_identity != private_identity:
        raise DatasetError("public/private release identities do not match")
    if public_manifest.get("schema") != PUBLIC_MANIFEST_SCHEMA:
        raise DatasetError("public manifest schema mismatch")
    if private_manifest.get("schema") != PRIVATE_MANIFEST_SCHEMA:
        raise DatasetError("private manifest schema mismatch")
    public_entries = public_manifest.get("cases")
    private_entries = private_manifest.get("cases")
    if not isinstance(public_entries, list) or not isinstance(private_entries, list):
        raise DatasetError("manifest cases are invalid")
    private_by_id = {entry.get("problem_id"): entry for entry in private_entries if isinstance(entry, dict)}
    ids = [entry.get("problem_id") for entry in public_entries if isinstance(entry, dict)]
    if len(ids) != len(public_entries) or len(ids) != len(set(ids)):
        raise DatasetError("public case ids are invalid")
    if set(ids) != set(private_by_id):
        raise DatasetError("public/private case populations do not match")
    expected_identity = _dataset_identity(
        release_id=str(public_manifest.get("release_id")),
        release_class=str(public_manifest.get("release_class")),
        public_manifest_sha256=_sha256_bytes(public_canonical),
        private_manifest_sha256=_sha256_bytes(private_canonical),
        case_count=len(ids),
        case_ids_sha256=identity_yaml(ids),
    )
    if public_identity != expected_identity:
        raise DatasetError("release identity replay failed")
    for manifest in (public_manifest, private_manifest):
        if manifest.get("release_id") != expected_identity["release_id"]:
            raise DatasetError("release id mismatch")
        if manifest.get("release_class") != expected_identity["release_class"]:
            raise DatasetError("release class mismatch")
        if manifest.get("case_count") != len(ids):
            raise DatasetError("case count mismatch")
        if manifest.get("case_ids_sha256") != identity_yaml(ids):
            raise DatasetError("case id hash mismatch")

    cases: list[ExperimentCase] = []
    for public_entry in public_entries:
        problem_id = public_entry["problem_id"]
        private_entry = private_by_id[problem_id]
        public_path = _safe_regular_file(public, str(public_entry["relative_path"]))
        private_path = _safe_regular_file(private, str(private_entry["relative_path"]))
        arrays = _load_npz(
            public_path,
            str(public_entry["payload_sha256"]),
            int(public_entry["payload_size_bytes"]),
        )
        oracle_arrays = _load_npz(
            private_path,
            str(private_entry["payload_sha256"]),
            int(private_entry["payload_size_bytes"]),
        )
        reference_metadata = dict(private_entry.get("reference_metadata", {}))
        native_evidence = private_entry.get("native_evidence")
        if public_entry.get("problem", {}).get("evidence_class") == "external_native":
            if not isinstance(native_evidence, Mapping):
                raise DatasetError("external native evidence entry is missing")
            artifact_path = _safe_regular_file(
                private,
                str(native_evidence.get("relative_path")),
                maximum_bytes=MAX_NATIVE_ARTIFACT_BYTES,
            )
            artifact_sha, artifact_size = _sha256_file(artifact_path)
            if (
                artifact_sha != native_evidence.get("sha256")
                or artifact_size != native_evidence.get("size_bytes")
                or artifact_sha != reference_metadata.get("native_artifact_sha256")
                or artifact_size
                != reference_metadata.get("native_artifact_size_bytes")
            ):
                raise DatasetError("native evidence artifact replay failed")
            reference_metadata["native_artifact_verified"] = True
        elif native_evidence is not None:
            raise DatasetError("fixture cases cannot carry native evidence")
        metadata = public_entry.get("problem")
        if not isinstance(metadata, dict):
            raise DatasetError("problem metadata is invalid")
        if int(metadata.get("dimension", -1)) > MAX_DIMENSION:
            raise DatasetError("problem dimension exceeds the configured limit")
        required = {
            "operator_format",
            "constraint_operator_format",
            "source",
            "constraint_target",
            "projection_weight_diagonal",
            "qoi_vector",
        }
        if not required.issubset(arrays):
            raise DatasetError("public problem arrays are incomplete")
        problem = MaxwellLinearProblem(
            problem_id=str(metadata["problem_id"]),
            family=str(metadata["family"]),
            operator=_decode_matrix(arrays, "operator"),
            constraint_operator=_decode_matrix(arrays, "constraint_operator"),
            source=arrays["source"],
            constraint_target=arrays["constraint_target"],
            projection_weight_diagonal=arrays["projection_weight_diagonal"],
            qoi_vector=arrays["qoi_vector"],
            qoi_scale=float(metadata["qoi_scale"]),
            stability_lower_bound=(
                float(metadata["stability_lower_bound"])
                if metadata.get("stability_lower_bound") is not None
                else None
            ),
            constraint_labels=tuple(metadata.get("constraint_labels", ())),
            expected_reciprocal=bool(metadata["expected_reciprocal"]),
            expected_passive=bool(metadata["expected_passive"]),
            phasor_convention=str(metadata["phasor_convention"]),
            passive_quadratic_form_sign=int(
                metadata["passive_quadratic_form_sign"]
            ),
            discretization=dict(metadata.get("discretization", {})),
            evidence_class=str(metadata["evidence_class"]),
            metadata=dict(metadata.get("metadata", {})),
        )
        candidate_entries = public_entry.get("candidates")
        if not isinstance(candidate_entries, list) or not candidate_entries:
            raise DatasetError("candidate manifest is invalid")
        candidates: list[CandidateField] = []
        for index, candidate_entry in enumerate(candidate_entries):
            if not isinstance(candidate_entry, dict):
                raise DatasetError("candidate entry is invalid")
            field_key = f"candidate_{index}_field"
            basis_key = f"candidate_{index}_basis"
            if field_key not in arrays:
                raise DatasetError("candidate field is missing")
            candidate = CandidateField(
                candidate_id=str(candidate_entry["candidate_id"]),
                source_kind=str(candidate_entry["source_kind"]),
                field=arrays[field_key],
                correction_basis=arrays.get(basis_key),
                metadata=dict(candidate_entry.get("metadata", {})),
            )
            if candidate.identity() != candidate_entry:
                raise DatasetError("candidate identity replay failed")
            candidates.append(candidate)
        if set(oracle_arrays) != {"reference_field"}:
            raise DatasetError("private oracle archive has unexpected arrays")
        case = ExperimentCase(
            problem=problem,
            reference_field=oracle_arrays["reference_field"],
            candidates=tuple(candidates),
            reference_metadata=reference_metadata,
        )
        if case.problem.problem_sha256 != public_entry.get("problem_sha256"):
            raise DatasetError("problem identity replay failed")
        if case.public_case_sha256 != public_entry.get("public_case_sha256"):
            raise DatasetError("public case identity replay failed")
        if case.case_sha256 != private_entry.get("private_case_sha256"):
            raise DatasetError("private case identity replay failed")
        cases.append(case)
    return tuple(cases), expected_identity
