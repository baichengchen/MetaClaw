from __future__ import annotations

import hashlib
from metaclaw_core import yaml_io
from maxwell_certification.data_protocol import ENCODING
from pathlib import Path

import numpy as np
import pytest

from maxwell_certification.core import sha256_array
from maxwell_certification.dataset import load_experiment_dataset
from maxwell_certification.fixtures import build_fixture_campaign
from maxwell_certification.native_ingest import (
    NATIVE_CASE_SCHEMA,
    NATIVE_INGEST_SCHEMA,
    NativeIngestError,
    ingest_native_dataset,
    load_native_ingest_manifest,
)


def _candidate_metadata(candidate) -> dict:
    source_kind = candidate.source_kind
    common = {
        "candidate_generation_attested": True,
        "candidate_artifact_sha256": sha256_array(candidate.field),
        "correction_basis_sha256": sha256_array(candidate.correction_basis),
        "candidate_generation_wall_seconds": 0.5,
        "training_amortized_wall_seconds": 0.1,
        "candidate_peak_memory_bytes": 500_000,
    }
    specific = {
        "coarse_native_proxy": {"solver_id": "native/1", "project_sha256": "d" * 64, "mesh_dof": 1000},
        "parameter_interpolation": {"training_case_ids": ["train-1"], "interpolator_source_sha256": "d" * 64, "no_test_reference_access": True},
        "reduced_order_model": {"snapshot_ids": ["train-1"], "basis_sha256": "d" * 64, "basis_dimension": 8, "no_test_reference_access": True},
        "neural_surrogate_proxy": {"checkpoint_sha256": "d" * 64, "training_manifest_sha256": "e" * 64, "inference_source_sha256": "f" * 64, "no_test_reference_access": True},
        "analytic_diagonal_approximation": {"method_source_sha256": "d" * 64, "declared_validity_domain": "test"},
        "adversarial_hallucination": {"evaluator_corruption_id": "corruption-1", "clean_candidate_sha256": "d" * 64, "corruption_source_sha256": "e" * 64},
    }
    return {**common, **specific[source_kind]}


def _write_ingest_fixture(tmp_path: Path) -> Path:
    case = build_fixture_campaign(cases_per_family=1, dimension=20, constraint_count=3)[0]
    arrays = {
        "operator_format": np.asarray([0], dtype=np.uint8),
        "operator_dense": case.problem.operator,
        "constraint_operator_format": np.asarray([0], dtype=np.uint8),
        "constraint_operator_dense": case.problem.constraint_operator,
        "source": case.problem.source,
        "constraint_target": case.problem.constraint_target,
        "projection_weight_diagonal": case.problem.projection_weight_diagonal,
        "qoi_vector": case.problem.qoi_vector,
        "reference_field": case.reference_field,
    }
    candidates = []
    for index, candidate in enumerate(case.candidates):
        arrays[f"candidate_{index}_field"] = candidate.field
        arrays[f"candidate_{index}_basis"] = candidate.correction_basis
        candidates.append(
            {
                "candidate_id": candidate.candidate_id,
                "source_kind": candidate.source_kind,
                "field_sha256": sha256_array(candidate.field),
                "metadata": _candidate_metadata(candidate),
            }
        )
    array_path = tmp_path / "case.npz"
    np.savez_compressed(array_path, **arrays)
    array_bytes = array_path.read_bytes()
    artifact = tmp_path / "native-artifact.bin"
    artifact.write_bytes(b"native-evaluator-field")
    manifest = {
        "schema": NATIVE_INGEST_SCHEMA,
        "encoding": ENCODING,
        "case_count": 1,
        "cases": [
            {
                "schema": NATIVE_CASE_SCHEMA,
                "encoding": ENCODING,
                "problem_id": case.problem.problem_id,
                "family": case.problem.family,
                "arrays": {
                    "relative_path": "case.npz",
                    "sha256": hashlib.sha256(array_bytes).hexdigest(),
                    "size_bytes": len(array_bytes),
                },
                "problem": {
                    "qoi_scale": case.problem.qoi_scale,
                    "stability_lower_bound": case.problem.stability_lower_bound,
                    "constraint_labels": list(case.problem.constraint_labels),
                    "expected_reciprocal": True,
                    "expected_passive": True,
                    "phasor_convention": "exp(-iwt)",
                    "passive_quadratic_form_sign": 1,
                    "discretization": {"kind": "test-native"},
                },
                "candidates": candidates,
                "reference_metadata": {
                    "native_solver": True,
                    "external_evaluator_attested": True,
                    "stability_bound_verified": True,
                    "independent_reference_verified": True,
                    "stability_evidence_sha256": "b" * 64,
                    "reference_validation_sha256": "c" * 64,
                    "native_wall_seconds": 3.0,
                    "native_peak_memory_bytes": 2_000_000,
                    "solver_id": "native/1",
                    "native_artifact_source_path": str(artifact),
                },
            }
        ],
    }
    manifest_path = tmp_path / "manifest.yaml"
    yaml_io.write_yaml(manifest_path, manifest)
    return manifest_path


def test_native_ingest_to_hash_bound_dataset(tmp_path: Path) -> None:
    manifest = _write_ingest_fixture(tmp_path)
    cases, identity = load_native_ingest_manifest(manifest)
    assert len(cases) == identity["case_count"] == 1
    result = ingest_native_dataset(
        manifest,
        public_root=tmp_path / "public",
        private_root=tmp_path / "private",
        release_id="native-ingest-test",
    )
    assert result["dataset_identity"]["release_class"] == "evaluator_held_native"
    loaded, _ = load_experiment_dataset(tmp_path / "public", tmp_path / "private")
    assert loaded[0].reference_metadata["native_artifact_verified"]


def test_native_ingest_payload_tamper_is_rejected(tmp_path: Path) -> None:
    manifest = _write_ingest_fixture(tmp_path)
    array_path = tmp_path / "case.npz"
    array_path.write_bytes(array_path.read_bytes() + b"tamper")
    with pytest.raises(NativeIngestError, match="hash/size"):
        load_native_ingest_manifest(manifest)
