from __future__ import annotations

from metaclaw_core import yaml_io
from pathlib import Path

import pytest
from dataclasses import replace
from scipy import sparse

from maxwell_certification.dataset import DatasetError, load_experiment_dataset, write_experiment_dataset
from maxwell_certification.fixtures import build_fixture_campaign


def test_public_private_dataset_round_trip(tmp_path: Path) -> None:
    cases = build_fixture_campaign(cases_per_family=1, dimension=20, constraint_count=3)
    public_root = tmp_path / "public"
    private_root = tmp_path / "private"
    identity = write_experiment_dataset(
        cases,
        public_root=public_root,
        private_root=private_root,
        release_id="fixture-round-trip",
    )
    loaded, replayed = load_experiment_dataset(public_root, private_root)
    assert identity == replayed
    assert len(loaded) == len(cases) == 5
    assert {case.problem.problem_id: case.case_sha256 for case in loaded} == {
        case.problem.problem_id: case.case_sha256 for case in cases
    }
    assert "reference_field" not in (public_root / "public-manifest.yaml").read_text()
    assert not any("reference" in path.name for path in (public_root / "cases").iterdir())


def test_dataset_payload_tamper_is_rejected(tmp_path: Path) -> None:
    cases = build_fixture_campaign(cases_per_family=1, dimension=20, constraint_count=3)
    public_root = tmp_path / "public"
    private_root = tmp_path / "private"
    write_experiment_dataset(cases, public_root=public_root, private_root=private_root, release_id="tamper")
    payload = next((public_root / "cases").iterdir())
    payload.write_bytes(payload.read_bytes() + b"tamper")
    with pytest.raises(DatasetError, match="hash/size"):
        load_experiment_dataset(public_root, private_root)


def test_dataset_manifest_tamper_is_rejected(tmp_path: Path) -> None:
    cases = build_fixture_campaign(cases_per_family=1, dimension=20, constraint_count=3)
    public_root = tmp_path / "public"
    private_root = tmp_path / "private"
    write_experiment_dataset(cases, public_root=public_root, private_root=private_root, release_id="manifest-tamper")
    path = public_root / "public-manifest.yaml"
    manifest = yaml_io.loads(path.read_text())
    manifest["release_id"] = "different"
    path.write_text(yaml_io.dumps(manifest), encoding="utf-8")
    with pytest.raises(DatasetError, match="release identity replay"):
        load_experiment_dataset(public_root, private_root)


def test_writer_rejects_nonempty_or_overlapping_roots(tmp_path: Path) -> None:
    cases = build_fixture_campaign(cases_per_family=1, dimension=20, constraint_count=3)
    root = tmp_path / "same"
    with pytest.raises(DatasetError, match="disjoint"):
        write_experiment_dataset(cases, public_root=root, private_root=root, release_id="bad")
    public = tmp_path / "public"
    public.mkdir()
    (public / "user-file").write_text("preserve", encoding="utf-8")
    with pytest.raises(DatasetError, match="not empty"):
        write_experiment_dataset(cases, public_root=public, private_root=tmp_path / "private", release_id="bad")


def test_sparse_dataset_round_trip_preserves_csr_identity(tmp_path: Path) -> None:
    original = list(
        build_fixture_campaign(cases_per_family=1, dimension=20, constraint_count=3)
    )
    first = original[0]
    sparse_problem = replace(
        first.problem,
        operator=sparse.csr_matrix(first.problem.operator),
        constraint_operator=sparse.csr_matrix(first.problem.constraint_operator),
    )
    original[0] = replace(first, problem=sparse_problem)
    public = tmp_path / "public"
    private = tmp_path / "private"
    write_experiment_dataset(
        original,
        public_root=public,
        private_root=private,
        release_id="sparse-round-trip",
    )
    loaded, _ = load_experiment_dataset(public, private)
    replayed = next(case for case in loaded if case.problem.problem_id == first.problem.problem_id)
    assert sparse.isspmatrix_csr(replayed.problem.operator)
    assert sparse.isspmatrix_csr(replayed.problem.constraint_operator)
    assert replayed.case_sha256 == original[0].case_sha256


def test_external_native_artifact_is_copied_and_replayed(tmp_path: Path) -> None:
    source = build_fixture_campaign(cases_per_family=1, dimension=20, constraint_count=3)[0]
    artifact = tmp_path / "native-result.bin"
    artifact.write_bytes(b"native-field-artifact")
    external = replace(
        source,
        problem=replace(
            source.problem,
            evidence_class="external_native",
            metadata={"publication_measurement_eligible": True},
        ),
        reference_metadata={
            "native_solver": True,
            "external_evaluator_attested": True,
            "stability_bound_verified": True,
            "independent_reference_verified": True,
            "stability_evidence_sha256": "b" * 64,
            "reference_validation_sha256": "c" * 64,
            "native_wall_seconds": 3.0,
            "native_peak_memory_bytes": 2048,
            "solver_id": "native/1",
            "native_artifact_source_path": str(artifact),
        },
    )
    public = tmp_path / "public-native"
    private = tmp_path / "private-native"
    write_experiment_dataset(
        (external,),
        public_root=public,
        private_root=private,
        release_id="native-artifact",
        release_class="evaluator_held_native",
    )
    loaded, _ = load_experiment_dataset(public, private)
    metadata = loaded[0].reference_metadata
    assert metadata["native_artifact_verified"]
    evidence_file = next((private / "native-evidence").iterdir())
    evidence_file.write_bytes(b"tampered")
    with pytest.raises(DatasetError, match="native evidence artifact replay"):
        load_experiment_dataset(public, private)
