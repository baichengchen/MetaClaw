from __future__ import annotations

from metaclaw_core import yaml_io
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest


SIMULATION_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from distillation.dataset import (  # noqa: E402
    DatasetSample,
    DistillationDataset,
    SimulationFailure,
)


@pytest.fixture
def dataset_root():
    root = REPO_ROOT / "tmp" / "test_distillation_dataset" / uuid.uuid4().hex
    root.mkdir(parents=True)
    try:
        yield root
    finally:
        resolved = root.resolve()
        assert str(resolved).startswith(str((REPO_ROOT / "tmp").resolve()))
        shutil.rmtree(resolved, ignore_errors=True)


def _sample(index: int, family: str = "family-a") -> DatasetSample:
    node_count = index % 4 + 3
    return DatasetSample(
        problem={
            "problem_id": f"problem-{index}",
            "geometry_parameters": {"width_m": 0.01 + index * 1e-4},
            "coupling_graph": {"nodes": ["em", "thermal"], "edges": [["em", "thermal"]]},
        },
        inputs={
            "geometry_parameters": {"width_m": 0.01 + index * 1e-4},
            "node_coordinates": np.arange(node_count * 3, dtype=np.float64).reshape(node_count, 3),
            "element_connectivity": np.arange(node_count, dtype=np.int32),
        },
        outputs={
            "electric_field": np.full((node_count, 3), index + 1j * index),
            "temperature": np.linspace(295.0, 305.0 + index, node_count),
            "nested": {"displacement": np.zeros((node_count, 3))},
        },
        provenance={
            "backend": "comsol",
            "comsol_version": "6.2.0.290",
            "model_sha256": "a" * 64,
            "result_sha256": "b" * 64,
            "log_sha256": "c" * 64,
        },
        geometry_family=family,
        template_id="em-thermal",
        template_version="1.0",
        requested_fidelity={"mesh_level": index % 2},
        fidelity={"mesh_level": index % 2, "runtime_seconds": 1.5 + index},
        scalars={"peak_temperature_k": 305.0 + index, "converged": True},
        metadata={"evaluation_tags": ["unseen_dimensions"] if index % 3 == 0 else []},
    )


def test_append_roundtrip_dedup_checksum_and_public_index(dataset_root: Path):
    dataset = DistillationDataset(dataset_root, shard_capacity=2)
    samples = [_sample(0), _sample(1), _sample(2, "family-b")]

    report = dataset.append(samples)

    assert report.appended == 3
    assert len(report.shard_paths) == 2
    duplicate = dataset.append([_sample(0)])
    assert duplicate.appended == 0
    assert duplicate.duplicates == 1
    assert dataset.sample_ids() == sorted(sample.resolved_sample_id for sample in samples)
    assert dataset.manifest_summary()["shard_count"] == 2
    assert len(dataset.index_records()) == 3

    loaded = dataset.load_sample(samples[1].resolved_sample_id)
    np.testing.assert_array_equal(
        loaded.inputs["node_coordinates"], samples[1].inputs["node_coordinates"]
    )
    np.testing.assert_array_equal(
        loaded.outputs["electric_field"], samples[1].outputs["electric_field"]
    )
    assert loaded.requested_fidelity == samples[1].requested_fidelity
    assert dataset.validate_integrity().ok


def test_detects_corrupt_shard_checksum(dataset_root: Path):
    dataset = DistillationDataset(dataset_root)
    report = dataset.append([_sample(0)])
    shard = Path(report.shard_paths[0])

    with shard.open("ab") as stream:
        stream.write(b"corruption")

    integrity = dataset.validate_integrity()
    assert not integrity.ok
    assert "shard_checksum_mismatch" in {issue.code for issue in integrity.issues}


def test_geometry_grouped_splits_have_no_leakage_and_are_deterministic(dataset_root: Path):
    dataset = DistillationDataset(dataset_root, shard_capacity=5)
    samples = [
        _sample(family_index * 10 + member, f"geometry-{family_index}")
        for family_index in range(9)
        for member in range(2)
    ]
    dataset.append(samples)

    first = dataset.build_grouped_splits(seed=42)
    second = dataset.build_grouped_splits(seed=42)

    assert {
        name: value["sample_ids"] for name, value in first.items()
    } == {name: value["sample_ids"] for name, value in second.items()}
    assert all(first[name]["sample_count"] > 0 for name in ("train", "validation", "test"))
    family_sets = [set(first[name]["groups"]) for name in ("train", "validation", "test")]
    assert family_sets[0].isdisjoint(family_sets[1])
    assert family_sets[0].isdisjoint(family_sets[2])
    assert family_sets[1].isdisjoint(family_sets[2])
    assert set().union(*(set(first[name]["sample_ids"]) for name in first)) == set(
        dataset.sample_ids()
    )
    assert dataset.sample_ids("test") == first["test"]["sample_ids"]
    assert dataset.validate_integrity().ok


def test_recovers_sealed_orphan_after_manifest_interruption(dataset_root: Path):
    dataset = DistillationDataset(dataset_root)
    sample = _sample(0)
    dataset.append([sample])
    manifest_path = dataset_root / "manifest.yaml"
    manifest = yaml_io.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["shards"] = []
    manifest["sample_count"] = 0
    manifest["next_shard_index"] = 0
    manifest_path.write_text(yaml_io.dumps(manifest), encoding="utf-8")
    (dataset_root / "scalar_index.yaml").write_text("", encoding="utf-8")

    assert dataset.recover_orphan_shards() == 1
    assert dataset.sample_ids() == [sample.resolved_sample_id]
    assert dataset.validate_integrity().ok


def test_failure_manifest_is_explicit_and_attempt_preserving(dataset_root: Path):
    dataset = DistillationDataset(dataset_root)
    sample = _sample(0)
    failure = SimulationFailure(
        sample_id=sample.resolved_sample_id,
        problem_hash=sample.resolved_sample_id,
        problem=sample.problem,
        classification="nonconvergence",
        message="Newton solver did not converge",
        retryable=True,
        attempt=2,
        evidence={"log_sha256": "d" * 64},
    )

    dataset.record_failure(failure)

    records = dataset.failures(sample_id=sample.resolved_sample_id)
    assert len(records) == 1
    assert records[0]["classification"] == "nonconvergence"
    assert records[0]["attempt"] == 2
    assert dataset.manifest_summary()["failure_count"] == 1

