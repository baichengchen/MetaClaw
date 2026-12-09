from __future__ import annotations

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

from distillation.comsol_runner import ComsolDatasetRunner, SimulationCase  # noqa: E402
from distillation.dataset import DistillationDataset  # noqa: E402
from distillation.resources import ResourceAssignment  # noqa: E402


@pytest.fixture
def runner_roots():
    root = REPO_ROOT / "tmp" / "test_comsol_runner" / uuid.uuid4().hex
    root.mkdir(parents=True)
    try:
        yield root / "dataset", root / "work"
    finally:
        resolved = root.resolve()
        assert str(resolved).startswith(str((REPO_ROOT / "tmp").resolve()))
        shutil.rmtree(resolved, ignore_errors=True)


def _case() -> SimulationCase:
    return SimulationCase(
        problem={"problem_id": "verified-case", "execution": {"template_path": "model.mph"}},
        geometry_family="actuator-family",
        template_id="em-thermal-structural",
        template_version="1.0",
        inputs={"geometry_parameters": {"gap_m": 1e-3}},
        requested_fidelity={"mesh": "normal", "precision": "fp64"},
    )


def _verified_result() -> dict:
    return {
        "success": True,
        "backend": "comsol",
        "outputs": {
            "temperature": np.array([295.0, 301.0]),
            "electric_field": np.array([[1.0 + 2.0j, 0.0j, 3.0j]]),
        },
        "inputs": {
            "mesh": {
                "coordinates_m": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                "elements": {"edge": {"connectivity": [[0, 1]]}},
            },
            "parameters": [{"name": "gap_m", "expression": "1e-3[m]"}],
        },
        "scalars": {"peak_temperature_k": 301.0},
        "provenance": {
            "backend": "comsol",
            "solver_execution_verified": True,
            "comsol_version": "6.2.0.290",
            "model_sha256": "a" * 64,
            "result_sha256": "b" * 64,
            "log_sha256": "c" * 64,
        },
        "fidelity": {
            "precision": "fp64",
            "convergence": {"state": "converged", "evidence": ["Stationary Solver converged"]},
        },
        "solver": {"name": "PARDISO", "cores": 8},
        "artifacts": {"result_mph": "result.mph", "solver_log": "solver.log"},
    }


def test_commits_only_artifact_verified_agent_a_signature(runner_roots):
    dataset_root, work_root = runner_roots
    calls = []

    def backend(problem, output_dir, *, resource_assignment=None):
        calls.append((problem, output_dir, resource_assignment))
        return _verified_result()

    dataset = DistillationDataset(dataset_root)
    runner = ComsolDatasetRunner(backend, dataset, work_root)
    case = _case()
    outcome = runner.run_case(case, ResourceAssignment(tuple(range(8)), label="worker"))

    assert outcome.status == "committed"
    assert outcome.to_dict()["dataset_commit_success"] is True
    assert outcome.to_dict()["scientific_success"] is False
    assert calls[0][2]["cpu_count"] == 8
    assert calls[0][2]["cores"] == 8
    assert calls[0][2]["parameters"] == {"gap_m": 1e-3}
    assert calls[0][0]["parameter_overrides"] == {"gap_m": 1e-3}
    loaded = dataset.load_sample(case.sample_id)
    assert loaded.provenance["solver_execution_verified"] is True
    assert loaded.provenance["scientific_success"] is False
    assert loaded.provenance["arbitrary_customer_model_scientific_validity"] is False
    assert loaded.provenance["evidence_scope"] == "solver_process_and_exported_artifacts_only"
    assert loaded.metadata["solver"]["name"] == "PARDISO"
    assert loaded.metadata["artifacts"]["result_mph"] == "result.mph"
    assert loaded.inputs["mesh"]["coordinates_m"] == [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]

    changed = SimulationCase(
        problem=case.problem,
        geometry_family=case.geometry_family,
        template_id=case.template_id,
        template_version=case.template_version,
        inputs={"geometry_parameters": {"gap_m": 2e-3}},
        requested_fidelity=case.requested_fidelity,
    )
    assert changed.sample_id != case.sample_id


def test_rejects_false_success_and_problem_hash_is_canonical_sample_id(runner_roots):
    dataset_root, work_root = runner_roots

    def fake_backend(request):
        result = _verified_result()
        result["provenance"] = dict(result["provenance"], solver_execution_verified=False)
        result["synthetic"] = True
        return result

    dataset = DistillationDataset(dataset_root)
    outcome = ComsolDatasetRunner(fake_backend, dataset, work_root).run_case(
        _case(), ResourceAssignment((0, 1))
    )

    assert outcome.status == "failed"
    assert outcome.failure is not None
    assert outcome.failure.classification == "backend_contract_error"
    assert outcome.failure.problem_hash == _case().sample_id
    assert dataset.sample_ids() == []
    assert dataset.manifest_summary()["failure_count"] == 1


def test_rejects_generic_backend_scientific_success_claim(runner_roots):
    dataset_root, work_root = runner_roots

    def fake_backend(problem, output_dir, *, resource_assignment=None):
        result = _verified_result()
        result["outcome_contract"] = {
            "status": "verified",
            "scientific_success": True,
        }
        return result

    dataset = DistillationDataset(dataset_root)
    outcome = ComsolDatasetRunner(fake_backend, dataset, work_root).run_case(
        _case(), ResourceAssignment((0, 1))
    )

    assert outcome.status == "failed"
    assert outcome.failure is not None
    assert outcome.failure.classification == "backend_contract_error"
    assert "scientific-success claim" in outcome.failure.message
    assert dataset.sample_ids() == []


def test_affinity_error_retries_once_with_smaller_assignment(runner_roots):
    dataset_root, work_root = runner_roots
    cpu_counts = []

    def backend(problem, output_dir, *, resource_assignment=None):
        cpu_counts.append(resource_assignment["cpu_count"])
        if len(cpu_counts) == 1:
            return {
                "success": False,
                "backend": "comsol",
                "failure": {
                    "category": "process_failed",
                    "message": "OMP Error #115: kmp_set_affinity: invalid mask",
                    "retryable": True,
                    "evidence": {"return_code": 3},
                },
            }
        return _verified_result()

    dataset = DistillationDataset(dataset_root)
    runner = ComsolDatasetRunner(backend, dataset, work_root)
    outcome = runner.run_case(_case(), ResourceAssignment(tuple(range(32))))

    assert outcome.status == "committed"
    assert outcome.attempts == 2
    assert cpu_counts == [32, 16]
    assert dataset.failures() == []
