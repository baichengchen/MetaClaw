from __future__ import annotations

import shutil
import sys
import time
import uuid
from pathlib import Path

import pytest


SIMULATION_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from distillation import scheduler as scheduler_module  # noqa: E402
from distillation.resources import (  # noqa: E402
    DiskResource,
    GPUResource,
    ResourceAssignment,
    ResourceInventory,
    ResourcePlanner,
    ResourcePlanningError,
)
from distillation.scheduler import (  # noqa: E402
    ActiveLearningQueue,
    BackgroundJobManager,
    DOEGenerator,
    ParameterSpec,
)


@pytest.fixture
def runtime_root():
    root = REPO_ROOT / "tmp" / "test_distillation_scheduler" / uuid.uuid4().hex
    root.mkdir(parents=True)
    try:
        yield root
    finally:
        jobs = root / "jobs"
        if jobs.exists():
            manager = BackgroundJobManager(jobs)
            for job in manager.list(refresh=False):
                if job.get("status") in {"launching", "running", "cancellation_requested"}:
                    manager.cancel(job["job_id"], timeout_seconds=2)
        resolved = root.resolve()
        assert str(resolved).startswith(str((REPO_ROOT / "tmp").resolve()))
        shutil.rmtree(resolved, ignore_errors=True)


def test_sobol_lhs_boundaries_and_failure_boundary_are_deterministic():
    specs = [
        ParameterSpec("gap_m", 1e-4, 1e-2, scale="log10"),
        ParameterSpec("turns", 2, 12, dtype="int", boundary_values=(6,)),
    ]
    first = DOEGenerator(specs, seed=123)
    second = DOEGenerator(specs, seed=123)

    assert [item.parameters for item in first.sobol(8)] == [
        item.parameters for item in second.sobol(8)
    ]
    lhs = first.latin_hypercube(9)
    assert len({item.resolved_point_id for item in lhs}) == 9
    assert all(1e-4 <= item.parameters["gap_m"] <= 1e-2 for item in lhs)
    assert all(isinstance(item.parameters["turns"], int) for item in lhs)
    boundaries = first.boundary_cases(max_corners=16)
    assert any(item.metadata.get("boundary_kind") == "corner" for item in boundaries)
    near_failure = first.failure_boundary({"gap_m": 1e-3, "turns": 6})
    assert len(near_failure) == 4
    assert all(item.source == "failure_boundary" for item in near_failure)


def test_active_learning_queue_dedup_claim_complete_and_failure_enqueue(runtime_root: Path):
    generator = DOEGenerator([ParameterSpec("x", 0.0, 1.0)], seed=7)
    points = generator.sobol(3)
    queue = ActiveLearningQueue(runtime_root / "active_learning.yaml")

    created = queue.enqueue(
        points,
        score=0.8,
        reason="ensemble disagreement",
        model_version="model-1",
    )
    assert len(created) == 3
    assert queue.enqueue(
        points,
        score=0.8,
        reason="ensemble disagreement",
        model_version="model-1",
    ) == []
    claimed = queue.claim("worker-a")
    assert claimed is not None
    queue.complete(claimed["queue_id"], sample_id="sample-1")
    assert queue.records(status="completed")[0]["sample_id"] == "sample-1"
    boundary_ids = queue.enqueue_failure_boundary(
        generator, {"x": 0.5}, model_version="model-1"
    )
    assert len(boundary_ids) == 2


def _inventory() -> ResourceInventory:
    return ResourceInventory(
        captured_at="2026-07-13T00:00:00Z",
        hostname="test-host",
        operating_system="Windows-10-test",
        platform_release="10",
        python_executable=sys.executable,
        python_version="3.11",
        cpu_physical=28,
        cpu_logical=64,
        memory_total_bytes=256 * 1024**3,
        memory_available_bytes=240 * 1024**3,
        disks=(DiskResource("D:", "D:\\", "NTFS", 2 * 1024**4, 1024**4),),
        gpus=(GPUResource(0, "RTX test", 32 * 1024**3),),
        temp_dir=str(REPO_ROOT / "tmp"),
    )


def test_resource_planner_enforces_license_cpu_gpu_and_windows_affinity_evidence():
    planner = ResourcePlanner(_inventory())
    assignments = planner.plan(
        cpus_per_job=8,
        license_slots=3,
        reserve_logical_cpus=8,
        scratch_dir=str(REPO_ROOT / "tmp"),
    )
    assert len(assignments) == 3
    ResourcePlanner.validate_nonoverlapping(assignments)
    assert all(len(item.cpu_ids) == 8 for item in assignments)

    with pytest.raises(ResourcePlanningError, match="affinity error #115"):
        planner.plan(cpus_per_job=32, license_slots=1)
    with pytest.raises(ResourcePlanningError, match="capability evidence"):
        planner.plan(cpus_per_job=8, license_slots=1, gpu_requested=True)
    gpu_assignment = planner.plan(
        cpus_per_job=8,
        license_slots=2,
        gpu_requested=True,
        comsol_gpu_supported=True,
    )
    assert len(gpu_assignment) == 1
    assert gpu_assignment[0].gpu_ids == (0,)


def test_hidden_background_job_manifest_lifecycle_resume_and_cancel(runtime_root: Path):
    manager = BackgroundJobManager(runtime_root / "jobs")
    assignment = ResourceAssignment((0, 1), scratch_dir=str(runtime_root), label="test")
    completed = manager.launch(
        [sys.executable, "-c", "print('background-ok')"],
        working_directory=REPO_ROOT,
        resource_assignment=assignment,
    )
    final = manager.wait(completed["job_id"], timeout_seconds=20)
    assert final["status"] == "succeeded"
    assert final["return_code"] == 0
    assert final["launcher_pid"]
    assert final["supervisor_pid"]
    assert "background-ok" in Path(final["stdout_log"]).read_text(encoding="utf-8")
    assert final["manifest_path"].endswith("manifest.yaml")
    assert final["cancellation_command"]

    resumed = manager.resume(final["job_id"])
    resumed_final = manager.wait(resumed["job_id"], timeout_seconds=20)
    assert resumed_final["status"] == "succeeded"
    assert resumed_final["parent_job_id"] == final["job_id"]

    sleeping = manager.launch(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        working_directory=REPO_ROOT,
        resource_assignment=assignment,
    )
    deadline = time.monotonic() + 10
    while not manager.status(sleeping["job_id"], refresh=False).get("child_pid"):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    cancelled = manager.cancel(sleeping["job_id"], timeout_seconds=3)
    assert cancelled["status"] == "cancelled"


def test_background_job_tolerates_a_transient_process_identity_probe_failure(
    runtime_root: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = BackgroundJobManager(runtime_root / "jobs")
    assignment = ResourceAssignment((0, 1), scratch_dir=str(runtime_root), label="test")
    sleeping = manager.launch(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        working_directory=REPO_ROOT,
        resource_assignment=assignment,
    )
    deadline = time.monotonic() + 10
    while not manager.status(sleeping["job_id"], refresh=False).get("child_pid"):
        assert time.monotonic() < deadline
        time.sleep(0.05)

    real_process_matches = scheduler_module._process_matches
    monkeypatch.setattr(scheduler_module, "_process_matches", lambda *_args: False)
    transient = manager.status(sleeping["job_id"])
    assert transient["status"] == "running"
    assert transient.get("process_identity_missing_since_epoch_s")

    monkeypatch.setattr(scheduler_module, "_process_matches", real_process_matches)
    recovered = manager.status(sleeping["job_id"])
    assert recovered["status"] == "running"
    assert "process_identity_missing_since_epoch_s" not in recovered
    cancelled = manager.cancel(sleeping["job_id"], timeout_seconds=3)
    assert cancelled["status"] == "cancelled"
