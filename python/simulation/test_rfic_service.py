"""Bounded actual-worker persistence, cancellation and result-admission checks."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pytest

from metaclaw_core import yaml_io
from metaclaw_core.rfic_demo_contract import default_project
from simulation import rfic_service as service_module
from simulation.rfic_service import RficService


OWNER = "rfic-field-verification"


def _finish(service: RficService, run_id: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = service.status(run_id, OWNER)
        if status["status"] in {"succeeded", "failed", "cancelled", "interrupted"} and run_id not in service.active:
            return status
        time.sleep(0.025)
    raise AssertionError(f"RFIC owned test worker did not terminate: {service.status(run_id, OWNER)}")


@pytest.fixture(scope="module")
def genuine_runs(tmp_path_factory):
    service = RficService(tmp_path_factory.mktemp("rfic-actual-worker"))
    project = default_project()
    baseline = service.submit(project, OWNER)
    baseline_status = _finish(service, baseline["run_id"])
    assert baseline_status["status"] == "succeeded", baseline_status
    result = service.result(baseline["run_id"], OWNER)
    # The full real HTTP transport fixture is reusable by mounted browser tests.
    retained = Path(__file__).resolve().parents[2] / "tmp" / "rfic-demo-20260920" / "genuine-service-result.json"
    retained.parent.mkdir(parents=True, exist_ok=True)
    retained.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    project["parts"]["AMP1"]["matched_gain_dB"] = 20.0
    gain = service.submit(project, OWNER)
    gain_status = _finish(service, gain["run_id"])
    assert gain_status["status"] == "succeeded", gain_status
    yield service, baseline, gain
    assert not service.active


def test_actual_subprocess_baseline_reopens_and_owner_isolated(genuine_runs):
    service, baseline, _ = genuine_runs
    run_id = baseline["run_id"]
    result = service.result(run_id, OWNER)
    assert result["circuit"]["run_id"] == result["field"]["run_id"] == run_id
    assert result["circuit"]["selected"]["radiated_power_W"] == pytest.approx(13.81969637094712e-6, rel=1e-10)
    assert any(result["field"]["e_rms_V_m"])
    manifest = yaml_io.read_yaml(service.root / run_id / "run.yaml")
    assert manifest["status"] == "succeeded"
    assert manifest["environment"]["numpy"] == np.__version__
    assert manifest["calculation_status"] == "completed"
    reopened = RficService(service.root)
    assert reopened.status(run_id, OWNER)["status"] == "succeeded"
    assert reopened.result(run_id, OWNER)["field"]["current_peak_A"] == result["circuit"]["selected"]["feed_current_peak_A"]
    assert reopened.list("another-owner") == {"jobs": []}
    for action in (service.status, service.result, service.cancel):
        with pytest.raises(KeyError, match="Unknown"):
            action(run_id, "another-owner")
    with pytest.raises(KeyError, match="Unknown"):
        service.artifact(run_id, "fields.npz", "another-owner")
    with pytest.raises(KeyError, match="Unknown"):
        service.artifact(run_id, "../request.yaml", OWNER)
    print(json.dumps({"check": "actual_subprocess_reopen_owner_isolation", "run_id": run_id, "passed": True}))


def test_rejects_cross_run_field_artifact_and_changed_input(genuine_runs):
    service, baseline, gain = genuine_runs
    run_id = baseline["run_id"]
    field_path = service.root / run_id / "fields.npz"
    original = field_path.read_bytes()
    try:
        field_path.write_bytes((service.root / gain["run_id"] / "fields.npz").read_bytes())
        with pytest.raises(ValueError, match="artifact driver binding"):
            service.result(run_id, OWNER)
    finally:
        field_path.write_bytes(original)
    input_path = service.root / run_id / "input.yaml"
    original_input = input_path.read_bytes()
    try:
        project = default_project()
        project["parts"]["AMP1"]["matched_gain_dB"] = 20.0
        input_path.write_text(yaml_io.dumps(project), encoding="utf-8")
        with pytest.raises(ValueError, match="input artifact binding"):
            service.result(run_id, OWNER)
    finally:
        input_path.write_bytes(original_input)
    assert service.result(run_id, OWNER)["run_id"] == run_id


@pytest.mark.parametrize("mutation", ["nonfinite", "coordinates", "mask", "rms", "real-only"])
def test_rejects_invalid_numerical_artifacts(genuine_runs, mutation):
    service, baseline, _ = genuine_runs
    field_path = service.root / baseline["run_id"] / "fields.npz"
    original = field_path.read_bytes()
    try:
        with np.load(field_path, allow_pickle=False) as source:
            arrays = {key: source[key].copy() for key in source.files}
        if mutation == "nonfinite":
            arrays["E_V_m"][0, 0, 0] = complex(float("nan"), 0)
        elif mutation == "coordinates":
            arrays["x_m"][0] = -0.5
        elif mutation == "mask":
            arrays["valid_mask"][64, 64] = True
        elif mutation == "rms":
            arrays["E_rms_V_m"][0, 0] *= 2
        elif mutation == "real-only":
            arrays["E_V_m"] = arrays["E_V_m"].real
        np.savez_compressed(field_path, **arrays)
        with pytest.raises(ValueError):
            service.result(baseline["run_id"], OWNER)
    finally:
        field_path.write_bytes(original)


def test_cancel_after_actual_worker_spawn_cannot_commit_success(tmp_path, monkeypatch):
    service = RficService(tmp_path / "cancel")
    original_popen = service_module.owned_process.popen
    spawned = []

    def cancel_after_spawn(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        spawned.append(process)
        run_id = Path(args[0][-1]).name
        assert service.cancel(run_id, OWNER)["status"] == "cancelled"
        return process

    monkeypatch.setattr(service_module.owned_process, "popen", cancel_after_spawn)
    job = service.submit(default_project(), OWNER)
    status = _finish(service, job["run_id"])
    assert spawned and status["status"] == "cancelled"
    assert spawned[0].returncode is not None
    manifest = yaml_io.read_yaml(service.root / job["run_id"] / "run.yaml")
    assert manifest["status"] == "cancelled"
    assert "No successful result" in manifest["admission"]
    with pytest.raises(RuntimeError, match="no admitted successful"):
        service.result(job["run_id"], OWNER)
    assert RficService(service.root).status(job["run_id"], OWNER)["status"] == "cancelled"
    print(json.dumps({"check": "cancel_actual_subprocess", "run_id": job["run_id"], "status": status["status"], "worker_returncode": spawned[0].returncode}))


def test_restart_marks_pending_jobs_interrupted_without_replay(tmp_path):
    root = tmp_path / "restart"
    service = RficService(root)
    for index, run_id in enumerate(("001122334455", "aabbccddeeff")):
        service.store.create({"id": run_id, "status": "queued", "input_hash": "unresolved-fixture", "project_revision": 1}, OWNER)
        service.store.allocate_queue_sequence(run_id, OWNER, max_pending=2)
        if index:
            assert service.store.claim(run_id, "previous-rfic-process", 12345)
    reopened = RficService(root)
    for run_id in ("001122334455", "aabbccddeeff"):
        assert reopened.status(run_id, OWNER)["status"] == "interrupted"
        assert yaml_io.read_yaml(root / run_id / "run.yaml")["status"] == "interrupted"
        with pytest.raises(RuntimeError, match="no admitted successful"):
            reopened.result(run_id, OWNER)
    assert not reopened.active


def test_nonfinite_input_and_unavailable_worker_fail_closed(tmp_path, monkeypatch):
    service = RficService(tmp_path / "invalid")
    project = default_project()
    project["analysis"]["carrier_Hz"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        service.submit(project, OWNER)
    assert not service.active and service.list(OWNER) == {"jobs": []}

    def missing_worker(_name):
        raise ModuleNotFoundError("metaclaw_solvers is unavailable")
    monkeypatch.setattr(service_module.importlib.util, "find_spec", missing_worker)
    assert service.readiness()["ready"] is False
