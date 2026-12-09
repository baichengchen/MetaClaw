"""Real worker lifecycle, owner isolation and exact immutable result binding."""
from pathlib import Path
import time
import numpy as np
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.lens_contract import default_scene
from simulation.lens_service import LensService, validate_request
from simulation import lens_service


def finish(service, run_id, owner="lens-test"):
    deadline = time.monotonic()+45
    while time.monotonic()<deadline:
        status = service.status(run_id, owner)
        if status["status"] in {"succeeded", "failed", "cancelled"} and run_id not in service.active:
            return status
        time.sleep(.025)
    raise AssertionError("Owned lens worker failed to terminate within test allowance")


def small_scene():
    scene = default_scene()
    for side in ("tx", "rx"):
        scene[side].update(kind="single", counts=[1,1])
    scene["frequencies_Hz"] = [63e9]
    scene["lenses"][0]["grid_shape"] = [4,4]
    scene["observation"]["grid_shape"] = [7,9]
    scene["optimization"]["variables"] = []
    return scene


def test_partial_runtime_keeps_analytical_available_without_torch(tmp_path, monkeypatch):
    find = lens_service.importlib.util.find_spec
    monkeypatch.setattr(lens_service.importlib.util, "find_spec", lambda name: None if name == "torch" else find(name))
    monkeypatch.setattr(LensService, "model_selection", staticmethod(lambda **_: None))
    service = LensService(tmp_path)
    capabilities = service.capabilities(runtime_version="2026-09-21T21:00:00.000Z")
    assert capabilities["ready"] and capabilities["readiness"] == "partial"
    assert capabilities["api_version"] == capabilities["runtime"]["api_version"] == 1
    assert capabilities["runtime"]["version"] == "2026-09-21T21:00:00.000Z"
    assert capabilities["schemas"]["scene"] == "metahz.lens-scene/v1"
    assert capabilities["solvers"]["analytical"]["supported"]
    assert capabilities["search_modes"]["ga"]["supported"]
    assert not capabilities["solvers"]["pngf"]["supported"]
    assert not capabilities["solvers"]["hybrid"]["supported"]
    assert capabilities["solvers"]["pngf"]["missing_dependencies"] == ["torch"]
    with pytest.raises(RuntimeError, match="torch"):
        service.submit({"scene": small_scene(), "solver": "pngf"}, "test")
    assert service.list("test") == {"jobs": []}


def test_missing_worker_never_advertises_execution(tmp_path, monkeypatch):
    find = lens_service.importlib.util.find_spec
    monkeypatch.setattr(lens_service.importlib.util, "find_spec", lambda name: None if name.endswith("lens.worker") else find(name))
    monkeypatch.setattr(LensService, "model_selection", staticmethod(lambda **_: {"model": "existing", "base_url": "http://127.0.0.1:11434"}))
    capabilities = LensService(tmp_path).capabilities()
    assert not capabilities["ready"] and capabilities["readiness"] == "unavailable"
    assert all(not value["supported"] for value in capabilities["solvers"].values())
    assert all(not value["supported"] for value in capabilities["search_modes"].values())


def test_remote_selection_uses_existing_tunnel_only_on_execution(monkeypatch):
    from simulation import runtime_setup, remote_llm
    monkeypatch.setattr(runtime_setup, "tool_llm", lambda: {"provider": "remote_ollama", "model": "configured-model"})
    monkeypatch.setattr(remote_llm, "provider_entry", lambda: {"configured": True, "preset_id": "owned"})
    connections = []
    def connect():
        connections.append(True)
        return "http://127.0.0.1:18794", {"provider": "remote_ollama", "preset_id": "owned"}
    monkeypatch.setattr(remote_llm, "selected_execution_context", connect)
    discovery = LensService.model_selection(resolve_endpoint=False)
    assert discovery["model"] == "configured-model" and discovery["base_url"] is None
    assert connections == []
    execution = LensService.model_selection()
    assert execution["base_url"] == "http://127.0.0.1:18794" and execution["provider"] == "remote_ollama"
    assert connections == [True]
    monkeypatch.setattr(remote_llm, "provider_entry", lambda: {"configured": False})
    assert LensService.model_selection() is None
    assert connections == [True]  # no remote-to-local fallback


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    service = LensService(tmp_path_factory.mktemp("lens-worker"))
    job = service.submit({"scene":small_scene(), "solver":"analytical"}, "lens-test")
    status = finish(service, job["run_id"])
    assert status["status"] == "succeeded", status
    assert status["resources"]["scope"] == "windows_job_committed_memory_including_descendants"
    assert 0 < status["resources"]["peak_job_committed_bytes"] <= status["resources"]["enforced_limit_bytes"]
    return service, job["run_id"]


def test_real_worker_reopen_and_owner_isolation(completed):
    service, run_id = completed
    result = service.result(run_id,"lens-test")
    assert result["run_id"] == run_id
    assert result["scene"] == small_scene()
    assert result["candidate"]["lenses"][0]["thickness_m"]
    assert "lens.stl" in result["artifacts"]
    with np.load(service.artifact(run_id,"fields.npz","lens-test"),allow_pickle=False) as fields:
        assert fields["run_id"].item()==run_id
        assert np.iscomplexobj(fields["r0_tx_lens"])
    reopened=LensService(service.root)
    assert reopened.result(run_id,"lens-test")==result
    assert reopened.list("different-owner")=={"jobs":[]}
    for method in (service.status,service.result,service.cancel):
        with pytest.raises(KeyError):
            method(run_id,"different-owner")
    with pytest.raises(KeyError):
        service.artifact(run_id,"../request.yaml","lens-test")


def test_result_cannot_acquire_different_draft(completed):
    service, run_id=completed
    path=service.root/run_id/"result.yaml"
    original=path.read_bytes()
    value=yaml_io.read_yaml(path,max_bytes=48*1024*1024)
    value["scene"]["lenses"][0]["transform"]["position_m"][2]+=.01
    try:
        yaml_io.write_yaml(path,value,overwrite=True,max_bytes=48*1024*1024)
        with pytest.raises(ValueError,match="identity"):
            service.result(run_id,"lens-test")
    finally:
        path.write_bytes(original)


def test_cancel_rejects_late_result_and_does_not_cancel_unrelated_owner(tmp_path):
    service=LensService(tmp_path)
    job=service.submit({"scene":small_scene()},"lens-test")
    with pytest.raises(KeyError):
        service.cancel(job["run_id"],"other")
    service.cancel(job["run_id"],"lens-test")
    assert finish(service,job["run_id"])["status"]=="cancelled"
    with pytest.raises(RuntimeError):
        service.result(job["run_id"],"lens-test")


def test_previews_never_silently_launch_native_work():
    with pytest.raises(ValueError,match="analytical"):
        validate_request({"scene":small_scene(),"action":"preview","solver":"pngf"})
    with pytest.raises(ValueError):
        validate_request({"scene":small_scene(),"command":"execute"})


def test_cached_result_is_owned_copy_and_npz_coordinates_invalidate_admission(completed):
    service, run_id = completed
    first = service.result(run_id, "lens-test")
    first["metrics"]["target_intensity"] = -1
    assert service.result(run_id, "lens-test")["metrics"]["target_intensity"] >= 0
    path = service.root/run_id/"fields.npz"
    original = path.read_bytes()
    with np.load(path, allow_pickle=False) as evidence:
        changed = {name: evidence[name].copy() for name in evidence.files}
    changed["r0_points_m"][0, 2] += .01
    try:
        np.savez_compressed(path, **changed)
        with pytest.raises(ValueError, match="coordinates"):
            service.result(run_id, "lens-test")
        with pytest.raises(ValueError, match="coordinates"):
            service.artifact(run_id, "fields.npz", "lens-test")
    finally:
        path.write_bytes(original)


def test_npz_frequency_binding_and_top_level_candidate_rejection(completed):
    service, run_id = completed
    path = service.root/run_id/"fields.npz"
    original = path.read_bytes()
    with np.load(path, allow_pickle=False) as evidence:
        changed = {name: evidence[name].copy() for name in evidence.files}
    changed["r0_frequency_Hz"] = np.asarray(1e9)
    try:
        np.savez_compressed(path, **changed)
        with pytest.raises(ValueError, match="frequency identity"):
            service.result(run_id, "lens-test")
    finally:
        path.write_bytes(original)
    path = service.root/run_id/"result.yaml"
    original = path.read_bytes()
    changed = yaml_io.read_yaml(path, max_bytes=48*1024*1024)
    changed["candidate_id"] = "a-different-physical-candidate"
    try:
        yaml_io.write_yaml(path, changed, overwrite=True, max_bytes=48*1024*1024)
        with pytest.raises(ValueError, match="candidate identity"):
            service.result(run_id, "lens-test")
    finally:
        path.write_bytes(original)


def test_second_facade_preserves_live_worker_and_prevents_parallel_admission(tmp_path):
    service = LensService(tmp_path)
    job = service.submit({"scene": small_scene()}, "lens-test")
    reopened = LensService(tmp_path)
    assert reopened.worker_id == service.worker_id
    assert reopened.active is service.active
    with pytest.raises(RuntimeError, match="active"):
        reopened.submit({"scene": small_scene()}, "another-owner")
    assert finish(reopened, job["run_id"])["status"] == "succeeded"
    assert reopened.result(job["run_id"], "lens-test")["run_id"] == job["run_id"]


def test_restart_rejects_unstarted_queued_job_but_preserves_live_lease(tmp_path):
    service = LensService(tmp_path)
    job = {"id": "001122334455", "status": "queued", "created_at": "2026-09-21T00:00:00.000+00:00"}
    service.store.create(job, "lens-test")
    service.store.allocate_queue_sequence(job["id"], "lens-test", max_pending=1)
    restarted = LensService(tmp_path)
    assert restarted.status(job["id"], "lens-test")["status"] == "failed"
    live = dict(job, id="001122334456")
    service.store.create(live, "lens-test")
    service.store.allocate_queue_sequence(live["id"], "lens-test", max_pending=1)
    service.store.claim(live["id"], "existing-live-worker", 12345)
    reopened = LensService(tmp_path)
    assert reopened.status(live["id"], "lens-test")["status"] == "running"
    service.store.recover(now=time.time()+61)
    assert reopened.status(live["id"], "lens-test")["status"] == "failed"


def test_remote_or_invalid_model_selection_is_not_a_local_fallback(tmp_path, monkeypatch):
    import simulation.runtime_setup as setup
    import simulation.remote_llm as remote
    monkeypatch.setattr(setup, "tool_llm", lambda: {"provider": "remote_ollama", "model": "gemma4:31b"})
    monkeypatch.setattr(remote, "provider_entry", lambda: {"configured": False})
    assert LensService.model_selection() is None
    service = LensService(tmp_path)
    monkeypatch.setattr(service, "model_selection", lambda **_: (_ for _ in ()).throw(ValueError("Invalid local model endpoint")))
    capability = service.capabilities()
    assert capability["search_modes"]["ado"]["supported"] is False
    assert "Invalid local model endpoint" in capability["search_modes"]["ado"]["reason"]


@pytest.fixture(scope="module")
def reflective_completed(tmp_path_factory):
    """Reflective metal-backed example through the real owned worker: request -> job -> result -> export."""
    from metaclaw_core.lens_contract import reflective_metal_backed_scene
    scene = reflective_metal_backed_scene()
    scene["frequencies_Hz"] = [63e9]
    scene["observation"]["grid_shape"] = [7, 9]
    service = LensService(tmp_path_factory.mktemp("lens-reflective"))
    job = service.submit({"scene": scene, "solver": "analytical"}, "lens-test")
    status = finish(service, job["run_id"])
    assert status["status"] == "succeeded", status
    return service, job["run_id"], scene


def test_reflective_job_result_and_exports_are_admitted(reflective_completed):
    service, run_id, scene = reflective_completed
    result = service.result(run_id, "lens-test")
    assert result["scene"] == scene and result["candidate"]["lenses"][0]["interaction"] == "reflective"
    assert result["surfaces"][0]["response_kind"] == "reflection"
    assert result["target_summary"]["overall"] == "unspecified"
    assert {"lens.stl", "geometry.npz", "geometry.csv"} <= set(result["artifacts"])
    backing = result["geometry_export"]["pec_backing"][0]
    assert backing["thickness_m"] == 0.0 and backing["lens_id"] == "lens-1"
    with np.load(service.artifact(run_id, "geometry.npz", "lens-test"), allow_pickle=False) as mesh:
        assert mesh["candidate_id"].item() == result["candidate"]["id"]
        assert mesh["pec_backing_thickness_m"].tolist() == [0.0]
        assert mesh["vertices_m"][:, 2].max() <= 0.1+1e-12
    assert service.artifact(run_id, "lens.stl", "lens-test").stat().st_size > 0
    caps = service.capabilities()
    assert caps["family_examples"]["reflective_metal_backed"]["lenses"][0]["interaction"] == "reflective"
    assert caps["unit_cell_table"]["development_fixture"]["status"] == "development_fixture_not_qualified"
    assert caps["unit_cell_table"]["qualified_library_available"] is False


def test_zone_plate_job_exposes_pattern_artifacts(tmp_path):
    from metaclaw_core.lens_contract import metal_zone_plate_scene
    scene = metal_zone_plate_scene()
    scene["frequencies_Hz"] = [63e9]
    scene["observation"]["grid_shape"] = [7, 9]
    service = LensService(tmp_path)
    job = service.submit({"scene": scene, "solver": "analytical"}, "lens-test")
    assert finish(service, job["run_id"])["status"] == "succeeded"
    result = service.result(job["run_id"], "lens-test")
    assert {"pattern.yaml", "pattern.csv"} <= set(result["artifacts"]) and "lens.stl" not in result["artifacts"]
    pattern = yaml_io.read_yaml(service.artifact(job["run_id"], "pattern.yaml", "lens-test"))["patterns"][0]
    assert pattern["candidate_id"] == result["candidate"]["id"] and pattern["polylines"]
    with pytest.raises(KeyError):
        service.artifact(job["run_id"], "lens.stl", "lens-test")


def test_cancelled_checkpoint_artifacts_are_owner_bound_without_result_promotion(tmp_path):
    from metaclaw_solvers.lens.worker import checkpoint_best
    from metaclaw_solvers.lens.analytical import evaluate
    service = LensService(tmp_path)
    run_id = "001122334455"
    directory = tmp_path/run_id
    directory.mkdir()
    result = evaluate(small_scene(), fidelity="analytical")
    checkpoint_best(directory, run_id, result, {"evaluations": 3, "complete": False})
    service.store.create({"id": run_id, "status": "queued"}, "lens-test")
    service.cancel(run_id, "lens-test")
    assert service.status(run_id, "lens-test")["checkpoint_artifacts"] == ["best-checkpoint.yaml", "best-fields.npz"]
    assert service.list("lens-test")["jobs"][0]["checkpoint_artifacts"]
    assert b"metahz.lens-best-checkpoint/v1" in service.artifact(run_id, "best-checkpoint.yaml", "lens-test")
    assert service.artifact(run_id, "best-fields.npz", "lens-test").startswith(b"PK")
    with pytest.raises(KeyError):
        service.artifact(run_id, "best-fields.npz", "different-owner")
    with pytest.raises(RuntimeError):
        service.result(run_id, "lens-test")
