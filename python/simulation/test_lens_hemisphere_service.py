"""A bounded v2 shell job retains exact scalar evidence and rejects stale data."""
from copy import deepcopy
import time

import pytest

from metaclaw_core import yaml_io
from metaclaw_core.hemisphere_contract import default_scene, patch_count, RESULT_SCHEMA
from metaclaw_solvers.lens.worker import run
from simulation.lens_service import LensService, _validate_hemisphere_result, validate_request


def small_scene():
    scene = default_scene()
    scene["shell"]["inner_radius_m"] = 0.03
    scene["shell"]["nominal_pitch_m"] = 0.005
    scene["target_m"] = [0.0, 0.0, 10.0]
    scene["observation"]["offsets_m"] = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]
    scene["optimization"]["max_seconds"] = 60.0
    return scene


def test_hemisphere_request_is_distinct_and_evaluate_only():
    request = {"scene": small_scene(), "solver": "analytical", "search_mode": "ado", "action": "evaluate"}
    assert validate_request(request) == request
    for change in ({"solver": "pngf"}, {"search_mode": "ga"}, {"action": "optimize"}):
        with pytest.raises(ValueError, match="Hemispherical radome"):
            validate_request({**request, **change})


def test_hemisphere_worker_result_and_fields_are_bound_to_exact_scene(tmp_path):
    scene = small_scene()
    run_id = "aabbccddeeff"
    request = {"scene": scene, "solver": "analytical", "search_mode": "ado",
               "action": "evaluate", "run_id": run_id}
    yaml_io.write_yaml(tmp_path/"request.yaml", request)
    result = run(tmp_path)
    assert result["schema"] == RESULT_SCHEMA
    assert result["evaluation"]["physical_patch_count"] == patch_count(scene)
    assert result["evaluation"]["evaluated_patch_count"] == patch_count(scene)
    assert result["evaluation"]["full_wave"] is False
    assert result["candidate"]["representation"] == "quantized_hemisphere_shell_height_function"
    assert not (tmp_path/"lens.stl").exists()
    _validate_hemisphere_result(tmp_path, result, request, run_id)

    wrong = deepcopy(result)
    wrong["evaluation"]["evaluated_patch_count"] -= 1
    with pytest.raises(ValueError, match="complete scalar surface"):
        _validate_hemisphere_result(tmp_path, wrong, request, run_id)
    wrong = deepcopy(result)
    wrong["observation"]["lens"]["real"][0] += 1.0
    with pytest.raises(ValueError, match="retained evidence"):
        _validate_hemisphere_result(tmp_path, wrong, request, run_id)
    wrong = deepcopy(result)
    wrong["evaluation"]["full_wave"] = True
    with pytest.raises(ValueError, match="complete scalar surface"):
        _validate_hemisphere_result(tmp_path, wrong, request, run_id)
    csv_path = tmp_path/"fields.csv"
    rows = csv_path.read_text(encoding="utf-8").splitlines()
    first = rows[1].split(",")
    first[3] = str(float(first[3]) + 1.0)
    rows[1] = ",".join(first)
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="CSV differs"):
        _validate_hemisphere_result(tmp_path, result, request, run_id)


def test_hemisphere_capability_has_separate_preset(monkeypatch, tmp_path):
    monkeypatch.setattr(LensService, "model_selection", staticmethod(lambda **_: None))
    cap = LensService(tmp_path).capabilities()["hemisphere_radome"]
    assert cap["scene_schema"] == "metahz.lens-hemisphere/v2"
    assert cap["result_schema"] == RESULT_SCHEMA
    assert cap["preset"]["shell"]["inner_radius_m"] == 2.49
    assert cap["full_wave"] is False
    assert cap["supported_action"] == "evaluate"


def test_hemisphere_owned_service_job_admits_fresh_scalar_result(tmp_path):
    service = LensService(tmp_path)
    request = {"scene": small_scene(), "solver": "analytical", "search_mode": "ado",
               "action": "evaluate"}
    run_id = service.submit(request, "test-owner")["run_id"]
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status = service.status(run_id, "test-owner")
        if status["status"] in {"succeeded", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert status["status"] == "succeeded", status
    result = service.result(run_id, "test-owner")
    assert result["evaluation"]["evaluated_patch_count"] == patch_count(request["scene"])
    assert result["candidate_id"] == result["candidate"]["id"]
    assert service.artifact(run_id, "fields.npz", "test-owner").is_file()
