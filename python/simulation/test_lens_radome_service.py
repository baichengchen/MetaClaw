"""Separate procedural scene admission, actual worker export and stale binding rejection."""
from copy import deepcopy
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.radome_contract import default_scene, RESULT_SCHEMA
from metaclaw_solvers.lens.worker import run
from simulation.lens_service import validate_request, _validate_radome_result, LensService


def scene():
    value = default_scene()
    value["grid_shape"] = [16, 16]
    value["cap_radius_m"] = .75*16*value["pitch_m"]
    value["target_m"] = [0., 0., 3.]
    value["observation"]["offsets_m"] = [[0., 0., 0.], [.1, 0., 0.]]
    return value


def test_distinct_request_schema_rejects_unsupported_solver_and_mode():
    request = {"scene": scene(), "solver": "analytical", "search_mode": "ado", "action": "evaluate"}
    assert validate_request(request) == request
    for changes in ({"solver": "pngf"}, {"search_mode": "ga"}, {"action": "preview"}):
        with pytest.raises(ValueError, match="Procedural radome"):
            validate_request({**request, **changes})


def test_actual_worker_exports_compact_result_and_bound_fields(tmp_path):
    request = {"scene": scene(), "solver": "analytical", "search_mode": "ado", "action": "evaluate", "run_id": "123456abcdef"}
    yaml_io.write_yaml(tmp_path/"request.yaml", request)
    result = run(tmp_path)
    assert result["schema"] == RESULT_SCHEMA
    assert result["evaluation"]["evaluated_cell_count"] == 256
    assert result["candidate"]["representation"] == "quantized_spherical_cap_height_function"
    assert not (tmp_path/"lens.stl").exists()
    _validate_radome_result(tmp_path, result, request, request["run_id"])
    wrong = deepcopy(result)
    wrong["evaluation"]["evaluated_cell_count"] = 255
    with pytest.raises(ValueError, match="complete logical-cell"):
        _validate_radome_result(tmp_path, wrong, request, request["run_id"])
    wrong = deepcopy(result)
    wrong["observation"]["lens"]["real"][0] += 1.
    with pytest.raises(ValueError, match="retained numerical"):
        _validate_radome_result(tmp_path, wrong, request, request["run_id"])


def test_capability_exposes_separate_default(monkeypatch, tmp_path):
    monkeypatch.setattr(LensService, "model_selection", staticmethod(lambda **_: None))
    cap = LensService(tmp_path).capabilities()["procedural_radome"]
    assert cap["supported"]
    assert cap["preset"]["grid_shape"] == [10000, 10000]
    assert cap["result_schema"] == RESULT_SCHEMA


def test_interrupted_radome_checkpoint_and_trace_remain_owner_bound(tmp_path):
    from metaclaw_solvers.lens.radome import evaluate
    from metaclaw_solvers.lens.worker import checkpoint_radome_best
    service = LensService(tmp_path)
    run_id = "001122334455"
    directory = tmp_path/run_id
    directory.mkdir()
    source = scene()
    yaml_io.write_yaml(directory/"request.yaml", {"scene": source, "solver": "analytical",
                                                 "search_mode": "ado", "action": "optimize", "run_id": run_id})
    evaluated = evaluate(source, final_probes=False)
    from metaclaw_solvers.lens.radome import compile_candidate
    uniform = evaluate(source, compile_candidate(source, control="uniform"), final_probes=False)
    with pytest.raises(ValueError, match="design evaluation"):
        checkpoint_radome_best(directory, run_id, uniform, {"mode": "ado", "evaluations": 2, "trace": [], "complete": False})
    checkpoint_radome_best(directory, run_id, evaluated,
                           {"mode": "ado", "evaluations": 1, "maximum": 6,
                            "trace": [{"evaluation": 1, "candidate_id": evaluated["candidate_id"]}],
                            "complete": False})
    yaml_io.write_yaml(directory/"trace.yaml", {"mode": "ado", "run_id": run_id,
                                                "source_scene": source, "complete": False, "trace": []})
    service.store.create({"id": run_id, "status": "queued"}, "lens-test")
    service.cancel(run_id, "lens-test")
    assert service.status(run_id, "lens-test")["checkpoint_artifacts"] == ["radome-checkpoint.yaml", "trace.yaml"]
    admitted_snapshot = service.artifact(run_id, "radome-checkpoint.yaml", "lens-test")
    assert b"metahz.lens-radome-checkpoint/v1" in admitted_snapshot
    assert b"mode: ado" in service.artifact(run_id, "trace.yaml", "lens-test")
    with pytest.raises(KeyError):
        service.artifact(run_id, "radome-checkpoint.yaml", "other-owner")
    with pytest.raises(RuntimeError):
        service.result(run_id, "lens-test")
    pointer = yaml_io.read_yaml(directory/"radome-checkpoint.yaml")
    pointer["candidate_id"] = "wrong"
    yaml_io.write_yaml(directory/"radome-checkpoint.yaml", pointer, overwrite=True)
    assert b"metahz.lens-radome-checkpoint/v1" in admitted_snapshot
    with pytest.raises(ValueError, match="checkpoint identity"):
        service.artifact(run_id, "radome-checkpoint.yaml", "lens-test")
    pointer["candidate_id"] = evaluated["candidate_id"]
    pointer["best_result"]["metrics"]["target_intensity"] *= 2
    yaml_io.write_yaml(directory/"radome-checkpoint.yaml", pointer, overwrite=True)
    with pytest.raises(ValueError, match="metrics differ"):
        service.artifact(run_id, "radome-checkpoint.yaml", "lens-test")


def test_worker_retains_full_grid_checkpoint_and_trace_after_ado_proposal_failure(monkeypatch, tmp_path):
    from metaclaw_solvers.lens import radome
    class InvalidAdvisor:
        def propose(self, **_):
            return {"values": [11., 0., 0., 0.]}, {"fixture": True}
    monkeypatch.setattr(radome, "OllamaClient", lambda _: InvalidAdvisor())
    run_id = "abcdeffedcba"
    yaml_io.write_yaml(tmp_path/"request.yaml", {"scene": scene(), "solver": "analytical",
                                                 "search_mode": "ado", "action": "optimize", "run_id": run_id,
                                                 "model_selection": {"model": "fixture", "base_url": "http://unused"}})
    with pytest.raises(ValueError, match="phase coefficient"):
        run(tmp_path)
    pointer = yaml_io.read_yaml(tmp_path/"radome-checkpoint.yaml")
    trace = yaml_io.read_yaml(tmp_path/"trace.yaml")
    assert pointer["run_id"] == run_id and pointer["complete"] is False
    assert pointer["best_result"]["evaluation"]["evaluated_cell_count"] == 256
    assert pointer["search"]["evaluations"] == 3
    assert trace["run_id"] == run_id and trace["source_scene"] == scene()
    assert not (tmp_path/"result.yaml").exists()


def test_checkpoint_route_sends_the_validated_byte_snapshot(monkeypatch, tmp_path):
    from flask import Flask
    from simulation import lens_routes

    payload = b"schema: metahz.lens-radome-checkpoint/v1\nrun_id: 001122334455\n"
    class SnapshotService:
        def artifact(self, run_id, name, owner):
            assert (run_id, name, owner) == ("001122334455", "radome-checkpoint.yaml", "owner")
            return payload

    monkeypatch.setattr(lens_routes, "LensService", lambda *_args, **_kwargs: SnapshotService())
    app = Flask(__name__)
    lens_routes.register_lens_routes(app, runtime_dir=tmp_path, principal_getter=lambda: "owner")
    response = app.test_client().get("/api/lens/jobs/001122334455/artifacts/radome-checkpoint.yaml",
                                     headers={"Accept": "application/yaml"})
    assert response.status_code == 200
    assert response.data == payload
    assert response.headers["Cache-Control"] == "no-store"
