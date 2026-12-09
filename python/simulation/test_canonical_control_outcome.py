"""No-launch tests of the canonical backend and actual app job-admission code."""
import ast
from copy import deepcopy
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Dict, Mapping

import pytest
from metaclaw_core import yaml_io
from simulation.modules.simulation_outcome import (
    get_outcome_contract, is_completed_evidence_outcome, outcome_contract_error,
)

ROOT = Path(__file__).resolve().parents[2]
from simulation.modules import hfss_simir_integration as candidate


def native_result():
    # Control contract fixture only, not fabricated RF/native evidence.
    return dict(engine="hfss_simir", success=True, stage="canonical_native_completed",
        operational_completion_observed=True, artifact_integrity_observed=True,
        solver_execution_verified=True, convergence_verified=True,
        scientific_validation_verified=False,
        artifact_evidence={"exports/native.csv": {"sha256": "a"*64, "size_bytes": 10}},
        native_report={"success": True, "fixture": "no native calls"},
        host_execution={"accepted": True, "process_release_verified": True,
                        "terminal_artifacts": {"verified": True}})


def actual_app_admission(result):
    """Execute the repository's exact _run_job body without importing/starting Flask.

    Only native dispatch, UI storage and non-relevant pre-dispatch gates are
    stubbed. All terminal validation/branch decisions are actual app.py code.
    """
    tree = ast.parse((ROOT / "python/simulation/app.py").read_text(encoding="utf-8"))
    node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "_run_job")
    state = {}
    def unexpected(*args, **kwargs):
        raise AssertionError("Unexpected app execution failure: " + str(args))
    values = dict(Dict=Dict, Any=Any, Mapping=Mapping, time=time,
        _now=lambda: "fixture", _set_job_state=lambda job_id, **kw: state.update(kw),
        _set_job_phase=lambda job_id, phase, detail, progress: state.update(phase=phase, detail=detail),
        _job_log=lambda *a: None, _clear_active_job=lambda *a: None,
        _enforce_accepted_repair_reference_for_solver_request=lambda *a, **kw: None,
        _enforce_dynamic_scene_live_gate=lambda *a, **kw: None,
        get_engine=lambda name: SimpleNamespace(simulate_skill=lambda *a: deepcopy(result)),
        ENGINE_REGISTRY={"hfss_simir": object()},
        get_outcome_contract=get_outcome_contract, outcome_contract_error=outcome_contract_error,
        is_completed_evidence_outcome=is_completed_evidence_outcome,
        _record_hfss_artifact_state=lambda *a, **kw: None,
        _record_unexpected_job_failure=unexpected)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "actual-app-job-admission", "exec"), values)
    values["_run_job"]({"id": "fixture", "action": "simulate_skill", "label": "Fixture",
                        "params": {"engine": "hfss_simir", "pattern_type": "direct_request"}})
    return state


def test_missing_contract_reproduces_current_browser_failure_then_fixed_payload_is_evidence():
    native = native_result(); before = deepcopy(native)
    old = actual_app_admission(native)
    assert old["status"] == "error"
    assert old["result"]["failure"]["category"] == "invalid_outcome_contract"
    normalized = candidate._canonical_control_result(native, allow_launch=True)
    assert native == before
    assert normalized["success"] is False and normalized["workflow_success"] is True
    assert normalized["native_report"] == native["native_report"]
    assert normalized["artifact_evidence"] == native["artifact_evidence"]
    assert normalized["convergence_verified"] is True
    assert normalized["outcome_contract"]["scientific_success"] is False
    final = actual_app_admission(normalized)
    assert final["status"] == "success" and final["phase"] == "Evidence retained"
    assert "failure" not in final["result"]


@pytest.mark.parametrize("field", ["success", "operational_completion_observed",
                                  "artifact_integrity_observed", "solver_execution_verified"])
def test_incomplete_native_flags_remain_failures(field):
    native = native_result(); native[field] = False
    normalized = candidate._canonical_control_result(native, allow_launch=True)
    assert normalized["workflow_success"] is False
    assert not is_completed_evidence_outcome(normalized)
    assert outcome_contract_error(normalized) is None
    assert actual_app_admission(normalized)["status"] == "error"


@pytest.mark.parametrize("which", ["seal", "release", "exports"])
def test_missing_seal_release_or_exports_cannot_complete(which):
    native = native_result()
    if which == "seal": native["host_execution"]["terminal_artifacts"]["verified"] = False
    elif which == "release": native["host_execution"]["process_release_verified"] = False
    else: native["artifact_evidence"] = {}
    assert candidate._canonical_control_result(native, allow_launch=True)["workflow_success"] is False


def test_preflight_has_nonterminal_contract_without_native_claim():
    result = candidate._canonical_control_result(dict(engine="hfss_simir", success=True,
        stage="bound_preflight_verified", solver_execution_verified=False), allow_launch=False)
    assert result["success"] is True and result["outcome_contract"]["terminal"] is False
    assert result["launch_attempted"] is False and result["allow_launch"] is False
    assert actual_app_admission(result)["status"] == "success"


def test_dispatch_wires_outcome_and_observed_host_phase(tmp_path, monkeypatch):
    from simulation.simir.design_builders import build_hollow_cube_unit_cell
    from metaclaw_hfss.runtime import design_host
    doc = build_hollow_cube_unit_cell(dict(frequency_ghz=77, edge_lambda=.5, void_lambda=.25,
        pitch_lambda=.6, material_name="PLA", eps_r=2.55, loss_tangent=.01),
        created_at="2026-09-08T00:00:00Z")["simir"]
    phases = []
    def dispatch(*args, log, **kwargs):
        assert [x[0] for x in phases] == ["Verifying HFSS runtime"]
        log("Qualified HFSS host started; validating source/profile before native admission.")
        return native_result()
    monkeypatch.setattr(design_host, "run_registered_or_pinned", dispatch)
    backend = candidate.HfssSimirEngineBackend(reports_root=tmp_path)
    result = backend.simulate_skill("direct_request", dict(simir=doc, allow_launch=True),
        lambda *a: None, lambda *a: phases.append(a))
    assert [x[0] for x in phases] == ["Verifying HFSS runtime", "Managed HFSS workflow"]
    assert all(x[2] == 0.0 for x in phases)
    assert result["workflow_success"] is True and is_completed_evidence_outcome(result)


def test_canonical_route_never_creates_a_generic_api_command(tmp_path, monkeypatch):
    from simulation.simir.design_builders import build_hollow_cube_unit_cell
    from metaclaw_hfss.runtime import design_host
    doc = build_hollow_cube_unit_cell(dict(frequency_ghz=77, edge_lambda=.5, void_lambda=.25,
        pitch_lambda=.6, material_name="PLA", eps_r=2.55, loss_tangent=.01),
        created_at="2026-09-08T00:00:00Z")["simir"]
    monkeypatch.setattr(design_host, "run_registered_or_pinned", lambda *args, **kwargs: native_result())
    backend = candidate.HfssSimirEngineBackend(reports_root=tmp_path)
    result = backend.simulate_skill("direct_request", dict(simir=doc, allow_launch=True), lambda *a: None)
    assert result["workflow_success"] is True and "hfss_api_provenance" not in result
    assert backend._api_session is None
    # The same canonical document through the staged generic route is refused explicitly, never run generically.
    staged = backend.model("direct_request", dict(simir=doc), lambda *a: None)
    assert staged["success"] is False and staged["failure"]["category"] == "canonical_design_route_required"
    assert backend._api_session is None and not (tmp_path / candidate.HFSS_API_LEDGER_DIRNAME).exists()


def test_actual_trace_route_accepts_evidence_only_job_and_still_rejects_tampering(tmp_path):
    from flask import Flask
    from simulation.yaml_http import yamlify
    from simulation.design_workflows import register_design_workflow_routes
    from simulation.test_design_workflows import retained_result
    # Existing CSV contract fixture, not native execution evidence. Actual
    # retained managed-run bytes are separately audited after a solver run.
    native = {**native_result(), **retained_result(tmp_path, points=9)}
    normalized = candidate._canonical_control_result(native, allow_launch=True)
    state = actual_app_admission(normalized)
    assert state["status"] == "success" and state["result"]["success"] is False
    app = Flask(__name__)
    register_design_workflow_routes(app, read_owned_job=lambda job_id:
        yamlify(success=True, status=state["status"], result=state["result"]))
    response = app.test_client().get("/api/designs/native-s11/contract-fixture")
    assert response.status_code == 200
    assert response.mimetype == "application/yaml"
    payload = yaml_io.loads(response.get_data())
    assert payload["success"] is True and len(payload["samples"]) == 9
    assert payload["solverExecutionVerified"] is True
    assert payload["scientificSpecificationValidated"] is False
    (tmp_path / "Design_S11.csv").write_text("tampered", encoding="utf-8")
    rejected = app.test_client().get("/api/designs/native-s11/contract-fixture")
    assert rejected.status_code == 422 and yaml_io.loads(rejected.get_data())["success"] is False
