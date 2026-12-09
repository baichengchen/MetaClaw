"""Reference-stock admission and copy isolation; never launch AEDT."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import yaml

from simulation.adapters.hfss_construction import model_preparation_reference as ref
from simulation.test_hfss_model_preparation_contract import contract, compile_spec, periodic


@pytest.fixture
def stock(tmp_path):
    root = tmp_path / "stock"
    root.mkdir()
    project = root / "model.aedt"
    project.write_bytes(b"closed native stock fixture\x00opaque appendix")
    canonical = contract._derive_control(compile_spec(periodic()), "periodic_empty")
    receipt = {
        "schema": "metaclaw.hfss_model_preparation_receipt/1", "case_id": canonical["model_id"],
        "accepted": True, "native_saved": True, "native_reopened": True,
        "native_closed_before_reopen": True, "reopened_project_closed": True,
        "construction_em": {"fixture": "native definition plan checked independently at native reuse"},
        "retained_native_saved": True, "retained_native_reopen_verified": True,
        "retained_project_path": str(project), "retained_native_project_path": str(project),
        "project_path": str(tmp_path / "original/outputs/001/model.aedt"),
        "qualified": False, "analyze_calls": 0, "solved": False, "converged": False,
        "scientifically_validated": False,
        "retained_geometry": {"accepted": True, "mapped_object_count": 0,
            "mapped_connected_solid_count": 0, "qualified": False, "analyze_calls": 0},
        "retained_em": {"native_registry_verified": True, "saved_boundary_source_values_verified": True,
            "saved_report_expression_source_semantics_require_additional_readback": False,
            "setup_mesh_semantics_verified": True, "qualified": False, "analyze_calls": 0,
            "basis_phase_qualification": {"qualified": False, "pending": True}},
    }
    run = {"schema": "metaclaw.hfss_model_preparation_run/1", "status": "complete", "accepted": True,
           "finished_at": "2026-11-01T00:00:00.000+00:00", "qualified": False, "analyze_calls": 0,
           "session": {"version": "2024.2", "executable": "C:/Program Files/AnsysEM/v242/Win64/ansysedt.exe"},
           "cleanup": {"accepted": True, "api_returned_true": True, "baseline_untouched": True,
                       "owned_process_exited": True, "forced_termination": False},
           "cases": [{"case_id": canonical["model_id"], "accepted": True,
                      "project_path": receipt["project_path"], "retained_project_path": str(project)}]}
    (root / "CANONICAL.json").write_text(json.dumps(canonical))
    (root / "receipt.yaml").write_text(yaml.safe_dump(receipt))
    (root / "run.yaml").write_text(yaml.safe_dump(run))
    return project, canonical, receipt, run


def test_frozen_stock_and_mutable_copy_preserve_original_and_missing_observation(stock, tmp_path):
    project, canonical, receipt, run = stock
    before = {p.name: p.read_bytes() for p in project.parent.iterdir()}
    runtime = tmp_path / "run/runtime"
    runtime.mkdir(parents=True)
    descriptor = ref.stage_reference_project(project, runtime, run_report_path=project.parent / "run.yaml")
    bundle = ref.load_reference_bundle(runtime, descriptor)
    working = runtime.parent / "outputs/001/construction.aedt"
    origin = ref.copy_reference_for_native(bundle, working, owned_run_root=runtime.parent)
    assert working.read_bytes() == project.read_bytes()
    assert bundle["canonical"] == canonical and bundle["preparation_receipt"] == receipt
    assert descriptor["facts"]["retained_project_closed_observation"] is None
    assert descriptor["facts"]["closed_via_normal_owned_desktop_exit"] is True
    assert descriptor["facts"]["basis_phase_qualification"] == {"qualified": False, "pending": True}
    assert origin["native_opened"] is False and origin["source_modified"] is False
    working.write_bytes(b"the new native worker may edit only this file")
    assert before == {p.name: p.read_bytes() for p in project.parent.iterdir()}
    with pytest.raises(ValueError, match="overwrite"):
        ref.copy_reference_for_native(bundle, working, owned_run_root=runtime.parent)


@pytest.mark.parametrize("fault", ["not_accepted", "not_reopened", "wrong_path", "wrong_case", "missing_mesh",
                                  "analysis", "forced", "alive", "missing_run_case", "duplicate_run_case", "wrong_runtime",
                                  "unrelated_retained_run", "unrelated_working_run", "not_closed", "missing_plan", "unverified_reports"])
def test_incomplete_or_unrelated_native_proof_refuses(stock, fault):
    project, c, r, run = deepcopy(stock)
    if fault == "not_accepted": r["accepted"] = False
    elif fault == "not_reopened": r["retained_native_reopen_verified"] = False
    elif fault == "wrong_path": r["retained_native_project_path"] = str(project.with_name("other.aedt"))
    elif fault == "wrong_case": r["case_id"] = "UC_OTHER"
    elif fault == "missing_mesh": r["retained_em"].pop("setup_mesh_semantics_verified")
    elif fault == "analysis": run["analyze_calls"] = 1
    elif fault == "forced": run["cleanup"]["forced_termination"] = True
    elif fault == "alive": run["cleanup"]["owned_process_exited"] = False
    elif fault == "missing_run_case": run["cases"] = []
    elif fault == "duplicate_run_case": run["cases"] *= 2
    elif fault == "wrong_runtime": c["runtime"]["aedt"] = "2025.2"
    elif fault == "unrelated_retained_run": run["cases"][0]["retained_project_path"] = str(project.with_name("unrelated.aedt"))
    elif fault == "unrelated_working_run": run["cases"][0]["project_path"] = str(project.with_name("unrelated.aedt"))
    elif fault == "not_closed": r["reopened_project_closed"] = False
    elif fault == "missing_plan": r.pop("construction_em")
    elif fault == "unverified_reports": r["retained_em"]["saved_report_expression_source_semantics_require_additional_readback"] = True
    with pytest.raises((ValueError, RuntimeError)):
        ref.validate_reference_records(c, r, run, source_project=project)


def test_nonempty_reference_is_not_silently_treated_as_empty_stock(stock):
    project, c, r, run = stock
    c = compile_spec(periodic())
    with pytest.raises(ValueError, match="empty stock"):
        ref.validate_reference_records(c, r, run, source_project=project)


def test_locked_reference_refuses_before_creating_runtime_payload(stock, tmp_path):
    project, *_ = stock
    Path(str(project) + ".lock").write_text("owned by another native session")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    with pytest.raises(ValueError, match="locked"):
        ref.stage_reference_project(project, runtime, run_report_path=project.parent / "run.yaml")
    assert not list(runtime.iterdir())


def test_descriptor_cannot_escape_snapshot_or_write_outside_owned_run(stock, tmp_path):
    project, *_ = stock
    runtime = tmp_path / "run/runtime"
    runtime.mkdir(parents=True)
    descriptor = ref.stage_reference_project(project, runtime, run_report_path=project.parent / "run.yaml")
    bad = deepcopy(descriptor)
    bad["paths"]["project"] = "../escape.aedt"
    with pytest.raises(ValueError, match="payload path"):
        ref.load_reference_bundle(runtime, bad)
    bundle = ref.load_reference_bundle(runtime, descriptor)
    with pytest.raises(ValueError, match="owned run root"):
        ref.copy_reference_for_native(bundle, tmp_path / "outside.aedt", owned_run_root=runtime.parent)


def test_mutated_frozen_proof_is_not_accepted_as_original(stock, tmp_path):
    project, *_ = stock
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    descriptor = ref.stage_reference_project(project, runtime, run_report_path=project.parent / "run.yaml")
    path = runtime / ref.FILES["receipt"]
    receipt = yaml.safe_load(path.read_text())
    receipt["retained_em"]["native_registry_verified"] = False
    path.write_text(yaml.safe_dump(receipt))
    with pytest.raises(ValueError, match="readback is incomplete"):
        ref.load_reference_bundle(runtime, descriptor)
