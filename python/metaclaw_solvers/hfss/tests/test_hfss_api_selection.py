"""Production-role selection and execution classification without file I/O."""
import hashlib
import json
from pathlib import Path

import pytest

from metaclaw_solvers.hfss import selection
from metaclaw_solvers.hfss.errors import ErrorCode, HfssApiError


def record(root, relative, data=b"payload"):
    return {"path": str(root / relative), "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def report(root, *, family="antenna_scene", declare=True, success=True, exported=None, **extra):
    final = record(root, "exports/antenna-complex-rf.yaml")
    value = {"run_id": "design-test", "success": success,
             "exported_files": [final] if exported is None else exported,
             "plan": {"scope": {"source_scope": {"design_kind": family}}}}
    if declare:
        value["antenna_complex_rf"] = final
        value["production_exports"] = [selection.production_declaration(
            "production_complex_rf", final, run_id="design-test", family="antenna_scene")]
    value.update(extra)
    return value, final


def test_roles_are_owned_by_families_not_file_names():
    assert selection.required_roles("antenna_scene") == ("production_complex_rf",)
    for family in ("planar_filter", "hollow_cube_unit_cell", "rfic60", "rfic_array"):
        assert selection.required_roles(family) == ()
    with pytest.raises(HfssApiError, match="not owned by design family"):
        selection.production_declaration("production_complex_rf", record(Path.cwd(), "exports/x"),
                                         run_id="design-test", family="planar_filter")


def test_selection_is_independent_of_roster_order(tmp_path):
    auxiliary = record(tmp_path, "exports/auxiliary-trace-rank/historical-reference/antenna-complex-rf.yaml", b"old")
    for order in ("auxiliary_first", "production_first"):
        value, final = report(tmp_path)
        value["exported_files"] = [auxiliary, final] if order == "auxiliary_first" else [final, auxiliary]
        plan = selection.plan_production_exports(value, family="antenna_scene", run_id="design-test",
                                                 run_root=tmp_path, manifest={"exports": value["exported_files"]})
        assert plan.designated == {"production_complex_rf": final}
        assert plan.wanted_keys() == {selection.descriptor_key(final)}


def test_unknown_family_report_is_held_to_its_own_declaration(tmp_path):
    value, final = report(tmp_path)
    value.pop("plan")
    value.pop("production_exports")
    plan = selection.plan_production_exports(value, family=None, run_id="design-test", run_root=tmp_path,
                                             manifest={"exports": [final]})
    assert plan.required == ("production_complex_rf",) and plan.family is None
    value.pop("antenna_complex_rf")
    assert selection.plan_production_exports(value, family=None, run_id="design-test", run_root=tmp_path).required == ()


def test_explicit_declaration_supplies_the_family_and_must_agree(tmp_path):
    value, final = report(tmp_path)
    value.pop("plan")
    plan = selection.plan_production_exports(value, family=None, run_id="design-test", run_root=tmp_path,
                                             manifest={"exports": [final]})
    assert plan.family == "antenna_scene"
    with pytest.raises(HfssApiError, match="another design family") as caught:
        selection.plan_production_exports(value, family="rfic60", run_id="design-test", run_root=tmp_path)
    assert caught.value.code is ErrorCode.OWNERSHIP_MISMATCH


@pytest.mark.parametrize("entry", [
    {"schema": "x"}, {"schema": selection.DECLARATION_SCHEMA, "role": "production_anything", "type": "t",
                      "file": {}, "binding": {}},
])
def test_malformed_or_unknown_declarations_fail_closed(tmp_path, entry):
    value, _ = report(tmp_path)
    value["production_exports"] = [entry]
    with pytest.raises(HfssApiError, match="Malformed or unknown") as caught:
        selection.plan_production_exports(value, family="antenna_scene", run_id="design-test", run_root=tmp_path)
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH


def test_payload_binding_checks_bytes_schema_and_source(tmp_path):
    request = {"scene": {"frequencies_hz": [6.0e10], "name": "coupon"}, "candidate": {"id": "c"}}
    payload = {"schema": "metaclaw.hfss-antenna-complex-rf/1", "scene": request["scene"],
               "candidate": request["candidate"], "frequencies_hz": [6.0e10]}
    raw = json.dumps(payload).encode()
    final = {"path": str(tmp_path / "exports/antenna-complex-rf.yaml"), "sha256": hashlib.sha256(raw).hexdigest(),
             "size": len(raw)}
    plan = selection.ProductionPlan("antenna_scene", "design-test", ("production_complex_rf",),
                                    {"production_complex_rf": final})
    parse = lambda data, label: json.loads(data)
    selected = selection.bind_production_payloads(plan, {selection.descriptor_key(final): raw}, parse=parse,
                                                  source_request=request)
    assert selected["production_complex_rf"]["candidate"] == {"id": "c"}
    with pytest.raises(HfssApiError, match="bytes differ"):
        selection.bind_production_payloads(plan, {selection.descriptor_key(final): raw + b" "}, parse=parse)
    with pytest.raises(HfssApiError, match="did not export"):
        selection.bind_production_payloads(plan, {}, parse=parse)
    with pytest.raises(HfssApiError, match="another source scene"):
        selection.bind_production_payloads(plan, {selection.descriptor_key(final): raw}, parse=parse,
                                           source_request=dict(request, candidate={"id": "other"}))


@pytest.mark.parametrize("flags,kind,solver,retained", [
    ({"solver_execution_verified": True}, "fresh_solve", True, False),
    ({"retained_solution_export_only": True, "retained_solution_export_verified": True}, "extraction_only", False, True),
    ({"antenna_retained_solution_export_only": True, "retained_solution_export_verified": True},
     "extraction_only", False, True),
    ({"retained_solution_export_only": True, "solver_execution_verified": True}, "extraction_only", False, True),
])
def test_classification_never_promotes_extraction(flags, kind, solver, retained):
    value = dict(success=True, construction={"original_native_run_id": "design-original"}, **flags)
    result = selection.classify_execution(value, host_accepted=True)
    assert (result["execution_kind"], result["solver_execution_verified"],
            result["retained_solution_export_verified"]) == (kind, solver, retained)
    assert result["fresh_solve_performed"] is solver
    if kind == "extraction_only":
        assert result["original_solve_id"] == "design-original"
    assert (result["native_flag_contradiction"] is not None) == (
        kind == "extraction_only" and flags.get("solver_execution_verified") is True)
    unaccepted = selection.classify_execution(value, host_accepted=False)
    assert not unaccepted["solver_execution_verified"] and not unaccepted["retained_solution_export_verified"]
    assert result["auxiliary_native_work"] == [] and result["auxiliary_fresh_analyze_calls"] == 0


def test_auxiliary_analyze_is_classified_beside_never_inside_the_extraction():
    value = dict(success=True, retained_solution_export_only=True, retained_solution_export_verified=True,
                 construction={"original_native_run_id": "design-original"},
                 setups=[{"analyze_setup_returned_true": False, "resource_solve": {"native_analyze_completed": False}}],
                 algebraic_diagnostic={"status": "completed", "auxiliary_analyze_calls": 1},
                 mesh_only_diagnostic={"status": "completed", "analyze_calls": 0, "cases": [{"generate_mesh": {}}]})
    result = selection.classify_execution(value, host_accepted=True)
    assert result["execution_kind"] == "extraction_only" and result["fresh_solve_performed"] is False
    assert result["execution_ownership"] == "extraction_with_auxiliary_fresh_solve"
    assert result["auxiliary_fresh_analyze_calls"] == 1 and result["primary_analyze_observed"] is False
    rows = {row["diagnostic"]: row for row in result["auxiliary_native_work"]}
    assert rows["algebraic_diagnostic"]["fresh_auxiliary_solve_performed"] is True
    assert rows["mesh_only_diagnostic"]["native_mesh_generations"] == 1
    assert rows["mesh_only_diagnostic"]["fresh_auxiliary_solve_performed"] is False
    assert selection.declared_auxiliary_work({"algebraic_diagnostic": {}, "port_profile": True}) == [
        {"diagnostic": "algebraic_diagnostic", "declared_work": "fresh_auxiliary_solve"}]
    with pytest.raises(HfssApiError, match="Analyze count") as caught:
        selection.classify_execution(dict(value, algebraic_diagnostic={"status": "completed"}), host_accepted=True)
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH
    primary = dict(value, setups=[{"analyze_setup_returned_true": True}])
    assert selection.classify_execution(primary, host_accepted=True)["primary_analyze_observed"] is True


def test_adaptive_continuation_is_auxiliary_work_beside_the_extraction():
    value = dict(success=True, retained_solution_export_only=True, retained_solution_export_verified=True,
                 construction={"original_native_run_id": "design-original"},
                 setups=[{"analyze_setup_returned_true": False, "resource_solve": {"native_analyze_completed": False}}],
                 adaptive_continuation={"status": "completed", "auxiliary_analyze_calls": 1})
    result = selection.classify_execution(value, host_accepted=True)
    assert result["execution_kind"] == "extraction_only" and result["fresh_solve_performed"] is False
    assert result["solver_execution_verified"] is False and result["retained_solution_export_verified"] is True
    assert result["execution_ownership"] == "extraction_with_auxiliary_fresh_solve"
    assert result["auxiliary_fresh_analyze_calls"] == 1 and result["original_solve_id"] == "design-original"
    rows = {row["diagnostic"]: row for row in result["auxiliary_native_work"]}
    row = rows["adaptive_continuation"]
    assert row["native_record"] == "adaptive_continuation" and row["declared_work"] == "fresh_auxiliary_solve"
    assert row["fresh_auxiliary_solve_performed"] is True and row["production_output"] is False
    assert row["timing_eligible"] is False and row["native_mesh_generations"] == 0
    assert selection.declared_auxiliary_work({"adaptive_continuation": {"schema": "x"}, "retained_export": {}}) == [
        {"diagnostic": "adaptive_continuation", "declared_work": "fresh_auxiliary_solve"}]
    with pytest.raises(HfssApiError, match="Analyze count") as caught:
        selection.classify_execution(dict(value, adaptive_continuation={"status": "failed"}), host_accepted=True)
    assert caught.value.code is ErrorCode.PROTOCOL_MISMATCH
    failed = selection.classify_execution(dict(value, adaptive_continuation={"status": "failed", "auxiliary_analyze_calls": 0}),
                                          host_accepted=True)
    assert failed["execution_ownership"] == "extraction_only" and failed["auxiliary_fresh_analyze_calls"] == 0


def test_diagnostic_extraction_report_requires_and_admits_no_production_output(tmp_path):
    value, final = report(tmp_path, declare=False, exported=[record(tmp_path, "exports/retained-terminals/x.yaml")],
                          diagnostic_extraction={"subtype": "retained_auxiliary_terminals"})
    plan = selection.plan_production_exports(value, family="antenna_scene", run_id="design-test",
                                             run_root=tmp_path, manifest={"exports": value["exported_files"]})
    assert plan.required == () and plan.designated == {}
    declared, _ = report(tmp_path, diagnostic_extraction={"subtype": "retained_auxiliary_terminals"})
    with pytest.raises(HfssApiError, match="cannot carry a production output") as caught:
        selection.plan_production_exports(declared, family="antenna_scene", run_id="design-test", run_root=tmp_path)
    assert caught.value.code is ErrorCode.OWNERSHIP_MISMATCH
    with pytest.raises(HfssApiError, match="Unknown typed diagnostic"):
        selection.plan_production_exports(dict(value, diagnostic_extraction={"subtype": "other"}),
                                          family="antenna_scene", run_id="design-test", run_root=tmp_path)


def test_adaptive_pass_diagnostic_report_admits_no_production_output_and_stays_extraction(tmp_path):
    diagnostic = {"subtype": "retained_adaptive_pass_snapshot"}
    assert "retained_adaptive_pass_snapshot" in selection.DIAGNOSTIC_SUBTYPES
    value, _ = report(tmp_path, declare=False, exported=[record(tmp_path, "exports/retained-adaptive-pass-rf.yaml")],
                      diagnostic_extraction=diagnostic)
    plan = selection.plan_production_exports(value, family="antenna_scene", run_id="design-test", run_root=tmp_path,
                                             manifest={"exports": value["exported_files"]})
    assert plan.required == () and plan.designated == {} and plan.receipt()["selected"] == {}
    declared, _ = report(tmp_path, diagnostic_extraction=diagnostic)
    with pytest.raises(HfssApiError, match="cannot carry a production output") as caught:
        selection.plan_production_exports(declared, family="antenna_scene", run_id="design-test", run_root=tmp_path)
    assert caught.value.code is ErrorCode.OWNERSHIP_MISMATCH
    extraction = dict(value, retained_solution_export_only=True, antenna_retained_solution_export_only=True,
                      construction={"original_native_run_id": "design-donor"}, retained_solution_export_verified=True)
    classified = selection.classify_execution(extraction, host_accepted=True)
    assert classified["execution_kind"] == "extraction_only" and classified["fresh_solve_performed"] is False
    assert classified["solver_execution_verified"] is False and classified["original_solve_id"] == "design-donor"
    assert classified["retained_solution_export_verified"] is True and classified["auxiliary_native_work"] == []
    assert classified["primary_analyze_observed"] is False and classified["execution_ownership"] == "extraction_only"
    # A forged solver flag is recorded as a contradiction, never promoted.
    forged = selection.classify_execution(dict(extraction, solver_execution_verified=True), host_accepted=True)
    assert forged["fresh_solve_performed"] is False and forged["native_flag_contradiction"] is not None
