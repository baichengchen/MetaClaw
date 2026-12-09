"""No-launch admission/source regressions for the separate native design path."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from metaclaw_core import yaml_io

from simulation import hfss_license_gate as gate
from simulation.adapters.hfss_construction import canonical_design as native
from simulation.simir.design_builders import build_hollow_cube_unit_cell
from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
from metaclaw_hfss.runtime import contained_runner as host

UNIT = dict(frequency_ghz=77, edge_lambda=.5, void_lambda=.25, pitch_lambda=.6, material_name="PLA", eps_r=2.55, loss_tangent=.01)


def document():
    return build_hollow_cube_unit_cell(UNIT, created_at="2026-09-08T00:00:00Z")["simir"]


def test_builder_is_deterministic_and_native_rebuild_rejects_geometry_drift():
    doc = document()
    assert doc == document()
    assert native.validate_design(doc, rebuild=True)["request"] == {**UNIT, "sweep_points": 21}
    bad = deepcopy(doc); bad["nodes"][0]["geometry"]["parameters"]["size"][0] *= 2
    with pytest.raises(ValueError, match="parameterized"):
        native.validate_design(bad, rebuild=True)
    bad = deepcopy(doc); bad["metadata"]["canonical_design"]["request"]["frequency_ghz"] = 70
    with pytest.raises(ValueError, match="request hash"):
        native.validate_design(bad, rebuild=True)


def test_new_scope_binds_actual_source_and_keeps_original_exceptions_closed(tmp_path):
    doc=document(); raw=json.dumps(doc).encode()
    scope=native.scope_for(doc,raw,tmp_path/"case.aedt")
    assert scope["source_scope"]["simir_byte_sha256"] == hashlib.sha256(raw).hexdigest()
    assert scope["raw_owned_listener_evidence_required"] is True
    assert scope["all_owned_listeners_loopback_required"] is False
    assert gate.normalize_transport_exception_operation_scope(scope,policy_id=gate.CANONICAL_DESIGN_SOLVE_POLICY_ID) == scope
    for policy in (gate.EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID,gate.EXACT_LOCAL_BASE_COM_EXCEPTION_POLICY_ID,gate.RETAINED_MICROSTRIP_SOLVE_POLICY_ID):
        with pytest.raises(gate.LicenseGateError):
            gate.normalize_transport_exception_operation_scope(scope,policy_id=policy)
    bad=deepcopy(scope);bad["source_scope"]["simir_byte_sha256"]=""
    with pytest.raises(gate.LicenseGateError):gate.normalize_canonical_design_solve_scope(bad)
    bad=deepcopy(scope);bad["source_scope"]["design_kind"]="arbitrary_geometry"
    with pytest.raises(gate.LicenseGateError):gate.normalize_canonical_design_solve_scope(bad)


def test_new_authority_cannot_be_reused_for_another_run_or_source(tmp_path):
    doc=document();scope=native.scope_for(doc,json.dumps(doc).encode(),tmp_path/"case.aedt")
    kwargs=dict(policy_id=gate.CANONICAL_DESIGN_SOLVE_POLICY_ID,run_id="design-test",bound_input_manifest_sha256="a"*64,runner_sha256="b"*64,aedt_path=str(gate.CANONICAL_AEDT_EXECUTABLE),aedt_file_version=gate.EXACT_BASE_AEDT_FILE_VERSION,aedt_sha256=gate.EXACT_BASE_AEDT_SHA256)
    authority=gate.build_transport_exception_authority(authority_id="case",operation_scope=scope,**kwargs)
    assert authority["operation_scope"]==scope and authority["license_branch"]==gate.CANONICAL_DESIGN_SOLVE_LICENSE_BRANCH
    authority_sha = hashlib.sha256(json.dumps(authority, sort_keys=True).encode()).hexdigest()
    evidence=gate.validate_transport_exception_authority(authority,expected_sha256=authority_sha,expected_operation_scope=scope,**kwargs)
    assert evidence["accepted"] is True
    with pytest.raises(gate.LicenseGateError):
        gate.validate_transport_exception_authority(authority,expected_sha256=authority_sha,expected_operation_scope=scope,**{**kwargs,"run_id":"other"})


def test_generation_is_compilable_and_new_mode_has_separate_dispatch():
    source=render_hfss_pyaedt_script();compile(source,"generated_hfss.py","exec")
    assert 'parser.add_argument("--canonical-design-solve"' in source
    assert '"Canonical design requires its separate bound solve route."' in source


def test_actual_cli_parser_accepts_only_scoped_canonical_authority(tmp_path,monkeypatch):
    from simulation.adapters.hfss_construction.backend import load_backend
    load_backend.cache_clear(); backend=load_backend()
    source=tmp_path/"input.json";source.write_text(json.dumps(document()))
    arguments=["--input",str(source),"--project",str(tmp_path/"case.aedt"),"--solve","--require-bound-runtime","--transport-exception-authority",str(tmp_path/"authority.json"),"--resource-policy",str(tmp_path/"resource.json"),"--hpc-host-intent",str(tmp_path/"intent.json"),"--hpc-host-intent-sha256","a"*64,"--hpc-host-armed",str(tmp_path/"armed.json")]
    class ReachedBinding(Exception):pass
    def binding(**kwargs):raise ReachedBinding("no native call")
    monkeypatch.setattr(backend,"verify_bound_runtime_context",binding)
    with pytest.raises(ReachedBinding):backend.main(arguments+["--canonical-design-solve"])
    no_p0 = arguments[:arguments.index('--hpc-host-intent')]
    # Absence is deferred only to the source-authenticated canonical admission;
    # it is never interpreted as a successful or fabricated P0 transaction.
    with pytest.raises(ReachedBinding):backend.main(no_p0+["--canonical-design-solve"])
    with pytest.raises(SystemExit) as exc:backend.main(no_p0)
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:backend.main(arguments)
    assert exc.value.code==2
    with pytest.raises(SystemExit) as exc:backend.main(arguments+["--canonical-design-solve","--allow-exact-local-v242-base-transport"])
    assert exc.value.code==2


def test_late_refresh_has_no_com_and_requires_exact_design_mode():
    common=dict(license_branch=host.CANONICAL_DESIGN_SOLVE_LICENSE_BRANCH,transport_policy_id=host.CANONICAL_DESIGN_SOLVE_POLICY_ID,standard_production_compliant=False,transport_exception_authority_sha256="a"*64,com_import_probe_binding=None,late_launch_refresh_plan=None)
    assert host._late_refresh_uses_com_probe(SimpleNamespace(**common,runner_arguments=("--canonical-design-solve","--solve"))) is False
    with pytest.raises(host.ContainedRunnerError):
        host._late_refresh_uses_com_probe(SimpleNamespace(**common,runner_arguments=("--retained-field-solve","--solve")))


def test_result_reverifies_sealed_report_manifest_and_input(tmp_path, monkeypatch):
    from metaclaw_hfss.runtime import design_campaign as campaign
    root=tmp_path.resolve(); (root/"evidence").mkdir(); (root/"runtime/hfss").mkdir(parents=True)
    source=root/"runtime/hfss/simir_input.yaml"; source.write_bytes(b"{}")
    raw=yaml_io.dumps(dict(success=False, exported_files=[])).encode()
    report=root/"evidence/hfss-run-report.yaml"; report.write_bytes(raw)
    manifest=root/"evidence/hfss-output-manifest.yaml"; manifest.write_bytes(b"{}")
    def identity(path):
        data=path.read_bytes()
        return host._TerminalArtifactIdentity(path.relative_to(root).as_posix(),hashlib.sha256(data).hexdigest(),len(data))
    result=SimpleNamespace(accepted=False,process_release_verified=True,terminal_artifacts_verified=True,run_report_identity=identity(report),output_manifest_identity=identity(manifest),to_mapping=lambda:{})
    p=SimpleNamespace(root=root,runtime=root/"runtime",run_id="test",package=SimpleNamespace(manifest_sha256="a"*64))
    expected=hashlib.sha256(b"{}").hexdigest()
    monkeypatch.setattr(campaign,"verify_bound_runtime",lambda *args,**kwargs:{"files":{"hfss/simir_input.yaml":{"sha256":expected}}})
    assert campaign.result_from_run(p,result)["success"] is False
    report.write_bytes(yaml_io.dumps(dict(success=True,exported_files=[])).encode())
    with pytest.raises(ValueError,match="Terminal retained identity"):
        campaign.result_from_run(p,result)
    report.write_bytes(raw); manifest.write_bytes(b'{"replaced":true}')
    with pytest.raises(ValueError,match="Terminal retained identity"):
        campaign.result_from_run(p,result)
    manifest.write_bytes(b"{}");source.write_bytes(b'{"replaced":true}')
    with pytest.raises(ValueError,match="Bound native input"):
        campaign.result_from_run(p,result)


RF_SCHEMA = "metaclaw.hfss-antenna-complex-rf/1"
ANTENNA_REQUEST = {"scene": {"name": "coupon", "frequencies_hz": [6.0e10]}, "candidate": {"id": "candidate-1"}}
ANTENNA_SIMIR = {"metadata": {"canonical_design": {"kind": "antenna_scene", "request": ANTENNA_REQUEST}}}
HISTORICAL = "auxiliary-trace-rank/historical-reference/antenna-complex-rf.yaml"


def rf_payload(kind, request=ANTENNA_REQUEST):
    return {"schema": RF_SCHEMA, "kind": kind, "scene": request["scene"], "candidate": request["candidate"],
            "frequencies_hz": request["scene"]["frequencies_hz"]}


class SealedRun:
    """Sealed report/manifest/export bytes for result_from_run; no native process."""

    def __init__(self, tmp_path, monkeypatch, simir=None):
        from metaclaw_hfss.runtime import design_campaign as campaign
        self.campaign = campaign
        self.root = tmp_path.resolve()
        (self.root/"evidence").mkdir(); (self.root/"runtime/hfss").mkdir(parents=True)
        (self.root/"runtime/hfss/simir_input.yaml").write_bytes(b"{}")
        monkeypatch.setattr(campaign, "verify_bound_runtime", lambda *args, **kwargs: {"files": {
            "hfss/simir_input.yaml": {"sha256": hashlib.sha256(b"{}").hexdigest()}}})
        self.p = SimpleNamespace(root=self.root, runtime=self.root/"runtime", run_id="design-test", simir=simir,
                                 package=SimpleNamespace(manifest_sha256="a"*64))

    def export(self, relative, value):
        path = self.root/"exports"/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if isinstance(value, bytes) else yaml_io.dumps(value).encode())
        data = path.read_bytes()
        return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}

    def result(self, report, manifest=None, accepted=True):
        if manifest is None:
            manifest = {"schema": "metaclaw.hfss-canonical-design-output/2", "run_id": report.get("run_id"),
                        "exports": report.get("exported_files", []), "success": report.get("success")}
        paths = {}
        for name, value in (("hfss-run-report.yaml", report), ("hfss-output-manifest.yaml", manifest)):
            paths[name] = self.root/"evidence"/name
            paths[name].write_bytes(yaml_io.dumps(value).encode())
        def identity(path):
            data = path.read_bytes()
            return host._TerminalArtifactIdentity(path.relative_to(self.root).as_posix(),
                                                  hashlib.sha256(data).hexdigest(), len(data))
        executed = SimpleNamespace(accepted=accepted, process_release_verified=True, terminal_artifacts_verified=True,
            run_report_identity=identity(paths["hfss-run-report.yaml"]),
            output_manifest_identity=identity(paths["hfss-output-manifest.yaml"]), to_mapping=lambda: {"testOnly": True})
        return self.campaign.result_from_run(self.p, executed)


def antenna_report(final, exported, *, declare=True, legacy=True, run_id="design-test", **extra):
    from metaclaw_solvers.hfss import selection
    report = {"schema": "metaclaw.hfss-canonical-design-run/2", "run_id": run_id, "success": True,
              "stage": "native_sweep_complete", "operational_completion_observed": True,
              "solver_execution_verified": True, "convergence_verified": True, "exported_files": exported}
    if legacy:
        report["antenna_complex_rf"] = final
    if declare:
        report["production_exports"] = [selection.production_declaration(
            "production_complex_rf", final, run_id=run_id, family="antenna_scene", frequencies_hz=[6.0e10])]
    report.update(extra)
    return report


@pytest.mark.parametrize("order", ["auxiliary_first", "production_first"])
@pytest.mark.parametrize("declaration", ["explicit_and_compatibility", "compatibility_only", "explicit_only"])
@pytest.mark.parametrize("simir", [None, ANTENNA_SIMIR], ids=["family_from_report", "family_from_source"])
def test_result_ignores_integrity_checked_auxiliary_rf_copy(tmp_path, monkeypatch, order, declaration, simir):
    """Historical trace exports must not shadow the designated terminal RF."""
    run = SealedRun(tmp_path, monkeypatch, simir=simir)
    auxiliary = run.export(HISTORICAL, rf_payload("historical"))
    final = run.export("antenna-complex-rf.yaml", rf_payload("production"))
    exported = [auxiliary, final] if order == "auxiliary_first" else [final, auxiliary]
    result = run.result(antenna_report(final, exported, declare=declaration != "compatibility_only",
                                       legacy=declaration != "explicit_only"))
    assert result["success"] is True and result["solver_execution_verified"] is True
    assert result["antenna_rf"]["kind"] == "production"
    assert result["execution_kind"] == "fresh_solve"
    assert result["production_exports"]["selected"] == {"production_complex_rf": final}
    # The auxiliary copy is still part of the integrity-verified evidence.
    assert {"exports/" + HISTORICAL, "exports/antenna-complex-rf.yaml"} <= set(result["artifact_evidence"])


@pytest.mark.parametrize("family", ["planar_filter", "hollow_cube_unit_cell", "rfic60", "rfic_array"])
def test_successful_non_antenna_route_does_not_require_antenna_rf(tmp_path, monkeypatch, family):
    """Regression: success alone or an antenna-RF basename never requires antenna output."""
    run = SealedRun(tmp_path, monkeypatch, simir={"metadata": {"canonical_design": {"kind": family}}})
    s11 = run.export("Design_S11.csv", b'"Freq [GHz]","dB(S(1,1)) []"\n77,-8\n')
    stray = run.export(HISTORICAL, rf_payload("historical"))
    report = {"run_id": "design-test", "success": True, "stage": "native_sweep_complete",
              "operational_completion_observed": True, "solver_execution_verified": True,
              "exported_files": [s11, stray], "plan": {"scope": {"source_scope": {"design_kind": family}}}}
    result = run.result(report)
    assert result["success"] is True and result["solver_execution_verified"] is True
    assert result["antenna_rf"] is None and result["production_exports"]["required_roles"] == []
    assert set(result["artifact_evidence"]) == {"exports/Design_S11.csv", "exports/" + HISTORICAL}


def test_non_antenna_family_cannot_claim_antenna_production(tmp_path, monkeypatch):
    run = SealedRun(tmp_path, monkeypatch, simir={"metadata": {"canonical_design": {"kind": "planar_filter"}}})
    final = run.export("antenna-complex-rf.yaml", rf_payload("production"))
    report = {"run_id": "design-test", "success": True, "exported_files": [final], "antenna_complex_rf": final}
    with pytest.raises(ValueError, match="not owned by design family planar_filter"):
        run.result(report)


@pytest.mark.parametrize("case", ["descriptor_absent", "descriptor_not_exported", "manifest_unbound"])
def test_missing_required_antenna_production_fails(tmp_path, monkeypatch, case):
    run = SealedRun(tmp_path, monkeypatch, simir=ANTENNA_SIMIR)
    auxiliary = run.export(HISTORICAL, rf_payload("historical"))
    final = run.export("antenna-complex-rf.yaml", rf_payload("production"))
    manifest = None
    if case == "descriptor_absent":
        report = antenna_report(final, [auxiliary, final], declare=False, legacy=False)
        expected = "missing its designated antenna RF descriptor"
    elif case == "descriptor_not_exported":
        report = antenna_report(final, [auxiliary])
        expected = "did not export its designated antenna RF payload"
    else:
        report = antenna_report(final, [auxiliary, final])
        manifest = {"run_id": "design-test"}
        expected = "Sealed output manifest does not bind"
    with pytest.raises(ValueError, match=expected):
        run.result(report, manifest=manifest)


@pytest.mark.parametrize("case", ["compatibility_conflict", "duplicate_role", "duplicate_export", "manifest_duplicate"])
def test_conflicting_or_duplicate_production_roles_fail(tmp_path, monkeypatch, case):
    from metaclaw_solvers.hfss import selection
    run = SealedRun(tmp_path, monkeypatch, simir=ANTENNA_SIMIR)
    auxiliary = run.export(HISTORICAL, rf_payload("historical"))
    final = run.export("antenna-complex-rf.yaml", rf_payload("production"))
    report = antenna_report(final, [auxiliary, final])
    manifest = None
    if case == "compatibility_conflict":
        report["antenna_complex_rf"] = auxiliary
        expected = "conflict"
    elif case == "duplicate_role":
        report["production_exports"].append(selection.production_declaration(
            "production_complex_rf", auxiliary, run_id="design-test", family="antenna_scene"))
        expected = "duplicate designated antenna RF"
    elif case == "duplicate_export":
        report["exported_files"] = [auxiliary, final, final]
        expected = "duplicate designated antenna RF"
    else:
        manifest = {"run_id": "design-test", "exports": [auxiliary, final, final]}
        expected = "does not uniquely bind"
    with pytest.raises(ValueError, match=expected):
        run.result(report, manifest=manifest)


@pytest.mark.parametrize("case", ["report_run", "manifest_run", "auxiliary_designated", "binding_run",
                                  "source_scene", "frequency_roster", "report_family"])
def test_wrong_native_owner_is_rejected(tmp_path, monkeypatch, case):
    from metaclaw_solvers.hfss import selection
    run = SealedRun(tmp_path, monkeypatch, simir=ANTENNA_SIMIR)
    auxiliary = run.export(HISTORICAL, rf_payload("historical"))
    final_value = rf_payload("production")
    if case == "source_scene":
        final_value["candidate"] = {"id": "other-candidate"}
    elif case == "frequency_roster":
        final_value["frequencies_hz"] = [5.9e10]
    final = run.export("antenna-complex-rf.yaml", final_value)
    report = antenna_report(final, [auxiliary, final])
    manifest = None
    expected = {"report_run": "another native run", "manifest_run": "another native run",
                "auxiliary_designated": "outside this run's production output scope",
                "binding_run": "binding names another run", "source_scene": "another source scene",
                "frequency_roster": "frequency roster", "report_family": "another design family"}[case]
    if case == "report_run":
        report["run_id"] = "design-other"
        manifest = {"run_id": "design-test", "exports": report["exported_files"]}
    elif case == "manifest_run":
        manifest = {"run_id": "design-other", "exports": report["exported_files"]}
    elif case == "auxiliary_designated":
        report = antenna_report(auxiliary, [auxiliary, final])
    elif case == "binding_run":
        report["production_exports"] = [selection.production_declaration(
            "production_complex_rf", final, run_id="design-other", family="antenna_scene")]
    elif case == "report_family":
        report["plan"] = {"scope": {"source_scope": {"design_kind": "planar_filter"}}}
    with pytest.raises(ValueError, match=expected):
        run.result(report, manifest=manifest)


def test_extraction_replay_is_never_promoted_to_fresh_solve(tmp_path, monkeypatch):
    run = SealedRun(tmp_path, monkeypatch, simir=ANTENNA_SIMIR)
    final = run.export("antenna-complex-rf.yaml", rf_payload("re-extracted"))
    report = antenna_report(final, [final], retained_solution_export_only=True,
                            antenna_retained_solution_export_only=True, retained_solution_export_verified=True,
                            construction={"original_native_run_id": "design-original"})
    # A contradictory native flag is retained verbatim but cannot create a solve.
    result = run.result(report)
    assert result["success"] is True and result["execution_kind"] == "extraction_only"
    assert result["solver_execution_verified"] is False and result["retained_solution_export_verified"] is True
    classification = result["execution_classification"]
    assert classification["original_solve_id"] == "design-original" and classification["fresh_solve_performed"] is False
    assert classification["native_flag_contradiction"]
    assert result["native_report"]["solver_execution_verified"] is True
    assert result["antenna_rf"]["kind"] == "re-extracted"


def test_auxiliary_copy_is_still_integrity_verified(tmp_path, monkeypatch):
    run = SealedRun(tmp_path, monkeypatch, simir=ANTENNA_SIMIR)
    auxiliary = run.export(HISTORICAL, rf_payload("historical"))
    final = run.export("antenna-complex-rf.yaml", rf_payload("production"))
    path = Path(auxiliary["path"]); path.write_bytes(path.read_bytes() + b"# changed\n")
    with pytest.raises(ValueError, match="Native artifact changed"):
        run.result(antenna_report(final, [auxiliary, final]))


def test_failed_run_keeps_declared_but_unexported_production_unselected(tmp_path, monkeypatch):
    run = SealedRun(tmp_path, monkeypatch, simir=ANTENNA_SIMIR)
    s11 = run.export("Design_S11.csv", b"77,-8\n")
    final = {"path": str(run.root/"exports/antenna-complex-rf.yaml"), "sha256": "0"*64, "size": 1}
    report = antenna_report(final, [s11], success=False, solver_execution_verified=False,
                            error={"type": "RuntimeError", "message": "Fresh native errors appeared"})
    result = run.result(report, accepted=False)
    assert result["success"] is False and result["antenna_rf"] is None
    assert result["production_exports"]["status"] == {"production_complex_rf": "declared_not_exported"}
    assert result["message"] == "Fresh native errors appeared"


def test_driver_materializes_valid_config_and_consistent_admission_without_native_calls(tmp_path,monkeypatch):
    from contextlib import nullcontext
    from metaclaw_hfss.runtime import design_campaign as c
    root=tmp_path.resolve();(root/"evidence").mkdir();(root/"tmp").mkdir();(root/"bound-runtime/hfss").mkdir(parents=True)
    doc=document();(root/"bound-runtime/hfss/simir_input.yaml").write_text(yaml_io.dumps(doc))
    p=SimpleNamespace(root=root,runtime=root/"bound-runtime",run_id="design-abc123",simir=doc,runner_sha="a"*64,policy_sha="b"*64,package=SimpleNamespace(manifest_sha256="c"*64,bootstrap_evidence_path=root/"evidence/bootstrap.json"),dependency={"lock_sha256":"d"*64},dependency_path=root/"dependency.json",supervisor={"test":True},supervisor_file={"path":str(root/"supervisor.json"),"sha256":"e"*64,"byte_count":10},python_executable=Path("C:/test/python.exe"),python_identity={"sha256":"1"*64},runtime_options={})
    monkeypatch.setattr(c,"HostGlobalCampaignMutex",lambda:nullcontext(SimpleNamespace(abandoned=False)))
    monkeypatch.setattr(c,"inventory_aedt_family",lambda:[])
    monkeypatch.setattr(c.journal,"reconcile_before_launch",lambda **kw:{"status":"clean","launch_permitted_this_invocation":True})
    monkeypatch.setattr(c,"isolated_license_gate_command",lambda **kw:["software-test-only"])
    monkeypatch.setattr(c.cr,"build_pinned_runner_environment",lambda **kw:{})
    outcome={"accepted":True,"report_path":str(root/"evidence/initial.json"),"report_sha256":"f"*64,"launch_before_utc":"2099-01-01T00:00:00Z"}
    monkeypatch.setattr(c.subprocess,"run",lambda *a,**kw:SimpleNamespace(returncode=0,stdout=yaml_io.dumps(outcome).encode(),stderr=b""))
    captured=[]
    monkeypatch.setattr(c.cr,"execute_bound_runner_via_supervisor",lambda request:captured.append(request) or SimpleNamespace(terminal_artifacts_verified=True,to_mapping=lambda:{"testOnly":True}))
    monkeypatch.setattr(c,"result_from_run",lambda p,e:{"testOnly":True})
    assert c.execute(p,authorized=True,timeout_seconds=2400)=={"testOnly":True}
    request=captured[0];admission=yaml_io.loads(request.admission_path.read_text())
    assert admission["timeout_seconds"]==request.timeout_seconds==2400
    assert admission["cleanup_grace_seconds"]==request.cleanup_grace_seconds
    assert not any(flag in request.runner_arguments for flag in ("--hpc-host-intent","--hpc-host-intent-sha256","--hpc-host-armed"))
    plan=request.late_launch_refresh_plan.p0_intent_plan
    assert c.journal._safe_config_name(plan.selected_config_name,reserved_prefix="p0sweep_")=="p0sweep_design_abc123"


def test_native_acf_keeps_required_v242_tree_and_fixed_resources(tmp_path):
    from metaclaw_hfss.runtime import design_campaign as c
    raw=c.manual_four_core_acf("p0sweep_test")
    path=tmp_path/"manual.acf";path.write_bytes(raw)
    c.journal.observe_manual_four_acf(path,config_name="p0sweep_test",requested_cores=4)
    stack=[]; fields={}
    for line in raw.decode("ascii").splitlines():
        line=line.strip()
        if line.startswith("$begin "):
            stack.append(line.split("'")[1])
        elif line.startswith("$end "):
            assert stack.pop()==line.split("'")[1]
        else:
            fields.setdefault(tuple(stack),[]).append(line)
    assert not stack
    base=("Configs","Configs","DSOConfig")
    machine=fields[base+("DSOMachineList","DSOMachineInfo")]
    assert {"NumEngines=1","NumCores=4","NumGPUs=0","MachineName='localhost'"}<=set(machine)
    assert "UseAutoSettings=false" in fields[base]
    assert "NumL1Engines=1" in fields[base+("DSOJobDistributionInfo",)]
    assert "BoolValues(AllowOffCore=true)" in fields[base+("DSOMachineOptionsInfo",)]
    with pytest.raises(c.journal.HpcJournalError):c.manual_four_core_acf("p0sweep_bad'\nNumCores=40")


@pytest.mark.parametrize("kind,names,expected", [
    ("hollow_cube_unit_cell",["P1:1","Floquet Port","P1:2","Floquet Port"],"dB(S(P1:1,P1:1))"),
    ("planar_filter",["P1","Lumped Port","P2","Lumped Port"],"dB(S(P1,P1))"),
    ("planar_filter",["P1:1","Lumped Port","P2:1","Lumped Port"],"dB(S(P1:1,P1:1))"),
])
def test_canonical_s11_resolves_native_port_names(kind,names,expected):
    result=native.s11_source_binding(kind,names)
    assert result["resolved_expression"]==expected
    assert result["requested_expression"]=="dB(S(1,1))"
    with pytest.raises(ValueError):native.s11_source_binding(kind,names[2:]+names[:2])
    with pytest.raises(ValueError):native.s11_source_binding(kind,names+["extra","Port"])


def test_unsealed_failure_never_promotes_native_flags_or_exports(tmp_path):
    from metaclaw_hfss.runtime import design_campaign as c
    (tmp_path/"evidence").mkdir()
    raw=yaml_io.dumps({"success":True,"convergence_verified":True,"exported_files":[{"path":"fabricated"}],
                    "error":{"message":"SetRegistryFromFile failed"}}).encode()
    (tmp_path/"evidence/hfss-run-report.yaml").write_bytes(raw)
    result=c.unsealed_failure(SimpleNamespace(root=tmp_path,run_id="failed"),SimpleNamespace(to_mapping=lambda:{"accepted":False}))
    assert "SetRegistryFromFile failed" in result["message"]
    assert result["unsealed_diagnostic"]["sha256"]==hashlib.sha256(raw).hexdigest()
    assert result["artifact_evidence"]=={}
    for key in ("success","solver_execution_verified","convergence_verified","artifact_integrity_observed","operational_completion_observed"):
        assert result[key] is False


def test_native_csv_export_uses_resolved_expression_and_retains_binding(tmp_path):
    from simulation.adapters.hfss_construction.backend import load_backend
    doc=document(); captured=[]
    registry=["P1:1","Floquet Port","P1:2","Floquet Port"]
    csv=tmp_path/"Design_S11.csv";csv.write_text('"Freq [GHz]","dB(S(P1:1,P1:1)) []"\n77,-8\n')
    report=SimpleNamespace(create=lambda name:name=="Design_S11")
    post=SimpleNamespace(reports_by_category=SimpleNamespace(modal_solution=lambda **kw:captured.append(kw) or report),
                         export_report_to_csv=lambda path,name:str(csv))
    hfss=SimpleNamespace(post=post,odesign=SimpleNamespace(GetModule=lambda name:SimpleNamespace(GetExcitations=lambda:registry)))
    path,binding=native.export_s11(hfss,doc,doc["studies"][0],"study_design",{f["id"]:f for f in doc["frames"]},tmp_path,load_backend())
    assert captured==[{"expressions":"dB(S(P1:1,P1:1))","setup":"study_design : DesignSweep"}]
    assert path==str(csv.resolve())
    assert binding["file"]["sha256"]==hashlib.sha256(csv.read_bytes()).hexdigest()
    assert binding["native_source_order"]==["P1:1","P1:2"]


def test_algebraic_control_reuses_this_runs_current_copy_extraction():
    """The typed one-control operation passes exactly the physics-specified baseline."""
    import inspect
    source = inspect.getsource(native.dispatch)
    call = source[source.index("antenna_algebraic_diagnostic.run("):]
    call = call[:call.index("report['exported_files']")]
    for fragment in ("retained_result=", "'schema':'metaclaw.hfss-current-copy-baseline/1'",
                     "'analysis_owner_run_id':built['original_native_run_id']",
                     "'native_rf_path':report['antenna_complex_rf']['path']",
                     "if algebraic_controls.get('reuse_retained_direct') is True else None"):
        assert fragment in call


# -- typed saved-terminal extraction (software fixtures; no AEDT, no native acceptance) --

TERMINAL_OWNER = "design-" + "a" * 32
TERMINAL_SCENE = {"name": "coupon", "frequencies_hz": [6.0e10], "ports": [{"id": "feed"}]}
PROFILE = b"Status: Normal Completion\nMatrix Solve\n"


def terminal_simir(**numerics):
    return {"units": {"length": "m"}, "frames": [], "nodes": [{"id": "board"}],
            "metadata": {"antenna_finite_conductivity": {"software_fixture": True}, "canonical_design": {
                "kind": "antenna_scene", "request": {"scene": deepcopy(TERMINAL_SCENE),
                                                     "candidate": {"id": "candidate-1", "conductor_ids": []},
                                                     "hfss_numerics": {"execution_policy": "isolated_readonly_dso_v1",
                                                                       **numerics}}}}}


def terminal_operation(root, owner=TERMINAL_OWNER):
    return {"schema": "metaclaw.hfss-retained-terminal-extraction/1", "analysis_owner_run_id": owner,
            "analysis_owner_native_root": str(root), "source_design": "MC_TraceRank",
            "solution": "study_design : LastAdaptive", "samples_per_axis": [16, 32, 64],
            "current_contour": {"normal_half_span_m": 2.5e-05, "width_margin_m": 1e-05, "samples_per_axis": [16, 32, 64]}}


class AuxiliaryOwner:
    """A closed auxiliary owner root with sealed evidence; bytes are fixtures, not native output."""

    PHYSICAL = {"objects": [{"name": "board", "material": "pla"}], "model_length_unit": "m"}

    def __init__(self, root):
        self.root = root.resolve()
        for relative, raw in (("project/CanonicalDesign.aedt", b"$begin 'AnsoftProject'\nfixture\n$end 'AnsoftProject'\n"),
                              ("project/CanonicalDesign.aedtresults/HFSSDesign1.asol", b"primary fixture"),
                              ("project/CanonicalDesign.aedtresults/MC_TraceRank.asol", b"auxiliary fixture"),
                              ("exports/auxiliary-trace-rank/isolated-native.prof", PROFILE)):
            self.put(relative, raw)
        owner_simir = terminal_simir(retained_export={"action": "reopen_existing_solution_only",
                                                      "source_run_root": "C:/primary"})
        self.put("bound-runtime/hfss/simir_input.yaml", yaml_io.dumps(owner_simir).encode())
        self.put("exports/auxiliary-trace-rank/trace-rank.yaml", yaml_io.dumps({
            "schema": "metaclaw.hfss-auxiliary-trace-rank/2", "status": "completed",
            "physical_readback": self.PHYSICAL,
            "solve": {"profile_path": str(self.root/"exports/auxiliary-trace-rank/isolated-native.prof")}}).encode())
        self.report = {"run_id": TERMINAL_OWNER, "success": True, "plan": {
            "run_id": TERMINAL_OWNER, "paths": {"project": str(self.root/"project/CanonicalDesign.aedt")},
            "scope": {"source_scope": {"design_kind": "antenna_scene", "simir_byte_sha256": hashlib.sha256(
                (self.root/"bound-runtime/hfss/simir_input.yaml").read_bytes()).hexdigest()}}},
            "auxiliary_trace_rank": {"status": "completed", "physical_readback": self.PHYSICAL,
                                     "auxiliary_analyze_calls": 1},
            "auxiliary_project": self.record("project/CanonicalDesign.aedt"),
            "construction": {"accepted": True, "node_object_map": {"board": ["board"]},
                             "open_region_boundaries": [{"readback_verified": True}],
                             "original_native_run_id": "design-" + "b" * 32},
            "release_desktop": {"success": True, "owned_processes_exit_verified": True}}
        self.manifest = {"run_id": TERMINAL_OWNER, "exports": [self.record("exports/auxiliary-trace-rank/trace-rank.yaml"),
                                                               self.record("exports/auxiliary-trace-rank/isolated-native.prof")]}
        self.seal()

    def put(self, relative, raw):
        path = self.root/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    def record(self, relative):
        raw = (self.root/relative).read_bytes()
        return {"path": str(self.root/relative), "sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}

    def seal(self, *, released=True):
        self.put("evidence/hfss-run-report.yaml", yaml_io.dumps(self.report).encode())
        self.put("evidence/hfss-output-manifest.yaml", yaml_io.dumps(self.manifest).encode())
        pins = {"verified": True}
        for name, relative in (("run_report", "evidence/hfss-run-report.yaml"),
                               ("output_manifest", "evidence/hfss-output-manifest.yaml")):
            raw = (self.root/relative).read_bytes()
            pins[name] = {"relative_path": relative, "sha256": hashlib.sha256(raw).hexdigest(), "byte_count": len(raw)}
        self.put("evidence/canonical-host-outcome.yaml", yaml_io.dumps({
            "run_id": TERMINAL_OWNER, "accepted": True, "process_release_verified": released,
            "terminal_artifacts": pins}).encode())


def test_terminal_capture_binds_the_sealed_auxiliary_owner(tmp_path):
    owner = AuxiliaryOwner(tmp_path/"owner")
    support = native.terminal_support(terminal_simir(), terminal_operation(owner.root), tmp_path/"operation.yaml")
    prefix = native.TERMINAL_PREFIX
    assert support[prefix + "operation.yaml"] == tmp_path/"operation.yaml"
    assert {prefix + "report.yaml", prefix + "trace-rank.yaml", prefix + "isolated-native.prof",
            prefix + "owner-simir.yaml", prefix + "project/CanonicalDesign.aedt",
            prefix + "project/CanonicalDesign.aedtresults/MC_TraceRank.asol"} <= set(support)
    assert all(Path(path).is_relative_to(owner.root) for name, path in support.items() if name != prefix + "operation.yaml")


@pytest.mark.parametrize("case", ["wrong_owner", "unreleased", "report_drift", "scene", "manifest", "project_drift",
                                  "lock", "missing_auxiliary_design", "retained_export", "physical_record"])
def test_terminal_capture_rejects_foreign_or_changed_owner_evidence(tmp_path, case):
    owner = AuxiliaryOwner(tmp_path/"owner")
    simir, operation = terminal_simir(), terminal_operation(owner.root)
    expected = {"wrong_owner": "sealed and released", "unreleased": "sealed and released",
                "report_drift": "sealed terminal identity", "scene": "bound capture",
                "manifest": "manifest does not bind trace-rank", "project_drift": "final saved state",
                "lock": "Closed two-design", "missing_auxiliary_design": "Closed two-design",
                "retained_export": "without another retained export", "physical_record": "sealed field basis"}[case]
    if case == "wrong_owner":
        operation = terminal_operation(owner.root, owner="design-" + "c" * 32)
    elif case == "unreleased":
        owner.seal(released=False)
    elif case == "report_drift":
        path = owner.root/"evidence/hfss-run-report.yaml"; path.write_bytes(path.read_bytes() + b"# drift\n")
    elif case == "scene":
        simir["metadata"]["canonical_design"]["request"]["scene"]["name"] = "another coupon"
    elif case == "manifest":
        owner.manifest["exports"] = owner.manifest["exports"][1:]; owner.seal()
    elif case == "project_drift":
        path = owner.root/"project/CanonicalDesign.aedt"; path.write_bytes(path.read_bytes() + b"changed")
    elif case == "lock":
        owner.put("project/CanonicalDesign.aedt.lock", b"held")
    elif case == "missing_auxiliary_design":
        (owner.root/"project/CanonicalDesign.aedtresults/MC_TraceRank.asol").unlink()
    elif case == "retained_export":
        simir = terminal_simir(retained_export={"action": "reopen_existing_solution_only", "source_run_root": "C:/primary"})
    else:
        owner.report["auxiliary_trace_rank"]["physical_readback"] = {"objects": []}; owner.seal()
    with pytest.raises(ValueError, match=expected):
        native.terminal_support(simir, operation, tmp_path/"operation.yaml")


class BoundCapture:
    """The bound-runtime member view a verified worker sees, built from host capture."""

    def __init__(self, support, operation):
        self.raw = {name: Path(path).read_bytes() for name, path in support.items()
                    if name != native.TERMINAL_PREFIX + "operation.yaml"}
        self.raw[native.TERMINAL_PREFIX + "operation.yaml"] = yaml_io.dumps({
            "schema": native.DIAGNOSTIC_SCHEMA, "subtype": native.TERMINAL_SUBTYPE, "operation": operation}).encode()
        self.runtime = {"manifest": {"files": {name: {} for name in self.raw}}}

    def backend(self, **overrides):
        values = dict(retained_bound_member=lambda runtime, name: (Path(name), self.raw[name]),
                      strict_json_bytes=lambda raw, label: yaml_io.loads(raw),
                      require_windows_result_path_budget=lambda path, design_name: None,
                      sha256_file=lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                      verify_node_geometry_readback=lambda hfss, node, frames, simir, unit, objects: {
                          "verified": True, "node": node["id"], "objects": [item.name for item in objects]})
        values.update(overrides)
        return SimpleNamespace(**values)


class FixtureModeler:
    object_names = ["board"]

    def __getitem__(self, name):
        return SimpleNamespace(name=name)


class OwnedHfss:
    """Fake wrapper on the owned Desktop; any solve entry point fails the test."""

    def __init__(self, design, *, pid=4242, designs=("HFSSDesign1", "MC_TraceRank")):
        self.design_name, self.design_list = design, list(designs)
        self.desktop_class = SimpleNamespace(aedt_process_id=pid, port=50051)
        self.modeler = FixtureModeler()

    def analyze(self, *args, **kwargs):
        pytest.fail("Saved-terminal extraction must never Analyze")

    analyze_setup = solve_in_batch = analyze


def terminal_route(tmp_path, monkeypatch, *, helper=None, designs=("HFSSDesign1", "MC_TraceRank"), pid=4242,
                   primary=AuxiliaryOwner.PHYSICAL):
    from simulation.adapters.hfss_construction import antenna_trace_rank
    owner = AuxiliaryOwner(tmp_path/"owner")
    operation = terminal_operation(owner.root)
    capture = BoundCapture(native.terminal_support(terminal_simir(), operation, tmp_path/"operation.yaml"), operation)
    calls = []
    def extract(hfss, simir, project_path, output_dir, **kwargs):
        calls.append(dict(kwargs, design=hfss.design_name, project=project_path))
        Path(output_dir).mkdir()
        record = {"schema": native.TERMINAL_RESULT_SCHEMA, "status": "completed", "analyze_calls": 0,
                  "primary_fresh_solve_performed": False, "auxiliary_fresh_solve_performed": False,
                  "preservation_verified": True, "production_timing_eligible": False, "qualified": False,
                  "original_source_state": "port", "source_states": {"port": {}, "plane1": {}, "plane2": {}}}
        record.update(helper or {})
        record["files"] = []
        for name in ("auxiliary-before.prof", "auxiliary-after.prof", "retained-terminals.yaml"):
            (Path(output_dir)/name).write_bytes(PROFILE)
            record["files"].append(str(Path(output_dir)/name))
        return record
    monkeypatch.setattr(antenna_trace_rank, "extract_saved_terminals", extract)
    monkeypatch.setattr(antenna_trace_rank, "physical_snapshot", lambda hfss, path, design, **kwargs: primary)
    opened = []
    desktop = SimpleNamespace(aedt_process_id=4242, odesktop=SimpleNamespace(
        OpenProject=lambda path: opened.append(path) or SimpleNamespace(GetName=lambda: "CanonicalDesign")))
    factory = lambda **kwargs: OwnedHfss(kwargs["design"], pid=pid, designs=designs)
    run = tmp_path/"run"; (run/"project").mkdir(parents=True); (run/"exports").mkdir()
    report = {"exported_files": []}
    ownership = {"process": {"process_id": 4242}, "session_lease": {}}
    def route():
        native.retained_terminals(report, terminal_simir(), desktop=desktop, hfss_factory=factory, port=50051,
                                  ownership=ownership, bound_runtime=capture.runtime,
                                  project_path=run/"project/CanonicalDesign.aedt", export_dir=run/"exports",
                                  backend=capture.backend(), operation=operation)
    return SimpleNamespace(route=route, report=report, calls=calls, opened=opened, owner=owner, run=run,
                           ownership=ownership)


def test_terminal_route_copies_reads_back_and_extracts_without_analyze(tmp_path, monkeypatch):
    case = terminal_route(tmp_path, monkeypatch)
    with pytest.raises(native.RouteComplete):
        case.route()
    report, call = case.report, case.calls[0]
    copied = case.run/"project/CanonicalDesign.aedt"
    assert copied.read_bytes() == (case.owner.root/"project/CanonicalDesign.aedt").read_bytes()
    assert (case.run/"project/CanonicalDesign.aedtresults/MC_TraceRank.asol").is_file()
    assert case.opened == [str(copied)] and call["design"] == "HFSSDesign1"
    assert call["prior_profile"] == PROFILE and call["prior_report"]["run_id"] == TERMINAL_OWNER
    assert call["prior_record"]["physical_readback"] == AuxiliaryOwner.PHYSICAL
    assert call["built"]["open_region_boundaries"] == [{"readback_verified": True}]
    assert report["construction"]["original_native_run_id"] == TERMINAL_OWNER
    assert report["construction"]["retained_auxiliary_lineage"]["fresh_solve_performed"] is False
    assert report["retained_solution_export_only"] is True and report["operational_completion_observed"] is True
    assert report["native_reopen"]["geometry"] == [{"verified": True, "node": "board", "objects": ["board"]}]
    summary = report["diagnostic_extraction"]
    assert summary["status"] == "completed" and summary["analyze_calls"] == 0 and summary["preservation_verified"] is True
    assert summary["record"]["path"].endswith("retained-terminals.yaml")
    assert summary["source_states"] == ["plane1", "plane2", "port"] and summary["production_output"] is None
    assert all(Path(row["path"]).is_relative_to(case.run/"exports") for row in report["exported_files"])
    assert "antenna_complex_rf" not in report and "production_exports" not in report
    assert case.ownership["session_lease"]["project"]["project_path"] == str(copied)


@pytest.mark.parametrize("case,expected,helper_called", [
    ("foreign_design", "design roster differs", False),
    ("foreign_session", "outside owned Desktop", False),
    ("primary_readback", "owner's physical record", False),
    ("not_restored", "verified source restoration", True),
    ("analyze", "verified source restoration", True),
    ("helper_failed", "verified source restoration", True),
])
def test_terminal_route_rejects_foreign_sessions_and_unrestored_extractions(tmp_path, monkeypatch, case, expected,
                                                                            helper_called):
    options = {"foreign_design": dict(designs=("HFSSDesign1", "MC_TraceRank", "Foreign")),
               "foreign_session": dict(pid=80000),
               "primary_readback": dict(primary={"objects": []}),
               "not_restored": dict(helper={"preservation_verified": False}),
               "analyze": dict(helper={"analyze_calls": 1}),
               "helper_failed": dict(helper={"status": "failed"})}[case]
    route = terminal_route(tmp_path, monkeypatch, **options)
    with pytest.raises(ValueError, match=expected):
        route.route()
    assert bool(route.calls) is helper_called
    assert route.report.get("operational_completion_observed") is not True
    if helper_called:
        # Raw evidence from a refused extraction is retained, never promoted.
        assert route.report["exported_files"] and route.report["diagnostic_extraction"]["status"] != "running"


def test_terminal_binding_requires_a_complete_typed_capture(tmp_path):
    owner = AuxiliaryOwner(tmp_path/"owner")
    operation = terminal_operation(owner.root)
    capture = BoundCapture(native.terminal_support(terminal_simir(), operation, tmp_path/"operation.yaml"), operation)
    assert native.terminal_bound(capture.runtime, capture.backend()) == operation
    assert native.terminal_bound({"manifest": {"files": {"hfss/runner.py": {}}}}, capture.backend()) is None
    partial = {"manifest": {"files": {native.TERMINAL_PREFIX + "project/CanonicalDesign.aedt": {}}}}
    with pytest.raises(ValueError, match="Partial saved-terminal capture"):
        native.terminal_bound(partial, capture.backend())
    capture.raw[native.TERMINAL_PREFIX + "operation.yaml"] = yaml_io.dumps({
        "schema": native.DIAGNOSTIC_SCHEMA, "subtype": "eval", "operation": operation}).encode()
    with pytest.raises(ValueError, match="Unknown typed diagnostic"):
        native.terminal_bound(capture.runtime, capture.backend())


def test_dispatch_routes_the_bound_diagnostic_before_any_construction_or_solve():
    import ast
    import inspect
    source = inspect.getsource(native.dispatch)
    assert source.index("retained_terminals(") < source.index("build_one(") < source.index("antenna_isolation.solve(")
    # Nested diagnostic handlers may catch BaseException independently. The
    # outer dispatch handler must recognize its no-solve completion sentinel
    # before its own failure handler, so inspect sibling handlers only.
    handlers = [node.handlers for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Try)]
    assert any([getattr(handler.type, "id", None) for handler in group][:2]
               == ["RouteComplete", "BaseException"] for group in handlers)


def test_diagnostic_result_requires_no_production_rf_and_keeps_its_owner(tmp_path, monkeypatch):
    run = SealedRun(tmp_path, monkeypatch, simir=ANTENNA_SIMIR)
    record = run.export("retained-terminals/retained-terminals.yaml", {"status": "completed"})
    report = {"schema": "metaclaw.hfss-canonical-design-run/2", "run_id": "design-test", "success": True,
              "stage": "retained_terminal_extraction_complete", "exported_files": [record],
              "retained_solution_export_only": True, "antenna_retained_solution_export_only": True,
              "retained_solution_export_verified": True, "solver_execution_verified": False,
              "construction": {"original_native_run_id": TERMINAL_OWNER},
              "diagnostic_extraction": {"subtype": "retained_auxiliary_terminals", "record": record}}
    result = run.result(report)
    assert result["success"] is True and result["antenna_rf"] is None and result["execution_kind"] == "extraction_only"
    assert result["execution_classification"]["original_solve_id"] == TERMINAL_OWNER
    assert result["solver_execution_verified"] is False and "without Analyze" in result["message"]
    assert result["production_exports"]["selected"] == {}
