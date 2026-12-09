"""Frozen re-verification staging and common owned-worker routing; no AEDT."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import batch_worker, data_protocol
from simulation.adapters.hfss_construction import model_preparation as worker
from simulation.adapters.hfss_construction import model_preparation_cli as cli
from simulation.adapters.hfss_construction import model_preparation_reverify as reverify
from simulation.adapters.hfss_construction import model_preparation_import_diagnostic as diagnostic
from simulation.test_hfss_model_preparation_import_diagnostic import support, staging_fixture
from simulation.test_hfss_model_preparation_cache_integration import owned_worker, source_contracts
from simulation.test_hfss_model_preparation_transaction import FakeNativeWrapper


def write_yaml(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(data_protocol.dumps(value),encoding="utf-8")


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")


def contents(paths):
    return {str(path):(path.read_bytes(),path.stat().st_size,path.stat().st_mtime_ns,path.stat().st_ctime_ns) for path in paths}


@pytest.fixture
def staged_parent(support):
    compilation,modules,descriptor,canonical_path=staging_fixture(support)
    canonical=compilation["canonical"][0]
    parent=support.root/"closed-parent"
    original=parent/"outputs/001/model.aedt"
    original.parent.mkdir(parents=True)
    original.write_bytes(b"SAVED_NATIVE_SOURCE_FAKE_ONLY")
    relative="canonical/"+canonical["model_id"]+".json"
    row={"model_id":canonical["model_id"],"canonical_path":relative,"project_path":"outputs/001/model.aedt"}
    config={"schema":"metaclaw.hfss_model_preparation_snapshot/1","solve_requested":False,
            "analyze_calls_required":0,"analyze_calls_allowed":0,"authorizations":deepcopy(worker.AUTHORIZATIONS),"cases":[row]}
    trace={"boundary":"PyAEDT1.0.1.AedtObjWrapper.__Invoke__","analyze_calls":0,"blocked_analysis_attempts":[],
           "native_method_counts":{"Import":1,"SaveAs":1,"OpenProject":1,"CloseProject":1}}
    receipt={"schema":reverify.SCHEMA,"case_id":canonical["model_id"],"accepted":False,"status":"preparation_failed",
        "stage":"independent_reopened_readback","native_created":True,"native_saved":True,"native_reopened":True,
        "project_path":str(original),"qualified":False,"authorizations":deepcopy(worker.AUTHORIZATIONS),
        "solved":False,"converged":False,"scientifically_validated":False,"analyze_calls":0,"native_call_trace":deepcopy(trace),
        "construction_geometry":{"asset_mapping":{"assets":[]}},
        "construction_em":{"native_created":True,"region":{"name":"PreparationAir"},"basis_phase_calibration_pending":False},
        "unsupported_features":[]}
    report={"schema":"metaclaw.hfss_model_preparation_run/1","status":"partial_failed","stage":"finished","accepted":False,
        "finished_at":"2026-11-01T09:00:00.000+00:00","qualified":False,"authorizations":deepcopy(worker.AUTHORIZATIONS),
        "analyze_calls":0,"native_call_trace":deepcopy(trace),"cleanup":{"accepted":True,"api_returned_true":True,
            "owned_process_exited":True,"baseline_untouched":True,"forced_termination":False},
        "session":{"pid":1000,"runner_pid":1001,"port":9100,"creation_time":123.45,"version":"2024.2","executable":str(worker.AEDT_EXE)},
        "cases":[{"case_id":canonical["model_id"],"accepted":False,"project_path":str(original),"receipt_path":str(original.parent/"receipt.yaml")}]}
    source_canonical=parent/"runtime"/relative
    paths=[original,original.parent/"receipt.yaml",parent/"prep-report.yaml",parent/"runtime/prep-config.yaml",source_canonical]
    def retain():
        write_yaml(paths[1],receipt)
        write_yaml(paths[2],report)
        write_yaml(paths[3],config)
        write_json(source_canonical,canonical)
    retain()
    def stage(**options):
        return cli.stage_snapshot(compilation,support.root/"reverify-run",module_directory=modules,
            helper_source='"""Inert adapter fixture."""\n',reverify_from_attempt=parent,**options)
    return SimpleNamespace(**locals())


def test_stage_freezes_original_native_receipt_and_provenance_without_rewriting_sources(staged_parent):
    state=staged_parent
    before=contents(state.paths+[state.canonical_path])
    result=state.stage()
    root=state.support.root/"reverify-run"
    config=worker.validate_snapshot_config(root)
    row=config["cases"][0]
    payload=root/"runtime"/row["reverify_source_path"]
    receipt=root/"runtime"/row["reverify_receipt_path"]
    provenance_path=root/"runtime"/row["reverify_provenance_path"]
    provenance=json.loads(provenance_path.read_text())
    assert result["native_launched"] is False and result["analyze_calls"]==0
    assert contents(state.paths+[state.canonical_path])==before
    assert payload.read_bytes()==state.original.read_bytes()
    assert receipt.read_bytes()==state.paths[1].read_bytes()
    assert (root/"runtime"/row["canonical_path"]).read_bytes()==state.canonical_path.read_bytes()
    assert provenance["parent_run_report"]==state.report and provenance["parent_config"]==state.config
    assert provenance["parent_canonical"]==state.canonical and provenance["source_project_path"]==str(state.original)
    assert provenance["manifest_bound_project_path"]==str(payload)
    assert provenance["staged_project_path"]==str(root/"outputs/001/reverify-source.aedt")
    manifest=data_protocol.loads((root/"runtime/input-manifest.yaml").read_bytes())
    assert all(row[key] in manifest["files"] for key in ("reverify_source_path","reverify_receipt_path","reverify_provenance_path"))
    assert not (root/"outputs").exists()
    state.report["finished_at"]=None
    state.retain()
    assert json.loads(provenance_path.read_text())["parent_run_report"]["finished_at"] is not None


@pytest.mark.parametrize("failure",["active","bad_report","bad_release","forced","wrong_canonical","not_created","not_saved",
    "origin_path","missing_origin","no_geometry","no_em","report_diagnostic","config_diagnostic","unknown_case"])
def test_reverify_staging_refuses_ineligible_parent_without_creating_new_run(staged_parent,failure):
    state=staged_parent
    if failure=="active":state.report.pop("finished_at")
    elif failure=="bad_report":state.report["schema"]="foreign/1"
    elif failure=="bad_release":state.report["cleanup"]["api_returned_true"]=False
    elif failure=="forced":state.report["cleanup"]["forced_termination"]=True
    elif failure=="not_created":state.receipt["native_created"]=False
    elif failure=="not_saved":state.receipt["native_saved"]=False
    elif failure=="origin_path":state.receipt["project_path"]=str(state.support.root/"somewhere.aedt")
    elif failure=="missing_origin":state.original.unlink()
    elif failure=="no_geometry":state.receipt.pop("construction_geometry")
    elif failure=="no_em":state.receipt.pop("construction_em")
    elif failure=="report_diagnostic":state.report["diagnostic_only"]=True
    elif failure=="config_diagnostic":state.config["native_diagnostic"]={"kind":"faceted_step_source_probe"}
    elif failure=="unknown_case":state.report["cases"]=[]
    state.retain()
    if failure=="wrong_canonical":
        changed=deepcopy(state.canonical)
        changed["condition_id"]="DIFFERENT"
        write_json(state.source_canonical,changed)
    with pytest.raises((ValueError,FileNotFoundError)):
        state.stage()
    assert not (state.support.root/"reverify-run").exists()


@pytest.mark.parametrize("mixed",["cache","diagnostic"])
def test_reverify_staging_cannot_mix_construction_and_diagnostic_routes(staged_parent,mixed):
    state=staged_parent
    options={"native_asset_cache":True} if mixed=="cache" else {"native_diagnostic":state.descriptor}
    with pytest.raises(ValueError,match="cannot mix"):
        state.stage(**options)
    assert not (state.support.root/"reverify-run").exists()


@pytest.mark.parametrize("failure",["source_escape","receipt_escape","provenance_escape","missing_source","partial_descriptor",
    "payload_path","working_path","working_exists","origin_binding","parent_trace","native_not_reopened","mixed_cache","mixed_diagnostic"])
def test_snapshot_reverify_descriptor_is_validated_before_any_desktop(staged_parent,failure):
    state=staged_parent
    state.stage()
    root=state.support.root/"reverify-run"
    path=root/"runtime/prep-config.yaml"
    config=data_protocol.loads(path.read_bytes())
    row=config["cases"][0]
    provenance_path=root/"runtime"/row["reverify_provenance_path"]
    provenance=json.loads(provenance_path.read_text())
    if failure.endswith("_escape"):
        key={"source_escape":"reverify_source_path","receipt_escape":"reverify_receipt_path","provenance_escape":"reverify_provenance_path"}[failure]
        row[key]="../escape.aedt"
    elif failure=="missing_source":(root/"runtime"/row["reverify_source_path"]).unlink()
    elif failure=="partial_descriptor":row.pop("reverify_receipt_path")
    elif failure=="payload_path":provenance["manifest_bound_project_path"]=str(state.original)
    elif failure=="working_path":provenance["staged_project_path"]=str(root/"runtime/working.aedt")
    elif failure=="working_exists":
        working=root/"outputs/001/reverify-source.aedt"
        working.parent.mkdir(parents=True)
        working.write_bytes(b"PRESERVE_PRIOR_WORK")
    elif failure=="origin_binding":provenance["source_project_path"]=str(state.support.root/"elsewhere.aedt")
    elif failure=="parent_trace":provenance["parent_run_report"]["native_call_trace"]["native_method_counts"]["AnalyzeAll"]=1
    elif failure=="mixed_cache":config["native_asset_cache"]={"mode":"native_pilot","max_assets":16,"max_native_objects":128,"max_committed_bytes":48*1024**3}
    elif failure=="mixed_diagnostic":
        config["native_diagnostic"]={"kind":"faceted_step_source_probe","asset_id":state.canonical["geometry_assets"][0]["asset_id"],
            **{key:row["reverify_source_path"] for key in ("step_path","conversion_receipt_path","facet_evidence_path","schema_receipt_path")}}
    elif failure=="native_not_reopened":
        receipt_path=root/"runtime"/row["reverify_receipt_path"]
        receipt=data_protocol.loads(receipt_path.read_bytes())
        receipt["native_reopened"]=False
        write_yaml(receipt_path,receipt)
    write_json(provenance_path,provenance)
    write_yaml(path,config)
    with pytest.raises((RuntimeError,ValueError,FileNotFoundError)):
        worker.validate_snapshot_config(root)


@pytest.mark.parametrize("selection",[None,0,1,"true",{}])
def test_cli_alias_selection_is_strict_before_staging(staged_parent,selection):
    state=staged_parent
    with pytest.raises(ValueError,match="Exact-byte alias"):
        cli.stage_snapshot(state.compilation,state.support.root/"alias-stage",module_directory=state.modules,
                           helper_source="pass\n",native_asset_cache=True,native_cache_byte_aliases=selection)
    assert not (state.support.root/"alias-stage").exists()


def test_cli_alias_requires_cache_and_frozen_config_passes_only_literal_opt_in(staged_parent):
    state=staged_parent
    root=state.support.root/"alias-stage"
    with pytest.raises(ValueError,match="explicit native asset-cache"):
        cli.stage_snapshot(state.compilation,root,module_directory=state.modules,helper_source="pass\n",native_cache_byte_aliases=True)
    assert not root.exists()
    cli.stage_snapshot(state.compilation,root,module_directory=state.modules,helper_source="pass\n",
                       native_asset_cache=True,native_cache_byte_aliases=True)
    config=worker.validate_snapshot_config(root)
    assert config["native_asset_cache"]["permit_byte_identical_aliases"] is True
    assert (root/"runtime"/config["cases"][0]["canonical_path"]).read_bytes()==state.canonical_path.read_bytes()
    path=root/"runtime/prep-config.yaml"
    config["native_asset_cache"]["permit_byte_identical_aliases"]=1
    write_yaml(path,config)
    with pytest.raises(RuntimeError,match="asset-cache policy"):
        worker.validate_snapshot_config(root)


def test_common_cache_factory_forwards_explicit_alias_flag(source_contracts):
    state=source_contracts
    state.config["native_asset_cache"]["permit_byte_identical_aliases"]=True
    result=worker.create_native_asset_cache(state.config,state.runtime,state.desktop,state.factory,state.backend,state.lease)
    assert result.kwargs["permit_byte_identical_aliases"] is True


@pytest.mark.parametrize("failure",[None,"reverify_fail","trace_violation","corrupt_copy","source_identity"])
def test_common_worker_opens_only_bound_working_copy_and_uses_shared_trace_release(owned_worker,monkeypatch,failure):
    state=owned_worker
    state.config.pop("native_asset_cache")
    state.config["cases"]=state.config["cases"][:1]
    row=state.config["cases"][0]
    runtime=state.root/"runtime"
    base="continuation/CASE1/"
    row.update(reverify_source_path=base+"source.aedt",reverify_receipt_path=base+"receipt.yaml",
               reverify_provenance_path=base+"provenance.json",retained_project_path=str(state.root/"retained/CASE1/model.aedt"))
    payload=runtime/row["reverify_source_path"]
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b"SEALED_NATIVE_SOURCE_FAKE_ONLY"+b"x"*(2*1024**2))
    original=state.root/"closed-parent/outputs/001/model.aedt"
    original.parent.mkdir(parents=True)
    original.write_bytes(payload.read_bytes())
    working=state.root/"outputs/001/reverify-source.aedt"
    source_receipt={"schema":reverify.SCHEMA,"case_id":"CASE1","native_created":True,"native_saved":True}
    provenance={"schema":reverify.SOURCE_SCHEMA,"source_project_path":str(original),
                "manifest_bound_project_path":str(payload),"staged_project_path":str(working),
                "parent_run_report":{"session":{"pid":1000}}}
    write_yaml(runtime/row["reverify_receipt_path"],source_receipt)
    write_json(runtime/row["reverify_provenance_path"],provenance)
    immutable=contents([original,payload,runtime/row["reverify_receipt_path"],runtime/row["reverify_provenance_path"]])
    read_data=batch_worker.read_data
    def read(path):
        if Path(path).name in {"receipt.yaml","provenance.json"}:return data_protocol.loads(Path(path).read_bytes())
        return read_data(path)
    monkeypatch.setattr(batch_worker,"read_data",read)
    def forbidden(*args,**kwargs):pytest.fail("Re-verification entered construction, native cache or alternate diagnostic route")
    monkeypatch.setattr(worker,"prepare_one",forbidden)
    monkeypatch.setattr(worker,"create_native_asset_cache",forbidden)
    monkeypatch.setattr(diagnostic,"prepare_import_diagnostic",forbidden)
    original_bind=worker._bind_hfss
    calls=[]
    core=sys.modules["ansys.aedt.core"]
    original_desktop=core.Desktop
    launches=[]
    def new_owned_desktop(**options):
        assert options["new_desktop"] is True and options["version"]=="2024.2"
        assert options["non_graphical"] is True and options["close_on_exit"] is True
        assert options["machine"]=="127.0.0.1" and type(options["port"]) is int and options["port"]>0
        launches.append(deepcopy(options))
        return original_desktop(**options)
    monkeypatch.setattr(core,"Desktop",new_owned_desktop)
    def bind(factory,desktop,project,design="Model"):
        assert Path(project)==working and not Path(project).is_relative_to(runtime)
        assert working.read_bytes()==payload.read_bytes()==original.read_bytes()
        assert desktop.aedt_process_id!=provenance["parent_run_report"]["session"]["pid"]
        state.native.__Invoke__("OpenProject",())
        calls.append(("bind_working",str(project)))
        return original_bind(factory,desktop,project,design)
    monkeypatch.setattr(worker,"_bind_hfss",bind)
    def recheck(app,canonical,target,**options):
        calls.append(("reverify",str(target)))
        assert canonical=={"model_id":"CASE1"} and app.project==str(working)
        assert options["source_receipt"]==source_receipt and options["source_provenance"]==provenance
        assert options["desktop"] is app.desktop and options["asset_paths"]=={}
        assert options["delivery_path"]==row["retained_project_path"] and callable(options["progress"])
        assert getattr(FakeNativeWrapper.__Invoke__,"_metaclaw_prepare_only",False) is True
        options["progress"]("fake_reverify_source_readback")
        state.native.__Invoke__("AnalyzeAll" if failure=="trace_violation" else "GetPropertyValue",())
        if failure=="reverify_fail":raise RuntimeError("fake independent re-verification failed")
        for path in (Path(target),Path(options["delivery_path"])):
            assert path not in (original,payload,working)
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b"NEW_NATIVE_SAVE_FAKE_ONLY")
            state.native.__Invoke__("SaveAs",())
        app.desktop.projects.remove(app.project)
        return {"accepted":True,"native_saved":True,"native_reopened":True,"full_contract_verified":False,
                "retained_project_path":options["delivery_path"],"analyze_calls":0,
                "preparation_scope":"geometry_and_em_definitions"}
    monkeypatch.setattr(reverify,"reverify_prepared_one",recheck)
    if failure in {"corrupt_copy","source_identity"}:
        copy=worker.shutil.copyfileobj
        def copying(incoming,outgoing,*,length):
            assert length==1024**2
            copy(incoming,outgoing,length=length)
            if failure=="corrupt_copy":outgoing.seek(0);outgoing.write(b"!")
            else:
                stat=payload.stat()
                os.utime(payload,ns=(stat.st_atime_ns,stat.st_mtime_ns+1_000_000))
        monkeypatch.setattr(worker.shutil,"copyfileobj",copying)
    original_invoke=FakeNativeWrapper.__Invoke__
    code=worker.run_snapshot(state.root)
    assert FakeNativeWrapper.__Invoke__ is original_invoke
    report=state.records[str(state.root/"prep-report.yaml")]
    assert report["cleanup"]["api_returned_true"] is report["cleanup"]["owned_process_exited"] is True
    assert len(launches)==1
    assert report["cleanup"]["forced_termination"] is False and report["native_call_trace"]["analyze_calls"]==0
    assert report["native_call_trace"]["native_method_counts"]["QuitApplication"]==1
    assert original.read_bytes()==immutable[str(original)][0]
    if failure!="source_identity":assert contents([original,payload,runtime/row["reverify_receipt_path"],runtime/row["reverify_provenance_path"]])==immutable
    assert not any(name.casefold().startswith("analyze") for name,args in state.native.forwarded)
    if failure in {"corrupt_copy","source_identity"}:
        assert code==1 and calls==[]
        assert "OpenProject" not in report["native_call_trace"]["native_method_counts"]
    elif failure=="trace_violation":
        assert code==1 and report["native_call_trace"]["blocked_analysis_attempts"][0]["method"]=="AnalyzeAll"
    elif failure=="reverify_fail":
        assert code==1 and report["cases"][0]["accepted"] is False
        assert any(event[0]=="close_project" for event in state.events)
    else:
        assert code==0 and report["accepted"] is True
        assert calls==[("bind_working",str(working)),("reverify",str(state.root/row["project_path"]))]
        assert report["native_call_trace"]["native_method_counts"]["SaveAs"]==2
        assert (Path(row["retained_project_path"]).parent/"CANONICAL.json").is_file()
