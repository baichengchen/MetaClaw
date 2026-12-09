"""Independently audit a sealed saved native model without CAD reconstruction.

No launcher, geometry import, transform, repair, material setter, EM constructor
or analysis is present. The common owned worker retains its one native trace.
Normal failed-readback continuation then makes new native C/J SaveAs files.
Explicit blocked-draft augmentation writes only exact requested design Notes
between the original geometry/empty-EM audit and new C/J SaveAs/readbacks.
Interrupted accepted-case recovery audits the existing retained source once and
does not SaveAs. Its creation/save flags refer to explicit historical proof;
``native_created_in_this_session`` always remains false.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import math
import traceback

from .model_preparation_contract import AUTHORIZATIONS,validate_preparation_contract
from .model_preparation import SCHEMA,AEDT_EXE,FORBIDDEN_NATIVE_METHODS,_require,_utc,_plain,_bind_hfss,_require_project_path


SOURCE_SCHEMA="metaclaw.hfss_model_preparation_reverification_source/1"
INTERRUPTED_MODE="interrupted_accepted_retained_readback_only"
SAVED_MODE="interrupted_unreceipted_saved_source"
DRAFT_NOTES_MODE="blocked_draft_notes_augmentation"
SAVED_HISTORY_SCHEMA="metaclaw.hfss_unreceipted_saved_source_history/1"


def _identity_observation(identity):
    """Observe one recorded process; never attach to or terminate a process."""
    import psutil
    try:
        process=psutil.Process(identity["pid"])
        current={"pid":process.pid,"creation_time":process.create_time(),"executable":process.exe()}
    except psutil.NoSuchProcess:
        return {"recorded_identity_alive":False,"pid_exists":False}
    created=identity.get("creation_time")
    # An old controller creation time was not recorded. An occupied PID is
    # deliberately ambiguous in that case, rather than an invented identity.
    same=(created is None or (abs(current["creation_time"]-created)<0.01 and
          Path(current["executable"]).resolve()==Path(identity["executable"]).resolve()))
    return {"recorded_identity_alive":same,"pid_exists":True,"current_identity":current,
            "pid_reused":created is not None and not same}


def validate_interrupted_parent(provenance):
    """Check frozen interrupted lineage and its current absence, without AEDT."""
    interruption=provenance.get("interrupted_parent",{})
    _require(interruption.get("schema")=="metaclaw.hfss_interrupted_preparation_parent/1",
             "Explicit interrupted-parent lineage is required")
    run=provenance["parent_run_report"];failure=interruption.get("owner_failure",{})
    state=interruption.get("owner_state",{});root=Path(provenance["parent_run_root"]).resolve()
    _require(failure.get("status")=="interrupted_by_owner_status_publication_error" and
             failure.get("historical_state_preserved") is True and failure.get("saved_projects_preserved") is True and
             failure.get("native_completion_inferred") is False and isinstance(failure.get("cause"),str) and failure["cause"] and
             state.get("owner_pid")==failure.get("owner_pid") and state.get("status")=="running",
             "Original owner interruption/history binding is missing")
    jobs=[row for row in state.get("running_jobs",[]) if Path(row.get("run_root","")).resolve()==root]
    _require(len(jobs)==1,"Interrupted parent does not belong to the explicit owner's running lineage")
    identities=interruption.get("actor_identities",[])
    _require(isinstance(identities,list) and {row.get("role") for row in identities}==
             {"owner","controller","supervisor","worker","native"} and len(identities)==5 and
             len({row.get("pid") for row in identities})==5,"Exact interrupted actor roster is incomplete/duplicated")
    by_role={row["role"]:row for row in identities}
    session=run.get("session",{})
    _require(interruption.get("parent_native_lease")==session,"Interrupted native lease differs from the original report")
    for role in ("worker","supervisor"):
        bootstrap=interruption.get(role+"_bootstrap",{})
        identity=bootstrap.get("identity",{})
        _require(bootstrap.get("schema")=="metaclaw.hfss_bound_runtime_bootstrap/3.0" and
                 bootstrap.get("accepted") is True and bootstrap.get("role")==role and
                 identity.get("pid")==by_role[role]["pid"] and
                 identity.get("creation_time_ns",0)/1e9==by_role[role]["creation_time"] and
                 identity.get("executable")==by_role[role]["executable"],
                 "Interrupted worker/supervisor bootstrap identity differs")
    for row in identities:
        _require(type(row.get("pid")) is int and row["pid"]>0,"Invalid interrupted actor PID")
        if row["role"]!="controller":
            _require(type(row.get("creation_time")) in (int,float) and math.isfinite(row["creation_time"]) and
                     row["creation_time"]>0 and isinstance(row.get("executable"),str) and row["executable"],
                     "Exact interrupted process identity is missing")
    _require(by_role["owner"]["pid"]==failure.get("owner_pid") and
             by_role["owner"]["creation_time"]==failure.get("owner_creation_time") and
             by_role["controller"]["pid"]==jobs[0].get("controller_pid") and
             by_role["controller"].get("creation_time") is None and
             interruption.get("controller_creation_time_recorded") is False and
             by_role["worker"]["pid"]==session.get("runner_pid") and
             all(by_role["native"].get(key)==session.get(key) for key in ("pid","creation_time","executable")),
             "Interrupted owner/controller/bootstrap/native identity binding differs")
    observations=[]
    for identity in identities:
        observation=_identity_observation(identity)
        _require(observation["recorded_identity_alive"] is False,
                 "Interrupted owned actor is still alive or its occupied controller PID is ambiguous")
        observations.append({"role":identity["role"],**observation})
    return observations


def _path(value,*,exists=False):
    from .batch_worker import no_reparse
    path=Path(value)
    _require(path.is_absolute() and ".." not in path.parts and path.suffix.lower()==".aedt",
             "Reverification requires explicit absolute .aedt paths")
    no_reparse(path)
    if exists:_require(path.is_file() and path.stat().st_size>0,"Reverification native source is missing/empty")
    return path


def _state(path):
    value=path.stat()
    return value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns


def _same_bytes(first,second):
    """Bind a working copy to the sealed payload without a checksum audit."""
    before=(_state(first),_state(second))
    _require(before[0][2]==before[1][2],"Working native source differs from manifest-bound payload")
    with first.open("rb") as a,second.open("rb") as b:
        while True:
            x,y=a.read(1024**2),b.read(1024**2)
            _require(x==y,"Working native source differs from manifest-bound payload")
            if not x:break
    _require(before==(_state(first),_state(second)),"Reverification source changed during input binding")
    return before


def _zero_trace(value):
    _require(isinstance(value,dict) and value.get("boundary")=="PyAEDT1.0.1.AedtObjWrapper.__Invoke__"
             and type(value.get("analyze_calls")) is int and value["analyze_calls"]==0
             and value.get("blocked_analysis_attempts")==[] and isinstance(value.get("native_method_counts"),dict),
             "Source zero-Analyze native trace is missing")
    for name,count in value["native_method_counts"].items():
        _require(isinstance(name,str) and type(count) is int and count>=0 and
                 name.casefold() not in FORBIDDEN_NATIVE_METHODS and not name.casefold().startswith(("analyze","solve")),
                 "Parent native trace contains analysis, mesh generation or invalid counts")


def _source(canonical,receipt,provenance,*,require_working=True):
    from .batch_worker import no_reparse
    _require(isinstance(receipt,dict) and isinstance(provenance,dict) and provenance.get("schema")==SOURCE_SCHEMA,
             "Frozen reverification source provenance required")
    if provenance.get("recovery_mode")==SAVED_MODE:
        return _saved_source(canonical,receipt,provenance,require_working=require_working)
    _require(provenance.get("parent_canonical")==canonical,"Parent canonical differs from the complete requested contract")
    original=_path(provenance["source_project_path"])
    working=_path(provenance["staged_project_path"],exists=require_working)
    payload=_path(provenance["manifest_bound_project_path"],exists=True)
    _require(len({path.resolve() for path in (original,working,payload)})==3,
             "Original, sealed payload and mutable native working copy must be distinct")
    run_root=Path(provenance["parent_run_root"])
    _require(run_root.is_absolute() and ".." not in run_root.parts,"Exact absolute parent run root required")
    no_reparse(run_root)
    interrupted=provenance.get("recovery_mode")==INTERRUPTED_MODE
    draft_notes=provenance.get("recovery_mode")==DRAFT_NOTES_MODE
    parent_working=_path(provenance["parent_working_project_path"]) if interrupted or draft_notes else original
    _require(parent_working.resolve().is_relative_to(run_root.resolve()),"Parent native source escapes its explicit attempt root")
    config=provenance.get("parent_config",{});case=provenance.get("parent_case_config",{});run=provenance.get("parent_run_report",{})
    _require(config.get("schema")=="metaclaw.hfss_model_preparation_snapshot/1" and config.get("solve_requested") is False
             and config.get("native_diagnostic") is None
             and config.get("analyze_calls_required")==0 and config.get("analyze_calls_allowed")==0
             and config.get("authorizations")==AUTHORIZATIONS and case.get("model_id")==canonical["model_id"]
             and sum(row==case for row in config.get("cases",[]))==1
             and sum(row.get("model_id")==canonical["model_id"] for row in config.get("cases",[]))==1,
             "Parent case/config binding is missing or ambiguous")
    relative=Path(case.get("project_path",""))
    _require(not relative.is_absolute() and relative.parts and ".." not in relative.parts and
             (run_root/relative).resolve()==parent_working.resolve(),"Parent case config names another native source")
    _require(provenance.get("design_name")=="Model","Reverification design must be the exact prepared Model design")
    eligible=(receipt.get("accepted") is True and receipt.get("status")=="native_saved_reopened_geometry_draft" and
              receipt.get("preparation_scope")=="geometry_only_draft" and receipt.get("full_contract_verified") is False and
              receipt.get("readiness",{}).get("setup_ready") is False and
              receipt.get("retained_native_saved") is True and receipt.get("retained_native_reopen_verified") is True and
              _path(case.get("retained_project_path","")).resolve()==original.resolve() and
              _path(receipt.get("retained_project_path","")).resolve()==original.resolve()) if draft_notes else (
             (receipt.get("accepted") is True and receipt.get("status")=="native_saved_reopened_verified" and
              receipt.get("stage") in ("complete","retained_native_reopen_readback") and receipt.get("retained_native_reopen_verified") is True and
              receipt.get("retained_native_saved") is True and
              _path(receipt.get("retained_project_path","")).resolve()==original.resolve()) if interrupted else (
              receipt.get("accepted") is False and receipt.get("status")=="preparation_failed" and
              receipt.get("stage") in ("independent_reopened_readback","retained_native_reopen_readback")))
    _require(receipt.get("schema")==SCHEMA and receipt.get("case_id")==canonical["model_id"] and eligible and
             all(receipt.get(key) is True for key in ("native_created","native_saved","native_reopened")) and
             _path(receipt.get("project_path","")).resolve()==parent_working.resolve(),
             "Source lacks the complete creation/save/readback proof required by its continuation mode")
    _require(receipt.get("qualified") is False and receipt.get("authorizations")==AUTHORIZATIONS and
             all(receipt.get(key) is False for key in ("solved","converged","scientifically_validated")) and
             type(receipt.get("analyze_calls")) is int and receipt["analyze_calls"]==0,
             "Parent source is not an unqualified preparation-only model")
    geometry=receipt.get("construction_geometry");em=receipt.get("construction_em")
    _require(isinstance(geometry,dict) and isinstance(geometry.get("asset_mapping"),dict) and
             isinstance(geometry["asset_mapping"].get("assets"),list) and
             (em is None if draft_notes else isinstance(em,dict) and em.get("native_created") is True),
             "Complete original geometry and EM construction receipts required")
    if draft_notes:
        from .model_preparation_draft_metadata import blocked_draft_request
        blocked_draft_request(canonical,geometry["asset_mapping"])
    _zero_trace(receipt.get("native_call_trace"))
    if not interrupted:_zero_trace(run.get("native_call_trace"))
    counts=(receipt if interrupted else run)["native_call_trace"]["native_method_counts"]
    _require(all(counts.get(key,0)>0 for key in ("SaveAs","OpenProject","CloseProject")),
             "Parent trace does not establish native save/close/reopen")
    cleanup=run.get("cleanup",{})
    terminal=(not run.get("finished_at") and run.get("status")=="starting" and not cleanup and
              validate_interrupted_parent(provenance) is not None) if interrupted else (
              run.get("status") in ("complete","partial_failed") and
              run.get("stage")=="finished" and bool(run.get("finished_at")) and
              all(cleanup.get(key) is True for key in ("accepted","api_returned_true","owned_process_exited","baseline_untouched")) and
              cleanup.get("forced_termination") is False)
    _require(run.get("schema")=="metaclaw.hfss_model_preparation_run/1" and terminal
             and run.get("qualified") is False
             and run.get("authorizations")==AUTHORIZATIONS and type(run.get("analyze_calls")) is int and run["analyze_calls"]==0
             ,"Parent normal owned API release or explicit interrupted lineage is not proven")
    session=run.get("session",{})
    _require(all(type(session.get(key)) is int and session[key]>0 for key in ("pid","runner_pid","port")) and
             type(session.get("creation_time")) in (int,float) and math.isfinite(session["creation_time"]) and session["creation_time"]>0
             and session.get("version")=="2024.2" and Path(session.get("executable","")).resolve()==AEDT_EXE.resolve(),
             "Parent exact v242 owned session identity is missing")
    summaries=[row for row in run.get("cases",[]) if row.get("case_id")==canonical["model_id"]]
    _require(len(summaries)==1 and summaries[0].get("accepted") is (interrupted or draft_notes) and
             Path(summaries[0].get("project_path","")).resolve()==parent_working.resolve() and
             Path(summaries[0].get("receipt_path","")).resolve()==(parent_working.parent/"receipt.yaml").resolve(),
             "Parent terminal case/receipt/native-path binding differs")
    return original,working,payload,session


def _saved_source(canonical,history,provenance,*,require_working):
    """Bind source facts, preserving the unavailable historical call trace."""
    from .batch_worker import no_reparse
    _require(provenance.get("parent_canonical")==canonical,"Saved source canonical differs from the complete requested contract")
    original=_path(provenance["source_project_path"],exists=True)
    working=_path(provenance["staged_project_path"],exists=require_working)
    payload=_path(provenance["manifest_bound_project_path"],exists=True)
    parent_working=_path(provenance["parent_working_project_path"])
    _require(len({path.resolve() for path in (original,working,payload)})==3,"Saved source/payload/working paths must be distinct")
    root=Path(provenance["parent_run_root"])
    _require(root.is_absolute() and ".." not in root.parts,"Explicit saved-source parent root required")
    no_reparse(root)
    config=provenance.get("parent_config",{});case=provenance.get("parent_case_config",{});run=provenance.get("parent_run_report",{})
    relative=Path(case.get("project_path",""))
    _require(config.get("schema")=="metaclaw.hfss_model_preparation_snapshot/1" and config.get("solve_requested") is False and
             config.get("analyze_calls_allowed")==0 and config.get("analyze_calls_required")==0 and
             config.get("authorizations")==AUTHORIZATIONS and config.get("native_diagnostic") is None and
             case.get("model_id")==canonical["model_id"] and sum(row==case for row in config.get("cases",[]))==1 and
             sum(row.get("model_id")==canonical["model_id"] for row in config.get("cases",[]))==1 and
             not relative.is_absolute() and relative.parts and ".." not in relative.parts and
             (root/relative).resolve()==parent_working.resolve() and parent_working.resolve().is_relative_to(root.resolve()),
             "Saved source parent config/case/path binding differs")
    _require(history.get("schema")==SAVED_HISTORY_SCHEMA and history.get("case_id")==canonical["model_id"] and
             history.get("case_receipt_available") is False and history.get("historical_case_terminal_native_trace_available") is False and
             history.get("historical_creation_and_transform_execution_recorded") is False and
             history.get("historical_terminal_zero_analyze_verified") is False and
             history.get("parent_reported_analyze_calls")==0 and type(history.get("source_bytes")) is int and
             history["source_bytes"]==payload.stat().st_size==original.stat().st_size and
             history.get("source_file_identity")==list(_state(original)) and
             _path(history.get("source_project_path","")).resolve()==original.resolve() and
             _path(history.get("parent_working_project_path","")).resolve()==parent_working.resolve() and
             provenance.get("design_name")=="Model","Saved source facts are absent, incomplete or overstate historical proof")
    _require(history.get("source_location") in ("working","retained") and
             (original.resolve()==parent_working.resolve() if history["source_location"]=="working" else
              original.resolve()==_path(case.get("retained_project_path","")).resolve()),
             "Saved native source is not the exact parent configured working/retained file")
    _require(run.get("schema")=="metaclaw.hfss_model_preparation_run/1" and run.get("status")=="starting" and
             not run.get("finished_at") and not run.get("cleanup") and run.get("qualified") is False and
             run.get("authorizations")==AUTHORIZATIONS and type(run.get("analyze_calls")) is int and run["analyze_calls"]==0,
             "Saved source parent must retain its actual interrupted preparation-only state")
    if run.get("native_call_trace") is not None:_zero_trace(run["native_call_trace"])
    validate_interrupted_parent(provenance)
    session=run.get("session",{})
    _require(session.get("version")=="2024.2" and Path(session.get("executable","")).resolve()==AEDT_EXE.resolve() and
             all(type(session.get(key)) is int and session[key]>0 for key in ("pid","runner_pid","port")),
             "Saved source exact original owned v242 session identity is missing")
    return original,working,payload,session


def validate_reverification_source(canonical,source_receipt,source_provenance,*,asset_paths=None):
    """Pure prelaunch validation; the native working copy need not exist yet."""
    validate_preparation_contract(canonical)
    original,working,payload,session=_source(canonical,source_receipt,source_provenance,require_working=False)
    source_geometry_checked=False
    if source_provenance.get("recovery_mode")==SAVED_MODE:
        from .model_preparation_geometry import expected_saved_geometry
        expected_saved_geometry(canonical,asset_paths=asset_paths)
        source_geometry_checked=True
    return {"source_provenance_verified":True,"case_id":canonical["model_id"],"source_project_path":str(original),
            "manifest_bound_project_path":str(payload),"staged_project_path":str(working),"parent_session":deepcopy(session),
            "working_copy_required_before_native_open":True,"native_readback_still_required":True,"analyze_calls":0,
            "source_geometry_preflight_verified":source_geometry_checked}


def reverify_prepared_one(existing_hfss_bound_to_staged_native_source,canonical,project_path,*,source_receipt,
                         source_provenance,desktop,hfss_factory,backend,asset_paths=None,progress=None,delivery_path=None,
                         component_probe_strategy="clipboard_clone"):
    """Audit first; normal continuation copies, interrupted accepted recovery closes."""
    from .model_preparation_geometry import readback_geometry
    from .model_preparation_em import readback_em
    from .model_preparation_draft_metadata import write_blocked_draft_metadata,verify_blocked_draft_metadata,_empty_em_registry
    _require(component_probe_strategy in ("clipboard_clone","native_duplicate_translate") and
             (component_probe_strategy=="clipboard_clone" or source_provenance.get("recovery_mode") in (DRAFT_NOTES_MODE,SAVED_MODE)),
             "Native duplicate readback is admitted only for explicit Notes or unreceipted saved-source recovery")
    probe_options=({"component_probe_strategy":component_probe_strategy} if component_probe_strategy!="clipboard_clone" else {})
    validate_preparation_contract(canonical)
    original,working,payload,parent_session=_source(canonical,source_receipt,source_provenance)
    target=_path(project_path)
    destination=_path(delivery_path) if delivery_path is not None else None
    all_paths=[original,working,payload,target]+([destination] if destination is not None else [])
    _require(len({path.resolve() for path in all_paths})==len(all_paths),"Reverification cannot overwrite any original, staged or output path")
    _require(not target.exists() and (destination is None or not destination.exists()),"Refusing to overwrite a reverification native target")
    app=existing_hfss_bound_to_staged_native_source
    _require(desktop.aedt_process_id!=parent_session["pid"] and app.desktop_class.aedt_process_id==desktop.aedt_process_id
             and app.desktop_class.port==desktop.port,"Reverification wrapper is not bound to a new owned Desktop")
    _require(getattr(getattr(type(app.oproject),"__Invoke__",None),"_metaclaw_prepare_only",False),
             "Common worker's shared native zero-analysis guard is not installed")
    _require(app.odesign.GetName()=="Model" and app.oproject.GetName() in list(desktop.odesktop.GetProjectList()),
             "Reverification wrapper is not the opened prepared Model design")
    _require_project_path(app,working)
    source_state=_same_bytes(working,payload)
    if source_provenance.get("recovery_mode")==SAVED_MODE:
        return _recover_unreceipted_saved_one(app,canonical,target,source_history=source_receipt,
            source_provenance=source_provenance,original=original,working=working,payload=payload,
            source_state=source_state,parent_session=parent_session,desktop=desktop,hfss_factory=hfss_factory,
            backend=backend,asset_paths=asset_paths,progress=progress,delivery_path=destination,
            component_probe_strategy=component_probe_strategy)
    draft_notes=source_provenance.get("recovery_mode")==DRAFT_NOTES_MODE
    if draft_notes:_require(destination is not None,"Blocked draft augmentation requires both new working and retained native files")
    original_state=_state(original)
    report={"schema":SCHEMA,"created_at":_utc(),"case_id":canonical["model_id"],"accepted":False,
        "native_created":False,"native_created_in_this_session":False,"native_saved":False,"native_reopened":False,
        "project_path":str(target),"solved":False,"converged":False,"scientifically_validated":False,"qualified":False,
        "authorizations":dict(AUTHORIZATIONS),"readiness":deepcopy(canonical["readiness"]),"analyze_calls":0,
        "preparation_scope":"geometry_only_draft" if draft_notes else "geometry_and_em_definitions","full_contract_verified":False,
        "construction_geometry":deepcopy(source_receipt["construction_geometry"]),
        "unsupported_features":deepcopy(source_receipt.get("unsupported_features",[])),
        "creation_origin":{"kind":"verified_saved_native_model_reverification","parent_run_root":source_provenance["parent_run_root"],
            "parent_case_id":canonical["model_id"],"parent_session":deepcopy(parent_session),"source_project_path":str(original),
            "parent_run_started_at":source_provenance["parent_run_report"].get("started_at"),
            "parent_run_finished_at":source_provenance["parent_run_report"].get("finished_at"),
            "parent_case_receipt_path":str(original.parent/"receipt.yaml"),"parent_failed_readback_stage":source_receipt["stage"],
            "manifest_bound_project_path":str(payload),"staged_project_path":str(working),"parent_creation_provenance_verified":True},
        "native_created_semantics":"Verified parent native creation plus new native SaveAs file; no geometry/EM creation in this session",
        "no_reimport_no_transform":True,"shared_native_trace_owned_by_common_worker":True}
    report["component_probe_strategy"]=component_probe_strategy
    if draft_notes:
        report.update(recovery_mode=DRAFT_NOTES_MODE,notes_augmentation_only=True,
                      native_mode_roster_assigned=False,native_ports_created=False,native_setup_definitions_created=False)
        report["creation_origin"]["kind"]="verified_saved_geometry_draft_notes_augmentation"
        report["native_created_semantics"]="Verified parent geometry creation plus new native SaveAs files and exact requested Notes; no geometry or EM setup construction in this session"
    else:report["construction_em"]=deepcopy(source_receipt["construction_em"])
    def stage(value):
        report["stage"]=value
        if progress:progress(value)
    def unchanged():
        _require((_state(working),_state(payload))==source_state,"Original staged native source or sealed payload was modified")
        _require(_state(original)==original_state,"Historical original native source was modified")
        _same_bytes(working,payload)
    def read(app,path,*,notes_required=True):
        _require_project_path(app,path)
        geometry=readback_geometry(app,canonical,report["construction_geometry"]["asset_mapping"],backend=backend,**probe_options)
        if draft_notes:
            _require(geometry.get("unmapped_native_objects")==[],"Blocked geometry draft contains unexpected native objects")
            _empty_em_registry(app)
            return geometry,(verify_blocked_draft_metadata(app,canonical,report["construction_geometry"]["asset_mapping"],
                project_path=path) if notes_required else {"empty_em_registry_verified":True,"requested_notes_not_yet_written":True})
        em=readback_em(app,canonical,report["construction_em"],project_path=path)
        expected=[report["construction_em"]["region"]["name"]]+[
            row["name"] for row in report["construction_em"].get("native_physical_output_definitions",{}).get("sampling_objects",[])]
        _require(geometry.get("unmapped_native_objects")==sorted(expected),"Unexpected native objects outside complete asset, exterior and sampling mapping")
        return geometry,em
    wrappers=[app]
    def fresh(path):
        project=desktop.odesktop.OpenProject(str(path));_require(project is not None,"Reverification native project did not reopen")
        result=_bind_hfss(hfss_factory,desktop,project.GetName(),"Model")
        _require(all(result is not previous for previous in wrappers) and result.oproject.GetName()==project.GetName()
                 and result.odesign.GetName()=="Model","Fresh reverification wrapper identity differs")
        wrappers.append(result);_require_project_path(result,path)
        return result
    def close(app):
        name=app.oproject.GetName();desktop.odesktop.CloseProject(name)
        _require(name not in list(desktop.odesktop.GetProjectList()),"Reverification native project did not close")
    if source_provenance.get("recovery_mode")==INTERRUPTED_MODE:
        # The historical accepted native J file has already had C and J
        # save/close/reopen proofs. Inspect its byte-identical mutable copy once;
        # never reopen/write historical delivery metadata or repeat SaveAs.
        report.update(recovery_mode=INTERRUPTED_MODE,recovery_evidence_only=True,
            project_path=str(working),verified_existing_project_path=str(original),
            historical_working_project_path=source_provenance["parent_working_project_path"],
            recovery_native_working_path=str(working),no_native_saveas=True,
            native_saved_in_this_session=False,historical_native_saved=True)
        report["creation_origin"].update(parent_interruption=deepcopy(source_provenance["interrupted_parent"]),
            parent_normal_api_release_verified=False,parent_history_upgraded=False,
            historical_parent_terminal_zero_analyze_verified=False)
        report["interrupted_actor_absence_verified"]=True
        report["interrupted_actor_observations"]=validate_interrupted_parent(source_provenance)
        before=_state(_path(original,exists=True))
        try:
            stage("independent_existing_retained_readback")
            report["reopened_geometry"],report["reopened_em"]=read(app,working)
            close(app)
            unchanged();_require(_state(original)==before,"Historical retained native source changed during read-only recovery")
            report.update(native_created=True,native_saved=True,native_reopened=True,
                reopened_project_closed=True,source_native_readback_verified=True,
                verified_existing_project_readback=True,original_staged_source_unchanged=True,
                historical_retained_source_unchanged=True,full_contract_verified=source_receipt.get("full_contract_verified",False),
                native_created_semantics="Historical native creation verified by a fresh full readback of the sealed retained source; no native creation or SaveAs in this session",
                accepted=True,status="verified_existing_native_model",stage="complete")
            report["readiness"].update(native_created=True,native_reopen_verified=True,native_setup_definitions_verified=True,
                setup_ready=report["full_contract_verified"] and canonical["readiness"]["material_ready"])
            return _plain(report)
        except BaseException as error:
            report.update(accepted=False,status="preparation_failed",error=str(error),traceback=traceback.format_exc(),
                          cleanup_delegated_to_common_owned_worker=True)
            error.preparation_receipt=_plain(report)
            raise
    try:
        stage("independent_source_readback_before_save")
        report["source_geometry"],report["source_draft_registry" if draft_notes else "source_em"]=read(app,working,notes_required=not draft_notes)
        unchanged();report["source_native_readback_verified"]=True
        if draft_notes:
            stage("write_exact_blocked_request_notes")
            report["blocked_draft_metadata_write"]=write_blocked_draft_metadata(app,canonical,
                report["construction_geometry"]["asset_mapping"],existing_project_path=working)
        stage("save_new_native_copy")
        target.parent.mkdir(parents=True,exist_ok=True)
        _path(target)
        _require(not target.exists() and app.save_project(str(target)) is True and target.is_file() and target.stat().st_size>0,
                 "Reverification native SaveAs failed")
        _require_project_path(app,target)
        report.update(native_created=True,native_saved=True,project_bytes=target.stat().st_size)
        close(app);report["native_closed_before_reopen"]=True
        stage("independent_reopened_readback")
        observed=fresh(target);report["native_reopened"]=True
        report["reopened_native_project_path"]=_require_project_path(observed,target)
        report["reopened_geometry"],report["reopened_draft_metadata" if draft_notes else "reopened_em"]=read(observed,target)
        report["native_project_name"]=observed.oproject.GetName()
        if destination is not None:
            stage("retained_native_save")
            destination.parent.mkdir(parents=True,exist_ok=True)
            _path(destination)
            report.update(retained_project_path=str(destination),retained_native_saved=False,retained_native_reopen_verified=False)
            _require(not destination.exists() and observed.save_project(str(destination)) is True and destination.is_file()
                     and destination.stat().st_size>0,"Retained reverification native SaveAs failed")
            _require_project_path(observed,destination);report["retained_native_saved"]=True
            close(observed)
            stage("retained_native_reopen_readback")
            final=fresh(destination)
            report["retained_native_project_path"]=_require_project_path(final,destination)
            report["retained_geometry"],report["retained_draft_metadata" if draft_notes else "retained_em"]=read(final,destination)
            close(final)
            report.update(retained_native_reopen_verified=True,retained_project_bytes=destination.stat().st_size)
        else:close(observed)
        report["reopened_project_closed"]=True
        unchanged();report["original_staged_source_unchanged"]=True
        phase_pending=bool(report.get("construction_em",{}).get("basis_phase_calibration_pending"))
        if phase_pending and not any(row.get("feature")=="fixed_global_xy_floquet_phasor_binding" for row in report["unsupported_features"]):
            report["unsupported_features"].append({"feature":"fixed_global_xy_floquet_phasor_binding",
                "status":"pending_independent_native_mapping","reason":
                "The native TE00/TM00 to fixed global X/Y mapping and phase have not been independently established."})
        report["full_contract_verified"]=not draft_notes and not phase_pending
        report["readiness"].update(native_created=True,native_reopen_verified=True,native_setup_definitions_verified=not draft_notes,
            setup_ready=not draft_notes and not phase_pending and canonical["readiness"]["material_ready"])
        report.update(accepted=True,status="native_saved_reopened_geometry_draft" if draft_notes else "native_saved_reopened_verified",stage="complete")
        return _plain(report)
    except BaseException as error:
        report.update(accepted=False,status="preparation_failed",error=str(error),traceback=traceback.format_exc(),
                      cleanup_delegated_to_common_owned_worker=True)
        if hasattr(error,"hfss_saved_geometry_pose_diagnostic"):
            report["saved_geometry_pose_diagnostic"]=_plain(error.hfss_saved_geometry_pose_diagnostic)
        try:unchanged();report["original_staged_source_unchanged"]=True
        except BaseException as changed:report["original_staged_source_unchanged"]=False;report["source_preservation_error"]=str(changed)
        error.preparation_receipt=_plain(report)
        raise


def _audit_saved_model(hfss,canonical,path,*,backend,asset_paths,component_probe_strategy="clipboard_clone"):
    """Compile source expectations, then consume independent native observers."""
    from .model_preparation_geometry import audit_saved_geometry_pose
    from .model_preparation_em import (expected_nonphysical_object_names,expected_region_bounds,
        observe_saved_region_faces,observe_saved_em_bindings,expected_em_plan,readback_em)
    extras=expected_nonphysical_object_names(canonical)
    probe_options=({"component_probe_strategy":component_probe_strategy} if component_probe_strategy!="clipboard_clone" else {})
    geometry=audit_saved_geometry_pose(hfss,canonical,asset_paths=asset_paths,project_path=path,
                                       nonphysical_object_names=extras,**probe_options)
    _require(geometry.get("accepted") is True and geometry.get("current_installed_pose_verified") is True and
             geometry.get("historical_transform_execution_recorded") is False and
             geometry.get("connected_components_verified") is True and
             geometry.get("connected_component_verification_pending") is False,
             "Complete source-to-native current-pose audit is required; historical transforms cannot be invented")
    try:
        corners=geometry["expected_physical_bounds_mm"]
        _require(isinstance(corners,(list,tuple)) and len(corners)==2 and
                 all(isinstance(corner,(list,tuple)) and len(corner)==3 for corner in corners),
                 "Source-audited geometry bounds must contain two 3D corners")
        # Geometry/source contracts use two corners; the existing EM box
        # planner uses [xmin,ymin,zmin,xmax,ymax,zmax]. Preserve the same source
        # values exactly while making this representation boundary explicit.
        physical_bounds=list(corners[0])+list(corners[1])
        bounds=expected_region_bounds(canonical,physical_bounds)
        faces=observe_saved_region_faces(hfss,bounds)
        bindings=observe_saved_em_bindings(hfss,canonical,geometry["geometry_records"],project_path=path)
        plan=expected_em_plan(canonical,geometry_records=geometry["geometry_records"],
            physical_bounds_mm=physical_bounds,region_faces=faces,definition_bindings=bindings)
        _require(plan.get("native_created") is False,"Pure saved-model expectations must not claim native construction")
        em=readback_em(hfss,canonical,plan,project_path=path)
    except BaseException as error:
        error.hfss_completed_saved_geometry_audit=deepcopy(geometry)
        raise
    return geometry,em,plan


def _recover_unreceipted_saved_one(app,canonical,target,*,source_history,source_provenance,original,working,payload,
        source_state,parent_session,desktop,hfss_factory,backend,asset_paths,progress,delivery_path,
        component_probe_strategy="clipboard_clone"):
    retained_source=source_history["source_location"]=="retained"
    _require(retained_source or delivery_path is not None,"A working-only saved source requires a fresh retained native delivery")
    before=_state(original)
    report={"schema":SCHEMA,"created_at":_utc(),"case_id":canonical["model_id"],"accepted":False,
        "recovery_mode":SAVED_MODE,"recovery_evidence_only":retained_source,
        "native_created":False,"native_created_in_this_session":False,"native_saved":False,"native_reopened":False,
        "native_saved_in_this_session":False,"native_artifact_present_and_verified":False,
        "project_path":str(working),"verified_source_project_path":str(original),
        "verified_existing_project_path":str(original),"recovery_native_working_path":str(working),
        "historical_working_project_path":source_provenance["parent_working_project_path"],
        "historical_source_history":deepcopy(source_history),"historical_case_construction_receipt_available":False,
        "historical_creation_and_transform_execution_recorded":False,
        "solved":False,"converged":False,"scientifically_validated":False,"qualified":False,
        "authorizations":dict(AUTHORIZATIONS),"readiness":deepcopy(canonical["readiness"]),"analyze_calls":0,
        "preparation_scope":"geometry_and_em_definitions","full_contract_verified":False,"unsupported_features":[],
        "no_reimport_no_transform":True,"shared_native_trace_owned_by_common_worker":True,
        "interrupted_actor_absence_verified":True,"interrupted_actor_observations":validate_interrupted_parent(source_provenance),
        "creation_origin":{"kind":"audited_unreceipted_saved_native_source","parent_run_root":source_provenance["parent_run_root"],
            "parent_case_id":canonical["model_id"],"parent_session":deepcopy(parent_session),
            "parent_interruption":deepcopy(source_provenance["interrupted_parent"]),"source_project_path":str(original),
            "manifest_bound_project_path":str(payload),"staged_project_path":str(working),
            "parent_history_upgraded":False,"parent_normal_api_release_verified":False,
            "historical_parent_terminal_zero_analyze_verified":False},
        "native_created_semantics":"No historical creation event or construction receipt is asserted; current native geometry and definitions must pass an independent full source-canonical audit"}
    report["component_probe_strategy"]=component_probe_strategy
    probe_options=({"component_probe_strategy":component_probe_strategy} if component_probe_strategy!="clipboard_clone" else {})
    def stage(name):
        report["stage"]=name
        if progress:progress(name)
    def unchanged():
        _require(_state(original)==before and (_state(working),_state(payload))==source_state,
                 "Original or staged saved source changed during recovery")
        _same_bytes(working,payload)
    def close(value):
        name=value.oproject.GetName();desktop.odesktop.CloseProject(name)
        _require(name not in list(desktop.odesktop.GetProjectList()),"Recovered saved source did not close")
    try:
        stage("independent_unreceipted_saved_source_audit")
        geometry,em,plan=_audit_saved_model(app,canonical,working,backend=backend,asset_paths=asset_paths,**probe_options)
        report.update(source_geometry=geometry,source_em=em,expected_em_plan=plan,source_native_readback_verified=True)
        unchanged()
        if retained_source:
            close(app)
            report.update(reopened_geometry=geometry,reopened_em=em,no_native_saveas=True,
                verified_existing_project_readback=True,historical_retained_source_unchanged=True)
        else:
            destination=delivery_path
            stage("saved_source_native_saveas_retained")
            destination.parent.mkdir(parents=True,exist_ok=True);_path(destination)
            _require(not destination.exists() and app.save_project(str(destination)) is True and destination.is_file() and
                     destination.stat().st_size>0,"Saved-source retained native SaveAs failed")
            _require_project_path(app,destination)
            report.update(retained_project_path=str(destination),retained_native_saved=True,native_saved_in_this_session=True,
                no_native_saveas=False,retained_native_reopen_verified=False)
            close(app);report["native_closed_before_reopen"]=True
            stage("independent_recovered_retained_readback")
            project=desktop.odesktop.OpenProject(str(destination))
            _require(project is not None,"Recovered retained native project did not reopen")
            final=_bind_hfss(hfss_factory,desktop,project.GetName(),"Model")
            _require(final is not app and final.odesign.GetName()=="Model" and final.oproject.GetName()==project.GetName(),
                     "Recovered retained project requires a fresh exact Model wrapper")
            _require_project_path(final,destination)
            final_geometry,final_em,final_plan=_audit_saved_model(final,canonical,destination,backend=backend,asset_paths=asset_paths,**probe_options)
            report.update(retained_geometry=final_geometry,retained_em=final_em,retained_expected_em_plan=final_plan,
                retained_native_project_path=str(destination),retained_native_reopen_verified=True,retained_project_bytes=destination.stat().st_size)
            close(final)
        unchanged()
        phase_pending=bool(plan.get("basis_phase_calibration_pending"))
        if phase_pending:report["unsupported_features"].append({"feature":"fixed_global_xy_floquet_phasor_binding",
            "status":"pending_independent_native_mapping"})
        report["readiness"].update(native_created=True,native_reopen_verified=True,native_setup_definitions_verified=True,
            setup_ready=not phase_pending and canonical["readiness"]["material_ready"])
        report.update(native_saved=True,native_reopened=True,reopened_project_closed=True,native_artifact_present_and_verified=True,
            original_staged_source_unchanged=True,historical_source_unchanged=True,full_contract_verified=not phase_pending,
            accepted=True,status="verified_existing_native_model",stage="complete")
        return _plain(report)
    except BaseException as error:
        report.update(accepted=False,status="preparation_failed",error=str(error),traceback=traceback.format_exc(),
                      cleanup_delegated_to_common_owned_worker=True)
        if hasattr(error,"hfss_completed_saved_geometry_audit"):
            report["source_geometry"]=_plain(error.hfss_completed_saved_geometry_audit)
            report["source_geometry_audit_completed_before_em_failure"]=True
        if hasattr(error,"hfss_saved_geometry_pose_diagnostic"):
            report["saved_geometry_pose_diagnostic"]=_plain(error.hfss_saved_geometry_pose_diagnostic)
        try:unchanged();report["original_staged_source_unchanged"]=True
        except BaseException as changed:report["original_staged_source_unchanged"]=False;report["source_preservation_error"]=str(changed)
        error.preparation_receipt=_plain(report)
        raise
