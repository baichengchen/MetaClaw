"""No-native regressions for compilation, sealed staging and owned dispatch."""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from simulation.adapters.hfss_construction import model_preparation_cli as cli
from simulation.adapters.hfss_construction import model_preparation_contract as contract
from simulation.test_hfss_model_preparation_contract import periodic, finite


@pytest.fixture
def scratch(tmp_path):
    yield tmp_path
    # Only this fixture's private tree is removed; no shared scratch root.
    resolved = tmp_path.resolve()
    assert resolved.parent == tmp_path.parent.resolve()
    shutil.rmtree(resolved)


@pytest.fixture
def compilation(scratch):
    source = scratch/"source"
    source.mkdir()
    step = source/"screen.step"
    stl = source/"guard.stl"
    step.write_bytes(b"Test source STEP bytes; no native import.\n")
    stl.write_bytes(b"Test source STL bytes; no native import.\n")
    ps, fs = periodic(), finite()
    ps["asset_path"] = str(step)
    for guard in fs["guard_instances"]:
        guard["asset_path"] = str(stl)
    cases = [contract.compile_model_spec(spec, source_path=str(source/f"{spec['model_id']}.json")) for spec in (ps, fs)]
    retained = scratch/"retained"
    retained.mkdir()
    for case in cases:
        path = retained/"canonical"/f"{case['model_id']}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(cli._json_bytes(case))
    index = retained/cli.INDEX_NAME
    index.write_text("{}\n", encoding="utf-8")
    return {"canonical": cases, "output": str(retained), "index_path": str(index)}


@pytest.fixture
def modules(scratch):
    root = scratch/"modules"
    root.mkdir()
    for name in cli.MODULE_NAMES:
        (root/name).write_text('"""Inert staging fixture; never executed."""\n', encoding="utf-8")
    return root


def stage(compilation, scratch, modules, **options):
    return cli.stage_snapshot(compilation, scratch/"run", module_directory=modules,
                              helper_source='"""Inert active adapter fixture."""\n', **options)


def source_interpretation(compilation):
    case=compilation["canonical"][1]
    asset=case["geometry_assets"][0]
    return case,{"kind":"native_source_cache_probe","asset_id":asset["asset_id"],
        "point_coincidence_tolerance":1e-9,"source_coordinate_frame":"identity","verify_native_facets":True}


def test_source_identity_import_interpretation_is_frozen_without_parent_changes(compilation,scratch,modules):
    case,descriptor=source_interpretation(compilation)
    before=copy.deepcopy(compilation["canonical"])
    result=stage(compilation,scratch,modules,selected=[case["model_id"]],native_diagnostic=descriptor,
        native_asset_cache=True,component_probe_strategy="native_duplicate_translate")
    config=cli.data_protocol.loads((scratch/"run/runtime/prep-config.yaml").read_bytes())
    assert result["native_launched"] is False
    assert config["native_diagnostic"]==descriptor
    assert config["component_probe_strategy"]=="native_duplicate_translate"
    assert compilation["canonical"]==before
    assert json.loads((scratch/"run/runtime"/config["cases"][0]["canonical_path"]).read_text())==case
    assert not list((scratch/"run").rglob("*.aedt"))


def test_original_stl_extent100_cache_probe_is_frozen_without_step_or_scaling(compilation,scratch,modules):
    case,descriptor=source_interpretation(compilation);descriptor.pop("point_coincidence_tolerance");descriptor["native_model_extent"]=100
    before=copy.deepcopy(compilation["canonical"])
    stage(compilation,scratch,modules,selected=[case["model_id"]],native_diagnostic=descriptor,
        native_asset_cache=True,component_probe_strategy="clipboard_clone",timeout_seconds=7200)
    config=cli.data_protocol.loads((scratch/"run/runtime/prep-config.yaml").read_bytes())
    assert config["native_diagnostic"]==descriptor and config["native_asset_cache"]
    assert not (scratch/"run/runtime/diagnostic").exists()
    assert compilation["canonical"]==before and config["component_probe_strategy"]=="clipboard_clone"


@pytest.mark.parametrize("fault",["float","bool","other","raw_mixed","power_mixed","native_duplicate"])
def test_original_extent_cache_descriptor_refuses_mixed_or_unbounded_settings(compilation,scratch,modules,fault):
    case,descriptor=source_interpretation(compilation);descriptor.pop("point_coincidence_tolerance");descriptor["native_model_extent"]=100
    if fault in ("float","bool","other"):descriptor["native_model_extent"]={"float":100.,"bool":True,"other":10000}[fault]
    elif fault=="raw_mixed":descriptor["point_coincidence_tolerance"]=1e-9
    elif fault=="power_mixed":descriptor["construction_scale_power"]=8
    with pytest.raises(ValueError):stage(compilation,scratch,modules,selected=[case["model_id"]],native_diagnostic=descriptor,
        native_asset_cache=True,component_probe_strategy="native_duplicate_translate" if fault=="native_duplicate" else "clipboard_clone")
    assert not (scratch/"run").exists()


@pytest.mark.parametrize("defect",["missing","unknown","default_tolerance","integer_tolerance","frame",
    "facets_false","facets_integer","tpu","nonmodel"])
def test_source_identity_import_descriptor_rejects_ambiguous_settings_before_staging(compilation,scratch,modules,defect):
    case,descriptor=source_interpretation(compilation)
    if defect=="missing":descriptor.pop("source_coordinate_frame")
    elif defect=="unknown":descriptor["heal"]=False
    elif defect=="default_tolerance":descriptor["point_coincidence_tolerance"]=1e-6
    elif defect=="integer_tolerance":descriptor["point_coincidence_tolerance"]=1
    elif defect=="frame":descriptor["source_coordinate_frame"]="installed"
    elif defect=="facets_false":descriptor["verify_native_facets"]=False
    elif defect=="facets_integer":descriptor["verify_native_facets"]=1
    elif defect=="tpu":case["geometry_assets"][0]["material_role"]="tpu"
    elif defect=="nonmodel":case["geometry_assets"][0]["model"]=False
    with pytest.raises(ValueError):
        stage(compilation,scratch,modules,selected=[case["model_id"]],native_diagnostic=descriptor,native_asset_cache=True)
    assert not (scratch/"run").exists()


def interrupted_parent(compilation,scratch,monkeypatch):
    from simulation.adapters.hfss_construction import model_preparation_reverify as recovery
    canonical=compilation["canonical"][0];model=canonical["model_id"]
    parent=scratch/"parent";source=parent/"outputs/001/model.aedt";retained=scratch/"historical/model.aedt"
    for path in (source,retained):path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b"INERT_SAVED_NATIVE_FIXTURE")
    entry={"model_id":model,"canonical_path":f"canonical/{model}.json","project_path":"outputs/001/model.aedt"}
    canonical_path=parent/"runtime"/entry["canonical_path"];canonical_path.parent.mkdir(parents=True)
    canonical_path.write_bytes(cli._json_bytes(canonical))
    session={"pid":1000,"creation_time":100.25,"runner_pid":1001,"port":50051,"executable":str(recovery.AEDT_EXE),"version":"2024.2"}
    report={"schema":"metaclaw.hfss_model_preparation_run/1","status":"starting","stage":"geometry_materials",
        "session":session,"analyze_calls":0,"cases":[{"case_id":model,"accepted":True,"project_path":str(source),
                                                    "receipt_path":str(source.parent/"receipt.yaml")}]}
    receipt={"schema":"metaclaw.hfss_model_preparation_receipt/1","case_id":model,"accepted":True,"stage":"retained_native_reopen_readback",
        "native_created":True,"native_saved":True,"native_reopened":True,"project_path":str(source),
        "construction_geometry":{},"construction_em":{},"retained_project_path":str(retained),
        "retained_native_saved":True,"retained_native_reopen_verified":True,
        "native_call_trace":{"boundary":"PyAEDT1.0.1.AedtObjWrapper.__Invoke__","analyze_calls":0,
                             "blocked_analysis_attempts":[],"native_method_counts":{"SaveAs":3,"OpenProject":2,"CloseProject":3}}}
    def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(cli.data_protocol.document_bytes(value))
    write(parent/"prep-report.yaml",report);write(parent/"runtime/prep-config.yaml",{"cases":[entry]})
    write(source.parent/"receipt.yaml",receipt);write(parent/"lease.yaml",session)
    executable="C:/managed/python.exe"
    for role,pid in (("worker",1001),("supervisor",1002)):
        write(parent/(role+"-bootstrap.yaml"),{"schema":"metaclaw.hfss_bound_runtime_bootstrap/3.0","role":role,"accepted":True,
            "identity":{"pid":pid,"creation_time_ns":101250000000,"executable":executable}})
    owner=scratch/"owner";owner.mkdir()
    (owner/"STATE.json").write_bytes(cli._json_bytes({"owner_pid":1004,"status":"running",
        "running_jobs":[{"run_root":str(parent),"controller_pid":1003}]}))
    failure=owner/"OWNER_FAILURE.json"
    failure.write_bytes(cli._json_bytes({"status":"interrupted_by_owner_status_publication_error","owner_pid":1004,
        "owner_creation_time":99.25,"cause":"WinError5 os.replace","native_completion_inferred":False,
        "historical_state_preserved":True,"saved_projects_preserved":True}))
    monkeypatch.setattr(recovery,"_identity_observation",lambda identity:{"recorded_identity_alive":False,"pid_exists":False})
    return canonical,parent,source,retained,receipt,failure,write


def test_interrupted_recovery_selects_retained_file_and_preserves_originals(compilation,scratch,monkeypatch):
    canonical,parent,source,retained,receipt,failure,write=interrupted_parent(compilation,scratch,monkeypatch)
    before={path:path.read_bytes() for path in (source,retained,parent/"prep-report.yaml",source.parent/"receipt.yaml")}
    result=cli._reverification_sources([canonical],parent,scratch/"new",interrupted=True,owner_failure_path=failure)
    value=result[canonical["model_id"]]
    assert value["source"]==retained
    assert value["provenance"]["parent_working_project_path"]==str(source)
    assert value["provenance"]["interrupted_parent"]["controller_creation_time_recorded"] is False
    assert value["provenance"]["recovery_mode"]=="interrupted_accepted_retained_readback_only"
    assert {path:path.read_bytes() for path in before}==before


@pytest.mark.parametrize("defect",["missing_receipt","not_accepted","no_j_proof","missing_j_file","different_canonical","not_owner_job"])
def test_interrupted_staging_refuses_incomplete_saved_source(compilation,scratch,monkeypatch,defect):
    canonical,parent,source,retained,receipt,failure,write=interrupted_parent(compilation,scratch,monkeypatch)
    if defect=="missing_receipt":(source.parent/"receipt.yaml").unlink()
    if defect=="not_accepted":receipt["accepted"]=False;write(source.parent/"receipt.yaml",receipt)
    if defect=="no_j_proof":receipt["retained_native_reopen_verified"]=False;write(source.parent/"receipt.yaml",receipt)
    if defect=="missing_j_file":retained.unlink()
    if defect=="different_canonical":canonical=copy.deepcopy(canonical);canonical["unexpected"]=True
    if defect=="not_owner_job":(failure.parent/"STATE.json").write_bytes(cli._json_bytes({"owner_pid":1004,"status":"running","running_jobs":[]}))
    with pytest.raises((ValueError,RuntimeError,FileNotFoundError)):
        cli._reverification_sources([canonical],parent,scratch/"new",interrupted=True,owner_failure_path=failure)


@pytest.mark.parametrize("options",[
    {"reverify_from_attempt":"parent","recover_interrupted_from_attempt":"parent","recovery_owner_failure":"failure"},
    {"reverify_from_attempt":"parent","augment_blocked_drafts_from_attempt":"parent"},
    {"recover_interrupted_from_attempt":"parent"},{"recovery_owner_failure":"failure"}])
def test_recovery_mode_is_explicit_and_unambiguous(compilation,scratch,modules,options):
    with pytest.raises(ValueError,match="continuation mode"):
        stage(compilation,scratch,modules,**options)
    assert not (scratch/"run").exists()


@pytest.mark.parametrize('strategy',['clipboard_clone','native_duplicate_translate'])
def test_blocked_notes_stages_only_exact_retained_source_and_freezes_explicit_mode(compilation,scratch,modules,monkeypatch,strategy):
    from simulation.test_hfss_model_preparation_draft_metadata import canonical_and_mapping
    from simulation.adapters.hfss_construction import model_preparation_reverify as continuation
    canonical,parent,source,retained,receipt,failure,write=interrupted_parent(compilation,scratch,monkeypatch)
    large,mapping=canonical_and_mapping()
    large_spec=copy.deepcopy(large['original_spec']);large_spec['asset_path']=canonical['geometry_assets'][0]['path']
    large_spec['model_id']=canonical['model_id']
    canonical=contract.compile_model_spec(large_spec,source_path=canonical['source_path'])
    compilation['canonical'][0]=canonical
    model=canonical['model_id'];entry={'model_id':model,'canonical_path':f'canonical/{model}.json',
        'project_path':'outputs/001/model.aedt','retained_project_path':str(retained)}
    (Path(compilation['output'])/entry['canonical_path']).write_bytes(cli._json_bytes(canonical))
    (parent/'runtime'/entry['canonical_path']).write_bytes(cli._json_bytes(canonical))
    receipt.update(status='native_saved_reopened_geometry_draft',preparation_scope='geometry_only_draft',
        full_contract_verified=False,readiness={'setup_ready':False},qualified=False,solved=False,converged=False,
        scientifically_validated=False,analyze_calls=0,authorizations=copy.deepcopy(contract.AUTHORIZATIONS),
        construction_geometry={'asset_mapping':mapping})
    receipt.pop('construction_em')
    write(source.parent/'receipt.yaml',receipt)
    report=cli.batch_worker.read_data(parent/'prep-report.yaml')
    report.update(status='partial_failed',stage='finished',finished_at='2026-11-01T11:00:00.000+00:00',
        qualified=False,authorizations=copy.deepcopy(contract.AUTHORIZATIONS),native_call_trace=receipt['native_call_trace'],
        cleanup={'accepted':True,'api_returned_true':True,'owned_process_exited':True,'baseline_untouched':True,'forced_termination':False})
    write(parent/'prep-report.yaml',report)
    write(parent/'runtime/prep-config.yaml',{'schema':'metaclaw.hfss_model_preparation_snapshot/1','solve_requested':False,
        'analyze_calls_required':0,'analyze_calls_allowed':0,'authorizations':copy.deepcopy(contract.AUTHORIZATIONS),'cases':[entry]})
    before={path:path.read_bytes() for path in (source,retained,source.parent/'receipt.yaml',parent/'prep-report.yaml')}
    stage(compilation,scratch,modules,selected=[model],augment_blocked_drafts_from_attempt=parent,component_probe_strategy=strategy)
    root=scratch/'run';config=cli.batch_worker.read_data(root/'runtime/prep-config.yaml');case=config['cases'][0]
    assert case['recovery_mode']==continuation.DRAFT_NOTES_MODE
    assert (root/'runtime'/case['reverify_source_path']).read_bytes()==retained.read_bytes()
    provenance=cli._read_json(root/'runtime'/case['reverify_provenance_path'])
    frozen_receipt=cli.batch_worker.read_data(root/'runtime'/case['reverify_receipt_path'])
    assert continuation.validate_reverification_source(canonical,frozen_receipt,provenance)['source_provenance_verified']
    assert provenance['source_project_path']==str(retained) and provenance['parent_working_project_path']==str(source)
    assert {path:path.read_bytes() for path in before}==before
    from simulation.adapters.hfss_construction import model_preparation as transaction
    assert transaction.validate_snapshot_config(root)['component_probe_strategy']==strategy
    if strategy=='native_duplicate_translate':
        provenance['recovery_mode']='interrupted_accepted_retained_readback_only'
        (root/'runtime'/case['reverify_provenance_path']).write_bytes(cli._json_bytes(provenance))
        with pytest.raises(RuntimeError,match='unavailable for this reverification mode'):
            transaction.validate_snapshot_config(root)


@pytest.mark.parametrize('strategy',[None,'native_duplicate_translate'])
def test_cli_passes_explicit_draft_notes_augmentation_flag(compilation,scratch,monkeypatch,strategy):
    captured={}
    monkeypatch.setattr(cli,'compile_inputs',lambda *args,**kwargs:compilation)
    def stage_call(value,root,**options):
        captured.update(options)
        return {'run_root':str(root),'case_count':4,'distinct_asset_count':4,'native_launched':False,'analyze_calls':0}
    monkeypatch.setattr(cli,'stage_snapshot',stage_call)
    arguments=['stage','--campaign',str(scratch/'CAMPAIGN.json'),'--output',str(scratch/'new-canonical'),
        '--run-root',str(scratch/'q03'),'--augment-blocked-drafts-from-attempt',str(scratch/'a06')]
    if strategy:arguments+=['--component-probe-strategy',strategy]
    assert cli.main(arguments)==0
    assert captured['augment_blocked_drafts_from_attempt']==scratch/'a06'
    assert captured['component_probe_strategy']==(strategy or 'clipboard_clone')


@pytest.mark.parametrize("explicit",[None,"clipboard_clone","native_duplicate_translate"])
def test_cli_new_construction_uses_qualified_native_probe_default_and_preserves_explicit_selection(compilation,scratch,monkeypatch,explicit):
    captured={}
    monkeypatch.setattr(cli,'compile_inputs',lambda *args,**kwargs:compilation)
    def stage_call(value,root,**options):
        captured.update(options)
        return {'run_root':str(root),'case_count':1,'distinct_asset_count':1,'native_launched':False,'analyze_calls':0}
    monkeypatch.setattr(cli,'stage_snapshot',stage_call)
    arguments=['stage','--campaign',str(scratch/'CAMPAIGN.json'),'--output',str(scratch/'canonical'),
               '--run-root',str(scratch/'new-run')]
    if explicit: arguments+=['--component-probe-strategy',explicit]
    assert cli.main(arguments)==0
    assert captured['component_probe_strategy']==(explicit or 'native_duplicate_translate')


@pytest.mark.parametrize("flag",['--reverify-from-attempt','--recover-interrupted-from-attempt',
    ])
def test_cli_recovery_keeps_clipboard_default_and_rejects_unwired_native_strategy_before_staging(compilation,scratch,monkeypatch,flag):
    captured=[]
    monkeypatch.setattr(cli,'compile_inputs',lambda *args,**kwargs:compilation)
    def stage_call(value,root,**options):
        captured.append(options)
        return {'run_root':str(root),'case_count':1,'distinct_asset_count':1,'native_launched':False,'analyze_calls':0}
    monkeypatch.setattr(cli,'stage_snapshot',stage_call)
    arguments=['stage','--campaign',str(scratch/'CAMPAIGN.json'),'--output',str(scratch/'canonical'),
               '--run-root',str(scratch/'new-run'),flag,str(scratch/'parent')]
    assert cli.main(arguments)==0 and captured[-1]['component_probe_strategy']=='clipboard_clone'
    with pytest.raises(SystemExit) as caught:
        cli.main(arguments+['--component-probe-strategy','native_duplicate_translate'])
    assert caught.value.code==2 and len(captured)==1


@pytest.mark.parametrize("mode",["working_and_retained","retained_only"])
def test_native_readback_mode_is_frozen_explicitly(compilation,scratch,modules,mode):
    stage(compilation,scratch,modules,native_readback_mode=mode)
    config=cli.batch_worker.read_data(scratch/"run/runtime/prep-config.yaml")
    assert config["native_readback_mode"]==mode


@pytest.mark.parametrize("strategy",["clipboard_clone","native_duplicate_translate"])
def test_component_probe_strategy_is_explicit_in_frozen_config(compilation,scratch,modules,strategy):
    stage(compilation,scratch,modules,component_probe_strategy=strategy)
    config=cli.batch_worker.read_data(scratch/"run/runtime/prep-config.yaml")
    assert config["component_probe_strategy"]==strategy


@pytest.mark.parametrize("strategy",[None,False,"unverified_copy"])
def test_unknown_component_probe_strategy_refuses_before_staging(compilation,scratch,modules,strategy):
    with pytest.raises(ValueError,match="Component probe strategy"):
        stage(compilation,scratch,modules,component_probe_strategy=strategy)
    assert not (scratch/"run").exists()


@pytest.mark.parametrize("options",[{"native_readback_mode":"unknown"},
    {"native_readback_mode":"retained_only","reverify_from_attempt":"parent"}])
def test_invalid_or_ignored_native_readback_mode_refuses_before_staging(compilation,scratch,modules,options):
    with pytest.raises(ValueError):stage(compilation,scratch,modules,**options)
    assert not (scratch/"run").exists()


def unreceipted_parent(compilation,scratch,monkeypatch,*,retained=True):
    value=interrupted_parent(compilation,scratch,monkeypatch)
    canonical,parent,source,jproject,receipt,failure,write=value
    (source.parent/"receipt.yaml").unlink()
    if not retained:jproject.unlink()
    config=cli.batch_worker.read_data(parent/"runtime/prep-config.yaml")
    config.update(schema="metaclaw.hfss_model_preparation_snapshot/1",solve_requested=False,
        analyze_calls_allowed=0,analyze_calls_required=0,authorizations=copy.deepcopy(contract.AUTHORIZATIONS))
    config["cases"][0]["retained_project_path"]=str(jproject)
    write(parent/"runtime/prep-config.yaml",config)
    return value


@pytest.mark.parametrize("retained",[True,False])
def test_saved_source_staging_selects_existing_j_or_working_c_without_invented_receipt(compilation,scratch,monkeypatch,retained):
    canonical,parent,source,jproject,receipt,failure,write=unreceipted_parent(compilation,scratch,monkeypatch,retained=retained)
    source_bytes=source.read_bytes()
    result=cli._saved_recovery_sources([canonical],parent,scratch/"next",owner_failure_path=failure)[canonical["model_id"]]
    assert result["source"]==(jproject if retained else source)
    assert "receipt_path" not in result
    history=result["source_history"]
    assert history["source_location"]==("retained" if retained else "working")
    assert history["historical_case_terminal_native_trace_available"] is False
    assert history["historical_creation_and_transform_execution_recorded"] is False
    assert history["source_file_identity"]==list(cli._file_identity(result["source"]))
    assert source.read_bytes()==source_bytes and not (source.parent/"receipt.yaml").exists()


@pytest.mark.parametrize("defect",["receipt_exists","source_missing","canonical_changed","parent_ended","parent_analyze"])
def test_unreceipted_saved_source_recovery_does_not_guess_or_rebuild(compilation,scratch,monkeypatch,defect):
    canonical,parent,source,jproject,receipt,failure,write=unreceipted_parent(compilation,scratch,monkeypatch,retained=False)
    if defect=="receipt_exists":write(source.parent/"receipt.yaml",receipt)
    if defect=="source_missing":source.unlink()
    if defect=="canonical_changed":canonical=copy.deepcopy(canonical);canonical["extra"]=True
    if defect in ("parent_ended","parent_analyze"):
        report=cli.batch_worker.read_data(parent/"prep-report.yaml")
        report["finished_at" if defect=="parent_ended" else "analyze_calls"]="2026-11-01T12:00:00.000Z" if defect=="parent_ended" else 1
        write(parent/"prep-report.yaml",report)
    with pytest.raises((ValueError,RuntimeError,FileNotFoundError)):
        cli._saved_recovery_sources([canonical],parent,scratch/"next",owner_failure_path=failure)


def test_staging_preserves_canonical_bytes_deduplicates_assets_and_binds_every_member(compilation, scratch, modules):
    original = copy.deepcopy(compilation["canonical"])
    receipt = stage(compilation, scratch, modules)
    assert compilation["canonical"] == original
    root = scratch/"run"
    runtime = root/"runtime"
    config = cli.data_protocol.object_bytes((runtime/cli.CONFIG_NAME).read_bytes())
    assert config["manifest_path"] == "input-manifest.yaml"
    assert config["entrypoint"] == "hfss/runner.py"
    assert config["solve_requested"] is False
    assert config["analyze_calls_required"] == 0
    assert receipt["case_count"] == 2
    assert receipt["distinct_asset_count"] == 2
    assert len(list((runtime/"assets").iterdir())) == 2
    assert len(config["asset_paths"]) == 2
    for case in config["cases"]:
        assert (runtime/case["canonical_path"]).read_bytes() == (Path(compilation["output"])/case["canonical_path"]).read_bytes()
    manifest = cli.data_protocol.object_bytes((runtime/"input-manifest.yaml").read_bytes())
    assert set(manifest["files"]) == {path.relative_to(runtime).as_posix() for path in runtime.rglob("*") if path.is_file()}-{"input-manifest.yaml"}
    assert "hfss_construction/data_protocol.py" in manifest["files"]
    assert "hfss_construction/dataset_export.py" in manifest["files"]
    assert "hfss_construction/units.py" in manifest["files"]
    assert receipt["native_launched"] is False
    assert receipt["analyze_calls"] == 0


def test_snapshot_bootstrap_verifies_before_any_native_module_import(compilation, scratch, modules):
    stage(compilation, scratch, modules)
    root = scratch/"run"
    identity = {"pid": 1, "creation_time_ns": 1, "executable": "test-interpreter"}
    progress = []
    result = cli.batch_bootstrap.verify_runtime(root,
        expected_manifest_sha256=cli.batch_worker.sha(root/"runtime/input-manifest.yaml"), nonce="1"*64,
        role="worker", identity=identity, progress=lambda record: progress.append(record) or True)
    assert result["accepted"]
    assert result["verified_before_local_import"] is True
    assert result["native_launched"] is False
    assert len(progress) == result["files_verified"]


@pytest.mark.parametrize("mutation", ["missing", "extra", "changed"])
def test_missing_extra_or_changed_snapshot_member_rejects_before_native(compilation, scratch, modules, mutation):
    stage(compilation, scratch, modules)
    root = scratch/"run"
    runtime = root/"runtime"
    if mutation == "missing":
        (runtime/"helper.py").unlink()
    elif mutation == "extra":
        (runtime/"unbound.py").write_text("pass\n", encoding="utf-8")
    else:
        (runtime/"helper.py").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError):
        cli.batch_bootstrap.verify_runtime(root,
            expected_manifest_sha256=cli.batch_worker.sha(runtime/"input-manifest.yaml"), nonce="1"*64,
            role="worker", identity={"pid": 1, "creation_time_ns": 1, "executable": "test"}, progress=lambda record: True)


def test_selection_is_explicit_unique_and_deterministic(compilation):
    assert [case["model_id"] for case in cli.select_cases(compilation, ["FINITE_TEST", "UC_TEST"])] == ["UC_TEST", "FINITE_TEST"]
    with pytest.raises(ValueError, match="Repeated"):
        cli.select_cases(compilation, ["UC_TEST", "UC_TEST"])
    with pytest.raises(ValueError, match="Unknown"):
        cli.select_cases(compilation, ["BASELINE"])


def test_staging_refuses_existing_run_and_modified_canonical(compilation, scratch, modules):
    (scratch/"run").mkdir()
    with pytest.raises(FileExistsError, match="prior attempts"):
        stage(compilation, scratch, modules)
    (scratch/"run").rmdir()
    (Path(compilation["output"])/"canonical/UC_TEST.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="canonical input changed"):
        stage(compilation, scratch, modules)


def test_staging_refuses_overlapping_roots_and_overlong_paths_before_writing(compilation, scratch, modules):
    with pytest.raises(ValueError, match="must not overlap"):
        cli.stage_snapshot(compilation, Path(compilation["output"])/"run", module_directory=modules, helper_source="pass\n")
    long_root = scratch/("long_"+"x"*140)/"run"
    with pytest.raises(ValueError, match="240"):
        cli.stage_snapshot(compilation, long_root, module_directory=modules, helper_source="pass\n")
    assert not long_root.exists()


@pytest.mark.parametrize("timeout", [True, 0, 59, 43201, 1.2])
def test_unbounded_or_invalid_lifetime_rejects(compilation, scratch, modules, timeout):
    with pytest.raises(ValueError, match="60-43200"):
        stage(compilation, scratch, modules, timeout_seconds=timeout)
    assert not (scratch/"run").exists()


def test_generated_entrypoints_are_parseable_and_native_body_is_after_bootstrap():
    worker, supervisor = cli._worker_source(), cli._supervisor_source()
    ast.parse(worker)
    ast.parse(supervisor)
    assert worker.index("runtime_verified = verify_runtime(") < worker.index("from hfss_construction.model_preparation import run_snapshot")
    assert "--preflight-only" in worker
    assert "timeout=_preparation_config" in supervisor


def test_compiler_reuses_exact_output_but_never_rewrites_drift(scratch, compilation, monkeypatch):
    campaign = {"cases": compilation["canonical"], "source_created_at": "2026-11-01T00:00:00.000+00:00",
                "requested_checklist_rows": [{"checklist_row_id": f"ROW_{i:03d}"} for i in range(53)],
                "aliases": {"CLD00": "DMP01"}}
    monkeypatch.setattr(cli, "compile_campaign", lambda path: campaign)
    target = scratch/"compiled"
    first = cli.compile_inputs(scratch/"CAMPAIGN.json", target)
    before = (target/cli.INDEX_NAME).stat().st_mtime_ns
    second = cli.compile_inputs(scratch/"CAMPAIGN.json", target)
    assert first == second
    assert len(first["index"]["requested_checklist_rows"]) == 53
    assert (target/cli.INDEX_NAME).stat().st_mtime_ns == before
    (target/"canonical/UC_TEST.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="differs"):
        cli.compile_inputs(scratch/"CAMPAIGN.json", target)
    assert (target/"canonical/UC_TEST.json").read_text() == "{}"


@pytest.mark.parametrize("first_is_string",[True,False])
def test_compiler_string_and_path_campaign_arguments_reuse_identical_immutable_output(scratch,compilation,monkeypatch,first_is_string):
    campaign_path=scratch/"CAMPAIGN.json"
    campaign={"cases":compilation["canonical"],"source_created_at":"2026-11-01T00:00:00.000+00:00",
              "requested_checklist_rows":[],"aliases":{}}
    received=[]
    def compile_campaign(path):
        assert isinstance(path,Path) and path.is_absolute()
        received.append(path);return campaign
    monkeypatch.setattr(cli,"compile_campaign",compile_campaign)
    forms=[campaign_path.as_posix(),campaign_path]
    if not first_is_string:forms.reverse()
    output=scratch/"normalized-compilation"
    first=cli.compile_inputs(forms[0],output)
    before={path.relative_to(output):(path.read_bytes(),path.stat().st_mtime_ns) for path in output.rglob("*") if path.is_file()}
    second=cli.compile_inputs(forms[1],output)
    assert first==second and received==[campaign_path.absolute(),campaign_path.absolute()]
    assert first["index"]["source_campaign_path"]==str(campaign_path.absolute())
    assert {path.relative_to(output):(path.read_bytes(),path.stat().st_mtime_ns) for path in output.rglob("*") if path.is_file()}==before


class FakeOwnedProcess:
    instances = []
    timeout_first = False

    def __init__(self, args, **options):
        self.args, self.options = args, options
        self.pid = 123
        self.created_suspended = self.assigned_before_resume = self.resumed = True
        self.closed = self.terminated = False
        self.waits = 0
        self.instances.append(self)

    def creation_time(self):
        return 1.0

    def wait(self, timeout):
        self.waits += 1
        if self.timeout_first and self.waits == 1:
            raise subprocess.TimeoutExpired(self.args, timeout)
        return 0

    def tree_status(self):
        return {"active_processes": 0, "total_processes": 1, "root_exit_code": 0}

    def process_ids(self):
        return []

    def resource_usage(self):
        return {"peak_job_committed_bytes": 4096,
                "enforced_limit_bytes": self.options["max_memory_bytes"]}

    def terminate(self):
        self.terminated = True

    def close(self):
        self.closed = True


def test_owned_dispatch_uses_existing_before_resume_job_and_file_logs(scratch, monkeypatch):
    monkeypatch.setattr(cli.owned_process, "WindowsOwnedProcess", FakeOwnedProcess)
    monkeypatch.setattr(FakeOwnedProcess, "timeout_first", False)
    result = cli._run_owned_command(["python.exe", "worker.py"], scratch, role="test", timeout=60)
    process = FakeOwnedProcess.instances[-1]
    assert result == 0
    assert process.closed and not process.terminated
    assert process.options["stdout"].name.endswith("test.stdout.log")
    receipt = cli.data_protocol.object_bytes((scratch/"test.owned.yaml").read_bytes())
    assert receipt["assigned_before_resume"] is True
    assert receipt["creation_time"] == 1.0
    assert receipt["accepted"] is True
    assert receipt["resource_usage"]["enforced_limit_bytes"] == 1024**3


def test_preparation_dispatch_has_bounded_aggregate_memory(scratch, monkeypatch):
    monkeypatch.setattr(cli.owned_process, "WindowsOwnedProcess", FakeOwnedProcess)
    monkeypatch.setattr(FakeOwnedProcess, "timeout_first", False)
    assert cli._run_owned_command(["python.exe", "worker.py"], scratch,
                                  role="preparation-dispatch", timeout=60) == 0
    assert FakeOwnedProcess.instances[-1].options["max_memory_bytes"] == 64 * 1024**3


def test_owned_dispatch_timeout_terminates_only_its_job_and_retains_receipt(scratch, monkeypatch):
    monkeypatch.setattr(cli.owned_process, "WindowsOwnedProcess", FakeOwnedProcess)
    monkeypatch.setattr(FakeOwnedProcess, "timeout_first", True)
    result = cli._run_owned_command(["python.exe", "worker.py"], scratch, role="test", timeout=60)
    process = FakeOwnedProcess.instances[-1]
    assert result == 124
    assert process.closed and process.terminated
    receipt = cli.data_protocol.object_bytes((scratch/"test.owned.yaml").read_bytes())
    assert receipt["accepted"] is False
    assert receipt["timed_out"] is True


@pytest.mark.parametrize('finishes_after,expected',[(4.0,0),(100.0,1)])
def test_post_root_exit_drain_is_bounded_and_preserves_empty_job_acceptance(scratch,monkeypatch,finishes_after,expected):
    clock=[0.0]
    monkeypatch.setattr(cli.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(cli.time,'sleep',lambda seconds:clock.__setitem__(0,clock[0]+seconds))
    class Draining(FakeOwnedProcess):
        timeout_first=False
        def tree_status(self):
            return {'active_processes':int(clock[0]<finishes_after),'total_processes':2,'root_exit_code':0}
        def process_ids(self):return [987654] if clock[0]<finishes_after else []
    monkeypatch.setattr(cli.owned_process,'WindowsOwnedProcess',Draining)
    result=cli._run_owned_command(['python.exe','worker.py'],scratch,role='drain',timeout=60)
    receipt=cli.data_protocol.object_bytes((scratch/'drain.owned.yaml').read_bytes())
    assert result==expected and receipt['accepted'] is (expected==0)
    assert receipt['cleanup_required'] is (expected!=0)
    assert receipt['post_root_exit_drain_limit_seconds']==15
    assert (4<=clock[0]<5) if expected==0 else (15<=clock[0]<15.1)
    assert receipt['job_members_before_close']['member_pids']==([] if expected==0 else [987654])
    assert receipt['job_members_before_close']['control_authority'] is False
    assert Draining.instances[-1].closed and not Draining.instances[-1].terminated


def test_job_member_diagnostic_uses_only_identity_and_records_races(monkeypatch):
    from types import SimpleNamespace
    import sys
    calls=[]
    class Error(Exception):pass
    class Native:
        def __init__(self,pid):self.pid=pid
        def create_time(self):calls.append((self.pid,'creation'));return 123.5
        def exe(self):calls.append((self.pid,'exe'));return 'C:/Ansys/ansysedt.exe'
        def name(self):calls.append((self.pid,'name'));return 'ansysedt.exe'
        def is_running(self):return self.pid==81
    monkeypatch.setitem(sys.modules,'psutil',SimpleNamespace(Process=Native,Error=Error))
    result=cli._owned_job_member_observation(SimpleNamespace(process_ids=lambda:[81,82]))
    assert result['members'][0]=={'pid':81,'creation_time':123.5,'executable':'C:/Ansys/ansysedt.exe',
                                  'name':'ansysedt.exe','identity_stable_during_metadata_query':True}
    assert result['members'][1]['identity_stable_during_metadata_query'] is False
    assert all(method in ('creation','exe','name') for _,method in calls)
    def refuses():raise OSError('Job query unavailable')
    assert 'observation_error' in cli._owned_job_member_observation(SimpleNamespace(process_ids=refuses))


def test_preflight_dispatch_skips_license_and_checks_terminal_report(compilation, scratch, modules, monkeypatch):
    stage(compilation, scratch, modules)
    monkeypatch.setattr(cli, "_exact_runtime", lambda: None)
    calls = []
    def dispatch(command, root, *, role, timeout):
        calls.append((command, role))
        cli._new_file(root/"preparation-preflight.yaml", cli.data_protocol.document_bytes({"accepted": True, "analyze_calls": 0}))
        return 0
    monkeypatch.setattr(cli, "_run_owned_command", dispatch)
    assert cli.run_snapshot(scratch/"run", preflight_only=True) == 0
    assert len(calls) == 1
    assert calls[0][1] == "preparation-dispatch"
    assert "--preflight-only" in calls[0][0]


def test_failed_license_prevents_native_dispatch(compilation, scratch, modules, monkeypatch):
    stage(compilation, scratch, modules)
    monkeypatch.setattr(cli, "_exact_runtime", lambda: None)
    gate = scratch/"license_gate.ps1"
    gate.write_text("# fixture\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(cli, "_run_owned_command", lambda command, root, **options: calls.append(options["role"]) or 2)
    with pytest.raises(RuntimeError, match="checkout failed"):
        cli.run_snapshot(scratch/"run", license_script=gate)
    assert calls == ["license-gate"]
