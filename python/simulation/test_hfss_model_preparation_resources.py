"""Bounded native resources, project paths and temporary environment controls."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation as worker
from simulation.adapters.hfss_construction import model_preparation_cli as cli
from simulation.adapters.hfss_construction import batch_worker, data_protocol
from simulation.test_hfss_model_preparation_cli import compilation,scratch,modules,FakeOwnedProcess
from simulation.test_hfss_model_preparation_cache_integration import owned_worker,source_contracts
from simulation.test_hfss_model_preparation_asset_cache import environment
from simulation.test_hfss_model_preparation_import_diagnostic import support


def stage(compilation,scratch,modules,**options):
    return cli.stage_snapshot(compilation,scratch/"resource-run",module_directory=modules,
        helper_source='"""Inert active-adapter fixture."""\n',**options)


@pytest.mark.parametrize("gib",[64,128])
def test_memory_selection_sets_matching_job_and_cache_limits_without_changing_canonical(compilation,scratch,modules,gib):
    before=deepcopy(compilation)
    files={row["model_id"]:(Path(compilation["output"])/"canonical"/(row["model_id"]+".json")).read_bytes() for row in compilation["canonical"]}
    result=stage(compilation,scratch,modules,native_memory_gib=gib,native_asset_cache=True)
    root=scratch/"resource-run"
    config=worker.validate_snapshot_config(root)
    assert config["preparation_job_committed_memory_limit_bytes"]==gib*1024**3
    assert config["native_asset_cache"]["max_committed_bytes"]==gib*3//4*1024**3
    assert compilation==before and result["native_launched"] is False
    for row in config["cases"]:assert (root/"runtime"/row["canonical_path"]).read_bytes()==files[row["model_id"]]


@pytest.mark.parametrize("gib",[None,True,False,64.,128.,"128",0,-64,65,96,129,256])
def test_memory_selection_rejects_wrong_types_and_unbounded_values_before_staging(compilation,scratch,modules,gib):
    with pytest.raises(ValueError,match="memory limit"):
        stage(compilation,scratch,modules,native_memory_gib=gib)
    assert not (scratch/"resource-run").exists()


@pytest.mark.parametrize("flag",[None,0,1,"true",{}])
def test_extended_lifetime_requires_literal_boolean(compilation,scratch,modules,flag):
    with pytest.raises(ValueError,match="explicit Boolean"):
        stage(compilation,scratch,modules,extended_native_import_window=flag)
    assert not (scratch/"resource-run").exists()


@pytest.mark.parametrize("seconds,extended",[(60,False),(43200,False),(43201,True),(259200,True)])
def test_lifetime_bounds_require_explicit_extended_window(compilation,scratch,modules,seconds,extended):
    stage(compilation,scratch,modules,timeout_seconds=seconds,extended_native_import_window=extended)
    config=worker.validate_snapshot_config(scratch/"resource-run")
    assert config["timeout_seconds"]==seconds
    assert config.get("extended_native_import_window",False) is extended


@pytest.mark.parametrize("seconds,extended",[(59,False),(43201,False),(259201,True),(True,True),(259200.,True),(-1,True)])
def test_overlong_or_invalid_lifetimes_refuse_before_any_run_is_created(compilation,scratch,modules,seconds,extended):
    with pytest.raises(ValueError,match="Snapshot lifetime"):
        stage(compilation,scratch,modules,timeout_seconds=seconds,extended_native_import_window=extended)
    assert not (scratch/"resource-run").exists()


@pytest.mark.parametrize("order",[None,False,1,[],{},"random","source_size_descending"])
def test_case_order_is_a_strict_declared_policy(compilation,scratch,modules,order):
    with pytest.raises(ValueError,match="case order"):
        stage(compilation,scratch,modules,case_order=order)
    assert not (scratch/"resource-run").exists()


def test_source_size_order_changes_only_execution_roster_and_preserves_all_bytes(compilation,scratch,modules):
    original=deepcopy(compilation)
    first,second=compilation["canonical"]
    Path(first["geometry_assets"][0]["path"]).write_bytes(b"a"*128)
    Path(second["geometry_assets"][0]["path"]).write_bytes(b"b"*16)
    stage(compilation,scratch,modules,case_order="source_size_ascending")
    root=scratch/"resource-run"
    config=worker.validate_snapshot_config(root)
    assert config["case_order"]=="source_size_ascending"
    assert [row["model_id"] for row in config["cases"]]==[second["model_id"],first["model_id"]]
    assert compilation==original
    for row in config["cases"]:
        assert (root/"runtime"/row["canonical_path"]).read_bytes()==(Path(compilation["output"])/row["canonical_path"]).read_bytes()


@pytest.mark.parametrize("failure",["memory_type","memory_limit","cache_budget","extended_type","extended_missing","overlong",
    "timeout_type","case_order_type","case_order_value"])
def test_common_prelaunch_admission_rejects_resource_policy_drift(compilation,scratch,modules,failure):
    stage(compilation,scratch,modules,native_memory_gib=128,native_asset_cache=True)
    root=scratch/"resource-run"
    path=root/"runtime/prep-config.yaml"
    config=data_protocol.loads(path.read_bytes())
    if failure=="memory_type":config["preparation_job_committed_memory_limit_bytes"]=float(128*1024**3)
    elif failure=="memory_limit":config["preparation_job_committed_memory_limit_bytes"]=256*1024**3
    elif failure=="cache_budget":config["native_asset_cache"]["max_committed_bytes"]=48*1024**3
    elif failure=="extended_type":config["extended_native_import_window"]=1
    elif failure=="extended_missing":config["timeout_seconds"]=259200
    elif failure=="overlong":config.update(extended_native_import_window=True,timeout_seconds=259201)
    elif failure=="timeout_type":config["timeout_seconds"]=True
    elif failure=="case_order_type":config["case_order"]=["canonical"]
    else:config["case_order"]="random"
    path.write_text(data_protocol.dumps(config),encoding="utf-8")
    with pytest.raises((RuntimeError,ValueError)):
        worker.validate_snapshot_config(root)


@pytest.mark.parametrize("gib",[64,128])
def test_selected_memory_limit_reaches_the_actual_job_constructor(compilation,scratch,modules,monkeypatch,gib):
    stage(compilation,scratch,modules,native_memory_gib=gib)
    root=scratch/"resource-run"
    monkeypatch.setattr(cli,"_exact_runtime",lambda:None)
    class Job(FakeOwnedProcess):
        timeout_first=False
        def wait(self,timeout):
            code=super().wait(timeout)
            report=Path(self.options["cwd"])/"preparation-preflight.yaml"
            if not report.exists():report.write_bytes(data_protocol.document_bytes({"accepted":True,"analyze_calls":0}))
            return code
    monkeypatch.setattr(cli.owned_process,"WindowsOwnedProcess",Job)
    assert cli.run_snapshot(root,preflight_only=True)==0
    process=Job.instances[-1]
    assert process.options["max_memory_bytes"]==gib*1024**3
    assert process.created_suspended and process.assigned_before_resume and process.closed
    receipt=data_protocol.loads((root/"preparation-dispatch.owned.yaml").read_bytes())
    assert receipt["max_memory_bytes"]==receipt["resource_usage"]["enforced_limit_bytes"]==gib*1024**3


@pytest.mark.parametrize("failure",[None,"relative","existing","suffix","native_directory","native_name","pid","port"])
def test_new_bounded_project_uses_full_owned_path_and_checks_actual_native_identity(scratch,monkeypatch,failure):
    desktop=SimpleNamespace(aedt_process_id=321,port=50052)
    path=scratch/"owned-run/outputs/001/construction.aedt"
    calls=[]
    if failure=="relative":path=Path("relative/construction.aedt")
    elif failure=="existing":path.parent.mkdir(parents=True);path.write_bytes(b"PRESERVE")
    elif failure=="suffix":path=path.with_suffix(".txt")
    def factory(**options):
        calls.append(options)
        assert options["project"]==str(path) and options["new_desktop"] is False and options["close_on_exit"] is False
        assert options["machine"]=="127.0.0.1" and options["aedt_process_id"]==321 and options["port"]==50052
        actual=path.parent/"wrong" if failure=="native_directory" else path.parent
        name="other" if failure=="native_name" else path.stem
        session=SimpleNamespace(aedt_process_id=322 if failure=="pid" else 321,port=50053 if failure=="port" else 50052)
        return SimpleNamespace(desktop_class=session,oproject=SimpleNamespace(GetPath=lambda:str(actual),GetName=lambda:name))
    if failure:
        with pytest.raises((RuntimeError,ValueError)):
            worker._new_bounded_hfss(factory,desktop,path)
        if failure in {"relative","existing","suffix"}:assert calls==[]
    else:
        result=worker._new_bounded_hfss(factory,desktop,path)
        assert len(calls)==1 and result.oproject.GetName()=="construction" and path.parent.is_dir()
    if failure=="existing":assert path.read_bytes()==b"PRESERVE"


@pytest.mark.parametrize("initial",[{},{"TEMP":"old-temp"},{"TMP":"old-tmp"},{"TEMP":"old-temp","TMP":"old-tmp"}])
@pytest.mark.parametrize("failure",[None,"desktop","case","cache_close","evidence_write","release"])
def test_owned_native_temp_is_redirected_only_during_worker_and_always_restored(owned_worker,monkeypatch,initial,failure):
    state=owned_worker
    worker.os.environ.clear()
    worker.os.environ.update(initial)
    original=dict(worker.os.environ)
    core=sys.modules["ansys.aedt.core"]
    Desktop=core.Desktop
    seen=[]
    def constructor(**options):
        assert worker.os.environ["TEMP"]==worker.os.environ["TMP"]==str(state.root/"native-temp")
        seen.append(True)
        if failure=="desktop":raise RuntimeError("fake startup failed")
        app=Desktop(**options)
        if failure=="release":
            original_release=app.release_desktop
            def release(**kwargs):original_release(**kwargs);return False
            app.release_desktop=release
        return app
    monkeypatch.setattr(core,"Desktop",constructor)
    if failure=="case":monkeypatch.setattr(worker,"prepare_one",lambda *args,**kwargs:(_ for _ in ()).throw(RuntimeError("fake case failed")))
    if failure=="cache_close":state.fault["value"]="final_close"
    if failure=="evidence_write":state.fault["value"]="evidence_write"
    code=worker.run_snapshot(state.root)
    assert seen and (state.root/"native-temp").is_dir()
    assert worker.os.environ==original
    assert code==(0 if failure in {None,"evidence_write"} else 1)


@pytest.mark.parametrize("failure",["license_refresh","stage_evidence"])
def test_temp_restoration_also_covers_failures_before_desktop_assignment(owned_worker,monkeypatch,failure):
    state=owned_worker
    worker.os.environ.update(TEMP="original-temp",TMP="original-tmp")
    original=dict(worker.os.environ)
    if failure=="license_refresh":
        calls=[]
        def validate(*args,**kwargs):
            calls.append(True)
            if len(calls)==2:
                assert worker.os.environ["TEMP"]==worker.os.environ["TMP"]==str(state.root/"native-temp")
                raise RuntimeError("fake refreshed license admission failed")
        monkeypatch.setattr(batch_worker,"validate_license",validate)
    else:
        retain=batch_worker.atomic_yaml
        def failing(path,value):
            if value.get("stage")=="launch_new_owned_desktop":raise OSError("fake early evidence write failed")
            return retain(path,value)
        monkeypatch.setattr(batch_worker,"atomic_yaml",failing)
    assert worker.run_snapshot(state.root)==1
    assert worker.os.environ==original
    report=state.records[str(state.root/"prep-report.yaml")]
    assert report["cleanup"]["attempted"] is False and report["native_call_trace"]["analyze_calls"]==0
    assert not state.events


@pytest.mark.parametrize("gib",[48,96,128])
def test_optional_cache_constructor_admits_bounded_private_commitment_limits(environment,gib):
    cache=environment.make(max_committed_bytes=gib*1024**3)
    assert cache.evidence()["limits"]["max_native_private_committed_bytes"]==gib*1024**3


@pytest.mark.parametrize("limit",[None,True,float(96*1024**3),128*1024**3+1,129*1024**3])
def test_optional_cache_constructor_rejects_overlimit_or_wrong_type(environment,limit):
    with pytest.raises(RuntimeError,match="bounded positive"):
        environment.make(max_committed_bytes=limit)


@pytest.mark.parametrize("exhausted",[False,True])
def test_support_project_paths_are_numbered_inside_owned_root_without_overwrite(source_contracts,exhausted):
    state=source_contracts
    root=state.runtime.parent/"native-support"
    root.mkdir()
    for number in range(1,4 if exhausted else 2):
        (root/f"cache-{number:03d}.aedt").write_bytes(b"PRESERVE_EARLIER_SUPPORT_PROJECT")
    if exhausted:
        with pytest.raises(RuntimeError,match="roster exhausted"):
            worker.create_native_asset_cache(state.config,state.runtime,state.desktop,state.factory,state.backend,state.lease)
        assert state.calls==[]
    else:
        worker.create_native_asset_cache(state.config,state.runtime,state.desktop,state.factory,state.backend,state.lease)
        assert state.calls[0]==("bind",(state.factory,state.desktop,root/"cache-002.aedt","SourceGeometry"))
    assert (root/"cache-001.aedt").read_bytes()==b"PRESERVE_EARLIER_SUPPORT_PROJECT"
