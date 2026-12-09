"""Explicit same-worker native-cache admission/lifecycle controls; no AEDT launch."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import batch_worker, dataset_export, data_protocol
from simulation.adapters.hfss_construction import model_preparation as worker
from simulation.adapters.hfss_construction import model_preparation_asset_cache as cache_module
from simulation.adapters.hfss_construction import model_preparation_cli as cli
from simulation.adapters.hfss_construction import model_preparation_geometry as geometry
from simulation.adapters.hfss_construction import units
from simulation.test_hfss_model_preparation_import_diagnostic import support, staging_fixture
from simulation.test_hfss_model_preparation_transaction import model_transaction, FakeNativeWrapper


POLICY = {"mode": "native_pilot", "max_assets": 16, "max_native_objects": 128,
          "max_committed_bytes": 48*1024**3}


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_cache_is_explicit_and_keeps_original_canonical_and_physical_roster(support, enabled):
    compilation, modules, _, canonical_path = staging_fixture(support)
    original = canonical_path.read_bytes()
    root = support.root / "cache-stage"
    receipt = cli.stage_snapshot(compilation, root, module_directory=modules,
        helper_source='"""Inert active-adapter fixture."""\n', native_asset_cache=enabled)
    config = worker.validate_snapshot_config(root)
    assert config.get("native_asset_cache") == (POLICY if enabled else None)
    assert len(config["cases"]) == 1 and "DIAG_" not in config["cases"][0]["retained_project_path"]
    assert (root/"runtime"/config["cases"][0]["canonical_path"]).read_bytes() == original
    assert canonical_path.read_bytes() == original and receipt["native_launched"] is False
    assert (root/"runtime/hfss_construction/model_preparation_asset_cache.py").is_file()
    assert config["analyze_calls_required"] == 0 and config["solve_requested"] is False
    assert not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("selection", [None, 0, 1, "yes", {}])
def test_cli_rejects_non_boolean_cache_selection_before_creating_run(support, selection):
    compilation, modules, _, _ = staging_fixture(support)
    root = support.root/"bad-cache-stage"
    with pytest.raises(ValueError, match="explicit Boolean"):
        cli.stage_snapshot(compilation, root, module_directory=modules, helper_source="pass\n", native_asset_cache=selection)
    assert not root.exists()


def test_cli_refuses_cache_and_alternate_import_diagnostic_together(support):
    compilation, modules, descriptor, _ = staging_fixture(support)
    root = support.root/"mixed-stage"
    with pytest.raises(ValueError, match="another diagnostic"):
        cli.stage_snapshot(compilation, root, module_directory=modules, helper_source="pass\n",
                           native_asset_cache=True, native_diagnostic=descriptor)
    assert not root.exists()


@pytest.mark.parametrize("mutation", ["mode", "limit", "extra", "float_assets", "float_objects", "float_bytes", "mixed"])
def test_snapshot_rejects_cache_policy_drift_before_native_launch(support, mutation):
    compilation, modules, _, _ = staging_fixture(support)
    root = support.root/"policy-stage"
    cli.stage_snapshot(compilation, root, module_directory=modules, helper_source="pass\n", native_asset_cache=True)
    path = root/"runtime/prep-config.yaml"
    config = data_protocol.loads(path.read_bytes())
    if mutation == "mode": config["native_asset_cache"]["mode"] = "admitted"
    elif mutation == "limit": config["native_asset_cache"]["max_assets"] = 64
    elif mutation == "extra": config["native_asset_cache"]["skip_readback"] = True
    elif mutation.startswith("float_"):
        key = {"float_assets": "max_assets", "float_objects": "max_native_objects", "float_bytes": "max_committed_bytes"}[mutation]
        config["native_asset_cache"][key] = float(config["native_asset_cache"][key])
    else: config["native_diagnostic"] = {"kind": "faceted_step_source_probe"}
    path.write_text(data_protocol.dumps(config), encoding="utf-8")
    with pytest.raises(RuntimeError, match="asset-cache policy|mixed diagnostic"):
        worker.validate_snapshot_config(root)


@pytest.mark.parametrize("callback", [None, lambda *args: {"verified": True}])
@pytest.mark.parametrize("strategy", ["clipboard_clone", "native_duplicate_translate"])
def test_prepare_transaction_forwards_only_explicit_callback_and_keeps_fresh_final_readbacks(model_transaction,monkeypatch,callback,strategy):
    state, observed, reopened_options = model_transaction, [], []
    original = geometry.prepare_geometry
    original_readback = geometry.readback_geometry
    def prepare(*args, **kwargs):
        observed.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(geometry, "prepare_geometry", prepare)
    def readback(*args, **kwargs):
        reopened_options.append(kwargs)
        return original_readback(*args, **kwargs)
    monkeypatch.setattr(geometry, "readback_geometry", readback)
    report = worker.prepare_one(state.app, state.canonical, state.root/"model.aedt", desktop=state.desktop,
        hfss_factory=state.factory, backend=object(), asset_paths={"original": "staged"},
        delivery_path=state.root/"retained/model.aedt", native_importer=callback,component_probe_strategy=strategy)
    assert ("native_importer" in observed[0]) is (callback is not None)
    assert observed[0]["defer_connected_component_verification"] is True
    assert len(reopened_options) == 2
    assert all(options.get("verify_connected_components", True) is True for options in reopened_options)
    assert observed[0].get("component_probe_strategy","clipboard_clone") == strategy
    assert all(options.get("component_probe_strategy","clipboard_clone") == strategy for options in reopened_options)
    assert report["component_probe_strategy"] == strategy
    if callback is not None: assert observed[0]["native_importer"] is callback
    assert report["accepted"] is True and report["retained_native_reopen_verified"] is True
    assert sum(event[0] == "read_geometry" for event in state.events) == 2
    assert sum(event[0] == "read_em" for event in state.events) == 2


@pytest.fixture
def source_contracts(support, monkeypatch):
    runtime = support.root/"contract-runtime"
    runtime.mkdir()
    source = runtime/"source.stl"
    source.write_bytes(b"Bound source fixture")
    asset = {"path": "original.stl", "format": "stl", "source_bounds_mm": [[0,0,0],[1,1,1]],
             "expected_connected_solids": 1, "expected_volume_mm3": 0.5,
             "bounds_tolerance_mm": 1e-4, "volume_relative_tolerance": 1e-4,
             "material_role": "conductive_pla", "transform_matrix4x4": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}
    second = deepcopy(asset)
    second["material_role"] = "tpu"
    second["transform_matrix4x4"][0][3] = 15
    cases = [{"model_id": "DMP00", "geometry_assets": [asset]}, {"model_id": "DMP01", "geometry_assets": [second]}]
    config = {"native_asset_cache": deepcopy(POLICY), "asset_paths": {"original.stl": str(source)}, "cases": []}
    for index, case in enumerate(cases):
        relative = str(index)+".json"
        (runtime/relative).write_text(json.dumps(case), encoding="utf-8")
        config["cases"].append({"canonical_path": relative})
    calls, desktop, factory, backend, lease = [], object(), object(), object(), {"pid": 123}
    app = SimpleNamespace(modeler=SimpleNamespace(object_names=[]))
    def bind(*args):
        calls.append(("bind",args))
        return app
    def create(*args, **kwargs):
        calls.append(("cache", args, kwargs))
        return SimpleNamespace(kwargs=kwargs)
    monkeypatch.setattr(worker, "_new_bounded_hfss", bind)
    monkeypatch.setattr(units, "set_native_length_unit", lambda *args: calls.append(("units",args)))
    monkeypatch.setattr(cache_module, "NativeImportedAssetCache", create)
    return SimpleNamespace(runtime=runtime, source=source, cases=cases, config=config, calls=calls, app=app,
                           desktop=desktop, factory=factory, backend=backend, lease=lease)


def construct(state):
    return worker.create_native_asset_cache(state.config,state.runtime,state.desktop,state.factory,state.backend,state.lease)


def test_cache_support_uses_staged_source_contracts_and_allows_target_role_and_transform_variation(source_contracts):
    state = source_contracts
    original = deepcopy(state.config)
    result = construct(state)
    assert state.config == original
    assert state.calls[:2] == [("bind",(state.factory,state.desktop,state.runtime.parent/"native-support/cache-001.aedt","SourceGeometry")),
                              ("units",(state.app.modeler,"mm"))]
    assert result.kwargs["owned_session"] is state.lease and result.kwargs["backend"] is state.backend
    assert result.kwargs["asset_contracts"] == {str(state.source.resolve()): state.cases[0]["geometry_assets"][0]}
    assert result.kwargs["max_assets"] == 16 and result.kwargs["max_committed_bytes"] == 48*1024**3
    assert result.kwargs["defer_target_component_verification"] is True


def test_common_support_constructor_forwards_only_explicit_nondefault_probe_strategy(source_contracts):
    source_contracts.config["component_probe_strategy"]="native_duplicate_translate"
    result=construct(source_contracts)
    assert result.kwargs["component_probe_strategy"]=="native_duplicate_translate"


@pytest.mark.parametrize("invalid",[None,False,1,[],"unknown"])
def test_common_snapshot_refuses_unknown_probe_strategy_before_native_import(support,invalid):
    compilation,modules,_,_=staging_fixture(support)
    root=support.root/"bad-probe-strategy"
    cli.stage_snapshot(compilation,root,module_directory=modules,helper_source="pass\n")
    path=root/"runtime/prep-config.yaml"
    config=data_protocol.loads(path.read_bytes());config["component_probe_strategy"]=invalid
    path.write_text(data_protocol.dumps(config),encoding="utf-8")
    with pytest.raises(RuntimeError,match="component probe strategy"):
        worker.validate_snapshot_config(root)


@pytest.mark.parametrize("key,value", [("format","step"),("source_bounds_mm",[[0,0,0],[2,1,1]]),
    ("expected_connected_solids",2),("expected_volume_mm3",0.6),("bounds_tolerance_mm",1e-3),("volume_relative_tolerance",1e-3)])
def test_shared_source_geometry_conflicts_reject_before_creating_support(source_contracts,key,value):
    state = source_contracts
    state.cases[1]["geometry_assets"][0][key] = value
    (state.runtime/"1.json").write_text(json.dumps(state.cases[1]),encoding="utf-8")
    with pytest.raises(RuntimeError,match="conflicting geometry contracts"):
        construct(state)
    assert state.calls == []


def test_support_cache_refuses_nonempty_design_before_constructor(source_contracts):
    state = source_contracts
    state.app.modeler.object_names = ["Unrelated"]
    with pytest.raises(RuntimeError,match="support design is not empty"):
        construct(state)
    assert not any(call[0] == "cache" for call in state.calls)


@pytest.fixture
def owned_worker(monkeypatch):
    scratch = Path(__file__).parents[2]/"tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hfss-cache-owner-",dir=scratch) as folder:
        root, records, events, native, caches = Path(folder), {}, [], FakeNativeWrapper(), []
        runtime = root/"runtime"
        runtime.mkdir()
        (runtime/"helper.py").write_text("def require_windows_result_path_budget(*args): return {}\n",encoding="utf-8")
        cases = []
        for index in (1,2):
            relative = str(index)+".json"
            (runtime/relative).write_text(json.dumps({"model_id":"CASE"+str(index)}),encoding="utf-8")
            cases.append({"canonical_path":relative,"project_path":f"outputs/{index:03d}/model.aedt"})
        config = {"schema":"metaclaw.hfss_model_preparation_snapshot/1","asset_paths":{},
                  "cases":cases,"native_asset_cache":deepcopy(POLICY)}
        fault = {"value":None}
        manifest = {"files":{"hfss/runner.py":"existing-product-fixture"}}
        def retain(path,value):
            if fault["value"] == "evidence_write" and value.get("stage") == "close_support_asset_cache":
                events.append(("cache_evidence_write_failed",))
                raise OSError("fake support-cache evidence write failure")
            records[str(path)] = deepcopy(value)
        monkeypatch.setattr(batch_worker,"atomic_yaml",retain)
        monkeypatch.setattr(batch_worker,"contained",lambda base,relative,**kwargs:Path(base)/relative)
        monkeypatch.setattr(batch_worker,"no_reparse",lambda path:Path(path))
        monkeypatch.setattr(batch_worker,"read_data",lambda path:manifest if Path(path).name == "input-manifest.yaml" else {})
        monkeypatch.setattr(batch_worker,"sha",lambda path:"existing-product-fixture")
        monkeypatch.setattr(batch_worker,"validate_license",lambda *args,**kwargs:None)
        monkeypatch.setattr(dataset_export,"validate_license",lambda *args,**kwargs:None)
        monkeypatch.setattr(worker,"validate_snapshot_config",lambda path:config)
        monkeypatch.setattr(worker,"__file__",str(runtime/"hfss_construction/model_preparation.py"))
        monkeypatch.setattr(worker,"os",SimpleNamespace(name="nt",environ={},getpid=os.getpid))
        monkeypatch.setattr(worker,"sys",SimpleNamespace(version_info=(3,11,7)))
        monkeypatch.setattr(worker.importlib.metadata,"version",lambda name:{"pyaedt":"1.0.1","pythonnet":"3.1.0"}[name])
        class Process:
            pid = 101
            def create_time(self):return 34.
            def exe(self):return str(worker.AEDT_EXE)
            def parents(self):return [SimpleNamespace(pid=os.getpid())]
            def wait(self,timeout):events.append(("owned_exit",timeout))
        psutil = ModuleType("psutil")
        psutil.Process,psutil.pid_exists = lambda pid:Process(),lambda pid:False
        psutil.process_iter = lambda fields:pytest.fail("process_iter must not be used")
        from simulation.adapters.hfss_construction import process_scan
        monkeypatch.setattr(process_scan,"native_desktop_pids",lambda **kwargs:[])
        psutil.TimeoutExpired = type("TimeoutExpired",(Exception,),{})
        monkeypatch.setitem(sys.modules,"psutil",psutil)
        monkeypatch.setattr(batch_worker,"owned_process",lambda *args:Process())
        class Desktop:
            aedt_process_id,aedt_version_id,is_grpc_api = 101,"2024.2",True
            def __init__(self,**kwargs):self.port,self.odesktop,self.projects = kwargs["port"],self,[]
            def GetProjectList(self):return list(self.projects)
            def CloseProject(self,name):
                events.append(("close_project",name))
                self.projects.remove(name)
            def release_desktop(self,**kwargs):
                events.append(("desktop_release",))
                native.__Invoke__("QuitApplication",())
                self.projects.clear()
                return True
        settings = SimpleNamespace(**{key:False for key in ("use_grpc_api","grpc_secure_mode","grpc_local",
            "grpc_listen_all","enable_screen_logs","enable_error_handler","release_on_exception")})
        for name in ("ansys","ansys.aedt","ansys.aedt.core","ansys.aedt.core.generic","ansys.aedt.core.internal"):
            package = ModuleType(name)
            package.__path__ = []
            monkeypatch.setitem(sys.modules,name,package)
        core = sys.modules["ansys.aedt.core"]
        core.Desktop,core.Hfss = Desktop,object()
        settings_module = ModuleType("ansys.aedt.core.generic.settings")
        settings_module.settings = settings
        grpc_module = ModuleType("ansys.aedt.core.internal.grpc_plugin_dll_class")
        grpc_module.AedtObjWrapper = FakeNativeWrapper
        monkeypatch.setitem(sys.modules,settings_module.__name__,settings_module)
        monkeypatch.setitem(sys.modules,grpc_module.__name__,grpc_module)
        def bind(factory,desktop,project,design="Model"):
            events.append(("bind_target",project))
            desktop.projects.append(project)
            return SimpleNamespace(desktop=desktop,project=project)
        monkeypatch.setattr(worker,"_bind_hfss",bind)
        monkeypatch.setattr(worker,"_new_bounded_hfss",lambda factory,desktop,path,design="Model":bind(factory,desktop,str(path),design))
        class Cache:
            def __init__(self,desktop):
                self.desktop,self.index,self.closed = desktop,len(caches)+1,False
                desktop.projects.append("Support"+str(self.index))
                caches.append(self)
                events.append(("cache_created",self.index))
            def native_importer(self,*args):
                assert not self.closed
                events.append(("cached_import",self.index))
                native.__Invoke__("Paste",())
                return {"verified":True}
            def evidence(self):return {"support_only":True,"physical_condition_count":0,"closed":self.closed}
            def close(self):
                events.append(("cache_close",self.index))
                native.__Invoke__("AnalyzeAll" if fault["value"] == "cache_analyze" else "Delete",())
                if fault["value"] == "final_close":raise RuntimeError("fake cache close failed")
                self.closed = True
        monkeypatch.setattr(worker,"create_native_asset_cache",lambda config,runtime,desktop,*args:Cache(desktop))
        def prepare(app,canonical,target,**kwargs):
            events.append(("prepare",canonical["model_id"]))
            callback = kwargs.get("native_importer")
            if config.get("native_asset_cache"):
                assert callable(callback)
                callback(app,{},None,{})
            else:assert "native_importer" not in kwargs
            if fault["value"] == "first_case" and canonical["model_id"] == "CASE1":
                raise RuntimeError("fake target preparation failed")
            app.desktop.projects.remove(app.project)
            native.__Invoke__("SaveAs",())
            return {"accepted":True,"native_saved":True,"native_reopened":True,"analyze_calls":0,
                    "full_contract_verified":False,"preparation_scope":"geometry_and_em_definitions"}
        monkeypatch.setattr(worker,"prepare_one",prepare)
        yield SimpleNamespace(root=root,records=records,events=events,caches=caches,config=config,fault=fault,native=native)


@pytest.mark.parametrize("fault", [None,"first_case","evidence_write","final_close","cache_analyze","disabled"])
def test_same_worker_cache_lifecycle_preserves_guard_and_guarantees_cleanup(owned_worker,fault):
    state = owned_worker
    state.fault["value"] = fault
    if fault == "disabled":state.config.pop("native_asset_cache")
    original = FakeNativeWrapper.__Invoke__
    code = worker.run_snapshot(state.root)
    assert FakeNativeWrapper.__Invoke__ is original
    report = state.records[str(state.root/"prep-report.yaml")]
    assert report["cleanup"]["forced_termination"] is False
    assert report["cleanup"]["api_returned_true"] is True and report["cleanup"]["owned_process_exited"] is True
    assert report["native_call_trace"]["analyze_calls"] == 0
    assert not any(method.casefold().startswith("analyze") for method,args in state.native.forwarded)
    events = [event[0] for event in state.events]
    assert events.count("prepare") == 2 and events.count("desktop_release") == 1
    if fault == "disabled":
        assert state.caches == [] and "cached_import" not in events
    else:
        assert events.index("cache_close") < events.index("desktop_release")
        assert events.count("cache_created") == (2 if fault == "first_case" else 1)
        assert events.count("cache_close") == len(state.caches)
        assert events.count("cached_import") == 2
    if fault == "first_case":
        assert code == 1 and report["cases"][0]["accepted"] is False and report["cases"][1]["accepted"] is True
        assert events.index("cache_close") < events.index("close_project") < events.index("cache_created",1)
        assert all(cache.closed for cache in state.caches)
    elif fault == "evidence_write":
        assert code == 0 and all(cache.closed for cache in state.caches)
        assert "evidence write failure" in report["native_asset_cache_release_stage_evidence_error"]
        assert events.index("cache_evidence_write_failed") < events.index("cache_close")
    elif fault == "final_close":
        assert code == 1 and report["accepted"] is False and "fake cache close failed" in report["native_asset_cache_close_error"]
    elif fault == "cache_analyze":
        assert code == 1 and report["accepted"] is False
        assert report["native_call_trace"]["blocked_analysis_attempts"][0]["method"] == "AnalyzeAll"
    else:assert code == 0 and report["accepted"] is True
