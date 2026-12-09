"""Fake-only coverage of the experimental v242 warm preparation route."""
import dataclasses
import json
import os
from pathlib import Path
import sys
import shutil
from types import ModuleType, SimpleNamespace

import psutil
import pytest

from simulation.adapters.hfss_construction import (
    batch_worker as worker, material_assignment, material_constitutive, material_identity,
    mesh_operations, planar_bridge, process_scan, setups, stl_recovery, warm_desktop as warm, workflow,
)


def _unexpected(*args, **kwargs):
    pytest.fail("Unexpected cold launch, licence validation, or global fault handler call")


@pytest.fixture
def worker_desktop(monkeypatch, tmp_path):
    calls, projects = [], {}
    pid = 9123
    executable = tmp_path / "fake-ansysedt.exe"
    manifest = tmp_path / "runtime/input-manifest.yaml"
    manifest.parent.mkdir()
    source = manifest.with_name("input.yaml")
    worker.atomic_yaml(manifest, {"preparation_only": True})
    worker.atomic_yaml(source, {"nodes": []})
    receipt = tmp_path / "host-license.yaml"
    worker.atomic_yaml(receipt, {"success": True})
    job = {"source_identity": "canonical-test", "input": source.name,
           "output": "outputs/0001/model.aedt", "sha256": "fixture"}
    config = {"root": tmp_path, "runtime": manifest.parent, "manifest_path": manifest,
              "manifest": {"preparation_only": True}, "paths": {}, "jobs": [job],
              "entrypoint_sha256": "fixture", "runtime_version": "2024.2", "native_validation_policy": None}

    def project(path):
        model = SimpleNamespace(path=path)
        model.GetName = lambda: model.path.stem
        model.GetPath = lambda: str(model.path.parent)
        projects[model.GetName()] = model
        return model

    def open_project(path):
        path = Path(path)
        calls.append(("open", path.stem))
        assert path.is_file() and path.stem not in projects
        return project(path)

    def close_project(name):
        calls.append(("close", name))
        projects.pop(name)

    def release_desktop(**kwargs):
        calls.append(("release", kwargs))
        return not projects

    desktop = SimpleNamespace(aedt_process_id=pid, aedt_version_id="2024.2", port=50001,
                              release_desktop=release_desktop,
                              odesktop=SimpleNamespace(OpenProject=open_project, CloseProject=close_project,
                                                       GetProjectList=lambda: list(projects)))

    def launch(**kwargs):
        assert kwargs["new_desktop"] and kwargs["machine"] == "127.0.0.1"
        calls.append(("launch", kwargs))
        desktop.port = kwargs["port"]
        return desktop

    def hfss_factory(**kwargs):
        assert kwargs["aedt_process_id"] == pid and kwargs["port"] == desktop.port
        assert not kwargs["new_desktop"] and not kwargs["close_on_exit"]
        model = project(Path(kwargs["project"]))
        calls.append(("bind", model.GetName()))

        def save_as(path):
            target = Path(path)
            calls.append(("save_as", target.stem))
            projects.pop(model.GetName())
            model.path = target
            projects[model.GetName()] = model
            target.write_text("synthetic native project", encoding="utf-8")
            return True

        return SimpleNamespace(desktop_class=desktop, oproject=model, save_project=save_as)

    def build(hfss, simir, source_dir, output, **kwargs):
        assert simir == {"nodes": []} and source_dir == source.parent
        calls.append(("build", hfss.oproject.GetName()))
        hfss.save_project(output)
        return {"geometry_readback": {}, "setups": [], "mesh_refinements": []}

    def readback(model):
        calls.append(("readback", model.GetName()))
        populated = model.GetName() == "model"
        return {"project_variables": {}, "designs": [
            {"name": "Model", "type": "HFSS", "solution_type": "HFSS Modal Network",
             "objects": {"solid": {}} if populated else {}, "variables": {}, "boundaries": [],
             "excitations": [], "setups": ["Setup"] if populated else []},
        ]}

    process = SimpleNamespace(pid=pid, exe=lambda: str(executable), create_time=lambda: 21.0,
                              parents=lambda: [SimpleNamespace(pid=os.getpid())],
                              net_connections=lambda **kwargs: [SimpleNamespace(status=psutil.CONN_LISTEN,
                                  laddr=SimpleNamespace(ip="127.0.0.1", port=desktop.port))])
    core = SimpleNamespace(Desktop=_unexpected, Hfss=hfss_factory)
    monkeypatch.setitem(sys.modules, "ansys.aedt.core", core)
    monkeypatch.setitem(sys.modules, "ansys.aedt.core.generic.settings", SimpleNamespace(settings=SimpleNamespace()))
    monkeypatch.setattr(psutil, "process_iter", _unexpected)
    monkeypatch.setattr(process_scan, "native_desktop_pids", lambda **kwargs: [])
    monkeypatch.setattr(psutil, "Process", lambda *args: process)
    monkeypatch.setattr(worker, "faulthandler", SimpleNamespace(
        enable=_unexpected, dump_traceback_later=_unexpected, cancel_dump_traceback_later=_unexpected))
    monkeypatch.setattr(worker, "AEDT_EXE", executable)
    monkeypatch.setattr(worker, "AEDT_SHA256", "fixture")
    monkeypatch.setattr(worker, "sha", lambda path: "fixture")
    monkeypatch.setattr(worker.importlib.metadata, "version", lambda name: "1.0.1")
    monkeypatch.setattr(worker, "validate_inputs", lambda root: config)
    monkeypatch.setattr(worker, "validate_warm_inputs", lambda root, identity: config)
    monkeypatch.setattr(worker, "verify_module_bindings", lambda config, **kwargs: None)
    monkeypatch.setattr(worker, "validate_license", _unexpected)
    monkeypatch.setattr(worker, "load_bound_helper", lambda config: SimpleNamespace(
        hfss_project_solution_type=lambda simir: "Modal"))
    monkeypatch.setattr(worker, "native_readback", readback)
    monkeypatch.setattr(workflow, "build_one", build)
    for module, method in ((mesh_operations, "verify_reopened_mesh"), (planar_bridge, "verify_reopened"),
                           (stl_recovery, "verify_reopened"), (material_assignment, "verify_reopened_assignments"),
                           (material_identity, "verify_reopened_identities"),
                           (material_constitutive, "verify_reopened_constitutive")):
        monkeypatch.setattr(module, method, lambda *args: {})
    for module, method in ((setups, "verify_saved_setups"), (mesh_operations, "verify_saved_mesh")):
        monkeypatch.setattr(module, method, lambda *args: {"sha256": "fixture"})
    lease = {"pid": pid, "creation_time": 21.0, "executable": str(executable), "port": desktop.port, "version": "2024.2"}
    helper = SimpleNamespace(hfss_project_solution_type=lambda simir: "Modal")
    identity = {"sha256": "c" * 64, "helper_sha256": "d" * 64}
    ctx = warm.WarmContext(desktop, lease, str(receipt), frozenset({warm.KEEPALIVE_PROJECT}), 1,
                           identity, helper, lambda: None)
    return SimpleNamespace(ctx=ctx, calls=calls, projects=projects, project=project, core=core, launch=launch,
                           identity=identity, helper=helper)


def test_warm_run_reuses_desktop_without_launch_or_release(worker_desktop, monkeypatch, tmp_path):
    fixture = worker_desktop
    fixture.project(tmp_path / f"{warm.KEEPALIVE_PROJECT}.aedt")
    # Decision 56: no snapshot validation, module re-binding or helper reload per export.
    for name in ("validate_inputs", "verify_module_bindings", "load_bound_helper"):
        monkeypatch.setattr(worker, name, _unexpected)
    report = worker.run(tmp_path, warm=fixture.ctx)
    assert report["status"] == "completed"
    assert report["warm_desktop"]["code_identity_sha256"] == "c" * 64
    assert report["release"] is False
    assert report["warm_desktop_retained"] is True and report["warm_projects_closed"] is True
    assert report["jobs"][0]["status"] == "built_saved_reopened"
    assert fixture.calls == [("bind", "seed"), ("readback", "seed"), ("build", "seed"),
                             ("save_as", "model"), ("close", "model"), ("open", "model"),
                             ("readback", "model"), ("close", "model")]
    assert set(fixture.projects) == fixture.ctx.keepalive_names


def test_warm_run_keeps_keepalive_project_on_failure_cleanup(worker_desktop, monkeypatch, tmp_path):
    fixture = worker_desktop
    fixture.project(tmp_path / f"{warm.KEEPALIVE_PROJECT}.aedt")

    def fail_build(*args, **kwargs):
        raise RuntimeError("fake build failure")

    monkeypatch.setattr(workflow, "build_one", fail_build)
    report = worker.run(tmp_path, warm=fixture.ctx)
    assert report["status"] == "completed_with_model_errors"
    assert report["jobs"][0]["error"] == "fake build failure"
    assert report["warm_projects_closed"] is True
    assert set(fixture.projects) == fixture.ctx.keepalive_names
    assert [event for event in fixture.calls if event[0] == "close"] == [("close", "seed")]


def test_warm_run_refuses_foreign_open_project(worker_desktop, tmp_path):
    worker_desktop.project(tmp_path / "foreign.aedt")
    report = worker.run(tmp_path, warm=worker_desktop.ctx)
    assert report["status"] == "stopped_after_error"
    assert report["error"] == "Warm Desktop has foreign open projects"
    assert not worker_desktop.calls


def test_warm_run_refuses_changed_host_code_before_native_calls(worker_desktop, tmp_path):
    def changed():
        raise RuntimeError("Warm host code changed since startup; restart the host")

    ctx = dataclasses.replace(worker_desktop.ctx, verify_code=changed)
    with pytest.raises(RuntimeError, match="changed since startup"):
        worker.run(tmp_path, warm=ctx)
    assert worker_desktop.calls == []


def test_warm_run_refuses_unaccepted_host_licence(worker_desktop, tmp_path):
    worker.atomic_yaml(Path(worker_desktop.ctx.license_receipt), {"success": False})
    with pytest.raises(RuntimeError, match="Warm host licence receipt is not accepted"):
        worker.run(tmp_path, warm=worker_desktop.ctx)
    assert not worker_desktop.calls


def test_cold_run_unchanged_by_warm_keyword(worker_desktop, monkeypatch, tmp_path):
    worker_desktop.core.Desktop = worker_desktop.launch
    monkeypatch.setattr(worker, "validate_warm_inputs", _unexpected)
    monkeypatch.setattr(worker, "validate_license", lambda config: None)
    monkeypatch.setattr(worker, "faulthandler", SimpleNamespace(
        enable=lambda: None, dump_traceback_later=lambda *args, **kwargs: None,
        cancel_dump_traceback_later=lambda: None))
    report = worker.run(tmp_path, warm=None)
    assert report["status"] == "completed" and report["release"] is True
    assert [event for event in worker_desktop.calls if event[0] == "release"] == [
        ("release", {"close_projects": True, "close_on_exit": True}),
    ]


@pytest.fixture
def fake_host(monkeypatch, tmp_path):
    host = tmp_path / "host"
    queue = host / "queue"
    queue.mkdir(parents=True)
    run_root = tmp_path / "run"
    run_root.mkdir()
    lease = {"pid": 9180, "creation_time": 21.0, "executable": str(tmp_path / "fake-ansysedt.exe"),
             "port": 50001, "version": "2024.2"}
    clock = SimpleNamespace(now=0.0)
    calls = []
    timers = []
    processes = {os.getpid(): SimpleNamespace(create_time=lambda: 10.0),
                 lease["pid"]: SimpleNamespace(create_time=lambda: 21.0, exe=lambda: lease["executable"])}

    def process(pid=None):
        pid = os.getpid() if pid is None else pid
        if pid not in processes:
            raise psutil.NoSuchProcess(pid)
        return processes[pid]

    def release(**kwargs):
        calls.append(("release", kwargs))
        del processes[lease["pid"]]
        return True

    def hfss_factory(**kwargs):
        calls.append(("keepalive", kwargs))
        return SimpleNamespace(desktop_class=desktop, oproject=SimpleNamespace(GetName=lambda: warm.KEEPALIVE_PROJECT))

    def timer_factory(seconds, callback):
        timer = SimpleNamespace(seconds=seconds, callback=callback, started=False, cancelled=False)
        timer.start = lambda: setattr(timer, "started", True)
        timer.cancel = lambda: setattr(timer, "cancelled", True)
        timers.append(timer)
        return timer

    desktop = SimpleNamespace(aedt_process_id=lease["pid"], port=lease["port"], release_desktop=release)
    config = {"manifest": {"preparation_only": True}, "runtime_version": "2024.2", "jobs": [{}], "paths": {}}
    helper = SimpleNamespace(__source_sha256__="d" * 64)
    identity = {"schema": warm.SCHEMA_CODE, "sha256": "c" * 64, "helper_sha256": "d" * 64, "files": {}}
    monkeypatch.setattr(psutil, "Process", process)
    monkeypatch.setattr(worker, "validate_inputs", _unexpected)
    monkeypatch.setattr(worker, "validate_warm_inputs", lambda root, identity: config)
    monkeypatch.setattr(warm, "_load_host_helper", lambda: helper)
    monkeypatch.setattr(warm, "host_code_identity", lambda **kwargs: identity)
    monkeypatch.setattr(warm, "verify_code_identity", lambda identity: identity["sha256"])

    def request(job_id="0001"):
        (queue / f"{job_id}.request.json").write_text(
            json.dumps({"run_root": str(run_root), "client_pid": os.getpid()}), encoding="utf-8")

    def success(root, context):
        assert root == run_root and context.lease == lease and context.desktop is desktop
        assert context.keepalive_names == frozenset({warm.KEEPALIVE_PROJECT}) and context.export_index == 1
        assert context.code_identity is identity and context.helper is helper
        calls.append(("job", root))
        return {"status": "completed"}

    def serve(run_job=success, **kwargs):
        return warm.serve(host, idle_seconds=1, license_runner=lambda path: worker.atomic_yaml(path, {"success": True}),
                          desktop_factory=lambda: (desktop, lease), hfss_factory=hfss_factory, run_job=run_job,
                          timer_factory=timer_factory, clock=lambda: clock.now,
                          sleep=lambda seconds: setattr(clock, "now", clock.now + seconds), **kwargs)

    def result(job_id="0001"):
        return json.loads((queue / f"{job_id}.result.json").read_text(encoding="utf-8"))

    return SimpleNamespace(host=host, queue=queue, run_root=run_root, lease=lease,
                           calls=calls, timers=timers, request=request, serve=serve, result=result)


def test_serve_processes_one_request_then_releases_on_idle(fake_host):
    fake_host.request()
    final = fake_host.serve()
    result = fake_host.result()
    assert result["schema"] == warm.SCHEMA_RESULT
    assert result["accepted"] is True and result["export_index"] == 1 and result["error"] is None
    assert final == worker.read_data(fake_host.host / "host.yaml")
    assert final["state"] == "released" and final["stop_reason"] == "idle_timeout" and final["jobs_done"] == 1
    assert final["licence_seat_released_by_process_exit"] is True
    assert [kind for kind, _ in fake_host.calls] == ["keepalive", "job", "release"]
    assert fake_host.timers[0].started and fake_host.timers[0].cancelled
    assert not (fake_host.host / "host.lock").exists()
    assert final["code_identity"] == {"schema": warm.SCHEMA_CODE, "sha256": "c" * 64,
                                      "helper_sha256": "d" * 64, "file_count": 0}
    assert result["code_identity_sha256"] == "c" * 64
    assert (fake_host.host / "code-identity.yaml").is_file()


def test_serve_stops_after_failed_job_and_marks_broken(fake_host):
    fake_host.request("0002")
    fake_host.request()

    def fail(root, context):
        raise RuntimeError("fake job failure")

    final = fake_host.serve(run_job=fail)
    assert final["state"] == "broken" and final["stop_reason"] == "job_failed" and final["jobs_done"] == 1
    result = fake_host.result()
    assert result["accepted"] is False and result["error"] == "fake job failure"
    assert (fake_host.queue / "0002.request.json").exists()
    assert [kind for kind, _ in fake_host.calls] == ["keepalive", "release"]
    assert not (fake_host.host / "host.lock").exists()


def test_serve_refuses_live_lock_and_replaces_stale_lock(fake_host):
    lock = fake_host.host / "host.lock"
    lock.write_text(json.dumps({"pid": os.getpid(), "creation_time": 10.0}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Another warm host owns this directory"):
        fake_host.serve()
    assert lock.exists() and not fake_host.calls
    lock.write_text(json.dumps({"pid": os.getpid(), "creation_time": 9.0}), encoding="utf-8")
    assert fake_host.serve()["state"] == "released"
    assert len(list(fake_host.host.glob("host.lock.stale-*"))) == 1
    assert not lock.exists()


def test_serve_refuses_job_bound_to_other_host_code(fake_host, monkeypatch):
    def other(root, identity):
        raise RuntimeError("Warm run is bound to different host code")

    monkeypatch.setattr(worker, "validate_warm_inputs", other)
    fake_host.request()
    final = fake_host.serve(run_job=_unexpected)
    assert final["state"] == "broken" and final["stop_reason"] == "job_failed"
    result = fake_host.result()
    assert result["accepted"] is False and result["error"] == "Warm run is bound to different host code"


def test_serve_refuses_job_after_host_code_changed(fake_host, monkeypatch):
    def changed(identity):
        raise RuntimeError("Warm host code changed since startup; restart the host")

    monkeypatch.setattr(warm, "verify_code_identity", changed)
    fake_host.request()
    final = fake_host.serve(run_job=_unexpected)
    assert final["state"] == "broken" and final["stop_reason"] == "job_failed"
    result = fake_host.result()
    assert result["accepted"] is False
    assert result["error"] == "Warm host code changed since startup; restart the host"


@pytest.mark.parametrize("invalid", ["released", "foreign_lease", "analyzed", "other_code"])
def test_run_staged_warm_rejects_released_or_foreign_lease(monkeypatch, tmp_path, invalid):
    job = {"source_identity": "canonical-test", "status": "built_saved_reopened",
           "report_path": "job-report.yaml", "output": "model.aedt"}
    config = {"jobs": [job], "manifest": {"preparation_only": True}, "runtime_version": "2024.2"}
    lease = {"pid": 9000, "creation_time": 21.0}
    worker.atomic_yaml(tmp_path / "package.yaml", {"preparation_only": True})
    worker.atomic_yaml(tmp_path / "job-report.yaml", dict(job, saved_project_closed=True,
                                                         fresh_native_open_returned_project=True))
    (tmp_path / "model.aedt").write_text("fake", encoding="utf-8")
    monkeypatch.setattr(worker, "validate_warm_inputs", lambda root, identity: config)
    monkeypatch.setattr(warm, "host_status", lambda host: {"lease": lease, "alive": True,
                                                           "code_identity": {"sha256": "c" * 64}})

    def submit(host, root, *, timeout_seconds):
        worker.atomic_yaml(root / "native-report.yaml", {
            "status": "completed", "phase": "finished", "release": invalid == "released",
            "warm_desktop_retained": True, "warm_projects_closed": True, "jobs": [job],
            "lease": dict(lease, pid=9001 if invalid == "foreign_lease" else lease["pid"]),
            "warm_desktop": {"code_identity_sha256": "e" * 64 if invalid == "other_code" else "c" * 64},
        })
        worker.atomic_yaml(root / "prepare-only-trace.yaml", {"schema": "metaclaw.hfss.prepare-only-trace/1",
            "accepted": True, "analyze_calls": 1 if invalid == "analyzed" else 0, "blocked_analysis_attempts": []})
        return {"accepted": True, "job_seconds": 1}

    monkeypatch.setattr(warm, "submit", submit)
    with pytest.raises(RuntimeError, match="zero-analysis evidence did not all pass"):
        warm.run_staged_warm(tmp_path, host_dir=tmp_path)


def test_submit_raises_when_host_absent_or_dead(fake_host):
    with pytest.raises(warm.WarmHostUnavailable):
        warm.submit(fake_host.host, fake_host.run_root, timeout_seconds=1)
    worker.atomic_yaml(fake_host.host / "host.yaml", {
        "state": "ready", "host_pid": os.getpid(), "host_creation_time": 9.0, "lease": fake_host.lease,
    })
    with pytest.raises(warm.WarmHostUnavailable):
        warm.submit(fake_host.host, fake_host.run_root, timeout_seconds=1)
    assert not list(fake_host.queue.iterdir())


def test_run_staged_warm_requires_host_code_identity(monkeypatch, tmp_path):
    monkeypatch.setattr(warm, "host_status", lambda host: {"lease": {}, "alive": True})
    monkeypatch.setattr(worker, "validate_warm_inputs", _unexpected)
    with pytest.raises(warm.WarmHostUnavailable, match="startup code identity"):
        warm.run_staged_warm(tmp_path, host_dir=tmp_path)


def _fake_package(tmp_path):
    package = tmp_path / "py" / "pkg"
    package.mkdir(parents=True)
    (package / "a.py").write_text("A = 1\n", encoding="utf-8")
    (package / "b.py").write_text("B = 2\n", encoding="utf-8")
    return package


def _identity(package, helper_sha256="d" * 64):
    return warm.host_code_identity(package_dir=package, python_root=package.parent,
                                   package_name="skl002_fake_pkg", core_files=(),
                                   helper=SimpleNamespace(__source_sha256__=helper_sha256))


def test_host_code_identity_detects_changed_new_and_foreign_modules(tmp_path, monkeypatch):
    package = _fake_package(tmp_path)
    identity = _identity(package)
    assert identity["package_files"] == ["pkg/a.py", "pkg/b.py"]
    assert warm.verify_code_identity(identity) == identity["sha256"]
    assert _identity(package, helper_sha256="f" * 64)["sha256"] != identity["sha256"]

    (package / "a.py").write_text("A = 10\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed since startup"):
        warm.verify_code_identity(identity)

    identity = _identity(package)
    (package / "c.py").write_text("C = 3\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed since startup"):
        warm.verify_code_identity(identity)

    identity = _identity(package)
    outside = tmp_path / "elsewhere.py"
    outside.write_text("X = 0\n", encoding="utf-8")
    foreign = ModuleType("skl002_fake_pkg.x")
    foreign.__file__ = str(outside)
    monkeypatch.setitem(sys.modules, "skl002_fake_pkg.x", foreign)
    with pytest.raises(RuntimeError, match="outside its startup code"):
        warm.verify_code_identity(identity)


def test_stage_warm_binds_inputs_without_code_snapshot(tmp_path):
    fixture = Path(__file__).resolve().parents[2] / "src/agents/ir/fixtures/object_patch.simir.json"
    source = tmp_path / "in" / "object_patch.simir.json"
    source.parent.mkdir()
    shutil.copyfile(fixture, source)
    identity = {"sha256": "c" * 64, "helper_sha256": "d" * 64}
    root = tmp_path / "run"
    package = warm.stage_warm(source, root, source_identity="canonical-test", code_identity=identity)
    runtime = root / "runtime"
    for absent in ("hfss_construction", "hfss", "metaclaw_core", "current-production-runner.py",
                   "input-manifest.yaml", "run_supervisor.py"):
        assert not (runtime / absent).exists(), absent
    manifest = worker.read_data(runtime / "warm-input-manifest.yaml")
    assert manifest["schema"] == worker.WARM_MANIFEST_SCHEMA and manifest["code_identity_sha256"] == "c" * 64
    assert manifest["files"] and all(key.endswith((".json", ".yaml")) for key in manifest["files"])
    assert package["per_export_snapshot_sealed"] is False and package["code_identity_sha256"] == "c" * 64
    config = worker.validate_warm_inputs(root, identity)
    assert config["jobs"][0]["source_identity"] == "canonical-test"
    assert config["entrypoint_sha256"] == "c" * 64 and config["runtime_version"] == "2024.2"
    with pytest.raises(RuntimeError, match="different host code"):
        worker.validate_warm_inputs(root, {"sha256": "e" * 64})
    staged = runtime / config["jobs"][0]["input"]
    with staged.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(RuntimeError, match="Bound runtime or input changed"):
        worker.validate_warm_inputs(root, identity)


def test_validate_warm_inputs_refuses_code_in_the_run(tmp_path):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    code = runtime / "hfss_construction"
    code.mkdir()
    (code / "batch_worker.py").write_text("x = 1\n", encoding="utf-8")
    worker.atomic_yaml(runtime / "warm-input-manifest.yaml", {
        "schema": worker.WARM_MANIFEST_SCHEMA, "encoding": worker.data_protocol.ENCODING, "preparation_only": True,
        "code_identity_sha256": "c" * 64, "files": {"hfss_construction/batch_worker.py": "0" * 64}})
    with pytest.raises(ValueError, match="carry no code snapshot"):
        worker.validate_warm_inputs(tmp_path, {"sha256": "c" * 64})


def test_export_package_warm_never_seals_a_snapshot(monkeypatch, tmp_path):
    from metaclaw_core.aedt_edit import document
    from simulation import canonical_project_pipeline
    from simulation.adapters.hfss_construction import project_preparation_cli

    monkeypatch.setattr(project_preparation_cli, "stage", _unexpected)
    monkeypatch.setattr(canonical_project_pipeline, "recompile", lambda package: {
        "simir": {"nodes": []}, "canonical": {"id": "m"}, "adapter_options": {}, "limitations": [],
        "generation": None})
    monkeypatch.setattr(warm, "host_status", lambda host: {
        "alive": True, "state": "ready", "code_identity": {"sha256": "c" * 64, "helper_sha256": "d" * 64}})
    staged = {}

    def stage(source, root, **kwargs):
        staged.update(kwargs, source=source, root=root)

    prepared = tmp_path / "p.aedt"

    def run_staged(root, **kwargs):
        prepared.write_bytes(b"x")
        return {"accepted": True, "status": "prepared_saved_reopened", "analyze_calls": 0, "native_reopened": True,
                "warm_desktop_retained": True, "project_path": str(prepared), "phases": {}}

    class Document:
        def __init__(self, payload):
            assert payload == b"x"

        def select(self, path):
            assert path == ("AnsoftProject", "HFSSModel")

    monkeypatch.setattr(warm, "stage_warm", stage)
    monkeypatch.setattr(warm, "run_staged_warm", run_staged)
    monkeypatch.setattr(document, "AedtDocument", Document)
    (tmp_path / "out").mkdir()
    target = tmp_path / "out" / "Patch.aedt"
    result = warm.export_package_warm({}, target, tmp_path / "r", host_dir=tmp_path / "h")
    assert staged["code_identity"]["sha256"] == "c" * 64
    assert result["code_identity_sha256"] == "c" * 64 and result["per_export_snapshot_sealed"] is False
    assert result["code_binding"] == "warm-host-startup"
    assert target.read_bytes() == b"x" and Path(result["receipt_path"]).is_file()


def test_export_package_warm_requires_a_ready_host_with_code_identity(monkeypatch, tmp_path):
    from simulation import canonical_project_pipeline

    monkeypatch.setattr(canonical_project_pipeline, "recompile", lambda package: {"simir": {"nodes": []}})
    monkeypatch.setattr(warm, "stage_warm", _unexpected)
    monkeypatch.setattr(warm, "host_status", lambda host: {"alive": True, "state": "ready"})
    (tmp_path / "out").mkdir()
    with pytest.raises(warm.WarmHostUnavailable, match="startup code identity"):
        warm.export_package_warm({}, tmp_path / "out" / "Patch.aedt", tmp_path / "r", host_dir=tmp_path / "h")
