"""Bound filesystem/process contracts; these tests never launch Desktop."""
from __future__ import annotations
import ast
from datetime import datetime, timedelta, timezone
from metaclaw_hfss.runtime import native_protocol as data_protocol
from pathlib import Path
import types

import pytest

from simulation.adapters.hfss_construction import batch_worker as worker
from simulation.adapters.hfss_construction import supervisor


@pytest.fixture
def staged(tmp_path):
    root = tmp_path / "run"
    runtime = root / "runtime"
    source = runtime / "inputs" / "001"
    source.mkdir(parents=True)
    (runtime / "entry.py").write_text("# Bound inert shim fixture\n", encoding="utf-8")
    (runtime / "current-production-runner.py").write_text("VALUE = 17\n", encoding="utf-8")
    (source / "part.stl").write_text("solid part\nendsolid part\n", encoding="ascii")
    simir = {"nodes": [{"id": "cad", "geometry": {"kind": "imported_asset", "asset": {"path": "part.stl", "format": "stl"}}}]}
    (source / "simir_input.yaml").write_text(data_protocol.dumps(simir), encoding="utf-8")
    jobs = [{"source_identity": "source-a", "input": "inputs/001/simir_input.yaml", "sha256": worker.sha(source / "simir_input.yaml"), "output": "outputs/0001/model.aedt"}]
    (runtime / "jobs.yaml").write_text(data_protocol.dumps(jobs), encoding="utf-8")
    manifest = {"schema":"metaclaw.hfss_bound_input_manifest/3.0", "encoding":data_protocol.ENCODING,"entrypoint": "entry.py", "files": {p.relative_to(runtime).as_posix(): worker.sha(p) for p in runtime.rglob("*") if p.is_file()}}
    (runtime / "input-manifest.yaml").write_text(data_protocol.dumps(manifest), encoding="utf-8")
    license_report = {"schema": "metaclaw.hfss_v242_powershell_license_gate/2.0", "encoding": data_protocol.ENCODING,
                      "success": True, "run_binding": {"run_id": root.name, "input_sha256": worker.sha(runtime / "input-manifest.yaml"),
                       "runner_sha256": manifest["files"]["entry.py"]}, "launch_before_utc": (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()}
    (root / "license.yaml").write_text(data_protocol.dumps(license_report), encoding="utf-8")
    return root


def rewrite_manifest(root, transform):
    runtime = root / "runtime"
    value = worker.read_data(runtime / "input-manifest.yaml")
    transform(value)
    (runtime / "input-manifest.yaml").write_text(data_protocol.dumps(value), encoding="utf-8")


def rewrite_jobs(root, transform):
    path = root / "runtime/jobs.yaml"
    value = worker.read_data(path)
    transform(value)
    path.write_text(data_protocol.dumps(value), encoding="utf-8")
    rewrite_manifest(root, lambda manifest: manifest["files"].update({"jobs.yaml": worker.sha(path)}))


def test_files_assets_and_license_bind_exact_entrypoint(staged):
    config = worker.validate_inputs(staged)
    assert worker.validate_license(config)["success"]
    assert config["entrypoint_sha256"] == worker.sha(staged / "runtime/entry.py")
    assert worker.read_bound_job(config, config["jobs"][0])[1]["nodes"][0]["id"] == "cad"
    assert worker.load_bound_helper(config).VALUE == 17


def test_preflight_progress_reports_verified_files_before_completed_source_jobs(staged):
    records = []
    config = worker.validate_inputs(staged, progress=lambda r: (records.append(r) or True))
    files = [r for r in records if r['stage'] == 'manifest_members']
    assert [r['member'] for r in files] == list(config['manifest']['files'])
    assert [r['completed'] for r in files] == list(range(1, len(files)+1))
    assert all(r['content_verified'] is True and r['native_launched'] is False for r in records)
    assert records[-1]['stage'] == 'source_jobs' and records[-1]['completed'] == records[-1]['total'] == 1


def test_unhashed_inventory_progress_never_claims_verified_content(staged):
    records = []
    worker.validate_inputs(staged, verify_files=False, progress=lambda r: (records.append(r) or True))
    assert records and all(r['content_verified'] is False for r in records)


def test_corrupt_member_is_not_reported_as_completed_progress(staged):
    manifest = worker.read_data(staged/'runtime/input-manifest.yaml')
    members = list(manifest['files'])
    (staged/'runtime'/members[1]).write_text('tampered')
    records = []
    with pytest.raises(RuntimeError, match='Bound runtime or input changed'):
        worker.validate_inputs(staged, progress=lambda r: (records.append(r) or True))
    assert [r['member'] for r in records] == members[:1]


def test_unacknowledged_preflight_progress_aborts_validation(staged):
    with pytest.raises(worker.EvidenceWriteError, match='not acknowledged'):
        worker.validate_inputs(staged, progress=lambda _: None)


@pytest.mark.parametrize("relative", ["../outside", "/absolute", "C:/outside", "outputs/../escape", "outputs\\bad", "outputs//bad", "outputs/file:stream"])
def test_containment_rejects_traversal_aliases_and_streams(staged, relative):
    with pytest.raises(ValueError):
        worker.contained(staged, relative, must_exist=False)


def test_manifest_mutation_and_unbound_asset_rejected(staged):
    asset = staged / "runtime/inputs/001/part.stl"
    config = worker.validate_inputs(staged)
    asset.write_text("changed", encoding="ascii")
    with pytest.raises(RuntimeError, match="Bound runtime or input changed"):
        worker.validate_inputs(staged)
    with pytest.raises(RuntimeError, match="CAD asset changed"):
        worker.read_bound_job(config, config["jobs"][0])
    rewrite_manifest(staged, lambda manifest: manifest["files"].pop("inputs/001/part.stl"))
    with pytest.raises(ValueError, match="bound input file roster"):
        worker.validate_inputs(staged)


@pytest.mark.parametrize("mutation", [
    lambda jobs: jobs[0].update(output="runtime/replaced.aedt"),
    lambda jobs: jobs.append(dict(jobs[0], source_identity="source-b")),
    lambda jobs: jobs[0].update(sha256="0" * 64),
    lambda jobs: jobs[0].update(input="../simir_input.yaml"),
])
def test_job_roster_cannot_escape_or_alias_outputs(staged, mutation):
    rewrite_jobs(staged, mutation)
    with pytest.raises(ValueError):
        worker.validate_inputs(staged)


def test_license_expiry_and_binding_rejected(staged):
    config = worker.validate_inputs(staged)
    with pytest.raises(RuntimeError, match="expired"):
        worker.validate_license(config, now=datetime.now(timezone.utc) + timedelta(days=1))
    evidence = worker.read_data(staged / "license.yaml")
    evidence["run_binding"]["runner_sha256"] = "0" * 64
    worker.atomic_yaml(staged / "license.yaml", evidence)
    with pytest.raises(RuntimeError, match="entrypoint binding"):
        worker.validate_license(config)


def test_atomic_yaml_retries_two_transient_replace_errors(tmp_path, monkeypatch):
    path = tmp_path / "report.yaml"
    path.write_text('{"old":true}', encoding="utf-8")
    actual = worker.os.replace
    calls = []
    def replace(source, target):
        calls.append((source, target))
        if len(calls) <= 2:
            assert worker.read_data(path) == {"old": True}
            raise PermissionError("transient reader contention")
        return actual(source, target)
    monkeypatch.setattr(worker.os, "replace", replace)
    digest = worker.atomic_yaml(path, {"complete": True})
    assert len(calls) == 3
    assert digest == worker.sha(path)
    assert worker.read_data(path) == {"complete": True}
    assert list(tmp_path.glob("*.writing")) == []


def test_atomic_yaml_exhaustion_preserves_prior_report(tmp_path, monkeypatch):
    path = tmp_path / "report.yaml"
    path.write_text('{"old":true}', encoding="utf-8")
    monkeypatch.setattr(worker.os, "replace", lambda *_: (_ for _ in ()).throw(PermissionError("busy")))
    with pytest.raises(worker.EvidenceWriteError, match="retain evidence"):
        worker.atomic_yaml(path, {"complete": True}, timeout=0)
    assert worker.read_data(path) == {"old": True}
    assert list(tmp_path.glob("*.writing")) == []


def test_compact_journal_retains_full_hash_bound_item_once(staged):
    config = worker.validate_inputs(staged)
    journal = worker.Journal(config)
    item = journal.begin(config["jobs"][0], 1)
    output_dir = staged / "outputs/0001"
    output_dir.mkdir(parents=True)
    item.update(build={"lowered_simir": {"large_source": "x" * 50000}}, reopened={"designs": []},
                status="built_saved_reopened", elapsed_seconds=1.5, performance_target_met_before_independent_audit=True)
    journal.stage("native_readback")
    assert (staged / "native-report.yaml").stat().st_size < 3000
    journal.finish()
    summary = worker.read_data(staged / "native-report.yaml")["jobs"][0]
    full = staged / summary["report_path"]
    assert worker.sha(full) == summary["report_sha256"]
    assert worker.read_data(full) == item
    assert "build" not in summary and "reopened" not in summary
    assert len(__import__("simulation.adapters.hfss_construction.recovery", fromlist=["_lines"])._lines(staged / "completion.yaml")) == 1
    assert journal.report["counts"]["completed"] == 1


def test_evidence_interruption_is_not_counted_as_model_failure(staged):
    config = worker.validate_inputs(staged)
    journal = worker.Journal(config)
    item = journal.begin(config["jobs"][0], 1)
    (staged / "outputs/0001").mkdir(parents=True)
    item.update(status="interrupted_evidence_error", elapsed_seconds=1.0, performance_target_met_before_independent_audit=False)
    journal.finish()
    assert journal.report["counts"]["failed"] == 0
    assert journal.report["counts"]["interrupted"] == 1


@pytest.mark.parametrize("exception_type", [worker.EvidenceWriteError, worker.StopRequested])
def test_workflow_wrapped_callback_errors_preserve_infrastructure_category(staged, exception_type):
    from simulation.adapters.hfss_construction.workflow import BuildFailure, build_one
    original = exception_type("callback interrupted")
    def progress(_):
        raise original
    with pytest.raises(BuildFailure) as caught:
        build_one(object(), {}, staged, staged / "model.aedt", progress=progress,
                  backend=types.SimpleNamespace(json_safe=lambda value: value))
    assert worker.infrastructure_error(caught.value) is original


def test_failed_full_item_write_marks_evidence_interrupted(staged, monkeypatch):
    config = worker.validate_inputs(staged)
    journal = worker.Journal(config)
    item = journal.begin(config["jobs"][0], 1)
    (staged / "outputs/0001").mkdir(parents=True)
    item.update(status="built_saved_reopened", elapsed_seconds=1.0, performance_target_met_before_independent_audit=True)
    monkeypatch.setattr(worker, "atomic_yaml", lambda *_: (_ for _ in ()).throw(worker.EvidenceWriteError("unavailable")))
    with pytest.raises(worker.EvidenceWriteError):
        journal.finish()
    assert journal.report["jobs"][-1]["status"] == "interrupted_evidence_error"
    assert journal.report["counts"]["failed"] == 0
    assert journal.report["counts"]["interrupted"] == 1
    assert journal.report["counts"]["pending"] == 0


def test_module_binding_rejects_unstaged_production_module(staged):
    with pytest.raises(RuntimeError, match="staged bound runtime"):
        worker.verify_module_bindings(worker.validate_inputs(staged))


def test_supervision_bound_scales_and_pid_reuse_never_matches():
    assert supervisor.supervision_limits(1289)["overall_timeout_seconds"] == 360 + 1289 * 180
    assert supervisor.supervision_limits(1289)["phase_timeout_seconds"] == 120
    process = types.SimpleNamespace(create_time=lambda: 99, exe=lambda: str(Path("worker.exe").resolve()))
    fake = types.SimpleNamespace(Process=lambda _: process)
    with pytest.raises(RuntimeError, match="PID was reused"):
        supervisor.matching_process(fake, {"pid": 1, "created": 98, "exe": process.exe()})


def test_preflight_supervisor_requires_the_explicit_frozen_marker_before_process_start(staged,monkeypatch):
    monkeypatch.setattr(worker,'verify_module_bindings',lambda _:None)
    def forbidden(*args,**kwargs):raise AssertionError('Refused preflight reached a process or license operation')
    monkeypatch.setattr(supervisor.subprocess,'Popen',forbidden)
    monkeypatch.setattr(supervisor,'validate_license',forbidden)
    with pytest.raises(ValueError,match='preflight-only snapshot'):
        supervisor.run_preflight(staged,expected_manifest_sha256=worker.sha(staged/'runtime/input-manifest.yaml'),nonce='c'*64)


def test_imported_source_has_no_top_level_native_or_process_start():
    for module in (worker, supervisor):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for statement in tree.body:
            if isinstance(statement, (ast.FunctionDef, ast.ClassDef)):
                continue
            for node in ast.walk(statement):
                if isinstance(node, ast.Call):
                    name = ast.unparse(node.func)
                    assert name not in {"run", "Desktop", "Hfss", "subprocess.Popen"}


@pytest.fixture
def bootstrapped_native(staged, monkeypatch):
    from simulation.adapters.hfss_construction import batch_bootstrap as bootstrap
    runtime = staged / 'runtime'
    for name in ('hfss/runner.py', 'run_supervisor.py', 'hfss_construction/supervisor.py',
                 'hfss_construction/batch_bootstrap.py'):
        path = runtime / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# inert fixture\n')
    manifest = {'schema':'metaclaw.hfss_bound_input_manifest/3.0','encoding':data_protocol.ENCODING, 'entrypoint':'hfss/runner.py',
                'import_root':'hfss', 'files':{p.relative_to(runtime).as_posix():worker.sha(p)
                for p in runtime.rglob('*') if p.is_file() and p.name != 'input-manifest.yaml'}}
    (runtime/'input-manifest.yaml').write_text(data_protocol.dumps(manifest))
    config = worker.validate_inputs(staged)
    identity = {'pid':9876, 'creation_time_ns':123456789000, 'executable':'fixture-python.exe'}
    monkeypatch.setattr(bootstrap, 'current_identity', lambda:dict(identity))
    monkeypatch.setattr(supervisor, '__file__', str(runtime/'hfss_construction/supervisor.py'))
    monkeypatch.setattr(bootstrap, '__file__', str(runtime/'hfss_construction/batch_bootstrap.py'))
    expected = worker.sha(config['manifest_path']); nonce='a'*64
    receipt={'schema':'metaclaw.hfss_bound_runtime_bootstrap/3.0','accepted':True,
             'run_id':staged.name,'role':'supervisor','nonce':nonce,'identity':dict(identity),
             'input_manifest_sha256':expected,'manifest':manifest,'verified_files':manifest['files'],
             'files_verified':len(manifest['files']),'verified_before_local_import':True,'native_launched':False,
             'snapshot_root':str(config['runtime']),'manifest_path':str(config['manifest_path'])}
    (staged/'supervisor-bootstrap.yaml').write_text(data_protocol.dumps(receipt))
    return config, expected, nonce


def test_native_v2_forwards_bound_manifest_and_nonce(bootstrapped_native):
    config, expected, nonce = bootstrapped_native
    args = supervisor.worker_arguments(config, expected_manifest_sha256=expected, nonce=nonce)
    assert args[1:]==[str(config['entrypoint']),str(config['root']),
                     '--manifest-sha256',expected,'--nonce',nonce]


@pytest.mark.parametrize('fault', ['wrong_process','wrong_nonce','wrong_role','missing_file',
                                 'preimport_false','accepted_number','outside_snapshot'])
def test_native_v2_refuses_unbound_bootstrap_without_launch(bootstrapped_native, monkeypatch, fault):
    config, expected, nonce = bootstrapped_native
    path=config['root']/'supervisor-bootstrap.yaml';receipt=worker.read_data(path)
    if fault=='wrong_process':receipt['identity']['creation_time_ns']+=1
    elif fault=='wrong_nonce':receipt['nonce']='b'*64
    elif fault=='wrong_role':receipt['role']='worker'
    elif fault=='missing_file':receipt['verified_files'].pop('hfss/runner.py')
    elif fault=='preimport_false':receipt['verified_before_local_import']=False
    elif fault=='accepted_number':receipt['accepted']=1
    elif fault=='outside_snapshot':receipt['snapshot_root']=str(config['runtime'].parent)
    path.write_text(data_protocol.dumps(receipt))
    def forbidden(*args, **kwargs):raise AssertionError('Invalid bootstrap reached license/process operation')
    monkeypatch.setattr(supervisor,'validate_license',forbidden)
    monkeypatch.setattr(supervisor.subprocess,'Popen',forbidden)
    with pytest.raises(ValueError,match='completed pre-import bootstrap'):
        supervisor.run(config['root'],expected_manifest_sha256=expected,nonce=nonce)


def test_native_v2_rejects_mutable_module_origin(bootstrapped_native, monkeypatch):
    config, expected, nonce = bootstrapped_native
    monkeypatch.setattr(supervisor,'__file__',str(config['root']/'outside.py'))
    with pytest.raises(ValueError,match='outside its bound runtime'):
        supervisor.worker_arguments(config,expected_manifest_sha256=expected,nonce=nonce)


def test_native_v2_has_no_root_only_fallback(bootstrapped_native):
    config, expected, nonce = bootstrapped_native
    with pytest.raises(ValueError,match='SHA-256 or nonce'):
        supervisor.worker_arguments(config)
    with pytest.raises(ValueError,match='dispatch binding'):
        supervisor.worker_arguments(config,expected_manifest_sha256='f'*64,nonce=nonce)


def test_original_snapshot_cannot_receive_new_launch_authority(staged):
    config = worker.validate_inputs(staged)
    config['manifest'].pop('schema')
    with pytest.raises(ValueError, match='Unsupported'):
        supervisor.worker_arguments(config)
    with pytest.raises(ValueError, match='Unsupported'):
        supervisor.worker_arguments(config, expected_manifest_sha256='f'*64, nonce='a'*64)
