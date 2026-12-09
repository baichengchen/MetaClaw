"""Concurrent scheduling contracts using inert files and simulated processes."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import importlib
from metaclaw_hfss.runtime import native_protocol as protocol
from pathlib import Path
import sys

import pytest

from simulation.adapters.hfss_construction import parallel as p


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(protocol.dumps(value), encoding="utf-8")


def stage(root, identity):
    runtime = root / "runtime"
    runtime.mkdir(parents=True)
    (runtime/"hfss").mkdir()
    for name in ("hfss/runner.py", "run_supervisor.py", "current-production-runner.py"):
        (runtime / name).write_text("# inert bound fixture\n", encoding="utf-8")
    write(runtime / "inputs/001/simir_input.yaml", {"nodes": [], "fixture_identity": identity})
    job = {"source_identity": identity, "input": "inputs/001/simir_input.yaml",
           "sha256": p.sha(runtime / "inputs/001/simir_input.yaml"), "output": "outputs/001/model.aedt"}
    write(runtime / "jobs.yaml", [job])
    output = root / job["output"]
    deep = str(output.with_suffix(".aedtresults") / "Model.results" / "native-result.bin")
    write(runtime / "path-budget-report.yaml", {"schema": "metaclaw.hfss-worker-path-budgets/1",
        "helper_sha256": p.sha(runtime / "current-production-runner.py"), "jobs": [{"output": job["output"], "design_name": "Model",
        "path_budget": {"schema": "metaclaw.hfss_windows_result_path_gate/1.0", "accepted": True,
            "project_path": str(output), "design_name": "Model", "projected_deep_result_path": deep,
            "projected_deep_result_path_length": len(deep), "safe_result_path_limit": 240, "headroom": 240 - len(deep)}}]})
    seal(root)
    return root


def seal(root):
    runtime = root / "runtime"
    write(runtime / "input-manifest.yaml", {"schema":"metaclaw.hfss_bound_input_manifest/3.0", "encoding":protocol.ENCODING, "import_root":"hfss", "entrypoint": "hfss/runner.py", "supervisor_entrypoint": "run_supervisor.py",
        "files": {path.relative_to(runtime).as_posix(): p.sha(path) for path in runtime.rglob("*")
                  if path.is_file() and path.name != "input-manifest.yaml"}})


def finish(root, *, status="completed"):
    config = p.validate_inputs(root)
    job = config["jobs"][0]
    target = root / job["output"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("inert saved project fixture", encoding="ascii")
    item = {**job, "input_sha256": job["sha256"], "status": "built_saved_reopened", "output_sha256": p.sha(target),
            "saved_project_closed": True, "fresh_native_open_returned_project": True}
    report_path = "outputs/001/job-report.yaml"
    write(root / report_path, item)
    compact = {key: item[key] for key in ("source_identity", "input", "input_sha256", "status", "output", "output_sha256")}
    compact.update(report_path=report_path, report_sha256=p.sha(root / report_path))
    write(root / "native-report.yaml", {"status": status, "phase": "finished", "release": True,
        "input_sha256": p.sha(config["manifest_path"]), "jobs": [compact],
        "counts": {"completed": 1, "pending": 0, "failed": 0, "interrupted": 0}})
    write(root / "supervisor-report.yaml", {"status": "finished", "reason": None, "returncode": 0})


class FakeServices:
    def __init__(self, *, cpus=112, fail_gate=None, model_errors=None, crash_at=None):
        self.tick = 0
        self.cpus = cpus
        self.processes = {}
        self.spawns = []
        self.max_native = 0
        self.fail_gate = fail_gate
        self.model_errors = model_errors
        self.crash_at = crash_at

    def resources(self): return 600 * p.GIB, self.cpus

    def alive(self, identity):
        return bool(identity and self.processes.get(identity["pid"], {}).get("alive"))

    def spawn(self, args, root, stem):
        if stem == "parallel-license":
            assert not any(rec["alive"] and rec["stem"] == "parallel-license" for rec in self.processes.values())
            assert not any(rec["alive"] and rec["stem"] == "parallel-supervisor" and not rec.get("lease_written")
                           for rec in self.processes.values())
        pid = len(self.processes) + 1000
        identity = {"pid": pid, "created": float(pid), "exe": args[0]}
        self.processes[pid] = {"identity": identity, "root": root, "stem": stem, "born": self.tick, "alive": True}
        self.spawns.append((root.name, stem, self.tick))
        return identity

    def sleep(self):
        self.tick += 1
        if self.crash_at == self.tick:
            raise KeyboardInterrupt("simulated coordinator interruption")
        for rec in list(self.processes.values()):
            if not rec["alive"]: continue
            age, root = self.tick - rec["born"], rec["root"]
            if rec["stem"] == "parallel-license" and age >= 2:
                rec["alive"] = False
                config = p.validate_inputs(root)
                write(root / "license-gate.yaml", {"schema": "metaclaw.hfss_v242_powershell_license_gate/2.0",
                    "encoding": "metaclaw.hfss-native-yaml/3", "success": root.name != self.fail_gate, "run_binding": {
                    "run_id": root.name, "input_sha256": p.sha(config["manifest_path"]), "runner_sha256": config["entrypoint_sha256"]},
                    "launch_before_utc": (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()})
            elif rec["stem"] == "parallel-supervisor" and age >= 1 and not rec.get("lease_written"):
                native_pid = rec["identity"]["pid"] + 100000
                lease = {"pid": native_pid, "creation_time": float(native_pid), "executable": str(p.AEDT_EXE),
                         "runner_pid": rec["identity"]["pid"] + 200000, "runner_creation_time": 10.0, "port": native_pid}
                self.processes[native_pid] = {"identity": {}, "alive": True, "stem": "native", "root": root, "born": self.tick}
                rec.update(lease_written=True, native_pid=native_pid)
                write(root / "native-report.yaml", {"status": "running", "phase": "geometry", "lease": lease,
                      "counts": {"completed": 0, "pending": 1}})
                write(root / "supervisor-report.yaml", {"status": "running", "client_pid": lease["runner_pid"],
                      "client_creation_time": lease["runner_creation_time"]})
            elif rec["stem"] == "parallel-supervisor" and age >= 17:
                # validate_inputs expects outputs absent; finish writes once.
                finish(root, status="completed_with_model_errors" if root.name == self.model_errors else "completed")
                rec["alive"] = False
                self.processes[rec["native_pid"]]["alive"] = False
        self.max_native = max(self.max_native, sum(rec["alive"] and rec["stem"] == "native" for rec in self.processes.values()))
        assert self.tick < 500, "scheduler failed to finish bounded fake campaign"


def arguments(tmp_path, services):
    gate = tmp_path / "gates/gate.ps1"
    module = gate.parent / "lib/HfssV242LicenseGate.psm1"
    gate.parent.mkdir(exist_ok=True)
    gate.write_text("# inert", encoding="ascii")
    module.parent.mkdir(exist_ok=True)
    module.write_text("# inert module", encoding="ascii")
    return {"python_executable": sys.executable, "powershell_executable": sys.executable,
            "license_gate_path": gate, "license_gate_sha256": p.sha(gate), "license_module_sha256": p.sha(module),
            "launch_lock_path": tmp_path / "launch.lock", "_services": services}


def test_import_has_no_native_or_process_side_effects(monkeypatch):
    monkeypatch.setattr(p.subprocess, "Popen", lambda *a, **k: pytest.fail("process launch during import"))
    importlib.reload(p)


def test_v2_coordinator_persists_nonce_before_supervisor_dispatch(tmp_path):
    root=stage(tmp_path/'v2','source-v2');runtime=root/'runtime'
    (runtime/'hfss').mkdir(exist_ok=True);(runtime/'hfss/runner.py').write_text('# inert v2 fixture\n')
    manifest=p.read_data(runtime/'input-manifest.yaml')
    manifest.update(schema='metaclaw.hfss_bound_input_manifest/3.0',entrypoint='hfss/runner.py',import_root='hfss')
    manifest['files']['hfss/runner.py']=p.sha(runtime/'hfss/runner.py')
    write(runtime/'input-manifest.yaml',manifest)
    state_root=tmp_path/'state';calls=[]
    class Capture(FakeServices):
        def spawn(self,args,root,stem):
            if stem=='parallel-supervisor':
                row=p.read_data(state_root/'parallel-state.yaml')['workers'][0]
                assert row['status']=='dispatch_intent'
                assert len(row['bootstrap_nonce'])==64
                assert args[3:]==['--manifest-sha256',p.sha(runtime/'input-manifest.yaml'),
                                 '--nonce',row['bootstrap_nonce']]
                calls.append(args)
            return super().spawn(args,root,stem)
    fake=Capture()
    result=p.run(p.plan([root]),state_root,**arguments(tmp_path,fake))
    assert result['status']=='completed' and len(calls)==1


@pytest.mark.parametrize("workers,available,cpus,expected", [(4, 600, 112, 4), (4, 48, 112, 1), (4, 600, 4, 1), (4, 31, 112, 0)])
def test_resource_budget(workers, available, cpus, expected):
    assert p.resource_limit(workers, available * p.GIB, cpus)["resource_worker_limit"] == expected


def test_plan_rejects_duplicates_and_unbound_path_budgets(tmp_path):
    a = stage(tmp_path / "a", "same")
    b = stage(tmp_path / "b", "same")
    with pytest.raises(ValueError, match="source identity"):
        p.plan([a, b])
    report = p.read_data(a / "runtime/path-budget-report.yaml")
    report["jobs"][0]["path_budget"]["accepted"] = False
    write(a / "runtime/path-budget-report.yaml", report); seal(a)
    with pytest.raises(ValueError, match="path budget"):
        p.plan([a])


def test_prior_completion_order_does_not_change_reconstructed_plan(tmp_path):
    first = stage(tmp_path / "prior_a", "a")
    last = stage(tmp_path / "prior_z", "z")
    finish(first)
    finish(last)
    pending = stage(tmp_path / "pending", "new")
    planned = p.plan([pending], prior_run_roots=[last, first])
    rebuilt = p.plan([pending], prior_run_roots=planned["prior_run_roots"])
    assert planned == rebuilt == p.plan([pending], prior_run_roots=[first, last])
    assert len(planned["previous_native_completions"]) == 2
    assert not planned["workers"][0]["skip_completed"]


def test_prior_success_is_hash_bound_and_skipped(tmp_path):
    old = stage(tmp_path / "old", "same"); finish(old)
    new = stage(tmp_path / "new", "same")
    planned = p.plan([new], prior_run_roots=[old])
    assert planned["workers"][0]["skip_completed"] is True
    services = FakeServices()
    result = p.run(planned, tmp_path / "state", **arguments(tmp_path, services))
    assert result["counts"] == {"skipped_completed": 1} and services.spawns == []
    (old / "outputs/001/model.aedt").write_text("changed")
    with pytest.raises(ValueError, match="save/reopen"):
        p.successful_source_keys([old])


def test_forged_skip_flag_rejected_before_checkout(tmp_path):
    planned = p.plan([stage(tmp_path / "a", "a")]); planned["workers"][0]["skip_completed"] = True
    services = FakeServices()
    with pytest.raises(ValueError, match="prior-completion"):
        p.run(planned, tmp_path / "state", **arguments(tmp_path, services))
    assert services.spawns == []


def test_only_own_lease_and_own_lock_release(tmp_path):
    lock = p.FileLock(tmp_path / "launch.lock").acquire()
    lock.write({"run_root": "b"})
    assert p._release_admission(lock, {"run_root": "a"}) is lock
    assert lock.read() == {"run_root": "b"}
    assert p._release_admission(lock, {"run_root": "b"}) is None
    lease = {"pid": 1, "creation_time": 1.0, "executable": str(p.AEDT_EXE), "runner_pid": 2, "runner_creation_time": 2.0}
    fake = FakeServices()
    assert p._lease_identity({"lease": lease}, {}, fake) is None
    fake.processes[1] = {"alive": True}
    with pytest.raises(RuntimeError, match="supervisor"):
        p._lease_identity({"lease": lease}, {"client_pid": 77}, fake)


def test_four_workers_overlap_with_serial_admissions_and_durable_results(tmp_path):
    roots = [stage(tmp_path / f"q{i}", f"source-{i}") for i in range(6)]
    fake = FakeServices(model_errors="q2")
    result = p.run(p.plan(roots), tmp_path / "state", **arguments(tmp_path, fake))
    assert result["status"] == "completed_with_model_errors"
    assert result["counts"] == {"completed": 5, "completed_with_model_errors": 1}
    assert fake.max_native == 4
    assert len(result["concurrent_desktop_witness"]["leases"]) == 2
    assert len(fake.spawns) == 12
    lock = p.FileLock(tmp_path / "launch.lock").acquire()
    try:
        assert lock.read() == {}
    finally:
        lock.release()
    for row in result["workers"]:
        assert len(row["successful_source_keys"]) == 1


def test_aggregate_cpu_limit_and_gate_failure(tmp_path):
    roots = [stage(tmp_path / f"q{i}", f"source-{i}") for i in range(3)]
    fake = FakeServices(cpus=4, fail_gate="q1")
    result = p.run(p.plan(roots), tmp_path / "state", **arguments(tmp_path, fake))
    assert fake.max_native == 1
    assert result["status"] == "blocked_admission"
    assert result["counts"] == {"completed": 1, "admission_failed": 1, "pending": 1}


def test_resume_live_gate_reacquires_admission_and_does_not_duplicate(tmp_path):
    roots = [stage(tmp_path / f"q{i}", f"source-{i}") for i in range(2)]
    planned = p.plan(roots); fake = FakeServices(crash_at=1)
    args = arguments(tmp_path, fake)
    with pytest.raises(KeyboardInterrupt):
        p.run(planned, tmp_path / "state", **args)
    fake.crash_at = None
    result = p.run(planned, tmp_path / "state", resume=True, **args)
    assert result["status"] == "completed" and len(fake.spawns) == 4


def test_terminal_requires_release_and_preserves_model_error_label():
    terminal = {"status": "finished", "reason": None, "returncode": 0}
    native = {"status": "completed_with_model_errors", "phase": "finished", "release": True}
    assert p._terminal_status(native, terminal) == "completed_with_model_errors"
    native["release"] = False
    assert p._terminal_status(native, terminal) == "batch_failed"


def test_uncertain_supervisor_spawn_never_releases_or_retries(tmp_path):
    class Uncertain(FakeServices):
        def spawn(self, args, root, stem):
            if stem == "parallel-supervisor":
                raise OSError("started, but PID evidence unavailable")
            return super().spawn(args, root, stem)
    fake = Uncertain()
    result = p.run(p.plan([stage(tmp_path / "a", "a"), stage(tmp_path / "b", "b")]),
                   tmp_path / "state", **arguments(tmp_path, fake))
    assert result["status"] == "blocked_admission"
    assert result["counts"] == {"dispatch_uncertain": 1, "pending": 1}
    assert len(fake.spawns) == 1
    lock = p.FileLock(tmp_path / "launch.lock").acquire()
    try:
        assert lock.read()["run_root"] == str(tmp_path / "a")
    finally:
        lock.release()


def test_resume_refuses_changed_durable_launch_ownership(tmp_path):
    fake = FakeServices(crash_at=1)
    planned = p.plan([stage(tmp_path / "a", "a")])
    args = arguments(tmp_path, fake)
    with pytest.raises(KeyboardInterrupt):
        p.run(planned, tmp_path / "state", **args)
    lock = p.FileLock(tmp_path / "launch.lock").acquire()
    lock.write({"state_root": "another-campaign"}); lock.release()
    with pytest.raises(RuntimeError, match="Durable launch ownership"):
        p.run(planned, tmp_path / "state", resume=True, **args)
    assert len(fake.spawns) == 1


def test_lock_excludes_second_coordinator(tmp_path):
    first = p.FileLock(tmp_path / "lock").acquire()
    try:
        with pytest.raises(RuntimeError, match="Another coordinator"):
            p.FileLock(tmp_path / "lock").acquire()
    finally:
        first.release()


def test_pending_wait_uses_real_os_contention_and_clears_after_acquisition(tmp_path):
    first = p.FileLock(tmp_path / "launch.lock").acquire()
    first.write({"state_root": "other", "run_root": "other_worker"})
    row, state = {"run_root": "pending", "status": "pending"}, {}
    try:
        assert p._pending_startup_lock(tmp_path / "launch.lock", row, state, tmp_path) is None
        assert row["status"] == "pending" and "startup_lock_wait_started_utc" in row
        assert not state.get("admission_blocked")
        first.write({})
    finally:
        first.release()
    acquired = p._pending_startup_lock(tmp_path / "launch.lock", row, state, tmp_path)
    try:
        assert acquired.read() == {}
        assert "startup_lock_wait_started_utc" not in row
        assert "startup_lock_wait_completed_seconds" in row
    finally:
        acquired.release()


@pytest.mark.parametrize("marker", ["STOP", "PAUSE"])
def test_waiting_pending_dispatch_obeys_stop_and_pause_without_checkout(tmp_path, marker):
    lock = p.FileLock(tmp_path / "launch.lock").acquire()
    state_root = tmp_path / "state"
    class WaitThenStop(FakeServices):
        def sleep(self):
            self.tick += 1
            assert self.spawns == []
            assert p.read_data(state_root / "parallel-state.yaml")["workers"][0]["status"] == "pending"
            (state_root / marker).write_text("explicit fixture stop")
    fake = WaitThenStop()
    try:
        result = p.run(p.plan([stage(tmp_path / "a", "a")]), state_root, **arguments(tmp_path, fake))
    finally:
        lock.release()
    assert result["status"] == ("stopped" if marker == "STOP" else "paused")
    assert fake.spawns == []


def test_wait_timeout_remains_unattempted_and_blocks_further_checkout(tmp_path, monkeypatch):
    lock = p.FileLock(tmp_path / "launch.lock").acquire()
    real = p._pending_startup_lock
    def expired(path, row, state, state_root):
        row["startup_lock_wait_started_utc"] = (datetime.now(timezone.utc) - timedelta(seconds=181)).isoformat()
        return real(path, row, state, state_root)
    monkeypatch.setattr(p, "_pending_startup_lock", expired)
    fake = FakeServices()
    try:
        result = p.run(p.plan([stage(tmp_path / "a", "a")]), tmp_path / "state", **arguments(tmp_path, fake))
    finally:
        lock.release()
    assert result["status"] == "blocked_admission"
    assert result["workers"][0]["status"] == "pending"
    assert result["workers"][0]["startup_lock_wait_error"] == "startup_lock_wait_timeout_180_seconds"
    assert fake.spawns == []


@pytest.mark.parametrize("raw", [b' {"state_root":"crashed"}', b' {malformed'])
def test_unlocked_crash_record_or_malformed_record_is_not_waitable(tmp_path, raw):
    (tmp_path / "launch.lock").write_bytes(raw)
    fake = FakeServices()
    with pytest.raises((RuntimeError, ValueError)):
        p.run(p.plan([stage(tmp_path / "a", "a")]), tmp_path / "state", **arguments(tmp_path, fake))
    assert fake.spawns == []
    assert "startup_lock_wait_started_utc" not in p.read_data(tmp_path / "state/parallel-state.yaml")["workers"][0]


def test_file_open_error_is_not_misclassified_as_lock_contention(tmp_path, monkeypatch):
    original = Path.open
    target = tmp_path / "launch.lock"
    def denied(self, *args, **kwargs):
        if self == target:
            raise PermissionError("filesystem access denied")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", denied)
    with pytest.raises(PermissionError):
        p._pending_startup_lock(target, {"run_root": "a"}, {}, tmp_path)


def test_two_controllers_share_real_lock_without_duplicate_checkouts(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    barrier = threading.Barrier(2)
    guard = threading.Lock()
    all_services = []
    lock_path = tmp_path / "shared.lock"
    initial = p.FileLock(lock_path).acquire(); initial.release()
    class Concurrent(FakeServices):
        def spawn(self, args, root, stem):
            with guard:
                if stem == "parallel-license":
                    assert not any(rec["alive"] and rec["stem"] == "parallel-license"
                                   for service in all_services for rec in service.processes.values())
                    assert not any(rec["alive"] and rec["stem"] == "parallel-supervisor" and not rec.get("lease_written")
                                   for service in all_services for rec in service.processes.values())
                return super().spawn(args, root, stem)
        def sleep(self):
            with guard:
                super().sleep()
            time.sleep(.01)
    entries = []
    for index in range(2):
        root = tmp_path / f"c{index}"
        root.mkdir()
        service = Concurrent(); all_services.append(service)
        args = arguments(root, service); args["launch_lock_path"] = lock_path
        entries.append((p.plan([stage(root / "worker", f"source{index}")], max_workers=1), root / "state", args))
    def run(entry):
        barrier.wait(timeout=5)
        return p.run(entry[0], entry[1], **entry[2])
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, entries))
    assert all(result["status"] == "completed" for result in results)
    assert all(len(service.spawns) == 2 for service in all_services)
    assert any("startup_lock_wait_completed_seconds" in result["workers"][0] for result in results)


def test_active_worker_finishes_while_next_pending_worker_waits(tmp_path):
    lock_path = tmp_path / "launch.lock"
    state_root = tmp_path / "state"
    class Interleaved(FakeServices):
        def __init__(self):
            super().__init__()
            self.resource_calls = 0
            self.other_lock = None
            self.observed_completed_while_pending = False
        def resources(self):
            self.resource_calls += 1
            if self.resource_calls == 2:
                self.other_lock = p.FileLock(lock_path).acquire()
                self.other_lock.write({"state_root": "other", "run_root": "other_worker"})
            return super().resources()
        def sleep(self):
            super().sleep()
            if self.other_lock and self.tick >= 22:
                rows = p.read_data(state_root / "parallel-state.yaml")["workers"]
                self.observed_completed_while_pending = rows[0]["status"] == "completed" and rows[1]["status"] == "pending"
                self.other_lock.write({}); self.other_lock.release(); self.other_lock = None
    fake = Interleaved()
    try:
        result = p.run(p.plan([stage(tmp_path / "a", "a"), stage(tmp_path / "b", "b")]),
                       state_root, **arguments(tmp_path, fake))
    finally:
        if fake.other_lock:
            fake.other_lock.release()
    assert result["status"] == "completed"
    assert fake.observed_completed_while_pending
    assert len(fake.spawns) == 4


def test_other_os_lock_error_is_not_contention(tmp_path, monkeypatch):
    import errno
    if p.os.name == "nt":
        import msvcrt
        target, member = msvcrt, "locking"
    else:
        import fcntl
        target, member = fcntl, "flock"
    def invalid(*_):
        raise OSError(errno.EBADF, "invalid lock descriptor")
    monkeypatch.setattr(target, member, invalid)
    lock = p.FileLock(tmp_path / "lock")
    with pytest.raises(OSError) as caught:
        lock.acquire()
    assert caught.value.errno == errno.EBADF
    assert lock.stream is None
