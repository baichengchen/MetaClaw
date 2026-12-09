from metaclaw_core import yaml_io
from pathlib import Path
import sys

import pytest

from metaclaw_core.owned_process import popen as owned_popen
from metaclaw_solvers.nuhertz import NuhertzError, validate_spec
from metaclaw_solvers.nuhertz import service, worker
from metaclaw_solvers.nuhertz.native import synthesize


@pytest.fixture(autouse=True)
def work_root(monkeypatch, tmp_path):
    folder = tmp_path / "nuhertz"
    folder.mkdir()
    monkeypatch.setattr(service, "WORK_ROOT", folder)
    return folder


def test_busy_and_exception_release_service_lock(monkeypatch, lumped_spec):
    with service._job_lock():
        with pytest.raises(NuhertzError) as failure:
            service.design_filter(lumped_spec)
        assert failure.value.code == "busy"
        assert failure.value.http_status == 429
    monkeypatch.setattr(service, "discover_runtime", lambda kind: (_ for _ in ()).throw(NuhertzError("installation_unavailable", "absent", 503)))
    for _ in range(2):
        with pytest.raises(NuhertzError, match="absent"):
            service.design_filter(lumped_spec)
    assert not service._SERVICE_LOCK.locked()


def test_invalid_input_never_discovers_or_launches(monkeypatch, lumped_spec):
    monkeypatch.setattr(service, "discover_runtime", lambda _: pytest.fail("Must reject before discovery"))
    with pytest.raises(NuhertzError):
        service.design_filter(dict(lumped_spec, python_executable="untrusted.exe"))
    with pytest.raises(NuhertzError, match="only at odd orders"):
        service.design_filter(dict(lumped_spec, order=4))


def _helper(monkeypatch, code):
    processes = []

    def start(command, **kwargs):
        assert command[1:] == ["-E", "-s", "-u", "-m", "metaclaw_solvers.nuhertz.worker"]
        assert "PYTHONPATH" not in kwargs["env"]
        assert "PYTHONHOME" not in kwargs["env"]
        request = yaml_io.loads(kwargs["stdin"].read())
        kwargs["stdin"].seek(0)
        assert set(request) == {"schema", "spec", "aedt_version", "aedt_root"}
        assert request["schema"] == service.REQUEST_SCHEMA
        assert request["spec"]["design_kind"] in {"lumped", "distributed"}
        process = owned_popen([sys.executable, "-E", "-s", "-c", code], **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(service, "popen", start)
    return processes


def test_worker_success_uses_owned_process_and_cleans_files(monkeypatch, lumped_spec, runtime, vendor, work_root):
    api, _ = vendor
    result = synthesize(lumped_spec, runtime, api=api)
    processes = _helper(monkeypatch, "import sys; sys.stdout.write(" + repr(yaml_io.dumps(service._result_document(result))) + ")")
    monkeypatch.setattr(service, "discover_runtime", lambda _: runtime)
    actual = service.design_filter(lumped_spec)
    assert actual == result
    assert processes[0].returncode == 0
    assert list(work_root.iterdir()) == [work_root / "service.lock"]
    assert not service._SERVICE_LOCK.locked()


def test_timeout_stops_worker_and_releases_lock(monkeypatch, lumped_spec, runtime, work_root):
    processes = _helper(monkeypatch, "import time; time.sleep(20)")
    monkeypatch.setattr(service, "TIMEOUT_SECONDS", .15)
    monkeypatch.setattr(service, "discover_runtime", lambda _: runtime)
    with pytest.raises(NuhertzError) as error:
        service.design_filter(lumped_spec)
    assert error.value.code == "timeout"
    assert error.value.http_status == 504
    assert processes[0].returncode is not None
    assert not service._SERVICE_LOCK.locked()
    assert list(work_root.iterdir()) == [work_root / "service.lock"]


def test_output_limit_stops_worker_and_cleans_files(monkeypatch, lumped_spec, runtime, work_root):
    processes = _helper(monkeypatch, "import sys,time; sys.stdout.write('x'*10000); sys.stdout.flush(); time.sleep(20)")
    monkeypatch.setattr(service, "MAX_RESULT_BYTES", 1000)
    monkeypatch.setattr(service, "discover_runtime", lambda _: runtime)
    with pytest.raises(NuhertzError) as error:
        service.design_filter(lumped_spec)
    assert error.value.code == "output_limit"
    assert processes[0].returncode is not None
    assert list(work_root.iterdir()) == [work_root / "service.lock"]


@pytest.mark.parametrize("code, expected", [
    ("print('not yaml')", "native_failure"),
    ("import sys; sys.stdout.write(" + repr(yaml_io.dumps(service._result_document({"success": False, "error": {"code": "license_unavailable", "message": "License unavailable"}}))) + "); sys.exit(1)", "license_unavailable"),
    ("import sys; print('{}'); sys.exit(1)", "native_failure"),
])
def test_worker_failures_are_typed(monkeypatch, lumped_spec, runtime, code, expected):
    _helper(monkeypatch, code)
    monkeypatch.setattr(service, "discover_runtime", lambda _: runtime)
    with pytest.raises(NuhertzError) as failure:
        service.design_filter(lumped_spec)
    assert failure.value.code == expected
    assert not service._SERVICE_LOCK.locked()


def test_cross_process_lock_refuses_second_runtime(monkeypatch, work_root):
    # No Ansys executable runs: a plain helper attempts the same OS file lock.
    if sys.platform == "win32":
        code = "import msvcrt,sys; f=open(sys.argv[1],'r+b'); msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)"
    else:
        code = "import fcntl,sys; f=open(sys.argv[1],'r+b'); fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)"
    import subprocess
    with service._job_lock():
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        result = subprocess.run([sys.executable, "-c", code, str(work_root / "service.lock")],
                                capture_output=True, timeout=5, creationflags=flags)
        assert result.returncode != 0


@pytest.mark.parametrize("payload", [b"not-json", b'{"spec":NaN}', b'{"spec":{},"spec":{}}', b'{}', b'x' * 8193])
def test_private_worker_rejects_malformed_input_without_native_import(monkeypatch, payload):
    monkeypatch.setattr(worker, "synthesize", lambda *a: pytest.fail("No native import"))
    with pytest.raises(NuhertzError):
        worker._execute(payload)
