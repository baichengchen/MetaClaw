"""Progress-file failure must not destroy native preparation work."""
import io
import json
import os
import subprocess
import sys

import pytest

from simulation.adapters.hfss_construction import preparation_state as state


def test_windows_reader_contention_retries_with_unique_temporary(tmp_path, monkeypatch):
    target = tmp_path / "STATE.json"
    target.write_text('{"old":true}')
    real_replace = state.os.replace
    attempts = []

    def replace(source, destination):
        attempts.append(source)
        if len(attempts) < 3:
            assert json.loads(target.read_text()) == {"old": True}
            raise PermissionError("held by reader")
        real_replace(source, destination)

    monkeypatch.setattr(state.os, "replace", replace)
    state.atomic_json(target, {"status": "running"})
    assert len(attempts) == 3
    assert attempts[0].name != "STATE.json.new"
    assert json.loads(target.read_text()) == {"status": "running"}
    assert list(tmp_path.glob("*.writing")) == []


def test_status_failure_keeps_other_destinations_and_owned_work_running(tmp_path, monkeypatch):
    blocked, archive = tmp_path / "blocked.json", tmp_path / "archive.json"
    journal = tmp_path / "progress-events.jsonl"
    real_replace = state.os.replace
    stderr = io.StringIO()

    def replace(source, destination):
        if destination == blocked:
            raise PermissionError("WinError 5")
        real_replace(source, destination)

    monkeypatch.setattr(state.os, "replace", replace)
    errors = state.publish_progress([blocked, archive], {"running_jobs": [1, 2]},
        fallback_path=journal, timeout=0, error_stream=stderr)
    assert len(errors) == 1
    assert json.loads(archive.read_text()) == {"running_jobs": [1, 2]}
    assert json.loads(journal.read_text())["state"] == {"running_jobs": [1, 2]}
    assert "continue_owned_execution" in stderr.getvalue()
    assert list(tmp_path.glob("*.writing")) == []


def test_archive_and_journal_outage_are_nonfatal(tmp_path):
    errors = state.publish_progress([tmp_path / "missing" / "STATE.json"], {"running": True},
        fallback_path=tmp_path / "missing" / "journal.jsonl", timeout=0, error_stream=io.StringIO())
    assert len(errors) == 2


def test_progress_failure_with_broken_error_stream_remains_nonfatal(tmp_path):
    class BrokenStream:
        def write(self, value):
            raise BrokenPipeError("progress log reader exited")

    errors = state.publish_progress([tmp_path / "missing" / "STATE.json"], {"running": True},
        fallback_path=tmp_path / "events.jsonl", timeout=0, error_stream=BrokenStream())
    assert len(errors) == 1
    assert json.loads((tmp_path / "events.jsonl").read_text())["state"] == {"running": True}


def test_progress_failure_with_closed_log_stream_remains_nonfatal(tmp_path):
    closed = io.StringIO()
    closed.close()
    errors = state.publish_progress([tmp_path / "missing" / "STATE.json"], {"running": True},
        fallback_path=tmp_path / "events.jsonl", timeout=0, error_stream=closed)
    assert len(errors) == 1


def test_invalid_state_is_not_disguised_as_a_filesystem_outage(tmp_path):
    with pytest.raises(ValueError):
        state.publish_progress([tmp_path / "STATE.json"], {"bad": float("nan")},
            fallback_path=tmp_path / "events.jsonl")


@pytest.mark.skipif(os.name != "nt", reason="Windows file-sharing regression")
def test_real_windows_deny_delete_reader_keeps_publication_nonfatal(tmp_path):
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    target, archive = tmp_path / "STATE.json", tmp_path / "archive.json"
    target.write_text('{"previous":true}')
    # A normal Windows reader can permit other reads/writes but deny deletion,
    # which makes os.replace fail with WinError5 despite a writable directory.
    handle = kernel.CreateFileW(str(target), 0x80000000, 3, None, 3, 0x80, None)
    assert handle != ctypes.c_void_p(-1).value
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
        creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        errors = state.publish_progress([target, archive], {"running_jobs": [child.pid]},
            fallback_path=tmp_path / "events.jsonl", timeout=0, error_stream=io.StringIO())
        assert len(errors) == 1
        assert any(code in errors[0]["error"] for code in ("WinError 5", "WinError 32"))
        assert child.poll() is None
        assert json.loads(target.read_text()) == {"previous": True}
        assert json.loads(archive.read_text()) == {"running_jobs": [child.pid]}
        assert json.loads((tmp_path / "events.jsonl").read_text())["state"]["running_jobs"] == [child.pid]
    finally:
        kernel.CloseHandle(handle)
        child.terminate()
        child.wait(10)
