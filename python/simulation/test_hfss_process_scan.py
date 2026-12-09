"""No-launch coverage of the bulk ansysedt process scan (ADP-009, 2026-12-03).

The live comparison is read-only: it lists processes and reads names; it never
starts, signals or opens native sessions.
"""
import os
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from simulation.adapters.hfss_construction import process_scan


def _forbidden(*args, **kwargs):
    pytest.fail("psutil.process_iter must not be used on the Toolhelp32 path")


def _fake_psutil(rows):
    processes = [SimpleNamespace(pid=pid, info={"name": name}) for pid, name in rows]

    def process_iter(attrs):
        assert attrs == ["name"]
        return list(processes)

    return SimpleNamespace(process_iter=process_iter)


def test_injected_enumerator_filters_ansysedt_case_insensitively():
    rows = [(1, "AnsysEdt.EXE"), (2, "python.exe"), (3, None), (4, "ansysedt.exe"), (4, "ansysedt.exe")]
    assert process_scan.native_desktop_pids(enumerator=lambda: rows) == [1, 4]


def test_windows_uses_one_toolhelp_snapshot_and_never_process_iter(monkeypatch):
    calls = []
    monkeypatch.setattr(process_scan, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(process_scan, "_toolhelp_snapshot",
                        lambda: calls.append("snapshot") or [(7, "ansysedt.exe"), (8, "explorer.exe")])
    assert process_scan.native_desktop_pids(psutil_module=SimpleNamespace(process_iter=_forbidden)) == [7]
    assert calls == ["snapshot"]


def test_toolhelp_failure_falls_back_to_psutil(monkeypatch):
    def failed():
        raise OSError(5, "denied")

    monkeypatch.setattr(process_scan, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(process_scan, "_toolhelp_snapshot", failed)
    fake = _fake_psutil([(11, "ansysedt.exe"), (12, "svchost.exe"), (13, None), (14, "ANSYSEDT.exe")])
    assert process_scan.native_desktop_pids(psutil_module=fake) == [11, 14]


def test_non_windows_uses_psutil(monkeypatch):
    monkeypatch.setattr(process_scan, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(process_scan, "_toolhelp_snapshot", lambda: pytest.fail("Toolhelp32 off Windows"))
    fake = _fake_psutil([(21, "ansysedt.exe"), (22, "bash")])
    assert process_scan.native_desktop_pids(psutil_module=fake) == [21]


@pytest.mark.skipif(os.name != "nt", reason="Toolhelp32 is Windows only")
def test_live_toolhelp_matches_psutil_read_only():
    rows = process_scan._toolhelp_snapshot()
    names = dict(rows)
    assert os.getpid() in names
    assert names[os.getpid()].casefold() == psutil.Process().name().casefold()
    live = set(psutil.pids())
    assert len(set(names) & live) >= 0.9 * len(live)
    for pid, name in names.items():
        if name.casefold() != process_scan.NATIVE_DESKTOP_NAME or not psutil.pid_exists(pid):
            continue
        try:
            assert psutil.Process(pid).name().casefold() == process_scan.NATIVE_DESKTOP_NAME
        except psutil.NoSuchProcess:
            continue


def test_scan_sites_use_shared_helper_not_process_iter():
    package = Path(process_scan.__file__).resolve().parent
    for name in ("model_preparation.py", "batch_worker.py", "warm_desktop.py", "brep_joint_run.py",
                 "floquet_batch.py"):
        text = (package / name).read_text(encoding="utf-8")
        assert "process_scan.native_desktop_pids(" in text, name
        assert "process_iter(" not in text, name
