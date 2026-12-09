"""Regression controls for the actual-image release gate's dumpbin contract."""
import importlib.util
from pathlib import Path

import pytest

module = Path(__file__).resolve().parents[1]/"check-windows-suite-loader.py"
spec = importlib.util.spec_from_file_location("windows_suite_loader", module)
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)


def test_normal_and_delay_load_imports_are_both_checked():
    output = """  Image has the following dependencies:

    KERNEL32.dll
    api-ms-win-core-synch-l1-2-0.dll

  Image has the following delay load dependencies:

    CRYPT32.DLL

  Summary

       40000 .text
"""
    assert loader.supported_imports("host.exe", output) == [
        "api-ms-win-core-synch-l1-2-0.dll", "crypt32.dll", "kernel32.dll"]
    for imported in ("libcrypto-3-x64.dll", "VCRUNTIME140.dll", "extra.module", "api-ms-win-private.dll"):
        with pytest.raises(ValueError, match=imported.lower()):
            loader.supported_imports("host.exe", output.replace("CRYPT32.DLL", imported))
    with pytest.raises(ValueError, match="no native dependencies"):
        loader.supported_imports("host.exe", "File Type: EXECUTABLE IMAGE")


def test_scratch_removal_waits_for_a_released_executable(tmp_path, monkeypatch):
    removed, real = [], loader.shutil.rmtree

    def busy_then_free(path):
        removed.append(path)
        if len(removed) < 3:
            raise PermissionError(5, "Access is denied", str(path))
        real(path)
    monkeypatch.setattr(loader.shutil, "rmtree", busy_then_free)
    with loader.loader_scratch(tmp_path, attempts=5, delay=0) as scratch:
        (scratch/"host.exe").write_bytes(b"MZ")
    assert len(removed) == 3 and not scratch.exists()


def test_scratch_that_stays_locked_fails_and_never_hides_the_check_failure(tmp_path, monkeypatch):
    def locked(path):
        raise PermissionError(5, "Access is denied", str(path))
    monkeypatch.setattr(loader.shutil, "rmtree", locked)
    with pytest.raises(PermissionError):
        with loader.loader_scratch(tmp_path, attempts=3, delay=0):
            pass
    with pytest.raises(PermissionError) as failure:
        with loader.loader_scratch(tmp_path, attempts=3, delay=0):
            raise ValueError("original check failure")
    assert isinstance(failure.value.__context__, ValueError) or "original check failure" in repr(failure.value.__context__)
