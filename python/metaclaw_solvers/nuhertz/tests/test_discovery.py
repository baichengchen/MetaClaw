import os
from pathlib import Path

import pytest

from metaclaw_solvers.nuhertz import NuhertzError
from metaclaw_solvers.nuhertz import discovery


def _installation(path):
    for relative in ("ansysedt.exe", "nuhertz/filter_solutions.exe", "nuhertz/FilterSolutionsAPI.dll"):
        file = path / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"Test installation marker; never executable")


@pytest.mark.skipif(os.name != "nt", reason="Windows discovery contract")
def test_version_gates_and_explicit_selection(monkeypatch, tmp_path):
    roots = {version: tmp_path / version for version in ("2024.2", "2025.1", "2025.2")}
    for root in roots.values():
        _installation(root)
    monkeypatch.setattr(discovery, "_python_runtime", lambda: (Path("python.exe"), "1.0.1", "test"))
    monkeypatch.setattr(discovery, "_aedt_candidates", lambda: [("2024.2", roots["2024.2"])])
    assert discovery.capability_status("lumped")["available"] is False
    assert discovery.capability_status("distributed")["available"] is False
    monkeypatch.setattr(discovery, "_aedt_candidates", lambda: [("2025.1", roots["2025.1"])])
    assert discovery.capability_status("lumped")["available"] is True
    assert discovery.capability_status("distributed")["available"] is False
    monkeypatch.setattr(discovery, "_aedt_candidates", lambda: [("2025.2", roots["2025.2"]), ("2025.1", roots["2025.1"])])
    result = discovery.capability_status("distributed")
    assert result["aedt_version"] == "2025.2"
    assert result["status"] == "discovered"
    assert result["license_checked"] is False
    assert result["solver_execution_verified"] is False


@pytest.mark.skipif(os.name != "nt", reason="Windows discovery contract")
def test_dll_absence_blocks_even_with_version_registration(monkeypatch, tmp_path):
    _installation(tmp_path)
    (tmp_path / "nuhertz/FilterSolutionsAPI.dll").unlink()
    monkeypatch.setattr(discovery, "_aedt_candidates", lambda: [("2025.2", tmp_path)])
    monkeypatch.setattr(discovery, "_python_runtime", lambda: pytest.fail("No interpreter checks before installation gate"))
    result = discovery.capability_status()
    assert result["code"] == "installation_unavailable"
    assert "FilterSolutionsAPI.dll" in result["reason"]


def test_invalid_managed_registration_never_falls_back(monkeypatch):
    from simulation import hfss_profile_discovery
    monkeypatch.setattr(hfss_profile_discovery, "discover_registered_hfss", lambda _: {"available": False, "error": "Invalid registration"})
    monkeypatch.setattr(discovery.importlib.metadata, "distribution", lambda _: pytest.fail("No fallback"))
    with pytest.raises(NuhertzError, match="Invalid registration"):
        discovery._python_runtime()


def test_legacy_registered_profile_requires_update(monkeypatch, tmp_path):
    from simulation import hfss_profile_discovery
    registered = {"available": True, "python_executable": str(tmp_path / "python.exe"),
                  "declared_versions": {"pyaedt": "1.0.1"}}
    monkeypatch.setattr(hfss_profile_discovery, "discover_registered_hfss", lambda _: registered)
    (tmp_path / "python311._pth").write_text("python311.zip\n.\n", encoding="utf-8")
    with pytest.raises(NuhertzError, match="older isolated HFSS Python profile"):
        discovery._python_runtime()
    (tmp_path / "python311._pth").write_text("python311.zip\n.\nLib/site-packages\n../../python\n", encoding="utf-8")
    assert discovery._python_runtime()[2] == "installer_registered_hfss_profile"


def test_readiness_does_not_import_vendor_or_start_a_process(monkeypatch):
    import builtins
    import subprocess
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "ansys" or name.startswith("ansys."):
            pytest.fail("Capability discovery must not import PyAEDT")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("Capability discovery must not launch"))
    result = discovery.capability_status()
    assert result["license_checked"] is False
    assert result["solver_execution_verified"] is False
    assert result["result_semantics_verified"] is False


def test_bad_design_kind_rejected():
    with pytest.raises(NuhertzError):
        discovery.capability_status("automatic")
