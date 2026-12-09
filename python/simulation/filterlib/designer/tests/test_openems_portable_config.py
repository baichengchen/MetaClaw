"""Portable operator configuration only: every subprocess is replaced, no engine/SSH."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

from simulation.filterlib.designer import openems_adapter, openems_remote
from simulation.filterlib.designer import openems_worker
from simulation.filterlib.designer.contracts import FilterPhysicalDesign, Layer, Polygon, Port


@pytest.fixture
def owned_directory(tmp_path_factory):
    with tempfile.TemporaryDirectory(prefix="portable-config-", dir=tmp_path_factory.getbasetemp()) as directory:
        yield Path(directory)


def _unsolved_design():
    return FilterPhysicalDesign(
        topology="uniform_line", parameters={"length_m": .02}, parameter_bounds={},
        board_outline=((0., -.008), (.02, -.008), (.02, .008), (0., .008)),
        stackup=(Layer(id="substrate", z_bottom_m=0., z_top_m=.000762,
                       eps_r=3.66, tan_delta=.0037, kind="dielectric"),),
        conductors=(Polygon(id="trace", net="signal", role="feed", points=(
            (0., -.0008), (.02, -.0008), (.02, .0008), (0., .0008))),),
        ports=(Port(id="P1", z0_ohm=50., reference_plane_xy_m=(0., 0.), normal=(1., 0.), trace_width_m=.0016),
               Port(id="P2", z0_ohm=50., reference_plane_xy_m=(.02, 0.), normal=(-1., 0.), trace_width_m=.0016)),
        copper_thickness_m=35e-6, conductivity_s_per_m=5.8e7, substrate_id="ro4350b_0762",
    ).finalize()


def test_unconfigured_local_is_unavailable_without_probe_or_current_directory_fallback(monkeypatch, owned_directory):
    # These isolated environment edits simulate absence; the runner retains operator configuration.
    monkeypatch.delenv("OPENEMS_PYTHON", raising=False)
    monkeypatch.delenv("OPENEMS_INSTALL_PATH", raising=False)
    # Restore cwd before this test's TemporaryDirectory fixture removes its tree.
    with monkeypatch.context() as current_directory:
        current_directory.chdir(owned_directory)
        (owned_directory / "openEMS.exe").write_bytes(b"not an executable")
        monkeypatch.setattr(openems_adapter.subprocess, "run", lambda *a, **k: pytest.fail("Unconfigured local adapter attempted a subprocess"))
        result = openems_adapter.available()
        assert result["available"] is False and result["version"] is None
        assert result["python_path"] == result["runtime_path"] == ""
        assert len(result["reasons"]) == 2 and all("not configured" in reason for reason in result["reasons"])
        job = openems_adapter.build_job(_unsolved_design(), {"frequencies_hz": [1e9, 2e9]}, owned_directory / "unsolved")
        assert job["python_path"] == job["runtime_path"] == ""
        assert not (owned_directory / "unsolved").exists()


def test_declared_local_paths_control_the_exact_fake_probe_and_compile_metadata(monkeypatch, owned_directory):
    declared_python = owned_directory / "declared-python.exe"
    declared_python.write_bytes(b"fake interpreter, never executed")
    declared_runtime = owned_directory / "declared-runtime"
    declared_runtime.mkdir()
    (declared_runtime / "openEMS.exe").write_bytes(b"fake engine, never executed")
    calls = []
    def probe(command, **options):
        calls.append((command, options))
        assert command == [str(declared_python), str(openems_adapter.WORKER_SCRIPT), "--probe"]
        assert options["env"]["OPENEMS_INSTALL_PATH"] == str(declared_runtime)
        assert options["env"]["CSXCAD_INSTALL_PATH"] == str(declared_runtime)
        assert options["env"]["PATH"].split(openems_adapter.os.pathsep)[0] == str(declared_runtime)
        assert options["timeout"] == 15 and options["capture_output"] is True
        return SimpleNamespace(returncode=0, stdout=json.dumps({"available": True, "version": "fake-config-only"}), stderr="")
    monkeypatch.setattr(openems_adapter.subprocess, "run", probe)
    monkeypatch.setenv("OPENEMS_PYTHON", str(owned_directory / "undeclared-python.exe"))
    monkeypatch.setenv("OPENEMS_INSTALL_PATH", str(owned_directory / "undeclared-runtime"))
    explicit = openems_adapter.available(python_path=declared_python, runtime_path=declared_runtime)
    assert explicit["available"] is True and explicit["version"] == "fake-config-only"
    monkeypatch.setenv("OPENEMS_PYTHON", str(declared_python))
    monkeypatch.setenv("OPENEMS_INSTALL_PATH", str(declared_runtime))
    assert openems_adapter.available() == explicit
    job = openems_adapter.build_job(_unsolved_design(), {"frequencies_hz": [1e9, 2e9]}, owned_directory / "unsolved")
    assert job["python_path"] == str(declared_python) and job["runtime_path"] == str(declared_runtime)
    assert len(calls) == 2 and not (owned_directory / "unsolved").exists()


def test_missing_relative_or_nonfile_relay_helpers_refuse_before_subprocess(monkeypatch, owned_directory):
    monkeypatch.delenv("METACLAW_OPENEMS_RELAY_PYTHON", raising=False)
    monkeypatch.delenv("METACLAW_OPENEMS_RELAY_SCRIPT", raising=False)
    monkeypatch.setattr(openems_remote.subprocess, "run", lambda *a, **k: pytest.fail("Invalid relay configuration attempted a subprocess"))
    helper = owned_directory / "declared-helper.py"
    helper.write_text("# inert helper fixture", encoding="utf-8")
    for config in [openems_remote.RemoteConfig(),
                   openems_remote.RemoteConfig(helper_script=str(helper)),
                   openems_remote.RemoteConfig(helper_python="relative-python", helper_script=str(helper)),
                   openems_remote.RemoteConfig(helper_python=str(owned_directory), helper_script=str(helper)),
                   openems_remote.RemoteConfig(helper_python=str(helper), helper_script=str(owned_directory / "absent.py"))]:
        with pytest.raises(openems_remote.RemoteOpenEMSError, match="no connection started"):
            openems_remote.A6000Transport(config).sh("not dispatched", 5)


def test_explicit_and_environment_relay_configuration_dispatch_only_declared_fake_paths(monkeypatch, owned_directory):
    python = owned_directory / "declared-relay-python.exe"
    script = owned_directory / "declared-relay.py"
    python.write_bytes(b"inert interpreter fixture")
    script.write_text("# inert relay fixture", encoding="utf-8")
    calls = []
    def relay(command, **options):
        calls.append((command, options))
        assert command == [str(python), str(script), "sh", "fixture command, never sent", "5"]
        assert options == {"capture_output": True, "timeout": 155, "check": False}
        return SimpleNamespace(returncode=7)
    monkeypatch.setattr(openems_remote.subprocess, "run", relay)
    monkeypatch.setenv("METACLAW_OPENEMS_RELAY_PYTHON", str(owned_directory / "undeclared.exe"))
    monkeypatch.setenv("METACLAW_OPENEMS_RELAY_SCRIPT", str(owned_directory / "undeclared.py"))
    explicit = openems_remote.A6000Transport(openems_remote.RemoteConfig(helper_python=str(python), helper_script=str(script)))
    assert explicit.sh("fixture command, never sent", 5) == 7
    monkeypatch.setenv("METACLAW_OPENEMS_RELAY_PYTHON", str(python))
    monkeypatch.setenv("METACLAW_OPENEMS_RELAY_SCRIPT", str(script))
    environment = openems_remote.A6000Transport()
    assert environment.sh("fixture command, never sent", 5) == 7
    assert len(calls) == 2


def test_worker_missing_or_invalid_runtime_refuses_without_environment_mutation(monkeypatch, owned_directory):
    monkeypatch.delenv("OPENEMS_INSTALL_PATH", raising=False)
    before = dict(openems_worker.os.environ)
    invalid_file = owned_directory / "not-a-runtime"
    invalid_file.write_text("inert fixture", encoding="utf-8")
    for value in (None, "", owned_directory / "missing", invalid_file, owned_directory):
        with pytest.raises(ValueError, match="required"):
            openems_worker._setup_runtime_env(value)
        assert dict(openems_worker.os.environ) == before


def test_worker_uses_only_declared_runtime_without_importing_native_bindings(monkeypatch, owned_directory):
    runtime = owned_directory / "declared-worker-runtime"
    runtime.mkdir()
    (runtime / "openEMS.exe").write_bytes(b"inert executable fixture, never run")
    # Register all touched environment keys with the fixture before calling
    # the production setup, so its direct assignments are restored as well.
    with monkeypatch.context() as environment:
        for key in ("PATH", "OPENEMS_INSTALL_PATH", "CSXCAD_INSTALL_PATH"):
            environment.setenv(key, openems_worker.os.environ.get(key, ""))
        environment.setenv("OPENEMS_INSTALL_PATH", str(runtime))
        assert openems_worker._setup_runtime_env() == runtime.resolve()
        assert openems_worker.os.environ["CSXCAD_INSTALL_PATH"] == str(runtime)
        assert openems_worker.os.environ["PATH"].split(openems_worker.os.pathsep)[0] == str(runtime)
        assert openems_worker._setup_runtime_env(runtime) == runtime.resolve()
