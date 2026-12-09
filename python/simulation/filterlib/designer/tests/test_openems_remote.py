"""Remote runner contract checks with a fake transport; no native solver runs."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import pytest

from simulation.filterlib.designer import openems_adapter, openems_remote
from simulation.filterlib.designer.contracts import FilterPhysicalDesign, Layer, Polygon, Port


@pytest.fixture
def tmp_path(tmp_path_factory):
    """Clean only this test's owned generated tree, including fake run copies."""
    with tempfile.TemporaryDirectory(prefix="remote-", dir=tmp_path_factory.getbasetemp()) as directory:
        yield Path(directory)


@pytest.fixture
def relay_config(tmp_path):
    """Declare inert local helpers for mocked transport tests, never a workstation default."""
    helper = tmp_path / "declared-relay-fixture.py"
    helper.write_text("# Inert fixture: subprocess.run is replaced by each transport test.\n", encoding="utf-8")
    return openems_remote.RemoteConfig(helper_python=sys.executable, helper_script=str(helper))


def _job():
    width = .0016257
    design = FilterPhysicalDesign(
        topology="uniform_line", parameters={"length_m": .02}, parameter_bounds={},
        board_outline=((0., -.008), (.02, -.008), (.02, .008), (0., .008)),
        stackup=(Layer(id="substrate", z_bottom_m=0., z_top_m=.000762,
                       eps_r=3.66, tan_delta=.0037, kind="dielectric"),),
        conductors=(Polygon(id="trace", net="signal", role="feed", points=(
            (0., -width/2), (.02, -width/2), (.02, width/2), (0., width/2))),),
        ports=(Port(id="P1", z0_ohm=50., reference_plane_xy_m=(0., 0.), normal=(1., 0.), trace_width_m=width),
               Port(id="P2", z0_ohm=50., reference_plane_xy_m=(.02, 0.), normal=(-1., 0.), trace_width_m=width)),
        copper_thickness_m=35e-6, conductivity_s_per_m=5.8e7, substrate_id="ro4350b_0762",
    ).finalize()
    return openems_adapter.build_job(design, {"frequencies_hz": [1e9, 2e9], "threads": 8,
                                              "process_priority": "above_normal",
                                              "use_pec": True, "lossless": True})


def _result():
    return {
        "engine": "openEMS test-build", "engine_version": "test-build",
        "fidelity": "external_openems", "status": "completed",
        "frequencies_hz": [1e9, 2e9],
        "s_matrix": [[[[0., 0.], [1., 0.]], [[1., 0.], [0., 0.]]]] * 2,
        "reference_impedance_ohm": 50., "runtime_s": {"total_wall_s": 2.},
        "convergence": {"end_criteria_reached": False, "mesh_cells": 100},
        "warnings": ["synthetic transport fixture"], "artifacts": {"run_dir": "~/owned/run"},
        "reciprocity_observed": 0., "passivity_max_singular_value": 1.,
    }


def _explicit_grid():
    height = .000762
    z = [value*.001 for value in range(-14, 1)]
    z += [height+value*.001 for value in range(15)]
    return {"lines_m": {"x": [value*.001 for value in range(-23, 44)],
                        "y": [value*.001 for value in range(-22, 23)], "z": z},
            "launch_pml_extension_m": .008}


class FakeTransport:
    def __init__(self, *, result=None, exit_code=0, reservation_code=0,
                 missing_completion=False, launch_error=False, upload_error=False,
                 execution=None, marker=None, poll_codes=None):
        self.result = _result() if result is None else result
        self.exit_code = exit_code
        self.reservation_code = reservation_code
        self.missing_completion = missing_completion
        self.launch_error = launch_error
        self.upload_error = upload_error
        self.execution = {
            "threads": 12, "nice": 10, "wall_s": 2, "job_timeout_s": 2500,
            "native_timeout_s_per_excitation": 1200, "native_version": "test-build",
            "openems_binding_version": "test-binding", "csxcad_binding_version": "test-csx",
            "native_version_banner": "openEMS test-build synthetic version fixture",
        } if execution is None else execution
        self.marker = {"returncode": exit_code} if marker is None else marker
        self.poll_codes = iter([0] if poll_codes is None else poll_codes)
        self.shell = []
        self.uploads = {}
        self.downloads = []

    def sh(self, command, timeout_s):
        self.shell.append((command, timeout_s))
        if len(self.shell) == 1:
            return self.reservation_code
        if len(self.shell) == 2:
            if self.launch_error:
                raise ConnectionError("private transport details must not appear in receipt")
            return 0  # Detached shell launch is separate from native exit code.
        return next(self.poll_codes, 0)

    def put(self, local, remote):
        if self.upload_error:
            raise ConnectionError("private details")
        self.uploads[Path(remote).name] = Path(local).read_text(encoding="utf-8")

    def get(self, remote, local):
        name = Path(remote).name
        self.downloads.append(remote)
        if name == "completion.json":
            if self.missing_completion:
                raise FileNotFoundError(name)
            local.write_text(json.dumps(self.marker), encoding="utf-8")
        elif name == "result.json":
            local.write_text(json.dumps(self.result), encoding="utf-8")
        elif name == "execution.json":
            local.write_text(json.dumps(self.execution), encoding="utf-8")
        elif name == "job.json":
            local.write_text(self.uploads["job.json"], encoding="utf-8")
        else:
            local.write_text("synthetic worker log", encoding="utf-8")


def _run(tmp_path, transport, **updates):
    options = dict(run_id="fixture", output_dir=tmp_path / "run", threads=12,
                   timeout_s=2500, transport=transport)
    options.update(updates)
    return openems_remote.run_job(_job(), **options)


def test_success_preserves_raw_document_and_physics_with_explicit_bounded_launch(tmp_path):
    transport = FakeTransport()
    job = _job()
    original = deepcopy(job)
    result = openems_remote.run_job(job, run_id="through", output_dir=tmp_path / "run",
                                    threads=12, timeout_s=2500, transport=transport)
    assert result == transport.result
    assert job == original
    uploaded = json.loads(transport.uploads["job.json"])
    assert uploaded["design"] == json.loads(json.dumps(job["design"]))
    assert uploaded["settings"]["threads"] == 12
    assert uploaded["settings"]["process_priority"] == "normal"
    assert uploaded["settings"]["use_pec"] is True
    assert transport.uploads["openems_worker.py"] == openems_adapter.WORKER_SCRIPT.read_text(encoding="utf-8")
    bootstrap = transport.uploads["bootstrap.py"]
    compile(bootstrap, "bootstrap.py", "exec")
    assert "worker.run_solve(job)" in bootstrap
    assert "worker.main()" not in bootstrap
    assert "symlink_to(native)" in bootstrap
    command, timeout = transport.shell[1]
    assert "nohup bash run.sh" in command and "< /dev/null" in command
    assert "timeout --signal" not in command
    assert "|| exit 125" in command
    assert timeout == 45
    wrapper = transport.uploads["run.sh"]
    assert "timeout --signal=TERM --kill-after=10s 2500s nice -n 10" in wrapper
    assert "openems-env/bin/python" in wrapper and "OPENBLAS_NUM_THREADS=1" in wrapper
    assert "15s nice -n 10" in wrapper and "collect.py" in wrapper
    assert transport.shell[2][0].startswith("test -f ")
    assert transport.shell[2][1] == 45
    assert all("/share/" in path for path in transport.downloads)
    assert (tmp_path / "run/sim_p1/model.xml").is_file()
    assert (tmp_path / "run/sim_p2/openems.log").is_file()
    assert (tmp_path / "run/as_run_job.json").is_file()
    receipt = json.loads((tmp_path / "run/receipt.json").read_text())
    assert receipt["status"] == "completed"
    assert receipt["requested_worker_priority"] == "above_normal"
    assert receipt["automatic_retries"] == 0
    assert receipt["native_timeout_s_per_excitation"] == 1200
    assert receipt["design_revision"] == job["design"]["revision"]
    assert receipt["detached"] is True
    assert receipt["poll_count"] == 1


def test_evaluate_keeps_local_contract_and_never_awards_convergence(tmp_path):
    job = _job()
    evaluation = openems_remote.evaluate(
        job["design"], job["settings"], run_id="eval", output_dir=tmp_path / "run",
        threads=12, timeout_s=2500, transport=FakeTransport(),
    )
    assert evaluation.fidelity == "external_openems"
    assert evaluation.badge == "em_run"
    assert evaluation.qualifications == ()
    assert evaluation.design_revision == job["design"]["revision"]
    assert evaluation.convergence["end_criteria_reached"] is False
    assert evaluation.engine_version == "test-build"


def test_explicit_grid_is_validated_and_preserved_in_remote_job(tmp_path):
    transport = FakeTransport()
    job = _job()
    job["explicit_grid"] = _explicit_grid()
    original = deepcopy(job)
    openems_remote.run_job(job, run_id="fixed", output_dir=tmp_path / "run",
                           threads=12, timeout_s=2500, transport=transport)
    assert json.loads(transport.uploads["job.json"])["explicit_grid"] == original["explicit_grid"]
    assert job == original


def test_malformed_explicit_grid_is_rejected_before_transport(tmp_path):
    transport = FakeTransport()
    job = _job()
    job["explicit_grid"] = _explicit_grid()
    job["explicit_grid"]["lines_m"]["z"][8] = float("nan")
    with pytest.raises(openems_remote.ContractError):
        openems_remote.run_job(job, run_id="badgrid", output_dir=tmp_path / "run",
                               threads=12, timeout_s=2500, transport=transport)
    assert transport.shell == []


def test_detached_pending_polls_are_short_and_never_repeat_launch(tmp_path, monkeypatch):
    transport = FakeTransport(poll_codes=[1, 1, 0])
    sleeps = []
    monkeypatch.setattr(openems_remote.time, "sleep", sleeps.append)
    _run(tmp_path, transport)
    assert sleeps == [20, 20]
    assert len(transport.shell) == 5
    assert sum("nohup" in command for command, _ in transport.shell) == 1
    assert all(cap == 45 for _, cap in transport.shell)
    receipt = json.loads((tmp_path / "run/receipt.json").read_text())
    assert receipt["poll_count"] == 3


def test_expired_poll_window_is_uncertain_and_keeps_single_native_submission(tmp_path, monkeypatch):
    transport = FakeTransport(missing_completion=True, poll_codes=[1]*10)
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(openems_remote.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(openems_remote.time, "sleep", lambda seconds: setattr(clock, "now", clock.now+seconds))
    with pytest.raises(openems_remote.RemoteOpenEMSError) as caught:
        _run(tmp_path, transport, timeout_s=1, native_timeout_s=1)
    assert caught.value.uncertain
    assert sum("nohup" in command for command, _ in transport.shell) == 1
    receipt = json.loads((tmp_path / "run/receipt.json").read_text())
    assert receipt["poll_deadline_reached"] is True
    assert receipt["automatic_retries"] == 0


def test_poll_relay_failure_preserves_uncertainty_without_retry(tmp_path):
    transport = FakeTransport(missing_completion=True, poll_codes=[98])
    with pytest.raises(openems_remote.RemoteOpenEMSError) as caught:
        _run(tmp_path, transport)
    assert caught.value.uncertain
    assert len(transport.shell) == 3
    receipt = json.loads((tmp_path / "run/receipt.json").read_text())
    assert receipt["poll_returncode"] == 98


def test_local_reuse_refuses_before_transport(tmp_path):
    transport = FakeTransport()
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        _run(tmp_path, transport)
    assert transport.shell == []


def test_remote_reservation_refusal_never_uploads_or_launches(tmp_path):
    transport = FakeTransport(reservation_code=1)
    with pytest.raises(openems_remote.RemoteOpenEMSError, match="reservation") as caught:
        _run(tmp_path, transport)
    assert not caught.value.uncertain
    assert len(transport.shell) == 1
    assert transport.uploads == {}
    receipt = json.loads((tmp_path / "run/receipt.json").read_text())
    assert not receipt["submitted"]


def test_upload_failure_is_preserved_without_submission_or_private_diagnostics(tmp_path):
    transport = FakeTransport(upload_error=True)
    with pytest.raises(openems_remote.RemoteOpenEMSError) as caught:
        _run(tmp_path, transport)
    assert not caught.value.uncertain
    assert len(transport.shell) == 1
    receipt = (tmp_path / "run/receipt.json").read_text()
    assert "private details" not in receipt
    assert json.loads(receipt)["error_type"] == "ConnectionError"


@pytest.mark.parametrize("launch_error", [True, False])
def test_missing_completion_retains_uncertainty_even_if_result_exists(tmp_path, launch_error):
    transport = FakeTransport(missing_completion=True, launch_error=launch_error)
    with pytest.raises(openems_remote.RemoteOpenEMSError) as caught:
        _run(tmp_path, transport)
    assert caught.value.uncertain
    assert len(transport.shell) == 3
    assert len(transport.downloads) == 9
    assert all("/share/" in path for path in transport.downloads)
    assert (tmp_path / "run/result.json").is_file()
    receipt = (tmp_path / "run/receipt.json").read_text()
    assert "private transport" not in receipt
    assert json.loads(receipt)["status"] == "uncertain"


@pytest.mark.parametrize("exit_code", [1, 124, 137])
def test_confirmed_worker_failure_or_cap_retains_all_evidence_and_does_not_retry(tmp_path, exit_code):
    transport = FakeTransport(exit_code=exit_code)
    with pytest.raises(openems_remote.RemoteOpenEMSError, match="exit") as caught:
        _run(tmp_path, transport)
    assert not caught.value.uncertain
    assert len(transport.shell) == 3
    receipt = json.loads((tmp_path / "run/receipt.json").read_text())
    assert receipt["status"] == "failed"
    assert receipt["remote_returncode"] == exit_code
    assert (tmp_path / "run/worker.log").is_file()


@pytest.mark.parametrize("updates", [
    {"threads": 96}, {"threads": 12.0}, {"threads": True}, {"timeout_s": 0},
    {"timeout_s": 28801}, {"timeout_s": True}, {"run_id": "../other"},
    {"run_id": "command;else"},
    {"config": openems_remote.RemoteConfig(run_root="../outside")},
    {"config": openems_remote.RemoteConfig(environment="/absolute")},
    {"native_timeout_s": 0}, {"native_timeout_s": True}, {"native_timeout_s": 1200.0},
    {"native_timeout_s": 2501}, {"native_timeout_s": "1200"},
    {"timeout_s": 28800, "native_timeout_s": 7201},
])
def test_invalid_execution_inputs_refuse_before_any_transport(tmp_path, updates):
    transport = FakeTransport()
    with pytest.raises(ValueError):
        _run(tmp_path, transport, **updates)
    assert transport.shell == []


def test_wrong_result_grid_is_not_accepted(tmp_path):
    result = _result()
    result["frequencies_hz"] = [1e9, 3e9]
    with pytest.raises(openems_remote.RemoteOpenEMSError, match="frequency"):
        _run(tmp_path, FakeTransport(result=result))
    assert json.loads((tmp_path / "run/receipt.json").read_text())["status"] == "failed"


def test_explicit_native_cap_is_shipped_and_confirmed_without_changing_whole_job_cap(tmp_path):
    transport = FakeTransport()
    transport.execution.update(job_timeout_s=7300, native_timeout_s_per_excitation=3600)
    _run(tmp_path, transport, timeout_s=7300, native_timeout_s=3600)
    launch = json.loads(transport.uploads["launch.json"])
    assert launch["native_timeout_s"] == 3600
    assert launch["timeout_s"] == 7300
    assert "7300s nice -n 10" in transport.uploads["run.sh"]
    receipt = json.loads((tmp_path / "run/receipt.json").read_text())
    assert receipt["native_timeout_s_per_excitation"] == 3600
    assert receipt["timeout_s"] == 7300


def test_evaluate_forwards_selected_native_timeout_to_runner(tmp_path, monkeypatch):
    called = []
    def fake_run_job(job, **kwargs):
        called.append(kwargs)
        return _result()
    monkeypatch.setattr(openems_remote, "run_job", fake_run_job)
    job = _job()
    openems_remote.evaluate(job["design"], job["settings"], run_id="eval-long",
                            output_dir=tmp_path / "run", threads=12,
                            timeout_s=7300, native_timeout_s=3600)
    assert called[0]["native_timeout_s"] == 3600
    assert called[0]["timeout_s"] == 7300


def test_cli_forwards_explicit_native_timeout(tmp_path, monkeypatch):
    job = tmp_path / "job.json"
    job.write_text(json.dumps(_job()), encoding="utf-8")
    called = []
    monkeypatch.setattr(openems_remote, "run_job", lambda document, **kwargs: called.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["openems_remote", "--job", str(job), "--run-id", "cli-long",
                                     "--output-dir", str(tmp_path / "run"), "--threads", "12",
                                     "--timeout-s", "7300", "--native-timeout-s", "3600"])
    assert openems_remote.main() == 0
    assert called[0]["native_timeout_s"] == 3600


def test_completed_result_is_recovered_after_helper_channel_failure_without_resubmission(tmp_path):
    transport = FakeTransport(launch_error=True)
    assert _run(tmp_path, transport) == transport.result
    assert len(transport.shell) == 3
    receipt = json.loads((tmp_path / "run/receipt.json").read_text())
    assert receipt["status"] == "completed"
    assert receipt["helper_error_type"] == "ConnectionError"
    assert receipt["remote_returncode"] == 0


@pytest.mark.parametrize("change", [
    {"s_matrix": []}, {"s_matrix": [[[[float("nan"), 0.], [1., 0.]], [[1., 0.], [0., 0.]]]] * 2},
    {"fidelity": "circuit"}, {"reference_impedance_ohm": 75.},
    {"engine_version": "unknown"}, {"engine_version": "different-build"}, {"engine": ""},
])
def test_malformed_or_mismatched_result_is_retained_but_rejected(tmp_path, change):
    result = _result()
    result.update(change)
    with pytest.raises(openems_remote.RemoteOpenEMSError):
        _run(tmp_path, FakeTransport(result=result))
    assert (tmp_path / "run/result.json").is_file()


@pytest.mark.parametrize("marker", [{"returncode": False}, {"returncode": "0"}, {}, [0]])
def test_malformed_completion_marker_keeps_native_outcome_uncertain(tmp_path, marker):
    with pytest.raises(openems_remote.RemoteOpenEMSError) as caught:
        _run(tmp_path, FakeTransport(marker=marker))
    assert caught.value.uncertain
    assert json.loads((tmp_path / "run/receipt.json").read_text())["status"] == "uncertain"


@pytest.mark.parametrize("change", [
    {"threads": 8}, {"threads": True}, {"nice": 0}, {"nice": True},
    {"job_timeout_s": 28800}, {"native_timeout_s_per_excitation": 0},
    {"native_version": "unknown"}, {"openems_binding_version": ""}, {"csxcad_binding_version": "unknown"},
])
def test_execution_receipt_is_required_and_must_confirm_limits_and_identities(tmp_path, change):
    transport = FakeTransport()
    transport.execution.update(change)
    with pytest.raises(openems_remote.RemoteOpenEMSError):
        _run(tmp_path, transport)
    assert len(transport.shell) == 3
    assert (tmp_path / "run/result.json").is_file()


def test_collector_redacts_remote_home_before_transfer_and_preserves_originals(tmp_path, monkeypatch):
    home = tmp_path / "private-user-home"
    root = home / "metaclaw_runs/fil024/runs/L17/fixture"
    (root / "sim_p1").mkdir(parents=True)
    raw = json.dumps({"artifacts": {"run_dir": str(root)}})
    (root / "result.json").write_text(raw, encoding="utf-8")
    (root / "sim_p1/model.xml").write_text(str(home) + "/probe", encoding="utf-8")
    (root / "completion.json").write_text('{"returncode":0}', encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    exec(compile(openems_remote._COLLECTOR, "collect.py", "exec"), {"__file__": str(root / "collect.py")})
    assert (root / "result.json").read_text() == raw
    shared = (root / "share/result.json").read_text()
    assert "private-user-home" not in shared
    assert json.loads(shared)["artifacts"]["run_dir"].replace("\\", "/").startswith("~/metaclaw_runs/fil024")
    assert (root / "share/sim_p1/model.xml").read_text() == "~/probe"
    assert json.loads((root / "share/completion.json").read_text())["returncode"] == 0


@pytest.mark.parametrize("native_cap", [1200, 3600])
@pytest.mark.parametrize("version_text", ["openEMS 64bit -- version v0.37.0-rc1", "openEMS 0.37.0-rc1"])
def test_linux_bootstrap_executes_unchanged_worker_entry_with_actual_native_identity(tmp_path, monkeypatch, version_text, native_cap):
    home = tmp_path / "fake-home"
    root = home / "runs/fixture"
    root.mkdir(parents=True)
    native = home / "installation/bin/openEMS"
    native.parent.mkdir(parents=True)
    native.write_text("fake executable", encoding="utf-8")
    (root / "job.json").write_text(json.dumps(_job()), encoding="utf-8")
    config = {"installation": "installation", "timeout_s": 7300 if native_cap == 3600 else 2500}
    if native_cap != 1200:
        config["native_timeout_s"] = native_cap
    (root / "launch.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "fixture-result.json").write_text(json.dumps(_result()), encoding="utf-8")
    (root / "openems_worker.py").write_text(
        "from pathlib import Path\nimport json\nimport subprocess\n"
        "def run_solve(job):\n"
        "    assert Path(job['run_dir']).is_absolute()\n"
        "    assert (Path(job['runtime_path']) / 'openEMS.exe').exists()\n"
        "    subprocess.run(['native-fixture'], check=True, timeout=1200, stderr=subprocess.STDOUT)\n"
        "    return json.loads((Path(__file__).parent / 'fixture-result.json').read_text())\n",
        encoding="utf-8",
    )
    for name, version in (("openEMS", "0.37.0rc1"), ("CSXCAD", "0.7.0rc1")):
        module = ModuleType(name)
        module.__version__ = version
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(Path, "symlink_to", lambda self, target: self.write_text(str(target)))
    monkeypatch.setattr(os, "getpriority", lambda *args: 10, raising=False)
    monkeypatch.setattr(os, "PRIO_PROCESS", 0, raising=False)
    monkeypatch.setattr(os, "access", lambda *args: True)
    calls = []
    def native_banner(command, **kwargs):
        calls.append((command, kwargs))
        # RC1's no-argument usage path prints the identity and exits 255.
        return SimpleNamespace(stdout=version_text, stderr="", returncode=255 if command == [str(native)] else 0)
    monkeypatch.setattr(subprocess, "run", native_banner)
    with pytest.raises(SystemExit) as caught:
        exec(compile(openems_remote._BOOTSTRAP, "bootstrap.py", "exec"), {"__file__": str(root / "bootstrap.py")})
    assert caught.value.code == 0
    receipt = json.loads((root / "execution.json").read_text())
    assert receipt["native_version"] == "0.37.0-rc1"
    assert receipt["native_version_probe_returncode"] == 255
    assert receipt["openems_binding_version"] == "0.37.0rc1"
    assert receipt["csxcad_binding_version"] == "0.7.0rc1"
    assert receipt["native_timeout_s_per_excitation"] == native_cap
    assert len(calls) == 2
    assert calls[0][0] == [str(native)]
    assert calls[0][1]["timeout"] == 10
    assert calls[1][0] == ["native-fixture"]
    assert calls[1][1]["timeout"] == native_cap
    assert calls[1][1]["stderr"] == subprocess.STDOUT
    assert subprocess.run is native_banner
    assert json.loads((root / "result.json").read_text())["engine_version"] == "0.37.0-rc1"


def test_helper_uses_existing_cli_and_redacts_captured_connection_diagnostics(monkeypatch, tmp_path, relay_config):
    calls = []
    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=1, stdout=b"private connection details", stderr=b"private key detail")
    monkeypatch.setattr(openems_remote.subprocess, "run", fake_run)
    monkeypatch.setattr(openems_remote, "RELAY_LOCAL_ROOT", tmp_path)
    transport = openems_remote.A6000Transport(relay_config)
    with pytest.raises(openems_remote.RemoteOpenEMSError, match="upload") as caught:
        transport.put(tmp_path / "input", "metaclaw_runs/fil024/input")
    assert "private" not in str(caught.value)
    assert calls[0][0][2] == "put"
    assert calls[0][0][:2] == [relay_config.helper_python, relay_config.helper_script]
    assert calls[0][1]["capture_output"] is True


def test_helper_timeout_is_reported_without_retry_or_raw_command(monkeypatch, relay_config):
    calls = []
    def fake_run(args, **kwargs):
        calls.append(args)
        raise subprocess.TimeoutExpired(args, 5, stderr=b"private server detail")
    monkeypatch.setattr(openems_remote.subprocess, "run", fake_run)
    with pytest.raises(openems_remote.RemoteOpenEMSError) as caught:
        openems_remote.A6000Transport(relay_config).sh("private command", 5)
    assert caught.value.uncertain
    assert "private" not in str(caught.value)
    assert len(calls) == 1


@pytest.mark.parametrize("operation", ["put", "get"])
def test_relay_transfer_rejects_local_paths_outside_shared_experiment_root(monkeypatch, tmp_path, operation, relay_config):
    monkeypatch.setattr(openems_remote, "RELAY_LOCAL_ROOT", tmp_path / "shared")
    calls = []
    monkeypatch.setattr(openems_remote.subprocess, "run", lambda *args, **kwargs: calls.append(args))
    transport = openems_remote.A6000Transport(relay_config)
    with pytest.raises(ValueError, match="experiment root"):
        if operation == "put":
            transport.put(tmp_path / "outside", "metaclaw_runs/fil024/input")
        else:
            transport.get("metaclaw_runs/fil024/result", tmp_path / "outside")
    assert calls == []


@pytest.mark.parametrize("existing", [False, True])
def test_relay_get_publishes_only_a_successful_completed_download(monkeypatch, tmp_path, existing, relay_config):
    monkeypatch.setattr(openems_remote, "RELAY_LOCAL_ROOT", tmp_path)
    destination = tmp_path / "result.json"
    if existing:
        destination.write_text("old complete result", encoding="utf-8")
    calls = []
    def fake_helper(args, **kwargs):
        calls.append(args)
        assert args[2] == "get"
        partial = Path(args[4])
        assert partial == destination.with_name("result.json.download")
        assert not partial.exists()
        partial.write_text('{"status":"completed"}', encoding="utf-8")
        assert destination.read_text() == "old complete result" if existing else not destination.exists()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(openems_remote.subprocess, "run", fake_helper)
    openems_remote.A6000Transport(relay_config).get("metaclaw_runs/fil024/share/result.json", destination)
    assert json.loads(destination.read_text())["status"] == "completed"
    assert not destination.with_name("result.json.download").exists()
    assert len(calls) == 1


@pytest.mark.parametrize("failure", ["returncode", "timeout"])
def test_failed_relay_get_retains_partial_without_publishing_result(monkeypatch, tmp_path, failure, relay_config):
    monkeypatch.setattr(openems_remote, "RELAY_LOCAL_ROOT", tmp_path)
    destination = tmp_path / "result.json"
    def fake_helper(args, **kwargs):
        Path(args[4]).write_text("partial", encoding="utf-8")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, 270)
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(openems_remote.subprocess, "run", fake_helper)
    with pytest.raises(openems_remote.RemoteOpenEMSError):
        openems_remote.A6000Transport(relay_config).get("metaclaw_runs/fil024/share/result.json", destination)
    assert not destination.exists()
    assert destination.with_name("result.json.download").read_text() == "partial"


def test_relay_get_refuses_existing_partial_without_restarting_download(monkeypatch, tmp_path, relay_config):
    monkeypatch.setattr(openems_remote, "RELAY_LOCAL_ROOT", tmp_path)
    destination = tmp_path / "result.json"
    partial = destination.with_name("result.json.download")
    partial.write_text("earlier uncertain download", encoding="utf-8")
    calls = []
    monkeypatch.setattr(openems_remote.subprocess, "run", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(FileExistsError, match="partial"):
        openems_remote.A6000Transport(relay_config).get("metaclaw_runs/fil024/share/result.json", destination)
    assert calls == []
    assert not destination.exists()
    assert partial.read_text() == "earlier uncertain download"


def test_relay_get_does_not_publish_if_helper_reports_success_without_file(monkeypatch, tmp_path, relay_config):
    monkeypatch.setattr(openems_remote, "RELAY_LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(openems_remote.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))
    destination = tmp_path / "result.json"
    with pytest.raises(openems_remote.RemoteOpenEMSError, match="without a regular partial"):
        openems_remote.A6000Transport(relay_config).get("metaclaw_runs/fil024/share/result.json", destination)
    assert not destination.exists()
