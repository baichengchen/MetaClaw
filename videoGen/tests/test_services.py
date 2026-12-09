"""Unit-file ownership/escaping and service-command contracts; no real services."""
from __future__ import annotations

import importlib.util
from pathlib import Path, PurePosixPath
import subprocess
from types import SimpleNamespace

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "manage_services.py"
SPEC = importlib.util.spec_from_file_location("videogen_manage_services_tests", MODULE_PATH)
manager = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(manager)


@pytest.fixture
def case(tmp_path, monkeypatch):
    source = tmp_path / "source"
    runtime = tmp_path / "runtime"
    directory = tmp_path / "home" / ".config" / "systemd" / "user"
    for path in (runtime / "venv/bin/python", source / "videoGen/deploy/deploy.py", source / "videoGen/scripts/serve.py"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test fixture", encoding="utf-8")
    calls = []
    failures = {}

    def run(argv, **kwargs):
        calls.append((list(argv), kwargs))
        assert kwargs.get("shell") is not True
        if argv[0] == "loginctl":
            return subprocess.CompletedProcess(argv, 0, "Linger=no\n", "")
        action = argv[2]
        code = failures.get(action, 0)
        output = ""
        if action == "show":
            output = "\n\n".join(f"Id={name}\nLoadState=loaded\nActiveState=active\nMainPID=123" for name in manager.UNITS)
        return subprocess.CompletedProcess(argv, code, output, "injected failure" if code else "")

    monkeypatch.setattr(manager.sys, "platform", "linux")
    monkeypatch.setattr(manager.os, "getuid", lambda: 1001, raising=False)
    monkeypatch.setattr(manager, "SOURCE_ROOT", source)
    monkeypatch.setattr(manager, "unit_directory", lambda: directory)
    monkeypatch.setattr(manager.subprocess, "run", run)
    return SimpleNamespace(source=source, runtime=runtime, directory=directory, calls=calls, failures=failures,
                           args=["install", "--runtime-dir", str(runtime)])


def write_unit(case, name, content):
    case.directory.mkdir(parents=True, exist_ok=True)
    path = case.directory / name
    path.write_text(content, encoding="utf-8")
    return path


def test_install_writes_only_owned_user_units_with_fixed_loopback_commands(case):
    assert manager.main(case.args) == 0
    assert {path.name for path in case.directory.iterdir()} == set(manager.UNITS)
    worker = (case.directory / manager.WORKER).read_text(encoding="utf-8")
    api = (case.directory / manager.API).read_text(encoding="utf-8")
    for content in (worker, api):
        assert content.startswith(manager.OWNER + "\n")
        assert "Restart=on-failure\n" in content
        assert "KillMode=control-group\n" in content
        assert "WantedBy=default.target\n" in content
        assert "Type=exec\n" in content
        assert "0.0.0.0" not in content
        assert "WorkingDirectory=" + manager.working_directory(str(case.source.resolve())) in content
    assert manager.systemd_argument(str(case.runtime / "venv/bin/python")) in worker
    assert '"--gpu" "0"' in worker
    assert '"--port" "8188"' in worker
    assert '"--port" "8190"' in api
    assert '"--endpoint" "http://127.0.0.1:8188"' in api
    argv = [call[0] for call in case.calls]
    assert ["systemctl", "--user", "daemon-reload"] in argv
    assert ["systemctl", "--user", "enable", "--now", *manager.UNITS] in argv
    assert ["loginctl", "show-user", "1001", "-p", "Linger"] in argv
    assert not any("sudo" in command or "--system" in command or "enable-linger" in command for command in argv)


def test_unowned_second_unit_is_preserved_before_any_publication_or_commands(case):
    original = "[Service]\nExecStart=/usr/bin/unrelated\n"
    path = write_unit(case, manager.API, original)
    assert manager.main(case.args) != 0
    assert path.read_text(encoding="utf-8") == original
    assert not (case.directory / manager.WORKER).exists()
    assert case.calls == []


def test_idempotent_install_keeps_files_and_does_not_restart_active_units(case):
    assert manager.main(case.args) == 0
    before = {name: ((case.directory / name).read_bytes(), (case.directory / name).stat().st_mtime_ns) for name in manager.UNITS}
    case.calls.clear()
    assert manager.main(case.args) == 0
    after = {name: ((case.directory / name).read_bytes(), (case.directory / name).stat().st_mtime_ns) for name in manager.UNITS}
    assert after == before
    assert not any("restart" in command for command, _ in case.calls)


def test_changed_configuration_restarts_only_changed_existing_unit(case):
    assert manager.main(case.args) == 0
    case.calls.clear()
    assert manager.main(case.args + ["--gpu", "2"]) == 0
    restarts = [command for command, _ in case.calls if "restart" in command]
    assert restarts == [["systemctl", "--user", "restart", manager.WORKER]]
    assert '"--gpu" "2"' in (case.directory / manager.WORKER).read_text(encoding="utf-8")


@pytest.mark.parametrize("action", ["daemon-reload", "enable", "restart"])
def test_systemctl_errors_propagate_without_success_report(case, capsys, action):
    if action == "restart":
        assert manager.main(case.args) == 0
        capsys.readouterr()
    case.failures[action] = 7
    assert manager.main(case.args + ["--gpu", "1"]) == 7
    output = capsys.readouterr()
    assert "injected failure" in output.err
    assert '"state": "installed"' not in output.out


def test_missing_runtime_does_not_write_units_or_run_service_commands(case):
    (case.runtime / "venv/bin/python").unlink()
    assert manager.main(case.args) != 0
    assert not case.directory.exists()
    assert case.calls == []


@pytest.mark.parametrize("flags", [["--gpu", "-1"], ["--comfy-port", "80"], ["--api-port", "70000"], ["--api-port", "8188"]])
def test_invalid_gpu_or_ports_do_not_mutate_services(case, flags):
    assert manager.main(case.args + flags) != 0
    assert not case.directory.exists()
    assert case.calls == []


@pytest.mark.parametrize("control", ["\n", "\r", "\t", "\x00", "\x1b", "\x7f", "\x85"])
def test_exec_argument_control_characters_are_rejected(control):
    with pytest.raises(manager.ServiceError, match="control"):
        manager.systemd_argument("/runtime" + control + "injection")


def test_exec_argument_escapes_percent_dollar_quotes_and_backslash():
    value = '/folder with spaces/"quoted"/\\literal/%h/${USER}'
    quoted = manager.systemd_argument(value)
    assert quoted == '"/folder with spaces/\\"quoted\\"/\\\\literal/%%h/$${USER}"'


def test_unit_rendering_uses_literal_workdir_and_quoted_arguments_for_odd_paths():
    source = PurePosixPath('/source space "$HOME" %h \\end ')
    runtime = PurePosixPath('/runtime "quote" $HOME %h \\slash')
    units = manager.build_units(runtime, source, 8188, 8190, 0)
    for content in units.values():
        assert 'WorkingDirectory=/source space "$HOME" %%h \\end /\n' in content
        assert '"/runtime \\"quote\\" $$HOME %%h \\\\slash/venv/bin/python"' in content
        assert content.count("ExecStart=") == 1
    assert " sh " not in units[manager.WORKER]


def test_stop_only_disables_existing_owned_units_and_preserves_files(case):
    path = write_unit(case, manager.WORKER, manager.OWNER + "\n[Service]\n")
    assert manager.main(["stop"]) == 0
    assert ["systemctl", "--user", "disable", "--now", manager.WORKER] in [call[0] for call in case.calls]
    assert path.exists()


def test_stop_refuses_unowned_units_before_stopping_anything(case):
    write_unit(case, manager.WORKER, manager.OWNER + "\n[Service]\n")
    write_unit(case, manager.API, "# user-owned\n[Service]\n")
    assert manager.main(["stop"]) != 0
    assert case.calls == []


def test_stop_missing_services_is_idempotent_and_does_not_create_unit_directory(case):
    assert manager.main(["stop"]) == 0
    assert not case.directory.exists()
    assert not any(command[0] == "systemctl" for command, _ in case.calls)


def test_existing_dropins_are_preserved_and_block_install(case):
    directory = case.directory / f"{manager.WORKER}.d"
    directory.mkdir(parents=True)
    override = directory / "override.conf"
    override.write_text("[Service]\nExecStart=/unrelated\n", encoding="utf-8")
    assert manager.main(case.args) != 0
    assert override.read_text(encoding="utf-8") == "[Service]\nExecStart=/unrelated\n"
    assert case.calls == []


def test_unit_symlinks_are_rejected(case, monkeypatch):
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda p: p.name == manager.WORKER or original(p))
    assert manager.main(case.args) != 0
    assert case.calls == []


def test_unit_names_cannot_be_overridden_or_escape_directory(case):
    with pytest.raises(manager.ServiceError, match="fixed"):
        manager.unit_path(case.directory, "../../unrelated.service")


def test_status_reports_both_services_and_never_mutates(case, capsys):
    assert manager.main(["status"]) == 0
    output = manager.protocol.yaml.loads(capsys.readouterr().out)
    assert output['state'] == 'active'
    assert output['linger'] == 'no'
    assert not case.directory.exists()
    assert [command[2] for command, _ in case.calls if command[0] == "systemctl"] == ["show"]


def test_inactive_status_is_nonzero(case, monkeypatch):
    monkeypatch.setattr(manager, "command", lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, "Id=x\nActiveState=inactive\n", ""))
    assert manager.main(["status"]) == 3


def test_unavailable_loginctl_does_not_enable_linger_or_hide_successful_install(case, monkeypatch, capsys):
    original = manager.subprocess.run
    def run(argv, **kwargs):
        if argv[0] == "loginctl":
            raise FileNotFoundError("loginctl unavailable")
        return original(argv, **kwargs)
    monkeypatch.setattr(manager.subprocess, "run", run)
    assert manager.main(case.args) == 0
    assert manager.protocol.yaml.loads(capsys.readouterr().out)['linger'] == 'unknown'


def test_non_linux_rejects_service_changes_and_points_to_foreground_commands(case, monkeypatch, capsys):
    monkeypatch.setattr(manager.sys, "platform", "win32")
    assert manager.main(case.args) != 0
    assert "foreground on Windows" in capsys.readouterr().err
    assert not case.directory.exists()
    assert case.calls == []


def test_subprocess_timeout_is_nonzero(case, monkeypatch):
    def timeout(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 120)
    monkeypatch.setattr(manager.subprocess, "run", timeout)
    assert manager.main(case.args) != 0
