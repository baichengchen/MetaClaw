from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from modules.bounded_streaming_process import (  # noqa: E402
    BoundedStreamingProcessError,
    BoundedStreamingProcessResult,
    run_bounded_streaming_process,
)


def _python_command(source: str) -> list[str]:
    return [sys.executable, "-c", source]


def test_streams_bounded_lines_and_preserves_nonzero_exit_code(tmp_path: Path) -> None:
    observed: list[str] = []
    result = run_bounded_streaming_process(
        _python_command("print('one'); print('two'); raise SystemExit(7)"),
        cwd=tmp_path,
        environment=os.environ,
        on_line=observed.append,
        timeout_seconds=5,
        max_output_bytes=4096,
        max_output_lines=10,
        max_line_bytes=1024,
    )

    assert result.returncode == 7
    assert result.lines == ["one", "two"]
    assert observed == result.lines
    assert result.total_output_lines == 2
    assert result.process_stopped is True


def test_filter_does_not_remove_physical_output_from_limits(tmp_path: Path) -> None:
    observed: list[str] = []
    result = run_bounded_streaming_process(
        _python_command("print('skip'); print('keep')"),
        cwd=tmp_path,
        environment=os.environ,
        on_line=observed.append,
        include_line=lambda line: line != "skip",
        timeout_seconds=5,
        max_output_bytes=4096,
        max_output_lines=10,
        max_line_bytes=1024,
    )

    assert result.lines == ["keep"]
    assert observed == ["keep"]
    assert result.total_output_lines == 2


@pytest.mark.parametrize(
    ("source", "limits", "reason"),
    [
        (
            "import sys,time; sys.stdout.buffer.write(b'x'*8192); sys.stdout.flush(); time.sleep(30)",
            {"max_output_bytes": 1024, "max_output_lines": 100, "max_line_bytes": 1024},
            "output_byte_limit_exceeded",
        ),
        (
            "import time; [print(i, flush=True) for i in range(20)]; time.sleep(30)",
            {"max_output_bytes": 4096, "max_output_lines": 3, "max_line_bytes": 1024},
            "output_line_limit_exceeded",
        ),
    ],
)
def test_output_limit_stops_owned_process(
    tmp_path: Path,
    source: str,
    limits: dict[str, int],
    reason: str,
) -> None:
    with pytest.raises(BoundedStreamingProcessError) as raised:
        run_bounded_streaming_process(
            _python_command(source),
            cwd=tmp_path,
            environment=os.environ,
            on_line=lambda _line: None,
            timeout_seconds=5,
            termination_grace_seconds=2,
            **limits,
        )

    assert raised.value.reason == reason
    assert raised.value.process_stopped is True


def test_timeout_stops_root_and_spawned_child_process(tmp_path: Path) -> None:
    psutil = pytest.importorskip("psutil")
    observed: list[str] = []
    source = (
        "import subprocess,sys,time; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
        "print(f'CHILD_PID={child.pid}', flush=True); time.sleep(30)"
    )

    with pytest.raises(BoundedStreamingProcessError) as raised:
        run_bounded_streaming_process(
            _python_command(source),
            cwd=tmp_path,
            environment=os.environ,
            on_line=observed.append,
            timeout_seconds=0.4,
            termination_grace_seconds=3,
            max_output_bytes=4096,
            max_output_lines=10,
            max_line_bytes=1024,
        )

    assert raised.value.reason == "timeout"
    assert raised.value.process_stopped is True
    child_pid = int(next(line.split("=", 1)[1] for line in observed if line.startswith("CHILD_PID=")))
    deadline = time.monotonic() + 3
    while psutil.pid_exists(child_pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not psutil.pid_exists(child_pid)


def test_flask_cli_wrappers_share_the_bounded_runner(monkeypatch) -> None:
    import app as app_module

    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_runner(command, **kwargs):
        calls.append((list(command), dict(kwargs)))
        kwargs["on_line"]("retained")
        return BoundedStreamingProcessResult(
            returncode=9,
            lines=["retained"],
            total_output_bytes=9,
            total_output_lines=1,
            process_stopped=True,
        )

    monkeypatch.setattr(
        app_module,
        "_build_metaclaw_cli_command",
        lambda text: (["metaclaw", "--prompt", text], {"SAFE": "1"}),
    )
    monkeypatch.setattr(
        app_module,
        "_build_metaclaw_cli_base",
        lambda: (["metaclaw", "--non-interactive"], {"SAFE": "1"}),
    )
    monkeypatch.setattr(app_module, "run_bounded_streaming_process", fake_runner)
    monkeypatch.setattr(app_module, "_metaclaw_cli_stream_timeout_seconds", lambda: 123)

    first_lines: list[str] = []
    second_lines: list[str] = []
    first = app_module._run_metaclaw_cli_streaming("status", first_lines.append)
    second = app_module._run_metaclaw_audited_plan_streaming(
        {"decision": "execute"}, second_lines.append
    )

    assert first == (9, ["retained"])
    assert second == (9, ["retained"])
    assert first_lines == ["retained"]
    assert second_lines == ["retained"]
    assert len(calls) == 2
    assert all(call[1]["timeout_seconds"] == 123 for call in calls)
    assert all(call[1]["max_output_bytes"] == app_module.CLI_STREAM_MAX_OUTPUT_BYTES for call in calls)
    assert all("shell" not in call[1] for call in calls)


def test_invalid_cli_stream_timeout_is_bounded(monkeypatch) -> None:
    import app as app_module

    monkeypatch.setenv("METACLAW_CLI_STREAM_TIMEOUT_SEC", "not-an-int")
    assert (
        app_module._metaclaw_cli_stream_timeout_seconds()
        == app_module.CLI_STREAM_DEFAULT_TIMEOUT_SECONDS
    )
    monkeypatch.setenv("METACLAW_CLI_STREAM_TIMEOUT_SEC", str(10**12))
    assert (
        app_module._metaclaw_cli_stream_timeout_seconds()
        == app_module.CLI_STREAM_MAX_TIMEOUT_SECONDS
    )
