"""Bounded, process-tree-owned streaming subprocess execution.

This module is intentionally generic but not shell-like: callers provide a
validated argv sequence, ``shell`` is always false, stdout/stderr are combined,
and every exceptional path stops the isolated process tree.  Output is bounded
before decoding so an unterminated or adversarial stream cannot grow memory
without limit.
"""

from __future__ import annotations

import math
import os
import queue
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence


DEFAULT_STREAM_TIMEOUT_SECONDS = 6 * 60 * 60
MAX_STREAM_TIMEOUT_SECONDS = 7 * 24 * 60 * 60
DEFAULT_MAX_OUTPUT_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_OUTPUT_LINES = 100_000
DEFAULT_MAX_LINE_BYTES = 64 * 1024
DEFAULT_TERMINATION_GRACE_SECONDS = 10.0
_READ_CHUNK_BYTES = 16 * 1024
_EOF = object()


@dataclass(frozen=True)
class BoundedStreamingProcessResult:
    """Retained evidence from one completed, bounded child process."""

    returncode: int
    lines: list[str]
    total_output_bytes: int
    total_output_lines: int
    process_stopped: bool


class BoundedStreamingProcessError(RuntimeError):
    """Raised only after the owned process tree has been stopped or checked."""

    def __init__(
        self,
        reason: str,
        message: str,
        *,
        lines: Sequence[str],
        total_output_bytes: int,
        total_output_lines: int,
        process_stopped: bool,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.lines = list(lines)
        self.total_output_bytes = int(total_output_bytes)
        self.total_output_lines = int(total_output_lines)
        self.process_stopped = bool(process_stopped)


def _isolation_options() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}


def _process_stopped(process: Any) -> bool:
    try:
        return process.poll() is not None
    except (AttributeError, OSError):
        return False


def _cleanup_environment(environment: Optional[Mapping[str, str]]) -> dict[str, str]:
    source = os.environ if environment is None else environment
    allowed = {
        "PATH",
        "PATHEXT",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "WINDIR",
    }
    return {
        str(name): str(value)
        for name, value in source.items()
        if str(name).upper() in allowed and "\x00" not in str(value)
    }


def _stop_owned_process_tree(
    process: Any,
    *,
    environment: Optional[Mapping[str, str]],
    grace_seconds: float,
    command_runner: Callable[..., Any],
) -> bool:
    """Stop only the isolated tree rooted at ``process`` and verify exit."""

    if _process_stopped(process):
        return True
    pid = getattr(process, "pid", None)
    if isinstance(pid, int) and pid > 0:
        if os.name == "nt":
            system_root = str(
                (environment or {}).get("SystemRoot")
                or (environment or {}).get("SYSTEMROOT")
                or os.environ.get("SystemRoot")
                or os.environ.get("SYSTEMROOT")
                or ""
            ).strip()
            taskkill = (
                str(Path(system_root) / "System32" / "taskkill.exe")
                if system_root
                else "taskkill.exe"
            )
            try:
                command_runner(
                    [taskkill, "/PID", str(pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    timeout=max(1.0, grace_seconds),
                    check=False,
                    shell=False,
                    env=_cleanup_environment(environment),
                )
            except (OSError, subprocess.SubprocessError):
                pass
        else:
            try:
                os.killpg(pid, signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass
    if not _process_stopped(process):
        try:
            process.kill()
        except (AttributeError, OSError):
            pass
    try:
        process.wait(timeout=max(0.1, grace_seconds))
    except (AttributeError, OSError, subprocess.SubprocessError):
        pass
    return _process_stopped(process)


def _validate_positive_number(value: Any, name: str, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0 or number > maximum:
        raise ValueError(f"{name} must be in (0, {maximum}]")
    return number


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def run_bounded_streaming_process(
    command: Sequence[str],
    *,
    cwd: Path | str,
    environment: Optional[Mapping[str, str]],
    on_line: Callable[[str], Any],
    include_line: Optional[Callable[[str], bool]] = None,
    timeout_seconds: float = DEFAULT_STREAM_TIMEOUT_SECONDS,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    max_output_lines: int = DEFAULT_MAX_OUTPUT_LINES,
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    termination_grace_seconds: float = DEFAULT_TERMINATION_GRACE_SECONDS,
    popen_factory: Callable[..., Any] = subprocess.Popen,
    command_runner: Callable[..., Any] = subprocess.run,
    monotonic: Callable[[], float] = time.monotonic,
) -> BoundedStreamingProcessResult:
    """Run ``command`` with bounded streaming and retained line evidence.

    Physical output bytes and lines are counted even when ``include_line``
    suppresses benign banner lines.  Crossing any bound is terminal and causes
    the isolated child process tree to be stopped before an exception returns.
    """

    argv = list(command)
    if not argv or any(
        not isinstance(item, str)
        or not item
        or "\x00" in item
        or "\r" in item
        or "\n" in item
        for item in argv
    ):
        raise ValueError("command must contain non-empty, control-free argv strings")
    working_directory = Path(cwd).expanduser().resolve(strict=True)
    if not working_directory.is_dir():
        raise ValueError("cwd must be an existing directory")
    timeout = _validate_positive_number(
        timeout_seconds, "timeout_seconds", MAX_STREAM_TIMEOUT_SECONDS
    )
    grace = _validate_positive_number(
        termination_grace_seconds,
        "termination_grace_seconds",
        300.0,
    )
    output_byte_limit = _validate_positive_int(max_output_bytes, "max_output_bytes")
    output_line_limit = _validate_positive_int(max_output_lines, "max_output_lines")
    line_byte_limit = _validate_positive_int(max_line_bytes, "max_line_bytes")
    if line_byte_limit > output_byte_limit:
        raise ValueError("max_line_bytes cannot exceed max_output_bytes")
    if not callable(on_line):
        raise ValueError("on_line must be callable")
    if include_line is not None and not callable(include_line):
        raise ValueError("include_line must be callable")

    process = popen_factory(
        argv,
        cwd=str(working_directory),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=False,
        shell=False,
        env=dict(environment) if environment is not None else None,
        **_isolation_options(),
    )
    output_stream = getattr(process, "stdout", None)
    if output_stream is None:
        stopped = _stop_owned_process_tree(
            process,
            environment=environment,
            grace_seconds=grace,
            command_runner=command_runner,
        )
        raise BoundedStreamingProcessError(
            "stdout_unavailable",
            "Streaming child did not expose a stdout pipe.",
            lines=[],
            total_output_bytes=0,
            total_output_lines=0,
            process_stopped=stopped,
        )

    messages: queue.Queue[Any] = queue.Queue(maxsize=64)
    reader_stop = threading.Event()

    def enqueue(item: Any) -> None:
        while not reader_stop.is_set():
            try:
                messages.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def reader() -> None:
        try:
            read = getattr(output_stream, "read1", None) or output_stream.read
            while not reader_stop.is_set():
                chunk = read(_READ_CHUNK_BYTES)
                if not chunk:
                    break
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8", errors="replace")
                enqueue(bytes(chunk))
        except BaseException as exc:  # transferred to the supervising thread
            enqueue(exc)
        finally:
            enqueue(_EOF)

    reader_thread = threading.Thread(
        target=reader,
        daemon=True,
        name=f"bounded-stream-reader-{getattr(process, 'pid', 'unknown')}",
    )
    reader_thread.start()

    retained_lines: list[str] = []
    pending = bytearray()
    total_output_bytes = 0
    total_output_lines = 0
    deadline = monotonic() + timeout
    failure_reason: Optional[str] = None
    failure_message: Optional[str] = None

    def emit(raw_line: bytes) -> None:
        nonlocal total_output_lines, failure_reason, failure_message
        total_output_lines += 1
        if total_output_lines > output_line_limit:
            failure_reason = "output_line_limit_exceeded"
            failure_message = (
                f"Streaming child exceeded {output_line_limit} physical output lines."
            )
            return
        if len(raw_line) > line_byte_limit:
            failure_reason = "line_byte_limit_exceeded"
            failure_message = (
                f"Streaming child emitted a line exceeding {line_byte_limit} bytes."
            )
            return
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r")
        if include_line is not None and not include_line(line):
            return
        retained_lines.append(line)
        try:
            on_line(line)
        except BaseException as exc:
            failure_reason = "line_callback_failed"
            failure_message = f"Streaming line callback failed: {type(exc).__name__}: {exc}"

    reached_eof = False
    while failure_reason is None and not reached_eof:
        remaining = deadline - monotonic()
        if remaining <= 0:
            failure_reason = "timeout"
            failure_message = f"Streaming child exceeded its {timeout:g}-second timeout."
            break
        try:
            message = messages.get(timeout=min(0.1, remaining))
        except queue.Empty:
            continue
        if message is _EOF:
            reached_eof = True
            break
        if isinstance(message, BaseException):
            failure_reason = "output_reader_failed"
            failure_message = (
                f"Streaming output reader failed: {type(message).__name__}: {message}"
            )
            break
        total_output_bytes += len(message)
        if total_output_bytes > output_byte_limit:
            failure_reason = "output_byte_limit_exceeded"
            failure_message = (
                f"Streaming child exceeded {output_byte_limit} output bytes."
            )
            break
        pending.extend(message)
        while failure_reason is None:
            newline = pending.find(b"\n")
            if newline < 0:
                break
            raw_line = bytes(pending[:newline])
            del pending[: newline + 1]
            emit(raw_line)
        if failure_reason is None and len(pending) > line_byte_limit:
            failure_reason = "line_byte_limit_exceeded"
            failure_message = (
                f"Streaming child emitted an unterminated line exceeding {line_byte_limit} bytes."
            )

    if failure_reason is None and pending:
        emit(bytes(pending))

    if failure_reason is None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            failure_reason = "timeout"
            failure_message = f"Streaming child exceeded its {timeout:g}-second timeout."
        else:
            try:
                returncode = int(process.wait(timeout=remaining))
            except subprocess.TimeoutExpired:
                failure_reason = "timeout"
                failure_message = f"Streaming child exceeded its {timeout:g}-second timeout."

    if failure_reason is not None:
        reader_stop.set()
        stopped = _stop_owned_process_tree(
            process,
            environment=environment,
            grace_seconds=grace,
            command_runner=command_runner,
        )
        # Stop the process before closing its pipe. Closing a buffered pipe from
        # another thread while that thread is blocked in ``read`` can wait on
        # the stream lock indefinitely; process exit closes the writer and
        # releases the reader safely.
        try:
            output_stream.close()
        except (AttributeError, OSError):
            pass
        reader_thread.join(timeout=max(0.1, grace))
        raise BoundedStreamingProcessError(
            failure_reason,
            f"{failure_message} Owned process tree stopped={str(stopped).lower()}.",
            lines=retained_lines,
            total_output_bytes=total_output_bytes,
            total_output_lines=total_output_lines,
            process_stopped=stopped,
        )

    reader_stop.set()
    try:
        output_stream.close()
    except (AttributeError, OSError):
        pass
    reader_thread.join(timeout=max(0.1, grace))
    stopped = _process_stopped(process)
    if not stopped:
        stopped = _stop_owned_process_tree(
            process,
            environment=environment,
            grace_seconds=grace,
            command_runner=command_runner,
        )
        raise BoundedStreamingProcessError(
            "process_exit_unverified",
            f"Streaming child exit could not be verified. Owned process tree stopped={str(stopped).lower()}.",
            lines=retained_lines,
            total_output_bytes=total_output_bytes,
            total_output_lines=total_output_lines,
            process_stopped=stopped,
        )
    return BoundedStreamingProcessResult(
        returncode=returncode,
        lines=retained_lines,
        total_output_bytes=total_output_bytes,
        total_output_lines=total_output_lines,
        process_stopped=True,
    )


__all__ = [
    "BoundedStreamingProcessError",
    "BoundedStreamingProcessResult",
    "DEFAULT_MAX_LINE_BYTES",
    "DEFAULT_MAX_OUTPUT_BYTES",
    "DEFAULT_MAX_OUTPUT_LINES",
    "DEFAULT_STREAM_TIMEOUT_SECONDS",
    "MAX_STREAM_TIMEOUT_SECONDS",
    "run_bounded_streaming_process",
]
