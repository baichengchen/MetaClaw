"""Session exclusivity and child-process launch for HARP discovery campaign sessions.

Standard library only. One bounded campaign session is one child interpreter
that owns the journal writes while it lives; this module gives the service a
way to know whether such a child is still alive (an exclusive OS file lock that
the operating system releases when the process ends) and a way to start one
from server-owned configuration. Nothing here enumerates or signals processes
the service did not spawn, and nothing here imports a solver, a model runtime
or Flask.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

LOCK_FILE = 'session.lock'
WORKER_MODULE = 'simulation.harp_discovery_worker'
# HARP numerics run only in Rust (HARP-033). The retired Python solver packages
# are refused by name before any import; there is no Python numerical fallback.
RETIRED_SOLVER_PACKAGES = ('metaclaw_solvers.harp', 'metaclaw_solvers.antenna_evaluation')
RUST_DISCOVERY_OWNER = ('HARP discovery numerics now run only in the Rust MetaClaw runtime '
                        '(metaclaw-studio-runtime: /api/antenna/live/workspace/discoveries); '
                        'the retired Python HARP solver is not loaded by this source runtime')


def retired_solver_module(name) -> bool:
    """True when a configured module name points into the retired Python HARP solver."""
    return isinstance(name, str) and any(name == package or name.startswith(package + '.')
                                         for package in RETIRED_SOLVER_PACKAGES)


def refuse_retired_solver(name, field: str) -> None:
    if retired_solver_module(name):
        raise ValueError(f'{field} {name!r}: {RUST_DISCOVERY_OWNER}')

if os.name == 'nt':
    import msvcrt

    def _try_lock(handle) -> bool:
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    def _unlock(handle) -> None:
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
else:  # pragma: no cover - exercised only on POSIX hosts
    import fcntl

    def _try_lock(handle) -> bool:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def _unlock(handle) -> None:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass


class SessionLock:
    """Exclusive lock on ``<run root>/session.lock`` for the life of the holder."""

    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / LOCK_FILE
        self.handle = None

    def acquire(self) -> bool:
        if self.handle is not None:
            return True
        if self.path.is_symlink():
            raise ValueError('The session lock cannot be a symbolic link')
        self.root.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, 'a+b')
        try:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b'\0')
                handle.flush()
        except OSError:
            pass
        if _try_lock(handle):
            self.handle = handle
            return True
        handle.close()
        return False

    def release(self) -> None:
        if self.handle is None:
            return
        _unlock(self.handle)
        self.handle.close()
        self.handle = None

    def __enter__(self):
        if not self.acquire():
            raise RuntimeError(f'A campaign session already holds {self.path}')
        return self

    def __exit__(self, *exc):
        self.release()


def session_alive(root) -> bool:
    """True when another process currently holds the run's session lock."""
    lock = SessionLock(root)
    if lock.acquire():
        lock.release()
        return False
    return True


class SubprocessSession:
    def __init__(self, process, *, number: int, log_path: Path):
        self.process, self.number, self.log_path = process, number, log_path

    @property
    def pid(self) -> int:
        return self.process.pid

    def poll(self):
        return self.process.poll()

    def alive(self) -> bool:
        return self.process.poll() is None


class SubprocessLauncher:
    """Start ``python -B -X utf8 -u -m simulation.harp_discovery_worker …`` as a hidden child.

    The interpreter, the run root, the frozen spec path and the server configuration
    path are the only arguments; every path comes from the service, never from a
    client. The child's working directory is ``python_root`` (the checkout's
    ``python/`` directory), so ``-m`` resolves ``simulation`` and ``metaclaw_core``
    from there without any import-path mutation in source or environment.
    """

    def __init__(self, python_root, *, popen=subprocess.Popen):
        self.python_root = Path(python_root).resolve()
        self.popen = popen

    def argv(self, *, python_executable, run_root, spec_path, config_path) -> list[str]:
        return [str(python_executable), '-B', '-X', 'utf8', '-u', '-m', WORKER_MODULE,
                '--root', str(run_root), '--spec', str(spec_path), '--config', str(config_path)]

    def prepare_argv(self, *, python_executable, request_path, output_path, config_path) -> list[str]:
        return [str(python_executable), '-B', '-X', 'utf8', '-u', '-m', WORKER_MODULE,
                '--prepare-request', str(request_path), '--prepare-out', str(output_path), '--config', str(config_path)]

    def launch(self, *, python_executable, run_root, spec_path, config_path, number: int) -> SubprocessSession:
        run_root = Path(run_root)
        log_path = run_root / f'session-{number:03d}.log'
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0
        with open(log_path, 'ab') as log:
            process = self.popen(self.argv(python_executable=python_executable, run_root=run_root, spec_path=spec_path,
                                           config_path=config_path),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=str(self.python_root),
                                 creationflags=creationflags, shell=False, close_fds=True)
        return SubprocessSession(process, number=number, log_path=log_path)


class PreparationFailed(RuntimeError):
    pass


class SubprocessPreparer:
    """Run the configured numerical STATIC preparation in a short child of the configured interpreter.

    The child (``simulation.harp_discovery_worker --prepare-request``) imports the
    server-configured preparation callable and writes its answer as YAML. No native
    propagation and no model load happen there; the service process never imports
    the numerics package. ``timeout_seconds`` is a real bound: the own child is
    killed on expiry.
    """

    def __init__(self, python_root, *, run=subprocess.run, timeout_seconds=180.0):
        self.launcher = SubprocessLauncher(python_root)
        self.python_root = Path(python_root).resolve()
        self.run, self.timeout_seconds = run, float(timeout_seconds)

    def __call__(self, *, python_executable, config_path, request_path, output_path) -> None:
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0
        argv = self.launcher.prepare_argv(python_executable=python_executable, request_path=request_path,
                                          output_path=output_path, config_path=config_path)
        try:
            done = self.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding='utf-8', errors='replace',
                            cwd=str(self.python_root), timeout=self.timeout_seconds, creationflags=creationflags, shell=False)
        except subprocess.TimeoutExpired:
            raise PreparationFailed(f'static numerical preparation exceeded {self.timeout_seconds:g} s and was stopped') from None
        except OSError as exc:
            raise PreparationFailed(f'static numerical preparation could not start: {exc}') from None
        if done.returncode != 0:
            lines = [line for line in (done.stderr or '').strip().splitlines() if line.strip()]
            raise PreparationFailed('static numerical preparation failed: ' + (lines[-1][:400] if lines else f'exit code {done.returncode}'))


def default_python_root() -> Path:
    return Path(__file__).resolve().parents[1]


def current_interpreter() -> str:
    return sys.executable
