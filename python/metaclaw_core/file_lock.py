"""Dependency-neutral, crash-released exclusive file lock.

The bounded-campaign journal retains its historical RunLock/RunnerActive aliases.
"""
from __future__ import annotations
import os
from pathlib import Path

LOCK_FILE = 'runner.lock'

class RunnerActive(RuntimeError):
    """Another runner owns this run root."""


class RunLock:
    """Exclusive, non-blocking OS lock on ``<root>/runner.lock``; the OS releases it when the process ends."""

    def __init__(self, root: str | Path):
        self.path = Path(root) / LOCK_FILE
        self.handle = None

    def acquire(self):
        if self.handle is not None:
            raise RunnerActive(f'This runner already holds {self.path}')
        handle = open(self.path, 'a+b')
        try:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise RunnerActive(f'Another runner owns {self.path.parent}; refusing to write to its journal') from None
        self.handle = handle
        return self

    def release(self):
        handle, self.handle = self.handle, None
        if handle is None:
            return
        try:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *unused):
        self.release()


