"""Publish preparation progress without making telemetry a worker lifetime gate.

Native workers retain their own bounded ownership and execution reports. A
Windows reader holding a progress file, or an unavailable archive share, must
not cancel those workers. Initial execution plans remain mandatory inputs;
this helper is only for subsequent progress snapshots.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import uuid


def atomic_json(path, value, *, timeout=2.0):
    """Replace JSON atomically, retrying transient Windows handle contention."""
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".writing")
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    deadline = time.monotonic() + timeout
    delay = 0.01
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        while True:
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, 0.1)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def publish_progress(paths, value, *, fallback_path, timeout=2.0, error_stream=None):
    """Try each destination independently; retain failed snapshots in a journal.

    Returns publication errors for the owner to expose in its next snapshot.
    Filesystem failures here never request worker termination. Programming and
    serialization errors still propagate, instead of being hidden as I/O errors.
    """
    errors = []
    for path in paths:
        try:
            atomic_json(path, value, timeout=timeout)
        except OSError as error:
            errors.append({"path": str(path), "error": str(error)})
    if errors:
        event = {"updated_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                 "publication_errors": errors, "state": value}
        # An append avoids replacing a file held by a reader. The journal is a
        # recovery source, never a second command or process owner.
        try:
            with Path(fallback_path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        except OSError as error:
            errors.append({"path": str(fallback_path), "error": str(error)})
        stream = error_stream if error_stream is not None else sys.stderr
        try:
            print(json.dumps({"progress_publication_errors": errors,
                              "worker_action": "continue_owned_execution"}), file=stream, flush=True)
        except (OSError, ValueError):
            # A broken pipe, full log volume or closed log stream is itself
            # telemetry failure. The caller still receives the errors.
            pass
    return errors
