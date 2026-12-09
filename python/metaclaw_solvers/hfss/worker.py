"""Closed-roster JSON worker for the Rust ``metaclaw-hfss`` client.

One process answers one command. ``--command`` names a ``metaclaw.hfss.command/1``
JSON file; its ``payload_ref`` is a data file beside it. A create-only
``reply.json`` is written to ``--reply-dir`` (default
``METACLAW_WORKER_DIRECTORY``). Nothing in a command can name code, and native
operations still pass every managed-host gate. Cooperative cancellation is the
appearance of ``METACLAW_CANCEL_PATH``; this worker never kills a process.
The process keeps no ledger: the Rust owner's durable ledger records each
reply, and an ``inspect`` command carrying a typed ``recover`` request
answers an unknown native operation from retained evidence only
(``client.recovery_inspection``).

    python -B -m metaclaw_solvers.hfss.worker --command <abs command.json>
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import threading

from .client import HfssSession, failure_reply
from .errors import ErrorCode, HfssApiError, require
from .protocol import MAX_MESSAGE_BYTES, NativeStatus, decode_command, decode_json, encode_reply

MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
REPLY_NAME = "reply.json"


def _read_bounded(path, maximum):
    path = Path(path)
    require(path.is_absolute() and path.is_file() and not path.is_symlink() and path.stat().st_size <= maximum,
            ErrorCode.INVALID_INPUT, "Command inputs must be bounded regular files")
    return path.read_bytes()


def read_payload(command, command_path):
    if command.payload_ref is None:
        return None
    base = Path(command_path).resolve().parent
    path = (base / command.payload_ref).resolve()
    require(path.is_relative_to(base), ErrorCode.INVALID_INPUT, "Payload escapes the owned command directory")
    value = decode_json(_read_bounded(path, MAX_PAYLOAD_BYTES), max_bytes=MAX_PAYLOAD_BYTES)
    require(isinstance(value, dict), ErrorCode.INVALID_INPUT, "Command payload must be a mapping")
    return value


class CancellationWatch:
    """Turn the owner's durable cancellation file into a cooperative event.

    A request that already exists is observed on entry, before any dispatch;
    later requests are polled.
    """

    def __init__(self, path, interval=0.5):
        self.event = threading.Event()
        self._path = Path(path) if path else None
        self._stop = threading.Event()
        self._interval = interval
        self._thread = None

    def __enter__(self):
        if self._path is not None:
            if self._path.exists():
                self.event.set()
            else:
                self._thread = threading.Thread(target=self._watch, name="hfss-cancel-watch", daemon=True)
                self._thread.start()
        return self

    def _watch(self):
        while not self._stop.wait(self._interval):
            if self._path.exists():
                self.event.set()
                return

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return False


def answer(command_path, *, cancel_path=None, executor=None):
    """Decode, dispatch through the closed roster and return one typed reply."""
    command = decode_command(_read_bounded(command_path, MAX_MESSAGE_BYTES))
    session = HfssSession(session_id=command.session_id, executor=executor)
    try:
        payload = read_payload(command, command_path)
    except HfssApiError as exc:
        return failure_reply(command, exc.code, exc.message, NativeStatus.NOT_RUN)
    with CancellationWatch(cancel_path) as watch:
        return session.handle(command, payload, cancellation=watch.event)


def write_reply(directory, reply):
    path = Path(directory) / REPLY_NAME
    raw = encode_reply(reply)
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Answer one closed-roster HFSS API command")
    parser.add_argument("--command", required=True, type=Path)
    parser.add_argument("--reply-dir", type=Path)
    args = parser.parse_args(argv)
    directory = args.reply_dir or os.environ.get("METACLAW_WORKER_DIRECTORY")
    if not directory:
        parser.error("--reply-dir or METACLAW_WORKER_DIRECTORY is required")
    try:
        reply = answer(args.command, cancel_path=os.environ.get("METACLAW_CANCEL_PATH"))
    except HfssApiError as exc:
        # No reply can answer an undecodable command; the owner sees exit 2.
        print("HFSS command rejected: " + exc.code.value + ": " + exc.message, file=sys.stderr)
        return 2
    write_reply(directory, reply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
