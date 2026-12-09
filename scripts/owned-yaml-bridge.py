"""Canonical YAML decoder -> closed primitive frames for PowerShell, no eval."""
from __future__ import annotations
import base64
from pathlib import Path
import runpy
import sys

MAX_BYTES = 16 * 1024 * 1024


def frames(value):
    if value is None:
        yield "N"
    elif isinstance(value, bool):
        yield "B1" if value else "B0"
    elif isinstance(value, int):
        yield "I" + str(value)
    elif isinstance(value, float):
        yield "F" + repr(value)
    elif isinstance(value, str):
        yield "S" + base64.b64encode(value.encode("utf-8")).decode("ascii")
    elif isinstance(value, list):
        yield "A" + str(len(value))
        for item in value:
            yield from frames(item)
    elif isinstance(value, dict):
        yield "M" + str(len(value))
        for key, item in value.items():
            yield from frames(key)
            yield from frames(item)
    else:
        raise ValueError("unsupported canonical data type")


def main():
    if sys.argv[1:] != ["decode"]:
        raise ValueError("Expected decode action")
    codec = runpy.run_path(str(Path(__file__).resolve().parents[1] / "python/metaclaw_core/yaml_io.py"))
    raw = sys.stdin.buffer.read(MAX_BYTES + 1)
    value = codec["loads"](raw, max_bytes=MAX_BYTES)
    sys.stdout.write("metaclaw.powershell-data/1\n" + "\n".join(frames(value)) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
