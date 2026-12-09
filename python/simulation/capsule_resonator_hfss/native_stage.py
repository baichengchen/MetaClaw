"""Create-only capsule AEDT script staging; never launches or authorizes AEDT.

The embedded writer is projected from the canonical codec. Structured input is
parsed by CPython before staging, so the embedded interpreter needs no parser.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy
from types import SimpleNamespace
import uuid

HERE = Path(__file__).resolve().parent
data = SimpleNamespace(**runpy.run_path(str(HERE / "data_protocol.py")))
projection = runpy.run_path(str(HERE.parents[1] / "metaclaw_core" / "ironpython_yaml.py"))
STAGING_SCHEMA = "metaclaw.capsule-hfss-native-staging/2"


def _literal(value):
    """Safe Python-2-compatible constants from the already validated data tree."""
    if value is None or type(value) is bool:
        return repr(value)
    if type(value) is str:
        return "u" + ascii(value)
    if type(value) in (int, float):
        return repr(value)
    if type(value) is list:
        return "[" + ", ".join(_literal(item) for item in value) + "]"
    if type(value) is dict:
        return "{" + ", ".join(_literal(key) + ": " + _literal(value[key]) for key in sorted(value)) + "}"
    raise ValueError("Unsupported native constant type")


_SUPPORT = r'''
import os

def capsule_document(value):
    return dumps({"storage_schema": "metaclaw.capsule-hfss-native-record/2",
                  "encoding": "yaml-v2", "execution_id": CAPSULE_EXECUTION_ID,
                  "payload": value}, sort_keys=True)

def capsule_require_new(paths):
    for path in paths:
        if os.path.lexists(path):
            raise RuntimeError("Create-only capsule output already exists: " + path)

def capsule_write_record(path, value):
    if not path.lower().endswith(".yaml"):
        raise RuntimeError("New native capsule metadata requires .yaml")
    raw = capsule_document(value).encode("utf-8")
    capsule_require_new([path])
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(raw)

_capsule_progress = {}

def capsule_write_progress(path, value):
    if not path.lower().endswith(".yaml") or os.path.islink(path):
        raise RuntimeError("Capsule progress requires a regular current YAML path")
    path = os.path.abspath(path)
    raw = capsule_document(value).encode("utf-8")
    previous = _capsule_progress.get(path)
    if previous is None:
        capsule_require_new([path])
        step = 1
    else:
        if os.path.islink(path):
            raise RuntimeError("Capsule progress view changed outside this invocation")
        with open(path, "rb") as handle:
            if handle.read(len(previous[1]) + 1) != previous[1]:
                raise RuntimeError("Capsule progress view changed outside this invocation")
        step = previous[0] + 1
    snapshot = path[:-5] + ".step-%06d.yaml" % step
    capsule_write_record(snapshot, value)
    if previous is None:
        capsule_write_record(path, value)
    else:
        temporary = path + "." + CAPSULE_EXECUTION_ID + ".tmp.yaml"
        capsule_write_record(temporary, value)
        if hasattr(os, "replace"):
            os.replace(temporary, path)
        else:
            from System.IO import File
            File.Replace(temporary, path, None)
    _capsule_progress[path] = (step, raw)
'''


def stage_native(script, output_dir, *, specs=None):
    if Path(script).is_symlink():
        raise ValueError("Native source must be a regular file")
    script = Path(script).resolve()
    if script.parent != HERE or not (script.name.startswith("aedt_native_") or script.name == "spec_gap_native.py"):
        raise ValueError("Only this component's native scripts can be staged")
    if script.is_symlink() or not script.is_file():
        raise ValueError("Native source must be a regular file")
    specs = [] if specs is None else specs
    if type(specs) is not list or any(type(item) is not dict for item in specs):
        raise ValueError("Native specs must be an array of mappings")
    data.document(specs)  # Shared bounded type/finite validation before source creation.
    output_dir = Path(output_dir)
    data.require_new([output_dir])
    execution_id = uuid.uuid4().hex
    source = ("# -*- coding: utf-8 -*-\n" + projection["writer_source"]()
              + "\nCAPSULE_EXECUTION_ID = " + _literal(execution_id)
              + "\nCAPSULE_SPECS = " + _literal(specs) + "\n" + _SUPPORT
              + "\n# Original experiment body follows; no native call occurs while staging.\n"
              + script.read_text(encoding="utf8"))
    output_dir.mkdir(parents=True, exist_ok=False)
    staged = output_dir / script.name
    with staged.open("x", encoding="utf8", newline="\n") as handle:
        handle.write(source)
    receipt = {"schema": STAGING_SCHEMA, "execution_id": execution_id,
               "source_script": str(script), "staged_script": str(staged.resolve()),
               "spec_count": len(specs), "execution_performed": False,
               "solver_authorization": False}
    data.write_record(output_dir / "staging.yaml", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--specs", type=Path, help="Current YAML or explicit original input import")
    args = parser.parse_args()
    specs = data.read_record(args.specs) if args.specs else None
    print(data.document(stage_native(args.script, args.output_dir, specs=specs)), end="")


if __name__ == "__main__":
    main()
