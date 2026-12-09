"""Private process entrypoint; versioned YAML input/output, no GUI or AEDT exports."""
from __future__ import annotations

from contextlib import redirect_stdout
from metaclaw_core import yaml_io
import os
from pathlib import Path
import re
import struct
import sys

from .discovery import REVIEWED_PYAEDT_VERSION, Runtime
from .native import synthesize
from .service import MAX_LOG_BYTES, REQUEST_SCHEMA, _result_document
from .spec import MAX_INPUT_BYTES, MAX_RESULT_BYTES, NuhertzError, validate_spec


class _BoundedLog:
    """Bound Python vendor log output before the service enforces file limits."""

    def __init__(self, output):
        self.output = output
        self.remaining = MAX_LOG_BYTES - 4096

    def write(self, value):
        encoded = str(value).encode("utf-8", errors="replace")
        if len(encoded) > self.remaining:
            raise NuhertzError("native_failure", "Nuhertz exceeded the native log limit.", 502)
        self.remaining -= len(encoded)
        self.output.write(value)
        return len(value)

    def flush(self):
        self.output.flush()


def _execute(payload):
    if len(payload) > MAX_INPUT_BYTES:
        raise NuhertzError("invalid_spec", "Worker request exceeds the input limit.")
    try:
        request = yaml_io.loads(payload, max_bytes=MAX_INPUT_BYTES)
    except (ValueError, UnicodeError) as exc:
        raise NuhertzError("invalid_spec", "Worker request is not strict YAML.") from exc
    if type(request) is not dict or set(request) != {"schema", "spec", "aedt_version", "aedt_root"} or request.get("schema") != REQUEST_SCHEMA:
        raise NuhertzError("invalid_spec", "Worker envelope is invalid.")
    spec = validate_spec(request["spec"])
    version, root = request["aedt_version"], request["aedt_root"]
    if not isinstance(version, str) or not re.fullmatch(r"20\d{2}\.[12]", version) or \
            not isinstance(root, str) or "\0" in root or not Path(root).is_absolute():
        raise NuhertzError("runtime_unavailable", "Worker installation identity is invalid.", 503)
    if os.name != "nt" or sys.version_info[:3] != (3, 11, 7) or struct.calcsize("P") != 8:
        raise NuhertzError("runtime_unavailable", "Worker requires Windows and 64-bit CPython 3.11.7.", 503)
    root_path = Path(root).resolve()
    if not all((root_path / path).is_file() for path in
               ("ansysedt.exe", "nuhertz/filter_solutions.exe", "nuhertz/FilterSolutionsAPI.dll")):
        raise NuhertzError("runtime_unavailable", "Worker installation no longer contains the required Nuhertz files.", 503)
    runtime = Runtime(Path(sys.executable), root_path, version, REVIEWED_PYAEDT_VERSION, "service_selected")
    return synthesize(spec, runtime)


def _write_utf8(output, text):
    # -E intentionally ignores PYTHONIOENCODING; the owned wire is still UTF-8.
    if hasattr(output, "buffer"):
        output.buffer.write(text.encode("utf-8"))
    else:
        output.write(text)  # In-memory test streams only.


def main():
    output = sys.stdout
    try:
        # PyAEDT's Python diagnostics go to bounded stderr. Only the result
        # envelope is written to stdout; the parent rejects contaminated YAML.
        with redirect_stdout(_BoundedLog(sys.stderr)):
            result = _execute(sys.stdin.buffer.read(MAX_INPUT_BYTES + 1))
        try:
            encoded = yaml_io.dumps(_result_document(result), max_bytes=MAX_RESULT_BYTES)
        except yaml_io.YamlError as exc:
            raise NuhertzError("native_result_invalid", "Native result exceeds the bounded YAML contract.", 502) from exc
        _write_utf8(output, encoded)
        return 0
    except NuhertzError as exc:
        error = {"code": exc.code, "message": str(exc)}
    except Exception as exc:
        # Vendor exceptions may embed local paths or license-server values.
        # Return a useful category without exposing their raw message.
        license_failure = any(word in str(exc).lower() for word in ("license", "licensing", "checkout"))
        error = {"code": "license_unavailable" if license_failure else "native_failure",
                 "message": "Nuhertz license initialization failed. Verify the installed FilterSolutions entitlement and local Ansys licensing." if license_failure else
                 f"Nuhertz native initialization or synthesis failed ({type(exc).__name__}). Verify the installed Ansys FilterSolutions component and its dependencies."}
    _write_utf8(output, yaml_io.dumps(_result_document({"success": False, "error": error}), max_bytes=MAX_RESULT_BYTES))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
