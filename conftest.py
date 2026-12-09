"""Explicit pytest-only configuration for the local control-plane app.

Production code never infers a credential bypass from pytest imports.  The
test suite opts in here by configuring the Flask application before test
modules are collected.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile


SIMULATION_ROOT = Path(__file__).resolve().parent / "python" / "simulation"
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

# Keep synthetic route jobs out of the durable production database through an
# explicit pytest-owned switch. Production code never infers behavior from the
# presence of pytest in ``sys.modules``.
os.environ.setdefault("METACLAW_TEST_DISABLE_DURABLE_JOB_STORE", "1")

# TEST-017: the Flask app appends to ``.metaclaw/runtime/metaclaw-runtime.log``
# when imported. Unless the caller chose a log path, send this session's runtime
# log to a per-session temporary file so pytest never writes the shared log.
# This must run before ``app`` is imported (pytest_configure or collection).
_SESSION_RUNTIME_LOG_DIR: str | None = None
if not os.environ.get("METACLAW_RUNTIME_LOG_FILE", "").strip():
    _SESSION_RUNTIME_LOG_DIR = tempfile.mkdtemp(prefix="metaclaw-pytest-runtime-log-")
    os.environ["METACLAW_RUNTIME_LOG_FILE"] = str(
        Path(_SESSION_RUNTIME_LOG_DIR) / "metaclaw-runtime.log"
    )


def pytest_unconfigure() -> None:
    if _SESSION_RUNTIME_LOG_DIR is not None:
        shutil.rmtree(_SESSION_RUNTIME_LOG_DIR, ignore_errors=True)


def pytest_configure() -> None:
    import app as app_module

    app_module.app.config.update(
        TESTING=True,
        METACLAW_ALLOW_TEST_AUTH_BYPASS=True,
    )
