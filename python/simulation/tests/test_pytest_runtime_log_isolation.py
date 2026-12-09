"""TEST-017: root pytest must never append to the shared runtime log.

The repository ``conftest.py`` routes ``METACLAW_RUNTIME_LOG_FILE`` to a
per-session temporary file when the caller has not set one. The outer test
runs a child pytest session through the repository conftest with the variable
removed; the child imports the Flask app (which logs on import) and reports the
path it resolved. The shared log must be byte-unchanged afterwards.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
SHARED_LOG = REPO_ROOT / ".metaclaw" / "runtime" / "metaclaw-runtime.log"
INNER_FLAG = "METACLAW_TEST017_INNER"
REPORT_ENV = "METACLAW_TEST017_REPORT"


def _snapshot(path: Path) -> tuple[bool, int | None, int | None, bytes | None]:
    if not path.exists():
        return (False, None, None, None)
    stat = path.stat()
    return (True, stat.st_size, stat.st_mtime_ns, path.read_bytes())


@pytest.mark.skipif(os.environ.get(INNER_FLAG) != "1", reason="child-session probe only")
def test_inner_session_resolves_private_runtime_log() -> None:
    import app as app_module

    resolved = Path(app_module.RUNTIME_LOG_FILE).resolve()
    Path(os.environ[REPORT_ENV]).write_text(str(resolved), encoding="utf-8")
    assert resolved != SHARED_LOG.resolve()
    assert Path(tempfile.gettempdir()).resolve() in resolved.parents
    # The app logs on import, so the private file must have received the write.
    assert resolved.is_file() and resolved.stat().st_size > 0


def test_root_pytest_without_log_env_leaves_shared_log_unchanged(tmp_path: Path) -> None:
    if os.environ.get(INNER_FLAG) == "1":
        pytest.skip("outer driver does not recurse")

    report = tmp_path / "resolved-log-path.txt"
    env = {key: value for key, value in os.environ.items() if key != "METACLAW_RUNTIME_LOG_FILE"}
    env[INNER_FLAG] = "1"
    env[REPORT_ENV] = str(report)
    env.pop("PYTEST_ADDOPTS", None)

    before = _snapshot(SHARED_LOG)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--rootdir",
            str(REPO_ROOT),
            "-c",
            str(REPO_ROOT / "pytest.ini"),
            str(Path(__file__).resolve()),
            "-k",
            "test_inner_session_resolves_private_runtime_log",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    after = _snapshot(SHARED_LOG)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "1 passed" in completed.stdout, completed.stdout + completed.stderr
    resolved = Path(report.read_text(encoding="utf-8"))
    assert resolved != SHARED_LOG.resolve()
    # The per-session temporary directory is removed at session end.
    assert not resolved.parent.exists()
    assert after == before, "root pytest session modified the shared runtime log"
