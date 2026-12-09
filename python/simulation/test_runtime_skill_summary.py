from __future__ import annotations

import hashlib
from metaclaw_core.yaml_io import loads, dumps
from pathlib import Path
import shutil
import subprocess

from modules.engine_ids import REGISTERED_ENGINE_IDS
from modules.skill_profile_contract import (
    RUNTIME_SKILL_PROFILE_SCHEMA,
    validate_runtime_skill_profile,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = Path(__file__).resolve().parent / "skills"
ENGINE_CATALOG_PATH = Path(__file__).resolve().parent / "engine_ids.yaml"
GENERATOR = REPO_ROOT / "scripts" / "generate-runtime-skill-summary.js"
SUMMARY_KEYS = {
    "key",
    "engine",
    "engines",
    "lifecycle",
    "implemented",
    "ui_enabled",
    "execution_interface",
    "source",
}


def _node() -> str:
    executable = shutil.which("node")
    assert executable is not None, "Node.js is required to verify generated TypeScript bindings"
    return executable


def _run_generator(argument: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_node(), str(GENERATOR), argument],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _binding(path: Path) -> dict[str, object]:
    content = path.read_bytes()
    return {
        "path": path.relative_to(REPO_ROOT).as_posix(),
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def _fresh_summary() -> dict[str, object]:
    completed = _run_generator("--yaml")
    assert completed.returncode == 0, completed.stderr
    return loads(completed.stdout)


def test_generated_summary_matches_every_python_validated_profile() -> None:
    summary = _fresh_summary()
    profile_paths = sorted(SKILLS_DIR.glob("*.yaml"), key=lambda path: path.name)

    assert summary["schema"] == "metaclaw.runtime-skill-summary/2.0"
    assert summary["profile_schema"] == RUNTIME_SKILL_PROFILE_SCHEMA
    assert summary["profile_count"] == len(profile_paths) == 41
    generated = summary["profiles"]
    assert len(generated) == len(profile_paths)

    for path, derived in zip(profile_paths, generated, strict=True):
        raw = loads(path.read_text(encoding="utf-8"))
        normalized = validate_runtime_skill_profile(
            raw,
            expected_key=path.stem,
            registered_engine_ids=REGISTERED_ENGINE_IDS,
        )
        assert set(derived) == SUMMARY_KEYS
        assert derived == {
            "key": normalized["key"],
            "engine": normalized["engine"],
            "engines": normalized.get("engines"),
            "lifecycle": {
                "status": raw.get("status", "").strip().lower() or None,
                "maturity": raw.get("maturity", "").strip().lower() or None,
            },
            "implemented": normalized["implemented"],
            "ui_enabled": normalized["ui_enabled"],
            "execution_interface": normalized.get("execution_interface"),
            "source": _binding(path),
        }
        assert "defaults" not in derived
        assert "verification_scope" not in derived


def test_summary_binds_engine_catalog_and_has_reproducible_digest() -> None:
    summary = _fresh_summary()
    engine_catalog = loads(ENGINE_CATALOG_PATH.read_text(encoding="utf-8"))

    assert summary["engine_catalog"] == {
        "schema": engine_catalog["schema"],
        "engines": engine_catalog["engines"],
        "source": _binding(ENGINE_CATALOG_PATH),
    }
    core = dict(summary)
    digest = core.pop("summary_sha256")
    canonical = dumps(core, sort_keys=True).encode("utf-8")
    assert digest == hashlib.sha256(canonical).hexdigest()


def test_generated_typescript_is_current() -> None:
    completed = _run_generator("--check")

    assert completed.returncode == 0, completed.stderr
    status = loads(completed.stdout)
    assert status["status"] == "current"
    assert status["profiles"] == 41
    assert status["path"] == "src/generated/runtime-skill-summary.ts"
