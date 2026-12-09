from __future__ import annotations

import json
from metaclaw_core import yaml_io
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
PROFILE_SCHEMA = "metaclaw.runtime-skill-profile/1.0"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def test_python_ui_loader_rejects_failed_extraction_records(tmp_path, monkeypatch) -> None:
    import app

    (tmp_path / "failed-source.yaml").write_text(
        json.dumps(
            {
                "catalog_schema_version": PROFILE_SCHEMA,
                "key": "failed_source",
                "engine": "tmm",
                "defaults": {},
                "status": "production",
                "implemented": True,
                "ui_enabled": True,
                "skill_source": "batch_extracted",
                "canonical_ir": {"error": "extraction failed"},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "failed-errors.yaml").write_text(
        json.dumps(
            {
                "catalog_schema_version": PROFILE_SCHEMA,
                "key": "failed_errors",
                "engine": "tmm",
                "defaults": {},
                "status": "production",
                "implemented": True,
                "ui_enabled": True,
                "extraction_errors": ["missing source-grounded geometry"],
                "canonical_ir": {"error": "extraction failed"},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "valid.yaml").write_text(
        json.dumps(
            {
                "catalog_schema_version": PROFILE_SCHEMA,
                "key": "valid",
                "engine": "tmm",
                "defaults": {},
                "status": "production",
                "implemented": True,
                "ui_enabled": True,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "unknown-engine.yaml").write_text(
        json.dumps(
            {
                "catalog_schema_version": PROFILE_SCHEMA,
                "key": "unknown",
                "engine": "typo_solver",
                "defaults": {},
                "status": "production",
                "implemented": True,
                "ui_enabled": True,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "filename-mismatch.yaml").write_text(
        json.dumps(
            {
                "catalog_schema_version": PROFILE_SCHEMA,
                "key": "different_key",
                "engine": "tmm",
                "defaults": {},
                "status": "production",
                "implemented": True,
                "ui_enabled": True,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "traversal.yaml").write_text(
        json.dumps(
            {
                "catalog_schema_version": PROFILE_SCHEMA,
                "key": "../traversal",
                "engine": "tmm",
                "defaults": {},
                "status": "production",
                "implemented": True,
                "ui_enabled": True,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "missing_schema.yaml").write_text(
        json.dumps(
            {
                "key": "missing_schema",
                "engine": "tmm",
                "defaults": {},
                "status": "production",
                "implemented": True,
                "ui_enabled": True,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(app, "SKILLS_DIR", tmp_path)
    monkeypatch.setattr(app, "_REPO_SKILLS_CACHE", {"signature": None, "skills": []})

    loaded = app._load_repo_skills()

    assert [skill["key"] for skill in loaded] == ["valid"]
    assert loaded[0]["engine"] == "tmm"


def _minimal_ui_state(monkeypatch, app, repo_skills, hfss_skills=None):
    monkeypatch.setattr(
        app,
        "_principal_runtime_snapshot",
        lambda: {"params": {}, "console_lines": []},
    )
    monkeypatch.setattr(app.MODELER, "state", lambda: {})
    monkeypatch.setattr(app.MODELER, "list_skills", lambda: list(hfss_skills or []))
    monkeypatch.setattr(app, "_load_repo_skills", lambda: list(repo_skills))
    monkeypatch.setattr(app, "_overlay_ui_payload", lambda: {})
    monkeypatch.setattr(app, "_multi_principal_control_plane", lambda: True)
    monkeypatch.setattr(app, "_runtime_info_payload", lambda: {})
    monkeypatch.setattr(app, "_active_job_snapshot", lambda: None)
    return app._ui_state_payload()


def test_ui_state_keeps_non_executable_profiles_catalog_only(monkeypatch) -> None:
    import app

    visible = {
        "key": "visible",
        "engine": "tmm",
        "implemented": True,
        "ui_enabled": True,
    }
    hidden_implementation = {
        "key": "hidden_implementation",
        "engine": "hfss",
        "implemented": False,
        "ui_enabled": True,
    }
    hidden_ui = {
        "key": "hidden_ui",
        "engine": "hfss",
        "implemented": True,
        "ui_enabled": False,
    }

    payload = _minimal_ui_state(
        monkeypatch,
        app,
        [visible, hidden_implementation, hidden_ui],
    )

    assert [skill["key"] for skill in payload["skills"]] == ["visible"]
    assert {skill["key"] for skill in payload["paper_catalog"]} == {
        "hidden_implementation",
        "hidden_ui",
    }


def test_hidden_implemented_profile_remains_available_to_dispatch(monkeypatch) -> None:
    import app

    monkeypatch.setattr(
        app,
        "load_skill_json",
        lambda key: {
            "key": key,
            "engine": "hfss",
            "defaults": {},
            "implemented": True,
            "ui_enabled": False,
        },
    )

    assert app._repo_skill_entry("hidden")["engine"] == "hfss"
    assert app._queue_task_engine({"action": "simulate", "skill": "hidden"}) == "hfss"


def test_unimplemented_profile_remains_unavailable_to_dispatch(monkeypatch) -> None:
    import app

    monkeypatch.setattr(
        app,
        "load_skill_json",
        lambda key: {
            "key": key,
            "engine": "hfss",
            "defaults": {},
            "implemented": False,
            "ui_enabled": True,
        },
    )

    assert app._repo_skill_entry("inactive") is None
    assert app._queue_task_engine({"action": "simulate", "skill": "inactive"}) == ""


def test_empty_strict_catalog_does_not_resurrect_legacy_hfss_skills(monkeypatch) -> None:
    import app

    payload = _minimal_ui_state(
        monkeypatch,
        app,
        [],
        hfss_skills=[{"key": "legacy", "implemented": True, "ui_enabled": True}],
    )

    assert payload["skills"] == []
    assert payload["paper_catalog"] == []
