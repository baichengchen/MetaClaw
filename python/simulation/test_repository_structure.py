from __future__ import annotations

import importlib
from metaclaw_core.yaml_io import loads
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest


ROOT = Path(__file__).resolve().parents[2]


def _load_repo_context() -> ModuleType:
    return importlib.import_module("scripts.repo_context")


def test_repository_registry_and_runtime_catalog_are_valid() -> None:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "repo_context.py"), "--check", "--yaml"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    payload = loads(completed.stdout)
    assert payload["ok"] is True
    assert payload["components"] >= 10
    assert payload["skill_profiles"] >= 1
    assert isinstance(payload["unregistered_component_candidates"], list)


def test_component_discovery_separates_required_and_review_boundaries(
    tmp_path: Path,
) -> None:
    repo_context = _load_repo_context()
    managed = tmp_path / "python"
    managed.mkdir()

    scoped = managed / "scoped"
    scoped.mkdir()
    (scoped / "AGENTS.md").write_text("# Scoped instructions\n", encoding="utf-8")

    project = managed / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='sample'\n", encoding="utf-8")

    package = managed / "documented_package"
    package.mkdir()
    (package / "README.md").write_text("# Package\n", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "service.py").write_text("VALUE = 1\n", encoding="utf-8")

    candidates = repo_context.discover_unregistered_components(
        root=tmp_path,
        managed_roots=["python"],
        registered_paths=["python"],
    )

    assert candidates == [
        {
            "path": "python/documented_package",
            "enforcement": "review",
            "signals": ["README-backed Python package"],
        },
        {
            "path": "python/project",
            "enforcement": "required",
            "signals": ["project manifest pyproject.toml"],
        },
        {
            "path": "python/scoped",
            "enforcement": "required",
            "signals": ["scoped AGENTS.md"],
        },
    ]
    assert repo_context._component_discovery_errors(candidates, strict=False) == [
        "unregistered significant component 'python/project' "
        "(project manifest pyproject.toml)",
        "unregistered significant component 'python/scoped' (scoped AGENTS.md)",
    ]
    assert len(repo_context._component_discovery_errors(candidates, strict=True)) == 3

    after_registration = repo_context.discover_unregistered_components(
        root=tmp_path,
        managed_roots=["python"],
        registered_paths=["python", "python/project"],
    )
    assert [candidate["path"] for candidate in after_registration] == [
        "python/documented_package",
        "python/scoped",
    ]


def test_component_discovery_is_low_noise_and_prunes_generated_trees(
    tmp_path: Path,
) -> None:
    repo_context = _load_repo_context()
    managed = tmp_path / "python"
    managed.mkdir()

    readme_only = managed / "documentation"
    readme_only.mkdir()
    (readme_only / "README.md").write_text("# Navigation only\n", encoding="utf-8")

    tests_only = managed / "tests_only"
    tests_only.mkdir()
    (tests_only / "README.md").write_text("# Tests\n", encoding="utf-8")
    (tests_only / "__init__.py").write_text("", encoding="utf-8")
    (tests_only / "test_example.py").write_text("def test_ok(): pass\n", encoding="utf-8")

    for ignored_name in ("node_modules", "tmp", "results", ".pytest_cache"):
        ignored = managed / ignored_name / "false_component"
        ignored.mkdir(parents=True)
        (ignored / "AGENTS.md").write_text("# Generated\n", encoding="utf-8")
        (ignored / "package.json").write_text("{}\n", encoding="utf-8")

    candidates = repo_context.discover_unregistered_components(
        root=tmp_path,
        managed_roots=["python"],
        registered_paths=["python"],
    )

    assert candidates == []


def test_component_discovery_rejects_managed_root_traversal(tmp_path: Path) -> None:
    repo_context = _load_repo_context()

    with pytest.raises(repo_context.RegistryError, match="escapes discovery root"):
        repo_context.discover_unregistered_components(
            root=tmp_path,
            managed_roots=["../outside"],
            registered_paths=[],
        )


def test_component_backlog_is_complete_and_uses_explicit_registry_order() -> None:
    repo_context = _load_repo_context()
    registry = {
        "components": [
            {
                "id": "alpha",
                "path": "python/alpha",
                "status": "draft",
                "future": ["Implement alpha", "Promote alpha"],
                "needs_work": ["Define contract", "Add evidence"],
            },
            {
                "id": "beta",
                "path": "src/beta",
                "status": "operational",
                "future": ["Extend beta"],
                "needs_work": ["Measure beta"],
            },
        ]
    }

    payload = repo_context._backlog_payload(registry)

    assert payload == {
        "schema": "metaclaw.component-backlog/1.0",
        "component_count": 2,
        "items": [
            {
                "id": "alpha",
                "path": "python/alpha",
                "status": "draft",
                "next_capability": "Implement alpha",
                "primary_need": "Define contract",
                "future": ["Implement alpha", "Promote alpha"],
                "needs_work": ["Define contract", "Add evidence"],
            },
            {
                "id": "beta",
                "path": "src/beta",
                "status": "operational",
                "next_capability": "Extend beta",
                "primary_need": "Measure beta",
                "future": ["Extend beta"],
                "needs_work": ["Measure beta"],
            },
        ],
    }


def test_component_backlog_cli_covers_every_registered_component() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "repo_context.py"),
            "--backlog",
            "--yaml",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    payload = loads(completed.stdout)
    registry = loads(
        (ROOT / "docs" / "capabilities" / "registry.yaml").read_text(encoding="utf-8")
    )
    assert payload["schema"] == "metaclaw.component-backlog/1.0"
    assert payload["component_count"] == len(registry["components"])
    assert [item["id"] for item in payload["items"]] == [
        component["id"] for component in registry["components"]
    ]
    assert all(item["next_capability"] for item in payload["items"])
    assert all(item["primary_need"] for item in payload["items"])
