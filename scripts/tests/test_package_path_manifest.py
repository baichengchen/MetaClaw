from __future__ import annotations

import copy
import importlib.util
try:
    from scripts.yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
except ImportError:
    from yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
from pathlib import Path
import subprocess
import sys

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPOSITORY_ROOT / "scripts" / "package_path_manifest.py"
SCHEMA_PATH = REPOSITORY_ROOT / "scripts" / "package-path-manifest.schema.yaml"

MODULE_SPEC = importlib.util.spec_from_file_location("package_path_manifest", SCRIPT_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
package_paths = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(package_paths)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _fixture_repository(tmp_path: Path) -> Path:
    _write(
        tmp_path / "python" / "pyproject.toml",
        """\
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "metaclaw-core"
version = "1.2.3"
description = "fixture"
readme = { file = "metaclaw_core/README.md", content-type = "text/markdown" }
requires-python = ">=3.11"
dependencies = []

[project.scripts]
metaclaw-aedt-edit = "metaclaw_core.aedt_edit.cli:main"

[tool.setuptools]
include-package-data = false

[tool.setuptools.packages.find]
where = ["."]
include = ["metaclaw_core", "metaclaw_core.*"]
exclude = ["metaclaw_core.*.tests", "metaclaw_core.*.tests.*"]

[tool.setuptools.package-data]
metaclaw_core = ["py.typed"]
""",
    )
    _write(tmp_path / "python" / "metaclaw_core" / "README.md", "# core\n")
    _write(tmp_path / "python" / "metaclaw_core" / "py.typed", "\n")
    _write(tmp_path / "python" / "metaclaw_core" / "__init__.py", "\n")
    _write(tmp_path / "python" / "metaclaw_core" / "aedt_edit" / "__init__.py", "\n")
    _write(
        tmp_path / "python" / "metaclaw_core" / "aedt_edit" / "cli.py",
        "def main():\n    return 0\n",
    )
    _write(tmp_path / "python" / "metaclaw_core" / "aedt_edit" / "tests" / "__init__.py", "\n")
    _write(
        tmp_path / "python" / "metaclaw_core" / "aedt_edit" / "tests" / "test_ignored.py",
        "raise AssertionError('must not be packaged')\n",
    )
    return tmp_path


def test_build_manifest_is_deterministic_and_metadata_derived(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)

    first = package_paths.build_manifest(root)
    second = package_paths.build_manifest(root)

    assert first == second
    assert first["distribution"] == {
        "name": "metaclaw-core",
        "requires_python": ">=3.11",
        "version": "1.2.3",
    }
    assert first["packages"] == ["metaclaw_core", "metaclaw_core.aedt_edit"]
    assert first["console_scripts"] == [
        {
            "module_path": "python/metaclaw_core/aedt_edit/cli.py",
            "name": "metaclaw-aedt-edit",
            "target": "metaclaw_core.aedt_edit.cli:main",
        }
    ]
    paths = {record["path"]: record for record in first["paths"]}
    assert "python/metaclaw_core/aedt_edit/tests/test_ignored.py" not in paths
    assert paths["python/metaclaw_core/py.typed"]["role"] == "package_data"
    assert paths["python/metaclaw_core/README.md"]["archive_path"] is None
    assert first["path_count"] == 6
    assert first["wheel_path_count"] == 4
    assert first["claims"]["wheel_built"] is False
    assert first["claims"]["solver_launched"] is False


def test_check_detects_new_package_source_without_importing_it(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    original = package_paths.build_manifest(root)
    package_paths.write_manifest(root, original)
    _write(
        root / "python" / "metaclaw_core" / "aedt_edit" / "must_not_import.py",
        "raise AssertionError('manifest generation imported a package module')\n",
    )

    with pytest.raises(package_paths.PackagePathManifestError) as caught:
        package_paths.check_manifest(root)

    assert caught.value.code == "stale_manifest"


def test_console_script_must_resolve_to_selected_package_source(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    metadata = root / "python" / "pyproject.toml"
    metadata.write_text(
        metadata.read_text(encoding="utf-8").replace(
            "metaclaw_core.aedt_edit.cli:main",
            "metaclaw_core.aedt_edit.unselected:main",
        ),
        encoding="utf-8",
        newline="\n",
    )

    with pytest.raises(package_paths.PackagePathManifestError) as caught:
        package_paths.build_manifest(root)

    assert caught.value.code == "unpackaged_entrypoint"


def test_package_metadata_refuses_path_escape(tmp_path: Path) -> None:
    root = _fixture_repository(tmp_path)
    metadata = root / "python" / "pyproject.toml"
    metadata.write_text(
        metadata.read_text(encoding="utf-8").replace(
            "metaclaw_core/README.md",
            "../outside.md",
        ),
        encoding="utf-8",
        newline="\n",
    )
    _write(root / "outside.md", "not package metadata\n")

    with pytest.raises(package_paths.PackagePathManifestError) as caught:
        package_paths.build_manifest(root)

    assert caught.value.code == "path_escape"


def test_manifest_validation_rejects_unknown_fields_and_bad_counts(tmp_path: Path) -> None:
    document = package_paths.build_manifest(_fixture_repository(tmp_path))
    unexpected = copy.deepcopy(document)
    unexpected["scientifically_valid"] = True
    with pytest.raises(package_paths.PackagePathManifestError, match="unexpected"):
        package_paths.validate_manifest(unexpected)

    wrong_count = copy.deepcopy(document)
    wrong_count["path_count"] += 1
    with pytest.raises(package_paths.PackagePathManifestError, match="path_count"):
        package_paths.validate_manifest(wrong_count)


def test_manifest_reader_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    manifest = tmp_path / "duplicate.json"
    manifest.write_text('{"schema":"one","schema":"two"}', encoding="utf-8")

    with pytest.raises(package_paths.PackagePathManifestError) as caught:
        package_paths.read_manifest(manifest)

    assert caught.value.code == "invalid_manifest"
    assert "Duplicate mapping key" in str(caught.value)


def test_committed_schema_closes_every_object_shape() -> None:
    schema = loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    pending: list[object] = [schema]
    object_schemas = 0
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            if current.get("type") == "object":
                object_schemas += 1
                assert current.get("additionalProperties") is False
            pending.extend(current.values())
        elif isinstance(current, list):
            pending.extend(current)

    assert object_schemas >= 8


def test_repository_manifest_and_cli_check_are_current() -> None:
    checked = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--check"],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert checked.returncode == 0, checked.stderr
    assert checked.stdout.startswith("Package path manifest OK:")
    manifest = package_paths.check_manifest(REPOSITORY_ROOT)
    assert manifest["distribution"]["name"] == "metaclaw-core"
    assert manifest["path_count"] >= 18
    assert manifest["wheel_path_count"] >= 16
