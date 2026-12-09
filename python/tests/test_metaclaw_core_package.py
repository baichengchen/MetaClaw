from __future__ import annotations

import tomllib

from scripts.verify_metaclaw_core_package import PYPROJECT_PATH, verify_package


def test_pyproject_declares_only_the_solver_neutral_core_package() -> None:
    metadata = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))

    assert metadata["project"]["name"] == "metaclaw-core"
    assert metadata["project"]["requires-python"] == ">=3.11"
    assert metadata["project"]["dependencies"] == []
    assert metadata["project"]["scripts"] == {
        "metaclaw-aedt-edit": "metaclaw_core.aedt_edit.cli:main"
    }
    discovery = metadata["tool"]["setuptools"]["packages"]["find"]
    assert discovery["include"] == ["metaclaw_core", "metaclaw_core.*"]
    assert "metaclaw_core.*.tests" in discovery["exclude"]


def test_wheel_build_inventory_and_isolated_import() -> None:
    report = verify_package()

    assert report["valid"] is True
    assert report["distribution"] == "metaclaw-core"
    assert report["isolated_import"] == {
        "accepted": True,
        "recipes": ["polar_srr_flowform"],
    }
    assert report["claims"] == {
        "package_build_verified": True,
        "wheel_inventory_verified": True,
        "reproducible_wheel_verified": True,
        "isolated_import_verified": True,
        "aedt_launched": False,
        "solver_execution_verified": False,
        "native_openability_verified": False,
    }
