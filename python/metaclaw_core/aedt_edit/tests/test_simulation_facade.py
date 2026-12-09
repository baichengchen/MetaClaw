from __future__ import annotations

import ast
from pathlib import Path

from simulation.aedt_project_edit import (
    describe_aedt_edit_recipe,
    list_aedt_edit_recipes,
)


def test_simulation_facade_is_thin_and_does_not_import_live_integration() -> None:
    path = Path(__file__).resolve().parents[3] / "simulation" / "aedt_project_edit.py"
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert "simulation.modules.pyaedt_integration" not in imported
    assert "modules.pyaedt_integration" not in imported
    assert "subprocess" not in imported
    assert "metaclaw_core.aedt_edit" in imported


def test_simulation_facade_exposes_recipe_discovery() -> None:
    assert [item["id"] for item in list_aedt_edit_recipes()] == [
        "polar_srr_flowform"
    ]
    descriptor = describe_aedt_edit_recipe("polar_srr_flowform")
    assert descriptor["request_schema"] == "metaclaw.polar_srr_flowform_request/2.0"
