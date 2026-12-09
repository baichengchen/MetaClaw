from __future__ import annotations

import ast
import json
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def test_editor_has_no_solver_or_process_launch_import_surface() -> None:
    forbidden_import_roots = {"ansys", "pyaedt", "subprocess"}
    forbidden_calls = {"startfile", "Popen", "run", "call", "check_call", "check_output"}
    findings: list[str] = []
    for path in PACKAGE_ROOT.rglob("*.py"):
        if "tests" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] in forbidden_import_roots:
                        findings.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".", 1)[0] in forbidden_import_roots:
                    findings.append(f"{path.name}: from {node.module}")
            elif isinstance(node, ast.Call):
                function = node.func
                name = (
                    function.attr
                    if isinstance(function, ast.Attribute)
                    else function.id
                    if isinstance(function, ast.Name)
                    else None
                )
                if name in forbidden_calls:
                    findings.append(f"{path.name}: call {name}")
    assert findings == []


def test_retained_regression_evidence_is_scoped_and_hash_bound() -> None:
    evidence_path = PACKAGE_ROOT / "evidence" / "polar_srr_core_regression.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert evidence["accepted"] is True
    assert evidence["output"]["target_sha256"] == (
        "358e2628194140ec34ad14f0361f5028d698331cd3fc80015dfd021f26d86af6"
    )
    assert evidence["semantic_verification"]["sweep_point_count"] == 71
    contract = evidence["semantic_verification"]["inner_cutter_intersection_contract"]
    assert contract["outer_z"] == contract["inner_z"] == "ringZ"
    assert contract["outer_height"] == contract["inner_height"] == "alThickness"
    assert evidence["safety"]["aedt_launched"] is False
    assert evidence["safety"]["solve_performed"] is False
