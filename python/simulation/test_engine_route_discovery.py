"""Discovery regressions without importing the application or a numerical engine."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from metaclaw_core.yaml_io import dumps, loads


SOURCE = Path(__file__).with_name("app.py")


def _literal(name, key=None):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            if key is not None:
                return next(ast.literal_eval(v) for k, v in zip(node.value.keys, node.value.values) if ast.literal_eval(k) == key)
            return ast.literal_eval(node.value)
    raise AssertionError(f"Missing production definition: {name}")


def _probe(payload):
    result = subprocess.run(
        [sys.executable, "-B", "-c", _literal("_ENGINE_HEALTH_PROBE_SCRIPT"), dumps(payload)],
        cwd=SOURCE.parents[1], capture_output=True, text=True, timeout=10, check=True,
    )
    return loads(result.stdout)


def test_missing_legacy_worker_does_not_hide_installed_antenna():
    absent = "metaclaw_deliberately_absent_legacy_worker_fixture"
    result = _probe({
        "engine": "harp_v1", "checks": [["math"]],
        "optional_checks": [[absent]],
        "route_checks": {"antenna": ["math"], "legacy_passive": [absent, "math"]},
        "readiness_label": "Package discovered; profile readiness required",
    })
    assert result["available"] is True
    assert result["status"] == "discovered"
    assert result["missing_modules"] == []
    assert result["optional_missing_modules"] == [absent]
    assert result["routes"]["antenna"]["package_discovered"] is True
    assert result["routes"]["legacy_passive"]["status"] == "missing_route_dependency"
    assert result["routes"]["legacy_passive"]["missing_modules"] == [absent]
    assert any("legacy_passive unavailable" in n for n in result["notes"])
    assert not result["ready_for_execution"] and not result["scientific_ready"]
    assert all(not route["ready_for_execution"] for route in result["routes"].values())


def test_optional_worker_does_not_mask_missing_primary_package():
    absent = "metaclaw_deliberately_absent_antenna_fixture"
    result = _probe({
        "engine": "harp_v1", "checks": [[absent]],
        "optional_checks": [["math"]],
        "route_checks": {"antenna": [absent], "legacy_passive": ["math"]},
        "readiness_label": "Profile readiness required",
    })
    assert result["available"] is False
    assert result["status"] == "not_installed"
    assert result["routes"]["antenna"]["package_discovered"] is False
    assert result["routes"]["legacy_passive"]["package_discovered"] is True
    assert not result["ready_for_execution"]


def test_old_probe_payload_remains_compatible():
    result = _probe({"engine": "fixture", "checks": [["math"]]})
    assert result["available"] is True
    assert result["routes"] == {}


def test_harp_production_spec_checks_real_packaged_route():
    # HARP-033: discover actual Rust artifacts without reviving Python solvers.
    spec = _literal("ENGINE_HEALTH_SPECS", "harp_v1")
    assert spec["checks"] == []
    assert not spec.get("route_checks") and not spec.get("optional_checks")
    assert spec["required_file_checks"] == ["scene_worker", "scene_kernel"]
    assert spec["route_file_checks"] == {
        "antenna": ["scene_worker", "scene_kernel"],
        "legacy_passive": ["generic_worker"],
    }
    assert spec["file_checks"]["scene_worker"]["suite_path"] == "bin/metaclaw-scene-worker.exe"
    assert spec["file_checks"]["scene_kernel"]["suite_path"] == "kernels/metaclaw_harp_device.ptx"
    assert spec["file_checks"]["generic_worker"]["suite_binary"] == "metaclaw-harp-generic-worker.exe"
    assert "does not launch or test any worker" in spec["discovery_note"]
    assert "separate installation" in spec["discovery_note"]
