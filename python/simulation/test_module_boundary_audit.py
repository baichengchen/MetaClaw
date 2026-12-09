from __future__ import annotations

from metaclaw_core.yaml_io import loads, dumps
from pathlib import Path

import pytest

from python.simulation.modules.boundary_audit import (
    BoundaryAuditError,
    POLICY_SCHEMA,
    REPORT_SCHEMA,
    audit_module_boundaries,
    main,
)


MODULE_DIR = Path(__file__).resolve().parent / "modules"


def _write_fixture(
    root: Path,
    sources: dict[str, str],
    *,
    legacy: list[str] | None = None,
    flat: list[str] | None = None,
) -> Path:
    for name, source in sources.items():
        (root / name).write_text(source, encoding="utf-8")
    modules = {
        name: {
            "owner": "fixture",
            "role": "shared_contract",
            "lifecycle": "supporting",
            "target_boundary": "fixture.package",
        }
        for name in sorted(sources)
    }
    policy = {
        "schema": POLICY_SCHEMA,
        "preferred_internal_import_style": "relative",
        "legacy_absolute_import_allowlist": sorted(legacy or []),
        "flat_absolute_import_allowlist": sorted(flat or []),
        "modules": modules,
        "claim_limits": ["Static fixture audit only."],
    }
    policy_path = root / "boundary_policy.yaml"
    policy_path.write_text(dumps(policy) + "\n", encoding="utf-8")
    return policy_path


def test_shipped_boundary_policy_is_complete_deterministic_and_bounded() -> None:
    first = audit_module_boundaries()
    second = audit_module_boundaries()

    assert first == second
    assert first["schema"] == REPORT_SCHEMA
    assert first["valid"] is True
    assert first["summary"]["module_count"] == len(list(MODULE_DIR.glob("*.py")))
    assert first["summary"]["owner_count"] == 12
    assert first["legacy_absolute_importers"] == [
        "nuhertz_integration.py",
        "openems_integration.py",
        "sionna_integration.py",
        "witwin_integration.py",
    ]
    assert "does not prove" in " ".join(first["claim_limits"])
    assert all(len(row["sha256"]) == 64 for row in first["modules"])


def test_undeclared_module_fails_closed(tmp_path: Path) -> None:
    policy = _write_fixture(tmp_path, {"a.py": "VALUE = 1\n"})
    (tmp_path / "surprise.py").write_text("VALUE = 2\n", encoding="utf-8")

    with pytest.raises(BoundaryAuditError, match="undeclared=.*surprise.py") as exc:
        audit_module_boundaries(tmp_path, policy)
    assert exc.value.code == "module_coverage_mismatch"


def test_flat_absolute_import_requires_an_exact_allowlist(tmp_path: Path) -> None:
    sources = {"a.py": "from b import VALUE\n", "b.py": "VALUE = 1\n"}
    policy = _write_fixture(tmp_path, sources)

    with pytest.raises(BoundaryAuditError) as exc:
        audit_module_boundaries(tmp_path, policy)
    assert exc.value.code == "flat_import_allowlist_mismatch"

    policy = _write_fixture(tmp_path, sources, flat=["a.py"])
    report = audit_module_boundaries(tmp_path, policy)
    row = next(item for item in report["modules"] if item["path"] == "a.py")
    assert report["flat_absolute_importers"] == ["a.py"]
    assert row["local_dependencies"] == ["b.py"]
    assert row["third_party_dependencies"] == []


def test_legacy_and_package_absolute_styles_are_distinguished(tmp_path: Path) -> None:
    sources = {"a.py": "from modules.b import VALUE\n", "b.py": "VALUE = 1\n"}
    policy = _write_fixture(tmp_path, sources, legacy=["a.py"])
    report = audit_module_boundaries(tmp_path, policy)
    assert report["legacy_absolute_importers"] == ["a.py"]

    sources["a.py"] = "from python.simulation.modules.b import VALUE\n"
    policy = _write_fixture(tmp_path, sources)
    with pytest.raises(BoundaryAuditError) as exc:
        audit_module_boundaries(tmp_path, policy)
    assert exc.value.code == "non_relative_package_import"


def test_nonfinite_and_duplicate_policy_json_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("VALUE = 1\n", encoding="utf-8")
    policy = tmp_path / "boundary_policy.yaml"
    policy.write_text('{"schema":NaN}', encoding="utf-8")
    with pytest.raises(BoundaryAuditError) as exc:
        audit_module_boundaries(tmp_path, policy)
    assert exc.value.code == "invalid_policy_yaml"

    policy.write_text('{"schema":"a","schema":"b"}', encoding="utf-8")
    with pytest.raises(BoundaryAuditError) as exc:
        audit_module_boundaries(tmp_path, policy)
    assert exc.value.code == "invalid_policy_yaml"


def test_describe_cli_is_machine_readable(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--describe", "engine_registry.py"]) == 0
    payload = loads(capsys.readouterr().out)
    assert payload["schema"] == REPORT_SCHEMA
    assert payload["module"]["path"] == "engine_registry.py"

    assert main(["--describe", "missing.py"]) == 1
    error = loads(capsys.readouterr().out)
    assert error["error"]["code"] == "unknown_module"
