from __future__ import annotations

import hashlib
from simulation.capsule_resonator_hfss import data_protocol
from pathlib import Path
import sys

import pytest

from simulation.capsule_resonator_hfss.portability import (
    AUDIT_SCHEMA,
    BUILDER_CONTRACT_SCHEMA,
    CHECK_SCHEMA,
    INVENTORY_SCHEMA,
    BuilderSelectionRefused,
    PortabilityError,
    builder_selection_contract,
    inventory_payload,
    main,
    portability_audit,
    select_reviewed_builder,
    validate_portability_contract,
)


COMPONENT_DIR = Path(__file__).resolve().parent / "capsule_resonator_hfss"


def _digest_without(payload: dict[str, object], field: str) -> str:
    core = dict(payload)
    core.pop(field)
    encoded = data_protocol.canonical_bytes(core)
    return hashlib.sha256(encoded).hexdigest()


def _script(payload: dict[str, object], name: str) -> dict[str, object]:
    scripts = payload["scripts"]
    assert isinstance(scripts, list)
    return next(item for item in scripts if item["path"] == name)


def test_inventory_is_complete_deterministic_and_hash_bound() -> None:
    first = inventory_payload()
    second = inventory_payload()

    assert first == second
    assert first["schema"] == INVENTORY_SCHEMA
    assert first["execution_performed"] is False
    assert first["inventory_sha256"] == _digest_without(first, "inventory_sha256")
    expected = sorted(path.name for path in COMPONENT_DIR.glob("*.py"))
    assert [item["path"] for item in first["scripts"]] == expected
    assert first["script_count"] == len(expected)

    for item in first["scripts"]:
        source = COMPONENT_DIR / item["path"]
        content = source.read_bytes()
        assert item["bytes"] == len(content)
        assert item["sha256"] == hashlib.sha256(content).hexdigest()


def test_inventory_parses_sources_without_importing_solver_modules() -> None:
    watched = {
        name
        for name in sys.modules
        if name == "ScriptEnv" or name.startswith("ansys.aedt")
    }

    inventory = inventory_payload()
    portability_audit()
    builder_selection_contract()
    validate_portability_contract()

    portability_record = _script(inventory, "portability.py")
    assert portability_record["portability"]["status"] == "pass"
    assert portability_record["static_signals"] == {
        "imports_pyaedt": False,
        "imports_script_env": False,
        "subprocess_execution": False,
        "destructive_filesystem": False,
        "overwrite_enabled": False,
    }
    assert {
        name
        for name in sys.modules
        if name == "ScriptEnv" or name.startswith("ansys.aedt")
    } == watched


def test_inventory_exposes_builder_entrypoints_and_static_risk_signals() -> None:
    build = _script(inventory_payload(), "build_aedt.py")
    symbols = {item["name"] for item in build["public_symbols"]}

    assert {"build_project", "build_project_native", "parse_args", "main"} <= symbols
    assert build["has_main"] is True
    assert build["has_main_guard"] is True
    assert build["static_signals"] == {
        "imports_pyaedt": True,
        "imports_script_env": False,
        "subprocess_execution": True,
        "destructive_filesystem": False,
        "overwrite_enabled": True,
    }
    blocking_codes = {
        finding["code"]
        for finding in build["portability"]["findings"]
        if finding["blocking"]
    }
    assert {
        "system_absolute_path",
        "sys_path_mutation",
    } <= blocking_codes
    assert "developer_absolute_path" not in blocking_codes
    assert all(
        "literal" not in finding
        for finding in build["portability"]["findings"]
    )


def test_audit_reports_existing_blockers_and_cli_fails_closed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    audit = portability_audit()

    assert audit["schema"] == AUDIT_SCHEMA
    assert audit["status"] == "blocked"
    assert audit["execution_performed"] is False
    assert audit["blocked_script_count"] > 0
    assert "build_aedt.py" in audit["blocked_scripts"]
    assert audit["finding_counts"]["developer_absolute_path"] > 0
    assert audit["finding_counts"]["sys_path_mutation"] > 0

    assert main(["--audit"]) == 1
    output = data_protocol.loads(capsys.readouterr().out)["payload"]
    assert output["status"] == "blocked"
    assert output["execution_performed"] is False


def test_builder_contract_refuses_legacy_direct_builder(
    capsys: pytest.CaptureFixture[str],
) -> None:
    contract = builder_selection_contract()

    assert contract["schema"] == BUILDER_CONTRACT_SCHEMA
    assert contract["builder_count"] == 1
    assert contract["accepted_builder_count"] == 0
    assert contract["execution_performed"] is False
    review = contract["builders"][0]
    assert review["id"] == "capsule_four_designs"
    assert review["accepted"] is False
    assert {
        "--output",
        "--tags",
        "--fill-epsr",
        "--fill-tand",
        "--shell-epsr",
        "--shell-tand",
    } <= set(review["implementation_cli_options"])
    assert {
        "destructive_or_overwrite_signal",
        "hfss_support_not_registered",
        "not_create_only",
        "portability:sys_path_mutation",
        "portability:system_absolute_path",
        "review_state_not_accepted",
    } <= set(review["refusal_reasons"])
    assert "portability:developer_absolute_path" not in review["refusal_reasons"]

    with pytest.raises(BuilderSelectionRefused) as caught:
        select_reviewed_builder("capsule_four_designs")
    assert caught.value.report["execution_performed"] is False
    assert caught.value.report["refusal_reasons"] == review["refusal_reasons"]

    with pytest.raises(PortabilityError, match="unknown reviewed builder"):
        select_reviewed_builder("unknown_builder")

    assert main(["--select-builder", "capsule_four_designs"]) == 3
    error = data_protocol.loads(capsys.readouterr().err)["payload"]
    assert error["accepted"] is False
    assert error["execution_performed"] is False


def test_builder_review_is_bound_to_the_supplied_component_directory(
    tmp_path: Path,
) -> None:
    original = (COMPONENT_DIR / "build_aedt.py").read_text(encoding="utf-8")
    modified = original.replace('"--fill-epsr"', '"--renamed-fill-epsr"', 1)
    assert modified != original
    candidate = tmp_path / "build_aedt.py"
    candidate.write_text(modified, encoding="utf-8")

    contract = builder_selection_contract(component_dir=tmp_path)
    review = contract["builders"][0]

    assert "reviewed_parameter_missing:fill_epsr" in review["refusal_reasons"]
    content = candidate.read_bytes()
    assert review["source"] == {
        "path": "build_aedt.py",
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def test_structural_check_is_green_without_claiming_native_support(
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = validate_portability_contract()

    assert report == {
        "schema": CHECK_SCHEMA,
        "valid": True,
        "script_count": len(list(COMPONENT_DIR.glob("*.py"))),
        "reviewed_builder_count": 1,
        "accepted_builder_count": 0,
        "native_support_claimed": False,
        "validation_mode": "static_ast_no_import_no_launch",
    }

    assert main(["--check"]) == 0
    output = data_protocol.loads(capsys.readouterr().out)["payload"]
    assert output == report
