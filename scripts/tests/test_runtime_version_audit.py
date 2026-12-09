from __future__ import annotations

import importlib.util
try:
    from scripts.yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
except ImportError:
    from yaml_data import YamlError, dumps, loads, read_yaml, write_yaml
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "runtime_version_audit.py"
CONTRACT_PATH = REPO_ROOT / "scripts" / "runtime-version-contract.yaml"

MODULE_SPEC = importlib.util.spec_from_file_location("runtime_version_audit", SCRIPT_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
runtime_version_audit = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(runtime_version_audit)


def _contract() -> dict[str, object]:
    return loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def _materialize_contract_inputs(tmp_path: Path) -> Path:
    contract = _contract()
    paths = {"scripts/runtime-version-contract.yaml"}
    paths.update(check["path"] for check in contract["checks"])
    for relative in sorted(paths):
        source = REPO_ROOT / relative
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return tmp_path


def _write_contract(root: Path, contract: dict[str, object]) -> None:
    (root / "scripts" / "runtime-version-contract.yaml").write_text(
        dumps(contract) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def test_repository_contract_passes_with_closed_scope() -> None:
    report = runtime_version_audit.audit_repository(REPO_ROOT)

    assert report["status"] == "pass"
    assert report["check_count"] == 14
    assert report["source_file_count"] == 9
    assert report["violations"] == []
    assert report["versions"]["python_managed"] == "3.11.7"
    assert report["versions"]["python_series"] == "3.11"
    assert report["versions"]["node_engine_specifier"] == ">=22.12.0"
    assert any("does not verify an installed" in limit for limit in report["claim_limits"])


def test_report_is_deterministic() -> None:
    assert runtime_version_audit.audit_repository(REPO_ROOT) == runtime_version_audit.audit_repository(REPO_ROOT)


def test_source_version_drift_is_reported_without_importing_source(tmp_path: Path) -> None:
    root = _materialize_contract_inputs(tmp_path)
    package_path = root / "package.yaml"
    package = read_yaml(package_path)
    package["engines"]["node"] = ">=23.0.0"
    write_yaml(package_path, package, overwrite=True)

    report = runtime_version_audit.audit_repository(root)

    assert report["status"] == "fail"
    assert report["violations"] == [
        "package-node-engine: expected '>=22.12.0', observed '>=23.0.0'"
    ]


def test_regex_checks_refuse_ambiguous_duplicate_declarations(tmp_path: Path) -> None:
    root = _materialize_contract_inputs(tmp_path)
    installer_path = root / "src" / "installer" / "online" / "install.ts"
    with installer_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write('\nconst duplicate = { managedPython: { version: "3.11.7" } };\n')

    report = runtime_version_audit.audit_repository(root)

    assert report["status"] == "fail"
    assert any(
        violation.startswith("installer-managed-python:") and "found 2" in violation
        for violation in report["violations"]
    )


def test_contract_rejects_versions_that_are_not_derived_from_canonical_values(tmp_path: Path) -> None:
    root = _materialize_contract_inputs(tmp_path)
    contract = _contract()
    contract["versions"]["node_engine_specifier"] = ">=23.0.0"
    _write_contract(root, contract)

    with pytest.raises(
        runtime_version_audit.RuntimeVersionAuditError,
        match="node_engine_specifier is not derived from node_minimum",
    ):
        runtime_version_audit.audit_repository(root)


def test_contract_rejects_repository_path_escape(tmp_path: Path) -> None:
    root = _materialize_contract_inputs(tmp_path)
    contract = _contract()
    contract["checks"][0]["path"] = "../package.yaml"
    _write_contract(root, contract)

    with pytest.raises(
        runtime_version_audit.RuntimeVersionAuditError,
        match="escapes or does not normalize",
    ):
        runtime_version_audit.audit_repository(root)


def test_source_size_limit_fails_closed(tmp_path: Path) -> None:
    root = _materialize_contract_inputs(tmp_path)
    contract = _contract()
    contract["limits"]["max_source_bytes"] = 10
    _write_contract(root, contract)

    report = runtime_version_audit.audit_repository(root)

    assert report["status"] == "fail"
    assert report["source_file_count"] == 0
    assert len(report["violations"]) == report["check_count"]
    assert all("outside the allowed range" in violation for violation in report["violations"])


def test_source_links_are_rejected(tmp_path: Path) -> None:
    root = _materialize_contract_inputs(tmp_path)
    setup_path = root / "setup.bat"
    setup_path.unlink()
    try:
        os.symlink(REPO_ROOT / "setup.bat", setup_path)
    except (NotImplementedError, OSError):
        pytest.skip("symlink creation is unavailable")

    report = runtime_version_audit.audit_repository(root)

    assert report["status"] == "fail"
    assert any("link or reparse point" in violation for violation in report["violations"])


def test_cli_check_and_describe_are_machine_usable() -> None:
    checked = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--check"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    described = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--describe"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert checked.returncode == 0, checked.stderr
    assert checked.stdout.startswith("Runtime version contract OK: 14 checks across 9 sources")
    assert described.returncode == 0, described.stderr
    assert loads(described.stdout)["status"] == "pass"
