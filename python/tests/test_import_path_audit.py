from __future__ import annotations

from metaclaw_core.yaml_io import loads, dumps
import os
from pathlib import Path

import pytest

from python.import_path_audit import (
    CONTRACT_SCHEMA,
    REPORT_SCHEMA,
    ImportPathAuditError,
    audit_import_path_contract,
    build_import_path_contract,
    load_import_path_contract,
    scan_import_path_mutations,
)


PYTHON_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONTRACT = PYTHON_ROOT / "import_path_contract.yaml"


def _write_contract(path: Path, root: Path) -> None:
    path.write_text(
        dumps(build_import_path_contract(root), sort_keys=True) + "\n",
        encoding="utf-8",
    )


def test_shipped_contract_is_exact_and_keeps_the_production_app_clean() -> None:
    report = audit_import_path_contract(PYTHON_ROOT, SHIPPED_CONTRACT)
    reviewed = load_import_path_contract(SHIPPED_CONTRACT)

    assert report["valid"] is True
    # The reviewed, hash-bound contract is the explicit allowed surface. Keep
    # exact binding instead of a second stale copy of its historical file count.
    assert report["summary"]["files_with_mutations"] == len(reviewed["records"])
    assert report["mutation_digest_sha256"] == reviewed["mutation_digest_sha256"]
    assert report["summary"]["source_files_scanned"] > 200
    assert len(report["mutation_digest_sha256"]) == 64
    paths = {record["path"] for record in report["records"]}
    assert paths == {record["path"] for record in reviewed["records"]}
    assert "simulation/app.py" not in paths
    assert "simulation/launch.py" in paths
    assert report["summary"]["classification_counts"]["experimental_hfss_script"] == 21


def test_scanner_recognizes_aliases_scopes_and_child_environment_mutation(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.py").write_text(
        "import sys as system\n"
        "from sys import path as import_path\n"
        "import site as package_site\n"
        "system.path.insert(0, '.')\n"
        "package_site.addsitedir('.')\n"
        "def configure(environment):\n"
        "    import_path.append('.')\n"
        "    environment['PYTHONPATH'] = '.'\n"
        "    environment.pop('PYTHONPATH', None)\n",
        encoding="utf-8",
    )

    scan = scan_import_path_mutations(tmp_path)
    assert scan["source_files_scanned"] == 1
    assert len(scan["records"]) == 1
    record = scan["records"][0]
    assert record["path"] == "a.py"
    assert record["classification"] == "compatibility_script"
    assert record["mutations"] == [
        {"kind": "pythonpath_assignment", "operation": "assign", "scope": "function", "count": 1},
        {"kind": "pythonpath_call", "operation": "pop", "scope": "function", "count": 1},
        {"kind": "site_addsitedir", "operation": "call", "scope": "module", "count": 1},
        {"kind": "sys_path_call", "operation": "append", "scope": "function", "count": 1},
        {"kind": "sys_path_call", "operation": "insert", "scope": "module", "count": 1},
    ]
    assert len(record["sha256"]) == 64


def test_scanner_excludes_tests_caches_and_generated_results(tmp_path: Path) -> None:
    (tmp_path / "source.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "test_hidden.py").write_text("import sys\nsys.path.append('.')\n", encoding="utf-8")
    for directory in ("tests", "__pycache__", "results", "tmp"):
        child = tmp_path / directory
        child.mkdir()
        (child / "hidden.py").write_text("import sys\nsys.path.append('.')\n", encoding="utf-8")

    scan = scan_import_path_mutations(tmp_path)
    assert scan["source_files_scanned"] == 1
    assert scan["records"] == []


@pytest.mark.parametrize("service", ["rfic_service.py", "rfic_array_service.py"])
def test_rfic_child_bootstrap_is_classified_but_new_live_mutation_still_rejects(
    tmp_path: Path, service: str,
) -> None:
    source = tmp_path / "simulation" / service
    source.parent.mkdir()
    child_setup = (
        "import os\n"
        "def run_worker():\n"
        "    env = dict(os.environ)\n"
        "    env['PYTHONPATH'] = '/owned/python'\n"
        "def describe_worker():\n"
        "    env = dict(os.environ)\n"
        "    env['PYTHONPATH'] = '/owned/python'\n"
    )
    source.write_text(child_setup, encoding="utf-8")
    contract_path = tmp_path / "contract.yaml"
    _write_contract(contract_path, tmp_path)
    report = audit_import_path_contract(tmp_path, contract_path)
    record = report["records"][0]
    assert record["classification"] == "isolated_runtime_bootstrap"
    assert record["mutations"] == [
        {"kind": "pythonpath_assignment", "operation": "assign", "scope": "function", "count": 2}
    ]

    source.write_text(child_setup + "import sys\nsys.path.append('/unreviewed')\n", encoding="utf-8")
    with pytest.raises(ImportPathAuditError) as exc:
        audit_import_path_contract(tmp_path, contract_path)
    assert exc.value.code == "mutation_contract_mismatch"


def test_contract_detects_addition_removal_and_semantic_change(tmp_path: Path) -> None:
    source = tmp_path / "tool.py"
    source.write_text("import sys\nsys.path.append('.')\n", encoding="utf-8")
    contract_path = tmp_path / "contract.json"
    _write_contract(contract_path, tmp_path)
    assert audit_import_path_contract(tmp_path, contract_path)["summary"]["mutation_count"] == 1

    source.write_text("import sys\nsys.path.insert(0, '.')\n", encoding="utf-8")
    with pytest.raises(ImportPathAuditError) as exc:
        audit_import_path_contract(tmp_path, contract_path)
    assert exc.value.code == "mutation_contract_mismatch"

    source.write_text("VALUE = 1\n", encoding="utf-8")
    with pytest.raises(ImportPathAuditError) as exc:
        audit_import_path_contract(tmp_path, contract_path)
    assert exc.value.code == "mutation_contract_mismatch"


def test_contract_rejects_duplicate_keys_nonfinite_numbers_and_digest_drift(
    tmp_path: Path,
) -> None:
    contract_path = tmp_path / "contract.json"
    contract_path.write_text('{"schema":"a","schema":"b"}', encoding="utf-8")
    with pytest.raises(ImportPathAuditError) as exc:
        load_import_path_contract(contract_path)
    assert exc.value.code == "invalid_contract_yaml"

    contract_path.write_text('{"schema":NaN}', encoding="utf-8")
    with pytest.raises(ImportPathAuditError) as exc:
        load_import_path_contract(contract_path)
    assert exc.value.code == "invalid_contract_yaml"

    (tmp_path / "tool.py").write_text("import sys\nsys.path.append('.')\n", encoding="utf-8")
    contract = build_import_path_contract(tmp_path)
    assert contract["schema"] == CONTRACT_SCHEMA
    contract["mutation_digest_sha256"] = "0" * 64
    contract_path.write_text(dumps(contract), encoding="utf-8")
    with pytest.raises(ImportPathAuditError) as exc:
        load_import_path_contract(contract_path)
    assert exc.value.code == "contract_digest_mismatch"


def test_link_in_source_scope_fails_closed(tmp_path: Path) -> None:
    target = tmp_path / "target.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")
    link = tmp_path / "linked.py"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable for this account")

    with pytest.raises(ImportPathAuditError) as exc:
        scan_import_path_mutations(tmp_path)
    assert exc.value.code == "unsafe_tree_link"


def test_report_schema_and_claim_boundary(tmp_path: Path) -> None:
    (tmp_path / "tool.py").write_text(
        "import sys\ndef configure(): sys.path.append('.')\n", encoding="utf-8"
    )
    contract_path = tmp_path / "contract.json"
    _write_contract(contract_path, tmp_path)
    report = audit_import_path_contract(tmp_path, contract_path)

    assert report["schema"] == REPORT_SCHEMA
    assert report["valid"] is True
    assert report["summary"]["files_with_mutations"] == 1
    assert "does not execute" in " ".join(report["claim_limits"])
