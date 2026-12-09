from __future__ import annotations

import builtins
import copy
import hashlib
import json
from metaclaw_core import yaml_io
from pathlib import Path

import pytest

from utils import pdf_dependency_audit as subject


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _repository(tmp_path: Path) -> Path:
    root = tmp_path / "repository"
    _write(
        root / "python" / "utils" / "parse_pdf.py",
        '''
def _extract_with_fitz_bounded(path, limits):
    import fitz

def _extract_with_pdfminer_bounded(path, limits):
    from pdfminer.high_level import extract_text

def _extract_with_pypdf_bounded(path, limits):
    from pypdf import PdfReader

def _extract_validated_pdf(path, limits):
    extractors = (
        _extract_with_fitz_bounded,
        _extract_with_pdfminer_bounded,
        _extract_with_pypdf_bounded,
    )
    return extractors
'''.lstrip(),
    )
    _write(
        root / "src" / "utils" / "pdf-parser.ts",
        '''
const script = path.resolve(root, "python", "utils", "parse_pdf.py");
export async function parsePdf() { return import("pdf-parse"); }
'''.lstrip(),
    )
    _write(
        root / "src" / "feature" / "consumer.ts",
        'import { parsePdf } from "../utils/pdf-parser.js";\nexport { parsePdf };\n',
    )
    _write(
        root / "src" / "entry.ts",
        'import { parsePdf } from "./feature/consumer.js";\nvoid parsePdf;\n',
    )
    _write(
        root / "src" / "__tests__" / "consumer.test.ts",
        'import { parsePdf } from "../feature/consumer.js";\nvoid parsePdf;\n',
    )
    _write(
        root / "python" / "utils" / "tests" / "test_parse_pdf.py",
        'from utils import parse_pdf as subject\n\ndef test_reference():\n    assert subject\n',
    )
    _write(
        root / "python" / "other_pdf.py",
        'import pypdf\nimport pytest\npytest.importorskip("fitz")\n',
    )
    _write(root / "python" / "requirements.txt", "pypdf==5.0.0\n")
    _write(
        root / "package.json",
        json.dumps({"dependencies": {"pdf-parse": "^2.4.5"}}, sort_keys=True),
    )
    _write(
        root / "package-lock.json",
        json.dumps(
            {
                "packages": {
                    "": {"dependencies": {"pdf-parse": "^2.4.5"}}
                }
            },
            sort_keys=True,
        ),
    )
    _write(root / "README.md", "Migration note: `python/utils/parse_pdf.py`.\n")
    (root / "ignored.pdf").write_bytes(b"not opened by the static audit")
    (root / "credentials.json").write_bytes(b"\xff\xfe never read")
    return root


def _backend(audit: dict, backend_id: str) -> dict:
    return next(item for item in audit["backends"] if item["backend_id"] == backend_id)


def test_audit_is_deterministic_hash_bound_and_never_imports_pdf_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repository(tmp_path)
    target_bytes = (root / subject.TARGET_PATH).read_bytes()
    original_import = builtins.__import__

    def guarded_import(name: str, *args: object, **kwargs: object) -> object:
        if name.split(".", 1)[0] in {"fitz", "pymupdf", "pdfminer", "pypdf"}:
            raise AssertionError(f"PDF backend import attempted: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    first = subject.build_pdf_dependency_audit(root)
    second = subject.build_pdf_dependency_audit(root)

    assert first == second
    assert first["target"] == {
        "path": subject.TARGET_PATH,
        "size_bytes": len(target_bytes),
        "sha256": hashlib.sha256(target_bytes).hexdigest(),
    }
    assert first["migration_state"]["legacy_python_backend_preference_order"] == [
        "pymupdf",
        "pdfminer_six",
        "pypdf",
    ]
    assert first["migration_state"]["external_callers_assessed"] is False
    assert first["scope"] == {
        "static_repository_scan_only": True,
        "pdf_files_opened": False,
        "pdf_backends_imported_or_probed": False,
        "external_callers_discovered": False,
        "dependency_installation_verified": False,
        "pdf_extraction_verified": False,
    }
    assert first["scan"]["sensitive_paths_not_read"] == ["credentials.json"]
    assert first["audit_sha256"] == subject._sha256_yaml(
        {key: value for key, value in first.items() if key != "audit_sha256"}
    )


def test_audit_builds_direct_and_transitive_caller_graph(tmp_path: Path) -> None:
    audit = subject.build_pdf_dependency_audit(_repository(tmp_path))
    by_path = {item["path"]: item for item in audit["callers"]}

    assert by_path["src/utils/pdf-parser.ts"]["relationship"] == (
        "invokes_legacy_python_script"
    )
    assert by_path["src/feature/consumer.ts"] == {
        "path": "src/feature/consumer.ts",
        "line": 1,
        "language": "javascript_typescript",
        "relationship": "imports_typescript_pdf_adapter",
        "role": "runtime_source",
        "import_depth": 1,
        "via": "src/utils/pdf-parser.ts",
    }
    assert by_path["src/entry.ts"]["relationship"] == (
        "transitively_depends_on_pdf_adapter"
    )
    assert by_path["src/entry.ts"]["import_depth"] == 2
    assert by_path["src/__tests__/consumer.test.ts"]["role"] == "test"
    assert by_path["python/utils/tests/test_parse_pdf.py"]["relationship"] == (
        "imports_legacy_pdf_module"
    )
    assert all(item["path"] != "README.md" for item in audit["callers"])
    assert audit["non_runtime_references"] == [
        {
            "path": "README.md",
            "line": 1,
            "relationship": "references_legacy_pdf_path",
            "role": "documentation",
        }
    ]


def test_backend_imports_and_dependency_declarations_remain_separate(
    tmp_path: Path,
) -> None:
    audit = subject.build_pdf_dependency_audit(_repository(tmp_path))

    pymupdf = _backend(audit, "pymupdf")
    assert pymupdf["legacy_preference_order"] == 1
    assert pymupdf["repository_declaration_state"] == "not_declared"
    assert pymupdf["installed_state"] == "not_probed"
    assert pymupdf["supported_runtime_selection"] == (
        "not_established_by_static_audit"
    )
    assert {site["path"] for site in pymupdf["other_repository_import_sites"]} == {
        "python/other_pdf.py"
    }

    pypdf = _backend(audit, "pypdf")
    assert pypdf["repository_declaration_state"] == "declared"
    assert pypdf["dependency_declarations"] == [
        {
            "distribution": "pypdf",
            "path": "python/requirements.txt",
            "line": 1,
            "kind": "python_requirement",
        }
    ]
    assert {site["path"] for site in pypdf["other_repository_import_sites"]} == {
        "python/other_pdf.py"
    }

    pdf_parse = _backend(audit, "pdf_parse_npm")
    assert pdf_parse["repository_declaration_state"] == "declared"
    assert {site["kind"] for site in pdf_parse["dependency_declarations"]} == {
        "node_dependency",
        "node_lock",
    }
    assert pdf_parse["other_repository_import_sites"][0]["path"] == (
        "src/utils/pdf-parser.ts"
    )


def test_verification_detects_repository_and_recorded_audit_drift(tmp_path: Path) -> None:
    root = _repository(tmp_path)
    audit = subject.build_pdf_dependency_audit(root)
    assert subject.verify_pdf_dependency_audit(audit, root)["valid"]

    (root / "src" / "entry.ts").write_text("export {};\n", encoding="utf-8")
    drift = subject.verify_pdf_dependency_audit(audit, root)
    assert not drift["valid"]
    assert "repository_audit_mismatch" in drift["errors"]

    tampered = copy.deepcopy(audit)
    tampered["scope"]["pdf_backends_imported_or_probed"] = True
    tamper = subject.verify_pdf_dependency_audit(tampered, root)
    assert not tamper["valid"]
    assert "recorded_audit_hash_invalid" in tamper["errors"]


def test_limits_and_candidate_parse_errors_fail_closed(tmp_path: Path) -> None:
    root = _repository(tmp_path)
    with pytest.raises(subject.PdfAuditError) as file_limit:
        subject.build_pdf_dependency_audit(
            root,
            limits=subject.AuditLimits(max_file_bytes=8),
        )
    assert file_limit.value.code == "file_byte_limit"

    _write(root / "python" / "broken_pypdf.py", "import pypdf\nthis is not valid !\n")
    with pytest.raises(subject.PdfAuditError) as parse_error:
        subject.build_pdf_dependency_audit(root)
    assert parse_error.value.code == "python_parse_error"


def test_cli_writes_create_only_audit_and_verifies_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _repository(tmp_path)
    output = tmp_path / "audit.yaml"

    assert subject.main(
        ["audit", "--root", str(root), "--output", str(output)]
    ) == 0
    receipt = yaml_io.loads(capsys.readouterr().out)
    assert receipt["schema"] == subject.AUDIT_SCHEMA
    assert receipt["scope"]["pdf_backends_imported_or_probed"] is False

    assert subject.main(
        ["audit", "--root", str(root), "--output", str(output)]
    ) == 2
    error = yaml_io.loads(capsys.readouterr().err)
    assert error["error"] == "output_exists"

    assert subject.main(
        ["verify", "--root", str(root), "--audit", str(output)]
    ) == 0
    assert yaml_io.loads(capsys.readouterr().out)["valid"]

    (root / "python" / "requirements.txt").write_text(
        "pypdf==6.0.0\n", encoding="utf-8"
    )
    assert subject.main(
        ["verify", "--root", str(root), "--audit", str(output)]
    ) == 1
    assert not yaml_io.loads(capsys.readouterr().out)["valid"]
