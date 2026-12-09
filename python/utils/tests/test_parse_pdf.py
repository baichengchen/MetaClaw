from __future__ import annotations

import hashlib
from metaclaw_core import yaml_io
from pathlib import Path

import pytest

from utils import parse_pdf as subject


SAMPLE_TEXT = """Bounded Extraction Test
Alice Example

Abstract
This fixture abstract is deliberately longer than thirty characters for parsing.

1. Introduction
The bounded parser returns deterministic structured content.

Figure 1: A deterministic fixture.

References
[1] A. Example, Fixture reference.
"""


def _fake_extraction(_path: Path, _limits: subject.PdfLimits) -> subject.ExtractedPdfText:
    return subject.ExtractedPdfText(SAMPLE_TEXT, 1, "fixture-backend")


def test_parse_pdf_is_deterministic_and_reports_bound_metadata(
    minimal_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subject, "_extract_validated_pdf", _fake_extraction)

    first = subject.parse_pdf(minimal_pdf)
    second = subject.parse_pdf(minimal_pdf)

    assert first == second
    assert first["filePath"] == str(minimal_pdf)
    assert first["rawText"] == SAMPLE_TEXT
    assert first["metadata"] == {
        "schemaVersion": 1,
        "extractor": "fixture-backend",
        "fileSizeBytes": minimal_pdf.stat().st_size,
        "sha256": hashlib.sha256(minimal_pdf.read_bytes()).hexdigest(),
        "pageCount": 1,
        "textCharacters": len(SAMPLE_TEXT),
        "truncated": False,
        "limits": {
            "maxFileBytes": subject.DEFAULT_MAX_FILE_BYTES,
            "maxPages": subject.DEFAULT_MAX_PAGES,
            "maxTextCharacters": subject.DEFAULT_MAX_TEXT_CHARS,
        },
    }
    assert first["sections"][0]["heading"] == "Introduction"
    assert first["figures"][0]["label"] == "Figure 1"


def test_file_limit_is_checked_before_backend_import(
    minimal_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_if_called(_path: Path, _limits: subject.PdfLimits) -> subject.ExtractedPdfText:
        raise AssertionError("backend must not run")

    monkeypatch.setattr(subject, "_extract_validated_pdf", fail_if_called)

    with pytest.raises(subject.PdfLimitError, match="limit is 8 bytes"):
        subject.parse_pdf(minimal_pdf, max_file_bytes=8)


def test_non_pdf_header_is_rejected_before_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    not_pdf = tmp_path / "not-a-pdf.pdf"
    not_pdf.write_bytes(b"plain text")
    monkeypatch.setattr(
        subject,
        "_extract_validated_pdf",
        lambda *_args: pytest.fail("backend must not run"),
    )

    with pytest.raises(subject.PdfInputError, match="PDF header"):
        subject.parse_pdf(not_pdf)


@pytest.mark.parametrize(
    ("result", "kwargs", "message"),
    [
        (
            subject.ExtractedPdfText("text", 2, "fixture"),
            {"max_pages": 1},
            "limit is 1 page",
        ),
        (
            subject.ExtractedPdfText("12345", 1, "fixture"),
            {"max_text_chars": 4},
            "4-character limit",
        ),
    ],
)
def test_backend_results_are_defensively_bounded(
    minimal_pdf: Path,
    monkeypatch: pytest.MonkeyPatch,
    result: subject.ExtractedPdfText,
    kwargs: dict[str, int],
    message: str,
) -> None:
    monkeypatch.setattr(subject, "_extract_validated_pdf", lambda *_args: result)

    with pytest.raises(subject.PdfLimitError, match=message):
        subject.parse_pdf(minimal_pdf, **kwargs)


def test_invalid_limit_values_fail_closed(minimal_pdf: Path) -> None:
    with pytest.raises(ValueError, match="max_pages must be a positive integer"):
        subject.parse_pdf(minimal_pdf, max_pages=0)
    with pytest.raises(ValueError, match="max_pages must be a positive integer"):
        subject.parse_pdf(minimal_pdf, max_pages=True)


def test_cli_errors_are_machine_readable(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = subject.main([])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert yaml_io.loads(captured.err) == {
        "code": "invalid_arguments",
        "error": "the following arguments are required: pdf_path",
    }


def test_cli_rejects_nonpositive_limits_as_invalid_arguments(
    minimal_pdf: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = subject.main([str(minimal_pdf), "--max-pages", "0"])

    captured = capsys.readouterr()
    assert exit_code == 2
    error = yaml_io.loads(captured.err)
    assert error["code"] == "invalid_arguments"
    assert "positive integer" in error["error"]


def test_cli_success_is_stable_yaml(
    minimal_pdf: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(subject, "_extract_validated_pdf", _fake_extraction)

    assert subject.main([str(minimal_pdf)]) == 0
    first = capsys.readouterr()
    assert subject.main([str(minimal_pdf)]) == 0
    second = capsys.readouterr()

    assert first.err == second.err == ""
    assert first.out == second.out
    payload = yaml_io.loads(first.out)
    assert payload["metadata"]["sha256"] == hashlib.sha256(
        minimal_pdf.read_bytes()
    ).hexdigest()


def test_pypdf_backend_extracts_generated_fixture_when_available(
    minimal_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pypdf")
    monkeypatch.setattr(
        subject,
        "_extract_with_fitz_bounded",
        lambda *_args: (_ for _ in ()).throw(ImportError()),
    )
    monkeypatch.setattr(
        subject,
        "_extract_with_pdfminer_bounded",
        lambda *_args: (_ for _ in ()).throw(ImportError()),
    )

    parsed = subject.parse_pdf(minimal_pdf)

    assert parsed["metadata"]["extractor"] == "pypdf"
    assert parsed["metadata"]["pageCount"] == 1
    assert "Bounded PDF fixture" in parsed["rawText"]
