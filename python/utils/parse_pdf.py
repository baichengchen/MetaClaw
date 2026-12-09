#!/usr/bin/env python
"""Extract bounded, structured content from a local PDF as deterministic YAML.

The public ``parse_pdf(path)`` and ``extract_text_from_pdf(path)`` entrypoints
are retained for compatibility. Extraction is fail-closed: the input must be a
bounded regular PDF file, page and text limits are enforced, and no partial
result is returned when a limit is exceeded.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from metaclaw_core.yaml_io import dumps
import os
from pathlib import Path
import re
import stat
import sys
from typing import Sequence


DEFAULT_MAX_FILE_BYTES = 32 * 1024 * 1024
DEFAULT_MAX_PAGES = 256
DEFAULT_MAX_TEXT_CHARS = 1_000_000
_HASH_CHUNK_BYTES = 1024 * 1024


class PdfParseError(RuntimeError):
    """Expected, user-actionable PDF parsing failure."""

    code = "pdf_error"


class PdfInputError(PdfParseError):
    """The input path does not identify a readable regular PDF."""

    code = "invalid_pdf_input"


class PdfLimitError(PdfParseError):
    """A configured resource limit was exceeded."""

    code = "pdf_limit_exceeded"


class PdfDependencyError(PdfParseError, ImportError):
    """No supported local extraction backend is installed."""

    code = "pdf_backend_unavailable"


class PdfExtractionError(PdfParseError):
    """An installed backend could not extract the validated PDF."""

    code = "pdf_extraction_failed"


class PdfUsageError(PdfParseError):
    """The CLI invocation is invalid."""

    code = "invalid_arguments"


@dataclass(frozen=True)
class PdfLimits:
    """Hard limits applied before and during PDF extraction."""

    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_pages: int = DEFAULT_MAX_PAGES
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS

    def __post_init__(self) -> None:
        for name, value in (
            ("max_file_bytes", self.max_file_bytes),
            ("max_pages", self.max_pages),
            ("max_text_chars", self.max_text_chars),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class PdfFileInfo:
    """Identity captured from the exact file bytes validated before parsing."""

    resolved_path: Path
    size_bytes: int
    sha256: str
    device: int
    inode: int
    modified_ns: int


@dataclass(frozen=True)
class ExtractedPdfText:
    """Bounded backend result used to build the stable structured response."""

    text: str
    page_count: int
    extractor: str


def _validate_input(path: str | os.PathLike[str], limits: PdfLimits) -> PdfFileInfo:
    try:
        candidate = Path(path).expanduser().resolve(strict=True)
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise PdfInputError(f"PDF file does not exist or cannot be resolved: {path}") from exc

    digest = hashlib.sha256()
    prefix = b""
    bytes_read = 0
    try:
        with candidate.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise PdfInputError(f"PDF path is not a regular file: {candidate}")
            if before.st_size <= 0:
                raise PdfInputError(f"PDF file is empty: {candidate}")
            if before.st_size > limits.max_file_bytes:
                raise PdfLimitError(
                    f"PDF file is {before.st_size} bytes; limit is "
                    f"{limits.max_file_bytes} bytes"
                )

            while True:
                chunk = stream.read(_HASH_CHUNK_BYTES)
                if not chunk:
                    break
                bytes_read += len(chunk)
                if bytes_read > limits.max_file_bytes:
                    raise PdfLimitError(
                        f"PDF grew beyond the {limits.max_file_bytes}-byte limit while reading"
                    )
                if len(prefix) < 1024:
                    prefix += chunk[: 1024 - len(prefix)]
                digest.update(chunk)

            after = os.fstat(stream.fileno())
    except PdfParseError:
        raise
    except OSError as exc:
        raise PdfInputError(f"PDF file cannot be read: {candidate}") from exc

    if before.st_size != bytes_read or before.st_size != after.st_size:
        raise PdfInputError(f"PDF changed while it was being validated: {candidate}")
    if before.st_mtime_ns != after.st_mtime_ns:
        raise PdfInputError(f"PDF changed while it was being validated: {candidate}")
    if b"%PDF-" not in prefix:
        raise PdfInputError(f"File does not contain a PDF header: {candidate}")

    return PdfFileInfo(
        resolved_path=candidate,
        size_bytes=bytes_read,
        sha256=digest.hexdigest(),
        device=before.st_dev,
        inode=before.st_ino,
        modified_ns=before.st_mtime_ns,
    )


def _assert_unchanged(info: PdfFileInfo) -> None:
    try:
        current = info.resolved_path.stat()
    except OSError as exc:
        raise PdfInputError(f"PDF disappeared during extraction: {info.resolved_path}") from exc
    current_identity = (
        current.st_dev,
        current.st_ino,
        current.st_size,
        current.st_mtime_ns,
    )
    expected_identity = (
        info.device,
        info.inode,
        info.size_bytes,
        info.modified_ns,
    )
    if current_identity != expected_identity:
        raise PdfInputError(f"PDF changed during extraction: {info.resolved_path}")


def _bounded_page_text(parts: list[str], page_text: str, limits: PdfLimits) -> None:
    new_length = sum(len(part) for part in parts) + len(parts) + len(page_text)
    if new_length > limits.max_text_chars:
        raise PdfLimitError(
            f"Extracted text exceeds the {limits.max_text_chars}-character limit"
        )
    parts.append(page_text)


def _extract_with_fitz_bounded(path: Path, limits: PdfLimits) -> ExtractedPdfText:
    try:
        import fitz  # type: ignore[import-not-found]  # PyMuPDF
    except ImportError:
        raise

    try:
        with fitz.open(str(path)) as document:
            page_count = int(document.page_count)
            if page_count > limits.max_pages:
                raise PdfLimitError(
                    f"PDF has {page_count} pages; limit is {limits.max_pages} pages"
                )
            pages: list[str] = []
            for page in document:
                _bounded_page_text(pages, page.get_text(), limits)
    except PdfParseError:
        raise
    except Exception as exc:
        raise PdfExtractionError(f"PyMuPDF could not extract the PDF: {exc}") from exc
    return ExtractedPdfText("\n".join(pages), page_count, "pymupdf")


def _extract_with_pdfminer_bounded(path: Path, limits: PdfLimits) -> ExtractedPdfText:
    try:
        from pdfminer.high_level import extract_text
        from pdfminer.pdfpage import PDFPage
    except ImportError:
        raise

    try:
        page_count = 0
        with path.open("rb") as stream:
            for page_count, _page in enumerate(PDFPage.get_pages(stream), start=1):
                if page_count > limits.max_pages:
                    raise PdfLimitError(
                        f"PDF has more than {limits.max_pages} pages; "
                        f"limit is {limits.max_pages} pages"
                    )
        text = extract_text(str(path), maxpages=limits.max_pages)
        if len(text) > limits.max_text_chars:
            raise PdfLimitError(
                f"Extracted text exceeds the {limits.max_text_chars}-character limit"
            )
    except PdfParseError:
        raise
    except Exception as exc:
        raise PdfExtractionError(f"pdfminer.six could not extract the PDF: {exc}") from exc
    return ExtractedPdfText(text, page_count, "pdfminer.six")


def _extract_with_pypdf_bounded(path: Path, limits: PdfLimits) -> ExtractedPdfText:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise

    try:
        reader = PdfReader(str(path), strict=True)
        if reader.is_encrypted and reader.decrypt("") == 0:
            raise PdfExtractionError("pypdf cannot extract a password-protected PDF")
        page_count = len(reader.pages)
        if page_count > limits.max_pages:
            raise PdfLimitError(
                f"PDF has {page_count} pages; limit is {limits.max_pages} pages"
            )
        pages: list[str] = []
        for page in reader.pages:
            _bounded_page_text(pages, page.extract_text() or "", limits)
    except PdfParseError:
        raise
    except Exception as exc:
        raise PdfExtractionError(f"pypdf could not extract the PDF: {exc}") from exc
    return ExtractedPdfText("\n".join(pages), page_count, "pypdf")


def _extract_validated_pdf(path: Path, limits: PdfLimits) -> ExtractedPdfText:
    extractors = (
        _extract_with_fitz_bounded,
        _extract_with_pdfminer_bounded,
        _extract_with_pypdf_bounded,
    )
    for extractor in extractors:
        try:
            return extractor(path, limits)
        except ImportError:
            continue
    raise PdfDependencyError(
        "No supported PDF extraction backend is installed. Install one of: "
        "PyMuPDF, pdfminer.six, or pypdf"
    )


def _extract_bounded(
    path: str | os.PathLike[str], limits: PdfLimits
) -> tuple[PdfFileInfo, ExtractedPdfText]:
    info = _validate_input(path, limits)
    extracted = _extract_validated_pdf(info.resolved_path, limits)
    if isinstance(extracted.page_count, bool) or extracted.page_count < 0:
        raise PdfExtractionError("PDF backend returned an invalid page count")
    if extracted.page_count > limits.max_pages:
        raise PdfLimitError(
            f"PDF has {extracted.page_count} pages; limit is {limits.max_pages} pages"
        )
    if len(extracted.text) > limits.max_text_chars:
        raise PdfLimitError(
            f"Extracted text exceeds the {limits.max_text_chars}-character limit"
        )
    if not extracted.extractor.strip():
        raise PdfExtractionError("PDF backend did not identify itself")
    _assert_unchanged(info)
    return info, extracted


def extract_with_fitz(path: str) -> str:
    """Compatibility wrapper for bounded PyMuPDF extraction."""

    limits = PdfLimits()
    info = _validate_input(path, limits)
    result = _extract_with_fitz_bounded(info.resolved_path, limits)
    _assert_unchanged(info)
    return result.text


def extract_with_pdfminer(path: str) -> str:
    """Compatibility wrapper for bounded pdfminer.six extraction."""

    limits = PdfLimits()
    info = _validate_input(path, limits)
    result = _extract_with_pdfminer_bounded(info.resolved_path, limits)
    _assert_unchanged(info)
    return result.text


def extract_text_from_pdf(
    path: str | os.PathLike[str],
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
) -> str:
    """Return PDF text within explicit file, page, and character bounds."""

    limits = PdfLimits(max_file_bytes, max_pages, max_text_chars)
    _info, extracted = _extract_bounded(path, limits)
    return extracted.text


def extract_title(raw_text: str) -> str:
    """Heuristic: the title is usually the first non-empty line(s) before the
    abstract or author block.  We take the first 1-3 non-trivial lines."""
    lines = [ln.strip() for ln in raw_text.split("\n") if ln.strip()]
    # Skip very short header tokens (page numbers, dates)
    title_parts: list[str] = []
    for line in lines[:10]:
        if re.match(r"^(arXiv:|https?://|doi:|\d{4}[\s/])", line, re.I):
            continue
        if len(line) < 5:
            continue
        # Stop at abstract or author-looking lines
        if re.match(r"^abstract\b", line, re.I):
            break
        if "@" in line or re.match(r"^\d+\s+(Department|University|Institute)", line, re.I):
            break
        title_parts.append(line)
        if len(title_parts) >= 3:
            break
    return " ".join(title_parts) if title_parts else "Untitled"


def extract_abstract(raw_text: str) -> str:
    """Look for text between 'Abstract' and the first section heading."""
    match = re.search(
        r"(?:^|\n)\s*Abstract[:\s—\-]*\n?(.*?)(?=\n\s*(?:[I1][\.\)]\s|1\s+Introduction|Introduction\b|\n[A-Z][A-Z ]{3,}\n))",
        raw_text,
        re.I | re.S,
    )
    if match:
        abstract = re.sub(r"\s+", " ", match.group(1)).strip()
        if len(abstract) > 30:
            return abstract
    # Fallback: find "Abstract" and grab the next ~2000 chars
    idx = raw_text.lower().find("abstract")
    if idx != -1:
        chunk = raw_text[idx + len("abstract") : idx + 2500]
        # trim to first heading-like line
        heading_match = re.search(
            r"\n\s*(?:\d+[\.\)]\s+[A-Z]|[IVX]+[\.\)]\s+[A-Z]|[A-Z][A-Z ]{5,}\n)", chunk
        )
        if heading_match:
            chunk = chunk[: heading_match.start()]
        return re.sub(r"\s+", " ", chunk).strip()
    return ""


# ---- Section detection patterns ----
HEADING_PATTERNS = [
    # Roman numeral: "I. INTRODUCTION"
    re.compile(r"^([IVX]+)\.\s+(.+)$", re.M),
    # Numbered: "1. Introduction" or "1 Introduction"
    re.compile(r"^(\d+)[\.\)]\s+([A-Z].+)$", re.M),
    # ALL-CAPS heading on its own line
    re.compile(r"^([A-Z][A-Z ]{4,})$", re.M),
    # Markdown style
    re.compile(r"^(#{1,3})\s+(.+)$", re.M),
]


def _roman_to_int(s: str) -> int:
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    total = 0
    prev = 0
    for ch in reversed(s.upper()):
        v = vals.get(ch, 0)
        if v < prev:
            total -= v
        else:
            total += v
        prev = v
    return total


def extract_sections(raw_text: str) -> list[dict]:
    """Return a list of {heading, level, content} dicts."""
    headings: list[tuple[int, str, int]] = []  # (position, heading_text, level)

    for pattern in HEADING_PATTERNS:
        for m in pattern.finditer(raw_text):
            prefix = m.group(1)
            heading_text = m.group(2) if m.lastindex and m.lastindex >= 2 else m.group(1)
            heading_text = heading_text.strip()

            # Determine level
            if prefix.startswith("#"):
                level = len(prefix)
            elif re.match(r"^[IVX]+$", prefix):
                level = 1
            elif re.match(r"^\d+$", prefix):
                num = int(prefix)
                level = 1 if num < 20 else 2
            else:
                level = 1  # ALL-CAPS

            headings.append((m.start(), heading_text, level))

    if not headings:
        return []

    # Sort by position and deduplicate nearby headings
    headings.sort(key=lambda h: h[0])
    deduped: list[tuple[int, str, int]] = []
    for h in headings:
        if deduped and abs(h[0] - deduped[-1][0]) < 5:
            continue
        deduped.append(h)
    headings = deduped

    sections = []
    for i, (pos, heading, level) in enumerate(headings):
        end = headings[i + 1][0] if i + 1 < len(headings) else len(raw_text)
        # Content starts after the heading line
        line_end = raw_text.find("\n", pos)
        content_start = line_end + 1 if line_end != -1 else pos + len(heading)
        content = raw_text[content_start:end].strip()
        content = re.sub(r"\s+", " ", content)
        sections.append({"heading": heading, "level": level, "content": content})

    return sections


def extract_figures(raw_text: str) -> list[dict]:
    """Extract figure captions."""
    results = []
    pattern = re.compile(
        r"(Fig(?:ure|\.)\s*\d+[a-z]?)[\.\:\s—\-]*(.*?)(?=\n\s*\n|Fig(?:ure|\.)\s*\d|Table\s+\d|$)",
        re.I | re.S,
    )
    for m in pattern.finditer(raw_text):
        label = m.group(1).strip()
        caption = re.sub(r"\s+", " ", m.group(2)).strip()
        if caption:
            results.append({"label": label, "caption": caption})
    return results


def extract_tables(raw_text: str) -> list[dict]:
    """Extract table captions (full table data extraction is best-effort)."""
    results = []
    pattern = re.compile(
        r"(Table\s+\d+)[\.\:\s—\-]*(.*?)(?=\n\s*\n|Table\s+\d|Fig(?:ure|\.)\s*\d|$)",
        re.I | re.S,
    )
    for m in pattern.finditer(raw_text):
        label = m.group(1).strip()
        caption = re.sub(r"\s+", " ", m.group(2)).strip()
        results.append({"label": label, "caption": caption, "rows": []})
    return results


def extract_references(raw_text: str) -> list[str]:
    """Extract numbered references."""
    refs: list[str] = []
    # Find the references section
    ref_match = re.search(r"(?:References|REFERENCES|Bibliography)\s*\n", raw_text)
    if not ref_match:
        return refs
    ref_text = raw_text[ref_match.end() :]
    # Match numbered entries like [1] ... or 1. ...
    entries = re.findall(r"(?:\[\d+\]|\d+\.)\s+(.+?)(?=(?:\[\d+\]|\d+\.)\s|$)", ref_text, re.S)
    for entry in entries[:100]:
        cleaned = re.sub(r"\s+", " ", entry).strip()
        if cleaned:
            refs.append(cleaned)
    return refs


def parse_pdf(
    path: str | os.PathLike[str],
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
) -> dict:
    """Parse a local PDF and return a deterministic, bounded response mapping."""

    limits = PdfLimits(max_file_bytes, max_pages, max_text_chars)
    info, extracted = _extract_bounded(path, limits)
    raw_text = extracted.text
    return {
        "filePath": os.fspath(path),
        "title": extract_title(raw_text),
        "abstract": extract_abstract(raw_text),
        "sections": extract_sections(raw_text),
        "figures": extract_figures(raw_text),
        "tables": extract_tables(raw_text),
        "references": extract_references(raw_text),
        "rawText": raw_text,
        "metadata": {
            "schemaVersion": 1,
            "extractor": extracted.extractor,
            "fileSizeBytes": info.size_bytes,
            "sha256": info.sha256,
            "pageCount": extracted.page_count,
            "textCharacters": len(raw_text),
            "truncated": False,
            "limits": {
                "maxFileBytes": limits.max_file_bytes,
                "maxPages": limits.max_pages,
                "maxTextCharacters": limits.max_text_chars,
            },
        },
    }


class _YamlArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise PdfUsageError(message)


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = _YamlArgumentParser(description=__doc__)
    parser.add_argument("pdf_path", help="local PDF file to parse")
    parser.add_argument(
        "--max-file-bytes", type=_positive_integer, default=DEFAULT_MAX_FILE_BYTES
    )
    parser.add_argument("--max-pages", type=_positive_integer, default=DEFAULT_MAX_PAGES)
    parser.add_argument(
        "--max-text-chars", type=_positive_integer, default=DEFAULT_MAX_TEXT_CHARS
    )
    return parser


def _write_error(exc: Exception) -> None:
    code = exc.code if isinstance(exc, PdfParseError) else "pdf_internal_error"
    payload = {"error": str(exc), "code": code}
    print(
        dumps(payload, sort_keys=True),
        file=sys.stderr,
        end="",
    )


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _build_argument_parser().parse_args(argv)
        result = parse_pdf(
            args.pdf_path,
            max_file_bytes=args.max_file_bytes,
            max_pages=args.max_pages,
            max_text_chars=args.max_text_chars,
        )
        sys.stdout.write(dumps(result, sort_keys=True))
        return 0
    except PdfParseError as exc:
        _write_error(exc)
        return 2 if isinstance(exc, PdfUsageError) else 1
    except ValueError as exc:
        _write_error(PdfUsageError(str(exc)))
        return 2
    except Exception as exc:  # pragma: no cover - last-resort CLI containment
        _write_error(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
