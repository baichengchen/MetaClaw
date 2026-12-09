"""batch_extract_papers.py
Batch-process downloaded PDFs through MetaClaw paper_extractor.
Focuses on RF/sensing/metasurface papers most relevant to MetaClaw.

Usage:
    python batch_extract_papers.py --conf MobiCom --year 2023
    python batch_extract_papers.py --all --min-relevance high
    python batch_extract_papers.py --from-index  # use challenge_index.yaml to find high-relevance
    python batch_extract_papers.py --from-index --dry-run
"""

from __future__ import annotations

import argparse
from metaclaw_core.yaml_io import dumps, write_yaml
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Load .env early — must happen before importing paper_extractor (module-level
# constants like EXTRACTION_MODEL are read at import time).
# ---------------------------------------------------------------------------
def _load_dotenv(env_path: Path) -> None:
    """Minimal .env loader — sets os.environ for KEY=VALUE lines."""
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:  # don't override real env
                os.environ[key] = val

_load_dotenv(Path(__file__).resolve().parent / ".env")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parents[1]
_RUNTIME_DIR = Path(
    os.environ.get(
        "METACLAW_RUNTIME_DIR",
        str(_PROJECT_ROOT / ".metaclaw" / "runtime"),
    )
).expanduser()
_SKILLS_DIR = Path(
    os.environ.get(
        "METACLAW_EXTRACTED_SKILLS_DIR",
        str(_RUNTIME_DIR / "extracted-skills"),
    )
).expanduser()
_MOBILE_PAPERS_DIR = Path(
    os.environ.get(
        "METACLAW_PAPERS_DIR",
        str(Path.home() / "Documents" / "mobilePapers"),
    )
).expanduser()
_BATCH_LOG = Path(
    os.environ.get(
        "METACLAW_BATCH_EXTRACTION_LOG_FILE",
        str(_RUNTIME_DIR / "batch-extraction-log.yaml"),
    )
).expanduser()
MAX_BATCH_LOG_BYTES = 32 * 1024 * 1024

# ---------------------------------------------------------------------------
# Target categories and relevance levels
# ---------------------------------------------------------------------------
TARGET_CATEGORIES = {
    "rf_sensing",
    "ris_phase_design",
    "coverage_optimization",
    "metasurface_design",
    "channel_sensing_modeling",
    "sim_to_real_gap",
}

RELEVANCE_LEVELS = {"high": 2, "medium": 1, "low": 0}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_filename(title: str) -> str:
    """Convert a paper title to a safe lowercase filename stem."""
    # Remove PDF extension if present
    title = re.sub(r"\.pdf$", "", title, flags=re.IGNORECASE)
    # Lowercase, replace non-alphanumeric runs with underscore
    safe = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    # Truncate to 80 chars to keep paths reasonable
    return safe[:80]


def _portable_paper_source(pdf_path: Path) -> str:
    """Return a stable archive-relative paper identifier for retained metadata."""
    parts = list(pdf_path.parts)
    for index, part in enumerate(parts):
        if part.casefold() in {"papers", "mobilepapers"}:
            return "/".join(parts[index:])
    return pdf_path.name


def _find_pdf(entry: Dict[str, Any], base_dir: Path) -> Optional[Path]:
    """Locate the PDF for a challenge_index entry.

    Tries: base_dir/CONF/YEAR/filename, base_dir/CONF/filename, and a
    recursive walk as a last resort.
    """
    raw_filename = str(entry.get("filename") or "").strip()
    filename = raw_filename.replace("\\", "/").rsplit("/", 1)[-1]
    if (
        not filename
        or filename != raw_filename.replace("\\", "/")
        or not filename.lower().endswith(".pdf")
    ):
        return None

    conf = str(entry.get("conf") or "").strip()
    year = str(entry.get("year", ""))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}", conf):
        return None
    if not re.fullmatch(r"20\d{2}", year):
        return None
    base_dir = base_dir.expanduser().resolve(strict=False)

    # Direct structured paths first
    candidates = [
        base_dir / conf / year / filename,
        base_dir / conf.upper() / year / filename,
        base_dir / conf.lower() / year / filename,
        base_dir / conf / filename,
        base_dir / conf.upper() / filename,
    ]
    for c in candidates:
        candidate = c.resolve(strict=False)
        try:
            candidate.relative_to(base_dir)
        except ValueError:
            continue
        if candidate.is_file() and not candidate.is_symlink():
            return candidate

    # Recursive walk (slower, used only as fallback)
    for root, _dirs, files in os.walk(base_dir):
        if filename in files:
            candidate = (Path(root) / filename).resolve(strict=False)
            try:
                candidate.relative_to(base_dir)
            except ValueError:
                continue
            if candidate.is_file() and not candidate.is_symlink():
                return candidate

    return None


def _load_challenge_index(base_dir: Path) -> List[Dict[str, Any]]:
    """Load the bounded index belonging to the requested papers directory."""
    from challenge_miner import load_index

    return load_index(base_dir.expanduser().resolve(strict=False) / "challenge_index.yaml")


def _write_batch_log(log: List[Dict[str, Any]], output_path: Path) -> None:
    """Atomically publish a bounded batch log outside packaged source files."""
    encoded = dumps(log, max_bytes=MAX_BATCH_LOG_BYTES).encode("utf-8")
    if len(encoded) > MAX_BATCH_LOG_BYTES:
        raise ValueError(f"Batch log exceeds the {MAX_BATCH_LOG_BYTES}-byte limit")

    if output_path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("New batch logs require a .yaml or .yml destination")
    output_path = output_path.expanduser().resolve(strict=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.is_symlink():
        raise ValueError("Batch log output must not be a symbolic link")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _filter_entries(
    entries: List[Dict[str, Any]],
    min_relevance: str = "high",
    conf: Optional[str] = None,
    year: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Filter challenge index entries by relevance, category, conf, and year."""
    min_level = RELEVANCE_LEVELS.get(min_relevance.lower(), 1)
    result = []
    for e in entries:
        rel = e.get("metaclaw_relevance", "low")
        rel_level = RELEVANCE_LEVELS.get(rel, 0)
        if rel_level < min_level:
            continue
        if e.get("category", "") not in TARGET_CATEGORIES:
            continue
        if conf and e.get("conf", "").upper() != conf.upper():
            continue
        if year and e.get("year") != year:
            continue
        result.append(e)
    return result


def _skill_path(entry: Dict[str, Any]) -> Path:
    """Return the expected output skill YAML path for an entry."""
    title = entry.get("title_from_file") or entry.get("filename", "unknown")
    safe = _safe_filename(title)
    return _SKILLS_DIR / f"{safe}.yaml"


def _skill_exists(entry: Dict[str, Any]) -> bool:
    path = _skill_path(entry)
    return path.exists() or path.with_suffix(".json").exists()


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_to_skill_yaml(pdf_path: Path, output_path: Path) -> Dict[str, Any]:
    """Call paper_extractor to extract a skill YAML from a PDF.

    Returns a result dict with keys: status, skill_path, errors.
    """
    # Import paper_extractor from the same package directory
    sys.path.insert(0, str(_SCRIPT_DIR))
    try:
        import paper_extractor as pe
    except ImportError as e:
        return {"status": "error", "skill_path": None, "errors": [f"Import error: {e}"]}

    # paper_extractor expects text; read PDF via its internal _read_pdf if available,
    # or use a direct text extraction approach
    pdf_text = _read_pdf_text(pdf_path)
    if not pdf_text:
        return {"status": "error", "skill_path": None, "errors": ["Could not extract text from PDF"]}

    try:
        canonical, errors = pe.extract_and_validate(pdf_text)
    except Exception as e:
        return {"status": "error", "skill_path": None, "errors": [str(e)]}

    if canonical is None:
        return {"status": "error", "skill_path": None, "errors": errors or ["Extraction returned None"]}

    # Wrap in a skill YAML envelope
    skill = {
        "skill_source": "batch_extracted",
        "pdf_path": _portable_paper_source(pdf_path),
        "extraction_timestamp": datetime.now(timezone.utc).isoformat(),
        "extraction_errors": errors,
        "canonical_ir": canonical,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(output_path, skill, overwrite=True)

    return {
        "status": "ok" if not errors else "ok_with_warnings",
        "skill_path": str(output_path),
        "errors": errors,
    }


# Import-name compatibility; only YAML destinations can be written.
extract_to_skill_json = extract_to_skill_yaml


def _read_pdf_text(pdf_path: Path) -> str:
    """Extract text from a PDF using pypdf/PyPDF2 or pdfplumber if available."""
    # Try pypdf first (modern)
    try:
        import pypdf
        reader = pypdf.PdfReader(str(pdf_path))
        pages = [page.extract_text() or "" for page in reader.pages[:20]]
        return "\n".join(pages)
    except ImportError:
        pass

    # Try PyPDF2 (legacy)
    try:
        import PyPDF2
        with open(pdf_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            pages = [page.extract_text() or "" for page in reader.pages[:20]]
        return "\n".join(pages)
    except ImportError:
        pass

    # Try pdfplumber
    try:
        import pdfplumber
        with pdfplumber.open(str(pdf_path)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages[:20]]
        return "\n".join(pages)
    except ImportError:
        pass

    return ""


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_batch(
    entries: List[Dict[str, Any]],
    base_dir: Path,
    dry_run: bool = False,
    log_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Process each entry: find PDF, extract, log results."""
    _SKILLS_DIR.mkdir(parents=True, exist_ok=True)

    log: List[Dict[str, Any]] = []
    total = len(entries)

    for idx, entry in enumerate(entries, 1):
        title = entry.get("title_from_file") or entry.get("filename", "unknown")
        skill_out = _skill_path(entry)
        label = f"[{idx}/{total}] {title[:60]}{'...' if len(title) > 60 else ''}"

        # Skip if already extracted
        if skill_out.exists():
            print(f"  SKIP  {label}  (already exists: {skill_out.name})")
            log.append({
                "filename": entry.get("filename"),
                "title": title,
                "conf": entry.get("conf"),
                "year": entry.get("year"),
                "category": entry.get("category"),
                "relevance": entry.get("metaclaw_relevance"),
                "status": "skipped_exists",
                "skill_path": str(skill_out),
                "errors": [],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            continue

        pdf_path = _find_pdf(entry, base_dir)
        if not pdf_path:
            print(f"  MISS  {label}  (PDF not found)")
            log.append({
                "filename": entry.get("filename"),
                "title": title,
                "conf": entry.get("conf"),
                "year": entry.get("year"),
                "category": entry.get("category"),
                "relevance": entry.get("metaclaw_relevance"),
                "status": "pdf_not_found",
                "skill_path": None,
                "errors": ["PDF file not found on disk"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            continue

        if dry_run:
            print(f"  DRY   {label}")
            print(f"          PDF  : {pdf_path}")
            print(f"          OUT  : {skill_out}")
            log.append({
                "filename": entry.get("filename"),
                "title": title,
                "conf": entry.get("conf"),
                "year": entry.get("year"),
                "category": entry.get("category"),
                "relevance": entry.get("metaclaw_relevance"),
                "status": "dry_run",
                "skill_path": str(skill_out),
                "pdf_path": str(pdf_path),
                "errors": [],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            continue

        # Live extraction
        print(f"  EXTRACT {label}  → {skill_out.name}")
        result = extract_to_skill_yaml(pdf_path, skill_out)
        status = result.get("status", "error")
        errors = result.get("errors", [])

        if status == "ok":
            print(f"          OK  → {skill_out.name}")
        elif status == "ok_with_warnings":
            print(f"          WARN → {skill_out.name}  ({', '.join(errors[:2])})")
        else:
            print(f"          ERR  ({', '.join(str(e) for e in errors[:2])})")

        log.append({
            "filename": entry.get("filename"),
            "title": title,
            "conf": entry.get("conf"),
            "year": entry.get("year"),
            "category": entry.get("category"),
            "relevance": entry.get("metaclaw_relevance"),
            "status": status,
            "skill_path": result.get("skill_path"),
            "pdf_path": str(pdf_path),
            "errors": errors,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    # Write log
    if not dry_run:
        batch_log_path = Path(log_path) if log_path is not None else _BATCH_LOG
        _write_batch_log(log, batch_log_path)
        print(f"\nBatch log written to {batch_log_path}")

    return log


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-extract MetaClaw-relevant papers to skill YAMLs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--from-index", action="store_true",
                        help="Use challenge_index.yaml to find high/medium relevance papers")
    parser.add_argument("--all", action="store_true",
                        help="Process all entries in challenge_index.yaml (ignores category filter)")
    parser.add_argument("--conf", type=str, default=None,
                        help="Filter by conference name (e.g. MobiCom, NSDI)")
    parser.add_argument("--year", type=int, default=None,
                        help="Filter by year (e.g. 2023)")
    parser.add_argument("--min-relevance", type=str, default="high",
                        choices=["high", "medium", "low"],
                        help="Minimum metaclaw_relevance level (default: high)")
    parser.add_argument("--dry-run", action="store_true",
                        help="List what would be extracted without actually doing it")
    parser.add_argument("--papers-dir", type=str, default=str(_MOBILE_PAPERS_DIR),
                        help=f"Path to papers directory (default: {_MOBILE_PAPERS_DIR})")
    args = parser.parse_args()

    base_dir = Path(args.papers_dir).expanduser().resolve(strict=False)
    index_path = base_dir / "challenge_index.yaml"

    # Load index
    try:
        entries = _load_challenge_index(base_dir)
    except (OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    # Filter entries
    if args.all:
        filtered = [e for e in entries
                    if RELEVANCE_LEVELS.get(e.get("metaclaw_relevance","low"), 0)
                       >= RELEVANCE_LEVELS.get(args.min_relevance, 1)]
        if args.conf:
            filtered = [e for e in filtered if e.get("conf","").upper() == args.conf.upper()]
        if args.year:
            filtered = [e for e in filtered if e.get("year") == args.year]
    else:
        # Default: from-index mode applies category filter
        filtered = _filter_entries(
            entries,
            min_relevance=args.min_relevance,
            conf=args.conf,
            year=args.year,
        )

    if not filtered:
        print("No matching papers found with the given filters.")
        sys.exit(0)

    mode_label = "DRY RUN - " if args.dry_run else ""
    print(f"\n{mode_label}Batch extract: {len(filtered)} papers")
    print(f"  Index  : {index_path}")
    print(f"  PDFs   : {base_dir}")
    print(f"  Skills : {_SKILLS_DIR}")
    print(f"  Filter : relevance >= {args.min_relevance}"
          + (f", conf={args.conf}" if args.conf else "")
          + (f", year={args.year}" if args.year else "")
          + ("\n  Categories: " + ", ".join(sorted(TARGET_CATEGORIES)) if not args.all else ""))
    print()

    log = run_batch(filtered, base_dir, dry_run=args.dry_run)

    # Summary
    statuses: Dict[str, int] = {}
    for entry in log:
        s = entry.get("status", "unknown")
        statuses[s] = statuses.get(s, 0) + 1

    print("\nSummary:")
    for s, count in sorted(statuses.items()):
        print(f"  {s:25s}: {count}")


if __name__ == "__main__":
    main()
