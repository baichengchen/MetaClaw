#!/usr/bin/env python3
"""Download mobile systems conference papers/proceedings into a local archive.

This script is manifest-first:
- it prefers publicly accessible proceedings PDFs when available
- it downloads direct public paper PDFs from official conference sites
- it records ACM DL / Cloudflare blocks instead of silently failing

Output layout:
  <root>/<conference>/<year>/
    manifest.json
    *.pdf
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from urllib.parse import urljoin

import requests


DEFAULT_ROOT = Path(
    os.environ.get(
        "METACLAW_PAPERS_DIR",
        str(Path.home() / "Documents" / "mobilePapers"),
    )
).expanduser()
YEARS = list(range(2016, 2027))
CONFERENCES = ("nsdi", "mobicom", "mobisys", "sensys", "sigcomm")

SOURCE_PAGE_CANDIDATES: Dict[str, List[str]] = {
    "mobicom": [
        "https://www.sigmobile.org/mobicom/{year}/program.php",
        "https://www.sigmobile.org/mobicom/{year}/program.html",
        "https://www.sigmobile.org/mobicom/{year}/program/",
    ],
    "mobisys": [
        "https://www.sigmobile.org/mobisys/{year}/program.php",
        "https://www.sigmobile.org/mobisys/{year}/program/",
        "https://www.sigmobile.org/mobisys/{year}/program.html",
    ],
    "sensys": [
        "https://sensys.acm.org/{year}/program/",
        "https://sensys.acm.org/{year}/program/index.html",
        "https://sensys.acm.org/{year}/program.html",
    ],
    "sigcomm": [
        "https://conferences.sigcomm.org/sigcomm/{year}/program.php",
        "https://conferences.sigcomm.org/sigcomm/{year}/program/papers-info/",
        "https://conferences.sigcomm.org/sigcomm/{year}/program/",
    ],
    "nsdi": [
        "https://www.usenix.org/conference/nsdi{yy}/technical-sessions",
        "https://www.usenix.org/conference/nsdi{yy}/technical-sessions/",
    ],
}

# User-provided or explicitly known proceedings hints. These are attempted first.
PROCEEDINGS_HINTS: Dict[tuple[str, int], List[str]] = {
    ("mobicom", 2025): ["https://dl.acm.org/doi/epdf/10.1145/3680207"],
}

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0 Safari/537.36"
    )
}

DOI_RE = re.compile(r"10\.1145/\d+(?:\.\d+)?")
PROCEEDINGS_DBLP_RE = re.compile(r"10\.1145/(\d+)")
ANCILLARY_PDF_MARKERS = (
    "slides",
    "slide",
    "program.pdf",
    "cover.pdf",
    "proceedings_cover",
    "contents.pdf",
    "message.pdf",
    "organizers",
    "errata",
    "flyer",
    "social",
    "poster",
    "tutorial",
    "privacypolicy",
    "app.pdf",
    "program-book",
)


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        if tag.lower() != "a":
            return
        href = dict(attrs).get("href")
        if href:
            self.links.append(href)


def normalize_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    text = re.sub(r"_+", "_", text).strip("._")
    return text or "file"


def source_candidates(conf: str, year: int) -> Iterable[str]:
    for pattern in SOURCE_PAGE_CANDIDATES[conf]:
        yield pattern.format(year=year, yy=str(year)[2:])


def fetch_text(session: requests.Session, url: str, timeout: int = 30) -> tuple[Optional[str], Optional[str]]:
    try:
        response = session.get(url, timeout=timeout, headers=REQUEST_HEADERS)
    except Exception as exc:
        return None, str(exc)
    if response.status_code != 200:
        return None, f"HTTP {response.status_code}"
    if "text/html" not in (response.headers.get("content-type") or ""):
        return None, f"not-html:{response.headers.get('content-type')}"
    return response.text, None


def fetch_source_page(session: requests.Session, conf: str, year: int) -> tuple[Optional[str], Optional[str], List[dict]]:
    attempts: List[dict] = []
    for candidate in source_candidates(conf, year):
        html, error = fetch_text(session, candidate)
        attempts.append({"url": candidate, "error": error})
        if html:
            return candidate, html, attempts
    return None, None, attempts


def extract_links(base_url: str, html: str) -> List[str]:
    parser = LinkParser()
    parser.feed(html)
    links = [urljoin(base_url, href) for href in parser.links]
    deduped: List[str] = []
    seen = set()
    for link in links:
        if link in seen:
            continue
        seen.add(link)
        deduped.append(link)
    return deduped


def is_pdf_like(url: str) -> bool:
    lower = url.lower()
    return ".pdf" in lower or "/doi/pdf/" in lower or "/doi/epdf/" in lower


def classify_link(url: str) -> str:
    lower = url.lower()
    if "usenix.org" in lower and "full_proceedings" in lower:
        return "proceedings_pdf"
    if lower.endswith(".pdf") and "dl.acm.org" not in lower:
        return "direct_pdf"
    if "/doi/pdf/" in lower or "/doi/epdf/" in lower:
        return "acm_pdf"
    if "authorize?" in lower or "/doi/" in lower or "doi.org/" in lower:
        return "doi_or_landing"
    return "other"


def is_ancillary_pdf(url: str) -> bool:
    lower = url.lower()
    return any(marker in lower for marker in ANCILLARY_PDF_MARKERS)


def derive_proceedings_epdf(links: Iterable[str]) -> List[str]:
    proceedings: List[str] = []
    seen = set()
    for link in links:
        match = DOI_RE.search(link)
        if not match:
            continue
        doi = match.group(0)
        proceedings_match = PROCEEDINGS_DBLP_RE.search(doi)
        if not proceedings_match:
            continue
        proceedings_doi = f"10.1145/{proceedings_match.group(1)}"
        epdf = f"https://dl.acm.org/doi/epdf/{proceedings_doi}"
        if epdf not in seen:
            seen.add(epdf)
            proceedings.append(epdf)
    return proceedings


def rank_candidates(conf: str, year: int, links: List[str]) -> List[dict]:
    candidates: List[dict] = []
    seen = set()

    for hint in PROCEEDINGS_HINTS.get((conf, year), []):
        candidates.append({"url": hint, "kind": "proceedings_hint", "priority": 0})
        seen.add(hint)

    if conf == "nsdi":
        proceedings_links = [
            link
            for link in links
            if "full_proceedings" in link.lower() or "full-proceedings" in link.lower()
        ]
        proceedings_links.sort(key=lambda link: ("interior" in link.lower(), link))
        if proceedings_links:
            preferred = proceedings_links[0]
            if preferred not in seen:
                candidates.append({"url": preferred, "kind": "proceedings_pdf", "priority": 1})
                seen.add(preferred)

    for link in derive_proceedings_epdf(links):
        if link not in seen:
            candidates.append({"url": link, "kind": "derived_proceedings_epdf", "priority": 2})
            seen.add(link)

    for link in links:
        if not is_pdf_like(link):
            continue
        if is_ancillary_pdf(link):
            continue
        if link in seen:
            continue
        kind = classify_link(link)
        priority = 3 if kind == "direct_pdf" else 4
        candidates.append({"url": link, "kind": kind, "priority": priority})
        seen.add(link)

    candidates.sort(key=lambda item: (item["priority"], item["url"]))
    return candidates


def suggested_filename(conf: str, year: int, candidate: dict, index: int) -> str:
    url = candidate["url"]
    kind = candidate["kind"]
    if kind in {"proceedings_hint", "proceedings_pdf", "derived_proceedings_epdf"}:
        return f"{conf}_{year}_proceedings.pdf"

    tail = Path(url.split("?", 1)[0]).name
    if tail.lower().endswith(".pdf"):
        return normalize_name(tail)
    return f"{conf}_{year}_{index:03d}.pdf"


def download_pdf(session: requests.Session, url: str, destination: Path) -> dict:
    try:
        response = session.get(url, timeout=60, headers=REQUEST_HEADERS, stream=True)
    except Exception as exc:
        return {"status": "error", "error": str(exc)}

    content_type = response.headers.get("content-type") or ""
    if response.status_code != 200:
        return {"status": "blocked", "error": f"HTTP {response.status_code}", "content_type": content_type}

    first_chunk = b""
    chunks: List[bytes] = []
    try:
        for chunk in response.iter_content(chunk_size=65536):
            if not chunk:
                continue
            if not first_chunk:
                first_chunk = chunk
            chunks.append(chunk)
    finally:
        response.close()

    if not first_chunk.startswith(b"%PDF"):
        preview = first_chunk[:80].decode("utf-8", errors="replace")
        return {
            "status": "blocked",
            "error": "response is not a PDF",
            "content_type": content_type,
            "preview": preview,
        }

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        for chunk in chunks:
            handle.write(chunk)

    return {
        "status": "downloaded",
        "bytes": destination.stat().st_size,
        "content_type": content_type,
        "path": str(destination),
    }


def process_year(session: requests.Session, root: Path, conf: str, year: int, delay_sec: float) -> dict:
    out_dir = root / conf / str(year)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_url, html, attempts = fetch_source_page(session, conf, year)
    manifest = {
        "conference": conf,
        "year": year,
        "root": str(out_dir),
        "source_page": source_url,
        "source_attempts": attempts,
        "status": "no_source_page" if not html else "scanned",
        "candidates": [],
    }

    if not html or not source_url:
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    links = extract_links(source_url, html)
    candidates = rank_candidates(conf, year, links)
    manifest["candidate_count"] = len(candidates)

    for index, candidate in enumerate(candidates, start=1):
        filename = suggested_filename(conf, year, candidate, index)
        result = download_pdf(session, candidate["url"], out_dir / filename)
        entry = {
            "url": candidate["url"],
            "kind": candidate["kind"],
            "priority": candidate["priority"],
            "filename": filename,
            **result,
        }
        manifest["candidates"].append(entry)
        if delay_sec > 0:
            time.sleep(delay_sec)

    downloaded = [item for item in manifest["candidates"] if item.get("status") == "downloaded"]
    blocked = [item for item in manifest["candidates"] if item.get("status") != "downloaded"]
    manifest["downloaded_count"] = len(downloaded)
    manifest["blocked_count"] = len(blocked)
    if downloaded:
        manifest["status"] = "downloaded_partial" if blocked else "downloaded_all_candidates"
    else:
        manifest["status"] = "blocked_or_missing"

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def aggregate_summary(root: Path, manifests: List[dict]) -> None:
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": str(root),
        "total_years": len(manifests),
        "downloaded_years": sum(1 for item in manifests if item.get("downloaded_count", 0) > 0),
        "blocked_years": sum(1 for item in manifests if item.get("downloaded_count", 0) == 0),
        "downloaded_files": sum(item.get("downloaded_count", 0) for item in manifests),
        "blocked_candidates": sum(item.get("blocked_count", 0) for item in manifests),
        "years": manifests,
    }
    (root / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download NSDI/MobiCom/MobiSys/SenSys/SIGCOMM papers")
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help="Output root directory")
    parser.add_argument("--conference", action="append", choices=CONFERENCES, help="Conference(s) to process")
    parser.add_argument("--year", type=int, action="append", help="Specific year(s) to process")
    parser.add_argument("--delay-sec", type=float, default=0.5, help="Delay between download attempts")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.root)
    conferences = args.conference or list(CONFERENCES)
    years = args.year or YEARS

    session = requests.Session()
    manifests: List[dict] = []

    for conf in conferences:
        for year in years:
            print(f"[scan] {conf} {year}", flush=True)
            manifest = process_year(session, root, conf, year, args.delay_sec)
            manifests.append(
                {
                    "conference": conf,
                    "year": year,
                    "status": manifest.get("status"),
                    "source_page": manifest.get("source_page"),
                    "downloaded_count": manifest.get("downloaded_count", 0),
                    "blocked_count": manifest.get("blocked_count", 0),
                    "candidate_count": manifest.get("candidate_count", 0),
                }
            )

    aggregate_summary(root, manifests)
    print(f"[done] wrote archive manifest to {root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
