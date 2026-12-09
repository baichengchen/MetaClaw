"""Dependency-free bibliography import planning and reversible local application.

The importer preserves supplied classifications and source snapshots. It does
not retrieve papers, classify their methods, or resolve ambiguous versions.
Run ``python -m metaclaw_core.research_catalog --help`` for the local CLI.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime, timezone
from difflib import SequenceMatcher
from metaclaw_core.yaml_io import loads, dumps, read_yaml, write_yaml, YamlError
import os
from pathlib import Path
import re
import tempfile
from typing import Any
import unicodedata
from urllib.parse import unquote, urldefrag, urlsplit


MAX_INPUT_BYTES = 128 * 1024 * 1024
MAX_RECORDS = 100_000
ARRAY_FIELDS = frozenset({
    "authors", "taxonomy", "subcategories", "hierarchy_paths", "tags", "methods",
    "hardware", "frequency_bands", "applications",
})
FACET_FIELDS = ARRAY_FIELDS - {"authors"}
FLAG_FIELDS = frozenset({
    "agentic", "usesLLM", "inverse_design", "generative_design",
    "reinforcement_learning", "differentiable_em", "topology_optimization",
    "bayesian_optimization", "evolutionary_optimization", "physics_informed_ml",
    "neural_surrogate", "metasurface", "metamaterial", "antenna", "rf",
    "microwave", "mmwave", "sub_thz", "thz", "optical", "sensing",
    "communication", "beamforming", "radar", "imaging", "localization",
    "security", "biomedical", "wearable", "satellite", "cross_medium", "underwater",
})
BOOLEAN_FIELDS = FLAG_FIELDS | {"authors_complete"}
PLAN_SCHEMA = "metaclaw.research-import-plan/1"


class CatalogError(ValueError):
    """A malformed input or stale application target cannot be imported."""


def read_data(path: Path | str) -> Any:
    """Read owned YAML or retained legacy flow text without modifying inputs."""
    try:
        return read_yaml(path, max_bytes=MAX_INPUT_BYTES)
    except YamlError as exc:
        raise CatalogError(str(exc)) from exc


# Retained import name for historical tooling. All new commands use read_data.
read_json = read_data


def normalize_doi(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    value = unquote(unicodedata.normalize("NFKC", value)).strip()
    for _ in range(3):
        value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)", "", value, flags=re.I).strip()
    value = re.sub(r"\s+", "", value).casefold()
    return value if re.fullmatch(r"10\.\d{4,9}/\S+", value) else ""


def normalize_arxiv(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    value = unquote(value).strip().casefold()
    value = re.sub(r"^(?:https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/|arxiv\s*:\s*)", "", value)
    value = re.sub(r"\.pdf$", "", value)
    value = re.sub(r"v\d+$", "", value)
    modern = re.fullmatch(r"\d{2}(?:0[1-9]|1[0-2])\.\d{4,5}", value)
    legacy = re.fullmatch(r"[a-z][a-z0-9.-]*/\d{2}(?:0[1-9]|1[0-2])\d{3}", value)
    return value if modern or legacy else ""


def normalize_title(value: str) -> str:
    """Normalize typography while retaining scientific symbols and numerals."""
    text = unicodedata.normalize("NFKC", value).casefold()
    text = text.translate(str.maketrans({
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    }))
    return re.sub(r"\s+", " ", re.sub(r"\s*([:;,])\s*", r"\1", text)).strip()


def read_csv_records(path: Path | str) -> list[dict[str, Any]]:
    path = Path(path)
    if path.stat().st_size > MAX_INPUT_BYTES:
        raise CatalogError("CSV input exceeds the size limit.")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise CatalogError("CSV must have distinct named columns.")
        records = []
        for row_number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise CatalogError(f"CSV row {row_number} has a different column count.")
            record = {}
            for key, value in row.items():
                if key in ARRAY_FIELDS:
                    record[key] = value.split("; ") if value else []
                elif key in BOOLEAN_FIELDS:
                    if value not in {"", "true", "false"}:
                        raise CatalogError(f"CSV row {row_number}: {key} must be true, false, or blank.")
                    record[key] = {"": None, "true": True, "false": False}[value]
                elif key == "year":
                    try:
                        record[key] = int(value) if value else None
                    except ValueError as exc:
                        raise CatalogError(f"CSV row {row_number}: invalid year.") from exc
                else:
                    record[key] = value if value else None
            records.append(record)
            if len(records) > MAX_RECORDS:
                raise CatalogError("CSV record limit exceeded.")
    return records


def validate_records(records: Any, *, incoming: bool = True) -> None:
    if not isinstance(records, list) or len(records) > MAX_RECORDS:
        raise CatalogError("Papers must be a bounded YAML sequence.")
    seen = set()
    for index, paper in enumerate(records, 1):
        if not isinstance(paper, dict):
            raise CatalogError(f"Paper {index} must be an object.")
        for key in ("id", "title"):
            if not isinstance(paper.get(key), str) or not paper[key].strip():
                raise CatalogError(f"Paper {index} requires a nonempty {key}.")
        if not incoming and paper["id"] in seen:
            raise CatalogError(f"Existing catalog has duplicate internal ID: {paper['id']}")
        seen.add(paper["id"])
        if incoming and paper.get("schema_version") != "3.0":
            raise CatalogError(f"Paper {index} must declare schema_version 3.0.")
        for key in ARRAY_FIELDS:
            if key in paper and (not isinstance(paper[key], list) or
                                 not all(isinstance(value, str) for value in paper[key])):
                raise CatalogError(f"Paper {index}: {key} must be an array of strings.")
        for key in BOOLEAN_FIELDS:
            if key in paper and paper[key] is not None and type(paper[key]) is not bool:
                raise CatalogError(f"Paper {index}: {key} must be Boolean or null.")
        if paper.get("year") is not None and type(paper["year"]) is not int:
            raise CatalogError(f"Paper {index}: year must be an integer or null.")


def hierarchy_nodes(navigation: dict[str, Any]) -> list[tuple[str, ...]]:
    """Flatten all supplied roots, groups and leaves with complete path keys."""
    nodes: list[tuple[str, ...]] = []
    def add(label: Any, prefix: tuple[str, ...]) -> tuple[str, ...]:
        if not isinstance(label, str) or not label.strip() or " > " in label:
            raise CatalogError("Hierarchy labels must be nonempty path segments.")
        path = (*prefix, label)
        if path in nodes:
            raise CatalogError("Duplicate hierarchy path: " + " > ".join(path))
        nodes.append(path)
        return path
    def walk(value: Any, prefix: tuple[str, ...] = ()) -> None:
        if len(prefix) > 32:
            raise CatalogError("Hierarchy exceeds 32 levels.")
        if isinstance(value, dict):
            for label, children in value.items():
                walk(children, add(label, prefix))
        elif isinstance(value, list):
            for child in value:
                if isinstance(child, str):
                    add(child, prefix)
                else:
                    walk(child, prefix)
        elif value is not None:
            raise CatalogError("Hierarchy children must be objects, arrays, or null.")
    if not isinstance(navigation, dict) or not isinstance(navigation.get("hierarchy"), dict):
        raise CatalogError("Navigation requires a hierarchy object.")
    walk(navigation["hierarchy"])
    if navigation.get("top_level", []) != [path[0] for path in nodes if len(path) == 1]:
        raise CatalogError("Navigation top_level must match hierarchy roots in order.")
    return nodes


def paper_paths(paper: dict[str, Any]) -> set[tuple[str, ...]]:
    paths = {tuple(part.strip() for part in value.split(" > "))
             for value in paper.get("hierarchy_paths", []) if value.strip()}
    paths.update((label,) for label in paper.get("taxonomy", []))
    return paths


def hierarchy_counts(papers: list[dict[str, Any]], navigation: dict[str, Any]) -> dict[str, int]:
    return {" > ".join(node): len({paper["id"] for paper in papers
            if any(path[:len(node)] == node for path in paper_paths(paper))})
            for node in hierarchy_nodes(navigation)}


def input_statistics(papers: list[dict[str, Any]]) -> dict[str, Any]:
    years = [p["year"] for p in papers if type(p.get("year")) is int]
    return {
        "record_count": len(papers),
        "unique_titles": len({normalize_title(p["title"]) for p in papers}),
        "unique_nonempty_dois": len({normalize_doi(p.get("doi")) for p in papers if p.get("doi")}),
        "pre_2020": sum(year < 2020 for year in years),
        "year_min": min(years, default=None), "year_max": max(years, default=None),
        "primary_category_counts": dict(Counter(p.get("primary_category") for p in papers if p.get("primary_category"))),
        "multi_label_category_counts": dict(Counter(label for p in papers for label in set(p.get("taxonomy", [])))),
        "year_group_counts": dict(Counter(p.get("year_group") for p in papers if p.get("year_group"))),
        "year_counts": dict(Counter(str(year) for year in years)),
        "venue_counts": dict(Counter(p.get("venue") for p in papers if p.get("venue"))),
        "publication_status_counts": dict(Counter(p.get("status") for p in papers if p.get("status"))),
        # A reference fragment identifies a citation on a source page, not an
        # additional source bibliography. Preserve each full URL in the record.
        "source_count": len({urldefrag(p["source_url"])[0] for p in papers if p.get("source_url")}),
        "csv_columns": len(set().union(*(p.keys() for p in papers))),
    }


def check_input_statistics(papers: list[dict[str, Any]], expected: dict[str, Any]) -> dict[str, Any]:
    actual = input_statistics(papers)
    return {"actual": actual, "discrepancies": [
        {"field": key, "expected": value, "actual": actual.get(key)}
        for key, value in expected.items() if actual.get(key) != value
    ]}


def _unique_extend(target: list[Any], values: list[Any]) -> None:
    for value in values:
        if value not in target:
            target.append(deepcopy(value))


def _authors(paper: dict[str, Any]) -> list[str]:
    names = paper.get("authors") or paper.get("imported_metadata", {}).get("authors") or []
    if isinstance(names, str):
        names = names.split(";")
    return [name.strip() for name in names if name.strip() and
            normalize_title(name).replace(".", "") != "et al"]


def _author_key(name: str) -> tuple[str, str]:
    words = re.findall(r"[^\W\d_]+", unicodedata.normalize("NFKC", name).casefold())
    return (words[-1], words[0][:1]) if words else ("", "")


def _corroboration(existing: dict[str, Any], incoming: dict[str, Any]) -> tuple[bool, str]:
    old_year, new_year = existing.get("year"), incoming.get("year")
    if old_year is not None and new_year is not None and old_year != new_year:
        return False, "publication_year_conflict"
    old_authors, new_authors = _authors(existing), _authors(incoming)
    if old_authors and new_authors:
        if not {_author_key(name) for name in old_authors} & {_author_key(name) for name in new_authors}:
            return False, "author_conflict"
        return True, "author_and_available_year"
    return (True, "publication_year") if old_year is not None and old_year == new_year else (False, "insufficient_title_corroboration")


def _preprint(paper: dict[str, Any]) -> bool:
    return str(paper.get("status") or paper.get("publication_status") or "").casefold() == "preprint"


def _identity_conflict(existing: dict[str, Any], incoming: dict[str, Any]) -> str | None:
    for key, normalize in (("doi", normalize_doi), ("arxiv_id", normalize_arxiv)):
        old, new = normalize(existing.get(key)), normalize(incoming.get(key))
        if old and new and old != new:
            return key + "_conflict"
    if _preprint(existing) != _preprint(incoming) and (_preprint(existing) or _preprint(incoming)):
        return "preprint_and_published_versions"
    return None


def _titles(paper: dict[str, Any]) -> set[str]:
    return {normalize_title(value) for value in [paper["title"], *paper.get("aliases", [])] if isinstance(value, str)}


def _match(papers: list[dict[str, Any]], incoming: dict[str, Any], batch_id: str,
           row_number: int) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str]:
    # An exact retained row gives a stable identity even for an unresolved version.
    retained = [p for p in papers if any(record.get("batch_id") == batch_id and
                record.get("row_number") == row_number and record.get("record") == incoming
                for record in p.get("source_records", []))]
    if len(retained) == 1:
        return retained[0], [], "retained_source_row"
    for key, normalize in (("doi", normalize_doi), ("arxiv_id", normalize_arxiv)):
        identity = normalize(incoming.get(key))
        candidates = [p for p in papers if identity and normalize(p.get(key)) == identity]
        if candidates:
            if len(candidates) > 1:
                return None, candidates, "ambiguous_" + key
            conflict = _identity_conflict(candidates[0], incoming)
            return (None, candidates, conflict) if conflict else (candidates[0], [], key)
    title = normalize_title(incoming["title"])
    candidates = [p for p in papers if title in _titles(p)]
    if candidates:
        if len(candidates) > 1:
            return None, candidates, "ambiguous_title"
        candidate = candidates[0]
        conflict = _identity_conflict(candidate, incoming)
        if conflict:
            return None, candidates, conflict
        corroborated, reason = _corroboration(candidate, incoming)
        return (candidate, [], "title_" + reason) if corroborated else (None, candidates, reason)
    collisions = [p for p in papers if p["id"] == incoming["id"] or
                  incoming.get("slug") and p.get("slug") == incoming["slug"]]
    if collisions:
        return None, collisions, "internal_id_or_slug_conflict"
    suggestions = [p for p in papers if len(title) > 30 and
                   SequenceMatcher(None, normalize_title(p["title"]), title, autojunk=False).ratio() >= 0.97]
    return None, suggestions, "fuzzy_title_suggestion" if suggestions else "new_record"


def _url_type(url: str) -> str | None:
    parsed = urlsplit(url)
    if parsed.hostname in {"doi.org", "dx.doi.org"}:
        return "doi"
    if parsed.hostname in {"arxiv.org", "www.arxiv.org"}:
        return "preprint"
    return None


def _merge(existing: dict[str, Any], incoming: dict[str, Any], batch_id: str) -> None:
    original_authors = _authors(existing)
    keep_authors = bool(original_authors) and len(original_authors) >= len(_authors(incoming))
    old_url = existing.get("url")
    for key, value in incoming.items():
        current = existing.get(key)
        if key == "id":
            if value != existing["id"]:
                _unique_extend(existing.setdefault("id_aliases", []), [value])
            continue
        if key in FACET_FIELDS:
            _unique_extend(existing.setdefault(key, []), value)
            continue
        if key in FLAG_FIELDS:
            if current is None or value is True and current is False:
                existing[key] = value
            if type(current) is bool and type(value) is bool and current != value:
                _unique_extend(existing.setdefault("metadata_conflicts", []), [{
                    "batch_id": batch_id, "field": key, "existing": current,
                    "incoming": value, "resolution": "positive_classification_preserved",
                }])
            continue
        if key in {"authors", "authors_display", "authors_complete"} and keep_authors:
            # Do not put a truncated imported display above a richer author list.
            if key == "authors" and current is None:
                existing[key] = deepcopy(original_authors)
            elif key in {"authors_display", "authors_complete"} and not current:
                if incoming.get("authors") == original_authors:
                    existing[key] = deepcopy(value)
            continue
        if key == "url_type" and old_url and old_url != incoming.get("url"):
            if not current and _url_type(old_url):
                existing[key] = _url_type(old_url)
            continue
        if current is None or current == "" or current == []:
            existing[key] = deepcopy(value)
        elif current != value and value is not None and value != "" and value != []:
            if key == "title":
                _unique_extend(existing.setdefault("aliases", []), [value])
            _unique_extend(existing.setdefault("metadata_conflicts", []), [{
                "batch_id": batch_id, "field": key, "existing": deepcopy(current),
                "incoming": deepcopy(value), "resolution": "existing_preserved",
            }])


def plan_import(catalog: dict[str, Any], incoming: list[dict[str, Any]],
                navigation: dict[str, Any], *, batch_id: str,
                source_file: str, expected_stats: dict[str, Any] | None = None,
                timestamp: str | None = None) -> dict[str, Any]:
    """Build a complete, non-mutating import plan. Review rows remain visible."""
    if not batch_id or not source_file:
        raise CatalogError("Batch identity and source filename are required.")
    if not isinstance(catalog, dict) or catalog.get("schema_version") != 1:
        raise CatalogError("Existing catalog must use wrapper schema_version 1.")
    validate_records(catalog.get("papers"), incoming=False)
    validate_records(incoming)
    nodes = hierarchy_nodes(navigation)
    result = deepcopy(catalog)
    papers = result["papers"]
    old_ids = {paper["id"] for paper in papers}
    matched_old_ids: set[str] = set()
    rows = []
    for row_number, record in enumerate(incoming, 1):
        match, suggestions, reason = _match(papers, record, batch_id, row_number)
        original = deepcopy(match)
        if match is not None:
            if match["id"] in old_ids:
                matched_old_ids.add(match["id"])
            _merge(match, record, batch_id)
            disposition = "matched"
        else:
            match = deepcopy(record)
            used_ids = {p["id"] for p in papers}
            suffix = 2
            while match["id"] in used_ids:
                match["id"] = f"{record['id']}--import-{suffix}"
                suffix += 1
            if match["id"] != record["id"]:
                match["id_aliases"] = [record["id"]]
            papers.append(match)
            disposition = "review" if suggestions else "inserted"
            for related in suggestions:
                relation = "possible_version" if reason == "preprint_and_published_versions" else "possible_duplicate"
                _unique_extend(match.setdefault("related_records", []), [{"id": related["id"], "relation": relation, "reason": reason}])
                _unique_extend(related.setdefault("related_records", []), [{"id": match["id"], "relation": relation, "reason": reason}])
        _unique_extend(match.setdefault("source_records", []), [{
            "batch_id": batch_id, "source_file": source_file,
            "row_number": row_number, "record": deepcopy(record),
        }])
        if original == match:
            disposition = "unchanged"
        rows.append({"row_number": row_number, "incoming_id": record["id"],
                     "catalog_id": match["id"], "title": record["title"],
                     "disposition": disposition, "match_basis": reason,
                     "related_ids": [p["id"] for p in suggestions]})
    validate_records(papers, incoming=False)
    result["navigation"] = deepcopy(navigation)
    node_set = set(nodes)
    unknown_paths = [{"id": p["id"], "path": " > ".join(path)} for p in papers
                     for path in sorted(paper_paths(p)) if path not in node_set]
    stats = check_input_statistics(incoming, expected_stats or {})
    invalid_identifiers = [{"id": paper["id"], "field": key, "value": paper[key]}
                           for paper in papers for key, normalize in
                           (("doi", normalize_doi), ("arxiv_id", normalize_arxiv))
                           if paper.get(key) and not normalize(paper[key])]
    counts = Counter(row["disposition"] for row in rows)
    parent_counts = hierarchy_counts(papers, navigation)
    report = {
        "batch_id": batch_id, "source_file": source_file,
        "input_count": len(incoming), "existing_count": len(catalog["papers"]),
        "inserted": counts["inserted"], "matched": counts["matched"],
        "unchanged": counts["unchanged"], "review": counts["review"],
        "new_records": len(papers) - len(catalog["papers"]), "final_count": len(papers),
        "matched_existing_count": len(matched_old_ids),
        "preserved_old_only_count": len(old_ids - matched_old_ids),
        "preserved_old_only_ids": sorted(old_ids - matched_old_ids),
        "hierarchy_node_count": len(nodes),
        "hierarchy_leaf_count": sum(not any(other[:len(node)] == node and len(other) > len(node) for other in nodes) for node in nodes),
        "parent_counts": {label: parent_counts[label] for label in navigation["top_level"]},
        "node_counts": parent_counts, "unknown_paths": unknown_paths,
        "invalid_identifiers": invalid_identifiers,
        "input_statistics": stats, "rows": rows,
    }
    if sum(counts.values()) != len(incoming):
        raise CatalogError("Import accounting is incomplete.")
    receipt_exists = any(item.get("batch_id") == batch_id for item in result.get("imports", []))
    if result != catalog or not receipt_exists:
        stamp = timestamp or datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        result["updated_at"] = stamp
        receipt = {key: deepcopy(value) for key, value in report.items()
                   if key not in {"rows", "node_counts", "preserved_old_only_ids"}}
        receipt["imported_at"] = stamp
        receipt["version_policy"] = "Keep preprint and published versions separate and linked; retain ambiguous rows for review."
        receipt["records_metadata"] = "Supplied bibliography; no independent full-paper review performed."
        _unique_extend(result.setdefault("imports", []), [receipt])
    return {"schema": PLAN_SCHEMA, "catalog_before": deepcopy(catalog),
            "catalog_after": result, "report": report}


def write_data(path: Path | str, value: Any, *, create_only: bool = False) -> None:
    write_yaml(path, value, overwrite=not create_only, max_bytes=MAX_INPUT_BYTES)


# Existing import name cannot emit JSON or write YAML under a JSON suffix.
write_json = write_data


def _distinct_paths(paths: dict[str, str | Path | None]) -> None:
    """Resolve aliases before a CLI output can overwrite one of its inputs."""
    seen: dict[Path, str] = {}
    for label, value in paths.items():
        if value is None:
            continue
        resolved = Path(value).resolve()
        if resolved in seen:
            raise CatalogError(f"{label} and {seen[resolved]} must use different paths.")
        seen[resolved] = label


def apply_plan(plan: dict[str, Any], catalog_path: Path | str,
               backup_path: Path | str) -> dict[str, Any]:
    """Apply exactly a dry-run candidate after a create-only restorable backup."""
    if plan.get("schema") != PLAN_SCHEMA:
        raise CatalogError("Unsupported import plan schema.")
    catalog_path, backup_path = Path(catalog_path).resolve(), Path(backup_path).resolve()
    if catalog_path == backup_path:
        raise CatalogError("Backup must differ from the catalog path.")
    if catalog_path.suffix.lower() not in {'.yaml', '.yml'}:
        raise CatalogError('Import the legacy catalog to a separate .yaml file before applying changes; keep its original.')
    current_bytes = catalog_path.read_bytes()
    current = loads(current_bytes, max_bytes=MAX_INPUT_BYTES)
    if current != plan.get("catalog_before"):
        raise CatalogError("Catalog changed after the dry run; generate a fresh plan.")
    candidate = plan.get("catalog_after")
    if not isinstance(candidate, dict) or candidate.get("schema_version") != 1:
        raise CatalogError("Plan candidate is not a catalog.")
    validate_records(candidate.get("papers"), incoming=False)
    hierarchy_nodes(candidate.get("navigation"))
    if not {paper["id"] for paper in current["papers"]} <= {paper["id"] for paper in candidate["papers"]}:
        raise CatalogError("Plan candidate would remove existing paper IDs.")
    if candidate == current:
        return {**deepcopy(plan["report"]), "applied": False, "reason": "unchanged"}
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    with backup_path.open("xb") as backup:
        backup.write(current_bytes)
        backup.flush()
        os.fsync(backup.fileno())
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=catalog_path.parent, prefix=catalog_path.name + ".",
                                         suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            handle.write(dumps(candidate, max_bytes=MAX_INPUT_BYTES))
            handle.flush()
            os.fsync(handle.fileno())
        if read_data(temp_path) != candidate:
            raise CatalogError("Staged catalog failed readback.")
        if catalog_path.read_bytes() != current_bytes:
            raise CatalogError("Catalog changed during application; regenerate the plan.")
        os.replace(temp_path, catalog_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
    return {**deepcopy(plan["report"]), "applied": True, "backup_path": str(backup_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan_parser = commands.add_parser("plan", help="Dry-run without changing the catalog")
    for flag in ("catalog", "papers", "taxonomy", "batch-id", "output"):
        plan_parser.add_argument("--" + flag, required=True)
    plan_parser.add_argument("--stats")
    plan_parser.add_argument("--csv", help="Check alternate CSV parity; never import twice")
    apply_parser = commands.add_parser("apply", help="Apply an existing dry-run plan after backing up")
    for flag in ("plan", "catalog", "backup", "report"):
        apply_parser.add_argument("--" + flag, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            _distinct_paths({key: getattr(args, key) for key in
                             ("catalog", "papers", "taxonomy", "stats", "csv", "output")})
            incoming = read_data(args.papers)
            validate_records(incoming)
            if args.csv and read_csv_records(args.csv) != incoming:
                raise CatalogError("CSV and YAML do not represent identical ordered records.")
            plan = plan_import(read_data(args.catalog), incoming, read_data(args.taxonomy),
                               batch_id=args.batch_id, source_file=Path(args.papers).name,
                               expected_stats=read_data(args.stats) if args.stats else None)
            plan["report"]["csv_parity"] = "passed" if args.csv else "not_checked"
            write_data(args.output, plan)
            report = plan["report"]
        else:
            _distinct_paths({key: getattr(args, key) for key in ("plan", "catalog", "backup", "report")})
            report = apply_plan(read_data(args.plan), args.catalog, args.backup)
            write_data(args.report, report)
        print(dumps({key: report[key] for key in (
            "input_count", "existing_count", "inserted", "matched", "unchanged",
            "review", "new_records", "final_count", "preserved_old_only_count",
            "parent_counts", "hierarchy_node_count", "hierarchy_leaf_count",
        )}, max_bytes=MAX_INPUT_BYTES), end="")
        return 0
    except (CatalogError, OSError, YamlError) as exc:
        parser.exit(2, f"Research import failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
