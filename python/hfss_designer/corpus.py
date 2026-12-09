"""Local HFSS reference corpus: durable facts and bounded lexical retrieval.

Only the trusted desktop runtime supplies filesystem paths. No source text is
executed and no network, model, license or native AEDT operation occurs here.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import unicodedata
import uuid

from hfss_designer.corpus_extract import ExtractionRefused, MAX_SOURCE_BYTES, SCANNER_REVISION, extract_cards

SCHEMA = "metaclaw.designer-corpus-request/1"
RESULT_SCHEMA = "metaclaw.designer-corpus-result/1"
MAX_REQUEST_BYTES = 64 * 1024
MAX_RESULT_BYTES = 512 * 1024
MAX_SOURCES = 10_000
MAX_STORED_SOURCE_BYTES = 2 * 1024 * 1024 * 1024
MAX_DATABASE_BYTES = 3 * 1024 * 1024 * 1024
MAX_RECEIPTS = 50_000
MAX_TERMS_PER_CARD = 8192
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_SOURCE_ID = re.compile(r"^src-[a-f0-9]{32}$")
_CORPUS_ID = re.compile(r"^corpus-[a-f0-9]{32}$")
_TOKENS = re.compile(r"\$?[^\W]+(?:[.-][^\W]+)*", re.UNICODE)
_COMMON = {"the", "a", "an", "and", "or", "of", "for", "to", "is", "in", "with",
           "this", "that", "my", "please", "find", "show", "from"}
_GROUPS = ("parameters", "geometry", "materials", "coordinate_systems", "setups", "boundaries")
_NO_INDEX = {"provenance", "coverage", "warnings", "unparsed_blocks", "schema",
             "inventory_kind", "scope", "flag", "block_path"}
_SOURCE_COLUMNS = "source_id,source_key,key_fold,revision,status,source_bytes,refusal,updated_at,scanner_revision"


class CorpusRefused(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _integer(value: object, name: str, lo: int, hi: int) -> int:
    if type(value) is not int or not lo <= value <= hi:
        raise CorpusRefused("INVALID_REQUEST", f"{name} must be an integer from {lo} to {hi}")
    return value


def _text(value: object, name: str, maximum: int) -> str:
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} for c in value)):
        raise CorpusRefused("INVALID_REQUEST", f"{name} is missing, too long or contains control characters")
    return value


def source_key(value: object) -> str:
    value = _text(value, "source_key", 512)
    parts = value.split("/")
    if (unicodedata.normalize("NFC", value) != value or "\\" in value or ":" in value
            or any(p in {"", ".", ".."} or p != p.strip() or p.endswith(".") for p in parts)
            or any(any(c in '<>"|?*' for c in p) for p in parts)
            or any(p.split(".")[0].casefold() in {"con", "prn", "aux", "nul",
                                                *(f"com{i}" for i in range(1, 10)),
                                                *(f"lpt{i}" for i in range(1, 10))} for p in parts)
            or not value.casefold().endswith(".aedt")):
        raise CorpusRefused("INVALID_SOURCE_KEY", "source_key must be a safe relative .aedt identity")
    return value


def _safe_path(value: object, *, must_exist: bool, directory: bool = False) -> Path:
    text = _text(value, "filesystem path", 4096)
    path = Path(text)
    if not path.is_absolute() or ".." in path.parts:
        raise CorpusRefused("UNSAFE_PATH", "Runtime paths must be absolute and cannot traverse parents")
    if any(any(char in '<>"|?*:' for char in part) for part in path.parts[1:]):
        raise CorpusRefused("UNSAFE_PATH", "Runtime paths cannot use device or alternate-stream syntax")
    # Refuse junctions/reparse points as well as symlinks, including ancestors.
    for candidate in (path, *path.parents):
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            continue
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & 0x400):
            raise CorpusRefused("UNSAFE_PATH", "Linked or reparse paths are not admitted")
    if must_exist and not path.exists():
        raise CorpusRefused("SOURCE_UNAVAILABLE", "The selected local file is unavailable")
    if path.exists():
        info = path.stat()
        if directory and not stat.S_ISDIR(info.st_mode):
            raise CorpusRefused("UNSAFE_PATH", "A runtime directory is not a directory")
        if not directory and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
            raise CorpusRefused("UNSAFE_PATH", "Only singly linked regular files are admitted")
    return path


def _read_source(path_value: object) -> bytes:
    path = _safe_path(path_value, must_exist=True)
    if path.suffix.casefold() != ".aedt":
        raise CorpusRefused("SOURCE_TYPE_REFUSED", "Only plain-text .aedt files are admitted")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        with os.fdopen(os.open(path, flags), "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or not 0 < before.st_size <= MAX_SOURCE_BYTES:
                raise CorpusRefused("SOURCE_BOUND_REFUSED", "Source must be a nonempty regular file no larger than 8 MiB")
            payload = stream.read(MAX_SOURCE_BYTES + 1)
            after = os.fstat(stream.fileno())
        fresh = path.stat()
    except OSError as exc:
        raise CorpusRefused("SOURCE_UNAVAILABLE", "The selected local file could not be read") from exc
    if (len(payload) != before.st_size
            or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            or (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            != (fresh.st_dev, fresh.st_ino, fresh.st_size, fresh.st_mtime_ns)):
        raise CorpusRefused("SOURCE_CHANGED_DURING_READ", "The selected source changed while being read")
    return payload


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [part for key, item in value.items() if key not in _NO_INDEX for part in _strings(item)]
    if isinstance(value, list):
        return [part for item in value for part in _strings(item)]
    return []


def _tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    words = []
    for word in _TOKENS.findall(normalized):
        if len(word) <= 80 and word not in _COMMON:
            words.append(word)
        # Preserve complete variable identifiers, including project-scope "$",
        # and digits. Add component matches without replacing the identifier.
        for piece in re.split(r"[_\-$]+", word):
            quantity = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([^\W\d_]+)", piece)
            if piece and piece != word and len(piece) <= 80 and piece not in _COMMON:
                words.append(piece)
            # Keep decimal quantities intact before splitting filename dots.
            # E.g. 2.4ghz_band must never manufacture a "4ghz" match.
            if quantity:
                words.extend(part for part in quantity.groups() if len(part) <= 80)
            elif re.search(r"[^\W\d_]", piece):
                words.extend(p for p in piece.split(".")
                             if p and p != piece and len(p) <= 80 and p not in _COMMON)
    return words


def _term_weights(card: dict, key: str) -> dict[str, int]:
    weights: Counter = Counter()
    weights.update({"hfss": 1, "design": 1, "project": 1})
    for text, weight in ((key, 6), (card["design_name"], 6), (card["solution_type"], 2)):
        for token in set(_tokens(text)):
            weights[token] += weight
    for group in _GROUPS:
        if card[group]:
            weights[group] += 1
            weights[{"materials": "material", "parameters": "parameter",
                     "coordinate_systems": "coordinate", "setups": "setup",
                     "boundaries": "boundary"}.get(group, group)] += 1
        for item in card[group]:
            for token, count in Counter(_tokens(" ".join(_strings(item)))).items():
                weights[token] += min(count, 4) * (3 if group in {"materials", "parameters"} else 2)
    if len(weights) > MAX_TERMS_PER_CARD:
        raise ExtractionRefused("Design lexical index exceeds its term bound")
    return dict(weights)


def _item_score(item: dict, query_terms: set[str]) -> int:
    overlap = len(set(_tokens(" ".join(_strings(item)))) & query_terms)
    # Directly requested variable/body/material names should survive before
    # incidental words spread through a large construction history.
    named = len(set(_tokens(item.get("name", ""))) & query_terms)
    return overlap + 4 * named


def _short_item(group: str, item: dict, terms: set[str]) -> dict:
    """Bound nested histories without inventing an interpretation."""
    result = json.loads(_json(item))
    omissions = {}
    if group == "geometry":
        operations = result["operations"]
        ordered = sorted(enumerate(operations), key=lambda pair: (-_item_score(pair[1], terms), pair[0]))
        result["operations"] = [op for _, op in sorted(ordered[:4])]
        omissions["operations"] = max(0, len(operations) - len(result["operations"]))
        for operation in result["operations"]:
            params = operation["parameters"]
            ordered = sorted(enumerate(params), key=lambda pair: (-_item_score(pair[1], terms), pair[0]))
            selected = [prop for _, prop in sorted(ordered[:16])]
            # The enclosing operation retains exact source byte/line bounds.
            operation["parameters"] = [{k: v for k, v in p.items() if k != "provenance"} for p in selected]
            operation["retrieval_omissions"] = {"parameters": len(params) - len(selected)}
    for name, maximum in (("properties", 24), ("nested_declarations", 4), ("laws", 4), ("sweeps", 4)):
        if name in result and len(result[name]) > maximum:
            original = result[name]
            ranked = sorted(enumerate(original), key=lambda pair: (-_item_score(pair[1], terms), pair[0]))
            result[name] = [entry for _, entry in sorted(ranked[:maximum])]
            omissions[name] = len(original) - len(result[name])
    if any(omissions.values()):
        result["retrieval_omissions"] = omissions
    return result


def _project_card(card: dict, terms: set[str], budget: int) -> dict | None:
    selected = {k: v for k, v in card.items() if k not in _GROUPS}
    selected["coverage"] = dict(card["coverage"])
    selected["coverage"]["retrieval_omissions"] = {g: len(card[g]) for g in _GROUPS}
    # Full excluded-block diagnostics remain stored. Retrieval reports their
    # count and a compact sample so useful facts can fit the local model budget.
    selected["coverage"]["unparsed_blocks"] = card["coverage"]["unparsed_blocks"][:4]
    selected["coverage"]["unparsed_block_paths_omitted"] += max(0, len(card["coverage"]["unparsed_blocks"]) - 4)
    declarations = card["coverage"].get("unparsed_declarations", [])
    selected["coverage"]["unparsed_declarations"] = declarations[:1]
    selected["coverage"]["unparsed_declarations_omitted"] = (
        card["coverage"].get("unparsed_declarations_omitted", 0) + max(0, len(declarations) - 1)
    )
    selected.update({group: [] for group in _GROUPS})
    if len(_json(selected).encode()) > budget:
        return None
    facts = [(group, index, _short_item(group, item, terms))
             for group in _GROUPS for index, item in enumerate(card[group])]
    # Related facts first; stable group/index tie breaks make results repeatable.
    facts.sort(key=lambda entry: (-_item_score(entry[2], terms),
                                  entry[2].get("group") == "OperandParts",
                                  _GROUPS.index(entry[0]), entry[1]))
    histories = []
    for group, _, item in facts:
        if group == "geometry":
            # Keep relevant body/material declarations before a large boolean
            # history consumes the whole prompt. Exact parent provenance stays.
            history = item["operations"]
            item["operations"] = []
            item.setdefault("retrieval_omissions", {})["operations"] = item["declared_operation_count"]
        else:
            history = None
        selected[group].append(item)
        selected["coverage"]["retrieval_omissions"][group] -= 1
        if len(_json(selected).encode()) > budget:
            selected[group].pop()
            selected["coverage"]["retrieval_omissions"][group] += 1
        elif history:
            histories.append((item, history))
    for item, history in histories:
        for operation in history:
            item["operations"].append(operation)
            item["retrieval_omissions"]["operations"] -= 1
            if len(_json(selected).encode()) > budget:
                item["operations"].pop()
                item["retrieval_omissions"]["operations"] += 1
    # A citation/coverage shell is not reference context. Let the caller give
    # this ranked candidate a larger share or omit it explicitly.
    return selected if any(selected[group] for group in _GROUPS) else None


def validate_request(request: object) -> dict:
    if not isinstance(request, dict) or request.get("schema") != SCHEMA:
        raise CorpusRefused("INVALID_REQUEST", "Unsupported corpus request schema")
    operation = request.get("operation")
    fields = {"ingest": {"source_path", "source_key", "source_id"},
              "list": {"offset", "limit"},
              "search": {"query", "reference_text", "limit", "source_ids", "context_bytes"},
              "remove": {"source_id"},
              "request_status": {"lookup_request_id"}}
    common = {"schema", "operation", "store_path", "request_id", "expected_generation", "expected_corpus_id"}
    if operation not in fields or set(request) - common - fields[operation]:
        raise CorpusRefused("INVALID_REQUEST", "Unknown operation or request fields")
    _text(request.get("store_path"), "store_path", 4096)
    if "request_id" in request and not _ID.fullmatch(_text(request["request_id"], "request_id", 128)):
        raise CorpusRefused("INVALID_REQUEST", "request_id must be an opaque identifier")
    if "expected_generation" in request:
        _integer(request["expected_generation"], "expected_generation", 0, 2**53 - 1)
    if "expected_corpus_id" in request and request["expected_corpus_id"] is not None:
        if not _CORPUS_ID.fullmatch(_text(request["expected_corpus_id"], "expected_corpus_id", 64)):
            raise CorpusRefused("INVALID_REQUEST", "Invalid corpus identifier")
    if operation in {"ingest", "remove"} and not {"request_id", "expected_generation"} <= request.keys():
        raise CorpusRefused("INVALID_REQUEST", "Mutations require request_id and expected_generation")
    if operation == "ingest":
        source_key(request.get("source_key"))
        _text(request.get("source_path"), "source_path", 4096)
    if operation == "remove" or "source_id" in request:
        if not _SOURCE_ID.fullmatch(_text(request.get("source_id"), "source_id", 64)):
            raise CorpusRefused("INVALID_REQUEST", "Invalid source identifier")
    if operation == "list":
        _integer(request.get("offset", 0), "offset", 0, MAX_SOURCES)
        _integer(request.get("limit", 30), "limit", 1, 100)
    if operation == "request_status":
        if not _ID.fullmatch(_text(request.get("lookup_request_id"), "lookup_request_id", 128)):
            raise CorpusRefused("INVALID_REQUEST", "lookup_request_id must be an opaque identifier")
    if operation == "search":
        _text(request.get("query"), "query", 4000)
        if "reference_text" in request:
            _text(request["reference_text"], "reference_text", 4000)
        _integer(request.get("limit", 5), "limit", 1, 8)
        _integer(request.get("context_bytes", 12288), "context_bytes", 2048, 65536)
        ids = request.get("source_ids")
        if ids is not None and (not isinstance(ids, list) or not 1 <= len(ids) <= 64
                                or any(not isinstance(x, str) or not _SOURCE_ID.fullmatch(x) for x in ids)
                                or len(set(ids)) != len(ids)):
            raise CorpusRefused("INVALID_REQUEST", "source_ids must contain 1 to 64 distinct source identifiers")
    return request


@contextmanager
def _database(path_value: str):
    path = _safe_path(path_value, must_exist=False)
    if path.suffix.casefold() not in {".sqlite", ".sqlite3", ".db"}:
        raise CorpusRefused("UNSAFE_PATH", "Corpus store must be a SQLite database file")
    _safe_path(str(path.parent), must_exist=False, directory=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("-journal", "-wal", "-shm"):
        _safe_path(str(path) + suffix, must_exist=False)
    connection = sqlite3.connect(path, timeout=5.0, isolation_level=None)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA trusted_schema=OFF")
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA synchronous=FULL")
        # Existing databases can use a different SQLite page size. Bound bytes,
        # not a page count that silently means a different storage allowance.
        page_size = connection.execute("PRAGMA page_size").fetchone()[0]
        connection.execute(f"PRAGMA max_page_count={MAX_DATABASE_BYTES // page_size}")
        connection.execute("BEGIN IMMEDIATE")
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version not in {0, 1, 2}:
            raise CorpusRefused("STORE_VERSION_UNSUPPORTED", "The corpus database version is unsupported")
        if version == 0:
            if connection.execute("SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchone():
                raise CorpusRefused("STORE_UNRECOGNIZED", "Existing database is not a corpus store")
            for sql in (
                "CREATE TABLE meta (id INTEGER PRIMARY KEY CHECK(id=1), corpus_id TEXT NOT NULL, generation INTEGER NOT NULL)",
                "CREATE TABLE sources (source_id TEXT PRIMARY KEY, source_key TEXT NOT NULL, key_fold TEXT NOT NULL UNIQUE, revision INTEGER NOT NULL, status TEXT NOT NULL, payload BLOB, source_bytes INTEGER NOT NULL, refusal TEXT, updated_at TEXT NOT NULL, scanner_revision TEXT)",
                "CREATE TABLE cards (design_id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources ON DELETE CASCADE, design_name TEXT NOT NULL, card_json TEXT NOT NULL, index_weight INTEGER NOT NULL DEFAULT 1, UNIQUE(source_id,design_name))",
                "CREATE TABLE terms (term TEXT NOT NULL, design_id TEXT NOT NULL REFERENCES cards ON DELETE CASCADE, weight INTEGER NOT NULL, PRIMARY KEY(term,design_id)) WITHOUT ROWID",
                "CREATE INDEX terms_design ON terms(design_id)",
                "CREATE TABLE receipts (request_id TEXT PRIMARY KEY, request_json TEXT NOT NULL, result_json TEXT NOT NULL)",
            ):
                connection.execute(sql)
            connection.execute("INSERT INTO meta VALUES(1,?,0)", ("corpus-" + uuid.uuid4().hex,))
            connection.execute("PRAGMA user_version=2")
        elif version == 1:
            connection.execute("ALTER TABLE sources ADD COLUMN scanner_revision TEXT")
            connection.execute("ALTER TABLE cards ADD COLUMN index_weight INTEGER NOT NULL DEFAULT 1")
            connection.execute("PRAGMA user_version=2")
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def _identity(db: sqlite3.Connection) -> tuple[str, int]:
    row = db.execute("SELECT corpus_id,generation FROM meta WHERE id=1").fetchone()
    if row is None or not _CORPUS_ID.fullmatch(row["corpus_id"]) or not 0 <= row["generation"] <= 2**53 - 1:
        raise CorpusRefused("STORE_CORRUPT", "Corpus identity is missing or invalid")
    return row["corpus_id"], row["generation"]


def _result(request: dict, corpus_id: str | None, generation: int | None, *, data=None, error=None) -> dict:
    result = {
        "schema": RESULT_SCHEMA, "operation": request.get("operation"), "ok": error is None,
        "corpus_id": corpus_id, "generation": generation,
        "scope": "static_structure_only", "native_verified": False, "aedt_launched": False,
        "scanner_revision": SCANNER_REVISION,
    }
    if "request_id" in request:
        result["request_id"] = request["request_id"]
    if error:
        result["error"] = {"code": error.code, "message": str(error)}
    if data is not None:
        result["data"] = data
    return result


def _summary(db: sqlite3.Connection, row: sqlite3.Row) -> dict:
    designs = db.execute("SELECT design_id,design_name FROM cards WHERE source_id=? ORDER BY design_name",
                         (row["source_id"],)).fetchall()
    return {
        "source_id": row["source_id"], "source_key": row["source_key"],
        "source_revision": row["revision"],
        "status": "needs_refresh" if row["status"] == "current" and row["scanner_revision"] != SCANNER_REVISION else row["status"],
        "scanner_revision": row["scanner_revision"],
        "source_bytes": row["source_bytes"], "design_count": len(designs),
        "designs": [{"design_id": d["design_id"], "design_name": d["design_name"]} for d in designs],
        "refusal": json.loads(row["refusal"]) if row["refusal"] else None,
        "modified_at": row["updated_at"], "native_verified": False,
    }


def _advance(db: sqlite3.Connection) -> int:
    db.execute("UPDATE meta SET generation=generation+1 WHERE id=1")
    return _identity(db)[1]


def _ingest(db: sqlite3.Connection, request: dict) -> tuple[dict, CorpusRefused | None]:
    key = source_key(request["source_key"])
    existing = db.execute("SELECT * FROM sources WHERE key_fold=?", (key.casefold(),)).fetchone()
    source_id = request.get("source_id")
    if source_id:
        identified = db.execute("SELECT * FROM sources WHERE source_id=?", (source_id,)).fetchone()
        if identified is None or identified["source_key"] != key:
            raise CorpusRefused("SOURCE_ID_MISMATCH", "Refresh must identify the existing source and its exact relative key")
        existing = identified
    if existing and existing["source_key"] != key:
        raise CorpusRefused("SOURCE_KEY_COLLISION", "The source identity collides after case folding")
    if existing is None and db.execute("SELECT count(*) FROM sources").fetchone()[0] >= MAX_SOURCES:
        raise CorpusRefused("CORPUS_CAPACITY", "The corpus has reached its source-count bound")
    payload, failure, cards, term_sets = None, None, [], []
    try:
        payload = _read_source(request["source_path"])
        if existing and existing["status"] == "current" and existing["payload"] == payload and existing["scanner_revision"] == SCANNER_REVISION:
            return {"source": _summary(db, existing), "duplicate": True,
                    "design_count": db.execute("SELECT count(*) FROM cards WHERE source_id=?", (existing["source_id"],)).fetchone()[0]}, None
        if existing and not source_id:
            if existing["payload"] == payload and existing["scanner_revision"] != SCANNER_REVISION:
                raise CorpusRefused("SOURCE_REFRESH_REQUIRED", "Stored facts use an older scanner; select explicit refresh to re-extract this source")
            raise CorpusRefused("SOURCE_KEY_EXISTS", "A different file already uses this relative identity; select explicit refresh or a distinct folder")
        used = db.execute("SELECT coalesce(sum(source_bytes),0) FROM sources").fetchone()[0]
        if used - (existing["source_bytes"] if existing else 0) + len(payload) > MAX_STORED_SOURCE_BYTES:
            raise CorpusRefused("CORPUS_CAPACITY", "The corpus has reached its stored-source byte bound")
        cards = extract_cards(payload)
        term_sets = [_term_weights(card, key) for card in cards]
    except ExtractionRefused as exc:
        failure = CorpusRefused("SOURCE_PARSE_REFUSED", str(exc))
    except CorpusRefused as exc:
        if exc.code in {"SOURCE_KEY_EXISTS", "SOURCE_REFRESH_REQUIRED"} or exc.code == "CORPUS_CAPACITY" and not source_id:
            raise
        if existing and not source_id:
            raise CorpusRefused("SOURCE_KEY_EXISTS", "This source already exists; a failed replacement requires explicit refresh") from exc
        failure = exc
    if existing:
        source_id = existing["source_id"]
        revision = existing["revision"] + 1
        previous_ids = {row["design_name"]: row["design_id"] for row in
                        db.execute("SELECT design_id,design_name FROM cards WHERE source_id=?", (source_id,))}
        db.execute("DELETE FROM cards WHERE source_id=?", (source_id,))
    else:
        source_id, revision, previous_ids = "src-" + uuid.uuid4().hex, 1, {}
    refusal = {"code": failure.code, "message": str(failure)} if failure else None
    db.execute(
        "INSERT INTO sources VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(source_id) DO UPDATE SET revision=excluded.revision,status=excluded.status,payload=excluded.payload,source_bytes=excluded.source_bytes,refusal=excluded.refusal,updated_at=excluded.updated_at,scanner_revision=excluded.scanner_revision",
        (source_id, key, key.casefold(), revision, "failed" if failure else "current",
         None if failure else payload, 0 if failure else len(payload), _json(refusal) if refusal else None, _now(), SCANNER_REVISION),
    )
    if not failure:
        for card, terms in zip(cards, term_sets):
            design_id = previous_ids.get(card["design_name"]) or "design-" + uuid.uuid4().hex
            db.execute("INSERT INTO cards VALUES(?,?,?,?,?)", (design_id, source_id, card["design_name"], _json(card), max(1, sum(terms.values()))))
            db.executemany("INSERT INTO terms VALUES(?,?,?)", ((term, design_id, weight) for term, weight in terms.items()))
    _advance(db)
    row = db.execute("SELECT * FROM sources WHERE source_id=?", (source_id,)).fetchone()
    return {"source": _summary(db, row), "duplicate": False,
            "design_count": 0 if failure else len(cards), "prior_facts_invalidated": bool(existing)}, failure


def _search(db: sqlite3.Connection, request: dict) -> dict:
    # The adapter places the instruction before current-project labels. Keep
    # that priority when identifier expansion reaches the existing SQL bound.
    expanded = list(dict.fromkeys(_tokens(request["query"])))
    terms = expanded[:128]
    omitted_terms = len(expanded) - len(terms)
    limit, budget = request.get("limit", 5), request.get("context_bytes", 12288)
    result = {"hits": [], "query": request["query"], "limit": limit, "total_matching": 0,
              "omitted_hits": 0, "context_bytes_limit": budget,
              "retrieval_method": "deterministic_structured_lexical",
              "query_echo_omitted_characters": 0,
              "query_terms_selected": len(terms), "query_terms_omitted": omitted_terms,
              "query_warnings": (
                  [f"Expanded query exceeded 128 distinct terms; omitted {omitted_terms} later terms in query order."]
                  if omitted_terms else []
              )}
    # The echo is optional context, not the query used for matching below.
    # Leave bounded room for final match/omission counters before allocating
    # cards, including a multibyte query at the minimum context allowance.
    if len(_json(result).encode()) > budget - 64:
        result["query_warnings"].append(
            "Query echo shortened to fit the context byte bound; matching used the original query."
        )
        while result["query"] and len(_json(result).encode()) > budget - 64:
            result["query"] = result["query"][:-1]
            result["query_echo_omitted_characters"] += 1
    if not terms:
        return result
    scope = "s.status='current' AND s.scanner_revision=?"
    scope_values: list = [SCANNER_REVISION]
    ids = request.get("source_ids")
    if ids:
        scope += " AND s.source_id IN (" + ",".join("?" for _ in ids) + ")"
        scope_values.extend(ids)
    # Currentness and index weights share rows with large source/card payloads.
    # Materialize only the bounded metadata scope before term expansion so
    # each matching term cannot reread those large records. This read-local
    # scope changes neither persistent indexes nor the search population.
    eligible = (
        "WITH eligible AS MATERIALIZED (SELECT c.design_id,c.source_id,c.design_name,c.index_weight,"
        "s.source_key,s.revision FROM cards c JOIN sources s ON s.source_id=c.source_id WHERE "
        + scope + ") "
    )
    where = "t.term IN (" + ",".join("?" for _ in terms) + ")"
    values = [*scope_values, *terms]
    base = " FROM terms t JOIN eligible c ON c.design_id=t.design_id WHERE " + where
    result["total_matching"] = db.execute(eligible + "SELECT count(DISTINCT c.design_id)" + base, values).fetchone()[0]
    total, average = db.execute(
        eligible + "SELECT count(*),coalesce(avg(index_weight),1) FROM eligible", scope_values,
    ).fetchone()
    frequency = dict(db.execute(eligible + "SELECT t.term,count(*)" + base + " GROUP BY t.term", values))
    # Model retrieval appends current-project facts to its lexical query.
    # Only the separately supplied instruction may confer named priority.
    reference_text = request.get("reference_text", request["query"])
    query_phrase = " " + " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", reference_text).casefold())) + " "

    def named_phrase(value):
        phrase = " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold()))
        generic = {"antenna", "antennas", "geometry", "material", "materials", "dielectric",
                   "design", "designs", "model", "project", "patch", "coax", "dipole", "monopole", "waveguide"}
        if (phrase in generic or re.fullmatch(r"(?:hfss)?design\s*\d*", phrase)
                or (len(phrase.split()) < 2 and len(phrase) < 8)):
            return False
        return " " + phrase + " " in query_phrase

    def named_reference(key, name):
        stem = key.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        if named_phrase(stem):
            return 2
        if named_phrase(name):
            return 1
        return 0

    def relevance(term, weight, length):
        inverse = math.log1p((total - frequency[term] + 0.5) / (frequency[term] + 0.5))
        return inverse * weight * 2.2 / (weight + 1.2 * (0.25 + 0.75 * length / average))

    db.create_function("corpus_relevance", 3, relevance, deterministic=True)
    db.create_function("corpus_named", 2, named_reference, deterministic=True)
    rows = db.execute(
        eligible + "SELECT c.*,sum(corpus_relevance(t.term,t.weight,c.index_weight)) AS score,"
        "corpus_named(c.source_key,c.design_name) AS named,group_concat(t.term,' ') AS matched"
        + base + " GROUP BY c.design_id ORDER BY named DESC,score DESC,c.source_key COLLATE BINARY,c.design_name COLLATE BINARY LIMIT ?",
        [*values, min(limit * 8, 64)],
    ).fetchall()
    # Identical extracted declarations under alternate labels must not crowd
    # out the facts themselves. All labels remain independently listed.
    unique, seen_cards = [], set()
    for row in rows:
        stored = db.execute("SELECT card_json FROM cards WHERE design_id=?", (row["design_id"],)).fetchone()
        if stored is None:
            raise CorpusRefused("STORE_CORRUPT", "A ranked corpus card is unavailable")
        if stored["card_json"] not in seen_cards:
            unique.append({**dict(row), "card_json": stored["card_json"]})
            seen_cards.add(stored["card_json"])
    rows = unique[:limit]
    # Reserve the largest omission-counter representation before allocating
    # cards. The final count can only shrink when useful references survive.
    result["omitted_hits"] = result["total_matching"]
    for index, row in enumerate(rows):
        hit = {"source_id": row["source_id"], "source_key": row["source_key"],
               "source_revision": row["revision"], "design_id": row["design_id"],
               "design_name": row["design_name"], "score": row["score"],
               "reasons": (["Explicit source filename match"] if row["named"] == 2 else
                           ["Explicit design-name match"] if row["named"] == 1 else []) + [
                   "Matched declaration text (names are labels): " + ", ".join(sorted(row["matched"].split())),
                   "Corpus inverse-frequency and declaration-length normalized",
               ],
               "card": None}
        # Account for this exact citation and reason envelope, replacing its
        # four-byte JSON null with the projected card. Long labels and query
        # terms must not turn a useful projection into a dropped whole hit.
        overhead = len(_json(hit).encode()) - 4 + bool(result["hits"])
        remaining = budget - len(_json(result).encode()) - overhead
        if remaining <= 0:
            continue
        per_card = min(remaining, max(2048, remaining // (len(rows) - index)))
        if index == 0 and row["named"] and len(rows) > 1:
            # Give the strongest explicit reference most of the available
            # space, while retaining room for smaller comparison references.
            per_card = min(remaining, max(per_card, remaining * 2 // 3))
        full_card = json.loads(row["card_json"])
        card = _project_card(full_card, set(terms), per_card)
        if card is None and per_card < remaining:
            # Prefer fewer useful references over many metadata-only shells.
            # This is one bounded retry of projection, never another query.
            card = _project_card(full_card, set(terms), remaining)
        if card is None:
            continue
        hit["card"] = card
        result["hits"].append(hit)
        if len(_json(result).encode()) > budget:
            result["hits"].pop()
    result["omitted_hits"] = result["total_matching"] - len(result["hits"])
    return result


def execute(request: object) -> dict:
    """Execute one closed request. Mutation receipt and facts commit together."""
    request_for_error = request if isinstance(request, dict) else {}
    corpus_id, generation = None, None
    try:
        request = validate_request(request)
        with _database(request["store_path"]) as db:
            corpus_id, generation = _identity(db)
            mutation = request["operation"] in {"ingest", "remove"}
            if mutation:
                receipt = db.execute("SELECT request_json,result_json FROM receipts WHERE request_id=?",
                                     (request["request_id"],)).fetchone()
                if receipt:
                    if receipt["request_json"] != _json(request):
                        return _result(request, corpus_id, generation,
                                       error=CorpusRefused("REQUEST_ID_CONFLICT", "request_id already identifies a different request"))
                    result = json.loads(receipt["result_json"])
                    result["replayed"] = True
                    return result
            if ("expected_corpus_id" in request and request["expected_corpus_id"] is not None
                    and request["expected_corpus_id"] != corpus_id):
                return _result(request, corpus_id, generation,
                               error=CorpusRefused("STALE_CORPUS_ID", "The corpus identity changed; reload context"))
            if "expected_generation" in request and request["expected_generation"] != generation:
                return _result(request, corpus_id, generation,
                               error=CorpusRefused("STALE_CORPUS_GENERATION", "The corpus changed; reload context before continuing"))
            if mutation and db.execute("SELECT count(*) FROM receipts").fetchone()[0] >= MAX_RECEIPTS:
                raise CorpusRefused("CORPUS_CAPACITY", "The corpus has reached its durable receipt bound")
            data, failure = None, None
            try:
                if request["operation"] == "ingest":
                    data, failure = _ingest(db, request)
                elif request["operation"] == "remove":
                    found = db.execute("SELECT source_id FROM sources WHERE source_id=?", (request["source_id"],)).fetchone()
                    if not found:
                        raise CorpusRefused("SOURCE_NOT_FOUND", "The selected corpus source does not exist")
                    db.execute("DELETE FROM sources WHERE source_id=?", (request["source_id"],))
                    _advance(db)
                    data = {"removed": request["source_id"]}
                elif request["operation"] == "list":
                    offset, limit = request.get("offset", 0), request.get("limit", 30)
                    rows = db.execute("SELECT " + _SOURCE_COLUMNS + " FROM sources ORDER BY source_key COLLATE BINARY LIMIT ? OFFSET ?",
                                      (limit, offset)).fetchall()
                    data = {"sources": [_summary(db, row) for row in rows],
                            "total": db.execute("SELECT count(*) FROM sources").fetchone()[0],
                            "needs_refresh": db.execute(
                                "SELECT count(*) FROM sources WHERE status='current' AND (scanner_revision IS NULL OR scanner_revision!=?)",
                                (SCANNER_REVISION,),
                            ).fetchone()[0],
                            "offset": offset, "limit": limit}
                elif request["operation"] == "request_status":
                    receipt = db.execute("SELECT result_json FROM receipts WHERE request_id=?",
                                         (request["lookup_request_id"],)).fetchone()
                    data = {"status": "committed", "result": json.loads(receipt["result_json"])} if receipt else {"status": "not_committed"}
                else:
                    data = _search(db, request)
            except CorpusRefused as exc:
                failure = exc
            corpus_id, generation = _identity(db)
            result = _result(request, corpus_id, generation, data=data, error=failure)
            if len(_json(result).encode()) > MAX_RESULT_BYTES:
                # Refuse before a successful transaction can become unreadable.
                raise CorpusRefused("RESULT_BOUND_REFUSED", "The corpus result exceeds its output bound")
            if mutation:
                db.execute("INSERT INTO receipts VALUES(?,?,?)", (request["request_id"], _json(request), _json(result)))
            return result
    except CorpusRefused as exc:
        # The context manager rolls back on this path. Do not return an identity
        # or generation read from an uncommitted state.
        return _result(request_for_error, None, None, error=exc)
    except sqlite3.Error:
        return _result(request_for_error, None, None,
                       error=CorpusRefused("STORE_UNAVAILABLE", "The local corpus database is busy, invalid or unavailable"))
    except OSError:
        return _result(request_for_error, None, None,
                       error=CorpusRefused("FILESYSTEM_UNAVAILABLE", "A runtime-owned corpus file is unavailable"))
    except (ValueError, TypeError, KeyError, IndexError):
        return _result(request_for_error, None, None,
                       error=CorpusRefused("STORE_CORRUPT", "The corpus contains invalid stored facts"))


def _object_pairs(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise CorpusRefused("INVALID_REQUEST", "Duplicate JSON request fields are not admitted")
        result[key] = value
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    # Output must be available before committing any mutation. An unexpected
    # later write failure can be reconciled by replaying the same request_id.
    output = _safe_path(args.output, must_exist=False)
    if output.exists():
        raise CorpusRefused("OUTPUT_EXISTS", "The corpus result path is already occupied")
    _safe_path(str(output.parent), must_exist=True, directory=True)
    request_path = _safe_path(args.request, must_exist=True)
    if request_path.stat().st_size > MAX_REQUEST_BYTES:
        raise CorpusRefused("INVALID_REQUEST", "Corpus request exceeds the input byte bound")
    payload = request_path.read_bytes()
    if len(payload) > MAX_REQUEST_BYTES:
        raise CorpusRefused("INVALID_REQUEST", "Corpus request exceeds the input byte bound")
    try:
        request = json.loads(payload.decode("utf-8-sig"), object_pairs_hook=_object_pairs,
                             parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise CorpusRefused("INVALID_REQUEST", "Corpus request is not bounded strict JSON") from exc
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        result = execute(request)
        stream.write(_json(result) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
