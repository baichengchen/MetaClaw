"""Transactional revisions and an append-only event journal, without pickles."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from metaclaw_core.yaml_io import loads, dumps, dump_all
from .contracts import primitive
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import tempfile

MAX_DOCUMENT_BYTES = 8 * 1024 * 1024
SAFE_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,95}\Z")


class RevisionConflict(ValueError):
    pass


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def encode(value) -> str:
    return dumps(primitive(value), sort_keys=True, max_bytes=MAX_DOCUMENT_BYTES)


def decode(text: str):
    # Existing immutable revisions retain original flow bytes. The same inert
    # reader accepts them; every new state/revision is emitted as block YAML.
    return loads(text, max_bytes=MAX_DOCUMENT_BYTES)


def artifact_name(name: str) -> str:
    """Portable relative paths, validated both at commit and export."""
    if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_./-]{1,200}", name)
            or "\\" in name or ":" in name):
        raise ValueError("Invalid artifact name")
    path = PurePosixPath(name)
    if (path.is_absolute() or not path.parts or path.as_posix() != name
            or any(part in {".", ".."} or part.endswith(".") for part in path.parts)):
        raise ValueError("Invalid artifact name")
    reserved = {"CON", "PRN", "AUX", "NUL", *("COM" + str(i) for i in range(1, 10)),
                *("LPT" + str(i) for i in range(1, 10))}
    if any(part.split(".")[0].upper() in reserved for part in path.parts):
        raise ValueError("Invalid artifact device name")
    return name


class ArtifactStore:
    """SQLite commits state, immutable revision and event in one transaction.

    SQLite is the authoritative store. Export creates a readable directory by
    copy-on-write, so interruption cannot corrupt an existing package. ADO data
    contains no credential fields. IDs cannot be used as filesystem paths.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "ado.sqlite3"
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS format_metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                INSERT OR IGNORE INTO format_metadata VALUES('new_record_format','metaclaw.yaml-data/1');
                CREATE TABLE IF NOT EXISTS entities(id TEXT PRIMARY KEY, kind TEXT NOT NULL, revision INTEGER NOT NULL, document TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS revisions(id TEXT NOT NULL, revision INTEGER NOT NULL, document TEXT NOT NULL, PRIMARY KEY(id, revision));
                CREATE TABLE IF NOT EXISTS events(sequence INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL, revision INTEGER NOT NULL, at TEXT NOT NULL, operation TEXT NOT NULL, document TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS artifacts(id TEXT NOT NULL, name TEXT NOT NULL, content TEXT NOT NULL, PRIMARY KEY(id,name));
            """)

    @contextmanager
    def connection(self):
        if self.database.is_symlink():
            raise ValueError("ADO database cannot be a symbolic link")
        db = sqlite3.connect(self.database, timeout=10, isolation_level=None)
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=10000")
        try:
            yield db
        finally:
            db.close()

    @staticmethod
    def identifier(value: str) -> str:
        if not isinstance(value, str) or not SAFE_ID.fullmatch(value):
            raise ValueError("Invalid ADO entity identifier")
        return value

    def get(self, entity_id: str, revision: int | None = None) -> dict:
        self.identifier(entity_id)
        with self.connection() as db:
            if revision is None:
                row = db.execute("SELECT document FROM entities WHERE id=?", (entity_id,)).fetchone()
            else:
                row = db.execute("SELECT document FROM revisions WHERE id=? AND revision=?", (entity_id, revision)).fetchone()
        if row is None:
            raise KeyError(entity_id)
        return decode(row[0])

    def list(self, kind: str) -> list[dict]:
        with self.connection() as db:
            rows = db.execute("SELECT document FROM entities WHERE kind=? ORDER BY rowid DESC LIMIT 100", (kind,)).fetchall()
        return [decode(row[0]) for row in rows]

    def save(self, kind: str, document: dict, expected_revision: int | None, operation: str, artifacts: dict | None = None) -> dict:
        entity_id = self.identifier(document["id"])
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 1):
            raise ValueError("A positive integer revision token is required")
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT revision FROM entities WHERE id=?", (entity_id,)).fetchone()
                current = row[0] if row else None
                if expected_revision != current:
                    raise RevisionConflict("This ADO document changed. Reload before applying the edit.")
                revision = (current or 0) + 1
                saved = {**document, "revision": revision, "updated_at": timestamp()}
                text = encode(saved)
                db.execute("INSERT OR REPLACE INTO entities VALUES(?,?,?,?)", (entity_id, kind, revision, text))
                db.execute("INSERT INTO revisions VALUES(?,?,?)", (entity_id, revision, text))
                db.execute("INSERT INTO events(id,revision,at,operation,document) VALUES(?,?,?,?,?)", (entity_id, revision, saved["updated_at"], operation, text))
                portable_names = set()
                for name, content in (artifacts or {}).items():
                    artifact_name(name)
                    if name.casefold() in portable_names:
                        raise ValueError("Artifact names collide on a case-insensitive filesystem")
                    portable_names.add(name.casefold())
                    # These service artifacts describe this exact committed
                    # document. Historic nested setup snapshots keep their own
                    # original revision and must never be rewritten.
                    if (PurePosixPath(name).name in {"checkpoint.yaml", "setup_result.yaml"}
                            and isinstance(content, dict) and content.get("id") == entity_id):
                        content = {**content, "revision": revision, "updated_at": saved["updated_at"]}
                    payload = content if isinstance(content, str) else encode(content)
                    if len(payload.encode("utf-8")) > MAX_DOCUMENT_BYTES:
                        raise ValueError("Oversized artifact")
                    db.execute("INSERT INTO artifacts VALUES(?,?,?)", (entity_id, f"revisions/{revision:06d}/{name}", payload))
                db.execute("COMMIT")
                return decode(text)
            except BaseException:
                db.execute("ROLLBACK")
                raise

    def events(self, entity_id: str) -> list[dict]:
        self.identifier(entity_id)
        with self.connection() as db:
            rows = db.execute("SELECT sequence,revision,at,operation,document FROM events WHERE id=? ORDER BY sequence", (entity_id,)).fetchall()
        return [{"sequence": s, "revision": r, "at": at, "operation": op, "state": decode(doc)} for s, r, at, op, doc in rows]

    def package(self, entity_id: str) -> dict:
        state, events, rows = self._snapshot(entity_id, include_artifacts=True)
        self._validate_journal(entity_id, state, events)
        result = {"schema_version": "ado.export.v2", "state": state, "events": events,
                  "artifacts": dict(rows), "scientific_status": "UNVERIFIED", "standalone_bank_data": False, "data_format": "metaclaw.yaml-data/1"}
        # Production service never promotes synthetic or blocked outputs.
        encode(result)
        return result

    def replay(self, entity_id: str) -> dict:
        state, events, _ = self._snapshot(entity_id)
        self._validate_journal(entity_id, state, events)
        return {"schema_version": "ado.artifact-replay.v1", "mode": "RECORDED_ARTIFACT_REPLAY", "event_count": len(events),
                "final_state": state, "model_calls": 0, "solver_calls": 0,
                "limitation": "Replays committed service revisions. Search decisions use the separate controller decision replay API."}

    def _snapshot(self, entity_id: str, *, include_artifacts=False):
        self.identifier(entity_id)
        with self.connection() as db:
            db.execute("BEGIN")
            try:
                row = db.execute("SELECT document FROM entities WHERE id=?", (entity_id,)).fetchone()
                if row is None:
                    raise KeyError(entity_id)
                event_rows = db.execute("SELECT sequence,revision,at,operation,document FROM events WHERE id=? ORDER BY sequence", (entity_id,)).fetchall()
                artifact_rows = db.execute("SELECT name,content FROM artifacts WHERE id=? ORDER BY name", (entity_id,)).fetchall() if include_artifacts else []
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        events = [{"sequence": s, "revision": r, "at": at, "operation": op, "state": decode(doc)}
                  for s, r, at, op, doc in event_rows]
        return decode(row[0]), events, artifact_rows

    @staticmethod
    def _validate_journal(entity_id: str, state: dict, events: list):
        for index, event in enumerate(events, 1):
            if event["revision"] != index or event["state"]["revision"] != index or event["state"]["id"] != entity_id:
                raise ValueError("Corrupt or incomplete revision journal")
        if not events or encode(events[-1]["state"]) != encode(state):
            raise ValueError("Current state disagrees with the committed journal")

    def export_directory(self, entity_id: str, destination: str | Path) -> Path:
        package = self.package(entity_id)
        requested = Path(destination)
        if requested.is_symlink():
            raise ValueError("Export destination cannot be a symbolic link")
        destination = requested.resolve()
        if destination.exists():
            raise FileExistsError(destination)
        names = [artifact_name(name) for name in package["artifacts"]]
        if len({name.casefold() for name in names}) != len(names):
            raise ValueError("Artifact names collide on a case-insensitive filesystem")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".ado-export-", dir=destination.parent)).resolve()

        def write(name, content):
            target = temporary / artifact_name(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink() or not target.resolve().is_relative_to(temporary):
                raise ValueError("Artifact path escapes export staging directory")
            with target.open("x", encoding="utf8") as stream:
                stream.write(content); stream.flush(); os.fsync(stream.fileno())

        try:
            write("state.yaml", encode(package["state"]))
            write("events.yaml", dump_all(package["events"], sort_keys=True, max_bytes=MAX_DOCUMENT_BYTES))
            for name, content in package["artifacts"].items():
                write(name, content)
            write("manifest.yaml", encode({"schema_version": "ado.bundle.v2", "id": entity_id,
                "revision": package["state"]["revision"], "publication_state": "READY",
                "scientific_status": package["scientific_status"], "bank_data": "references_only",
                "files": ["state.yaml", "events.yaml", *names]}))
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)
            temporary.rename(destination)
            return destination
        except BaseException:
            # Only this freshly allocated private staging directory is removed.
            if temporary.parent == destination.parent and temporary.name.startswith(".ado-export-") and not temporary.is_symlink():
                shutil.rmtree(temporary)
            raise
