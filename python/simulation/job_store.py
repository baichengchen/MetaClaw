"""Transactional durable storage for MetaClaw simulation jobs.

The Flask process keeps a small in-memory projection for low-latency UI
updates, while SQLite is the source of truth for restart recovery and worker
leases.  SQLite WAL mode gives local desktop deployments durable, concurrent
reads without requiring an external database service.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import hashlib
from metaclaw_core.yaml_io import loads, dumps, YamlError
import math
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = 2
MAX_JOB_YAML_BYTES = 2 * 1024 * 1024
MAX_JOB_LOG_LINES = 1200
MAX_JOB_LOG_LINE_CHARS = 4096
MAX_NESTING_DEPTH = 24
DEFAULT_LEASE_SECONDS = 45.0
ADMISSION_TIMEOUT_SECONDS = 30.0
_JOB_ID_RE = re.compile(r"[0-9a-f]{12}\Z")
_OWNER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,127}\Z")
_SENSITIVE_KEY_RE = re.compile(
    r"(?:^|[_-])(?:authorization|credential|password|secret|token|api[_-]?key)(?:$|[_-])",
    re.IGNORECASE,
)
_TERMINAL_STATUSES = frozenset({"success", "error", "cancelled"})
_VALID_STATUSES = frozenset({"queued", "running", *_TERMINAL_STATUSES})


class JobStoreError(RuntimeError):
    """Base class for durable job store failures."""


class JobStoreCorruptError(JobStoreError):
    """Raised when the database or a persisted job cannot be trusted."""


class JobStoreConflictError(JobStoreError):
    """Raised on an optimistic-version or lease ownership conflict."""


class JobStoreValidationError(JobStoreError):
    """Raised when a job cannot be safely persisted."""


def _read_job_document(text):
    try:
        value = loads(text, max_bytes=MAX_JOB_YAML_BYTES, max_depth=MAX_NESTING_DEPTH + 2)
    except (YamlError, TypeError) as exc:
        raise JobStoreCorruptError('A persisted job contains invalid bounded YAML.') from exc
    if not isinstance(value, dict):
        raise JobStoreCorruptError('A persisted job must be a YAML mapping.')
    return value


@dataclass(frozen=True)
class StoredJob:
    job: dict[str, Any]
    owner_id: str
    version: int
    lease_owner: str | None
    lease_expires_at: float | None


def _utc_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _redacted_data_value(value: Any, *, depth: int = 0) -> Any:
    if depth > MAX_NESTING_DEPTH:
        return "[maximum nesting depth exceeded]"
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for raw_key, raw_value in value.items():
            key = str(raw_key)
            result[key] = (
                "[redacted]"
                if _SENSITIVE_KEY_RE.search(key)
                else _redacted_data_value(raw_value, depth=depth + 1)
            )
        return result
    if isinstance(value, (list, tuple)):
        return [_redacted_data_value(item, depth=depth + 1) for item in value]
    return str(value)


def _bounded_job_payload(job: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    safe = _redacted_data_value(copy.deepcopy(dict(job)))
    if not isinstance(safe, dict):
        raise JobStoreValidationError("Job payload must be a YAML mapping.")
    safe.pop("_owner_id", None)
    safe.pop("_store_version", None)
    safe.pop("_lease_owner", None)
    logs = safe.get("logs")
    if not isinstance(logs, list):
        logs = []
    log_start = safe.get("log_start_index", 0)
    if isinstance(log_start, bool) or not isinstance(log_start, int) or log_start < 0:
        raise JobStoreValidationError("log_start_index must be a nonnegative integer.")
    safe["log_start_index"] = log_start + max(0, len(logs) - MAX_JOB_LOG_LINES)
    safe["logs"] = [str(line)[:MAX_JOB_LOG_LINE_CHARS] for line in logs[-MAX_JOB_LOG_LINES:]]

    encoded = dumps(safe, max_bytes=64 * 1024 * 1024)
    if len(encoded.encode("utf-8")) > MAX_JOB_YAML_BYTES:
        # Results can contain dense solver arrays.  Persist their integrity
        # hash and omission notice rather than allowing an unbounded DB row;
        # large scientific artifacts remain in the engine's artifact plane.
        result = safe.get("result")
        result_encoded = dumps(result, max_bytes=64 * 1024 * 1024).encode("utf-8")
        safe["result"] = {
            "durable_payload_omitted": True,
            "encoding": "metaclaw.yaml-data/1",
            "reason": "Result exceeded the durable control-plane YAML limit.",
            "sha256": hashlib.sha256(result_encoded).hexdigest(),
            "byte_length": len(result_encoded),
        }
        encoded = dumps(safe, max_bytes=64 * 1024 * 1024)
    if len(encoded.encode("utf-8")) > MAX_JOB_YAML_BYTES:
        raise JobStoreValidationError(
            f"Job payload exceeds the {MAX_JOB_YAML_BYTES}-byte durable limit."
        )
    return encoded, safe


class SQLiteJobStore:
    """Small SQLite-backed job repository with atomic worker leases."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        busy_timeout_ms: int = 5000,
    ) -> None:
        self.path = Path(path).expanduser().resolve(strict=False)
        self.lease_seconds = max(10.0, min(float(lease_seconds), 300.0))
        self.busy_timeout_ms = max(100, min(int(busy_timeout_ms), 60_000))
        self._initialization_lock = threading.Lock()
        self._initialized = False
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            str(self.path),
            timeout=self.busy_timeout_ms / 1000.0,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._initialization_lock:
            if self._initialized:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with self._connection() as connection:
                    integrity = connection.execute("PRAGMA quick_check").fetchone()
                    if integrity is None or str(integrity[0]).lower() != "ok":
                        raise JobStoreCorruptError("SQLite integrity verification failed.")
                    connection.execute("PRAGMA journal_mode=WAL")
                    connection.execute("PRAGMA synchronous=FULL")
                    connection.executescript(
                        """
                        CREATE TABLE IF NOT EXISTS job_store_meta (
                            key TEXT PRIMARY KEY,
                            value TEXT NOT NULL
                        );
                        CREATE TABLE IF NOT EXISTS jobs (
                            id TEXT PRIMARY KEY,
                            owner_id TEXT NOT NULL,
                            status TEXT NOT NULL,
                            queue_seq INTEGER,
                            payload_yaml TEXT NOT NULL,
                            version INTEGER NOT NULL DEFAULT 1,
                            lease_owner TEXT,
                            lease_pid INTEGER,
                            lease_expires_at REAL,
                            created_at REAL NOT NULL,
                            updated_at REAL NOT NULL
                        );
                        CREATE INDEX IF NOT EXISTS jobs_status_queue_idx
                            ON jobs(status, queue_seq, created_at);
                        """
                    )
                    connection.execute("BEGIN IMMEDIATE")
                    try:
                        current = connection.execute(
                            "SELECT value FROM job_store_meta WHERE key='schema_version'"
                        ).fetchone()
                        columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
                        version = int(current[0]) if current is not None else (1 if 'payload_json' in columns else SCHEMA_VERSION)
                        if version == 1:
                            self._migrate_v1(connection, columns)
                        elif version != SCHEMA_VERSION or 'payload_yaml' not in columns:
                            raise JobStoreCorruptError(f"Unsupported durable job schema version {version}.")
                        connection.execute(
                            "INSERT OR REPLACE INTO job_store_meta(key, value) VALUES('schema_version', ?)",
                            (str(SCHEMA_VERSION),),
                        )
                        connection.execute(
                            "INSERT OR IGNORE INTO job_store_meta(key, value) VALUES('queue_sequence', '0')"
                        )
                        for key, value in (
                            ("worker_lease_owner", ""), ("worker_lease_pid", "0"), ("worker_lease_expires_at", "0"),
                        ):
                            connection.execute(
                                "INSERT OR IGNORE INTO job_store_meta(key, value) VALUES(?, ?)", (key, value),
                            )
                        connection.execute("COMMIT")
                    except BaseException:
                        connection.execute("ROLLBACK")
                        raise
            except JobStoreError:
                raise
            except (sqlite3.DatabaseError, OSError, ValueError) as exc:
                raise JobStoreCorruptError(
                    "The durable job database could not be initialized safely."
                ) from exc
            self._initialized = True

    @staticmethod
    def _migrate_v1(connection, columns) -> None:
        """One atomic migration; preserve original records and every lease/version.

        Legacy JSON syntax is read by the YAML flow parser. An active old worker
        must finish before the column transition; it is never killed or hidden.
        """
        if 'payload_json' not in columns or 'payload_yaml' in columns:
            raise JobStoreCorruptError('Legacy job schema columns are inconsistent.')
        now = time.time()
        worker = connection.execute("SELECT value FROM job_store_meta WHERE key='worker_lease_expires_at'").fetchone()
        running = connection.execute("SELECT 1 FROM jobs WHERE lease_expires_at > ? LIMIT 1", (now,)).fetchone()
        if running or worker and float(worker[0]) > now:
            raise JobStoreConflictError('An existing runtime holds a job lease. Finish its work before upgrading the job data format.')
        connection.execute("CREATE TABLE IF NOT EXISTS job_store_legacy_v1_records (id TEXT PRIMARY KEY, payload_json TEXT NOT NULL)")
        for row in connection.execute("SELECT id, payload_json FROM jobs"):
            original = row['payload_json']
            value = loads(original, max_bytes=MAX_JOB_YAML_BYTES, max_depth=MAX_NESTING_DEPTH + 2)
            if not isinstance(value, dict) or value.get('id') != row['id']:
                raise JobStoreCorruptError('A legacy job failed identity validation; migration was rolled back.')
            encoded = dumps(value, max_bytes=MAX_JOB_YAML_BYTES, max_depth=MAX_NESTING_DEPTH + 2)
            connection.execute("INSERT INTO job_store_legacy_v1_records(id,payload_json) VALUES(?,?)", (row['id'], original))
            connection.execute("UPDATE jobs SET payload_json=? WHERE id=?", (encoded, row['id']))
        connection.execute("ALTER TABLE jobs RENAME COLUMN payload_json TO payload_yaml")
        connection.execute("INSERT INTO job_store_meta(key,value) VALUES('format_migration','v1 legacy flow to metaclaw.yaml-data/1; original records retained')")

    @staticmethod
    def _validate_identity(job_id: str, owner_id: str) -> None:
        if not _JOB_ID_RE.fullmatch(job_id):
            raise JobStoreValidationError("Job ID must be 12 lowercase hexadecimal characters.")
        if not _OWNER_RE.fullmatch(owner_id):
            raise JobStoreValidationError("Job owner is invalid.")

    @staticmethod
    def _decode_row(row: sqlite3.Row) -> StoredJob:
        try:
            payload = _read_job_document(str(row["payload_yaml"]))
        except (YamlError, TypeError) as exc:
            raise JobStoreCorruptError(
                f"Persisted job {row['id']} contains invalid YAML."
            ) from exc
        if not isinstance(payload, dict) or str(payload.get("id")) != str(row["id"]):
            raise JobStoreCorruptError(
                f"Persisted job {row['id']} failed identity validation."
            )
        payload["_owner_id"] = str(row["owner_id"])
        return StoredJob(
            job=payload,
            owner_id=str(row["owner_id"]),
            version=int(row["version"]),
            lease_owner=str(row["lease_owner"]) if row["lease_owner"] else None,
            lease_expires_at=(
                float(row["lease_expires_at"])
                if row["lease_expires_at"] is not None
                else None
            ),
        )

    def create(self, job: Mapping[str, Any], owner_id: str) -> StoredJob:
        job_id = str(job.get("id") or "")
        status = str(job.get("status") or "")
        self._validate_identity(job_id, owner_id)
        if status != "queued":
            raise JobStoreValidationError("New jobs must start in queued state.")
        payload_yaml, safe = _bounded_job_payload(job)
        now = time.time()
        try:
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    """
                    INSERT INTO jobs(
                        id, owner_id, status, queue_seq, payload_yaml, version,
                        created_at, updated_at
                    ) VALUES(?, ?, 'queued', NULL, ?, 1, ?, ?)
                    """,
                    (job_id, owner_id, payload_yaml, now, now),
                )
                connection.commit()
        except sqlite3.IntegrityError as exc:
            raise JobStoreConflictError(f"Job {job_id} already exists.") from exc
        safe["_owner_id"] = owner_id
        return StoredJob(safe, owner_id, 1, None, None)

    def allocate_queue_sequence(
        self,
        job_id: str,
        owner_id: str,
        *,
        max_pending: int | None = None,
    ) -> int:
        self._validate_identity(job_id, owner_id)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT owner_id, status, payload_yaml FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if row is None or str(row["owner_id"]) != owner_id:
                connection.rollback()
                raise JobStoreConflictError("Unknown job or owner mismatch.")
            if str(row["status"]) != "queued":
                connection.rollback()
                raise JobStoreConflictError("Only queued jobs receive queue sequence numbers.")
            if max_pending is not None:
                pending = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM jobs WHERE status='queued'"
                    ).fetchone()[0]
                )
                # The newly created job is already included in this count.
                if pending > max(1, int(max_pending)):
                    connection.rollback()
                    raise JobStoreConflictError("The durable simulation queue is full.")
            sequence_row = connection.execute(
                "SELECT value FROM job_store_meta WHERE key='queue_sequence'"
            ).fetchone()
            sequence = int(sequence_row[0] if sequence_row else 0) + 1
            payload = _read_job_document(str(row["payload_yaml"]))
            payload["queue_seq"] = sequence
            encoded, _ = _bounded_job_payload(payload)
            now = time.time()
            connection.execute(
                "UPDATE job_store_meta SET value=? WHERE key='queue_sequence'",
                (str(sequence),),
            )
            connection.execute(
                """
                UPDATE jobs
                SET queue_seq=?, payload_yaml=?, version=version+1, updated_at=?
                WHERE id=?
                """,
                (sequence, encoded, now, job_id),
            )
            connection.commit()
            return sequence

    def save(
        self,
        job: Mapping[str, Any],
        owner_id: str,
        *,
        lease_owner: str | None = None,
        expected_version: int | None = None,
    ) -> StoredJob:
        job_id = str(job.get("id") or "")
        status = str(job.get("status") or "")
        self._validate_identity(job_id, owner_id)
        if status not in _VALID_STATUSES:
            raise JobStoreValidationError(f"Invalid job status: {status!r}.")
        payload_yaml, safe = _bounded_job_payload(job)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None or str(row["owner_id"]) != owner_id:
                connection.rollback()
                raise JobStoreConflictError("Unknown job or owner mismatch.")
            current_version = int(row["version"])
            if expected_version is not None and current_version != expected_version:
                connection.rollback()
                raise JobStoreConflictError("The durable job was concurrently modified.")
            current_lease = str(row["lease_owner"]) if row["lease_owner"] else None
            current_status = str(row["status"])
            if current_status == "running" and current_lease != lease_owner:
                connection.rollback()
                raise JobStoreConflictError("The running job lease is owned by another worker.")
            if current_status in _TERMINAL_STATUSES and status != current_status:
                connection.rollback()
                raise JobStoreConflictError("Terminal job state cannot be reopened.")
            next_version = current_version + 1
            now = time.time()
            clear_lease = status in _TERMINAL_STATUSES
            connection.execute(
                """
                UPDATE jobs
                SET status=?, queue_seq=?, payload_yaml=?, version=?,
                    lease_owner=CASE WHEN ? THEN NULL ELSE lease_owner END,
                    lease_pid=CASE WHEN ? THEN NULL ELSE lease_pid END,
                    lease_expires_at=CASE WHEN ? THEN NULL ELSE lease_expires_at END,
                    updated_at=?
                WHERE id=?
                """,
                (
                    status,
                    job.get("queue_seq"),
                    payload_yaml,
                    next_version,
                    clear_lease,
                    clear_lease,
                    clear_lease,
                    now,
                    job_id,
                ),
            )
            connection.commit()
        safe["_owner_id"] = owner_id
        return StoredJob(
            safe,
            owner_id,
            next_version,
            None if clear_lease else current_lease,
            None if clear_lease else row["lease_expires_at"],
        )

    def claim(self, job_id: str, worker_id: str, worker_pid: int) -> StoredJob | None:
        if not worker_id or len(worker_id) > 160:
            raise JobStoreValidationError("Worker identity is invalid.")
        now = time.time()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None or str(row["status"]) != "queued":
                connection.rollback()
                return None
            payload = _read_job_document(str(row["payload_yaml"]))
            payload.update(
                status="running",
                dispatch_started=True,
                started_at=payload.get("started_at") or _utc_text(),
                updated_at=_utc_text(),
            )
            payload_yaml, _ = _bounded_job_payload(payload)
            next_version = int(row["version"]) + 1
            lease_expires = now + self.lease_seconds
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status='running', payload_yaml=?, version=?, lease_owner=?,
                    lease_pid=?, lease_expires_at=?, updated_at=?
                WHERE id=? AND status='queued'
                """,
                (
                    payload_yaml,
                    next_version,
                    worker_id,
                    int(worker_pid),
                    lease_expires,
                    now,
                    job_id,
                ),
            )
            if cursor.rowcount != 1:
                connection.rollback()
                return None
            connection.commit()
            claimed = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._decode_row(claimed)

    def acquire_worker_lease(self, worker_id: str, worker_pid: int) -> bool:
        """Acquire or renew the singleton solver-dispatch lease."""

        if not worker_id or len(worker_id) > 160:
            raise JobStoreValidationError("Worker identity is invalid.")
        now = time.time()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            values = {
                str(row["key"]): str(row["value"])
                for row in connection.execute(
                    "SELECT key, value FROM job_store_meta WHERE key LIKE 'worker_lease_%'"
                ).fetchall()
            }
            current_owner = values.get("worker_lease_owner", "")
            try:
                current_expires = float(values.get("worker_lease_expires_at", "0"))
            except ValueError:
                connection.rollback()
                raise JobStoreCorruptError("The durable worker lease is malformed.")
            if current_owner and current_owner != worker_id and current_expires > now:
                connection.rollback()
                return False
            updates = {
                "worker_lease_owner": worker_id,
                "worker_lease_pid": str(int(worker_pid)),
                "worker_lease_expires_at": str(now + self.lease_seconds),
            }
            connection.executemany(
                "UPDATE job_store_meta SET value=? WHERE key=?",
                ((value, key) for key, value in updates.items()),
            )
            connection.commit()
            return True

    def heartbeat_worker_lease(self, worker_id: str) -> bool:
        now = time.time()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            owner_row = connection.execute(
                "SELECT value FROM job_store_meta WHERE key='worker_lease_owner'"
            ).fetchone()
            if owner_row is None or str(owner_row[0]) != worker_id:
                connection.rollback()
                return False
            connection.execute(
                "UPDATE job_store_meta SET value=? WHERE key='worker_lease_expires_at'",
                (str(now + self.lease_seconds),),
            )
            connection.commit()
            return True

    def heartbeat(self, job_id: str, worker_id: str) -> bool:
        now = time.time()
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET lease_expires_at=?, updated_at=?
                WHERE id=? AND status='running' AND lease_owner=?
                """,
                (now + self.lease_seconds, now, job_id, worker_id),
            )
            return cursor.rowcount == 1

    def recover(self, *, now: float | None = None) -> tuple[StoredJob, ...]:
        """Load jobs and fail closed any expired running lease."""

        recovery_time = time.time() if now is None else float(now)
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                "SELECT * FROM jobs ORDER BY COALESCE(queue_seq, 9223372036854775807), created_at"
            ).fetchall()
            for row in rows:
                if (
                    str(row["status"]) == "queued"
                    and row["queue_seq"] is None
                    and recovery_time - float(row["created_at"]) > ADMISSION_TIMEOUT_SECONDS
                ):
                    payload = _read_job_document(str(row["payload_yaml"]))
                    message = "Job admission was interrupted before durable queue insertion."
                    logs = list(payload.get("logs") or [])
                    logs.append(f"[{_utc_text()}] ERROR: {message}")
                    payload.update(
                        status="error",
                        phase="Interrupted",
                        phase_detail=message,
                        progress=1.0,
                        error=message,
                        finished_at=_utc_text(),
                        updated_at=_utc_text(),
                        logs=logs[-MAX_JOB_LOG_LINES:],
                    )
                    encoded, _ = _bounded_job_payload(payload)
                    connection.execute(
                        """
                        UPDATE jobs
                        SET status='error', payload_yaml=?, version=version+1,
                            updated_at=?
                        WHERE id=? AND status='queued' AND queue_seq IS NULL
                        """,
                        (encoded, recovery_time, row["id"]),
                    )
                    continue
                if str(row["status"]) != "running":
                    continue
                expires = float(row["lease_expires_at"] or 0.0)
                if expires > recovery_time:
                    continue
                payload = _read_job_document(str(row["payload_yaml"]))
                message = "Job execution was interrupted before durable completion."
                logs = list(payload.get("logs") or [])
                logs.append(f"[{_utc_text()}] ERROR: {message}")
                payload.update(
                    status="error",
                    phase="Interrupted",
                    phase_detail=message,
                    progress=1.0,
                    error=message,
                    finished_at=_utc_text(),
                    updated_at=_utc_text(),
                    logs=logs[-MAX_JOB_LOG_LINES:],
                )
                encoded, _ = _bounded_job_payload(payload)
                connection.execute(
                    """
                    UPDATE jobs
                    SET status='error', payload_yaml=?, version=version+1,
                        lease_owner=NULL, lease_pid=NULL, lease_expires_at=NULL,
                        updated_at=?
                    WHERE id=? AND status='running'
                    """,
                    (encoded, recovery_time, row["id"]),
                )
            connection.commit()
            recovered = connection.execute(
                "SELECT * FROM jobs ORDER BY COALESCE(queue_seq, 9223372036854775807), created_at"
            ).fetchall()
        return tuple(self._decode_row(row) for row in recovered)

    def get(self, job_id: str) -> StoredJob | None:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._decode_row(row) if row is not None else None

    def delete(self, job_id: str, *, owner_id: str | None = None) -> bool:
        with self._connection() as connection:
            if owner_id is None:
                cursor = connection.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            else:
                cursor = connection.execute(
                    "DELETE FROM jobs WHERE id=? AND owner_id=?", (job_id, owner_id)
                )
            return cursor.rowcount == 1

    def prune_terminal(self, keep: int) -> int:
        keep_count = max(0, int(keep))
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                """
                SELECT id FROM jobs
                WHERE status IN ('success', 'error', 'cancelled')
                ORDER BY updated_at DESC
                """
            ).fetchall()
            victims = [str(row["id"]) for row in rows[keep_count:]]
            if victims:
                connection.executemany("DELETE FROM jobs WHERE id=?", ((job_id,) for job_id in victims))
            connection.commit()
        return len(victims)


__all__: Iterable[str] = (
    "DEFAULT_LEASE_SECONDS",
    "JobStoreConflictError",
    "JobStoreCorruptError",
    "JobStoreError",
    "JobStoreValidationError",
    "MAX_JOB_YAML_BYTES",
    "MAX_JOB_LOG_LINE_CHARS",
    "MAX_JOB_LOG_LINES",
    "SQLiteJobStore",
    "StoredJob",
)
