"""Transactional, owner-scoped Filter Studio checkpoints and bounded job discovery.

The database is the recovery source. Historical ownerless ``result.json`` files
are never imported. Records contain non-secret control-plane principal IDs,
never browser session tokens. Search threads are not recreated on load.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterator, Mapping

from metaclaw_core import yaml_io


RECORD_SCHEMA = "metaclaw.filter-studio.saved-job/1"
STORAGE_VERSION = 2
MAX_JOB_BYTES = 16 * 1024 * 1024
MAX_SUMMARY_BYTES = 4096
MAX_LIST_JOBS = 50
_JOB_ID = re.compile(r"[0-9a-f]{16}\Z")
_OWNER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,127}\Z")
_STATUSES = {"running", "completed", "stopped", "failed"}
_FIELDS = ("job_id", "status", "spec", "search", "progress", "best", "result", "error",
           "created_at", "finished_at")


class StudioStoreError(RuntimeError):
    """A durable checkpoint could not be read or written."""


def job_summary(job: Mapping[str, Any]) -> dict[str, Any]:
    best = job.get("best")
    return {"job_id": job["job_id"], "status": job["status"], "created_at": job["created_at"],
            "finished_at": job.get("finished_at"), "has_result": isinstance(job.get("result"), Mapping),
            "best": ({key: best.get(key) for key in ("id", "label", "feasible", "mask_margin_db")}
                     if isinstance(best, Mapping) else None)}


def _decode(raw: bytes | str, *, max_bytes: int = MAX_JOB_BYTES) -> Any:
    # The owned codec also reads legacy flow documents during v1 migration.
    return yaml_io.loads(raw, max_bytes=max_bytes)


def _timestamp(value: Any, *, optional: bool = False) -> bool:
    return ((optional and value is None) or
            (not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0))


def _candidate_shape(value: Any) -> bool:
    """Structural recovery admission, not another circuit solve or a scientific acceptance check."""
    if (not isinstance(value, dict) or not isinstance(value.get("id"), str) or not value["id"]
            or not isinstance(value.get("label"), str) or not isinstance(value.get("source"), str)
            or not isinstance(value.get("feasible"), bool)
            or not all(isinstance(value.get(key), dict) for key in ("design", "divider", "metrics", "geometry", "fidelity"))
            or not all(isinstance(value.get(key), list) for key in
                       ("frequencies_hz", "s11_db", "s21_db", "s21_phase_deg", "group_delay_ns",
                        "paths", "cross_couplings", "path_contributions", "violations"))):
        return False
    points = len(value["frequencies_hz"])
    if points < 2 or any(len(value[key]) != points for key in ("s11_db", "s21_db", "s21_phase_deg", "group_delay_ns")):
        return False
    if any(not isinstance(item, dict) for key in ("paths", "cross_couplings", "path_contributions", "violations") for item in value[key]):
        return False
    if any(not all(isinstance(path.get(key), list) and all(isinstance(item, dict) for item in path[key])
                   for key in ("resonators", "sections")) for path in value["paths"]):
        return False
    if any(not all(isinstance(path.get(key), list) and len(path[key]) == points for key in ("magnitude", "phase_deg"))
           for path in value["path_contributions"]):
        return False
    geometry = value["geometry"]
    if (not isinstance(geometry.get("board"), dict)
            or not all(isinstance(geometry.get(key), list) and all(isinstance(item, dict) for item in geometry[key])
                       for key in ("polygons", "ports"))
            or any(not isinstance(polygon.get("points"), list) for polygon in geometry["polygons"])):
        return False
    return (all(isinstance(value["divider"].get(key), list)
                for key in ("split_percent", "branch_impedance_ohm", "branch_length_mm"))
            and isinstance(value["metrics"].get("transmission_zeros_hz"), list)
            and isinstance(value["fidelity"].get("neglected"), list))


def _result_shape(value: Any) -> bool:
    if (not isinstance(value, dict) or value.get("schema") != "metaclaw.filter-studio.result/1"
            or value.get("status") not in {"completed", "stopped"}
            or not all(isinstance(value.get(key), list) for key in ("candidates", "controls", "history"))
            or not all(_candidate_shape(candidate) for key in ("candidates", "controls") for candidate in value[key])
            or (value.get("best") is not None and not _candidate_shape(value["best"]))
            or not all(isinstance(row, dict) for row in value["history"])):
        return False
    return ("control_runs" not in value or
            (isinstance(value["control_runs"], list) and all(isinstance(row, dict) for row in value["control_runs"])))


class FilterStudioStore:
    def __init__(self, output_dir: Path) -> None:
        self.path = Path(output_dir) / "jobs.sqlite3"

    @contextmanager
    def _connection(self, *, create: bool = False) -> Iterator[sqlite3.Connection]:
        connection = None
        try:
            if create:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(self.path), timeout=3.0)
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version != STORAGE_VERSION:
                # Recheck under the same write transaction that publishes the
                # migration. A second runtime cannot perform a partial migration.
                connection.execute("BEGIN IMMEDIATE")
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version == 0 and create:
                    connection.execute("CREATE TABLE studio_jobs ("
                                       "job_id TEXT PRIMARY KEY, owner TEXT NOT NULL, created_at REAL NOT NULL, "
                                       "summary_yaml BLOB NOT NULL, payload_yaml BLOB NOT NULL)")
                    connection.execute("CREATE INDEX studio_jobs_owner_created "
                                       "ON studio_jobs(owner, created_at DESC, job_id DESC)")
                    connection.execute(f"PRAGMA user_version={STORAGE_VERSION}")
                elif version == 1:
                    self._migrate_v1(connection)
                elif version != STORAGE_VERSION:
                    raise StudioStoreError("Saved Filter Studio jobs use an unsupported storage format.")
                connection.commit()
            yield connection
        except (OSError, sqlite3.Error) as exc:
            raise StudioStoreError("Saved Filter Studio jobs are unavailable on this runtime.") from exc
        finally:
            if connection is not None:
                connection.close()

    @staticmethod
    def _valid_job(job: Any, job_id: str, owner: str) -> bool:
        return (isinstance(job, dict) and job.get("schema") == RECORD_SCHEMA and job.get("owner") == owner
                and job.get("job_id") == job_id and job.get("status") in _STATUSES
                and all(isinstance(job.get(key), dict) for key in ("spec", "search", "progress"))
                and _timestamp(job.get("created_at")) and _timestamp(job.get("finished_at"), optional=True)
                and (job.get("best") is None or _candidate_shape(job["best"]))
                and (job.get("result") is None or _result_shape(job["result"]))
                and (job.get("error") is None or isinstance(job["error"], str)))

    @classmethod
    def _migrate_v1(cls, connection: sqlite3.Connection) -> None:
        """Retain original rows and publish bounded YAML in one SQLite transaction.

        Filter Studio has no durable worker lease or revision field. Status and
        owner are preserved; the service's existing recovery logic projects an
        interrupted running checkpoint as stopped without recreating a worker.
        """
        connection.execute("CREATE TABLE studio_jobs_legacy_v1 AS SELECT * FROM studio_jobs")
        for job_id, owner, created_at, raw_summary, raw_payload in connection.execute(
                "SELECT job_id, owner, created_at, summary, payload FROM studio_jobs_legacy_v1"):
            try:
                if (not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id)
                        or not isinstance(owner, str) or not _OWNER.fullmatch(owner)):
                    raise ValueError("Invalid saved owner or identity")
                job = _decode(raw_payload)
                summary = _decode(raw_summary, max_bytes=MAX_SUMMARY_BYTES)
                if (not cls._valid_job(job, job_id, owner) or created_at != job["created_at"]
                        or summary != job_summary(job)):
                    raise ValueError("Invalid saved record or summary binding")
                payload_yaml = yaml_io.dumps(job, max_bytes=MAX_JOB_BYTES).encode("utf-8")
                summary_yaml = yaml_io.dumps(summary, max_bytes=MAX_SUMMARY_BYTES).encode("utf-8")
            except (ValueError, TypeError, RecursionError, UnicodeError) as exc:
                raise StudioStoreError("Legacy Filter Studio migration failed validation; original rows are unchanged.") from exc
            connection.execute("UPDATE studio_jobs SET summary=?, payload=? WHERE job_id=?",
                               (summary_yaml, payload_yaml, job_id))
        connection.execute("ALTER TABLE studio_jobs RENAME COLUMN summary TO summary_yaml")
        connection.execute("ALTER TABLE studio_jobs RENAME COLUMN payload TO payload_yaml")
        connection.execute(f"PRAGMA user_version={STORAGE_VERSION}")

    def save(self, job: Mapping[str, Any]) -> None:
        job_id, owner = job.get("job_id"), job.get("owner")
        if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id) or not isinstance(owner, str) or not _OWNER.fullmatch(owner):
            raise StudioStoreError("Cannot save a Filter Studio job without a valid owner and job ID.")
        body = {"schema": RECORD_SCHEMA, "owner": owner, **{key: job.get(key) for key in _FIELDS}}
        try:
            payload = yaml_io.dumps(body, max_bytes=MAX_JOB_BYTES).encode("utf-8")
            summary = yaml_io.dumps(job_summary(job), max_bytes=MAX_SUMMARY_BYTES).encode("utf-8")
        except (ValueError, TypeError, RecursionError) as exc:
            raise StudioStoreError("The Filter Studio checkpoint is not valid bounded YAML.") from exc
        if len(payload) > MAX_JOB_BYTES or len(summary) > MAX_SUMMARY_BYTES:
            raise StudioStoreError("The Filter Studio checkpoint exceeds the saved-job size limit.")
        with self._connection(create=True) as connection, connection:
            existing = connection.execute("SELECT owner FROM studio_jobs WHERE job_id=?", (job_id,)).fetchone()
            if existing is not None and existing[0] != owner:
                raise StudioStoreError("Cannot change the owner of a saved Filter Studio job.")
            connection.execute("INSERT INTO studio_jobs(job_id, owner, created_at, summary_yaml, payload_yaml) VALUES(?,?,?,?,?) "
                               "ON CONFLICT(job_id) DO UPDATE SET summary_yaml=excluded.summary_yaml, payload_yaml=excluded.payload_yaml",
                               (job_id, owner, job["created_at"], summary, payload))

    def load(self, job_id: str, owner: str) -> dict[str, Any] | None:
        if not _JOB_ID.fullmatch(job_id) or not _OWNER.fullmatch(owner) or not self.path.is_file():
            return None
        with self._connection() as connection:
            row = connection.execute("SELECT payload_yaml FROM studio_jobs WHERE job_id=? AND owner=? "
                                     "AND length(payload_yaml)<=?", (job_id, owner, MAX_JOB_BYTES)).fetchone()
        if row is None:
            return None
        try:
            job = _decode(row[0])
            if not self._valid_job(job, job_id, owner):
                return None
            return {"owner": owner, **{key: job.get(key) for key in _FIELDS}}
        except (ValueError, TypeError, RecursionError, UnicodeError):
            return None

    def list(self, owner: str, limit: int = MAX_LIST_JOBS) -> tuple[list[dict[str, Any]], bool]:
        if not _OWNER.fullmatch(owner) or not self.path.is_file():
            return [], False
        limit = max(1, min(int(limit), MAX_LIST_JOBS))
        with self._connection() as connection:
            rows = connection.execute("SELECT job_id, summary_yaml FROM studio_jobs WHERE owner=? "
                                      "AND length(summary_yaml)<=? AND length(payload_yaml)<=? "
                                      "ORDER BY created_at DESC, job_id DESC LIMIT ?",
                                      (owner, MAX_SUMMARY_BYTES, MAX_JOB_BYTES, limit + 1)).fetchall()
        summaries = []
        for job_id, raw in rows[:limit]:
            try:
                summary = _decode(raw, max_bytes=MAX_SUMMARY_BYTES)
                if (isinstance(summary, dict) and summary.get("job_id") == job_id and _JOB_ID.fullmatch(job_id)
                        and summary.get("status") in _STATUSES and _timestamp(summary.get("created_at"))
                        and _timestamp(summary.get("finished_at"), optional=True)
                        and isinstance(summary.get("has_result"), bool)
                        and (summary.get("best") is None or isinstance(summary["best"], dict))):
                    summaries.append(summary)
            except (ValueError, TypeError, RecursionError, UnicodeError):
                continue
        return summaries, len(rows) > limit
