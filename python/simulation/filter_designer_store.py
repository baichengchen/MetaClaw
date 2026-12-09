"""Transactional, owner-scoped Filter Designer checkpoints and SQLite persistence.

Persists background jobs and DesignRun documents under METACLAW_FILTER_DESIGNER_ROOT
(default output/filter_designer). On process restart, any non-terminal job reopens
as FAILED with reason 'interrupted by runtime restart' (never silently restarted).
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from numbers import Integral, Real
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Iterator, Mapping

from metaclaw_core import yaml_io

JOB_RECORD_SCHEMA = "metaclaw.filter-designer.saved-job/1"
RUN_RECORD_SCHEMA = "metaclaw.filter-designer.saved-run/1"
DESIGN_RUN_SCHEMA = "metaclaw.filter-design-run/1"
STORAGE_VERSION = 1

MAX_JOB_BYTES = 16 * 1024 * 1024
MAX_RUN_BYTES = 16 * 1024 * 1024
MAX_SUMMARY_BYTES = 8192
MAX_LIST_ITEMS = 50
MAX_RETAINED_PER_OWNER = 100

_JOB_ID = re.compile(r"[0-9a-f]{16}\Z")
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}\Z")
_OWNER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,127}\Z")

JOB_STATES = (
    "QUEUED",
    "ADMITTED",
    "PREPARED",
    "RUNNING",
    "POSTPROCESS",
    "QUALIFYING",
    "COMPLETED",
    "REJECTED",
    "FAILED",
    "CANCELLED",
)
TERMINAL_JOB_STATES = ("COMPLETED", "REJECTED", "FAILED", "CANCELLED")


class DesignerStoreError(RuntimeError):
    """A durable checkpoint could not be read or written."""


def _json_safe(value: Any) -> Any:
    """Project numeric scalars, tuples and dataclasses into plain wire data."""
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "to_dict"):
        return _json_safe(value.to_dict())
    return value


def _optimizer_document(value: Any) -> dict[str, Any]:
    """Normalize the strict-YAML optimizer document and refuse ambiguous seeds."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise DesignerStoreError("The DesignRun optimizer must be a mapping.")
    result = _json_safe(value)
    if "seed" in result:
        seed = value["seed"]
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise DesignerStoreError("The DesignRun optimizer seed must be an integer scalar.")
        seed = int(seed)
        if not 0 <= seed <= 2**63 - 1:
            raise DesignerStoreError("The DesignRun optimizer seed is outside the supported range.")
        result["seed"] = seed
    return result


def job_summary(job: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job["job_id"],
        "kind": job.get("kind", "job"),
        "state": job["state"],
        "phase": job.get("phase", ""),
        "created_at": job["created_at"],
        "finished_at": job.get("finished_at"),
        "has_result": job.get("result") is not None,
        "error": job.get("error"),
    }


def run_summary(run: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "run_id": run["run_id"],
        "prompt": run.get("prompt", ""),
        "best_verified_revision": run.get("best_verified_revision"),
        "best_predicted_revision": run.get("best_predicted_revision"),
        "candidate_count": len(run.get("candidates") or ()),
        "lineage_count": len(run.get("lineage") or ()),
        "created_at": run.get("created_at", 0.0),
    }


def _decode(raw: bytes | str, *, max_bytes: int = MAX_JOB_BYTES) -> Any:
    try:
        return yaml_io.loads(raw, max_bytes=max_bytes)
    except (ValueError, TypeError, RecursionError, UnicodeError) as exc:
        raise DesignerStoreError("Saved Filter Designer data could not be decoded.") from exc


class FilterDesignerStore:
    """Owner-scoped durable persistence for Filter Designer jobs and DesignRun lineages."""

    def __init__(self, output_dir: Path, *, max_retained: int = MAX_RETAINED_PER_OWNER) -> None:
        self.output_dir = Path(output_dir)
        self.path = self.output_dir / "designer.sqlite3"
        self.max_retained = max(1, int(max_retained))

    @contextmanager
    def _connection(self, *, create: bool = False) -> Iterator[sqlite3.Connection]:
        connection = None
        try:
            if create:
                self.output_dir.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(self.path), timeout=5.0)
            connection.row_factory = sqlite3.Row
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and create:
                connection.execute("BEGIN IMMEDIATE")
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS designer_jobs ("
                        "job_id TEXT PRIMARY KEY, "
                        "owner TEXT NOT NULL, "
                        "created_at REAL NOT NULL, "
                        "state TEXT NOT NULL, "
                        "summary_yaml BLOB NOT NULL, "
                        "payload_yaml BLOB NOT NULL)"
                    )
                    connection.execute(
                        "CREATE INDEX IF NOT EXISTS designer_jobs_owner_created "
                        "ON designer_jobs(owner, created_at DESC, job_id DESC)"
                    )
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS designer_runs ("
                        "run_id TEXT PRIMARY KEY, "
                        "owner TEXT NOT NULL, "
                        "created_at REAL NOT NULL, "
                        "summary_yaml BLOB NOT NULL, "
                        "payload_yaml BLOB NOT NULL)"
                    )
                    connection.execute(
                        "CREATE INDEX IF NOT EXISTS designer_runs_owner_created "
                        "ON designer_runs(owner, created_at DESC, run_id DESC)"
                    )
                    connection.execute(f"PRAGMA user_version={STORAGE_VERSION}")
                connection.commit()
            elif version != 0 and version != STORAGE_VERSION:
                raise DesignerStoreError(
                    f"Saved Filter Designer data uses unsupported storage version {version}."
                )
            if create:
                # Additive v1 migration: older checkpoints remain readable.
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS designer_evaluations ("
                    "evaluation_id TEXT PRIMARY KEY, owner TEXT NOT NULL, revision TEXT NOT NULL, "
                    "created_at REAL NOT NULL, payload_yaml BLOB NOT NULL)"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS designer_evaluations_owner_revision "
                    "ON designer_evaluations(owner, revision, created_at DESC)"
                )
                connection.commit()
            yield connection
        except (OSError, sqlite3.Error) as exc:
            raise DesignerStoreError("Saved Filter Designer storage is unavailable.") from exc
        finally:
            if connection is not None:
                connection.close()

    # -- Job persistence ---------------------------------------------------
    def save_job(self, job: Mapping[str, Any]) -> None:
        job_id = str(job.get("job_id") or "")
        owner = str(job.get("owner") or "")
        state = str(job.get("state") or "")
        if not _JOB_ID.fullmatch(job_id) or not _OWNER.fullmatch(owner):
            raise DesignerStoreError("Cannot save a Filter Designer job without a valid owner and job ID.")
        if state not in JOB_STATES:
            raise DesignerStoreError(f"Cannot save a job with invalid state {state!r}.")

        created_at = float(job.get("created_at") or time.time())
        body = {
            "schema": JOB_RECORD_SCHEMA,
            "job_id": job_id,
            "owner": owner,
            "kind": job.get("kind", "job"),
            "state": state,
            "phase": job.get("phase", ""),
            "progress": job.get("progress") or {},
            "logs": list(job.get("logs") or []),
            "payload": job.get("payload") or {},
            "result": job.get("result"),
            "error": job.get("error"),
            "persistence_error": job.get("persistence_error"),
            "evaluation_id": job.get("evaluation_id"),
            "created_at": created_at,
            "finished_at": job.get("finished_at"),
        }
        body_safe = _json_safe(body)
        summary_safe = _json_safe(job_summary(body_safe))
        try:
            payload_yaml = yaml_io.dumps(body_safe, max_bytes=MAX_JOB_BYTES).encode("utf-8")
            summary_yaml = yaml_io.dumps(summary_safe, max_bytes=MAX_SUMMARY_BYTES).encode("utf-8")
        except (ValueError, TypeError, RecursionError) as exc:
            raise DesignerStoreError("The Filter Designer checkpoint is not valid bounded YAML.") from exc
        if len(payload_yaml) > MAX_JOB_BYTES or len(summary_yaml) > MAX_SUMMARY_BYTES:
            raise DesignerStoreError("The Filter Designer checkpoint exceeds the size limit.")

        with self._connection(create=True) as connection, connection:
            existing = connection.execute(
                "SELECT owner FROM designer_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            if existing is not None and existing["owner"] != owner:
                raise DesignerStoreError("Cannot change the owner of a saved Filter Designer job.")
            connection.execute(
                "INSERT INTO designer_jobs(job_id, owner, created_at, state, summary_yaml, payload_yaml) "
                "VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(job_id) DO UPDATE SET "
                "state=excluded.state, created_at=excluded.created_at, "
                "summary_yaml=excluded.summary_yaml, payload_yaml=excluded.payload_yaml",
                (job_id, owner, created_at, state, summary_yaml, payload_yaml),
            )
            active = connection.execute(
                "SELECT count(*) FROM designer_jobs WHERE owner=? "
                "AND state NOT IN ('COMPLETED','REJECTED','FAILED','CANCELLED')", (owner,)
            ).fetchone()[0]
            if active > self.max_retained:
                raise DesignerStoreError("Too many active Filter Designer checkpoints for this owner.")
            connection.execute(
                "DELETE FROM designer_jobs WHERE owner=? AND job_id NOT IN ("
                "SELECT job_id FROM designer_jobs WHERE owner=? ORDER BY "
                "CASE WHEN state IN ('COMPLETED','REJECTED','FAILED','CANCELLED') THEN 1 ELSE 0 END, "
                "created_at DESC, job_id DESC LIMIT ?)", (owner, owner, self.max_retained)
            )

    def load_job(self, job_id: str, owner: str) -> dict[str, Any] | None:
        if not _JOB_ID.fullmatch(job_id) or not _OWNER.fullmatch(owner) or not self.path.is_file():
            return None
        with self._connection() as connection:
            row = connection.execute(
                "SELECT payload_yaml FROM designer_jobs WHERE job_id=? AND owner=? "
                "AND length(payload_yaml)<=?",
                (job_id, owner, MAX_JOB_BYTES),
            ).fetchone()
        if row is None:
            return None
        try:
            job = _decode(row["payload_yaml"])
            if not isinstance(job, dict) or job.get("schema") != JOB_RECORD_SCHEMA:
                return None
            if job.get("owner") != owner or job.get("job_id") != job_id:
                return None
            # Interrupted jobs are reopened as FAILED with explicit reason.
            if job.get("state") not in TERMINAL_JOB_STATES:
                job["state"] = "FAILED"
                job["error"] = "interrupted by runtime restart"
                job["finished_at"] = job.get("finished_at") or time.time()
                # Persist the failure transition so restarts are deterministic.
                self.save_job(job)
            return job
        except (ValueError, TypeError, RecursionError, UnicodeError):
            return None

    def list_jobs(self, owner: str, limit: int = MAX_LIST_ITEMS) -> tuple[list[dict[str, Any]], bool]:
        if not _OWNER.fullmatch(owner) or not self.path.is_file():
            return [], False
        limit = max(1, min(int(limit), MAX_LIST_ITEMS))
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT job_id, summary_yaml FROM designer_jobs WHERE owner=? "
                "AND length(summary_yaml)<=? AND length(payload_yaml)<=? "
                "ORDER BY created_at DESC, job_id DESC LIMIT ?",
                (owner, MAX_SUMMARY_BYTES, MAX_JOB_BYTES, limit + 1),
            ).fetchall()
        summaries: list[dict[str, Any]] = []
        for row in rows[:limit]:
            try:
                summary = _decode(row["summary_yaml"], max_bytes=MAX_SUMMARY_BYTES)
                if isinstance(summary, dict) and summary.get("job_id") == row["job_id"]:
                    if summary.get("state") not in TERMINAL_JOB_STATES:
                        summary["state"] = "FAILED"
                        summary["error"] = "interrupted by runtime restart"
                    summaries.append(summary)
            except (ValueError, TypeError, RecursionError, UnicodeError):
                continue
        return summaries, len(rows) > limit

    # -- DesignRun persistence ---------------------------------------------
    def save_run(self, run: Mapping[str, Any], owner: str) -> None:
        run_id = str(run.get("run_id") or "")
        owner = str(owner or "")
        if not _RUN_ID.fullmatch(run_id) or not _OWNER.fullmatch(owner):
            raise DesignerStoreError("Cannot save a DesignRun without a valid owner and run ID.")
        created_at = float(run.get("created_at") or time.time())
        body = {
            "schema": run.get("schema") or DESIGN_RUN_SCHEMA,
            "owner": owner,
            "run_id": run_id,
            "created_at": created_at,
            "prompt": run.get("prompt", ""),
            "requirement": run.get("requirement") or {},
            "candidates": list(run.get("candidates") or []),
            "lineage": list(run.get("lineage") or []),
            "optimizer": _optimizer_document(run.get("optimizer")),
            "best_verified_revision": run.get("best_verified_revision"),
            "best_predicted_revision": run.get("best_predicted_revision"),
            "exports": run.get("exports") or {},
        }
        body_safe = _json_safe(body)
        summary_safe = _json_safe(run_summary(body_safe))
        try:
            payload_yaml = yaml_io.dumps(body_safe, max_bytes=MAX_RUN_BYTES).encode("utf-8")
            summary_yaml = yaml_io.dumps(summary_safe, max_bytes=MAX_SUMMARY_BYTES).encode("utf-8")
        except (ValueError, TypeError, RecursionError) as exc:
            raise DesignerStoreError("The DesignRun document is not valid bounded YAML.") from exc
        if len(payload_yaml) > MAX_RUN_BYTES or len(summary_yaml) > MAX_SUMMARY_BYTES:
            raise DesignerStoreError("The DesignRun document exceeds the size limit.")

        with self._connection(create=True) as connection, connection:
            existing = connection.execute(
                "SELECT owner FROM designer_runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if existing is not None and existing["owner"] != owner:
                raise DesignerStoreError("Cannot change the owner of a saved DesignRun.")
            connection.execute(
                "INSERT INTO designer_runs(run_id, owner, created_at, summary_yaml, payload_yaml) "
                "VALUES(?,?,?,?,?) "
                "ON CONFLICT(run_id) DO UPDATE SET "
                "created_at=excluded.created_at, "
                "summary_yaml=excluded.summary_yaml, payload_yaml=excluded.payload_yaml",
                (run_id, owner, created_at, summary_yaml, payload_yaml),
            )
            connection.execute(
                "DELETE FROM designer_runs WHERE owner=? AND run_id NOT IN ("
                "SELECT run_id FROM designer_runs WHERE owner=? ORDER BY created_at DESC, run_id DESC LIMIT ?)",
                (owner, owner, self.max_retained),
            )

    def save_evaluation(self, evaluation_id: str, evaluation: Mapping[str, Any], owner: str) -> None:
        """Retain runtime-produced evidence only; callers must never pass client evidence."""
        if not _JOB_ID.fullmatch(evaluation_id) or not _OWNER.fullmatch(owner):
            raise DesignerStoreError("Invalid evaluation owner or ID.")
        try:
            payload = yaml_io.dumps(_json_safe(evaluation), max_bytes=MAX_RUN_BYTES).encode("utf-8")
        except (ValueError, TypeError, RecursionError) as exc:
            raise DesignerStoreError("Evaluation exceeds bounded storage limits.") from exc
        with self._connection(create=True) as connection, connection:
            connection.execute(
                "INSERT INTO designer_evaluations VALUES(?,?,?,?,?)",
                (evaluation_id, owner, str(evaluation["design_revision"]), time.time(), payload),
            )
            connection.execute(
                "DELETE FROM designer_evaluations WHERE owner=? AND evaluation_id NOT IN ("
                "SELECT evaluation_id FROM designer_evaluations WHERE owner=? "
                "ORDER BY created_at DESC, evaluation_id DESC LIMIT ?)", (owner, owner, self.max_retained)
            )

    def find_evaluation(self, owner: str, revision: str, *, evaluation_id: str | None = None,
                        document: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
        """Look up owner/revision-bound evidence, optionally matching an unchanged inline document."""
        if not _OWNER.fullmatch(owner) or not self.path.is_file():
            return None
        if evaluation_id is not None and not _JOB_ID.fullmatch(str(evaluation_id)):
            return None
        with self._connection() as connection:
            # A v1 database may predate evaluation retention.
            if not connection.execute("SELECT 1 FROM sqlite_master WHERE name='designer_evaluations'").fetchone():
                return None
            rows = connection.execute(
                "SELECT payload_yaml FROM designer_evaluations WHERE owner=? AND revision=? "
                "AND (? IS NULL OR evaluation_id=?) AND length(payload_yaml)<=? "
                "ORDER BY created_at DESC LIMIT ?",
                (owner, revision, evaluation_id, evaluation_id, MAX_RUN_BYTES, self.max_retained),
            )
            for row in rows:
                stored = _decode(row["payload_yaml"], max_bytes=MAX_RUN_BYTES)
                if isinstance(stored, dict) and (document is None or stored == _json_safe(document)):
                    return stored
        return None

    def load_run(self, run_id: str, owner: str) -> dict[str, Any] | None:
        if not _RUN_ID.fullmatch(run_id) or not _OWNER.fullmatch(owner) or not self.path.is_file():
            return None
        with self._connection() as connection:
            row = connection.execute(
                "SELECT payload_yaml FROM designer_runs WHERE run_id=? AND owner=? "
                "AND length(payload_yaml)<=?",
                (run_id, owner, MAX_RUN_BYTES),
            ).fetchone()
        if row is None:
            return None
        try:
            run = _decode(row["payload_yaml"], max_bytes=MAX_RUN_BYTES)
            if not isinstance(run, dict) or run.get("schema") != DESIGN_RUN_SCHEMA:
                return None
            if run.get("owner") != owner or run.get("run_id") != run_id:
                return None
            run["optimizer"] = _optimizer_document(run.get("optimizer"))
            return run
        except (ValueError, TypeError, RecursionError, UnicodeError):
            return None

    def list_runs(self, owner: str, limit: int = MAX_LIST_ITEMS) -> tuple[list[dict[str, Any]], bool]:
        if not _OWNER.fullmatch(owner) or not self.path.is_file():
            return [], False
        limit = max(1, min(int(limit), MAX_LIST_ITEMS))
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT run_id, summary_yaml FROM designer_runs WHERE owner=? "
                "AND length(summary_yaml)<=? AND length(payload_yaml)<=? "
                "ORDER BY created_at DESC, run_id DESC LIMIT ?",
                (owner, MAX_SUMMARY_BYTES, MAX_RUN_BYTES, limit + 1),
            ).fetchall()
        summaries: list[dict[str, Any]] = []
        for row in rows[:limit]:
            try:
                summary = _decode(row["summary_yaml"], max_bytes=MAX_SUMMARY_BYTES)
                if isinstance(summary, dict) and summary.get("run_id") == row["run_id"]:
                    summaries.append(summary)
            except (ValueError, TypeError, RecursionError, UnicodeError):
                continue
        return summaries, len(rows) > limit
