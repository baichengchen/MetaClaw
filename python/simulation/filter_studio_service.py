"""Filter Studio job service for the runtime (``/api/filter/studio/*``).

The engine (:mod:`filterlib.branched_studio`) evaluates quasi-static microstrip
networks built from drawn dimensions. This module only owns HTTP-facing
validation, one-at-a-time background search jobs, bounded in-memory retention,
owner-scoped durable checkpoints, restart recovery and exports. Route authentication, pairing and CORS stay with
the application-wide middleware; the Flask route functions live in ``app.py``.
"""

from __future__ import annotations

from collections import OrderedDict
import copy
import math
from numbers import Integral, Real
from pathlib import Path
import re
import threading
import time
import traceback
import uuid
from typing import Any, Callable, Mapping

from metaclaw_core import yaml_io
from simulation.filter_studio_store import FilterStudioStore, MAX_LIST_JOBS, StudioStoreError, job_summary

MAX_REQUEST_BYTES = 512 * 1024
MAX_POPULATION = 256
# The search is wall-clock limited; the headline preset asks for 1500 generations
# and normally stops on max_seconds after ~900. A 400 cap would reject presets.
MAX_GENERATIONS = 2000
MAX_SECONDS = 600.0
MAX_POINTS = 2001
MAX_RETAINED_JOBS = 8
CHECKPOINT_INTERVAL_SECONDS = 5.0
EXPORT_FORMATS = ("s2p", "yaml", "svg", "dxf")
_JOB_ID = re.compile(r"[0-9a-f]{16}\Z")
_CANDIDATE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}\Z")


def _engine():
    from filterlib import branched_studio

    return branched_studio


class StudioRequestError(ValueError):
    """Client error with an HTTP status and a user-readable message."""

    def __init__(self, message: str, status: int = 400, extra: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.extra = dict(extra or {})


def _bounded_int(value: Any, name: str, lo: int, hi: int) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) \
            or float(value) != int(value):
        raise StudioRequestError(f"{name} must be an integer")
    if not lo <= int(value) <= hi:
        raise StudioRequestError(f"{name} must be between {lo} and {hi}")


def check_spec_payload(spec: Any) -> dict[str, Any]:
    """Runtime bounds first, then the engine's full validation (StudioSpecError -> 400)."""
    if not isinstance(spec, Mapping):
        raise StudioRequestError("spec must be a JSON object")
    _bounded_int(spec.get("points"), "spec.points", 2, MAX_POINTS)
    engine = _engine()
    try:
        return engine.normalize_spec(spec)
    except engine.StudioSpecError as exc:
        raise StudioRequestError(str(exc)) from exc


def check_search_payload(search: Any) -> dict[str, Any]:
    if search is None:
        search = {}
    if not isinstance(search, Mapping):
        raise StudioRequestError("search must be a JSON object")
    _bounded_int(search.get("population"), "search.population", 1, MAX_POPULATION)
    _bounded_int(search.get("generations"), "search.generations", 1, MAX_GENERATIONS)
    seconds = search.get("max_seconds")
    if seconds is not None:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(float(seconds)):
            raise StudioRequestError("search.max_seconds must be a number")
        if not 0 < float(seconds) <= MAX_SECONDS:
            raise StudioRequestError(f"search.max_seconds must be above 0 and at most {MAX_SECONDS:g}")
    engine = _engine()
    try:
        return engine._normalize_search(search)
    except engine.StudioSpecError as exc:
        raise StudioRequestError(str(exc)) from exc


def _json_safe(value: Any) -> Any:
    """Project circuit numeric scalars into plain wire data, preserving null for nonfinite values."""
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


class FilterStudioService:
    """One running search; recent jobs cached in memory and owned checkpoints recoverable from disk."""

    def __init__(self, output_dir: Path, *, max_retained: int = MAX_RETAINED_JOBS) -> None:
        self.output_dir = Path(output_dir)
        self.max_retained = max(1, int(max_retained))
        self._lock = threading.Lock()
        self._jobs: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        self._store = FilterStudioStore(self.output_dir)

    # -- queries -----------------------------------------------------------
    def presets(self) -> dict[str, Any]:
        return _engine().presets()

    def evaluate(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise StudioRequestError("A JSON object is required")
        extra = set(payload) - {"spec", "design"}
        if extra:
            raise StudioRequestError(f"Unknown field(s): {', '.join(sorted(map(str, extra)))}")
        spec = check_spec_payload(payload.get("spec"))
        design = payload.get("design")
        if design is not None and not isinstance(design, Mapping):
            raise StudioRequestError("design must be a JSON object or null")
        engine = _engine()
        try:
            return {"candidate": _json_safe(engine.evaluate(spec, design))}
        except engine.StudioSpecError as exc:
            raise StudioRequestError(str(exc)) from exc

    # -- jobs ----------------------------------------------------------------
    def start(self, payload: Any, owner: str = "system") -> dict[str, Any]:
        if not isinstance(payload, Mapping):
            raise StudioRequestError("A JSON object is required")
        extra = set(payload) - {"spec", "search"}
        if extra:
            raise StudioRequestError(f"Unknown field(s): {', '.join(sorted(map(str, extra)))}")
        spec = check_spec_payload(payload.get("spec"))
        search = check_search_payload(payload.get("search"))
        engine = _engine()
        try:
            # Validate realizable feeds/dividers and every requested control before
            # accepting a job or allocating a search thread. No search runs here.
            spec, search = engine.validate_search_inputs(spec, search)
        except engine.StudioSpecError as exc:
            raise StudioRequestError(str(exc)) from exc
        with self._lock:
            running = next((job for job in self._jobs.values() if job["status"] == "running"), None)
            if running is not None:
                # The caller that owns the running job gets its id back so a reloaded page can reattach and stop it.
                mine = running["owner"] == str(owner or "system")
                raise StudioRequestError(
                    "A Filter Studio search is already running; stop it or wait." if mine else
                    "A Filter Studio search started from another session is already running on this runtime; "
                    "wait for it to finish.", 409, {"job_id": running["job_id"], "owned": True} if mine else {"owned": False})
            job_id = uuid.uuid4().hex[:16]
            job = {
                "job_id": job_id, "status": "running", "owner": str(owner or "system"),
                "spec": spec, "search": search, "progress": {
                    "generation": 0, "generations": search["generations"], "evaluations": 0,
                    "elapsed_s": 0.0, "best_fitness": None, "feasible_fraction": 0.0, "phase": "search"},
                "best": None, "result": None, "error": None, "created_at": time.time(),
                "finished_at": None, "result_path": None, "stop": threading.Event(),
                "persistence_error": None, "checkpoint_at": 0.0,
            }
            self._checkpoint_locked(job, required=True)
            self._jobs[job_id] = job
            self._prune_locked()
        thread = threading.Thread(target=self._run, args=(job,), name=f"filter-studio-{job_id}", daemon=True)
        job["thread"] = thread
        thread.start()
        return {"job_id": job_id, "status": "running"}

    def _prune_locked(self) -> None:
        while len(self._jobs) > self.max_retained:
            victim = next((jid for jid, job in self._jobs.items() if job["status"] != "running"), None)
            if victim is None:
                return
            self._jobs.pop(victim)

    def _progress(self, job: dict[str, Any], event: Mapping[str, Any]) -> None:
        progress = {k: event.get(k) for k in
                    ("generation", "generations", "evaluations", "elapsed_s", "best_fitness",
                     "feasible_fraction", "phase")}
        progress.update({k: event[k] for k in
                         ("grid", "job_elapsed_s", "job_evaluations", "control_index", "control_count") if k in event})
        best = event.get("best")
        with self._lock:
            first_candidate = best is not None and job["best"] is None
            job["progress"] = _json_safe(progress)
            if best is not None:
                job["best"] = _json_safe(best)
            if first_candidate or time.monotonic() - job["checkpoint_at"] >= CHECKPOINT_INTERVAL_SECONDS:
                self._checkpoint_locked(job)

    def _checkpoint_locked(self, job: dict[str, Any], *, required: bool = False) -> None:
        try:
            self._store.save(job)
            job["persistence_error"] = None
            job["checkpoint_at"] = time.monotonic()
        except StudioStoreError as exc:
            job["persistence_error"] = str(exc)
            job["checkpoint_at"] = time.monotonic()
            if required:
                raise StudioRequestError(str(exc), 503) from exc

    def _run(self, job: dict[str, Any]) -> None:
        engine = _engine()
        terminal_status = "failed"
        try:
            result = engine.run_search(job["spec"], job["search"], lambda e: self._progress(job, e), job["stop"])
            result = _json_safe(result)
            terminal_status = "stopped" if result.get("status") == "stopped" else "completed"
            with self._lock:
                job["result"] = result
                if result.get("best") is not None:
                    job["best"] = result["best"]
        except Exception as exc:  # the job reports failure instead of dying silently
            message = f"{type(exc).__name__}: {exc}"[:1000]
            with self._lock:
                job["error"] = message
                job["traceback"] = traceback.format_exc()[-4000:]
        finally:
            with self._lock:
                job["status"] = terminal_status
                job["finished_at"] = time.time()
                self._checkpoint_locked(job)
                if job["result"] is not None:
                    job["result_path"] = self._persist(job, job["result"], job["status"])

    def _persist(self, job: Mapping[str, Any], result: Mapping[str, Any], status: str) -> str | None:
        try:
            run_dir = self.output_dir / job["job_id"]
            path = run_dir / "result.yaml"
            body = {"job_id": job["job_id"], "status": status, "spec": job["spec"], "search": job["search"],
                    "result": result}
            yaml_io.write_yaml(path, body, overwrite=True)
            return str(path)
        except (OSError, ValueError, TypeError):
            return None

    def _job(self, job_id: str, owner: str) -> dict[str, Any]:
        job_id, owner = str(job_id), str(owner or "system")
        job = self._jobs.get(job_id) if _JOB_ID.fullmatch(job_id) else None
        if job is None and _JOB_ID.fullmatch(job_id):
            try:
                job = self._store.load(job_id, owner)
            except StudioStoreError as exc:
                raise StudioRequestError(str(exc), 503) from exc
            if job is not None:
                if job["status"] == "running":
                    job["status"] = "stopped"
                    job["error"] = ("Runtime restarted before this search finished; saved progress is available. "
                                    "Start a new search to continue.")
                job.update(stop=threading.Event(), persistence_error=None, checkpoint_at=0.0, result_path=None)
                self._jobs[job_id] = job
                self._prune_locked()
        if job is None or job["owner"] != owner:
            raise StudioRequestError(f"Unknown Filter Studio job: {str(job_id)[:40]}", 404)
        return job

    def list_jobs(self, owner: str = "system") -> dict[str, Any]:
        owner = str(owner or "system")
        with self._lock:
            try:
                saved, has_more = self._store.list(owner)
            except StudioStoreError as exc:
                raise StudioRequestError(str(exc), 503) from exc
            summaries = {item["job_id"]: item for item in saved}
            # A saved running checkpoint without a live thread is interrupted,
            # never a request to restart work after relaunching the runtime.
            for item in summaries.values():
                if item["status"] == "running":
                    item["status"] = "stopped"
            for job in self._jobs.values():
                if job["owner"] == owner:
                    summaries[job["job_id"]] = job_summary(job)
            ordered = sorted(summaries.values(), key=lambda item: (item["created_at"], item["job_id"]), reverse=True)
            return {"schema": "metaclaw.filter-studio.jobs/1", "jobs": ordered[:MAX_LIST_JOBS],
                    "limit": MAX_LIST_JOBS, "has_more": has_more or len(ordered) > MAX_LIST_JOBS}

    def status(self, job_id: str, owner: str = "system") -> dict[str, Any]:
        with self._lock:
            job = self._job(job_id, owner)
            return copy.deepcopy({
                "job_id": job["job_id"], "status": job["status"], "progress": job["progress"],
                "best": job["best"], "result": job["result"], "error": job["error"],
                "spec": job["spec"], "search": job["search"],
                "created_at": job["created_at"], "finished_at": job["finished_at"],
                "persistence_error": job["persistence_error"],
            })

    def stop(self, job_id: str, owner: str = "system") -> dict[str, Any]:
        with self._lock:
            job = self._job(job_id, owner)
            if job["status"] == "running":
                job["stop"].set()
            return {"job_id": job["job_id"], "status": job["status"]}

    def wait(self, job_id: str, timeout: float) -> bool:
        with self._lock:
            thread = self._jobs.get(job_id, {}).get("thread")
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def export(self, job_id: str, candidate_id: str | None, fmt: str, owner: str = "system") -> tuple[bytes, str, str]:
        fmt = str(fmt or "").lower()
        if fmt not in EXPORT_FORMATS:
            raise StudioRequestError("format must be s2p, yaml, svg or dxf")
        with self._lock:
            job = self._job(job_id, owner)
            spec = job["spec"]
            result = job["result"] or {}
            pool = [result.get("best")] + list(result.get("candidates") or []) + list(result.get("controls") or [])
            pool.append(job["best"])
            pool = [copy.deepcopy(c) for c in pool if isinstance(c, Mapping)]
        if not pool:
            raise StudioRequestError("This job has no candidate to export yet", 409)
        if candidate_id:
            if not _CANDIDATE_ID.fullmatch(candidate_id):
                raise StudioRequestError("candidate must be a candidate id")
            matches = [c for c in pool if c.get("id") == candidate_id]
            if not matches:
                raise StudioRequestError(f"Unknown candidate: {candidate_id}", 404)
            candidate = matches[0]
        else:
            candidate = pool[0]
        engine = _engine()
        control_spec = candidate.get("control_spec")
        try:
            return engine.export_candidate(control_spec if isinstance(control_spec, Mapping) else spec, candidate, fmt)
        except engine.StudioSpecError as exc:
            raise StudioRequestError(str(exc)) from exc


def request_body(get_data: Callable[[], bytes], content_length: int | None) -> Any:
    """Parse a bounded YAML body; raises StudioRequestError (400/413)."""
    if content_length is not None and content_length > MAX_REQUEST_BYTES:
        raise StudioRequestError("Request body is too large", 413)
    raw = get_data()
    if len(raw) > MAX_REQUEST_BYTES:
        raise StudioRequestError("Request body is too large", 413)
    try:
        return yaml_io.loads(raw, max_bytes=MAX_REQUEST_BYTES, max_depth=32)
    except (UnicodeDecodeError, ValueError) as exc:
        raise StudioRequestError("A valid YAML mapping is required") from exc
