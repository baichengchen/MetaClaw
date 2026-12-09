"""DOE, active-learning queues, parallel case lanes, and durable jobs."""

from __future__ import annotations

import hashlib
import hmac
import itertools
from metaclaw_core import yaml_io
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import qmc

from .comsol_runner import ComsolDatasetRunner, RunOutcome, SimulationCase
from .dataset import (
    DatasetCorruptionError,
    _FileLock,
    _atomic_write_document,
    _atomic_write_records,
    _read_records,
    canonical_yaml,
    _read_document,
)
from .resources import ResourceAssignment, ResourcePlanner


JOB_SCHEMA_VERSION = "metaclaw.background-job/2.0"
LEGACY_JOB_SCHEMA_VERSION = "metaclaw.background-job/1.0"
SCHEDULER_BINDING = "metaclaw.distillation-scheduler-yaml/2"
QUEUE_SCHEMA_VERSION = "metaclaw.active-learning-queue/2.0"
LEGACY_QUEUE_SCHEMA_VERSION = "metaclaw.active-learning-queue/1.0"
_TERMINAL_JOB_STATES = {"succeeded", "failed", "cancelled", "lost"}
_ACTIVE_JOB_STATES = {
    "launching",
    "running",
    "cancellation_requested",
    "cancellation_failed",
}
_PROCESS_IDENTITY_PROBE_TIMEOUT_SECONDS = 2.0
_PROCESS_IDENTITY_LOSS_GRACE_SECONDS = 2.0
_PROCESS_IDENTITY_MISSING_SINCE_KEY = "process_identity_missing_since_epoch_s"
_SUPERVISOR_HANDSHAKE_TIMEOUT_SECONDS = 30.0


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _scheduler_identity(payload: Any, kind: str) -> str:
    return hashlib.sha256(canonical_yaml({"encoding": SCHEDULER_BINDING, "kind": kind, "payload": payload}).encode("utf-8")).hexdigest()


def parameter_fingerprint(parameters: Mapping[str, Any]) -> str:
    return _scheduler_identity(dict(parameters), "parameters")


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    lower: float
    upper: float
    scale: str = "linear"
    dtype: str = "float"
    unit: str | None = None
    boundary_values: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("parameter name must be nonempty")
        if not math.isfinite(self.lower) or not math.isfinite(self.upper):
            raise ValueError(f"parameter {self.name} bounds must be finite")
        if self.upper <= self.lower:
            raise ValueError(f"parameter {self.name} upper must be greater than lower")
        if self.scale not in {"linear", "log10"}:
            raise ValueError("scale must be 'linear' or 'log10'")
        if self.scale == "log10" and self.lower <= 0:
            raise ValueError("log10 parameter bounds must be positive")
        if self.dtype not in {"float", "int"}:
            raise ValueError("dtype must be 'float' or 'int'")
        if any(value < self.lower or value > self.upper for value in self.boundary_values):
            raise ValueError(f"parameter {self.name} boundary_values must be inside bounds")

    def from_unit_interval(self, value: float) -> float | int:
        clipped = min(1.0, max(0.0, float(value)))
        if self.scale == "log10":
            mapped = 10 ** (
                math.log10(self.lower)
                + clipped * (math.log10(self.upper) - math.log10(self.lower))
            )
        else:
            mapped = self.lower + clipped * (self.upper - self.lower)
        if self.dtype == "int":
            return int(min(self.upper, max(self.lower, round(mapped))))
        return float(mapped)

    def clamp(self, value: float) -> float | int:
        clipped = min(self.upper, max(self.lower, float(value)))
        return int(round(clipped)) if self.dtype == "int" else float(clipped)

    @property
    def midpoint(self) -> float | int:
        return self.from_unit_interval(0.5)


@dataclass(frozen=True)
class DesignPoint:
    parameters: Mapping[str, float | int]
    source: str
    seed: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    point_id: str | None = None

    def __post_init__(self) -> None:
        if not self.parameters or not self.source:
            raise ValueError("DesignPoint parameters and source must be nonempty")
        canonical_yaml(self.parameters)
        canonical_yaml(self.metadata)
        computed = parameter_fingerprint(self.parameters)
        if self.point_id is not None and self.point_id != computed:
            raise ValueError("point_id does not match parameters")

    @property
    def resolved_point_id(self) -> str:
        return self.point_id or parameter_fingerprint(self.parameters)

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_id": self.resolved_point_id,
            "encoding": SCHEDULER_BINDING,
            "parameters": dict(self.parameters),
            "source": self.source,
            "seed": self.seed,
            "metadata": dict(self.metadata),
        }


class DOEGenerator:
    """Deterministic layered design-of-experiments generation."""

    def __init__(self, parameters: Sequence[ParameterSpec], *, seed: int = 0):
        if not parameters:
            raise ValueError("At least one ParameterSpec is required")
        names = [item.name for item in parameters]
        if len(names) != len(set(names)):
            raise ValueError("Parameter names must be unique")
        self.parameters = tuple(parameters)
        self.seed = int(seed)

    def sobol(self, count: int) -> list[DesignPoint]:
        if count <= 0:
            return []
        exponent = int(math.ceil(math.log2(count)))
        sampler = qmc.Sobol(d=len(self.parameters), scramble=True, seed=self.seed)
        values = sampler.random_base2(exponent)[:count]
        return self._points(values, source="sobol")

    def latin_hypercube(self, count: int) -> list[DesignPoint]:
        if count <= 0:
            return []
        sampler = qmc.LatinHypercube(d=len(self.parameters), seed=self.seed)
        return self._points(sampler.random(count), source="latin_hypercube")

    def boundary_cases(
        self, *, include_corners: bool = True, max_corners: int = 256
    ) -> list[DesignPoint]:
        if max_corners < 0:
            raise ValueError("max_corners must be nonnegative")
        midpoint = {spec.name: spec.midpoint for spec in self.parameters}
        candidates: list[tuple[dict[str, float | int], str]] = [(midpoint, "center")]
        candidates.append(
            ({spec.name: spec.clamp(spec.lower) for spec in self.parameters}, "all_lower")
        )
        candidates.append(
            ({spec.name: spec.clamp(spec.upper) for spec in self.parameters}, "all_upper")
        )
        for spec in self.parameters:
            for label, value in (("lower", spec.lower), ("upper", spec.upper)):
                point = dict(midpoint)
                point[spec.name] = spec.clamp(value)
                candidates.append((point, f"{spec.name}_{label}"))
            for index, value in enumerate(spec.boundary_values):
                point = dict(midpoint)
                point[spec.name] = spec.clamp(value)
                candidates.append((point, f"{spec.name}_boundary_{index}"))

        if include_corners and max_corners:
            corner_count = 2 ** len(self.parameters)
            if corner_count <= max_corners:
                bit_patterns: Iterable[tuple[int, ...]] = itertools.product(
                    (0, 1), repeat=len(self.parameters)
                )
            else:
                sampler = qmc.Sobol(
                    d=len(self.parameters), scramble=True, seed=self.seed + 104729
                )
                exponent = int(math.ceil(math.log2(max_corners)))
                raw = sampler.random_base2(exponent)[:max_corners]
                bit_patterns = [tuple((row >= 0.5).astype(int).tolist()) for row in raw]
            for bits in bit_patterns:
                point = {
                    spec.name: spec.clamp(spec.upper if bit else spec.lower)
                    for spec, bit in zip(self.parameters, bits)
                }
                candidates.append((point, "corner"))

        seen: set[str] = set()
        result: list[DesignPoint] = []
        for parameters, boundary_kind in candidates:
            fingerprint = parameter_fingerprint(parameters)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            result.append(
                DesignPoint(
                    parameters=parameters,
                    source="boundary",
                    seed=self.seed,
                    metadata={"boundary_kind": boundary_kind},
                )
            )
        return result

    def hand_selected(
        self, values: Iterable[Mapping[str, Any]], *, label: str = "hand_selected"
    ) -> list[DesignPoint]:
        return [
            DesignPoint(
                parameters=self._validated_parameters(value),
                source=label,
                seed=self.seed,
            )
            for value in values
        ]

    def failure_boundary(
        self,
        center: Mapping[str, Any],
        *,
        relative_radius: float = 0.05,
    ) -> list[DesignPoint]:
        if not 0 < relative_radius <= 0.5:
            raise ValueError("relative_radius must be in (0, 0.5]")
        validated = self._validated_parameters(center)
        result: list[DesignPoint] = []
        for spec in self.parameters:
            center_value = float(validated[spec.name])
            if spec.scale == "log10":
                log_span = math.log10(spec.upper) - math.log10(spec.lower)
                offsets = (
                    10 ** (math.log10(center_value) - relative_radius * log_span),
                    10 ** (math.log10(center_value) + relative_radius * log_span),
                )
            else:
                span = spec.upper - spec.lower
                delta = relative_radius * span
                if spec.dtype == "int":
                    # Avoid banker's rounding collapsing both sides onto the center.
                    delta = max(1.0, float(math.ceil(delta)))
                offsets = (center_value - delta, center_value + delta)
            for direction, value in zip(("below", "above"), offsets):
                parameters = dict(validated)
                parameters[spec.name] = spec.clamp(value)
                result.append(
                    DesignPoint(
                        parameters=parameters,
                        source="failure_boundary",
                        seed=self.seed,
                        metadata={
                            "failed_center": dict(validated),
                            "axis": spec.name,
                            "direction": direction,
                            "relative_radius": relative_radius,
                        },
                    )
                )
        deduped: dict[str, DesignPoint] = {}
        for point in result:
            deduped.setdefault(point.resolved_point_id, point)
        return list(deduped.values())

    def _points(self, values: np.ndarray, *, source: str) -> list[DesignPoint]:
        return [
            DesignPoint(
                parameters={
                    spec.name: spec.from_unit_interval(float(value))
                    for spec, value in zip(self.parameters, row)
                },
                source=source,
                seed=self.seed,
                metadata={"sequence_index": index},
            )
            for index, row in enumerate(values)
        ]

    def _validated_parameters(
        self, value: Mapping[str, Any]
    ) -> dict[str, float | int]:
        expected = {spec.name for spec in self.parameters}
        if set(value) != expected:
            raise ValueError(
                f"Parameter keys must be exactly {sorted(expected)}; got {sorted(value)}"
            )
        result: dict[str, float | int] = {}
        for spec in self.parameters:
            number = float(value[spec.name])
            if not math.isfinite(number) or number < spec.lower or number > spec.upper:
                raise ValueError(f"Parameter {spec.name} is outside [{spec.lower}, {spec.upper}]")
            result[spec.name] = spec.clamp(number)
        return result


class ActiveLearningQueue:
    """Versioned YAML queue with deduplication and explicit state transitions."""

    def __init__(self, path: Path | str):
        requested = Path(path).expanduser().resolve()
        current = requested.with_suffix(".yaml")
        original = requested if requested.suffix == ".jsonl" else requested.with_suffix(".jsonl")
        if os.path.lexists(current):
            self.path, self.read_only = current, False
        elif os.path.lexists(original):
            self.path, self.read_only = original, True
        else:
            if requested.suffix != ".yaml":
                raise ValueError("fresh queues require a .yaml path")
            self.path, self.read_only = requested, False
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        if not self.read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with _FileLock(self.lock_path):
                if not self.path.exists():
                    _atomic_write_records(self.path, [])
        self._records()

    def _require_writable(self):
        if self.read_only:
            raise DatasetCorruptionError("original queue is read-only")

    def _records(self):
        records = _read_records(self.path)
        expected = LEGACY_QUEUE_SCHEMA_VERSION if self.read_only else QUEUE_SCHEMA_VERSION
        if any(record.get("schema_version") != expected or
               ("encoding" in record if self.read_only else record.get("encoding") != SCHEDULER_BINDING)
               for record in records):
            raise DatasetCorruptionError("queue record generation differs from selected storage")
        return records

    def enqueue(
        self,
        points: Iterable[DesignPoint | Mapping[str, Any]],
        *,
        score: float,
        reason: str,
        model_version: str,
        acquisition: str = "uncertainty",
        metadata: Mapping[str, Any] | None = None,
    ) -> list[str]:
        self._require_writable()
        if not math.isfinite(score):
            raise ValueError("active-learning score must be finite")
        if not reason or not model_version or not acquisition:
            raise ValueError("reason, model_version, and acquisition must be nonempty")
        with _FileLock(self.lock_path):
            records = self._records()
            known = {str(item["queue_id"]) for item in records}
            created: list[str] = []
            for item in points:
                point = item if isinstance(item, DesignPoint) else DesignPoint(
                    parameters=item, source="active_learning"
                )
                queue_id = _scheduler_identity({"parameters": point.parameters,
                    "model_version": model_version, "acquisition": acquisition}, "queue-item")
                if queue_id in known:
                    continue
                records.append(
                    {
                        "schema_version": QUEUE_SCHEMA_VERSION,
                        "encoding": SCHEDULER_BINDING,
                        "queue_id": queue_id,
                        "point": point.to_dict(),
                        "score": float(score),
                        "reason": reason,
                        "model_version": model_version,
                        "acquisition": acquisition,
                        "metadata": dict(metadata or {}),
                        "status": "pending",
                        "attempts": 0,
                        "created_at": _utc_now(),
                    }
                )
                known.add(queue_id)
                created.append(queue_id)
            _atomic_write_records(self.path, records)
            return created

    def enqueue_failure_boundary(
        self,
        generator: DOEGenerator,
        failed_parameters: Mapping[str, Any],
        *,
        model_version: str,
        relative_radius: float = 0.05,
        score: float = 1.0,
    ) -> list[str]:
        return self.enqueue(
            generator.failure_boundary(
                failed_parameters, relative_radius=relative_radius
            ),
            score=score,
            reason="sample near a solver failure boundary",
            model_version=model_version,
            acquisition="failure_boundary",
        )

    def records(self, *, status: str | None = None) -> list[dict[str, Any]]:
        records = self._records()
        if status is not None:
            records = [item for item in records if item.get("status") == status]
        return sorted(records, key=lambda item: (-float(item.get("score", 0)), item["created_at"]))

    def claim(self, worker_id: str) -> dict[str, Any] | None:
        self._require_writable()
        if not worker_id:
            raise ValueError("worker_id must be nonempty")
        with _FileLock(self.lock_path):
            records = self._records()
            pending = sorted(
                (item for item in records if item.get("status") == "pending"),
                key=lambda item: (-float(item.get("score", 0)), item["created_at"]),
            )
            if not pending:
                return None
            selected_id = pending[0]["queue_id"]
            selected: dict[str, Any] | None = None
            for item in records:
                if item["queue_id"] == selected_id:
                    item["status"] = "running"
                    item["claimed_by"] = worker_id
                    item["claimed_at"] = _utc_now()
                    item["attempts"] = int(item.get("attempts", 0)) + 1
                    selected = dict(item)
                    break
            _atomic_write_records(self.path, records)
            return selected

    def complete(self, queue_id: str, *, sample_id: str) -> None:
        self._transition(
            queue_id,
            from_states={"running"},
            to_state="completed",
            extra={"sample_id": sample_id, "completed_at": _utc_now()},
        )

    def fail(self, queue_id: str, *, classification: str, message: str) -> None:
        self._transition(
            queue_id,
            from_states={"running"},
            to_state="failed",
            extra={
                "failure": {"classification": classification, "message": message},
                "failed_at": _utc_now(),
            },
        )

    def requeue(self, queue_id: str) -> None:
        self._transition(
            queue_id,
            from_states={"running", "failed"},
            to_state="pending",
            extra={"requeued_at": _utc_now()},
        )

    def _transition(
        self,
        queue_id: str,
        *,
        from_states: set[str],
        to_state: str,
        extra: Mapping[str, Any],
    ) -> None:
        self._require_writable()
        with _FileLock(self.lock_path):
            records = self._records()
            found = False
            for item in records:
                if item.get("queue_id") != queue_id:
                    continue
                found = True
                if item.get("status") not in from_states:
                    raise ValueError(
                        f"Queue item {queue_id} is {item.get('status')}, expected {sorted(from_states)}"
                    )
                item["status"] = to_state
                item.update(extra)
                break
            if not found:
                raise KeyError(queue_id)
            _atomic_write_records(self.path, records)


@dataclass(frozen=True)
class ScheduleReport:
    outcomes: tuple[RunOutcome, ...]
    started_at: str
    finished_at: str

    @property
    def committed(self) -> int:
        return sum(item.status == "committed" for item in self.outcomes)

    @property
    def duplicates(self) -> int:
        return sum(item.status == "duplicate" for item in self.outcomes)

    @property
    def failed(self) -> int:
        return sum(item.status == "failed" for item in self.outcomes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "total": len(self.outcomes),
            "committed": self.committed,
            "duplicates": self.duplicates,
            "failed": self.failed,
            "outcomes": [item.to_dict() for item in self.outcomes],
        }


class SimulationScheduler:
    """Run one sequential lane per disjoint resource assignment."""

    def __init__(
        self,
        runner: ComsolDatasetRunner,
        assignments: Sequence[ResourceAssignment],
    ):
        if not assignments:
            raise ValueError("At least one resource assignment is required")
        ResourcePlanner.validate_nonoverlapping(assignments)
        self.runner = runner
        self.assignments = tuple(assignments)

    def run(self, cases: Iterable[SimulationCase]) -> ScheduleReport:
        indexed_cases = list(enumerate(cases))
        started_at = _utc_now()
        if not indexed_cases:
            return ScheduleReport((), started_at, _utc_now())
        lanes: list[list[tuple[int, SimulationCase]]] = [
            [] for _ in self.assignments
        ]
        for index, case in indexed_cases:
            lanes[index % len(lanes)].append((index, case))

        indexed_outcomes: list[tuple[int, RunOutcome]] = []
        with ThreadPoolExecutor(
            max_workers=len(self.assignments), thread_name_prefix="comsol-lane"
        ) as executor:
            futures = {
                executor.submit(self._run_lane, lane, assignment): assignment.label
                for lane, assignment in zip(lanes, self.assignments)
                if lane
            }
            for future in as_completed(futures):
                indexed_outcomes.extend(future.result())
        outcomes = tuple(
            outcome for _, outcome in sorted(indexed_outcomes, key=lambda item: item[0])
        )
        return ScheduleReport(outcomes, started_at, _utc_now())

    def _run_lane(
        self,
        lane: Sequence[tuple[int, SimulationCase]],
        assignment: ResourceAssignment,
    ) -> list[tuple[int, RunOutcome]]:
        return [
            (index, self.runner.run_case(case, assignment)) for index, case in lane
        ]


class BackgroundJobManager:
    """Launch hidden supervisor processes with durable, PID-safe manifests."""

    def __init__(self, root: Path | str):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def launch(
        self,
        command: Sequence[str],
        *,
        working_directory: Path | str,
        resource_assignment: ResourceAssignment,
        resume_command: Sequence[str] | None = None,
        environment: Mapping[str, str] | None = None,
        job_id: str | None = None,
        parent_job_id: str | None = None,
    ) -> dict[str, Any]:
        target_command = _validate_command(command)
        resume = _validate_command(resume_command or target_command)
        cwd = Path(working_directory).expanduser().resolve()
        if not cwd.is_dir():
            raise FileNotFoundError(f"Working directory not found: {cwd}")
        identifier = job_id or (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + uuid.uuid4().hex[:12]
        )
        if not re_safe_identifier(identifier):
            raise ValueError("job_id may contain only letters, digits, dot, dash, and underscore")
        job_dir = self.root / identifier
        try:
            job_dir.mkdir(parents=False, exist_ok=False)
        except FileExistsError as exc:
            raise FileExistsError(f"Background job already exists: {identifier}") from exc
        manifest_path = job_dir / "manifest.yaml"
        stdout_path = job_dir / "stdout.log"
        stderr_path = job_dir / "stderr.log"
        lock_path = job_dir / ".job.lock"
        cli_path = Path(__file__).with_name("cli_dataset.py").resolve()
        launch_nonce = uuid.uuid4().hex
        cancellation_command = [
            sys.executable,
            str(cli_path),
            "jobs",
            "cancel",
            "--root",
            str(self.root),
            "--job-id",
            identifier,
        ]
        manifest: dict[str, Any] = {
            "schema_version": JOB_SCHEMA_VERSION,
            "encoding": SCHEDULER_BINDING,
            "job_id": identifier,
            "status": "launching",
            "target_command": target_command,
            "command_display": subprocess.list2cmdline(target_command)
            if os.name == "nt"
            else shlex.join(target_command),
            "working_directory": str(cwd),
            "created_at": _utc_now(),
            "start_timestamp": None,
            "end_timestamp": None,
            "supervisor_pid": None,
            "supervisor_create_time": None,
            "launcher_pid": None,
            "launcher_create_time": None,
            "launch_nonce_sha256": hashlib.sha256(
                launch_nonce.encode("ascii")
            ).hexdigest(),
            "child_pid": None,
            "child_create_time": None,
            "return_code": None,
            "stdout_log": str(stdout_path),
            "stderr_log": str(stderr_path),
            "manifest_path": str(manifest_path),
            "resource_assignment": resource_assignment.to_dict(),
            "environment": dict(environment or {}),
            "resume_command": resume,
            "cancellation_command": cancellation_command,
            "parent_job_id": parent_job_id,
            "status_history": [{"status": "launching", "at": _utc_now()}],
        }
        _atomic_write_document(manifest_path, manifest)
        supervisor_command = [
            sys.executable,
            str(cli_path),
            "_supervise-job",
            "--manifest",
            str(manifest_path),
            "--launch-nonce",
            launch_nonce,
        ]
        kwargs = _hidden_popen_kwargs(detached=True)
        process = subprocess.Popen(
            supervisor_command,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            **kwargs,
        )
        launcher_create_time = _wait_for_process_create_time(process.pid)
        with _FileLock(lock_path):
            manifest = _read_job_manifest(manifest_path)
            manifest["launcher_pid"] = process.pid
            manifest["launcher_create_time"] = launcher_create_time
            _atomic_write_document(manifest_path, manifest)

        # sys.executable may itself be a venv/Conda redirector. Its Popen PID is
        # therefore evidence for the launcher only; the interpreter that runs
        # supervise_job() must claim its own PID and creation time durably.
        deadline = time.monotonic() + _SUPERVISOR_HANDSHAKE_TIMEOUT_SECONDS
        while True:
            with _FileLock(lock_path):
                manifest = _read_job_manifest(manifest_path)
            if manifest.get("supervisor_pid") and manifest.get("status") != "launching":
                if manifest.get("status") == "failed":
                    raise RuntimeError(
                        "Detached supervisor startup failed: "
                        + str(manifest.get("error") or "unknown error")
                    )
                return manifest
            if time.monotonic() >= deadline:
                _terminate_owned_process(process)
                with _FileLock(lock_path):
                    manifest = _read_job_manifest(manifest_path)
                    if manifest.get("status") == "launching":
                        manifest["status"] = "failed"
                        manifest["return_code"] = 125
                        manifest["end_timestamp"] = _utc_now()
                        manifest["error"] = (
                            "Detached supervisor did not complete its identity handshake"
                        )
                        manifest["status_history"].append(
                            {"status": "failed", "at": manifest["end_timestamp"]}
                        )
                        _atomic_write_document(manifest_path, manifest)
                raise RuntimeError(
                    "Detached supervisor did not complete its identity handshake"
                )
            time.sleep(0.05)

    def status(self, job_id: str, *, refresh: bool = True) -> dict[str, Any]:
        manifest_path = self._manifest_path(job_id)
        if manifest_path.suffix == ".json":
            return _read_job_manifest(manifest_path)
        lock_path = manifest_path.parent / ".job.lock"
        with _FileLock(lock_path):
            manifest = _read_job_manifest(manifest_path)
            if refresh and manifest.get("status") in _ACTIVE_JOB_STATES:
                supervisor_alive = bool(
                    manifest.get("supervisor_pid")
                    and _process_matches(
                        int(manifest["supervisor_pid"]),
                        manifest.get("supervisor_create_time"),
                    )
                )
                child_alive = bool(
                    manifest.get("child_pid")
                    and _process_matches(
                        int(manifest["child_pid"]), manifest.get("child_create_time")
                    )
                )
                launcher_alive = bool(
                    manifest.get("launcher_pid")
                    and _process_matches(
                        int(manifest["launcher_pid"]),
                        manifest.get("launcher_create_time"),
                    )
                )
                if not supervisor_alive and not child_alive and not launcher_alive:
                    now_epoch_s = time.time()
                    missing_since = manifest.get(
                        _PROCESS_IDENTITY_MISSING_SINCE_KEY
                    )
                    if not isinstance(missing_since, (int, float)) or not math.isfinite(
                        float(missing_since)
                    ) or float(missing_since) > now_epoch_s:
                        manifest[_PROCESS_IDENTITY_MISSING_SINCE_KEY] = now_epoch_s
                        _atomic_write_document(manifest_path, manifest)
                    elif (
                        now_epoch_s - float(missing_since)
                        >= _PROCESS_IDENTITY_LOSS_GRACE_SECONDS
                    ):
                        # Process inspection can fail transiently on Windows as a
                        # short-lived child and its supervisor hand off final state.
                        # A durable grace period prevents a successful job from
                        # being misclassified before the supervisor commits its
                        # return code under this same lock.
                        supervisor_alive = bool(
                            manifest.get("supervisor_pid")
                            and _process_matches(
                                int(manifest["supervisor_pid"]),
                                manifest.get("supervisor_create_time"),
                            )
                        )
                        child_alive = bool(
                            manifest.get("child_pid")
                            and _process_matches(
                                int(manifest["child_pid"]),
                                manifest.get("child_create_time"),
                            )
                        )
                        launcher_alive = bool(
                            manifest.get("launcher_pid")
                            and _process_matches(
                                int(manifest["launcher_pid"]),
                                manifest.get("launcher_create_time"),
                            )
                        )
                        if supervisor_alive or child_alive or launcher_alive:
                            manifest.pop(_PROCESS_IDENTITY_MISSING_SINCE_KEY, None)
                            _atomic_write_document(manifest_path, manifest)
                        else:
                            manifest.pop(_PROCESS_IDENTITY_MISSING_SINCE_KEY, None)
                            manifest["status"] = "lost"
                            manifest["end_timestamp"] = _utc_now()
                            manifest["status_history"].append(
                                {
                                    "status": "lost",
                                    "at": manifest["end_timestamp"],
                                    "reason": (
                                        "verified launcher, supervisor, and child process "
                                        "identities remained unavailable beyond the grace period"
                                    ),
                                }
                            )
                            _atomic_write_document(manifest_path, manifest)
                elif _PROCESS_IDENTITY_MISSING_SINCE_KEY in manifest:
                    manifest.pop(_PROCESS_IDENTITY_MISSING_SINCE_KEY, None)
                    _atomic_write_document(manifest_path, manifest)
            return manifest

    def list(self, *, refresh: bool = True) -> list[dict[str, Any]]:
        manifests: list[dict[str, Any]] = []
        directories = sorted({path.parent for name in ("manifest.json", "manifest.yaml") for path in self.root.glob("*/" + name)})
        for directory in directories:
            path = directory / "manifest.yaml"
            try:
                manifests.append(self.status(path.parent.name, refresh=refresh))
            except (DatasetCorruptionError, FileNotFoundError):
                continue
        return sorted(manifests, key=lambda item: str(item.get("created_at")), reverse=True)

    def cancel(self, job_id: str, *, timeout_seconds: float = 10.0) -> dict[str, Any]:
        manifest_path = self._manifest_path(job_id)
        _require_current_job(_read_job_manifest(manifest_path))
        lock_path = manifest_path.parent / ".job.lock"
        with _FileLock(lock_path):
            manifest = _read_job_manifest(manifest_path)
            if manifest.get("status") in _TERMINAL_JOB_STATES:
                return manifest
            manifest["status"] = "cancellation_requested"
            manifest["cancellation_requested_at"] = _utc_now()
            manifest["status_history"].append(
                {
                    "status": "cancellation_requested",
                    "at": manifest["cancellation_requested_at"],
                }
            )
            _atomic_write_document(manifest_path, manifest)

        identities = [
            (manifest.get("child_pid"), manifest.get("child_create_time")),
            (manifest.get("supervisor_pid"), manifest.get("supervisor_create_time")),
            (manifest.get("launcher_pid"), manifest.get("launcher_create_time")),
        ]
        termination_errors: list[str] = []
        for pid, create_time in identities:
            if pid and _process_matches(int(pid), create_time):
                terminated, error = _terminate_process_tree(
                    int(pid), timeout_seconds=timeout_seconds
                )
                if not terminated:
                    termination_errors.append(error or f"PID {pid} remained alive")
        still_alive = [
            int(pid)
            for pid, create_time in identities
            if pid and _process_matches(int(pid), create_time)
        ]
        with _FileLock(lock_path):
            manifest = _read_job_manifest(manifest_path)
            if still_alive:
                manifest["status"] = "cancellation_failed"
                manifest["cancellation_error"] = {
                    "message": "One or more verified process identities remained alive",
                    "alive_pids": still_alive,
                    "errors": termination_errors,
                }
                manifest["status_history"].append(
                    {
                        "status": "cancellation_failed",
                        "at": _utc_now(),
                        "alive_pids": still_alive,
                    }
                )
            else:
                manifest["status"] = "cancelled"
                manifest["end_timestamp"] = _utc_now()
                manifest["status_history"].append(
                    {"status": "cancelled", "at": manifest["end_timestamp"]}
                )
            _atomic_write_document(manifest_path, manifest)
            return manifest

    def resume(self, job_id: str) -> dict[str, Any]:
        previous = self.status(job_id)
        _require_current_job(previous)
        if previous.get("status") in _ACTIVE_JOB_STATES:
            raise RuntimeError(f"Job {job_id} is still active")
        assignment = ResourceAssignment.from_mapping(previous["resource_assignment"])
        return self.launch(
            previous["resume_command"],
            working_directory=previous["working_directory"],
            resource_assignment=assignment,
            resume_command=previous["resume_command"],
            environment=previous.get("environment", {}),
            parent_job_id=job_id,
        )

    def wait(
        self,
        job_id: str,
        *,
        timeout_seconds: float = 60.0,
        poll_interval_seconds: float = 0.1,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_seconds
        while True:
            manifest = self.status(job_id)
            if manifest.get("status") in _TERMINAL_JOB_STATES:
                return manifest
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for background job {job_id}")
            time.sleep(poll_interval_seconds)

    def _manifest_path(self, job_id: str) -> Path:
        if not re_safe_identifier(job_id):
            raise ValueError("invalid job_id")
        path = self.root / job_id / "manifest.yaml"
        if not os.path.lexists(path):
            path = path.with_name("manifest.json")
        if not path.is_file():
            raise FileNotFoundError(f"Background job not found: {job_id}")
        return path


def supervise_job(manifest_path: Path | str, launch_nonce: str | None = None) -> int:
    """Internal detached supervisor entry point used by ``cli_dataset.py``."""

    path = Path(manifest_path).expanduser().resolve()
    try:
        _require_current_job(_read_job_manifest(path))
    except (DatasetCorruptionError, ValueError, OSError):
        return 125
    lock_path = path.parent / ".job.lock"
    create_time = _wait_for_process_create_time(os.getpid())
    if create_time is None:
        return 125
    with _FileLock(lock_path):
        manifest = _read_job_manifest(path)
        expected_nonce_sha256 = manifest.get("launch_nonce_sha256")
        if not isinstance(expected_nonce_sha256, str) or not isinstance(
            launch_nonce, str
        ):
            return 125
        supplied_nonce_sha256 = hashlib.sha256(
            launch_nonce.encode("utf-8")
        ).hexdigest()
        if not hmac.compare_digest(expected_nonce_sha256, supplied_nonce_sha256):
            return 125
        existing_pid = manifest.get("supervisor_pid")
        if existing_pid and int(existing_pid) != os.getpid():
            if _process_matches(
                int(existing_pid), manifest.get("supervisor_create_time")
            ):
                return 125
        if manifest.get("status") in _TERMINAL_JOB_STATES:
            return_code = manifest.get("return_code")
            return int(return_code) if isinstance(return_code, int) else 125
        manifest["supervisor_pid"] = os.getpid()
        manifest["supervisor_create_time"] = create_time
        manifest["status"] = "running"
        manifest["start_timestamp"] = manifest.get("start_timestamp") or _utc_now()
        if not any(
            item.get("status") == "running"
            for item in manifest.get("status_history", [])
        ):
            manifest["status_history"].append(
                {"status": "running", "at": manifest["start_timestamp"]}
            )
        _atomic_write_document(path, manifest)

    assignment = ResourceAssignment.from_mapping(manifest["resource_assignment"])
    environment = os.environ.copy()
    environment.update({str(k): str(v) for k, v in manifest.get("environment", {}).items()})
    environment.update(assignment.environment())
    command = _validate_command(manifest["target_command"])
    cwd = str(manifest["working_directory"])
    stdout_path = Path(manifest["stdout_log"])
    stderr_path = Path(manifest["stderr_log"])
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with stdout_path.open("a", encoding="utf-8", buffering=1) as stdout, stderr_path.open(
            "a", encoding="utf-8", buffering=1
        ) as stderr:
            stdout.write(f"[{_utc_now()}] starting: {manifest['command_display']}\n")
            kwargs = _hidden_popen_kwargs(detached=False)
            process = subprocess.Popen(
                command,
                cwd=cwd,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                close_fds=True,
                **kwargs,
            )
            create_time = _wait_for_process_create_time(process.pid)
            if create_time is None:
                _terminate_owned_process(process)
                raise RuntimeError("Could not establish the child process identity")
            affinity_warning = _apply_cpu_affinity(process.pid, assignment.cpu_ids)
            with _FileLock(lock_path):
                manifest = _read_job_manifest(path)
                manifest["child_pid"] = process.pid
                manifest["child_create_time"] = create_time
                if affinity_warning:
                    manifest.setdefault("warnings", []).append(affinity_warning)
                _atomic_write_document(path, manifest)
            return_code = process.wait()
            stdout.write(f"[{_utc_now()}] exited with code {return_code}\n")
    except BaseException as exc:
        with _FileLock(lock_path):
            manifest = _read_job_manifest(path)
            if manifest.get("status") != "cancelled":
                manifest["status"] = "failed"
                manifest["return_code"] = 125
                manifest["end_timestamp"] = _utc_now()
                manifest["error"] = f"{type(exc).__name__}: {exc}"
                manifest["status_history"].append(
                    {"status": "failed", "at": manifest["end_timestamp"]}
                )
                _atomic_write_document(path, manifest)
        return 125

    with _FileLock(lock_path):
        manifest = _read_job_manifest(path)
        if manifest.get("status") != "cancelled":
            manifest["return_code"] = int(return_code)
            manifest["end_timestamp"] = _utc_now()
            manifest["status"] = "succeeded" if return_code == 0 else "failed"
            manifest["status_history"].append(
                {"status": manifest["status"], "at": manifest["end_timestamp"]}
            )
            _atomic_write_document(path, manifest)
    return int(return_code)


def _validate_command(command: Sequence[str]) -> list[str]:
    if isinstance(command, (str, bytes)) or not command:
        raise ValueError("command must be a nonempty sequence of argument strings")
    result = [str(item) for item in command]
    if not result[0].strip() or any("\x00" in item for item in result):
        raise ValueError("command contains an invalid argument")
    return result


def re_safe_identifier(value: str) -> bool:
    return bool(value) and all(character.isalnum() or character in "._-" for character in value)


def _require_current_job(value: Mapping[str, Any]) -> None:
    if value.get("schema_version") != JOB_SCHEMA_VERSION or value.get("encoding") != SCHEDULER_BINDING:
        raise DatasetCorruptionError("original background jobs are read-only; no replay or process action is allowed")


def _read_job_manifest(path: Path) -> dict[str, Any]:
    try:
        value = _read_document(path)
    except (OSError, ValueError) as exc:
        raise DatasetCorruptionError(f"Could not read job manifest {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DatasetCorruptionError("job manifest must be a mapping")
    if path.suffix == ".json":
        if value.get("schema_version") != LEGACY_JOB_SCHEMA_VERSION or "encoding" in value:
            raise DatasetCorruptionError("original job manifest requires original schema")
    elif path.suffix == ".yaml":
        _require_current_job(value)
    else:
        raise DatasetCorruptionError("unsupported job manifest filename")
    return value


def _hidden_popen_kwargs(*, detached: bool) -> dict[str, Any]:
    if os.name != "nt":
        return {"start_new_session": bool(detached)}
    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    if detached:
        flags |= subprocess.DETACHED_PROCESS
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {"creationflags": flags, "startupinfo": startupinfo}


def _process_create_time(pid: int) -> float | None:
    try:
        import psutil

        return float(psutil.Process(pid).create_time())
    except Exception:
        return None


def _wait_for_process_create_time(
    pid: int,
    *,
    timeout_seconds: float = _PROCESS_IDENTITY_PROBE_TIMEOUT_SECONDS,
) -> float | None:
    """Return a stable process creation time after bounded transient retries."""

    deadline = time.monotonic() + max(0.0, float(timeout_seconds))
    while True:
        create_time = _process_create_time(pid)
        if create_time is not None:
            return create_time
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(0.02, remaining))


def _terminate_owned_process(process: subprocess.Popen[Any]) -> None:
    """Best-effort cleanup for a process whose PID identity was not certifiable."""

    if process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=2.0)
        return
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        process.kill()
        process.wait(timeout=2.0)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _process_matches(pid: int, create_time: Any) -> bool:
    try:
        import psutil

        process = psutil.Process(pid)
        if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
            return False
        if create_time is None:
            return False
        return abs(float(process.create_time()) - float(create_time)) < 0.01
    except Exception:
        return False


def _apply_cpu_affinity(pid: int, cpu_ids: Sequence[int]) -> str | None:
    try:
        import psutil

        psutil.Process(pid).cpu_affinity(list(cpu_ids))
        return None
    except Exception as exc:
        return f"Could not apply CPU affinity to PID {pid}: {type(exc).__name__}: {exc}"


def _terminate_process_tree(
    pid: int, *, timeout_seconds: float
) -> tuple[bool, str | None]:
    try:
        import psutil
    except Exception as exc:
        return False, f"psutil is required for PID-safe cancellation: {type(exc).__name__}: {exc}"
    try:
        process = psutil.Process(pid)
        targets = process.children(recursive=True) + [process]
    except psutil.NoSuchProcess:
        return True, None
    except Exception as exc:
        return False, f"Could not inspect PID {pid}: {type(exc).__name__}: {exc}"
    errors: list[str] = []
    for target in reversed(targets):
        try:
            target.terminate()
        except psutil.NoSuchProcess:
            continue
        except Exception as exc:
            errors.append(f"terminate PID {target.pid}: {type(exc).__name__}: {exc}")
    _, alive = psutil.wait_procs(targets, timeout=timeout_seconds)
    for target in alive:
        try:
            target.kill()
        except psutil.NoSuchProcess:
            continue
        except Exception as exc:
            errors.append(f"kill PID {target.pid}: {type(exc).__name__}: {exc}")
    _, alive = psutil.wait_procs(alive, timeout=max(1.0, timeout_seconds / 2))
    if alive:
        errors.append("still alive: " + ", ".join(str(target.pid) for target in alive))
    return not alive and not errors, "; ".join(errors) if errors else None
