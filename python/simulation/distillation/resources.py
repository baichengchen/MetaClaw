"""Read-only resource discovery and conservative resource assignment.

CUDA values reported by ``nvidia-smi`` describe driver compatibility, not an
installed toolkit and not solver support.  GPU assignments for COMSOL therefore
require an explicit capability flag from the caller.
"""

from __future__ import annotations

from metaclaw_core import yaml_io
import os
import platform
import shutil
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class GPUResource:
    index: int
    name: str
    total_memory_bytes: int
    free_memory_bytes: int | None = None
    driver_version: str | None = None
    cuda_driver_compatibility: str | None = None
    compute_capability: str | None = None
    uuid: str | None = None


@dataclass(frozen=True)
class DiskResource:
    device: str
    mountpoint: str
    filesystem: str
    total_bytes: int
    free_bytes: int


@dataclass(frozen=True)
class ResourceAssignment:
    """A nonoverlapping logical-CPU/GPU assignment for one worker."""

    cpu_ids: tuple[int, ...]
    gpu_ids: tuple[int, ...] = ()
    memory_limit_bytes: int | None = None
    scratch_dir: str | None = None
    label: str = ""

    def __post_init__(self) -> None:
        if not self.cpu_ids:
            raise ValueError("A resource assignment must contain at least one logical CPU")
        if any(cpu < 0 for cpu in self.cpu_ids) or len(set(self.cpu_ids)) != len(self.cpu_ids):
            raise ValueError("cpu_ids must be unique nonnegative integers")
        if any(gpu < 0 for gpu in self.gpu_ids) or len(set(self.gpu_ids)) != len(self.gpu_ids):
            raise ValueError("gpu_ids must be unique nonnegative integers")
        if self.memory_limit_bytes is not None and self.memory_limit_bytes <= 0:
            raise ValueError("memory_limit_bytes must be positive when supplied")

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_ids": list(self.cpu_ids),
            "cpu_count": len(self.cpu_ids),
            "gpu_ids": list(self.gpu_ids),
            "memory_limit_bytes": self.memory_limit_bytes,
            "scratch_dir": self.scratch_dir,
            "label": self.label,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ResourceAssignment":
        return cls(
            cpu_ids=tuple(int(item) for item in value.get("cpu_ids", ())),
            gpu_ids=tuple(int(item) for item in value.get("gpu_ids", ())),
            memory_limit_bytes=(
                int(value["memory_limit_bytes"])
                if value.get("memory_limit_bytes") is not None
                else None
            ),
            scratch_dir=str(value["scratch_dir"]) if value.get("scratch_dir") else None,
            label=str(value.get("label") or ""),
        )

    def environment(self) -> dict[str, str]:
        env = {
            "METACLAW_CPU_IDS": ",".join(str(item) for item in self.cpu_ids),
            "METACLAW_CPU_COUNT": str(len(self.cpu_ids)),
        }
        if self.gpu_ids:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(item) for item in self.gpu_ids)
        if self.memory_limit_bytes is not None:
            env["METACLAW_MEMORY_LIMIT_BYTES"] = str(self.memory_limit_bytes)
        if self.scratch_dir:
            env["METACLAW_SCRATCH"] = self.scratch_dir
        return env


@dataclass(frozen=True)
class ResourceInventory:
    captured_at: str
    hostname: str
    operating_system: str
    platform_release: str
    python_executable: str
    python_version: str
    cpu_physical: int
    cpu_logical: int
    memory_total_bytes: int
    memory_available_bytes: int
    disks: tuple[DiskResource, ...] = field(default_factory=tuple)
    gpus: tuple[GPUResource, ...] = field(default_factory=tuple)
    temp_dir: str = ""
    torch: Mapping[str, Any] = field(default_factory=dict)
    discovery_warnings: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def capture(cls, *, include_torch: bool = True) -> "ResourceInventory":
        warnings: list[str] = []
        try:
            import psutil  # type: ignore

            cpu_physical = int(psutil.cpu_count(logical=False) or 0)
            cpu_logical = int(psutil.cpu_count(logical=True) or os.cpu_count() or 1)
            memory = psutil.virtual_memory()
            memory_total = int(memory.total)
            memory_available = int(memory.available)
            seen_mounts: set[str] = set()
            disks: list[DiskResource] = []
            for partition in psutil.disk_partitions(all=False):
                mountpoint = str(partition.mountpoint)
                normalized = os.path.normcase(os.path.abspath(mountpoint))
                if normalized in seen_mounts:
                    continue
                try:
                    usage = psutil.disk_usage(mountpoint)
                except (OSError, PermissionError):
                    continue
                seen_mounts.add(normalized)
                disks.append(
                    DiskResource(
                        device=str(partition.device),
                        mountpoint=mountpoint,
                        filesystem=str(partition.fstype),
                        total_bytes=int(usage.total),
                        free_bytes=int(usage.free),
                    )
                )
        except Exception as exc:  # pragma: no cover - fallback is platform dependent
            warnings.append(f"psutil discovery failed: {type(exc).__name__}: {exc}")
            cpu_physical = 0
            cpu_logical = int(os.cpu_count() or 1)
            usage = shutil.disk_usage(Path.cwd().anchor or Path.cwd())
            memory_total = 0
            memory_available = 0
            disks = [
                DiskResource(
                    device=str(Path.cwd().anchor),
                    mountpoint=str(Path.cwd().anchor),
                    filesystem="unknown",
                    total_bytes=int(usage.total),
                    free_bytes=int(usage.free),
                )
            ]

        gpus, gpu_warnings = _discover_nvidia_gpus()
        warnings.extend(gpu_warnings)
        torch_info: dict[str, Any] = {}
        if include_torch:
            try:
                import torch  # type: ignore

                torch_info = {
                    "version": str(torch.__version__),
                    "cuda_build": str(torch.version.cuda) if torch.version.cuda else None,
                    "cuda_available": bool(torch.cuda.is_available()),
                    "device_count": int(torch.cuda.device_count()),
                }
            except Exception as exc:
                warnings.append(f"PyTorch discovery failed: {type(exc).__name__}: {exc}")

        return cls(
            captured_at=_utc_now(),
            hostname=socket.gethostname(),
            operating_system=platform.platform(),
            platform_release=platform.release(),
            python_executable=sys.executable,
            python_version=platform.python_version(),
            cpu_physical=cpu_physical,
            cpu_logical=cpu_logical,
            memory_total_bytes=memory_total,
            memory_available_bytes=memory_available,
            disks=tuple(sorted(disks, key=lambda item: item.mountpoint.lower())),
            gpus=tuple(gpus),
            temp_dir=str(Path(os.environ.get("TEMP") or os.environ.get("TMP") or Path.cwd()).resolve()),
            torch=torch_info,
            discovery_warnings=tuple(warnings),
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["disks"] = [asdict(item) for item in self.disks]
        value["gpus"] = [asdict(item) for item in self.gpus]
        value["torch"] = dict(self.torch)
        value["discovery_warnings"] = list(self.discovery_warnings)
        return value

    def to_yaml(self) -> str:
        return yaml_io.dumps(self.to_dict(), sort_keys=True)

    def to_json(self) -> str:
        """Compatibility spelling; emits the current YAML document."""
        return self.to_yaml()

    def recommended_scratch(self, *, minimum_free_bytes: int = 20 * 1024**3) -> str:
        configured = os.environ.get("METACLAW_SCRATCH")
        if configured:
            return str(Path(configured).expanduser().resolve())
        eligible = [item for item in self.disks if item.free_bytes >= minimum_free_bytes]
        if not eligible:
            return self.temp_dir
        system_drive = os.environ.get("SystemDrive", "").rstrip("\\/").lower()
        non_system = [
            item
            for item in eligible
            if Path(item.mountpoint).drive.rstrip("\\/").lower() != system_drive
        ]
        selected = max(non_system or eligible, key=lambda item: item.free_bytes)
        return str((Path(selected.mountpoint) / "MetaClawScratch").resolve())


class ResourcePlanningError(ValueError):
    pass


class ResourcePlanner:
    """Create disjoint worker allocations without guessing license limits."""

    def __init__(self, inventory: ResourceInventory):
        self.inventory = inventory

    def plan(
        self,
        *,
        cpus_per_job: int,
        license_slots: int,
        reserve_logical_cpus: int | None = None,
        memory_per_job_bytes: int | None = None,
        gpu_requested: bool = False,
        comsol_gpu_supported: bool = False,
        scratch_dir: str | None = None,
        allow_unverified_windows_affinity: bool = False,
    ) -> tuple[ResourceAssignment, ...]:
        if cpus_per_job <= 0:
            raise ResourcePlanningError("cpus_per_job must be positive")
        if license_slots <= 0:
            raise ResourcePlanningError(
                "license_slots must be an explicit positive value; concurrency is never inferred"
            )
        if gpu_requested and not comsol_gpu_supported:
            raise ResourcePlanningError(
                "GPU assignment was requested without explicit COMSOL GPU capability evidence"
            )
        is_windows = "windows" in self.inventory.operating_system.lower()
        if is_windows and cpus_per_job > 16 and not allow_unverified_windows_affinity:
            raise ResourcePlanningError(
                "More than 16 logical CPUs per COMSOL job is disabled by default on Windows: "
                "this host produced OpenMP affinity error #115 at -np 32 and succeeded at -np 16. "
                "Use smaller jobs or explicitly set allow_unverified_windows_affinity after validation."
            )
        logical = max(int(self.inventory.cpu_logical), 1)
        reserve = (
            max(2, min(8, logical // 20))
            if reserve_logical_cpus is None
            else int(reserve_logical_cpus)
        )
        if reserve < 0 or reserve >= logical:
            raise ResourcePlanningError("reserve_logical_cpus must leave at least one CPU available")
        available_ids = list(range(logical - reserve))
        cpu_slots = len(available_ids) // cpus_per_job
        worker_count = min(license_slots, cpu_slots)
        if gpu_requested:
            worker_count = min(worker_count, len(self.inventory.gpus))
        if worker_count <= 0:
            raise ResourcePlanningError("Insufficient unreserved CPUs/GPUs for one requested job")

        memory_limit = memory_per_job_bytes
        if memory_limit is None and self.inventory.memory_available_bytes:
            memory_headroom = max(8 * 1024**3, int(self.inventory.memory_total_bytes * 0.05))
            allocatable = max(0, self.inventory.memory_available_bytes - memory_headroom)
            memory_limit = allocatable // worker_count if allocatable else None
        if memory_limit is not None and memory_limit <= 0:
            raise ResourcePlanningError("memory_per_job_bytes must be positive")

        scratch = scratch_dir or self.inventory.recommended_scratch()
        assignments: list[ResourceAssignment] = []
        for index in range(worker_count):
            start = index * cpus_per_job
            cpu_ids = tuple(available_ids[start : start + cpus_per_job])
            gpu_ids = (self.inventory.gpus[index].index,) if gpu_requested else ()
            assignments.append(
                ResourceAssignment(
                    cpu_ids=cpu_ids,
                    gpu_ids=gpu_ids,
                    memory_limit_bytes=memory_limit,
                    scratch_dir=scratch,
                    label=f"worker-{index}",
                )
            )
        return tuple(assignments)

    @staticmethod
    def validate_nonoverlapping(assignments: Sequence[ResourceAssignment]) -> None:
        seen_cpu: set[int] = set()
        seen_gpu: set[int] = set()
        for assignment in assignments:
            cpu_overlap = seen_cpu.intersection(assignment.cpu_ids)
            gpu_overlap = seen_gpu.intersection(assignment.gpu_ids)
            if cpu_overlap:
                raise ResourcePlanningError(f"CPU IDs assigned more than once: {sorted(cpu_overlap)}")
            if gpu_overlap:
                raise ResourcePlanningError(f"GPU IDs assigned more than once: {sorted(gpu_overlap)}")
            seen_cpu.update(assignment.cpu_ids)
            seen_gpu.update(assignment.gpu_ids)


def _discover_nvidia_gpus() -> tuple[list[GPUResource], list[str]]:
    command = shutil.which("nvidia-smi")
    if not command:
        return [], ["nvidia-smi was not found on PATH"]
    query = (
        "index,name,memory.total,memory.free,driver_version,"
        "compute_cap,uuid"
    )
    try:
        completed = subprocess.run(
            [command, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        summary = subprocess.run(
            [command], check=False, capture_output=True, text=True, timeout=10
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return [], [f"nvidia-smi discovery failed: {type(exc).__name__}: {exc}"]

    cuda_compatibility: str | None = None
    marker = "CUDA Version:"
    if marker in summary:
        cuda_compatibility = summary.split(marker, 1)[1].split()[0].strip()
    resources: list[GPUResource] = []
    warnings: list[str] = []
    for line in completed.stdout.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 7:
            warnings.append(f"Unexpected nvidia-smi GPU row: {line!r}")
            continue
        try:
            resources.append(
                GPUResource(
                    index=int(fields[0]),
                    name=fields[1],
                    total_memory_bytes=int(float(fields[2]) * 1024**2),
                    free_memory_bytes=int(float(fields[3]) * 1024**2),
                    driver_version=fields[4],
                    cuda_driver_compatibility=cuda_compatibility,
                    compute_capability=fields[5],
                    uuid=fields[6],
                )
            )
        except ValueError as exc:
            warnings.append(f"Could not parse nvidia-smi row {line!r}: {exc}")
    return resources, warnings
