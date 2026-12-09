"""Atomic training checkpoints and a checksum-backed local model registry."""

from __future__ import annotations

import hashlib
from metaclaw_core import yaml_io
import os
import random
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
from torch import nn

try:
    import numpy as np
except ImportError:  # pragma: no cover - base requirements include numpy.
    np = None  # type: ignore[assignment]


CHECKPOINT_FORMAT_VERSION = "1.0"
REGISTRY_SCHEMA_VERSION = "2.0"
REGISTRY_ENCODING = "metaclaw.distillation-model-registry-yaml/2"


@dataclass(frozen=True)
class ResumeState:
    path: Path
    epoch: int
    global_step: int
    metrics: Mapping[str, float]
    config: Mapping[str, Any]
    metadata: Mapping[str, Any]


class ModelRegistry:
    """Small, atomic registry for addressable surrogate checkpoint versions."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.path = self.root / "model_registry.yaml"
        self.legacy_path = self.root / "model_registry.json"
        self._lock = threading.RLock()

    def register(
        self,
        *,
        experiment_id: str,
        version: str,
        checkpoint_path: Path | str,
        model_config: Mapping[str, Any],
        metrics: Optional[Mapping[str, float]] = None,
        tags: Optional[Sequence[str]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        git_commit: str = "",
        is_best: bool = False,
    ) -> Dict[str, Any]:
        self.require_writable()
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Cannot register missing checkpoint: {path}")
        record = {
            "experiment_id": str(experiment_id),
            "version": str(version),
            "checkpoint_path": str(path),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
            "created_at": _now(),
            "model_config": _record_data(dict(model_config)),
            "metrics": {str(key): float(value) for key, value in (metrics or {}).items()},
            "tags": sorted({str(tag) for tag in (tags or [])}),
            "metadata": _record_data(dict(metadata or {})),
            "git_commit": str(git_commit),
            "is_best": bool(is_best),
        }
        with self._lock:
            registry = self._read()
            records = registry.setdefault("models", {}).setdefault(str(experiment_id), [])
            records[:] = [item for item in records if item.get("version") != version]
            if is_best:
                for item in records:
                    item["is_best"] = False
                    item["tags"] = [tag for tag in item.get("tags", []) if tag != "best"]
            records.append(record)
            records.sort(key=lambda item: (str(item.get("created_at", "")), str(item.get("version", ""))))
            self._write(registry)
        return dict(record)

    def list(self, experiment_id: str, *, existing_only: bool = False) -> List[Dict[str, Any]]:
        with self._lock:
            records = [dict(item) for item in self._read().get("models", {}).get(str(experiment_id), [])]
        if existing_only:
            records = [item for item in records if Path(str(item.get("checkpoint_path", ""))).is_file()]
        return records

    def resolve(
        self,
        experiment_id: str,
        version: str = "latest",
        *,
        metric: Optional[str] = None,
        mode: str = "min",
        verify_checksum: bool = True,
    ) -> Dict[str, Any]:
        records = self.list(experiment_id, existing_only=True)
        if not records:
            raise FileNotFoundError(f"No registered checkpoints exist for experiment {experiment_id!r}.")
        if version == "latest":
            record = records[-1]
        elif version == "best":
            best_records = [item for item in records if item.get("is_best")]
            candidates = best_records or records
            if metric is None:
                record = candidates[-1]
            else:
                scored = [item for item in candidates if metric in item.get("metrics", {})]
                if not scored:
                    raise KeyError(f"No registered checkpoint has metric {metric!r}.")
                if mode not in {"min", "max"}:
                    raise ValueError("mode must be 'min' or 'max'.")
                record = (min if mode == "min" else max)(
                    scored, key=lambda item: float(item["metrics"][metric])
                )
        else:
            matching = [item for item in records if item.get("version") == version]
            if not matching:
                raise KeyError(f"Unknown checkpoint version {version!r} for {experiment_id!r}.")
            record = matching[-1]
        if verify_checksum:
            self.verify(record)
        return dict(record)

    def verify(self, record: Mapping[str, Any]) -> None:
        path = Path(str(record["checkpoint_path"]))
        if not path.is_file():
            raise FileNotFoundError(f"Registered checkpoint is missing: {path}")
        actual = sha256_file(path)
        if actual != record.get("sha256"):
            raise RuntimeError(f"Checkpoint checksum mismatch for {path}.")

    def remove_path(self, checkpoint_path: Path | str) -> None:
        self.require_writable()
        target = str(Path(checkpoint_path).expanduser().resolve())
        with self._lock:
            registry = self._read()
            changed = False
            for records in registry.get("models", {}).values():
                kept = [item for item in records if item.get("checkpoint_path") != target]
                if len(kept) != len(records):
                    records[:] = kept
                    changed = True
            if changed:
                self._write(registry)

    def _read(self) -> Dict[str, Any]:
        path = self.path
        legacy = not os.path.lexists(path) and os.path.lexists(self.legacy_path)
        if legacy:
            path = self.legacy_path
        if not os.path.lexists(path):
            return {"schema_version": REGISTRY_SCHEMA_VERSION, "encoding": REGISTRY_ENCODING, "models": {}}
        try:
            value = yaml_io.read_yaml(path)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Model registry is unreadable: {path}") from exc
        expected = "1.0" if legacy else REGISTRY_SCHEMA_VERSION
        if (not isinstance(value, dict) or value.get("schema_version") != expected
                or not isinstance(value.get("models"), dict)
                or (legacy and "encoding" in value)
                or (not legacy and value.get("encoding") != REGISTRY_ENCODING)
                or any(not isinstance(records, list) or any(not isinstance(record, dict) for record in records)
                       for records in value["models"].values())):
            raise RuntimeError(f"Unsupported or malformed model registry: {path}")
        return value

    def require_writable(self) -> None:
        """Never rotate or replace checkpoints belonging to an original registry."""
        if not os.path.lexists(self.path) and os.path.lexists(self.legacy_path):
            raise RuntimeError("Original model registry is read-only; use a new registry root for fresh checkpoints")
        self._read()  # A malformed current registry must fail before any checkpoint write.

    def _write(self, value: Mapping[str, Any]) -> None:
        self.require_writable()
        self.root.mkdir(parents=True, exist_ok=True)
        yaml_io.write_yaml(self.path, _record_data(dict(value)), sort_keys=True, overwrite=True)


class CheckpointManager:
    """Save/resume complete training state and rotate non-best checkpoints."""

    def __init__(
        self,
        root: Path | str,
        experiment_id: str,
        *,
        keep_last: int = 3,
        registry: Optional[ModelRegistry] = None,
    ) -> None:
        if not experiment_id or any(character in experiment_id for character in "\\/:"):
            raise ValueError("experiment_id must be non-empty and path-safe.")
        if keep_last < 1:
            raise ValueError("keep_last must be at least one.")
        self.root = Path(root).expanduser().resolve()
        self.experiment_id = experiment_id
        self.checkpoint_dir = self.root / experiment_id / "checkpoints"
        self.keep_last = keep_last
        self.registry = registry or ModelRegistry(self.root)
        self._lock = threading.RLock()

    def save(
        self,
        model: nn.Module,
        *,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        epoch: int,
        global_step: int,
        config: Optional[Mapping[str, Any]] = None,
        metrics: Optional[Mapping[str, float]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        git_commit: str = "",
        is_best: bool = False,
    ) -> Path:
        if epoch < 0 or global_step < 0:
            raise ValueError("epoch and global_step cannot be negative.")
        self.registry.require_writable()
        version = f"step-{global_step:09d}"
        path = self.checkpoint_dir / f"{version}.pt"
        unwrapped = _unwrap_model(model)
        model_config = dict(config or getattr(unwrapped, "model_config", {}))
        payload = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "experiment_id": self.experiment_id,
            "version": version,
            "saved_at": _now(),
            "epoch": int(epoch),
            "global_step": int(global_step),
            "model_state": unwrapped.state_dict(),
            "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "config": model_config,
            "metrics": {str(key): float(value) for key, value in (metrics or {}).items()},
            "metadata": dict(metadata or {}),
            "rng_state": _capture_rng_state(),
        }
        with self._lock:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            _atomic_torch_save(path, payload)
            self.registry.register(
                experiment_id=self.experiment_id,
                version=version,
                checkpoint_path=path,
                model_config=model_config,
                metrics=metrics,
                tags=["best"] if is_best else [],
                metadata=metadata,
                git_commit=git_commit or os.getenv("GIT_COMMIT", ""),
                is_best=is_best,
            )
            self._rotate()
        return path

    def load(
        self,
        model: nn.Module,
        checkpoint: Path | str = "latest",
        *,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        map_location: Any = "cpu",
        restore_rng: bool = True,
        strict: bool = True,
    ) -> ResumeState:
        path = self._resolve_path(checkpoint)
        payload = _torch_load(path, map_location=map_location)
        if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
            raise RuntimeError(f"Unsupported checkpoint format in {path}.")
        if payload.get("experiment_id") != self.experiment_id:
            raise RuntimeError(
                f"Checkpoint belongs to {payload.get('experiment_id')!r}, expected {self.experiment_id!r}."
            )
        _unwrap_model(model).load_state_dict(payload["model_state"], strict=strict)
        if optimizer is not None and payload.get("optimizer_state") is not None:
            optimizer.load_state_dict(payload["optimizer_state"])
        if scheduler is not None and payload.get("scheduler_state") is not None:
            scheduler.load_state_dict(payload["scheduler_state"])
        if scaler is not None and payload.get("scaler_state") is not None:
            scaler.load_state_dict(payload["scaler_state"])
        if restore_rng and payload.get("rng_state"):
            _restore_rng_state(payload["rng_state"])
        return ResumeState(
            path=path,
            epoch=int(payload.get("epoch", 0)),
            global_step=int(payload.get("global_step", 0)),
            metrics={str(key): float(value) for key, value in dict(payload.get("metrics", {})).items()},
            config=dict(payload.get("config", {})),
            metadata=dict(payload.get("metadata", {})),
        )

    def _resolve_path(self, checkpoint: Path | str) -> Path:
        if str(checkpoint) in {"latest", "best"}:
            record = self.registry.resolve(self.experiment_id, str(checkpoint), verify_checksum=True)
            return Path(record["checkpoint_path"])
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {path}")
        # Verify against the registry when this path is registered.
        for record in self.registry.list(self.experiment_id):
            if Path(record["checkpoint_path"]) == path:
                self.registry.verify(record)
                break
        return path

    def _rotate(self) -> None:
        records = self.registry.list(self.experiment_id, existing_only=True)
        non_best = [item for item in records if not item.get("is_best")]
        for record in non_best[:-self.keep_last]:
            path = Path(record["checkpoint_path"])
            try:
                path.unlink(missing_ok=True)
            finally:
                self.registry.remove_path(path)


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") and isinstance(model.module, nn.Module) else model


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if np is not None:
        state["numpy"] = np.random.get_state()
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if np is not None and "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(dict(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _torch_load(path: Path, map_location: Any) -> Dict[str, Any]:
    try:
        value = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch < 2.0 compatibility.
        value = torch.load(path, map_location=map_location)
    if not isinstance(value, dict):
        raise RuntimeError(f"Checkpoint payload is not a mapping: {path}")
    return value


def _record_data(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _record_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_record_data(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "CheckpointManager",
    "ModelRegistry",
    "ResumeState",
    "sha256_file",
]
