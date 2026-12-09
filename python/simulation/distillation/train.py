"""Training loop for the mesh multiphysics surrogate.

The trainer intentionally accepts any re-iterable of batch mappings.  Dataset
implementations can therefore supply their own HDF5/Zarr sharding and graph
collation without importing training internals.
"""

from __future__ import annotations

import os
import random
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset

from .checkpoints import CheckpointManager, ResumeState
from .model import masked_heteroscedastic_nll

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is in the base requirements.
    np = None  # type: ignore[assignment]


PenaltyHook = Callable[[Mapping[str, Any], Mapping[str, Any]], Optional[Mapping[str, Tensor]]]


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 10
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    gradient_clip_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    amp: bool = True
    device: str = "auto"
    ddp: bool = True
    ddp_backend: Optional[str] = None
    deterministic: bool = True
    seed: int = 1337
    checkpoint_every_epochs: int = 1
    scheduler_step_per_batch: bool = False
    output_loss_weights: Mapping[str, float] = field(default_factory=dict)
    physical_penalty_weights: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.gradient_accumulation_steps < 1 or self.checkpoint_every_epochs < 1:
            raise ValueError("epochs, accumulation, and checkpoint interval must be positive.")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.gradient_clip_norm < 0:
            raise ValueError("Training rates and norms are invalid.")
        for collection_name, values in (
            ("output_loss_weights", self.output_loss_weights),
            ("physical_penalty_weights", self.physical_penalty_weights),
        ):
            if any(float(value) < 0 for value in values.values()):
                raise ValueError(f"{collection_name} cannot contain negative weights.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingState:
    epoch: int = 0
    global_step: int = 0
    best_validation_loss: float = float("inf")
    last_checkpoint: Optional[str] = None


class SurrogateTrainer:
    """CPU/CUDA/AMP trainer with optional torch.distributed DDP wrapping."""

    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainingConfig] = None,
        *,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
        physical_penalty_hooks: Optional[Sequence[PenaltyHook]] = None,
    ) -> None:
        self.config = config or TrainingConfig()
        seed_everything(self.config.seed, deterministic=self.config.deterministic)
        self.device = _resolve_device(self.config.device)
        self.distributed = _initialize_distributed_if_requested(self.config, self.device)
        if self.distributed and self.device.type == "cuda":
            local_rank = int(os.getenv("LOCAL_RANK", "0"))
            self.device = torch.device("cuda", local_rank)
            torch.cuda.set_device(self.device)

        model = model.to(self.device)
        if self.distributed:
            device_ids = [self.device.index] if self.device.type == "cuda" else None
            model = DistributedDataParallel(model, device_ids=device_ids)
        self.model = model
        self.optimizer = optimizer or torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.scheduler = scheduler
        self.checkpoint_manager = checkpoint_manager
        self.physical_penalty_hooks = list(physical_penalty_hooks or [constraint_penalty_hook])
        self.amp_enabled = bool(self.config.amp and self.device.type in {"cuda", "cpu"})
        self.scaler = _make_grad_scaler(self.device, enabled=self.amp_enabled and self.device.type == "cuda")
        self.state = TrainingState()

    def train_epoch(self, batches: Iterable[Mapping[str, Any]]) -> Dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        totals: Dict[str, float] = {}
        batch_count = 0
        pending = 0
        for batch in batches:
            moved = move_batch_to_device(batch, self.device)
            with self._autocast_context():
                outputs = self.model(moved)
                total_loss, losses = compute_training_loss(
                    outputs,
                    moved,
                    output_weights=self.config.output_loss_weights,
                    physical_weights=self.config.physical_penalty_weights,
                    physical_hooks=self.physical_penalty_hooks,
                )
                if not torch.isfinite(total_loss):
                    raise FloatingPointError("Training loss became non-finite.")
                scaled_loss = total_loss / self.config.gradient_accumulation_steps
            self._backward(scaled_loss)
            pending += 1
            batch_count += 1
            _accumulate_metrics(totals, losses)
            if pending == self.config.gradient_accumulation_steps:
                self._optimizer_step()
                pending = 0
        if pending:
            self._optimizer_step()
        if batch_count == 0:
            raise ValueError("Training iterable produced no batches.")
        if self.scheduler is not None and not self.config.scheduler_step_per_batch:
            self.scheduler.step()
        return _distributed_average(totals, batch_count, self.device)

    @torch.no_grad()
    def evaluate(self, batches: Iterable[Mapping[str, Any]]) -> Dict[str, float]:
        self.model.eval()
        totals: Dict[str, float] = {}
        batch_count = 0
        for batch in batches:
            moved = move_batch_to_device(batch, self.device)
            with self._autocast_context():
                outputs = self.model(moved)
                _, losses = compute_training_loss(
                    outputs,
                    moved,
                    output_weights=self.config.output_loss_weights,
                    physical_weights=self.config.physical_penalty_weights,
                    physical_hooks=self.physical_penalty_hooks,
                )
            _accumulate_metrics(totals, losses)
            batch_count += 1
        if batch_count == 0:
            raise ValueError("Validation iterable produced no batches.")
        return _distributed_average(totals, batch_count, self.device)

    def fit(
        self,
        train_batches: Iterable[Mapping[str, Any]],
        validation_batches: Optional[Iterable[Mapping[str, Any]]] = None,
        *,
        resume_from: Optional[str] = None,
        checkpoint_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        if resume_from is not None:
            self.resume(resume_from)
        history: List[Dict[str, Any]] = []
        first_epoch = self.state.epoch + 1
        for epoch in range(first_epoch, self.config.epochs + 1):
            _set_distributed_sampler_epoch(train_batches, epoch)
            train_metrics = self.train_epoch(train_batches)
            validation_metrics = self.evaluate(validation_batches) if validation_batches is not None else {}
            validation_loss = validation_metrics.get("total", train_metrics["total"])
            is_best = validation_loss < self.state.best_validation_loss
            if is_best:
                self.state.best_validation_loss = validation_loss
            self.state.epoch = epoch
            record: Dict[str, Any] = {
                "epoch": epoch,
                "global_step": self.state.global_step,
                "train": train_metrics,
                "validation": validation_metrics,
                "is_best": is_best,
            }
            if (
                self.checkpoint_manager
                and epoch % self.config.checkpoint_every_epochs == 0
                and _is_primary_process()
            ):
                metadata = dict(checkpoint_metadata or {})
                metadata["best_validation_loss"] = self.state.best_validation_loss
                checkpoint = self.checkpoint_manager.save(
                    self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self.scaler,
                    epoch=epoch,
                    global_step=self.state.global_step,
                    config={
                        "training": self.config.to_dict(),
                        "model": getattr(_unwrap_model(self.model), "model_config", {}),
                    },
                    metrics={
                        "train_loss": train_metrics["total"],
                        "validation_loss": validation_loss,
                    },
                    metadata=metadata,
                    is_best=is_best,
                )
                self.state.last_checkpoint = str(checkpoint)
                record["checkpoint"] = str(checkpoint)
            history.append(record)
        return {"history": history, "state": asdict(self.state)}

    def resume(self, checkpoint: str = "latest") -> ResumeState:
        if self.checkpoint_manager is None:
            raise RuntimeError("A CheckpointManager is required to resume training.")
        resume_state = self.checkpoint_manager.load(
            self.model,
            checkpoint,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            map_location=self.device,
            restore_rng=True,
        )
        self.state.epoch = resume_state.epoch
        self.state.global_step = resume_state.global_step
        self.state.best_validation_loss = float(
            resume_state.metadata.get(
                "best_validation_loss",
                resume_state.metrics.get("validation_loss", self.state.best_validation_loss),
            )
        )
        self.state.last_checkpoint = str(resume_state.path)
        return resume_state

    def _backward(self, loss: Tensor) -> None:
        if self.scaler is not None and self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def _optimizer_step(self) -> None:
        if self.scaler is not None and self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)
        if self.config.gradient_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip_norm)
        if self.scaler is not None and self.scaler.is_enabled():
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.state.global_step += 1
        if self.scheduler is not None and self.config.scheduler_step_per_batch:
            self.scheduler.step()

    def _autocast_context(self):
        if not self.amp_enabled:
            return nullcontext()
        dtype = torch.float16 if self.device.type == "cuda" else torch.bfloat16
        return torch.autocast(device_type=self.device.type, dtype=dtype, enabled=True)


def compute_training_loss(
    outputs: Mapping[str, Any],
    batch: Mapping[str, Any],
    *,
    output_weights: Optional[Mapping[str, float]] = None,
    physical_weights: Optional[Mapping[str, float]] = None,
    physical_hooks: Optional[Sequence[PenaltyHook]] = None,
) -> tuple[Tensor, Dict[str, Tensor]]:
    """Compute masked supervised NLL plus explicitly valid physical terms."""

    output_weights = output_weights or {}
    physical_weights = physical_weights or {}
    losses: Dict[str, Tensor] = {}
    supervised_count = 0
    reference = _output_reference(outputs)

    field_targets = _field_targets(batch)
    masks = _target_masks(batch)
    for name, prediction in outputs.get("fields", {}).items():
        if name not in field_targets:
            continue
        target = _target_tensor(field_targets[name], prediction["mean"])
        mask = masks.get(name)
        loss = masked_heteroscedastic_nll(
            prediction["mean"], prediction["log_variance"], target, mask
        )
        weight = float(output_weights.get(name, 1.0))
        losses[f"supervised/{name}"] = loss * weight
        supervised_count += 1

    scalar_target_value = _scalar_target(batch)
    if scalar_target_value is not None:
        scalar_prediction = outputs["scalars"]
        target = _target_tensor(scalar_target_value, scalar_prediction["mean"])
        mask = masks.get("scalar_qoi", masks.get("scalars"))
        loss = masked_heteroscedastic_nll(
            scalar_prediction["mean"], scalar_prediction["log_variance"], target, mask
        )
        losses["supervised/scalar_qoi"] = loss * float(output_weights.get("scalar_qoi", 1.0))
        supervised_count += 1

    if supervised_count == 0:
        raise ValueError("Batch contains no targets matching the surrogate output heads.")

    active_hooks: Sequence[PenaltyHook] = [constraint_penalty_hook] if physical_hooks is None else physical_hooks
    for hook in active_hooks:
        terms = hook(outputs, batch)
        if not terms:
            continue
        for name, value in terms.items():
            if not isinstance(value, Tensor) or value.ndim != 0 or not torch.isfinite(value):
                raise ValueError(f"Physical penalty {name!r} must be a finite scalar tensor.")
            family = name.split("_", 1)[0]
            weight = float(
                physical_weights.get(name, physical_weights.get(family, physical_weights.get("*", 0.0)))
            )
            if weight > 0:
                losses[f"physics/{name}"] = value * weight

    total = sum(losses.values(), start=reference.sum() * 0.0)
    losses["total"] = total
    return total, losses


def constraint_penalty_hook(
    outputs: Mapping[str, Any], batch: Mapping[str, Any]
) -> Optional[Mapping[str, Tensor]]:
    """Evaluate only constraints explicitly marked valid and unit-consistent.

    Supported constraint blocks are ``boundary`` (prediction vs supplied
    values), ``coupling`` (paired head consistency), and ``conservation``
    (a scalar/field reduction vs a supplied conserved target). Every entry must
    carry ``valid=True``, ``units_consistent=True`` and a non-empty mask.
    """

    constraints = batch.get("physics_constraints")
    if not isinstance(constraints, Mapping):
        return None
    penalties: Dict[str, Tensor] = {}

    for index, spec in enumerate(_constraint_entries(constraints.get("boundary"))):
        if not _valid_constraint(spec):
            continue
        prediction = _select_prediction(outputs, str(spec.get("head", "")))
        if prediction is None or "values" not in spec:
            continue
        indices = spec.get("indices")
        if indices is not None:
            prediction = prediction.index_select(0, torch.as_tensor(indices, device=prediction.device, dtype=torch.long))
        target = _target_tensor(spec["values"], prediction)
        penalty = _masked_mse(prediction, target, spec["mask"])
        if penalty is not None:
            penalties[f"boundary_{index}"] = penalty

    for index, spec in enumerate(_constraint_entries(constraints.get("coupling"))):
        if not _valid_constraint(spec):
            continue
        left = _select_prediction(outputs, str(spec.get("left_head", "")))
        right = _select_prediction(outputs, str(spec.get("right_head", "")))
        if left is None or right is None:
            continue
        if spec.get("left_indices") is not None:
            left = left.index_select(
                0, torch.as_tensor(spec["left_indices"], device=left.device, dtype=torch.long)
            )
        if spec.get("right_indices") is not None:
            right = right.index_select(
                0, torch.as_tensor(spec["right_indices"], device=right.device, dtype=torch.long)
            )
        if left.shape != right.shape:
            continue
        penalty = _masked_mse(left, right, spec["mask"])
        if penalty is not None:
            penalties[f"coupling_{index}"] = penalty

    for index, spec in enumerate(_constraint_entries(constraints.get("conservation"))):
        if not _valid_constraint(spec) or "target" not in spec:
            continue
        prediction = _select_prediction(outputs, str(spec.get("head", "")))
        if prediction is None:
            continue
        if spec.get("indices") is not None:
            prediction = prediction.index_select(
                0, torch.as_tensor(spec["indices"], device=prediction.device, dtype=torch.long)
            )
        reduction = str(spec.get("reduction", "sum"))
        if reduction == "sum":
            prediction = prediction.sum(dim=0, keepdim=True)
        elif reduction == "mean":
            prediction = prediction.mean(dim=0, keepdim=True)
        else:
            continue
        target = _target_tensor(spec["target"], prediction)
        penalty = _masked_mse(prediction, target, spec["mask"])
        if penalty is not None:
            penalties[f"conservation_{index}"] = penalty
    return penalties or None


def train_surrogate(
    model: nn.Module,
    train_batches: Iterable[Mapping[str, Any]],
    validation_batches: Optional[Iterable[Mapping[str, Any]]] = None,
    *,
    config: Optional[TrainingConfig] = None,
    checkpoint_manager: Optional[CheckpointManager] = None,
    resume_from: Optional[str] = None,
) -> Dict[str, Any]:
    trainer = SurrogateTrainer(model, config, checkpoint_manager=checkpoint_manager)
    return trainer.fit(train_batches, validation_batches, resume_from=resume_from)


def build_dataloader(
    dataset: Dataset,
    *,
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 0,
    collate_fn: Optional[Callable[[List[Any]], Mapping[str, Any]]] = None,
    pin_memory: Optional[bool] = None,
    persistent_workers: Optional[bool] = None,
) -> DataLoader:
    """Create a loader while leaving variable-mesh collation dataset-owned."""

    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")
    pin = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
    persistent = num_workers > 0 if persistent_workers is None else bool(persistent_workers)
    if persistent and num_workers == 0:
        raise ValueError("persistent_workers requires num_workers > 0.")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin,
        persistent_workers=persistent,
    )


def move_batch_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device, non_blocking=device.type == "cuda")
    if isinstance(value, Mapping):
        return {key: move_batch_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(move_batch_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [move_batch_to_device(item, device) for item in value]
    return value


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True


def _field_targets(batch: Mapping[str, Any]) -> Mapping[str, Any]:
    direct = batch.get("field_targets")
    if isinstance(direct, Mapping):
        return direct
    targets = batch.get("targets")
    if not isinstance(targets, Mapping):
        return {}
    fields = targets.get("fields")
    return fields if isinstance(fields, Mapping) else targets


def _scalar_target(batch: Mapping[str, Any]) -> Any:
    for key in ("scalar_targets", "scalar_target"):
        if key in batch:
            return batch[key]
    targets = batch.get("targets")
    if isinstance(targets, Mapping):
        for key in ("scalar_qoi", "scalars"):
            if key in targets:
                value = targets[key]
                if isinstance(value, Mapping):
                    return value.get("value", value.get("mean"))
                return value
    return None


def _target_masks(batch: Mapping[str, Any]) -> Mapping[str, Tensor]:
    value = batch.get("masks", batch.get("target_masks"))
    return value if isinstance(value, Mapping) else {}


def _target_tensor(value: Any, reference: Tensor) -> Tensor:
    if isinstance(value, Mapping):
        for key in ("value", "target", "mean"):
            if key in value:
                value = value[key]
                break
    tensor = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    if tensor.shape != reference.shape:
        raise ValueError(f"Target shape {tuple(tensor.shape)} does not match prediction {tuple(reference.shape)}.")
    return tensor


def _output_reference(outputs: Mapping[str, Any]) -> Tensor:
    fields = outputs.get("fields", {})
    if fields:
        return next(iter(fields.values()))["mean"]
    return outputs["scalars"]["mean"]


def _select_prediction(outputs: Mapping[str, Any], head: str) -> Optional[Tensor]:
    if head in outputs.get("fields", {}):
        return outputs["fields"][head]["mean"]
    if head in {"scalar_qoi", "scalars"}:
        return outputs["scalars"]["mean"]
    return None


def _constraint_entries(value: Any) -> List[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        if "head" in value or "left_head" in value:
            return [value]
        return [item for item in value.values() if isinstance(item, Mapping)]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [item for item in value if isinstance(item, Mapping)]
    return []


def _valid_constraint(spec: Mapping[str, Any]) -> bool:
    return spec.get("valid") is True and spec.get("units_consistent") is True and spec.get("mask") is not None


def _masked_mse(prediction: Tensor, target: Tensor, mask: Any) -> Optional[Tensor]:
    mask_tensor = torch.as_tensor(mask, device=prediction.device)
    while mask_tensor.ndim < prediction.ndim:
        mask_tensor = mask_tensor.unsqueeze(-1)
    try:
        valid = torch.broadcast_to(mask_tensor, prediction.shape).bool()
    except RuntimeError:
        return None
    valid &= torch.isfinite(prediction) & torch.isfinite(target)
    if not bool(valid.any()):
        return None
    return (prediction - target).square().masked_select(valid).mean()


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def _initialize_distributed_if_requested(config: TrainingConfig, device: torch.device) -> bool:
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    if not config.ddp or world_size <= 1:
        return False
    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable in this PyTorch build.")
    if not dist.is_initialized():
        backend = config.ddp_backend or ("nccl" if device.type == "cuda" else "gloo")
        dist.init_process_group(backend=backend, init_method="env://")
    return dist.get_world_size() > 1


def _make_grad_scaler(device: torch.device, *, enabled: bool):
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    except (AttributeError, TypeError):  # PyTorch compatibility.
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _accumulate_metrics(totals: MutableMapping[str, float], losses: Mapping[str, Tensor]) -> None:
    for name, value in losses.items():
        totals[name] = totals.get(name, 0.0) + float(value.detach().float().cpu().item())


def _distributed_average(totals: Mapping[str, float], count: int, device: torch.device) -> Dict[str, float]:
    names = sorted(totals)
    if dist.is_available() and dist.is_initialized():
        gathered_names: List[List[str]] = [[] for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered_names, names)
        names = sorted({name for rank_names in gathered_names for name in rank_names})
    values = torch.tensor([totals.get(name, 0.0) for name in names] + [float(count)], device=device, dtype=torch.float64)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    denominator = max(1.0, float(values[-1].item()))
    return {name: float(values[index].item() / denominator) for index, name in enumerate(names)}


def _set_distributed_sampler_epoch(batches: Any, epoch: int) -> None:
    sampler = getattr(batches, "sampler", None)
    if sampler is not None and hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)


def _is_primary_process() -> bool:
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


__all__ = [
    "PenaltyHook",
    "SurrogateTrainer",
    "TrainingConfig",
    "TrainingState",
    "build_dataloader",
    "compute_training_loss",
    "constraint_penalty_hook",
    "move_batch_to_device",
    "seed_everything",
    "train_surrogate",
]
