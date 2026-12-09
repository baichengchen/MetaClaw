"""Rectified-flow generative pre-training for the mesh multiphysics surrogate.

This is the RF analog of GenCeption's video-generative pre-training stage.  Rather
than learning a direct structure -> field map, the model first learns to *generate*
physically-valid steady-state fields on the mesh by denoising them under a
rectified-flow (flow-matching) objective, conditioned on the same physics/coupling
prompt the discriminative surrogate consumes.  The learned backbone (node encoder +
message-passing processor + prompt embeddings) is then transferred into a
feed-forward :class:`~distillation.model.MeshMultiphysicsSurrogate` for task
post-training -- the ``t = 0`` feed-forward collapse from the paper.

Design choices (locked for the first milestone):

* **Mesh/graph operator**, not a voxel grid: the flow reuses
  ``MeshMultiphysicsSurrogate`` verbatim so transferred weights line up key for key.
* **Frequency-domain steady state**: the flow runs over the per-node field vectors
  the surrogate already predicts.  There is no added temporal axis; the "denoising"
  is over field values, conditioned on geometry + prompt.

Everything is core PyTorch (no ``torch_geometric``), matching the rest of the
package.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from .checkpoints import CheckpointManager
from .model import (
    MLP,
    AffineNormalizer,
    MeshMultiphysicsSurrogate,
    SurrogateConfig,
    _batch_index,
    _required_tensor,
)
from .train import (
    _field_targets,
    _make_grad_scaler,
    _resolve_device,
    _target_masks,
    move_batch_to_device,
    seed_everything,
)


class SinusoidalTimeEmbedding(nn.Module):
    """Standard diffusion-style sinusoidal embedding of the flow time."""

    def __init__(self, dim: int, *, max_period: float = 10_000.0, time_scale: float = 1_000.0) -> None:
        super().__init__()
        if dim <= 0 or dim % 2:
            raise ValueError("Time embedding dimension must be positive and even.")
        if max_period <= 1.0 or time_scale <= 0.0:
            raise ValueError("max_period must exceed one and time_scale must be positive.")
        self.dim = dim
        self.max_period = float(max_period)
        self.time_scale = float(time_scale)

    def forward(self, time: Tensor) -> Tensor:
        time = time.reshape(-1).to(torch.float32) * self.time_scale
        half = self.dim // 2
        exponents = torch.arange(half, device=time.device, dtype=torch.float32) / float(half)
        frequencies = torch.exp(-math.log(self.max_period) * exponents)
        angles = time.unsqueeze(-1) * frequencies.unsqueeze(0)
        return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)


@dataclass(frozen=True)
class FlowMatchingConfig:
    """Serializable configuration for :class:`FieldFlowTrainer`."""

    epochs: int = 10
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    gradient_clip_norm: float = 1.0
    amp: bool = False
    device: str = "auto"
    deterministic: bool = True
    seed: int = 1337
    checkpoint_every_epochs: int = 1
    field_loss_weights: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.checkpoint_every_epochs < 1:
            raise ValueError("epochs and checkpoint interval must be positive.")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.gradient_clip_norm < 0:
            raise ValueError("Training rates and norms are invalid.")
        if any(float(value) < 0 for value in self.field_loss_weights.values()):
            raise ValueError("field_loss_weights cannot contain negative weights.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FieldFlowModel(nn.Module):
    """Rectified-flow velocity model that shares the surrogate backbone.

    The model wraps a real :class:`MeshMultiphysicsSurrogate` as ``self.surrogate``
    so its backbone parameters transfer to the discriminative model key for key.
    Flow-specific parameters (time embedding, noised-field encoder, velocity heads)
    are additive and are dropped by :meth:`transfer_backbone_to`.
    """

    _BACKBONE_PREFIXES: Tuple[str, ...] = (
        "input_normalizer.",
        "physics_embedding.",
        "coupling_embedding.",
        "node_encoder.",
        "processor.",
    )

    def __init__(
        self,
        config: SurrogateConfig,
        *,
        flow_fields: Optional[Sequence[str]] = None,
        time_embedding_dim: int = 64,
    ) -> None:
        super().__init__()
        self.config = config
        self.surrogate = MeshMultiphysicsSurrogate(config)

        fields = tuple(flow_fields) if flow_fields is not None else tuple(config.field_dims.keys())
        if not fields:
            raise ValueError("flow_fields must be non-empty.")
        unknown = [name for name in fields if name not in config.field_dims]
        if unknown:
            raise ValueError(f"flow_fields not present in config.field_dims: {unknown}.")
        self.flow_fields: Tuple[str, ...] = fields
        self.field_dims: Dict[str, int] = {name: int(config.field_dims[name]) for name in fields}

        self.flow_normalizers = nn.ModuleDict()
        for name in fields:
            stats = dict(config.target_stats.get(name, {}))
            self.flow_normalizers[name] = AffineNormalizer(
                self.field_dims[name], stats.get("mean"), stats.get("std")
            )

        self.total_flow_dim = sum(self.field_dims.values())
        self.flow_field_encoder = nn.Linear(self.total_flow_dim, config.hidden_dim)
        self.time_embedding = SinusoidalTimeEmbedding(time_embedding_dim)
        self.time_mlp = MLP(time_embedding_dim, config.hidden_dim, config.hidden_dim, config.dropout)
        self.velocity_heads = nn.ModuleDict(
            {
                name: MLP(config.hidden_dim, config.hidden_dim, self.field_dims[name], config.dropout)
                for name in fields
            }
        )

    @property
    def model_config(self) -> Dict[str, Any]:
        return {
            "surrogate": self.config.to_dict(),
            "flow_fields": list(self.flow_fields),
            "time_embedding_dim": self.time_embedding.dim,
        }

    def _graph_context(self, batch: Mapping[str, Any]) -> Tuple[Tensor, int, Tensor, int]:
        positions = _required_tensor(batch, "node_positions")
        node_count = positions.shape[0]
        batch_index = _batch_index(batch, node_count, positions.device)
        graph_count = int(batch_index.max().item()) + 1 if node_count else int(batch.get("num_graphs", 0))
        return positions, node_count, batch_index, graph_count

    def forward(
        self,
        batch: Mapping[str, Any],
        noised_fields: Mapping[str, Tensor],
        flow_time: Any,
    ) -> Dict[str, Tensor]:
        """Predict the rectified-flow velocity for every flow field.

        ``noised_fields`` maps each flow field to its per-node interpolated state
        ``x_t`` (in normalized flow space).  ``flow_time`` holds one time value per
        graph (a scalar is broadcast to every graph).
        """

        positions, node_count, batch_index, graph_count = self._graph_context(batch)
        parts: List[Tensor] = []
        for name in self.flow_fields:
            value = noised_fields.get(name)
            dim = self.field_dims[name]
            if value is None:
                value = positions.new_zeros((node_count, dim))
            elif tuple(value.shape) != (node_count, dim):
                raise ValueError(
                    f"noised field {name!r} must have shape {(node_count, dim)}, got {tuple(value.shape)}."
                )
            parts.append(value.to(positions.dtype))
        field_bias = self.flow_field_encoder(torch.cat(parts, dim=-1))

        time = torch.as_tensor(flow_time, device=positions.device, dtype=torch.float32).reshape(-1)
        if time.numel() == 1 and graph_count > 1:
            time = time.expand(graph_count)
        if time.numel() != graph_count:
            raise ValueError(f"flow_time must have {graph_count} entries, got {time.numel()}.")
        time_embedding = self.time_mlp(self.time_embedding(time))
        if node_count:
            time_bias = time_embedding.index_select(0, batch_index)
        else:
            time_bias = time_embedding.new_zeros((0, time_embedding.shape[-1]))

        encoded = self.surrogate.encode(batch, node_state_bias=(field_bias + time_bias))
        return {name: head(encoded.node_state) for name, head in self.velocity_heads.items()}

    def flow_matching_loss(
        self,
        batch: Mapping[str, Any],
        *,
        generator: Optional[torch.Generator] = None,
        field_loss_weights: Optional[Mapping[str, float]] = None,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Sample a flow time, interpolate, and score predicted vs. true velocity.

        Convention: ``x_t = (1 - t) * x_clean + t * x_noise`` with ``t`` per graph,
        so ``t = 0`` is the clean field (the feed-forward endpoint) and the constant
        target velocity is ``x_noise - x_clean``.
        """

        weights = dict(field_loss_weights or {})
        positions, node_count, batch_index, graph_count = self._graph_context(batch)
        if graph_count == 0:
            raise ValueError("Flow matching requires at least one graph.")
        device = positions.device

        targets = _field_targets(batch)
        masks = _target_masks(batch)

        time_graph = torch.rand((graph_count, 1), device=device, generator=generator)
        if node_count:
            time_nodes = time_graph.index_select(0, batch_index)
        else:
            time_nodes = time_graph.new_zeros((0, 1))

        noised: Dict[str, Tensor] = {}
        velocity_targets: Dict[str, Tensor] = {}
        supervised_masks: Dict[str, Any] = {}
        for name in self.flow_fields:
            dim = self.field_dims[name]
            target_value = targets.get(name)
            if target_value is None:
                noised[name] = positions.new_zeros((node_count, dim))
                continue
            clean = _as_field_tensor(target_value, node_count, dim, device, name)
            clean_norm = self.flow_normalizers[name].normalize(clean)
            noise = torch.randn(clean_norm.shape, device=device, generator=generator)
            noised[name] = (1.0 - time_nodes) * clean_norm + time_nodes * noise
            velocity_targets[name] = noise - clean_norm
            supervised_masks[name] = masks.get(name)

        if not velocity_targets:
            raise ValueError("Batch contains no flow-field targets matching the model.")

        predictions = self.forward(batch, noised, time_graph.squeeze(-1))

        losses: Dict[str, Tensor] = {}
        total = positions.new_zeros(())
        for name, target in velocity_targets.items():
            term = _masked_mse(predictions[name], target, supervised_masks.get(name))
            losses[f"flow/{name}"] = term
            total = total + term * float(weights.get(name, 1.0))
        losses["total"] = total
        return total, losses

    def transfer_backbone_to(
        self, target: MeshMultiphysicsSurrogate, *, include_heads: bool = False
    ) -> List[str]:
        """Copy the shared backbone into a discriminative surrogate for post-training.

        Returns the list of copied parameter/buffer keys.  With ``include_heads`` the
        entire surrogate state (including the untrained heads carried alongside the
        backbone) is copied instead.
        """

        if not isinstance(target, MeshMultiphysicsSurrogate):
            raise TypeError("transfer target must be a MeshMultiphysicsSurrogate.")
        source = self.surrogate.state_dict()
        if include_heads:
            target.load_state_dict(source)
            return list(source.keys())
        destination = target.state_dict()
        copied: List[str] = []
        for key in destination:
            if not key.startswith(self._BACKBONE_PREFIXES):
                continue
            if key in source and source[key].shape == destination[key].shape:
                destination[key] = source[key].clone()
                copied.append(key)
        target.load_state_dict(destination)
        return copied

    def build_surrogate(self) -> MeshMultiphysicsSurrogate:
        """Return a fresh discriminative surrogate seeded with the flow backbone."""

        surrogate = MeshMultiphysicsSurrogate(self.config)
        self.transfer_backbone_to(surrogate)
        return surrogate


class FieldFlowTrainer:
    """Compact CPU/CUDA/AMP trainer for the rectified-flow pre-training stage."""

    def __init__(
        self,
        model: FieldFlowModel,
        config: Optional[FlowMatchingConfig] = None,
        *,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
    ) -> None:
        self.config = config or FlowMatchingConfig()
        seed_everything(self.config.seed, deterministic=self.config.deterministic)
        self.device = _resolve_device(self.config.device)
        self.model = model.to(self.device)
        self.optimizer = optimizer or torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.scheduler = scheduler
        self.checkpoint_manager = checkpoint_manager
        self.amp_enabled = bool(self.config.amp and self.device.type in {"cuda", "cpu"})
        self.scaler = _make_grad_scaler(self.device, enabled=self.amp_enabled and self.device.type == "cuda")
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.config.seed)
        self.state: Dict[str, Any] = {
            "epoch": 0,
            "global_step": 0,
            "best_validation_loss": float("inf"),
            "last_checkpoint": None,
        }

    def train_epoch(self, batches: Iterable[Mapping[str, Any]]) -> Dict[str, float]:
        self.model.train()
        totals: Dict[str, float] = {}
        batch_count = 0
        for batch in batches:
            moved = move_batch_to_device(batch, self.device)
            self.optimizer.zero_grad(set_to_none=True)
            with self._autocast():
                total_loss, losses = self.model.flow_matching_loss(
                    moved,
                    generator=self.generator,
                    field_loss_weights=self.config.field_loss_weights,
                )
                if not torch.isfinite(total_loss):
                    raise FloatingPointError("Flow-matching loss became non-finite.")
            self._backward(total_loss)
            self._optimizer_step()
            _accumulate(totals, losses)
            batch_count += 1
        if batch_count == 0:
            raise ValueError("Flow training iterable produced no batches.")
        if self.scheduler is not None:
            self.scheduler.step()
        return {name: value / batch_count for name, value in totals.items()}

    @torch.no_grad()
    def evaluate(self, batches: Iterable[Mapping[str, Any]]) -> Dict[str, float]:
        self.model.eval()
        totals: Dict[str, float] = {}
        batch_count = 0
        for batch in batches:
            moved = move_batch_to_device(batch, self.device)
            with self._autocast():
                _, losses = self.model.flow_matching_loss(
                    moved,
                    generator=self.generator,
                    field_loss_weights=self.config.field_loss_weights,
                )
            _accumulate(totals, losses)
            batch_count += 1
        if batch_count == 0:
            raise ValueError("Flow validation iterable produced no batches.")
        return {name: value / batch_count for name, value in totals.items()}

    def fit(
        self,
        train_batches: Iterable[Mapping[str, Any]],
        validation_batches: Optional[Iterable[Mapping[str, Any]]] = None,
        *,
        checkpoint_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        history: List[Dict[str, Any]] = []
        for epoch in range(self.state["epoch"] + 1, self.config.epochs + 1):
            train_metrics = self.train_epoch(train_batches)
            validation_metrics = self.evaluate(validation_batches) if validation_batches is not None else {}
            validation_loss = validation_metrics.get("total", train_metrics["total"])
            is_best = validation_loss < self.state["best_validation_loss"]
            if is_best:
                self.state["best_validation_loss"] = validation_loss
            self.state["epoch"] = epoch
            record: Dict[str, Any] = {
                "epoch": epoch,
                "global_step": self.state["global_step"],
                "train": train_metrics,
                "validation": validation_metrics,
                "is_best": is_best,
            }
            if self.checkpoint_manager and epoch % self.config.checkpoint_every_epochs == 0:
                metadata = dict(checkpoint_metadata or {})
                metadata["best_validation_loss"] = self.state["best_validation_loss"]
                metadata["stage"] = "flow_pretraining"
                checkpoint = self.checkpoint_manager.save(
                    self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self.scaler,
                    epoch=epoch,
                    global_step=self.state["global_step"],
                    config={"flow": self.config.to_dict(), "model": self.model.model_config},
                    metrics={"train_loss": train_metrics["total"], "validation_loss": validation_loss},
                    metadata=metadata,
                    is_best=is_best,
                )
                self.state["last_checkpoint"] = str(checkpoint)
                record["checkpoint"] = str(checkpoint)
            history.append(record)
        return {"history": history, "state": dict(self.state)}

    def _autocast(self):
        if not self.amp_enabled:
            return _nullcontext()
        dtype = torch.float16 if self.device.type == "cuda" else torch.bfloat16
        return torch.autocast(device_type=self.device.type, dtype=dtype, enabled=True)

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
        self.state["global_step"] += 1


def pretrain_field_flow(
    model: FieldFlowModel,
    train_batches: Iterable[Mapping[str, Any]],
    validation_batches: Optional[Iterable[Mapping[str, Any]]] = None,
    *,
    config: Optional[FlowMatchingConfig] = None,
    checkpoint_manager: Optional[CheckpointManager] = None,
) -> Dict[str, Any]:
    """Convenience wrapper that runs one flow pre-training schedule."""

    trainer = FieldFlowTrainer(model, config, checkpoint_manager=checkpoint_manager)
    return trainer.fit(train_batches, validation_batches)


def _as_field_tensor(value: Any, node_count: int, dim: int, device: torch.device, name: str) -> Tensor:
    if isinstance(value, Mapping):
        for key in ("value", "target", "mean"):
            if key in value:
                value = value[key]
                break
    tensor = torch.as_tensor(value, device=device, dtype=torch.float32)
    if tuple(tensor.shape) != (node_count, dim):
        raise ValueError(
            f"flow-field target {name!r} must have shape {(node_count, dim)}, got {tuple(tensor.shape)}."
        )
    return tensor


def _masked_mse(prediction: Tensor, target: Tensor, mask: Any) -> Tensor:
    valid = torch.isfinite(prediction) & torch.isfinite(target)
    if mask is not None:
        mask_tensor = torch.as_tensor(mask, device=prediction.device)
        while mask_tensor.ndim < prediction.ndim:
            mask_tensor = mask_tensor.unsqueeze(-1)
        mask_tensor = torch.broadcast_to(mask_tensor, prediction.shape).bool()
        valid = valid & mask_tensor
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    return (prediction - target).square().masked_select(valid).mean()


def _accumulate(totals: Dict[str, float], losses: Mapping[str, Tensor]) -> None:
    for name, value in losses.items():
        totals[name] = totals.get(name, 0.0) + float(value.detach().float().cpu().item())


def _nullcontext():
    from contextlib import nullcontext

    return nullcontext()


__all__ = [
    "FieldFlowModel",
    "FieldFlowTrainer",
    "FlowMatchingConfig",
    "SinusoidalTimeEmbedding",
    "pretrain_field_flow",
]
