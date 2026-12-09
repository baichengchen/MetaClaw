"""Mesh-aware multiphysics surrogate implemented with core PyTorch only.

The model consumes a concatenated variable-mesh batch.  Nodes from multiple
meshes are distinguished by ``batch_index`` and edges use global node indices.
This keeps the contract compatible with HDF5/Zarr loaders without requiring
``torch_geometric`` or a specific dataset implementation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn


DEFAULT_FIELD_DIMS: Dict[str, int] = {
    # Cartesian complex vector fields are represented as real xyz + imaginary xyz.
    "em_field": 6,
    "electric_field": 6,
    "temperature": 1,
    "displacement": 3,
    # Symmetric Cauchy stress: xx, yy, zz, xy, yz, xz.
    "stress": 6,
}


@dataclass(frozen=True)
class SurrogateConfig:
    """Serializable architecture and normalization configuration."""

    node_input_dim: int
    position_dim: int = 3
    edge_input_dim: int = 0
    hidden_dim: int = 128
    processor_layers: int = 6
    physics_vocab_size: int = 32
    coupling_vocab_size: int = 32
    physics_embedding_dim: int = 16
    coupling_embedding_dim: int = 16
    scalar_qoi_dim: int = 1
    dropout: float = 0.0
    field_dims: Mapping[str, int] = field(default_factory=lambda: dict(DEFAULT_FIELD_DIMS))
    input_mean: Optional[Sequence[float]] = None
    input_std: Optional[Sequence[float]] = None
    target_stats: Mapping[str, Mapping[str, Sequence[float]]] = field(default_factory=dict)
    log_variance_min: float = -12.0
    log_variance_max: float = 8.0

    def __post_init__(self) -> None:
        positive = {
            "position_dim": self.position_dim,
            "hidden_dim": self.hidden_dim,
            "processor_layers": self.processor_layers,
            "physics_vocab_size": self.physics_vocab_size,
            "coupling_vocab_size": self.coupling_vocab_size,
            "physics_embedding_dim": self.physics_embedding_dim,
            "coupling_embedding_dim": self.coupling_embedding_dim,
            "scalar_qoi_dim": self.scalar_qoi_dim,
        }
        if self.node_input_dim < 0 or self.edge_input_dim < 0:
            raise ValueError("Feature dimensions cannot be negative.")
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if not self.field_dims or any(int(size) <= 0 for size in self.field_dims.values()):
            raise ValueError("field_dims must contain positive output dimensions.")
        if self.log_variance_min >= self.log_variance_max:
            raise ValueError("log_variance_min must be less than log_variance_max.")
        if self.input_mean is not None and len(self.input_mean) != self.node_input_dim:
            raise ValueError("input_mean length must equal node_input_dim.")
        if self.input_std is not None and len(self.input_std) != self.node_input_dim:
            raise ValueError("input_std length must equal node_input_dim.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SurrogateConfig":
        return cls(**dict(value))


class AffineNormalizer(nn.Module):
    """Unit-aware affine normalization with checkpointed statistics."""

    def __init__(
        self,
        size: int,
        mean: Optional[Sequence[float]] = None,
        std: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        mean_tensor = torch.zeros(size, dtype=torch.float32) if mean is None else torch.as_tensor(mean, dtype=torch.float32)
        std_tensor = torch.ones(size, dtype=torch.float32) if std is None else torch.as_tensor(std, dtype=torch.float32)
        if mean_tensor.numel() != size or std_tensor.numel() != size:
            raise ValueError(f"Normalizer statistics must contain {size} values.")
        if not torch.isfinite(mean_tensor).all() or not torch.isfinite(std_tensor).all():
            raise ValueError("Normalizer statistics must be finite.")
        if torch.any(std_tensor <= 0):
            raise ValueError("Normalizer standard deviations must be positive.")
        self.offset: Tensor
        self.scale: Tensor
        self.register_buffer("offset", mean_tensor.reshape(size))
        self.register_buffer("scale", std_tensor.reshape(size))

    def normalize(self, value: Tensor) -> Tensor:
        self._validate(value)
        return (value - self.offset.to(value)) / self.scale.to(value)

    def denormalize(self, value: Tensor) -> Tensor:
        self._validate(value)
        return value * self.scale.to(value) + self.offset.to(value)

    def denormalize_distribution(self, mean: Tensor, log_variance: Tensor) -> Tuple[Tensor, Tensor]:
        self._validate(mean)
        self._validate(log_variance)
        scale = self.scale.to(mean)
        physical_mean = mean * scale + self.offset.to(mean)
        physical_log_variance = log_variance + 2.0 * torch.log(scale)
        return physical_mean, physical_log_variance

    def _validate(self, value: Tensor) -> None:
        if value.ndim == 0 or value.shape[-1] != self.offset.numel():
            raise ValueError(
                f"Expected final dimension {self.offset.numel()}, got shape {tuple(value.shape)}."
            )


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.net(value)


class MeshMessagePassingBlock(nn.Module):
    """Residual edge-message block with degree-normalized aggregation."""

    def __init__(
        self,
        hidden_dim: int,
        position_dim: int,
        edge_input_dim: int,
        physics_embedding_dim: int,
        coupling_embedding_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        message_dim = (
            2 * hidden_dim
            + position_dim
            + 1
            + edge_input_dim
            + coupling_embedding_dim
        )
        self.message = MLP(message_dim, hidden_dim, hidden_dim, dropout)
        self.update = MLP(
            2 * hidden_dim + physics_embedding_dim,
            2 * hidden_dim,
            hidden_dim,
            dropout,
        )
        self.message_norm = nn.LayerNorm(hidden_dim)
        self.update_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        node_state: Tensor,
        positions: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        physics_embedding: Tensor,
        coupling_embedding: Tensor,
    ) -> Tensor:
        if edge_index.shape[1] == 0:
            aggregate = torch.zeros_like(node_state)
        else:
            source, target = edge_index[0], edge_index[1]
            relative = positions[source] - positions[target]
            distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
            message_input = torch.cat(
                (
                    node_state[source],
                    node_state[target],
                    relative,
                    distance,
                    edge_features,
                    coupling_embedding,
                ),
                dim=-1,
            )
            # Accumulate in the node-state dtype. Under CUDA autocast the MLP
            # emits fp16 while LayerNorm keeps fp32; explicit promotion avoids
            # an index_add dtype mismatch and gives the scatter a stable
            # accumulation dtype.
            messages = self.message(message_input).to(node_state.dtype)
            aggregate = torch.zeros_like(node_state)
            aggregate.index_add_(0, target, messages)
            degree = torch.zeros((node_state.shape[0], 1), device=node_state.device, dtype=node_state.dtype)
            degree.index_add_(
                0,
                target,
                torch.ones((target.numel(), 1), device=node_state.device, dtype=node_state.dtype),
            )
            aggregate = aggregate / degree.clamp_min_(1.0)
        aggregate = self.message_norm(aggregate)
        update = self.update(torch.cat((node_state, aggregate, physics_embedding), dim=-1))
        return self.update_norm(node_state + update)


class HeteroscedasticHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        dropout: float,
        log_variance_min: float,
        log_variance_max: float,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.log_variance_min = log_variance_min
        self.log_variance_max = log_variance_max
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2 * output_dim),
        )

    def forward(self, value: Tensor) -> Tuple[Tensor, Tensor]:
        mean, raw_log_variance = self.network(value).split(self.output_dim, dim=-1)
        log_variance = raw_log_variance.clamp(self.log_variance_min, self.log_variance_max)
        return mean, log_variance


@dataclass(frozen=True)
class EncodedMesh:
    """Backbone output shared by the discriminative and generative models."""

    node_state: Tensor
    batch_index: Tensor
    graph_count: int


class MeshMultiphysicsSurrogate(nn.Module):
    """Shared mesh encoder with physics-specific probabilistic output heads."""

    def __init__(self, config: SurrogateConfig) -> None:
        super().__init__()
        self.config = config
        self.input_normalizer = AffineNormalizer(
            config.node_input_dim,
            config.input_mean,
            config.input_std,
        )
        self.physics_embedding = nn.Embedding(config.physics_vocab_size, config.physics_embedding_dim)
        self.coupling_embedding = nn.Embedding(config.coupling_vocab_size, config.coupling_embedding_dim)

        encoder_input_dim = config.node_input_dim + config.position_dim + config.physics_embedding_dim
        self.node_encoder = nn.Sequential(
            nn.Linear(encoder_input_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
        )
        self.processor = nn.ModuleList(
            MeshMessagePassingBlock(
                config.hidden_dim,
                config.position_dim,
                config.edge_input_dim,
                config.physics_embedding_dim,
                config.coupling_embedding_dim,
                config.dropout,
            )
            for _ in range(config.processor_layers)
        )

        self.field_heads = nn.ModuleDict(
            {
                name: HeteroscedasticHead(
                    config.hidden_dim,
                    int(output_dim),
                    config.hidden_dim,
                    config.dropout,
                    config.log_variance_min,
                    config.log_variance_max,
                )
                for name, output_dim in config.field_dims.items()
            }
        )
        self.scalar_head = HeteroscedasticHead(
            config.hidden_dim,
            config.scalar_qoi_dim,
            config.hidden_dim,
            config.dropout,
            config.log_variance_min,
            config.log_variance_max,
        )
        self.target_normalizers = nn.ModuleDict()
        for name, output_dim in {**dict(config.field_dims), "scalar_qoi": config.scalar_qoi_dim}.items():
            stats = dict(config.target_stats.get(name, {}))
            self.target_normalizers[name] = AffineNormalizer(
                int(output_dim),
                stats.get("mean"),
                stats.get("std"),
            )

    @property
    def model_config(self) -> Dict[str, Any]:
        return self.config.to_dict()

    def encode(
        self,
        batch: Mapping[str, Any],
        *,
        node_state_bias: Optional[Tensor] = None,
    ) -> EncodedMesh:
        """Run the shared mesh backbone and return post-processor node states.

        ``node_state_bias`` is added to the encoded node state before message
        passing.  The generative flow model uses it to inject noised-field and
        flow-time conditioning while reusing this exact backbone; passing
        ``None`` reproduces the discriminative encoding bit for bit.
        """

        positions = _required_tensor(batch, "node_positions")
        if positions.ndim != 2 or positions.shape[1] != self.config.position_dim:
            raise ValueError(
                f"node_positions must have shape [N, {self.config.position_dim}], got {tuple(positions.shape)}."
            )
        if not positions.is_floating_point():
            positions = positions.float()
        node_count = positions.shape[0]
        edge_index = _validated_edge_index(batch.get("edge_index"), node_count, positions.device)
        edge_count = edge_index.shape[1]

        node_features = _optional_feature_tensor(
            batch.get("node_features"),
            node_count,
            self.config.node_input_dim,
            positions,
            "node_features",
        )
        edge_features = _optional_feature_tensor(
            batch.get("edge_features"),
            edge_count,
            self.config.edge_input_dim,
            positions,
            "edge_features",
        )
        batch_index = _batch_index(batch, node_count, positions.device)
        graph_count = int(batch_index.max().item()) + 1 if node_count else int(batch.get("num_graphs", 0))

        physics_ids = _categorical_ids(
            batch.get("physics_ids", batch.get("physics_id")),
            node_count,
            graph_count,
            batch_index,
            self.config.physics_vocab_size,
            positions.device,
            "physics_ids",
        )
        coupling_ids = _categorical_ids(
            batch.get("coupling_ids", batch.get("coupling_id")),
            edge_count,
            graph_count,
            None,
            self.config.coupling_vocab_size,
            positions.device,
            "coupling_ids",
        )
        physics_embedding = self.physics_embedding(physics_ids).mean(dim=1)
        coupling_embedding = self.coupling_embedding(coupling_ids).mean(dim=1)

        normalized_features = self.input_normalizer.normalize(node_features)
        node_state = self.node_encoder(
            torch.cat((normalized_features, positions, physics_embedding), dim=-1)
        )
        if node_state_bias is not None:
            if node_state_bias.shape != node_state.shape:
                raise ValueError(
                    f"node_state_bias must have shape {tuple(node_state.shape)}, got {tuple(node_state_bias.shape)}."
                )
            node_state = node_state + node_state_bias.to(node_state.dtype)
        for block in self.processor:
            node_state = block(
                node_state,
                positions,
                edge_index,
                edge_features,
                physics_embedding,
                coupling_embedding,
            )
        return EncodedMesh(node_state=node_state, batch_index=batch_index, graph_count=graph_count)

    def forward(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        encoded = self.encode(batch)
        node_state = encoded.node_state
        batch_index = encoded.batch_index
        graph_count = encoded.graph_count

        graph_state = _scatter_mean(node_state, batch_index, graph_count)
        fields: Dict[str, Dict[str, Tensor]] = {}
        for name, head in self.field_heads.items():
            mean, log_variance = head(node_state)
            normalizer = self.target_normalizers[name]
            if not isinstance(normalizer, AffineNormalizer):  # pragma: no cover - construction invariant.
                raise TypeError(f"Unexpected normalizer type for {name!r}.")
            mean, log_variance = normalizer.denormalize_distribution(mean, log_variance)
            fields[name] = {
                "mean": mean,
                "log_variance": log_variance,
                "variance": log_variance.exp(),
            }

        scalar_mean, scalar_log_variance = self.scalar_head(graph_state)
        scalar_normalizer = self.target_normalizers["scalar_qoi"]
        if not isinstance(scalar_normalizer, AffineNormalizer):  # pragma: no cover - construction invariant.
            raise TypeError("Unexpected scalar normalizer type.")
        scalar_mean, scalar_log_variance = scalar_normalizer.denormalize_distribution(
            scalar_mean,
            scalar_log_variance,
        )
        return {
            "fields": fields,
            "scalars": {
                "mean": scalar_mean,
                "log_variance": scalar_log_variance,
                "variance": scalar_log_variance.exp(),
            },
            "node_embeddings": node_state,
            "graph_embeddings": graph_state,
            "batch_index": batch_index,
            "masks": _output_masks(batch),
        }

    @staticmethod
    def as_complex(field_mean: Tensor) -> Tensor:
        """Convert concatenated real/imaginary components into a complex tensor."""

        if field_mean.shape[-1] % 2:
            raise ValueError("A complex field requires an even final dimension.")
        component_count = field_mean.shape[-1] // 2
        return torch.complex(field_mean[..., :component_count], field_mean[..., component_count:])


def masked_heteroscedastic_nll(
    mean: Tensor,
    log_variance: Tensor,
    target: Tensor,
    mask: Optional[Tensor] = None,
) -> Tensor:
    """Gaussian NLL over finite, explicitly available target entries."""

    if mean.shape != target.shape or log_variance.shape != target.shape:
        raise ValueError(
            "Prediction mean, log_variance, and target must have identical shapes; "
            f"got {tuple(mean.shape)}, {tuple(log_variance.shape)}, {tuple(target.shape)}."
        )
    valid = torch.isfinite(mean) & torch.isfinite(log_variance) & torch.isfinite(target)
    if mask is not None:
        mask_tensor = torch.as_tensor(mask, device=mean.device)
        while mask_tensor.ndim < mean.ndim:
            mask_tensor = mask_tensor.unsqueeze(-1)
        try:
            mask_tensor = torch.broadcast_to(mask_tensor, mean.shape)
        except RuntimeError as exc:
            raise ValueError(f"Mask shape {tuple(mask.shape)} cannot broadcast to {tuple(mean.shape)}.") from exc
        valid = valid & mask_tensor.bool()
    count = valid.sum()
    if int(count.detach().item()) == 0:
        return mean.sum() * 0.0
    squared_error = (target - mean).square()
    loss = 0.5 * (log_variance + squared_error * torch.exp(-log_variance))
    return loss.masked_select(valid).mean()


def _required_tensor(batch: Mapping[str, Any], key: str) -> Tensor:
    value = batch.get(key)
    if not isinstance(value, Tensor):
        raise TypeError(f"Batch key {key!r} must be a torch.Tensor.")
    return value


def _validated_edge_index(value: Any, node_count: int, device: torch.device) -> Tensor:
    if value is None:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    edge_index = torch.as_tensor(value, dtype=torch.long, device=device)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}.")
    if edge_index.numel() and (int(edge_index.min()) < 0 or int(edge_index.max()) >= node_count):
        raise ValueError("edge_index contains an out-of-range node index.")
    return edge_index


def _optional_feature_tensor(
    value: Any,
    row_count: int,
    feature_dim: int,
    reference: Tensor,
    key: str,
) -> Tensor:
    if value is None:
        return torch.zeros((row_count, feature_dim), device=reference.device, dtype=reference.dtype)
    tensor = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    if tensor.ndim != 2 or tensor.shape != (row_count, feature_dim):
        raise ValueError(f"{key} must have shape [{row_count}, {feature_dim}], got {tuple(tensor.shape)}.")
    return tensor


def _batch_index(batch: Mapping[str, Any], node_count: int, device: torch.device) -> Tensor:
    value = batch.get("batch_index", batch.get("node_batch"))
    if value is None:
        return torch.zeros(node_count, dtype=torch.long, device=device)
    index = torch.as_tensor(value, dtype=torch.long, device=device)
    if index.shape != (node_count,):
        raise ValueError(f"batch_index must have shape [{node_count}], got {tuple(index.shape)}.")
    if index.numel() and int(index.min()) < 0:
        raise ValueError("batch_index cannot contain negative graph ids.")
    unique = torch.unique(index, sorted=True)
    if unique.numel() and not torch.equal(unique, torch.arange(unique.numel(), device=device)):
        raise ValueError("batch_index graph ids must be contiguous and start at zero.")
    return index


def _categorical_ids(
    value: Any,
    row_count: int,
    graph_count: int,
    row_to_graph: Optional[Tensor],
    vocab_size: int,
    device: torch.device,
    key: str,
) -> Tensor:
    if value is None:
        return torch.zeros((row_count, 1), dtype=torch.long, device=device)
    ids = torch.as_tensor(value, dtype=torch.long, device=device)
    if ids.ndim == 0:
        ids = ids.reshape(1, 1).expand(row_count, 1)
    elif ids.ndim == 1:
        ids = ids.unsqueeze(-1)
    elif ids.ndim != 2:
        raise ValueError(f"{key} must be scalar, [rows], or [rows, K], got {tuple(ids.shape)}.")
    if ids.shape[0] == graph_count and row_to_graph is not None and ids.shape[0] != row_count:
        ids = ids.index_select(0, row_to_graph)
    elif ids.shape[0] == 1 and row_count != 1:
        ids = ids.expand(row_count, ids.shape[1])
    elif ids.shape[0] != row_count:
        raise ValueError(f"{key} has {ids.shape[0]} rows; expected {row_count} or {graph_count} graph rows.")
    # Zero is the explicit unknown category. Invalid external ids do not index
    # arbitrary embeddings and remain distinguishable through OOD range checks.
    return torch.where((ids >= 0) & (ids < vocab_size), ids, torch.zeros_like(ids))


def _scatter_mean(values: Tensor, index: Tensor, group_count: int) -> Tensor:
    if group_count == 0:
        return values.new_empty((0, values.shape[-1]))
    result = values.new_zeros((group_count, values.shape[-1]))
    result.index_add_(0, index, values)
    counts = values.new_zeros((group_count, 1))
    counts.index_add_(0, index, values.new_ones((values.shape[0], 1)))
    return result / counts.clamp_min_(1.0)


def _output_masks(batch: Mapping[str, Any]) -> Dict[str, Tensor]:
    raw = batch.get("masks", batch.get("target_masks", {}))
    if not isinstance(raw, Mapping):
        return {}
    return {str(key): value for key, value in raw.items() if isinstance(value, Tensor)}


__all__ = [
    "DEFAULT_FIELD_DIMS",
    "AffineNormalizer",
    "EncodedMesh",
    "MeshMessagePassingBlock",
    "MeshMultiphysicsSurrogate",
    "MLP",
    "SurrogateConfig",
    "masked_heteroscedastic_nll",
]
