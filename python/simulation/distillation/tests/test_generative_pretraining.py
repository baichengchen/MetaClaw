from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

SIMULATION_ROOT = Path(__file__).resolve().parents[2]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

# Mirror the sibling model tests: bind a lightweight ``distillation`` package so
# these focused modules import without the concurrently developed dataset exports.
DISTILLATION_ROOT = Path(__file__).resolve().parents[1]
if "distillation" not in sys.modules:
    distillation_package = types.ModuleType("distillation")
    distillation_package.__path__ = [str(DISTILLATION_ROOT)]  # type: ignore[attr-defined]
    sys.modules["distillation"] = distillation_package

from distillation.flow import (
    FieldFlowModel,
    FieldFlowTrainer,
    FlowMatchingConfig,
    SinusoidalTimeEmbedding,
    pretrain_field_flow,
)
from distillation.model import MeshMultiphysicsSurrogate, SurrogateConfig

_BACKBONE_PREFIXES = (
    "input_normalizer.",
    "physics_embedding.",
    "coupling_embedding.",
    "node_encoder.",
    "processor.",
)


def _config() -> SurrogateConfig:
    return SurrogateConfig(
        node_input_dim=4,
        edge_input_dim=2,
        hidden_dim=24,
        processor_layers=2,
        physics_vocab_size=8,
        coupling_vocab_size=8,
        physics_embedding_dim=6,
        coupling_embedding_dim=5,
        scalar_qoi_dim=2,
        input_mean=[0.0, 0.0, 0.0, 0.0],
        input_std=[1.0, 2.0, 1.0, 0.5],
        target_stats={
            "temperature": {"mean": [300.0], "std": [25.0]},
            "scalar_qoi": {"mean": [0.0, 1.0], "std": [1.0, 2.0]},
        },
    )


def _batch() -> dict:
    # A triangle and a quadrilateral concatenated into one variable-mesh batch,
    # matching the layout ``sample_to_mesh_batch``/``collate_mesh_batches`` emit.
    positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    undirected_edges = [
        (0, 1), (1, 2), (2, 0),
        (3, 4), (4, 5), (5, 6), (6, 3), (3, 5),
    ]
    directed = undirected_edges + [(target, source) for source, target in undirected_edges]
    edge_index = torch.tensor(directed, dtype=torch.long).T.contiguous()
    node_features = torch.stack(
        (positions[:, 0], positions[:, 1], positions[:, 2], positions.sum(dim=1)), dim=1
    )
    edge_features = torch.stack(
        (
            torch.linspace(0.1, 1.0, edge_index.shape[1]),
            torch.ones(edge_index.shape[1]),
        ),
        dim=1,
    )
    em_field = torch.cat((positions, -positions), dim=1)
    electric_field = 0.5 * em_field
    temperature = 295.0 + 2.0 * positions.sum(dim=1, keepdim=True)
    displacement = 0.01 * positions
    stress = torch.stack(
        (
            positions[:, 0], positions[:, 1], positions[:, 2],
            positions[:, 0] + positions[:, 1],
            positions[:, 1] + positions[:, 2],
            positions[:, 0] + positions[:, 2],
        ),
        dim=1,
    )
    return {
        "node_positions": positions,
        "node_features": node_features,
        "edge_index": edge_index,
        "edge_features": edge_features,
        "batch_index": torch.tensor([0, 0, 0, 1, 1, 1, 1]),
        "physics_ids": torch.tensor([[1, 2], [2, 3]]),
        "coupling_ids": torch.arange(edge_index.shape[1]) % 4,
        "num_graphs": 2,
        "targets": {
            "fields": {
                "em_field": em_field,
                "electric_field": electric_field,
                "temperature": temperature,
                "displacement": displacement,
                "stress": stress,
            },
            "scalar_qoi": torch.tensor([[0.25, 1.5], [0.75, 2.5]]),
        },
        "masks": {
            "em_field": torch.tensor([[1], [1], [0], [1], [1], [1], [1]], dtype=torch.bool),
            "electric_field": torch.ones((7, 1), dtype=torch.bool),
            "temperature": torch.ones((7, 1), dtype=torch.bool),
            "displacement": torch.ones((7, 1), dtype=torch.bool),
            "stress": torch.ones((7, 1), dtype=torch.bool),
            "scalar_qoi": torch.ones((2, 1), dtype=torch.bool),
        },
    }


def test_encode_matches_forward_after_refactor() -> None:
    torch.manual_seed(3)
    model = MeshMultiphysicsSurrogate(_config()).eval()
    batch = _batch()
    with torch.no_grad():
        forward_state = model(batch)["node_embeddings"]
        encoded = model.encode(batch)
    assert torch.equal(encoded.node_state, forward_state)
    assert encoded.graph_count == 2
    assert encoded.batch_index.tolist() == [0, 0, 0, 1, 1, 1, 1]


def test_node_state_bias_shifts_encoding() -> None:
    torch.manual_seed(5)
    model = MeshMultiphysicsSurrogate(_config()).eval()
    batch = _batch()
    with torch.no_grad():
        base = model.encode(batch).node_state
        bias = torch.ones_like(base)
        shifted = model.encode(batch, node_state_bias=bias).node_state
    assert not torch.allclose(base, shifted)
    with pytest.raises(ValueError, match="node_state_bias"):
        model.encode(batch, node_state_bias=torch.ones((base.shape[0], base.shape[1] + 1)))


def test_sinusoidal_time_embedding_shape_and_validation() -> None:
    embedding = SinusoidalTimeEmbedding(16)
    out = embedding(torch.tensor([0.0, 0.5, 1.0]))
    assert out.shape == (3, 16)
    assert torch.isfinite(out).all()
    with pytest.raises(ValueError):
        SinusoidalTimeEmbedding(15)


def test_flow_loss_shapes_and_backward() -> None:
    torch.manual_seed(7)
    model = FieldFlowModel(_config(), time_embedding_dim=16)
    generator = torch.Generator().manual_seed(0)
    total, losses = model.flow_matching_loss(_batch(), generator=generator)

    assert total.ndim == 0 and torch.isfinite(total)
    for name in model.flow_fields:
        assert f"flow/{name}" in losses
        assert torch.isfinite(losses[f"flow/{name}"])
    total.backward()

    graded = {name for name, param in model.named_parameters() if param.grad is not None}
    assert any(name.startswith("surrogate.node_encoder") for name in graded)
    assert any(name.startswith("surrogate.processor") for name in graded)
    assert any(name.startswith("velocity_heads") for name in graded)
    assert any(name.startswith("flow_field_encoder") for name in graded)
    assert any(name.startswith("time_mlp") for name in graded)


def test_missing_flow_field_target_is_skipped_but_dims_preserved() -> None:
    torch.manual_seed(9)
    model = FieldFlowModel(_config(), time_embedding_dim=16)
    batch = _batch()
    del batch["targets"]["fields"]["stress"]  # drop one field entirely
    generator = torch.Generator().manual_seed(1)
    total, losses = model.flow_matching_loss(batch, generator=generator)
    assert torch.isfinite(total)
    # The dropped field contributes no loss term but the encoder input width holds.
    assert "flow/stress" not in losses
    assert "flow/temperature" in losses
    assert model.total_flow_dim == sum(model.field_dims.values())


def test_flow_pretraining_reduces_loss_on_single_batch() -> None:
    torch.manual_seed(11)
    model = FieldFlowModel(_config(), time_embedding_dim=16)
    batch = _batch()
    result = pretrain_field_flow(
        model,
        [batch],
        config=FlowMatchingConfig(
            epochs=150,
            learning_rate=3e-3,
            amp=False,
            device="cpu",
            deterministic=True,
        ),
    )
    history = result["history"]
    assert len(history) == 150
    # The flow objective is stochastic (fresh time + noise every step), so we
    # assert a clear downward trend rather than convergence to a fixed target.
    early = sum(record["train"]["total"] for record in history[:10]) / 10.0
    late = sum(record["train"]["total"] for record in history[-10:]) / 10.0
    assert late < 0.6 * early, f"flow loss did not converge: early={early}, late={late}"
    assert all(record["train"]["total"] == record["train"]["total"] for record in history)  # not NaN


def test_backbone_transfers_to_discriminative_surrogate() -> None:
    torch.manual_seed(13)
    model = FieldFlowModel(_config(), time_embedding_dim=16)
    # Perturb the shared backbone so a naive all-zeros comparison cannot pass.
    with torch.no_grad():
        for name, param in model.surrogate.named_parameters():
            if name.startswith(_BACKBONE_PREFIXES):
                param.add_(0.1)

    target = MeshMultiphysicsSurrogate(_config())
    head_snapshot = {
        name: param.detach().clone()
        for name, param in target.named_parameters()
        if name.startswith("field_heads.")
    }
    assert head_snapshot, "expected field-head parameters to snapshot"

    copied = model.transfer_backbone_to(target)
    assert copied, "expected backbone keys to be copied"
    assert all(key.startswith(_BACKBONE_PREFIXES) for key in copied)

    source_state = model.surrogate.state_dict()
    target_state = target.state_dict()
    for key in copied:
        assert torch.equal(target_state[key], source_state[key])

    # Heads must be untouched by a backbone-only transfer.
    for name, param in target.named_parameters():
        if name.startswith("field_heads."):
            assert torch.equal(param.detach(), head_snapshot[name])

    # And the seeded surrogate must still run and produce the documented shapes.
    output = target(_batch())
    assert output["fields"]["em_field"]["mean"].shape == (7, 6)
    assert output["scalars"]["mean"].shape == (2, 2)


def test_build_surrogate_matches_transfer() -> None:
    torch.manual_seed(17)
    model = FieldFlowModel(_config(), time_embedding_dim=16)
    built = model.build_surrogate()
    built_state = built.state_dict()
    source_state = model.surrogate.state_dict()
    for key in built_state:
        if key.startswith(_BACKBONE_PREFIXES):
            assert torch.equal(built_state[key], source_state[key])
