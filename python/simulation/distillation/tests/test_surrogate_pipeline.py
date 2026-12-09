from __future__ import annotations

import copy
import math
import sys
import types
from pathlib import Path

import pytest
import torch

SIMULATION_ROOT = Path(__file__).resolve().parents[2]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

# Keep these focused model tests independent of concurrently developed dataset
# package exports. The synthetic package path still exercises normal relative
# imports among the Agent C modules.
DISTILLATION_ROOT = Path(__file__).resolve().parents[1]
if "distillation" not in sys.modules:
    distillation_package = types.ModuleType("distillation")
    distillation_package.__path__ = [str(DISTILLATION_ROOT)]  # type: ignore[attr-defined]
    sys.modules["distillation"] = distillation_package

from distillation.checkpoints import CheckpointManager, ModelRegistry
from distillation.evaluate import (
    SurrogateEvaluator,
    SurrogateInferenceEngine,
    _standardized_uncertainty_tree,
)
from distillation.model import MeshMultiphysicsSurrogate, SurrogateConfig
from distillation.train import SurrogateTrainer, TrainingConfig, compute_training_loss
from distillation.uncertainty import ConformalCalibrator, EnsemblePredictor, OODDetector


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
    # A triangle and a quadrilateral concatenated into one variable-mesh batch.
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
        # Graph-level ids exercise expansion to variable node counts.
        "physics_ids": torch.tensor([[1, 2], [2, 3]]),
        "coupling_ids": torch.arange(edge_index.shape[1]) % 4,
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
        "physics_constraints": {
            "boundary": [
                {
                    "head": "temperature",
                    "indices": [0],
                    "values": temperature[:1],
                    "mask": torch.ones((1, 1), dtype=torch.bool),
                    "valid": True,
                    "units_consistent": True,
                },
                # Missing validity proof: must not contribute a penalty.
                {
                    "head": "temperature",
                    "indices": [1],
                    "values": temperature[1:2],
                    "mask": torch.ones((1, 1), dtype=torch.bool),
                    "valid": False,
                    "units_consistent": True,
                },
            ]
        },
        "ood_input_features": torch.tensor([[0.2, 0.4], [0.7, 0.8]]),
        "template_id": "joule_heating",
        "topology_signature": "two_mesh_families",
    }


def test_variable_mesh_forward_backward_and_masked_physics_loss() -> None:
    torch.manual_seed(7)
    model = MeshMultiphysicsSurrogate(_config())
    batch = _batch()
    output = model(batch)

    assert output["fields"]["em_field"]["mean"].shape == (7, 6)
    assert output["fields"]["temperature"]["mean"].shape == (7, 1)
    assert output["fields"]["displacement"]["mean"].shape == (7, 3)
    assert output["fields"]["stress"]["mean"].shape == (7, 6)
    assert output["scalars"]["mean"].shape == (2, 2)
    assert output["graph_embeddings"].shape == (2, 24)
    assert torch.all(output["fields"]["temperature"]["variance"] > 0)
    assert model.as_complex(output["fields"]["em_field"]["mean"]).shape == (7, 3)

    total, losses = compute_training_loss(
        output,
        batch,
        physical_weights={"boundary_0": 0.1, "boundary_1": 100.0},
    )
    assert "physics/boundary_0" in losses
    assert "physics/boundary_1" not in losses
    assert torch.isfinite(total)
    total.backward()
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_ood_uncertainty_is_dimensionless_across_physical_units() -> None:
    config_value = _config().to_dict()
    config_value["target_stats"] = {
        **config_value["target_stats"],
        "stress": {"mean": [0.0] * 6, "std": [1.0e6] * 6},
    }
    model = MeshMultiphysicsSurrogate(SurrogateConfig.from_dict(config_value))
    standardized = _standardized_uncertainty_tree(
        {
            "fields": {
                "temperature": {"standard_deviation": torch.tensor([[25.0]])},
                "stress": {
                    "standard_deviation": torch.full((1, 6), 2.0e6)
                },
            },
            "scalars": {"standard_deviation": torch.tensor([[1.0, 2.0]])},
        },
        model,
    )

    assert standardized["basis"] == "checkpointed_target_standard_deviation"
    assert standardized["fields"]["temperature"].item() == pytest.approx(1.0)
    assert standardized["fields"]["stress"].max().item() == pytest.approx(2.0)
    torch.testing.assert_close(
        standardized["scalars"],
        torch.tensor([[1.0, 1.0]]),
    )


def test_ensemble_conformal_and_ood_signals_are_defensible() -> None:
    torch.manual_seed(11)
    first = MeshMultiphysicsSurrogate(_config())
    second = copy.deepcopy(first)
    with torch.no_grad():
        next(second.parameters()).add_(0.05)
    batch = _batch()
    result = EnsemblePredictor([first, second]).predict(batch)

    temperature_uncertainty = result["uncertainty"]["fields"]["temperature"]
    assert torch.all(temperature_uncertainty["total"] >= temperature_uncertainty["aleatoric"])
    assert float(temperature_uncertainty["epistemic"].max()) > 0.0

    predictions = {"temperature": torch.tensor([[1.0], [2.0], [3.0], [4.0]])}
    targets = {"temperature": torch.tensor([[1.1], [1.8], [3.2], [4.4]])}
    standard_deviations = {"temperature": torch.full((4, 1), 0.2)}
    calibrator = ConformalCalibrator(alpha=0.25, normalized=True).fit(
        predictions,
        targets,
        standard_deviations,
        {"temperature": torch.ones((4, 1), dtype=torch.bool)},
    )
    interval = calibrator.interval("temperature", predictions["temperature"], standard_deviations["temperature"])
    assert torch.all(interval["upper"] >= interval["lower"])
    assert calibrator.sample_counts["temperature"] == [4]

    detector = OODDetector(
        uncertainty_threshold=2.0,
        latent_distance_threshold=6.0,
        physical_residual_thresholds={"energy": 0.1},
    ).fit(
        input_features=torch.tensor([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]], dtype=torch.float64),
        latent_embeddings=torch.tensor([[0.0, 0.0], [0.2, -0.1], [-0.1, 0.2]], dtype=torch.float64),
        template_ids=["joule_heating"],
        topology_signatures=["two_mesh_families"],
    )
    in_domain = detector.detect(
        input_features=torch.tensor([[0.4, 0.6]], dtype=torch.float64),
        latent_embeddings=torch.tensor([[0.05, 0.05]], dtype=torch.float64),
        uncertainty=torch.tensor([0.2]),
        template_id="joule_heating",
        topology_signature="two_mesh_families",
        physical_residuals={"energy": torch.tensor([0.02])},
    )
    assert not in_domain.is_ood
    outside = detector.detect(
        input_features=torch.tensor([[2.0, 0.5]], dtype=torch.float64),
        latent_embeddings=torch.tensor([[3.0, 3.0]], dtype=torch.float64),
        uncertainty=torch.tensor([3.0]),
        template_id="unknown_template",
        topology_signature="unknown_topology",
        physical_residuals={"energy": torch.tensor([0.5])},
    )
    assert outside.is_ood
    assert outside.recommended_escalation == "comsol"
    assert "input_range_violation" in outside.reasons
    assert "coupling_template_mismatch" in outside.reasons

    restored = OODDetector()
    restored.load_state_dict(detector.state_dict())
    assert restored.known_template_ids == {"joule_heating"}


def test_atomic_checkpoint_registry_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(19)
    model = MeshMultiphysicsSurrogate(_config())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    output = model(_batch())
    output["fields"]["temperature"]["mean"].square().mean().backward()
    optimizer.step()

    manager = CheckpointManager(tmp_path, "smoke", keep_last=2)
    expected = {name: value.detach().clone() for name, value in model.state_dict().items()}
    checkpoint = manager.save(
        model,
        optimizer=optimizer,
        epoch=1,
        global_step=3,
        metrics={"validation_loss": 0.5},
        metadata={"dataset_version": "synthetic-v1"},
        is_best=True,
    )
    assert checkpoint.is_file()
    assert not list(checkpoint.parent.glob("*.tmp"))

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10.0)
    resumed = manager.load(model, "latest", optimizer=optimizer, restore_rng=False)
    assert resumed.epoch == 1
    assert resumed.global_step == 3
    assert resumed.metadata["dataset_version"] == "synthetic-v1"
    for name, value in model.state_dict().items():
        assert torch.equal(value, expected[name])

    record = ModelRegistry(tmp_path).resolve("smoke", "latest")
    assert record["sha256"]
    assert record["is_best"] is True
    with checkpoint.open("ab") as handle:
        handle.write(b"corruption-probe")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        ModelRegistry(tmp_path).resolve("smoke", "latest")


def test_smoke_training_checkpoint_resume_evaluation_and_inference(tmp_path: Path) -> None:
    batch = _batch()
    manager = CheckpointManager(tmp_path, "training-smoke", keep_last=2)
    first = MeshMultiphysicsSurrogate(_config())
    trainer = SurrogateTrainer(
        first,
        TrainingConfig(
            epochs=1,
            learning_rate=1e-3,
            amp=False,
            device="cpu",
            deterministic=True,
            physical_penalty_weights={"boundary_0": 0.01},
        ),
        checkpoint_manager=manager,
    )
    fit = trainer.fit([batch], [batch], checkpoint_metadata={"smoke": True})
    assert fit["state"]["global_step"] == 1
    assert Path(fit["state"]["last_checkpoint"]).is_file()

    resumed_model = MeshMultiphysicsSurrogate(_config())
    resumed_trainer = SurrogateTrainer(
        resumed_model,
        TrainingConfig(epochs=2, learning_rate=1e-3, amp=False, device="cpu", deterministic=True),
        checkpoint_manager=manager,
    )
    resumed_fit = resumed_trainer.fit([batch], [batch], resume_from="latest")
    assert resumed_fit["state"]["epoch"] == 2
    assert resumed_fit["state"]["global_step"] == 2

    with torch.no_grad():
        graph_embeddings = resumed_model(batch)["graph_embeddings"]
    detector = OODDetector(
        uncertainty_threshold=1e6,
        latent_distance_threshold=1e6,
    ).fit(
        input_features=batch["ood_input_features"],
        latent_embeddings=graph_embeddings,
        template_ids=["joule_heating"],
        topology_signatures=["two_mesh_families"],
    )
    engine = SurrogateInferenceEngine(
        resumed_model,
        ood_detector=detector,
        model_version="mesh-mp-v1",
        checkpoint_version="step-2",
        device="cpu",
    )
    evaluator = SurrogateEvaluator(engine)
    calibrator = evaluator.fit_calibrator([batch, batch])
    assert calibrator.is_fitted
    inference = engine.predict(batch)
    assert inference["model_version"] == "mesh-mp-v1"
    assert inference["checkpoint_version"] == "step-2"
    assert inference["recommended_escalation"] == "none"
    assert inference["uncertainty"]["conformal_intervals"]["fields"]
    evaluation = evaluator.evaluate([batch])
    assert evaluation["metrics"]["temperature"]["count"] == 7.0
    assert math.isfinite(evaluation["metrics"]["temperature"]["relative_l2"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_amp_forward_backward_smoke() -> None:
    model = MeshMultiphysicsSurrogate(_config())
    trainer = SurrogateTrainer(
        model,
        TrainingConfig(
            epochs=1,
            learning_rate=1e-3,
            amp=True,
            device="cuda",
            deterministic=False,
        ),
    )
    metrics = trainer.train_epoch([_batch()])
    assert math.isfinite(metrics["total"])
    assert trainer.state.global_step == 1
    assert trainer.scaler is not None and trainer.scaler.is_enabled()
    del trainer
    del model
    torch.cuda.empty_cache()
