from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch


SIMULATION_ROOT = Path(__file__).resolve().parents[2]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from distillation.dataset import DatasetSample, DistillationDataset
import distillation.pipeline as pipeline_module
from distillation.model import MeshMultiphysicsSurrogate, SurrogateConfig
from distillation.pipeline import (
    DistillationTorchDataset,
    JOULE_THERMAL_STRUCTURAL_CONFIG,
    build_bidirectional_edge_index,
    collate_mesh_batches,
    normalization_statistics,
    parse_quantity_si,
    sample_to_mesh_batch,
)
from multiphysics_ir import build_multiphysics_problem


def _field(values: list[float], *, imag: list[float] | None = None) -> dict:
    imaginary = imag if imag is not None else [0.0] * len(values)
    return {
        "real": values,
        "imag": imaginary,
        "real_finite_mask": [math.isfinite(value) for value in values],
        "imag_finite_mask": [math.isfinite(value) for value in imaginary],
    }


def _sample(*, voltage: str = "5[V]", family: str = "actuator-a") -> DatasetSample:
    problem = build_multiphysics_problem(
        problem_id=f"joule_actuator_{family}",
        template_id="joule_heat_thermal_expansion",
        geometry={"kind": "reviewed_comsol_template", "family": family},
        materials=[{"id": "polysilicon"}],
        parameters={"DV": voltage},
    )
    parameters = {
        "DV": voltage,
        "d": "3[um]",
        "dw": "15[um]",
        "gap": "3[um]",
        "wb": "10[um]",
        "wv": "25[um]",
        "L": "240[um]",
    }
    inputs = {
        "parameters": [
            {"name": name, "expression": expression}
            for name, expression in parameters.items()
        ],
        "mesh": {
            "vertex_ids": [0, 1, 2, 3],
            "coordinates_m": [
                [0.0, 0.0, 0.0],
                [1.0e-6, 0.0, 0.0],
                [0.0, 1.0e-6, 0.0],
                [0.0, 0.0, 1.0e-6],
            ],
            "coordinate_finite_mask": [[True, True, True]] * 4,
            "vertex_count": 4,
            "elements": {
                "tet": {
                    "element_ids": [0],
                    "connectivity": [[0, 1, 2, 3]],
                    "nodes_per_element": 4,
                },
                "tri": {
                    "element_ids": [0],
                    "connectivity": [[0, 1, 2]],
                    "nodes_per_element": 3,
                },
            },
            "element_count": 2,
            "connectivity_index_base": 0,
        },
    }
    outputs = {
        "fields": {
            "electric_potential": _field([0.0, 5.0, 2.5, 1.0]),
            "current_density_x": _field([1.0, 2.0, 3.0, 4.0]),
            "current_density_y": _field([0.0, 0.1, 0.2, 0.3]),
            "current_density_z": _field([0.0, 0.0, 0.1, 0.1]),
            "resistive_power_loss_density": _field([0.0, 10.0, 20.0, 30.0]),
            "temperature": _field([293.15, 310.0, float("nan"), 330.0]),
            "displacement_x": _field([0.0, 1e-9, 2e-9, 3e-9]),
            "displacement_y": _field([0.0, 0.0, 1e-9, 1e-9]),
            "displacement_z": _field([0.0, 0.0, 0.0, 1e-9]),
            "von_mises_stress": _field([0.0, 1e6, 2e6, 3e6]),
        },
        "vertex_count": 4,
        "alignment": "mesh_vertex_id",
    }
    return DatasetSample(
        problem=problem,
        inputs=inputs,
        outputs=outputs,
        provenance={
            "backend": "comsol",
            "solver_execution_verified": True,
            "comsol_version": "6.2.0.290",
        },
        fidelity={"source": "comsol", "convergence": {"state": "completed"}},
        requested_fidelity={"mesh": "standard", "compute_mode": "cpu"},
        geometry_family=family,
        template_id="joule_heat_thermal_expansion",
        template_version="1.0",
    )


def test_quantity_parser_and_highest_dimensional_mesh_edges() -> None:
    assert parse_quantity_si("3[um]") == pytest.approx(3e-6)
    assert parse_quantity_si("3[µm]") == pytest.approx(3e-6)
    assert parse_quantity_si("3[μm]") == pytest.approx(3e-6)
    edges = build_bidirectional_edge_index(
        {
            "tet": {"connectivity": [[0, 1, 2, 3]]},
            "tri": {"connectivity": [[0, 1, 2]]},
        },
        4,
    )
    assert edges.shape == (2, 12)
    assert set(map(tuple, edges.t().tolist())) == {
        (left, right) for left in range(4) for right in range(4) if left != right
    }


def test_real_comsol_contract_converts_to_model_batch_and_preserves_masks() -> None:
    batch = sample_to_mesh_batch(_sample(), JOULE_THERMAL_STRUCTURAL_CONFIG)

    assert batch["node_positions"].shape == (4, 3)
    assert batch["node_features"].shape == (4, 7)
    assert batch["field_targets"]["current_density"].shape == (4, 3)
    assert batch["field_targets"]["displacement"].shape == (4, 3)
    assert batch["scalar_targets"].shape == (1, 3)
    assert batch["physics_ids"][0].tolist() == [1, 2, 3]
    assert batch["coupling_ids"][0].tolist() == [1, 2]
    assert batch["masks"]["temperature"][:, 0].tolist() == [True, True, False, True]
    assert batch["field_targets"]["temperature"][2, 0].item() == 0.0
    assert batch["parameter_features"].shape == (1, 7)
    assert batch["ood_input_features"].shape == (1, 7)
    assert batch["template_id"] == "joule_heat_thermal_expansion"
    assert batch["topology_signature"] == batch["topology_signatures"][0]

    model = MeshMultiphysicsSurrogate(
        SurrogateConfig(
            node_input_dim=JOULE_THERMAL_STRUCTURAL_CONFIG.node_input_dim,
            hidden_dim=16,
            processor_layers=2,
            physics_vocab_size=8,
            coupling_vocab_size=8,
            physics_embedding_dim=4,
            coupling_embedding_dim=4,
            scalar_qoi_dim=3,
            field_dims=JOULE_THERMAL_STRUCTURAL_CONFIG.field_dims,
        )
    )
    prediction = model(batch)
    assert prediction["fields"]["temperature"]["mean"].shape == (4, 1)
    assert prediction["fields"]["displacement"]["mean"].shape == (4, 3)
    assert prediction["scalars"]["mean"].shape == (1, 3)


def test_canonical_wrapper_and_connectivity_sensitive_topology_signature() -> None:
    sample = _sample()
    wrapped = replace(
        sample,
        problem={"schema_version": "1.0", "multiphysics": sample.problem},
    )
    batch = sample_to_mesh_batch(wrapped, JOULE_THERMAL_STRUCTURAL_CONFIG)
    assert batch["physics_ids"][0].tolist() == [1, 2, 3]
    assert batch["coupling_ids"][0].tolist() == [1, 2]
    assert batch["node_features"][0, 0].item() == pytest.approx(1.0)

    first = {
        "elements": {"tet": {"connectivity": [[0, 1, 2, 3]]}}
    }
    second = {
        "elements": {"tet": {"connectivity": [[0, 1, 2, 4]]}}
    }
    assert pipeline_module._topology_signature(first) != pipeline_module._topology_signature(
        second
    )


def test_solver_exported_parameters_override_request_and_problem_defaults() -> None:
    sample = _sample(voltage="5[V]")
    inputs = dict(sample.inputs)
    inputs["parameters"] = [
        {**record, "expression": "10[V]"}
        if record["name"] == "DV"
        else dict(record)
        for record in sample.inputs["parameters"]
    ]
    observed = replace(
        sample,
        inputs=inputs,
        identity_inputs={"parameter_overrides": {"DV": "9[V]"}},
    )

    batch = sample_to_mesh_batch(observed, JOULE_THERMAL_STRUCTURAL_CONFIG)
    assert batch["parameter_features"][0, 0].item() == pytest.approx(2.0)


def test_hdf5_round_trip_collation_and_masked_statistics(tmp_path: Path) -> None:
    store = DistillationDataset(tmp_path / "dataset", dataset_id="pipeline-test")
    first = _sample(voltage="4[V]", family="family-a")
    second = _sample(voltage="6[V]", family="family-b")
    report = store.append([first, second])
    assert report.appended == 2
    assert store.validate_integrity().ok

    torch_dataset = DistillationTorchDataset(
        store, JOULE_THERMAL_STRUCTURAL_CONFIG
    )
    combined = collate_mesh_batches([torch_dataset[0], torch_dataset[1]])
    assert combined["node_positions"].shape == (8, 3)
    assert combined["edge_index"].shape == (2, 24)
    assert int(combined["edge_index"][:, 12:].min()) >= 4
    assert combined["batch_index"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert combined["parameter_features"].shape == (2, 7)
    assert combined["template_id"] == "joule_heat_thermal_expansion"

    stats = normalization_statistics([combined])
    assert len(stats["input_mean"]) == 7
    temperature = stats["target_stats"]["temperature"]
    assert temperature["mean"][0] == pytest.approx(
        (293.15 + 310.0 + 330.0) / 3.0, rel=1e-5
    )
    assert temperature["std"][0] > 0
