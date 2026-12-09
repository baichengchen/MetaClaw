from __future__ import annotations

from metaclaw_core import yaml_io
import math
import sys
from pathlib import Path

import pytest


SIMULATION_ROOT = Path(__file__).resolve().parent
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

import multiphysics_cli  # noqa: E402
from distillation.dataset import DatasetSample, DistillationDataset  # noqa: E402
from multiphysics_ir import build_multiphysics_problem  # noqa: E402


def _invoke(capsys: pytest.CaptureFixture[str], *arguments: str) -> tuple[int, dict]:
    status = multiphysics_cli.main(list(arguments))
    captured = capsys.readouterr()
    assert captured.err == ""
    payload = yaml_io.loads(captured.out)
    assert payload["schema_version"] == multiphysics_cli.CLI_SCHEMA_VERSION
    assert payload["encoding"] == multiphysics_cli.CLI_ENCODING
    return status, payload


def _field(values: list[float]) -> dict:
    return {
        "real": values,
        "imag": [0.0] * len(values),
        "real_finite_mask": [math.isfinite(value) for value in values],
        "imag_finite_mask": [True] * len(values),
    }


def _sample() -> DatasetSample:
    problem = build_multiphysics_problem(
        problem_id="cli-joule-actuator",
        template_id="joule_heat_thermal_expansion",
        geometry={"kind": "reviewed_comsol_template", "family": "cli-family"},
        materials=[{"id": "polysilicon"}],
        parameters={"DV": "5[V]"},
    )
    parameters = {
        "DV": "5[V]",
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
                }
            },
            "element_count": 1,
            "connectivity_index_base": 0,
        },
    }
    outputs = {
        "fields": {
            "electric_potential": _field([0.0, 5.0, 2.5, 1.0]),
            "current_density_x": _field([1.0, 2.0, 3.0, 4.0]),
            "current_density_y": _field([0.0, 0.1, 0.2, 0.3]),
            "current_density_z": _field([0.0, 0.0, 0.1, 0.2]),
            "resistive_power_loss_density": _field([0.0, 10.0, 20.0, 30.0]),
            "temperature": _field([293.15, 300.0, 310.0, 320.0]),
            "displacement_x": _field([0.0, 1e-9, 2e-9, 3e-9]),
            "displacement_y": _field([0.0, 0.5e-9, 1e-9, 1.5e-9]),
            "displacement_z": _field([0.0, 0.25e-9, 0.5e-9, 1e-9]),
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
        geometry_family="cli-family",
        template_id="joule_heat_thermal_expansion",
        template_version="1.0",
    )


def test_template_listing_and_usage_errors_are_single_yaml_documents(
    capsys: pytest.CaptureFixture[str],
) -> None:
    status, payload = _invoke(capsys, "templates", "list")
    assert status == 0
    assert payload["success"] is True
    assert payload["command"] == "templates.list"
    assert payload["result"]["count"] >= 2
    assert "joule_heat_thermal_expansion" in {
        item["id"] for item in payload["result"]["templates"]
    }

    status, payload = _invoke(capsys, "dataset", "summary")
    assert status == 2
    assert payload["success"] is False
    assert payload["error"]["code"] == "usage_error"
    assert "usage" in payload["error"]["details"]


def test_doctor_never_reports_unavailable_comsol_as_success(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        multiphysics_cli,
        "comsol_doctor",
        lambda **_: {"backend": "comsol", "available": False, "warnings": []},
    )
    status, payload = _invoke(capsys, "comsol", "doctor", "--no-gpu-probe")
    assert status == 3
    assert payload["success"] is False
    assert payload["error"]["code"] == "comsol_unavailable"
    assert payload["error"]["details"]["doctor"]["available"] is False


def test_dataset_commands_validate_paths_and_emit_manifest_yaml(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "dataset"
    DistillationDataset(root, dataset_id="cli-empty")

    status, payload = _invoke(capsys, "dataset", "summary", "--root", str(root))
    assert status == 0
    assert payload["result"]["dataset_id"] == "cli-empty"
    assert payload["result"]["sample_count"] == 0

    status, payload = _invoke(capsys, "dataset", "validate", "--root", str(root))
    assert status == 0
    assert payload["result"]["ok"] is True
    assert payload["result"]["checked_samples"] == 0

    missing = tmp_path / "not-a-dataset"
    status, payload = _invoke(capsys, "dataset", "summary", "--root", str(missing))
    assert status == 2
    assert payload["error"]["code"] == "path_not_found"
    assert not missing.exists()


def test_generate_rejects_invalid_case_yaml_before_creating_false_results(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cases = tmp_path / "cases.yaml"
    cases.write_text("{not-yaml", encoding="utf-8")
    status, payload = _invoke(
        capsys,
        "generate",
        "--cases",
        str(cases),
        "--dataset-root",
        str(tmp_path / "dataset"),
        "--work-root",
        str(tmp_path / "work"),
        "--license-slots",
        "1",
    )
    assert status == 2
    assert payload["success"] is False
    assert payload["error"]["code"] == "invalid_yaml"
    assert not (tmp_path / "dataset").exists()
    assert not (tmp_path / "work").exists()


def test_yaml_config_case_stream_and_original_input_are_read_only(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('model:\n  width: 3\n  scale: 3.0\n', encoding='utf-8')
    assert multiphysics_cli._read_yaml(path)['model']['scale'] == 3.0
    path.write_text('model: {}\nmodel: {}\n', encoding='utf-8')
    with pytest.raises(multiphysics_cli.CLIError, match='Invalid YAML'):
        multiphysics_cli._read_yaml(path)
    path.write_text('id: first\n---\nid: second\n', encoding='utf-8')
    assert multiphysics_cli._read_case_records(path) == [{'id': 'first'}, {'id': 'second'}]
    original = tmp_path / 'cases.jsonl'
    original.write_bytes(b'{"id":"first"}\n{"id":"second"}\n')
    before = original.read_bytes()
    assert multiphysics_cli._read_case_records(original) == [{'id': 'first'}, {'id': 'second'}]
    assert original.read_bytes() == before


def test_whole_yaml_machine_reply_keeps_incidental_output_on_stderr(capsys, monkeypatch):
    def templates():
        print('synthetic backend diagnostic')
        return [{'id': 'fixture'}]
    monkeypatch.setattr(multiphysics_cli, 'list_coupling_templates', templates)
    assert multiphysics_cli.main(['templates', 'list']) == 0
    captured = capsys.readouterr()
    assert captured.err == 'synthetic backend diagnostic\n'
    payload = yaml_io.loads(captured.out)
    assert payload['schema_version'] == multiphysics_cli.CLI_SCHEMA_VERSION
    assert payload['encoding'] == multiphysics_cli.CLI_ENCODING
    assert payload['success'] and payload['result']['templates'][0]['id'] == 'fixture'


def test_train_evaluate_and_surrogate_simulate_vertical_slice(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_root = tmp_path / "dataset"
    checkpoint_root = tmp_path / "models"
    dataset = DistillationDataset(dataset_root, dataset_id="cli-training")
    sample = _sample()
    dataset.append([sample])
    model_config = tmp_path / "model.yaml"
    model_config.write_text(
        yaml_io.dumps(
            {
                "hidden_dim": 8,
                "processor_layers": 1,
                "physics_vocab_size": 8,
                "coupling_vocab_size": 8,
                "physics_embedding_dim": 4,
                "coupling_embedding_dim": 4,
            }
        ),
        encoding="utf-8",
    )

    status, payload = _invoke(
        capsys,
        "train",
        "--dataset-root",
        str(dataset_root),
        "--checkpoint-root",
        str(checkpoint_root),
        "--experiment-id",
        "cli-smoke",
        "--model-config",
        str(model_config),
        "--train-split",
        "all",
        "--validation-split",
        "none",
        "--epochs",
        "1",
        "--batch-size",
        "1",
        "--device",
        "cpu",
        "--no-amp",
        "--no-ddp",
    )
    assert status == 0, payload
    assert payload["success"] is True
    checkpoint = Path(payload["result"]["training"]["state"]["last_checkpoint"])
    assert checkpoint.is_file()

    status, payload = _invoke(
        capsys,
        "evaluate",
        "--dataset-root",
        str(dataset_root),
        "--checkpoint-root",
        str(checkpoint_root),
        "--experiment-id",
        "cli-smoke",
        "--checkpoint",
        "best",
        "--split",
        "all",
        "--device",
        "cpu",
    )
    assert status == 0, payload
    assert payload["result"]["evaluation"]["batch_count"] == 1
    assert payload["result"]["checkpoint"]["path"] == str(checkpoint.resolve())

    status, payload = _invoke(
        capsys,
        "simulate",
        "--dataset-root",
        str(dataset_root),
        "--checkpoint-root",
        str(checkpoint_root),
        "--experiment-id",
        "cli-smoke",
        "--checkpoint",
        "best",
        "--sample-id",
        sample.resolved_sample_id,
        "--device",
        "cpu",
    )
    assert status == 0, payload
    assert payload["result"]["sample_id"] == sample.resolved_sample_id
    simulation = payload["result"]["simulation"]
    assert simulation["model_version"] == "cli-smoke"
    assert "temperature" in simulation["prediction"]["fields"]
    assert simulation["recommended_escalation"] in {"none", "comsol"}


def test_job_status_does_not_create_a_mistyped_root(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "jobs"
    status, payload = _invoke(
        capsys,
        "jobs",
        "status",
        "--root",
        str(missing),
        "--job-id",
        "missing-job",
    )
    assert status == 2
    assert payload["error"]["code"] == "path_not_found"
    assert not missing.exists()
