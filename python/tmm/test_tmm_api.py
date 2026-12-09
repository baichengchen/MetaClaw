from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from tmm import (  # noqa: E402
    EVALUATION_SCHEMA,
    GlobalConfig,
    LayerConfig,
    MaterialProperty,
    OptimizationConfig,
    TMMLayers,
    candidate_vector_size,
    evaluate_candidate,
    load_config,
)


def fixed_config() -> OptimizationConfig:
    return OptimizationConfig(
        name="stable-api-test",
        layers=TMMLayers(
            layers=[
                LayerConfig(
                    layer_id=1,
                    name="fixed dielectric",
                    material=MaterialProperty("test dielectric", 1.0, 2.5),
                    is_fixed=True,
                    fixed_infill=1.0,
                    fixed_thickness=0.2e-3,
                    trailing_spacer=False,
                )
            ],
            leading_spacer=False,
        ),
        global_params=GlobalConfig(
            freq_start=59e9,
            freq_stop=61e9,
            freq_step=1e9,
            target_freq_idx=1,
            output_dielectric=1.0,
            total_max_thickness=0.2e-3,
            max_iterations=2,
        ),
    )


def test_package_api_evaluates_fixed_stack_without_writing(tmp_path: Path) -> None:
    before = sorted(tmp_path.iterdir())
    result = evaluate_candidate(fixed_config())

    assert result.sample_count == 3
    assert result.frequencies_hz == (59e9, 60e9, 61e9)
    assert len(result.trace("s11")) == 3
    assert result.candidate == ()
    assert sorted(tmp_path.iterdir()) == before

    payload = result.to_json_dict()
    assert payload["schema"] == EVALUATION_SCHEMA
    assert payload["execution_mode"] == "reduced_order_transfer_matrix"
    assert payload["sample_count"] == 3
    assert set(payload["traces"]) == {"S11", "S21", "S12", "S22"}
    json.dumps(payload, allow_nan=False)


def test_config_loading_is_defensive_and_file_input_is_bounded(tmp_path: Path) -> None:
    original = fixed_config()
    loaded = load_config(original)
    original.name = "mutated"
    assert loaded.name == "stable-api-test"

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(loaded.to_dict()), encoding="utf-8")
    assert load_config(config_path).name == "stable-api-test"

    with pytest.raises(ValueError, match="exceeds"):
        load_config(config_path, max_bytes=2)
    with pytest.raises(ValueError, match="positive integer"):
        load_config(config_path, max_bytes=0)


def test_candidate_contract_rejects_missing_wrong_and_infeasible_vectors() -> None:
    config = fixed_config()
    config.layers.layers[0].is_fixed = False
    config.layers.layers[0].infill_min = 0.2
    config.layers.layers[0].infill_max = 0.8
    config.layers.layers[0].thickness_min = 0.1e-3
    config.layers.layers[0].thickness_max = 0.3e-3
    config.global_params.total_max_thickness = 0.2e-3

    assert candidate_vector_size(config) == 1
    with pytest.raises(ValueError, match="candidate is required"):
        evaluate_candidate(config)
    with pytest.raises(ValueError, match="exactly 1"):
        evaluate_candidate(config, [])
    with pytest.raises(ValueError, match="finite"):
        evaluate_candidate(config, [float("nan")])
    with pytest.raises(ValueError, match="violates"):
        evaluate_candidate(config, [0.95])

    result = evaluate_candidate(config, [0.5])
    assert result.candidate == (0.5,)


def test_unknown_trace_fails_with_bounded_contract_error() -> None:
    result = evaluate_candidate(fixed_config())
    with pytest.raises(KeyError, match="expected one of"):
        result.trace("S99")
    with pytest.raises(KeyError, match="expected one of"):
        result.trace("__dict__")
