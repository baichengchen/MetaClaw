"""Focused safety tests for FlowForm's research-only release surface."""

from __future__ import annotations

from metaclaw_core import yaml_io
from pathlib import Path

import numpy as np
import pytest

from python.simulation.modules.flowform import (
    Map2D,
    MetasurfaceCandidate,
    SceneInputs,
    load_inputs,
)
from python.simulation.modules.flowform_visualize import (
    FlowFormVisualizationError,
    _prepare_output_path,
    _validate_result,
    render,
)
from python.simulation.modules.flowform_visualize3d import _map2d_to_boxes
from scripts.scale_flowform_configs import (
    CONFIG_NAMES,
    ConfigScaleError,
    scale_config,
    scale_config_files,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
EXAMPLE_ROOT = REPO_ROOT / "python" / "simulation" / "modules"


def _valid_result() -> dict:
    return {
        "selected_idx": [0],
        "role": {"0": "major"},
        "average_rate_bps_hz": 1.25,
        "coverage_ratio": 0.5,
        "budget": {
            "requested_total": 2,
            "requested_major": 1,
            "used_total": 1,
            "used_major": 1,
            "used_interface": 0,
            "used_minor": 0,
        },
        "patterns": {
            "0": {
                "arms": [
                    {
                        "steer_azimuth_rad": 0.0,
                        "beamwidth_coef": 1.0,
                        "amplitude": 0.8,
                        "phase": 0.0,
                    }
                ],
                "focal_distance_m": 1.0,
                "element_heights_m": [0.001, 0.002, 0.003, 0.004],
            }
        },
    }


def test_scale_config_is_pure_and_scales_only_spatial_fields() -> None:
    source = {
        "ap_position": [2, -4, 6],
        "user_locations": [[4, 6, 2]],
        "candidate_mts": [
            {
                "position": [8, 10, 4],
                "normal": [1, 0, 0],
                "element_spacing_m": 0.004,
                "height_step_m": 0.0002,
            }
        ],
        "mts_height_m": 2.4,
        "mts_stride_m": 0.8,
        "free_placement_stride_m": 0.4,
        "major_chain_terminate_dist_m": 1.0,
        "frequency_hz": 60e9,
        "map2d": {
            "scale_m_per_px": 0.2,
            "origin": [-2, 4],
            "wall_thickness_m": 0.1,
            "occupancy": [[0, 1], [0, 0]],
        },
        "map3d": {"boxes": [{"min": [0, 0, 0], "max": [2, 4, 6]}]},
        "interference_sources": [{"position": [10, 2, 4], "tx_power_dbm": 20}],
    }
    snapshot = yaml_io.loads(yaml_io.dumps(source))

    scaled = scale_config(source, 0.5)

    assert source == snapshot
    assert scaled["ap_position"] == [1.0, -2.0, 3.0]
    assert scaled["candidate_mts"][0]["position"] == [4.0, 5.0, 2.0]
    assert scaled["candidate_mts"][0]["normal"] == [1, 0, 0]
    assert scaled["candidate_mts"][0]["element_spacing_m"] == 0.002
    assert scaled["candidate_mts"][0]["height_step_m"] == 0.0001
    assert scaled["frequency_hz"] == 60e9
    assert scaled["major_chain_terminate_dist_m"] == 0.5
    assert scaled["map2d"]["origin"] == [-1.0, 2.0]
    assert scaled["map3d"]["boxes"][0]["max"] == [1.0, 2.0, 3.0]
    assert scaled["interference_sources"][0]["position"] == [5.0, 1.0, 2.0]


@pytest.mark.parametrize("factor", [0, -1, float("nan"), float("inf"), 1e-7, 1e7, True])
def test_scale_config_rejects_unsafe_factors(factor: object) -> None:
    with pytest.raises(ConfigScaleError):
        scale_config({}, factor)  # type: ignore[arg-type]


def test_scale_config_rejects_malformed_geometry() -> None:
    with pytest.raises(ConfigScaleError, match="exactly 3"):
        scale_config({"ap_position": [1, 2]}, 1.0)
    with pytest.raises(ConfigScaleError, match="max must exceed min"):
        scale_config(
            {"map3d": {"boxes": [{"min": [0, 0, 0], "max": [1, 0, 1]}]}},
            1.0,
        )
    with pytest.raises(ConfigScaleError, match="external assets"):
        scale_config({"map3d": {"obj": "scene.obj"}}, 1.0)


def test_scale_file_workflow_never_mutates_inputs_or_overwrites_implicitly(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    output_root = tmp_path / "output"
    source_root.mkdir()
    source_path = source_root / "flowform_example.yaml"
    original = '{"ap_position": [2, 4, 6], "frequency_hz": 60000000000}\n'
    source_path.write_text(original, encoding="utf-8")

    written = scale_config_files(
        source_root,
        output_root,
        factor=0.5,
        names=("flowform_example.yaml",),
    )

    assert source_path.read_text(encoding="utf-8") == original
    assert written == [output_root.resolve() / "flowform_example.yaml"]
    assert yaml_io.loads(written[0].read_text(encoding="utf-8"))["ap_position"] == [1.0, 2.0, 3.0]
    with pytest.raises(ConfigScaleError, match="already exists"):
        scale_config_files(
            source_root,
            output_root,
            names=("flowform_example.yaml",),
        )


def test_all_checked_in_examples_pass_spatial_validation() -> None:
    for name in CONFIG_NAMES:
        path = EXAMPLE_ROOT / name
        config = yaml_io.loads(path.read_text(encoding="utf-8"))
        scale_config(config, 1.0)
        assert config["frequency_hz"] == pytest.approx(60.48e9)
        loaded = load_inputs(path)
        assert loaded.candidate_mts
        assert loaded.user_locations


def test_result_validation_rejects_out_of_range_and_path_like_pattern_keys() -> None:
    invalid_index = _valid_result()
    invalid_index["selected_idx"] = [1]
    invalid_index["role"] = {"1": "major"}
    invalid_index["patterns"] = {"1": invalid_index["patterns"]["0"]}
    with pytest.raises(FlowFormVisualizationError, match="missing candidate"):
        _validate_result(invalid_index, candidate_count=1)

    unsafe_key = _valid_result()
    unsafe_key["patterns"] = {"../../outside": unsafe_key["patterns"]["0"]}
    with pytest.raises(FlowFormVisualizationError, match="non-negative integer"):
        _validate_result(unsafe_key, candidate_count=1)


def test_output_path_rejects_input_replacement_and_implicit_overwrite(tmp_path: Path) -> None:
    input_path = tmp_path / "input.png"
    input_path.write_bytes(b"input")
    with pytest.raises(FlowFormVisualizationError, match="must not replace"):
        _prepare_output_path(
            input_path,
            suffix=".png",
            overwrite=True,
            forbidden_paths=(input_path,),
        )
    with pytest.raises(FlowFormVisualizationError, match="already exists"):
        _prepare_output_path(input_path, suffix=".png", overwrite=False)


def test_png_visualizer_publishes_atomically_and_refuses_implicit_overwrite(
    tmp_path: Path,
) -> None:
    scene = SceneInputs(
        ap_position=(0.0, 0.0, 2.0),
        ap_beams=[(0.0, 0.0)],
        candidate_mts=[
            MetasurfaceCandidate(position=(1.0, 0.0, 2.0), normal=(-1.0, 0.0, 0.0))
        ],
        user_locations=[(2.0, 0.0, 1.0)],
    )
    output = tmp_path / "view.png"

    written = render(scene, _valid_result(), output)

    assert written == output.resolve()
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(FlowFormVisualizationError, match="already exists"):
        render(scene, _valid_result(), output)


def test_map2d_box_conversion_fails_instead_of_truncating_geometry() -> None:
    occupancy = np.array([[1, 0, 1, 0, 1]], dtype=float)
    map2d = Map2D(occupancy=occupancy, scale_m_per_px=0.1)
    with pytest.raises(FlowFormVisualizationError, match="more than 2 wall boxes"):
        _map2d_to_boxes(map2d, height=3.0, max_boxes=2)
