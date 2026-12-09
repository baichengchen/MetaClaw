from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from config import (  # noqa: E402
    GlobalConfig,
    LayerConfig,
    MaterialProperty,
    OptimizationConfig,
    TMMLayers,
)
from runner import apply_overrides  # noqa: E402
from tmm_engine import TMMOptimizer, calculate_effective_permittivities  # noqa: E402


def make_config() -> OptimizationConfig:
    return OptimizationConfig(
        name="contract-test",
        layers=TMMLayers(
            layers=[
                LayerConfig(
                    layer_id=1,
                    name="solid",
                    material=MaterialProperty("dielectric", 1.0, 4.0),
                    is_fixed=True,
                    fixed_infill=1.0,
                    fixed_thickness=1e-3,
                    trailing_spacer=False,
                )
            ],
            leading_spacer=False,
        ),
        global_params=GlobalConfig(
            freq_start=60e9,
            freq_stop=60e9,
            freq_step=1e9,
            target_freq_idx=0,
            output_dielectric=1.0,
            total_max_thickness=1e-3,
            max_iterations=2,
        ),
    )


def test_shipped_config_uses_only_neutral_infill_factors() -> None:
    config = OptimizationConfig.load_json(
        str(HERE / "configs" / "tmm_config_60ghz_sweat_v3.json")
    )

    assert all(layer.material.infill_factor_x == 1.0 for layer in config.layers.layers)
    assert all(layer.material.infill_factor_y == 1.0 for layer in config.layers.layers)


def test_non_neutral_infill_factor_is_rejected_instead_of_silently_ignored() -> None:
    payload = make_config().to_dict()
    payload["layers"]["layers"][0]["material"]["infill_factor_x"] = 1.1

    with pytest.raises(ValueError, match="unsupported non-neutral infill factors"):
        OptimizationConfig.from_dict(payload)


def test_unknown_and_nonfinite_fields_fail_closed() -> None:
    unknown = make_config().to_dict()
    unknown["global_params"]["typo_frequency"] = 1
    with pytest.raises(ValueError, match="unsupported fields"):
        OptimizationConfig.from_dict(unknown)

    nonfinite = make_config().to_dict()
    nonfinite["global_params"]["phase"] = math.nan
    with pytest.raises(ValueError, match="phase must be a finite number"):
        OptimizationConfig.from_dict(nonfinite)


def test_material_fill_fraction_endpoints_and_midpoint_are_unambiguous() -> None:
    e_void = 1.0 + 0j
    e_material = 4.0 - 0.2j

    assert calculate_effective_permittivities(e_void, e_material, 0.0) == (
        e_void,
        e_void,
    )
    assert calculate_effective_permittivities(e_void, e_material, 1.0) == (
        e_material,
        e_material,
    )
    ex, ey = calculate_effective_permittivities(e_void, e_material, 0.5)
    assert ex == pytest.approx(0.5 * e_void + 0.5 * e_material)
    assert ey == pytest.approx(1.0 / (0.5 / e_void + 0.5 / e_material))


def test_override_validation_is_order_independent_and_bounded() -> None:
    config = make_config()
    apply_overrides(
        config,
        {
            "freq_start_ghz": "59",
            "freq_stop_ghz": "61",
            "freq_step_ghz": "1",
            "target_freq_ghz": "61",
        },
    )
    assert config.global_params.target_freq_idx == 2

    with pytest.raises(ValueError, match="Unsupported TMM overrides"):
        apply_overrides(config, {"allow_shell": "true"})
    with pytest.raises(ValueError, match="finite number"):
        apply_overrides(config, {"freq_step_ghz": "nan"})


def test_programmatic_optimizer_construction_revalidates_config(tmp_path: Path) -> None:
    config = make_config()
    config.layers.layers[0].material.infill_factor_y = 0.83

    with pytest.raises(ValueError, match="unsupported non-neutral infill factors"):
        TMMOptimizer(config, str(tmp_path))


def test_singular_transfer_system_raises_instead_of_returning_zero_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    optimizer = TMMOptimizer(make_config(), str(tmp_path))
    monkeypatch.setattr(
        optimizer,
        "_compute_transfer_matrix",
        lambda *_args, **_kwargs: np.zeros((4, 4), dtype=complex),
    )

    with pytest.raises(FloatingPointError, match="singular"):
        optimizer.compute_s_parameters(np.array([]))
