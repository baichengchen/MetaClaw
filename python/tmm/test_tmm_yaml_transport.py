"""Transport/configuration checks only: no optimizer or candidate evaluation."""
import io
from pathlib import Path

import pytest

from metaclaw_core.yaml_io import loads, read_yaml
from tmm.config import OptimizationConfig
from tmm.api import load_config
from tmm.runner import parse_overrides, write_result, RESULT_PREFIX


def test_override_mapping_preserves_strings():
    assert parse_overrides('target_freq_ghz: "60"\nsolver: slsqp\n') == {
        "target_freq_ghz": "60", "solver": "slsqp"
    }


@pytest.mark.parametrize("text", [
    'solver: a\nsolver: b', 'solver: &x a', 'solver: a\n---\n{}',
    'target_freq_ghz: 60', 'allow_launch: "true"', 'solver: "a\\nb"',
])
def test_invalid_override_is_rejected(text):
    with pytest.raises(ValueError):
        parse_overrides(text)


def test_result_frame_declares_actual_utf8_bytes():
    output = io.BytesIO()
    payload = {"warning": "λ antenna\nsecond line", "samples": [3.0, -2.0]}
    write_result(payload, output)
    header, data = output.getvalue().split(b"\n", 1)
    assert header.decode("ascii") == RESULT_PREFIX + str(len(data))
    assert loads(data) == payload


def test_yaml_configuration_new_writes_and_legacy_read_only(tmp_path):
    original = Path(__file__).parent / "configs" / "tmm_config_60ghz_sweat_v3.json"
    before = original.read_bytes()
    config = OptimizationConfig.load_json(str(original))
    destination = tmp_path / "config.yaml"
    config.save_yaml(str(destination))
    assert read_yaml(destination) == config.to_dict()
    assert load_config(destination).to_dict() == config.to_dict()
    assert original.read_bytes() == before
    with pytest.raises(FileExistsError):
        config.save_yaml(str(destination))
    with pytest.raises(ValueError):
        config.save_json(str(tmp_path / "new.json"))
