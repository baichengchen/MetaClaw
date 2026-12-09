"""Small serialization fixtures; no benchmark or native execution."""
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.canonical_yaml import normalized_yaml_text
from scientific_compiler import observability_benchmark as observation
from scientific_compiler import operator_observability_benchmark as operator
from scientific_compiler import uniform_remainder_benchmark as remainder


def test_current_report_writers_reject_before_compute_and_publish_once(tmp_path, monkeypatch):
    for module, runner, writer in [
        (observation, 'run_observability_benchmark', 'write_observability_benchmark_report'),
        (operator, 'run_operator_observability_benchmark', 'write_operator_observability_benchmark'),
        (remainder, 'run_uniform_remainder_benchmark', 'write_uniform_remainder_benchmark'),
    ]:
        calls = []
        report = {'schema': 'fixture/current-2', 'value': [1.0, True, None]}
        monkeypatch.setattr(module, runner, lambda config, calls=calls: calls.append(config) or report)
        destination = tmp_path / (runner + '.yaml')
        with pytest.raises(ValueError):
            getattr(module, writer)(destination.with_suffix('.json'))
        assert calls == []
        assert getattr(module, writer)(destination) == report
        assert yaml_io.read_yaml(destination) == report
        with pytest.raises(FileExistsError):
            getattr(module, writer)(destination)
        assert len(calls) == 1


def test_normalized_yaml_numeric_semantics_and_bounds():
    source = {'values': [1.0, -0.0, True]}
    assert normalized_yaml_text(source) == normalized_yaml_text({'values': [1, 0, True]})
    assert normalized_yaml_text(True) != normalized_yaml_text(1)
    assert source['values'][0] == 1.0 and type(source['values'][0]) is float
    for value in [float('nan'), float('inf'), 2**53 + 1, '\ud800']:
        with pytest.raises(ValueError):
            normalized_yaml_text(value)
    cycle = []; cycle.append(cycle)
    with pytest.raises(ValueError):
        normalized_yaml_text(cycle)
    with pytest.raises(ValueError):
        normalized_yaml_text([[0]], max_depth=1)
    with pytest.raises(ValueError):
        normalized_yaml_text([0, 1], max_nodes=2)


def test_current_replay_readers_reject_original_paths_and_duplicate_keys(tmp_path):
    from scripts import run_operator_observability_benchmark as op_cli
    from scripts import run_uniform_remainder_benchmark as rem_cli
    original = tmp_path / 'original.json'
    original.write_text('{"value": 1}', encoding='utf-8')
    duplicate = tmp_path / 'duplicate.yaml'
    duplicate.write_text('value: 1\nvalue: 2\n', encoding='utf-8')
    current = tmp_path / 'current.yaml'
    yaml_io.write_yaml(current, {'value': 1})
    for cli in (op_cli, rem_cli):
        with pytest.raises(ValueError):
            cli._read_report(original)
        with pytest.raises((ValueError, RuntimeError)):
            cli._read_report(duplicate)
        assert cli._read_report(current) == {'value': 1}
