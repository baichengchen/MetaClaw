"""No-launch synthetic YAML boundaries; no full source/identity audit."""
from pathlib import Path
import sys

import pytest

from simulation.capsule_resonator_hfss import data_protocol as protocol
from simulation.capsule_resonator_hfss import portability
from simulation.capsule_resonator_hfss import strict_60ghz_notch_gate as strict
from simulation.capsule_resonator_hfss import score_metahawk_strict_gate as ranking


def test_yaml_storage_preserves_original_rejects_invalid_current_and_overwrite(tmp_path):
    original = tmp_path / 'metrics.json'
    original.write_bytes(b'{"samples":5,"score":-15.0,"passes":true}')
    value = protocol.read_record(original)
    current = tmp_path / 'metrics.yaml'
    protocol.write_record(current, value)
    assert protocol.read_record(original) == value
    assert original.read_bytes() == b'{"samples":5,"score":-15.0,"passes":true}'
    with pytest.raises(FileExistsError):
        protocol.write_record(current, {'samples':0})
    current.write_text('storage_schema: invalid\npayload: {}\n', encoding='utf8')
    with pytest.raises(ValueError):
        protocol.read_record(original)
    invalid = tmp_path / 'invalid.yaml'
    with pytest.raises(ValueError):
        protocol.write_record(invalid, {'score':float('nan')})
    assert not invalid.exists()


def test_static_cli_refusal_uses_yaml_without_running_inventory(monkeypatch,capsys):
    report = {'schema':portability.BUILDER_CONTRACT_SCHEMA, 'accepted':False, 'execution_performed':False, 'refusal_reasons':['fixture-unregistered']}
    def reject(_):
        raise portability.BuilderSelectionRefused(report)
    monkeypatch.setattr(portability,'select_reviewed_builder', reject)
    assert portability.main(['--select-builder','capsule_four_designs']) == 3
    result = protocol.loads(capsys.readouterr().err)
    assert result['storage_schema'] == protocol.SCHEMA
    assert result['payload'] == report
    assert isinstance(portability._REVIEWED_BUILDERS[0].to_dict()['parameters'],list)
    assert portability._REVIEWED_BUILDERS[0].create_only is False


def test_strict_csv_cli_retains_scores_and_original_results(tmp_path,monkeypatch,capsys):
    source = tmp_path / 'input.csv'
    source.write_text('Frequency_GHz,S21_dB\n58,-0.2\n59.5,-0.4\n60,-15\n60.5,-0.5\n63.5,-0.1\n', encoding='utf8')
    output = tmp_path / 'out'
    output.mkdir()
    original = output / 'strict_60ghz_notch_gate_summary.json'
    original.write_bytes(b'{"original":true}')
    monkeypatch.setattr(sys,'argv',['strict',str(source),'--output-dir',str(output)])
    monkeypatch.setattr(strict,'plot_summary',lambda *args:None)
    strict.main()
    result = protocol.read_record(output/'strict_60ghz_notch_gate_summary.yaml')
    assert result['strict_spec']['left_passband_ghz'] == [58.0,59.5]
    assert result['results'][0]['s21_db_at_60'] == -15.0
    assert result['results'][0]['passes_strict_60ghz_gate'] is True
    assert original.read_bytes() == b'{"original":true}'
    assert protocol.loads(capsys.readouterr().out)['payload']['best'] == result['results'][0]
    with pytest.raises(FileExistsError):
        strict.main()


def test_rank_export_is_create_only_yaml_and_retains_csv_semantics(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules,'matplotlib',None)
    item = ranking.score([(58.0,-0.2),(59.5,-0.4),(60.0,-15.0),(60.5,-0.5),(63.5,-0.1)])
    prefix = tmp_path / 'ranked'
    ranking.write_outputs([item],prefix)
    assert protocol.read_record(prefix.with_suffix('.yaml')) == [item]
    assert item['pass_gate'] is True
    assert item['s60_db'] == -15.0
    assert 'pass_gate' in prefix.with_suffix('.csv').read_text(encoding='utf8')
    with pytest.raises(FileExistsError):
        ranking.write_outputs([item],prefix)
