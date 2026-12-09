"""Tiny source-only routing utility checks; no corpus or model execution."""
import importlib
from pathlib import Path
import random

import pytest

from metaclaw_core import yaml_io
from simulation import generate_complex_dataset as generator
from simulation import test_ollama_routing as routing

CASE = dict(input='simulate fixture at 60 ghz', expected_action='simulate',
            expected_skill='fixture', expected_params={'frequency_ghz':'60'}, category='synthetic')


def test_generator_import_is_inert_and_tiny_derivative_roundtrips(tmp_path):
    before = random.getstate()
    importlib.reload(generator)
    assert random.getstate() == before
    assert not hasattr(generator, 'cases')
    cases = generator.build_cases(seed=42, category_limit=1)
    assert len(cases) == 9
    assert len({case['category'] for case in cases}) == 9
    assert random.getstate() == before
    path = tmp_path/'tiny.yaml'
    generator.write_dataset(path, cases)
    assert routing.load_dataset(path)[1] == cases
    with pytest.raises(FileExistsError):
        generator.write_dataset(path, cases)
    with pytest.raises(ValueError):
        generator.write_dataset(tmp_path/'no.json', cases)


def test_dataset_reader_prefers_current_and_never_repairs(tmp_path, monkeypatch):
    old = tmp_path/'original.json'
    old.write_text('[{"input":"original","expected_action":"chat","expected_skill":"","expected_params":{},"category":"synthetic"}]', encoding='utf-8')
    old_bytes = old.read_bytes()
    current = tmp_path/'current.yaml'
    yaml_io.write_yaml(current, [CASE])
    monkeypatch.setattr(routing, 'DATASET_CANDIDATES', [str(current), str(old)])
    assert routing.load_dataset()[1] == [CASE]
    current.write_text('key: 1\nkey: 2\n', encoding='utf-8')
    with pytest.raises(ValueError):
        routing.load_dataset()
    assert routing.load_dataset(old)[1][0]['input'] == 'original'
    assert old.read_bytes() == old_bytes


def test_mocked_ollama_yaml_answer_and_create_only_report(tmp_path, monkeypatch):
    reply = dict(disposition='plan', reply='Prepared', skill='fixture',
                 parameters={'frequency_ghz':'60'}, tasks=[])
    observed = []
    class Response:
        def raise_for_status(self): pass
        def json(self): return {'response':yaml_io.dumps(reply)}
    def fake_post(url, **kwargs):
        observed.append(kwargs['json'])
        return Response()
    monkeypatch.setattr(routing.requests, 'post', fake_post)
    results, categories, failures = routing.run_benchmark([CASE], 'fixture-model', 1)
    assert results == dict(correct=1, wrong=0, parse_fail=0, error=0)
    assert routing.MODEL_CONTRACT in observed[0]['prompt']
    assert 'format' not in observed[0]
    report = routing.report_results(results, categories, failures, 1, output_dir=tmp_path/'report')
    value = yaml_io.read_yaml(report)
    assert value['schema'] == routing.REPORT_SCHEMA
    assert value['model_contract'] == routing.MODEL_CONTRACT
    with pytest.raises(FileExistsError):
        routing.report_results(results, categories, failures, 1, output_dir=tmp_path/'report')
    assert routing.parse_reply('```yaml\n'+yaml_io.dumps(reply)+'```') is None
    assert routing.parse_reply('parameters: []') is None
