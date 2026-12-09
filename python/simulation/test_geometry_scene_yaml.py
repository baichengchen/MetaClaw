"""Owned model instructions and parsers; no inference or solver execution."""
import pytest
from metaclaw_core import yaml_io
import geometry_agent
import scene_agent


@pytest.mark.parametrize("agent", [geometry_agent, scene_agent])
def test_operation_document_preserves_values_and_rejects_ambiguous_commands(agent):
    ops = [{"op": "frequency", "center_ghz": 77.0}, {"op": "output", "terms": ["S11"]}]
    document = yaml_io.dumps(ops)
    assert agent._extract_yaml_operations(document) == ops
    assert type(agent._extract_yaml_operations(document)[0]["center_ghz"]) is float
    assert agent._extract_yaml_operations('```yaml\n' + document + '```') == ops
    for raw in (
        '- op: frequency\n  op: box\n',
        'An explanation\n[{"op":"frequency","center_ghz":77}]',
        '```yaml\n' + document + '```\ntrailing instructions',
        '- op: frequency\n  center_ghz: .inf',
        '[]', '- scalar', 'op: frequency',
    ):
        with pytest.raises(ValueError):
            agent._extract_yaml_operations(raw)


def test_geometry_edit_uses_yaml_draft_with_no_hidden_repair(monkeypatch):
    draft = [{"op": "box", "name": "unchanged", "size": [3, 4, 5]}]
    seen = []
    def model(prompt, system, **kwargs):
        seen.append((prompt, system))
        return yaml_io.dumps(draft)
    monkeypatch.setattr(geometry_agent, '_call_llm', model)
    assert geometry_agent.describe_to_ir('Keep current draft', context_ir=draft) == draft
    assert yaml_io.dumps(draft) in seen[0][0]
    assert 'YAML sequence' in seen[0][1]
    assert 'JSON array' not in seen[0][1]
    assert 'ONLY the YAML sequence' in geometry_agent._build_prompt('sample')


def test_scene_prompt_examples_stay_exact_typed_operations():
    # These are the unchanged numerical examples from the original prompt.
    import re
    examples = re.findall(r'Output:\n(.*?)(?=\n\nInput:|\n\nOutput ONLY)', scene_agent.SCENE_SYSTEM_PROMPT, re.S)
    assert len(examples) == 3
    values = [scene_agent._extract_yaml_operations(value) for value in examples]
    assert [v[0]['width_m'] for v in values] == [10, 30, 2]
    assert [v[-1]['center_ghz'] for v in values] == [60, 5.8, 28]
    assert values[2][2]['orientation'] == [90, 0, 0]
    assert 'JSON array' not in scene_agent.SCENE_SYSTEM_PROMPT
