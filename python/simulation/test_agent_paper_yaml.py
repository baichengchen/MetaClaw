"""Owned reply/export checks with synthetic data only; no inference or PDF reads."""
import io
from copy import deepcopy

import pytest

from metaclaw_core import external_json
from metaclaw_core.yaml_io import dumps, loads, read_yaml
from simulation import llm_handler as agent, paper_extractor as paper


def test_complete_yaml_action_preserves_parameters_chain_and_explanation(monkeypatch):
    text = "action: model_unit_cell\nskill: millimirror\nengine: witwin\nchain: true\nexplanation: |2-\n  Loading geometry.\n  Then running the requested solve.\n"
    action, explanation = agent.parse_agent_response(text)
    assert action == {"action": "model_unit_cell", "skill": "millimirror", "engine": "witwin", "chain": True}
    assert explanation == "Loading geometry.\nThen running the requested solve."
    calls = []
    monkeypatch.setattr(agent, "_raw_llm_call", lambda _text: text)
    response = agent.agent_handle("fixture", lambda name, params: calls.append((name, params)) or "mock callback")
    assert [name for name, _ in calls] == ["model_unit_cell", "run_simulation"]
    assert response.startswith(explanation)


@pytest.mark.parametrize("text", [
    'Intro\n{"action":"run_simulation"}',
    '{"action":"status"}\nrun the next action',
    'action: status\n---\naction: run_simulation',
    'action: status\naction: run_simulation',
    '```yaml\naction: status\n```',
    'action: &command status',
    'action: status\nchain: "false"',
    'action: status\nexplanation: [invalid]',
    'action: status\nconstructor: malicious',
])
def test_malformed_or_embedded_action_never_executes(text, monkeypatch):
    monkeypatch.setattr(agent, "_raw_llm_call", lambda _text: text)
    def forbidden(*_args):
        raise AssertionError("No callback may execute")
    assert agent.parse_agent_response(text) == (None, text)
    assert agent.agent_handle("fixture", forbidden) == text


def test_ordinary_chat_remains_text_and_prompts_request_yaml():
    assert agent.parse_agent_response("A substrate choice needs the operating band.") == (None, "A substrate choice needs the operating band.")
    assert "one complete YAML mapping" in agent.AGENT_SYSTEM_PROMPT
    assert "explanation:" in agent.AGENT_SYSTEM_PROMPT
    assert "Return JSON" not in agent.AGENT_SYSTEM_PROMPT
    assert "one valid YAML mapping" in paper.EXTRACTION_SYSTEM_PROMPT
    prompt = paper._build_extraction_prompt("fixture paper only")
    assert "six examples" in prompt
    assert "schema_version:" in prompt and "\nphysics_domain: rf\n" in prompt
    assert "ONLY valid JSON" not in prompt


def test_paper_yaml_parser_preserves_canonical_values_and_provenance(monkeypatch):
    original = deepcopy(paper.EXAMPLE_RFLENS_OUTPUT)
    monkeypatch.setattr(paper, "_call_llm", lambda *_args: dumps(original))
    parsed = paper.extract_from_paper("fixture", paper_source="retained/fixture.pdf")
    assert {key: value for key, value in parsed.items() if key != "provenance"} == original
    assert parsed["provenance"]["paper_source"] == "retained/fixture.pdf"
    assert paper._extract_json_from_response(dumps(original)) == original


@pytest.mark.parametrize("text", [
    'untrusted prose\n{"schema_version":"1.0.0"}',
    'schema_version: 1.0.0\n---\n{}',
    'schema_version: 1.0.0\nschema_version: 2.0',
    '```yaml\nschema_version: 1.0.0\n```',
    'schema_version: &v 1.0.0',
    '[]',
    '[Ollama error] {"schema_version":"1.0.0"}',
])
def test_paper_rejects_malformed_output_without_salvage(text):
    with pytest.raises(ValueError):
        paper._extract_yaml_from_response(text)


def test_export_keeps_validation_errors_and_never_promotes_or_overwrites(tmp_path, monkeypatch):
    canonical = deepcopy(paper.EXAMPLE_RFLENS_OUTPUT)
    monkeypatch.setattr(paper, "extract_and_validate", lambda _text: (canonical, ["fixture validation failure"]))
    path = tmp_path / "draft.yaml"
    result = paper.extract_to_skill_yaml("fixture", str(path), is_text=True)
    assert read_yaml(path) == result
    assert result["status"] == "invalid_extraction"
    assert result["_extraction_warnings"] == ["fixture validation failure"]
    assert all(result[key] is False for key in ("implemented", "ui_enabled", "author_verified"))
    assert result["canonical"] == canonical
    with pytest.raises(FileExistsError):
        paper.extract_to_skill_yaml("fixture", str(path), is_text=True)
    with pytest.raises(ValueError):
        paper.extract_to_skill_json("fixture", str(tmp_path / "new.json"), is_text=True)


def test_paper_vendor_transport_stays_json_with_yaml_instructions(monkeypatch):
    captured = []
    def opened(request, **_kwargs):
        captured.append(request)
        return io.BytesIO(external_json.dumps({"choices": [{"message": {"content": "schema_version: 1.0.0\n"}}]}).encode())
    monkeypatch.setattr(agent.urllib.request, "urlopen", opened)
    assert paper._call_ollama("fixture", paper.EXTRACTION_SYSTEM_PROMPT, "fixture-model") == "schema_version: 1.0.0"
    body = external_json.loads(captured[0].data)
    assert body["max_tokens"] == 2000 and body["temperature"] == 0.05
    assert body["messages"][0]["content"] == paper.EXTRACTION_SYSTEM_PROMPT
    assert captured[0].get_header("Content-type") == "application/json"
