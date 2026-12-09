"""LM is an untrusted selector; only reviewed numeric functions compute."""
from __future__ import annotations

from metaclaw_core.yaml_io import loads, dumps
from threading import BoundedSemaphore, Event

import pytest

from simulation import rf_calculator_interpreter as interpreter


@pytest.fixture
def catalog(monkeypatch):
    calls = []
    schema = {
        "type": "object", "additionalProperties": False, "required": ["frequency_ghz"],
        "properties": {"frequency_ghz": {"type": "number", "exclusiveMinimum": 0, "title": "frequency (GHz)"}},
    }
    monkeypatch.setattr(interpreter, "public_catalog", lambda: [
        {"id": "wavelength", "title": "Wavelength", "description": "Free-space wavelength.", "parameters": schema, "example": {"frequency_ghz": 99}}
    ])

    def compute(selected, params):
        calls.append((selected, params))
        return {"result": {"wavelength_mm": 299.792458 / params["frequency_ghz"]}, "submitted_inputs": dict(params)}

    monkeypatch.setattr(interpreter, "execute_calculator", compute)
    monkeypatch.setattr(interpreter, "_SLOTS", BoundedSemaphore(2))
    return calls, schema


def response(params=None, **changes):
    value = {"calculator": "wavelength", "params": {"frequency_ghz": 2.4} if params is None else params, "questions": []}
    value.update(changes)
    return dumps(value)


@pytest.mark.parametrize("fenced", [False, True])
def test_model_interprets_python_computes_and_receives_schema(catalog, fenced):
    def caller(prompt, system):
        supplied = loads(prompt)
        assert supplied["catalogue"][0]["parameters"] == catalog[1]
        assert "example" not in supplied["catalogue"][0]
        assert supplied["request"] == "wavelength at 2400 MHz"
        assert "Never write code" in system
        raw = response()
        return "```yaml\n" + raw + "\n```" if fenced else raw

    result = interpreter.interpret_calculation("wavelength at 2400 MHz", caller=caller)
    assert result["status"] == "calculated"
    assert result["result"]["wavelength_mm"] == pytest.approx(124.9135241667)
    assert result["interpretation"] == {"mode": "lm", "inputs": {"frequency_ghz": 2.4}}
    assert catalog[0] == [("wavelength", {"frequency_ghz": 2.4})]


def test_missing_values_and_ambiguous_selection_do_not_default(catalog):
    result = interpreter.interpret_calculation("wavelength", caller=lambda *_: response({}))
    assert result["status"] == "needs_input"
    assert result["missing_inputs"] == ["frequency_ghz"]
    assert "GHz" in result["questions"][0]
    result = interpreter.interpret_calculation("calculate it", caller=lambda *_: response({}, calculator=None, questions=["Which quantity?"]))
    assert result["status"] == "needs_input"
    assert not catalog[0]


def test_questions_prevent_execution_even_when_parameters_are_complete(catalog):
    result = interpreter.interpret_calculation("2.4 maybe MHz", caller=lambda *_: response(questions=["Is the frequency in GHz or MHz?"]))
    assert result["status"] == "needs_input"
    assert not catalog[0]


@pytest.mark.parametrize("raw", [
    "Calculate with Python: print(1)", "[]", "{}", "```python\nprint(1)\n```",
    "What is the frequency in GHz?",
    response(calculator="__import__"), response({"frequency_ghz": 2.4, "execute": "anything"}),
    response({"frequency_ghz": "2.4"}), response({"frequency_ghz": True}),
    response({"frequency_ghz": -1}), 'calculator: wavelength\nparams:\n  frequency_ghz: .nan\nquestions: []\n',
    '{"calculator":"wavelength","params":{"frequency_ghz":1e999},"questions":[]}',
    '{"calculator":"wavelength","calculator":null,"params":{},"questions":[]}',
    response(questions="continue"), response(questions=[""], tool="execute"),
    response({}, calculator=None, params_extra={}), response({"frequency_ghz": 2.4}, calculator=None),
    "x" * (interpreter.MAX_RESPONSE_BYTES + 1),
])
def test_invalid_model_data_never_calls_calculator(catalog, raw):
    result = interpreter.interpret_calculation("some request", caller=lambda *_: raw)
    assert result["status"] == "error"
    assert result["code"] == "model_response_invalid"
    assert not catalog[0]


@pytest.mark.parametrize("raw", ["[No LLM configured] anything", "[Ollama error] Connection refused", "[OpenAI error 401] private transport details"])
def test_unreachable_or_unconfigured_provider_is_actionable_without_error_details(catalog, raw):
    result = interpreter.interpret_calculation("wavelength", caller=lambda *_: raw)
    assert result == {"status": "needs_model", "message": interpreter.NEEDS_MODEL_MESSAGE}
    assert not catalog[0]


def test_no_configuration_never_invokes_transport(monkeypatch, catalog):
    monkeypatch.setattr(interpreter, "lm_status", lambda: {"configured": False})
    assert interpreter.interpret_calculation("wavelength")["status"] == "needs_model"
    assert not catalog[0]


@pytest.mark.parametrize("query", [None, "", " ", 22, "q" * 4001])
def test_invalid_user_input_never_invokes_model(query, catalog):
    def caller(*_):
        pytest.fail("Invalid input must not invoke a model")
    assert interpreter.interpret_calculation(query, caller=caller)["status"] == "needs_input"


def test_exception_is_not_exposed(catalog):
    def caller(*_):
        raise RuntimeError("transport detail must stay private")
    assert interpreter.interpret_calculation("wavelength", caller=caller) == {
        "status": "needs_model", "message": interpreter.NEEDS_MODEL_MESSAGE,
    }


def test_timeout_keeps_capacity_reserved_until_calls_finish(monkeypatch, catalog):
    monkeypatch.setattr(interpreter, "CALL_TIMEOUT_SECONDS", 0.01)
    release = Event()

    def caller(*_):
        release.wait(3)
        return response()

    try:
        assert interpreter.interpret_calculation("first", caller=caller)["status"] == "needs_model"
        assert interpreter.interpret_calculation("second", caller=caller)["status"] == "needs_model"
        assert interpreter.interpret_calculation("third", caller=caller)["status"] == "busy"
        assert not catalog[0]
    finally:
        release.set()


@pytest.mark.parametrize("selection, expected_provider, expected_model", [
    (None, "ollama", "selected-model"),
    ({"provider": "ollama", "model": "tool-model"}, "ollama", "tool-model"),
    ({"provider": "remote_ollama", "model": "remote-model"}, "remote_ollama", "remote-model"),
    ({"provider": "none", "model": ""}, None, None),
])
def test_lm_status_is_configuration_only(monkeypatch, selection, expected_provider, expected_model):
    from simulation import llm_handler, remote_llm, runtime_setup

    def selected_tool(tool):
        assert tool == "calculator"
        return selection

    monkeypatch.setattr(runtime_setup, "tool_llm", selected_tool)
    monkeypatch.setattr(llm_handler, "_resolve_provider", lambda: "ollama")
    monkeypatch.setattr(llm_handler, "_resolve_model", lambda _provider: "selected-model")
    monkeypatch.setattr(llm_handler, "list_local_ollama_models", lambda: pytest.fail("Status must not probe models"))
    monkeypatch.setattr(remote_llm, "selected_endpoint", lambda: pytest.fail("Status must not connect to a remote model"))
    monkeypatch.setattr(remote_llm, "selected_models", lambda: pytest.fail("Status must not probe remote models"))
    configured = bool(expected_provider and expected_model)
    assert interpreter.lm_status() == {
        "configured": configured, "provider": expected_provider, "model": expected_model,
        "message": "The selected model will interpret chat inputs; Python performs the calculation."
        if configured else interpreter.NEEDS_MODEL_MESSAGE,
    }


@pytest.mark.parametrize("entry", interpreter.public_catalog(), ids=lambda entry: entry["id"])
def test_real_catalogue_schema_and_dispatch_agree(entry):
    result = interpreter.interpret_calculation(
        "A controlled selector provides explicit inputs for this integration check.",
        caller=lambda *_: dumps({"calculator": entry["id"], "params": entry["example"], "questions": []}),
    )
    assert result["status"] == "calculated", result
    assert result["calculator"] == entry["id"]
    assert result["interpretation"]["inputs"] == result["submitted_inputs"]


@pytest.mark.parametrize("selected,params", [
    ("wavelength_freq", {}),
    ("filter_synthesis", {"filter_type": "bandpass", "response": "butterworth", "order": 3, "freq_ghz": 2.4}),
])
def test_conditional_or_alternative_missing_inputs_require_clarification(selected, params):
    result = interpreter.interpret_calculation("Incomplete request", caller=lambda *_: response(params, calculator=selected))
    assert result["status"] == "needs_input"
    assert result["questions"]


def test_observed_ollama_missing_frequency_envelope_surfaces_its_question(monkeypatch):
    def caller(prompt, system):
        assert 'YAML envelope is mandatory even when the request is incomplete' in system
        assert 'missing parameter keys entirely (do not insert null)' in system
        assert loads(prompt)['request'] == 'Calculate free space path loss over 100 meters.'
        return '```yaml\n' + dumps({
            'calculator': 'free_space_path_loss', 'params': {'distance_m': 100.0},
            'questions': ['What is the frequency at which you want to calculate the free space path loss (in GHz)?'],
        }) + '\n```'

    monkeypatch.setattr(interpreter, 'execute_calculator', lambda *_: pytest.fail('Missing frequency must never calculate'))
    result = interpreter.interpret_calculation('Calculate free space path loss over 100 meters.', caller=caller)
    assert result['status'] == 'needs_input'
    assert result['missing_inputs'] == ['freq_ghz']
    assert result['message'] == result['questions'][0]
    assert 'frequency' in result['message'] and 'GHz' in result['message']
