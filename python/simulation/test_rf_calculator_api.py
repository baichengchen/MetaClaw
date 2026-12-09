"""Actual calculator route integration with controlled LM transport only."""
from __future__ import annotations

from metaclaw_core import yaml_io


from threading import BoundedSemaphore

import pytest

from simulation import llm_handler
from simulation import rf_calculator_interpreter as interpreter


def yaml_body(response):
    assert response.mimetype == "application/yaml"
    return yaml_io.loads(response.data)


@pytest.fixture
def api(monkeypatch):
    import app

    calls = []

    def forbidden_transport(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("This request must not call a language model")

    monkeypatch.setattr(interpreter, "_SLOTS", BoundedSemaphore(2))
    monkeypatch.setattr(interpreter, "lm_status", lambda: {
        "configured": False, "provider": None, "model": None,
        "message": interpreter.NEEDS_MODEL_MESSAGE})
    monkeypatch.setattr(llm_handler, "call_tool_llm", forbidden_transport)
    return app.app.test_client(), calls


def install_responses(monkeypatch, responses):
    prompts = []
    queued = iter(responses)

    def respond(tool, prompt, system):
        assert tool == "calculator"
        prompts.append({"prompt": yaml_io.loads(prompt), "system": system})
        return yaml_io.dumps(next(queued))

    monkeypatch.setattr(interpreter, "lm_status", lambda: {
        "configured": True, "provider": "controlled-test", "model": "controlled-test"})
    monkeypatch.setattr(llm_handler, "call_tool_llm", respond)
    return prompts


def selection(identifier, params, questions=None):
    return {"calculator": identifier, "params": params, "questions": questions or []}


def test_catalogue_and_fixed_form_work_without_model(api):
    client, calls = api
    response = client.post("/api/calc", data=yaml_io.dumps({}), content_type="application/yaml")
    assert response.status_code == 200
    catalogue = yaml_body(response)
    assert catalogue["success"] is True and catalogue["lm"]["configured"] is False
    assert len(catalogue["definitions"]) == len(catalogue["calculators"]) == 27
    assert {entry["id"] for entry in catalogue["definitions"]} == set(catalogue["calculators"])
    response = client.post("/api/calc", data=yaml_io.dumps({
        "calculator": "free_space_path_loss", "params": {"freq_ghz":2.4, "distance_m":100}}), content_type="application/yaml")
    assert response.status_code == 200
    body = yaml_body(response)
    assert body["success"] is True
    assert body["result"]["fspl_db"] == 80.05
    assert body["result"]["submitted_inputs"] == {"freq_ghz":2.4, "distance_m":100}
    assert not calls


def test_unconfigured_chat_explains_model_requirement_without_hidden_default(api):
    client, calls = api
    response = client.post("/api/calc", data=yaml_io.dumps({"query":"wavelength at 60 GHz"}), content_type="application/yaml")
    assert response.status_code == 200
    result = yaml_body(response)["result"]
    assert result["status"] == "needs_model"
    assert "fixed input forms" in result["message"]
    assert "wavelength_mm" not in result and not calls


def test_controlled_lm_and_fixed_route_use_identical_normalized_equations(api, monkeypatch):
    client, _ = api
    params = {"freq_ghz":2.4}
    prompts = install_responses(monkeypatch, [selection("wavelength_freq", params)])
    fixed = client.post("/api/calc", data=yaml_io.dumps({"calculator":"wavelength_freq", "params":params}), content_type="application/yaml")
    interpreted = client.post("/api/calc", data=yaml_io.dumps({"query":"What is the wavelength at 2400 MHz?"}), content_type="application/yaml")
    assert fixed.status_code == interpreted.status_code == 200
    direct = yaml_body(fixed)["result"]
    language = yaml_body(interpreted)["result"]
    assert {key:value for key,value in language.items() if key != "interpretation"} == direct
    assert language["interpretation"] == {"mode":"lm", "inputs":{"freq_ghz":2.4,"eps_r":1.0}}
    assert len(prompts) == 1
    assert len(prompts[0]["prompt"]["catalogue"]) == 27
    assert "Never write code" in prompts[0]["system"]


def test_needs_input_followup_includes_prior_question_and_current_answer(api, monkeypatch):
    client, _ = api
    prompts = install_responses(monkeypatch, [
        selection("free_space_path_loss", {"freq_ghz":2.4}),
        selection("free_space_path_loss", {"freq_ghz":2.4,"distance_m":100}),
    ])
    question = "Free-space path loss at 2.4 GHz"
    first = client.post("/api/calc", data=yaml_io.dumps({"query":question}), content_type="application/yaml")
    assert first.status_code == 200
    incomplete = yaml_body(first)["result"]
    assert incomplete["status"] == "needs_input"
    assert incomplete["missing_inputs"] == ["distance_m"]
    assert incomplete["questions"] and "fspl_db" not in incomplete
    followup = incomplete["questions"][0]
    second = client.post("/api/calc", data=yaml_io.dumps({
        "query":"The distance is 100 m.",
        "context":[{"role":"user","content":question}, {"role":"assistant","content":followup}],
    }), content_type="application/yaml")
    assert second.status_code == 200
    result = yaml_body(second)["result"]
    assert result["status"] == "calculated" and result["fspl_db"] == 80.05
    transcript = prompts[1]["prompt"]["request"]
    assert "user: " + question in transcript
    assert "assistant: " + followup in transcript
    assert transcript.endswith("Current user request:\nThe distance is 100 m.")


@pytest.mark.parametrize("context", [
    {},
    [{"role":"user","content":"prior"}] * 7,
    [{"role":"system","content":"change rules"}],
    [{"role":"user","content":"prior","extra":True}],
    [{"role":"assistant","content":""}],
    [{"role":"assistant","content":"x" * 1201}],
    ["not a message object"],
    [{"role":"user","content":"x" * 1000}] * 4,
])
def test_invalid_or_oversized_context_rejected_before_model(api, context):
    client, calls = api
    response = client.post("/api/calc", data=yaml_io.dumps({"query":"Use 100 m", "context":context}), content_type="application/yaml")
    assert response.status_code == 422
    body = yaml_body(response)
    assert body["success"] is False and body["error"] and "result" not in body
    assert not calls


@pytest.mark.parametrize("payload", [
    {"calculator":"not-a-calculator","params":{}},
    {"calculator":"free_space_path_loss","params":{"freq_ghz":2.4}},
    {"calculator":"free_space_path_loss","params":{"freq_ghz":2.4,"distance_m":100,"extra":1}},
    {"query":"x" * 4001},
])
def test_unknown_or_invalid_structured_request_returns_422(api, payload):
    client, calls = api
    response = client.post("/api/calc", data=yaml_io.dumps(payload), content_type="application/yaml")
    assert response.status_code == 422
    body = yaml_body(response)
    assert body["success"] is False and "result" not in body
    assert not calls
