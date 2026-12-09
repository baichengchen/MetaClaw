"""Synthetic provider payloads only; no credentials, saved settings, or inference."""

from concurrent.futures import ThreadPoolExecutor
import io
import json
import sys
import threading
from types import SimpleNamespace
import urllib.error

import pytest

from simulation import llm_handler, provider_settings, runtime_setup


@pytest.fixture(autouse=True)
def isolated_provider(monkeypatch):
    monkeypatch.setattr(llm_handler, "_env", lambda _name: "")
    monkeypatch.setattr(provider_settings, "environment_snapshot", lambda: {})
    monkeypatch.setattr(runtime_setup, "tool_llm", lambda tool: {"provider": "ollama", "model": "arbitrary-test:model"})
    token = llm_handler._LLM_TEMPLATE_METADATA.set(None)
    yield
    llm_handler._LLM_TEMPLATE_METADATA.reset(token)


def response(text='message = "ready"', *, reason="stop", usage=None):
    return io.BytesIO(json.dumps({
        "choices": [{"message": {"content": text}, "finish_reason": reason}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 7} if usage is None else usage,
    }).encode())


def test_template_routes_saved_model_and_only_scopes_ollama_fast_options(monkeypatch):
    requests = []
    def opened(request):
        requests.append(json.loads(request.data))
        return response()
    monkeypatch.setattr(llm_handler, "_open_provider_request", opened)
    assert llm_handler.call_tool_llm_template("antenna", "context", "template") == 'message = "ready"'
    assert llm_handler.call_tool_llm("antenna", "ordinary", "system") == 'message = "ready"'
    first, ordinary = requests
    assert first["model"] == ordinary["model"] == "arbitrary-test:model"
    assert first["reasoning_effort"] == "none" and first["max_tokens"] == 768
    assert "reasoning_effort" not in ordinary and ordinary["max_tokens"] == 1000
    assert "response_format" not in first
    assert first["messages"] == [{"role": "system", "content": "template"}, {"role": "user", "content": "context"}]
    assert llm_handler._LLM_TEMPLATE_PROFILE.get() is None
    metadata = llm_handler.last_template_call_metadata()
    assert metadata["provider"] == "ollama" and metadata["model"] == "arbitrary-test:model"
    assert metadata["finish_reason"] == "stop" and metadata["output_tokens"] == 7
    assert metadata["elapsed_seconds"] >= 0 and metadata["status"] == "completed"
    assert "ready" not in str(metadata) and "context" not in str(metadata)


@pytest.mark.parametrize("provider", ["openai", "ollama", "groq", "deepseek", "gemini", "mistral", "bedrock"])
def test_all_openai_compatible_providers_use_model_neutral_text_template(monkeypatch, provider):
    observed = []
    def delegate(tool, prompt, system):
        observed.append(llm_handler._build_openai_payload(provider, prompt, system, "any-future-model"))
        return 'message = "ready"'
    monkeypatch.setattr(llm_handler, "call_tool_llm", delegate)
    llm_handler.call_tool_llm_template("antenna", "context", "TOML template")
    payload = observed[0]
    assert payload["model"] == "any-future-model"
    assert "response_format" not in payload and "format" not in payload
    assert ("reasoning_effort" in payload) == (provider == "ollama")
    assert payload.get("max_completion_tokens", payload.get("max_tokens")) == 768


def test_existing_reasoning_model_allowance_is_preserved(monkeypatch):
    def delegate(*_args):
        payload = llm_handler._build_openai_payload("openai", "context", "template", "gpt-5-mini")
        assert payload["max_completion_tokens"] == 4096
        assert "temperature" not in payload and "reasoning_effort" not in payload
        return "ok"
    monkeypatch.setattr(llm_handler, "call_tool_llm", delegate)
    assert llm_handler.call_tool_llm_template("antenna", "context", "template") == "ok"


def rejected(code, body):
    return urllib.error.HTTPError("http://localhost:11434/v1/chat/completions", code, "test rejection", {}, io.BytesIO(body.encode()))


@pytest.mark.parametrize("reason", ["reasoning_effort is not supported by this model", "invalid value for reasoning_effort: none", "reasoning_effort must be one of low, medium, high"])
def test_explicit_unsupported_ollama_thinking_field_retries_once(monkeypatch, reason):
    payloads = []
    def opened(request):
        payloads.append(json.loads(request.data))
        if len(payloads) == 1:
            raise rejected(400, json.dumps({"error": reason}))
        return response()
    monkeypatch.setattr(llm_handler, "_open_provider_request", opened)
    assert llm_handler.call_tool_llm_template("antenna", "context", "template") == 'message = "ready"'
    assert len(payloads) == 2 and "reasoning_effort" in payloads[0] and "reasoning_effort" not in payloads[1]
    assert llm_handler.last_template_call_metadata()["optional_parameter_fallback"] is True


@pytest.mark.parametrize("code,body", [(400, "invalid model"), (400, "invalid prompt mentioning reasoning_effort"), (401, "reasoning_effort unsupported"), (429, "reasoning_effort unsupported"), (500, "reasoning_effort unsupported")])
def test_other_provider_errors_never_retry_or_leak_response(monkeypatch, code, body):
    calls = []
    def opened(request):
        calls.append(request)
        raise rejected(code, body + " synthetic-private-fixture")
    monkeypatch.setattr(llm_handler, "_open_provider_request", opened)
    result = llm_handler.call_tool_llm_template("antenna", "context", "template")
    assert len(calls) == 1
    assert "error" in result and "synthetic-private-fixture" not in result


def test_unsupported_field_can_only_retry_once(monkeypatch):
    calls = []
    def opened(request):
        calls.append(request)
        raise rejected(422, "unknown field reasoning_effort")
    monkeypatch.setattr(llm_handler, "_open_provider_request", opened)
    assert "error" in llm_handler.call_tool_llm_template("antenna", "context", "template")
    assert len(calls) == 2


def test_expired_deadline_prevents_optional_retry(monkeypatch):
    tick = [10.0]
    calls = []
    monkeypatch.setattr(llm_handler.time, "monotonic", lambda: tick[0])
    def opened(request):
        calls.append(request)
        tick[0] = 12.0
        raise rejected(400, "unknown reasoning_effort field")
    monkeypatch.setattr(llm_handler, "_open_provider_request", opened)
    assert "error" in llm_handler.call_tool_llm_template("antenna", "context", "template", timeout_seconds=1)
    assert len(calls) == 1


def test_remaining_budget_is_used_for_transport_and_profile_resets(monkeypatch):
    waits = []
    class Opener:
        def open(self, request, timeout):
            waits.append(timeout)
            return response()
    monkeypatch.setattr(llm_handler.urllib.request, "build_opener", lambda *_args: Opener())
    llm_handler.call_tool_llm_template("antenna", "context", "template", timeout_seconds=3)
    llm_handler.call_tool_llm("antenna", "context", "template")
    assert 0 < waits[0] <= 3 and waits[1] == 45


@pytest.mark.parametrize("reason", ["length", "max_tokens", "model_context_window_exceeded"])
def test_provider_declared_truncation_never_returns_partial_template(monkeypatch, reason):
    monkeypatch.setattr(llm_handler, "_open_provider_request", lambda _request: response('message = "truncated', reason=reason))
    with pytest.raises(llm_handler.TemplateLLMResponseIncomplete, match="output limit"):
        llm_handler.call_tool_llm_template("antenna", "context", "template")
    assert llm_handler.last_template_call_metadata()["status"] == "incomplete"
    assert llm_handler._LLM_TEMPLATE_PROFILE.get() is None
    assert llm_handler.call_tool_llm("antenna", "context", "template") == 'message = "truncated'


def test_concurrent_ordinary_calls_do_not_inherit_template_profile(monkeypatch):
    barrier = threading.Barrier(2)
    def opened(request):
        payload = json.loads(request.data)
        barrier.wait(timeout=3)
        return response(json.dumps(payload))
    monkeypatch.setattr(llm_handler, "_open_provider_request", opened)
    with ThreadPoolExecutor(max_workers=2) as pool:
        fast = pool.submit(llm_handler.call_tool_llm_template, "antenna", "fast", "template")
        normal = pool.submit(llm_handler.call_tool_llm, "antenna", "normal", "template")
        assert json.loads(fast.result())["reasoning_effort"] == "none"
        assert "reasoning_effort" not in json.loads(normal.result())


def test_profile_restores_on_delegate_exception(monkeypatch):
    def fail(*_args):
        raise RuntimeError("test failure")
    monkeypatch.setattr(llm_handler, "call_tool_llm", fail)
    with pytest.raises(RuntimeError, match="test failure"):
        llm_handler.call_tool_llm_template("antenna", "context", "template")
    assert llm_handler._LLM_TEMPLATE_PROFILE.get() is None
    assert llm_handler.last_template_call_metadata()["status"] == "failed"


def test_valid_table_first_toml_is_not_reported_as_provider_error(monkeypatch):
    monkeypatch.setattr(llm_handler, "_open_provider_request", lambda _request: response('[proposal]\nlengthMm = 10'))
    assert llm_handler.call_tool_llm_template("antenna", "context", "template") == '[proposal]\nlengthMm = 10'
    assert llm_handler.last_template_call_metadata()["status"] == "completed"


@pytest.mark.parametrize("timeout", [0, -1, 61, True, float("inf"), float("nan"), "30"])
def test_invalid_timeout_is_rejected_before_dispatch(monkeypatch, timeout):
    monkeypatch.setattr(llm_handler, "call_tool_llm", lambda *_args: pytest.fail("must not dispatch"))
    with pytest.raises(ValueError, match="timeout_seconds"):
        llm_handler.call_tool_llm_template("antenna", "context", "template", timeout_seconds=timeout)


def test_claude_text_response_and_safe_usage_metadata(monkeypatch):
    monkeypatch.setattr(runtime_setup, "tool_llm", lambda _tool: {"provider": "claude", "model": "arbitrary-claude"})
    monkeypatch.setattr(llm_handler, "_env", lambda name: "synthetic-test-key" if name == "ANTHROPIC_API_KEY" else "")
    payloads = []
    def opened(request):
        payloads.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"content": [{"type": "text", "text": 'message = "ready"'}], "stop_reason": "end_turn", "usage": {"input_tokens": 5, "output_tokens": 3}}).encode())
    monkeypatch.setattr(llm_handler, "_open_provider_request", opened)
    assert llm_handler.call_tool_llm_template("antenna", "context", "template") == 'message = "ready"'
    assert payloads[0]["max_tokens"] == 768 and "thinking" not in payloads[0]
    metadata = llm_handler.last_template_call_metadata()
    assert metadata["provider"] == "claude" and metadata["output_tokens"] == 3
    assert "synthetic-test-key" not in str(metadata)


def test_metadata_rejects_unbounded_or_untrusted_provider_fields(monkeypatch):
    monkeypatch.setattr(llm_handler, "_open_provider_request", lambda _request: response(reason="synthetic-private-fixture", usage={"prompt_tokens": "synthetic-private-fixture", "completion_tokens": 10 ** 30, "raw_response": "private"}))
    llm_handler.call_tool_llm_template("antenna", "context", "template")
    metadata = llm_handler.last_template_call_metadata()
    assert metadata["finish_reason"] == "unknown"
    assert "input_tokens" not in metadata and "output_tokens" not in metadata
    assert "private" not in str(metadata)


def test_bedrock_converse_template_keeps_text_api_and_single_deadline(monkeypatch):
    monkeypatch.setattr(runtime_setup, "tool_llm", lambda _tool: {"provider": "bedrock", "model": "arbitrary-bedrock"})
    observed = {}
    class Config:
        def __init__(self, **kwargs):
            observed["config"] = kwargs
    class Client:
        def converse(self, **kwargs):
            observed["request"] = kwargs
            return {"output": {"message": {"content": [{"text": 'message = "ready"'}]}}, "stopReason": "end_turn", "usage": {"inputTokens": 5, "outputTokens": 3}}
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=lambda *_args, **_kwargs: Client()))
    monkeypatch.setitem(sys.modules, "botocore.config", SimpleNamespace(Config=Config))
    assert llm_handler.call_tool_llm_template("antenna", "context", "template", timeout_seconds=4) == 'message = "ready"'
    assert observed["request"]["inferenceConfig"]["maxTokens"] == 768
    assert observed["config"]["retries"] == {"total_max_attempts": 1}
    assert 0 < observed["config"]["read_timeout"] <= 4
    assert llm_handler.last_template_call_metadata()["finish_reason"] == "end_turn"
