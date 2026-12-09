from __future__ import annotations

from dataclasses import dataclass
from metaclaw_core import external_json
from metaclaw_core.yaml_io import loads, dumps
import os
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.parse import urlparse
from urllib.request import Request, urlopen


Transport = Callable[[str, bytes, Mapping[str, str], float], bytes]
MAX_RESPONSE_BYTES = 1_048_576
CONTEXT_KEYS = ("scope", "physics", "kind", "sentence", "surrounding_text", "description")


def _default_transport(url: str, body: bytes, headers: Mapping[str, str], timeout_s: float) -> bytes:
    request = Request(url, data=body, headers=dict(headers), method="POST")
    with urlopen(request, timeout=timeout_s) as response:  # noqa: S310 - endpoint is administrator configuration
        payload = response.read(MAX_RESPONSE_BYTES + 1)
    if len(payload) > MAX_RESPONSE_BYTES:
        raise ValueError("Ollama response exceeded the terminology selector size limit")
    return payload


def _safe_context(context: Mapping[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key in CONTEXT_KEYS:
        value = context.get(key)
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, (str, int, float)):
            safe[key] = str(value)[:2_000]
        elif isinstance(value, (list, tuple)):
            safe[key] = [str(item)[:500] for item in value[:20]]
    return safe


def _selection_from_content(content: Any, allowed: set[str]) -> Optional[str]:
    if isinstance(content, str):
        text = content.strip()
        if text in allowed:
            return text
        try:
            content = loads(text, max_bytes=MAX_RESPONSE_BYTES)
        except (TypeError, ValueError):
            return None
    if not isinstance(content, Mapping) or set(content) != {"canonical_id"}:
        return None
    selected = content.get("canonical_id")
    return selected if isinstance(selected, str) and selected in allowed else None


@dataclass(frozen=True)
class OllamaCandidateSelector:
    """Constrained ambiguity selector for a configured Ollama endpoint.

    The model never creates mappings. Its response is accepted only when it is
    one of the canonical IDs supplied by :class:`TerminologyRegistry`.
    """

    base_url: str = "http://127.0.0.1:11434"
    model: str = "gemma3:1b"
    timeout_s: float = 8.0
    api_key: str = ""
    transport: Transport = _default_transport

    def __post_init__(self) -> None:
        base_url = self.base_url.strip().rstrip("/")
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("OLLAMA_BASE_URL must be an HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("OLLAMA_BASE_URL must not contain credentials, a query, or a fragment")
        if not self.model.strip() or len(self.model) > 256:
            raise ValueError("OLLAMA_MODEL must be a non-empty model identifier")
        if not 0.1 <= self.timeout_s <= 60.0:
            raise ValueError("Ollama terminology timeout must be between 0.1 and 60 seconds")
        object.__setattr__(self, "base_url", base_url)
        object.__setattr__(self, "model", self.model.strip())

    @classmethod
    def from_environment(
        cls,
        environ: Optional[Mapping[str, str]] = None,
        *,
        transport: Transport = _default_transport,
    ) -> "OllamaCandidateSelector":
        env = os.environ if environ is None else environ
        timeout_text = str(env.get("METACLAW_TERMINOLOGY_MODEL_TIMEOUT_S", "8")).strip()
        try:
            timeout_s = float(timeout_text)
        except ValueError as exc:
            raise ValueError("METACLAW_TERMINOLOGY_MODEL_TIMEOUT_S must be numeric") from exc
        return cls(
            base_url=str(env.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")),
            model=str(env.get("OLLAMA_MODEL", "gemma3:1b")),
            timeout_s=timeout_s,
            api_key=str(env.get("OLLAMA_API_KEY", "")),
            transport=transport,
        )

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/chat" if self.base_url.endswith("/api") else f"{self.base_url}/api/chat"

    def __call__(
        self,
        term: str,
        solver: str,
        candidates: Sequence[Mapping[str, Any]],
        context: Mapping[str, Any],
    ) -> Optional[str]:
        candidate_payload = []
        allowed: set[str] = set()
        for item in candidates:
            canonical_id = item.get("id")
            if not isinstance(canonical_id, str) or not canonical_id:
                continue
            allowed.add(canonical_id)
            candidate_payload.append(
                {
                    "canonical_id": canonical_id,
                    "label": str(item.get("label") or "")[:500],
                    "parent": str(item.get("parent") or "")[:500],
                    "kind": str(item.get("kind") or "")[:200],
                    "description": str(item.get("description") or "")[:1_000],
                }
            )
        if not allowed:
            return None

        task = {
            "term": term[:1_000],
            "source_solver": solver[:200],
            "context": _safe_context(context),
            "candidates": candidate_payload,
        }
        body = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0, "num_predict": 80},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Select exactly one supplied canonical_id only when the context resolves the ambiguity. "
                        "Return one YAML mapping, canonical_id: <supplied id>. Never invent an ID."
                    ),
                },
                {"role": "user", "content": dumps(task, sort_keys=True)},
            ],
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        raw = self.transport(
            self.endpoint,
            external_json.dumps(body).encode("utf-8"),
            headers,
            self.timeout_s,
        )
        response = external_json.loads(raw, max_bytes=MAX_RESPONSE_BYTES)
        message = response.get("message") if isinstance(response, Mapping) else None
        content = message.get("content") if isinstance(message, Mapping) else None
        return _selection_from_content(content, allowed)


def select_with_configured_ollama(
    term: str,
    solver: str,
    candidates: Sequence[Mapping[str, Any]],
    context: Mapping[str, Any],
) -> Optional[str]:
    """Lazily call Ollama so exact deterministic translations incur no model I/O."""

    return OllamaCandidateSelector.from_environment()(term, solver, candidates, context)
