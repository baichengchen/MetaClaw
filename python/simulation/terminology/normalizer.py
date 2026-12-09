from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from .registry import TerminologyRegistry, TerminologyResult, get_default_registry


CandidateSelector = Callable[[str, str, Sequence[Mapping[str, Any]], Mapping[str, Any]], Optional[str]]


@dataclass
class ContextualNormalizer:
    """Deterministic-first normalizer with an optional constrained model hook.

    A local Ollama model or a future compact classifier may select only one of
    the candidate canonical IDs emitted by the registry. It cannot invent a
    mapping or bypass version/equivalence checks.
    """

    registry: TerminologyRegistry
    selector: Optional[CandidateSelector] = None

    def normalize(
        self,
        term: str,
        *,
        solver: str,
        target: str = "canonical",
        context: Optional[Mapping[str, Any]] = None,
        version: Optional[str] = None,
        target_version: Optional[str] = None,
        strict: bool = True,
        representation: str = "term",
    ) -> TerminologyResult:
        context_payload: Dict[str, Any] = dict(context or {})
        result = self.registry.translate(
            term,
            source=solver,
            target=target,
            context=context_payload,
            source_version=version,
            target_version=target_version,
            strict=strict,
            representation=representation,
        )
        if result.status != "ambiguous" or self.selector is None:
            return result
        allowed = {str(item.get("id")) for item in result.candidates}
        try:
            selected = self.selector(term, result.source, result.candidates, context_payload)
        except Exception:
            result.losses.append(
                {
                    "code": "model_selection_failed",
                    "severity": "error",
                    "message": "The optional contextual model failed; the deterministic ambiguity was preserved.",
                }
            )
            return result
        if not selected or selected not in allowed:
            result.losses.append(
                {
                    "code": "invalid_model_selection",
                    "severity": "error",
                    "message": "The contextual model did not select one of the registry-provided canonical candidates.",
                }
            )
            return result
        resolved = self.registry.translate(
            term,
            source=solver,
            target=target,
            context={**context_payload, "canonical_prefix": selected},
            source_version=version,
            target_version=target_version,
            strict=strict,
            representation=representation,
        )
        resolved.round_trip_safe = False
        resolved.losses.append(
            {
                "code": "model_disambiguated",
                "severity": "info",
                "message": "A constrained contextual model selected among deterministic registry candidates.",
            }
        )
        return resolved


def get_default_normalizer(*, selector: Optional[CandidateSelector] = None) -> ContextualNormalizer:
    return ContextualNormalizer(get_default_registry(), selector=selector)
