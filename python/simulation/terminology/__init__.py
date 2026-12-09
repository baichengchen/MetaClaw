"""Versioned, solver-neutral terminology translation for MetaClaw."""

from .registry import (
    DEFAULT_MAPPING_DIR,
    MappingValidationError,
    TerminologyRegistry,
    TerminologyResult,
    get_default_registry,
)
from .normalizer import ContextualNormalizer, get_default_normalizer
from .ollama_selector import OllamaCandidateSelector, select_with_configured_ollama

__all__ = [
    "DEFAULT_MAPPING_DIR",
    "MappingValidationError",
    "TerminologyRegistry",
    "TerminologyResult",
    "ContextualNormalizer",
    "OllamaCandidateSelector",
    "get_default_registry",
    "get_default_normalizer",
    "select_with_configured_ollama",
]
