"""Public package API for MetaClaw's reduced-order transfer-matrix model."""

from .api import (
    EVALUATION_SCHEMA,
    SCIENTIFIC_SCOPE,
    TMMEvaluation,
    candidate_vector_size,
    evaluate_candidate,
    load_config,
)
from .config import GlobalConfig, LayerConfig, MaterialProperty, OptimizationConfig, TMMLayers
from .scope import (
    CAPABILITY_SCOPE_SCHEMA,
    SUPPORTED_COMPLEX_TRACES,
    capability_scope_json,
    capability_scope_yaml,
    get_capability_scope,
)

__all__ = [
    "CAPABILITY_SCOPE_SCHEMA",
    "EVALUATION_SCHEMA",
    "SCIENTIFIC_SCOPE",
    "SUPPORTED_COMPLEX_TRACES",
    "GlobalConfig",
    "LayerConfig",
    "MaterialProperty",
    "OptimizationConfig",
    "TMMLayers",
    "TMMEvaluation",
    "candidate_vector_size",
    "capability_scope_json",
    "capability_scope_yaml",
    "evaluate_candidate",
    "get_capability_scope",
    "load_config",
]
