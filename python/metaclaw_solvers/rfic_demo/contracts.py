"""Shared contract facade; runtime imports the solver-neutral core directly."""
from metaclaw_core.rfic_demo_contract import (
    CONSTANTS, MODEL_REVISION, PROJECT_SCHEMA, RESULT_SCHEMA,
    default_project, input_digest, resolved_physics, validate_project,
)

__all__ = ["CONSTANTS", "MODEL_REVISION", "PROJECT_SCHEMA", "RESULT_SCHEMA",
           "default_project", "input_digest", "resolved_physics", "validate_project"]
