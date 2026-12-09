"""Frozen evaluator-side parameter mapper for local TE10 native cases."""

from __future__ import annotations


ASSEMBLY_VARIANT_ID = "independent_evaluator_parameter_mapper/1.0"
_ROLE_EPSILONS = {
    "evaluator_nominal_a": 0.0,
    "evaluator_nominal_b": 0.0,
    "evaluator_minus_coarse": -1.0,
    "evaluator_plus_coarse": 1.0,
    "evaluator_minus_fine": -0.5,
    "evaluator_plus_fine": 0.5,
}


def map_parameter(
    role: str, canonical_intent_epsilon: float, base: float, scale: float
) -> tuple[float, float]:
    """Compile an evaluator intent through the reviewed direct mapping."""

    expected = _ROLE_EPSILONS.get(role)
    if expected is None or canonical_intent_epsilon != expected:
        raise ValueError("evaluator role/intention binding is invalid")
    return expected, base + expected * scale
