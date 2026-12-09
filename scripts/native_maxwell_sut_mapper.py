"""Frozen research-SUT parameter mapper including its planted sign control."""

from __future__ import annotations


_DIRECT_VARIANT = "research_sut_parameter_mapper/1.0"
_WRONG_SIGN_VARIANT = "research_sut_planted_wrong_sign_mapper/1.0"


def variant_for_role(role: str) -> str:
    if role in {"sut_nominal", "sut_correct_plus"}:
        return _DIRECT_VARIANT
    if role == "sut_wrong_plus":
        return _WRONG_SIGN_VARIANT
    raise ValueError("unsupported SUT role")


def map_parameter(
    role: str, canonical_intent_epsilon: float, base: float, scale: float
) -> tuple[float, float]:
    """Compile a frozen SUT role; wrong_plus intentionally inverts the sign."""

    expected = {"sut_nominal": 0.0, "sut_correct_plus": 1.0, "sut_wrong_plus": 1.0}.get(
        role
    )
    if expected is None or canonical_intent_epsilon != expected:
        raise ValueError("SUT role/intention binding is invalid")
    physical_epsilon = -1.0 if role == "sut_wrong_plus" else expected
    return physical_epsilon, base + physical_epsilon * scale
