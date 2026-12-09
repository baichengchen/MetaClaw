"""Prompt skill for an LLM-generated HFSS capacitive touch sensor setup.

This module intentionally contains only prompt construction. It does not
execute LLM-generated PyAEDT code; callers should pass the returned prompt to
the internal code-generation LLM and review the generated script before
execution.
"""

from __future__ import annotations

from typing import Any, Mapping


SKILL_KEY = "capacitive_touch_sensor"
LABEL = "Capacitive Touch Sensor LLM-to-HFSS"

CAPACITIVE_TOUCH_SENSOR_HFSS_SYSTEM_PROMPT = """You are MetaClaw's local fine-tuned Gemma model for capacitive touch sensor generation.

Use your learned MetaClaw HFSS/PyAEDT conventions. The user prompt will provide only the physical parameters and dimensions for the design."""


DEFAULT_USER_PROMPT = """Create the capacitive touch sensor using the supplied physical parameters and dimensions."""


DEFAULT_PARAMETERS = {
    "substrate_length_mm": 40.0,
    "substrate_width_mm": 25.0,
    "substrate_thickness_mm": 2.0,
    "pad_length_mm": 14.0,
    "pad_width_mm": 8.0,
    "pad_thickness_mm": 0.4,
    "gap_mm": 1.0,
    "vacuum_padding_mm": 20.0,
    "pla_epsilon_r": 2.7,
    "conductive_pla_conductivity_s_per_m": 100.0,
    "sweep_start_mhz": 10.0,
    "sweep_stop_mhz": 100.0,
}


def _coerce_overrides(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    result = dict(DEFAULT_PARAMETERS)
    for key, value in dict(overrides or {}).items():
        if value in (None, ""):
            continue
        if key not in result:
            continue
        try:
            result[key] = float(value)
        except (TypeError, ValueError):
            result[key] = value
    return result


def build_user_prompt(overrides: Mapping[str, Any] | None = None) -> str:
    """Return the task prompt paired with the fixed system prompt."""

    params = _coerce_overrides(overrides)
    lines = [
        DEFAULT_USER_PROMPT,
        "",
        "Use these concrete parameter values:",
    ]
    for key in sorted(params):
        lines.append(f"- {key}: {params[key]}")
    return "\n".join(lines)


def build_prompt_bundle(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the full prompt bundle consumed by MetaClaw's prompt backend."""

    params = _coerce_overrides(overrides)
    return {
        "skill_key": SKILL_KEY,
        "label": LABEL,
        "target": "hfss_pyaedt",
        "system_prompt": CAPACITIVE_TOUCH_SENSOR_HFSS_SYSTEM_PROMPT,
        "user_prompt": build_user_prompt(params),
        "parameters": params,
    }


def skill_metadata() -> dict[str, Any]:
    """Small metadata surface for registry/debug screens."""

    return {
        "key": SKILL_KEY,
        "label": LABEL,
        "engine": "llm_hfss",
        "target": "hfss_pyaedt",
        "description": "LLM prompt template for a 3D-printed capacitive touch sensor in HFSS.",
        "parameters": dict(DEFAULT_PARAMETERS),
    }
