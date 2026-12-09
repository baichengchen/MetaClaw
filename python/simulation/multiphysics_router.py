from __future__ import annotations

from metaclaw_core import yaml_io
import re
from collections.abc import Mapping
from typing import Any, Dict, Optional

try:
    from .multiphysics_fewshots import build_multiphysics_fewshot_section
except ImportError:  # pragma: no cover - supports direct execution from python/simulation
    from multiphysics_fewshots import build_multiphysics_fewshot_section


ELECTROMECH_SYSTEM_PROMPT = (
    """You are MetaClaw's electromechanical and multi-physics payload planner.

Generate a physical CAD body and a PyAEDT/HFSS handoff plan from the user's physical parameters.
Return exactly two fenced YAML payload blocks and no prose. Never emit Python or executable code:

Rules:
- The cadquery block is a YAML payload for MetaClaw's /api/generate_cad endpoint.
- The cadquery shape value must be exactly one of "button", "cylinder", or "box".
- Choose one shape. Never output union placeholders such as "button|cylinder|box".
- Never copy schema examples, choices, or placeholder text as literal values.
- The pyaedt block is strict YAML data that references {{STEP_FILE}} and declares RF traces.
- Do not include boilerplate Ansys setup unless it is specific to the requested geometry or RF traces.
- Use millimeters for dimensions.
- Treat "retro reflector" and "retro-reflective" as a millimeter-wave reflective surface: include RF trace metadata for a 60 GHz retro-reflective pattern when the request says 60 GHz.
- Treat "latching switch" as a physical electromechanical button/plunger mechanism with two stable states, while still using the supported shape key "button" unless a box/cylinder is clearly requested.
- For "give me a retro reflector at 60 ghz that acts as a latching switch", interpret the concept as an original 60 GHz retro-reflective latching button: Van Atta-style or metasurface retro-reflector on the top plunger face, latched and unlatched stable states, line-of-sight button travel, and different radar range-spectrum signatures for state classification.
"""
    + "\n"
    + build_multiphysics_fewshot_section()
    + "\n\nFinal answer format: output exactly one cadquery fenced block and one pyaedt fenced block for the actual user request, with no extra prose.\n"
)


CAD_BLOCK_ALIASES = ("cadquery-yaml", "cadquery", "cadquery-json", "cad")
PYAEDT_BLOCK_ALIASES = ("pyaedt-yaml", "pyaedt", "pyaedt-json", "hfss", "pyaedt-python")
VALID_CAD_SHAPES = {"button", "cylinder", "box"}
RF_LATCHING_BUTTON_DESCRIPTION = (
    "60 GHz retro-reflective latching button with Van Atta/metasurface top and two "
    "range-spectrum states: latched and unlatched line-of-sight plunger positions for "
    "radar-return state classification"
)
CAD_SHAPE_ALIASES = {
    "cube": "box",
    "block": "box",
    "cuboid": "box",
    "rectangular": "box",
    "slab": "box",
    "plate": "box",
    "unit_cell": "box",
    "unit-cell": "box",
    "unit cell": "box",
    "post": "cylinder",
    "via": "cylinder",
    "rod": "cylinder",
    "pillar": "cylinder",
    "cap": "button",
    "retro_button": "button",
    "retro-reflective-button": "button",
    "retroreflective_button": "button",
}


def build_electromech_user_prompt(description: str) -> str:
    return (
        "User electromechanical request:\n"
        f"{description.strip()}\n\n"
        "Return only the required cadquery and pyaedt fenced blocks."
    )


def _fence_pattern(labels: tuple[str, ...]) -> re.Pattern[str]:
    label_pattern = "|".join(re.escape(label) for label in labels)
    return re.compile(
        rf"```[ \t]*(?:{label_pattern})[ \t]*\r?\n(?P<body>[\s\S]*?)```",
        re.IGNORECASE,
    )


def extract_fenced_block(text: str, labels: tuple[str, ...]) -> Optional[str]:
    matches = list(_fence_pattern(labels).finditer(text or ""))
    if len(matches) > 1:
        raise ValueError("Ambiguous repeated payload blocks")
    return matches[0].group("body").strip() if matches else None


def _yaml_mapping(text: Optional[str]) -> Dict[str, Any]:
    if not text or not text.strip():
        return {}
    parsed = yaml_io.loads(text.strip(), max_bytes=131072, max_depth=24)
    if not isinstance(parsed, Mapping):
        raise ValueError("Payload block must contain one YAML mapping")
    return dict(parsed)


# Legacy import spelling; this reader accepts one entire bounded YAML document.
_jsonish_mapping = _yaml_mapping


def _infer_shape(description: str, default: str = "box") -> str:
    text = description.lower()
    if re.search(r"\b(latching|latch(?:ing)?|switch|button|press|toggle|actuator|cap)\b", text):
        return "button"
    if re.search(r"\b(cylinder|post|via|rod|pillar)\b", text):
        return "cylinder"
    if re.search(r"\b(box|block|cuboid|substrate|slab|plate|unit\s*cell|cube|rectangular)\b", text):
        return "box"
    return default if default in VALID_CAD_SHAPES else "box"


def _is_rf_latching_button_request(description: str) -> bool:
    text = description.lower()
    has_latching_button = re.search(
        r"\b(latching|latch(?:ing)?|switch|button|press|toggle|actuator|plunger)\b",
        text,
    )
    has_retro_rf_context = re.search(
        r"\b(retro[-\s]?reflect(?:or|ive)|van\s+atta|metasurface|radar|range[-\s]?spectrum|\d+(?:\.\d+)?\s*ghz)\b",
        text,
    )
    return bool(has_latching_button and has_retro_rf_context)


def _enhance_rf_latching_button_description(description: str) -> str:
    request_description = description.strip()
    if not _is_rf_latching_button_request(request_description):
        return request_description
    if re.search(r"\b(van\s+atta|range[-\s]?spectrum|line[-\s]?of[-\s]?sight)\b", request_description, re.IGNORECASE):
        return request_description
    if request_description:
        return f"{request_description}; {RF_LATCHING_BUTTON_DESCRIPTION}"
    return RF_LATCHING_BUTTON_DESCRIPTION


def normalize_cad_shape(shape: Any, description: str, default: str = "box") -> str:
    """Return a CadQuery endpoint shape that is always one of the supported enum values."""
    candidate = str(shape or "").strip().lower()
    if candidate in VALID_CAD_SHAPES:
        return candidate
    if candidate in CAD_SHAPE_ALIASES:
        return CAD_SHAPE_ALIASES[candidate]
    if "|" in candidate or not candidate:
        return _infer_shape(description, default=default)
    return _infer_shape(description, default=default)


def is_valid_cad_shape(shape: Any) -> bool:
    return str(shape or "").strip().lower() in VALID_CAD_SHAPES


def _infer_frequency_ghz(description: str) -> Optional[float]:
    match = re.search(r"\b([0-9]+(?:\.[0-9]+)?)\s*(ghz|mhz)\b", description, re.IGNORECASE)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2).lower()
    return value / 1000.0 if unit == "mhz" else value


def _default_rf_traces(description: str, frequency_ghz: Optional[float]) -> list[Dict[str, Any]]:
    text = description.lower()
    if not re.search(r"\b(retro[-\s]?reflect(?:or|ive)|reflector|rf|trace|ghz)\b", text):
        return []
    return [
        {
            "name": "retro_reflective_trace_a",
            "layer": "top",
            "width_mm": 0.18,
            "points_mm": [[-2.2, -2.2, 0.0], [0.0, 0.0, 0.0], [2.2, -2.2, 0.0]],
            "frequency_ghz": frequency_ghz or 60.0,
        },
        {
            "name": "retro_reflective_trace_b",
            "layer": "top",
            "width_mm": 0.18,
            "points_mm": [[-2.2, 2.2, 0.0], [0.0, 0.0, 0.0], [2.2, 2.2, 0.0]],
            "frequency_ghz": frequency_ghz or 60.0,
        },
    ]


def _safe_name(description: str) -> str:
    words = re.findall(r"[a-z0-9]+", description.lower())
    if not words:
        return "multiphysics_body"
    return "_".join(words[:5])[:48] or "multiphysics_body"


def _normalize_dimensions(value: Any) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    return {str(key): val for key, val in value.items() if key}


def _looks_like_placeholder_text(value: str) -> bool:
    text = value.strip().lower()
    return text in {
        "description",
        "physical dimensions in plain text",
        "short_safe_name",
    } or "plain text" in text


def normalize_cadquery_payload(
    raw: Mapping[str, Any],
    description: str,
    warnings: Optional[list[str]] = None,
) -> Dict[str, Any]:
    nested = raw.get("cadquery") if isinstance(raw.get("cadquery"), Mapping) else raw
    source = nested if isinstance(nested, Mapping) else {}
    source_description = str(source.get("description") or "").strip()
    original_description = str(description or "").strip()
    request_description = (
        source_description
        if source_description and not _looks_like_placeholder_text(source_description)
        else original_description or source_description
    )
    request_description = _enhance_rf_latching_button_description(request_description)
    raw_shape = source.get("shape")
    shape = normalize_cad_shape(raw_shape, original_description or request_description)
    raw_shape_text = str(raw_shape or "").strip()
    if warnings is not None and raw_shape_text and raw_shape_text.lower() != shape:
        warnings.append(
            f"CadQuery shape {raw_shape_text!r} was normalized to supported shape {shape!r}."
        )

    dimensions = _normalize_dimensions(
        source.get("dimensions_mm", source.get("dimensions", source.get("parameters", {})))
    )
    if (
        re.search(r"\b(switch|latch(?:ing)?)\b", request_description, re.IGNORECASE)
        and "latching switch travel" not in request_description.lower()
        and "line-of-sight" not in request_description.lower()
    ):
        request_description = (
            f"{request_description}; include latching switch travel, detent, and pressable cap geometry"
        )

    return {
        "shape": shape,
        "name": str(source.get("name") or _safe_name(request_description)).strip(),
        "description": request_description,
        "dimensions_mm": dimensions,
    }


def build_rescue_cadquery_payload(description: str) -> Dict[str, Any]:
    """Build a minimal valid CAD payload when the LLM block is missing or malformed."""
    request_description = str(description or "").strip()
    shape = "button" if re.search(
        r"\b(latching|latch(?:ing)?|switch|button|press|toggle|actuator)\b",
        request_description,
        re.IGNORECASE,
    ) else "box"
    return normalize_cadquery_payload(
        {
            "shape": shape,
            "name": _safe_name(request_description or f"{shape}_body"),
            "description": request_description or f"{shape} body",
            "dimensions_mm": {},
        },
        request_description,
    )


def normalize_pyaedt_payload(raw: Mapping[str, Any], block: str, description: str) -> Dict[str, Any]:
    nested = raw.get("pyaedt") if isinstance(raw.get("pyaedt"), Mapping) else raw
    source = dict(nested) if isinstance(nested, Mapping) else {}
    if "step_file" not in source:
        source["step_file"] = "{{STEP_FILE}}"
    if "units" not in source:
        source["units"] = "mm"
    if "rf_traces" not in source:
        source["rf_traces"] = _default_rf_traces(description, _infer_frequency_ghz(description))
    if "simulation" not in source:
        frequency_ghz = _infer_frequency_ghz(description)
        source["simulation"] = {"frequency_ghz": frequency_ghz} if frequency_ghz else {}
    elif isinstance(source.get("simulation"), Mapping) and "frequency_ghz" not in source["simulation"]:
        frequency_ghz = _infer_frequency_ghz(description)
        if frequency_ghz:
            source["simulation"] = {**dict(source["simulation"]), "frequency_ghz": frequency_ghz}
    source.setdefault("description", description)
    return source


def attach_step_file_to_pyaedt_payload(payload: Mapping[str, Any], step_file: str) -> Dict[str, Any]:
    updated = dict(payload)
    updated["step_file"] = step_file
    return updated


def build_deterministic_multiphysics_response(description: str) -> str:
    cad_payload = normalize_cadquery_payload({}, description)
    pyaedt_payload = normalize_pyaedt_payload({}, "", description)
    return (
        "```cadquery-yaml\n"
        f"{yaml_io.dumps(cad_payload).rstrip()}\n"
        "```\n\n"
        "```pyaedt-yaml\n"
        f"{yaml_io.dumps(pyaedt_payload).rstrip()}\n"
        "```"
    )


def parse_multiphysics_response(text: str, description: str = "") -> Dict[str, Any]:
    cad_block = extract_fenced_block(text, CAD_BLOCK_ALIASES)
    pyaedt_block = extract_fenced_block(text, PYAEDT_BLOCK_ALIASES)
    warnings = []
    if not cad_block:
        warnings.append("Missing cadquery code block; used deterministic CadQuery payload.")
    if not pyaedt_block:
        warnings.append("Missing pyaedt code block; used deterministic PyAEDT payload.")

    cad_raw = _yaml_mapping(cad_block)
    pyaedt_raw = _yaml_mapping(pyaedt_block)
    if cad_block and not cad_raw:
        warnings.append("Malformed cadquery code block; used deterministic CadQuery payload.")
    cad_payload = normalize_cadquery_payload(cad_raw, description, warnings=warnings)
    if not is_valid_cad_shape(cad_payload.get("shape")):
        warnings.append("Invalid cadquery shape; used deterministic CadQuery payload.")
        cad_payload = build_rescue_cadquery_payload(description)
    pyaedt_payload = normalize_pyaedt_payload(pyaedt_raw, pyaedt_block or "", description)
    return {
        "cadquery_block": cad_block or "",
        "pyaedt_block": pyaedt_block or "",
        "cadquery_payload": cad_payload,
        "pyaedt_payload": pyaedt_payload,
        "warnings": warnings,
    }
