"""Scene Agent — converts natural language to room-scale Scene IR.

Generates room/building layouts with TX, RX, RIS panels, and obstacles
from freeform descriptions, then runs analytical path gain computation.

Usage::

    from scene_agent import describe_to_scene_ir, describe_and_simulate

    ops, errors = describe_to_scene_ir("office 10x8m, 60 GHz, TX ceiling, RIS south wall")
    result = describe_and_simulate("office 10x8m, 60 GHz, TX ceiling, RIS south wall")
"""

from __future__ import annotations

from metaclaw_core import external_json, yaml_io
import os
import re
import math
from typing import Any, Dict, List, Optional, Tuple

from scene_ir import validate_scene_ir, extract_scene_params, compute_analytical_path_gain, compute_coverage_map

try:
    from .bounded_http import bounded_timeout_seconds, read_bounded_json_object
except ImportError:  # Direct execution with python/simulation on sys.path.
    from bounded_http import bounded_timeout_seconds, read_bounded_json_object  # type: ignore

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCENE_MODEL = os.environ.get("METACLAW_SCENE_MODEL",
                             os.environ.get("METACLAW_EXTRACTION_MODEL", "gemma3:4b"))
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SCENE_SYSTEM_PROMPT = """You are an RF scene layout generator. Convert room/building descriptions to Scene IR YAML.

SCENE IR FORMAT — output ONLY a YAML sequence of operation mappings:

Operation field catalog (each output item has op and its listed fields):
room:
  fields: [width_m, length_m, height_m, wall_material]
  materials: [concrete, brick, drywall, glass, wood, metal, plasterboard]
tx:
  fields: [pos, power_dbm, antenna_type]
rx:
  fields: [pos, antenna_type]
antenna_types: [omni, patch, dipole, horn, isotropic]
ris:
  fields: [pos, orientation, rows, cols]
obstacle:
  fields: [type, pos, size]
  types: [desk, table, pillar, shelf, cabinet, person, server_rack, partition, window]
frequency:
  fields: [center_ghz]
Positions are three coordinates x, y, z in meters. Size is width, length,
height in meters. Orientation is three rotation angles rx, ry, rz.

COORDINATE SYSTEM:
- X = width (left-right), Y = length (front-back), Z = height (up)
- Room origin is at (0, 0, 0) = front-left floor corner
- "south wall" = y=0 plane, "north wall" = y=length plane
- "west wall" = x=0 plane, "east wall" = x=width plane
- "ceiling" = z=height, "floor" = z=0

PLACEMENT RULES:
- TX on ceiling: z ≈ height - 0.2
- RX at desk height: z ≈ 1.0
- RIS on wall: one coordinate = 0 or room dimension (flush with wall)
- Default TX power: 20 dBm (WiFi AP), 10 dBm (IoT), 30 dBm (5G base station)
- Default RIS: 16×16 elements for indoor, 32×32 for outdoor

EXAMPLES:

Input: "office room 10x8m, 60 GHz, TX on ceiling center, 16x16 RIS on south wall"
Output:
- op: room
  width_m: 10
  length_m: 8
  height_m: 3
  wall_material: drywall
- op: tx
  pos:
    - 5
    - 4
    - 2.8
  power_dbm: 20
  antenna_type: patch
- op: ris
  pos:
    - 5
    - 0.05
    - 2.0
  orientation:
    - 0
    - 0
    - 0
  rows: 16
  cols: 16
- op: rx
  pos:
    - 8
    - 6
    - 1.0
  antenna_type: omni
- op: frequency
  center_ghz: 60

Input: "warehouse 30x20m, 5.8 GHz WiFi, AP near entrance, RIS covering dead zone in back corner"
Output:
- op: room
  width_m: 30
  length_m: 20
  height_m: 8
  wall_material: metal
- op: tx
  pos:
    - 2
    - 2
    - 7.5
  power_dbm: 23
  antenna_type: omni
- op: ris
  pos:
    - 29.9
    - 10
    - 4.0
  orientation:
    - 0
    - 0
    - 0
  rows: 32
  cols: 32
- op: rx
  pos:
    - 25
    - 18
    - 1.0
  antenna_type: omni
- op: obstacle
  type: server_rack
  pos:
    - 15
    - 10
    - 0
  size:
    - 4
    - 2
    - 3
- op: frequency
  center_ghz: 5.8

Input: "corridor 2m wide 15m long, 28 GHz 5G, base station at one end, user at other end, RIS on ceiling"
Output:
- op: room
  width_m: 2
  length_m: 15
  height_m: 3
  wall_material: concrete
- op: tx
  pos:
    - 1
    - 0.5
    - 2.5
  power_dbm: 30
  antenna_type: horn
- op: ris
  pos:
    - 1
    - 7.5
    - 2.95
  orientation:
    - 90
    - 0
    - 0
  rows: 16
  cols: 16
- op: rx
  pos:
    - 1
    - 14
    - 1.5
  antenna_type: omni
- op: frequency
  center_ghz: 28

Output ONLY the YAML sequence. No explanation, no markdown."""


# ---------------------------------------------------------------------------
# Preset scenes (skip LLM for common layouts)
# ---------------------------------------------------------------------------
PRESET_SCENES: Dict[str, List[Dict[str, Any]]] = {
    "office": [
        {"op": "room", "width_m": 10, "length_m": 8, "height_m": 3, "wall_material": "drywall"},
        {"op": "tx", "pos": [5, 4, 2.8], "power_dbm": 20, "antenna_type": "patch"},
        {"op": "ris", "pos": [5, 0.05, 2.0], "rows": 16, "cols": 16},
        {"op": "rx", "pos": [8, 6, 1.0], "antenna_type": "omni"},
        {"op": "obstacle", "type": "desk", "pos": [8, 6, 0]},
        {"op": "obstacle", "type": "desk", "pos": [3, 2, 0]},
        {"op": "frequency", "center_ghz": 60},
    ],
    "corridor": [
        {"op": "room", "width_m": 2, "length_m": 20, "height_m": 3, "wall_material": "concrete"},
        {"op": "tx", "pos": [1, 0.5, 2.5], "power_dbm": 30, "antenna_type": "horn"},
        {"op": "ris", "pos": [1, 10, 2.95], "rows": 16, "cols": 16},
        {"op": "rx", "pos": [1, 18, 1.5], "antenna_type": "omni"},
        {"op": "frequency", "center_ghz": 28},
    ],
    "warehouse": [
        {"op": "room", "width_m": 30, "length_m": 20, "height_m": 8, "wall_material": "metal"},
        {"op": "tx", "pos": [2, 2, 7.5], "power_dbm": 23, "antenna_type": "omni"},
        {"op": "ris", "pos": [29.9, 10, 4.0], "rows": 32, "cols": 32},
        {"op": "rx", "pos": [25, 18, 1.0], "antenna_type": "omni"},
        {"op": "obstacle", "type": "server_rack", "pos": [15, 10, 0], "size": [4, 2, 3]},
        {"op": "frequency", "center_ghz": 5.8},
    ],
    "conference": [
        {"op": "room", "width_m": 6, "length_m": 8, "height_m": 3, "wall_material": "drywall"},
        {"op": "tx", "pos": [3, 4, 2.8], "power_dbm": 20, "antenna_type": "omni"},
        {"op": "ris", "pos": [3, 0.05, 1.5], "rows": 8, "cols": 8},
        {"op": "rx", "pos": [5, 7, 1.0], "antenna_type": "omni"},
        {"op": "obstacle", "type": "table", "pos": [3, 4, 0], "size": [4, 2, 0.75]},
        {"op": "frequency", "center_ghz": 60},
    ],
    "health_sensing": [
        {"op": "room", "width_m": 4, "length_m": 4, "height_m": 3, "wall_material": "drywall"},
        {"op": "tx", "pos": [2, 2, 2.8], "power_dbm": 10, "antenna_type": "patch"},
        {"op": "ris", "pos": [2, 1.0, 1.2], "rows": 8, "cols": 8, "element_spacing_wl": 0.5},
        {"op": "rx", "pos": [2, 1.1, 1.0], "antenna_type": "patch"},
        {"op": "obstacle", "type": "person", "pos": [2, 1, 0]},
        {"op": "frequency", "center_ghz": 60},
    ],
    "nlos_imaging": [
        {"op": "room", "width_m": 8, "length_m": 10, "height_m": 3, "wall_material": "concrete"},
        {"op": "tx", "pos": [1, 5, 2.5], "power_dbm": 23, "antenna_type": "horn"},
        {"op": "ris", "pos": [4, 0.05, 2.0], "rows": 32, "cols": 16},
        {"op": "rx", "pos": [7, 8, 1.5], "antenna_type": "patch"},
        {"op": "obstacle", "type": "pillar", "pos": [4, 5, 0]},
        {"op": "frequency", "center_ghz": 77},
    ],
    "indoor_positioning": [
        {"op": "room", "width_m": 12, "length_m": 10, "height_m": 3, "wall_material": "drywall"},
        {"op": "tx", "pos": [1, 1, 2.8], "power_dbm": 20, "antenna_type": "omni"},
        {"op": "tx", "pos": [11, 1, 2.8], "power_dbm": 20, "antenna_type": "omni"},
        {"op": "tx", "pos": [6, 9, 2.8], "power_dbm": 20, "antenna_type": "omni"},
        {"op": "ris", "pos": [6, 0.05, 2.0], "rows": 16, "cols": 16},
        {"op": "rx", "pos": [6, 5, 1.0], "antenna_type": "omni"},
        {"op": "frequency", "center_ghz": 28},
    ],
    "outdoor_rural": [
        {"op": "room", "width_m": 200, "length_m": 200, "height_m": 20, "wall_material": "concrete"},
        {"op": "tx", "pos": [5, 5, 15], "power_dbm": 33, "antenna_type": "horn"},
        {"op": "ris", "pos": [100, 100, 10], "rows": 64, "cols": 64},
        {"op": "rx", "pos": [190, 190, 2], "antenna_type": "omni"},
        {"op": "frequency", "center_ghz": 3.5},
    ],
    "ris_relay": [
        {"op": "room", "width_m": 15, "length_m": 12, "height_m": 3, "wall_material": "drywall"},
        {"op": "tx", "pos": [1, 1, 2.8], "power_dbm": 20, "antenna_type": "omni"},
        {"op": "ris", "pos": [7.5, 0.05, 2.2], "rows": 16, "cols": 16},
        {"op": "ris", "pos": [14.9, 6, 2.2], "rows": 16, "cols": 16},
        {"op": "rx", "pos": [13, 10, 1.0], "antenna_type": "omni"},
        {"op": "obstacle", "type": "partition", "pos": [7.5, 6, 0], "size": [10, 0.1, 2]},
        {"op": "frequency", "center_ghz": 60},
    ],
}


def detect_preset(description: str) -> Optional[str]:
    """Detect if description matches a preset scene type."""
    desc = description.lower()

    if any(keyword in desc for keyword in ("health", "glucose", "wearable", "vital")):
        return "health_sensing"
    if any(keyword in desc for keyword in ("nlos", "around corner", "non-line", "imaging")):
        return "nlos_imaging"
    if any(keyword in desc for keyword in ("positioning", "localization", "anchor")):
        return "indoor_positioning"
    if any(keyword in desc for keyword in ("rural", "outdoor", "satellite")):
        return "outdoor_rural"
    if any(keyword in desc for keyword in ("relay", "two ris", "dual ris")):
        return "ris_relay"

    for key in PRESET_SCENES:
        if key in desc:
            return key
    return None


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def _call_llm(prompt: str) -> str:
    """Call Ollama for scene generation."""
    import urllib.request

    use_think = "qwen" in SCENE_MODEL.lower() or "deepseek" in SCENE_MODEL.lower()
    payload = external_json.dumps({
        "model": SCENE_MODEL,
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 2000},
        "think": use_think if use_think else False,
        "messages": [
            {"role": "system", "content": SCENE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    timeout = bounded_timeout_seconds(
        os.environ.get("OLLAMA_TIMEOUT_MS"), default_ms=180_000
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = read_bounded_json_object(resp, label="Ollama scene response")
        return (body.get("message", {}).get("content") or "").strip()


def _extract_yaml_operations(text: str) -> List[Dict[str, Any]]:
    """Read one bounded operation sequence; never salvage an embedded command."""
    body = text.strip()
    if body.startswith("```"):
        lines = body.splitlines()
        if lines[0].strip() not in {"```", "```yaml", "```yml", "```json"} or lines[-1].strip() != "```":
            raise ValueError("Expected one complete YAML operation sequence")
        body = "\n".join(lines[1:-1])
    value = yaml_io.loads(body, max_bytes=131072, max_depth=24)
    if not isinstance(value, list) or not value or not all(isinstance(op, dict) for op in value):
        raise ValueError("Expected a nonempty YAML sequence of operation mappings")
    return value


# Read-only import compatibility for callers using the old function name.
_extract_json_array = _extract_yaml_operations


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def describe_to_scene_ir(description: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Convert a freeform scene description to Scene IR.

    Returns (ops, errors). Empty errors = valid.
    """
    # Check presets first
    preset = detect_preset(description)
    if preset:
        ops = PRESET_SCENES[preset]
        # Apply any frequency override from description
        freq_match = re.search(r'(\d+\.?\d*)\s*(ghz|GHz)', description)
        if freq_match:
            freq_ghz = float(freq_match.group(1))
            for op in ops:
                if op["op"] == "frequency":
                    op["center_ghz"] = freq_ghz
        errors = validate_scene_ir(ops)
        return ops, errors

    # LLM generation
    raw = _call_llm(description)
    ops = _extract_yaml_operations(raw)
    errors = validate_scene_ir(ops)
    return ops, errors


def describe_and_simulate(description: str) -> Dict[str, Any]:
    """Full pipeline: description → Scene IR → validation → path gain.

    Returns dict with scene_ir, validation_errors, and simulation results.
    """
    ops, errors = describe_to_scene_ir(description)
    result = {"scene_ir": ops, "validation_errors": errors}

    if not errors:
        params = extract_scene_params(ops)
        path_gain = compute_analytical_path_gain(params)
        result["simulation"] = path_gain
        result["params"] = params
        result["success"] = True
        try:
            coverage_map = compute_coverage_map(params, grid_step_m=0.5)
            result["coverage_map"] = coverage_map
        except Exception:
            pass  # coverage map is optional — don't fail the whole request
    else:
        result["success"] = False

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    desc = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "office 10x8m, 60 GHz, TX ceiling, 16x16 RIS south wall, RX at desk"
    print(f"Description: {desc}", file=sys.stderr)
    result = describe_and_simulate(desc)
    print(yaml_io.dumps(result), end="")
