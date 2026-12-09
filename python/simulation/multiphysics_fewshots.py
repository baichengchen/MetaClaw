from __future__ import annotations

from metaclaw_core import yaml_io
from typing import Any, Mapping


MULTIPHYSICS_FEWSHOT_EXAMPLES: tuple[dict[str, Any], ...] = (
    {
        "user": "give me a retro reflector at 60 ghz that acts as a latching switch",
        "cadquery": {
            "shape": "button",
            "name": "van_atta_60ghz_latching_button",
            "description": (
                "60 GHz retro-reflective latching button with Van Atta-style metasurface on the top "
                "plunger face, latched and unlatched stable states, line-of-sight button travel, and "
                "range-spectrum signature difference for state classification"
            ),
            "dimensions_mm": {"radius_mm": 5.0, "height_mm": 2.0, "cap_height_mm": 0.75},
        },
        "pyaedt": {
            "step_file": "{{STEP_FILE}}",
            "units": "mm",
            "rf_traces": [
                {
                    "name": "retro_trace_a",
                    "layer": "top",
                    "width_mm": 0.18,
                    "points_mm": [[-2.2, -2.2, 0.0], [0.0, 0.0, 0.0], [2.2, -2.2, 0.0]],
                },
                {
                    "name": "retro_trace_b",
                    "layer": "top",
                    "width_mm": 0.18,
                    "points_mm": [[-2.2, 2.2, 0.0], [0.0, 0.0, 0.0], [2.2, 2.2, 0.0]],
                },
            ],
            "simulation": {
                "frequency_ghz": 60.0,
                "intent": "reflective Van Atta-style or metasurface retro-reflector on the button top surface",
                "states": [
                    {"name": "latched_contact_on_near", "line_of_sight_offset_mm": 0.0},
                    {"name": "unlatched_contact_off_far", "line_of_sight_offset_mm": 1.0},
                ],
                "observable": "different radar range-spectrum peak or phase/range signature for state classification",
            },
        },
    },
    {
        "user": "make a generic latching RF switch body for millimeter wave testing",
        "cadquery": {
            "shape": "button",
            "name": "generic_latching_rf_switch",
            "description": "pressable RF switch actuator with latch travel and detent features",
            "dimensions_mm": {"radius_mm": 4.0, "height_mm": 1.8, "cap_height_mm": 0.6},
        },
        "pyaedt": {
            "step_file": "{{STEP_FILE}}",
            "units": "mm",
            "rf_traces": [
                {
                    "name": "switch_feed_trace",
                    "layer": "top",
                    "width_mm": 0.2,
                    "points_mm": [[-3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
                }
            ],
            "simulation": {"frequency_ghz": 28.0},
        },
    },
    {
        "user": "generate a metasurface unit cell on a dielectric substrate",
        "cadquery": {
            "shape": "box",
            "name": "metasurface_unit_cell_substrate",
            "description": "rectangular dielectric substrate for a metasurface unit cell",
            "dimensions_mm": {"width_mm": 8.0, "depth_mm": 8.0, "height_mm": 1.6},
        },
        "pyaedt": {
            "step_file": "{{STEP_FILE}}",
            "units": "mm",
            "rf_traces": [
                {
                    "name": "unit_cell_patch",
                    "layer": "top",
                    "width_mm": 0.25,
                    "points_mm": [[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                }
            ],
            "simulation": {"frequency_ghz": 10.0},
        },
    },
    {
        "user": "create a cylindrical via post resonator through a substrate",
        "cadquery": {
            "shape": "cylinder",
            "name": "cylindrical_via_post_resonator",
            "description": "vertical cylindrical via or post resonator for RF coupling",
            "dimensions_mm": {"radius_mm": 0.45, "height_mm": 1.6},
        },
        "pyaedt": {
            "step_file": "{{STEP_FILE}}",
            "units": "mm",
            "rf_traces": [
                {
                    "name": "post_coupling_trace",
                    "layer": "top",
                    "width_mm": 0.16,
                    "points_mm": [[-1.5, 0.0, 0.0], [1.5, 0.0, 0.0]],
                }
            ],
            "simulation": {"frequency_ghz": 60.0},
        },
    },
    {
        "user": "make a rectangular patch plate reflector",
        "cadquery": {
            "shape": "box",
            "name": "rectangular_patch_plate_reflector",
            "description": "thin rectangular reflector plate for a top metal patch",
            "dimensions_mm": {"width_mm": 10.0, "depth_mm": 6.0, "height_mm": 0.7},
        },
        "pyaedt": {
            "step_file": "{{STEP_FILE}}",
            "units": "mm",
            "rf_traces": [
                {
                    "name": "reflector_patch_edge",
                    "layer": "top",
                    "width_mm": 0.3,
                    "points_mm": [[-4.0, -2.0, 0.0], [4.0, -2.0, 0.0], [4.0, 2.0, 0.0]],
                }
            ],
            "simulation": {"frequency_ghz": 24.0},
        },
    },
    {
        "user": "design a button actuator concept for a tunable RF surface",
        "cadquery": {
            "shape": "button",
            "name": "tunable_rf_button_actuator",
            "description": "button actuator cap for changing a tunable RF surface state",
            "dimensions_mm": {"radius_mm": 3.5, "height_mm": 1.5, "cap_height_mm": 0.7},
        },
        "pyaedt": {
            "step_file": "{{STEP_FILE}}",
            "units": "mm",
            "rf_traces": [
                {
                    "name": "bias_contact_trace",
                    "layer": "top",
                    "width_mm": 0.14,
                    "points_mm": [[-2.5, 0.0, 0.0], [2.5, 0.0, 0.0]],
                }
            ],
            "simulation": {"frequency_ghz": 39.0},
        },
    },
    {
        "user": "give me a 60 ghz millimeter-wave mirror tile or millimirror",
        "cadquery": {
            "shape": "box",
            "name": "60ghz_millimirror_tile",
            "description": "flat millimeter-wave mirror or millimirror substrate tile for reflective RF traces",
            "dimensions_mm": {"width_mm": 12.0, "depth_mm": 12.0, "height_mm": 1.0},
        },
        "pyaedt": {
            "step_file": "{{STEP_FILE}}",
            "units": "mm",
            "rf_traces": [
                {
                    "name": "mirror_reflector_trace",
                    "layer": "top",
                    "width_mm": 0.22,
                    "points_mm": [[-4.0, -4.0, 0.0], [4.0, -4.0, 0.0], [4.0, 4.0, 0.0]],
                }
            ],
            "simulation": {"frequency_ghz": 60.0},
        },
    },
    {
        "user": "build a reconfigurable metasurface tile with a bias trace",
        "cadquery": {
            "shape": "box",
            "name": "reconfigurable_metasurface_tile",
            "description": "box substrate tile for a reconfigurable metasurface with top RF and bias traces",
            "dimensions_mm": {"width_mm": 9.0, "depth_mm": 9.0, "height_mm": 1.2},
        },
        "pyaedt": {
            "step_file": "{{STEP_FILE}}",
            "units": "mm",
            "rf_traces": [
                {
                    "name": "reconfigurable_patch_trace",
                    "layer": "top",
                    "width_mm": 0.2,
                    "points_mm": [[-3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [3.0, 0.0, 0.0]],
                },
                {
                    "name": "bias_trace",
                    "layer": "top",
                    "width_mm": 0.08,
                    "points_mm": [[0.0, -4.0, 0.0], [0.0, 4.0, 0.0]],
                },
            ],
            "simulation": {"frequency_ghz": 60.0},
        },
    },
    {
        "user": "make a simple default CAD substrate for downstream HFSS import",
        "cadquery": {
            "shape": "box",
            "name": "simple_default_box_substrate",
            "description": "safe default box substrate for HFSS STEP import",
            "dimensions_mm": {"width_mm": 10.0, "depth_mm": 10.0, "height_mm": 1.0},
        },
        "pyaedt": {
            "step_file": "{{STEP_FILE}}",
            "units": "mm",
            "rf_traces": [],
            "simulation": {},
        },
    },
)


def _example_yaml(payload: Mapping[str, Any]) -> str:
    return yaml_io.dumps(dict(payload), sort_keys=True).rstrip()


def build_multiphysics_fewshot_section(max_examples: int | None = None) -> str:
    examples = MULTIPHYSICS_FEWSHOT_EXAMPLES[:max_examples] if max_examples else MULTIPHYSICS_FEWSHOT_EXAMPLES
    lines = [
        "Compact MetaClaw-native few-shot examples:",
        "Use these patterns for shape choice and YAML structure. For the actual user, output one cadquery block and one pyaedt block only.",
    ]
    for index, example in enumerate(examples, start=1):
        lines.extend(
            [
                f"Example {index} user: {example['user']}",
                "```cadquery-yaml",
                _example_yaml(example["cadquery"]),
                "```",
                "```pyaedt-yaml",
                _example_yaml(example["pyaedt"]),
                "```",
            ]
        )
    return "\n".join(lines)
