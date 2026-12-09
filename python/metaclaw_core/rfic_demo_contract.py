"""Closed, solver-neutral contract for the bounded three-component RFIC demo."""
from __future__ import annotations

import copy
import hashlib
import math
import re
from typing import Any

from metaclaw_core import yaml_io

MODEL_REVISION = "generic-tx-dipole-v1"
CONSTANTS = {"c0_m_s": 299792458.0, "mu0_H_m": 4 * math.pi * 1e-7}
CONSTANTS["eps0_F_m"] = 1 / (CONSTANTS["mu0_H_m"] * CONSTANTS["c0_m_s"] ** 2)
CONSTANTS["eta0_ohm"] = math.sqrt(CONSTANTS["mu0_H_m"] / CONSTANTS["eps0_F_m"])
PROJECT_SCHEMA = "metahz.rfic-demo/v1"
RESULT_SCHEMA = "metahz.rfic-result/v1"


def default_project() -> dict[str, Any]:
    return {
        "schema": PROJECT_SCHEMA, "project_id": "rfic-three-component-demo", "revision": 1,
        "model_revision": MODEL_REVISION,
        "analysis": {"kind": "linear_ac_with_dipole_field", "carrier_Hz": 2.45e9,
                     "sweep_Hz": {"start": 2e9, "stop": 3e9, "points": 101},
                     "phasor_convention": "peak_exp_positive_jwt"},
        "parts": {
            "TX1": {"kind": "behavioral_rf_tx", "enabled": True,
                    "available_power_dBm": -20.0, "source_resistance_ohm": 50.0},
            "AMP1": {"kind": "linear_vcvs_amplifier", "matched_gain_dB": 10.0,
                     "input_resistance_ohm": 50.0, "output_resistance_ohm": 50.0},
            "ANT1": {"kind": "tuned_hertzian_equivalent", "effective_length_m": 0.006,
                     "capacitance_F": 0.5e-12,
                     "tuning_inductance_H": 1 / ((2 * math.pi * 2.45e9) ** 2 * 0.5e-12),
                     "loss_resistance_ohm": 0.5}},
        "nets": {"rf_in": ["TX1.rf_out", "AMP1.rf_in"],
                 "rf_out": ["AMP1.rf_out", "ANT1.feed"],
                 "ground": ["TX1.gnd", "AMP1.gnd", "ANT1.gnd"]},
        "field": {"model": "hertzian_free_space_v1", "tilt_deg": 0.0, "plane": "xz",
                  "extent_m": [-0.4, 0.4, -0.4, 0.4], "grid_shape": [129, 129],
                  "exclusion_radius_m": 0.012}}


def _shape(value: Any, template: Any, path: str) -> None:
    if isinstance(template, dict):
        if not isinstance(value, dict) or set(value) != set(template):
            raise ValueError(f"{path} must contain exactly the supported fields")
        for key in template:
            _shape(value[key], template[key], f"{path}.{key}")
    elif isinstance(template, list):
        if not isinstance(value, list) or len(value) != len(template):
            raise ValueError(f"{path} has an unsupported shape")
        for index, item in enumerate(template):
            _shape(value[index], item, f"{path}[{index}]")
    elif isinstance(template, bool):
        if type(value) is not bool:
            raise ValueError(f"{path} must be boolean")
    elif isinstance(template, (float, int)):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{path} must be a finite number")
    elif not isinstance(value, str):
        raise ValueError(f"{path} must be text")


def validate_project(project: Any) -> dict[str, Any]:
    """Reject unsupported physics/topology; normalize equivalent scalar encodings."""
    defaults = default_project()
    _shape(project, defaults, "project")
    resolved = copy.deepcopy(defaults)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", project["project_id"]):
        raise ValueError("project_id must be a bounded identifier")
    if type(project["revision"]) is not int or not 1 <= project["revision"] <= 2_147_483_647:
        raise ValueError("revision must be a positive integer")
    resolved["project_id"], resolved["revision"] = project["project_id"], project["revision"]
    controls = [
        (("analysis", "carrier_Hz"), 2e9, 3e9),
        (("parts", "TX1", "available_power_dBm"), -40, -10),
        (("parts", "AMP1", "matched_gain_dB"), 0, 20),
        (("parts", "ANT1", "tuning_inductance_H"), 0, 20e-9),
        (("field", "tilt_deg"), 0, 90)]
    for keys, lower, upper in controls:
        source, target = project, resolved
        for key in keys[:-1]:
            source, target = source[key], target[key]
        value = float(source[keys[-1]])
        if not lower <= value <= upper:
            raise ValueError(f"{'.'.join(keys)} must be between {lower} and {upper}")
        target[keys[-1]] = value
    resolved["parts"]["TX1"]["enabled"] = project["parts"]["TX1"]["enabled"]
    # Net order is visual ordering only; memberships must remain the supported circuit.
    for name, terminals in defaults["nets"].items():
        if sorted(project["nets"][name]) != sorted(terminals):
            raise ValueError(f"Unsupported electrical connectivity in nets.{name}")
    comparable = copy.deepcopy(project)
    comparable["nets"] = copy.deepcopy(defaults["nets"])
    if comparable != resolved:
        raise ValueError("Unsupported model, fixed value, analysis, or field configuration")
    return resolved


def resolved_physics(project: Any) -> dict[str, Any]:
    result = validate_project(project)
    result.pop("project_id")
    result.pop("revision")
    result["constants"] = dict(CONSTANTS)
    return result


def input_digest(project: Any) -> str:
    """Application binding of resolved physics; independent of YAML formatting."""
    return hashlib.sha256(yaml_io.dumps(resolved_physics(project), sort_keys=True).encode("utf-8")).hexdigest()
