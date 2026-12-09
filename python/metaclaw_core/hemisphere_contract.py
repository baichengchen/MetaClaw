"""Dependency-free contract for a streamed hemispherical dielectric shell.

Patches describe a fabrication/surface quadrature partition. They are not
Maxwell volume cells, and this contract makes no full-wave claim.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math


C0 = 299792458.0
SCHEMA = "metahz.lens-hemisphere/v2"
CANDIDATE_SCHEMA = "metahz.lens-hemisphere-candidate/v2"
RESULT_SCHEMA = "metahz.lens-hemisphere-result/v2"
MAX_PATCHES = 100_000_000
COEFFICIENT_NAMES = ("piston", "radial_quadratic", "radial_quartic", "astigmatism")


def default_scene():
    """Return the approximately 100-million-patch 60 GHz design seed."""
    return {
        "schema": SCHEMA,
        "id": "hemisphere-60ghz-r249-3km",
        "name": "Hemispherical radome · 60 GHz · approximately 100 million patches · 3 km",
        "revision": 1,
        "frequency_Hz": 60e9,
        "center_m": [0.0, 0.0, 0.0],
        "source_m": [0.0, 0.0, 0.0],
        "target_m": [0.0, 0.0, 3000.0],
        "shell": {
            "inner_radius_m": 2.49,
            "polar_limit_rad": math.pi / 2,
            "nominal_pitch_m": C0 / 60e9 / 8,
        },
        "material": {
            "name": "Bambu PLA (assumed)",
            "epsilon_r": 2.57,
            "loss_tangent": 0.015,
            "status": "user_assumed",
            "reference_frequency_Hz": 60e9,
        },
        "realization": {
            "min_thickness_m": 0.010,
            "max_thickness_m": 0.0185,
            "thickness_step_m": 0.0001,
        },
        "design": {
            "coefficients_rad": [0.0, 0.0, 0.0, 0.0],
            "bounds_rad": [[-3.2, 3.2], [-1.6, 1.6], [-1.6, 1.6], [-1.6, 1.6]],
            "coefficient_step_rad": 0.1,
        },
        "solver": {"fidelity": "analytical", "patch_chunk_size": 65536},
        "observation": {
            "offsets_m": [
                [0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [-3.0, 0.0, 0.0],
                [0.0, 3.0, 0.0], [0.0, -3.0, 0.0], [0.0, 0.0, -1000.0],
                [0.0, 0.0, 1000.0],
            ],
        },
        "optimization": {"mode": "ado", "seed": 19, "max_evaluations": 6,
                         "max_seconds": 900.0, "max_memory_mb": 512},
    }


def _keys(value, names, label):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"{label} requires exactly: {', '.join(names)}")


def _number(value, label, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{label} must be finite in [{low}, {high}]")
    return value


def _integer(value, label, low, high):
    _number(value, label, low, high)
    if type(value) is not int:
        raise ValueError(f"{label} must be an integer")
    return value


def _vector(value, label):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} requires three SI coordinates")
    return [_number(v, label, -1e6, 1e6) for v in value]


@lru_cache(maxsize=32)
def _layout(radius, pitch):
    rings = max(2, math.floor((math.pi / 2) * radius / pitch + 0.5))
    if rings > 100_000:
        raise ValueError("Too many polar rings")
    dtheta = math.pi / (2 * rings)
    counts = tuple(max(3, math.floor(2 * math.pi * radius * math.sin((j + 0.5) * dtheta) / pitch + 0.5))
                   for j in range(rings))
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
        if offsets[-1] > MAX_PATCHES:
            raise ValueError("Hemispherical shell exceeds 100 million patches")
    return counts, tuple(offsets)


def ring_layout(scene):
    """Return immutable per-ring sector counts and half-open patch-ID offsets."""
    shell = scene["shell"]
    return _layout(shell["inner_radius_m"], shell["nominal_pitch_m"])


def patch_count(scene):
    return ring_layout(scene)[1][-1]


def validate_coefficients(scene, values):
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError("Exactly four phase-basis coefficients are required")
    step = scene["design"]["coefficient_step_rad"]
    for value, bound in zip(values, scene["design"]["bounds_rad"]):
        _number(value, "phase coefficient", *bound)
        if abs((value - bound[0]) / step - round((value - bound[0]) / step)) > 1e-6:
            raise ValueError("Phase coefficient is outside the declared step lattice")
    return list(values)


def validate_scene(value):
    _keys(value, default_scene(), "Hemispherical radome scene")
    if value["schema"] != SCHEMA:
        raise ValueError("Unsupported hemispherical radome schema")
    for key in ("id", "name"):
        if not isinstance(value[key], str) or not 1 <= len(value[key]) <= 200:
            raise ValueError(f"{key} must be a bounded nonempty string")
    _integer(value["revision"], "revision", 0, 2**31 - 1)
    frequency = _number(value["frequency_Hz"], "frequency_Hz", 1e9, 300e9)
    center = _vector(value["center_m"], "center_m")
    source = _vector(value["source_m"], "source_m")
    target = _vector(value["target_m"], "target_m")
    shell = value["shell"]
    _keys(shell, default_scene()["shell"], "shell")
    radius = _number(shell["inner_radius_m"], "inner_radius_m", 0.01, 1e4)
    if shell["polar_limit_rad"] != math.pi / 2:
        raise ValueError("v2 requires an exact upper hemisphere ending at its equator")
    pitch = _number(shell["nominal_pitch_m"], "nominal_pitch_m", 1e-6, 0.1)
    if pitch > radius:
        raise ValueError("Nominal patch pitch must not exceed the inner radius")
    ring_layout(value)
    if math.dist(source, center) >= radius - 0.001:
        raise ValueError("The source must be inside the shell with at least 1 mm clearance")
    if target[2] <= center[2] + radius + 1:
        raise ValueError("The target must lie beyond the hemispherical apex")
    material = value["material"]
    _keys(material, default_scene()["material"], "material")
    if not isinstance(material["name"], str) or not 1 <= len(material["name"]) <= 200 or material["status"] != "user_assumed":
        raise ValueError("Material identity and assumed status are required")
    epsilon = _number(material["epsilon_r"], "epsilon_r", 1.01, 20)
    _number(material["loss_tangent"], "loss_tangent", 0, 0.2)
    if material["reference_frequency_Hz"] != frequency:
        raise ValueError("Material frequency extrapolation is not supported")
    realization = value["realization"]
    _keys(realization, default_scene()["realization"], "realization")
    low = _number(realization["min_thickness_m"], "min_thickness_m", 0.0001, 0.1)
    high = _number(realization["max_thickness_m"], "max_thickness_m", low + 1e-6, 0.1)
    step = _number(realization["thickness_step_m"], "thickness_step_m", 1e-6, high - low)
    if high - low < C0 / frequency / (math.sqrt(epsilon) - 1) + step:
        raise ValueError("Thickness range needs one full 2π phase span plus one quantization step")
    design = value["design"]
    _keys(design, default_scene()["design"], "design")
    _number(design["coefficient_step_rad"], "coefficient_step_rad", 0.001, 1)
    if not isinstance(design["bounds_rad"], list) or len(design["bounds_rad"]) != 4:
        raise ValueError("Four coefficient bounds are required")
    for bounds in design["bounds_rad"]:
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError("Each coefficient needs lower and upper bounds")
        lo = _number(bounds[0], "phase lower bound", -10, 10)
        _number(bounds[1], "phase upper bound", lo + 0.001, 10)
    validate_coefficients(value, design["coefficients_rad"])
    solver = value["solver"]
    _keys(solver, default_scene()["solver"], "solver")
    if solver["fidelity"] != "analytical":
        raise ValueError("This evaluator supports scalar analytical fidelity only")
    _integer(solver["patch_chunk_size"], "patch_chunk_size", 256, 65536)
    observation = value["observation"]
    _keys(observation, default_scene()["observation"], "observation")
    offsets = observation["offsets_m"]
    if not isinstance(offsets, list) or not 1 <= len(offsets) <= 9 or offsets[0] != [0, 0, 0]:
        raise ValueError("One to nine probes are required, with the target first")
    for item in offsets:
        offset = _vector(item, "observation offset")
        if any(abs(x) > 100 for x in offset[:2]) or abs(offset[2]) > 1000 or target[2] + offset[2] <= center[2] + radius + 1:
            raise ValueError("Observation offsets must be bounded and beyond the apex")
    optimization = value["optimization"]
    _keys(optimization, default_scene()["optimization"], "optimization")
    if optimization["mode"] != "ado":
        raise ValueError("Only the declared ADO mode is admitted")
    _integer(optimization["seed"], "seed", 0, 2**31 - 1)
    _integer(optimization["max_evaluations"], "max_evaluations", 5, 24)
    _number(optimization["max_seconds"], "max_seconds", 10, 3600)
    _integer(optimization["max_memory_mb"], "max_memory_mb", 256, 2048)
    return deepcopy(value)
