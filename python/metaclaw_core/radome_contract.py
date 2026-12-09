"""Compact, dependency-free contract for a procedurally defined lens cap.

Logical fabrication cells are distinct from full-wave volume discretization.
The numerical evaluator owns a scalar approximation, never a Maxwell guarantee.
"""
from __future__ import annotations

from copy import deepcopy
import math

C0 = 299792458.0
SCHEMA = "metahz.lens-procedural-radome/v1"
CANDIDATE_SCHEMA = "metahz.lens-procedural-radome-candidate/v1"
RESULT_SCHEMA = "metahz.lens-procedural-radome-result/v1"
MAX_CELLS = 100_000_000
COEFFICIENT_NAMES = ["piston", "radial_quadratic", "radial_quartic", "astigmatism"]


def default_scene():
    pitch = C0 / 60e9 / 8
    return {"schema": SCHEMA, "id": "radome-60ghz-10000x10000-3km", "revision": 1,
            "name": "3 km lens cap — 60 GHz — 10,000 × 10,000 cells", "frequency_Hz": 60e9,
            "source_m": [0., 0., 0.], "target_m": [0., 0., 3000.],
            "grid_shape": [10000, 10000], "pitch_m": pitch, "cap_radius_m": .75*10000*pitch,
            "material": {"name": "Bambu PLA (assumed)", "epsilon_r": 2.57, "loss_tangent": .015,
                         "status": "user_assumed", "reference_frequency_Hz": 60e9},
            "realization": {"min_thickness_m": .0004, "max_thickness_m": .009, "thickness_step_m": .0001},
            "design": {"coefficients_rad": [0., 0., 0., 0.],
                       "bounds_rad": [[-3.2, 3.2], [-1.6, 1.6], [-1.6, 1.6], [-1.6, 1.6]],
                       "coefficient_step_rad": .1},
            "solver": {"fidelity": "analytical", "cell_chunk_size": 65536},
            "observation": {"offsets_m": [[0., 0., 0.], [3., 0., 0.], [-3., 0., 0.], [0., 3., 0.], [0., -3., 0.], [0., 0., -1000.], [0., 0., 1000.]]},
            "optimization": {"mode": "ado", "seed": 19, "max_evaluations": 6, "max_seconds": 900., "max_memory_mb": 512}}


def _keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{name} requires exactly: {', '.join(expected)}")


def _number(value, name, lo, hi):
    if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"{name} must be finite in [{lo}, {hi}]")
    return value


def _integer(value, name, lo, hi):
    _number(value, name, lo, hi)
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _vector(value, name):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} requires three SI coordinates")
    return [_number(v, name, -1e6, 1e6) for v in value]


def validate_coefficients(scene, values):
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError("Exactly four phase-basis coefficients are required")
    step = scene["design"]["coefficient_step_rad"]
    for value, bound in zip(values, scene["design"]["bounds_rad"]):
        _number(value, "phase coefficient", *bound)
        if abs((value-bound[0])/step-round((value-bound[0])/step)) > 1e-6:
            raise ValueError("Phase coefficient is outside the declared step lattice; no repair")
    return list(values)


def validate_scene(value):
    _keys(value, default_scene(), "Procedural radome scene")
    if value["schema"] != SCHEMA:
        raise ValueError("Unsupported procedural radome schema")
    for key in ("id", "name"):
        if not isinstance(value[key], str) or not 1 <= len(value[key]) <= 200:
            raise ValueError(f"{key} must be a bounded nonempty string")
    _integer(value["revision"], "revision", 0, 2**31-1)
    frequency = _number(value["frequency_Hz"], "frequency_Hz", 1e9, 300e9)
    source, target = _vector(value["source_m"], "source_m"), _vector(value["target_m"], "target_m")
    shape = value["grid_shape"]
    if not isinstance(shape, list) or len(shape) != 2:
        raise ValueError("grid_shape requires nx, ny")
    for n in shape:
        _integer(n, "logical cell count", 2, 10000)
    if math.prod(shape) > MAX_CELLS:
        raise ValueError("Procedural lens exceeds 100 million logical cells")
    pitch = _number(value["pitch_m"], "pitch_m", 1e-6, .1)
    radius = _number(value["cap_radius_m"], "cap_radius_m", 1e-3, 1e4)
    corner = math.hypot(shape[0]*pitch/2, shape[1]*pitch/2)
    if radius <= corner * 1.01:
        raise ValueError("Cap radius must exceed the full square corner radius by at least 1%")
    if target[2]-source[2] <= radius+1:
        raise ValueError("Target must lie beyond the complete cap along world +z")
    mat = value["material"]
    _keys(mat, ("name", "epsilon_r", "loss_tangent", "status", "reference_frequency_Hz"), "material")
    if not isinstance(mat["name"], str) or not 1 <= len(mat["name"]) <= 200 or mat["status"] != "user_assumed":
        raise ValueError("This preset requires explicitly user-assumed material data")
    _number(mat["epsilon_r"], "epsilon_r", 1.01, 20)
    _number(mat["loss_tangent"], "loss_tangent", 0, .2)
    if mat["reference_frequency_Hz"] != frequency:
        raise ValueError("No material frequency extrapolation is supported in this preset")
    realization = value["realization"]
    _keys(realization, ("min_thickness_m", "max_thickness_m", "thickness_step_m"), "realization")
    lo = _number(realization["min_thickness_m"], "min_thickness_m", 0, .1)
    hi = _number(realization["max_thickness_m"], "max_thickness_m", lo+1e-6, .1)
    _number(realization["thickness_step_m"], "thickness_step_m", 1e-6, hi-lo)
    design = value["design"]
    _keys(design, ("coefficients_rad", "bounds_rad", "coefficient_step_rad"), "design")
    _number(design["coefficient_step_rad"], "coefficient_step_rad", .001, 1)
    if not isinstance(design["bounds_rad"], list) or len(design["bounds_rad"]) != 4:
        raise ValueError("Exactly four coefficient bounds are required")
    for bounds in design["bounds_rad"]:
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError("Each phase bound requires lower and upper")
        lower = _number(bounds[0], "phase lower bound", -10, 10)
        _number(bounds[1], "phase upper bound", lower+.001, 10)
    validate_coefficients(value, design["coefficients_rad"])
    solver = value["solver"]
    _keys(solver, ("fidelity", "cell_chunk_size"), "solver")
    if solver["fidelity"] != "analytical":
        raise ValueError("Procedural cap supports only its declared scalar approximation")
    _integer(solver["cell_chunk_size"], "cell_chunk_size", 256, 65536)
    _keys(value["observation"], ("offsets_m",), "observation")
    offsets = value["observation"]["offsets_m"]
    if not isinstance(offsets, list) or not 1 <= len(offsets) <= 9 or offsets[0] != [0, 0, 0]:
        raise ValueError("One to nine probes required; first offset must be the exact target")
    for offset in offsets:
        _vector(offset, "observation offset")
        if any(abs(v) > 100 for v in offset[:2]) or abs(offset[2]) > 1000 or target[2]+offset[2]-source[2] <= radius+1:
            raise ValueError("Diagnostic offsets must remain within 100 m laterally / 1000 m axially and beyond the cap")
    opt = value["optimization"]
    _keys(opt, ("mode", "seed", "max_evaluations", "max_seconds", "max_memory_mb"), "optimization")
    if opt["mode"] != "ado":
        raise ValueError("Procedural cap optimization uses the configured ADO model")
    _integer(opt["seed"], "seed", 0, 2**31-1)
    _integer(opt["max_evaluations"], "max_evaluations", 5, 24)
    _number(opt["max_seconds"], "max_seconds", 10, 3600)
    _number(opt["max_memory_mb"], "max_memory_mb", 256, 2048)
    return deepcopy(value)
