"""Geometry Intermediate Representation (IR) for MetaClaw.

The Geometry IR is a JSON operation list that describes arbitrary
simulation geometry in an engine-agnostic, domain-agnostic way.
An LLM agent generates the IR from freeform user descriptions, and
per-engine translators convert it to native API calls.

Supports RF, optics, and acoustics domains.  The LLM geometry agent
detects the domain from frequency/wavelength keywords and selects
appropriate material properties automatically.

Schema
------
A Geometry IR document is a JSON array of operation objects::

    [
      {"op": "domain", "physics": "rf"},
      {"op": "box", "name": "outer", "center": [0,0,1], "size": [2,2,2],
       "material": "PLA", "eps_r": 2.55},
      {"op": "subtract", "target": "outer", "tool": "void"},
      {"op": "ground_plane", "z": 0, "material": "copper", "thickness": 0.015},
      {"op": "port", "type": "floquet", "location": "top"},
      {"op": "boundary", "xy": "periodic", "z_min": "pec", "z_top": "open"},
      {"op": "frequency", "center_ghz": 77},
      {"op": "output", "terms": ["S11"]}
    ]

All dimensions in millimetres.  Centers are [x, y, z].
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Operation types
# ---------------------------------------------------------------------------
SHAPE_OPS = {"box", "cylinder", "sphere", "polygon_extrude", "ring", "cone", "torus"}
BOOLEAN_OPS = {"subtract", "union", "intersect"}
SETUP_OPS = {"domain", "ground_plane", "port", "excitation", "boundary",
             "frequency", "output", "mesh_override", "assign_material",
             "symmetry", "solver_hint"}
ALL_OPS = SHAPE_OPS | BOOLEAN_OPS | SETUP_OPS

# Valid physics domains
VALID_DOMAINS = {"rf", "electromagnetics", "optics", "acoustics"}

# ---------------------------------------------------------------------------
# Material databases per domain
# ---------------------------------------------------------------------------
RF_METALS = {"copper", "aluminum", "pec", "gold", "silver", "steel",
             "weldable_steel", "tin"}
RF_DIELECTRICS = {"PLA", "ABS", "FR4", "FR4_epoxy", "PETG", "nylon",
                  "Rogers RT/duroid 5880", "Rogers RO4003C", "F4B",
                  "silicon", "glass", "polyimide"}

OPTICS_MATERIALS = {"silicon", "SiO2", "Si3N4", "TiO2", "GaAs", "GaN", "ITO",
                    "gold", "silver", "aluminum", "chromium",
                    "glass", "fused_silica", "sapphire", "diamond",
                    "PMMA", "SU8", "PDMS", "photoresist"}

ACOUSTICS_MATERIALS = {"air", "water", "steel", "aluminum", "copper", "glass",
                       "rubber", "foam", "concrete", "wood", "PLA", "ABS",
                       "polyurethane", "melamine_foam", "fiberglass",
                       "acrylic", "PMMA", "silicone"}

ALL_MATERIALS = RF_METALS | RF_DIELECTRICS | OPTICS_MATERIALS | ACOUSTICS_MATERIALS | {"air", "vacuum", "water"}

# ---------------------------------------------------------------------------
# Excitation / port types per domain
# ---------------------------------------------------------------------------
VALID_EXCITATION = {
    "rf": {"floquet", "waveguide", "lumped", "coaxial", "plane_wave"},
    "electromagnetics": {"floquet", "waveguide", "lumped", "coaxial", "plane_wave", "dipole"},
    "optics": {"plane_wave", "gaussian_beam", "dipole", "floquet"},
    "acoustics": {"plane_wave", "point_source", "piston_source"},
}

# ---------------------------------------------------------------------------
# Output types per domain
# ---------------------------------------------------------------------------
VALID_OUTPUTS = {
    "rf": {"S11", "S12", "S21", "S22", "phase_S11", "phase_S21", "gain",
           "impedance", "insertion_loss"},
    "electromagnetics": {"S11", "S12", "S21", "S22", "phase_S11", "phase_S21",
                         "gain", "far_field", "near_field", "field_profile"},
    "optics": {"reflectance", "transmittance", "absorptance",
               "phase_reflection", "phase_transmission",
               "diffraction_efficiency", "polarization_conversion",
               "far_field", "near_field", "field_profile"},
    "acoustics": {"transmission_loss", "absorption_coefficient",
                  "insertion_loss", "impedance",
                  "far_field", "near_field", "field_profile"},
}
ALL_VALID_OUTPUTS = set()
for v in VALID_OUTPUTS.values():
    ALL_VALID_OUTPUTS |= v

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_geometry_ir(ops: List[Dict[str, Any]]) -> List[str]:
    """Validate a Geometry IR operation list.  Returns list of error strings."""
    errors: List[str] = []
    if not isinstance(ops, list):
        return ["Geometry IR must be a JSON array of operations"]

    names_defined: set = set()
    has_frequency = False
    has_output = False
    has_port = False
    domain = "rf"  # default

    for i, op in enumerate(ops):
        prefix = f"ops[{i}]"
        if not isinstance(op, dict):
            errors.append(f"{prefix}: must be an object")
            continue

        op_type = op.get("op")
        if not op_type:
            errors.append(f"{prefix}: missing 'op' field")
            continue
        if not isinstance(op_type, str) or op_type not in ALL_OPS:
            errors.append(f"{prefix}: unknown op '{op_type}'")
            continue

        # Domain declaration
        if op_type == "domain":
            d = op.get("physics")
            if not isinstance(d, str) or d not in VALID_DOMAINS:
                errors.append(f"{prefix}: domain.physics={d!r} not in {VALID_DOMAINS}")
            else:
                domain = d

        # Shape ops
        elif op_type in SHAPE_OPS:
            name = op.get("name")
            if not isinstance(name, str) or not name.strip():
                errors.append(f"{prefix}: shape op needs 'name'")
            else:
                if name in names_defined:
                    errors.append(f"{prefix}: duplicate object name {name!r}; use a unique name")
                names_defined.add(name)

            if op_type == "box":
                size = op.get("size")
                if not isinstance(size, list) or len(size) != 3:
                    errors.append(f"{prefix}: box needs 'size' as [x, y, z]")
                elif any(not _finite_number(s) or s < 0 for s in size):
                    errors.append(f"{prefix}: box size must contain finite nonnegative numbers")

            elif op_type == "cylinder":
                if "radius" not in op or "height" not in op:
                    errors.append(f"{prefix}: cylinder needs 'radius' and 'height'")

            elif op_type == "sphere":
                if "radius" not in op:
                    errors.append(f"{prefix}: sphere needs 'radius'")

            elif op_type == "ring":
                if "outer_radius" not in op or "inner_radius" not in op:
                    errors.append(f"{prefix}: ring needs 'outer_radius' and 'inner_radius'")
                if "height" not in op:
                    errors.append(f"{prefix}: ring needs 'height'")

            elif op_type == "cone":
                if "radius_bottom" not in op or "radius_top" not in op or "height" not in op:
                    errors.append(f"{prefix}: cone needs 'radius_bottom', 'radius_top', 'height'")

            # Material property check per domain
            mat = op.get("material")
            if mat and domain == "optics":
                if "refractive_index" not in op and "eps_r" not in op and isinstance(mat, str) and mat not in RF_METALS:
                    pass  # Material DB lookup will provide it

            if mat and domain == "acoustics":
                if "density_kg_m3" not in op and "speed_m_s" not in op:
                    pass  # Material DB lookup will provide it

        # Boolean ops
        elif op_type in BOOLEAN_OPS:
            target = op.get("target")
            tool = op.get("tool")
            if not target:
                errors.append(f"{prefix}: boolean op needs 'target'")
            elif not isinstance(target, str) or target not in names_defined:
                errors.append(f"{prefix}: target '{target}' not defined yet")
            if not tool:
                errors.append(f"{prefix}: boolean op needs 'tool'")
            elif not isinstance(tool, str) or tool not in names_defined:
                errors.append(f"{prefix}: tool '{tool}' not defined yet")

        # Setup ops
        elif op_type == "frequency":
            has_frequency = True
            # Accept any frequency field for multi-domain
            has_any = any(k in op for k in ("center_ghz", "center_thz", "center_hz",
                                             "wavelength_nm"))
            if not has_any:
                errors.append(f"{prefix}: frequency needs center_ghz, center_thz, wavelength_nm, or center_hz")

        elif op_type == "output":
            has_output = True
            terms = op.get("terms")
            if not isinstance(terms, list) or not terms:
                errors.append(f"{prefix}: output needs 'terms' array")
            else:
                for t in terms:
                    if not isinstance(t, str) or t not in ALL_VALID_OUTPUTS:
                        errors.append(f"{prefix}: unknown output term '{t}'")

        elif op_type in ("port", "excitation"):
            has_port = True
            etype = op.get("type")
            if etype:
                domain_excitations = VALID_EXCITATION.get(domain, set())
                all_excitations = set()
                for v in VALID_EXCITATION.values():
                    all_excitations |= v
                if not isinstance(etype, str) or etype not in all_excitations:
                    errors.append(f"{prefix}: unknown excitation type '{etype}'")

        elif op_type == "ground_plane":
            name = op.get("name") or "ground_plane"
            if not isinstance(name, str):
                errors.append(f"{prefix}: ground_plane name must be text")
            elif name in names_defined:
                errors.append(f"{prefix}: duplicate object name {name!r}; use a unique name")
            else:
                names_defined.add(name)

        elif op_type == "symmetry":
            planes = op.get("planes")
            if planes and isinstance(planes, list):
                for p in planes:
                    if p not in ("x", "y", "z", "rotational"):
                        errors.append(f"{prefix}: unknown symmetry plane '{p}'")

    if not has_frequency:
        errors.append("missing frequency operation")
    if not has_output:
        errors.append("missing output operation")

    return errors


def _finite_number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


@dataclass
class GeometryComputationInput:
    """A computation-only projection; the caller's editable draft is untouched."""

    ops: List[Dict[str, Any]]
    warnings: List[str]
    errors: List[str]
    suppressed_names: List[str]


def prepare_geometry_ir_for_computation(ops: List[Dict[str, Any]]) -> GeometryComputationInput:
    """Validate numeric inputs and omit zero-volume solids before conversion.

    Draft validation deliberately does not impose a radius ordering or require
    complete materials. Those conditions must remain editable, with diagnostics
    at the computation boundary. Library-backed material property resolution is
    still performed by the existing SimIR material grounding contract.
    """
    errors = validate_geometry_ir(ops)
    result = GeometryComputationInput([], [], errors, [])
    if not isinstance(ops, list):
        return result
    active_names: set[str] = set()
    material_fields = {"eps_r", "mu_r", "loss_tangent", "sigma", "sigma_S_m", "conductivity",
                       "conductivity_s_per_m", "refractive_index", "extinction_coeff",
                       "density_kg_m3", "speed_m_s", "attenuation_db_m"}
    scalar_dimensions = {
        "cylinder": ("radius", "height"), "sphere": ("radius",),
        "ring": ("outer_radius", "inner_radius", "height"),
        "cone": ("radius_bottom", "radius_top", "height"),
        "torus": ("major_radius", "minor_radius"),
        "polygon_extrude": ("height",),
    }
    for index, op in enumerate(ops):
        if not isinstance(op, dict):
            continue
        kind = op.get("op")
        if not isinstance(kind, str) or kind not in ALL_OPS:
            continue
        label = f"ops[{index}] ({op.get('name') or kind})"
        shape = kind in SHAPE_OPS
        dimensions_valid = True
        for field in scalar_dimensions.get(kind, ()):
            value = op.get(field)
            if not _finite_number(value) or value < 0:
                errors.append(f"{label}: {field} must be a finite nonnegative number; resolve its value before computation")
                dimensions_valid = False
        size = op.get("size")
        if kind == "box":
            dimensions_valid = (isinstance(size, list) and len(size) == 3
                                and all(_finite_number(value) and value >= 0 for value in size))
        points = op.get("points")
        if kind == "polygon_extrude":
            if (not isinstance(points, list) or len(points) < 3
                    or any(not isinstance(point, list) or len(point) != 2
                           or any(not _finite_number(value) for value in point) for point in points)):
                errors.append(f"{label}: points must contain at least three finite [x, y] vertices")
                dimensions_valid = False

        suppressed = False
        if shape and dimensions_valid:
            if kind == "box":
                suppressed = any(value == 0 for value in size)
            elif kind in {"cylinder", "sphere"}:
                suppressed = any(op[field] == 0 for field in scalar_dimensions[kind])
            elif kind == "ring":
                suppressed = op["height"] == 0 or op["outer_radius"] == 0 or op["outer_radius"] == op["inner_radius"]
            elif kind == "cone":
                suppressed = op["height"] == 0 or op["radius_bottom"] == op["radius_top"] == 0
            elif kind == "torus":
                suppressed = op["major_radius"] == 0 or op["minor_radius"] == 0
            elif kind == "polygon_extrude":
                area_twice = sum(a[0] * b[1] - b[0] * a[1]
                                 for a, b in zip(points, points[1:] + points[:1]))
                suppressed = op["height"] == 0
                if not suppressed and area_twice == 0:
                    errors.append(f"{label}: polygon has zero signed area or intersecting edges; revise the vertices before computation. The object remains in the draft and is not silently omitted")
        if suppressed:
            name = op.get("name")
            if isinstance(name, str):
                result.suppressed_names.append(name)
            result.warnings.append(f"{label}: zero-volume solid omitted from computation; retained unchanged in the editable draft")
            continue

        for field in ("unit", "length_unit", "units"):
            if field in op and op[field] != "mm":
                errors.append(f"{label}: {field} must be 'mm' for Geometry IR; explicitly convert dimensions to millimetres")
        if "center" in op and (not isinstance(op["center"], list) or len(op["center"]) != 3
                                or any(not _finite_number(value) for value in op["center"])):
            errors.append(f"{label}: center must contain three finite numbers")
        if "axis" in op and op["axis"] not in ("x", "y", "z"):
            errors.append(f"{label}: axis must be x, y or z")

        if kind == "ring" and dimensions_valid and op["inner_radius"] > op["outer_radius"]:
            errors.append(f"{label}: the declared inner_radius exceeds outer_radius, so this ring operation cannot form the requested solid; choose the intended radius roles or use explicit geometry operations. Values were not swapped")
        if shape or kind in {"ground_plane", "assign_material"}:
            material = op.get("material")
            if kind == "ground_plane" and "material" not in op:
                result.warnings.append(f"{label}: material is not specified; the legacy ground-plane contract selects copper. Declare a material explicitly to remove this warning")
            elif not isinstance(material, str) or not material.strip():
                errors.append(f"{label}: material is missing; select a library material or supply an explicit material name and numerical properties")
            for field in material_fields & op.keys():
                if not _finite_number(op[field]):
                    errors.append(f"{label}: material value {field} must be a finite number; correct the material before computation")
            if "conductivity" in op:
                for field in ("conductivity_s_per_m", "sigma_S_m", "sigma"):
                    if field in op and op[field] != op["conductivity"]:
                        errors.append(f"{label}: conductivity and {field} disagree; choose one consistent conductivity in S/m")
        if kind == "ground_plane":
            for field in ("z", "thickness"):
                if field in op and (not _finite_number(op[field]) or (field == "thickness" and op[field] < 0)):
                    errors.append(f"{label}: {field} must be finite" + (" and nonnegative" if field == "thickness" else ""))
            if size is not None and (not isinstance(size, list) or len(size) not in (2, 3)
                                     or any(not _finite_number(value) or value < 0 for value in size)):
                errors.append(f"{label}: size must be two or three finite nonnegative numbers")
        if kind == "frequency":
            for field in ("center_ghz", "center_thz", "center_hz", "wavelength_nm", "start_ghz", "stop_ghz", "span_ghz"):
                if field in op and (not _finite_number(op[field]) or op[field] <= 0):
                    errors.append(f"{label}: {field} must be a finite positive number")
        if kind == "mesh_override" and "max_cell_size" in op:
            if not _finite_number(op["max_cell_size"]) or op["max_cell_size"] <= 0:
                errors.append(f"{label}: max_cell_size must be a finite positive number")
        if kind in BOOLEAN_OPS or kind == "assign_material":
            for field in (("target", "tool") if kind in BOOLEAN_OPS else ("target",)):
                name = op.get(field)
                if not isinstance(name, str) or name not in active_names:
                    disposition = "suppressed" if name in result.suppressed_names else "missing or not yet defined"
                    errors.append(f"{label}: {field} references {disposition} object {name!r}; remove or revise this operation before computation")
            if kind in BOOLEAN_OPS and op.get("target") == op.get("tool"):
                errors.append(f"{label}: target and tool refer to the same object; choose distinct geometry objects")
        if shape or kind == "ground_plane":
            name = op.get("name") or "ground_plane"
            if isinstance(name, str):
                active_names.add(name)
        computational_op = deepcopy(op)
        if "conductivity" in op and (shape or kind in {"ground_plane", "assign_material"}):
            computational_op["conductivity_s_per_m"] = computational_op.pop("conductivity")
            result.warnings.append(f"{label}: conductivity is explicitly interpreted in S/m for computation; the editable draft is unchanged")
        result.ops.append(computational_op)
    # Avoid repeating identical draft/computation diagnostics in the UI.
    result.errors = list(dict.fromkeys(errors))
    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def wavelength_mm(freq_ghz: float) -> float:
    """Free-space wavelength in mm from frequency in GHz."""
    return 299.792458 / freq_ghz


def wavelength_nm_to_thz(wl_nm: float) -> float:
    """Convert wavelength in nm to frequency in THz."""
    return 299_792.458 / wl_nm


def freq_hz_to_wavelength_mm(freq_hz: float) -> float:
    """Convert frequency in Hz to wavelength in mm (for acoustics in air)."""
    speed_air = 343.0  # m/s at 20°C
    return speed_air / freq_hz * 1000


def detect_domain(ops: List[Dict[str, Any]]) -> str:
    """Detect the physics domain from the operation list."""
    for op in ops:
        if op.get("op") == "domain":
            return op.get("physics", "rf")

    # Auto-detect from frequency
    for op in ops:
        if op.get("op") == "frequency":
            if "wavelength_nm" in op or "center_thz" in op:
                return "optics"
            if "center_hz" in op:
                freq_hz = op["center_hz"]
                if freq_hz < 1e6:
                    return "acoustics"
            if "center_ghz" in op:
                freq_ghz = op["center_ghz"]
                if freq_ghz > 1000:
                    return "optics"  # likely THz/optical
    return "rf"


# ---------------------------------------------------------------------------
# Extract simulation metadata from IR
# ---------------------------------------------------------------------------
def extract_sim_params(ops: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract key simulation parameters from a validated IR."""
    domain = detect_domain(ops)

    params: Dict[str, Any] = {
        "domain": domain,
        "shapes": [],
        "booleans": [],
        "frequency_ghz": None,
        "frequency_thz": None,
        "frequency_hz": None,
        "wavelength_nm": None,
        "outputs": [],
        "ports": [],
        "boundaries": {},
        "ground_plane": None,
        "symmetry": [],
        "solver_hints": {},
    }

    for op in ops:
        op_type = op.get("op")
        if op_type in SHAPE_OPS:
            params["shapes"].append(op)
        elif op_type in BOOLEAN_OPS:
            params["booleans"].append(op)
        elif op_type == "frequency":
            params["frequency_ghz"] = op.get("center_ghz")
            params["frequency_thz"] = op.get("center_thz")
            params["frequency_hz"] = op.get("center_hz")
            params["wavelength_nm"] = op.get("wavelength_nm")
            if op.get("span_ghz"):
                params["frequency_span_ghz"] = op["span_ghz"]
        elif op_type == "output":
            params["outputs"] = op.get("terms", [])
        elif op_type in ("port", "excitation"):
            params["ports"].append(op)
        elif op_type == "boundary":
            params["boundaries"] = {k: v for k, v in op.items() if k != "op"}
        elif op_type == "ground_plane":
            params["ground_plane"] = op
        elif op_type == "symmetry":
            params["symmetry"] = op.get("planes", [])
        elif op_type == "solver_hint":
            params["solver_hints"] = {k: v for k, v in op.items() if k != "op"}

    # Compute bounding box from shapes
    if params["shapes"]:
        all_mins = []
        all_maxs = []
        for shape in params["shapes"]:
            center = shape.get("center", [0, 0, 0])
            if shape["op"] == "box":
                size = shape.get("size", [1, 1, 1])
                half = [s / 2 for s in size]
                all_mins.append([c - h for c, h in zip(center, half)])
                all_maxs.append([c + h for c, h in zip(center, half)])
            elif shape["op"] == "cylinder":
                r = shape.get("radius", 0.5)
                h = shape.get("height", 1.0)
                all_mins.append([center[0] - r, center[1] - r, center[2] - h / 2])
                all_maxs.append([center[0] + r, center[1] + r, center[2] + h / 2])
            elif shape["op"] == "sphere":
                r = shape.get("radius", 0.5)
                all_mins.append([center[0] - r, center[1] - r, center[2] - r])
                all_maxs.append([center[0] + r, center[1] + r, center[2] + r])
            elif shape["op"] == "ring":
                r = shape.get("outer_radius", 0.5)
                h = shape.get("height", 0.1)
                all_mins.append([center[0] - r, center[1] - r, center[2] - h / 2])
                all_maxs.append([center[0] + r, center[1] + r, center[2] + h / 2])

        if all_mins and all_maxs:
            params["bbox_min"] = [min(m[i] for m in all_mins) for i in range(3)]
            params["bbox_max"] = [max(m[i] for m in all_maxs) for i in range(3)]
            params["cell_width_mm"] = params["bbox_max"][0] - params["bbox_min"][0]
            params["cell_height_mm"] = params["bbox_max"][1] - params["bbox_min"][1]

    return params
