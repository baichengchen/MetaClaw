"""Versioned multiphysics problem IR and licensed coupling templates.

This module deliberately contains no solver emulation.  It describes a
solver-independent problem, validates the cross references that JSON Schema
cannot express conveniently, and selects only coupling templates whose COMSOL
module requirements are supported by explicit license evidence.
"""

from __future__ import annotations

import copy
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set


MULTIPHYSICS_SCHEMA_NAME = "metaclaw.multiphysics_problem"
MULTIPHYSICS_SCHEMA_VERSION = "1.0"
_IDENTIFIER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]*$")


class MultiphysicsIRError(ValueError):
    """Base class for multiphysics IR errors."""


class MultiphysicsValidationError(MultiphysicsIRError):
    """Raised when a problem does not satisfy the multiphysics IR contract."""


class CouplingTemplateUnavailable(MultiphysicsIRError):
    """Raised when no requested coupling template has sufficient module evidence."""


_MODULE_ALIASES = {
    "RF": "rf",
    "RFMODULE": "rf",
    "RFBATCH": "rf",
    "HEATTRANSFER": "heat_transfer",
    "HEATTRANSFERMODULE": "heat_transfer",
    "HEATTRANSFERBATCH": "heat_transfer",
    "STRUCTURALMECHANICS": "structural_mechanics",
    "STRUCTURALMECHANICSMODULE": "structural_mechanics",
    "STRUCTURALMECHANICSBATCH": "structural_mechanics",
    "ACDC": "acdc",
    "ACDCMODULE": "acdc",
    "ACDCBATCH": "acdc",
}


def normalize_module_id(module: str) -> str:
    """Normalize COMSOL feature names and human module names to stable IDs."""

    compact = re.sub(r"[^A-Za-z0-9]", "", str(module)).upper()
    if compact in _MODULE_ALIASES:
        return _MODULE_ALIASES[compact]
    return re.sub(r"[^a-z0-9]+", "_", str(module).strip().lower()).strip("_")


def _node(
    node_id: str,
    kind: str,
    required_module: str,
    dependent_variables: Sequence[str],
    material_fields: Sequence[str],
    boundary_condition_kinds: Sequence[str],
) -> Dict[str, Any]:
    return {
        "id": node_id,
        "kind": kind,
        "required_module": required_module,
        "dependent_variables": list(dependent_variables),
        "material_fields": list(material_fields),
        "boundary_condition_kinds": list(boundary_condition_kinds),
    }


def _edge(
    edge_id: str,
    kind: str,
    source: str,
    target: str,
    transferred_quantities: Sequence[str],
    iteration: str,
) -> Dict[str, Any]:
    return {
        "id": edge_id,
        "kind": kind,
        "source": source,
        "target": target,
        "direction": "directed",
        "transferred_quantities": list(transferred_quantities),
        "iteration": iteration,
    }


# The registry is data, not executable solver logic.  Each template contains the
# contract needed to construct or verify a real model and to reject incomplete
# data before invoking a licensed solver.
COUPLING_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "rf_nearfield_probe": {
        "id": "rf_nearfield_probe",
        "version": "1.0",
        "title": "RF near-field probe",
        "description": (
            "Frequency-domain electromagnetic excitation with mesh-aligned complex "
            "electric- and magnetic-field sampling at every vertex of a reviewed "
            "component mesh. The separately certified template binding determines "
            "whether that mesh is the intended near-field region."
        ),
        "required_modules": ["rf"],
        "physics_nodes": [
            _node(
                "rf",
                "electromagnetic_waves_frequency_domain",
                "rf",
                ["electric_field", "magnetic_field"],
                [
                    "relative_permittivity",
                    "relative_permeability",
                    "electrical_conductivity",
                    "loss_tangent",
                ],
                ["port", "lumped_port", "perfect_electric_conductor", "impedance", "scattering"],
            )
        ],
        # A one-node physics problem has no inter-physics coupling edge.  The
        # empty list is deliberate and is accepted only for a single node by
        # validate_multiphysics_problem().
        "coupling_edges": [],
        "input_parameters": [
            {"name": "frequency", "unit": "Hz", "minimum": 0.0, "exclusive_minimum": True},
            {"name": "input_power", "unit": "W", "minimum": 0.0, "exclusive_minimum": True},
        ],
        "geometry_parameters": [],
        "initial_condition_kinds": [],
        "requested_fields": [
            {"name": "electric_field", "unit": "V/m", "comsol_interface_tag": "emw"},
            {"name": "magnetic_field", "unit": "A/m", "comsol_interface_tag": "emw"},
        ],
        "quantities_of_interest": [
            {"name": "maximum_electric_field", "unit": "V/m"},
            {"name": "maximum_magnetic_field", "unit": "A/m"},
        ],
        "solver_defaults": {
            "study_kind": "frequency_domain",
            "numerical_method": "finite_element",
            "coupling_strategy": "single_physics",
            "relative_tolerance": 1e-3,
            "maximum_nonlinear_iterations": 25,
            "mesh_fidelity": "physics_controlled_fine",
        },
        "invariants": [
            "frequency > 0 Hz",
            "input power > 0 W",
            "the reviewed MPH template defines a driven RF excitation",
            "the configured dataset covers every vertex of the configured component mesh",
            "the configured component mesh is reviewed as the intended near-field sampling region",
            "the COMSOL RF interface tag used by the field expressions is explicitly reviewed",
        ],
        "fidelity_levels": ["coarse", "standard", "converged"],
    },
    "rf_farfield_probe": {
        "id": "rf_farfield_probe",
        "version": "1.0",
        "title": "RF far-field realized-gain probe",
        "description": (
            "Frequency-domain antenna excitation with a reviewed homogeneous "
            "far-field domain/calculation feature and an explicit angular "
            "realized-gain export contract. The profile validates existing MPH "
            "bindings; it does not construct or repair them."
        ),
        "required_modules": ["rf"],
        "physics_nodes": [
            _node(
                "rf",
                "electromagnetic_waves_frequency_domain",
                "rf",
                ["electric_field", "far_field_electric_field", "realized_gain"],
                [
                    "relative_permittivity",
                    "relative_permeability",
                    "electrical_conductivity",
                    "loss_tangent",
                ],
                [
                    "port",
                    "lumped_port",
                    "perfect_electric_conductor",
                    "impedance",
                    "scattering",
                    "far_field_domain",
                    "far_field_calculation",
                ],
            )
        ],
        "coupling_edges": [],
        "input_parameters": [
            {"name": "frequency", "unit": "Hz", "minimum": 0.0, "exclusive_minimum": True},
            {"name": "input_power", "unit": "W", "minimum": 0.0, "exclusive_minimum": True},
        ],
        "geometry_parameters": [],
        "initial_condition_kinds": [],
        "requested_fields": [
            {
                "name": "far_field_realized_gain_db",
                "unit": "dB",
                "comsol_expression": "emw.rGaindBEfar",
            }
        ],
        "quantities_of_interest": [
            {"name": "maximum_realized_gain_db", "unit": "dB"},
        ],
        "solver_defaults": {
            "study_kind": "frequency_domain",
            "numerical_method": "finite_element",
            "coupling_strategy": "single_physics",
            "relative_tolerance": 1e-3,
            "maximum_nonlinear_iterations": 25,
            "mesh_fidelity": "physics_controlled_fine",
        },
        "invariants": [
            "frequency > 0 Hz",
            "input power > 0 W",
            "the reviewed MPH template defines the driven port or lumped-port excitation",
            "the far-field domain is homogeneous and encloses every radiator and scatterer",
            "the far-field calculation boundary is a reviewed closed surface",
            "the far-field variable name is Efar",
            "realized gain uses accepted-power source normalization",
            "the angular CSV dataset and export implementation are independently reviewed before launch",
        ],
        "fidelity_levels": ["coarse", "standard", "converged"],
    },
    "rf_heat_thermal_expansion": {
        "id": "rf_heat_thermal_expansion",
        "version": "1.0",
        "title": "RF loss to heat transfer to thermal expansion",
        "description": (
            "Frequency-domain electromagnetic loss drives heat transfer in solids; "
            "the temperature field drives thermal strain in solid mechanics."
        ),
        "required_modules": ["rf", "heat_transfer", "structural_mechanics"],
        "physics_nodes": [
            _node(
                "rf",
                "electromagnetic_waves_frequency_domain",
                "rf",
                ["electric_field", "magnetic_field"],
                [
                    "relative_permittivity",
                    "relative_permeability",
                    "electrical_conductivity",
                    "loss_tangent",
                ],
                ["port", "perfect_electric_conductor", "impedance", "scattering"],
            ),
            _node(
                "heat",
                "heat_transfer_in_solids",
                "heat_transfer",
                ["temperature"],
                ["density", "heat_capacity", "thermal_conductivity"],
                ["temperature", "heat_flux", "thermal_insulation", "convection"],
            ),
            _node(
                "solid",
                "solid_mechanics",
                "structural_mechanics",
                ["displacement"],
                [
                    "density",
                    "youngs_modulus",
                    "poisson_ratio",
                    "thermal_expansion_coefficient",
                    "reference_temperature",
                ],
                ["fixed_constraint", "prescribed_displacement", "free"],
            ),
        ],
        "coupling_edges": [
            _edge(
                "rf_loss_to_heat",
                "electromagnetic_heating",
                "rf",
                "heat",
                ["electromagnetic_power_loss_density"],
                "segregated_or_fully_coupled",
            ),
            _edge(
                "temperature_to_strain",
                "thermal_expansion",
                "heat",
                "solid",
                ["temperature", "thermal_strain"],
                "segregated_or_fully_coupled",
            ),
        ],
        "input_parameters": [
            {"name": "frequency", "unit": "Hz", "minimum": 0.0, "exclusive_minimum": True},
            {"name": "input_power", "unit": "W", "minimum": 0.0},
            {"name": "ambient_temperature", "unit": "K", "minimum": 0.0},
            {"name": "reference_temperature", "unit": "K", "minimum": 0.0},
        ],
        "geometry_parameters": [
            {"name": "length", "unit": "m", "minimum": 0.0, "exclusive_minimum": True},
            {"name": "width", "unit": "m", "minimum": 0.0, "exclusive_minimum": True},
            {"name": "height", "unit": "m", "minimum": 0.0, "exclusive_minimum": True},
        ],
        "initial_condition_kinds": ["initial_temperature", "initial_displacement"],
        "requested_fields": [
            {"name": "electric_field", "unit": "V/m"},
            {"name": "magnetic_field", "unit": "A/m"},
            {"name": "electromagnetic_power_loss_density", "unit": "W/m^3"},
            {"name": "temperature", "unit": "K"},
            {"name": "displacement", "unit": "m"},
            {"name": "von_mises_stress", "unit": "Pa"},
        ],
        "quantities_of_interest": [
            {"name": "s_parameters", "unit": "1"},
            {"name": "maximum_temperature", "unit": "K"},
            {"name": "maximum_displacement", "unit": "m"},
            {"name": "maximum_von_mises_stress", "unit": "Pa"},
        ],
        "solver_defaults": {
            "study_kind": "frequency_stationary",
            "numerical_method": "finite_element",
            "coupling_strategy": "segregated",
            "relative_tolerance": 1e-3,
            "maximum_nonlinear_iterations": 50,
            "mesh_fidelity": "physics_controlled_normal",
        },
        "invariants": [
            "frequency > 0 Hz",
            "absolute temperature >= 0 K",
            "all material domains have electromagnetic, thermal, and structural fields",
            "all driven ports have a reference impedance",
        ],
        "fidelity_levels": ["coarse", "standard", "converged"],
    },
    "joule_heat_thermal_expansion": {
        "id": "joule_heat_thermal_expansion",
        "version": "1.0",
        "title": "Joule heating to heat transfer to thermal expansion",
        "description": (
            "Electric currents generate resistive losses that drive heat transfer; "
            "the temperature field drives thermal strain in solid mechanics."
        ),
        "required_modules": ["acdc", "heat_transfer", "structural_mechanics"],
        "physics_nodes": [
            _node(
                "electric_currents",
                "electric_currents",
                "acdc",
                ["electric_potential", "current_density"],
                ["electrical_conductivity", "relative_permittivity"],
                ["terminal", "ground", "electric_insulation"],
            ),
            _node(
                "heat",
                "heat_transfer_in_solids",
                "heat_transfer",
                ["temperature"],
                ["density", "heat_capacity", "thermal_conductivity"],
                ["temperature", "heat_flux", "thermal_insulation", "convection"],
            ),
            _node(
                "solid",
                "solid_mechanics",
                "structural_mechanics",
                ["displacement"],
                [
                    "density",
                    "youngs_modulus",
                    "poisson_ratio",
                    "thermal_expansion_coefficient",
                    "reference_temperature",
                ],
                ["fixed_constraint", "prescribed_displacement", "free"],
            ),
        ],
        "coupling_edges": [
            _edge(
                "joule_loss_to_heat",
                "joule_heating",
                "electric_currents",
                "heat",
                ["resistive_power_loss_density"],
                "segregated_or_fully_coupled",
            ),
            _edge(
                "temperature_to_strain",
                "thermal_expansion",
                "heat",
                "solid",
                ["temperature", "thermal_strain"],
                "segregated_or_fully_coupled",
            ),
        ],
        "input_parameters": [
            {"name": "source_voltage", "unit": "V"},
            {"name": "ambient_temperature", "unit": "K", "minimum": 0.0},
            {"name": "reference_temperature", "unit": "K", "minimum": 0.0},
        ],
        "geometry_parameters": [
            {"name": "length", "unit": "m", "minimum": 0.0, "exclusive_minimum": True},
            {"name": "width", "unit": "m", "minimum": 0.0, "exclusive_minimum": True},
            {"name": "height", "unit": "m", "minimum": 0.0, "exclusive_minimum": True},
        ],
        "initial_condition_kinds": ["initial_temperature", "initial_displacement"],
        "requested_fields": [
            {"name": "electric_potential", "unit": "V"},
            {"name": "current_density", "unit": "A/m^2"},
            {"name": "resistive_power_loss_density", "unit": "W/m^3"},
            {"name": "temperature", "unit": "K"},
            {"name": "displacement", "unit": "m"},
            {"name": "von_mises_stress", "unit": "Pa"},
        ],
        "quantities_of_interest": [
            {"name": "maximum_temperature", "unit": "K"},
            {"name": "maximum_displacement", "unit": "m"},
            {"name": "maximum_von_mises_stress", "unit": "Pa"},
        ],
        "solver_defaults": {
            "study_kind": "stationary",
            "numerical_method": "finite_element",
            "coupling_strategy": "segregated",
            "relative_tolerance": 1e-3,
            "maximum_nonlinear_iterations": 50,
            "mesh_fidelity": "physics_controlled_normal",
        },
        "invariants": [
            "absolute temperature >= 0 K",
            "at least one terminal and one ground boundary are assigned",
            "all conductive domains have positive electrical conductivity",
            "all structural domains have thermal expansion data",
        ],
        "fidelity_levels": ["coarse", "standard", "converged"],
    },
}

_TEMPLATE_PRIORITY = (
    "rf_heat_thermal_expansion",
    "joule_heat_thermal_expansion",
    "rf_nearfield_probe",
    "rf_farfield_probe",
)


def list_coupling_templates() -> List[Dict[str, Any]]:
    """Return defensive copies of all templates in deterministic priority order."""

    return [copy.deepcopy(COUPLING_TEMPLATES[key]) for key in _TEMPLATE_PRIORITY]


def get_coupling_template(template_id: str) -> Dict[str, Any]:
    """Return one coupling template or raise a useful error."""

    try:
        return copy.deepcopy(COUPLING_TEMPLATES[template_id])
    except KeyError as exc:
        choices = ", ".join(_TEMPLATE_PRIORITY)
        raise MultiphysicsIRError(
            f"unknown coupling template {template_id!r}; expected one of: {choices}"
        ) from exc


def select_coupling_template(
    available_modules: Iterable[str], preferred: Optional[str] = None
) -> Dict[str, Any]:
    """Choose the highest-priority template supported by license module evidence.

    ``available_modules`` must represent positively evidenced modules, not merely
    products that happen to be installed.  The returned ``selection`` block
    records exactly what evidence was used for the decision.
    """

    normalized = {normalize_module_id(item) for item in available_modules if str(item).strip()}
    order = [preferred] if preferred is not None else list(_TEMPLATE_PRIORITY)
    if preferred is not None and preferred not in COUPLING_TEMPLATES:
        get_coupling_template(preferred)  # raises the canonical message

    missing_by_template: Dict[str, List[str]] = {}
    for template_id in order:
        template = get_coupling_template(str(template_id))
        required = {normalize_module_id(item) for item in template["required_modules"]}
        missing = sorted(required - normalized)
        if not missing:
            template["selection"] = {
                "licensed_modules": sorted(normalized),
                "required_modules": sorted(required),
                "fallback_used": preferred is None and template_id != _TEMPLATE_PRIORITY[0],
            }
            return template
        missing_by_template[str(template_id)] = missing

    detail = "; ".join(
        f"{template_id}: missing {', '.join(missing)}"
        for template_id, missing in missing_by_template.items()
    )
    raise CouplingTemplateUnavailable(
        "no coupling template is supported by the supplied module evidence"
        + (f" ({detail})" if detail else "")
    )


def build_multiphysics_problem(
    *,
    problem_id: str,
    template_id: str,
    geometry: Mapping[str, Any],
    materials: Sequence[Mapping[str, Any]],
    parameters: Optional[Mapping[str, Any]] = None,
    material_assignments: Optional[Sequence[Mapping[str, Any]]] = None,
    boundary_conditions: Optional[Sequence[Mapping[str, Any]]] = None,
    initial_conditions: Optional[Sequence[Mapping[str, Any]]] = None,
    excitations: Optional[Sequence[Mapping[str, Any]]] = None,
    frequency_time: Optional[Mapping[str, Any]] = None,
    mesh: Optional[Mapping[str, Any]] = None,
    coordinate_system: Optional[Mapping[str, Any]] = None,
    provenance: Optional[Mapping[str, Any]] = None,
    uncertainty: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct and validate a current-version problem from a registry template."""

    template = get_coupling_template(template_id)
    problem: Dict[str, Any] = {
        "schema_name": MULTIPHYSICS_SCHEMA_NAME,
        "schema_version": MULTIPHYSICS_SCHEMA_VERSION,
        "problem_id": problem_id,
        "template": {"id": template["id"], "version": template["version"]},
        "parameters": copy.deepcopy(dict(parameters or {})),
        "geometry": copy.deepcopy(dict(geometry)),
        "coordinate_system": copy.deepcopy(
            dict(coordinate_system or {"kind": "cartesian", "length_unit": "m"})
        ),
        "mesh": copy.deepcopy(
            dict(
                mesh
                or {
                    "strategy": "physics_controlled",
                    "fidelity": template["solver_defaults"]["mesh_fidelity"],
                }
            )
        ),
        "physics_nodes": copy.deepcopy(template["physics_nodes"]),
        "coupling_edges": copy.deepcopy(template["coupling_edges"]),
        "materials": copy.deepcopy(list(materials)),
        "material_assignments": copy.deepcopy(list(material_assignments or [])),
        "boundary_conditions": copy.deepcopy(list(boundary_conditions or [])),
        "initial_conditions": copy.deepcopy(list(initial_conditions or [])),
        "excitations": copy.deepcopy(list(excitations or [])),
        "frequency_time": copy.deepcopy(dict(frequency_time or {})),
        "requested_fields": copy.deepcopy(template["requested_fields"]),
        "quantities_of_interest": copy.deepcopy(template["quantities_of_interest"]),
        "solver_fidelity": copy.deepcopy(template["solver_defaults"]),
        "units": {"system": "SI", "absolute_temperature": "K", "angle": "rad"},
        "provenance": copy.deepcopy(dict(provenance or {})),
        "uncertainty": copy.deepcopy(dict(uncertainty or {})),
    }
    errors = validate_multiphysics_problem(problem)
    if errors:
        raise MultiphysicsValidationError("; ".join(errors))
    return problem


def _is_mapping(value: Any) -> bool:
    return isinstance(value, Mapping)


def _validate_identifier(value: Any, field: str, errors: List[str]) -> None:
    if not isinstance(value, str) or not _IDENTIFIER_RE.match(value):
        errors.append(f"{field} must be a non-empty stable identifier")


def _validate_named_sequence(
    problem: Mapping[str, Any], field: str, errors: List[str], *, required: bool = False
) -> Set[str]:
    value = problem.get(field)
    if value is None and not required:
        return set()
    if not isinstance(value, list):
        errors.append(f"{field} must be a list")
        return set()
    identifiers: Set[str] = set()
    for index, item in enumerate(value):
        if not _is_mapping(item):
            errors.append(f"{field}[{index}] must be an object")
            continue
        item_id = item.get("id")
        if item_id is None and field in {"requested_fields", "quantities_of_interest"}:
            item_id = item.get("name")
        if not isinstance(item_id, str) or not item_id.strip():
            errors.append(f"{field}[{index}] requires id or name")
            continue
        if item_id in identifiers:
            errors.append(f"{field} contains duplicate identifier {item_id!r}")
        identifiers.add(item_id)
    return identifiers


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def _validate_far_field_axis(
    value: Any,
    field: str,
    errors: List[str],
    *,
    minimum: float,
    maximum: float,
) -> None:
    if not _is_mapping(value):
        errors.append(f"{field} must be an object")
        return
    start = _finite_number(value.get("start"))
    stop = _finite_number(value.get("stop"))
    step = _finite_number(value.get("step"))
    if value.get("unit") != "deg":
        errors.append(f"{field}.unit must be 'deg'")
    if start is None or stop is None or step is None:
        errors.append(f"{field} start, stop, and step must be finite numbers")
        return
    if start < minimum or stop > maximum or stop < start:
        errors.append(
            f"{field} must satisfy {minimum:g} <= start <= stop <= {maximum:g}"
        )
    if step <= 0:
        errors.append(f"{field}.step must be greater than zero")
        return
    sample_intervals = (stop - start) / step
    if not math.isclose(sample_intervals, round(sample_intervals), rel_tol=0.0, abs_tol=1e-9):
        errors.append(f"{field} range must contain an integral number of steps")


def _validate_rf_farfield_contract(problem: Mapping[str, Any], errors: List[str]) -> None:
    outputs = problem.get("far_field_outputs")
    if not isinstance(outputs, list) or len(outputs) != 1:
        errors.append("rf_farfield_probe requires exactly one far_field_outputs entry")
        return
    output = outputs[0]
    if not _is_mapping(output):
        errors.append("far_field_outputs[0] must be an object")
        return
    _validate_identifier(output.get("id"), "far_field_outputs[0].id", errors)
    expected_scalars = {
        "kind": "far_field",
        "format": "csv",
        "quantity": "realized_gain_db",
        "unit": "dB",
        "far_field_variable": "Efar",
        "source_normalization": "accepted_power_port_realized_gain",
        "coordinate_system": "spherical_theta_phi",
    }
    for key, expected in expected_scalars.items():
        if output.get(key) != expected:
            errors.append(f"far_field_outputs[0].{key} must be {expected!r}")
    interface_tag = output.get("comsol_interface_tag")
    if not isinstance(interface_tag, str) or not _IDENTIFIER_RE.fullmatch(interface_tag):
        errors.append("far_field_outputs[0].comsol_interface_tag must be a stable COMSOL tag")
    elif output.get("comsol_expression") != f"{interface_tag}.rGaindBEfar":
        errors.append(
            "far_field_outputs[0].comsol_expression must be the selected interface's "
            "rGaindBEfar operator"
        )
    for key in (
        "component_tag",
        "geometry_tag",
        "mesh_tag",
        "study_tag",
        "dataset_tag",
        "source_feature_tag",
        "far_field_domain_feature_tag",
        "far_field_calculation_feature_tag",
    ):
        _validate_identifier(output.get(key), f"far_field_outputs[0].{key}", errors)
    _validate_far_field_axis(
        output.get("theta"),
        "far_field_outputs[0].theta",
        errors,
        minimum=0.0,
        maximum=180.0,
    )
    _validate_far_field_axis(
        output.get("phi"),
        "far_field_outputs[0].phi",
        errors,
        minimum=-360.0,
        maximum=360.0,
    )

    geometry = problem.get("geometry")
    objects = geometry.get("objects") if _is_mapping(geometry) else None
    roles = {
        item.get("role")
        for item in objects or []
        if _is_mapping(item) and isinstance(item.get("role"), str)
    }
    required_roles = {"radiator", "homogeneous_far_field_domain", "far_field_boundary"}
    missing_roles = sorted(required_roles - roles)
    if missing_roles:
        errors.append("rf_farfield_probe geometry omits roles: " + ", ".join(missing_roles))
    if not problem.get("excitations"):
        errors.append("rf_farfield_probe requires a reviewed excitation binding")
    if not problem.get("boundary_conditions"):
        errors.append("rf_farfield_probe requires reviewed open/far-field boundary bindings")


def validate_multiphysics_problem(problem: Any) -> List[str]:
    """Return deterministic semantic validation errors for a problem document."""

    errors: List[str] = []
    if not _is_mapping(problem):
        return ["multiphysics must be an object"]

    if problem.get("schema_name", MULTIPHYSICS_SCHEMA_NAME) != MULTIPHYSICS_SCHEMA_NAME:
        errors.append(f"schema_name must be {MULTIPHYSICS_SCHEMA_NAME!r}")
    if problem.get("schema_version") != MULTIPHYSICS_SCHEMA_VERSION:
        errors.append(
            f"schema_version must be {MULTIPHYSICS_SCHEMA_VERSION!r}; migrate older documents first"
        )
    _validate_identifier(problem.get("problem_id"), "problem_id", errors)

    template = problem.get("template")
    if not _is_mapping(template):
        errors.append("template must be an object with id and version")
    else:
        template_id = template.get("id")
        if template_id not in COUPLING_TEMPLATES:
            errors.append(f"template.id is not registered: {template_id!r}")
        elif template.get("version") != COUPLING_TEMPLATES[str(template_id)]["version"]:
            errors.append("template.version does not match the registered template")

    for field in ("geometry", "coordinate_system", "mesh", "solver_fidelity", "units"):
        if not _is_mapping(problem.get(field)) or not problem.get(field):
            errors.append(f"{field} must be a non-empty object")

    if not _is_mapping(problem.get("parameters", {})):
        errors.append("parameters must be an object")
    if not _is_mapping(problem.get("frequency_time", {})):
        errors.append("frequency_time must be an object")
    if not _is_mapping(problem.get("provenance", {})):
        errors.append("provenance must be an object")
    if not _is_mapping(problem.get("uncertainty", {})):
        errors.append("uncertainty must be an object")

    node_ids = _validate_named_sequence(problem, "physics_nodes", errors, required=True)
    edge_ids = _validate_named_sequence(problem, "coupling_edges", errors, required=True)
    material_ids = _validate_named_sequence(problem, "materials", errors, required=True)
    _validate_named_sequence(problem, "material_assignments", errors)
    _validate_named_sequence(problem, "boundary_conditions", errors)
    _validate_named_sequence(problem, "initial_conditions", errors)
    _validate_named_sequence(problem, "excitations", errors)
    _validate_named_sequence(problem, "requested_fields", errors, required=True)
    _validate_named_sequence(problem, "quantities_of_interest", errors, required=True)

    if not node_ids:
        errors.append("physics_nodes must contain at least one node")
    if not edge_ids and len(node_ids) > 1:
        errors.append("coupling_edges must contain at least one edge for multi-node physics")
    if not material_ids:
        errors.append("materials must contain at least one material")

    for index, node in enumerate(problem.get("physics_nodes", [])):
        if not _is_mapping(node):
            continue
        for field in ("kind", "required_module"):
            if not isinstance(node.get(field), str) or not node.get(field):
                errors.append(f"physics_nodes[{index}].{field} is required")

    for index, edge in enumerate(problem.get("coupling_edges", [])):
        if not _is_mapping(edge):
            continue
        source = edge.get("source")
        target = edge.get("target")
        if source not in node_ids:
            errors.append(f"coupling_edges[{index}].source references unknown node {source!r}")
        if target not in node_ids:
            errors.append(f"coupling_edges[{index}].target references unknown node {target!r}")
        if source == target:
            errors.append(f"coupling_edges[{index}] cannot self-couple node {source!r}")
        if not isinstance(edge.get("kind"), str) or not edge.get("kind"):
            errors.append(f"coupling_edges[{index}].kind is required")

    for index, assignment in enumerate(problem.get("material_assignments", [])):
        if not _is_mapping(assignment):
            continue
        material_id = assignment.get("material_id")
        if material_id not in material_ids:
            errors.append(
                f"material_assignments[{index}].material_id references unknown material {material_id!r}"
            )

    template_id = template.get("id") if _is_mapping(template) else None
    if template_id in COUPLING_TEMPLATES:
        expected = COUPLING_TEMPLATES[str(template_id)]
        expected_node_kinds = {item["kind"] for item in expected["physics_nodes"]}
        actual_node_kinds = {
            item.get("kind") for item in problem.get("physics_nodes", []) if _is_mapping(item)
        }
        missing_kinds = sorted(expected_node_kinds - actual_node_kinds)
        if missing_kinds:
            errors.append("physics_nodes omit template kinds: " + ", ".join(missing_kinds))
        if template_id == "rf_farfield_probe":
            _validate_rf_farfield_contract(problem, errors)

    return errors


def migrate_multiphysics_problem(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Migrate an unversioned/0.1 document to the current schema without mutation.

    A canonical document containing a ``multiphysics`` member is accepted and
    returned with that member migrated, which makes migrations easy at API
    boundaries while preserving legacy canonical payloads.
    """

    if not _is_mapping(payload):
        raise MultiphysicsValidationError("payload must be an object")
    migrated: Dict[str, Any] = copy.deepcopy(dict(payload))
    if "multiphysics" in migrated:
        value = migrated["multiphysics"]
        if not _is_mapping(value):
            raise MultiphysicsValidationError("multiphysics must be an object")
        migrated["multiphysics"] = migrate_multiphysics_problem(value)
        return migrated

    version = str(migrated.get("schema_version", "0.1"))
    if version == MULTIPHYSICS_SCHEMA_VERSION:
        errors = validate_multiphysics_problem(migrated)
        if errors:
            raise MultiphysicsValidationError("; ".join(errors))
        return migrated
    if version not in {"0.1", "0", "unversioned", "None"}:
        raise MultiphysicsValidationError(f"unsupported multiphysics schema version {version!r}")

    aliases = {
        "physics": "physics_nodes",
        "couplings": "coupling_edges",
        "bcs": "boundary_conditions",
        "ics": "initial_conditions",
        "outputs": "quantities_of_interest",
        "solver": "solver_fidelity",
    }
    for old, new in aliases.items():
        if old in migrated and new not in migrated:
            migrated[new] = migrated.pop(old)

    template_value = migrated.get("template") or migrated.pop("template_id", None)
    if isinstance(template_value, str):
        template = get_coupling_template(template_value)
        migrated["template"] = {"id": template["id"], "version": template["version"]}
    elif _is_mapping(template_value):
        template_id = template_value.get("id")
        template = get_coupling_template(str(template_id))
        migrated["template"] = {"id": template["id"], "version": template["version"]}
    else:
        raise MultiphysicsValidationError("legacy document requires template or template_id")

    template = get_coupling_template(migrated["template"]["id"])
    migrated.setdefault("schema_name", MULTIPHYSICS_SCHEMA_NAME)
    migrated["schema_version"] = MULTIPHYSICS_SCHEMA_VERSION
    migrated.setdefault("parameters", {})
    migrated.setdefault("coordinate_system", {"kind": "cartesian", "length_unit": "m"})
    migrated.setdefault(
        "mesh",
        {"strategy": "physics_controlled", "fidelity": template["solver_defaults"]["mesh_fidelity"]},
    )
    migrated.setdefault("physics_nodes", copy.deepcopy(template["physics_nodes"]))
    migrated.setdefault("coupling_edges", copy.deepcopy(template["coupling_edges"]))
    migrated.setdefault("material_assignments", [])
    migrated.setdefault("boundary_conditions", [])
    migrated.setdefault("initial_conditions", [])
    migrated.setdefault("excitations", [])
    migrated.setdefault("frequency_time", {})
    migrated.setdefault("requested_fields", copy.deepcopy(template["requested_fields"]))
    migrated.setdefault("quantities_of_interest", copy.deepcopy(template["quantities_of_interest"]))
    migrated.setdefault("solver_fidelity", copy.deepcopy(template["solver_defaults"]))
    migrated.setdefault("units", {"system": "SI", "absolute_temperature": "K", "angle": "rad"})
    migrated.setdefault("provenance", {})
    migrated.setdefault("uncertainty", {})

    errors = validate_multiphysics_problem(migrated)
    if errors:
        raise MultiphysicsValidationError("; ".join(errors))
    return migrated


__all__ = [
    "COUPLING_TEMPLATES",
    "MULTIPHYSICS_SCHEMA_NAME",
    "MULTIPHYSICS_SCHEMA_VERSION",
    "CouplingTemplateUnavailable",
    "MultiphysicsIRError",
    "MultiphysicsValidationError",
    "build_multiphysics_problem",
    "get_coupling_template",
    "list_coupling_templates",
    "migrate_multiphysics_problem",
    "normalize_module_id",
    "select_coupling_template",
    "validate_multiphysics_problem",
]
