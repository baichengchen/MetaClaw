"""Machine-readable scientific scope for the reduced-order TMM engine.

The descriptor in this module is deliberately conservative.  It records only
conventions that are visible in the implementation and marks missing physical
basis definitions as unknown.  Reading it performs no configuration loading,
optimization, filesystem access, or solver launch.
"""

from __future__ import annotations

from copy import deepcopy
from metaclaw_core.yaml_io import dumps
from typing import Any


CAPABILITY_SCOPE_SCHEMA = "metaclaw.tmm-capability-scope/1.0"
SUPPORTED_COMPLEX_TRACES = ("S11", "S21", "S12", "S22")


_CAPABILITY_SCOPE: dict[str, Any] = {
    "schema": CAPABILITY_SCOPE_SCHEMA,
    "engine": "tmm",
    "execution_mode": "reduced_order_transfer_matrix",
    "claim": {
        "status": "operational_within_reduced_order_scope",
        "model_class": "one_dimensional_stratified_effective_medium",
        "full_wave": False,
        "external_solver_execution": False,
        "independent_full_wave_cross_validation": "not_established_by_this_package",
    },
    "geometry": {
        "dimensionality": "one_dimensional_along_stack_axis",
        "layers": "planar_stratified_homogeneous_effective_media",
        "lateral_extent": "not_represented",
        "finite_patterns": "not_supported",
        "edges_and_diffraction": "not_supported",
        "near_or_far_fields": "not_supported",
    },
    "constitutive_model": {
        "linearity": "linear",
        "relative_permeability": {
            "value": 1.0,
            "configurable": False,
            "basis": "implicit_in_vacuum_impedance_and_sqrt_epsilon_equations",
        },
        "material_endpoint_inputs": {
            "e1": "positive_finite_real_relative_permittivity_of_void_or_background",
            "e2": "positive_finite_real_relative_permittivity_of_solid_or_material",
            "loss_tangent": "finite_nonnegative_scalar_applied_to_e2",
            "complex_permittivity_convention": "e2_times_1_minus_j_loss_tangent",
            "time_harmonic_phasor_convention": "not_documented",
        },
        "effective_medium_mixing": {
            "fill_fraction": "material_fraction_in_closed_interval_0_to_1",
            "epsilon_x": "(1-f)*e1 + f*e2_complex",
            "epsilon_y": "1 / ((1-f)/e1 + f/e2_complex)",
            "historical_infill_factors": "accepted_only_when_both_equal_1.0",
        },
        "frequency_dependence": {
            "material_permittivity": "constant_over_configured_sweep",
            "loss_tangent": "constant_over_configured_sweep",
            "dispersive_models": "not_supported",
        },
        "spacers": {
            "permittivity": "independent_positive_real_epsilon_x_and_epsilon_y",
            "loss": "one_nonnegative_scalar_loss_tangent_applied_to_both_axes",
            "placement": "optional_leading_and_per_layer_trailing_spacers",
        },
        "external_media": {
            "input": "positive_real_scalar_relative_permittivity_without_loss_parameter",
            "output": (
                "positive_real_scalar_relative_permittivity; loss_tangent_is_inherited_from_"
                "the_selected_output_layer_when_available"
            ),
        },
        "unsupported_inputs": [
            "magnetic_material_parameters",
            "conductivity_or_surface_impedance",
            "frequency_dependent_material_tables",
            "off_diagonal_permittivity_or_bianisotropy",
            "non_neutral_empirical_infill_factors",
        ],
    },
    "polarization": {
        "internal_constitutive_axes": ["x", "y"],
        "axis_coupling": "uncoupled_diagonal_branches",
        "returned_branch": "first_branch_constructed_from_epsilon_x",
        "returned_branch_physical_name": "unknown",
        "te_tm_mapping": "unknown",
        "plane_of_incidence_mapping": "unknown",
        "second_epsilon_y_branch_exposed": False,
        "cross_polarization_conversion": "not_modeled_or_exposed",
        "basis_rotation": "not_supported",
        "incidence_angles": {
            "inputs": ["theta_in", "theta_out"],
            "units": "degrees",
            "validated_range_inclusive": [-89.0, 89.0],
            "implementation": (
                "cosine_factors_modify_external_interface_impedances_and_transmission_"
                "normalization"
            ),
            "layer_propagation_phase": "k0_times_thickness_times_sqrt_epsilon_axis",
            "reviewed_oblique_propagation_model": False,
            "scientific_support_for_nonzero_angles": "not_established",
        },
    },
    "ports_and_traces": {
        "complex_traces": list(SUPPORTED_COMPLEX_TRACES),
        "semantics": {
            "S11": "port_1_reflection_on_returned_branch",
            "S21": "port_1_to_port_2_transmission_on_returned_branch",
            "S12": "port_2_to_port_1_transmission_on_returned_branch",
            "S22": "port_2_reflection_on_returned_branch",
        },
        "cross_polarization_interpretation": False,
        "transmission_normalization": (
            "S21_multiplied_by_sqrt_eta_in_over_eta_out_and_S12_by_inverse_ratio"
        ),
        "json_components": ["real", "imag", "magnitude_db", "phase_deg"],
        "magnitude_db": "20*log10(abs(trace)+1e-30)",
        "phase_deg": "degrees_of_numpy_complex_angle",
        "laboratory_reference_plane_definition": "not_documented",
    },
    "units": {
        "frequency": "Hz",
        "thickness": "m",
        "angles": "degrees",
        "relative_permittivity": "dimensionless",
        "candidate_infill": "material_fraction",
    },
    "candidate_layout": {
        "optimized_layer_count": "N",
        "vector_length": "0_if_N_is_0_else_2*N_minus_1",
        "order": "N_material_fill_fractions_then_N_minus_1_explicit_thicknesses",
        "last_optimized_thickness": (
            "derived_from_total_max_thickness_after_spacers_and_explicit_thicknesses"
        ),
    },
    "accepted_but_inactive_configuration": {
        "phase": "validated_and_serialized_but_not_consumed_by_current_engine_or_objective",
        "phase_weight": (
            "validated_and_serialized_but_not_consumed_by_current_engine_or_objective"
        ),
    },
    "explicit_non_capabilities": [
        "three_dimensional_full_wave_validation",
        "finite_or_patterned_metasurface_geometry",
        "polarization_conversion_or_cross_polarized_s_parameters",
        "reviewed_te_or_tm_basis_identification",
        "reviewed_nonzero_angle_layer_propagation",
        "diffraction_and_higher_order_modes",
        "conductor_skin_or_surface_current_physics",
        "field_distribution_export",
        "independent_scientific_validation_by_descriptor_presence",
    ],
}


def get_capability_scope() -> dict[str, Any]:
    """Return a fresh data copy of the TMM capability descriptor."""

    return deepcopy(_CAPABILITY_SCOPE)


def capability_scope_yaml() -> str:
    """Return the descriptor as deterministic readable YAML."""
    return dumps(_CAPABILITY_SCOPE, sort_keys=True)


def capability_scope_json() -> str:
    """Deprecated import name; owned descriptor serialization is YAML."""
    return capability_scope_yaml()


__all__ = [
    "CAPABILITY_SCOPE_SCHEMA",
    "SUPPORTED_COMPLEX_TRACES",
    "capability_scope_json",
    "capability_scope_yaml",
    "get_capability_scope",
]
