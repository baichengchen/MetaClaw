"""Pure numerical-policy contract shared by application dispatch and solvers.

This selects a calculation and controls resume compatibility; qualification
requires the independent retained evidence profile in the numerical backend.
"""

SURFACE_NUMERICAL_POLICY_ID = "ideal_laminate_direct_sheet_graded0025_l1_adaptive_compressed_spooled_v9"
SURFACE_KERNEL_REVISION = "static_extraction_direct_far_64diam_v2"

# A prospective schema is not scientific admission. The solver owner sets the
# admitted ID only after the retained full qualification profile passes.
SURFACE_QUALIFICATION_PROFILE_ID = "ideal_laminate_v1_2026_10_05_adaptive_v9"
SURFACE_QUALIFICATION_SCOPE = "ideal_lossless_finite_laminate_2p4ghz_31states_reference_probes"
SURFACE_CURRENT_PROJECTION_POLICY_ID = "material_patch_affine_rwg_5pct_v1"
SURFACE_CONVERGENCE_LIMITS = {
    "complex_s11_absolute_error": .01, "impedance_relative_error": .01,
    "electric_field_relative_error": .02, "magnetic_field_relative_error": .02,
    "accepted_power_relative_error": .01, "radiated_power_relative_error": .01,
    "default_power_balance_relative": .01, "reference_power_balance_relative": .01,
    "default_scaled_true_residual": 1e-6, "reference_scaled_true_residual": 1e-6,
    "current_c_patch_relative_error": .05, "current_d_patch_relative_error": .05,
    "current_m_patch_relative_error": .05,
}
SURFACE_REFERENCE_SUITE_LIMITS = {
    "hard_pair_max_relative_error": 1e-4,
    "sphere_scattering_relative_error": .05, "sphere_complex_field_relative_error": .05,
    "sphere_absorption_relative_error": .05, "material_invisibility_s_absolute_error": 1e-6,
    "whole_pose_relative_error": 1e-6,
}
SURFACE_REFERENCE_SUITE_COUNTS = {"hard_pair_case_count": 11, "sphere_case_count": 12, "sphere_finest_count": 4}


def surface_default_kwargs() -> dict:
    return {"max_step_m": .0025, "quadrature_order": 4, "mesh_policy": "graded",
            "local_refinement": 1, "formulation": "direct_sheet", "solve_method": "compressed",
            "quadrature_policy": "adaptive_near", "adaptive_relative_tolerance": 1e-4,
            "assembly_workers": 2, "rigid_pair_reuse": True,
            "rigid_pair_cache_bytes": 256*1024**2, "memory_budget_bytes": 8*1024**3,
            "frequency_hz": 2.4e9, "epsilon_r": 2.2, "source_block_size": 192,
            "angular_order": 16, "relative_residual": 1e-6, "gmres_restart": 40,
            "max_iterations": 600, "compression_tolerance": 1e-8, "compression_block_size": 96,
            "true_residual_method": "spooled_uncompressed", "operator_spool_budget_bytes": 4*1024**3,
            "preconditioner_policy": "equilibrated_full_band_from_blocks_v6"}


def surface_diagnostic_policy() -> dict:
    """Exact persisted solver settings for policy and qualification admission."""
    required = surface_default_kwargs()
    if 'relative_residual' in required:
        required['relative_residual_target'] = required.pop('relative_residual')
    required["formulation"] = "contacted_direct_sheet_correction_efie_pmchwt_unit_flux_rwg_v2"
    required["operator_kernel_revision"] = SURFACE_KERNEL_REVISION
    required["field_kernel_revision"] = SURFACE_KERNEL_REVISION
    return required


def compatible_surface_frame(frame: dict) -> bool:
    """Reject historical or numerically incompatible frames during job resume."""
    if not isinstance(frame, dict):
        return False
    diagnostics = frame.get("diagnostics", {})
    if not isinstance(diagnostics, dict) or diagnostics.get("numerical_policy_id") != SURFACE_NUMERICAL_POLICY_ID:
        return False
    required = surface_diagnostic_policy()
    return all(type(diagnostics.get(key)) is type(value) and diagnostics[key] == value for key, value in required.items())
