"""Compatibility facade for the dependency-free core numerical-policy contract.

Advance the canonical policy in metaclaw_core.flexible_antenna_policy so the
runtime service never imports the numerical solver package.
"""
from metaclaw_core.flexible_antenna_policy import (
    SURFACE_NUMERICAL_POLICY_ID, SURFACE_KERNEL_REVISION, surface_default_kwargs, compatible_surface_frame,
    SURFACE_QUALIFICATION_PROFILE_ID, SURFACE_QUALIFICATION_SCOPE, SURFACE_CURRENT_PROJECTION_POLICY_ID,
    SURFACE_CONVERGENCE_LIMITS, SURFACE_REFERENCE_SUITE_LIMITS, SURFACE_REFERENCE_SUITE_COUNTS,
    surface_diagnostic_policy,
)

__all__ = ['SURFACE_NUMERICAL_POLICY_ID', 'SURFACE_KERNEL_REVISION', 'surface_default_kwargs', 'compatible_surface_frame',
           'SURFACE_QUALIFICATION_PROFILE_ID', 'SURFACE_QUALIFICATION_SCOPE', 'SURFACE_CURRENT_PROJECTION_POLICY_ID',
           'SURFACE_CONVERGENCE_LIMITS', 'SURFACE_REFERENCE_SUITE_LIMITS', 'SURFACE_REFERENCE_SUITE_COUNTS',
           'surface_diagnostic_policy']
