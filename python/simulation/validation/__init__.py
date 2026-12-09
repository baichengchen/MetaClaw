"""Validation harnesses for production MetaClaw solver artifacts."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "DEFAULT_FIXTURES_DIR",
    "DEFAULT_HFSS_GENERATED_RUNNER_SMOKE_OUTPUT_DIR",
    "DEFAULT_HFSS_GENERATED_RUNNER_SMOKE_REPORT_PATH",
    "DEFAULT_HFSS_GENERATED_RUNNER_MATRIX_OUTPUT_DIR",
    "DEFAULT_HFSS_GENERATED_RUNNER_MATRIX_REPORT_PATH",
    "DEFAULT_HFSS_LIVE_SMOKE_OUTPUT_DIR",
    "DEFAULT_HFSS_LIVE_SMOKE_REPORT_PATH",
    "DEFAULT_HFSS_MANUAL_REVIEW_REGRESSION_OUTPUT_DIR",
    "DEFAULT_HFSS_MANUAL_REVIEW_REGRESSION_REPORT_PATH",
    "DEFAULT_DESIGN_ITERATION_APP_REFRESH_REPORT_PATH",
    "DEFAULT_REPORT_PATH",
    "audit_spec_completeness",
    "certify_numerical_verification",
    "certify_refinement",
    "list_fundamental_limits",
    "load_solver_validity_registry",
    "make_calibration_store",
    "predict_solver_agreement",
    "reconcile_solver_outputs",
    "screen_fundamental_limit",
    "screen_parsed_touchstone_invariants",
    "screen_scattering_invariants",
    "run_cross_solver_validation",
    "run_design_iteration_app_refresh",
    "run_hfss_generated_runner_matrix",
    "run_hfss_generated_runner_smoke",
    "run_hfss_live_smoke",
    "run_hfss_manual_review_regression",
    "validate_adapter_artifacts",
    "validate_calibration_store",
    "validate_solver_validity_registry",
    "verify_refinement_certificate",
    "verify_numerical_verification",
    "verify_calibration_store",
    "verify_solver_reconciliation",
    "verify_spec_completeness_audit",
    "write_refinement_certificate",
    "write_numerical_verification",
    "write_calibration_store",
    "write_solver_reconciliation",
    "write_spec_completeness_audit",
]

_CROSS_SOLVER_EXPORTS = {
    "DEFAULT_FIXTURES_DIR",
    "DEFAULT_REPORT_PATH",
    "run_cross_solver_validation",
    "validate_adapter_artifacts",
}

_HFSS_LIVE_SMOKE_EXPORTS = {
    "DEFAULT_HFSS_LIVE_SMOKE_OUTPUT_DIR": "DEFAULT_OUTPUT_DIR",
    "DEFAULT_HFSS_LIVE_SMOKE_REPORT_PATH": "DEFAULT_REPORT_PATH",
    "run_hfss_live_smoke": "run_hfss_live_smoke",
}

_HFSS_GENERATED_RUNNER_SMOKE_EXPORTS = {
    "DEFAULT_HFSS_GENERATED_RUNNER_SMOKE_OUTPUT_DIR": "DEFAULT_OUTPUT_DIR",
    "DEFAULT_HFSS_GENERATED_RUNNER_SMOKE_REPORT_PATH": "DEFAULT_REPORT_PATH",
    "run_hfss_generated_runner_smoke": "run_hfss_generated_runner_smoke",
}

_HFSS_GENERATED_RUNNER_MATRIX_EXPORTS = {
    "DEFAULT_HFSS_GENERATED_RUNNER_MATRIX_OUTPUT_DIR": "DEFAULT_OUTPUT_DIR",
    "DEFAULT_HFSS_GENERATED_RUNNER_MATRIX_REPORT_PATH": "DEFAULT_REPORT_PATH",
    "run_hfss_generated_runner_matrix": "run_hfss_generated_runner_matrix",
}

_HFSS_MANUAL_REVIEW_REGRESSION_EXPORTS = {
    "DEFAULT_HFSS_MANUAL_REVIEW_REGRESSION_OUTPUT_DIR": "DEFAULT_OUTPUT_DIR",
    "DEFAULT_HFSS_MANUAL_REVIEW_REGRESSION_REPORT_PATH": "DEFAULT_REPORT_PATH",
    "run_hfss_manual_review_regression": "run_hfss_manual_review_regression",
}

_DESIGN_ITERATION_APP_REFRESH_EXPORTS = {
    "DEFAULT_DESIGN_ITERATION_APP_REFRESH_REPORT_PATH": "DEFAULT_REPORT_PATH",
    "run_design_iteration_app_refresh": "run_design_iteration_app_refresh",
}

_REFINEMENT_CERTIFICATE_EXPORTS = {
    "certify_refinement",
    "verify_refinement_certificate",
    "write_refinement_certificate",
}

_NUMERICAL_VERIFICATION_EXPORTS = {
    "certify_numerical_verification",
    "verify_numerical_verification",
    "write_numerical_verification",
}

_SPEC_COMPLETENESS_EXPORTS = {
    "audit_spec_completeness",
    "verify_spec_completeness_audit",
    "write_spec_completeness_audit",
}

_FUNDAMENTAL_LIMIT_EXPORTS = {
    "list_fundamental_limits",
    "screen_fundamental_limit",
}

_SCATTERING_INVARIANT_EXPORTS = {
    "screen_parsed_touchstone_invariants",
    "screen_scattering_invariants",
}

_SOLVER_RECONCILIATION_EXPORTS = {
    "load_solver_validity_registry",
    "make_calibration_store",
    "predict_solver_agreement",
    "reconcile_solver_outputs",
    "validate_calibration_store",
    "validate_solver_validity_registry",
    "verify_calibration_store",
    "verify_solver_reconciliation",
    "write_calibration_store",
    "write_solver_reconciliation",
}


def __getattr__(name: str) -> Any:
    if name in _CROSS_SOLVER_EXPORTS:
        module = import_module(".cross_solver", __name__)
        return getattr(module, name)
    if name in _HFSS_LIVE_SMOKE_EXPORTS:
        module = import_module(".hfss_live_smoke", __name__)
        return getattr(module, _HFSS_LIVE_SMOKE_EXPORTS[name])
    if name in _HFSS_GENERATED_RUNNER_SMOKE_EXPORTS:
        module = import_module(".hfss_generated_runner_smoke", __name__)
        return getattr(module, _HFSS_GENERATED_RUNNER_SMOKE_EXPORTS[name])
    if name in _HFSS_GENERATED_RUNNER_MATRIX_EXPORTS:
        module = import_module(".hfss_generated_runner_matrix", __name__)
        return getattr(module, _HFSS_GENERATED_RUNNER_MATRIX_EXPORTS[name])
    if name in _HFSS_MANUAL_REVIEW_REGRESSION_EXPORTS:
        module = import_module(".hfss_manual_review_regression", __name__)
        return getattr(module, _HFSS_MANUAL_REVIEW_REGRESSION_EXPORTS[name])
    if name in _DESIGN_ITERATION_APP_REFRESH_EXPORTS:
        module = import_module(".design_iteration_app_refresh", __name__)
        return getattr(module, _DESIGN_ITERATION_APP_REFRESH_EXPORTS[name])
    if name in _REFINEMENT_CERTIFICATE_EXPORTS:
        module = import_module(".refinement_certificate", __name__)
        return getattr(module, name)
    if name in _NUMERICAL_VERIFICATION_EXPORTS:
        module = import_module(".numerical_verification", __name__)
        return getattr(module, name)
    if name in _SPEC_COMPLETENESS_EXPORTS:
        module = import_module(".spec_completeness", __name__)
        return getattr(module, name)
    if name in _FUNDAMENTAL_LIMIT_EXPORTS:
        module = import_module(".fundamental_limits", __name__)
        return getattr(module, name)
    if name in _SCATTERING_INVARIANT_EXPORTS:
        module = import_module(".scattering_invariants", __name__)
        return getattr(module, name)
    if name in _SOLVER_RECONCILIATION_EXPORTS:
        module = import_module(".solver_reconciliation", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
