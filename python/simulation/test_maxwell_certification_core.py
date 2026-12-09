from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse

from maxwell_certification.core import (
    CandidateField,
    CertificationPolicy,
    MaxwellLinearProblem,
    apply_method,
    certify_candidate,
    evaluator_diagnostics,
    project_constraints,
    solve_reference,
)
from maxwell_certification.fixtures import build_fixture_case


def test_fixture_reference_and_stability_bound_are_valid() -> None:
    case = build_fixture_case("waveguide", 0, dimension=24, constraint_count=4)
    reference, diagnostics = solve_reference(case.problem)
    assert diagnostics["system_relative_residual"] < 1e-12
    assert diagnostics["constraint_relative_residual"] < 1e-12
    assert np.linalg.norm(reference - case.reference_field) / np.linalg.norm(reference) < 1e-12
    sigma_min = np.min(np.linalg.svd(case.problem.operator, compute_uv=False))
    assert 0 < case.problem.stability_lower_bound <= sigma_min


def test_constraint_projection_is_minimum_norm_and_exact() -> None:
    case = build_fixture_case("antenna_radiation", 1, dimension=24, constraint_count=4)
    candidate = case.candidates[-1].field
    projected, diagnostics = project_constraints(case.problem, candidate)
    assert diagnostics["post_constraint_relative_residual"] < 1e-12
    assert diagnostics["pre_constraint_relative_residual"] > 1e-4
    correction = projected - candidate
    null_vector = np.linalg.svd(case.problem.constraint_operator)[2][-1]
    weighted_correction = case.problem.projection_weight_diagonal * correction
    assert abs(np.vdot(weighted_correction, null_vector)) < 1e-10


def test_certificate_upper_bounds_true_qoi_error() -> None:
    case = build_fixture_case("lossy_dispersive", 2, dimension=24, constraint_count=4)
    policy = CertificationPolicy(qoi_relative_tolerance=0.05)
    candidate, _ = project_constraints(case.problem, case.candidates[0].field)
    certificate = certify_candidate(case.problem, candidate, policy)
    truth = evaluator_diagnostics(case.problem, candidate, case.reference_field, policy)
    assert certificate["certificate_supported"]
    assert truth["true_qoi_relative_error"] <= certificate["qoi_relative_error_upper_bound"] + 1e-12
    assert certificate["continuum_physical_correctness_claimed"] is False


def test_missing_stability_evidence_fails_closed() -> None:
    case = build_fixture_case("waveguide", 0, dimension=24, constraint_count=4)
    problem = replace(case.problem, stability_lower_bound=None)
    certificate = certify_candidate(problem, case.reference_field, CertificationPolicy())
    assert not certificate["certificate_supported"]
    assert not certificate["certified"]
    assert certificate["failure_reason"] == "stability_lower_bound_missing"


def test_invalid_stability_bound_can_be_detected_by_evaluator() -> None:
    case = build_fixture_case("resonant_cavity", 0, dimension=24, constraint_count=4)
    sigma_min = np.min(np.linalg.svd(case.problem.operator, compute_uv=False))
    problem = replace(case.problem, stability_lower_bound=float(2 * sigma_min))
    assert problem.stability_lower_bound > sigma_min


def test_full_method_never_false_accepts_fixture_candidates() -> None:
    case = build_fixture_case("dielectric_scattering", 1, dimension=24, constraint_count=4)
    policy = CertificationPolicy()
    for candidate in case.candidates:
        outcome = apply_method(
            case.problem,
            candidate,
            "certified_projection_correction",
            policy,
            reference_field=case.reference_field,
        )
        if outcome.accepted_without_native:
            truth = evaluator_diagnostics(
                case.problem, outcome.evaluated_field, case.reference_field, policy
            )
            assert truth["meets_true_qoi_tolerance"]
            assert truth["meets_constraint_tolerance"]
        else:
            assert outcome.terminal == "escalated_native"
            assert np.array_equal(outcome.final_field, case.reference_field)


def test_adversarial_candidate_exposes_unverified_baselines() -> None:
    case = build_fixture_case("resonant_cavity", 0, dimension=24, constraint_count=4)
    adversarial = next(
        candidate for candidate in case.candidates if candidate.source_kind == "adversarial_hallucination"
    )
    policy = CertificationPolicy()
    raw = apply_method(case.problem, adversarial, "raw_unverified", policy, reference_field=case.reference_field)
    certified = apply_method(
        case.problem,
        adversarial,
        "certified_projection_correction",
        policy,
        reference_field=case.reference_field,
    )
    raw_truth = evaluator_diagnostics(case.problem, raw.evaluated_field, case.reference_field, policy)
    assert raw.accepted_without_native
    assert not raw_truth["meets_constraint_tolerance"]
    assert not certified.accepted_without_native
    assert certified.escalated


def test_reciprocity_and_passivity_invariants_fail_closed() -> None:
    case = build_fixture_case("waveguide", 0, dimension=24, constraint_count=4)
    broken_operator = case.problem.operator.copy()
    broken_operator[0, 1] += 2.0
    broken_operator[0, 0] -= 20j
    problem = replace(case.problem, operator=broken_operator)
    certificate = certify_candidate(problem, case.reference_field, CertificationPolicy())
    assert not certificate["invariants"]["reciprocity_passed"]
    assert not certificate["invariants"]["passivity_passed"]
    assert not certificate["certified"]


def test_passivity_screen_is_bound_to_explicit_phasor_sign() -> None:
    case = build_fixture_case("lossy_dispersive", 0, dimension=24, constraint_count=4)
    wrong_sign = replace(
        case.problem,
        phasor_convention="exp(+iwt)",
        passive_quadratic_form_sign=-1,
    )
    certificate = certify_candidate(
        wrong_sign, case.reference_field, CertificationPolicy()
    )
    assert certificate["invariants"]["phasor_convention"] == "exp(+iwt)"
    assert not certificate["invariants"]["passivity_passed"]


def test_problem_and_candidate_validation_reject_nonfinite_values() -> None:
    case = build_fixture_case("waveguide", 0, dimension=24, constraint_count=4)
    field = case.reference_field.copy()
    field[0] = complex(float("nan"), 0)
    with pytest.raises(ValueError, match="non-finite"):
        CandidateField("bad", "bad", field)
    operator = case.problem.operator.copy()
    operator[0, 0] = complex(float("inf"), 0)
    with pytest.raises(ValueError, match="non-finite"):
        replace(case.problem, operator=operator)


def test_sparse_operator_and_constraint_projection_path() -> None:
    case = build_fixture_case("waveguide", 0, dimension=24, constraint_count=4)
    problem = replace(
        case.problem,
        operator=sparse.csr_matrix(case.problem.operator),
        constraint_operator=sparse.csr_matrix(case.problem.constraint_operator),
    )
    reference, diagnostics = solve_reference(problem)
    assert diagnostics["solver"] == "spsolve"
    projected, projection = project_constraints(problem, case.candidates[-1].field)
    assert projection["projection_solver"] == "spsolve"
    assert projection["post_constraint_relative_residual"] < 1e-10
    certificate = certify_candidate(problem, projected, CertificationPolicy())
    assert certificate["certificate_supported"]
    assert np.linalg.norm(reference - case.reference_field) / np.linalg.norm(reference) < 1e-10
