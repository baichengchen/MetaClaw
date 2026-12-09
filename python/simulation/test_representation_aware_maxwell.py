from __future__ import annotations

import copy

import numpy as np
import pytest
from scipy import sparse

from maxwell_certification.core import MaxwellLinearProblem, sha256_json
from maxwell_certification.representation_aware import (
    CompatibleTransfer,
    DualEvidence,
    RACCPolicy,
    TransferBoundEvidence,
    replay_representation_aware_report,
    run_representation_aware_correction,
)
from maxwell_certification.representation_aware import _constraint_relative_error


def _fixture(
    *,
    incompatible: bool = False,
    evidence_class: str = "external_native",
    native_problem: bool = False,
):
    operator_matrix = np.diag([2.0, 3.0, 4.0]).astype(np.complex128)
    constraint_matrix = np.asarray([[1.0, 0.0, 0.0]], dtype=np.complex128)
    kkt = np.block(
        [
            [operator_matrix, constraint_matrix.conj().T],
            [constraint_matrix, np.zeros((1, 1), dtype=np.complex128)],
        ]
    )
    metadata = {
        "kkt_stability_lower_bound": float(np.linalg.svd(kkt, compute_uv=False)[-1])
    }
    if native_problem:
        metadata.update(
            {
                "native_artifact_sha256": "7" * 64,
                "stability_evidence_sha256": "8" * 64,
                "reference_validation_sha256": "9" * 64,
            }
        )
    problem = MaxwellLinearProblem(
        problem_id="racc-fixture",
        family="closed_cavity",
        operator=operator_matrix,
        constraint_operator=constraint_matrix,
        source=np.asarray([0.0, 3.0, 4.0], dtype=np.complex128),
        constraint_target=np.asarray([0.0], dtype=np.complex128),
        projection_weight_diagonal=np.ones(3),
        qoi_vector=np.asarray([0.0, 0.0, 1.0], dtype=np.complex128),
        qoi_scale=1.0,
        stability_lower_bound=2.0,
        expected_passive=False,
        evidence_class="external_native" if native_problem else "synthetic_fixture",
        metadata=metadata,
    )
    operator = np.asarray(
        [
            [0.0, 1.0] if incompatible else [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    transfer = CompatibleTransfer(
        transfer_id="edge-prolongation-v1",
        source_representation_sha256="1" * 64,
        target_problem_sha256=problem.problem_sha256,
        operator=operator,
        source_constraint_operator=np.asarray([[1.0, 0.0]], dtype=np.complex128),
        constraint_map=np.asarray([[1.0]], dtype=np.complex128),
        source_constraint_target=np.asarray([0.0], dtype=np.complex128),
        method="commuting_edge_prolongation",
        implementation_sha256="2" * 64,
    )
    transfer_bound = TransferBoundEvidence(
        transfer_sha256=transfer.identity()["transfer_sha256"],
        target_problem_sha256=problem.problem_sha256,
        qoi_absolute_error_upper_bound=0.0,
        derivation="fixture exact inclusion on represented subspace",
        evidence_class=evidence_class,
        evidence_artifact_sha256="3" * 64,
    )
    augmented_qoi = np.asarray([0.0, 0.0, 1.0, 0.0], dtype=np.complex128)
    dual = DualEvidence(
        target_problem_sha256=problem.problem_sha256,
        dual_field=np.linalg.solve(kkt.conj().T, augmented_qoi),
        construction="evaluator exact fixture adjoint",
        implementation_sha256="4" * 64,
        evidence_class=evidence_class,
    )
    policy = RACCPolicy(qoi_relative_tolerance=1e-8)
    return problem, transfer, transfer_bound, dual, policy


def test_reduced_correction_repairs_missing_target_component_and_certifies():
    problem, transfer, bound, dual, policy = _fixture()
    report = run_representation_aware_correction(
        problem,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        transfer,
        bound,
        dual,
        policy,
        correction_basis=np.asarray([[0.0], [0.0], [1.0]], dtype=np.complex128),
    )
    assert report["terminal"] == "corrected_and_certified"
    assert report["selected_stage"] == "corrected"
    assert report["certificate"]["qoi_relative_error_upper_bound"] <= 1e-8
    assert report["measurement_eligible"] is False
    assert report["continuum_physical_correctness_claimed"] is False


def test_without_correction_fail_closed_requests_full_solve():
    problem, transfer, bound, dual, policy = _fixture()
    report = run_representation_aware_correction(
        problem,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        transfer,
        bound,
        dual,
        policy,
    )
    assert report["terminal"] == "full_solve_required"
    assert report["full_solve_requested"] is True
    assert report["measurement_eligible"] is False


def test_incompatible_transfer_cannot_be_repaired_into_a_claim():
    problem, transfer, bound, dual, policy = _fixture(incompatible=True)
    report = run_representation_aware_correction(
        problem,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        transfer,
        bound,
        dual,
        policy,
        correction_basis=np.eye(3, dtype=np.complex128),
    )
    assert report["terminal"] == "full_solve_required"
    assert report["stages"][0]["compatibility"]["compatible"] is False


def test_large_transfer_error_bound_forces_escalation_even_with_exact_correction():
    problem, transfer, _, dual, policy = _fixture()
    loose = TransferBoundEvidence(
        transfer_sha256=transfer.identity()["transfer_sha256"],
        target_problem_sha256=problem.problem_sha256,
        qoi_absolute_error_upper_bound=0.1,
        derivation="reviewed but loose",
        evidence_class="external_native",
        evidence_artifact_sha256="5" * 64,
    )
    report = run_representation_aware_correction(
        problem,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        transfer,
        loose,
        dual,
        policy,
        correction_basis=np.asarray([[0.0], [0.0], [1.0]], dtype=np.complex128),
    )
    assert report["terminal"] == "full_solve_required"
    assert report["certificate"]["qoi_relative_error_upper_bound"] >= 0.1


def test_synthetic_evidence_can_calibrate_but_never_counts_as_measurement():
    problem, transfer, bound, dual, policy = _fixture(
        evidence_class="synthetic_fixture"
    )
    report = run_representation_aware_correction(
        problem,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        transfer,
        bound,
        dual,
        policy,
        correction_basis=np.asarray([[0.0], [0.0], [1.0]], dtype=np.complex128),
    )
    assert report["terminal"] == "corrected_and_certified"
    assert report["measurement_eligible"] is False


def test_only_native_problem_and_external_evidence_can_count_as_measurement():
    problem, transfer, bound, dual, policy = _fixture(native_problem=True)
    report = run_representation_aware_correction(
        problem,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        transfer,
        bound,
        dual,
        policy,
        correction_basis=np.asarray([[0.0], [0.0], [1.0]], dtype=np.complex128),
        evaluator_key_id="independent-evaluator",
        evaluator_signing_key=b"e" * 32,
    )
    assert report["terminal"] == "corrected_and_certified"
    assert report["measurement_eligible"] is False
    assert report["measurement_eligibility_candidate"] is True
    assert report["evaluator_attestation"]["evaluator_key_id"] == "independent-evaluator"


def test_unattested_native_declarations_do_not_count_as_measurement():
    problem, transfer, bound, dual, policy = _fixture(native_problem=True)
    report = run_representation_aware_correction(
        problem,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        transfer,
        bound,
        dual,
        policy,
        correction_basis=np.asarray([[0.0], [0.0], [1.0]], dtype=np.complex128),
    )
    assert report["terminal"] == "corrected_and_certified"
    assert report["measurement_eligible"] is False
    assert report["measurement_eligibility_reason"] == "external_evaluator_attestation_missing"


def test_measurement_replay_requires_the_trusted_evaluator_key():
    problem, transfer, bound, dual, policy = _fixture(native_problem=True)
    basis = np.asarray([[0.0], [0.0], [1.0]], dtype=np.complex128)
    report = run_representation_aware_correction(
        problem,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        transfer,
        bound,
        dual,
        policy,
        correction_basis=basis,
        evaluator_key_id="independent-evaluator",
        evaluator_signing_key=b"e" * 32,
    )
    with pytest.raises(ValueError, match="not trusted"):
        replay_representation_aware_report(
            report,
            problem,
            np.asarray([0.0, 1.0], dtype=np.complex128),
            transfer,
            bound,
            dual,
            policy,
            correction_basis=basis,
        )
    replay = replay_representation_aware_report(
        report,
        problem,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        transfer,
        bound,
        dual,
        policy,
        correction_basis=basis,
        trusted_evaluator_keys={"independent-evaluator": b"e" * 32},
    )
    assert replay["valid"] is True
    assert replay["measurement_eligible"] is True
    with pytest.raises(ValueError, match="semantic replay mismatch"):
        replay_representation_aware_report(
            report,
            problem,
            np.asarray([0.0, 1.0], dtype=np.complex128),
            transfer,
            bound,
            dual,
            policy,
            correction_basis=basis,
            trusted_evaluator_keys={"independent-evaluator": b"x" * 32},
        )


def test_transfer_bound_must_bind_exact_transfer():
    problem, transfer, _, dual, policy = _fixture()
    wrong = TransferBoundEvidence(
        transfer_sha256="f" * 64,
        target_problem_sha256=problem.problem_sha256,
        qoi_absolute_error_upper_bound=0.0,
        derivation="wrong transfer",
        evidence_class="external_native",
        evidence_artifact_sha256="6" * 64,
    )
    with pytest.raises(ValueError, match="another transfer"):
        run_representation_aware_correction(
            problem,
            np.asarray([0.0, 1.0], dtype=np.complex128),
            transfer,
            wrong,
            dual,
            policy,
        )


def test_replay_recomputes_semantics_and_rejects_rehashed_tamper():
    problem, transfer, bound, dual, policy = _fixture()
    basis = np.asarray([[0.0], [0.0], [1.0]], dtype=np.complex128)
    report = run_representation_aware_correction(
        problem,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        transfer,
        bound,
        dual,
        policy,
        correction_basis=basis,
    )
    replay = replay_representation_aware_report(
        report,
        problem,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        transfer,
        bound,
        dual,
        policy,
        correction_basis=basis,
    )
    assert replay["valid"] is True
    tampered = copy.deepcopy(report)
    tampered["terminal"] = "certified_reuse"
    body = {key: value for key, value in tampered.items() if key != "report_sha256"}
    tampered["report_sha256"] = sha256_json(body)
    with pytest.raises(ValueError, match="semantic replay mismatch"):
        replay_representation_aware_report(
            tampered,
            problem,
            np.asarray([0.0, 1.0], dtype=np.complex128),
            transfer,
            bound,
            dual,
            policy,
            correction_basis=basis,
        )


def test_missing_stability_bound_forces_full_solve():
    problem, transfer, bound, dual, policy = _fixture()
    no_beta = MaxwellLinearProblem(
        **{
            **problem.__dict__,
            "stability_lower_bound": None,
            "metadata": {},
        }
    )
    rebound_transfer = CompatibleTransfer(
        **{
            **transfer.__dict__,
            "target_problem_sha256": no_beta.problem_sha256,
        }
    )
    rebound = TransferBoundEvidence(
        **{
            **bound.__dict__,
            "transfer_sha256": rebound_transfer.identity()["transfer_sha256"],
            "target_problem_sha256": no_beta.problem_sha256,
        }
    )
    rebound_dual = DualEvidence(
        **{**dual.__dict__, "target_problem_sha256": no_beta.problem_sha256}
    )
    report = run_representation_aware_correction(
        no_beta,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        rebound_transfer,
        rebound,
        rebound_dual,
        policy,
        correction_basis=np.asarray([[0.0], [0.0], [1.0]], dtype=np.complex128),
    )
    assert report["terminal"] == "full_solve_required"
    assert report["certificate"]["failure_reason"] == "kkt_stability_lower_bound_missing"


def test_constraint_target_comparison_is_scale_invariant_and_rejects_full_mismatch():
    problem, transfer, _, _, policy = _fixture()
    mismatched_problem = MaxwellLinearProblem(
        **{
            **problem.__dict__,
            "constraint_operator": np.asarray(
                [[1e-13, 0.0, 0.0]], dtype=np.complex128
            ),
            "constraint_target": np.asarray([1e-13], dtype=np.complex128),
        }
    )
    mismatched_transfer = CompatibleTransfer(
        **{
            **transfer.__dict__,
            "target_problem_sha256": mismatched_problem.problem_sha256,
            "source_constraint_operator": np.asarray(
                [[1e-13, 0.0]], dtype=np.complex128
            ),
        }
    )
    bound = TransferBoundEvidence(
        transfer_sha256=mismatched_transfer.identity()["transfer_sha256"],
        target_problem_sha256=mismatched_problem.problem_sha256,
        qoi_absolute_error_upper_bound=0.0,
        derivation="fixture",
        evidence_class="synthetic_fixture",
        evidence_artifact_sha256="a" * 64,
    )
    dual = DualEvidence(
        target_problem_sha256=mismatched_problem.problem_sha256,
        dual_field=np.zeros(4, dtype=np.complex128),
        construction="fixture",
        implementation_sha256="b" * 64,
        evidence_class="synthetic_fixture",
    )
    report = run_representation_aware_correction(
        mismatched_problem,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        mismatched_transfer,
        bound,
        dual,
        policy,
    )
    assert report["terminal"] == "full_solve_required"
    assert report["stages"][0]["compatibility"][
        "constraint_target_relative_error"
    ] == pytest.approx(1.0)


def test_sparse_operator_transfer_and_kkt_path_matches_dense_terminal():
    problem, transfer, bound, dual, policy = _fixture()
    sparse_problem = MaxwellLinearProblem(
        **{
            **problem.__dict__,
            "operator": sparse.csr_matrix(problem.operator),
            "constraint_operator": sparse.csr_matrix(
                problem.constraint_operator
            ),
        }
    )
    sparse_transfer = CompatibleTransfer(
        **{
            **transfer.__dict__,
            "target_problem_sha256": sparse_problem.problem_sha256,
            "operator": sparse.csr_matrix(transfer.operator),
            "source_constraint_operator": sparse.csr_matrix(
                transfer.source_constraint_operator
            ),
            "constraint_map": sparse.csr_matrix(transfer.constraint_map),
        }
    )
    sparse_bound = TransferBoundEvidence(
        **{
            **bound.__dict__,
            "transfer_sha256": sparse_transfer.identity()["transfer_sha256"],
            "target_problem_sha256": sparse_problem.problem_sha256,
        }
    )
    sparse_dual = DualEvidence(
        **{**dual.__dict__, "target_problem_sha256": sparse_problem.problem_sha256}
    )
    report = run_representation_aware_correction(
        sparse_problem,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        sparse_transfer,
        sparse_bound,
        sparse_dual,
        policy,
        correction_basis=np.asarray([[0.0], [0.0], [1.0]], dtype=np.complex128),
    )
    assert report["terminal"] == "corrected_and_certified"


def test_redundant_constraints_fail_closed_without_throwing():
    base, _, _, _, policy = _fixture()
    bmat = np.asarray(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.complex128
    )
    problem = MaxwellLinearProblem(
        **{
            **base.__dict__,
            "constraint_operator": bmat,
            "constraint_target": np.zeros(2, dtype=np.complex128),
            "constraint_labels": ("duplicate-a", "duplicate-b"),
            "metadata": {"kkt_stability_lower_bound": 1.0},
        }
    )
    transfer = CompatibleTransfer(
        transfer_id="redundant",
        source_representation_sha256="c" * 64,
        target_problem_sha256=problem.problem_sha256,
        operator=np.eye(3, dtype=np.complex128),
        source_constraint_operator=bmat,
        constraint_map=np.eye(2, dtype=np.complex128),
        source_constraint_target=np.zeros(2, dtype=np.complex128),
        method="identity",
        implementation_sha256="d" * 64,
    )
    bound = TransferBoundEvidence(
        transfer_sha256=transfer.identity()["transfer_sha256"],
        target_problem_sha256=problem.problem_sha256,
        qoi_absolute_error_upper_bound=0.0,
        derivation="fixture",
        evidence_class="synthetic_fixture",
        evidence_artifact_sha256="e" * 64,
    )
    dual = DualEvidence(
        target_problem_sha256=problem.problem_sha256,
        dual_field=np.zeros(5, dtype=np.complex128),
        construction="fixture",
        implementation_sha256="f" * 64,
        evidence_class="synthetic_fixture",
    )
    report = run_representation_aware_correction(
        problem,
        np.asarray([0.0, 1.0, 1.0], dtype=np.complex128),
        transfer,
        bound,
        dual,
        policy,
    )
    assert report["terminal"] == "full_solve_required"
    assert any(
        stage["stage"] == "constraint_projection_failed"
        for stage in report["stages"]
    )


def test_reciprocity_invariant_blocks_otherwise_exact_corrected_field():
    problem, transfer, bound, dual, policy = _fixture()
    nonreciprocal_operator = np.asarray(
        [[2.0, 1.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
        dtype=np.complex128,
    )
    exact = np.asarray([0.0, 1.0, 1.0], dtype=np.complex128)
    bmat = problem.constraint_operator
    kkt = np.block(
        [
            [nonreciprocal_operator, bmat.conj().T],
            [bmat, np.zeros((1, 1), dtype=np.complex128)],
        ]
    )
    changed = MaxwellLinearProblem(
        **{
            **problem.__dict__,
            "operator": nonreciprocal_operator,
            "source": nonreciprocal_operator @ exact,
            "metadata": {
                "kkt_stability_lower_bound": float(
                    np.linalg.svd(kkt, compute_uv=False)[-1]
                )
            },
        }
    )
    changed_transfer = CompatibleTransfer(
        **{**transfer.__dict__, "target_problem_sha256": changed.problem_sha256}
    )
    changed_bound = TransferBoundEvidence(
        **{
            **bound.__dict__,
            "transfer_sha256": changed_transfer.identity()["transfer_sha256"],
            "target_problem_sha256": changed.problem_sha256,
        }
    )
    augmented_qoi = np.asarray([0.0, 0.0, 1.0, 0.0], dtype=np.complex128)
    changed_dual = DualEvidence(
        **{
            **dual.__dict__,
            "target_problem_sha256": changed.problem_sha256,
            "dual_field": np.linalg.solve(kkt.conj().T, augmented_qoi),
        }
    )
    report = run_representation_aware_correction(
        changed,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        changed_transfer,
        changed_bound,
        changed_dual,
        policy,
        correction_basis=np.asarray([[0.0], [0.0], [1.0]], dtype=np.complex128),
    )
    assert report["terminal"] == "full_solve_required"
    assert report["certificate"]["physics_invariants"]["reciprocity_passed"] is False


def test_disabling_invariants_never_makes_failed_invariants_measurement_eligible():
    problem, transfer, bound, dual, _ = _fixture(native_problem=True)
    nonreciprocal = np.asarray(
        [[2.0, 1.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
        dtype=np.complex128,
    )
    exact = np.asarray([0.0, 1.0, 1.0], dtype=np.complex128)
    bmat = problem.constraint_operator
    kkt = np.block(
        [[nonreciprocal, bmat.conj().T], [bmat, np.zeros((1, 1))]]
    )
    changed = MaxwellLinearProblem(
        **{
            **problem.__dict__,
            "operator": nonreciprocal,
            "source": nonreciprocal @ exact,
            "metadata": {
                **problem.metadata,
                "kkt_stability_lower_bound": float(
                    np.linalg.svd(kkt, compute_uv=False)[-1]
                ),
            },
        }
    )
    changed_transfer = CompatibleTransfer(
        **{**transfer.__dict__, "target_problem_sha256": changed.problem_sha256}
    )
    changed_bound = TransferBoundEvidence(
        **{
            **bound.__dict__,
            "transfer_sha256": changed_transfer.identity()["transfer_sha256"],
            "target_problem_sha256": changed.problem_sha256,
        }
    )
    changed_dual = DualEvidence(
        **{
            **dual.__dict__,
            "target_problem_sha256": changed.problem_sha256,
            "dual_field": np.linalg.solve(
                kkt.conj().T,
                np.asarray([0.0, 0.0, 1.0, 0.0], dtype=np.complex128),
            ),
        }
    )
    report = run_representation_aware_correction(
        changed,
        np.asarray([0.0, 1.0], dtype=np.complex128),
        changed_transfer,
        changed_bound,
        changed_dual,
        RACCPolicy(qoi_relative_tolerance=1e-8, require_invariants=False),
        correction_basis=np.asarray([[0.0], [0.0], [1.0]], dtype=np.complex128),
        evaluator_key_id="independent-evaluator",
        evaluator_signing_key=b"e" * 32,
    )
    assert report["terminal"] == "corrected_and_certified"
    assert report["certificate"]["physics_invariants"]["all_passed"] is False
    assert report["measurement_eligibility_candidate"] is False


def test_commuting_compatibility_uses_worst_constraint_row_not_global_norm():
    operator = np.eye(2, dtype=np.complex128)
    target_constraints = np.asarray(
        [[1.0, 0.0], [0.0, 1e-13]], dtype=np.complex128
    )
    kkt = np.block(
        [[operator, target_constraints.conj().T], [target_constraints, np.zeros((2, 2))]]
    )
    problem = MaxwellLinearProblem(
        problem_id="row-scale",
        family="fixture",
        operator=operator,
        constraint_operator=target_constraints,
        source=np.asarray([0.0, 0.0], dtype=np.complex128),
        constraint_target=np.zeros(2, dtype=np.complex128),
        projection_weight_diagonal=np.ones(2),
        qoi_vector=np.asarray([1.0, 0.0], dtype=np.complex128),
        qoi_scale=1.0,
        stability_lower_bound=1.0,
        expected_passive=False,
        evidence_class="synthetic_fixture",
        metadata={
            "kkt_stability_lower_bound": float(
                np.linalg.svd(kkt, compute_uv=False)[-1]
            )
        },
    )
    transfer = CompatibleTransfer(
        transfer_id="row-scale-transfer",
        source_representation_sha256="1" * 64,
        target_problem_sha256=problem.problem_sha256,
        operator=np.eye(2, dtype=np.complex128),
        source_constraint_operator=np.asarray(
            [[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128
        ),
        constraint_map=np.eye(2, dtype=np.complex128),
        source_constraint_target=np.zeros(2, dtype=np.complex128),
        method="fixture",
        implementation_sha256="2" * 64,
    )
    bound = TransferBoundEvidence(
        transfer_sha256=transfer.identity()["transfer_sha256"],
        target_problem_sha256=problem.problem_sha256,
        qoi_absolute_error_upper_bound=0.0,
        derivation="fixture",
        evidence_class="synthetic_fixture",
        evidence_artifact_sha256="3" * 64,
    )
    dual = DualEvidence(
        target_problem_sha256=problem.problem_sha256,
        dual_field=np.zeros(4, dtype=np.complex128),
        construction="fixture",
        implementation_sha256="4" * 64,
        evidence_class="synthetic_fixture",
    )
    report = run_representation_aware_correction(
        problem,
        np.zeros(2, dtype=np.complex128),
        transfer,
        bound,
        dual,
        RACCPolicy(),
    )
    assert report["terminal"] == "full_solve_required"
    assert report["stages"][0]["compatibility"][
        "commuting_operator_relative_error"
    ] == pytest.approx(1.0)


def test_homogeneous_constraint_roundoff_uses_row_field_scale():
    value = _constraint_relative_error(
        np.asarray([[1.0, 1.0]], dtype=np.complex128),
        np.asarray([1.0, -1.0 + 1e-15], dtype=np.complex128),
        np.asarray([0.0], dtype=np.complex128),
    )
    assert 0.0 < value < 1e-12
