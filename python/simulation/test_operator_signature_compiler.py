from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, aslinearoperator

from scientific_compiler.operator_signature_compiler import (
    MaxwellOperatorSystem,
    OperatorPerturbation,
    ReassembledOperatorSample,
    OperatorSignatureError,
    _empirical_order,
    compile_operator_signature_certificate,
    replay_operator_signature_report,
    sha256_json,
)


KEY_ID = "operator-evaluator"
KEY = b"operator-signature-test-key-32bytes"
TRUST = {KEY_ID: KEY}


def _system(a=None, b=None, c=None):
    return MaxwellOperatorSystem(
        system_id="maxwell-fixture",
        operator_a=sparse.csr_matrix(
            [[2.0 + 0.5j, 0.2 - 0.1j], [0.1j, 3.0 - 0.25j]]
            if a is None
            else a,
            dtype=np.complex128,
        ),
        source_b=np.asarray([1.0 + 0.2j, -0.4 + 0.7j] if b is None else b),
        observation_c=sparse.csr_matrix(
            [[1.0, 0.0], [0.0, 1.0j], [1.0 - 0.3j, -0.2]]
            if c is None
            else c,
            dtype=np.complex128,
        ),
        assembler="unit-test-assembler",
        assembler_version="1.2.3",
        artifact_sha256="a" * 64,
    )


def _fault(fault_id="combined", da=None, db=None, dc=None):
    return OperatorPerturbation(
        fault_id=fault_id,
        delta_a=sparse.csr_matrix(
            [[0.12, 0.0], [0.02j, -0.08]] if da is None else da,
            dtype=np.complex128,
        ),
        delta_b=np.asarray([0.03j, 0.02] if db is None else db),
        delta_c=sparse.csr_matrix(
            [[0.0, 0.01j], [0.02, 0.0], [0.0, -0.03j]] if dc is None else dc,
            dtype=np.complex128,
        ),
        generator="unit-test-fault-generator",
        generator_version="2.0",
        artifact_sha256="b" * 64,
    )


BASIS_SHA = "c" * 64
AUTHORITY_SHA = "d" * 64
OUTPUT_CONTRACT_ID = "complex-port-responses-v1"


def _bound_system(*, output_scale=1.0):
    base = _system()
    return replace(
        base,
        output_reference_scales=[output_scale] * base.observation_c.shape[0],
        output_units=["scaled-voltage"] * base.observation_c.shape[0],
        basis_identity_sha256=BASIS_SHA,
        output_contract_id=OUTPUT_CONTRACT_ID,
        assembler_authority_sha256=AUTHORITY_SHA,
        physics_contract_sha256="e" * 64,
        physics_invariant_report_sha256="f" * 64,
    )


def _reassembled_fault(system, fault, *, operator_delta=None, permutation=False):
    operator_delta = (
        (lambda epsilon: epsilon * fault.delta_a)
        if operator_delta is None
        else operator_delta
    )
    epsilons = (-0.08, -0.04, 0.04, 0.08)
    samples = []
    if permutation:
        p = sparse.csr_matrix([[0.0, 1.0], [1.0, 0.0]])
        r = p.T.tocsr()
        sample_basis = "9" * 64
    else:
        p = None
        r = None
        sample_basis = BASIS_SHA
    for index, epsilon in enumerate(epsilons, start=1):
        perturbed_a = system.operator_a + operator_delta(epsilon)
        perturbed_b = system.source_b + epsilon * fault.delta_b
        perturbed_c = system.observation_c + epsilon * fault.delta_c
        pristine_a = system.operator_a
        pristine_b = system.source_b
        pristine_c = system.observation_c
        if permutation:
            perturbed_a = p @ perturbed_a @ p.T
            perturbed_b = np.asarray(p @ perturbed_b).reshape(-1)
            perturbed_c = perturbed_c @ p.T
            pristine_a = p @ pristine_a @ p.T
            pristine_b = np.asarray(p @ pristine_b).reshape(-1)
            pristine_c = pristine_c @ p.T
        samples.append(
            ReassembledOperatorSample(
                epsilon=epsilon,
                operator_a=perturbed_a,
                source_b=perturbed_b,
                observation_c=perturbed_c,
                assembler="evaluator-reassembler",
                assembler_version="3.1",
                artifact_sha256=f"{index:064x}",
                pristine_operator_a=pristine_a,
                pristine_source_b=pristine_b,
                pristine_observation_c=pristine_c,
                pristine_artifact_sha256=f"{index + 20:064x}",
                basis_identity_sha256=sample_basis,
                output_contract_id=OUTPUT_CONTRACT_ID,
                assembler_authority_sha256=AUTHORITY_SHA,
                state_prolongation=p,
                residual_restriction=r,
            )
        )
    return replace(fault, reassembly_samples=samples)


def _compile(system=None, faults=None, **overrides):
    options = {
        "epsilons": [0.001, 0.002, 0.004],
        "maximum_relative_remainder": 0.02,
        "maximum_neumann_ratio": 0.5,
        "minimum_empirical_order": 1.8,
        "maximum_condition_number": 1e12,
        "solve_residual_tolerance": 1e-10,
        "direct_adjoint_tolerance": 1e-10,
        "maximum_exact_norm_dimension": 64,
        "evaluator_key_id": KEY_ID,
        "evaluator_signing_key": KEY,
    }
    options.update(overrides)
    return compile_operator_signature_certificate(
        _system() if system is None else system,
        [_fault()] if faults is None else faults,
        **options,
    )


def _pairs_to_complex(value):
    return np.asarray([complex(real, imag) for real, imag in value])


def test_a_b_and_c_faults_match_closed_form_tangents_with_multiple_outputs():
    system = _system()
    zeros_a = sparse.csr_matrix((2, 2), dtype=np.complex128)
    zeros_c = sparse.csr_matrix((3, 2), dtype=np.complex128)
    faults = [
        _fault("a_fault", da=[[0.2, 0.0], [0.0, -0.1]], db=[0, 0], dc=zeros_c),
        _fault("b_fault", da=zeros_a, db=[0.1j, -0.2], dc=zeros_c),
        _fault(
            "c_fault",
            da=zeros_a,
            db=[0, 0],
            dc=[[0.0, 0.1], [0.2j, 0.0], [0.1, -0.05j]],
        ),
    ]
    report = _compile(system, faults)
    assert report["terminal"] == "certified"
    assert [item["fault_id"] for item in report["signatures"]] == [
        "a_fault",
        "b_fault",
        "c_fault",
    ]

    a = system.operator_a.toarray()
    b = system.source_b
    c = system.observation_c.toarray()
    u = np.linalg.solve(a, b)
    for raw, result in zip(sorted(faults, key=lambda item: item.fault_id), report["signatures"]):
        da = raw.delta_a.toarray()
        dc = raw.delta_c.toarray()
        du = np.linalg.solve(a, raw.delta_b - da @ u)
        expected = c @ du + dc @ u
        assert _pairs_to_complex(result["state_signature_du"]) == pytest.approx(du)
        assert _pairs_to_complex(result["output_signature_dy"]) == pytest.approx(expected)
        assert len(expected) == 3


def test_direct_and_adjoint_complex_signatures_agree():
    report = _compile()
    signature = report["signatures"][0]
    assert signature["direct_adjoint_parity"]["passes"] is True
    assert signature["direct_adjoint_parity"]["relative_one_norm_error"] < 1e-13
    assert _pairs_to_complex(signature["output_signature_dy"]) == pytest.approx(
        _pairs_to_complex(signature["adjoint_output_signature_dy"]), rel=1e-13
    )


def test_sparse_compilation_never_calls_matrix_toarray(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("sparse matrix was densified")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbidden)
    monkeypatch.setattr(sparse.csc_matrix, "toarray", forbidden)
    report = _compile()
    assert report["terminal"] == "certified"
    assert report["base_solution"]["complete_inverse_column_enumeration"] is True
    assert report["base_solution"]["formal_roundoff_certificate"] is False


def test_sparse_backed_linear_operators_are_replayable_but_opaque_ones_fail_closed():
    base = _system()
    committed = MaxwellOperatorSystem(
        system_id=base.system_id,
        operator_a=aslinearoperator(base.operator_a),
        source_b=base.source_b,
        observation_c=aslinearoperator(base.observation_c),
        assembler=base.assembler,
        assembler_version=base.assembler_version,
        artifact_sha256=base.artifact_sha256,
    )
    report = _compile(committed, [_fault()])
    assert report["terminal"] == "certified"
    assert replay_operator_signature_report(report, trusted_evaluator_keys=TRUST)[
        "valid"
    ]

    opaque = LinearOperator(
        shape=(2, 2),
        matvec=lambda vector: vector,
        rmatvec=lambda vector: vector,
        dtype=np.complex128,
    )
    with pytest.raises(OperatorSignatureError, match="sparse replay commitment"):
        _compile(replace(base, operator_a=opaque), [_fault()])


def test_exact_sweep_exhibits_second_order_remainder_and_replays():
    report = _compile()
    signature = report["signatures"][0]
    order = signature["remainder_certificate"]["empirical_order"]
    assert order["status"] == "resolved"
    assert order["minimum_observed_order"] == pytest.approx(2.0, rel=2e-3)
    for sample in signature["exact_sweep"]:
        assert sample["status"] == "evaluated"
        assert sample["target_bound_consistent_with_nonlinear_solve"] is True
        assert sample["scaled_output_remainder_one_norm"] > 0.0
        assert (
            sample["scaled_output_remainder_one_norm"]
            <= sample["target_functional_output_remainder_bound"] * (1 + 1e-9)
        )
    replay = replay_operator_signature_report(report, trusted_evaluator_keys=TRUST)
    assert replay["valid"] is True
    assert replay["terminal"] == "certified"


def test_evaluator_reassembly_certifies_declared_operator_derivative():
    system = _bound_system()
    fault = _reassembled_fault(system, _fault())
    report = _compile(
        system,
        [fault],
        epsilons=[0.04, 0.08],
        maximum_relative_remainder=0.05,
        require_reassembly_evidence=True,
    )
    certificate = report["signatures"][0]["reassembly_certificate"]
    assert report["terminal"] == "certified"
    assert certificate["terminal"] == "certified"
    assert certificate["signed_central_derivative_certified"] is True
    assert certificate["pristine_control_required_and_used"] is True
    assert certificate["maximum_declared_derivative_relative_error"] < 1e-10
    assert certificate["maximum_projection_output_relative_error"] < 1e-12
    assert all(
        sample["operator_family_source"]
        == "nominal_basis_projected_perturbed_minus_pristine_control_family"
        for sample in report["signatures"][0]["exact_sweep"]
    )
    assert report["claims"]["real_assembly_derivative_certified"] is True
    assert replay_operator_signature_report(
        report, trusted_evaluator_keys=TRUST
    )["valid"]


def test_required_reassembly_missing_is_insufficient_not_outside_regime():
    report = _compile(require_reassembly_evidence=True)
    assert report["terminal"] == "insufficient_evidence"
    assert report["signatures"][0]["reassembly_certificate"]["terminal"] == (
        "manual_catalog_only"
    )
    assert report["claims"]["real_assembly_derivative_certified"] is False


def test_reassembly_rejects_wrong_derivative_and_nonsmooth_absolute_value_fault():
    system = _bound_system()
    declared = _fault()
    wrong = _reassembled_fault(
        system, declared, operator_delta=lambda epsilon: 1.5 * epsilon * declared.delta_a
    )
    wrong_report = _compile(
        system,
        [wrong],
        epsilons=[0.04, 0.08],
        maximum_relative_remainder=1.0,
        require_reassembly_evidence=True,
    )
    assert wrong_report["terminal"] == "outside_certified_linear_regime"
    assert wrong_report["signatures"][0]["reassembly_certificate"]["terminal"] == (
        "declared_derivative_mismatch"
    )

    zero_declared = _fault(da=sparse.csr_matrix((2, 2)))
    nonsmooth = _reassembled_fault(
        system,
        zero_declared,
        operator_delta=lambda epsilon: abs(epsilon) * declared.delta_a,
    )
    nonsmooth_report = _compile(
        system,
        [nonsmooth],
        epsilons=[0.04, 0.08],
        maximum_relative_remainder=1.0,
        require_reassembly_evidence=True,
    )
    nonsmooth_certificate = nonsmooth_report["signatures"][0][
        "reassembly_certificate"
    ]
    assert nonsmooth_report["terminal"] == "outside_certified_linear_regime"
    assert nonsmooth_certificate["terminal"] == (
        "derivative_inconsistent_or_nonsmooth"
    )
    assert nonsmooth_certificate["maximum_central_even_contraction_observed"] > 0.99


def test_explicit_permutation_transfer_is_validated_without_densification():
    system = _bound_system()
    fault = _reassembled_fault(system, _fault(), permutation=True)
    report = _compile(
        system,
        [fault],
        epsilons=[0.04, 0.08],
        maximum_relative_remainder=0.05,
        require_reassembly_evidence=True,
    )
    certificate = report["signatures"][0]["reassembly_certificate"]
    assert report["terminal"] == "certified"
    assert {
        item["transfer_mode"] for item in certificate["artifact_bindings"]
    } == {"petrov_galerkin_declared_transfer"}
    assert certificate["maximum_projection_output_relative_error"] < 1e-12


def test_exact_output_is_the_fully_perturbed_system_not_a_second_tangent():
    system = _system()
    fault = _fault()
    report = _compile(system, [fault])
    epsilon = report["signatures"][0]["exact_sweep"][-1]["epsilon"]
    exact = _pairs_to_complex(
        report["signatures"][0]["exact_sweep"][-1]["exact_output"]
    )
    expected = (
        system.observation_c + epsilon * fault.delta_c
    ) @ np.linalg.solve(
        (system.operator_a + epsilon * fault.delta_a).toarray(),
        system.source_b + epsilon * fault.delta_b,
    )
    assert exact == pytest.approx(expected, rel=1e-12, abs=1e-13)


def test_large_perturbation_fails_the_neumann_linear_regime_gate():
    system = _system(a=np.eye(2), b=[1.0, 2.0], c=np.eye(2))
    fault = _fault(
        da=2.0 * np.eye(2),
        db=[0.0, 0.0],
        dc=sparse.csr_matrix((2, 2)),
    )
    report = _compile(
        system,
        [fault],
        epsilons=[0.2, 0.4],
        maximum_relative_remainder=1.0,
        maximum_neumann_ratio=0.5,
    )
    assert report["terminal"] == "outside_certified_linear_regime"
    samples = report["signatures"][0]["exact_sweep"]
    assert samples[0]["neumann_ratio"] == pytest.approx(0.4)
    assert samples[1]["neumann_ratio"] == pytest.approx(0.8)
    assert samples[1]["passes"] is False


def test_singular_perturbed_operator_is_an_explicit_failed_sample():
    system = _system(a=np.eye(2), b=[1.0, 2.0], c=np.eye(2))
    fault = _fault(
        da=-2.0 * np.eye(2),
        db=[0.0, 0.0],
        dc=sparse.csr_matrix((2, 2)),
    )
    report = _compile(
        system,
        [fault],
        epsilons=[0.25, 0.5],
        maximum_relative_remainder=1.0,
        maximum_neumann_ratio=0.9,
    )
    assert report["terminal"] == "outside_certified_linear_regime"
    assert report["signatures"][0]["exact_sweep"][-1]["status"] == (
        "singular_perturbed_operator"
    )


def test_singular_and_ill_conditioned_base_operators_fail_closed():
    singular = _compile(
        _system(a=[[1.0, 0.0], [0.0, 0.0]]),
        [_fault()],
    )
    assert singular["terminal"] == "singular_operator"
    assert singular["claims"]["operator_derived_signatures"] is False
    assert replay_operator_signature_report(
        singular, trusted_evaluator_keys=TRUST
    )["valid"]

    ill = _compile(
        _system(a=[[1.0, 0.0], [0.0, 1e-14]]),
        [_fault()],
        maximum_condition_number=1e10,
    )
    assert ill["terminal"] == "ill_conditioned"
    assert ill["base_solution"]["condition_number_one_norm"] == pytest.approx(1e14)


def test_exact_norm_dimension_cap_refuses_an_estimated_certificate():
    report = _compile(maximum_exact_norm_dimension=1)
    assert report["terminal"] == "insufficient_evidence"
    assert report["limitation"]["reason"] == "exact_norm_dimension_cap_exceeded"
    assert report["claims"]["linear_regime_certified"] is False


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("operator_a", [[1.0, 0.0], [0.0, np.nan]]),
        ("source_b", [1.0, np.inf]),
        ("observation_c", [[1.0, 0.0], [0.0, -np.inf], [0.0, 1.0]]),
    ],
)
def test_nonfinite_system_inputs_are_rejected(field, replacement):
    values = {
        "a": [[1.0, 0.0], [0.0, 1.0]],
        "b": [1.0, 2.0],
        "c": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    }
    lookup = {"operator_a": "a", "source_b": "b", "observation_c": "c"}
    values[lookup[field]] = replacement
    with pytest.raises(OperatorSignatureError, match="finite"):
        _compile(_system(**values), [_fault()])


def test_report_tampering_and_wrong_trust_key_are_rejected():
    report = _compile()
    tampered = copy.deepcopy(report)
    tampered["signatures"][0]["output_signature_dy"][0][0] += 1.0
    with pytest.raises(OperatorSignatureError, match="hash mismatch"):
        replay_operator_signature_report(tampered, trusted_evaluator_keys=TRUST)

    rehashed = copy.deepcopy(tampered)
    rehashed["report_sha256"] = sha256_json(
        {key: value for key, value in rehashed.items() if key != "report_sha256"}
    )
    with pytest.raises(OperatorSignatureError, match="attestation mismatch"):
        replay_operator_signature_report(rehashed, trusted_evaluator_keys=TRUST)

    with pytest.raises(OperatorSignatureError, match="not trusted"):
        replay_operator_signature_report(
            report, trusted_evaluator_keys={"different-evaluator": b"x" * 32}
        )
    with pytest.raises(OperatorSignatureError, match="attestation mismatch"):
        replay_operator_signature_report(
            report, trusted_evaluator_keys={KEY_ID: b"wrong-key-material" * 2}
        )


def test_problem_commits_typed_sparse_operators_and_artifact_provenance():
    report = _compile()
    problem = report["problem"]
    assert problem["schema"] == "metaclaw.operator-signature-problem/3.0"
    assert problem["system"]["operator_a"]["schema"] == (
        "metaclaw.sparse-complex-csr/2.0"
    )
    assert problem["system"]["operator_a"]["format"] == "csr"
    assert problem["system"]["provenance"]["artifact_sha256"] == "a" * 64
    assert problem["perturbations"][0]["provenance"]["artifact_sha256"] == "b" * 64
    assert report["problem_sha256"] == sha256_json(problem)
    assert report["claims"]["native_solver_evidence"] is False
    assert report["claims"]["performance_improvement"] is False
    assert report["claims"]["hmac_proves_physical_truth"] is False
    assert report["claims"]["formal_floating_point_error_bound"] is False
    assert report["claims"]["assembled_linear_operator_correctness_only"] is True
    assert report["claims"]["maxwell_physics_certified"] is False
    assert report["claims"]["representation_invariant_operator_conditioning"] is (
        False
    )


def test_tiny_nonzero_fault_terms_are_not_silently_quantized_to_zero():
    system = _system(a=np.eye(2), b=[0.0, 0.0], c=np.eye(2))
    fault = _fault(
        fault_id="tiny-source-fault",
        da=sparse.csr_matrix((2, 2)),
        db=[1e-18, 0.0],
        dc=sparse.csr_matrix((2, 2)),
    )
    report = _compile(system, [fault])
    signature = _pairs_to_complex(report["signatures"][0]["output_signature_dy"])
    committed_db = report["problem"]["perturbations"][0]["delta_b"]["values"]
    assert signature[0] == pytest.approx(1e-18, rel=1e-12)
    assert committed_db[0][0] == pytest.approx(1e-18, rel=1e-12)
    assert committed_db[0][0] != 0.0


def test_output_reference_scales_make_unit_conversion_decisions_invariant():
    base = _bound_system(output_scale=1.0)
    fault = _fault()
    original = _compile(base, [fault])

    scale = 1e-12
    converted_system = replace(
        base,
        observation_c=scale * base.observation_c,
        output_reference_scales=[scale] * base.observation_c.shape[0],
        output_units=["picovolt"] * base.observation_c.shape[0],
    )
    converted_fault = replace(fault, delta_c=scale * fault.delta_c)
    converted = _compile(converted_system, [converted_fault])
    assert original["terminal"] == converted["terminal"] == "certified"
    for first, second in zip(
        original["signatures"][0]["exact_sweep"],
        converted["signatures"][0]["exact_sweep"],
    ):
        assert second["relative_output_remainder"] == pytest.approx(
            first["relative_output_remainder"], rel=1e-8, abs=1e-12
        )
        assert second["relative_target_functional_remainder_bound"] == pytest.approx(
            first["relative_target_functional_remainder_bound"], rel=1e-8, abs=1e-12
        )


def test_exactly_one_scale_resolved_remainder_cannot_bypass_order_gate():
    samples = [
        {
            "status": "evaluated",
            "epsilon": 1e-7,
            "scaled_output_remainder_one_norm": 1e-20,
            "output_remainder_resolution_floor": 1e-18,
            "target_functional_output_remainder_bound": 1e-20,
        },
        {
            "status": "evaluated",
            "epsilon": 1e-5,
            "scaled_output_remainder_one_norm": 1e-8,
            "output_remainder_resolution_floor": 1e-18,
            "target_functional_output_remainder_bound": 1e-8,
        },
    ]
    result = _empirical_order(samples, 100.0)
    assert result["status"] == "insufficient_resolved_samples"
    assert result["passes"] is False


def test_distinct_binary64_operator_entries_do_not_collapse_in_commitment():
    first_a = [[1.0, 1.0], [1.0, 1.0 + 2e-15]]
    second_a = [[1.0, 1.0], [1.0, 1.0 + 3e-15]]
    first = _compile(_system(a=first_a), [_fault()])
    second = _compile(_system(a=second_a), [_fault()])
    assert first["terminal"] == second["terminal"] == "ill_conditioned"
    assert first["problem_sha256"] != second["problem_sha256"]
    first_values = first["problem"]["system"]["operator_a"]["data"]
    assert any(pair[0] == 1.0 + 2e-15 for pair in first_values)


def test_overflowing_perturbed_family_returns_attested_failed_samples():
    system = MaxwellOperatorSystem(
        "overflow-system",
        sparse.csr_matrix([[1.0]]),
        np.asarray([1e308]),
        sparse.csr_matrix([[1.0]]),
        "assembler",
        "1",
        "7" * 64,
    )
    fault = OperatorPerturbation(
        "overflow-source",
        sparse.csr_matrix((1, 1)),
        np.asarray([1e308]),
        sparse.csr_matrix((1, 1)),
        "generator",
        "1",
        "8" * 64,
    )
    report = _compile(
        system,
        [fault],
        epsilons=[1.0, 2.0],
        maximum_relative_remainder=1.0,
    )
    assert report["terminal"] == "outside_certified_linear_regime"
    assert {
        sample["status"] for sample in report["signatures"][0]["exact_sweep"]
    } == {"nonfinite_perturbed_inputs"}
    assert replay_operator_signature_report(
        report, trusted_evaluator_keys=TRUST
    )["valid"]
