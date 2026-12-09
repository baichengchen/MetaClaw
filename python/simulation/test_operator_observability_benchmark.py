from __future__ import annotations

import copy
import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

from scientific_compiler import operator_observability_benchmark as benchmark
from scientific_compiler.operator_observability_benchmark import (
    DECLARED_UNKNOWN_IDS,
    KNOWN_FAULT_IDS,
    OperatorBenchmarkConfig,
    OperatorObservabilityBenchmarkError,
    _run_adjoint_scaling_ablation,
    _run_closed_set_unknown_failure,
    _run_exact_noise_robustness,
    _run_exact_oracle_risk_sweep,
    _run_phase_information_ablation,
    _run_semantic_self_reference_ablation,
    _open_world_family,
    _operator_compiler_inputs,
    build_sparse_te_problem,
    measurement_covariance,
    reassemble_semantic_fault_system,
    solve_exact_fault_residual,
    solve_exact_nominal_equation_diagnostic,
)


def test_sparse_te_problem_is_deterministic_and_solvable() -> None:
    first = build_sparse_te_problem(seed=73, grid_size=9, angular_frequency=0.58)
    second = build_sparse_te_problem(seed=73, grid_size=9, angular_frequency=0.58)

    assert sparse.isspmatrix_csc(first.operator)
    assert sparse.isspmatrix_csr(first.observation)
    assert first.operator.shape == (81, 81)
    assert first.observation.shape == (3, 81)
    assert first.diagnostic.shape == (2, 81)
    assert np.array_equal(first.operator.indptr, second.operator.indptr)
    assert np.array_equal(first.operator.indices, second.operator.indices)
    assert np.array_equal(first.operator.data, second.operator.data)
    assert np.array_equal(first.source, second.source)
    assert np.array_equal(first.observation.data, second.observation.data)

    field = spsolve(first.operator, first.source)
    response = np.asarray(first.observation @ field).reshape(-1)
    assert np.all(np.isfinite(field))
    assert np.all(np.isfinite(response))
    assert np.linalg.norm(response) > 0


def test_sparse_te_problem_has_typed_nontrivial_faults() -> None:
    problem = build_sparse_te_problem(seed=89, grid_size=13, angular_frequency=0.74)

    assert set(problem.operator_faults) == {
        "absorber_omission",
        "material_scale",
    }
    assert set(problem.source_faults) == {"source_phase", "source_shift"}
    assert set(problem.observation_faults) == {"reference_plane"}
    assert set(problem.unknown_operator_directions) == {
        "unseen_lower_inclusion",
        "unseen_upper_inclusion",
    }
    for matrix in problem.operator_faults.values():
        assert sparse.isspmatrix_csc(matrix)
        assert matrix.shape == problem.operator.shape
        assert matrix.nnz > 0
    for vector in problem.source_faults.values():
        assert vector.shape == problem.source.shape
        assert np.linalg.norm(vector) > 0
    for matrix in problem.observation_faults.values():
        assert sparse.isspmatrix_csr(matrix)
        assert matrix.shape == problem.observation.shape
        assert matrix.nnz > 0
    for matrix in problem.unknown_operator_directions.values():
        assert sparse.isspmatrix_csc(matrix)
        assert matrix.shape == problem.operator.shape
        assert matrix.nnz > 0


def test_benchmark_config_rejects_leakage_and_invalid_risk() -> None:
    with pytest.raises(OperatorObservabilityBenchmarkError, match="disjoint"):
        OperatorBenchmarkConfig(development_seeds=(1,), evaluation_seeds=(1,))
    with pytest.raises(OperatorObservabilityBenchmarkError, match="pairwise"):
        OperatorBenchmarkConfig(target_pairwise_error=0.5)
    with pytest.raises(OperatorObservabilityBenchmarkError, match="signing key"):
        OperatorBenchmarkConfig(evaluator_signing_key=b"short")
    with pytest.raises(OperatorObservabilityBenchmarkError, match="parallel"):
        OperatorBenchmarkConfig(maximum_parallel_workers=0)
    assert OperatorBenchmarkConfig().public_identity()["hmac_key_scope"] == (
        "public_default_reproducibility_key"
    )
    assert (
        OperatorBenchmarkConfig(evaluator_signing_key=b"x" * 32).public_identity()[
            "hmac_key_scope"
        ]
        == "externally_supplied_shared_key"
    )
    with pytest.raises(OperatorObservabilityBenchmarkError, match="scope"):
        benchmark._config_from_identity(
            OperatorBenchmarkConfig().public_identity(),
            evaluator_signing_key=b"x" * 32,
        )


def test_exact_fault_oracle_covers_each_typed_path() -> None:
    problem = build_sparse_te_problem(seed=101, grid_size=9, angular_frequency=0.58)
    residuals = {
        fault_id: solve_exact_fault_residual(problem, fault_id, 0.08)
        for fault_id in (*KNOWN_FAULT_IDS, *DECLARED_UNKNOWN_IDS)
    }
    assert all(value.shape == (3,) for value in residuals.values())
    assert all(np.all(np.isfinite(value)) for value in residuals.values())
    assert all(np.linalg.norm(value) > 0 for value in residuals.values())
    assert len({value.tobytes() for value in residuals.values()}) == len(residuals)
    with pytest.raises(OperatorObservabilityBenchmarkError, match="unknown fault_id"):
        solve_exact_fault_residual(problem, "not-a-fault", 0.08)
    diagnostics = {
        fault_id: solve_exact_nominal_equation_diagnostic(problem, fault_id, 0.08)
        for fault_id in (*KNOWN_FAULT_IDS, *DECLARED_UNKNOWN_IDS)
    }
    assert np.linalg.norm(diagnostics["material_scale"]) > 0
    assert np.linalg.norm(diagnostics["source_phase"]) > 0
    assert np.linalg.norm(diagnostics["reference_plane"]) < 1e-12


def test_semantic_reassembly_derivatives_match_declared_typed_faults() -> None:
    problem = build_sparse_te_problem(seed=101, grid_size=9, angular_frequency=0.58)
    step = 1e-4
    zero_operator = sparse.csc_matrix(problem.operator.shape, dtype=np.complex128)
    zero_source = np.zeros_like(problem.source)
    zero_observation = sparse.csr_matrix(problem.observation.shape, dtype=np.complex128)
    for fault_id in (*KNOWN_FAULT_IDS, *DECLARED_UNKNOWN_IDS):
        plus_a, plus_b, plus_c = reassemble_semantic_fault_system(
            problem, fault_id, step
        )
        minus_a, minus_b, minus_c = reassemble_semantic_fault_system(
            problem, fault_id, -step
        )
        derivative_a = (plus_a - minus_a) * (0.5 / step)
        derivative_b = (plus_b - minus_b) * (0.5 / step)
        derivative_c = (plus_c - minus_c) * (0.5 / step)
        if fault_id in problem.operator_faults:
            expected_a = problem.operator_faults[fault_id]
        elif fault_id in problem.unknown_operator_directions:
            expected_a = problem.unknown_operator_directions[fault_id]
        else:
            expected_a = zero_operator
        expected_b = problem.source_faults.get(fault_id, zero_source)
        expected_c = problem.observation_faults.get(fault_id, zero_observation)
        assert sparse.linalg.norm(derivative_a - expected_a) < 1e-10
        assert np.linalg.norm(derivative_b - expected_b) < 1e-8
        assert sparse.linalg.norm(derivative_c - expected_c) < 1e-8

    with pytest.raises(OperatorObservabilityBenchmarkError, match="unknown fault_id"):
        reassemble_semantic_fault_system(problem, "not-a-fault", 0.1)


def test_operator_inputs_bind_positive_and_negative_pristine_reassembly_evidence() -> (
    None
):
    problem = build_sparse_te_problem(seed=101, grid_size=9, angular_frequency=0.58)
    system, perturbations = _operator_compiler_inputs(
        problem,
        fault_ids=("source_phase", "reference_plane"),
        reassembly_epsilons=(0.01, 0.02, 0.04),
    )
    assert system.basis_identity_sha256 is not None
    assert system.assembler_authority_sha256 is not None
    assert system.physics_contract_sha256 is not None
    assert system.physics_invariant_report_sha256 is not None
    for perturbation in perturbations:
        samples = perturbation.reassembly_samples
        assert samples is not None
        assert {sample.epsilon for sample in samples} == {
            -0.02,
            -0.01,
            0.01,
            0.02,
            0.04,
        }
        assert len({sample.pristine_artifact_sha256 for sample in samples}) == 1
        assert all(
            sample.basis_identity_sha256 == system.basis_identity_sha256
            for sample in samples
        )


def test_augmented_operator_contract_replays_independent_invariant_channels() -> None:
    problem = build_sparse_te_problem(seed=101, grid_size=9, angular_frequency=0.58)
    system, perturbations = _operator_compiler_inputs(
        problem,
        fault_ids=("material_scale",),
        reassembly_epsilons=(0.01, 0.02, 0.04),
        include_diagnostic=True,
    )
    assert system.observation_c.shape[0] == 5
    assert system.output_contract_id == (
        "three-electric-samples-plus-two-nominal-equation-residuals/1.0"
    )
    sample = next(
        item for item in perturbations[0].reassembly_samples if item.epsilon == 0.04
    )
    pristine_field = spsolve(sample.pristine_operator_a, sample.pristine_source_b)
    perturbed_field = spsolve(sample.operator_a, sample.source_b)
    increment = np.asarray(
        sample.observation_c @ perturbed_field
        - sample.pristine_observation_c @ pristine_field
    ).reshape(-1)
    assert np.allclose(
        increment[:3], solve_exact_fault_residual(problem, "material_scale", 0.04)
    )
    assert np.allclose(
        increment[3:],
        solve_exact_nominal_equation_diagnostic(problem, "material_scale", 0.04),
    )


def test_measurement_covariance_scales_with_standard_deviation() -> None:
    problem = build_sparse_te_problem(seed=127, grid_size=9, angular_frequency=0.42)
    base = measurement_covariance(problem, noise_std_scale=1.0)
    doubled = measurement_covariance(problem, noise_std_scale=2.0)
    assert np.allclose(doubled, 4.0 * base)
    assert np.all(np.linalg.eigvalsh(base) > 0)


def test_exact_oracle_ablation_separates_diagnostic_error_from_gated_claims() -> None:
    report = _run_exact_oracle_risk_sweep(
        OperatorBenchmarkConfig(
            development_seeds=(17,),
            evaluation_seeds=(73, 89),
            perturbation_scales=(0.01,),
            monte_carlo_repetitions=16,
        )
    )
    row = report["rows"][0]
    assert row["arbitrary_margin_certified_family_count"] == 2
    assert row["risk_calibrated_family_count"] == 0
    assert row["arbitrary_margin_empirical_target_violation"] is True
    assert row["diagnostic_classification_error_rate"] > 0.20
    assert row["risk_gated_decision_coverage"] == 0.0
    assert row["risk_gated_false_claims_per_evaluation_trial"] == 0.0
    assert row["risk_gated_false_claim_rate_per_definitive_claim"] is None
    assert row["arbitrary_margin_decision_coverage"] == 1.0
    assert row["arbitrary_margin_false_claim_rate_per_definitive_claim"] == (
        row["diagnostic_classification_error_rate"]
    )
    interval = row["diagnostic_classification_error_rate_confidence_interval"]
    assert interval["confidence_level"] == 0.95
    assert interval["event_count"] == row["diagnostic_classification_error_count"]
    assert interval["trial_count"] == row["diagnostic_classification_trial_count"]
    assert interval["lower"] <= row["diagnostic_classification_error_rate"]
    assert interval["upper"] >= row["diagnostic_classification_error_rate"]
    assert report["derived_threshold"]["required_minimum_mahalanobis_separation"] > 3.0


def test_adjoint_scaling_ablation_has_operator_parity_and_constant_solve_count() -> (
    None
):
    report = _run_adjoint_scaling_ablation()
    assert [row["fault_count"] for row in report["rows"]] == [8, 32, 128]
    for row in report["rows"]:
        assert row["factorization_count"]["adjoint_tangent"] == 1
        assert row["triangular_solve_count"]["adjoint_tangent"] == 4
        assert row["maximum_direct_adjoint_relative_error"] < 1e-11
        assert row["maximum_first_order_relative_error"] < 0.002
        assert row["descriptive_wall_speed_ratio_exact_over_adjoint"] > 0


def test_phase_information_ablation_uses_matched_trial_counts() -> None:
    report = _run_phase_information_ablation(
        OperatorBenchmarkConfig(
            development_seeds=(17,),
            evaluation_seeds=(73, 89),
            perturbation_scales=(0.03,),
            monte_carlo_repetitions=16,
        )
    )
    row = report["rows"][0]
    assert row["trial_count"] == 2 * (1 + len(KNOWN_FAULT_IDS)) * 16
    assert 0 <= row["full_complex_accuracy"] <= 1
    assert 0 <= row["magnitude_only_accuracy"] <= 1


def test_closed_set_baseline_cannot_reject_unknown_mechanisms() -> None:
    report = _run_closed_set_unknown_failure(
        OperatorBenchmarkConfig(
            development_seeds=(17,),
            evaluation_seeds=(73, 89),
            perturbation_scales=(0.08,),
            monte_carlo_repetitions=16,
        )
    )
    row = report["rows"][0]
    assert row["unknown_trial_count"] == 2 * len(DECLARED_UNKNOWN_IDS) * 16
    assert row["unknown_rejection_rate"] == 0
    assert row["false_known_fault_attribution_rate"] + row[
        "false_clear_rate"
    ] == pytest.approx(1.0)


def test_exact_noise_stress_binds_std_and_covariance_scaling() -> None:
    report = _run_exact_noise_robustness(
        OperatorBenchmarkConfig(
            development_seeds=(17,),
            evaluation_seeds=(73,),
            noise_std_scales=(0.5, 2.0),
            monte_carlo_repetitions=16,
        )
    )
    assert [row["noise_covariance_scale"] for row in report["rows"]] == [
        0.25,
        4.0,
    ]
    assert all(
        row["potential_evaluation_trial_count"] == (1 + len(KNOWN_FAULT_IDS)) * 16
        for row in report["rows"]
    )
    for row in report["rows"]:
        assert (
            row["diagnostic_classification_trial_count"]
            == row["potential_evaluation_trial_count"]
        )
        if row["risk_calibrated_family_count"] == 0:
            assert row["risk_gated_decision_coverage"] == 0.0
            assert row["risk_gated_false_claims_per_evaluation_trial"] == 0.0


def test_semantic_reassembly_breaks_self_referential_false_certification() -> None:
    report = _run_semantic_self_reference_ablation(
        OperatorBenchmarkConfig(
            development_seeds=(17,),
            evaluation_seeds=(73,),
            monte_carlo_repetitions=16,
            maximum_parallel_workers=1,
        )
    )
    assert report["case_count"] == len(KNOWN_FAULT_IDS)
    assert report["manual_affine_false_certification_rate"] == 1.0
    assert report["reassembly_rejection_rate"] == 1.0
    assert report["minimum_wrong_tangent_relative_error"] > 1.9
    assert all(
        row["correct_reassembly_control_terminal"] == "certified"
        for row in report["rows"]
    )


def test_open_world_positive_control_and_uniform_remainder_abstention() -> None:
    config = OperatorBenchmarkConfig(
        development_seeds=(17,),
        evaluation_seeds=(73,),
        angular_frequencies=(0.42, 0.58),
        perturbation_scales=(0.08,),
        monte_carlo_repetitions=16,
        maximum_parallel_workers=1,
    )
    positive = _open_world_family(
        config,
        seed=73,
        grid_size=9,
        perturbation_scale=0.08,
        unknown_ids=("source_shift",),
    )
    difficult = _open_world_family(
        config,
        seed=73,
        grid_size=9,
        perturbation_scale=0.03,
        unknown_ids=("unseen_lower_inclusion",),
    )
    positive_radius = next(
        row
        for row in positive["performance"]
        if row["amplitude_fraction_of_declared_radius"] == 1.0
    )
    outside_radius = next(
        row
        for row in positive["performance"]
        if row["amplitude_fraction_of_declared_radius"] == 1.25
    )
    assert positive["guard_terminal"] == "certified"
    assert positive["selection"]["minimum_cost_proven"] is True
    assert positive_radius["declared_unknown_detection_rate"] >= 0.9
    assert positive_radius["closed_set_oracle_baseline"]["unknown_rejection_rate"] == 0
    assert (
        outside_radius["false_claims_per_trial"]
        == outside_radius["definitive_coverage"]
    )
    # Re-pinned on current source (owner decision A8, 2026-11-29, basis
    # ca6e8110). Outside the declared radius the guard now abstains on all 16
    # trials (definitive_coverage 1.0 -> 0.0, false_claims_per_trial 0.0), so
    # the false-definitive rate has no denominator: 1.0 -> None.
    assert outside_radius["definitive_coverage"] == 0.0
    assert outside_radius["false_claims_per_trial"] == 0.0
    assert outside_radius["false_definitive_claim_rate"] is None
    assert difficult["guard_terminal"] == "insufficient_evidence"
    assert difficult["performance"] is None
    assert (
        difficult["minimum_unknown_sensitivity_required"]
        > difficult["selection"]["minimum_observable_sensitivity"]
    )


def test_operator_decision_metrics_do_not_count_abstained_diagnostics_as_claims() -> (
    None
):
    first = {
        "joint_certified": True,
        **benchmark._diagnostic_classification_metrics(
            correct_count=90, trial_count=100, confidence_level=0.95
        ),
        **benchmark._decision_metrics(
            "certified",
            decision_trial_count=100,
            false_claim_count=10,
            potential_trial_count=100,
            confidence_level=0.95,
        ),
    }
    second = {
        "joint_certified": False,
        **benchmark._diagnostic_classification_metrics(
            correct_count=80, trial_count=100, confidence_level=0.95
        ),
        **benchmark._decision_metrics(
            "certified",
            decision_trial_count=0,
            false_claim_count=0,
            potential_trial_count=100,
            confidence_level=0.95,
        ),
    }
    aggregate = benchmark._aggregate_operator_decision_metrics(
        (first, second), confidence_level=0.95
    )

    assert aggregate["diagnostic_classification_error_rate"] == 0.15
    assert aggregate["certified_family_solve_rate"] == 0.5
    assert aggregate["certified_decision_coverage"] == 0.5
    assert aggregate["certified_false_claims_per_evaluation_trial"] == 0.05
    assert aggregate["certified_false_claim_rate_per_definitive_claim"] == 0.10
    assert aggregate["certified_false_claim_count"] == 10


def test_source_and_runtime_manifests_bind_canonicalizer_and_numeric_build() -> None:
    source = benchmark._benchmark_source_manifest()
    runtime = benchmark._runtime_manifest()

    entries = {item["component_id"]: item for item in source["entries"]}
    assert "canonical_yaml" in entries
    assert entries["canonical_yaml"]["path"] == "python/metaclaw_core/canonical_yaml.py"
    assert runtime["schema"] == ("metaclaw.operator-observability-runtime-manifest/2.0")
    assert runtime["python"]["implementation"]
    assert runtime["numpy"]["version"] == np.__version__
    assert runtime["scipy"]["version"]
    body = dict(runtime)
    digest = body.pop("runtime_manifest_sha256")
    assert digest == benchmark._sha256_json(body)


def _stub_results(monkeypatch):
    exact = {
        "rows": [
            {
                "arbitrary_margin_empirical_target_violation": True,
                "perturbation_scale": 0.01,
            }
        ]
    }
    joint = {
        "rows": [
            {
                "perturbation_scale": 0.08,
                "joint_certified_family_count": 1,
                "family_count": 1,
                "certified_family_solve_rate": 1.0,
                "certified_decision_coverage": 1.0,
                "certified_false_claims_per_evaluation_trial": 0.0,
                "certified_false_claim_rate_per_definitive_claim": 0.0,
                "diagnostic_classification_error_rate": 0.0,
                "families": [
                    {
                        "grid_size": 13,
                        "seed": 73,
                        "joint_certified": True,
                    }
                ],
            }
        ]
    }
    open_world = {
        "scenarios": [
            {
                "scenario_id": "stub",
                "scenario_class": "withheld_generator_mechanism_positive_control",
                "scenario_role": "stub positive control",
                "known_hypothesis_scope": "clean_only",
                "remainder_aware_separation_certified_family_count": 1,
                "fully_observable_guard_family_count": 1,
                "family_count": 1,
                "declared_radius_detection_rate": 1.0,
                "declared_radius_definitive_coverage": 1.0,
                "declared_radius_false_claims_per_trial": 0.0,
                "clean_false_alarm_rate": 0.0,
                "clean_false_claims_per_trial": 0.0,
                "outside_declared_radius_detection_rate": 0.0,
                "outside_declared_radius_definitive_coverage": 0.0,
                "outside_declared_radius_false_claims_per_trial": 0.0,
                "outside_declared_radius_false_claim_rate_per_definitive_claim": None,
            }
        ]
    }
    grid = {
        "rows": [
            {
                "grid_size": 9,
                "joint_certified_family_count": 1,
                "family_count": 1,
                "certified_family_solve_rate": 1.0,
                "certified_decision_coverage": 1.0,
                "certified_false_claims_per_evaluation_trial": 0.0,
            }
        ]
    }
    semantic = {
        "manual_affine_false_certification_rate": 1.0,
        "reassembly_rejection_rate": 1.0,
    }
    scaling = {
        "rows": [
            {
                "fault_count": 8,
                "median_wall_seconds": {"adjoint": 0.1},
                "descriptive_wall_speed_ratio_exact_over_adjoint": 2.0,
            }
        ]
    }
    monkeypatch.setattr(benchmark, "_run_exact_oracle_risk_sweep", lambda _: exact)
    monkeypatch.setattr(benchmark, "_run_phase_information_ablation", lambda _: {})
    monkeypatch.setattr(benchmark, "_run_closed_set_unknown_failure", lambda _: {})
    monkeypatch.setattr(
        benchmark, "_run_exact_noise_robustness", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(
        benchmark, "_run_semantic_self_reference_ablation", lambda _: semantic
    )
    monkeypatch.setattr(benchmark, "_run_joint_certified_window_sweep", lambda _: joint)
    monkeypatch.setattr(benchmark, "_run_open_world_sweep", lambda _: open_world)
    monkeypatch.setattr(
        benchmark, "_run_grid_robustness", lambda *_args, **_kwargs: grid
    )
    monkeypatch.setattr(benchmark, "_run_adjoint_scaling_ablation", lambda: scaling)


def test_integrated_report_replays_semantics_and_rejects_resigned_forgery(
    monkeypatch,
) -> None:
    _stub_results(monkeypatch)
    config = OperatorBenchmarkConfig(
        development_seeds=(17,),
        evaluation_seeds=(73,),
        grid_sizes=(9,),
        angular_frequencies=(0.58,),
        perturbation_scales=(0.08,),
        noise_std_scales=(1.0,),
        monte_carlo_repetitions=16,
        maximum_parallel_workers=1,
    )
    report = benchmark.run_operator_observability_benchmark(config)
    replay = benchmark.replay_operator_observability_benchmark(
        report,
        trusted_evaluator_keys={config.evaluator_key_id: config.evaluator_signing_key},
    )
    assert replay["valid"] is True
    assert replay["semantic_replay_verified"] is True
    assert replay["runtime_manifest_verified"] is True
    assert report["schema"] == "metaclaw.operator-observability-study-report/2.1"
    assert report["claims"]["hmac_reproducible_integrity_only"] is True
    assert report["claims"]["hmac_authenticity_or_nonrepudiation"] is False
    assert report["claims"]["third_party_attestation"] is False
    assert report["claims"]["public_default_reproducibility_key_used"] is True
    assert report["benchmark_definition"]["hmac_key_scope"] == (
        "public_default_reproducibility_key"
    )
    assert "operator_semantics_derived_from_signed_reassembly" not in report["claims"]
    assert (
        report["claims"][
            "operator_semantics_checked_against_separately_reassembled_positive_and_negative_samples"
        ]
        is True
    )
    assert report["limitations"]["attestation"].startswith(
        "public_default_key_HMAC_is_reproducible_integrity_only"
    )

    forged = copy.deepcopy(report)
    forged["results"]["exact_oracle_risk_ablation"]["rows"][0][
        "arbitrary_margin_empirical_target_violation"
    ] = False
    forged["deterministic_results_sha256"] = benchmark._sha256_json(
        benchmark._deterministic_results_projection(forged["results"])
    )
    forged["summary"] = benchmark._summarize_study(forged["results"])
    body = {
        key: value
        for key, value in forged.items()
        if key not in {"evaluator_attestation", "report_sha256"}
    }
    forged["evaluator_attestation"] = benchmark._attest(
        body,
        key_id=config.evaluator_key_id,
        key=config.evaluator_signing_key,
    )
    semantic = {key: value for key, value in forged.items() if key != "report_sha256"}
    forged["report_sha256"] = benchmark._sha256_json(semantic)
    with pytest.raises(
        OperatorObservabilityBenchmarkError, match="semantic replay mismatch"
    ):
        benchmark.replay_operator_observability_benchmark(
            forged,
            trusted_evaluator_keys={
                config.evaluator_key_id: config.evaluator_signing_key
            },
        )
