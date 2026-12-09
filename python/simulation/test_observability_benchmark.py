from __future__ import annotations

import copy

import numpy as np
import pytest

from scientific_compiler.observability_benchmark import (
    CHANNELS,
    FAULT_TYPES,
    OBSERVABILITY_RESULT_SCHEMA,
    ObservabilityBenchmarkConfig,
    Scenario,
    build_network_family,
    build_probe_catalog,
    canonical_json_bytes,
    faulted_response,
    network_response,
    run_observability_benchmark,
    replay_observability_benchmark_report,
    sha256_json,
    uncertainty_covariance,
)
from scientific_compiler.observability_certified import (
    ObservabilityCertificationError,
    replay_observability_report,
)


@pytest.fixture(scope="module")
def small_config() -> ObservabilityBenchmarkConfig:
    return ObservabilityBenchmarkConfig(
        development_family_seeds=(101, 211),
        evaluation_family_seeds=(509, 601),
        normalized_frequencies=(0.80, 0.86, 0.92, 1.00, 1.08, 1.14, 1.20),
        samples_per_hypothesis=1,
        compiler_candidate_limit=8,
        random_baseline_repetitions=2,
        include_robustness_sweeps=False,
    )


@pytest.fixture(scope="module")
def small_report(small_config: ObservabilityBenchmarkConfig) -> dict:
    return run_observability_benchmark(small_config)


def test_fixed_development_evaluation_split_is_disjoint() -> None:
    config = ObservabilityBenchmarkConfig()
    assert set(config.development_family_seeds).isdisjoint(
        config.evaluation_family_seeds
    )
    with pytest.raises(ValueError, match="disjoint"):
        ObservabilityBenchmarkConfig(
            development_family_seeds=(101, 211),
            evaluation_family_seeds=(211, 509),
        )


def test_probe_catalog_covers_complex_two_port_grid(
    small_config: ObservabilityBenchmarkConfig,
) -> None:
    probes = build_probe_catalog(small_config)
    assert len(probes) == len(small_config.normalized_frequencies) * len(CHANNELS)
    assert len({probe.probe_id for probe in probes}) == len(probes)
    assert all(probe.cost > 0 for probe in probes)


def test_clean_network_family_is_passive_and_reciprocal() -> None:
    family = build_network_family(101, split="development")
    response = network_response(family, (0.8, 0.9, 1.0, 1.1, 1.2))
    assert np.allclose(response[:, 0, 1], response[:, 1, 0], atol=1e-12)
    assert max(np.linalg.svd(item, compute_uv=False)[0] for item in response) <= 1.0


@pytest.mark.parametrize("fault", FAULT_TYPES)
def test_every_evaluator_fault_changes_the_complex_response(fault: str) -> None:
    family = build_network_family(101, split="development")
    frequencies = (0.8, 0.9, 1.0, 1.1, 1.2)
    clean = network_response(family, frequencies)
    faulty = faulted_response(family, frequencies, (fault,), 1.0)
    assert np.linalg.norm(faulty - clean) > 1e-5


@pytest.mark.parametrize(
    "fault", ("reference_plane_shift", "phasor_conjugation", "port_orientation")
)
def test_phase_semantic_faults_are_exactly_hidden_from_magnitude(fault: str) -> None:
    family = build_network_family(101, split="development")
    frequencies = (0.8, 0.9, 1.0, 1.1, 1.2)
    clean = network_response(family, frequencies)
    faulty = faulted_response(family, frequencies, (fault,), 1.0)
    assert not np.allclose(faulty, clean)
    assert np.allclose(np.abs(faulty), np.abs(clean), atol=1e-12)


def test_uncertainty_contains_correlated_noise_and_low_rank_discretization(
    small_config: ObservabilityBenchmarkConfig,
) -> None:
    probes = build_probe_catalog(small_config)
    scenario = Scenario(
        "test",
        "base",
        noise_scale=1.0,
        fault_magnitude=1.0,
        discretization_scale=1.0,
        simultaneous_fault_count=1,
        probe_budget=12.0,
    )
    noise, discretization, total = uncertainty_covariance(probes, scenario)
    assert np.max(np.abs(noise - np.diag(np.diag(noise)))) > 0
    assert np.max(np.abs(discretization)) > 0
    assert np.min(np.linalg.eigvalsh(total)) > 0
    assert np.allclose(total, total.conj().T, atol=1e-14)


def test_report_is_deterministic_and_self_hashed(
    small_config: ObservabilityBenchmarkConfig,
    small_report: dict,
) -> None:
    repeated = run_observability_benchmark(small_config)
    assert canonical_json_bytes(repeated) == canonical_json_bytes(small_report)
    body = {key: value for key, value in small_report.items() if key != "result_sha256"}
    assert small_report["result_sha256"] == sha256_json(body)


def test_full_report_attestation_and_source_manifest_replay(
    small_config: ObservabilityBenchmarkConfig,
    small_report: dict,
) -> None:
    replay = replay_observability_benchmark_report(
        small_report,
        trusted_evaluator_keys={
            small_config.evaluator_key_id: small_config.evaluator_signing_key
        },
        verify_source_manifest=True,
    )
    assert replay["valid"] is True
    assert replay["source_manifest_verified"] is True
    tampered = copy.deepcopy(small_report)
    tampered["primary_metrics"]["known_closed_set_exact_rate"] = 0.123
    with pytest.raises(ValueError, match="SHA-256"):
        replay_observability_benchmark_report(
            tampered,
            trusted_evaluator_keys={
                small_config.evaluator_key_id: small_config.evaluator_signing_key
            },
        )


def test_certificate_is_attested_replayable_and_budgeted(
    small_config: ObservabilityBenchmarkConfig,
    small_report: dict,
) -> None:
    scenario = small_report["scenario_results"][0]
    certificate = scenario["certificate"]
    native_report = small_report["evaluator_artifacts"][
        "observability_certificates_by_budget"
    ][str(float(small_config.base_probe_budget))]
    replay = replay_observability_report(
        native_report,
        trusted_evaluator_keys={
            small_config.evaluator_key_id: small_config.evaluator_signing_key
        },
    )
    assert certificate["terminal"] == "certified"
    assert replay["valid"] is True
    assert replay["report_sha256"] == certificate["report_sha256"]
    assert scenario["preferred"]["total_probe_cost"] <= small_config.base_probe_budget
    assert certificate["minimum_cost_claim_scope"] == "candidate_pool_only"


def test_tampered_certificate_is_not_replayable(
    small_config: ObservabilityBenchmarkConfig,
    small_report: dict,
) -> None:
    tampered = copy.deepcopy(
        small_report["evaluator_artifacts"]["observability_certificates_by_budget"][
            str(float(small_config.base_probe_budget))
        ]
    )
    tampered["selection"]["total_cost"] += 0.1
    with pytest.raises(ObservabilityCertificationError):
        replay_observability_report(
            tampered,
            trusted_evaluator_keys={
                small_config.evaluator_key_id: small_config.evaluator_signing_key
            },
        )


def test_paired_baselines_and_required_error_metrics_are_present(
    small_report: dict,
) -> None:
    scenario = small_report["scenario_results"][0]
    preferred = scenario["preferred"]
    for key in (
        "fault_detection_recall",
        "fault_localization_exact_rate",
        "false_positive_rate",
        "false_clear_rate",
        "total_probe_cost",
    ):
        assert key in preferred
    assert {
        "magnitude_only_same_probes",
        "diagonal_uncertainty_same_probes",
        "fixed_handwritten_probes",
        "exhaustive_all_probes",
    }.issubset(scenario["baselines"])
    assert scenario["random_cost_matched"]["repetition_count"] == 2
    assert scenario["paired_with_without"]["with_method"] == "observability_design"
    assert (
        scenario["paired_with_without"]["without_method"]
        == "fixed_handwritten_probes"
    )


def test_heldout_families_never_enter_probe_design(small_report: dict) -> None:
    manifest = small_report["split_manifest"]
    development_ids = {item["family_id"] for item in manifest["development"]}
    evaluation_ids = {
        item["family_id"] for item in manifest["heldout_evaluation"]
    }
    assert development_ids.isdisjoint(evaluation_ids)
    assert manifest["heldout_from_probe_design"] is True
    assert manifest["blind_or_private_split"] is False


def test_evidence_class_refuses_native_and_performance_overclaims(
    small_report: dict,
) -> None:
    assert small_report["schema"] == OBSERVABILITY_RESULT_SCHEMA
    assert small_report["evidence_class"] == "synthetic_evaluator_controlled"
    claims = small_report["claims_and_limitations"]
    assert claims["native_solver_evidence"] is False
    assert claims["hardware_measurement_evidence"] is False
    assert claims["continuum_maxwell_correctness_claimed"] is False
    assert claims["wall_clock_or_compute_speedup_claimed"] is False
    assert claims["abstract_probe_cost_only"] is True
    assert claims["probe_selection_novelty_claimed"] is False
    assert claims["unknown_control_rejection_scored"] is True
    assert claims["multi_fault_localization_certified"] is False
    assert "not independent" in claims["benchmark_attestation_security"]
    assert small_report["primary_metrics"]["primary_scores_are_separated"] is True


def test_complex_covariance_orientation_matches_explicit_outer_products(
    small_config: ObservabilityBenchmarkConfig,
) -> None:
    from scientific_compiler.observability_benchmark import (
        build_frozen_template_library,
    )

    probes = build_probe_catalog(small_config)
    families = tuple(
        build_network_family(seed, split="development")
        for seed in small_config.development_family_seeds
    )
    library = build_frozen_template_library(small_config, probes, families)
    deviations = np.vstack(
        [
            example - library.prototypes[hypothesis_id]
            for hypothesis_id, examples in library.development_examples.items()
            if hypothesis_id != "clean"
            for example in examples
        ]
    )
    expected = sum(
        np.outer(row, row.conj()) for row in deviations
    ) / len(deviations)
    expected += np.eye(len(probes)) * 1e-7
    assert np.allclose(library.between_family_covariance, expected, atol=1e-12)
    off_diagonal = library.between_family_covariance - np.diag(
        np.diag(library.between_family_covariance)
    )
    assert np.max(np.abs(off_diagonal.imag)) > 1e-8


def test_between_family_scatter_is_not_injected_as_clean_observation_noise(
    small_config: ObservabilityBenchmarkConfig,
) -> None:
    from scientific_compiler.observability_benchmark import (
        _build_evaluation_cases,
        build_frozen_template_library,
    )

    probes = build_probe_catalog(small_config)
    development = tuple(
        build_network_family(seed, split="development")
        for seed in small_config.development_family_seeds
    )
    library = build_frozen_template_library(small_config, probes, development)
    scenario = Scenario(
        "zero_measurement_uncertainty",
        "test",
        noise_scale=0.0,
        fault_magnitude=1.0,
        discretization_scale=0.0,
        simultaneous_fault_count=1,
        probe_budget=12.0,
    )
    cases = _build_evaluation_cases(
        small_config,
        probes,
        (build_network_family(509, split="evaluation"),),
        scenario,
        library,
    )
    clean = next(case for case in cases if case.truth_hypothesis == "clean")
    assert np.linalg.norm(clean.observed) < 1e-3
    assert np.max(np.abs(library.between_family_covariance)) > 1e-3


def test_train_and_deployment_probe_dimensions_match(small_report: dict) -> None:
    protocol = small_report["frozen_design_protocol"]
    assert protocol["physical_probe_response_dimension_in_design"] == 1
    assert protocol["physical_probe_response_dimension_in_deployment"] == 1
    native_report = small_report["evaluator_artifacts"][
        "observability_certificates_by_budget"
    ]["12.0"]
    assert all(
        probe["response_dimension"] == 1
        for probe in native_report["problem"]["probes"]
    )


def test_heldout_separation_uses_actual_family_truth_not_frozen_centroids() -> None:
    config = ObservabilityBenchmarkConfig(
        samples_per_hypothesis=1,
        random_baseline_repetitions=1,
        include_robustness_sweeps=False,
    )
    base = run_observability_benchmark(config)["scenario_results"][0]
    heldout = base["heldout_observability"]
    assert heldout["signature_source"] == "actual_noiseless_heldout_family_truth"
    # Re-pinned on current source (owner decision A8, 2026-11-29, basis
    # ca6e8110): 0.04462405191078224 (pinned in 51f0bb41) -> 0.04549092530598233,
    # identical across repeated runs on this host.
    assert heldout["minimum_whitened_pairwise_separation"] == pytest.approx(
        0.04549092530598233, abs=1e-12
    )
    assert heldout["minimum_whitened_pairwise_separation"] != pytest.approx(
        0.097633, abs=1e-5
    )
    # Same re-pin: alias pairs 3 -> 2; witness evaluation-network-601
    # (port_swap+wrong_observable vs wrong_observable) -> evaluation-network-907.
    assert heldout["alias_pair_count_below_development_threshold"] == 2
    assert heldout["evaluated_pair_count"] == 468
    assert heldout["worst_case_witness"]["family_id"] == "evaluation-network-907"
    assert (
        heldout["worst_case_witness"]["left_hypothesis"]
        == "unit_material_shift"
    )
    assert (
        heldout["worst_case_witness"]["right_hypothesis"]
        == "unit_material_shift+omitted_split_boundary_leakage"
    )


def test_open_set_controls_are_scored_without_entering_calibration(
    small_report: dict,
) -> None:
    base = small_report["scenario_results"][0]
    assert base["preferred"]["unknown_control_support"] > 0
    assert 0 <= base["preferred"]["unknown_rejection_rate"] <= 1
    assert base["candidate_library_independent_of_injected_truth"] is True
    assert (
        base["certificate"]["open_set_calibration"][
            "unknown_controls_used_for_calibration"
        ]
        is False
    )


def test_robustness_grid_covers_all_required_axes() -> None:
    config = ObservabilityBenchmarkConfig(
        development_family_seeds=(101, 211),
        evaluation_family_seeds=(509,),
        normalized_frequencies=(0.82, 0.90, 1.00, 1.10, 1.18),
        samples_per_hypothesis=1,
        compiler_candidate_limit=6,
        random_baseline_repetitions=1,
        noise_sweep=(1.0, 2.0),
        fault_magnitude_sweep=(0.5, 1.0),
        discretization_sweep=(1.0, 2.0),
        simultaneous_fault_sweep=(1, 2),
        probe_budget_sweep=(6.0, 12.0),
    )
    report = run_observability_benchmark(config)
    assert set(report["robustness_grids"]) == {
        "noise_scale",
        "fault_magnitude",
        "discretization_scale",
        "simultaneous_fault_count",
        "probe_budget",
    }
    assert any(
        result["scenario"]["simultaneous_fault_count"] == 2
        and result["preferred"]["simultaneous_support"] > 0
        for result in report["scenario_results"]
    )
    for rows in report["robustness_grids"].values():
        assert len(rows) == 2
        assert all("selected_probe_cost" in row for row in rows)
    base = next(
        result
        for result in report["scenario_results"]
        if result["scenario"]["scenario_id"] == "base"
    )
    for result in report["scenario_results"]:
        assert (
            result["frozen_template_library_sha256"]
            == base["frozen_template_library_sha256"]
        )
        assert result["common_random_numbers_across_robustness_conditions"] is True
        if result["scenario"]["sweep_axis"] != "probe_budget":
            assert (
                result["preferred"]["selected_probe_ids"]
                == base["preferred"]["selected_probe_ids"]
            )
        assert (
            result["certificate_applicability"][
                "multi_fault_localization_certified"
            ]
            is False
        )
