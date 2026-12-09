from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from scientific_compiler import observability_certified as observability
from scientific_compiler.observability_certified import (
    ObservabilityCertificationError,
    PhysicalProbe,
    build_observation_evidence,
    classify_observation,
    compile_observability_certificate,
    replay_observation_classification,
    replay_observability_report,
    sha256_json,
)


EVALUATOR_KEY_ID = "independent-evaluator"
EVALUATOR_KEY = b"observability-evaluator-key" * 2
TRUSTED_EVALUATOR_KEYS = {EVALUATOR_KEY_ID: EVALUATOR_KEY}
ARTIFACT_SHA256 = "a" * 64


def _compile(
    probes,
    reference,
    faults,
    *,
    pairwise=1.0,
    sparse=1.0,
    maximum_fault_sparsity=1,
    maximum_total_cost=None,
    exact_probe_limit=14,
    sparse_subset_limit=50_000,
):
    return compile_observability_certificate(
        probes,
        reference,
        faults,
        minimum_pairwise_separation=pairwise,
        minimum_sparse_singular_value=sparse,
        maximum_fault_sparsity=maximum_fault_sparsity,
        maximum_total_cost=maximum_total_cost,
        exact_probe_limit=exact_probe_limit,
        sparse_subset_limit=sparse_subset_limit,
        evaluator_key_id=EVALUATOR_KEY_ID,
        evaluator_signing_key=EVALUATOR_KEY,
    )


def _phase_problem():
    shifted = np.exp(-0.5j)
    probes = [
        PhysicalProbe("magnitude", 1.0, 0.01),
        PhysicalProbe("complex_phase", 2.0, 0.01),
    ]
    reference = {"magnitude": 1.0, "complex_phase": 1.0 + 0.0j}
    faults = {
        "reference_plane_shift": {
            "magnitude": abs(shifted),
            "complex_phase": shifted,
        }
    }
    return probes, reference, faults


def _cost_problem():
    probes = [
        PhysicalProbe("expensive_vector", 3.0, np.eye(2)),
        PhysicalProbe("cheap_common", 1.0, 1.0),
        PhysicalProbe("cheap_split", 1.0, 1.0),
    ]
    reference = {
        "expensive_vector": [0.0, 0.0],
        "cheap_common": 0.0,
        "cheap_split": 0.0,
    }
    faults = {
        "fault_a": {
            "expensive_vector": [1.0, 0.0],
            "cheap_common": 1.0,
            "cheap_split": 0.0,
        },
        "fault_b": {
            "expensive_vector": [0.0, 1.0],
            "cheap_common": 1.0,
            "cheap_split": 1.0,
        },
    }
    return probes, reference, faults


def test_reference_plane_shift_is_invisible_to_magnitude_only_probe():
    shifted = np.exp(-0.7j)
    report = _compile(
        [PhysicalProbe("magnitude_only", 1.0, 0.01)],
        {"magnitude_only": 1.0},
        {"reference_plane_shift": {"magnitude_only": abs(shifted)}},
    )

    assert report["terminal"] == "unobservable"
    collision = report["unobservable_certificate"]["collision"]
    assert collision["left_hypothesis_id"] == "clean"
    assert collision["right_hypothesis_id"] == "reference_plane_shift"
    assert collision["achieved_separation"] == pytest.approx(0.0, abs=1e-12)
    assert report["metrics"]["minimum_pairwise_separation"] == pytest.approx(0.0)
    assert replay_observability_report(
        report, trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS
    )["valid"]


def test_complex_phase_probe_recovers_reference_plane_fault():
    probes, reference, faults = _phase_problem()
    report = _compile(probes, reference, faults)

    assert report["terminal"] == "certified"
    assert report["selection"]["selected_probe_ids"] == ["complex_phase"]
    assert report["selection"]["total_cost"] == pytest.approx(2.0)
    assert report["claims"]["minimum_cost_proven"] is True
    assert report["metrics"]["certified_threshold_margin"] > 0.0


def test_port_swap_symmetry_requires_a_labeled_asymmetric_probe():
    aggregate_only = _compile(
        [PhysicalProbe("aggregate_power", 1.0, 0.01)],
        {"aggregate_power": 1.0},
        {"port_swap": {"aggregate_power": 1.0}},
    )
    assert aggregate_only["terminal"] == "unobservable"

    report = _compile(
        [
            PhysicalProbe("aggregate_power", 1.0, 0.01),
            PhysicalProbe("labeled_s_parameters", 2.0, np.eye(2) * 0.01),
        ],
        {
            "aggregate_power": 1.0,
            "labeled_s_parameters": [0.1, 0.9],
        },
        {
            "port_swap": {
                "aggregate_power": 1.0,
                "labeled_s_parameters": [0.9, 0.1],
            }
        },
    )
    assert report["terminal"] == "certified"
    assert report["selection"]["selected_probe_ids"] == ["labeled_s_parameters"]


def test_noise_whitening_controls_detectability_threshold():
    reference = {"field_sample": 0.0}
    faults = {"small_material_shift": {"field_sample": 0.1}}
    noisy = _compile(
        [PhysicalProbe("field_sample", 1.0, 1.0)],
        reference,
        faults,
        pairwise=0.5,
        sparse=0.5,
    )
    precise = _compile(
        [PhysicalProbe("field_sample", 1.0, 1e-4)],
        reference,
        faults,
        pairwise=0.5,
        sparse=0.5,
    )

    assert noisy["terminal"] == "unobservable"
    assert noisy["metrics"]["minimum_pairwise_separation"] == pytest.approx(0.1)
    assert precise["terminal"] == "certified"
    assert precise["metrics"]["minimum_pairwise_separation"] == pytest.approx(10.0)


def test_correlated_complex_covariance_is_whitened_exactly():
    covariance = np.asarray([[2.0, 0.3 + 0.2j], [0.3 - 0.2j, 1.0]], dtype=np.complex128)
    delta = np.asarray([1.0 + 1.0j, 0.5 - 0.2j], dtype=np.complex128)
    expected = math.sqrt(
        float(np.real(delta.conj().T @ np.linalg.inv(covariance) @ delta))
    )
    report = _compile(
        [PhysicalProbe("correlated_receiver", 1.0, covariance)],
        {"correlated_receiver": [0.0, 0.0]},
        {"complex_fault": {"correlated_receiver": delta}},
        pairwise=expected * 0.9,
        sparse=expected * 0.9,
    )

    assert report["terminal"] == "certified"
    assert report["metrics"]["minimum_pairwise_separation"] == pytest.approx(
        expected, rel=1e-12
    )


def test_sparse_multi_fault_alias_emits_replayable_nullspace():
    report = _compile(
        [PhysicalProbe("two_component_field", 1.0, np.eye(2))],
        {"two_component_field": [0.0, 0.0]},
        {
            "fault_x": {"two_component_field": [1.0, 0.0]},
            "fault_y": {"two_component_field": [0.0, 1.0]},
            "fault_xy": {"two_component_field": [1.0, 1.0]},
        },
        pairwise=0.5,
        sparse=0.1,
        maximum_fault_sparsity=3,
    )

    assert report["metrics"]["pairwise_certification"]["threshold_met"] is True
    assert report["terminal"] == "unobservable"
    assert report["unobservable_certificate"]["collision"] is None
    nullspace = report["unobservable_certificate"]["sparse_nullspace"]
    assert set(nullspace["fault_subset"]) == {"fault_x", "fault_y", "fault_xy"}
    assert nullspace["achieved_restricted_singular_value"] == pytest.approx(
        0.0, abs=1e-12
    )
    assert nullspace["replayed_residual_norm"] == pytest.approx(0.0, abs=1e-12)
    assert replay_observability_report(
        report, trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS
    )["valid"]


def test_two_k_difference_certificate_rejects_k_sparse_hypothesis_collision():
    # Every one- and two-column submatrix is full rank, so the old k-support
    # test incorrectly certified k=2.  But two valid 2-sparse hypotheses
    # collide: f_x + f_y == f_xy (the latter is also <=2-sparse).
    report = _compile(
        [PhysicalProbe("two_component_field", 1.0, np.eye(2))],
        {"two_component_field": [0.0, 0.0]},
        {
            "fault_x": {"two_component_field": [1.0, 0.0]},
            "fault_y": {"two_component_field": [0.0, 1.0]},
            "fault_xy": {"two_component_field": [1.0, 1.0]},
        },
        pairwise=0.5,
        sparse=0.1,
        maximum_fault_sparsity=2,
    )

    sparse = report["metrics"]["sparse_certification"]
    assert report["terminal"] == "unobservable"
    assert report["metrics"]["pairwise_certification"]["threshold_met"] is True
    assert sparse["maximum_fault_sparsity"] == 2
    assert sparse["difference_support_limit"] == 3
    assert sparse["restricted_singular_value"] == pytest.approx(0.0, abs=1e-12)
    assert set(sparse["worst_fault_subset"]) == {
        "fault_x",
        "fault_y",
        "fault_xy",
    }
    assert report["claims"]["sparse_multi_fault_injectivity_certified"] is False
    assert report["claims"]["multi_fault_localization_implemented"] is False


def test_exact_selection_finds_cheaper_probe_combination():
    probes, reference, faults = _cost_problem()
    report = _compile(
        probes,
        reference,
        faults,
        pairwise=0.5,
        sparse=0.6,
        maximum_fault_sparsity=2,
    )

    assert report["terminal"] == "certified"
    assert report["selection"]["algorithm"] == "exact_minimum_cost_enumeration"
    assert report["selection"]["selected_probe_ids"] == [
        "cheap_common",
        "cheap_split",
    ]
    assert report["selection"]["total_cost"] == pytest.approx(2.0)


def test_exact_budget_failure_is_a_proven_observability_limit():
    probes, reference, faults = _cost_problem()
    report = _compile(
        probes,
        reference,
        faults,
        pairwise=0.5,
        sparse=0.6,
        maximum_fault_sparsity=2,
        maximum_total_cost=1.5,
    )

    assert report["terminal"] == "insufficient_observability"
    assert report["selection"]["total_cost"] == pytest.approx(2.0)
    assert report["claims"]["budget_infeasibility_proven"] is True
    assert report["claims"]["observability_certified"] is False
    assert report["limitation"]["minimum_certified_cost"] == pytest.approx(2.0)


def test_above_exact_cap_over_budget_result_fails_closed():
    probes, reference, faults = _cost_problem()
    first = _compile(
        probes,
        reference,
        faults,
        pairwise=0.5,
        sparse=0.6,
        maximum_fault_sparsity=2,
        maximum_total_cost=2.5,
        exact_probe_limit=1,
    )
    second = _compile(
        probes,
        reference,
        faults,
        pairwise=0.5,
        sparse=0.6,
        maximum_fault_sparsity=2,
        maximum_total_cost=2.5,
        exact_probe_limit=1,
    )

    assert first == second
    assert first["selection"]["algorithm"] == "deterministic_greedy_bottleneck_gain"
    assert first["selection"]["selected_probe_ids"] == ["expensive_vector"]
    assert first["terminal"] == "insufficient_evidence"
    assert first["claims"]["budget_infeasibility_proven"] is False
    assert (
        first["limitation"]["reason"] == "approximate_observable_design_exceeds_budget"
    )


def test_fault_observation_is_classified_and_semantically_replayed():
    probes, reference, faults = _phase_problem()
    report = _compile(probes, reference, faults)
    selected = report["selection"]["selected_probe_ids"]
    observed = {
        probe_id: faults["reference_plane_shift"][probe_id] for probe_id in selected
    }
    evidence = build_observation_evidence(
        report,
        observed,
        evaluator_key_id=EVALUATOR_KEY_ID,
        evaluator_signing_key=EVALUATOR_KEY,
        solver="openEMS",
        solver_version="0.0-test",
        artifact_sha256=ARTIFACT_SHA256,
    )
    classification = classify_observation(
        report,
        evidence,
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
        maximum_whitened_residual=0.1,
        minimum_runner_up_margin=1.0,
    )

    assert evidence["selected_probe_ids"] == selected
    assert classification["terminal"] == "classified"
    assert classification["classified_hypothesis_id"] == "reference_plane_shift"
    replay = replay_observation_classification(
        classification,
        report,
        evidence,
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )
    assert replay["valid"] is True


@pytest.mark.parametrize(
    ("fraction", "maximum_residual", "minimum_margin", "terminal", "hypothesis"),
    [
        (0.0, 0.1, 1.0, "classified", "clean"),
        (0.5, 3.0, 1.0, "ambiguous", None),
        (4.0, 0.1, 1.0, "out_of_library", None),
    ],
)
def test_classification_has_clean_ambiguity_and_open_set_gates(
    fraction, maximum_residual, minimum_margin, terminal, hypothesis
):
    probes, reference, faults = _phase_problem()
    report = _compile(probes, reference, faults)
    clean = complex(reference["complex_phase"])
    fault = complex(faults["reference_plane_shift"]["complex_phase"])
    observed = clean + fraction * (fault - clean)
    evidence = build_observation_evidence(
        report,
        {"complex_phase": observed},
        evaluator_key_id=EVALUATOR_KEY_ID,
        evaluator_signing_key=EVALUATOR_KEY,
        solver="openEMS",
        solver_version="0.0-test",
        artifact_sha256=ARTIFACT_SHA256,
    )
    classification = classify_observation(
        report,
        evidence,
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
        maximum_whitened_residual=maximum_residual,
        minimum_runner_up_margin=minimum_margin,
    )

    assert classification["terminal"] == terminal
    assert classification["classified_hypothesis_id"] == hypothesis


def test_observation_evidence_cannot_be_reused_for_a_different_design():
    probes, reference, faults = _phase_problem()
    report = _compile(probes, reference, faults)
    evidence = build_observation_evidence(
        report,
        {"complex_phase": faults["reference_plane_shift"]["complex_phase"]},
        evaluator_key_id=EVALUATOR_KEY_ID,
        evaluator_signing_key=EVALUATOR_KEY,
        solver="openEMS",
        solver_version="0.0-test",
        artifact_sha256=ARTIFACT_SHA256,
    )
    changed_probes = [
        PhysicalProbe("magnitude", 1.0, 0.01),
        PhysicalProbe("complex_phase", 2.0, 0.02),
    ]
    changed_report = _compile(changed_probes, reference, faults)

    with pytest.raises(ObservabilityCertificationError, match="different report"):
        classify_observation(
            changed_report,
            evidence,
            trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
            maximum_whitened_residual=0.1,
            minimum_runner_up_margin=1.0,
        )


def test_vector_probe_dimension_is_bound_in_builder_and_classifier():
    report = _compile(
        [PhysicalProbe("four_family_vector", 1.0, np.eye(4))],
        {"four_family_vector": [0.0, 0.0, 0.0, 0.0]},
        {"fault": {"four_family_vector": [1.0, 0.0, 0.0, 0.0]}},
        pairwise=0.5,
        sparse=0.5,
    )
    with pytest.raises(ObservabilityCertificationError, match="contain 4 values"):
        build_observation_evidence(
            report,
            {"four_family_vector": 1.0},
            evaluator_key_id=EVALUATOR_KEY_ID,
            evaluator_signing_key=EVALUATOR_KEY,
            solver="openEMS",
            solver_version="0.0-test",
            artifact_sha256=ARTIFACT_SHA256,
        )

    valid = build_observation_evidence(
        report,
        {"four_family_vector": [1.0, 0.0, 0.0, 0.0]},
        evaluator_key_id=EVALUATOR_KEY_ID,
        evaluator_signing_key=EVALUATOR_KEY,
        solver="openEMS",
        solver_version="0.0-test",
        artifact_sha256=ARTIFACT_SHA256,
    )
    body = {
        key: value
        for key, value in valid.items()
        if key not in {"evaluator_attestation", "evidence_sha256"}
    }
    body["responses"][0]["response"] = [[1.0, 0.0]]
    attestation = observability._make_attestation(
        body,
        schema=observability.OBSERVATION_ATTESTATION_SCHEMA,
        evaluator_key_id=EVALUATOR_KEY_ID,
        evaluator_signing_key=EVALUATOR_KEY,
    )
    semantic = {**body, "evaluator_attestation": attestation}
    signed_wrong_dimension = {
        **semantic,
        "evidence_sha256": sha256_json(semantic),
    }
    with pytest.raises(ObservabilityCertificationError, match="4 complex pairs"):
        classify_observation(
            report,
            signed_wrong_dimension,
            trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
            maximum_whitened_residual=0.1,
            minimum_runner_up_margin=0.1,
        )


def test_report_and_native_evidence_tampering_are_rejected():
    probes, reference, faults = _phase_problem()
    report = _compile(probes, reference, faults)
    tampered_report = copy.deepcopy(report)
    tampered_report["terminal"] = "unobservable"
    tampered_report["report_sha256"] = sha256_json(
        {key: value for key, value in tampered_report.items() if key != "report_sha256"}
    )
    with pytest.raises(ObservabilityCertificationError, match="attestation"):
        replay_observability_report(
            tampered_report, trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS
        )

    observed = {"complex_phase": faults["reference_plane_shift"]["complex_phase"]}
    evidence = build_observation_evidence(
        report,
        observed,
        evaluator_key_id=EVALUATOR_KEY_ID,
        evaluator_signing_key=EVALUATOR_KEY,
        solver="openEMS",
        solver_version="0.0-test",
        artifact_sha256=ARTIFACT_SHA256,
    )
    tampered_evidence = copy.deepcopy(evidence)
    tampered_evidence["responses"][0]["response"][0][0] += 0.25
    tampered_evidence["evidence_sha256"] = sha256_json(
        {
            key: value
            for key, value in tampered_evidence.items()
            if key != "evidence_sha256"
        }
    )
    with pytest.raises(ObservabilityCertificationError, match="attestation"):
        classify_observation(
            report,
            tampered_evidence,
            trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
            maximum_whitened_residual=0.1,
            minimum_runner_up_margin=1.0,
        )


def test_sparse_enumeration_limit_refuses_a_false_certificate():
    report = _compile(
        [PhysicalProbe("field", 1.0, 1.0)],
        {"field": 0.0},
        {
            "f1": {"field": 1.0},
            "f2": {"field": 2.0},
            "f3": {"field": 3.0},
            "f4": {"field": 4.0},
        },
        pairwise=0.5,
        sparse=0.1,
        maximum_fault_sparsity=3,
        sparse_subset_limit=2,
    )

    assert report["terminal"] == "insufficient_evidence"
    assert report["metrics"]["minimum_restricted_singular_value"] is None
    assert report["limitation"]["required_subset_count"] == 15
    assert report["claims"]["observability_certified"] is False


def test_non_hermitian_uncertainty_is_rejected():
    with pytest.raises(ObservabilityCertificationError, match="Hermitian"):
        _compile(
            [
                PhysicalProbe(
                    "bad_covariance",
                    1.0,
                    np.asarray([[1.0, 0.5j], [0.5j, 1.0]]),
                )
            ],
            {"bad_covariance": [0.0, 0.0]},
            {"fault": {"bad_covariance": [1.0, 0.0]}},
        )
