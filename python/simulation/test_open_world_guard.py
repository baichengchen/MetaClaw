from __future__ import annotations

import copy
import inspect
import math

import numpy as np
import pytest

from scientific_compiler import open_world_guard as guard
from scientific_compiler.open_world_guard import (
    ClassificationPolicy,
    JointNoiseModel,
    NumericalResolutionPolicy,
    OpenWorldGuardError,
    OpenWorldProbe,
    UnknownParameterModel,
    build_open_world_evidence,
    classify_open_world_observation,
    compile_open_world_guard,
    replay_open_world_classification,
    replay_open_world_guard,
    sha256_json,
)


KEY_ID = "independent-evaluator"
KEY = b"open-world-independent-evaluator-key"
TRUSTED = {KEY_ID: KEY}
ARTIFACT = "f" * 64
SOURCE = "d" * 64
OPERATOR = "e" * 64


def _policy(**overrides):
    values = {
        "maximum_known_residual": 0.15,
        "minimum_runner_up_margin": 0.2,
        "maximum_invariant_residual": 0.15,
        "maximum_declared_scope_residual": 0.05,
        "minimum_known_separation": 0.5,
        "exact_tie_tolerance": 1e-10,
        "minimum_unknown_parameter_norm": 0.1,
        "policy_artifact_sha256": "c" * 64,
    }
    values.update(overrides)
    return ClassificationPolicy(**values)


def _parameter(parameter_id, *, radius=1.0, remainder=0.0, units="mm"):
    digest_character = str((sum(ord(item) for item in parameter_id) % 9) + 1)
    return UnknownParameterModel(
        parameter_id,
        "absolute_parameter_delta",
        units,
        "real",
        radius,
        remainder,
        digest_character * 64,
    )


def _compile(
    probes,
    known,
    unknown,
    *,
    parameters=None,
    covariance=None,
    known_invariants=None,
    unknown_invariants=None,
    policy=None,
    resolution=None,
    minimum_sensitivity=0.5,
    maximum_total_cost=None,
    exact_probe_limit=14,
    calibration_hash="b" * 64,
    source_hash=SOURCE,
    operator_hash=OPERATOR,
):
    dimensions = sum(
        item.measurement_dimension + item.invariant_dimension for item in probes
    )
    if covariance is None:
        covariance = np.eye(dimensions)
    if parameters is None:
        parameters = [_parameter(item) for item in sorted(unknown)]
    return compile_open_world_guard(
        probes,
        known,
        unknown,
        unknown_parameter_models=parameters,
        joint_noise_model=JointNoiseModel(
            covariance, calibration_hash, "heldout_sample_covariance", 256
        ),
        classification_policy=policy or _policy(),
        numerical_resolution=resolution
        or NumericalResolutionPolicy(1e-10, 1e-10),
        known_invariant_residuals=known_invariants,
        declared_unknown_invariant_basis=unknown_invariants,
        minimum_unknown_sensitivity=minimum_sensitivity,
        maximum_total_cost=maximum_total_cost,
        exact_probe_limit=exact_probe_limit,
        source_model_sha256=source_hash,
        operator_bundle_sha256=operator_hash,
        evaluator_key_id=KEY_ID,
        evaluator_signing_key=KEY,
    )


def _evidence(report, responses, *, invariants=None):
    selected = report["selection"]["selected_probe_ids"]
    return build_open_world_evidence(
        report,
        {item: responses[item] for item in selected},
        observed_invariant_residuals=None
        if invariants is None
        else {item: invariants[item] for item in selected if item in invariants},
        evaluator_key_id=KEY_ID,
        evaluator_signing_key=KEY,
        solver="openEMS",
        solver_version="0.37-test",
        artifact_sha256=ARTIFACT,
    )


def _base_problem(*, remainder=0.0):
    probes = [OpenWorldProbe("joint", 1.0, 3, 1)]
    known = {
        "clean": {"joint": [0.0, 0.0, 0.0]},
        "known_fault": {"joint": [2.0, 0.0, 0.0]},
    }
    unknown = {
        "geometry_shift": {"joint": [0.0, 1.0, 0.0]},
        "invariant_break": {"joint": [0.0, 0.0, 0.0]},
    }
    unknown_invariants = {
        "geometry_shift": {"joint": 0.0},
        "invariant_break": {"joint": 1.0},
    }
    report = _compile(
        probes,
        known,
        unknown,
        parameters=[
            _parameter("geometry_shift", remainder=remainder),
            _parameter("invariant_break", remainder=remainder),
        ],
        unknown_invariants=unknown_invariants,
    )
    return report


def test_declared_unknown_is_detected_and_semantically_replayed():
    report = _base_problem()
    evidence = _evidence(
        report, {"joint": [0.0, 0.6, 0.0]}, invariants={"joint": 0.0}
    )
    decision = classify_open_world_observation(
        report, evidence, trusted_evaluator_keys=TRUSTED
    )

    assert report["terminal"] == "certified"
    assert decision["terminal"] == "unknown_detected"
    assert decision["metrics"]["best_union_base_hypothesis_id"] == "clean"
    assert decision["metrics"]["best_union_normalized_parameter_norm"] == pytest.approx(
        0.6
    )
    assert replay_open_world_guard(report, trusted_evaluator_keys=TRUSTED)["valid"]
    assert replay_open_world_classification(
        decision, report, evidence, trusted_evaluator_keys=TRUSTED
    )["valid"]


def test_full_joint_invariant_channel_detects_primary_response_mimic():
    report = _base_problem()
    evidence = _evidence(
        report, {"joint": [0.0, 0.0, 0.0]}, invariants={"joint": 0.7}
    )
    decision = classify_open_world_observation(
        report, evidence, trusted_evaluator_keys=TRUSTED
    )

    assert decision["terminal"] == "unknown_detected"
    assert decision["metrics"]["invariant_residual_to_nearest_known"] == pytest.approx(
        0.7
    )


def test_known_localization_and_clean_false_positive_control_are_retained():
    report = _base_problem()
    fault = _evidence(
        report, {"joint": [2.0, 0.0, 0.0]}, invariants={"joint": 0.0}
    )
    clean = _evidence(
        report, {"joint": [0.02, -0.01, 0.0]}, invariants={"joint": 0.01}
    )

    fault_decision = classify_open_world_observation(
        report, fault, trusted_evaluator_keys=TRUSTED
    )
    clean_decision = classify_open_world_observation(
        report, clean, trusted_evaluator_keys=TRUSTED
    )
    assert fault_decision["terminal"] == "known"
    assert fault_decision["classified_hypothesis_id"] == "known_fault"
    assert clean_decision["terminal"] == "clean"
    assert clean_decision["classified_hypothesis_id"] == "clean"


def test_selected_design_cannot_introduce_full_library_absent_confound():
    # p1 alone makes U == known_fault-clean.  p2 breaks that confound.  The old
    # selector chose p1 because it checked confounds only on the full library.
    probes = [OpenWorldProbe("p1", 1.0, 1), OpenWorldProbe("p2", 2.0, 1)]
    known = {
        "clean": {"p1": 0.0, "p2": 0.0},
        "known_fault": {"p1": 1.0, "p2": 0.0},
    }
    unknown = {"unknown": {"p1": 1.0, "p2": 1.0}}
    report = _compile(probes, known, unknown)

    assert report["terminal"] == "certified"
    assert report["selection"]["selected_probe_ids"] == ["p1", "p2"]
    safety = report["selection"]["safety"]
    assert safety["safe"] is True
    assert safety["no_new_unknown_known_confounds"] is True
    assert report["observability"]["selected_unknown_known_confounds"] == []


def test_greedy_selection_also_preserves_alias_and_confound_safety():
    probes = [OpenWorldProbe("p1", 1.0, 1), OpenWorldProbe("p2", 2.0, 1)]
    known = {
        "clean": {"p1": 0.0, "p2": 0.0},
        "known_fault": {"p1": 1.0, "p2": 0.0},
    }
    unknown = {"unknown": {"p1": 1.0, "p2": 1.0}}
    report = _compile(probes, known, unknown, exact_probe_limit=0)

    assert report["selection"]["algorithm"] == (
        "deterministic_safe_rank_sensitivity_greedy"
    )
    assert report["selection"]["selected_probe_ids"] == ["p1", "p2"]
    assert report["selection"]["safety"]["safe"] is True
    assert report["selection"]["minimum_cost_proven"] is False


def test_inherent_known_alias_cannot_be_returned_as_a_known_label():
    report = _compile(
        [OpenWorldProbe("p", 1.0, 2)],
        {"clean": {"p": [0.0, 0.0]}, "weak_fault": {"p": [0.3, 0.0]}},
        {"unknown": {"p": [0.0, 1.0]}},
    )
    evidence = _evidence(report, {"p": [0.0, 0.0]})
    decision = classify_open_world_observation(
        report, evidence, trusted_evaluator_keys=TRUSTED
    )

    assert report["terminal"] == "partially_observable"
    assert report["observability"]["selected_known_aliases"]
    assert decision["terminal"] == "ambiguous"
    assert decision["reason"] == (
        "nearest_known_hypothesis_is_below_preregistered_separation"
    )


def test_clean_is_not_returned_when_unknown_nullspace_can_mimic_clean():
    probes = [OpenWorldProbe("p", 1.0, 2)]
    known = {
        "clean": {"p": [0.0, 0.0]},
        "known_fault": {"p": [2.0, 0.0]},
    }
    unknown = {
        "u1": {"p": [0.0, 1.0]},
        "u2": {"p": [0.0, 1.0]},
    }
    report = _compile(probes, known, unknown)
    evidence = _evidence(report, {"p": [0.0, 0.0]})
    decision = classify_open_world_observation(
        report, evidence, trusted_evaluator_keys=TRUSTED
    )

    assert report["terminal"] == "partially_observable"
    assert any(
        item["target_hypothesis_id"] == "clean"
        and item["base_hypothesis_id"] == "clean"
        for item in report["observability"]["selected_unknown_known_confounds"]
    )
    assert decision["terminal"] == "outside_certified_scope"
    assert decision["reason"] == (
        "nearest_known_hypothesis_is_confounded_by_declared_unknown"
    )


def test_observable_unknown_component_survives_unrelated_nullspace_abstention():
    report = _compile(
        [OpenWorldProbe("p", 1.0, 3)],
        {"clean": {"p": [0.0, 0.0, 0.0]}},
        {
            "cancel_a": {"p": [0.0, 1.0, 0.0]},
            "cancel_b": {"p": [0.0, 1.0, 0.0]},
            "visible": {"p": [0.0, 0.0, 1.0]},
        },
    )
    evidence = _evidence(report, {"p": [0.0, 0.0, 0.6]})
    decision = classify_open_world_observation(
        report, evidence, trusted_evaluator_keys=TRUSTED
    )

    assert report["terminal"] == "partially_observable"
    assert decision["terminal"] == "unknown_detected"


def test_exact_tie_always_abstains_even_when_margin_policy_is_zero():
    report = _compile(
        [OpenWorldProbe("p", 1.0, 1)],
        {"clean": {"p": 0.0}, "known_fault": {"p": 2.0}},
        {"unknown": {"p": 1.0}},
        policy=_policy(minimum_runner_up_margin=0.0),
    )
    evidence = _evidence(report, {"p": 1.0})
    decision = classify_open_world_observation(
        report, evidence, trusted_evaluator_keys=TRUSTED
    )

    assert decision["terminal"] == "ambiguous"
    assert decision["reason"] == (
        "exact_or_numerically_unresolved_known_hypothesis_tie"
    )


def test_insufficient_design_refuses_clean_before_any_known_classification():
    report = _compile(
        [OpenWorldProbe("p", 1.0, 2)],
        {"clean": {"p": [0.0, 0.0]}},
        {"unknown": {"p": [0.0, 1.0]}},
        maximum_total_cost=0.5,
    )
    evidence = _evidence(report, {"p": [0.0, 0.0]})
    decision = classify_open_world_observation(
        report, evidence, trusted_evaluator_keys=TRUSTED
    )

    assert report["terminal"] == "insufficient_evidence"
    assert decision["terminal"] == "outside_certified_scope"
    assert decision["reason"] == (
        "selected_design_lacks_a_valid_open_world_certificate"
    )


def test_scope_gate_precedes_large_known_residual_gate():
    report = _compile(
        [OpenWorldProbe("p", 1.0, 2)],
        {"clean": {"p": [0.0, 0.0]}},
        {"unknown": {"p": [0.0, 1.0]}},
        policy=_policy(
            maximum_known_residual=0.5,
            maximum_declared_scope_residual=0.05,
        ),
    )
    evidence = _evidence(report, {"p": [0.2, 0.0]})
    decision = classify_open_world_observation(
        report, evidence, trusted_evaluator_keys=TRUSTED
    )

    assert decision["metrics"]["nearest_known_residual"] == pytest.approx(0.2)
    assert decision["terminal"] == "outside_certified_scope"
    assert decision["reason"] == (
        "observation_outside_bounded_union_of_affine_models"
    )


def test_scope_is_union_of_affine_neighborhoods_not_known_affine_hull():
    # [1, 0] is in the affine hull of clean=[0,0] and fault=[2,0], which the
    # old implementation incorrectly treated as declared unknown scope.  It is
    # outside both signed tangent neighborhoods because U points along y.
    report = _compile(
        [OpenWorldProbe("p", 1.0, 2)],
        {"clean": {"p": [0.0, 0.0]}, "known_fault": {"p": [2.0, 0.0]}},
        {"unknown": {"p": [0.0, 1.0]}},
        policy=_policy(maximum_known_residual=2.0),
    )
    evidence = _evidence(report, {"p": [1.0, 0.0]})
    decision = classify_open_world_observation(
        report, evidence, trusted_evaluator_keys=TRUSTED
    )

    assert decision["terminal"] == "outside_certified_scope"
    assert decision["metrics"]["best_union_scope_residual"] == pytest.approx(1.0)


def test_parameter_radius_is_enforced_by_union_scope_fit():
    report = _compile(
        [OpenWorldProbe("p", 1.0, 1)],
        {"clean": {"p": 0.0}},
        {"unknown": {"p": 1.0}},
        parameters=[_parameter("unknown", radius=0.5)],
    )
    evidence = _evidence(report, {"p": 1.0})
    decision = classify_open_world_observation(
        report, evidence, trusted_evaluator_keys=TRUSTED
    )

    assert decision["terminal"] == "outside_certified_scope"
    assert decision["metrics"]["best_union_scope_residual"] == pytest.approx(0.5)
    assert decision["metrics"]["best_union_normalized_parameter_norm"] == pytest.approx(
        1.0
    )


def test_classification_policy_is_preregistered_and_has_no_runtime_thresholds():
    signature = inspect.signature(classify_open_world_observation)
    assert set(signature.parameters) == {
        "report",
        "evidence",
        "trusted_evaluator_keys",
    }
    report = _base_problem()
    evidence = _evidence(
        report, {"joint": [0.0, 0.5, 0.0]}, invariants={"joint": 0.0}
    )
    with pytest.raises(TypeError, match="unexpected keyword"):
        classify_open_world_observation(
            report,
            evidence,
            trusted_evaluator_keys=TRUSTED,
            maximum_known_residual=999.0,
        )
    assert report["claims"]["classification_policy_preregistered_and_signed"]
    assert report["problem"]["scientific_provenance"][
        "risk_policy_sha256"
    ] == sha256_json(report["problem"]["classification_policy"])


def test_joint_correlated_covariance_controls_sensitivity_exactly():
    covariance = np.asarray(
        [[2.0, 0.3 + 0.2j], [0.3 - 0.2j, 1.0]], dtype=np.complex128
    )
    tangent = np.asarray([0.4 + 0.3j, 1.0 - 0.2j])
    expected = math.sqrt(
        float(np.real(tangent.conj().T @ np.linalg.inv(covariance) @ tangent))
    )
    report = _compile(
        [OpenWorldProbe("p1", 1.0, 1), OpenWorldProbe("p2", 1.0, 1)],
        {"clean": {"p1": 0.0, "p2": 0.0}},
        {"unknown": {"p1": tangent[0], "p2": tangent[1]}},
        covariance=covariance,
        minimum_sensitivity=expected * 0.99,
    )

    assert report["terminal"] == "certified"
    assert report["observability"][
        "full_library_minimum_observable_sensitivity"
    ] == pytest.approx(expected, rel=1e-12)
    assert report["claims"]["joint_cross_probe_covariance_used"] is True


def test_sensitivity_uses_radius_normalized_dimensionless_coordinates():
    unit_radius = _compile(
        [OpenWorldProbe("p", 1.0, 1)],
        {"clean": {"p": 0.0}},
        {"unknown": {"p": 2.0}},
        parameters=[_parameter("unknown", radius=1.0)],
        minimum_sensitivity=1.0,
    )
    quarter_radius = _compile(
        [OpenWorldProbe("p", 1.0, 1)],
        {"clean": {"p": 0.0}},
        {"unknown": {"p": 2.0}},
        parameters=[_parameter("unknown", radius=0.25)],
        minimum_sensitivity=0.4,
    )

    assert unit_radius["observability"][
        "full_library_minimum_observable_sensitivity"
    ] == pytest.approx(2.0)
    assert quarter_radius["observability"][
        "full_library_minimum_observable_sensitivity"
    ] == pytest.approx(0.5)
    assert quarter_radius["claims"][
        "sensitivity_uses_dimensionless_radius_normalized_parameters"
    ] is True


def test_remainder_bound_changes_detection_to_ambiguity():
    zero = _compile(
        [OpenWorldProbe("p", 1.0, 1)],
        {"clean": {"p": 0.0}},
        {"unknown": {"p": 0.2}},
        parameters=[_parameter("unknown", remainder=0.0)],
        minimum_sensitivity=0.1,
    )
    bounded = _compile(
        [OpenWorldProbe("p", 1.0, 1)],
        {"clean": {"p": 0.0}},
        {"unknown": {"p": 0.2}},
        parameters=[_parameter("unknown", remainder=0.15)],
        minimum_sensitivity=0.1,
    )
    zero_decision = classify_open_world_observation(
        zero,
        _evidence(zero, {"p": 0.2}),
        trusted_evaluator_keys=TRUSTED,
    )
    bounded_decision = classify_open_world_observation(
        bounded,
        _evidence(bounded, {"p": 0.2}),
        trusted_evaluator_keys=TRUSTED,
    )

    assert zero_decision["terminal"] == "unknown_detected"
    assert bounded_decision["terminal"] == "ambiguous"
    assert bounded_decision["reason"] == (
        "unknown_response_not_separated_after_remainder_bound"
    )


def test_parameter_noise_source_operator_and_risk_metadata_are_hash_bound():
    base = _base_problem()
    changed_noise = _compile(
        [OpenWorldProbe("joint", 1.0, 3, 1)],
        {
            "clean": {"joint": [0.0, 0.0, 0.0]},
            "known_fault": {"joint": [2.0, 0.0, 0.0]},
        },
        {
            "geometry_shift": {"joint": [0.0, 1.0, 0.0]},
            "invariant_break": {"joint": [0.0, 0.0, 0.0]},
        },
        unknown_invariants={
            "geometry_shift": {"joint": 0.0},
            "invariant_break": {"joint": 1.0},
        },
        calibration_hash="9" * 64,
    )
    changed_source = _compile(
        [OpenWorldProbe("joint", 1.0, 3, 1)],
        {
            "clean": {"joint": [0.0, 0.0, 0.0]},
            "known_fault": {"joint": [2.0, 0.0, 0.0]},
        },
        {
            "geometry_shift": {"joint": [0.0, 1.0, 0.0]},
            "invariant_break": {"joint": [0.0, 0.0, 0.0]},
        },
        unknown_invariants={
            "geometry_shift": {"joint": 0.0},
            "invariant_break": {"joint": 1.0},
        },
        source_hash="8" * 64,
    )

    assert base["problem_sha256"] != changed_noise["problem_sha256"]
    assert base["problem_sha256"] != changed_source["problem_sha256"]
    provenance = base["problem"]["scientific_provenance"]
    assert provenance["source_model_sha256"] == SOURCE
    assert provenance["operator_bundle_sha256"] == OPERATOR
    assert provenance["joint_noise_calibration_sha256"] == "b" * 64
    assert len(provenance["risk_policy_sha256"]) == 64


def test_numerical_nullspace_wording_does_not_claim_exact_impossibility():
    report = _compile(
        [OpenWorldProbe("p", 1.0, 1)],
        {"clean": {"p": 0.0}},
        {"u1": {"p": 1.0}, "u2": {"p": 1.0}},
    )
    witness = report["observability"][
        "full_library_numerically_unresolved_directions"
    ][0]

    assert "numerically_unresolved" in witness["interpretation"]
    assert "not_exact_symbolic" in witness["interpretation"]
    assert report["claims"]["exact_symbolic_nullspace_proven"] is False
    assert report["claims"]["numerical_resolution_only"] is True


def test_invalid_complex_parameter_field_is_rejected_explicitly():
    with pytest.raises(OpenWorldGuardError, match="field must be 'real'"):
        UnknownParameterModel(
            "u",
            "absolute_parameter_delta",
            "mm",
            "complex",
            1.0,
            0.0,
            "a" * 64,
        )


def test_tamper_wrong_key_and_validly_resigned_policy_forgery_are_rejected():
    report = _base_problem()
    tampered = copy.deepcopy(report)
    tampered["terminal"] = "unobservable"
    tampered["report_sha256"] = sha256_json(
        {key: value for key, value in tampered.items() if key != "report_sha256"}
    )
    with pytest.raises(OpenWorldGuardError, match="attestation"):
        replay_open_world_guard(tampered, trusted_evaluator_keys=TRUSTED)
    with pytest.raises(OpenWorldGuardError, match="HMAC"):
        replay_open_world_guard(
            report, trusted_evaluator_keys={KEY_ID: b"wrong-key-material-0000"}
        )

    forged = copy.deepcopy(report)
    body = {
        key: value
        for key, value in forged.items()
        if key not in {"evaluator_attestation", "report_sha256"}
    }
    body["problem"]["classification_policy"]["maximum_known_residual"] = 999.0
    attestation = guard._make_attestation(
        body,
        schema=guard.REPORT_ATTESTATION_SCHEMA,
        evaluator_key_id=KEY_ID,
        evaluator_signing_key=KEY,
    )
    semantic = {**body, "evaluator_attestation": attestation}
    forged = {**semantic, "report_sha256": sha256_json(semantic)}
    with pytest.raises(OpenWorldGuardError, match="risk policy SHA-256 mismatch"):
        replay_open_world_guard(forged, trusted_evaluator_keys=TRUSTED)


def test_evidence_and_classification_are_bound_to_same_frozen_sources():
    report = _base_problem()
    evidence = _evidence(
        report, {"joint": [0.0, 0.5, 0.0]}, invariants={"joint": 0.0}
    )
    tampered_evidence = copy.deepcopy(evidence)
    tampered_evidence["source_model_sha256"] = "0" * 64
    tampered_evidence["evidence_sha256"] = sha256_json(
        {
            key: value
            for key, value in tampered_evidence.items()
            if key != "evidence_sha256"
        }
    )
    with pytest.raises(OpenWorldGuardError, match="attestation"):
        classify_open_world_observation(
            report, tampered_evidence, trusted_evaluator_keys=TRUSTED
        )

    decision = classify_open_world_observation(
        report, evidence, trusted_evaluator_keys=TRUSTED
    )
    assert decision["source_model_sha256"] == SOURCE
    assert decision["operator_bundle_sha256"] == OPERATOR
    assert decision["risk_policy_sha256"] == report["problem"][
        "scientific_provenance"
    ]["risk_policy_sha256"]
