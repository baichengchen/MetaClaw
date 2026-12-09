from __future__ import annotations

import copy

import pytest

from scientific_compiler.semantic_differential import yaml_identity as sha256_jcs
from scientific_compiler.semantic_differential import (
    CONTRACT_SCHEMA,
    EVIDENCE_SCHEMA,
    LOWERING_SCHEMA,
    REPORT_SCHEMA,
    WITNESS_SCHEMA,
    SemanticDifferentialError,
    build_reference_commitment,
    compile_semantic_differential,
    counterexample_signature,
    evaluate_obligations,
    order_active_witnesses,
    select_witness_set,
    validate_contract,
    validate_semantic_differential_report,
    verify_semantic_differential_report,
)


EVALUATOR_KEY_ID = "reference-oracle-v1"
EVALUATOR_KEY = b"metaclaw-test-reference-oracle-key-v1"
TRUSTED_EVALUATOR_KEYS = {EVALUATOR_KEY_ID: EVALUATOR_KEY}


def _contract() -> dict:
    return {
        "schema": CONTRACT_SCHEMA,
        "contract_id": "contract-wave-port-v1",
        "intent": {
            "units": {"length": "m", "frequency": "Hz"},
            "constitutive_law": {"kind": "dispersive", "model": "debye"},
            "boundary_source_law": {"kind": "wave_port", "mode": "TE10"},
            "phasor_convention": "exp(+jwt)",
            "reference_plane": {"offset_m": 0.0},
            "normalization": {"kind": "accepted_power"},
            "requested_observable": {"quantity": "S11", "representation": "complex"},
            "validity_domain": {"frequency_hz": [8.0e9, 12.0e9]},
        },
        "obligations": [
            {
                "obligation_id": "o-phasor",
                "semantic": "phasor_convention",
                "critical": True,
                "expected": "exp(+jwt)",
                "mapping_comparator": {"kind": "exact"},
                "evidence_comparator": {"kind": "exact"},
                "witness_required": False,
            },
            {
                "obligation_id": "o-reference-plane",
                "semantic": "reference_plane",
                "critical": True,
                "expected": 0.0,
                "mapping_comparator": {
                    "kind": "numeric",
                    "absolute_tolerance": 0.0,
                    "relative_tolerance": 0.0,
                },
                "evidence_comparator": {
                    "kind": "numeric",
                    "absolute_tolerance": 0.02,
                    "relative_tolerance": 0.0,
                },
                "witness_required": True,
            },
        ],
    }


def _contract_hash(contract: dict) -> str:
    return sha256_jcs(validate_contract(contract))[1]


def _lowering(contract: dict | None = None) -> dict:
    contract = contract or _contract()
    return {
        "schema": LOWERING_SCHEMA,
        "lowering_id": "lowering-hfss-v1",
        "contract_id": contract["contract_id"],
        "contract_sha256": _contract_hash(contract),
        "solver": "hfss",
        "solver_version": "2024.2",
        "claims": [
            {
                "obligation_id": "o-phasor",
                "status": "discharged",
                "actual": "exp(+jwt)",
            },
            {
                "obligation_id": "o-reference-plane",
                "status": "discharged",
                "actual": 0.0,
            },
        ],
    }


def _witness(
    witness_id: str = "w-reference-pair",
    covers: tuple[str, ...] = ("o-reference-plane",),
    cost: float = 2.0,
    probability: float = 1.0,
) -> dict:
    return {
        "schema": WITNESS_SCHEMA,
        "witness_id": witness_id,
        "title": f"Diagnostic witness {witness_id}",
        "cost": cost,
        "covers": list(covers),
        "detection_probabilities": {item: probability for item in covers},
    }


def _evidence(
    samples: list[dict] | None = None,
    *,
    contract: dict | None = None,
    witness: dict | None = None,
    evidence_id: str = "e-reference-pair-001",
    results: list[dict] | None = None,
    evaluator_key_id: str | None = EVALUATOR_KEY_ID,
    evaluator_key: bytes | None = EVALUATOR_KEY,
) -> dict:
    contract = contract or _contract()
    witness = witness or _witness()
    normalized_results = results or [
        {
            "obligation_id": "o-reference-plane",
            "samples": samples
            or [
                {"sample_id": "f-08", "reference": 0.0, "observed": 0.01},
                {"sample_id": "f-12", "reference": 0.0, "observed": -0.01},
            ],
        }
    ]
    return {
        "schema": EVIDENCE_SCHEMA,
        "evidence_id": evidence_id,
        "contract_id": contract["contract_id"],
        "lowering_id": "lowering-hfss-v1",
        "witness_id": witness["witness_id"],
        "execution_status": "completed",
        "results": normalized_results,
        "provenance": {
            "solver": "hfss",
            "solver_version": "2024.2",
            "runtime_seconds": 0.7,
            "artifact_sha256": "a" * 64,
        },
        "reference_commitment": build_reference_commitment(
            contract,
            "lowering-hfss-v1",
            witness,
            normalized_results,
            evaluator_key_id=evaluator_key_id,
            evaluator_key=evaluator_key,
        ),
    }


def test_equivalence_requires_all_mapping_and_sample_level_witness_obligations() -> None:
    contract = _contract()
    lowering = _lowering(contract)
    witness = _witness()
    evidence = _evidence()
    report = compile_semantic_differential(
        contract,
        lowering,
        [witness],
        [evidence],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )

    assert report["schema"] == REPORT_SCHEMA
    assert report["terminal"] == "equivalent"
    assert report["claims"] == {
        "semantic_equivalence_certified": True,
        "sample_level_comparisons_required": True,
        "averaging_used": False,
        "trusted_evidence_required": True,
        "structural_validation_is_not_semantic_verification": True,
    }
    assert all(item["status"] == "pass" for item in report["obligation_results"])
    assert report["witness_selection"]["selected_witness_ids"] == [
        "w-reference-pair"
    ]
    structural = validate_semantic_differential_report(report)
    assert structural["structurally_valid"] is True
    assert structural["semantically_verified"] is False
    assert structural["report"] == report
    evaluation = evaluate_obligations(
        contract,
        lowering,
        [witness],
        [evidence],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )
    assert evaluation["terminal"] == "equivalent"
    assert evaluation["obligation_results"] == report["obligation_results"]
    verified = verify_semantic_differential_report(
        report,
        contract,
        lowering,
        [witness],
        [evidence],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )
    assert verified["structurally_valid"] is True
    assert verified["semantically_verified"] is True
    assert verified["report"] == report


def test_missing_native_evidence_abstains_instead_of_defaulting_to_equivalent() -> None:
    contract = _contract()
    report = compile_semantic_differential(
        contract, _lowering(contract), [_witness()], []
    )

    assert report["terminal"] == "insufficient_evidence"
    assert report["claims"]["semantic_equivalence_certified"] is False
    result = next(
        item
        for item in report["obligation_results"]
        if item["obligation_id"] == "o-reference-plane"
    )
    assert result["status"] == "insufficient_evidence"
    assert result["reason_code"] == "selected_witness_evidence_missing"


def test_missing_mapping_claim_abstains_even_when_witness_samples_pass() -> None:
    contract = _contract()
    lowering = _lowering(contract)
    lowering["claims"] = [
        item for item in lowering["claims"] if item["obligation_id"] != "o-reference-plane"
    ]
    report = compile_semantic_differential(
        contract,
        lowering,
        [_witness()],
        [_evidence()],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )

    assert report["terminal"] == "insufficient_evidence"
    result = next(
        item
        for item in report["obligation_results"]
        if item["obligation_id"] == "o-reference-plane"
    )
    assert result["mapping_status"] == "unresolved"
    assert result["evidence_status"] == "not_required"


def test_opposite_errors_with_passing_average_are_counterexamples_not_equivalence() -> None:
    contract = _contract()
    evidence = _evidence(
        [
            {"sample_id": "positive", "reference": 0.0, "observed": 1.0},
            {"sample_id": "negative", "reference": 0.0, "observed": -1.0},
        ]
    )
    assert sum(item["observed"] for item in evidence["results"][0]["samples"]) / 2 == 0

    report = compile_semantic_differential(
        contract,
        _lowering(contract),
        [_witness()],
        [evidence],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )

    assert report["terminal"] == "counterexample"
    assert report["claims"]["averaging_used"] is False
    assert len(report["counterexamples"]) == 2
    assert {item["sample_id"] for item in report["counterexamples"]} == {
        "positive",
        "negative",
    }


def test_supplied_optional_witness_contradiction_cannot_be_ignored() -> None:
    contract = _contract()
    phasor_witness = _witness("w-phasor", ("o-phasor",))
    phasor_evidence = _evidence(
        contract=contract,
        witness=phasor_witness,
        evidence_id="e-phasor-001",
        results=[
            {
                "obligation_id": "o-phasor",
                "samples": [
                    {
                        "sample_id": "phase-sign",
                        "reference": "exp(+jwt)",
                        "observed": "exp(-jwt)",
                    }
                ],
            }
        ],
    )
    report = compile_semantic_differential(
        contract,
        _lowering(contract),
        [_witness(), phasor_witness],
        [_evidence(), phasor_evidence],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )
    assert report["terminal"] == "counterexample"
    assert any(item["obligation_id"] == "o-phasor" for item in report["counterexamples"])


def test_mapping_counterexample_signature_is_deterministic() -> None:
    contract = _contract()
    lowering = _lowering(contract)
    lowering["claims"][0]["actual"] = "exp(-jwt)"
    first = compile_semantic_differential(contract, lowering, [_witness()], [])
    second = compile_semantic_differential(
        copy.deepcopy(contract), copy.deepcopy(lowering), [_witness()], []
    )

    assert first["terminal"] == "counterexample"
    assert first["counterexamples"] == second["counterexamples"]
    item = first["counterexamples"][0]
    assert item["signature_sha256"] == counterexample_signature(item)


def test_exact_minimum_cost_witness_set_and_deterministic_greedy_fallback() -> None:
    candidates = [
        _witness("a-wide", ("o1", "o2"), 3.0),
        _witness("b-o1", ("o1",), 1.0),
        _witness("c-o23", ("o2", "o3"), 1.5),
        _witness("d-o3", ("o3",), 1.0),
    ]
    exact = select_witness_set(["o1", "o2", "o3"], candidates)
    assert exact["algorithm"] == "exact_minimum_cost"
    assert exact["selected_witness_ids"] == ["b-o1", "c-o23"]
    assert exact["total_cost"] == 2.5
    assert exact["coverage_complete"] is True

    greedy_a = select_witness_set(
        ["o1", "o2", "o3"], candidates, exact_candidate_limit=2
    )
    greedy_b = select_witness_set(
        ["o3", "o2", "o1"], list(reversed(candidates)), exact_candidate_limit=2
    )
    assert greedy_a == greedy_b
    assert greedy_a["algorithm"] == "deterministic_greedy"
    assert greedy_a["selected_witness_ids"] == ["c-o23", "b-o1"]


def test_uncoverable_obligation_is_named_and_fails_closed() -> None:
    selection = select_witness_set(["o1", "o2"], [_witness("only-o1", ("o1",))])
    assert selection["coverage_complete"] is False
    assert selection["selected_witness_ids"] == ["only-o1"]
    assert selection["uncovered_obligation_ids"] == ["o2"]


def test_active_order_uses_information_gain_per_cost_and_is_input_order_stable() -> None:
    candidates = [
        _witness("a-cheap-o1", ("o1",), 1.0),
        _witness("b-expensive-both", ("o1", "o2"), 20.0),
        _witness("c-cheap-o2", ("o2",), 2.0),
    ]
    priors = {"o1": 0.45, "o2": 0.45}
    first = order_active_witnesses(["o1", "o2"], candidates, defect_priors=priors)
    second = order_active_witnesses(
        ["o2", "o1"], list(reversed(candidates)), defect_priors={"o2": 0.45, "o1": 0.45}
    )
    assert first == second
    assert first["ordering"][0]["witness_id"] == "a-cheap-o1"
    assert first["ordering"][0]["information_gain_per_cost"] > first["ordering"][1][
        "information_gain_per_cost"
    ]


def test_report_hash_and_semantic_replay_reject_two_classes_of_tampering() -> None:
    contract = _contract()
    lowering = _lowering(contract)
    witnesses = [_witness()]
    evidence = [_evidence()]
    report = compile_semantic_differential(
        contract,
        lowering,
        witnesses,
        evidence,
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )

    broken_hash = copy.deepcopy(report)
    broken_hash["terminal"] = "counterexample"
    with pytest.raises(SemanticDifferentialError, match="report hash mismatch"):
        validate_semantic_differential_report(broken_hash)

    self_consistent_forgery = copy.deepcopy(report)
    self_consistent_forgery["terminal"] = "counterexample"
    body = {
        key: value
        for key, value in self_consistent_forgery.items()
        if key != "report_sha256"
    }
    self_consistent_forgery["report_sha256"] = sha256_jcs(body)[1]
    with pytest.raises(SemanticDifferentialError, match="deterministic replay"):
        verify_semantic_differential_report(
            self_consistent_forgery,
            contract,
            lowering,
            witnesses,
            evidence,
            trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
        )


def test_contract_and_evidence_schemas_reject_implicit_or_out_of_scope_semantics() -> None:
    contract = _contract()
    del contract["intent"]["reference_plane"]
    with pytest.raises(SemanticDifferentialError, match="contract intent fields"):
        validate_contract(contract)

    contract = _contract()
    out_of_scope_results = [
        {
            "obligation_id": "o-not-covered",
            "samples": [
                {"sample_id": "sample", "reference": 0.0, "observed": 0.0}
            ],
        }
    ]
    with pytest.raises(SemanticDifferentialError, match="outside the contract"):
        build_reference_commitment(
            contract,
            "lowering-hfss-v1",
            _witness(),
            out_of_scope_results,
        )


def test_report_is_identical_under_witness_evidence_and_sample_reordering() -> None:
    contract = _contract()
    lowering = _lowering(contract)
    witness = _witness()
    evidence = _evidence()
    first = compile_semantic_differential(
        contract,
        lowering,
        [witness],
        [evidence],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )
    shuffled = copy.deepcopy(evidence)
    shuffled["results"][0]["samples"].reverse()
    second = compile_semantic_differential(
        contract,
        lowering,
        [copy.deepcopy(witness)],
        [shuffled],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )
    assert first == second


def test_lowering_contract_hash_tamper_is_rejected_before_scoring() -> None:
    contract = _contract()
    lowering = _lowering(contract)
    lowering["contract_sha256"] = "f" * 64
    with pytest.raises(SemanticDifferentialError, match="contract_sha256"):
        compile_semantic_differential(contract, lowering, [_witness()], [_evidence()])


def test_unknown_lowering_claim_and_zero_detection_witness_fail_closed() -> None:
    contract = _contract()
    lowering = _lowering(contract)
    lowering["claims"].append(
        {"obligation_id": "o-invented", "status": "discharged", "actual": True}
    )
    with pytest.raises(SemanticDifferentialError, match="unknown obligations"):
        compile_semantic_differential(contract, lowering, [_witness()], [_evidence()])

    zero = _witness(probability=0.0)
    with pytest.raises(SemanticDifferentialError, match="positive detection probability"):
        select_witness_set(["o-reference-plane"], [zero])


def test_self_authored_reference_cannot_certify_without_explicit_trust() -> None:
    contract = _contract()
    witness = _witness()
    evidence = _evidence(
        [{"sample_id": "self-reference", "reference": 1.0e6, "observed": 1.0e6}],
        contract=contract,
        witness=witness,
        evaluator_key_id=None,
        evaluator_key=None,
    )

    untrusted = compile_semantic_differential(
        contract, _lowering(contract), [witness], [evidence]
    )
    assert untrusted["terminal"] == "insufficient_evidence"
    assert untrusted["evidence_trust"]["untrusted_evidence_ids"] == [
        evidence["evidence_id"]
    ]
    assert untrusted["execution_metrics"]["decisive_selected_witness_ids"] == []
    assert untrusted["execution_metrics"]["decisive_selected_witness_cost"] == 0

    pinned = compile_semantic_differential(
        contract,
        _lowering(contract),
        [witness],
        [evidence],
        trusted_reference_commitments=[
            evidence["reference_commitment"]["commitment_sha256"]
        ],
    )
    assert pinned["terminal"] == "equivalent"
    assert pinned["evidence_trust"]["trust_mode_by_evidence_id"] == {
        evidence["evidence_id"]: "pinned"
    }


def test_trusted_evaluator_hmac_is_replayed_and_reference_tampering_is_rejected() -> None:
    contract = _contract()
    witness = _witness()
    evidence = _evidence(contract=contract, witness=witness)
    report = compile_semantic_differential(
        contract,
        _lowering(contract),
        [witness],
        [evidence],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )
    verified = verify_semantic_differential_report(
        report,
        contract,
        _lowering(contract),
        [witness],
        [evidence],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )
    assert verified["semantically_verified"] is True
    assert report["evidence_trust"]["trust_mode_by_evidence_id"] == {
        evidence["evidence_id"]: "hmac"
    }

    with pytest.raises(SemanticDifferentialError, match="evaluator HMAC mismatch"):
        compile_semantic_differential(
            contract,
            _lowering(contract),
            [witness],
            [evidence],
            trusted_evaluator_keys={EVALUATOR_KEY_ID: b"x" * 32},
        )

    tampered = copy.deepcopy(evidence)
    tampered["results"][0]["samples"][0]["reference"] = 999.0
    with pytest.raises(SemanticDifferentialError, match="reference sample commitment"):
        compile_semantic_differential(
            contract,
            _lowering(contract),
            [witness],
            [tampered],
            trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
        )


def test_only_exact_selected_witness_evidence_can_discharge_and_charge_selection() -> None:
    contract = _contract()
    cheap = _witness("a-selected-cheap", cost=1.0)
    expensive = _witness("z-unselected-expensive", cost=9.0)
    unselected_evidence = _evidence(
        contract=contract,
        witness=expensive,
        evidence_id="e-expensive-only",
    )

    missing_selected = compile_semantic_differential(
        contract,
        _lowering(contract),
        [cheap, expensive],
        [unselected_evidence],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )
    metrics = missing_selected["execution_metrics"]
    assert missing_selected["witness_selection"]["selected_witness_ids"] == [
        cheap["witness_id"]
    ]
    assert missing_selected["terminal"] == "insufficient_evidence"
    assert metrics["selected_witness_ids"] == [cheap["witness_id"]]
    assert metrics["missing_selected_witness_ids"] == [cheap["witness_id"]]
    assert metrics["trusted_selected_evidence_ids"] == []
    assert metrics["trusted_unselected_evidence_ids"] == [
        unselected_evidence["evidence_id"]
    ]
    assert metrics["selected_witness_cost"] == 1
    assert metrics["decisive_selected_witness_cost"] == 0
    assert metrics["evidence_matches_selected_witness_set"] is False

    selected_evidence = _evidence(
        contract=contract,
        witness=cheap,
        evidence_id="e-cheap-selected",
    )
    exact = compile_semantic_differential(
        contract,
        _lowering(contract),
        [cheap, expensive],
        [selected_evidence],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )
    assert exact["terminal"] == "equivalent"
    assert exact["execution_metrics"]["evidence_matches_selected_witness_set"] is True
    assert exact["execution_metrics"]["decisive_selected_witness_cost"] == 1
