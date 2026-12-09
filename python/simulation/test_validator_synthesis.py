from __future__ import annotations

import copy
import hashlib
from metaclaw_core import yaml_io
from pathlib import Path
import sys

import pytest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from scientific_compiler.validator_synthesis import (  # noqa: E402
    ARTIFACT_SCHEMA,
    CounterexampleBatch,
    CounterexampleOracleBinding,
    DefectMutant,
    PredicateSpec,
    SourceBinding,
    SynthesisPolicy,
    TERMINAL_INCONSISTENT,
    TERMINAL_INSUFFICIENT,
    TERMINAL_SYNTHESIZED,
    ValidCase,
    ValidatorSynthesisError,
    ValidatorSynthesisProblem,
    evaluate_synthesized_validator,
    synthesize_validator,
    verify_synthesis_artifact,
)


BINDING = SourceBinding(
    source_id="physics-oracle-em-v1",
    source_version="1.2.0",
    source_sha256="a" * 64,
)
ORACLE_BINDING = CounterexampleOracleBinding(
    oracle_id="independent-physics-counterexample-oracle",
    oracle_version="1.0.0",
    oracle_sha256="d" * 64,
)


def _no_counterexample(_iteration):
    return None


def _certify(problem, *, policy=None, callback=_no_counterexample):
    return synthesize_validator(
        problem,
        policy=policy,
        counterexample_callback=callback,
        counterexample_oracle_binding=ORACLE_BINDING,
    )


def _verify(problem, artifact, *, policy=None, callback=_no_counterexample, **kwargs):
    return verify_synthesis_artifact(
        problem,
        artifact,
        policy=policy,
        counterexample_callback=callback,
        counterexample_oracle_binding=ORACLE_BINDING,
        **kwargs,
    )


def _valid(case_id: str, **payload) -> ValidCase:
    return ValidCase(case_id=case_id, payload=payload, source_binding=BINDING)


def _mutant(mutant_id: str, **payload) -> DefectMutant:
    return DefectMutant(mutant_id=mutant_id, payload=payload, source_binding=BINDING)


def _predicate(
    predicate_id: str,
    path: tuple[str | int, ...],
    operator: str,
    expected,
) -> PredicateSpec:
    return PredicateSpec(
        predicate_id=predicate_id,
        path=path,
        operator=operator,
        expected=expected,
        source_binding=BINDING,
    )


def _problem(
    *,
    valid=(),
    mutants=(),
    predicates=(),
    binding: SourceBinding = BINDING,
) -> ValidatorSynthesisProblem:
    return ValidatorSynthesisProblem(
        source_binding=binding,
        valid_cases=tuple(valid),
        defect_mutants=tuple(mutants),
        predicates=tuple(predicates),
    )


def _rehash(artifact: dict) -> None:
    unsigned = copy.deepcopy(artifact)
    unsigned.pop("artifact_sha256", None)
    encoded = yaml_io.dumps(unsigned, sort_keys=True).encode("utf-8")
    artifact["artifact_sha256"] = hashlib.sha256(encoded).hexdigest()


def test_exact_synthesis_is_minimum_deterministic_and_deduplicates_predicates() -> None:
    p_alpha = _predicate("alpha", ("code",), "in", ["a", "b"])
    p_duplicate = _predicate("duplicate", ("code",), "in", ["a", "b"])
    p_beta = _predicate("beta", ("bad",), "eq", True)
    problem = _problem(
        valid=[_valid("v", code="ok", bad=False)],
        mutants=[
            _mutant("m-a", code="a", bad=True),
            _mutant("m-b", code="b", bad=True),
        ],
        predicates=[p_duplicate, p_beta, p_alpha],
    )

    artifact = _certify(problem)

    assert artifact["schema"] == ARTIFACT_SCHEMA
    assert artifact["terminal"] == TERMINAL_SYNTHESIZED
    assert artifact["iterations"][0]["solver_mode"] == "exact_minimum_hitting_set"
    assert artifact["validator"]["predicate_ids"] == ["alpha"]
    assert artifact["duplicate_predicate_aliases"] == {"duplicate": "alpha"}


def test_exact_tie_break_prefers_fewer_false_positives_before_identifier() -> None:
    problem = _problem(
        valid=[_valid("v", kind="valid", broad=True)],
        mutants=[_mutant("m", kind="invalid", broad=True)],
        predicates=[
            _predicate("a-broad", ("broad",), "eq", True),
            _predicate("z-safe", ("kind",), "eq", "invalid"),
        ],
    )
    artifact = _certify(problem, policy=SynthesisPolicy(max_false_positives=1))
    assert artifact["validator"]["predicate_ids"] == ["z-safe"]
    assert artifact["evaluation_matrix"]["valid_triggered_by"] == {"v": ["a-broad"]}


def test_valid_case_false_positive_constraint_can_make_pool_insufficient() -> None:
    problem = _problem(
        valid=[_valid("protected", unstable=True, context="nominal")],
        mutants=[_mutant("m", unstable=True, context="defect")],
        predicates=[_predicate("only", ("unstable",), "eq", True)],
    )
    artifact = _certify(problem)
    assert artifact["terminal"] == TERMINAL_INSUFFICIENT
    assert artifact["failure_reason"] == "no_feasible_hitting_set"
    assert artifact["validator"] is None


def test_protected_valid_case_is_hard_constraint_even_when_false_positives_allowed() -> (
    None
):
    problem = _problem(
        valid=[
            _valid("must-pass", x=1, context="nominal-a"),
            _valid("may-fail", x=2, context="nominal-b"),
        ],
        mutants=[_mutant("m", x=1, context="defect")],
        predicates=[_predicate("unsafe", ("x",), "eq", 1)],
    )
    artifact = _certify(
        problem,
        policy=SynthesisPolicy(
            max_false_positives=2,
            protected_valid_case_ids=("must-pass",),
        ),
    )
    assert artifact["terminal"] == TERMINAL_INSUFFICIENT
    assert artifact["failure_reason"] == "no_feasible_hitting_set"


def test_false_positive_rate_and_count_caps_are_both_enforced() -> None:
    problem = _problem(
        valid=[
            _valid("v1", noisy=True, context="one"),
            _valid("v2", noisy=True, context="two"),
            _valid("v3", noisy=False, context="three"),
        ],
        mutants=[_mutant("m", noisy=True, context="defect")],
        predicates=[_predicate("noisy", ("noisy",), "eq", True)],
    )
    artifact = _certify(
        problem,
        policy=SynthesisPolicy(
            max_false_positives=3,
            max_false_positive_rate=0.34,
        ),
    )
    assert artifact["terminal"] == TERMINAL_INSUFFICIENT
    assert artifact["failure_reason"] == "no_feasible_hitting_set"


def test_no_separating_predicate_identifies_uncovered_mutant() -> None:
    problem = _problem(
        valid=[_valid("v", mode="good")],
        mutants=[_mutant("m-covered", mode="bad"), _mutant("m-gap", mode="unknown")],
        predicates=[_predicate("bad-mode", ("mode",), "eq", "bad")],
    )
    artifact = _certify(problem)
    assert artifact["terminal"] == TERMINAL_INSUFFICIENT
    assert artifact["failure_reason"] == "uncovered_defect_mutants"
    assert artifact["iterations"][0]["uncovered_mutant_ids"] == ["m-gap"]


def test_conflicting_oracle_labels_are_a_first_class_terminal() -> None:
    problem = _problem(
        valid=[_valid("good", response=3.0)],
        mutants=[_mutant("bad", response=3.0)],
        predicates=[_predicate("large", ("response",), "gt", 2.0)],
    )
    artifact = _certify(problem)
    assert artifact["terminal"] == TERMINAL_INCONSISTENT
    assert artifact["failure_reason"] == "contradictory_oracle_labels"
    assert artifact["oracle_conflicts"][0].startswith("payload_has_both_labels:")


def test_cegis_adds_oracle_counterexample_and_resynthesizes() -> None:
    problem = _problem(
        valid=[_valid("v", defect="none")],
        mutants=[_mutant("m-a", defect="a")],
        predicates=[
            _predicate("detect-a", ("defect",), "eq", "a"),
            _predicate("detect-b", ("defect",), "eq", "b"),
        ],
    )

    def oracle(iteration):
        # The oracle queries the independently executable candidate rather than
        # accepting a SUT assertion about whether the payload passes.
        if not iteration.candidate.evaluate({"defect": "b"})["reject"]:
            return CounterexampleBatch(defect_mutants=(_mutant("m-b", defect="b"),))
        return None

    artifact = _certify(problem, callback=oracle)
    assert artifact["terminal"] == TERMINAL_SYNTHESIZED
    assert artifact["validator"]["predicate_ids"] == ["detect-a", "detect-b"]
    assert len(artifact["iterations"]) == 2
    assert artifact["iterations"][0]["counterexample_batch_sha256"]
    assert artifact["iterations"][1]["counterexample_batch_sha256"] is None

    replay = _verify(problem, artifact, callback=oracle)
    assert replay["valid"] is True
    assert replay["errors"] == []


def test_cegis_duplicate_counterexample_fails_closed_as_no_progress() -> None:
    existing = _valid("already-seen", defect=True, context="nominal")
    problem = _problem(
        valid=[existing, _valid("nominal", defect=False)],
        mutants=[_mutant("m", defect=True, context="mutant")],
        predicates=[_predicate("detect", ("defect",), "eq", True)],
    )
    artifact = _certify(
        problem,
        policy=SynthesisPolicy(max_false_positives=1),
        callback=lambda _iteration: CounterexampleBatch(
            valid_cases=(existing,)
        ),
    )
    assert artifact["terminal"] == TERMINAL_INSUFFICIENT
    assert artifact["failure_reason"] == "counterexample_no_progress"


def test_cegis_oracle_label_conflict_becomes_inconsistent_terminal() -> None:
    mutant = _mutant("m", resonance=4.2)
    problem = _problem(
        valid=[_valid("baseline-valid", resonance=1.0)],
        mutants=[mutant],
        predicates=[_predicate("high", ("resonance",), "gt", 4.0)],
    )
    artifact = _certify(
        problem,
        callback=lambda _iteration: CounterexampleBatch(
            valid_cases=(_valid("oracle-valid", resonance=4.2),)
        ),
    )
    assert artifact["terminal"] == TERMINAL_INCONSISTENT
    assert artifact["validator"] is None
    assert artifact["oracle_conflicts"][0].startswith("payload_has_both_labels:")


def test_greedy_fallback_occurs_only_beyond_declared_exact_cap() -> None:
    predicates = [
        _predicate("all", ("defect",), "in", ["a", "b"]),
        _predicate("a", ("defect",), "eq", "a"),
        _predicate("b", ("defect",), "eq", "b"),
    ]
    problem = _problem(
        valid=[_valid("v", defect="none")],
        mutants=[_mutant("m-a", defect="a"), _mutant("m-b", defect="b")],
        predicates=predicates,
    )
    greedy = _certify(problem, policy=SynthesisPolicy(exact_predicate_cap=2))
    exact = _certify(problem, policy=SynthesisPolicy(exact_predicate_cap=3))
    assert (
        greedy["iterations"][0]["solver_mode"]
        == "deterministic_greedy_irredundant_not_globally_minimal"
    )
    assert exact["iterations"][0]["solver_mode"] == "exact_minimum_hitting_set"
    assert greedy["validator"]["predicate_ids"] == ["all"]
    assert exact["validator"]["predicate_ids"] == ["all"]


def test_evaluation_ignores_sut_claims_and_uses_bound_predicates() -> None:
    problem = _problem(
        valid=[_valid("v", energy_error=0.01, sut_claim="valid")],
        mutants=[_mutant("m", energy_error=0.8, sut_claim="valid")],
        predicates=[_predicate("energy-balance", ("energy_error",), "gt", 0.1)],
    )
    artifact = _certify(problem)
    replay = _verify(problem, artifact)
    decision = evaluate_synthesized_validator(
        artifact,
        {"energy_error": 0.9, "sut_claim": "valid"},
        current_source_binding=BINDING,
        current_counterexample_oracle_binding=ORACLE_BINDING,
        replay_verification=replay,
    )
    assert decision["terminal"] == "rejected"
    assert decision["triggered_predicate_ids"] == ["energy-balance"]


def test_replay_rejects_naive_and_coherently_rehashed_tampering() -> None:
    problem = _problem(
        valid=[_valid("v", bad=False)],
        mutants=[_mutant("m", bad=True)],
        predicates=[_predicate("reject-bad", ("bad",), "eq", True)],
    )
    artifact = _certify(problem)

    naive = copy.deepcopy(artifact)
    naive["terminal"] = TERMINAL_INSUFFICIENT
    check = _verify(problem, naive)
    assert check["valid"] is False
    assert "artifact_sha256_mismatch" in check["errors"]

    coherent = copy.deepcopy(artifact)
    coherent["failure_reason"] = "forged"
    _rehash(coherent)
    check = _verify(problem, coherent)
    assert check["valid"] is False
    assert "synthesis_replay_mismatch" in check["errors"]


def test_replay_and_evaluation_reject_source_version_drift() -> None:
    problem = _problem(
        valid=[_valid("v", bad=False)],
        mutants=[_mutant("m", bad=True)],
        predicates=[_predicate("bad", ("bad",), "eq", True)],
    )
    artifact = _certify(problem)
    drift = SourceBinding(
        source_id=BINDING.source_id,
        source_version="1.3.0",
        source_sha256="b" * 64,
    )
    replay = _verify(problem, artifact, current_source_binding=drift)
    assert replay["valid"] is False
    assert "source_binding_drift" in replay["errors"]
    assert "problem_source_binding_drift" in replay["errors"]
    with pytest.raises(ValidatorSynthesisError, match="source_binding_drift"):
        evaluate_synthesized_validator(
            artifact,
            {"bad": True},
            current_source_binding=drift,
            current_counterexample_oracle_binding=ORACLE_BINDING,
            replay_verification=_verify(problem, artifact),
        )


def test_case_predicate_and_problem_schemas_round_trip_and_reject_version_drift() -> (
    None
):
    problem = _problem(
        valid=[_valid("v", samples=[1, 2, 3])],
        mutants=[_mutant("m", samples=[1, 20, 3])],
        predicates=[_predicate("sample-spike", ("samples", 1), "gt", 10)],
    )
    round_trip = ValidatorSynthesisProblem.from_dict(problem.to_dict())
    assert round_trip.to_dict() == problem.to_dict()
    drifted = problem.to_dict()
    drifted["valid_cases"][0]["schema"] = "metaclaw.validator-synthesis-valid-case/1.0"
    with pytest.raises(ValidatorSynthesisError) as captured:
        ValidatorSynthesisProblem.from_dict(drifted)
    assert captured.value.code == "valid_case_schema_or_label_invalid"


def test_binding_mismatch_in_any_input_fails_before_predicate_evaluation() -> None:
    drift = SourceBinding(
        source_id=BINDING.source_id,
        source_version="2.0.0",
        source_sha256="c" * 64,
    )
    problem = _problem(
        mutants=[DefectMutant("m", {"bad": True}, drift)],
        predicates=[_predicate("bad", ("bad",), "eq", True)],
    )
    with pytest.raises(ValidatorSynthesisError) as captured:
        synthesize_validator(
            problem,
            counterexample_callback=_no_counterexample,
            counterexample_oracle_binding=ORACLE_BINDING,
        )
    assert captured.value.code == "source_binding_mismatch"


@pytest.mark.parametrize(
    ("problem", "reason"),
    [
        (_problem(mutants=[_mutant("m", bad=True)], predicates=[]), "valid_case_corpus_empty"),
        (_problem(valid=[_valid("v", bad=False)], predicates=[]), "defect_mutant_corpus_empty"),
    ],
)
def test_one_sided_corpora_cannot_be_certified(problem, reason) -> None:
    artifact = _certify(problem)
    assert artifact["terminal"] == TERMINAL_INSUFFICIENT
    assert artifact["failure_reason"] == reason
    assert artifact["validator"] is None


def test_same_label_payload_aliases_do_not_inflate_false_positive_rate() -> None:
    valid = [_valid("danger", bad=True, context="danger")]
    valid.extend(
        _valid(f"alias-{index:03}", bad=False, context="same-nominal")
        for index in range(99)
    )
    problem = _problem(
        valid=valid,
        mutants=[_mutant("m", bad=True, context="defect")],
        predicates=[_predicate("bad", ("bad",), "eq", True)],
    )
    artifact = _certify(
        problem,
        policy=SynthesisPolicy(
            max_false_positives=100, max_false_positive_rate=0.02
        ),
    )
    assert artifact["terminal"] == TERMINAL_INSUFFICIENT
    assert artifact["failure_reason"] == "no_feasible_hitting_set"
    assert len(artifact["valid_cases"]) == 2


def test_cegis_requires_bound_oracle_and_actual_counterexamples() -> None:
    problem = _problem(
        valid=[_valid("v", bad=False)],
        mutants=[_mutant("m", bad=True)],
        predicates=[_predicate("bad", ("bad",), "eq", True)],
    )
    without_oracle = synthesize_validator(problem)
    assert without_oracle["terminal"] == TERMINAL_INSUFFICIENT
    assert without_oracle["failure_reason"] == "counterexample_oracle_required"
    assert verify_synthesis_artifact(problem, without_oracle)["valid"] is True
    with pytest.raises(ValidatorSynthesisError) as missing_binding:
        synthesize_validator(problem, counterexample_callback=_no_counterexample)
    assert missing_binding.value.code == "counterexample_oracle_binding_required"
    with pytest.raises(ValidatorSynthesisError) as irrelevant:
        _certify(
            problem,
            callback=lambda _iteration: CounterexampleBatch(
                valid_cases=(_valid("already-accepted", bad=False, context="new"),)
            ),
        )
    assert irrelevant.value.code == "counterexample_valid_case_not_rejected"


def test_oracle_version_drift_and_untrusted_direct_evaluation_fail_closed() -> None:
    problem = _problem(
        valid=[_valid("v", bad=False)],
        mutants=[_mutant("m", bad=True)],
        predicates=[_predicate("bad", ("bad",), "eq", True)],
    )
    artifact = _certify(problem)
    replay = _verify(problem, artifact)
    drift = CounterexampleOracleBinding(
        oracle_id=ORACLE_BINDING.oracle_id,
        oracle_version="2.0.0",
        oracle_sha256="e" * 64,
    )
    check = verify_synthesis_artifact(
        problem,
        artifact,
        counterexample_callback=_no_counterexample,
        counterexample_oracle_binding=drift,
    )
    assert check["valid"] is False
    assert "counterexample_oracle_binding_drift" in check["errors"]
    forged_trust = dict(replay, replayed_artifact_sha256="0" * 64)
    with pytest.raises(ValidatorSynthesisError) as untrusted:
        evaluate_synthesized_validator(
            artifact,
            {"bad": True},
            current_source_binding=BINDING,
            current_counterexample_oracle_binding=ORACLE_BINDING,
            replay_verification=forged_trust,
        )
    assert untrusted.value.code == "trusted_replay_verification_required"


def test_predicate_equality_preserves_json_boolean_number_types() -> None:
    equals_one = _predicate("one", ("value",), "eq", 1)
    in_one = _predicate("in-one", ("value",), "in", [1])
    assert equals_one.evaluate({"value": 1.0}) is True
    assert equals_one.evaluate({"value": True}) is False
    assert in_one.evaluate({"value": True}) is False
