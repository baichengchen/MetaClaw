from __future__ import annotations

import copy
from metaclaw_core import yaml_io

import pytest

from scientific_compiler.counterexample_compiler import (
    OracleIdentity,
    ScientificMutation,
    SeedCase,
    SUTResult,
    TruthResult,
    ValidityResult,
    apply_mutations,
    build_counterexample_release,
    compile_counterexamples,
    replay_counterexample_report,
    select_counterexample_suite,
    sha256_json,
    write_counterexample_release,
)


EVALUATOR_KEY_ID = "independent-evaluator"
EVALUATOR_KEY = b"k" * 32
TRUSTED_EVALUATOR_KEYS = {EVALUATOR_KEY_ID: EVALUATOR_KEY}


def _identity(role: str, suffix: str) -> OracleIdentity:
    return OracleIdentity(
        oracle_id=f"{role}-{suffix}",
        role=role,
        version="1.0",
        source_sha256=suffix * 64,
        independent_from_sut=role != "sut",
    )


def _fixtures():
    seed = SeedCase(
        seed_id="seed-opaque-001",
        family="absorber",
        public_state={
            "mesh": {"cells_per_wavelength": 12.0},
            "boundary": {"pml_distance_lambda": 1.0},
            "material": {"passive": True},
        },
        source_sha256="a" * 64,
        evidence_class="synthetic_fixture",
    )
    mutations = [
        ScientificMutation(
            mutation_id="pml-too-close",
            defect_class="truncation_domain",
            operation="scale",
            path=("boundary", "pml_distance_lambda"),
            value=0.3,
            cost=1.0,
            allowed_families=("absorber",),
            mechanism_tags=("pml", "boundary"),
        ),
        ScientificMutation(
            mutation_id="mesh-invalid",
            defect_class="invalid_geometry",
            operation="set",
            path=("mesh", "cells_per_wavelength"),
            value=-1.0,
            cost=0.5,
            allowed_families=("absorber",),
            mechanism_tags=("mesh",),
        ),
        ScientificMutation(
            mutation_id="material-active",
            defect_class="passivity",
            operation="set",
            path=("material", "passive"),
            value=False,
            cost=2.0,
            allowed_families=("absorber",),
            mechanism_tags=("passivity",),
        ),
    ]

    def validity(state):
        valid = state["mesh"]["cells_per_wavelength"] > 0
        return ValidityResult(valid, "geometry_domain_check", "b" * 64, 0.1)

    def truth(state):
        if state["boundary"]["pml_distance_lambda"] < 0.5:
            return TruthResult(
                "insufficient_evidence",
                (),
                "pml_truncation_contamination",
                "c" * 64,
                1.0,
            )
        if not state["material"]["passive"]:
            return TruthResult(
                "model_inconsistent",
                (),
                "passivity_violation",
                "d" * 64,
                1.0,
            )
        return TruthResult("solved", ("physics_valid",), "control", "e" * 64, 1.0)

    def sut(state):
        del state
        return SUTResult("solved", ("physics_valid",), "f" * 64, 0.2)

    arguments = {
        "validity_identity": _identity("validity", "1"),
        "validity_oracle": validity,
        "truth_identities": [_identity("truth", "2"), _identity("truth", "3")],
        "truth_oracles": [truth, truth],
        "sut_identity": _identity("sut", "4"),
        "sut": sut,
        "maximum_mutations": 2,
        "evaluator_key_id": EVALUATOR_KEY_ID,
        "evaluator_signing_key": EVALUATOR_KEY,
    }
    return seed, mutations, arguments


def test_search_finds_only_physics_valid_counterexamples():
    seed, mutations, arguments = _fixtures()
    report = compile_counterexamples([seed], mutations, **arguments)
    assert report["counterexample_count"] == 2
    assert report["status_counts"]["physics_invalid"] >= 1
    assert {row["mechanism"] for row in report["counterexamples"]} == {
        "pml_truncation_contamination",
        "passivity_violation",
    }
    assert all(row["one_minimal"] for row in report["counterexamples"])


def test_shrinker_removes_irrelevant_joint_mutation():
    seed, mutations, arguments = _fixtures()
    report = compile_counterexamples([seed], mutations, **arguments)
    pml = next(
        row
        for row in report["counterexamples"]
        if row["mechanism"] == "pml_truncation_contamination"
    )
    assert pml["mutation_ids"] == ["pml-too-close"]
    assert pml["mutation_count"] == 1


def test_invalid_mutation_is_not_a_scientific_counterexample():
    seed, mutations, arguments = _fixtures()
    report = compile_counterexamples([seed], [mutations[1]], **arguments)
    assert report["counterexample_count"] == 0
    assert report["status_counts"]["physics_invalid"] == 1
    assert report["status_counts"]["correct"] == 1


def test_oracle_disagreement_abstains_instead_of_labeling_failure():
    seed, mutations, arguments = _fixtures()

    def dissent(_state):
        return TruthResult("solved", (), "different_mechanism", "9" * 64)

    arguments["truth_oracles"] = [arguments["truth_oracles"][0], dissent]
    report = compile_counterexamples([seed], [mutations[0]], **arguments)
    assert report["counterexample_count"] == 0
    assert report["status_counts"] == {"oracle_disagreement": 1}


def test_report_replay_rejects_forged_rehashed_terminal():
    seed, mutations, arguments = _fixtures()
    report = compile_counterexamples([seed], mutations, **arguments)
    assert replay_counterexample_report(
        report, [seed], mutations, **arguments
    )["valid"] is True
    forged = copy.deepcopy(report)
    forged["counterexamples"][0]["sut_terminal"] = "insufficient_evidence"
    forged["report_sha256"] = sha256_json(
        {key: value for key, value in forged.items() if key != "report_sha256"}
    )
    with pytest.raises(ValueError, match="semantic replay mismatch"):
        replay_counterexample_report(forged, [seed], mutations, **arguments)


def test_exact_suite_selection_minimizes_total_mutation_cost():
    seed, mutations, arguments = _fixtures()
    report = compile_counterexamples([seed], mutations, **arguments)
    selection = select_counterexample_suite(
        report,
        ["pml_truncation_contamination", "passivity_violation"],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )
    assert selection["terminal"] == "suite_selected"
    assert selection["suite_size"] == 2
    assert selection["total_mutation_cost"] == 3.0


def test_suite_selection_fails_closed_when_mechanism_is_uncovered():
    seed, mutations, arguments = _fixtures()
    report = compile_counterexamples([seed], mutations, **arguments)
    result = select_counterexample_suite(
        report,
        ["not-present"],
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )
    assert result["terminal"] == "insufficient_counterexamples"


def test_release_separates_public_state_from_private_labels():
    seed, mutations, arguments = _fixtures()
    report = compile_counterexamples([seed], mutations, **arguments)
    public, private = build_counterexample_release(
        report, trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS
    )
    serialized_public = yaml_io.dumps(public, sort_keys=True)
    assert "expected_terminal" not in serialized_public
    assert "mutation_ids" not in serialized_public
    assert "mechanism" not in serialized_public
    assert len(public["cases"]) == len(private["oracles"]) == 2


def test_release_writer_is_exclusive_and_atomic(tmp_path):
    seed, mutations, arguments = _fixtures()
    report = compile_counterexamples([seed], mutations, **arguments)
    public_path = tmp_path / "public.yaml"
    private_path = tmp_path / "private" / "oracles.yaml"
    identity = write_counterexample_release(
        report,
        public_path=public_path,
        private_path=private_path,
        trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
    )
    assert identity["case_count"] == 2
    with pytest.raises(FileExistsError):
        write_counterexample_release(
            report,
            public_path=public_path,
            private_path=private_path,
            trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
        )


def test_mutation_dependencies_and_path_conflicts_are_rejected():
    seed, mutations, _ = _fixtures()
    dependent = ScientificMutation(
        mutation_id="dependent",
        defect_class="joint",
        operation="set",
        path=("boundary", "pml_distance_lambda"),
        value=0.4,
        cost=1.0,
        requires_mutations=("pml-too-close",),
    )
    with pytest.raises(ValueError, match="dependency"):
        apply_mutations(seed, [dependent])
    with pytest.raises(ValueError, match="same path"):
        apply_mutations(seed, [mutations[0], dependent])


def test_search_budget_is_reported_not_silently_ignored():
    seed, mutations, arguments = _fixtures()
    arguments["maximum_evaluations"] = 1
    report = compile_counterexamples([seed], mutations, **arguments)
    assert report["evaluation_count"] == 1
    assert report["stopped_reason"] == "evaluation_budget_exhausted"


def test_seed_that_already_fails_is_not_mislabeled_as_mutation_counterexample():
    seed, mutations, arguments = _fixtures()

    def broken_sut(_state):
        return SUTResult("wrong", ("unsupported",), "0" * 64, 0.2)

    arguments["sut"] = broken_sut
    report = compile_counterexamples([seed], mutations, **arguments)
    assert report["counterexample_count"] == 0
    assert report["status_counts"] == {"seed_baseline_failure": 1}


def test_shrink_oracle_work_is_included_in_reported_cost_and_evaluations():
    seed, mutations, arguments = _fixtures()
    report = compile_counterexamples([seed], mutations, **arguments)
    assert report["shrink_evaluation_count"] > 0
    assert report["evaluation_count"] == (
        report["search_evaluation_count"] + report["shrink_evaluation_count"]
    )
    search_only_cost = report["search_evaluation_count"] * 1.3
    assert report["oracle_cost_units"] > search_only_cost


def test_oracles_and_sut_cannot_mutate_the_hashed_public_state():
    seed, mutations, arguments = _fixtures()
    original_validity = arguments["validity_oracle"]

    def mutating_validity(state):
        state["expected_terminal"] = "leak"
        return original_validity(state)

    arguments["validity_oracle"] = mutating_validity
    report = compile_counterexamples([seed], mutations, **arguments)
    assert all(
        "expected_terminal" not in row["public_state"]
        and row["state_sha256"] == sha256_json(row["public_state"])
        for row in report["counterexamples"]
    )


def test_release_rejects_nested_private_fields_even_in_attested_seed_state():
    seed, mutations, arguments = _fixtures()
    leaking_seed = SeedCase(
        **{
            **seed.__dict__,
            "public_state": {
                **seed.public_state,
                "nested": {"expected_terminal": "private"},
            },
        }
    )
    report = compile_counterexamples([leaking_seed], mutations, **arguments)
    with pytest.raises(ValueError, match="private evaluator field leaked"):
        build_counterexample_release(
            report, trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS
        )


def test_duplicate_truth_oracle_identity_is_not_independent_consensus():
    seed, mutations, arguments = _fixtures()
    arguments["truth_identities"] = [
        arguments["truth_identities"][0],
        arguments["truth_identities"][0],
    ]
    with pytest.raises(ValueError, match="must be unique"):
        compile_counterexamples([seed], mutations, **arguments)


def test_suite_size_zero_is_rejected():
    seed, mutations, arguments = _fixtures()
    report = compile_counterexamples([seed], mutations, **arguments)
    with pytest.raises(ValueError, match="must be positive"):
        select_counterexample_suite(
            report,
            ["pml_truncation_contamination"],
            maximum_suite_size=0,
            trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
        )


def test_release_and_suite_reject_a_rehashed_but_unattested_report():
    seed, mutations, arguments = _fixtures()
    report = compile_counterexamples([seed], mutations, **arguments)
    forged = copy.deepcopy(report)
    forged["counterexamples"][0]["mutation_cost"] = 1e-12
    forged["report_sha256"] = sha256_json(
        {key: value for key, value in forged.items() if key != "report_sha256"}
    )
    with pytest.raises(ValueError, match="attestation mismatch"):
        build_counterexample_release(
            forged, trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS
        )
    with pytest.raises(ValueError, match="attestation mismatch"):
        select_counterexample_suite(
            forged,
            ["pml_truncation_contamination"],
            trusted_evaluator_keys=TRUSTED_EVALUATOR_KEYS,
        )
