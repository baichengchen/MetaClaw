"""Synthetic paired-comparison receipts, never real antenna benchmark evidence."""
from dataclasses import replace

import pytest

from metaclaw_core.ado.benchmark import BoundController, run_comparison
from metaclaw_core.ado.contracts import Candidate, ContractError
from metaclaw_core.ado.controller import DiscoveryController
from metaclaw_core.ado.defaults import demo_problem, resolve_run_config
from metaclaw_core.ado.tests.test_controller import Clock, Backend, Generator, Advisor


def comparison_inputs():
    return dict(problem=demo_problem(coordinate_transform="explicit-test-only-transform"),
                config=resolve_run_config({"model": "synthetic-test-model", "logical_batch_size": 4,
                                           "population_size": 8}),
                initial_candidate=Candidate("initial", "initial-physical", "initial-mask", (("length", .03),)),
                physical_contract={"scope": "SYNTHETIC_TEST_ONLY", "fabrication_fixture_m": .001},
                bank_contract={"bank_revision": "bank1", "numerical_revision": "numeric1", "basis": "synthetic"})


def factories(*, basic_calls_model=False):
    clocks = []
    created = []
    def factory(context):
        clock = Clock(); clocks.append(clock)
        backend, generator, advisor = Backend(clock), Generator(), Advisor(clock)
        original_readiness = backend.readiness
        def readiness(*args):
            clock.advance(10.)
            return original_readiness(*args)
        backend.readiness = readiness
        original_make = backend.make
        backend.make = lambda *args, **kwargs: replace(original_make(*args, **kwargs), fresh=True, residual=1e-10)
        backend.verification_pass = True
        advisor.callback = lambda: setattr(backend, "search_pass", True)
        controller = DiscoveryController(context.problem, context.config, backend, generator, advisor,
            clock=clock, production=False, review_estimate_seconds=1., initial_candidate=context.initial_candidate)
        if context.mode == "BASIC_GA" and not basic_calls_model:
            def no_model_boundary():
                controller._pending_review = False
                backend.search_pass = True
                controller._record("BASIC_GA_EXPLICIT_BOUNDARY")
            controller._review = no_model_boundary
        created.append(controller)
        return BoundController(controller, context.binding())
    return {mode: factory for mode in ("BASIC_GA", "ADO")}, lambda: clocks[-1].now, created


def test_comparison_preserves_exact_bindings_counts_and_separate_preparation():
    runners, clock, controllers = factories()
    retained = []
    report = run_comparison(**comparison_inputs(), factories=runners, clock=clock, trial_sink=retained.append)
    assert report["evidence_kind"] == "SYNTHETIC_TEST_ONLY" and report["scientific_validation"] is False
    assert len(retained) == len(report["trials"]) == 2
    baseline, ado = report["trials"]
    assert baseline["mode"] == "BASIC_GA" and ado["mode"] == "ADO"
    assert baseline["model_calls"] == 0 and ado["model_calls"] == 1
    assert ado["model_review_elapsed_seconds"] == 1
    assert baseline["preparation_elapsed_seconds"] == ado["preparation_elapsed_seconds"] == 10
    assert baseline["active_elapsed_seconds"] + 1 == ado["active_elapsed_seconds"]
    assert baseline["fresh_evaluation_count"] == ado["fresh_evaluation_count"] == 6
    for trial in report["trials"]:
        assert trial["first_verified_success_seconds"] is None
        assert trial["first_synthetic_full_pass_seconds"] is not None
        assert len(trial["best_progress_by_protocol"]) == 2
        assert trial["worker_utilization"] is None
        assert trial["binding"]["physical_contract"] == report["physical_contract"]
    assert baseline["binding"]["initial_candidate"] == ado["binding"]["initial_candidate"]
    assert controllers[0].config.master_seed == controllers[1].config.master_seed == 42


def test_multiple_seed_campaign_is_never_automatic():
    runners, clock, created = factories()
    with pytest.raises(ContractError, match="APPROVAL"):
        run_comparison(**comparison_inputs(), factories=runners, seeds=(1, 2), clock=clock)
    assert not created
    report = run_comparison(**comparison_inputs(), factories=runners, seeds=(1, 2),
                            multiple_seeds_authorized=True, clock=clock)
    assert [(trial["mode"], trial["seed"]) for trial in report["trials"]] == [
        ("BASIC_GA", 1), ("ADO", 1), ("BASIC_GA", 2), ("ADO", 2)]


def test_changed_physical_contract_cannot_be_presented_as_equal_comparison():
    runners, clock, _ = factories()
    original = runners["ADO"]
    def different(context):
        context.physical_contract["fabrication_fixture_m"] = .002
        return original(context)
    runners["ADO"] = different
    with pytest.raises(ContractError, match="changed frozen"):
        run_comparison(**comparison_inputs(), factories=runners, clock=clock)


def test_explicit_baseline_does_not_implicitly_run_ado_model_reviews():
    runners, clock, _ = factories(basic_calls_model=True)
    with pytest.raises(ContractError, match="Basic GA"):
        run_comparison(**comparison_inputs(), factories=runners, clock=clock)


def test_missing_mode_or_mismatched_bank_is_rejected():
    runners, clock, _ = factories()
    with pytest.raises(ContractError, match="factories"):
        run_comparison(**comparison_inputs(), factories={"ADO": runners["ADO"]}, clock=clock)
    values = comparison_inputs(); values["bank_contract"]["bank_revision"] = "different"
    with pytest.raises(ContractError, match="bank/numerical"):
        run_comparison(**values, factories=runners, clock=clock)


def test_step_cap_cancels_owned_comparison_without_reporting_success():
    runners, clock, _ = factories()
    report = run_comparison(**comparison_inputs(), factories=runners, clock=clock, max_advances=1)
    assert all(trial["status"] == "CANCELLED" for trial in report["trials"])
    assert all(trial["first_verified_success_seconds"] is None for trial in report["trials"])


def test_journal_evaluation_counter_disagreement_cannot_be_hidden():
    runners, clock, _ = factories()
    original = runners["BASIC_GA"]
    def forged(context):
        bound = original(context)
        original_snapshot = bound.controller.snapshot
        def changed():
            value = original_snapshot(); value["fresh_evaluation_count"] += 100
            return value
        bound.controller.snapshot = changed
        return bound
    runners["BASIC_GA"] = forged
    with pytest.raises(ContractError, match="counter disagrees"):
        run_comparison(**comparison_inputs(), factories=runners, clock=clock)


def test_exported_curve_cannot_be_rebound_to_different_physical_mask():
    runners, clock, _ = factories()
    original = runners["BASIC_GA"]
    def forged(context):
        bound = original(context)
        original_snapshot = bound.controller.snapshot
        def changed():
            value = original_snapshot()
            for record in value["records"]:
                if record["kind"] == "EVALUATION_COMMITTED":
                    record["result"]["mask_revision"] = "different-mask"
                    break
            return value
        bound.controller.snapshot = changed
        return bound
    runners["BASIC_GA"] = forged
    with pytest.raises(ContractError, match="geometry/mask"):
        run_comparison(**comparison_inputs(), factories=runners, clock=clock)
