"""Drawn-circuit planning, independent order references and fail-closed pins."""
from dataclasses import replace
from copy import deepcopy
from functools import lru_cache
import json
import math

import numpy as np
import pytest
from scipy.signal import buttord, cheb1ord

from simulation.filterlib.designer import circuit, intent, layout, optimize, planner, synthesis
from simulation.filterlib.designer.contracts import ContractError, FilterRequirement, StopbandRequirement, Substrate
from simulation.filterlib.designer.substrates import lookup


PROMPT = ("Build a 5.8 GHz Wi-Fi bandpass on 0.8 mm RO4350B, 200 MHz BW, "
          "S11 < -15 dB, rejection 30 dB at 5.4 and 6.2 GHz.")


@lru_cache(None)
def _wifi():
    parsed = intent.interpret(PROMPT)
    assert parsed["requirement"] is not None, parsed["errors"]
    return parsed["requirement"]


@lru_cache(None)
def _plans():
    return planner.candidates(_wifi())


def test_handover_wifi_prompt_has_multiple_ranked_physical_predictions_and_reasons():
    rows = _plans()
    predicted = [row for row in rows if row["score"] is not None]
    assert len(predicted) >= 2
    assert {row["topology"] for row in rows} == {"hairpin_bandpass", "parallel_coupled_bandpass"}
    assert [row["score"] for row in predicted] == sorted(row["score"] for row in predicted)
    assert all(row["reasons"] and all(isinstance(r, str) for r in row["reasons"]) for row in rows)
    assert all(row["predicted"]["fidelity"] == "circuit" for row in predicted)
    assert all(row["predicted"]["area_m2"] > 0 and row["predicted"]["length_m"] > 0 for row in predicted)
    assert all("no EM qualification" in " ".join(row["reasons"]) for row in predicted)
    assert all(row["status"] == "needs_tuning" and row["mask_failures"] and "rejected" not in row for row in predicted)
    assert all(row["status"] == "rejected" and row.get("rejected") for row in rows if row["score"] is None)


@pytest.mark.parametrize("prototype,reference", [("butterworth", buttord), ("chebyshev", cheb1ord)])
def test_orders_match_independent_scipy_transformed_stopband_bound(prototype, reference):
    req = _wifi()
    centre = math.sqrt(req.passband_low_hz * req.passband_high_hz)
    fbw = (req.passband_high_hz - req.passband_low_hz) / centre
    bounds = []
    for band in req.stopbands:
        closest = min(abs((f / centre - centre / f) / fbw) for f in (band.f_low_hz, band.f_high_hz))
        n, _ = reference(1., closest, req.ripple_db, band.min_attenuation_db, analog=True)
        bounds.append(n)
    minimum = max(bounds)
    for topology in ("hairpin_bandpass", "parallel_coupled_bandpass"):
        rows = [row for row in _plans() if row["topology"] == topology and row["prototype"] == prototype]
        assert sorted(row["order"] for row in rows) == [minimum, minimum + 1]


def test_predicted_metrics_come_from_the_actual_drawn_circuit():
    req = _wifi()
    row = next(row for row in _plans() if row["score"] is not None)
    seed = synthesis.synthesize(req, row["topology"], row["prototype"], row["order"])
    design = layout.generate(req, seed)
    ev = circuit.response(design, optimize.frequency_grid(req))
    measured = optimize.metrics(req, ev, design)
    for key in ("max_passband_il_db", "min_passband_rl_db", "min_stopband_attenuation_db", "area_m2", "length_m"):
        # Planner reports 12 significant digits; the circuit retains full precision.
        assert row["predicted"][key] == pytest.approx(measured[key], rel=5e-12, abs=0.)
    assert row["design_revision"] == design.revision


def test_identical_requirements_have_identical_plans():
    assert planner.candidates(_wifi()) == _plans()


def test_lpf_enumerates_stepped_impedance_only():
    parsed = intent.interpret("A compact 2.45 GHz LPF that kills the second and third harmonics, on FR-4.")
    assert parsed["requirement"] is not None
    rows = planner.candidates(parsed["requirement"])
    assert len(rows) >= 2
    assert {row["topology"] for row in rows} == {"stepped_impedance_lowpass"}
    assert {row["prototype"] for row in rows} == {"butterworth", "chebyshev"}


@pytest.mark.parametrize("topology", ["hairpin_bandpass", "parallel_coupled_bandpass"])
def test_pinned_topology_is_honoured(topology):
    rows = planner.candidates(replace(_wifi(), topology=topology))
    assert len(rows) >= 2
    assert {row["topology"] for row in rows} == {topology}


def test_all_three_pins_leave_exactly_one_requested_choice():
    rows = planner.candidates(replace(_wifi(), topology="hairpin_bandpass", prototype="chebyshev", order=3))
    assert len(rows) == 1
    assert (rows[0]["topology"], rows[0]["prototype"], rows[0]["order"]) == ("hairpin_bandpass", "chebyshev", 3)


def test_drawable_pinned_order_below_required_bound_needs_tuning():
    rows = planner.candidates(replace(_wifi(), topology="parallel_coupled_bandpass", prototype="chebyshev", order=2))
    assert len(rows) == 1 and rows[0]["order"] == 2
    assert rows[0]["status"] == "needs_tuning" and "rejected" not in rows[0]
    assert any("below the ideal stopband lower bound" in reason for reason in rows[0]["reasons"])
    assert rows[0]["mask_failures"]


def test_loss_tradeoff_retains_actual_il_instead_of_inventing_feasibility():
    req = replace(_wifi(), max_insertion_loss_db=1.5, topology="hairpin_bandpass", prototype="chebyshev", order=3)
    row = planner.candidates(req)[0]
    assert row["predicted"]["max_passband_il_db"] > 1.5
    assert row["status"] == "needs_tuning" and "rejected" not in row
    assert any("IL" in reason and "may be infeasible" in reason for reason in row["mask_failures"])
    assert "uncalibrated" in " ".join(row["reasons"]).lower() or "characterization" in " ".join(row["reasons"]).lower()


def test_area_drc_rejects_before_circuit_call(monkeypatch):
    def forbidden(*_):
        pytest.fail("DRC-invalid candidate must not call circuit")
    monkeypatch.setattr(planner.circuit, "response", forbidden)
    req = replace(_wifi(), topology="hairpin_bandpass", prototype="chebyshev", order=3, max_area_m2=1e-8)
    row = planner.candidates(req)[0]
    assert "max_area" in row["rejected"]
    assert row["status"] == "rejected" and row["mask_failures"] == []
    assert row["score"] is None
    assert row["predicted"]["area_m2"] > req.max_area_m2
    assert "max_passband_il_db" not in row["predicted"]


def test_missing_substrate_has_no_fabricated_rf_prediction():
    row = planner.candidates(replace(_wifi(), substrate=None, topology="hairpin_bandpass", prototype="chebyshev", order=3))[0]
    assert row["score"] is None and row["predicted"] == {}
    assert "explicit substrate" in row["rejected"]


def test_infeasible_order_above_limit_does_not_launch_layout(monkeypatch):
    req = replace(_wifi(), prototype="butterworth", stopbands=(StopbandRequirement(5.90001e9, 5.90001e9, 100.),))
    def forbidden(*_):
        pytest.fail("order above limit must not synthesize a layout")
    monkeypatch.setattr(planner.layout, "generate", forbidden)
    rows = planner.candidates(req)
    assert rows and all(row["order"] > planner.MAX_ORDER for row in rows)
    assert all("exceeds Release-A order limit" in row["rejected"] for row in rows)


@pytest.mark.parametrize("frequency", [5.7e9, 5.8e9, 5.9e9])
def test_stopband_on_or_inside_passband_has_no_separating_order(frequency):
    rows = planner.candidates(replace(_wifi(), stopbands=(StopbandRequirement(frequency, frequency, 30.),)))
    assert rows and all("no finite separating order" in row["rejected"] for row in rows)


def test_stopband_interval_crossing_passband_centre_is_rejected():
    rows = planner.candidates(replace(_wifi(), stopbands=(StopbandRequirement(5.3e9, 6.3e9, 30.),)))
    assert rows and all(row["score"] is None for row in rows)
    assert all("no finite separating order" in row["rejected"] for row in rows)


def test_incompatible_topology_pin_does_not_silently_substitute():
    rows = planner.candidates(replace(_wifi(), topology="stepped_impedance_lowpass"))
    assert rows and {row["topology"] for row in rows} == {"stepped_impedance_lowpass"}
    assert all("does not match bandpass" in row["rejected"] for row in rows)


def test_highpass_has_an_explicit_release_a_rejection():
    rows = planner.candidates(FilterRequirement("highpass", passband_low_hz=2e9, substrate=lookup("ro4350b")[0]))
    assert len(rows) == 1
    assert rows[0]["topology"] is None
    assert "no highpass physical topology" in rows[0]["rejected"]


def test_no_stopband_enumerates_two_orders_without_invented_rejection_targets():
    rows = planner.candidates(replace(_wifi(), stopbands=(), topology="hairpin_bandpass", prototype="chebyshev"))
    assert {row["order"] for row in rows} == {1, 2}
    assert all("No stopband requirement" in " ".join(row["reasons"]) for row in rows)


def test_bandstop_enumerates_open_stubs_and_evaluates_a_drawable_seed():
    req = FilterRequirement("bandstop", 2e9, 3e9, substrate=lookup("ro4350b")[0],
                            stopbands=(StopbandRequirement(math.sqrt(6) * 1e9, math.sqrt(6) * 1e9, 30.),))
    rows = planner.candidates(req)
    assert {row["topology"] for row in rows} == {"stub_bandstop"}
    predicted = [row for row in rows if row["score"] is not None]
    assert predicted and all(row["predicted"]["fidelity"] == "circuit" for row in predicted)
    assert all(len(row["predicted"]["passband_windows_hz"]) == 2 for row in predicted)


def test_bandstop_interval_order_uses_worst_endpoint_against_scipy():
    req = FilterRequirement("bandstop", 2e9, 3e9, ripple_db=.5,
                            stopbands=(StopbandRequirement(2.2e9, 2.7e9, 30.),))
    ratio = min(abs(1e9 * f / (f * f - 6e18)) for f in (2.2e9, 2.7e9))
    expected, _ = cheb1ord(1., ratio, .5, 30., analog=True)
    observed, _ = planner._minimum_order(req, "chebyshev")
    assert observed == expected


def test_invalid_requirement_type_rejects():
    with pytest.raises(ContractError, match="FilterRequirement"):
        planner.candidates({})


def test_prediction_that_meets_requested_mask_has_clear_status():
    req = replace(_wifi(), topology="parallel_coupled_bandpass", prototype="chebyshev", order=3,
                  min_return_loss_db=1., max_insertion_loss_db=20., stopbands=())
    row = planner.candidates(req)[0]
    assert row["status"] == "meets_mask_predicted"
    assert row["mask_failures"] == [] and "rejected" not in row
    assert row["objective"]["spec_satisfied"] is True


def test_candidate_delay_scalar_is_actual_maximum_window_variation():
    for row in _plans():
        if row.get("status") == "rejected":
            continue
        p = row["predicted"]
        assert p["group_delay_variation_s"] > 0
        assert p["group_delay_variation_s"] == max(p["group_delay_variation_per_window_s"])
    leading = next(row for row in _plans() if row.get("status") != "rejected")
    assert leading["predicted"]["group_delay_variation_s"] == pytest.approx(.9030368440704129e-9, abs=1e-18)


def test_tradeoffs_actual_wifi_predictions_expose_unmet_loss_without_false_infeasibility():
    req, rows = replace(_wifi(), max_insertion_loss_db=1.5), _plans()
    before = deepcopy(rows)
    report = planner.tradeoffs(req, rows)
    usable = [row for row in rows if row["status"] != "rejected"]
    expected = {"max_passband_il_db": min(row["predicted"]["max_passband_il_db"] for row in usable),
                "min_passband_rl_db": max(row["predicted"]["min_passband_rl_db"] for row in usable),
                "min_stopband_attenuation_db": max(row["predicted"]["min_stopband_attenuation_db"] for row in usable)}
    for metric, value in expected.items():
        target = report["targets"][metric]
        assert target["best_predicted"] == value
        assert target["best_candidate"]["design_revision"] in {row["design_revision"] for row in usable}
    assert expected["max_passband_il_db"] == pytest.approx(3.1216953959616283, abs=1e-9)
    assert report["targets"]["max_passband_il_db"]["requested"] == 1.5
    assert report["targets"]["max_passband_il_db"]["no_candidate_meets"] is True
    assert report["targets"]["min_passband_rl_db"]["no_candidate_meets"] is True
    assert report["targets"]["min_stopband_attenuation_db"]["no_candidate_meets"] is False
    assert report["status"] == "needs_tuning" and report["any_candidate_meets_all_targets"] is False
    assert {"max_passband_il_db", "min_passband_rl_db"} <= set(report["unmet_targets"])
    assert "no candidate meets this target" in " ".join(report["messages"])
    assert "not optimized bounds" in " ".join(report["limitations"])
    assert rows == before
    assert planner.tradeoffs(req, rows) == report
    json.dumps(report, allow_nan=False)


def test_tradeoff_knob_comparisons_are_matched_and_numerically_derived():
    rows = _plans()
    report = planner.tradeoffs(_wifi(), rows)
    by_revision = {row.get("design_revision"): row for row in rows}
    for knob in report["knob_tradeoffs"]:
        assert knob["status"] == "compared" and knob["comparisons"]
        for comparison in knob["comparisons"]:
            a, b = comparison["from"], comparison["to"]
            assert a["prototype"] == b["prototype"]
            if knob["knob"] == "order":
                assert a["topology"] == b["topology"] and a["order"] < b["order"]
            else:
                assert a["order"] == b["order"] and a["topology"] != b["topology"]
            for metric, delta in comparison["delta"].items():
                assert delta == by_revision[b["design_revision"]]["predicted"][metric] - by_revision[a["design_revision"]]["predicted"][metric]


def test_summary_is_additive_and_plans_only_once(monkeypatch):
    rows, calls = _plans(), []
    def once(req):
        calls.append(req)
        return rows
    monkeypatch.setattr(planner, "candidates", once)
    report = planner.summarize(_wifi())
    assert calls == [_wifi()]
    assert report["candidates"] is rows and isinstance(report["candidates"], list)
    assert report["tradeoffs"] == planner.tradeoffs(_wifi(), rows)


def _synthetic_row(label, il, rl, stops, *, status="needs_tuning"):
    """Synthetic summaries test aggregation only; these are not solver results."""
    return {"topology": "hairpin_bandpass", "prototype": "chebyshev", "order": 3,
            "design_revision": label, "score": 1., "status": status,
            "predicted": {"fidelity": "circuit", "max_passband_il_db": il, "min_passband_rl_db": rl,
                          "min_stopband_attenuation_db": min(stops) if stops else None,
                          "area_m2": .0003, "length_m": .03,
                          "stopbands": [{"f_low_hz": f, "f_high_hz": f, "min_attenuation_db": value}
                                        for f, value in zip((5.4e9, 6.2e9), stops)]}}


def test_independent_extrema_and_stopband_targets_do_not_imply_one_passing_candidate():
    req = replace(_wifi(), max_insertion_loss_db=1.5,
                  stopbands=(StopbandRequirement(5.4e9, 5.4e9, 20.), StopbandRequirement(6.2e9, 6.2e9, 40.)))
    rows = [_synthetic_row("synthetic-a", 1., 10., [25., 35.]),
            _synthetic_row("synthetic-b", 2., 20., [15., 45.])]
    report = planner.tradeoffs(req, rows)
    assert report["targets"]["max_passband_il_db"]["best_candidate"]["design_revision"] == "synthetic-a"
    assert report["targets"]["min_passband_rl_db"]["best_candidate"]["design_revision"] == "synthetic-b"
    assert all(band["no_candidate_meets"] is False for band in report["stopbands"])
    assert report["targets"]["min_stopband_attenuation_db"]["requested"] is None
    assert report["targets"]["min_stopband_attenuation_db"]["no_candidate_meets"] is True
    assert report["any_candidate_meets_all_targets"] is False
    assert report["knob_tradeoffs"][0]["status"] == "not_compared"
    assert report["knob_tradeoffs"][1]["status"] == "not_compared"


def test_stopband_summary_matches_frequency_bounds_when_requirement_is_reordered():
    req = replace(_wifi(), min_return_loss_db=1., stopbands=tuple(reversed(_wifi().stopbands)))
    rows = [_synthetic_row("synthetic-pass", 1., 20., [35., 45.])]
    report = planner.tradeoffs(req, rows)
    assert [band["best_predicted"] for band in report["stopbands"]] == [45., 35.]
    assert report["any_candidate_meets_all_targets"] is True
    assert not report["unmet_targets"] and not report["unassessed_targets"]


def test_delay_only_miss_and_missing_delay_are_explicit_summary_targets():
    req = replace(_wifi(), min_return_loss_db=1., stopbands=(), group_delay_variation_max_s=.1e-9)
    row = _synthetic_row("synthetic-delay", 1., 20., [])
    row["predicted"]["group_delay_variation_s"] = .9e-9
    report = planner.tradeoffs(req, [row])
    assert report["unmet_targets"] == ["group_delay_variation_s"]
    assert report["targets"]["group_delay_variation_s"]["unit"] == "s"
    assert report["any_candidate_meets_all_targets"] is False
    row["predicted"]["group_delay_variation_s"] = None
    report = planner.tradeoffs(req, [row])
    assert report["unassessed_targets"] == ["group_delay_variation_s"]
    assert report["any_candidate_meets_all_targets"] is False


def test_reporting_precision_removes_last_bit_noise_without_changing_ranking_rule():
    first, second = 11.76168660479754, 11.761686604797536
    assert first != second and planner._reported(first) == planner._reported(second)
    rows = _plans()
    expected = sorted(rows, key=lambda row: (row["score"] is None, row["score"] or math.inf,
                                           row["topology"] or "", row["prototype"] or "", row["order"] or 0))
    assert rows == expected


def test_reporting_preserves_exact_mask_coordinates_for_summary_evidence_joins():
    frequency = 5.400123456789123e9
    req = replace(_wifi(), min_return_loss_db=1., stopbands=(StopbandRequirement(frequency, frequency, 30.),))
    row = _synthetic_row("synthetic-exact-mask", 1., 20., [35.])
    row["predicted"]["stopbands"][0].update(f_low_hz=frequency, f_high_hz=frequency)
    reported = planner._reported(row)
    assert reported["predicted"]["stopbands"][0]["f_low_hz"] == frequency
    result = planner.tradeoffs(req, [reported])
    assert result["stopbands"][0]["best_predicted"] == 35.
    assert result["any_candidate_meets_all_targets"] is True


def test_tradeoffs_ignore_hard_rejected_predictions_and_do_not_trust_stale_status():
    req = replace(_wifi(), max_insertion_loss_db=1.5)
    row = _synthetic_row("synthetic-realistic", 3., 10., [25., 45.], status="meets_mask_predicted")
    rejected = {**_synthetic_row("synthetic-rejected", .1, 100., [100., 100.]),
                "status": "rejected", "rejected": "synthetic DRC failure"}
    report = planner.tradeoffs(req, [row, rejected])
    assert report["predicted_candidate_count"] == 1 and report["rejected_candidate_count"] == 1
    assert report["targets"]["max_passband_il_db"]["best_predicted"] == 3.
    assert report["any_candidate_meets_all_targets"] is False


@pytest.mark.parametrize("rows", [[], [{"status": "rejected", "rejected": "no substrate", "predicted": {}}]])
def test_no_evaluable_candidates_report_unknown_instead_of_invented_bounds(rows):
    report = planner.tradeoffs(replace(_wifi(), max_insertion_loss_db=1.5), rows)
    assert report["status"] == "no_evaluable_candidates"
    assert report["any_candidate_meets_all_targets"] is None
    assert report["unmet_targets"] == [] and report["unassessed_targets"]
    assert all(target["best_predicted"] is None and target["no_candidate_meets"] is None for target in report["targets"].values())


def test_unspecified_targets_and_a_predicted_passing_row_are_explicit():
    req = replace(_wifi(), max_insertion_loss_db=None, min_return_loss_db=1., stopbands=())
    report = planner.tradeoffs(req, [_synthetic_row("synthetic-pass", 3., 10., [])])
    assert report["status"] == "meets_mask_predicted" and report["any_candidate_meets_all_targets"] is True
    assert report["targets"]["max_passband_il_db"]["assessment"] == "unspecified"
    assert report["targets"]["max_passband_il_db"]["best_predicted"] == 3.
    assert report["targets"]["min_stopband_attenuation_db"]["assessment"] == "unspecified"
    assert report["unmet_targets"] == []


def test_tradeoffs_validate_input_types():
    with pytest.raises(ContractError):
        planner.tradeoffs({}, [])
    with pytest.raises(ContractError):
        planner.tradeoffs(_wifi(), {})


@pytest.mark.parametrize("default", [False, True])
def test_l12_05_planner_ripple_only_miss_status_and_tradeoffs(default):
    assumptions = ({"field": "ripple_db", "value": .01, "source": "default"},) if default else ()
    req = FilterRequirement("lowpass", passband_high_hz=2.45e9, ripple_db=.01,
                            min_return_loss_db=.1, max_insertion_loss_db=10., prototype="chebyshev", order=3,
                            topology="stepped_impedance_lowpass", substrate=Substrate("review", 3.48, .0037, .0008),
                            assumptions=assumptions)
    summary = planner.summarize(req)
    row, report = summary["candidates"][0], summary["tradeoffs"]
    assert "rejected" not in row
    assert row["predicted"]["passband_il_variation_db"] == pytest.approx(.09070871527268227, abs=1e-10)
    target = report["targets"]["passband_il_variation_db"]
    assert target["best_predicted"] == row["predicted"]["passband_il_variation_db"]
    assert target["synthesis_input_db"] == .01 and target["unit"] == "dB"
    assert target["enforced"] is not default
    assert report["any_candidate_meets_all_targets"] is default
    if default:
        assert row["status"] == "meets_mask_predicted" and row["mask_failures"] == []
        assert row["score"] == 0.
        assert target["requested"] is None and target["no_candidate_meets"] is None
        assert report["unmet_targets"] == []
        assert "synthesis input only" in " ".join(report["messages"])
    else:
        assert row["status"] == "needs_tuning" and row["score"] > 0.
        assert len(row["mask_failures"]) == 1 and "ripple" in row["mask_failures"][0]
        assert target["requested"] == .01 and target["no_candidate_meets"] is True
        assert report["unmet_targets"] == ["passband_il_variation_db"]
        assert "passband_il_variation_db" in " ".join(report["messages"])


def test_tradeoffs_require_ripple_evidence_only_when_physical_acceptance_is_requested():
    req = replace(_wifi(), min_return_loss_db=1., stopbands=(), assumptions=())
    row = _synthetic_row("synthetic-missing-ripple", 1., 20., [], status="meets_mask_predicted")
    report = planner.tradeoffs(req, [row])
    assert report["any_candidate_meets_all_targets"] is False
    assert report["unassessed_targets"] == ["passband_il_variation_db"]
    default = replace(req, assumptions=({"field": "ripple_db", "source": "default"},))
    report = planner.tradeoffs(default, [row])
    assert report["any_candidate_meets_all_targets"] is True
    assert report["unassessed_targets"] == []
