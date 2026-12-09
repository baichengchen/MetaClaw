"""WEB-069: ``POST boards/<id>/harp-result`` summarises one completed HARP layout result for the board page.

Magnitude and phase come from the native samples unchanged; every check of the stated board limit set
(layout-em-board-limits/2) is judged against that set, and the verdicts agree with the convergence verdict.
A check without a value, a stated limit or a matching stored limit is "not available" (``passed: None``),
never passed. Synthetic records only; no solver is run.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from metaclaw_board import harp_summary

pytest.importorskip("numpy")

V2 = ("layout-em-board-limits/2: mesh ratio 0.5; complex-S mesh <=0.05, boundary <=0.02, time-window <=0.01; "
      "field-energy tail <=1e-5; reciprocity <=0.01; incident condition <=1e8; max singular value <=1.001")
V1 = V2.replace("layout-em-board-limits/2", "layout-em-board-limits/1").replace("<=0.05", "<=0.03")
RFIC = ("layout-em-convergence/2: mesh ratio 0.5; complex-S mesh <=0.03, boundary <=0.02, time-window <=0.01; "
        "field-energy tail <=1e-5; reciprocity <=0.01; max singular value <=1.0000000001")
FREQS = [1e9, 2e9, 3e9]
S = [[[{"re": 0.1, "im": -0.2}, {"re": 0.7, "im": 0.6}], [{"re": 0.7, "im": 0.6}, {"re": -0.05, "im": 0.0}]],
     [[{"re": 0.0, "im": 0.3}, {"re": 0.9, "im": 0.0}], [{"re": 0.9, "im": 0.0}, {"re": 0.2, "im": 0.2}]],
     [[{"re": -0.1, "im": 0.0}, {"re": 0.0, "im": -0.95}], [{"re": 0.0, "im": -0.95}, {"re": 0, "im": 0}]]]
NAMES = ["mesh_max_complex_s_delta", "time_window_max_complex_s_delta", "boundary_max_complex_s_delta",
         "field_energy_tail_ratio", "reciprocity_max_complex_s_delta", "incident_condition_max", "max_singular_value"]


def result(limit_set=V2, mesh=0.0207, mesh_limit=0.05, passed=True, sigma=1.00005, **overrides):
    convergence = {"schema": "metahz.layout-em-convergence/2", "passed": passed,
                   "mesh_max_complex_s_delta": mesh, "mesh_limit": mesh_limit,
                   "time_window_max_complex_s_delta": 3.5e-4, "time_window_limit": 0.01,
                   "boundary_max_complex_s_delta": 3e-5, "boundary_limit": 0.02,
                   "field_energy_tail_ratio": 6.9e-7, "field_energy_tail_limit": 1e-05,
                   "reciprocity_max_complex_s_delta": 1e-15, "reciprocity_limit": 0.01,
                   "incident_condition_max": 1.00000002, "incident_condition_limit": 100000000.0,
                   "refinement_factor": 0.5, "window_fraction": 0.75}
    convergence.update(overrides)
    dataset = {"schema": "metahz.layout-em-dataset/2", "engine": "harp_fdtd", "frequencies_hz": FREQS, "s": S,
               "limit_set": limit_set, "convergence": convergence,
               "passivity": {"max_singular_value": sigma, "limit": 1.001, "passed": sigma <= 1.001},
               "reference_ohms": [50.0, 50.0], "wave_convention": "power-rms:+jwt", "elapsed_seconds": 1460.36,
               "mesh_levels": [{"cells_xyz": [213, 127, 38], "cells": 1027938, "time_steps": 30981},
                               {"cells_xyz": [399, 224, 48], "cells": 4290048, "time_steps": 61961}],
               "resources": {"device_name": "Fixture GPU", "device_runs": [{}, {}, {}, {}]},
               "source_input": {"schema": "metahz.layout-em-input/2", "settings": {"device": "cuda:0"},
                                "ports": [{"id": "P1", "kind": "pad"}, {"id": "P2", "kind": "pad"}]},
               "limitations": ["Fixture limitation."], "physical_qualified": False}
    return {"schema": "metaclaw.layout-em-result/1", "status": "completed", "physical_qualified": False,
            "dataset": dataset}


def summarise(res):
    return harp_summary.board_result({"net": "RF", "job_id": "0123456789abcdef01234567",
                                      "client_request_id": "board-fixture", "result": res})


def by_name(out):
    return {c["name"]: c for c in out["checks"]}


def test_stated_limits_are_read_from_the_board_set_text():
    assert harp_summary.stated_limits(V2) == {
        "mesh_max_complex_s_delta": 0.05, "time_window_max_complex_s_delta": 0.01,
        "boundary_max_complex_s_delta": 0.02, "field_energy_tail_ratio": 1e-5,
        "reciprocity_max_complex_s_delta": 0.01, "incident_condition_max": 1e8, "max_singular_value": 1.001}
    assert harp_summary.stated_limits(V1)["mesh_max_complex_s_delta"] == 0.03


def test_passing_record_gives_magnitude_phase_and_every_check_passed():
    out = summarise(result())
    assert out["schema"] == "metaclaw.board-harp-result/1" and out["ok"] is True and out["solver"] == "harp"
    assert (out["net"], out["job_id"], out["client_request_id"]) == ("RF", "0123456789abcdef01234567",
                                                                     "board-fixture")
    assert out["physical_qualified"] is False and out["converged"] is True
    assert [c["name"] for c in out["checks"]] == NAMES
    assert all(c["passed"] is True and c["value"] is not None and c["limit"] is not None for c in out["checks"])
    assert out["failed_checks"] == [] and out["limit_set"] == V2
    assert by_name(out)["mesh_max_complex_s_delta"]["limit"] == 0.05
    # Native samples unchanged; display arrays computed from them.
    assert out["freqs"] == FREQS
    assert out["s"][0][0][1] == [0.7, 0.6] and out["s"][2][1][1] == [0.0, 0.0]
    display = out["display"]
    assert display["schema"] == "metaclaw.board-s-display/1" and display["ports"] == out["ports"]
    assert display["magnitude_db"][1][0][1] == pytest.approx(20 * math.log10(0.9))
    assert display["phase_deg"][2][0][1] == pytest.approx(-90.0)
    assert display["magnitude_floored"][2][1][1] is True
    assert out["device_label"] == "GPU (cuda:0, Fixture GPU)" and out["number_of_runs"] == 4
    assert out["worker_elapsed_s"] == 1460.36 and out["wall_s"] is None
    assert [m["name"] for m in out["mesh"]] == ["base", "half-step"] and out["mesh"][0]["time_steps"] == 30981
    assert out["warnings"] == ["Fixture limitation."]


def test_failing_check_fails_and_matches_the_failed_verdict():
    out = summarise(result(mesh=0.0501, passed=False))
    assert out["converged"] is False
    assert [c["name"] for c in out["failed_checks"]] == ["mesh_max_complex_s_delta"]
    assert all(c["passed"] is True for c in out["checks"] if c["name"] != "mesh_max_complex_s_delta")


def test_missing_value_is_not_available_and_a_native_pass_is_not_kept():
    res = result()
    del res["dataset"]["convergence"]["field_energy_tail_ratio"]
    out = summarise(res)
    tail = by_name(out)["field_energy_tail_ratio"]
    assert (tail["value"], tail["limit"], tail["passed"]) == (None, 1e-5, None)
    assert out["converged"] is False and out["failed_checks"] == []
    assert any("no field energy tail value" in w for w in out["warnings"])
    assert any("reported as not converged" in w for w in out["warnings"])


def test_missing_passivity_value_is_not_available():
    res = result()
    res["dataset"]["passivity"] = {"limit": 1.001, "passed": True}
    out = summarise(res)
    assert by_name(out)["max_singular_value"]["passed"] is None and out["converged"] is True


def test_stored_limit_differing_from_the_stated_set_is_not_available():
    out = summarise(result(mesh_limit=0.08, mesh=0.07, passed=True))
    mesh = by_name(out)["mesh_max_complex_s_delta"]
    assert (mesh["limit"], mesh["passed"]) == (0.05, None)
    assert out["converged"] is False


def test_v1_record_is_judged_by_its_own_stated_set():
    out = summarise(result(limit_set=V1, mesh=0.0445, mesh_limit=0.03, passed=False))
    assert by_name(out)["mesh_max_complex_s_delta"]["passed"] is False and out["converged"] is False


def test_non_board_limit_set_judges_nothing():
    out = summarise(result(limit_set=RFIC, mesh_limit=0.03))
    assert all(c["passed"] is None and c["limit"] is None for c in out["checks"])
    assert out["failed_checks"] == [] and out["converged"] is False
    assert any("is not a board limit set" in w for w in out["warnings"])


def test_native_fail_with_every_check_passing_keeps_the_failed_verdict():
    out = summarise(result(passed=False))
    assert out["converged"] is False and any("native verdict is kept" in w for w in out["warnings"])


def test_passivity_verdict_disagreeing_with_its_value_is_not_available():
    res = result()
    res["dataset"]["passivity"]["passed"] = False
    out = summarise(res)
    assert by_name(out)["max_singular_value"]["passed"] is None


def test_failing_passivity_is_failed_and_warned():
    out = summarise(result(sigma=1.0011))
    assert [c["name"] for c in out["failed_checks"]] == ["max_singular_value"]
    assert out["converged"] is True
    assert any("not ready for circuit export" in w for w in out["warnings"])


def test_base_only_and_unreported_verdicts_are_null():
    res = result()
    res["dataset"]["discretization"] = "base_only"
    assert summarise(res)["converged"] is None
    res = result()
    del res["dataset"]["convergence"]["passed"]
    assert summarise(res)["converged"] is None


def test_refusals():
    good = result()
    for broken in ({"schema": "other"}, {"status": "running"}, {"physical_qualified": True}):
        res = copy.deepcopy(good)
        res.update(broken)
        with pytest.raises(ValueError):
            summarise(res)
    for key, value in (("engine", "other"), ("frequencies_hz", [2e9, 1e9, 3e9]), ("s", S[:2]),
                       ("s", [[[{"re": True, "im": 0}] * 2] * 2] * 3)):
        res = copy.deepcopy(good)
        res["dataset"][key] = value
        with pytest.raises(ValueError):
            summarise(res)
    res = copy.deepcopy(good)
    res["dataset"]["s"][0][0][0] = {"re": float("nan"), "im": 0.0}
    with pytest.raises(ValueError):
        summarise(res)
    with pytest.raises(ValueError):
        harp_summary.board_result({"net": "RF", "job_id": "j", "client_request_id": "c"})
    with pytest.raises(ValueError):
        harp_summary.board_result({"net": "", "job_id": "j", "client_request_id": "c", "result": good})


# The site decodes this service output (demos/metaRayBan_antenna/site/tests/board-studio-harp-result-summary.test.ts).
SITE_FIXTURE = (Path(__file__).resolve().parents[3] / "demos" / "metaRayBan_antenna" / "site" / "tests" / "fixtures"
                / "board-harp-result-summary.json")


def contract_cases():
    """Synthetic results and this service's summaries of them, as the site's decoder receives them."""
    passed = result()
    missing = result()
    del missing["dataset"]["convergence"]["field_energy_tail_ratio"]
    return {"note": "Synthetic contract fixture written by python/metaclaw_board/tests/test_harp_result_route.py "
                    "(contract_cases); not a solver result.",
            "cases": {name: {"result": res, "summary": summarise(res)}
                      for name, res in (("passed", passed), ("missing_value", missing))}}


def test_site_contract_fixture_matches_this_service():
    if not SITE_FIXTURE.is_file():
        pytest.skip("site checkout absent")
    assert json.loads(SITE_FIXTURE.read_text(encoding="utf-8")) == json.loads(json.dumps(contract_cases()))


def test_worker_route(tmp_path):
    pytest.importorskip("shapely")
    from metaclaw_board.tests.test_worker import PipeWorker
    worker = PipeWorker(tmp_path / "board-data")
    try:
        caps = worker.request("GET", "capabilities")
        assert caps["harp"]["result_route"] == "boards/<id>/harp-result"
        assert caps["harp"]["result_schema"] == "metaclaw.board-harp-result/1"
        board = worker.upload()["id"]
        body = {"net": "RF", "job_id": "0123456789abcdef01234567", "client_request_id": "board-fixture",
                "result": result()}
        out = worker.request("POST", f"boards/{board}/harp-result", body)
        assert out["converged"] is True and [c["passed"] for c in out["checks"]] == [True] * 7
        worker.request("POST", f"boards/{board}/harp-result", {**body, "extra": 1}, status=400)
        worker.request("POST", "boards/ffffffffffffffffffffffff/harp-result", body, status=404)
    finally:
        worker.close()
