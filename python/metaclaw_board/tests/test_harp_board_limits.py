"""Board readers report the limits stored in each native record; they never judge by their own constants.

Board limit set layout-em-board-limits/2 (owner, 2026-11-14) raises only the complex-S mesh limit to 0.05.
A record judged under /1 keeps its stored 0.03 limit and verdict; RFIC records keep 0.03.
Synthetic records only; no solver is run.
"""
from metaclaw_board import harp_input, harp_summary

V1 = "layout-em-board-limits/1: mesh ratio 0.5; complex-S mesh <=0.03, ..."
V2 = "layout-em-board-limits/2: mesh ratio 0.5; complex-S mesh <=0.05, ..."


def record(mesh, mesh_limit, limit_set, *, passed, sigma=1.00001689, **overrides):
    convergence = {"schema": "metahz.layout-em-convergence/2", "passed": passed,
                   "mesh_max_complex_s_delta": mesh, "mesh_limit": mesh_limit,
                   "time_window_max_complex_s_delta": 2.6e-4, "time_window_limit": 0.01,
                   "boundary_max_complex_s_delta": 1.2e-5, "boundary_limit": 0.02,
                   "field_energy_tail_ratio": 1e-7, "field_energy_tail_limit": 1e-5,
                   "reciprocity_max_complex_s_delta": 1e-15, "reciprocity_limit": 0.01,
                   "incident_condition_max": 2.0, "incident_condition_limit": 1e8,
                   "refinement_factor": 0.5, "window_fraction": 0.75}
    convergence.update(overrides)
    return {"status": "completed", "limit_set": limit_set, "convergence": convergence,
            "passivity": {"max_singular_value": sigma, "limit": 1.001, "passed": sigma <= 1.001}}


def names(checks):
    return [c["name"] for c in checks]


def test_board_v2_record_passes_at_0_0445_and_reports_its_own_limit():
    for mesh in (0.0445, 0.0376, 0.05):
        meta = record(mesh, 0.05, V2, passed=True)
        out = harp_summary.summary(meta)
        assert out["failed_checks"] == []
        assert out["refinement"] == {"delta": mesh, "limit": 0.05}
        mesh_check = out["checks"][0]
        assert (mesh_check["value"], mesh_check["limit"], mesh_check["passed"]) == (mesh, 0.05, True)
        assert harp_input.failed_checks(meta) == []


def test_board_v2_record_fails_above_0_05():
    meta = record(0.0501, 0.05, V2, passed=False)
    assert names(harp_summary.failed_checks(meta)) == ["mesh_max_complex_s_delta"]
    assert harp_input.failed_checks(meta) == [
        "HARP check failed: mesh_max_complex_s_delta=0.0501, limit=0.05"]


def test_stored_v1_board_record_keeps_its_0_03_verdict():
    meta = record(0.0445, 0.03, V1, passed=False)
    assert names(harp_summary.failed_checks(meta)) == ["mesh_max_complex_s_delta"]
    assert harp_input.failed_checks(meta) == [
        "HARP check failed: mesh_max_complex_s_delta=0.0445, limit=0.03"]


def test_rfic_record_at_0_0445_still_fails_at_0_03():
    meta = record(0.0445, 0.03, "layout-em-convergence/2: ...", passed=False, sigma=1.0)
    meta["passivity"]["limit"] = 1.0000000001
    assert names(harp_summary.failed_checks(meta)) == ["mesh_max_complex_s_delta"]


def test_board_v2_record_failing_another_check_still_fails():
    for name, value in (("time_window_max_complex_s_delta", 0.0101),
                        ("boundary_max_complex_s_delta", 0.0201),
                        ("field_energy_tail_ratio", 1.01e-5),
                        ("reciprocity_max_complex_s_delta", 0.0101),
                        ("incident_condition_max", 1.01e8)):
        meta = record(0.0445, 0.05, V2, passed=False, **{name: value})
        assert names(harp_summary.failed_checks(meta)) == [name]
        assert len(harp_input.failed_checks(meta)) == 1
    active = record(0.0445, 0.05, V2, passed=True, sigma=1.0011)
    assert names(harp_summary.failed_checks(active)) == ["max_singular_value"]
    assert harp_input.failed_checks(active) == [
        "HARP check failed: max_singular_value=1.0011, limit=1.001"]
