"""The Board planner forwards an optional native fixture block verbatim."""
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="Board service requires numpy")
pytest.importorskip("shapely", reason="Board service requires shapely")

from metaclaw_board import service

from .test_worker import PipeWorker, plan_body


SOURCE = Path(__file__).parent / "fixtures" / "fx_line.kicad_pcb"
PAYLOAD = {"net": "RF", "maximum_wall_seconds": 604800, "maximum_artifact_bytes": 1 << 30,
           "settings": {"device": "cpu", "max_cell_mm": 1}}
SCHEMA = "metaclaw.layout-em-deembed/1"
FIXTURE = {"schema": SCHEMA, "passivity_tolerance": 0.001, "ports": [
    {"id": "P1", "toward": "+x", "shift_mm": 0.2, "feed_bounds_mm": [10, 10.3, -6.1, -5.9],
     "line": {"z0_ohms": 50, "eps_eff": 1.8, "loss_db_per_m": 0}},
    {"id": "P2", "toward": "-x", "shift_mm": 0.3, "feed_bounds_mm": [19.6, 20, -6.1, -5.9],
     "line": {"z0_ohms": 46, "eps_eff": 1.9, "loss_db_per_m": 8}},
]}


@pytest.mark.parametrize("version", (2, 4))
def test_exact_fixture_payload_is_added_to_the_native_input_with_its_own_plan_identity(tmp_path, version):
    app = service.App(SOURCE)
    request = {**PAYLOAD, "input_schema": f"metahz.layout-em-input/{version}"}
    plain = app.harp_plan(request, tmp_path)
    shifted = app.harp_plan({**request, "deembed": FIXTURE}, tmp_path)
    assert plain["admissible"] and shifted["admissible"], shifted["violations"]
    assert shifted["client_request_id"] != plain["client_request_id"]
    assert shifted["request"]["input"]["deembed"] == FIXTURE
    assert {k: v for k, v in shifted["request"]["input"].items() if k != "deembed"} == plain["request"]["input"]
    assert shifted["cost"] == plain["cost"]


@pytest.mark.parametrize("value", (None, [], {"schema": "other/1"}))
def test_invalid_request_is_refused_instead_of_planning_the_raw_gap_ports(tmp_path, value):
    result = service.App(SOURCE).harp_plan({**PAYLOAD, "deembed": value}, tmp_path)
    assert not result["admissible"] and result["request"] is None
    assert result["violations"] == [f"deembed must be an object with schema {SCHEMA}"]


def test_real_board_worker_pipe_preserves_the_opt_in_fixture_payload(tmp_path):
    worker = PipeWorker(tmp_path / "board-data")
    try:
        route = "boards/" + worker.upload()["id"] + "/harp-plan"
        payload = plan_body(settings={"device": "cpu", "max_cell_mm": 1}, deembed=FIXTURE)
        plan = worker.request("POST", route, payload)
        assert plan["admissible"], plan["violations"]
        assert plan["request"]["input"]["deembed"] == FIXTURE
    finally:
        worker.close()
