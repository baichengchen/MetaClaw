"""Plan with the eligibility of the layout worker selected by the Rust host."""
import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("shapely")

from metaclaw_board import harp_cost
from metaclaw_board.service import BoardService

CAPABILITY = "windows_pg1_idle_group_v1"
CAPABILITIES = "/api/board/capabilities"
BOARDS = "/api/board/boards"
FIXTURE = Path(__file__).parent / "fixtures" / "fx_line.kicad_pcb"
ABSENT = object()


@pytest.mark.parametrize("input_schema", ["metahz.layout-em-input/2", "metahz.layout-em-input/4"])
@pytest.mark.parametrize("groups", [(56, 56), (56,)])
def test_board_cpu_plan_requires_the_selected_worker_handshake(tmp_path, monkeypatch, input_schema, groups):
    worker = BoardService(tmp_path)
    topology_calls = []

    def legacy_host(group_placement=None):
        topology_calls.append(group_placement)
        return harp_cost.host_topology(list(groups), group_placement=group_placement is True)

    monkeypatch.setattr(harp_cost, "local_host", legacy_host)
    uploaded = worker.dispatch("POST", BOARDS, FIXTURE.read_bytes(), "application/octet-stream")
    route = f"{BOARDS}/{uploaded['id']}/harp-plan"
    input_body = {"net": "RF", "band": [1e8, 2e10], "settings": {"device": "cpu"},
                  "input_schema": input_schema, "maximum_wall_seconds": 50000,
                  "maximum_artifact_bytes": 64 << 20}

    def post(payload):
        return worker.dispatch("POST", route, json.dumps(payload).encode(), "application/json")

    def admit(placement=ABSENT):
        body = {"host_limits": {"maximum_request_bytes": 32 << 20}}
        if placement is not ABSENT:
            body["board_cpu_group_placement"] = placement
        assert worker.dispatch("GET", CAPABILITIES, json.dumps(body).encode(), "application/json")["ready"]

    legacy = post(input_body)
    assert legacy["ok"] and legacy["request"]["input"]["schema"] == input_schema
    assert legacy["cost"]["cpu_schedule"]["group_placement"] is False
    assert post({**input_body, "board_cpu_group_placement": CAPABILITY}) == legacy
    admit("unknown_version")
    assert post(input_body) == legacy
    admit(CAPABILITY)
    eligible = post(input_body)
    assert eligible["request"] == legacy["request"]
    assert eligible["client_request_id"] == legacy["client_request_id"]
    assert eligible["cost"]["cell_steps_per_second"] == legacy["cost"]["cell_steps_per_second"]
    assert eligible["cost"]["cpu_schedule"]["group_placement"] is (len(groups) > 1)
    admit()
    assert post(input_body) == legacy
    assert topology_calls == [None, None, None, True, None]
