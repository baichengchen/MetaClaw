from copy import deepcopy
import json

import pytest

from metaclaw_board import hybrid_census as census
from metaclaw_board.hybrid_plan import split
from metaclaw_board.tests.test_hybrid_plan import request


def test_authored_classifications_and_frozen_go_predicate():
    assert census.classify("/E1/SW_C", "RF") == census.RF
    assert census.classify("NetC15_1", named_rf=["NetC15_1"]) == census.RF
    assert census.classify("/E1/ANT_FEED") == census.RF
    assert census.classify("/E1/3V3_E") == census.SUPPLY
    assert census.classify("AGND", "RF") == census.GROUND
    assert census.classify("CLK_A", "CLK") == census.CONTROL

    def board(name, count, qualify):
        return {"id": name, "nets": [
            {"class": census.RF, "port_count": 2, "qualifies": i < qualify,
             "reason": None if i < qualify else "no_uniform_run"} for i in range(count)]}

    assert census.count_results([board("one", 4, 1)])[1]
    assert not census.count_results([board("one", 5, 1), board("empty", 0, 0)])[1]
    assert census.count_results([board("one", 40, 3), board("two", 40, 2)])[1]


def test_mesh_horizons_and_mirror_box_cost_deduplication():
    source = request()
    plan = split(source)
    result = census._measure(source, plan)
    assert len(result["boxes"]) == 2
    assert result["unique_boxes"] == 1
    first, second = result["boxes"]
    assert second["identical_to"] == first["id"]
    assert result["full"]["duration_ns"] == .6
    assert result["box_cell_steps_0_6_ns"] == max(box["short"]["cell_steps"] for box in (first, second))
    assert result["box_cell_steps_2_4_ns"] == max(box["long"]["cell_steps"] for box in (first, second))
    assert result["ratio_2_4_ns"] == pytest.approx(4 * result["ratio_0_6_ns"], rel=.001)
    assert result["removed_run_length_mm"] == pytest.approx(16.7)
    assert result["runs"][0]["launch_gap_mm"] == pytest.approx(12.3)

    altered = deepcopy(plan["boxes"][1]["request"])
    altered["input"]["ports"][0]["reference_ohms"] = 75
    assert census._box_key(altered) != census._box_key(plan["boxes"][0]["request"])


def test_calibration_uses_matching_record_durations(tmp_path, monkeypatch):
    source = request()
    plan = split(source)

    def write(name, value, duration=None):
        value = deepcopy(value)
        if duration is not None:
            value["input"]["settings"]["duration_ns"] = duration
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    seen = []

    def cost(document, duration, probes):
        assert document["input"]["settings"]["duration_ns"] == duration
        seen.append(duration)
        return {"cell_steps": round(duration * (150 if not any(probes) else 50))}

    monkeypatch.setattr(census, "_cost", cost)
    monkeypatch.setattr(census, "MEASURED_COST", 130)
    full = [write("full-a0", source, .3), write("full-a1", source, .6)]
    box_paths = [write(row["id"], row["request"], 2.4) for row in plan["boxes"]]
    plan_path = write("plan", plan)
    assert census.calibration(full, plan_path, box_paths)["passed"]
    assert seen == [.3, .6, 2.4, 2.4]
    assert not census.calibration(full[1:], plan_path, box_paths)["passed"]
