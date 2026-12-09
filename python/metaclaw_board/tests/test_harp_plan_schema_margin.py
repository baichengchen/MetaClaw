"""HARP-040: harp-plan exposes the multilayer /4 input, the region margin and the net diagnostics."""
import dataclasses
import json
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="Board service requires numpy")
pytest.importorskip("shapely", reason="Board service requires shapely")

from shapely.geometry import box

from metaclaw_board import harp_input, service
from metaclaw_board.solvers import harp

from .test_worker import PipeWorker, plan_body

FIXTURES = Path(__file__).parent / "fixtures"
PAYLOAD = {"net": "RF", "maximum_wall_seconds": 604800, "maximum_artifact_bytes": 1 << 30,
           "settings": {"device": "cpu", "max_cell_mm": 1}}
V2, V4 = "metahz.layout-em-input/2", "metahz.layout-em-input/4"
DIAGNOSTICS = "metaclaw.board-harp-plan-diagnostics/1"
# An opening in the B.Cu ground beside the fx_line trace (board frame), as in the planner tests.
OPENING = box(14, 5.9, 15, 6.2)
FACES = {"F.Cu": 0.324, "B.Cu": 0.035, "In2.Cu": -0.5}


@pytest.fixture
def app():
    return service.App(FIXTURES / "fx_line.kicad_pcb")


def with_opening(app, margin=None, lower=False):
    """Replace the cached region by one whose reference plane has OPENING cut out of it.

    ``lower`` adds a copper layer below the reference, which a /2 plan would have to leave out.
    """
    region = app.selected_region("RF", margin)
    copper = {layer: dict(nets) for layer, nets in region.copper.items()}
    copper["B.Cu"]["GND"] = copper["B.Cu"]["GND"].difference(OPENING)
    if lower:
        copper["In2.Cu"] = {"GND": region.extent}
    key = "RF" if margin is None else ("RF", float(margin))
    app._regions[key] = dataclasses.replace(region, copper=copper)


@pytest.fixture
def lower_faces(monkeypatch):
    """fx_line has two copper layers; give the planner the face of the added lower layer."""
    real = harp._planar_reason
    monkeypatch.setattr(harp, "_planar_reason", lambda region, faces: real(region, FACES))


def test_default_plan_is_the_earlier_v2_request_and_now_reports_its_schema_margin_and_diagnostics(app, tmp_path):
    plan = app.harp_plan(PAYLOAD, tmp_path)
    named = app.harp_plan({**PAYLOAD, "input_schema": V2}, tmp_path)
    assert plan["admissible"] and plan == named                       # naming the default changes nothing
    assert plan["request"]["input"]["schema"] == plan["input_schema"] == V2
    region = app.selected_region("RF")
    assert plan["region_margin_mm"] == region.margin and plan["region_margin_source"] == "default"
    diagnostics = plan["diagnostics"]
    assert diagnostics["schema"] == DIAGNOSTICS == harp_input.PLAN_DIAGNOSTICS_SCHEMA
    assert diagnostics["units"] == "mm" and diagnostics["frame"] == "solver" and diagnostics["net"] == "RF"
    assert diagnostics["input_schema"] == V2 and diagnostics["region_margin_mm"] == region.margin
    for key in ("port_displacements", "barrel_displacements", "dropped_slivers", "reference_openings"):
        assert isinstance(diagnostics[key], list)
    assert diagnostics["reference_openings"] == []
    assert set(diagnostics["reference_covers_extent"]) == {"F.Cu", "B.Cu"}
    json.dumps(plan, allow_nan=False)


def test_v4_plan_builds_the_multilayer_native_input_with_its_own_identity(app, tmp_path):
    planar = app.harp_plan(PAYLOAD, tmp_path)
    stack = app.harp_plan({**PAYLOAD, "input_schema": V4}, tmp_path)
    assert stack["violations"] == [] and stack["admissible"]
    assert stack["diagnostics"]["reference_openings"] == []
    native = stack["request"]["input"]
    assert native["schema"] == stack["input_schema"] == stack["diagnostics"]["input_schema"] == V4
    assert "stackup" in native and "barrels" in native and "substrate" not in native
    assert {row["layer_id"] for row in native["polygons"]} == {"F.Cu", "B.Cu"}
    assert stack["client_request_id"] != planar["client_request_id"]
    assert stack["cost"] is not None and stack["region_margin_mm"] == planar["region_margin_mm"]


def test_v4_plans_a_reference_opening_and_reports_it_in_the_diagnostics(app, tmp_path):
    with_opening(app)
    stack = app.harp_plan({**PAYLOAD, "input_schema": V4}, tmp_path)
    assert stack["admissible"], stack["violations"]
    (opening,) = stack["diagnostics"]["reference_openings"]
    assert opening["layer"] == "B.Cu" and opening["area_mm2"] == pytest.approx(0.3)
    assert opening["center_mm"] == pytest.approx([14.5, -6.05])       # solver frame
    assert opening["distance_to_trace_mm"] == pytest.approx(0.625)


def test_v2_refusal_of_an_opening_over_lower_copper_names_both_exposed_remedies(app, tmp_path, lower_faces):
    with_opening(app, lower=True)
    planar = app.harp_plan(PAYLOAD, tmp_path)
    assert not planar["admissible"] and planar["request"] is None and planar["diagnostics"] is None
    assert planar["input_schema"] == V2 and planar["region_margin_source"] == "default"
    (reason,) = planar["violations"]
    assert reason.startswith("Cannot drop In2.Cu: ")
    assert f"Remedy: request the multilayer input {V4}" in reason
    assert "a region margin below 0.625 mm leaves out every opening" in reason
    assert f"(the margin is {planar['region_margin_mm']:g} mm)" in reason


def test_region_margin_changes_the_solve_region_the_request_and_the_identity(app, tmp_path):
    default = app.harp_plan(PAYLOAD, tmp_path)
    narrow = app.harp_plan({**PAYLOAD, "region_margin_mm": 0.8}, tmp_path)
    assert narrow["admissible"], narrow["violations"]
    assert narrow["region_margin_mm"] == narrow["diagnostics"]["region_margin_mm"] == 0.8
    assert narrow["region_margin_source"] == "request" and default["region_margin_mm"] > 0.8
    bounds = lambda plan: plan["request"]["input"]["substrate"]["bounds_mm"]      # xmin, xmax, ymin, ymax
    width = lambda plan: bounds(plan)[3] - bounds(plan)[2]
    wide = app.harp_plan({**PAYLOAD, "region_margin_mm": 3}, tmp_path)
    assert wide["admissible"], wide["violations"]
    assert width(narrow) < width(default) < width(wide)
    # The 0.55 mm trace plus the margin on both sides, to the common raster.
    assert width(narrow) == pytest.approx(0.55 + 2 * 0.8, abs=0.25)
    assert width(wide) == pytest.approx(0.55 + 2 * 3, abs=0.25)
    assert len({plan["client_request_id"] for plan in (narrow, default, wide)}) == 3
    assert narrow["client_request_id"] != default["client_request_id"]
    assert narrow == app.harp_plan({**PAYLOAD, "region_margin_mm": 0.8}, tmp_path)
    # The default region is neither replaced nor reused by a plan that names a margin.
    assert app.harp_plan(PAYLOAD, tmp_path) == default
    assert app.selected_region("RF").margin == default["region_margin_mm"]


def test_a_narrower_margin_is_the_remedy_of_a_v2_reference_opening_refusal(app, tmp_path, lower_faces):
    # The opening is 0.625 mm from the trace: a margin below that leaves it outside the solve region.
    with_opening(app, lower=True)
    assert not app.harp_plan(PAYLOAD, tmp_path)["admissible"]
    with_opening(app, 0.6, lower=True)
    region = app.selected_region("RF", 0.6)
    assert region.margin == 0.6 and harp._reference_openings(region, "B.Cu") == []
    assert harp._planar_reason(region, FACES) == ""
    narrow = app.harp_plan({**PAYLOAD, "region_margin_mm": 0.6}, tmp_path)
    assert narrow["region_margin_mm"] == 0.6 and narrow["region_margin_source"] == "request"
    # The added lower layer is not in fx_line's stack, so the request mapper still declines to place
    # it; what this test establishes is that the opening refusal is gone at the narrower margin.
    assert not any("opening" in text for text in narrow["violations"])
    assert all("reference covers 100.000% of the region" in text for text in narrow["violations"])


@pytest.mark.parametrize("update,text", [
    ({"input_schema": "metahz.layout-em-input/3"}, "input_schema must be one of"),
    ({"input_schema": 4}, "input_schema must be one of"),
    ({"input_schema": None}, "input_schema must be one of"),
    ({"region_margin_mm": 0}, "region_margin_mm must be finite and in [0.05, 50.0]"),
    ({"region_margin_mm": 0.049}, "region_margin_mm must be finite"),
    ({"region_margin_mm": 50.5}, "region_margin_mm must be finite"),
    ({"region_margin_mm": float("nan")}, "region_margin_mm must be finite"),
    ({"region_margin_mm": float("inf")}, "region_margin_mm must be finite"),
    ({"region_margin_mm": "1"}, "region_margin_mm must be finite"),
    ({"region_margin_mm": True}, "region_margin_mm must be finite"),
])
def test_unknown_schema_and_unusable_margin_are_refused_before_any_region_is_built(app, tmp_path, update, text):
    with pytest.raises(service.RequestError) as refusal:
        app.harp_plan({**PAYLOAD, **update}, tmp_path)
    assert text in str(refusal.value)
    assert len(app._regions) == 0 and list(tmp_path.iterdir()) == []


def test_plan_diagnostics_refuses_a_region_rastered_for_another_schema_or_without_a_margin():
    layers = {"net": "RF", "margin": 2.0, "input_schema": V2}
    assert harp_input.plan_diagnostics(layers, V2)["region_margin_mm"] == 2.0
    with pytest.raises(harp_input.BridgeError, match="different HARP input schema"):
        harp_input.plan_diagnostics(layers, V4)
    with pytest.raises(harp_input.BridgeError, match="Unsupported HARP layout input schema"):
        harp_input.plan_diagnostics(layers, "metahz.layout-em-input/3")
    for margin in (None, 0, -1, float("nan"), True, "2"):
        with pytest.raises(harp_input.BridgeError, match="no positive margin"):
            harp_input.plan_diagnostics(dict(layers, margin=margin), V2)
    with pytest.raises(harp_input.BridgeError, match="dropped_slivers must be a list of objects"):
        harp_input.plan_diagnostics(dict(layers, dropped_slivers=[1]), V2)


def test_worker_advertises_and_serves_the_schema_and_margin_over_its_pipe(tmp_path):
    worker = PipeWorker(tmp_path / "board-data")
    try:
        harp = worker.request("GET", "capabilities")["harp"]
        assert harp["planning_only"] is True and harp["input_schema"] == V2
        assert harp["input_schemas"] == [V2, V4] and harp["diagnostics_schema"] == DIAGNOSTICS
        assert harp["region_margin_mm"] == {"field": "region_margin_mm", "minimum": 0.05, "maximum": 50.0,
                                            "default": "region"}
        route = "boards/" + worker.upload()["id"] + "/harp-plan"
        plan = worker.request("POST", route, plan_body(input_schema=V4, region_margin_mm=1.5))
        assert plan["ok"] and plan["request"]["input"]["schema"] == plan["input_schema"] == V4
        assert plan["region_margin_mm"] == 1.5 and plan["diagnostics"]["schema"] == DIAGNOSTICS
        worker.request("POST", route, plan_body(input_schema="metahz.layout-em-input/3"), status=400)
        worker.request("POST", route, plan_body(region_margin_mm=0), status=400)
    finally:
        worker.close()
