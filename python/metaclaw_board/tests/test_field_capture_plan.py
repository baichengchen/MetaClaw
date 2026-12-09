"""Proposed with the D4 planner patch: harp-plan carries the optional WBF1 field capture block to the native input."""
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="Board service requires numpy")
pytest.importorskip("shapely", reason="Board service requires shapely")

from metaclaw_board import service

FIXTURES = Path(__file__).parent / "fixtures"
PAYLOAD = {"net": "RF", "maximum_wall_seconds": 604800, "maximum_artifact_bytes": 1 << 30}
CAPTURE = {"component": "ez", "frames": 120,
           "excitation": {"port": "P1", "waveform": "cw", "frequency_hz": 20e9, "ramp_periods": 3, "amplitude": 1,
                          "duration_periods": 12}}


@pytest.fixture
def app():
    return service.App(FIXTURES / "fx_line.kicad_pcb")


def test_capture_block_reaches_the_native_input_unchanged_and_changes_the_identity(app, tmp_path):
    plain = app.harp_plan({**PAYLOAD, "settings": {"device": "cpu", "max_cell_mm": 1}}, tmp_path)
    captured = app.harp_plan({**PAYLOAD, "settings": {"device": "cpu", "max_cell_mm": 1, "field_capture": CAPTURE}}, tmp_path)
    assert plain["admissible"] and captured["admissible"]
    assert "field_capture" not in plain["request"]["input"]
    assert captured["request"]["input"]["field_capture"] == CAPTURE
    assert "field_capture" not in captured["request"]["input"]["settings"]
    assert captured["client_request_id"] != plain["client_request_id"]
    without = {k: v for k, v in captured["request"]["input"].items() if k != "field_capture"}
    assert without == plain["request"]["input"]
    assert any("Field capture adds one native run" in note for note in captured["notes"])


@pytest.mark.parametrize("change, text", [
    (lambda c: c["excitation"].update(port="P3"), "port must be one of P1..P2"),
    (lambda c: c["excitation"].update(waveform="pulse"), "waveform must be cw"),
    (lambda c: c.update(every_steps=10), "exactly one of frames or every_steps"),
    (lambda c: c.update(frames=0), "field_capture.frames"),
    (lambda c: c.update(component="hz"), "component must be"),
    (lambda c: c.update(colour="red"), "field_capture must be an object"),
    (lambda c: c["excitation"].update(duration_ns=1.0), "exactly one of duration_periods or duration_ns"),
    (lambda c: c["excitation"].pop("frequency_hz"), "frequency_hz"),
])
def test_malformed_capture_block_is_a_plan_refusal(app, tmp_path, change, text):
    capture = {**CAPTURE, "excitation": dict(CAPTURE["excitation"])}
    change(capture)
    result = app.harp_plan({**PAYLOAD, "settings": {"device": "cpu", "max_cell_mm": 1, "field_capture": capture}}, tmp_path)
    assert not result["admissible"] and result["request"] is None
    assert text in result["violations"][0]
