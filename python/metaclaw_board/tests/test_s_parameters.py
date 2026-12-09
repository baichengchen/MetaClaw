"""Display-contract checks against closed-form samples, without native solves."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("shapely")

from metaclaw_board import harp_input, harp_summary, service
from metaclaw_board.s_parameters import display_components
from .test_worker import worker  # Real JSON-lines fixture, including child cleanup.

PORTS = [{"index": 1, "name": "input"}, {"index": 2, "name": "output"}]
FIXTURES = Path(__file__).parent / "fixtures"


def matched_line():
    frequencies = np.linspace(1e8, 2e9, 20)
    delay = 0.5e-9
    matrix = np.zeros((len(frequencies), 2, 2), complex)
    matrix[:, 1, 0] = matrix[:, 0, 1] = np.exp(-2j * np.pi * frequencies * delay)
    return frequencies, matrix, delay


def test_matched_line_default_wrapped_and_opt_in_phase_delay():
    frequencies, matrix, delay = matched_line()
    original = matrix.copy()
    default = display_components(frequencies, matrix, PORTS)
    assert default["ports"] == PORTS and default["freqs"] == frequencies.tolist()
    assert default["phase_unwrapped"] is False and "group_delay" not in default
    transmission = default["views"]["transmission"]
    assert transmission["s_parameter"] == "S21"
    assert transmission["from_port"] == PORTS[0] and transmission["to_port"] == PORTS[1]
    assert transmission["magnitude_db"] == pytest.approx([0] * len(frequencies), abs=1e-12)
    assert all(-180 <= p <= 180 for p in transmission["phase_deg"])
    assert transmission["phase_deg"][-1] == pytest.approx(0, abs=1e-12)
    unwrapped = display_components(frequencies, matrix, PORTS, unwrap_phase=True, include_group_delay=True)
    trace = unwrapped["views"]["transmission"]
    assert trace["phase_deg"] == pytest.approx(-360 * delay * frequencies, abs=1e-10)
    assert trace["group_delay"]["seconds"] == pytest.approx([delay] * 19, abs=1e-22)
    assert trace["group_delay"]["valid"] == [True] * 19
    assert trace["group_delay"]["frequency_step_hz"] == [1e8] * 19
    assert trace["group_delay"]["freqs"] == pytest.approx((frequencies[:-1] + frequencies[1:]) / 2)
    delay_only = display_components(frequencies, matrix, PORTS, include_group_delay=True)
    assert delay_only["phase_deg"] == default["phase_deg"]
    assert delay_only["group_delay"] == unwrapped["group_delay"]
    assert np.array_equal(original, matrix)
    json.dumps(unwrapped, allow_nan=False)


def test_zero_floor_flags_every_pair_and_never_bridges_undefined_phase():
    matrix = np.zeros((4, 2, 2), complex)
    matrix[:, 1, 0] = [1, 0, 1e-20, -1j]
    matrix[:, 0, 1] = 0.5
    result = display_components([1, 2, 4, 8], matrix, PORTS, unwrap_phase=True, include_group_delay=True)
    trace = result["views"]["transmission"]
    assert result["magnitude_floor"] == 1e-15 and result["magnitude_floor_db"] == -300
    assert trace["magnitude_db"] == [0, -300, -300, 0]
    assert trace["magnitude_floored"] == [False, True, True, False]
    assert trace["phase_deg"] == [0, 0, 0, -90]
    assert trace["group_delay"]["seconds"] == [None, None, None]
    assert trace["group_delay"]["valid"] == [False, False, False]
    assert trace["group_delay"]["frequency_step_hz"] == [1, 2, 4]
    assert result["views"]["reflection"]["magnitude_floored"] == [True] * 4
    assert np.shape(result["magnitude_floored"]) == (4, 2, 2)
    assert np.shape(result["group_delay"]["seconds"]) == (3, 2, 2)
    # Distinct reverse transmission proves that views preserve output/input order.
    assert np.asarray(result["magnitude_db"])[:, 0, 1] == pytest.approx(20 * np.log10(0.5))
    json.dumps(result, allow_nan=False)
    single = display_components([1], matrix[:1], PORTS, include_group_delay=True)
    assert single["group_delay"]["seconds"] == []


def test_reduction_open_stub_notch_and_original_port_binding():
    app = service.App(FIXTURES / "fx_line.kicad_pcb")
    region = app.selected_region("RF")
    region.ports.append(replace(region.ports[0], index=3, name="open stub"))
    frequencies = np.array([0.5e9, 1e9, 1.5e9])
    # Equal-impedance lossless tee with a quarter-wave open branch at 1 GHz.
    phase = np.ones((3, 3), complex)
    phase[:, 2] = np.exp(-0.5j * np.pi * frequencies / 1e9)
    junction = 2 / 3 * np.ones((3, 3)) - np.eye(3)
    matrix = junction[None] * phase[:, :, None] * phase[:, None, :]
    app.results["stub"] = (region, frequencies, matrix)
    result = app.reduce({"key": "stub", "from": 1, "to": 2, "others": "open",
                         "include_group_delay": True})
    trace = result["display"]["views"]["transmission"]
    expected = 2 / (2 + 1j * np.tan(0.5 * np.pi * frequencies / 1e9))
    expected_db = np.maximum(20 * np.log10(abs(expected)), -300)
    assert trace["magnitude_db"] == pytest.approx(expected_db, abs=1e-12)
    assert trace["magnitude_floored"] == [False, True, False]
    assert trace["group_delay"]["valid"] == [False, False]
    assert result["display"]["ports"] == result["ports"]
    reversed_ports = app.reduce({"key": "stub", "from": 2, "to": 1})
    reversed_trace = reversed_ports["display"]["views"]["transmission"]
    assert reversed_trace["s_parameter"] == "S21"
    assert reversed_trace["from_port"]["index"] == 2
    assert reversed_trace["to_port"]["index"] == 1
    json.dumps(result, allow_nan=False)


def test_native_result_helpers_add_display_without_mutating_source():
    frequencies, matrix, _ = matched_line()
    data = {"schema": "metahz.layout-em-dataset/2", "engine": "harp_fdtd",
            "reference_ohms": [50, 50], "wave_convention": "power-rms:+jwt",
            "frequencies_hz": frequencies.tolist(), "source_input": {"ports": PORTS},
            "s": [[[{"re": z.real, "im": z.imag} for z in row] for row in sample] for sample in matrix]}
    original = deepcopy(data)
    result = {"schema": "metaclaw.layout-em-result/1", "status": "completed", "dataset": data}
    read, samples = harp_input.result_data(result, frequencies, include_group_delay=True)
    assert data == original and read["s"] == original["s"]
    assert np.array_equal(samples, matrix)
    assert read["display"]["ports"] == PORTS
    summary = harp_summary.result_summary({"status": "completed"}, frequencies, matrix, PORTS,
                                          unwrap_phase=True)
    assert summary["status"] == "completed" and summary["display"]["phase_unwrapped"] is True
    assert "display" not in harp_summary.summary({"status": "completed"})
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("key", ["unwrap_phase", "include_group_delay"])
def test_worker_display_options_are_strict_booleans(worker, key):
    board_id = worker.upload()["id"]
    route = f"boards/{board_id}/"
    estimate = worker.request("POST", route + "estimate", {"net": "RF", "n": 3})
    assert estimate["display"]["freqs"] == estimate["freqs"]
    assert estimate["display"]["ports"] == estimate["ports"]
    assert estimate["display"]["phase_unwrapped"] is False
    assert "group_delay" not in estimate["display"]
    for operation, body in (("estimate", {"net": "RF", "n": 3}),
                            ("reduce", {"key": estimate["key"], "from": 1, "to": 2})):
        error = worker.request("POST", route + operation, {**body, key: "true"}, status=400)
        assert error["error"] == f"{key} must be a boolean"
        opted = worker.request("POST", route + operation,
                               {**body, "unwrap_phase": True, "include_group_delay": True})
        assert opted["display"]["phase_unwrapped"] is True
        assert len(opted["display"]["group_delay"]["seconds"]) == 2


@pytest.mark.parametrize("frequencies,matrix,ports", [
    ([2, 1], np.zeros((2, 2, 2)), PORTS),
    ([1, 2], np.zeros((2, 3, 2)), PORTS),
    ([1], np.full((1, 2, 2), np.nan), PORTS),
    ([1], np.zeros((1, 2, 2)), PORTS[:1]),
])
def test_bad_display_samples_refuse(frequencies, matrix, ports):
    with pytest.raises(ValueError):
        display_components(frequencies, matrix, ports)
