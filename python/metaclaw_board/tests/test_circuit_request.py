"""Rust-request binding and optional existing-worker numerical comparisons."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from metaclaw_board.circuit_request import (
    COMPARISON_TOLERANCE, build_request, find_circuit_worker, result_matrix, run_request,
)
from metaclaw_board.network import assemble
from metaclaw_board.sblock import SBlock

F = np.array([1e8, 1e9, 1e10])
REAL = Path("D:/GitHub/metaclaw-board-kit/work/lmx2820/LMX2820.kicad_pcb")
RETAINED = REAL.parents[1] / "cache/harp/run-1q8_4853/result.json"


def port(node):
    return {"node": node, "net": node, "land_owner": "land:" + node,
            "reference_conductor": "ground-plane"}


def line(name="line", ends=("a", "b"), frequencies=F):
    s = np.zeros((len(frequencies), 2, 2), complex)
    s[:, 0, 1] = s[:, 1, 0] = np.exp(-0.03 - 1j * frequencies * 1e-10)
    return SBlock(name, "line_estimate", frequencies, s, [port(n) for n in ends], 50.,
                  "analytic_estimate", "Independent analytic test transmission line")


def capacitor(name="C1", ends=("b", "c")):
    z = 1 / (2j * np.pi * F * 100e-9)
    s = np.zeros((len(F), 2, 2), complex)
    s[:, 0, 0] = s[:, 1, 1] = z / (100 + z)
    s[:, 0, 1] = s[:, 1, 0] = 100 / (100 + z)
    return SBlock(name, "ideal_rlc", F, s, [port(n) for n in ends], 50.,
                  "user_entry", "Intrinsic capacitor",
                  source={"component": {"kind": "C", "value_si": 100e-9}})


@pytest.fixture(scope="module")
def binary():
    result = find_circuit_worker()
    if result is None:
        pytest.skip("No existing circuit worker in tmp/rust-target/release or installed runtime; no build requested")
    return result


def test_request_uses_core_capacitor_and_truthful_analytic_source():
    blocks = [line(), capacitor(), line("right", ("c", "d"))]
    plan = build_request(blocks, ["a", "d"])
    request = plan["request"]
    assert request["schema"] == "metaclaw.circuit-request/1"
    assert request["analysis"]["kind"] == "sampled_scattering"
    assert request["network"]["elements"] == [{"kind": "capacitor", "positive": 1,
                                               "negative": 2, "farads": 100e-9}]
    assert len(request["analysis"]["sampled_networks"]) == 2
    for sampled in request["analysis"]["sampled_networks"]:
        assert sampled["source"]["kind"] == "touchstone_file"
        assert any("analytic estimate" in item for item in sampled["source"]["limitations"])
        assert len(sampled["samples"][0]["s"]) == 4
    assert plan["comparison_tolerance"] == 1e-9


def test_shunt_and_short_are_intrinsic_and_exact():
    shunt = SBlock("R1", "ideal_rlc", F, np.zeros((len(F), 1, 1)), [port("b")], 50.,
                   "user_entry", "50 ohm shunt", source={"component": {"kind": "R", "value_si": 50.}})
    blocks = [line(), shunt]
    request = build_request(blocks, ["a", "b"])["request"]
    assert request["network"]["elements"][0]["negative"] is None
    short = capacitor()
    short.model_kind = "short"
    short.s[:] = [[0, 1], [1, 0]]
    short.source = {"component": {"kind": "R", "value_si": 0.}}
    plan = build_request([line(), short, line("right", ("c", "d"))], ["a", "d"])
    assert plan["node_bindings"]["b"] == plan["node_bindings"]["c"]
    assert plan["request"]["network"]["elements"] == []


def test_exact_grid_and_all_seams_enforced():
    other = line("right", ("b", "c"))
    other.freqs = F + 1
    with pytest.raises(ValueError, match="re-solve"):
        build_request([line(), other], ["a", "c"])
    other = line("right", ("b", "c"))
    other.ports[0]["reference_conductor"] = "another-plane"
    with pytest.raises(ValueError, match="ground-plane.*another-plane|another-plane.*ground-plane"):
        build_request([line(), other], ["a", "c"])


def test_component_metadata_cannot_replace_different_samples():
    changed = capacitor()
    changed.source["component"]["value_si"] = 1e-12
    with pytest.raises(ValueError, match="metadata does not match"):
        build_request([line(), changed], ["a", "c"])


def test_explicit_open_suppresses_extra_measurement():
    plan = build_request([line()], ["a"], terminations={"b": 1})
    assert len(plan["request"]["analysis"]["ports"]) == 1
    with pytest.raises(ValueError, match="only explicit open"):
        build_request([line()], ["a"], terminations={"b": 0})


def test_synthetic_native_agreement(binary, tmp_path):
    blocks = [line(), capacitor(), line("right", ("c", "d"))]
    expected = assemble(blocks, ["a", "d"])
    run = run_request(build_request(blocks, ["a", "d"])["request"], binary=binary, scratch=tmp_path)
    assert run["accepted"], run["result"]
    matrix, fs = result_matrix(run["result"])
    np.testing.assert_array_equal(fs, F)
    assert np.max(abs(matrix - expected.s)) <= COMPARISON_TOLERANCE


@pytest.fixture(scope="module")
def real_path():
    if not REAL.is_file():
        pytest.skip("Optional read-only LMX2820 board is absent")
    from metaclaw_board.board import Board
    from metaclaw_board.blocks import inventory
    from metaclaw_board.paths import find_path
    from metaclaw_board.models import build_network
    board = Board(REAL)
    inv = inventory(board)
    path = find_path(inv, "J19.1", "U1.28")
    choices = {"defaults": {"interconnect": "line_estimate", "component2": "ideal_rlc"}}
    return board, inv, path, choices, build_network


def test_real_path_native_agreement(real_path, binary, tmp_path):
    board, inv, path, choices, build_network = real_path
    prepared = build_network(board, inv, path, choices, F)
    plan = build_request(prepared["blocks"], prepared["exposed"])
    run = run_request(plan["request"], binary=binary, scratch=tmp_path)
    assert run["accepted"], run["result"]
    actual, fs = result_matrix(run["result"])
    expected = assemble(prepared["blocks"], prepared["exposed"])
    assert np.max(abs(actual - expected.s)) <= COMPARISON_TOLERANCE
    np.testing.assert_array_equal(fs, F)


def test_retained_field_refusal_and_separate_copy(real_path, binary, tmp_path):
    if not RETAINED.is_file():
        pytest.skip("Optional retained NetC35_1 HARP cache is absent; field replay belongs to WB4")
    board, inv, path, choices, build_network = real_path
    dataset = json.loads(RETAINED.read_text(encoding="utf-8"))["dataset"]
    fs = np.asarray(dataset["frequencies_hz"])
    prepared = build_network(board, inv, path, choices, fs)
    target = next(block for block in prepared["blocks"]
                  if {p["node"] for p in block.ports} == {"C35.1", "U1.28"})
    # Bind the retained port coordinates to actual source pads, without cache
    # identity calculation or accepting only a familiar net name.
    coordinates = {}
    from metaclaw_board.geom import pad_center
    for footprint in board.footprints:
        for pad in footprint.pads:
            if f"{footprint.ref}.{pad.number}" in {"C35.1", "U1.28"}:
                x, y = pad_center(footprint.x, footprint.y, footprint.angle, pad.x, pad.y)
                coordinates[f"{footprint.ref}.{pad.number}"] = np.asarray([x, -y])
    source_ports = dataset["source_input"]["ports"]
    # /2 mapper stores port centres rounded to four decimal places in mm.
    names = [next(name for name, xy in coordinates.items()
                  if np.linalg.norm(xy - np.asarray(port["at_mm"])) <= 5e-5)
             for port in source_ports]
    assert len(set(names)) == 2
    matrix = np.asarray([[[complex(z["re"], z["im"]) for z in row] for row in sample]
                         for sample in dataset["s"]])
    order = [names.index(port["node"]) for port in target.ports]
    matrix = matrix[:, order][:, :, order]
    source = {"job_id": "retained-cache:" + RETAINED.parent.name,
              "native_run_id": "retained-cache-dataset:" + RETAINED.parent.name,
              "candidate_id": "not-recorded-in-retained-cache", "scene_id": "board-kit",
              "scene_revision": 0, "solver": "harp_fdtd", "geometry_artifact": str(RETAINED.parent / "manifest.json"),
              "network_artifact": str(RETAINED), "mesh_verdict": dataset["convergence"],
              "failed_checks": ["stored passivity threshold"]}
    retained = SBlock(target.id, "harp_planar", fs, matrix, target.ports, dataset["reference_ohms"],
                      "field_converged" if dataset["convergence"]["passed"] else "field_unconverged",
                      "HARP", [*dataset["limitations"], "Original native candidate ID not recorded; retained-cache identity is explicit"],
                      source)
    blocks = [retained if block is target else block for block in prepared["blocks"]]
    original = retained.s.copy()
    unaltered = build_request(blocks, prepared["exposed"], enforce_passivity=False)
    refused = run_request(unaltered["request"], binary=binary, scratch=tmp_path)
    assert not refused["accepted"], "Record changed engine behavior before accepting unaltered field samples"
    fixed = build_request(blocks, prepared["exposed"])
    assert len(fixed["handoff_copies"]) == 1
    assert 0.999 < fixed["handoff_copies"][0]["factor"] < 1
    np.testing.assert_array_equal(retained.s, original)
    admitted = run_request(fixed["request"], binary=binary, scratch=tmp_path)
    assert admitted["accepted"], admitted["result"]
    actual, _ = result_matrix(admitted["result"])
    copied = deepcopy(retained)
    copied.s *= fixed["handoff_copies"][0]["factor"]
    expected = assemble([copied if block is retained else block for block in blocks], prepared["exposed"])
    assert np.max(abs(actual - expected.s)) <= COMPARISON_TOLERANCE
    reported = np.asarray(fixed["handoff_oracle"]["s"])
    assert np.max(abs(actual - (reported[..., 0] + 1j * reported[..., 1]))) <= COMPARISON_TOLERANCE
