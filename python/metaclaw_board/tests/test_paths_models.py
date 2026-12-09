"""Path topology, explicit model choices and independent real-board ABCD oracle."""
from copy import deepcopy
import json
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="Board network requires NumPy")
pytest.importorskip("shapely", reason="Board topology requires Shapely")

from metaclaw_board.board import Board
from metaclaw_board.blocks import inventory
from metaclaw_board.models import build_network, component_block, load_models
from metaclaw_board.network import assemble
from metaclaw_board.paths import differential_pairs, find_path, find_paths
from metaclaw_board.service import App, BoardService, encode

REAL_BOARD = Path("D:/GitHub/metaclaw-board-kit/work/lmx2820/LMX2820.kicad_pcb")
FREQUENCIES = np.array([1e8, 1e9, 1e10])
TOLERANCE = 1e-9  # frozen before either calculation, all complex S entries
CHOICES = {"defaults": {"interconnect": "line_estimate", "component2": "ideal_rlc"}}


def _footprint(ref, x, pads, value="PORT"):
    body = f'(footprint "fixture" (layer "F.Cu") (at {x} 0) (property "Reference" "{ref}") (property "Value" "{value}")'
    for number, px, py, net in pads:
        body += f'(pad "{number}" smd rect (at {px} {py}) (size 0.4 0.4) (layers "F.Cu") (net "{net}"))'
    return body + ')'


@pytest.fixture
def small_board(tmp_path):
    # Branch load R2; the through path contains C1. No private board is copied.
    text = '''(kicad_pcb (version 20240108)
      (layers (0 "F.Cu" signal) (31 "B.Cu" signal))
      (setup (stackup (layer "F.Cu" (type "copper") (thickness 0.035))
       (layer "core" (type "core") (thickness 0.254) (epsilon_r 3.66) (loss_tangent 0.02))
       (layer "B.Cu" (type "copper") (thickness 0.035))))'''
    text += _footprint("J1", 0, [("1", 0, 0, "RF1")])
    text += _footprint("C1", 5, [("1", -0.5, 0, "RF1"), ("2", 0.5, 0, "RF2")], "100 nF")
    text += _footprint("U1", 10, [("1", 0, 0, "RF2")], "IC")
    text += _footprint("R2", 3, [("1", 0, 0, "RF1"), ("2", 0, 1, "GND")], "50R")
    text += '''(segment (start 0 0) (end 4.5 0) (width 0.3) (layer "F.Cu") (net "RF1"))
      (segment (start 5.5 0) (end 10 0) (width 0.3) (layer "F.Cu") (net "RF2"))
      (zone (net "GND") (net_name "GND") (layer "B.Cu")
       (filled_polygon (layer "B.Cu") (pts (xy -2 -2) (xy 12 -2) (xy 12 3) (xy -2 3)))))'''
    source = tmp_path / "board.kicad_pcb"
    source.write_text(text, encoding="utf-8")
    board = Board(source)
    return board, inventory(board)


def test_walk_series_shunt_and_ic_pin(small_board):
    _, inv = small_board
    path = find_path(inv, "J1.1", "U1.1")
    assert [s.get("reference") for s in path["steps"] if s["type"] == "component2"] == ["C1"]
    assert len(path["shunts"]) == 1
    assert next(b["reference"] for b in inv["blocks"] if b["id"] == path["shunts"][0]) == "R2"
    assert {p["start"] for p in find_paths(inv)} == {"J1.1", "U1.1"}
    with pytest.raises(ValueError, match="external"):
        find_path(inv, "C1.1")


def test_models_read_user_priority_and_do_not_default_unknown(small_board, tmp_path):
    board, inv = small_board
    path = find_path(inv, "J1.1", "U1.1")
    document = {**CHOICES, "blocks": {"C1": {"value": "22pF"}}}
    source = tmp_path / "models.json"
    source.write_text(json.dumps(document), encoding="utf-8")
    choices = load_models(source)
    built = build_network(board, inv, path, choices, FREQUENCIES)
    cap = next(b for b in built["blocks"] if b.source.get("component", {}).get("reference") == "C1")
    assert cap.source["component"]["value_si"] == 22e-12
    assert cap.source["value_source"] == "user_entry"
    assert load_models(source) == choices  # read-only
    with pytest.raises(ValueError, match="interconnect"):
        build_network(board, inv, path, {}, FREQUENCIES)
    choices["blocks"]["C1"]["model_kind"] = "ports_only"
    built = build_network(board, inv, path, choices, FREQUENCIES)
    assert built["label"] == "N-port up to C1"
    assert set(built["exposed"]) == {"J1.1", "U1.1", "C1.1", "C1.2"}
    assembled = assemble(built["blocks"], built["exposed"])
    assert assembled.s.shape == (3, 4, 4)
    assert np.max(np.abs(assembled.s[:, 0, 1])) == 0


def test_unknown_shunt_stays_unattached(small_board):
    board, inv = small_board
    path = find_path(inv, "J1.1", "U1.1")
    built = build_network(board, inv, path, {**CHOICES, "blocks": {"R2": {"model_kind": "ports_only"}}}, FREQUENCIES)
    assert built["not_included"][0]["reference"] == "R2"
    assert built["not_included"][0]["state"] == "unattached"
    result = assemble(built["blocks"], built["exposed"], terminations=built["terminations"])
    assert result.s.shape == (3, 2, 2)


def test_actual_undecoded_series_part_stays_explicit(small_board):
    board, inv = small_board
    next(fp for fp in board.footprints if fp.ref == "C1").value = "885012206046"
    built = build_network(board, inv, find_path(inv, "J1.1", "U1.1"), CHOICES, FREQUENCIES)
    assert built["label"] == "N-port up to C1"
    assert built["not_included"][0]["state"] == "series_unknown"
    assert assemble(built["blocks"], built["exposed"]).s.shape == (3, 4, 4)


def test_zero_ohm_assembles_without_s_to_y(small_board):
    board, inv = small_board
    path = find_path(inv, "J1.1", "U1.1")
    built = build_network(board, inv, path, {**CHOICES, "blocks": {"C1": {"model_kind": "short"}}}, FREQUENCIES)
    result = assemble(built["blocks"], built["exposed"])
    assert result.s.shape == (3, 2, 2) and np.isfinite(result.s).all()
    assert result.metadata["assembly"]["maximum_condition"] < 1e8


def test_differential_pair_requires_confirmation(small_board):
    _, inv = small_board
    inv = deepcopy(inv)
    copper = next(b for b in inv["blocks"] if b["type"] == "interconnect" and b["ports"])
    copper["islands"][0]["net"] = "RFOUTAP"
    other = deepcopy(copper)
    other["id"] += "-other"
    other["islands"][0]["net"] = "RFOUTAN"
    inv["blocks"].append(other)
    pair = next(p for p in differential_pairs(inv) if p["positive"] == "RFOUTAP")
    assert pair["negative"] == "RFOUTAN" and not pair["confirmed"] and not pair["assembled"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, True])
def test_invalid_value_overrides_refuse(bad):
    with pytest.raises(ValueError, match="finite"):
        load_models({"blocks": {"C1": {"value_si": bad}}})


@pytest.fixture(scope="module")
def real_path():
    if not REAL_BOARD.is_file():
        pytest.skip("Read-only LMX2820 board is absent from the standalone kit")
    board = Board(REAL_BOARD)
    inv = inventory(board)
    path = find_path(inv, "J19.1", "U1.28")
    return board, inv, path


def hand_cascade(board, freqs):
    """Independent x-axis width envelope + ABCD, no production S/line helpers."""
    # Board geometry pins the model: F.Cu over the first 0.254 mm / er 3.66 core.
    stack = next(s for s in board.stack if s.kind != "copper")
    assert (stack.thickness, stack.eps_r, stack.tan_d) == pytest.approx((.254, 3.66, .02))
    answer = []
    for frequency in freqs:
        total = np.eye(2, dtype=complex)
        for net in ("NetC35_2", "NetC35_1"):
            tracks = [t for t in board.tracks if t.net == net and math.dist(t.start, t.end) > 1e-4]
            assert all(t.layer == "F.Cu" and abs(t.start[1] - t.end[1]) < 1e-8 for t in tracks)
            # Independent board coordinates; model treats pad lands as equipotential.
            lands = []
            for fp in board.footprints:
                for pad in fp.pads:
                    if pad.net == net:
                        centre = fp.x + pad.x * math.cos(math.radians(fp.angle)) + pad.y * math.sin(math.radians(fp.angle))
                        half_width = (abs(math.cos(math.radians(pad.angle))) * pad.w +
                                      abs(math.sin(math.radians(pad.angle))) * pad.h) / 2
                        lands.append((centre, centre-half_width, centre+half_width))
            lands.sort()
            low = max(min(min(t.start[0], t.end[0]) for t in tracks), lands[0][2])
            high = min(max(max(t.start[0], t.end[0]) for t in tracks), lands[-1][1])
            cuts = sorted({low, high, *(v for t in tracks for v in (t.start[0], t.end[0]) if low < v < high)}, reverse=True)
            for right, left in zip(cuts, cuts[1:]):
                middle = (left + right) / 2
                width = max(t.width for t in tracks if min(t.start[0], t.end[0]) <= middle <= max(t.start[0], t.end[0]))
                u = width / .254
                ee = (3.66 + 1) / 2 + (3.66 - 1) / 2 * ((1 + 12 / u) ** -.5 + (.04 * (1-u)**2 if u <= 1 else 0))
                z = 60 / math.sqrt(ee) * math.log(8/u + u/4) if u <= 1 else \
                    120 * math.pi / (math.sqrt(ee) * (u + 1.393 + .667 * math.log(u + 1.444)))
                gl = (2j * math.pi * frequency * math.sqrt(ee) / 299792458.) * (1 - .5j * .02) * (right-left) * 1e-3
                total = total @ np.array([[np.cosh(gl), z*np.sinh(gl)], [np.sinh(gl)/z, np.cosh(gl)]])
            if net == "NetC35_2":
                total = total @ np.array([[1, 1/(2j*math.pi*frequency*100e-9)], [0, 1]])
        a,b,c,d = total.reshape(-1)
        den = a+b/50+c*50+d
        answer.append([[(a+b/50-c*50-d)/den, 2*(a*d-b*c)/den],
                       [2/den, (-a+b/50-c*50+d)/den]])
    return np.array(answer)


def test_real_path_matches_independent_abcd_to_frozen_tolerance(real_path):
    board, inv, path = real_path
    assert [s.get("reference") for s in path["steps"] if s["type"] == "component2"] == ["C35"]
    built = build_network(board, inv, path, CHOICES, FREQUENCIES)
    result = assemble(built["blocks"], built["exposed"])
    expected = hand_cascade(board, FREQUENCIES)
    assert np.max(np.abs(result.s - expected)) <= TOLERANCE


def test_channel_specific_sblock_override_on_grouped_net(real_path):
    board, inv, path = real_path
    built = build_network(board, inv, path, CHOICES, FREQUENCIES)
    channel = next(b for b in built["blocks"] if b.source.get("net") == "NetC35_1")
    choices = {**CHOICES, "blocks": {channel.id: {"model_kind": "touchstone", "sblock": channel.to_json()}}}
    repeated = build_network(board, inv, path, choices, FREQUENCIES)
    assert np.max(abs(assemble(repeated["blocks"], repeated["exposed"]).s -
                      assemble(built["blocks"], built["exposed"]).s)) <= TOLERANCE
    supplied = choices["blocks"][channel.id]["sblock"]
    expected_reference = supplied["ports"][0]["reference_conductor"]
    supplied["ports"][0]["reference_conductor"] = "other-ground-plane"
    with pytest.raises(ValueError) as failure:
        build_network(board, inv, path, choices, FREQUENCIES)
    assert expected_reference in str(failure.value) and "other-ground-plane" in str(failure.value)


def test_layer_islands_join_only_at_a_shared_physical_barrel():
    def pad(node):
        return {"node": node, "pad_id": node, "net": "RF", "reference_conductor": "GND", "land_owner": "land"}
    left, right = pad("J1.1"), pad("U1.1")
    blocks = [{"id": "top", "type": "interconnect", "ports": [left], "islands": [
        {"net": "RF", "layer": "F.Cu", "members": ["J1.1", "via:one"]}]},
        {"id": "bottom", "type": "interconnect", "ports": [right], "islands": [
        {"net": "RF", "layer": "B.Cu", "members": ["U1.1", "via:one"]}]},
        {"id": "external1", "type": "external", "ports": [left]},
        {"id": "external2", "type": "external", "ports": [right]}]
    inv = {"blocks": blocks, "reference_nets": ["GND"]}
    assert find_path(inv, "J1.1", "U1.1")["end"] == "U1.1"
    blocks[1]["islands"][0]["members"] = ["U1.1", "via:other"]
    assert find_paths(inv, "J1.1") == []


def test_network_plan_route_is_process_free_and_preserves_precision(small_board, tmp_path):
    board, _ = small_board
    service = BoardService(tmp_path / "service")
    uploaded = service.store(board.path.read_bytes(), "application/octet-stream")
    payload = {"start": "J1.1", "end": "U1.1", "frequencies_hz": FREQUENCIES.tolist(), "models": CHOICES}
    result = service.dispatch("POST", f"/api/board/boards/{uploaded['id']}/network-plan", encode(payload), "application/json")
    assert result["ok"] and not result["admissible"] and result["request"] is None
    assert "two ports" in result["violations"][0]
    assert "not a circuit-engine result" in result["oracle_label"]
    assert len(result["blocks"]) == 4
    assert result["oracle"]["schema"] == "metaclaw.board-sblock/1"


def test_network_plan_accepts_two_port_fixture(tmp_path):
    service = BoardService(tmp_path / "service")
    fixture = Path(__file__).parent / "fixtures" / "fx_line.kicad_pcb"
    uploaded = service.store(fixture.read_bytes(), "application/octet-stream")
    payload = {"start": "J1.1", "end": "J2.1", "frequencies_hz": FREQUENCIES.tolist(), "models": CHOICES}
    result = service.dispatch("POST", f"/api/board/boards/{uploaded['id']}/network-plan", encode(payload), "application/json")
    assert result["admissible"], result["violations"]
    assert result["request"]["analysis"]["kind"] == "sampled_scattering"
    for bad in (str(fixture), [], 5):
        with pytest.raises(ValueError, match="browser filesystem"):
            service.app(uploaded["id"]).network_plan({**payload, "models": bad})
