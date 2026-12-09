"""Independent ownership, seam and measured-board inventory regressions."""
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip("shapely", reason="Board inventory requires Shapely")

from metaclaw_board.board import Board
from metaclaw_board.blocks import InventoryError, TYPES, coverage, inventory, land_policy, validate_seam

FIXTURES = Path(__file__).parent / "fixtures"
REAL_BOARD = Path("D:/GitHub/metaclaw-board-kit/work/lmx2820/LMX2820.kicad_pcb")


def assert_exclusive(board, result):
    """Recount independent of the inventory's coverage implementation."""
    owners = Counter(key for block in result["blocks"] for key in block["objects"])
    totals = {"track": len(board.tracks), "fill": len(board.fills), "via": len(board.vias),
              "pad": sum(len(fp.pads) for fp in board.footprints), "footprint": len(board.footprints)}
    assert len(owners) == sum(totals.values())
    assert set(owners.values()) == {1}
    record = result["coverage"]
    assert {kind: record["counts"].get(kind, 0) for kind in totals} == totals
    assert record["total"] == sum(totals.values())
    assert record["orphans"] == record["duplicates"] == record["unexpected"] == []
    assert sum(record["by_block_type"].values()) == len(result["blocks"])
    assert sum(record["by_evidence_class"].values()) == record["total"]
    block_by_id = {block["id"]: block for block in result["blocks"]}
    for key, entry in record["objects"].items():
        assert key in block_by_id[entry["owner"]]["objects"]
    for pad in result["pads"]:
        assert pad["land_owner"] == record["objects"][pad["id"]]["owner"]
        if pad["layers"]:
            assert block_by_id[pad["land_owner"]]["type"] == "interconnect"


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.kicad_pcb")), ids=lambda p: p.stem)
def test_every_retained_fixture_has_exactly_one_owner(path):
    board = Board(path)
    result = inventory(board)
    assert_exclusive(board, result)
    assert result == inventory(board)


@pytest.fixture
def six_types(tmp_path):
    """Small authored board, never derived from the private real-board file."""
    def footprint(ref, x, y, pads):
        text = [f'(footprint "synthetic:{ref}" (layer "F.Cu") (tstamp fp-{ref}) (at {x} {y})',
                f'(property "Reference" "{ref}") (property "Value" "10nF")']
        for index, (net, px, py, kind) in enumerate(pads, 1):
            through = kind == "thru_hole"
            layers = '"*.Cu" "*.Mask"' if through else '"F.Cu" "F.Mask"'
            drill = '(drill 0.3)' if through else ''
            text.append(f'(pad "{index}" {kind} rect (at {px} {py}) (size 0.6 0.6) '
                        f'{drill} (layers {layers}) (net "{net}"))')
        return '\n'.join(text) + ')'

    content = '''(kicad_pcb (version 20260101)
      (layers (0 "F.Cu" signal) (31 "B.Cu" signal))
      (setup (stackup
        (layer "F.Cu" (type "copper") (thickness 0.035))
        (layer "core" (type "core") (thickness 0.254) (epsilon_r 3.66) (loss_tangent 0.02))
        (layer "B.Cu" (type "copper") (thickness 0.035))))
      (segment (start 2 2) (end 5 2) (width 0.3) (layer "F.Cu") (net "A") (tstamp a1))
      (segment (start 6 2) (end 10 2) (width 0.3) (layer "F.Cu") (net "B") (tstamp b1))
      (segment (start 20 20) (end 21 20) (width 0.3) (layer "F.Cu") (net "A") (tstamp isolated-a))
      (segment (start 3 2) (end 3 4) (width 0.3) (layer "B.Cu") (net "A") (tstamp a-back))
      (via (at 3 2) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net "A") (tstamp signal))
      (via (at 1 1) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net "GND") (tstamp ground))
      (zone (net "GND") (net_name "GND") (layer "B.Cu")
        (filled_polygon (layer "B.Cu") (pts (xy 0 0) (xy 30 0) (xy 30 30) (xy 0 30))))
      (zone (net "GND") (net_name "GND") (layer "F.Cu")
        (filled_polygon (layer "F.Cu") (pts (xy 0 0) (xy 1.5 0) (xy 1.5 1.5) (xy 0 1.5))))
    '''
    content += footprint("R1", 5, 2, [("A", 0, 0, "smd"), ("B", 1, 0, "smd")])
    content += footprint("X1", 10, 10, [("C", 0, 0, "smd"), ("D", 1, 0, "smd"),
                                         ("GND", 2, 0, "smd")])
    content += footprint("U1", 5, 6, [("A", 0, 0, "smd"), ("A", 1, 0, "smd"),
                                        ("E", 2, 0, "smd"), ("GND", 3, 0, "smd")])
    content += footprint("J9", 10, 15, [(f"N{i}", i, 0, "smd") for i in range(5)])
    content += footprint("TP1", 2, 2, [("A", 0, 0, "smd")])
    content += footprint("TP2", 5, 15, [("F", 0, 0, "thru_hole")])
    content += footprint("NC1", 20, 5, [("", 0, 0, "smd"), ("", 1, 0, "smd")])
    path = tmp_path / "six-types.kicad_pcb"
    path.write_text(content + ')', encoding="utf-8")
    board = Board(path)
    return board, inventory(board, margin=0.5)


def test_synthetic_board_covers_six_types_and_no_guessed_models(six_types):
    board, result = six_types
    assert_exclusive(board, result)
    assert {block["type"] for block in result["blocks"]} == set(TYPES)
    components = {block["reference"]: block for block in result["blocks"] if "reference" in block}
    assert components["R1"]["type"] == "component2"
    assert components["X1"]["type"] == "componentN"
    assert len(components["X1"]["ports"]) == 2  # ground folded into reference
    assert components["U1"]["type"] == components["J9"]["type"] == "rfic"
    assert components["TP1"]["type"] == "external"
    assert components["R1"]["model_kind"] is None
    assert components["U1"]["model_kind"] == "ports_only"
    assert components["NC1"]["type"] == "component2"
    assert len(components["NC1"]["ports"]) == 2  # no net does not mean one common terminal


def test_same_net_pins_merge_without_losing_pin_or_land_identity(six_types):
    _, result = six_types
    u1 = next(block for block in result["blocks"] if block.get("reference") == "U1")
    assert u1["pad_count"] == 4 and u1["net_count"] == 3
    assert len(u1["pin_map"]) == 4 and len(u1["ports"]) == 2
    a = next(port for port in u1["ports"] if port["net"] == "A")
    assert a["nodes"] == ["U1.1", "U1.2"]
    assert len(a["pad_ids"]) == 2
    assert {p["port"] for p in u1["pin_map"] if p["net"] == "A"} == {"U1.1"}
    assert next(p for p in u1["pin_map"] if p["net"] == "GND")["role"] == "ground"


def test_nearby_component_groups_distinct_nets_but_distant_copper_stays_separate(six_types):
    _, result = six_types
    by_id = {block["id"]: block for block in result["blocks"]}
    r1 = next(block for block in result["blocks"] if block.get("reference") == "R1")
    left, right = r1["ports"]
    assert left["land_owner"] == right["land_owner"]
    group = by_id[left["land_owner"]]
    assert group["type"] == "interconnect" and group["nets"] == ["A", "B"]
    assert r1["component_id"] in group["grouped_by"]
    isolated = result["coverage"]["objects"]["track:isolated-a"]["owner"]
    assert isolated != group["id"]
    assert by_id[isolated]["nets"] == ["A"]


def test_signal_and_ground_vias_and_through_hole_pad_are_barrels(six_types):
    _, result = six_types
    assert result["via_counts"] == {"total": 2, "ground": 1, "signal": 1,
                                     "signal_nets": ["A"], "through_hole_pads": 1}
    assert len(result["barrels"]) == 3
    blocks = {block["id"]: block for block in result["blocks"]}
    by_object = {barrel["object_id"]: barrel for barrel in result["barrels"]}
    signal, ground = by_object["via:signal"], by_object["via:ground"]
    assert blocks[signal["owner"]]["type"] == "transition"
    assert blocks[ground["owner"]]["type"] == "interconnect"
    assert blocks[ground["owner"]]["reference_structure"] is True
    transition = blocks[signal["owner"]]
    assert {p["layer"] for p in transition["ports"]} == {"F.Cu", "B.Cu"}
    assert all(p["admissible"] is False for p in transition["ports"])
    assert transition["standalone_admissible"] is False and transition["solve_scope"] == "whole_net"
    assert transition["evidence_class"] == "ideal"
    through = next(b for b in result["barrels"] if b["source_kind"] == "through_hole_pad")
    assert through["layers"] == ["F.Cu", "B.Cu"]
    assert blocks[through["owner"]]["type"] == "interconnect"  # the land has one owner
    assert all(cls["reuse_admissible"] is False and cls["antipad"] is None for cls in result["via_classes"])


@pytest.mark.parametrize("fault", ["orphan", "duplicate", "unexpected", "duplicate_block"])
def test_coverage_refuses_invalid_ownership(six_types, fault):
    _, result = six_types
    blocks = deepcopy(result["blocks"])
    expected = {key: row["type"] for key, row in result["coverage"]["objects"].items()}
    owner = next(block for block in blocks if block["objects"])
    if fault == "orphan":
        owner["objects"].pop()
    elif fault == "duplicate":
        owner["objects"].append(owner["objects"][0])
    elif fault == "unexpected":
        owner["objects"].append("track:does-not-exist")
    else:
        blocks.append(deepcopy(owner))
    with pytest.raises(InventoryError):
        coverage(blocks, expected)


def test_seams_must_have_same_known_reference_node_and_land_owner(six_types):
    _, result = six_types
    port = next(p for b in result["blocks"] for p in b["ports"]
                if p.get("reference_conductor") and p.get("node") == "R1.1")
    validate_seam(port, deepcopy(port))
    for field, value in (("reference_conductor", None), ("reference_conductor", "other-plane"),
                         ("node", "R1.2"), ("net", "other-net"), ("land_owner", "other-owner")):
        with pytest.raises(InventoryError):
            validate_seam(port, {**port, field: value})


def test_vendor_land_policy_and_unavailable_pad_inclusive_refuse():
    intrinsic = land_policy("ideal_rlc")
    assert intrinsic["port_kind"] == "pad" and intrinsic["land_owner"] == "interconnect"
    assert land_policy("touchstone", "pad_edge")["limitations"] == []
    assert land_policy("touchstone", "unknown")["limitations"] == ["land may be counted twice"]
    for args in (("body_fixture", None), ("touchstone", "includes_land"),
                 ("touchstone", None), ("touchstone", "nonsense")):
        with pytest.raises(InventoryError):
            land_policy(*args)


@pytest.fixture(scope="module")
def lmx2820():
    if not REAL_BOARD.is_file():
        pytest.skip("Optional read-only LMX2820 board D:/GitHub/metaclaw-board-kit/work/lmx2820/LMX2820.kicad_pcb is absent")
    board = Board(REAL_BOARD)
    return board, inventory(board)


def test_lmx2820_measured_physical_counts_and_coverage(lmx2820):
    board, result = lmx2820
    assert len(board.tracks) == 740
    assert Counter(t.layer for t in board.tracks) == {"F.Cu": 596, "B.Cu": 132, "In1.Cu": 5, "In2.Cu": 7}
    assert len(board.fills) == 56 and len(board.vias) == 447
    assert len(board.footprints) == 127
    pads = [p for fp in board.footprints for p in fp.pads]
    assert len(pads) == 417
    assert Counter(p.kind for p in pads) == {"smd": 318, "thru_hole": 99}
    assert sum(len(fp.pads) == 2 for fp in board.footprints) == 88
    assert_exclusive(board, result)


def test_lmx2820_measured_vias_classes_and_through_hole_barrels(lmx2820):
    board, result = lmx2820
    assert result["via_counts"] == {"total": 447, "ground": 418, "signal": 29,
        "signal_nets": ["CE", "CPOUT", "MUTE", "MUXOUT", "NetC11_1", "NetC13_2", "NetC19_1",
                        "NetC21_1", "NetC3LFA_2", "NetC3LF_1", "NetJ2_10", "NetJ2_9",
                        "NetR38_1", "SCK", "SDI", "VCC", "VCCDIG"], "through_hole_pads": 99}
    assert len({v.net for v in board.vias if v.net != "GND"}) == 17
    classes = [c for c in result["via_classes"] if c["source_kind"] == "via"]
    assert len(classes) == 2
    assert {(tuple(c["pad_size_mm"]), c["drill_mm"], c["count"]) for c in classes} == {
        ((0.508, 0.508), 0.3, 444), ((0.4064, 0.4064), 0.2032, 3)}
    assert all(c["layers"] == ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"] for c in classes)
    assert sum(b["source_kind"] == "through_hole_pad" for b in result["barrels"]) == 99


def test_lmx2820_u1_and_netc33_members_are_pinned(lmx2820):
    board, result = lmx2820
    u1 = next(fp for fp in board.footprints if fp.ref == "U1")
    assert len(u1.pads) == 74 and len({p.net for p in u1.pads}) == 36
    block = next(b for b in result["blocks"] if b.get("reference") == "U1")
    assert block["type"] == "rfic" and block["model_kind"] == "ports_only"
    assert block["pad_count"] == 74 and block["net_count"] == 36
    assert len(block["ports"]) == 35 and len(block["pin_map"]) == 74
    assert {(fp.ref, p.number) for fp in board.footprints for p in fp.pads if p.net == "NetC33_2"} == {
        ("C33", "2"), ("R33", "2"), ("R34", "1"), ("R35", "2")}


def test_lmx2820_dielectric_loss_is_file_data(lmx2820):
    board, result = lmx2820
    dielectric = [s for s in board.stack if s.kind == "dielectric"]
    assert not board.stack_assumed
    assert [(s.thickness, s.eps_r, s.tan_d) for s in dielectric] == [
        (0.254, 3.66, 0.02), (0.57912, 4.2, 0.02), (0.57912, 4.2, 0.02)]
    rows = [s for s in result["stack"] if s["kind"] == "dielectric"]
    assert all(s["tan_d_source"] == "file" and s["eps_r_source"] == "file" for s in rows)
