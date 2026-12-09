"""Board as named solid parts (SOL-004): ids, areas against the HARP region, z ranges, the model document."""
import json
from pathlib import Path

import pytest

pytest.importorskip("shapely", reason="The board bridge requires shapely")

from shapely.geometry import Polygon
from shapely.ops import unary_union

from metaclaw_board import brep, geom, region as R
from metaclaw_board.board import Board
from metaclaw_board.service import BoardService, RequestError
from metaclaw_core.geometry import model as G

from . import edit_boards as EB

FIXTURES = Path(__file__).parent / "fixtures"


def _area(polygons):
    """Area of serialized polygons [[ring, ...], ...] as region.describe writes them."""
    return unary_union([Polygon(rings[0], rings[1:]) for rings in polygons]).area


def test_part_ids_are_valid_readable_and_stable():
    board = Board(FIXTURES / "fx_kicad10.kicad_pcb")
    first, index = brep.board_model(board)
    second, again = brep.board_model(Board(FIXTURES / "fx_kicad10.kicad_pcb"))
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True) and index == again
    ids = [p["id"] for p in first["parts"]]
    assert len(set(ids)) == len(ids) and ids == list(index["parts"])
    assert all(G._ID.match(i) and brep.PART_ID.match(i) for i in ids)
    assert {"cu.F.Cu.RF", "cu.In1.Cu.GND", "cu.F.Cu.nonet", "die.dielectric_1"} <= set(ids)
    assert any(i.startswith("via.") for i in ids)
    for net, parts in index["by_net"].items():
        assert all(index["parts"][p]["net"] == net for p in parts)
    taken = set()
    assert brep.part_id("cu.F.Cu", "a/b", taken) == "cu.F.Cu.a_b"
    assert brep.part_id("cu.F.Cu", "a_b", taken) == "cu.F.Cu.a_b-2"
    long = brep.part_id("cu.F.Cu", "N" * 100, taken)
    assert len(long) == 64 and brep.part_id("cu.F.Cu", "N" * 100, taken) == long[:62] + "-2"


@pytest.mark.parametrize("fixture,net,layer", [("fx_line", "RF", "F.Cu"), ("fx_stub", "RF", "F.Cu"),
                                               ("fx_kicad10", "RF", "F.Cu")])
def test_copper_area_equals_the_harp_region_polygons(fixture, net, layer):
    board = Board(FIXTURES / f"{fixture}.kicad_pcb")
    _, index = brep.board_model(board)
    part = index["parts"][f"cu.{layer}.{net}"]
    described = R.describe(board, R.extract(board, net), solver_frame=True)       # what layers.json carries
    harp = _area(described["copper"][layer][net])
    assert part["area_mm2"] == pytest.approx(harp, rel=1e-6)
    assert part["area_mm2"] == pytest.approx(geom.copper(board)[layer][net].area, rel=1e-12)
    # The model frame negates KiCad's y, as the solver frame does.
    x0, y0, x1, y1 = geom.copper(board)[layer][net].bounds
    assert part["bounds_mm"][1] == pytest.approx(-y1) and part["bounds_mm"][4] == pytest.approx(-y0)


def test_z_ranges_follow_the_stackup_without_overlap():
    board = Board(FIXTURES / "fx_kicad10.kicad_pcb")
    model, index = brep.board_model(board)
    spans = {}
    for identity, part in index["parts"].items():
        if part["kind"] == "via":
            first, last = board.layer(part["layers"][0]), board.layer(part["layers"][-1])
            assert part["z_mm"] == pytest.approx([min(first.z0, last.z0), max(first.z1, last.z1)])
            continue
        layer = board.layer(part["layer"])
        assert part["z_mm"] == pytest.approx([layer.z0, layer.z1])
        assert part["thickness_mm"] == pytest.approx(layer.thickness)
        spans[part["layer"]] = tuple(part["z_mm"])
    ordered = sorted(spans.values())
    assert len(ordered) == len(board.stack)
    assert all(a[1] <= b[0] + 1e-9 for a, b in zip(ordered, ordered[1:]))
    # Shape bounds of the model agree with the index (exact for prisms; a difference has its base's bounds).
    for part in model["parts"]:
        assert G.bounds(part["shape"]) == pytest.approx(index["parts"][part["id"]]["bounds_mm"], abs=1e-6)


def test_model_document_is_a_brep_model_and_names_its_limits():
    board = Board(FIXTURES / "fx_kicad10.kicad_pcb")
    doc = brep.model_document(board, board_id="0" * 24, revision="r0000")
    assert doc["schema"] == brep.SCHEMA and doc["units"] == "mm" and doc["frame"]["right_handed"]
    model = G.BrepModel.from_dict(doc["model"])
    assert len(model.parts) == doc["index"]["counts"]["parts"] == len(doc["index"]["parts"])
    assert model.to_dict()["parts"] == doc["model"]["parts"]
    holed = doc["index"]["parts"]["cu.F.Cu.nonet"]
    shape = next(p["shape"] for p in doc["model"]["parts"] if p["id"] == "cu.F.Cu.nonet")
    assert holed["holes"] == 1 and shape["op"] == "difference"
    assert shape["tools"][0]["z0"] < shape["base"]["z0"]
    roles = {p["id"]: (p["role"], p["material"]) for p in doc["model"]["parts"]}
    assert roles["die.dielectric_1"] == ("dielectric", "board_dielectric_1")      # text does not resolve
    assert roles["cu.F.Cu.RF"] == ("conductor", "copper")
    assert doc["model"]["materials"]["copper"] == {"epsilon_r": 1.0, "mu_r": 1.0, "conductivity_s_m": 58000000.0}
    text = " ".join(doc["limitations"])
    assert "solder mask" in text and "Via barrels" in text and "not represented" in text
    via = next(p for p in doc["model"]["parts"] if p["id"].startswith("via."))
    assert via["shape"]["op"] == "cylinder" and via["shape"]["axis"] == "z"


def test_matching_catalogue_numbers_use_the_catalogue_id(tmp_path):
    path = tmp_path / "rogers.kicad_pcb"
    path.write_text((FIXTURES / "fx_line.kicad_pcb").read_text(encoding="utf-8").replace(
        "(loss_tangent 0.0037)", "(loss_tangent 0.004)"), encoding="utf-8", newline="\n")
    model, index = brep.board_model(Board(path))
    assert index["parts"]["die.dielectric_1"]["material"] == "ro4350"
    assert model["materials"]["ro4350"] == {"epsilon_r": 3.66, "mu_r": 1.0, "loss_tangent": 0.004}
    _, file_numbers = brep.board_model(Board(FIXTURES / "fx_line.kicad_pcb"))
    row = file_numbers["parts"]["die.dielectric_1"]
    assert row["material"] == "board_dielectric_1" and row["catalogue_id"] == "ro4350"
    assert set(row["differences"]) == {"loss_tangent"} and row["loss_tangent"] == 0.0037


def test_filters_and_the_part_bound():
    board = Board(FIXTURES / "fx_kicad10.kicad_pcb")
    _, index = brep.board_model(board, nets=["RF"], layers=["F.Cu"], include_vias=False, include_dielectric=False)
    assert list(index["parts"]) == ["cu.F.Cu.RF"]
    with pytest.raises(brep.BrepRefused, match="more than max_parts 2. Narrow it: pass nets"):
        brep.board_model(board, max_parts=2)
    with pytest.raises(brep.BrepRefused, match="closest: RF"):
        brep.board_model(board, nets=["RFX"])
    with pytest.raises(brep.BrepRefused, match="copper layer 'In9.Cu' is not on this board"):
        brep.board_model(board, layers=["In9.Cu"])
    with pytest.raises(brep.BrepRefused, match="max_parts must be an integer"):
        brep.board_model(board, max_parts=0)
    assert brep.board_model(board, max_parts=2, bounded=False)[1]["counts"]["parts"] > 2


def test_service_route(tmp_path):
    svc = BoardService(tmp_path / "data", kicad_cli=False)
    try:
        up = svc.dispatch("POST", "/api/board/boards", EB.write(tmp_path).read_bytes(), "application/octet-stream")
        route = f"/api/board/boards/{up['id']}/brep-model"
        post = lambda body: svc.dispatch("POST", route, json.dumps(body).encode(), "application/json")
        doc = post({})
        assert doc["ok"] and doc["schema"] == brep.SCHEMA and doc["board_id"] == up["id"] and doc["revision"] == "r0000"
        assert G.BrepModel.from_dict(doc["model"]).parts and post({}) == doc
        assert list(post({"nets": ["RF"], "include_dielectric": False})["index"]["parts"]) == ["cu.F.Cu.RF"]
        for body, text, status in (({"max_parts": 1}, "Narrow it", 400), ({"colour": 1}, "takes only", 400),
                                   ({"include_vias": "yes"}, "true or false", 400),
                                   ({"revision": "r0009"}, "does not exist", 404)):
            with pytest.raises(RequestError, match=text) as caught:
                post(body)
            assert caught.value.status == status
        caps = svc.dispatch("GET", "/api/board/capabilities", b"", "")
        assert caps["brep"]["route"] == "boards/<id>/brep-model" and caps["brep"]["material_catalogue"] is True
        assert list(caps)[-1] == "brep" and "assistant" in caps
    finally:
        svc.close()
