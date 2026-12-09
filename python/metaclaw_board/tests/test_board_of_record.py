"""One board of record (WEB-041): "create empty board" and a page's drafted board become stored boards.

Software checks on generated board text: the service parses, stores, lists, revises and removes a
created board through the same routes as an upload. No KiCad run and no solve happens here.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("numpy", reason="Board service requires numpy")
pytest.importorskip("shapely", reason="Board service requires shapely")

from metaclaw_board import worker as W
from metaclaw_board.board import Board
from metaclaw_board.service import PREFIX, BoardService, RequestError

from . import edit_boards as EB
from .test_worker import PipeWorker

EMPTY = {"schema": W.EMPTY_SCHEMA, "name": "amp board", "width_mm": 40, "height_mm": 25}
DRAFT = {
    "schema": W.DRAFT_SCHEMA, "name": "lna-draft",
    "outline_mm": [[0, 0], [30, 0], [30, 12], [0, 12]],
    "dielectric": {"material": "RO4350B", "thickness_mm": 0.254, "epsilon_r": 3.66, "loss_tangent": 0.0037},
    "tracks": [{"net": "RF", "layer": "F.Cu", "width_mm": 0.55, "points_mm": [[4, 6], [15, 6], [26, 6]]},
               {"net": "BIAS", "layer": "F.Cu", "width_mm": 0.2, "points_mm": [[15, 6], [15, 10]]}],
    "vias": [{"net": "GND", "at_mm": [2, 2], "diameter_mm": 0.6, "drill_mm": 0.3}],
    "holes": [{"at_mm": [27.5, 2.5], "drill_mm": 3.2}],
    "zones": [{"net": "GND", "layer": "B.Cu", "points_mm": [[0, 0], [30, 0], [30, 12], [0, 12]]}],
}


@pytest.fixture
def svc(tmp_path):
    service = BoardService(tmp_path / "data", kicad_cli=False)
    try:
        yield service
    finally:
        service.close()


def post(service, route, body):
    return service.dispatch("POST", PREFIX + route, json.dumps(body).encode("utf-8"), "application/json")


def refused(service, route, body, match, status=400):
    with pytest.raises(RequestError, match=match) as caught:
        post(service, route, body)
    assert caught.value.status == status
    return caught.value


# ---- board text ---------------------------------------------------------------------------------

def test_draft_text_is_deterministic_and_parsed_by_the_reader(tmp_path):
    first, facts = W.board_text_from_draft(DRAFT)
    again, _ = W.board_text_from_draft(json.loads(json.dumps(DRAFT)))
    assert first == again and "\r" not in first
    assert facts == {"name": "lna-draft", "counts": {"copper_layers": 2, "nets": 3, "outline_points": 4,
                                                     "segments": 3, "vias": 1, "holes": 1, "zones": 1, "ports": 0}}
    path = tmp_path / "draft.kicad_pcb"
    path.write_bytes(first.encode("utf-8"))
    board = Board(path)
    assert board.copper_layers == ["F.Cu", "B.Cu"]
    assert sorted({track.net for track in board.tracks}) == ["BIAS", "RF"]
    assert sorted(track.width for track in board.tracks) == [0.2, 0.55, 0.55]
    assert len(board.vias) == 1
    assert board.stack_assumed is False
    dielectric = [slab for slab in board.stack if slab.eps_r and slab.thickness == pytest.approx(0.254)]
    assert len(dielectric) == 1 and dielectric[0].eps_r == pytest.approx(3.66)


def test_empty_request_is_a_rectangle_without_copper():
    draft = W.empty_board_draft(EMPTY)
    assert draft["outline_mm"] == [[0.0, 0.0], [40.0, 0.0], [40.0, 25.0], [0.0, 25.0]]
    text, facts = W.board_text_from_draft(draft)
    assert facts["counts"] == {"copper_layers": 2, "nets": 0, "outline_points": 4, "segments": 0, "vias": 0,
                               "holes": 0, "zones": 0, "ports": 0}
    assert text.count("(gr_line") == 4 and "(segment" not in text and "(zone" not in text


def test_four_layer_stack_divides_the_dielectric(tmp_path):
    text, _ = W.board_text_from_draft(W.empty_board_draft(dict(EMPTY, copper_layers=4)))
    path = tmp_path / "four.kicad_pcb"
    path.write_bytes(text.encode("utf-8"))
    board = Board(path)
    assert board.copper_layers == ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    assert text.count('(type "core") (thickness 0.5)') == 3


# ---- stored as a board of record ----------------------------------------------------------------

def test_empty_board_is_stored_listed_read_revised_and_removed(svc):
    reply = post(svc, "boards/create-empty", EMPTY)
    identity = reply["id"]
    assert reply["ok"] is True and reply["revision"] == "r0000"
    assert reply["created"]["schema"] == W.CREATED_SCHEMA and reply["created"]["origin"] == "empty"
    assert reply["created"]["zones_filled"] is False
    row = next(row for row in svc.dispatch("GET", PREFIX + "boards", b"", "")["boards"] if row["id"] == identity)
    assert row["origin"] == "empty" and row["title"] == "amp board" and row["name"] == "board.kicad_pcb"
    opened = svc.dispatch("GET", f"{PREFIX}boards/{identity}", b"", "")
    assert opened == {"ok": True, "id": identity, "revision": "r0000", "board": reply["board"]}
    stored = svc.dispatch("GET", f"{PREFIX}boards/{identity}/file", b"", "")
    assert stored.data.decode("utf-8") == W.board_text_from_draft(W.empty_board_draft(EMPTY))[0]
    revisions = svc.dispatch("GET", f"{PREFIX}boards/{identity}/revisions", b"", "")
    assert [entry["id"] for entry in revisions["revisions"]] == ["r0000"]
    assert post(svc, f"boards/{identity}/remove", {}) == {"ok": True, "id": identity}
    assert svc.dispatch("GET", PREFIX + "boards", b"", "")["boards"] == []


def test_drafted_board_has_the_same_reads_as_an_uploaded_board(svc, tmp_path):
    drafted = post(svc, "boards/create-from-draft", DRAFT)
    uploaded = svc.dispatch("POST", PREFIX + "boards", EB.write(tmp_path).read_bytes(), "application/octet-stream")
    assert drafted["created"]["origin"] == "draft" and "created" not in uploaded
    assert set(drafted["board"]) == set(uploaded["board"])
    nets = {row["name"]: row for row in drafted["board"]["nets"]}
    # The net list is the reader's: it names nets with tracks or pads (GND here has a via and an unfilled zone).
    assert {"RF", "BIAS"} <= set(nets) and nets["RF"]["widths"] == [0.55]
    for identity in (drafted["id"], uploaded["id"]):
        for read in ("document", "inventory", "coverage", "parts", "blocks"):
            assert svc.dispatch("GET", f"{PREFIX}boards/{identity}/{read}", b"", "")["ok"] is True
        assert post(svc, f"boards/{identity}/revisions", {})["head"] == "r0000"
    layer = post(svc, f"boards/{drafted['id']}/layer", {"name": "F.Cu"})
    assert any(path["net"] == "RF" and path["d"] for path in layer["paths"])
    selection = post(svc, f"boards/{drafted['id']}/selection", {"net": "RF"})
    assert selection["ok"] is True


def test_each_create_makes_a_separate_board_and_capabilities_name_the_routes(svc):
    first, second = post(svc, "boards/create-empty", EMPTY), post(svc, "boards/create-empty", EMPTY)
    assert first["id"] != second["id"]
    creates = svc.dispatch("GET", PREFIX + "capabilities", b"", "")["creates"]
    assert creates["empty"] == {"route": "boards/create-empty", "schema": W.EMPTY_SCHEMA}
    assert creates["draft"] == {"route": "boards/create-from-draft", "schema": W.DRAFT_SCHEMA}
    assert creates["maximum_bytes"] == W.MAX_DRAFT_BYTES and creates["copper_layers"] == [2, 4]


# ---- refusals: nothing is stored ----------------------------------------------------------------

@pytest.mark.parametrize("update, match", [
    ({"schema": "metaclaw.board-empty/2"}, "schema must be"),
    ({"width_mm": 0.5}, "width_mm must be a number"),
    ({"height_mm": float("1e9")}, "height_mm must be a number"),
    ({"width_mm": True}, "width_mm must be a number"),
    ({"copper_layers": 3}, "copper_layers must be 2 or 4"),
    ({"name": 'a"b'}, "name must be"),
    ({"outline_mm": [[0, 0], [1, 0], [1, 1]]}, "unknown field outline_mm"),
    ({"dielectric": {"epsilon_r": 0.5}}, "dielectric.epsilon_r"),
])
def test_empty_refusals_name_the_field_and_store_nothing(svc, update, match):
    error = refused(svc, "boards/create-empty", dict(EMPTY, **update), match)
    assert error.kind == "DraftRefused"
    assert svc.dispatch("GET", PREFIX + "boards", b"", "")["boards"] == []


@pytest.mark.parametrize("update, match", [
    ({"outline_mm": [[0, 0], [1, 0]]}, "outline_mm must be 3 to"),
    ({"outline_mm": [[0, 0], [1, 0], [2, 0]]}, "enclose an area"),
    ({"outline_mm": [[0, 0], [1, 0], [1, "1"]]}, "outline_mm must be a number"),
    ({"tracks": [{"net": "RF", "layer": "In1.Cu", "width_mm": 0.2, "points_mm": [[0, 0], [1, 1]]}]},
     r"tracks\[0\].layer must be one of F.Cu, B.Cu"),
    ({"tracks": [{"net": "RF", "layer": "F.Cu", "width_mm": 0, "points_mm": [[0, 0], [1, 1]]}]},
     r"tracks\[0\].width_mm"),
    ({"tracks": [{"net": "RF", "layer": "F.Cu", "width_mm": 0.2, "points_mm": [[0, 0], [0, 0]]}]},
     "repeats a point"),
    ({"tracks": [{"net": 'R")(', "layer": "F.Cu", "width_mm": 0.2, "points_mm": [[0, 0], [1, 1]]}]},
     r"tracks\[0\].net"),
    ({"vias": [{"net": "GND", "at_mm": [1, 1], "diameter_mm": 0.3, "drill_mm": 0.3}]}, "drill_mm must be below"),
    ({"holes": [{"at_mm": [1, 1], "drill_mm": 3.2, "plated": True}]}, r"holes\[0\] has unknown field plated"),
    ({"zones": [{"net": "GND", "layer": "B.Cu", "points_mm": [[0, 0], [1, 1]]}]}, r"zones\[0\].points_mm"),
    ({"accept": True}, "request has unknown field accept"),
    ({"tracks": "all"}, "tracks must be a list"),
])
def test_draft_refusals_name_the_field_and_store_nothing(svc, update, match):
    refused(svc, "boards/create-from-draft", dict(DRAFT, **update), match)
    assert svc.dispatch("GET", PREFIX + "boards", b"", "")["boards"] == []


def test_create_routes_refuse_other_methods_content_types_and_oversize_bodies(svc):
    body = json.dumps(EMPTY).encode("utf-8")
    with pytest.raises(RequestError) as media:
        svc.dispatch("POST", PREFIX + "boards/create-empty", body, "application/octet-stream")
    assert media.value.status == 415
    with pytest.raises(RequestError) as large:
        svc.dispatch("POST", PREFIX + "boards/create-from-draft", b" " * (W.MAX_DRAFT_BYTES + 1), "application/json")
    assert large.value.status == 413
    with pytest.raises(RequestError) as method:
        svc.dispatch("GET", PREFIX + "boards/create-empty", b"", "")
    assert method.value.status == 400          # not a board id: a create route answers POST only
    with pytest.raises(RequestError, match="must be an object"):
        svc.dispatch("POST", PREFIX + "boards/create-empty", b"[]", "application/json")


# ---- through the worker's pipes -----------------------------------------------------------------

def test_worker_pipes_create_reopen_after_restart_and_refuse(tmp_path):
    root = tmp_path / "board-data"
    first = PipeWorker(root)
    try:
        created = first.request("POST", "boards/create-from-draft", DRAFT)
        identity = created["id"]
        assert created["created"]["counts"]["segments"] == 3
        refusal = first.request("POST", "boards/create-empty", dict(EMPTY, width_mm=-1), status=400)
        assert refusal["kind"] == "DraftRefused"
    finally:
        first.close()
    second = PipeWorker(root)
    try:
        reopened = second.request("GET", "boards/" + identity)
        assert reopened["board"] == created["board"] and reopened["revision"] == "r0000"
        rows = second.request("GET", "boards")["boards"]
        assert [(row["id"], row["origin"], row["title"]) for row in rows] == [(identity, "draft", "lna-draft")]
    finally:
        second.close()
