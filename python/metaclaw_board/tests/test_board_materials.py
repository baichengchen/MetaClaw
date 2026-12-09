"""Stackup materials through the shared catalogue (SOL-004): resolution, reported differences, assumed stacks."""
import re

import pytest

pytest.importorskip("shapely", reason="Board materials require shapely")

from metaclaw_board import materials as M
from metaclaw_board.board import Board

from . import edit_boards as EB
from .test_board_brep import FIXTURES


def _board(tmp_path, text, name="board.kicad_pcb"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8", newline="\n")
    return Board(path)


def _rows(board):
    return {r["name"]: r for r in M.stack_materials(board)["layers"]}


def test_named_laminate_resolves_and_its_differences_are_reported_not_applied():
    board = Board(FIXTURES / "fx_line.kicad_pcb")          # RO4350B, eps_r 3.66, loss tangent 0.0037
    out = M.stack_materials(board)
    assert out["schema"] == M.SCHEMA and out["assumed"] is False
    rows = _rows(board)
    die = rows["dielectric 1"]
    assert (die["material_text"], die["catalogue_id"], die["values_from"]) == ("RO4350B", "ro4350", "file")
    assert (die["eps_r"], die["loss_tangent"]) == (3.66, 0.0037)          # the file's numbers, unchanged
    assert die["matches_catalogue"] is False and set(die["differences"]) == {"loss_tangent"}
    diff = die["differences"]["loss_tangent"]
    assert (diff["file"], diff["catalogue"]) == (0.0037, 0.004) and diff["difference"] == pytest.approx(-0.0003)
    assert board.layer("dielectric 1").eps_r == 3.66 and board.layer("dielectric 1").tan_d == 0.0037
    for name in ("F.Cu", "B.Cu"):
        assert rows[name]["kind"] == "copper" and rows[name]["catalogue_id"] == "copper"
    # Layers keep the stack's z: copper and dielectric ranges touch and do not overlap.
    spans = sorted((r["z0_mm"], r["z1_mm"]) for r in out["layers"])
    assert all(a[1] == pytest.approx(b[0]) for a, b in zip(spans, spans[1:]))


def test_fr4_difference_in_permittivity(tmp_path):
    rows = _rows(_board(tmp_path, EB.board_text()))
    die = rows["dielectric 1"]
    assert die["catalogue_id"] == "fr4_epoxy" and set(die["differences"]) == {"epsilon_r"}
    assert die["differences"]["epsilon_r"]["file"] == 4.2 and die["differences"]["epsilon_r"]["catalogue"] == 4.4


def test_unknown_material_text_does_not_resolve(tmp_path):
    rows = _rows(_board(tmp_path, EB.board_text().replace('(material "FR4")', '(material "Mystery laminate")')))
    die = rows["dielectric 1"]
    assert die["material_text"] == "Mystery laminate" and die["catalogue_id"] is None
    assert die["matches_catalogue"] is False and die["differences"] == {} and die["eps_r"] == 4.2


def test_absent_material_and_parser_defaults_are_named():
    rows = _rows(Board(FIXTURES / "fx_kicad10.kicad_pcb"))
    assert rows["dielectric 1"]["catalogue_id"] is None               # "Rogers R04350B" (zero, not O)
    assert rows["dielectric 2"]["material_text"] is None and rows["dielectric 2"]["catalogue_id"] is None
    assert rows["dielectric 2"]["values_from"] == "file, parser default for loss_tangent"


def test_assumed_stack_is_flagged(tmp_path):
    text = re.sub(r"\t\t\(stackup\n.*?\n\t\t\)\n", "", EB.board_text(), flags=re.S)
    assert "stackup" not in text
    board = _board(tmp_path, text)
    out = M.stack_materials(board)
    assert board.stack_assumed and out["assumed"] is True
    assert any("assumed" in note for note in out["notes"])
    die = next(r for r in out["layers"] if r["kind"] == "dielectric")
    assert die["values_from"] == "assumed stack" and die["catalogue_id"] == "fr4_epoxy"
    assert set(die["differences"]) == {"epsilon_r"}                    # assumed 4.5 against the catalogue's 4.4


def test_missing_catalogue_is_a_plain_refusal(monkeypatch):
    monkeypatch.setattr(M, "catalogue", None)
    assert not M.available()
    with pytest.raises(M.CatalogueUnavailable, match="not installed with this worker"):
        M.stack_materials(Board(FIXTURES / "fx_line.kicad_pcb"))
