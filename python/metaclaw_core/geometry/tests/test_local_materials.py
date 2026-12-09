"""Document-local materials: a board's own dielectric numbers survive import into a geometry draft."""
from pathlib import Path

import pytest

from metaclaw_core import geometry as g
from metaclaw_core.geometry import assistant_tools as T, drafts

FIXTURE = Path(__file__).resolve().parents[3] / "metaclaw_board/tests/fixtures/fx_kicad10.kicad_pcb"


class NoKernel:
    def available(self):
        return False


@pytest.fixture(scope="module")
def board_document():
    brep = pytest.importorskip("metaclaw_board.brep", reason="metaclaw_board dependencies are missing")
    board = pytest.importorskip("metaclaw_board.board", reason="metaclaw_board dependencies are missing")
    if not FIXTURE.is_file():
        pytest.skip("the board fixture is not in this checkout")
    return brep.model_document(board.Board(FIXTURE))["model"]


def test_board_document_becomes_a_draft_with_its_own_dielectric_numbers(tmp_path, board_document):
    store = drafts.DraftStore(tmp_path)
    row = store.create(document=board_document)
    assert row["parts"] == len(board_document["parts"])
    draft = store.current(row["id"])
    local = draft["local_materials"]
    assert set(local) == {m for m in board_document["materials"] if m.startswith("board_dielectric_")}
    assert local["board_dielectric_1"] == {"epsilon_r": 3.66, "mu_r": 1.0, "loss_tangent": 0.0037,
                                           "origin": "document"}
    exported = store.document(row["id"])
    assert exported["materials"] == board_document["materials"]
    assert g.BrepModel.from_dict(exported).to_dict()["parts"] == board_document["parts"]

    box = T.Toolbox(store, row["id"], NoKernel())
    described = box.call("describe_part", {"part": "die.dielectric_1"})
    assert ("board_dielectric_1 (from the imported document, not in the catalogue): eps_r 3.66, loss tangent "
            "0.0037") in described["summary"]
    assert "from the imported document" in box.call("list_parts", {"role": "dielectric"})["summary"]
    assert "from the imported document" in box.call("model_summary")["summary"]
    listed = box.call("list_materials")
    assert "document-local materials" in listed["summary"] and "board_dielectric_1" in listed["summary"]
    checked = box.call("check_model")
    assert "- note: board_dielectric_1 (from the imported document" in checked["summary"]
    assert checked["result"]["problems"] == []

    changed = box.call("set_material", {"part": "die.dielectric_1", "material": "ro4350"})
    assert changed["status"] == "ok", changed["summary"]
    exported = store.document(row["id"])
    assert "board_dielectric_1" not in exported["materials"] and "ro4350" in exported["materials"]
    assert "board_dielectric_2" in exported["materials"]
    refused = box.call("set_material", {"part": "die.dielectric_2", "material": "board_dielectric_1"})
    assert refused["status"] == "invalid_arguments" and "must be one of" in refused["summary"]


def _document(materials, parts):
    return {"schema": "metaclaw.brep-model/1", "name": "doc", "units": "mm", "materials": materials,
            "parts": parts}


def _part(ident, material, role="dielectric"):
    return {"id": ident, "role": role, "material": material, "shape": g.box((0, 0, 0), (1, 1, 1))}


def test_resolving_id_with_other_numbers_is_still_refused(tmp_path):
    store = drafts.DraftStore(tmp_path)
    document = _document({"RO4350B": {"epsilon_r": 3.48, "mu_r": 1.0, "loss_tangent": 0.0037}},
                         [_part("sub", "RO4350B")])
    with pytest.raises(drafts.DraftError, match="catalogue record ro4350 has 3.66"):
        store.create(document=document)


def test_local_numbers_role_rule_and_count_bound(tmp_path):
    store = drafts.DraftStore(tmp_path)
    metal = _document({"brass_x": {"epsilon_r": 1.0, "mu_r": 1.0, "conductivity_s_m": 1.5e7}},
                      [_part("p", "brass_x", "conductor")])
    draft = store.current(store.create(document=metal)["id"])
    assert draft["local_materials"]["brass_x"]["conductivity_s_m"] == 1.5e7
    with pytest.raises(drafts.DraftError, match="document-local conductor material"):
        store.create(document=_document(metal["materials"], [_part("p", "brass_x", "dielectric")]))
    with pytest.raises(drafts.DraftError, match="document-local dielectric material"):
        store.create(document=_document({"goo": {"epsilon_r": 2.0}}, [_part("p", "goo", "conductor")]))
    with pytest.raises(drafts.DraftError, match="loss_tangent must be at least 0"):
        store.create(document=_document({"goo": {"epsilon_r": 2.0, "loss_tangent": -0.1}}, [_part("p", "goo")]))
    many = {f"mat_{i}": {"epsilon_r": 2.0, "loss_tangent": 0.001} for i in range(drafts.LOCAL_MATERIAL_LIMIT + 1)}
    parts = [_part(f"p{i}", f"mat_{i}") for i in range(drafts.LOCAL_MATERIAL_LIMIT + 1)]
    with pytest.raises(drafts.DraftError, match=f"more than {drafts.LOCAL_MATERIAL_LIMIT} materials"):
        store.create(document=_document(many, parts))
    fits = {k: v for k, v in list(many.items())[:drafts.LOCAL_MATERIAL_LIMIT]}
    row = store.create(document=_document(fits, parts[:drafts.LOCAL_MATERIAL_LIMIT]))
    assert len(store.current(row["id"])["local_materials"]) == drafts.LOCAL_MATERIAL_LIMIT
