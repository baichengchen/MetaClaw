"""Draft store: empty drafts, revisions, bounded history, undo and export (no kernel)."""
import json

import pytest

from metaclaw_core import geometry as g
from metaclaw_core.geometry import drafts

BOX = {"id": "sub", "role": "dielectric", "material": "ro4350", "shape": g.box((0, 0, 0), (10, 5, 0.5))}


def test_empty_draft_is_stored_listed_and_exported(tmp_path):
    store = drafts.DraftStore(tmp_path)
    row = store.create("empty one")
    assert drafts.MODEL_ID.fullmatch(row["id"]) and row == {"id": row["id"], "name": "empty one", "parts": 0,
                                                             "revision": 0}
    assert store.list() == [row]
    document = store.document(row["id"])
    assert document["schema"] == "metaclaw.brep-model/1" and document["parts"] == []
    record = json.loads(store.path(row["id"]).read_text())
    assert record["schema"] == drafts.SCHEMA and record["history"][0]["change"] == "created empty"
    assert not list((tmp_path / "models").glob("*.tmp"))


def test_commit_undo_and_revision_numbers_are_never_reused(tmp_path):
    store = drafts.DraftStore(tmp_path)
    ident = store.create()["id"]
    one = store.commit(ident, {"parts": [BOX]}, "add sub")
    two = store.commit(ident, {"parts": [BOX, {**BOX, "id": "sub2"}]}, "add sub2")
    assert (one, two) == (1, 2) and len(store.current(ident)["parts"]) == 2
    assert store.undo(ident) == {"undone": 2, "undone_change": "add sub2", "revision": 1}
    assert store.current(ident)["revision"] == 1
    three = store.commit(ident, {"parts": []}, "clear")
    assert three == 3 and [h["revision"] for h in store.history(ident)] == [0, 1, 3]
    store.undo(ident), store.undo(ident)
    with pytest.raises(drafts.DraftError, match="nothing to undo"):
        store.undo(ident)


def test_history_is_bounded(tmp_path):
    store = drafts.DraftStore(tmp_path, history_limit=5)
    ident = store.create()["id"]
    for index in range(12):
        store.commit(ident, {"parts": [BOX]}, f"change {index}")
    history = store.history(ident)
    assert [h["revision"] for h in history] == [8, 9, 10, 11, 12] and history[-1]["current"]
    for _ in range(4):
        store.undo(ident)
    with pytest.raises(drafts.DraftError, match="revision 8 is the oldest"):
        store.undo(ident)


def test_export_fills_materials_from_the_catalogue_and_drops_sources(tmp_path):
    draft = {"name": "ms", "parts": [
        {**BOX},
        {"id": "trace", "role": "conductor", "material": "copper", "shape": g.trace([(0, 2.5), (10, 2.5)], 1, 0.5, 0.035),
         "source": {"kind": "trace", "width_mm": 1}},
        {"id": "gnd", "role": "conductor", "material": "pec", "shape": g.box((0, 0, -0.1), (10, 5, 0.1))}]}
    document = drafts.export(draft)
    assert set(document["materials"]) == {"ro4350", "copper"}
    assert all("source" not in p for p in document["parts"])
    model = g.BrepModel.from_dict(document)
    assert [p["id"] for p in model.parts] == ["sub", "trace", "gnd"]


def test_create_from_a_document_resolves_names_and_refuses_own_numbers(tmp_path):
    store = drafts.DraftStore(tmp_path)
    model = g.BrepModel("doc")
    model.add_material("RO4350B", epsilon_r=3.66, loss_tangent=0.004)
    model.add_part("sub", g.box((0, 0, 0), (1, 1, 1)), role="dielectric", material="RO4350B")
    row = store.create(document=model.to_dict())
    assert store.current(row["id"])["parts"][0]["material"] == "ro4350"
    own = g.BrepModel("own")
    own.add_material("ptfe", epsilon_r=2.05, loss_tangent=0.0002)
    own.add_part("sub", g.box((0, 0, 0), (1, 1, 1)), role="dielectric", material="ptfe")
    with pytest.raises(drafts.DraftError, match="carries epsilon_r 2.05 but the catalogue record teflon has 2.1"):
        store.create(document=own.to_dict())
    odd = g.BrepModel("odd")
    odd.add_material("mystery", epsilon_r=5)
    odd.add_part("sub", g.box((0, 0, 0), (1, 1, 1)), role="dielectric", material="mystery")
    kept = store.current(store.create(document=odd.to_dict())["id"])        # not in the catalogue: kept as local
    assert kept["local_materials"]["mystery"]["epsilon_r"] == 5 and kept["parts"][0]["material"] == "mystery"
    bare = g.BrepModel("bare")
    bare.add_part("x", g.box((0, 0, 0), (1, 1, 1)), role="conductor", material="unobtainium")
    with pytest.raises(drafts.DraftError, match="not in the catalogue and the document gives no numbers"):
        store.create(document=bare.to_dict())
    wrong_role = g.BrepModel("role")
    wrong_role.add_part("x", g.box((0, 0, 0), (1, 1, 1)), role="conductor", material="ro4350")
    with pytest.raises(drafts.DraftError, match="a conductor needs a conductor material"):
        store.create(document=wrong_role.to_dict())
    with pytest.raises(drafts.DraftError, match="not a valid"):
        store.create(document={"schema": "metaclaw.brep-model/1", "units": "mm", "parts": []})


def test_ids_are_checked(tmp_path):
    store = drafts.DraftStore(tmp_path)
    for bad in ("../x", "ABCDEF0123456789", "abc", 5):
        with pytest.raises(drafts.DraftError):
            store.path(bad)
    with pytest.raises(drafts.DraftError, match="no model"):
        store.load("0123456789abcdef")
