"""Regression tests for reviewed persistence boundaries; no solver/model calls."""
from contextlib import contextmanager
import json
from pathlib import Path

import pytest

from metaclaw_core.ado.persistence import ArtifactStore, RevisionConflict, decode


@pytest.mark.parametrize("raw", ['1e309', '-1e309', '{"v":[1e999]}', 'NaN', 'Infinity'])
def test_json_numeric_overflow_never_enters_receipts(raw):
    with pytest.raises(ValueError, match="Nonfinite"):
        decode(raw)


def document():
    return {"id": "run_review", "entity_kind": "run", "schema_version": "ado.run.v1",
            "scientific_status": "UNVERIFIED", "setup": {"id": "setup_old", "revision": 13}}


def test_committed_checkpoint_revision_is_current_and_nested_history_is_preserved(tmp_path):
    store = ArtifactStore(tmp_path)
    first = store.save("run", document(), None, "CREATE", {"checkpoint.yaml": document()})
    second = store.save("run", first, first["revision"], "EDIT", {"checkpoint.yaml": first, "setup_result.yaml": first})
    package = store.package(second["id"])
    assert package["state"]["revision"] == 2
    for name in ("checkpoint.yaml", "setup_result.yaml"):
        artifact = decode(package["artifacts"]["revisions/000002/" + name])
        assert artifact["revision"] == second["revision"]
        assert artifact["updated_at"] == second["updated_at"]
        assert artifact["setup"]["revision"] == 13
    assert decode(package["artifacts"]["revisions/000001/checkpoint.yaml"])["revision"] == 1


@pytest.mark.parametrize("mode", ["package", "replay"])
def test_readers_keep_one_database_snapshot_during_concurrent_commit(tmp_path, mode):
    reader = ArtifactStore(tmp_path)
    writer = ArtifactStore(tmp_path)
    saved = reader.save("run", document(), None, "CREATE", {"checkpoint.yaml": document()})
    with reader.connection() as db:
        db.execute("PRAGMA journal_mode=WAL")
    original_connection = reader.connection
    committed = []

    class Cursor:
        def __init__(self, cursor):
            self.cursor = cursor
        def fetchone(self):
            result = self.cursor.fetchone()
            if not committed:
                committed.append(writer.save("run", {**saved, "marker": "new"}, 1, "EDIT",
                                             {"checkpoint.yaml": saved}))
            return result

    class Connection:
        def __init__(self, db):
            self.db = db
        def execute(self, sql, *args):
            result = self.db.execute(sql, *args)
            return Cursor(result) if sql.startswith("SELECT document FROM entities") else result

    @contextmanager
    def interleave():
        with original_connection() as db:
            yield Connection(db)

    reader.connection = interleave
    result = getattr(reader, mode)(saved["id"])
    state = result["state"] if mode == "package" else result["final_state"]
    assert state["revision"] == 1
    assert committed[0]["revision"] == 2
    if mode == "package":
        assert len(result["events"]) == 1
        assert set(result["artifacts"]) == {"revisions/000001/checkpoint.yaml"}
    else:
        assert result["event_count"] == 1
    assert writer.get(saved["id"])["revision"] == 2


@pytest.mark.parametrize("name", ["../escape", ".", "a/./b", "a//b", "/absolute", "AUX.txt", "a/CON", "a."])
def test_invalid_artifact_names_rollback_document_and_event(tmp_path, name):
    store = ArtifactStore(tmp_path)
    with pytest.raises(ValueError, match="artifact",):
        store.save("run", document(), None, "CREATE", {name: "data"})
    with pytest.raises(KeyError):
        store.get("run_review")
    assert store.events("run_review") == []


def test_case_colliding_artifact_names_are_rejected_transactionally(tmp_path):
    store = ArtifactStore(tmp_path)
    with pytest.raises(ValueError, match="collide"):
        store.save("run", document(), None, "CREATE", {"a.txt": "one", "A.txt": "two"})
    assert store.events("run_review") == []


def test_export_is_published_after_all_real_artifacts_are_written(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    state = store.save("run", document(), None, "CREATE", {"summary.md": "Measured nothing.\n"})
    destination = store.export_directory(state["id"], tmp_path / "export")
    manifest = decode((destination / "manifest.yaml").read_text(encoding="utf8"))
    assert manifest["publication_state"] == "READY" and manifest["scientific_status"] == "UNVERIFIED"
    assert manifest["revision"] == 1
    assert all((destination / name).is_file() for name in manifest["files"])
    assert (destination / "revisions/000001/summary.md").read_text() == "Measured nothing.\n"
    with pytest.raises(FileExistsError):
        store.export_directory(state["id"], destination)


def test_failed_export_never_publishes_a_partial_package(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path / "store")
    store.save("run", document(), None, "CREATE")
    original = Path.open
    def fail_event_file(path, *args, **kwargs):
        if path.name == "events.yaml":
            raise OSError("test disk failure")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", fail_event_file)
    with pytest.raises(OSError, match="disk failure"):
        store.export_directory("run_review", tmp_path / "export")
    assert not (tmp_path / "export").exists()
    assert not list(tmp_path.glob(".ado-export-*"))


def test_export_revalidates_paths_even_if_database_artifact_was_corrupted(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    store.save("run", document(), None, "CREATE")
    with store.connection() as db:
        db.execute("INSERT INTO artifacts VALUES(?,?,?)", ("run_review", "../outside.txt", "bad"))
    with pytest.raises(ValueError, match="artifact"):
        store.export_directory("run_review", tmp_path / "export")
    assert not (tmp_path / "outside.txt").exists()
    assert not (tmp_path / "export").exists()


def test_stale_edit_and_corrupt_journal_cannot_export_as_consistent(tmp_path):
    store = ArtifactStore(tmp_path)
    saved = store.save("run", document(), None, "CREATE")
    with pytest.raises(RevisionConflict):
        store.save("run", saved, 2, "STALE")
    bad = {**saved, "scientific_status": "CLAIM_CHANGED"}
    with store.connection() as db:
        db.execute("UPDATE events SET document=? WHERE id=?", (json.dumps(bad), saved["id"]))
    with pytest.raises(ValueError, match="disagrees"):
        store.package(saved["id"])
    with pytest.raises(ValueError, match="disagrees"):
        store.replay(saved["id"])

