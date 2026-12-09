"""Synthetic persistence/export checks; no Flask app, search or native solver."""

import json  # Deliberately creates historical v1 import fixtures only.
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from metaclaw_core import yaml_io
from simulation import filter_studio_store as storage
from simulation.filter_studio_service import FilterStudioService, StudioRequestError, _json_safe
from simulation.filterlib import branched_studio


def test_numerical_progress_scalars_can_be_saved_as_plain_yaml():
    import numpy as np

    progress = _json_safe({'best_fitness': np.float64(.25), 'generation': np.int64(3),
                           'single': np.float32(.5), 'complete': True, 'unavailable': float('inf')})
    assert yaml_io.loads(yaml_io.dumps(progress)) == {'best_fitness': .25, 'generation': 3, 'single': .5,
                                                    'complete': True, 'unavailable': None}


def job(number=1, owner="alice", status="completed"):
    return {"job_id": f"{number:016x}", "owner": owner, "status": status,
            "created_at": float(number), "finished_at": None if status == "running" else float(number + 1),
            "spec": {"label": "test: Ω # literal", "nullable": None}, "search": {"seed": 2},
            "progress": {"iteration": 3}, "best": None, "result": None, "error": None}


def legacy_rows(path, jobs):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in jobs:
        body = {"schema": storage.RECORD_SCHEMA, **item}
        rows.append((item["job_id"], item["owner"], item["created_at"],
                     json.dumps(storage.job_summary(item)).encode(), json.dumps(body).encode()))
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE studio_jobs (job_id TEXT PRIMARY KEY, owner TEXT NOT NULL, "
                     "created_at REAL NOT NULL, summary BLOB NOT NULL, payload BLOB NOT NULL)")
        conn.executemany("INSERT INTO studio_jobs VALUES(?,?,?,?,?)", rows)
        conn.execute("CREATE INDEX studio_jobs_owner_created ON studio_jobs(owner, created_at DESC, job_id DESC)")
        conn.execute("PRAGMA user_version=1")
    return rows


def test_new_yaml_records_preserve_owner_updates_and_listing(tmp_path):
    store = storage.FilterStudioStore(tmp_path)
    first = job()
    store.save(first)
    store.save(job(2, owner="bob"))
    assert store.load(first["job_id"], "alice") == first
    assert store.load(first["job_id"], "bob") is None
    first["progress"]["iteration"] = 9
    store.save(first)
    assert store.load(first["job_id"], "alice")["progress"] == {"iteration": 9}
    assert store.list("alice") == ([storage.job_summary(first)], False)
    with pytest.raises(storage.StudioStoreError, match="owner"):
        store.save({**first, "owner": "bob"})
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        raw = conn.execute("SELECT payload_yaml FROM studio_jobs WHERE job_id=?", (first["job_id"],)).fetchone()[0]
        assert raw.startswith(b"schema:")
        assert yaml_io.loads(raw)["spec"] == first["spec"]
        assert conn.execute("SELECT name FROM sqlite_master WHERE name='studio_jobs_legacy_v1'").fetchone() is None


def test_v1_migration_is_lossless_owner_scoped_and_idempotent(tmp_path):
    store = storage.FilterStudioStore(tmp_path)
    records = [job(), job(2, "bob"), job(3, status="running")]
    original = legacy_rows(store.path, records)
    assert store.load(records[0]["job_id"], "alice") == records[0]
    assert store.load(records[1]["job_id"], "alice") is None
    assert store.load(records[2]["job_id"], "alice") == records[2]
    summaries, _ = store.list("alice")
    assert [item["job_id"] for item in summaries] == [records[2]["job_id"], records[0]["job_id"]]
    records[0]["progress"] = {"iteration": 8}
    store.save(records[0])
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT * FROM studio_jobs_legacy_v1 ORDER BY job_id").fetchall() == original
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        assert {row[1] for row in conn.execute("PRAGMA table_info(studio_jobs)")} == {
            "job_id", "owner", "created_at", "summary_yaml", "payload_yaml"}


@pytest.mark.parametrize("damage", ["malformed", "duplicate_key", "nonfinite", "owner", "summary", "schema"])
def test_invalid_legacy_row_rolls_back_all_rows_and_archive(tmp_path, damage):
    store = storage.FilterStudioStore(tmp_path)
    legacy_rows(store.path, [job(), job(2)])
    with sqlite3.connect(store.path) as conn:
        raw = conn.execute("SELECT payload FROM studio_jobs WHERE job_id=?", (job(2)["job_id"],)).fetchone()[0]
        if damage == "malformed":
            raw = b'{broken'
        elif damage == "duplicate_key":
            raw = raw[:-1] + b',"owner":"alice"}'
        elif damage == "nonfinite":
            raw = raw.replace(b'"iteration": 3', b'"iteration": NaN')
        elif damage == "owner":
            raw = raw.replace(b'"owner": "alice"', b'"owner": "bob"')
        elif damage == "schema":
            raw = raw.replace(storage.RECORD_SCHEMA.encode(), b"unknown/99")
        else:
            conn.execute("UPDATE studio_jobs SET summary=? WHERE job_id=?", (b'{}', job(2)["job_id"]))
        conn.execute("UPDATE studio_jobs SET payload=? WHERE job_id=?", (raw, job(2)["job_id"]))
    with sqlite3.connect(store.path) as conn:
        original = conn.execute("SELECT * FROM studio_jobs ORDER BY job_id").fetchall()
    with pytest.raises(storage.StudioStoreError, match="original rows are unchanged"):
        store.load(job()["job_id"], "alice")
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
        assert conn.execute("SELECT * FROM studio_jobs ORDER BY job_id").fetchall() == original
        assert conn.execute("SELECT name FROM sqlite_master WHERE name='studio_jobs_legacy_v1'").fetchone() is None


def test_size_expansion_failure_leaves_original_v1_rows(tmp_path, monkeypatch):
    store = storage.FilterStudioStore(tmp_path)
    original = legacy_rows(store.path, [job()])
    monkeypatch.setattr(storage, "MAX_JOB_BYTES", 80)
    with pytest.raises(storage.StudioStoreError, match="original rows are unchanged"):
        store.load(job()["job_id"], "alice")
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT * FROM studio_jobs").fetchall() == original
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1


def test_unknown_storage_version_is_not_reinterpreted(tmp_path):
    store = storage.FilterStudioStore(tmp_path)
    original = legacy_rows(store.path, [job()])
    with sqlite3.connect(store.path) as conn:
        conn.execute("PRAGMA user_version=99")
    with pytest.raises(storage.StudioStoreError, match="unsupported storage format"):
        store.save(job())
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT * FROM studio_jobs").fetchall() == original
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 99


def test_migrated_running_checkpoint_recovers_without_worker(tmp_path):
    record = job(status="running")
    legacy_rows(tmp_path / "jobs.sqlite3", [record])
    service = FilterStudioService(tmp_path)
    assert service.list_jobs("alice")["jobs"][0]["status"] == "stopped"
    restored = service.status(record["job_id"], "alice")
    assert restored["status"] == "stopped" and "restarted" in restored["error"]
    assert "thread" not in service._jobs[record["job_id"]]
    with pytest.raises(StudioRequestError) as exc:
        service.status(record["job_id"], "bob")
    assert exc.value.status == 404
    assert storage.FilterStudioStore(tmp_path).load(record["job_id"], "alice")["status"] == "running"


def test_invalid_new_checkpoint_does_not_replace_saved_record(tmp_path):
    store = storage.FilterStudioStore(tmp_path)
    store.save(job())
    with pytest.raises(storage.StudioStoreError, match="bounded YAML"):
        store.save({**job(), "spec": {"value": float("nan")}})
    assert store.load(job()["job_id"], "alice") == job()


def test_yaml_result_file_preserves_legacy_and_rejects_invalid_replacement(tmp_path):
    service = FilterStudioService(tmp_path)
    folder = tmp_path / job()["job_id"]
    folder.mkdir()
    historical = folder / "result.json"
    historical.write_bytes(b'{"historical":"ownerless; never import"}')
    output = service._persist(job(), {"finite": 1.5}, "completed")
    assert Path(output).name == "result.yaml"
    expected = Path(output).read_bytes()
    assert yaml_io.loads(expected)["result"] == {"finite": 1.5}
    assert service._persist(job(), {"invalid": float("inf")}, "completed") is None
    assert Path(output).read_bytes() == expected
    assert historical.read_bytes() == b'{"historical":"ownerless; never import"}'
    assert service.list_jobs("alice")["jobs"] == []


def test_candidate_yaml_export_uses_owned_codec_without_circuit_execution(monkeypatch):
    spec = {"label": "Ω: preserved", "enabled": True}
    candidate = {"id": "candidate-1", "value": 3.25, "assumptions": [None, "literal"]}
    monkeypatch.setattr(branched_studio, "_context", lambda _: SimpleNamespace(spec=spec))
    raw, media, filename = branched_studio.export_candidate(spec, candidate, "yaml")
    assert yaml_io.loads(raw) == {"spec": spec, "candidate": candidate}
    assert media == "application/yaml; charset=utf-8"
    assert filename == "filter-studio-candidate-1.yaml"
    with pytest.raises(branched_studio.StudioSpecError, match="format"):
        branched_studio.export_candidate(spec, candidate, "json")
