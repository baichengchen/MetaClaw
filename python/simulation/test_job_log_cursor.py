"""Bounded job-log polling against the real Flask handler and isolated SQLite."""
from __future__ import annotations

from metaclaw_core import yaml_io


import copy
from unittest.mock import patch

import pytest


def yaml_body(response):
    assert response.mimetype == "application/yaml"
    return yaml_io.loads(response.data)


@pytest.fixture
def runtime(monkeypatch):
    import app
    monkeypatch.setattr(app, "JOBS", {})
    monkeypatch.setattr(app, "JOB_STORE", None)
    monkeypatch.setattr(app, "JOB_STORE_INIT_ERROR", None)
    monkeypatch.setattr(app, "SHUTDOWN_REQUESTED", False)
    monkeypatch.setattr(app, "_request_job_owner", lambda: "cursor-test")
    monkeypatch.setattr(app, "_append_console", lambda *a, **kw: None)
    monkeypatch.setattr(app, "_debug_log", lambda *a, **kw: None)
    return app


def read_logs(runtime, job_id, since):
    with runtime.app.test_request_context(f"/api/job/{job_id}?since={since}"):
        return yaml_body(runtime.api_job(job_id))


def test_polling_continues_after_retention_limit(runtime, monkeypatch):
    monkeypatch.setattr(runtime, "MAX_JOB_LOG_LINES", 3)
    job = runtime._new_job("simulate_skill", {}, owner_id="cursor-test")
    for text in ("one", "two", "three"):
        runtime._job_log(job["id"], text)
    first = read_logs(runtime, job["id"], 0)
    assert first["next_index"] == 3
    runtime._job_log(job["id"], "four")
    following = read_logs(runtime, job["id"], first["next_index"])
    assert following["next_index"] == 4
    assert len(following["logs"]) == 1
    assert following["logs"][0].endswith("four")
    assert following["logs_truncated"] is False
    catchup = read_logs(runtime, job["id"], 0)
    assert catchup["logs_truncated"] is True
    assert catchup["log_start_index"] == 1
    assert len(catchup["logs"]) == 3
    assert read_logs(runtime, job["id"], 999)["next_index"] == 4


def test_failed_log_write_rolls_back_cursor_and_content(runtime, monkeypatch):
    monkeypatch.setattr(runtime, "MAX_JOB_LOG_LINES", 1)
    job = runtime._new_job("simulate_skill", {}, owner_id="cursor-test")
    runtime._job_log(job["id"], "retained")
    previous = copy.deepcopy(job)
    with patch.object(runtime, "_persist_job_locked", side_effect=OSError("test failure")):
        with pytest.raises(OSError, match="test failure"):
            runtime._job_log(job["id"], "uncommitted")
    assert job == previous


def test_cursor_survives_store_reopen_and_legacy_payload(runtime, tmp_path):
    from job_store import MAX_JOB_LOG_LINES, SQLiteJobStore
    store = SQLiteJobStore(tmp_path / "jobs.sqlite3")
    job = runtime._new_job("simulate_skill", {}, owner_id="cursor-test")
    job.pop("log_start_index")  # Old records have an implicit zero offset.
    job["logs"] = [f"line {i}" for i in range(MAX_JOB_LOG_LINES + 2)]
    store.create(job, "cursor-test")
    reopened = SQLiteJobStore(store.path).get(job["id"])
    assert reopened.job["log_start_index"] == 2
    runtime.JOBS[job["id"]] = reopened.job
    reply = read_logs(runtime, job["id"], MAX_JOB_LOG_LINES + 1)
    assert reply["logs"] == [f"line {MAX_JOB_LOG_LINES + 1}"]
    assert reply["next_index"] == MAX_JOB_LOG_LINES + 2


def test_job_log_cursor_does_not_expose_another_owners_job(runtime):
    job = runtime._new_job("simulate_skill", {}, owner_id="other-owner")
    runtime._job_log(job["id"], "private")
    with runtime.app.test_request_context(f"/api/job/{job['id']}?since=0"):
        response, status = runtime.api_job(job["id"])
    assert status == 404
    assert "logs" not in yaml_body(response)
