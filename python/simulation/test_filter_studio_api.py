"""Runtime HTTP API for Filter Studio (/api/filter/studio/*).

Searches run the real quasi-static engine with tiny wall-clock budgets; no
HFSS, openEMS or other external solver is launched.
"""

from __future__ import annotations

import json
from metaclaw_core import yaml_io
import copy
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import app as runtime_app  # noqa: E402
import filter_studio_service  # noqa: E402
import runtime_release  # noqa: E402
from filter_studio_service import FilterStudioService  # noqa: E402


TINY = {"population": 8, "generations": 3, "max_seconds": 2.0, "seed": 1, "include_controls": False}


class _YamlAwareResponse(runtime_app.app.response_class):
    """The Studio routes answer application/yaml since the REPO-021 migration; decode it where a test reads JSON."""

    def get_json(self, force=False, silent=False):
        if "yaml" in (self.mimetype or ""):
            return yaml_io.loads(self.get_data(as_text=True))
        return super().get_json(force=force, silent=silent)


@pytest.fixture(autouse=True)
def _yaml_responses(monkeypatch):
    monkeypatch.setattr(runtime_app.app, "response_class", _YamlAwareResponse)


HYDRA_PHYSICAL_SPEC = {"f0_hz": 2.44e9, "bw_hz": 200e6, "order": 6, "return_loss_db": 20.0, "tx_zeros": [-2.4, -1.35, 1.55, 2.8],
                       "topology": "parallel_3x2_6", "technology": "microstrip_parallel_paths",
                       "substrate": {"name": "PLA", "er": 2.70, "h_mm": 1.0, "tand": 0.009, "metal_thickness_um": 60.0}}


def _requires_physical_route_patch():
    """The FIL-005 physical Hydra route in app.py is a shared-file patch applied by the companion lead
    (docs/roadmap/evidence/2026-09-22/filter-progress.md, "Shared change requests"); these tests cover it once applied."""
    if getattr(runtime_app, "_FILTER_HYDRA_PHYSICAL_TECHNOLOGY", None) != "microstrip_parallel_paths":
        pytest.skip("shared app.py patch for the physical Hydra route (FIL-005) is not applied in this checkout")


def _post_yaml(c, url, body):
    """The legacy /api/filter/* routes are @yaml_route handlers: they accept application/yaml bodies only."""
    return c.post(url, data=yaml_io.dumps(body), content_type="application/yaml", headers={"Accept": "application/yaml"})


def test_hydra_physical_route_returns_drawn_copper_and_its_response(client):
    _requires_physical_route_patch()
    c, _ = client
    response = _post_yaml(c, "/api/filter/design", {"spec": HYDRA_PHYSICAL_SPEC})
    assert response.status_code == 200, response.get_data(as_text=True)[:300]
    payload = response.get_json()
    assert payload["success"] is True and payload["route"] == "physical"
    assert payload["spec"]["technology"] == "microstrip_parallel_paths" and payload["geometry"] is None
    physical = payload["physical"]
    candidate = physical["candidate"]
    assert physical["preset_id"] == "hydra6-three-path-pcb-2g44" and physical["studio_spec"]["seed"]["kind"] == "hydra6_three_path"
    assert len(candidate["paths"]) == 3 and all(len(p["resonators"]) == 2 for p in candidate["paths"])
    assert len(candidate["cross_couplings"]) == 2 and candidate["geometry"]["polygons"]
    assert payload["response"]["qu_estimate"] is None and payload["response"]["s21_db"] == candidate["s21_db"]
    # The circuit-only lumped route is unchanged and still answers with the evidence contract.
    lumped = _post_yaml(c, "/api/filter/design", {"spec": dict(HYDRA_PHYSICAL_SPEC, technology="lumped", substrate=None,
                                                                 cross_couplings=[{"nodes": [2, 4], "value": 0.2838156675243346},
                                                                                  {"nodes": [2, 6], "value": -0.2034286500669322},
                                                                                  {"nodes": [4, 6], "value": -0.5720057886111216}])})
    assert lumped.status_code == 200 and lumped.get_json()["evidence"]["circuit_exact"] is True
    # Open-loop copper is still refused for this topology, naming both admitted routes.
    refused = _post_yaml(c, "/api/filter/design", {"spec": dict(HYDRA_PHYSICAL_SPEC, technology="microstrip_open_loop")})
    assert refused.status_code == 422 and "microstrip_parallel_paths" in refused.get_json()["error"]
    other = _post_yaml(c, "/api/filter/design", {"spec": dict(HYDRA_PHYSICAL_SPEC, topology="folded", order=4, tx_zeros=[1.8, -1.8])})
    assert other.status_code == 422 and "parallel_3x2_6" in other.get_json()["error"]


def test_hydra_physical_export_accepts_a_physical_body(client):
    _requires_physical_route_patch()
    c, _ = client
    payload = _post_yaml(c, "/api/filter/design", {"spec": HYDRA_PHYSICAL_SPEC}).get_json()
    physical = payload["physical"]
    for fmt, marker in (("dxf", "TOP_RESONATOR_PATH0"), ("yaml", "candidate:"), ("s2p", "# HZ S RI R 50")):
        response = _post_yaml(c, "/api/filter/export", {"physical": {"spec": physical["studio_spec"], "design": physical["candidate"]["design"]},
                                                        "format": fmt})
        assert response.status_code == 200, response.get_data(as_text=True)[:300]
        body = response.get_json()
        assert body["success"] is True and body["filename"].endswith(f".{fmt}") and marker in body["content"]
    bad = _post_yaml(c, "/api/filter/export", {"physical": {"spec": physical["studio_spec"], "design": {}}, "format": "dxf"})
    assert bad.status_code == 422


def _result(best=None, status="completed"):
    """A minimal structurally valid result for lifecycle-only tests."""
    return {"schema": "metaclaw.filter-studio.result/1", "status": status, "best": best,
            "candidates": [best] if best is not None else [], "controls": [], "history": [],
            "evaluations": 0, "elapsed_s": 0.0}


@pytest.fixture()
def client(monkeypatch, tmp_path):
    service = FilterStudioService(tmp_path / "jobs")
    monkeypatch.setattr(runtime_app, "FILTER_STUDIO", service)
    yield runtime_app.app.test_client(), service
    for job in list(service._jobs.values()):
        job["stop"].set()
        thread = job.get("thread")
        if thread is not None:
            thread.join(60)


def _spec(preset_id="three-path-divider-2g45"):
    presets = runtime_app.app.test_client().get("/api/filter/studio/presets").get_json()
    return next(p["spec"] for p in presets["presets"] if p["id"] == preset_id)


def _poll(client, job_id, *, timeout=90.0, until=("completed", "stopped", "failed")):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = client.get(f"/api/filter/studio/jobs/{job_id}").get_json()
        if payload["status"] in until:
            return payload
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not finish")


def test_presets_shape(client):
    c, _ = client
    response = c.get("/api/filter/studio/presets")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    payload = response.get_json()
    assert payload["schema"] == "metaclaw.filter-studio.presets/1"
    ids = {p["id"] for p in payload["presets"]}
    assert {"three-path-divider-2g45", "cascade-baseline-2g45", "three-path-equal-no-phase-2g45",
            "three-path-nominal-only-2g4"} <= ids
    for preset in payload["presets"]:
        assert {"id", "label", "description", "spec", "search"} <= set(preset)
        assert preset["spec"]["schema"] == "metaclaw.filter-studio.spec/1"
    headline = next(p for p in payload["presets"] if p["id"] == "three-path-divider-2g45")
    assert headline["spec"]["robustness"]["mode"] == "worst_case" and len(headline["spec"]["robustness"]["corners"]) == 14
    assert headline["search"]["max_seconds"] == 150.0 and headline["evaluations_warning_below"] == 14000
    assert headline["story"] and headline["claim_limits"]
    for sub in payload["substrates"]:
        assert {"id", "label", "er", "h_mm", "tan_d", "t_um", "sigma_s_per_m"} <= set(sub)


def test_evaluate_seed_and_manual_design(client):
    c, _ = client
    spec = _spec()
    started = time.monotonic()
    response = c.post("/api/filter/studio/evaluate", json={"spec": spec})
    assert time.monotonic() - started < 5.0
    assert response.status_code == 200, response.get_data(as_text=True)
    candidate = response.get_json()["candidate"]
    for key in ("id", "source", "fitness", "feasible", "mask_margin_db", "violations", "divider", "paths",
                "cross_couplings", "design", "frequencies_hz", "s11_db", "s21_db", "s21_phase_deg",
                "group_delay_ns", "path_contributions", "metrics", "geometry", "fidelity"):
        assert key in candidate
    assert candidate["source"] == "seed"
    assert len(candidate["s21_db"]) == len(candidate["frequencies_hz"]) > 0
    assert candidate["fidelity"]["full_wave_validation"] == "not_run"
    # The headline objective scores the nominal board and 14 tolerance corners.
    assert len(candidate["objective"]["corners_evaluated"]) == 15
    assert candidate["mask_margin_db"] == candidate["objective"]["worst_corner_margin_db"]
    assert candidate["robustness"]["in_objective"] is True and candidate["robustness"]["worst_corner"]
    again = c.post("/api/filter/studio/evaluate", json={"spec": spec, "design": candidate["design"]})
    assert again.status_code == 200
    manual = again.get_json()["candidate"]
    assert manual["source"] == "manual"
    assert manual["s21_db"] == pytest.approx(candidate["s21_db"], abs=1e-6)


@pytest.mark.parametrize("body, fragment", [
    ({"spec": {"schema": "metaclaw.filter-studio.spec/1", "f_start_hz": 3e9, "f_stop_hz": 2e9}}, ""),
    ({"spec": "nope"}, "spec must be a JSON object"),
    ({"spec": {}, "extra": 1}, "Unknown field"),
    ({"spec": {"points": 5000}}, "spec.points"),
])
def test_evaluate_invalid_returns_400(client, body, fragment):
    c, _ = client
    response = c.post("/api/filter/studio/evaluate", json=body)
    assert response.status_code == 400
    assert fragment in response.get_json()["error"]


def test_evaluate_rejects_non_json_and_oversize(client):
    c, _ = client
    bad = c.post("/api/filter/studio/evaluate", data="not json", content_type="application/json")
    assert bad.status_code == 400
    big = c.post("/api/filter/studio/evaluate", data=b"{" + b" " * (filter_studio_service.MAX_REQUEST_BYTES + 10) + b"}",
                 content_type="application/json")
    assert big.status_code == 413


@pytest.mark.parametrize("search, fragment", [
    ({"population": 257}, "search.population"),
    ({"generations": filter_studio_service.MAX_GENERATIONS + 1}, "search.generations"),
    ({"max_seconds": 601}, "search.max_seconds"),
    ({"bogus": 1}, "search"),
])
def test_job_search_bounds(client, search, fragment):
    c, service = client
    response = c.post("/api/filter/studio/jobs", json={"spec": _spec(), "search": search})
    assert response.status_code == 400
    assert fragment in response.get_json()["error"]
    assert not service._jobs


def test_job_runs_to_completion_persists_and_exports(client, tmp_path, monkeypatch):
    c, _ = client
    spec = _spec()
    # The headline scores 15 conditions per evaluation; its seed ranking alone takes about two seconds.
    response = c.post("/api/filter/studio/jobs", json={"spec": spec, "search": dict(TINY, max_seconds=8.0)})
    assert response.status_code == 202, response.get_data(as_text=True)
    started = response.get_json()
    assert started["status"] == "running"
    job_id = started["job_id"]
    final = _poll(c, job_id)
    assert final["status"] == "completed", final["error"]
    assert final["error"] is None
    result = final["result"]
    assert result["schema"] == "metaclaw.filter-studio.result/1"
    assert result["evaluations"] > 0 and result["history"]
    assert final["best"]["id"] == result["best"]["id"]
    progress = final["progress"]
    assert {"generation", "generations", "evaluations", "elapsed_s", "best_fitness",
            "feasible_fraction", "phase", "grid", "job_elapsed_s", "job_evaluations"} <= set(progress)
    stored = yaml_io.read_yaml(tmp_path / "jobs" / job_id / "result.yaml")
    assert stored["result"]["best"]["id"] == result["best"]["id"]

    # A brand-new service restores the finished job and exports its actual
    # saved dimensions. No search request is needed after browser/runtime reload.
    restarted = FilterStudioService(tmp_path / "jobs")
    monkeypatch.setattr(runtime_app, "FILTER_STUDIO", restarted)
    listing = c.get("/api/filter/studio/jobs")
    assert listing.status_code == 200 and listing.headers["Cache-Control"] == "no-store"
    assert listing.get_json()["schema"] == "metaclaw.filter-studio.jobs/1"
    assert listing.get_json()["jobs"][0]["job_id"] == job_id
    assert listing.get_json()["jobs"][0]["has_result"] is True
    recovered = c.get(f"/api/filter/studio/jobs/{job_id}").get_json()
    assert recovered["result"] == result and recovered["spec"] == spec
    assert recovered["status"] == "completed" and recovered["persistence_error"] is None

    best_id = result["best"]["id"]
    s2p = c.get(f"/api/filter/studio/jobs/{job_id}/export?candidate={best_id}&format=s2p")
    assert s2p.status_code == 200
    assert s2p.headers["Content-Disposition"] == f'attachment; filename="filter-studio-{best_id}.s2p"'
    text = s2p.get_data(as_text=True)
    option = next(line for line in text.splitlines() if line.startswith("#"))
    assert option.split() == ["#", "HZ", "S", "RI", "R", "50"]
    rows = [line for line in text.splitlines() if line and line[0] not in "!#"]
    assert len(rows) == len(result["best"]["frequencies_hz"])
    assert len(rows[0].split()) == 9

    exported = c.get(f"/api/filter/studio/jobs/{job_id}/export?candidate={best_id}&format=yaml")
    assert exported.status_code == 200 and exported.mimetype == "application/yaml"
    assert yaml_io.loads(exported.get_data())["candidate"]["id"] == best_id
    svg = c.get(f"/api/filter/studio/jobs/{job_id}/export?format=svg")
    assert svg.status_code == 200 and svg.mimetype == "image/svg+xml"
    assert svg.get_data(as_text=True).lstrip().startswith("<svg")
    assert svg.headers["Content-Disposition"].endswith('.svg"')
    dxf = c.get(f"/api/filter/studio/jobs/{job_id}/export?candidate={best_id}&format=dxf")
    assert dxf.status_code == 200 and dxf.get_data(as_text=True).rstrip().endswith("EOF")
    assert dxf.headers["Content-Disposition"].endswith('.dxf"')

    assert c.get(f"/api/filter/studio/jobs/{job_id}/export?format=pdf").status_code == 400
    assert c.get(f"/api/filter/studio/jobs/{job_id}/export?candidate=missing-9&format=yaml").status_code == 404
    assert c.get("/api/filter/studio/jobs/0123456789abcdef").status_code == 404
    assert c.get("/api/filter/studio/jobs/..%2Fetc").status_code == 404


def test_concurrent_start_conflicts_and_stop(client):
    c, service = client
    spec = _spec()
    long_search = {"population": 16, "generations": 2000, "max_seconds": 60.0, "seed": 2}
    first = c.post("/api/filter/studio/jobs", json={"spec": spec, "search": long_search})
    assert first.status_code == 202
    job_id = first.get_json()["job_id"]
    second = c.post("/api/filter/studio/jobs", json={"spec": spec, "search": TINY})
    assert second.status_code == 409
    assert "already running" in second.get_json()["error"]
    # The caller that owns the running job gets its id back so a reloaded page can reattach and stop it.
    assert second.get_json()["job_id"] == job_id and second.get_json()["owned"] is True

    # Wait for at least one progress event so best-so-far is observable while running.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        live = c.get(f"/api/filter/studio/jobs/{job_id}").get_json()
        if live["status"] == "running" and live["progress"]["evaluations"] > 0:
            break
        time.sleep(0.1)
    assert live["status"] == "running" and live["result"] is None
    assert live["spec"]["topology"]["paths"] == spec["topology"]["paths"] and live["search"]["seed"] == 2

    stopped = c.post(f"/api/filter/studio/jobs/{job_id}/stop")
    assert stopped.status_code == 200
    assert stopped.get_json()["job_id"] == job_id
    final = _poll(c, job_id, timeout=60)
    assert final["status"] == "stopped"
    assert final["result"]["status"] == "stopped"
    assert c.post("/api/filter/studio/jobs/0123456789abcdef/stop").status_code == 404

    # The slot is free again once the stopped job has finished.
    third = c.post("/api/filter/studio/jobs", json={"spec": spec, "search": TINY})
    assert third.status_code == 202
    assert _poll(c, third.get_json()["job_id"])["status"] == "completed"


def test_failed_job_reports_error(client, monkeypatch):
    c, _ = client
    from filterlib import branched_studio

    def boom(*_args, **_kwargs):
        raise RuntimeError("engine exploded")

    monkeypatch.setattr(branched_studio, "run_search", boom)
    response = c.post("/api/filter/studio/jobs", json={"spec": _spec(), "search": TINY})
    assert response.status_code == 202
    final = _poll(c, response.get_json()["job_id"])
    assert final["status"] == "failed"
    assert "engine exploded" in final["error"]
    assert c.get(f"/api/filter/studio/jobs/{response.get_json()['job_id']}/export?format=yaml").status_code == 409


def test_retention_is_bounded(tmp_path, monkeypatch):
    from filterlib import branched_studio

    monkeypatch.setattr(branched_studio, "run_search",
                        lambda spec, search, progress, stop: _result())
    service = FilterStudioService(tmp_path, max_retained=3)
    spec = _spec()
    ids = []
    for _ in range(5):
        ids.append(service.start({"spec": spec, "search": TINY})["job_id"])
        assert service.wait(ids[-1], 10)
    assert len(service._jobs) == 3
    assert list(service._jobs) == ids[-3:]
    assert service.status(ids[0])["status"] == "completed"
    assert len(service._jobs) == 3


def test_owner_isolation(tmp_path, monkeypatch):
    from filterlib import branched_studio

    monkeypatch.setattr(branched_studio, "run_search",
                        lambda spec, search, progress, stop: _result())
    service = FilterStudioService(tmp_path)
    job_id = service.start({"spec": _spec(), "search": TINY}, owner="alice")["job_id"]
    service.wait(job_id, 10)
    service = FilterStudioService(tmp_path)
    assert service.status(job_id, "alice")["status"] == "completed"
    assert service.list_jobs("alice")["jobs"][0]["job_id"] == job_id
    assert service.list_jobs("bob")["jobs"] == []
    with pytest.raises(filter_studio_service.StudioRequestError) as info:
        service.status(job_id, "bob")
    assert info.value.status == 404
    with pytest.raises(filter_studio_service.StudioRequestError) as export:
        service.export(job_id, None, "yaml", "bob")
    assert export.value.status == 404


def test_interrupted_checkpoint_restores_best_without_restarting(tmp_path, monkeypatch):
    from filterlib import branched_studio

    spec = _spec()
    candidate = branched_studio.evaluate(spec)
    entered, release = threading.Event(), threading.Event()
    calls = []

    def running(spec, search, progress, stop):
        calls.append(1)
        progress({"best": candidate, "generation": 1, "evaluations": 8})
        entered.set()
        release.wait(60)
        return _result(candidate, "stopped")

    monkeypatch.setattr(branched_studio, "run_search", running)
    original = FilterStudioService(tmp_path)
    job_id = original.start({"spec": spec, "search": TINY}, "alice")["job_id"]
    try:
        assert entered.wait(5)
        assert original.status(job_id, "alice")["persistence_error"] is None
        restarted = FilterStudioService(tmp_path)
        assert restarted.list_jobs("alice")["jobs"][0]["status"] == "stopped"
        job = restarted.status(job_id, "alice")
        assert job["status"] == "stopped" and "restarted" in job["error"]
        assert job["best"] == candidate and job["result"] is None
        assert "thread" not in restarted._jobs[job_id]
        assert yaml_io.loads(restarted.export(job_id, None, "yaml", "alice")[0])["candidate"]["design"] == candidate["design"]
        assert calls == [1]
    finally:
        release.set()
        original.wait(job_id, 10)


def _checkpoint(job_id="0123456789abcdef", owner="alice", created_at=1.0, *, spec=None):
    return {"job_id": job_id, "owner": owner, "status": "completed", "created_at": created_at,
            "finished_at": created_at + 1, "spec": _spec() if spec is None else copy.deepcopy(spec), "search": TINY, "progress": {},
            "best": None, "result": _result(), "error": None}


@pytest.mark.parametrize("damage", ["invalid_json", "ownerless", "wrong_owner", "oversize"])
def test_saved_record_damage_fails_closed(tmp_path, damage):
    from filter_studio_store import MAX_JOB_BYTES

    service = FilterStudioService(tmp_path)
    record = _checkpoint()
    service._store.save(record)
    with sqlite3.connect(service._store.path) as connection:
        raw = connection.execute("SELECT payload_yaml FROM studio_jobs").fetchone()[0]
        body = yaml_io.loads(raw)
        if damage == "invalid_json":
            raw = b"{invalid"
        elif damage == "oversize":
            raw = b" " * (MAX_JOB_BYTES + 1)
        else:
            if damage == "ownerless":
                body.pop("owner")
            else:
                body["owner"] = "bob"
            raw = yaml_io.dumps(body).encode()
        connection.execute("UPDATE studio_jobs SET payload_yaml=?, summary_yaml=?", (raw, b"{invalid"))
    restarted = FilterStudioService(tmp_path)
    assert restarted.list_jobs("alice")["jobs"] == []
    with pytest.raises(filter_studio_service.StudioRequestError) as error:
        restarted.status(record["job_id"], "alice")
    assert error.value.status == 404


def test_ownerless_legacy_artifact_is_not_imported(tmp_path):
    job = _checkpoint()
    folder = tmp_path / job["job_id"]
    folder.mkdir()
    job.pop("owner")
    (folder / "result.json").write_text(json.dumps(job))
    service = FilterStudioService(tmp_path)
    assert service.list_jobs("alice")["jobs"] == []
    with pytest.raises(filter_studio_service.StudioRequestError) as error:
        service.status(job["job_id"], "alice")
    assert error.value.status == 404
    assert not service._store.path.exists()


@pytest.mark.parametrize("damage", ["missing_candidates", "null_controls", "mapping_candidates",
                                    "null_candidate", "incomplete_control", "bad_best", "bad_history"])
def test_damaged_nested_saved_result_is_not_returned_by_api(client, monkeypatch, damage):
    c, service = client
    with runtime_app.app.test_request_context("/api/filter/studio/jobs"):
        runtime_app.app.preprocess_request()
        owner = runtime_app._request_job_owner()
    record = _checkpoint(owner=owner)
    service._store.save(record)
    with sqlite3.connect(service._store.path) as connection:
        body = yaml_io.loads(connection.execute("SELECT payload_yaml FROM studio_jobs").fetchone()[0])
        if damage == "missing_candidates":
            body["result"].pop("candidates")
        elif damage == "null_controls":
            body["result"]["controls"] = None
        elif damage == "mapping_candidates":
            body["result"]["candidates"] = {}
        elif damage == "null_candidate":
            body["result"]["candidates"] = [None]
        elif damage == "incomplete_control":
            body["result"]["controls"] = [{"id": "control-1"}]
        elif damage == "bad_best":
            body["best"] = {"id": "best-1"}
        else:
            body["result"]["history"] = [None]
        connection.execute("UPDATE studio_jobs SET payload_yaml=?", (yaml_io.dumps(body).encode(),))
    monkeypatch.setattr(runtime_app, "FILTER_STUDIO", FilterStudioService(service.output_dir))
    response = c.get(f"/api/filter/studio/jobs/{record['job_id']}")
    assert response.status_code == 404 and "Unknown Filter Studio job" in response.get_json()["error"]
    assert c.get(f"/api/filter/studio/jobs/{record['job_id']}/export?format=yaml").status_code == 404


def test_saved_listing_is_bounded_newest_first_and_owner_scoped(tmp_path):
    service = FilterStudioService(tmp_path)
    spec = _spec()  # Listing exercises 55 saved rows, not 55 repeated numerical preset syntheses.
    for i in range(55):
        service._store.save(_checkpoint(f"{i:016x}", created_at=float(i), spec=spec))
    service._store.save(_checkpoint("ffffffffffffffff", owner="bob", created_at=1000.0, spec=spec))
    listing = service.list_jobs("alice")
    assert listing["limit"] == 50 and listing["has_more"] is True
    assert len(listing["jobs"]) == 50
    assert [job["created_at"] for job in listing["jobs"]] == list(map(float, range(54, 4, -1)))
    assert all("owner" not in job and "spec" not in job and "result" not in job for job in listing["jobs"])
    assert len(service._jobs) == 0


def test_persistence_failure_rejects_before_start(client, monkeypatch):
    from simulation.filter_studio_store import StudioStoreError

    c, service = client

    def unavailable(_job):
        raise StudioStoreError("Saved Filter Studio jobs are unavailable on this runtime.")

    monkeypatch.setattr(service._store, "save", unavailable)
    response = c.post("/api/filter/studio/jobs", json={"spec": _spec(), "search": TINY})
    assert response.status_code == 503 and not service._jobs


def test_late_persistence_failure_keeps_result_and_reports_unsaved_state(client, monkeypatch):
    from filterlib import branched_studio
    from simulation.filter_studio_store import StudioStoreError

    c, service = client
    save = service._store.save

    def fail_final(job):
        if job["status"] == "completed":
            raise StudioStoreError("The completed checkpoint could not be saved.")
        save(job)

    monkeypatch.setattr(service._store, "save", fail_final)
    monkeypatch.setattr(branched_studio, "run_search", lambda *_args: _result())
    response = c.post("/api/filter/studio/jobs", json={"spec": _spec(), "search": TINY})
    assert response.status_code == 202
    job_id = response.get_json()["job_id"]
    assert service.wait(job_id, 5)
    final = c.get(f"/api/filter/studio/jobs/{job_id}").get_json()
    assert final["status"] == "completed" and final["result"] is not None
    assert "could not be saved" in final["persistence_error"]


def test_corrupt_database_returns_readable_unavailable_error(client):
    c, service = client
    service.output_dir.mkdir(parents=True, exist_ok=True)
    service._store.path.write_bytes(b"not a SQLite database")
    response = c.get("/api/filter/studio/jobs")
    assert response.status_code == 503 and "unavailable" in response.get_json()["error"]


def test_unsupported_joint_control_spec_is_rejected_before_acceptance(client, monkeypatch):
    from filterlib import branched_studio

    c, service = client
    spec = copy.deepcopy(_spec())
    spec["topology"]["resonators_per_path"] = [5, 5, 5]
    response = c.post("/api/filter/studio/jobs", json={"spec": spec, "search": dict(TINY, include_controls=True)})
    assert response.status_code == 400
    assert "at most 12 total resonators" in response.get_json()["error"]
    assert not service._jobs and not service._store.path.exists()
    # The higher-order main topology remains supported without the unsupported
    # same-resonator cascade control. This admission test does not run a search.
    monkeypatch.setattr(branched_studio, "run_search", lambda *_args: _result())
    accepted = c.post("/api/filter/studio/jobs", json={"spec": spec, "search": TINY})
    assert accepted.status_code == 202
    assert service.wait(accepted.get_json()["job_id"], 5)


@pytest.mark.parametrize("z0, controls, fragment", [(20.0, False, "feed width"), (120.0, True, "branch")])
def test_unrealizable_search_is_rejected_before_acceptance(client, z0, controls, fragment):
    c, service = client
    spec = copy.deepcopy(_spec())
    spec["z0_ohm"] = z0
    response = c.post("/api/filter/studio/jobs", json={"spec": spec, "search": dict(TINY, include_controls=controls)})
    assert response.status_code == 400 and fragment in response.get_json()["error"]
    assert not service._jobs and not service._store.path.exists()


def test_conflict_hides_another_owners_job_id(tmp_path, monkeypatch):
    from filterlib import branched_studio

    release = threading.Event()

    def slow(spec, search, progress, stop):
        release.wait(60)
        return _result()

    monkeypatch.setattr(branched_studio, "run_search", slow)
    service = FilterStudioService(tmp_path)
    job_id = service.start({"spec": _spec(), "search": TINY}, owner="alice")["job_id"]
    try:
        with pytest.raises(filter_studio_service.StudioRequestError) as other:
            service.start({"spec": _spec(), "search": TINY}, owner="bob")
        assert other.value.status == 409 and "job_id" not in other.value.extra
        with pytest.raises(filter_studio_service.StudioRequestError) as mine:
            service.start({"spec": _spec(), "search": TINY}, owner="alice")
        assert mine.value.extra == {"job_id": job_id, "owned": True}
    finally:
        release.set()
        service.wait(job_id, 10)


def test_capability_mapping_for_studio_posts():
    flask_app = runtime_app.app
    cases = [
        ("POST", "/api/filter/studio/evaluate", "filter.studio"),
        ("POST", "/api/filter/studio/jobs", "filter.studio"),
        ("POST", "/api/filter/studio/jobs/0123456789abcdef/stop", None),
        ("GET", "/api/filter/studio/presets", None),
        ("GET", "/api/filter/studio/jobs", None),
        ("GET", "/api/filter/studio/jobs/0123456789abcdef", None),
    ]
    for method, path, expected in cases:
        with flask_app.test_request_context(path, method=method):
            adapter = flask_app.url_map.bind("localhost")
            endpoint, args = adapter.match(path, method=method)
            from flask import request

            request.url_rule = next(r for r in flask_app.url_map.iter_rules() if r.endpoint == endpoint)
            request.view_args = args
            assert runtime_release._requested_capability() == expected, path
    assert "filter.studio" in runtime_release.CAPABILITY_ENDPOINTS
    release = runtime_release.load_runtime_release()
    assert "filter.studio" in release.capabilities(flask_app)
    assert "filter.studio.history" in runtime_release.CAPABILITY_ENDPOINTS
    metadata = yaml_io.read_yaml(runtime_release.RELEASE_PATH)
    assert metadata["featureRequirements"]["filterStudio"] == ["filter.studio"]
