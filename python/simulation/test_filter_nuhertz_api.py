"""Flask dispatch checks; test doubles here never establish native synthesis."""
from copy import deepcopy
import threading

import pytest
from metaclaw_core.yaml_io import loads, dumps

import app
from metaclaw_solvers import nuhertz


def yaml_reply(response):
    assert response.mimetype == "application/yaml"
    return loads(response.get_data())


SPEC = {
    "design_kind": "lumped", "filter_class": "band_pass",
    "filter_type": "chebyshev_i", "order": 4,
    "f0_hz": 2.44e9, "bw_hz": 2e8, "ripple_db": 0.1,
    "z0": 75, "topology": "ladder",
}


@pytest.fixture
def client():
    return app.app.test_client()


def test_status_is_read_only_and_selects_design_kind(client, monkeypatch):
    calls = []
    def status(design_kind="distributed"):
        calls.append(design_kind)
        return {"available": False, "reason": "Compatible installation absent", "license_checked": False}
    monkeypatch.setattr(nuhertz, "capability_status", status)
    monkeypatch.setattr(nuhertz, "design_filter", lambda *_: pytest.fail("status must not synthesize"))
    for suffix, kind in (("", "distributed"), ("?design_kind=lumped", "lumped")):
        response = client.get("/api/filter/nuhertz/status" + suffix)
        assert response.status_code == 200
        assert yaml_reply(response)["available"] is False
        assert yaml_reply(response)["license_checked"] is False
        assert calls[-1] == kind
    assert client.get("/api/filter/nuhertz/status?design_kind=unknown").status_code == 422
    assert len(calls) == 2


def test_native_dispatch_preserves_requested_values_and_provenance(client, monkeypatch):
    received = []
    native_result = {
        "success": True, "engine": "nuhertz_filtersolutions", "spec": SPEC,
        "native": {"aedt_version": "2025.2", "netlist": "test-double netlist"},
        "response_ideal": {"f_hz": [2e9, 3e9], "s11_db": [-1, -2], "s21_db": [-20, -30]},
        "geometry": None, "result_semantics_verified": False,
    }
    def design(spec):
        received.append(deepcopy(spec))
        return deepcopy(native_result)
    monkeypatch.setattr(nuhertz, "design_filter", design)
    response = client.post("/api/filter/design", data=dumps({"engine": "nuhertz_filtersolutions", "spec": SPEC}), content_type="application/yaml")
    assert response.status_code == 200
    assert received == [SPEC]
    assert yaml_reply(response) == native_result
    assert "response" not in yaml_reply(response)
    assert "coupling_matrix" not in yaml_reply(response)


@pytest.mark.parametrize("body", [
    {"engine": "typo", "spec": SPEC},
    {"engine": None, "spec": SPEC},
    {"engine": [], "spec": SPEC},
    {"engine": "nuhertz_filtersolutions", "text": "four poles"},
    {"engine": "nuhertz_filtersolutions", "spec": SPEC, "text": "ignored requirement"},
    {"engine": "nuhertz_filtersolutions", "spec": SPEC, "python_path": "arbitrary.exe"},
    {"engine": "nuhertz_filtersolutions", "spec": []},
])
def test_bad_envelopes_never_dispatch_or_fallback(client, monkeypatch, body):
    monkeypatch.setattr(nuhertz, "design_filter", lambda *_: pytest.fail("invalid envelope dispatched"))
    response = client.post("/api/filter/design", data=dumps(body), content_type="application/yaml")
    assert response.status_code == 422
    assert yaml_reply(response)["success"] is False


@pytest.mark.parametrize("code,status", [
    ("invalid_spec", 422), ("unavailable", 503), ("busy", 429),
    ("timeout", 504), ("native_failure", 502),
])
def test_native_failure_stays_failure_without_analytical_fallback(client, monkeypatch, code, status):
    def fail(spec):
        raise nuhertz.NuhertzError(code, "Controlled failure", status)
    monkeypatch.setattr(nuhertz, "design_filter", fail)
    response = client.post("/api/filter/design", data=dumps({"engine": "nuhertz_filtersolutions", "spec": SPEC}), content_type="application/yaml")
    assert response.status_code == status
    assert yaml_reply(response)["code"] == code
    assert yaml_reply(response)["solver_execution_verified"] is False
    assert "geometry" not in yaml_reply(response)
    if status == 429:
        assert response.headers["Retry-After"] == "5"


def test_unknown_exception_is_not_returned_as_vendor_output(client, monkeypatch):
    def fail(spec):
        raise RuntimeError("internal details")
    monkeypatch.setattr(nuhertz, "design_filter", fail)
    response = client.post("/api/filter/design", data=dumps({"engine": "nuhertz_filtersolutions", "spec": SPEC}), content_type="application/yaml")
    assert response.status_code == 500
    assert "internal details" not in response.get_data(as_text=True)
    assert yaml_reply(response)["success"] is False
    assert app.ACTIVE_SOLVER_FABRICATION_OPERATION is None


def test_native_operation_blocks_shutdown_and_clears_ownership(client, monkeypatch):
    def during_design(spec):
        allowed, status = app._begin_shutdown_if_idle()
        assert allowed is False
        assert status["active_operation"]["operation"] == "nuhertz filter synthesis"
        assert status["shutdown_requested"] is False
        return {"success": True, "engine": "nuhertz_filtersolutions"}
    monkeypatch.setattr(nuhertz, "design_filter", during_design)
    response = client.post("/api/filter/design", data=dumps({"engine": "nuhertz_filtersolutions", "spec": SPEC}), content_type="application/yaml")
    assert response.status_code == 200
    assert app.ACTIVE_SOLVER_FABRICATION_OPERATION is None


def test_shutdown_rejects_new_native_work(client, monkeypatch):
    monkeypatch.setattr(app, "SHUTDOWN_REQUESTED", True)
    monkeypatch.setattr(nuhertz, "design_filter", lambda *_: pytest.fail("native work started during shutdown"))
    response = client.post("/api/filter/design", data=dumps({"engine": "nuhertz_filtersolutions", "spec": SPEC}), content_type="application/yaml")
    assert response.status_code == 503
    assert yaml_reply(response)["code"] == "shutdown_in_progress"


def test_concurrent_native_route_returns_busy_without_queueing(client, monkeypatch):
    started, release = threading.Event(), threading.Event()
    results = []
    def slow_design(spec):
        started.set()
        assert release.wait(5)
        return {"success": True, "engine": "nuhertz_filtersolutions"}
    monkeypatch.setattr(nuhertz, "design_filter", slow_design)
    body = {"engine": "nuhertz_filtersolutions", "spec": SPEC}
    def first_request():
        with app.app.test_client() as separate_client:
            results.append(separate_client.post("/api/filter/design", data=dumps(body), content_type="application/yaml").status_code)
    worker = threading.Thread(target=first_request)
    worker.start()
    try:
        assert started.wait(5)
        second = client.post("/api/filter/design", data=dumps(body), content_type="application/yaml")
        assert second.status_code == 429
        assert second.headers["Retry-After"] == "5"
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert results == [200]
    assert app.ACTIVE_SOLVER_FABRICATION_OPERATION is None


def test_existing_analytical_default_and_explicit_engine_match(client):
    spec = {"f0_hz": 1e9, "bw_hz": 1e8, "order": 3,
            "return_loss_db": 20, "tx_zeros": [], "technology": "lumped"}
    default = client.post("/api/filter/design", data=dumps({"spec": spec}), content_type="application/yaml")
    selected = client.post("/api/filter/design", data=dumps({"engine": "filterlib", "spec": spec}), content_type="application/yaml")
    assert default.status_code == selected.status_code == 200
    assert yaml_reply(default)["response"] == yaml_reply(selected)["response"]
    assert yaml_reply(default)["coupling_matrix"] == yaml_reply(selected)["coupling_matrix"]
