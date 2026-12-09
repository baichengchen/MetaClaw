"""Lazy viewer regressions and allocation guards below the transport boundary."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="Board service requires numpy")
pytest.importorskip("shapely", reason="Board service requires shapely; packaging belongs to WP9")

from metaclaw_board import geom, service
from metaclaw_board.settings import CACHE_SIZE

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def app():
    return service.App(FIXTURES / "fx_line.kicad_pcb")


def test_metadata_is_lightweight_and_cached(app, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("metadata must not build merged copper")
    monkeypatch.setattr(geom, "copper", forbidden)
    first = app.board_json()
    assert first is app.board_json()
    assert first["components"] and not first["vias"]
    net = next(row for row in first["nets"] if row["name"] == "RF")
    assert net["refs"] == ["J1", "J2"] and net["widths"] == [0.55]
    assert net["bbox"] == pytest.approx([4.5, 4.725, 25.5, 5.275])


def test_layer_cache_includes_inner_copper_under_concurrent_reads(app, monkeypatch):
    app.board.copper_layers.insert(1, "In1.Cu")
    app.board.tracks.append(replace(app.board.tracks[0], layer="In1.Cu", width=0.3))
    original, calls = geom.copper, []
    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(geom, "copper", counted)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(app.layer_json, ["F.Cu", "In1.Cu", "In1.Cu"]))
    assert len(calls) == 1
    assert rows[1] is rows[2]
    assert rows[1]["name"] == "In1.Cu"
    assert rows[1]["paths"][0]["net"] == "RF"
    assert rows[1]["paths"][0]["d"]
    assert rows[1]["paths"][0]["ref"] is False
    assert next(p for p in app.layer_json("B.Cu")["paths"] if p["net"] == "GND")["ref"] is True
    with pytest.raises(service.RequestError, match="not on this board"):
        app.layer_json("invalid")


def test_selection_precedes_estimate_and_reuses_region(app, monkeypatch, tmp_path):
    original, calls = service.R.extract, []
    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(service.R, "extract", counted)
    selected = app.selection_json("RF")
    assert not app.results and list(tmp_path.iterdir()) == []
    app.selection_json("RF")
    estimated = app.estimate({"net": "RF", "n": 11}, tmp_path)
    assert len(calls) == 1
    assert all(row["z0"] == selected["lines"][0]["z0"] for row in estimated["lines"])
    assert list(tmp_path.iterdir()) == []


def test_region_cache_is_lru_and_bounded(app, monkeypatch):
    monkeypatch.setattr(service.R, "extract", lambda board, net: object())
    first = app.selected_region("0")
    for i in range(1, CACHE_SIZE):
        app.selected_region(str(i))
    assert app.selected_region("0") is first
    app.selected_region("next")
    assert len(app._regions) == CACHE_SIZE
    assert "1" not in app._regions and "0" in app._regions


def test_board_app_cache_evicts_oldest_over_byte_budget_and_closes_editor(tmp_path, monkeypatch):
    raw = (FIXTURES / "fx_line.kicad_pcb").read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    monkeypatch.setattr(service.S, "CACHE_MAX_BYTES", len(raw) * 2)
    monkeypatch.setattr(service.S, "BOARD_MEMORY_MULTIPLIER", 1)
    monkeypatch.setattr(service.Editor, "prewarm", lambda self: None)
    private_commit = None
    worker = service.BoardService(tmp_path, kicad_cli=False, worker_memory=lambda: private_commit)

    def upload():
        return worker.dispatch("POST", "/api/board/boards", raw, "application/octet-stream")

    first, second = upload(), upload()
    first_app, second_app = worker.app(first["id"]), worker.app(second["id"])
    assert first_app.editor.board("r0000") is first_app.board
    assert first_app.editor.document("r0000").text().encode("utf-8") == raw
    closed = []
    original_close = second_app.editor.close

    def close(terminate=True):
        closed.append(terminate)
        original_close(terminate=terminate)

    monkeypatch.setattr(second_app.editor, "close", close)
    changed = raw + b"\r\n"
    revision = second_app.editor.store.add("r0000", changed.decode(), {"operation": "test"})["id"]
    worker.app(first["id"])
    original_open = service.App.open_stored

    def open_after_eviction(path, text=None):
        assert closed == [False]
        return original_open(path, text)

    with monkeypatch.context() as patch:
        patch.setattr(service.App, "open_stored", open_after_eviction)
        third = upload()
    assert list(worker._apps) == [first["id"], third["id"]] and closed == [False]
    reopened = worker.dispatch("GET", "/api/board/boards/" + second["id"], b"", "")
    assert reopened == {**second, "revision": revision}
    assert worker.board_file(second["id"], "r0000").data == raw
    assert worker.board_file(second["id"]).data == changed
    assert list(worker._apps) == [third["id"], second["id"]]
    # Native allocations can trigger eviction even when the input estimates fit.
    private_commit = service.S.CACHE_MAX_BYTES
    worker.dispatch("GET", "/api/board/capabilities", b"", "")
    assert list(worker._apps) == [second["id"]]
    worker.close()


def test_analytical_memory_guard_precedes_solver_allocation(app, monkeypatch, tmp_path):
    app.selected_region("RF")
    app.board.tracks *= 500
    def forbidden(*args, **kwargs):
        raise AssertionError("oversized analytical allocation must be refused before solving")
    monkeypatch.setattr(service.mock, "solve", forbidden)
    with pytest.raises(service.RequestError, match="workspace exceeds") as caught:
        app.estimate({"net": "RF", "n": 2001}, tmp_path)
    assert caught.value.status == 413


def test_harp_port_admission_precedes_raster_and_settings_are_validated(app, monkeypatch, tmp_path):
    region = app.selected_region("RF")
    region.ports.append(region.ports[0])
    def forbidden(*args, **kwargs):
        raise AssertionError("non-two-port net must be refused before raster preparation")
    monkeypatch.setattr(service.harp, "prepare", forbidden)
    payload = {"net": "RF", "maximum_wall_seconds": 50000, "maximum_artifact_bytes": 64 << 20}
    result = app.harp_plan(payload, tmp_path)
    assert not result["admissible"] and "exactly two" in result["violations"][0]
    region.ports.pop()
    result = app.harp_plan({**payload, "settings": {"device": "cpu", "parallel_runs": -1}}, tmp_path)
    assert not result["admissible"] and "parallel_runs" in result["violations"][0]


def test_harp_identity_ignores_settings_key_order(app, tmp_path):
    payload = {"net": "RF", "maximum_wall_seconds": 50000, "maximum_artifact_bytes": 64 << 20}
    a = app.harp_plan({**payload, "settings": {"device": "cpu", "max_wall_s": 40000, "parallel_runs": 1}}, tmp_path)
    b = app.harp_plan({**payload, "settings": {"parallel_runs": 1, "max_wall_s": 40000, "device": "cpu"}}, tmp_path)
    assert a["request"] is not None and a["request"] == b["request"]
    assert a["client_request_id"] == b["client_request_id"]


@pytest.mark.parametrize("inventory", [3, [3], "cuda:0"])
def test_malformed_inventory_is_a_plan_refusal(app, tmp_path, inventory):
    result = app.harp_plan({"net": "RF", "maximum_wall_seconds": 50000,
                           "maximum_artifact_bytes": 64 << 20, "device_inventory": inventory}, tmp_path)
    assert not result["admissible"]
    assert "device_inventory" in result["violations"][0]
