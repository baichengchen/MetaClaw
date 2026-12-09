"""Per-project device and IC models with pin maps (WEB-039): store, validation, routes, /1 files."""
import copy
import json

import pytest

pytest.importorskip("numpy", reason="Board models require numpy")
pytest.importorskip("shapely", reason="Board service requires shapely")

import numpy as np

from metaclaw_board import models_store as MS, nport
from metaclaw_board.service import BoardService, RequestError

from . import edit_boards as EB

V1 = "metaclaw.board-models/1"
V2 = "metaclaw.board-models/2"
JSON = "application/json"
V1_TEXT = "# GHz S RI R 50\n1.0 0.1 0.0 0.9 0.0 0.9 0.0 0.1 0.0\n2.0 0.2 0.0 0.8 0.0 0.8 0.0 0.2 0.0"


def touchstone_text(ports=2, points=3, reference=50.0, tmp=None):
    freqs = np.linspace(1e9, 3e9, points)
    matrix = np.zeros((points, ports, ports), complex)
    for i in range(ports):
        matrix[:, i, (i + 1) % ports] = 0.9 - 0.01j * (i + 1)
        matrix[:, i, i] += 0.05
    path = nport.write_touchstone(tmp / f"model{ports}", freqs, matrix, z0=reference)
    return path.name, path.read_text(encoding="utf-8")


@pytest.fixture
def devices(tmp_path):
    name, text = touchstone_text(2, tmp=tmp_path)
    return {
        "lna": {"kind": "touchstone", "label": "LNA", "ports": 2, "touchstone": {"filename": name, "text": text},
                "pins": [{"pin": "1", "port": 1, "name": "RF_IN"}, {"pin": "2", "port": 2, "name": "RF_OUT"},
                         {"pin": "3", "role": "ground"}]},
        "regulator": {"kind": "pin_table", "part": "LDO-3V3",
                      "pins": [{"pin": "1", "role": "power", "name": "VIN"}, {"pin": "2", "role": "ground"},
                               {"pin": "3", "role": "power", "name": "VOUT", "net": "+3V3"},
                               {"pin": "4", "role": "no_connect"}]},
        "mixer": {"kind": "circuit_link", "circuit": {"project": "rx-frontend", "subcircuit": "mixer_core"},
                  "pins": [{"pin": "A1", "terminal": "rf"}, {"pin": "A2", "terminal": "lo"},
                           {"pin": "B1", "terminal": "if"}, {"pin": "B2", "role": "ground"}]},
        "switch": {"kind": "ports_only", "ports": [{"port": 1, "name": "COM"}, {"port": 2, "name": "T1"},
                                                   {"port": 3, "name": "T2"}],
                   "reference_ohms": [50, 50, 75],
                   "pins": [{"pin": "5", "port": 1}, {"pin": "1", "port": 2}, {"pin": "3", "port": 3},
                            {"pin": "2", "role": "ground"}, {"pin": "4", "role": "control", "name": "CTRL"}]},
    }


@pytest.fixture
def store(tmp_path):
    folder = tmp_path / "board"
    folder.mkdir()
    return MS.ModelsStore(folder, tmp_path)


def refused(store, body, message, status=400, components=None):
    before = store.path.read_bytes() if store.path.exists() else None
    with pytest.raises(MS.ModelsError, match=message) as caught:
        store.save(body, components)
    assert caught.value.status == status
    assert (store.path.read_bytes() if store.path.exists() else None) == before       # nothing was stored
    assert [p.name for p in store.folder.iterdir() if p.name.endswith(".tmp")] == []
    return caught.value


# ---- the store ---------------------------------------------------------------------

def test_an_absent_document_reads_as_an_empty_v2_document(store):
    assert store.load() == {"schema": V2, "generation": 0, "updated_at": None, "defaults": {}, "blocks": {},
                            "devices": {}}
    assert store.stored_schema() is None and store.choices() is None
    assert not store.path.exists()                                   # reading never writes


def test_all_four_kinds_are_stored_and_persist_across_reloads(store, devices):
    saved = store.save({"schema": V2, "devices": devices, "defaults": {"interconnect": "line_estimate"},
                        "blocks": {"C1": {"model_kind": "ideal_rlc", "value": "1pF"}},
                        "frequencies_hz": [1e9, 2e9]})
    assert saved["schema"] == V2 and saved["generation"] == 1 and saved["updated_at"].endswith("+00:00")
    assert set(saved["devices"]) == {"lna", "regulator", "mixer", "switch"}
    assert {d["kind"] for d in saved["devices"].values()} == set(MS.KINDS)
    lna = saved["devices"]["lna"]
    assert lna["ports"] == 2 and lna["reference_ohms"] == [50.0, 50.0]
    assert lna["summary"] == {"points": 3, "f_min_hz": 1e9, "f_max_hz": 3e9, "touchstone_version": "2.0"}
    assert lna["touchstone"]["text"] == devices["lna"]["touchstone"]["text"]      # the data, byte for byte
    assert saved["devices"]["switch"]["reference_ohms"] == [50.0, 50.0, 75.0]
    assert saved["devices"]["mixer"]["circuit"] == {"project": "rx-frontend", "subcircuit": "mixer_core"}
    # A new store object over the same folder (a restarted service) reads exactly what was written.
    again = MS.ModelsStore(store.folder)
    assert again.load() == saved and again.stored_schema() == V2
    assert json.loads(store.path.read_bytes()) == saved
    assert again.choices() == {"schema": V1, "defaults": {"interconnect": "line_estimate"},
                               "blocks": {"C1": {"model_kind": "ideal_rlc", "value": "1pF"}},
                               "frequencies_hz": [1e9, 2e9]}
    assert [row["key"] for row in MS.summary(saved)] == ["lna", "regulator", "mixer", "switch"]
    assert MS.summary(saved)[3] == {"key": "switch", "kind": "ports_only", "reference": None, "label": None,
                                    "pins": 5, "ports": 3}
    # The next write is the next generation and replaces the document as a whole.
    second = again.save({"devices": {"regulator": devices["regulator"]}, "expect_generation": 1})
    assert second["generation"] == 2 and set(second["devices"]) == {"regulator"} and second["blocks"] == {}
    assert MS.ModelsStore(store.folder).load() == second


def test_a_stale_writer_is_refused_by_generation(store, devices):
    store.save({"devices": {"regulator": devices["regulator"]}})
    refused(store, {"devices": {}, "expect_generation": 0}, "generation 1, not 0", 409)
    refused(store, {"devices": {}, "expect_generation": True}, "expect_generation must be an integer")
    assert store.save({"devices": {}, "expect_generation": 1})["generation"] == 2


def test_a_v1_file_still_opens_and_is_only_rewritten_by_an_explicit_write(store, devices):
    legacy = {"schema": V1, "defaults": {"component2": "ideal_rlc"},
              "blocks": {"C1": {"model_kind": "rlc_parasitic", "value_si": 1e-12, "kind": "C", "series_ohms": 0.2}},
              "frequencies_hz": [1e9, 2e9, 3e9]}
    raw = json.dumps(legacy, indent=2).encode("utf-8")
    store.path.write_bytes(raw)
    assert store.stored_schema() == V1
    document = store.load()
    assert document == {"schema": V2, "generation": 0, "updated_at": None, "devices": {},
                        "defaults": legacy["defaults"], "blocks": legacy["blocks"],
                        "frequencies_hz": legacy["frequencies_hz"]}
    assert store.choices() == legacy                                  # what network planning read before
    assert store.path.read_bytes() == raw                             # opening a /1 file leaves it as it is
    # The first write upgrades it: every /1 field is carried over unchanged beside the new devices.
    saved = store.save({**{k: document[k] for k in MS.CHOICE_FIELDS}, "devices": {"mixer": devices["mixer"]}})
    assert saved["schema"] == V2 and saved["generation"] == 1 and store.stored_schema() == V2
    assert {k: saved[k] for k in MS.CHOICE_FIELDS} == {k: legacy[k] for k in MS.CHOICE_FIELDS}
    assert MS.ModelsStore(store.folder).choices() == legacy


def test_a_v1_file_without_a_schema_field_and_a_v1_writer_keep_working(store, devices):
    store.path.write_text(json.dumps({"blocks": {"R1": {"model_kind": "short"}}}), encoding="utf-8")
    assert store.stored_schema() == V1 and store.load()["blocks"] == {"R1": {"model_kind": "short"}}
    store.save({"blocks": {"R1": {"model_kind": "short"}}, "devices": {"regulator": devices["regulator"]}})
    # A client that knows only /1 replaces the choices; the devices it cannot express stay stored.
    saved = store.save({"schema": V1, "blocks": {"R1": {"model_kind": "open"}}})
    assert saved["schema"] == V2 and saved["generation"] == 2
    assert saved["blocks"] == {"R1": {"model_kind": "open"}} and set(saved["devices"]) == {"regulator"}
    refused(store, {"schema": V1, "devices": {}}, "devices need schema")
    refused(store, {"schema": "metaclaw.board-models/3", "devices": {}}, "schema must be")


def test_unreadable_or_newer_stored_files_are_never_overwritten(store, devices):
    body = {"devices": {"regulator": devices["regulator"]}}
    for raw, message in ((b"{not json", "not readable JSON"), (b"[1, 2]", "not an object"),
                         (json.dumps({"schema": "metaclaw.board-models/3", "devices": {}}).encode(), "does not read"),
                         (json.dumps({"schema": V2, "devices": {}}).encode(), "not a complete /2 document"),
                         (json.dumps({"schema": V1, "blocks": {"C1": {"model_kind": "magic"}}}).encode(),
                          "schema /1\\) is refused: Unknown model kind"),
                         (json.dumps({"schema": V1, "extra": 1}).encode(), "unknown fields extra"),
                         (b'{"schema": "metaclaw.board-models/1", "frequencies_hz": [NaN]}', "not readable JSON")):
        store.path.write_bytes(raw)
        with pytest.raises(MS.ModelsError, match=message) as caught:
            store.load()
        assert caught.value.status == 409
        refused(store, body, message, 409)
        assert store.path.read_bytes() == raw


# ---- validation refusals ---------------------------------------------------------------

def change(devices, key, **fields):
    out = copy.deepcopy(devices)
    for name, value in fields.items():
        if value is None:
            out[key].pop(name, None)
        else:
            out[key][name] = value
    return {"devices": out}


def test_pin_map_refusals(store, devices):
    pins = devices["regulator"]["pins"]
    cases = [
        (change(devices, "regulator", pins=pins + [{"pin": "2", "role": "ground"}]),
         "regulator: pin '2' is listed twice \\(rows 1 and 4\\)"),
        (change(devices, "regulator", pins=[]), "regulator.pins must be a nonempty list"),
        (change(devices, "regulator", pins=None), "regulator.pins must be a nonempty list"),
        (change(devices, "regulator", pins=[{"pin": 1, "role": "power"}]), "pins\\[0\\].pin must be a nonempty string"),
        (change(devices, "regulator", pins=[{"pin": " 1", "role": "power"}]), "without surrounding spaces"),
        (change(devices, "regulator", pins=[{"pin": "1", "role": "supply"}]), "role must be one of"),
        (change(devices, "regulator", pins=[{"pin": "1"}]), "gives every pin a role; missing for '1'"),
        (change(devices, "regulator", pins=[{"pin": "1", "role": "power", "port": 1}]),
         "fields a pin_table pin does not take: port"),
        (change(devices, "regulator", pins=["1"]), "pins\\[0\\] must be an object"),
        (change(devices, "lna", pins=[{"pin": "1", "port": 1}, {"pin": "2", "port": 1}]),
         "lna: port 1 is mapped to pins '1' and '2'"),
        (change(devices, "lna", pins=[{"pin": "1", "port": 1}]), "lna: no pin is mapped to port 2"),
        (change(devices, "lna", pins=[{"pin": "1", "port": 1}, {"pin": "2", "port": 3}]),
         "names port 3, but the model has 2 ports"),
        (change(devices, "lna", pins=[{"pin": "1", "port": 0}, {"pin": "2", "port": 2}]), "port must be an integer"),
        (change(devices, "lna", pins=[{"pin": "1", "port": True}, {"pin": "2", "port": 2}]),
         "port must be an integer"),
        (change(devices, "mixer", pins=[{"pin": "A1", "terminal": "rf"}, {"pin": "A2", "terminal": "rf"}]),
         "circuit terminal 'rf' is mapped to pins 'A1' and 'A2'"),
        (change(devices, "mixer", pins=[{"pin": "A1", "role": "ground"}]), "maps at least one pin"),
        (change(devices, "mixer", pins=[{"pin": "A1", "terminal": "rf"}, {"pin": "A2"}]),
         "pin 'A2' needs a circuit terminal"),
        (change(devices, "switch", pins=[{"pin": "5", "port": 1}, {"pin": "1", "port": 2}]),
         "switch: no pin is mapped to port 3"),
    ]
    for body, message in cases:
        refused(store, body, message)
    two = copy.deepcopy(devices)
    two["regulator"]["reference"] = two["mixer"]["reference"] = "U3"
    refused(store, {"devices": two}, "regulator and mixer are both bound to component U3")


def test_reference_impedances_must_be_finite_and_positive(store, devices, tmp_path):
    for value, message in ((float("inf"), "must be finite"), (float("nan"), "must be finite"), (0, "must be finite"),
                           (-50, "must be finite"), ([50, 50], "list of 3 numbers"), ("50", "list of 3 numbers"),
                           ([50, 50, None], "port 3 must be finite"), ([50, True, 50], "port 2 must be finite"),
                           (1e12, "must be finite and in"), (None, "is required")):
        refused(store, change(devices, "switch", reference_ohms=value), "switch.reference_ohms.*" + message)
    assert MS.reference_ohms(75, 2, "r") == [75.0, 75.0]
    # A Touchstone model's reference comes from its data; a stated one must agree (nothing is renormalized).
    refused(store, change(devices, "lna", reference_ohms=75), "differs from the Touchstone data's \\[50.0, 50.0\\]")
    assert store.save(change(devices, "lna", reference_ohms=[50, 50]))["devices"]["lna"]["reference_ohms"] == [50, 50]
    name, text = touchstone_text(2, reference=75.0, tmp=tmp_path)
    body = change(devices, "lna", touchstone={"filename": name, "text": text})
    assert store.save(body)["devices"]["lna"]["reference_ohms"] == [75.0, 75.0]
    refused(store, change(devices, "lna", touchstone={"text": V1_TEXT.replace("R 50", "R 0"), "filename": "a.s2p"}),
            "lna: The Touchstone data cannot be read: One finite positive reference resistance")
    refused(store, change(devices, "lna", touchstone={"text": V1_TEXT.replace("R 50", "R -50"), "filename": "a.s2p"}),
            "lna: The Touchstone data cannot be read")


def test_touchstone_and_schema_refusals(store, devices, tmp_path):
    lna = devices["lna"]["touchstone"]
    four_name, four = touchstone_text(4, tmp=tmp_path)
    for body, message in (
            (change(devices, "lna", touchstone={"text": V1_TEXT.rsplit(" ", 1)[0], "filename": "a.s2p"}),
             "lna: The Touchstone data cannot be read: Truncated"),
            (change(devices, "lna", touchstone={"text": "   "}), "touchstone.text is empty"),
            (change(devices, "lna", touchstone={"filename": lna["filename"]}), "touchstone must be an object"),
            (change(devices, "lna", touchstone={"text": lna["text"], "filename": "../x.s2p"}), "plain file name"),
            (change(devices, "lna", touchstone={"text": lna["text"], "filename": "x.s3p"}),
             "ports 2 disagrees with the file name"),
            (change(devices, "lna", ports=3), "ports 3 disagrees with the file name"),
            (change(devices, "lna", ports=3, touchstone={"text": lna["text"]}), "port count disagrees"),
            (change(devices, "lna", touchstone={"text": four, "filename": four_name}),
             "ports 2 disagrees with the file name"),
            (change(devices, "lna", ports=None, touchstone={"text": four, "filename": four_name}),
             "no pin is mapped to ports 3, 4"),
            (change(devices, "lna", ports=None, touchstone={"text": V1_TEXT}), "port count is absent"),
            (change(devices, "lna", kind="spice"), "lna.kind must be one of"),
            (change(devices, "lna", sblock={}), "fields a touchstone model does not take: sblock"),
            (change(devices, "mixer", circuit={"project": ""}), "circuit.project must be a nonempty string"),
            (change(devices, "mixer", circuit={"project": "p", "path": "C:/x"}), "circuit must be an object"),
            (change(devices, "switch", ports=[{"port": 2}]), "ports\\[0\\].port must be 1"),
            (change(devices, "switch", ports=[{"port": 1, "name": "A"}, {"port": 2, "name": "A"}, {"port": 3}]),
             "port name 'A' is used twice"),
            (change(devices, "switch", ports=[]), "list of 1 to 64 port rows"),
            ({"devices": {"bad key": devices["regulator"]}}, "Device key 'bad key'"),
            ({"devices": []}, "devices must be an object"),
            ({"devices": {"x": 3}}, "Device x must be an object"),
            ({"devices": {}, "extra": 1}, "Unknown models fields: extra"),
            ({"devices": {}, "defaults": {"rfic": "magic"}}, "Unknown default model kind"),
            ({"devices": {}, "frequencies_hz": [2e9, 1e9]}, "increasing positive finite"),
            ([], "must be an object")):
        refused(store, body, message)
    # A Touchstone file may carry its own port count in its name instead of the device's ports field.
    body = change(devices, "lna", ports=None, touchstone={"text": four, "filename": four_name},
                  pins=[{"pin": str(n), "port": n} for n in range(1, 5)])
    assert store.save(body)["devices"]["lna"]["ports"] == 4
    # Version 1 data takes its port count from the device or the file name; version 2 data states it.
    old = store.save(change(devices, "lna", touchstone={"text": V1_TEXT}))["devices"]["lna"]
    assert old["summary"] == {"points": 2, "f_min_hz": 1e9, "f_max_hz": 2e9, "touchstone_version": "1.0"}
    assert store.save(change(devices, "lna", ports=None, touchstone={"text": lna["text"]}))["devices"]["lna"]["ports"] == 2


def test_size_bounds(store, devices, monkeypatch):
    refused(store, change(devices, "regulator", pins=[{"pin": str(n), "role": "other"} for n in range(MS.MAX_PINS + 1)]),
            "at most 4096 are stored", 413)
    many = {f"d{n}": devices["regulator"] for n in range(MS.MAX_DEVICES + 1)}
    refused(store, {"devices": many}, "at most 256 are stored per project", 413)
    monkeypatch.setattr(MS, "MAX_TOUCHSTONE_BYTES", 64)
    refused(store, {"devices": {"lna": devices["lna"]}}, "touchstone.text is \\d+ bytes; at most 64", 413)
    monkeypatch.undo()
    monkeypatch.setattr(MS, "MAX_DOCUMENT_BYTES", 512)
    refused(store, {"devices": devices}, "at most 512 are stored per project", 413)
    refused(store, change(devices, "regulator", label="x" * 300), "label must be a nonempty string of at most 256")


def test_binding_to_board_components(store, devices):
    components = [{"reference": "U3", "pads": [{"number": "1", "net": "VIN"}, {"number": "2", "net": "GND"},
                                               {"number": "3", "net": "+3V3"}, {"number": "4", "net": ""},
                                               {"number": "2", "net": "GND"}]},
                  {"reference": "C1", "pads": []}, {"reference": "C1", "pads": []}]
    bound = change(devices, "regulator", reference="U3")
    assert store.save(bound, components)["devices"]["regulator"]["reference"] == "U3"
    refused(store, change(devices, "regulator", reference="U9"), "component U9 is not on this board",
            components=components)
    refused(store, change(devices, "regulator", reference="C1"), "C1 is 2 components on this board",
            components=components)
    refused(store, change(devices, "mixer", reference="U3"), "component U3 has no pad 'A1', 'A2', 'B1', 'B2'",
            components=components)
    wrong = copy.deepcopy(bound)
    wrong["devices"]["regulator"]["pins"][2]["net"] = "+5V"
    refused(store, wrong, "pin '3' is stated on net '\\+5V', but pad U3.3 is on '\\+3V3'", components=components)
    # A device without a reference is a library model: it is stored without a board check.
    assert "reference" not in store.save({"devices": {"mixer": devices["mixer"]}}, components)["devices"]["mixer"]


# ---- the service routes ----------------------------------------------------------------

@pytest.fixture
def service(tmp_path):
    svc = BoardService(tmp_path / "data", kicad_cli=False)
    source = EB.write(tmp_path)
    up = svc.dispatch("POST", "/api/board/boards", source.read_bytes(), "application/octet-stream")
    route = f"/api/board/boards/{up['id']}/models"

    def call(method, body=None, status=None, raw=None, content_type=JSON):
        raw = raw if raw is not None else b"" if body is None else json.dumps(body).encode("utf-8")
        try:
            return svc.dispatch(method, route, raw, content_type if raw else "")
        except RequestError as exc:
            if status is None:
                raise
            assert exc.status == status, str(exc)
            return {"error": str(exc), "status": exc.status, "kind": exc.kind}
    call.svc, call.id, call.root, call.tmp = svc, up["id"], tmp_path / "data", tmp_path
    call.file = tmp_path / "data" / "boards" / up["id"] / "models.json"
    yield call
    svc.close()


def test_put_and_get_models_routes(service, devices):
    empty = service("GET")
    assert empty["ok"] and empty["schema"] == V2 and empty["stored_schema"] is None
    assert empty["models"]["devices"] == {} and empty["devices"] == [] and empty["kinds"] == list(MS.KINDS)
    assert not service.file.exists()
    devices["regulator"].update(reference="R1", pins=[{"pin": "1", "role": "signal", "net": "AUX"},
                                                      {"pin": "2", "role": "ground", "net": "GND"}])
    put = service("PUT", {"schema": V2, "devices": devices})
    assert put["ok"] and put["id"] == service.id and put["stored_schema"] == V2
    assert put["models"]["generation"] == 1 and len(put["devices"]) == 4
    assert {row["key"]: row["reference"] for row in put["devices"]}["regulator"] == "R1"
    read = service("GET")
    assert read["models"] == put["models"] and json.loads(service.file.read_bytes()) == read["models"]
    # A restarted service over the same data root reads the same document.
    again = BoardService(service.root, kicad_cli=False)
    try:
        reply = again.dispatch("GET", f"/api/board/boards/{service.id}/models", b"", "")
        assert reply["models"] == put["models"]
    finally:
        again.close()
    # POST carries the same write for a host that forwards only GET and POST.
    post = service("POST", {"devices": {"mixer": devices["mixer"]}, "expect_generation": 1})
    assert post["models"]["generation"] == 2 and [row["key"] for row in post["devices"]] == ["mixer"]
    caps = service.svc.dispatch("GET", "/api/board/capabilities", b"", "")["models"]
    assert caps["schema"] == V2 and caps["reads_schemas"] == [V1, V2] and caps["kinds"] == list(MS.KINDS)
    assert caps["write"] == ["PUT", "POST"] and caps["limits"]["maximum_document_bytes"] == MS.MAX_DOCUMENT_BYTES


def test_route_refusals_store_nothing(service, devices):
    for method, kwargs, status, message in (
            ("PUT", {"raw": b""}, 400, "Empty models document"),
            ("PUT", {"raw": b"{", "content_type": JSON}, 400, "Invalid JSON"),
            ("PUT", {"raw": b"{}", "content_type": "text/plain"}, 415, "application/json"),
            ("PUT", {"body": {"devices": {"regulator": {**devices["regulator"], "reference": "U77"}}}}, 400,
             "component U77 is not on this board"),
            ("PUT", {"body": {"devices": {"regulator": {**devices["regulator"], "reference": "R1"}}}}, 400,
             "component R1 has no pad '3', '4'"),
            ("PUT", {"body": {"devices": {"switch": {**devices["switch"], "reference_ohms": 0}}}}, 400,
             "must be finite"),
            ("PUT", {"body": {"devices": {}, "expect_generation": 4}}, 409, "generation 0, not 4"),
            ("DELETE", {}, 404, "Unknown board service route")):
        reply = service(method, status=status, **kwargs)
        assert message in reply["error"], reply
        assert not service.file.exists()
    assert service("PUT", {"devices": {"x": {"kind": "pin_table", "pins": [{"pin": "1"}]}}}, status=400)["kind"] \
        == "ModelsRefused"
    with pytest.raises(RequestError, match="Board not found"):
        service.svc.dispatch("GET", "/api/board/boards/" + "0" * 24 + "/models", b"", "")
    monkey = MS.MAX_DOCUMENT_BYTES
    try:
        MS.MAX_DOCUMENT_BYTES = 16
        assert service("PUT", {"devices": {}, "blocks": {}}, status=413)["status"] == 413
    finally:
        MS.MAX_DOCUMENT_BYTES = monkey


def test_a_v1_models_file_keeps_serving_network_plans_before_and_after_the_upgrade(tmp_path, devices):
    from pathlib import Path
    svc = BoardService(tmp_path / "data", kicad_cli=False)
    try:
        board = (Path(__file__).parent / "fixtures" / "fx_line.kicad_pcb").read_bytes()
        up = svc.dispatch("POST", "/api/board/boards", board, "application/octet-stream")
        base = f"/api/board/boards/{up['id']}/"
        post = lambda op, body: svc.dispatch("POST", base + op, json.dumps(body).encode(), JSON)
        # A project written before schema /2: model choices and a frequency plan, no devices.
        legacy = {"schema": V1, "defaults": {"interconnect": "line_estimate", "component2": "ideal_rlc"},
                  "blocks": {}, "frequencies_hz": [1e8, 1e9, 1e10]}
        stored = tmp_path / "data" / "boards" / up["id"] / "models.json"
        stored.write_text(json.dumps(legacy), encoding="utf-8")
        raw = stored.read_bytes()
        plan = {"start": "J1.1", "end": "J2.1"}           # models and frequencies come from the stored file
        before = post("network-plan", plan)
        assert before["admissible"], before["violations"]
        read = svc.dispatch("GET", base + "models", b"", "")
        assert read["stored_schema"] == V1 and read["models"]["defaults"] == legacy["defaults"]
        assert read["models"]["frequencies_hz"] == legacy["frequencies_hz"] and read["models"]["devices"] == {}
        assert stored.read_bytes() == raw                 # neither the plan nor the read rewrote the /1 file
        put = svc.dispatch("PUT", base + "models", json.dumps(
            {**{k: read["models"][k] for k in MS.CHOICE_FIELDS}, "devices": {"mixer": devices["mixer"]}}).encode(),
            JSON)
        assert put["stored_schema"] == V2 and json.loads(stored.read_bytes())["schema"] == V2
        after = post("network-plan", plan)                # the same plan from the upgraded document
        assert after["oracle"] == before["oracle"] and after["request"] == before["request"]
        # A stored document this service cannot read refuses the plan instead of planning without models.
        stored.write_text(json.dumps({"schema": "metaclaw.board-models/9"}), encoding="utf-8")
        with pytest.raises(RequestError, match="does not read") as caught:
            post("network-plan", plan)
        assert caught.value.status == 409
        assert post("network-plan", {**plan, "models": legacy})["oracle"] == before["oracle"]
        # The board, with its models document, can still be removed.
        assert post("remove", {}) == {"ok": True, "id": up["id"]}
        assert not stored.parent.exists()
    finally:
        svc.close()


def test_models_routes_through_the_real_worker_pipe(tmp_path, devices):
    from .test_worker import PipeWorker
    worker = PipeWorker(tmp_path / "pipe-data")
    try:
        uploaded = worker.request("POST", "boards", raw=EB.board_text().encode("utf-8"),
                                  content_type="application/octet-stream")
        route = "boards/" + uploaded["id"] + "/models"
        assert worker.request("GET", route)["models"]["generation"] == 0
        saved = worker.request("POST", route, {"schema": V2, "devices": devices})
        assert saved["models"]["generation"] == 1 and len(saved["devices"]) == 4
        assert worker.request("GET", route)["models"] == saved["models"]
        error = worker.request("POST", route, {"devices": {"switch": {**devices["switch"],
                                                                      "reference_ohms": [50, 50]}}}, status=400)
        assert error["kind"] == "ModelsRefused" and "list of 3 numbers" in error["error"]
        assert worker.request("GET", route)["models"] == saved["models"]
    finally:
        worker.close()
