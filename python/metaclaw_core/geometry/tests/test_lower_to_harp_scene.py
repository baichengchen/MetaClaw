"""lower_to_harp_scene tool and the worker's lower-to-harp-scene route (SOL-004; fake kernel, numpy, no solve)."""
import base64
import json

import numpy as np
import pytest

from metaclaw_core import materials
from metaclaw_core.geometry import assistant_tools as T, assistant_worker as W, drafts

BOX_TRIANGLES = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                          [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])


class FakeBuild:
    """`BuiltGeometry` of a document of axis-aligned boxes: manifest records and closed box meshes."""

    def __init__(self, document):
        self.parts, self._meshes = [], []
        for index, part in enumerate(document["parts"]):
            (x0, y0, z0), (sx, sy, sz) = part["shape"]["min"], part["shape"]["size"]
            x1, y1, z1 = x0 + sx, y0 + sy, z0 + sz
            self.parts.append({"id": part["id"], "role": part["role"], "material": part["material"],
                               "volume_mm3": sx * sy * sz, "index": index})
            points = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                               [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
            self._meshes.append((points, BOX_TRIANGLES))

    def meshes(self):
        return self._meshes


class FakeKernel:
    """A geometry service whose kernel 'builds' boxes exactly (records the calls)."""

    def __init__(self):
        self.builds = []

    def available(self):
        return True

    def build(self, document, out_dir, chord_mm=0.01, **_):
        self.builds.append(out_dir)
        return FakeBuild(document)


class NoKernel:
    def available(self):
        return False


def boxes(store, model_id, ground="pec"):
    box = T.Toolbox(store, model_id, FakeKernel())
    for part, role, material, low, size in [("ground", "conductor", ground, [0, 0, -0.02], [2, 2, 0.02]),
                                            ("slab", "dielectric", "fr4_epoxy", [0, 0, 0], [2, 2, 0.5]),
                                            ("patch", "conductor", "pec", [0.5, 0.5, 0.5], [1, 1, 0.02])]:
        out = box.call("add_box", {"part": part, "role": role, "material": material, "min_mm": low, "size_mm": size})
        assert out["status"] == "ok", out["summary"]


ARGS = {"positive_part": "patch", "negative_part": "ground", "start_mm": [1.0, 1.0, 0.5], "end_mm": [1.0, 1.0, 0.0],
        "cell_mm": 0.1, "frequencies_ghz": [1.0, 2.0]}


@pytest.fixture
def store(tmp_path):
    return drafts.DraftStore(tmp_path)


def test_tool_is_listed_with_a_closed_schema(store):
    surface = T.Toolbox(store, store.create("ms")["id"], NoKernel()).tools({})
    names = [t["name"] for t in surface["tools"]]
    assert names[-1] == "lower_to_harp_scene" and len(names) == 19
    params = surface["tools"][-1]["parameters"]
    assert params["additionalProperties"] is False
    assert set(params["required"]) == set(ARGS)
    assert "prepared and not started" in surface["guidance_text"]


def test_tool_prepares_a_scene_whose_materials_equal_the_catalogue(store):
    model_id = store.create("patch")["id"]
    boxes(store, model_id)
    box = T.Toolbox(store, model_id, FakeKernel())
    revision = box.draft()["revision"]
    out = box.call("lower_to_harp_scene", ARGS)
    assert out["status"] == "ok", out["summary"]
    assert out["changed"] is False and box.draft()["revision"] == revision
    assert "NOT started" in out["summary"] and len(out["summary"]) <= T.SUMMARY_LIMIT
    result = out["result"]
    assert result["status"] == "prepared_not_started" and result["physical_qualified"] is False
    slab = next(r for r in result["material_table"]["parts"] if r["part_id"] == "slab")
    assert slab["origin"] == "catalogue" and slab["record"] == materials.catalogue_record("fr4_epoxy")
    assert all(n > 0 for n in result["cells"].values())


@pytest.mark.parametrize("change, status, text", [
    ({"positive_part": "slab"}, "invalid_arguments", "dielectric part"),
    ({"positive_part": "nope"}, "invalid_arguments", "there is no part"),
    ({"negative_part": "patch"}, "invalid_arguments", "two different"),
    ({"end_mm": [1.0, 1.0, 0.5]}, "invalid_arguments", "different points"),
    ({"frequencies_ghz": [2.0, 1.0]}, "invalid_arguments", "strictly increasing"),
    ({"frequencies_ghz": []}, "invalid_arguments", "frequencies_ghz"),
    ({"cell_mm": 0.0}, "invalid_arguments", "cell_mm"),
    ({"cell_mm": 50.0}, "invalid_arguments", "cell_mm"),
    ({"cell_mm": 1.5}, "refused", "use a smaller cell"),
    ({"extra": 1}, "invalid_arguments", "extra"),
])
def test_tool_refuses_bad_ports_cells_and_frequencies(store, change, status, text):
    model_id = store.create("patch")["id"]
    boxes(store, model_id)
    out = T.Toolbox(store, model_id, FakeKernel()).call("lower_to_harp_scene", {**ARGS, **change})
    assert out["status"] == status and text in out["summary"], out["summary"]
    assert out["changed"] is False


def test_finite_conductor_needs_the_recorded_pec_approximation(store):
    model_id = store.create("patch")["id"]
    boxes(store, model_id, ground="copper")
    box = T.Toolbox(store, model_id, FakeKernel())
    refused = box.call("lower_to_harp_scene", ARGS)
    assert refused["status"] == "refused" and "finite conductor" in refused["summary"]
    out = box.call("lower_to_harp_scene", {**ARGS, "allow_pec_approximation": True})
    assert out["status"] == "ok" and out["result"]["material_table"]["pec_approximated_parts"] == ["ground"]
    assert "recorded approximation" in out["summary"]


def test_tool_without_kernel_prepares_nothing(store):
    model_id = store.create("patch")["id"]
    boxes(store, model_id)
    out = T.Toolbox(store, model_id, NoKernel()).call("lower_to_harp_scene", ARGS)
    assert out["status"] == "unavailable" and "Nothing was prepared" in out["summary"]


def request(method, path, payload=None):
    raw = b"" if payload is None else json.dumps(payload).encode()
    return {"id": 3, "method": method, "path": path, "query": "", "owner": "desktop:geometry",
            "content_type": "application/json" if raw else "", "body_b64": base64.b64encode(raw).decode()}


def reply(worker, method, path, payload=None):
    out = worker.handle(request(method, path, payload))
    return out["status"], json.loads(base64.b64decode(out["body_b64"]))


def test_worker_route_returns_the_request_prepared_not_started(tmp_path):
    worker = W.Worker(tmp_path, FakeKernel())
    store = worker.service.store
    model_id = store.create("patch")["id"]
    boxes(store, model_id)
    path = f"/api/geometry/models/{model_id}/lower-to-harp-scene"
    status, body = reply(worker, "POST", path, ARGS)
    assert status == 200, body
    assert body["ok"] is True and body["status"] == "prepared_not_started" and body["physical_qualified"] is False
    assert body["model"] == model_id and body["request"]["scene"]["id"] == f"{model_id}-r{body['revision']}"
    assert body["request"]["scene"]["materials"][0]["id"] == "fr4_epoxy"
    caps = reply(worker, "GET", "/api/geometry/capabilities")[1]
    assert "POST models/<id>/lower-to-harp-scene" in caps["routes"]


@pytest.mark.parametrize("payload, status, text", [
    ({**ARGS, "cell_mm": "fine"}, 400, "cell_mm"),
    ({k: v for k, v in ARGS.items() if k != "end_mm"}, 400, "end_mm"),
    ({**ARGS, "positive_part": "slab"}, 400, "dielectric part"),
    ({**ARGS, "cell_mm": 1.5}, 400, "cannot be lowered"),
])
def test_worker_route_refuses_fail_closed(tmp_path, payload, status, text):
    worker = W.Worker(tmp_path, FakeKernel())
    model_id = worker.service.store.create("patch")["id"]
    boxes(worker.service.store, model_id)
    got, body = reply(worker, "POST", f"/api/geometry/models/{model_id}/lower-to-harp-scene", payload)
    assert got == status and text in body["error"], body


def test_worker_route_without_kernel_is_503_and_unknown_model_404(tmp_path):
    worker = W.Worker(tmp_path, NoKernel())
    model_id = worker.service.store.create("patch")["id"]
    boxes(worker.service.store, model_id)
    assert reply(worker, "POST", f"/api/geometry/models/{model_id}/lower-to-harp-scene", ARGS)[0] == 503
    assert reply(worker, "POST", "/api/geometry/models/0123456789abcdef/lower-to-harp-scene", ARGS)[0] == 404
