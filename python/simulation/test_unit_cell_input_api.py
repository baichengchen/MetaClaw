"""UC-001 request errors and draft/computation separation; no native dispatch."""

from metaclaw_core import yaml_io

from copy import deepcopy
import json

from flask import Flask
import pytest

from simulation.design_workflows import register_design_workflow_routes


def yaml_body(response):
    assert response.mimetype == "application/yaml"
    return yaml_io.loads(response.data)


UNIT = dict(frequency_ghz=77, edge_lambda=.5, void_lambda=.25,
            pitch_lambda=.6, material_name="PLA", eps_r=2.55, loss_tangent=.01)


@pytest.fixture
def canonical_client():
    app = Flask(__name__)
    app.config["TESTING"] = True
    register_design_workflow_routes(app)
    return app.test_client()


@pytest.mark.parametrize("key,value", [
    ("frequency_ghz", 10 ** 400), ("frequency_ghz", True),
    ("eps_r", None), ("eps_r", "unknown"), ("eps_r", []),
    ("loss_tangent", {}), ("loss_tangent", False),
    ("material_name", ""), ("material_name", "   "),
    ("sweep_points", 4), ("sweep_points", "9"),
    ("unsupported_topology", "custom"),
])
def test_canonical_bad_requests_return_actionable_errors(canonical_client, key, value):
    response = canonical_client.post("/api/designs/unit-cell", data=yaml_io.dumps({**UNIT, key: value}), content_type="application/yaml")
    assert response.status_code == 422
    assert yaml_body(response)["success"] is False
    assert yaml_body(response)["error"]
    assert "native_request" not in yaml_body(response)
    assert "simir" not in yaml_body(response)


@pytest.mark.parametrize("raw", ["null", "[]", '"text"', "true", "{}"])
def test_canonical_malformed_body_is_not_a_server_error(canonical_client, raw):
    response = canonical_client.post("/api/designs/unit-cell", data=raw, content_type="application/yaml")
    assert response.status_code == 422
    assert yaml_body(response)["success"] is False
    assert yaml_body(response)["error"]


@pytest.fixture
def geometry_client(monkeypatch):
    import app as runtime
    import geometry_agent
    import geometry_translators

    def forbidden(*args, **kwargs):
        pytest.fail("An input check must not invoke a model or solver")

    monkeypatch.setattr(geometry_agent, "describe_and_validate", forbidden)
    monkeypatch.setattr(geometry_translators, "translate_and_simulate", forbidden)
    monkeypatch.setattr(geometry_translators, "translate_all_engines", forbidden)
    return runtime.app.test_client()


def draft():
    return [
        {"op": "box", "name": "active", "size": [1, 2, 3], "center": [0, 0, 0],
         "material": "PLA", "eps_r": 2.55, "loss_tangent": .01},
        {"op": "frequency", "center_ghz": 77},
        {"op": "output", "terms": ["S11"]},
    ]


@pytest.mark.parametrize("value", [None, [], {}, "not-a-number", True, 0, -1, 10 ** 400])
def test_geometry_bad_frequency_returns_422_before_dispatch(geometry_client, value):
    response = geometry_client.post("/api/geometry", data=yaml_io.dumps({
        "geometry_ir": draft(), "frequency_ghz": value, "compatibility_only": True}), content_type="application/yaml")
    assert response.status_code == 422
    assert yaml_body(response)["success"] is False
    assert "frequency_ghz" in yaml_body(response)["error"]


@pytest.mark.parametrize("raw", ["{", "frequency_ghz: .inf", "frequency_ghz: .nan"])
def test_invalid_yaml_rejects_before_unit_cell_or_geometry_dispatch(canonical_client, geometry_client, raw):
    # Nonfinite numbers now fail at the strict transport boundary before domain validation.
    for client, route in ((canonical_client, "/api/designs/unit-cell"),
                          (geometry_client, "/api/geometry")):
        response = client.post(route, data=raw, content_type="application/yaml")
        assert response.status_code == 400
        assert yaml_body(response)["code"] == "invalid_yaml"


def test_unit_cell_and_geometry_reject_legacy_json_media(canonical_client, geometry_client):
    for client, route in ((canonical_client, "/api/designs/unit-cell"),
                          (geometry_client, "/api/geometry")):
        response = client.post(route, data="{}", content_type="application/json")
        assert response.status_code == 415
        assert yaml_body(response)["code"] == "unsupported_media_type"


@pytest.mark.parametrize("key,value", [("engine", {}), ("engine", ["hfss"]),
                                       ("deterministic", "false"), ("compatibility_only", 1)])
def test_geometry_rejects_malformed_controls(geometry_client, key, value):
    response = geometry_client.post("/api/geometry", data=yaml_io.dumps({
        "geometry_ir": draft(), "compatibility_only": True, key: value}), content_type="application/yaml")
    assert response.status_code == 422
    assert key in yaml_body(response)["error"]


def test_zero_solid_stays_in_response_but_not_computation(geometry_client):
    ops = draft()
    ops.insert(1, {"op": "box", "name": "placeholder", "size": [0, 2, 3]})
    snapshot = deepcopy(ops)
    response = geometry_client.post("/api/geometry", data=yaml_io.dumps({"geometry_ir": ops, "compatibility_only": True}), content_type="application/yaml")
    assert response.status_code == 200
    data = yaml_body(response)
    assert data["geometry_ir"] == snapshot
    assert "placeholder" in data["suppressed_objects"]
    assert any("placeholder" in item for item in data["preparation_warnings"])
    assert data["computation_errors"] == []
    assert not any(node.get("label") == "placeholder" or node.get("id") == "placeholder"
                   for node in data["simir"]["nodes"])


@pytest.mark.parametrize("change,expected", [
    ({"op": {"unknown": True}}, "op"),
    ({"op": "unsupported_surface"}, "op"),
    ({"material": ""}, "material"),
    ({"eps_r": "unknown"}, "eps_r"),
    ({"op": "ring", "outer_radius": 1, "inner_radius": 2, "height": 1}, "radius"),
])
def test_bad_design_reports_error_without_rewriting_or_dispatch(geometry_client, change, expected):
    ops = draft()
    ops[0].update(change)
    original = deepcopy(ops)
    response = geometry_client.post("/api/geometry", data=yaml_io.dumps({"geometry_ir": ops, "engine": "hfss"}), content_type="application/yaml")
    assert response.status_code == 422
    data = yaml_body(response)
    assert data["success"] is False
    assert data["native_executed"] is False
    assert data["geometry_ir"] == original
    assert expected in json.dumps(data["validation_errors"]).lower()
