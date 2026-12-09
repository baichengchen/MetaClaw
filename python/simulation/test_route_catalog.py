from __future__ import annotations

from metaclaw_core.yaml_io import loads, dumps
from pathlib import Path

import pytest

import runtime_release
from route_catalog import (
    CONTRACT_SCHEMA,
    REPORT_SCHEMA,
    ROUTE_HELPER_MODULES,
    RouteCatalogError,
    audit_route_contract,
    build_route_contract,
    extract_route_surface,
    load_route_contract,
    main,
)


ROOT = Path(__file__).resolve().parent
APP_PATH = ROOT / "app.py"
CONTRACT_PATH = ROOT / "route_contract.yaml"
ROUTE_COUNT = 204
METHOD_COUNTS = {"GET": 112, "POST": 92}
HELPER_ROUTE_COUNTS = {
    "antenna_proxy": 2,
    "canonical_gateway": 7,
    "configurator_bridge": 4,
    "design_workflows": 3,
    "rfic_routes": 68,
    "lens_routes": 7,
    "unit_cell_campaign_routes": 2,
}


def _app_source(routes: str, *, auth: bool = True) -> str:
    install = "CONTROL_AUTH = install_control_authentication(app)\n" if auth else ""
    return (
        "app = object()\n"
        "def install_control_authentication(value): return value\n"
        f"{install}"
        f"{routes}"
    )


def _write_contract(path: Path, app_path: Path) -> None:
    path.write_text(
        dumps(build_route_contract(app_path, ()), sort_keys=True) + "\n",
        encoding="utf-8",
    )


def test_shipped_route_contract_is_exact_deterministic_and_bounded() -> None:
    first = audit_route_contract(APP_PATH, CONTRACT_PATH)
    second = audit_route_contract(APP_PATH, CONTRACT_PATH)

    assert first == second
    assert first["schema"] == REPORT_SCHEMA
    assert first["valid"] is True
    assert first["summary"]["route_count"] == ROUTE_COUNT
    assert first["summary"]["method_counts"] == METHOD_COUNTS
    assert first["auth_install"] == {
        "app": "app",
        "binding": "CONTROL_AUTH",
        "factory": "install_control_authentication",
    }
    assert len(first["route_digest_sha256"]) == 64
    assert "does not prove" in " ".join(first["claim_limits"])


def test_shipped_contract_covers_helper_module_routes_and_capability_endpoints() -> None:
    contract = load_route_contract(CONTRACT_PATH)
    assert contract["schema"] == "metaclaw.flask-route-contract/2.0"
    routes = contract["routes"]
    counts: dict[str, int] = {}
    for route in routes:
        counts[route["module"]] = counts.get(route["module"], 0) + 1
    assert set(counts) == {"app", *ROUTE_HELPER_MODULES}
    assert {key: counts[key] for key in HELPER_ROUTE_COUNTS} == HELPER_ROUTE_COUNTS
    assert counts["app"] == ROUTE_COUNT - sum(HELPER_ROUTE_COUNTS.values())

    for route in routes:
        if route["module"] == "canonical_gateway":
            assert route["endpoint"] == f"canonical_gateway.{route['handler']}"
            assert route["rule"].startswith("/api/canonical/v2/")
        else:
            assert route["endpoint"] == route["handler"]

    endpoints = {route["endpoint"] for route in routes}
    capability_endpoints = {
        endpoint
        for names in runtime_release.CAPABILITY_ENDPOINTS.values()
        for endpoint in names
    }
    assert capability_endpoints <= endpoints


def _helper_app(tmp_path: Path, app_body: str, helpers: dict[str, str]) -> Path:
    app_path = tmp_path / "app.py"
    app_path.write_text(app_body, encoding="utf-8")
    for name, source in helpers.items():
        (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
    return app_path


_WIDGETS = (
    "def install_widgets(app, auth):\n"
    "    @app.before_request\n"
    "    def guard(): return None\n"
    '    @app.route("/api/widgets/<item_id>", methods=["GET", "POST"])\n'
    "    def api_widget(item_id): return item_id\n"
)
_GATEWAY = (
    "from flask import Blueprint\n"
    "def create_blueprint(service):\n"
    '    blueprint = Blueprint("gateway", __name__)\n'
    '    @blueprint.post("/api/gateway/v1/run")\n'
    "    def run(): return None\n"
    "    return blueprint\n"
    "def register_gateway(app, *, root):\n"
    "    app.register_blueprint(create_blueprint(root))\n"
)


def test_helper_module_routes_record_module_endpoint_and_install_order(tmp_path: Path) -> None:
    app_path = _helper_app(
        tmp_path,
        _app_source(
            "from widgets import install_widgets\n"
            "from gateway import register_gateway as install_gateway\n"
            '@app.get("/")\n'
            "def index(): return None\n"
            "WIDGETS = install_widgets(app, CONTROL_AUTH)\n"
            "install_gateway(app, root='.')\n"
        ),
        {"widgets": _WIDGETS, "gateway": _GATEWAY},
    )
    surface = extract_route_surface(app_path, ("widgets", "gateway"))
    assert [
        (item["method"], item["rule"], item["module"], item["endpoint"], item["line"])
        for item in surface["routes"]
    ] == [
        ("GET", "/", "app", "index", 7),
        ("GET", "/api/widgets/<item_id>", "widgets", "api_widget", 8),
        ("POST", "/api/gateway/v1/run", "gateway", "gateway.run", 9),
        ("POST", "/api/widgets/<item_id>", "widgets", "api_widget", 8),
    ]
    contract = build_route_contract(app_path, ("widgets", "gateway"))
    contract_path = tmp_path / "routes.yaml"
    contract_path.write_text(dumps(contract), encoding="utf-8")
    assert load_route_contract(contract_path)["routes"] == contract["routes"]

    (tmp_path / "late").mkdir()
    late = _helper_app(
        tmp_path / "late",
        "app = object()\n"
        "def install_control_authentication(value): return value\n"
        "from widgets import install_widgets\n"
        "install_widgets(app, None)\n"
        "CONTROL_AUTH = install_control_authentication(app)\n"
        '@app.get("/")\n'
        "def index(): return None\n",
        {"widgets": _WIDGETS},
    )
    with pytest.raises(RouteCatalogError) as exc:
        extract_route_surface(late, ("widgets",))
    assert exc.value.code == "late_auth_install"


def test_helper_module_registration_shapes_fail_closed(tmp_path: Path) -> None:
    def surface(name: str, app_body: str, helper: str) -> RouteCatalogError:
        folder = tmp_path / name
        folder.mkdir()
        app_path = _helper_app(folder, _app_source(app_body), {"widgets": helper})
        with pytest.raises(RouteCatalogError) as exc:
            extract_route_surface(app_path, ("widgets",))
        return exc.value

    installed = "from widgets import install_widgets\ninstall_widgets(app, CONTROL_AUTH)\n"
    assert surface("missing", '@app.get("/")\ndef index(): return None\n', _WIDGETS).code == (
        "helper_install_count"
    )
    assert surface(
        "twice", installed + "install_widgets(app, CONTROL_AUTH)\n", _WIDGETS
    ).code == "helper_install_count"
    assert surface(
        "add_url_rule",
        installed,
        _WIDGETS + "def more(app):\n    app.add_url_rule('/api/x', 'x', lambda: None)\n",
    ).code == "unsupported_route_registration"
    assert surface(
        "prefix",
        installed,
        _GATEWAY.replace("__name__)", "__name__, url_prefix='/v2')").replace(
            "register_gateway", "install_widgets"
        ),
    ).code == "unsupported_blueprint_prefix"
    assert surface(
        "unregistered",
        installed,
        _GATEWAY.replace("    app.register_blueprint(create_blueprint(root))\n", "    return root\n").replace(
            "register_gateway", "install_widgets"
        ),
    ).code == "unregistered_blueprint"
    assert surface("empty", installed, "def install_widgets(app, auth): return None\n").code == (
        "helper_without_routes"
    )
    assert surface(
        "endpoint",
        installed,
        _WIDGETS.replace('methods=["GET", "POST"]', 'methods=["GET"], endpoint="other"'),
    ).code == "unsupported_route_endpoint"


def test_contract_loader_accepts_only_schema_2_0(tmp_path: Path) -> None:
    app_path = tmp_path / "app.py"
    app_path.write_text(_app_source('@app.get("/")\ndef index(): return None\n'), encoding="utf-8")
    contract = build_route_contract(app_path, ())
    assert contract["schema"] == "metaclaw.flask-route-contract/2.0"
    contract_path = tmp_path / "routes.yaml"

    legacy = dict(contract, schema="metaclaw.flask-route-contract/1.0")
    contract_path.write_text(dumps(legacy), encoding="utf-8")
    with pytest.raises(RouteCatalogError) as exc:
        load_route_contract(contract_path)
    assert exc.value.code == "unsupported_contract_schema"

    legacy_shape = dict(contract)
    legacy_shape["routes"] = [
        {key: value for key, value in route.items() if key not in {"module", "endpoint"}}
        for route in contract["routes"]
    ]
    contract_path.write_text(dumps(legacy_shape), encoding="utf-8")
    with pytest.raises(RouteCatalogError) as exc:
        load_route_contract(contract_path)
    assert exc.value.code == "invalid_contract"


def test_extracts_literal_route_methods_and_parameters(tmp_path: Path) -> None:
    app_path = tmp_path / "app.py"
    app_path.write_text(
        _app_source(
            '@app.get("/api/items/<int:item_id>")\n'
            "async def read_item(item_id): return item_id\n"
            '@app.route("/api/items", methods=["POST", "PUT"])\n'
            "def write_item(): return None\n"
        ),
        encoding="utf-8",
    )

    surface = extract_route_surface(app_path, ())
    assert [(item["method"], item["rule"]) for item in surface["routes"]] == [
        ("GET", "/api/items/<int:item_id>"),
        ("POST", "/api/items"),
        ("PUT", "/api/items"),
    ]
    read_route = surface["routes"][0]
    assert read_route["dynamic_parameters"] == ["item_id"]
    assert read_route["async_handler"] is True
    assert read_route["surface"] == "items"


def test_missing_or_late_auth_install_fails_closed(tmp_path: Path) -> None:
    missing = tmp_path / "missing.py"
    missing.write_text(
        _app_source('@app.get("/")\ndef index(): return None\n', auth=False),
        encoding="utf-8",
    )
    with pytest.raises(RouteCatalogError) as exc:
        extract_route_surface(missing, ())
    assert exc.value.code == "auth_install_count"

    late = tmp_path / "late.py"
    late.write_text(
        "app = object()\n"
        "def install_control_authentication(value): return value\n"
        '@app.get("/")\n'
        "def index(): return None\n"
        "CONTROL_AUTH = install_control_authentication(app)\n",
        encoding="utf-8",
    )
    with pytest.raises(RouteCatalogError) as exc:
        extract_route_surface(late, ())
    assert exc.value.code == "late_auth_install"


def test_duplicate_and_dynamic_route_surfaces_fail_closed(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.py"
    duplicate.write_text(
        _app_source(
            '@app.get("/same")\ndef first(): return None\n'
            '@app.get("/same")\ndef second(): return None\n'
        ),
        encoding="utf-8",
    )
    with pytest.raises(RouteCatalogError) as exc:
        extract_route_surface(duplicate, ())
    assert exc.value.code == "duplicate_route"

    dynamic = tmp_path / "dynamic.py"
    dynamic.write_text(
        _app_source("@app.get(ROUTE)\ndef dynamic(): return None\n"),
        encoding="utf-8",
    )
    with pytest.raises(RouteCatalogError) as exc:
        extract_route_surface(dynamic, ())
    assert exc.value.code == "dynamic_route_rule"


def test_app_source_path_mutation_fails_closed(tmp_path: Path) -> None:
    app_path = tmp_path / "app.py"
    app_path.write_text(
        _app_source(
            "sys.path.insert(0, '.')\n"
            '@app.get("/")\n'
            "def index(): return None\n"
        ),
        encoding="utf-8",
    )
    with pytest.raises(RouteCatalogError) as exc:
        extract_route_surface(app_path, ())
    assert exc.value.code == "app_sys_path_mutation"


def test_contract_detects_route_addition_and_handler_change(tmp_path: Path) -> None:
    app_path = tmp_path / "app.py"
    contract_path = tmp_path / "routes.yaml"
    app_path.write_text(
        _app_source('@app.get("/")\ndef index(): return None\n'),
        encoding="utf-8",
    )
    _write_contract(contract_path, app_path)
    assert audit_route_contract(app_path, contract_path, ())["summary"]["route_count"] == 1

    app_path.write_text(
        _app_source(
            '@app.get("/")\ndef renamed(): return None\n'
            '@app.post("/api/new")\ndef added(): return None\n'
        ),
        encoding="utf-8",
    )
    with pytest.raises(RouteCatalogError, match="added=.*api/new") as exc:
        audit_route_contract(app_path, contract_path, ())
    assert exc.value.code == "route_contract_mismatch"


def test_contract_rejects_duplicate_keys_nonfinite_values_and_digest_drift(
    tmp_path: Path,
) -> None:
    contract_path = tmp_path / "routes.yaml"
    contract_path.write_text("schema: a\nschema: b\n", encoding="utf-8")
    with pytest.raises(RouteCatalogError) as exc:
        load_route_contract(contract_path)
    assert exc.value.code == "invalid_contract_yaml"

    contract_path.write_text("schema: .nan\n", encoding="utf-8")
    with pytest.raises(RouteCatalogError) as exc:
        load_route_contract(contract_path)
    assert exc.value.code == "invalid_contract_yaml"

    app_path = tmp_path / "app.py"
    app_path.write_text(
        _app_source('@app.get("/")\ndef index(): return None\n'),
        encoding="utf-8",
    )
    contract = build_route_contract(app_path, ())
    assert contract["schema"] == CONTRACT_SCHEMA
    contract["route_digest_sha256"] = "0" * 64
    contract_path.write_text(dumps(contract), encoding="utf-8")
    with pytest.raises(RouteCatalogError) as exc:
        load_route_contract(contract_path)
    assert exc.value.code == "contract_digest_mismatch"


def test_cli_describe_and_create_only_contract_behavior(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--describe", "/api/skills", "--method", "GET"]) == 0
    described = loads(capsys.readouterr().out)
    assert described["routes"][0]["handler"] == "api_skills"

    assert main(["--emit-contract"]) == 0
    emitted = loads(capsys.readouterr().out)
    assert emitted == load_route_contract(CONTRACT_PATH)

    assert main(["--write-contract"]) == 1
    error = loads(capsys.readouterr().out)
    assert error["error"]["code"] == "contract_exists"
