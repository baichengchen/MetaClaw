"""No-import route inventory and contract validator for ``simulation/app.py``.

This module reads Python source and parses decorators with :mod:`ast`. It does
not import the Flask application, initialize integrations, or contact external
services. It covers the top-level ``@app`` routes in ``app.py`` and the routes
that the listed helper modules register from functions called in ``app.py``
(including literal Blueprints). The checked-in contract makes route-surface
changes explicit during review while keeping authentication behavior and
endpoint semantics outside the static claim boundary.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
if __package__:
    from .repository_yaml import YamlError, loads, dumps, read_yaml
else:
    from repository_yaml import YamlError, loads, dumps, read_yaml
from pathlib import Path
import re
import stat
from typing import Any, Iterable, Mapping, Sequence


CONTRACT_SCHEMA = "metaclaw.flask-route-contract/2.0"
REPORT_SCHEMA = "metaclaw.flask-route-catalog/1.0"
APP_MODULE = "app"
# Modules whose functions register routes on the app object when app.py calls
# them. Listing them explicitly keeps every new route source a reviewed change.
ROUTE_HELPER_MODULES = (
    "design_workflows",
    "configurator_bridge",
    "antenna_proxy",
    "canonical_gateway",
    "rfic_routes",
    "lens_routes",
    "unit_cell_campaign_routes",
)
MAX_APP_BYTES = 2 * 1024 * 1024
MAX_CONTRACT_BYTES = 512 * 1024
CLAIM_LIMITS = (
    "A valid catalog proves static route-decorator, global-auth-install, and route-source sys.path-mutation coverage only.",
    "Route sources are app.py and the listed helper modules; routes registered from any other module are not inventoried.",
    "It does not prove authentication behavior, authorization correctness, handler safety, external availability, or scientific validity.",
    "POST classifies a request-body surface; it does not by itself prove persistent mutation or solver execution.",
)

_CONTRACT_KEYS = frozenset(
    {"schema", "auth_install", "route_digest_sha256", "routes", "claim_limits"}
)
_AUTH_KEYS = frozenset({"binding", "factory", "app"})
_ROUTE_KEYS = frozenset(
    {
        "method",
        "rule",
        "handler",
        "surface",
        "request_kind",
        "dynamic_parameters",
        "async_handler",
        "module",
        "endpoint",
    }
)
_ROUTE_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})
_DYNAMIC_SEGMENT_RE = re.compile(r"<(?:(?:[^:<>]+):)?([^<>]+)>")
_ROUTE_ATTRIBUTES = frozenset({"get", "post", "put", "patch", "delete", "head", "options", "route"})
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class RouteCatalogError(ValueError):
    """Fail-closed, machine-readable route-catalog error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": str(self)}


def _error(code: str, message: str) -> None:
    raise RouteCatalogError(code, message)


def _stable_regular_bytes(path: Path, *, max_bytes: int, label: str) -> bytes:
    try:
        before = path.lstat()
    except OSError as exc:
        _error("file_unavailable", f"{label} is unavailable: {exc}")
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        _error("unsafe_file_type", f"{label} must be a regular non-link file")
    if before.st_size > max_bytes:
        _error("file_too_large", f"{label} exceeds {max_bytes} bytes")
    try:
        payload = path.read_bytes()
        after = path.lstat()
    except OSError as exc:
        _error("file_unavailable", f"{label} could not be read: {exc}")
    before_identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    after_identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if before_identity != after_identity or len(payload) != before.st_size:
        _error("source_changed", f"{label} changed while being read")
    return payload


def _closed_mapping(value: Any, keys: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        _error("invalid_contract", f"{label} must be an object")
    actual = frozenset(value)
    if actual != keys:
        _error(
            "invalid_contract",
            f"{label} shape mismatch; missing={sorted(keys - actual)}; "
            f"unknown={sorted(actual - keys)}",
        )
    return value


def _nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        _error("invalid_contract", f"{label} must be a non-empty string without NUL")
    return value


def _route_surface(rule: str) -> str:
    if rule == "/favicon.ico":
        return "static_asset"
    if not rule.startswith("/api/"):
        return "page"
    segment = rule[len("/api/") :].split("/", 1)[0]
    return segment or "api_root"


def _route_methods(decorator: ast.Call, attribute: str, handler: str) -> list[str]:
    if attribute != "route":
        return [attribute.upper()]
    methods_keyword = next((item for item in decorator.keywords if item.arg == "methods"), None)
    if methods_keyword is None:
        return ["GET"]
    value = methods_keyword.value
    if not isinstance(value, (ast.List, ast.Tuple)) or not value.elts:
        _error("dynamic_route_methods", f"{handler} has non-literal route methods")
    methods: list[str] = []
    for item in value.elts:
        if not isinstance(item, ast.Constant) or not isinstance(item.value, str):
            _error("dynamic_route_methods", f"{handler} has non-literal route methods")
        method = item.value.upper()
        if method not in _ROUTE_METHODS:
            _error("unsupported_route_method", f"{handler} uses unsupported method {method!r}")
        methods.append(method)
    if len(set(methods)) != len(methods):
        _error("duplicate_route_method", f"{handler} repeats a route method")
    return sorted(methods)


def _extract_auth_install(tree: ast.Module) -> dict[str, Any]:
    matches: list[dict[str, Any]] = []
    for node in tree.body:
        target: ast.expr | None = None
        value: ast.expr | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        if not isinstance(target, ast.Name) or not isinstance(value, ast.Call):
            continue
        if not isinstance(value.func, ast.Name) or value.func.id != "install_control_authentication":
            continue
        if len(value.args) != 1 or not isinstance(value.args[0], ast.Name):
            _error("invalid_auth_install", "control authentication must receive one named app")
        matches.append(
            {
                "binding": target.id,
                "factory": value.func.id,
                "app": value.args[0].id,
                "line": node.lineno,
            }
        )
    if len(matches) != 1:
        _error("auth_install_count", f"expected one global auth install, found {len(matches)}")
    match = matches[0]
    if match != {
        "binding": "CONTROL_AUTH",
        "factory": "install_control_authentication",
        "app": "app",
        "line": match["line"],
    }:
        _error("invalid_auth_install", f"unexpected global auth install: {match}")
    return match


def _sys_path_mutation_lines(tree: ast.Module) -> list[int]:
    lines: set[int] = set()
    mutating_methods = {"append", "clear", "extend", "insert", "pop", "remove", "reverse", "sort"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            receiver = node.func.value
            if (
                node.func.attr in mutating_methods
                and isinstance(receiver, ast.Attribute)
                and isinstance(receiver.value, ast.Name)
                and receiver.value.id == "sys"
                and receiver.attr == "path"
            ):
                lines.add(node.lineno)
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets.extend(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets.append(node.target)
        for target in targets:
            candidate = target.value if isinstance(target, ast.Subscript) else target
            if (
                isinstance(candidate, ast.Attribute)
                and isinstance(candidate.value, ast.Name)
                and candidate.value.id == "sys"
                and candidate.attr == "path"
            ):
                lines.add(node.lineno)
    return sorted(lines)


def _parse_source(path: Path, label: str) -> tuple[bytes, ast.Module]:
    payload = _stable_regular_bytes(path, max_bytes=MAX_APP_BYTES, label=label)
    try:
        source = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        _error("invalid_source_encoding", f"{label} must be UTF-8: {exc}")
    try:
        tree = ast.parse(source, filename=path.name)
    except SyntaxError as exc:
        _error("invalid_python_source", f"{label} cannot be parsed: {exc}")
    path_mutations = _sys_path_mutation_lines(tree)
    if path_mutations:
        _error("app_sys_path_mutation", f"{label} mutates sys.path at lines {path_mutations}")
    return payload, tree


def _decorator_receiver(decorator: ast.expr) -> tuple[str, str] | None:
    if (
        isinstance(decorator, ast.Call)
        and isinstance(decorator.func, ast.Attribute)
        and isinstance(decorator.func.value, ast.Name)
        and decorator.func.attr in _ROUTE_ATTRIBUTES
    ):
        return decorator.func.value.id, decorator.func.attr
    return None


def _route_entries(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    decorator: ast.Call,
    attribute: str,
    *,
    module: str,
    blueprint: str | None,
    order_line: int,
) -> list[dict[str, Any]]:
    if not decorator.args or not isinstance(decorator.args[0], ast.Constant):
        _error("dynamic_route_rule", f"{node.name} has a non-literal route rule")
    rule = decorator.args[0].value
    if not isinstance(rule, str) or not rule.startswith("/") or "\x00" in rule:
        _error("invalid_route_rule", f"{node.name} has an invalid route rule")
    if any(item.arg == "endpoint" for item in decorator.keywords):
        _error("unsupported_route_endpoint", f"{node.name} overrides its route endpoint")
    parameters = _DYNAMIC_SEGMENT_RE.findall(rule)
    if len(parameters) != len(set(parameters)):
        _error("duplicate_route_parameter", f"{node.name} repeats a route parameter")
    endpoint = node.name if blueprint is None else f"{blueprint}.{node.name}"
    return [
        {
            "method": method,
            "rule": rule,
            "handler": node.name,
            "surface": _route_surface(rule),
            "request_kind": "read" if method == "GET" else "request_body",
            "dynamic_parameters": parameters,
            "async_handler": isinstance(node, ast.AsyncFunctionDef),
            "module": module,
            "endpoint": endpoint,
            "line": order_line,
        }
        for method in _route_methods(decorator, attribute, node.name)
    ]


def _registration_call(node: ast.AST) -> tuple[str | None, str, ast.Call] | None:
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return None
    if node.func.attr not in {"add_url_rule", "register_blueprint"}:
        return None
    receiver = node.func.value.id if isinstance(node.func.value, ast.Name) else None
    return receiver, node.func.attr, node


def _app_routes(tree: ast.Module) -> list[dict[str, Any]]:
    routes: list[dict[str, Any]] = []
    top_level = {id(node) for node in tree.body}
    for node in ast.walk(tree):
        registration = _registration_call(node)
        if registration is not None and registration[0] == APP_MODULE:
            _error(
                "unsupported_route_registration",
                f"Flask app source calls app.{registration[1]} directly",
            )
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            match = _decorator_receiver(decorator)
            if match is None or match[0] != APP_MODULE:
                continue
            if id(node) not in top_level:
                _error("nested_app_route", f"{node.name} declares an app route inside another scope")
            routes.extend(
                _route_entries(
                    node,
                    decorator,
                    match[1],
                    module=APP_MODULE,
                    blueprint=None,
                    order_line=node.lineno,
                )
            )
    return routes


def _helper_install_line(tree: ast.Module, module: str) -> int:
    imported: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in {module, "simulation." + module}:
            imported.update(alias.asname or alias.name for alias in node.names)
    lines: list[int] = []
    for node in tree.body:
        value = node.value if isinstance(node, (ast.Expr, ast.Assign, ast.AnnAssign)) else None
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id in imported
            and value.args
            and isinstance(value.args[0], ast.Name)
            and value.args[0].id == APP_MODULE
        ):
            lines.append(node.lineno)
    if len(lines) != 1:
        _error(
            "helper_install_count",
            f"expected one module-level app.py call passing app to {module}, found {len(lines)}",
        )
    return lines[0]


def _blueprint_assignment(node: ast.AST) -> tuple[str, str] | None:
    if not (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Call)
    ):
        return None
    call = node.value
    if not (
        (isinstance(call.func, ast.Name) and call.func.id == "Blueprint")
        or (isinstance(call.func, ast.Attribute) and call.func.attr == "Blueprint")
    ):
        return None
    if (
        not call.args
        or not isinstance(call.args[0], ast.Constant)
        or not isinstance(call.args[0].value, str)
        or not _IDENTIFIER_RE.fullmatch(call.args[0].value)
    ):
        _error("dynamic_blueprint_name", "Blueprint names must be literal identifiers")
    if any(item.arg == "url_prefix" for item in call.keywords):
        _error("unsupported_blueprint_prefix", "Blueprints must not declare a url_prefix")
    return node.targets[0].id, call.args[0].value


def _helper_routes(tree: ast.Module, module: str, *, order_line: int) -> list[dict[str, Any]]:
    label = f"route helper {module}"
    routes: list[dict[str, Any]] = []
    registers_blueprint = False
    uses_blueprint = False
    for function in tree.body:
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        # Receivers: the enclosing function's first parameter (the app) and
        # any Blueprint bound to a local name inside that function.
        receivers: dict[str, str | None] = {}
        positional = [*function.args.posonlyargs, *function.args.args]
        if positional:
            receivers[positional[0].arg] = None
        for node in ast.walk(function):
            assignment = _blueprint_assignment(node)
            if assignment is not None:
                receivers[assignment[0]] = assignment[1]
        for node in ast.walk(function):
            registration = _registration_call(node)
            if registration is not None:
                receiver, attribute, call = registration
                if attribute == "add_url_rule" and receiver in receivers:
                    _error("unsupported_route_registration", f"{label} registers a route with add_url_rule")
                if attribute == "register_blueprint":
                    if any(item.arg == "url_prefix" for item in call.keywords):
                        _error("unsupported_blueprint_prefix", f"{label} registers a Blueprint with a url_prefix")
                    registers_blueprint = True
            if node is function or not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                match = _decorator_receiver(decorator)
                if match is None or match[0] not in receivers:
                    continue
                blueprint = receivers[match[0]]
                uses_blueprint = uses_blueprint or blueprint is not None
                routes.extend(
                    _route_entries(
                        node,
                        decorator,
                        match[1],
                        module=module,
                        blueprint=blueprint,
                        order_line=order_line,
                    )
                )
    if not routes:
        _error("helper_without_routes", f"{label} declares no routes")
    if uses_blueprint and not registers_blueprint:
        _error("unregistered_blueprint", f"{label} declares Blueprint routes but never registers them")
    return routes


def _read_route_declarations(
    app_path: Path, helper_modules: Sequence[str] = ROUTE_HELPER_MODULES
) -> tuple[bytes, dict[str, Any]]:
    """Parse route and global-auth declarations without importing the app.

    Helper-module routes are ordered by the line of their ``app.py`` install
    call, so the global auth installation must precede that call as well.
    """

    payload, tree = _parse_source(app_path, "Flask app source")
    auth_install = _extract_auth_install(tree)
    routes = _app_routes(tree)
    if len(set(helper_modules)) != len(helper_modules):
        _error("duplicate_route_helper", "route helper modules must be unique")
    for module in helper_modules:
        if not _IDENTIFIER_RE.fullmatch(module) or module == APP_MODULE:
            _error("invalid_route_helper", f"invalid route helper module name: {module!r}")
        install_line = _helper_install_line(tree, module)
        _, helper_tree = _parse_source(app_path.with_name(f"{module}.py"), f"route helper {module}")
        routes.extend(_helper_routes(helper_tree, module, order_line=install_line))

    if not routes:
        _error("no_routes", "Flask app source declares no routes")
    routes.sort(key=lambda item: (item["method"], item["rule"], item["handler"]))
    identities: set[tuple[str, str]] = set()
    for route in routes:
        identity = (route["method"], route["rule"])
        if identity in identities:
            _error("duplicate_route", f"duplicate route surface: {identity[0]} {identity[1]}")
        identities.add(identity)
    first_route_line = min(route["line"] for route in routes)
    if auth_install["line"] >= first_route_line:
        _error("late_auth_install", "global auth installation must precede every route declaration")
    return payload, {
        "app_bytes": len(payload),
        "auth_install": auth_install,
        "routes": routes,
    }


def read_route_declarations(
    app_path: Path, helper_modules: Sequence[str] = ROUTE_HELPER_MODULES
) -> dict[str, Any]:
    """Read route/auth declarations without importing runtime code or computing digests."""
    return _read_route_declarations(app_path, helper_modules)[1]


def extract_route_surface(
    app_path: Path, helper_modules: Sequence[str] = ROUTE_HELPER_MODULES
) -> dict[str, Any]:
    """Preserve the existing route-contract surface and source identity API."""
    payload, declarations = _read_route_declarations(app_path, helper_modules)
    return {"app_sha256": hashlib.sha256(payload).hexdigest(), **declarations}


def _contract_route(route: Mapping[str, Any]) -> dict[str, Any]:
    return {key: route[key] for key in sorted(_ROUTE_KEYS)}


def _route_digest(routes: Sequence[Mapping[str, Any]]) -> str:
    canonical = dumps(list(routes), sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_route_contract(
    app_path: Path, helper_modules: Sequence[str] = ROUTE_HELPER_MODULES
) -> dict[str, Any]:
    extracted = extract_route_surface(app_path, helper_modules)
    routes = [_contract_route(route) for route in extracted["routes"]]
    auth = {key: extracted["auth_install"][key] for key in sorted(_AUTH_KEYS)}
    return {
        "schema": CONTRACT_SCHEMA,
        "auth_install": auth,
        "route_digest_sha256": _route_digest(routes),
        "routes": routes,
        "claim_limits": list(CLAIM_LIMITS),
    }


def load_route_contract(contract_path: Path) -> dict[str, Any]:
    payload = _stable_regular_bytes(
        contract_path, max_bytes=MAX_CONTRACT_BYTES, label="route contract"
    )
    try:
        contract = loads(payload.decode("utf-8"))
    except UnicodeDecodeError as exc:
        _error("invalid_contract_encoding", f"route contract must be UTF-8: {exc}")
    except YamlError as exc:
        _error("invalid_contract_yaml", f"route contract is invalid YAML: {exc}")
    root = _closed_mapping(contract, _CONTRACT_KEYS, "contract")
    if root["schema"] != CONTRACT_SCHEMA:
        _error("unsupported_contract_schema", f"unsupported contract schema: {root['schema']!r}")
    auth = _closed_mapping(root["auth_install"], _AUTH_KEYS, "auth_install")
    for key in _AUTH_KEYS:
        _nonempty_string(auth[key], f"auth_install.{key}")
    if auth != {
        "app": "app",
        "binding": "CONTROL_AUTH",
        "factory": "install_control_authentication",
    }:
        _error("invalid_contract", f"unexpected auth-install contract: {auth}")
    routes = root["routes"]
    if not isinstance(routes, list) or not routes:
        _error("invalid_contract", "routes must be a non-empty array")
    validated_routes: list[dict[str, Any]] = []
    for index, raw_route in enumerate(routes):
        route = _closed_mapping(raw_route, _ROUTE_KEYS, f"routes[{index}]")
        for key in ("method", "rule", "handler", "surface", "request_kind", "module", "endpoint"):
            _nonempty_string(route[key], f"routes[{index}].{key}")
        if not _IDENTIFIER_RE.fullmatch(route["module"]):
            _error("invalid_contract", f"routes[{index}].module is not a module name")
        endpoint_prefix, _, endpoint_name = route["endpoint"].rpartition(".")
        if endpoint_name != route["handler"] or (
            endpoint_prefix and not _IDENTIFIER_RE.fullmatch(endpoint_prefix)
        ):
            _error("invalid_contract", f"routes[{index}].endpoint contradicts handler")
        if route["method"] not in _ROUTE_METHODS:
            _error("invalid_contract", f"routes[{index}].method is unsupported")
        if route["request_kind"] != ("read" if route["method"] == "GET" else "request_body"):
            _error("invalid_contract", f"routes[{index}] request_kind contradicts method")
        if route["surface"] != _route_surface(route["rule"]):
            _error("invalid_contract", f"routes[{index}] surface contradicts rule")
        if not isinstance(route["async_handler"], bool):
            _error("invalid_contract", f"routes[{index}].async_handler must be boolean")
        parameters = route["dynamic_parameters"]
        if (
            not isinstance(parameters, list)
            or any(not isinstance(item, str) or not item for item in parameters)
            or parameters != _DYNAMIC_SEGMENT_RE.findall(route["rule"])
            or len(parameters) != len(set(parameters))
        ):
            _error("invalid_contract", f"routes[{index}] dynamic parameters contradict rule")
        validated_routes.append(dict(route))
    canonical_order = sorted(
        validated_routes, key=lambda item: (item["method"], item["rule"], item["handler"])
    )
    if validated_routes != canonical_order:
        _error("invalid_contract", "routes must be in canonical order")
    identities = [(item["method"], item["rule"]) for item in validated_routes]
    if len(set(identities)) != len(identities):
        _error("invalid_contract", "route contract contains duplicate method/rule identities")
    digest = _nonempty_string(root["route_digest_sha256"], "route_digest_sha256")
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest != _route_digest(validated_routes):
        _error("contract_digest_mismatch", "route contract digest is invalid")
    claims = root["claim_limits"]
    if claims != list(CLAIM_LIMITS):
        _error("claim_boundary_mismatch", "route contract claim limits changed")
    return dict(root)


def audit_route_contract(
    app_path: Path,
    contract_path: Path,
    helper_modules: Sequence[str] = ROUTE_HELPER_MODULES,
) -> dict[str, Any]:
    extracted = extract_route_surface(app_path, helper_modules)
    contract = load_route_contract(contract_path)
    current_routes = [_contract_route(route) for route in extracted["routes"]]
    current_auth = {key: extracted["auth_install"][key] for key in sorted(_AUTH_KEYS)}
    if current_auth != contract["auth_install"]:
        _error("auth_contract_mismatch", "global auth installation differs from contract")
    if current_routes != contract["routes"]:
        expected = {
            (item["method"], item["rule"], item["handler"]) for item in contract["routes"]
        }
        actual = {(item["method"], item["rule"], item["handler"]) for item in current_routes}
        _error(
            "route_contract_mismatch",
            f"route surface changed; added={sorted(actual - expected)}; "
            f"removed={sorted(expected - actual)}",
        )
    surface_counts: dict[str, int] = {}
    method_counts: dict[str, int] = {}
    for route in current_routes:
        surface_counts[route["surface"]] = surface_counts.get(route["surface"], 0) + 1
        method_counts[route["method"]] = method_counts.get(route["method"], 0) + 1
    return {
        "schema": REPORT_SCHEMA,
        "valid": True,
        "app_sha256": extracted["app_sha256"],
        "app_bytes": extracted["app_bytes"],
        "route_digest_sha256": contract["route_digest_sha256"],
        "auth_install": current_auth,
        "summary": {
            "route_count": len(current_routes),
            "surface_count": len(surface_counts),
            "surface_counts": dict(sorted(surface_counts.items())),
            "method_counts": dict(sorted(method_counts.items())),
        },
        "routes": current_routes,
        "claim_limits": list(CLAIM_LIMITS),
    }


def _dump(value: Any, *, pretty: bool) -> str:
    return dumps(value, sort_keys=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--check", action="store_true", help="validate the checked-in route contract")
    actions.add_argument("--list", action="store_true", help="list contracted routes")
    actions.add_argument("--describe", metavar="RULE", help="describe matching route rules")
    actions.add_argument("--emit-contract", action="store_true", help="print a fresh contract to stdout")
    actions.add_argument(
        "--write-contract",
        action="store_true",
        help="create the contract only when it does not already exist",
    )
    parser.add_argument("--method", choices=sorted(_ROUTE_METHODS), help="filter --describe")
    parser.add_argument("--pretty", action="store_true", help="compatibility option; YAML is always readable")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.method is not None and args.describe is None:
        _parser().error("--method requires --describe")
    root = Path(__file__).resolve().parent
    app_path = root / "app.py"
    contract_path = root / "route_contract.yaml"
    try:
        if args.emit_contract:
            output = build_route_contract(app_path)
        elif args.write_contract:
            contract = build_route_contract(app_path)
            try:
                with contract_path.open("x", encoding="utf-8", newline="\n") as handle:
                    handle.write(_dump(contract, pretty=True) + "\n")
            except FileExistsError:
                _error("contract_exists", "route contract already exists; review changes explicitly")
            output: Any = {
                "schema": REPORT_SCHEMA,
                "valid": True,
                "status": "created",
                "routes": len(contract["routes"]),
                "path": "python/simulation/route_contract.yaml",
            }
        else:
            report = audit_route_contract(app_path, contract_path)
            if args.describe:
                matches = [
                    route
                    for route in report["routes"]
                    if route["rule"] == args.describe
                    and (args.method is None or route["method"] == args.method)
                ]
                if not matches:
                    _error("unknown_route", f"no contracted route matches {args.describe!r}")
                output = {
                    "schema": REPORT_SCHEMA,
                    "valid": True,
                    "routes": matches,
                    "claim_limits": report["claim_limits"],
                }
            elif args.list:
                output = {
                    "schema": REPORT_SCHEMA,
                    "valid": True,
                    "summary": report["summary"],
                    "routes": report["routes"],
                    "claim_limits": report["claim_limits"],
                }
            else:
                output = {
                    "schema": REPORT_SCHEMA,
                    "valid": True,
                    "app_sha256": report["app_sha256"],
                    "app_bytes": report["app_bytes"],
                    "route_digest_sha256": report["route_digest_sha256"],
                    "auth_install": report["auth_install"],
                    "summary": report["summary"],
                    "claim_limits": report["claim_limits"],
                }
        print(_dump(output, pretty=args.pretty))
        return 0
    except RouteCatalogError as exc:
        print(
            _dump(
                {"schema": REPORT_SCHEMA, "valid": False, "error": exc.as_dict()},
                pretty=args.pretty,
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
