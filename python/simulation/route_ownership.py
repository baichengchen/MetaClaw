"""No-import, no-execution ownership check for the canonical Flask route surface.

Ownership is an explicit maintenance/retention decision, not evidence of a live
HTTP caller, native execution, authentication correctness or public availability.
The exact method/path/module/handler set reuses the existing route parser; a new
route cannot inherit an owner through a prefix or default assignment.
"""
from __future__ import annotations

import argparse
if __package__:
    from .repository_yaml import YamlError, loads, dumps, read_yaml
else:
    from repository_yaml import YamlError, loads, dumps, read_yaml
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__:
    from .route_catalog import ROUTE_HELPER_MODULES, RouteCatalogError, read_route_declarations
else:  # Existing direct-script CLI contract; no path mutation or app import.
    from route_catalog import ROUTE_HELPER_MODULES, RouteCatalogError, read_route_declarations

SCHEMA = "metaclaw.flask-route-ownership/1"
ROOT = Path(__file__).resolve().parent
DISPOSITIONS = frozenset({"runtime_surface", "retained_authenticated_integration", "retained_compatibility"})
ROOT_KEYS = frozenset({"schema", "scope", "owners", "routes", "retained_api_details", "claim_limits"})
ROUTE_KEYS = frozenset({"method", "rule", "module", "handler", "owner", "disposition"})
OWNER_KEYS = frozenset({"component", "responsibility", "source_references"})
DETAIL_KEYS = frozenset({"purpose", "retention_reason", "caller_evidence", "behavior", "source_references"})
CALLER_KEYS = frozenset({"status", "references", "known_related_use", "remaining_limit"})


class RouteOwnershipError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise RouteOwnershipError(code, message)


def _object(value: Any, keys: frozenset[str], label: str) -> Mapping[str, Any]:
    _require(isinstance(value, dict) and set(value) == keys, "manifest_shape", f"{label} must have exactly {sorted(keys)}")
    return value


def _text(value: Any, label: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()) and "\0" not in value, "manifest_value", f"{label} must be nonempty text")
    return value


def _references(value: Any, label: str, *, allow_empty: bool = False) -> list[str]:
    _require(isinstance(value, list) and (allow_empty or bool(value)), "manifest_value", f"{label} must be a {'possibly empty ' if allow_empty else 'nonempty '}reference list")
    return [_text(item, label) for item in value]


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        return read_yaml(path, max_bytes=512 * 1024)
    except YamlError as exc:
        raise RouteOwnershipError("invalid_manifest_yaml", str(exc)) from exc


def route_key(route: Mapping[str, Any]) -> str:
    return f"{route['method']} {route['rule']}"


def validate_ownership(manifest: Mapping[str, Any], routes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    root = _object(manifest, ROOT_KEYS, "manifest")
    _require(root["schema"] == SCHEMA, "manifest_schema", "Unsupported route ownership schema")
    _text(root["scope"], "scope")
    _references(root["claim_limits"], "claim_limits")
    owners = root["owners"]
    _require(isinstance(owners, dict) and bool(owners), "missing_owner", "Explicit owners are required")
    for name, raw_owner in owners.items():
        _text(name, "owner ID")
        owner = _object(raw_owner, OWNER_KEYS, f"owner {name}")
        _text(owner["component"], "owner component")
        _text(owner["responsibility"], "owner responsibility")
        _references(owner["source_references"], "owner source references")

    _require(isinstance(root["routes"], list), "manifest_shape", "routes must be a list")
    declared: dict[str, Mapping[str, Any]] = {}
    for raw in root["routes"]:
        route = _object(raw, ROUTE_KEYS, "route")
        for key in ROUTE_KEYS:
            _text(route[key], f"route {key}")
        identity = route_key(route)
        _require(identity not in declared, "duplicate_route_owner", f"Duplicate owner for {identity}")
        _require(route["owner"] in owners, "missing_owner", f"Unknown owner for {identity}: {route['owner']}")
        _require(route["disposition"] in DISPOSITIONS, "unresolved_disposition", f"Unsupported ownership disposition for {identity}")
        declared[identity] = route

    actual = {route_key(route): route for route in routes}
    _require(len(actual) == len(routes), "duplicate_source_route", "Source repeats a method/path identity")
    missing, stale = sorted(actual.keys() - declared.keys()), sorted(declared.keys() - actual.keys())
    _require(not missing and not stale, "ownership_coverage", f"Ownership coverage mismatch; unowned={missing}; stale={stale}")
    for identity, route in actual.items():
        expected = declared[identity]
        _require(all(route[key] == expected[key] for key in ("module", "handler")), "handler_binding", f"Owner binding changed for {identity}; review module/handler ownership")

    retained = {key for key, route in declared.items() if route["disposition"] != "runtime_surface"}
    details = root["retained_api_details"]
    _require(isinstance(details, dict) and set(details) == retained, "retention_coverage", "Every retained integration/compatibility route needs exactly one explicit retention record")
    for identity, raw in details.items():
        detail = _object(raw, DETAIL_KEYS, f"retention {identity}")
        for key in ("purpose", "retention_reason", "behavior"):
            _text(detail[key], f"{identity} {key}")
        _references(detail["source_references"], f"{identity} source references")
        caller = _object(detail["caller_evidence"], CALLER_KEYS, f"caller evidence {identity}")
        _require(caller["status"] in {"no_current_http_caller_discovered", "source_caller_identified"}, "caller_evidence", f"Explicit caller evidence status required for {identity}")
        refs = _references(caller["references"], "caller references", allow_empty=True)
        _require(bool(refs) == (caller["status"] == "source_caller_identified"), "caller_evidence", f"Caller status/references disagree for {identity}; related function/file use is not an HTTP caller")
        _text(caller["known_related_use"], "known related use")
        _text(caller["remaining_limit"], "remaining caller limit")

    return {"schema": "metaclaw.flask-route-ownership-report/1", "valid": True,
            "route_count": len(actual), "retained_route_count": len(retained),
            "owner_counts": dict(sorted(Counter(item["owner"] for item in declared.values()).items())),
            "disposition_counts": dict(sorted(Counter(item["disposition"] for item in declared.values()).items())),
            "caller_status_counts": dict(sorted(Counter(item["caller_evidence"]["status"] for item in details.values()).items())),
            "claim_limits": list(root["claim_limits"])}


def check_ownership(app_path: Path = ROOT / "app.py", manifest_path: Path = ROOT / "route_ownership.yaml",
                    helper_modules: Sequence[str] = ROUTE_HELPER_MODULES) -> dict[str, Any]:
    declarations = read_route_declarations(app_path, helper_modules)
    return validate_ownership(load_manifest(manifest_path), declarations["routes"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, default=ROOT / "app.py")
    parser.add_argument("--manifest", type=Path, default=ROOT / "route_ownership.yaml")
    args = parser.parse_args(argv)
    try:
        report = check_ownership(args.app, args.manifest)
    except (RouteOwnershipError, RouteCatalogError, OSError, ValueError) as exc:
        print(dumps({"valid": False, "code": getattr(exc, "code", "ownership_read_failed"), "error": str(exc)}))
        return 1
    print(dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
