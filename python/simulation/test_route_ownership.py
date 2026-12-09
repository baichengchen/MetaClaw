from __future__ import annotations

from copy import deepcopy
from metaclaw_core.yaml_io import loads, dumps
from pathlib import Path
import subprocess
import sys

import pytest

from simulation.route_catalog import read_route_declarations
from simulation.route_ownership import ROOT, RouteOwnershipError, check_ownership, load_manifest, validate_ownership


def _shipped():
    return load_manifest(ROOT / "route_ownership.yaml"), read_route_declarations(ROOT / "app.py")["routes"]


def test_current_source_has_exact_explicit_owners_and_honest_retention_decisions():
    manifest, routes = _shipped()
    report = validate_ownership(manifest, routes)
    assert report["route_count"] == 204
    assert report["disposition_counts"] == {
        "runtime_surface": 194, "retained_authenticated_integration": 6, "retained_compatibility": 4,
    }
    assert report["owner_counts"]["filter_designer_transport"] == 14
    assert report["owner_counts"]["rfic_array_transport"] == 29
    assert report["caller_status_counts"] == {"no_current_http_caller_discovered": 10}
    assert set(manifest["retained_api_details"]) == {
        "POST /api/attach-measurements", "GET /api/challenge-index", "POST /api/extract-paper",
        "GET /api/hfss-artifacts/state", "GET /api/hfss-artifacts/review-note-scaffold",
        "POST /api/hfss-artifacts/clear", "POST /api/paper-search", "POST /api/paper-to-twin",
        "POST /api/twin-export", "POST /api/whatsapp/logout",
    }


@pytest.mark.parametrize("change", ["new_route", "new_method", "removed_route", "changed_handler"])
def test_route_addition_removal_and_rebinding_require_owner_review(change):
    manifest, routes = _shipped()
    route = deepcopy(next(row for row in routes if row["rule"] == "/api/whatsapp/logout"))
    if change == "new_route":
        route["rule"] = "/api/new-unowned-api"
        routes.append(route)
    elif change == "new_method":
        route["method"] = "GET"
        routes.append(route)
    elif change == "removed_route":
        routes = [row for row in routes if row["rule"] != route["rule"]]
    else:
        next(row for row in routes if row["rule"] == route["rule"])["handler"] = "replacement_handler"
    with pytest.raises(RouteOwnershipError) as error:
        validate_ownership(manifest, routes)
    assert error.value.code == ("handler_binding" if change == "changed_handler" else "ownership_coverage")


@pytest.mark.parametrize("change,code", [
    ("missing_owner", "missing_owner"), ("unknown_disposition", "unresolved_disposition"),
    ("duplicate_route", "duplicate_route_owner"), ("missing_retention", "retention_coverage"),
    ("invented_caller", "caller_evidence"),
])
def test_ownership_and_caller_metadata_cannot_be_silently_omitted(change, code):
    manifest, routes = _shipped()
    record = next(row for row in manifest["routes"] if row["rule"] == "/api/whatsapp/logout")
    if change == "missing_owner":
        record["owner"] = "unassigned"
    elif change == "unknown_disposition":
        record["disposition"] = "unknown_ownership_requires_investigation"
    elif change == "duplicate_route":
        manifest["routes"].append(deepcopy(record))
    elif change == "missing_retention":
        del manifest["retained_api_details"]["POST /api/whatsapp/logout"]
    else:
        manifest["retained_api_details"]["POST /api/whatsapp/logout"]["caller_evidence"]["status"] = "source_caller_identified"
    with pytest.raises(RouteOwnershipError) as error:
        validate_ownership(manifest, routes)
    assert error.value.code == code


def test_invalid_manifest_yamls_reject(tmp_path):
    path = tmp_path / "owners.json"
    path.write_text('{"schema":"first","schema":"second"}', encoding="utf-8")
    with pytest.raises(RouteOwnershipError) as error:
        load_manifest(path)
    assert error.value.code == "invalid_manifest_yaml"


def test_checker_parses_without_importing_source_or_invoking_a_handler(tmp_path):
    source = tmp_path / "app.py"
    source.write_text(
        'raise RuntimeError("Source must never execute")\n'
        'app = object()\nCONTROL_AUTH = install_control_authentication(app)\n'
        '@app.post("/api/whatsapp/logout")\n'
        'def api_whatsapp_logout(): raise RuntimeError("No real logout")\n', encoding="utf-8")
    manifest, _ = _shipped()
    manifest["routes"] = [row for row in manifest["routes"] if row["rule"] == "/api/whatsapp/logout"]
    manifest["retained_api_details"] = {"POST /api/whatsapp/logout": manifest["retained_api_details"]["POST /api/whatsapp/logout"]}
    path = tmp_path / "owners.json"
    path.write_text(dumps(manifest), encoding="utf-8")
    assert check_ownership(source, path, ())["route_count"] == 1


def test_real_cli_is_no_import_and_emits_only_ownership_summary():
    result = subprocess.run([sys.executable, str(ROOT / "route_ownership.py")], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    report = loads(result.stdout)
    assert report["valid"] is True and report["retained_route_count"] == 10
    assert result.stderr == ""
