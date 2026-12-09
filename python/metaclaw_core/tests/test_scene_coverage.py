"""Static coverage routing contracts, without solver or transport dependencies."""
from dataclasses import FrozenInstanceError
import json

import pytest

from metaclaw_core.scene_coverage import (
    CoverageRoute, coverage_solver_catalog,
    resolve_coverage_route,
)


JOB_ID = "a" * 32
OPERATIONS = [("status", "GET"), ("jobs", "POST"),
              (f"jobs/{JOB_ID}", "GET"), (f"jobs/{JOB_ID}/result", "GET"),
              (f"jobs/{JOB_ID}/cancel", "POST")]


def test_catalog_distinguishes_adapter_implementation_from_readiness():
    catalog = coverage_solver_catalog()
    assert catalog["schema"] == "metaclaw.coverage-solvers/1"
    assert catalog["defaultSolverId"] == "sionna"
    assert [solver["id"] for solver in catalog["solvers"]] == ["sionna", "witwin-rayd"]
    sionna, rayd = catalog["solvers"]
    assert sionna["label"] == "Sionna RT" and sionna["adapterState"] == "implemented"
    assert sionna["statusSchema"] == "metaclaw.sionna-ris-status/1"
    assert sionna["jobSchema"] == "metaclaw.sionna-ris-job/1"
    assert sionna["resultSchema"] == "metaclaw.sionna-ris-result/1"
    assert "ready" not in sionna and "nativeExecution" not in sionna
    assert rayd["label"] == "WiTwin RayD" and rayd["adapterState"] == "implemented"
    assert rayd["statusSchema"] == "metaclaw.witwin-ris-status/1"
    assert rayd["jobSchema"] == "metaclaw.witwin-ris-job/1"
    assert rayd["resultSchema"] == "metaclaw.witwin-ris-result/1"
    assert "ready" not in rayd and "nativeExecution" not in rayd
    assert json.loads(json.dumps(catalog)) == catalog
    catalog["solvers"][1]["adapterState"] = "implemented"
    catalog["solvers"].clear()
    assert coverage_solver_catalog()["solvers"][1]["adapterState"] == "implemented"


@pytest.mark.parametrize("service_path,method", OPERATIONS)
def test_sionna_namespaced_route_preserves_legacy_dispatch(service_path,method):
    legacy = resolve_coverage_route(service_path,method)
    assert legacy == resolve_coverage_route("solvers/sionna/"+service_path,method)
    assert legacy == CoverageRoute("dispatch","sionna",service_path)
    with pytest.raises(FrozenInstanceError):
        legacy.solver_id = "witwin-rayd"


@pytest.mark.parametrize("service_path,method", OPERATIONS)
def test_rayd_selection_never_resolves_to_default_solver(service_path,method):
    assert resolve_coverage_route("solvers/witwin-rayd/"+service_path,method) == CoverageRoute("dispatch","witwin-rayd",service_path)


@pytest.mark.parametrize("path,method", [
    ("solvers", "POST"), ("solvers/sionna", "GET"), ("solvers//status", "GET"),
    ("solvers/witwin/status", "GET"), ("solvers/witwin-maxwell/status", "GET"),
    ("solvers/unknown/jobs", "POST"), ("solvers/Sionna/status", "GET"),
    ("solvers/sionna/status?host=other", "GET"), ("solvers/sionna/../status", "GET"),
    ("solvers/sionna/status/", "GET"), ("solvers/sionna/jobs", "GET"),
    ("solvers/witwin-rayd/status", "POST"), (f"solvers/witwin-rayd/jobs/{JOB_ID}/cancel", "GET"),
    ("solvers/witwin-rayd/jobs/abc/result", "GET"), ("solvers/witwin-rayd/jobs/%2e%2e", "GET"),
    ("solvers/sionna/solvers/witwin-rayd/status", "GET"), ("status", "get"),
    ("/status", "GET"), (None,"GET"), ("status",None), ("x"*257,"GET"),
])
def test_unknown_or_malformed_routes_fail_closed(path,method):
    assert resolve_coverage_route(path,method) is None


def test_catalog_is_static_inert_contract():
    assert resolve_coverage_route("solvers","GET") == CoverageRoute("catalog")
