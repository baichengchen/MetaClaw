"""Solver-neutral coverage catalog and bounded dispatch preparation.

An implemented adapter is not a live-readiness or numerical-validation claim.
This module does not import, start, connect to, or substitute any solver. The
host retains transport, request validation and solver-specific result admission.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import re
from typing import Literal


DEFAULT_SOLVER_ID = "sionna"

_SOLVERS = (
    {
        "id": "sionna",
        "label": "Sionna RT",
        "adapterState": "implemented",
        "statusSchema": "metaclaw.sionna-ris-status/1",
        "jobSchema": "metaclaw.sionna-ris-job/1",
        "resultSchema": "metaclaw.sionna-ris-result/1",
    },
    {
        "id": "witwin-rayd",
        "label": "WiTwin RayD",
        "adapterState": "implemented",
        "statusSchema": "metaclaw.witwin-ris-status/1",
        "jobSchema": "metaclaw.witwin-ris-job/1",
        "resultSchema": "metaclaw.witwin-ris-result/1",
    },
)
_SOLVER_IDS = frozenset(solver["id"] for solver in _SOLVERS)
_JOB_READ = re.compile(r"jobs/[0-9a-f]{32}(?:/result)?")
_JOB_CANCEL = re.compile(r"jobs/[0-9a-f]{32}/cancel")


@dataclass(frozen=True, slots=True)
class CoverageRoute:
    """An inert, validated routing decision; it grants no solver readiness."""

    action: Literal["catalog", "dispatch", "unavailable"]
    solver_id: str | None = None
    service_path: str | None = None


def coverage_solver_catalog() -> dict:
    """Return caller-owned static adapter metadata, without probing services."""
    return {
        "schema": "metaclaw.coverage-solvers/1",
        "defaultSolverId": DEFAULT_SOLVER_ID,
        "solvers": deepcopy(list(_SOLVERS)),
    }


def resolve_coverage_route(path: str, method: str) -> CoverageRoute | None:
    """Admit exact legacy or named-solver routes; reject all other operations.

    Legacy status/jobs names remain Sionna aliases. A named unsupported solver
    never resolves to that default. No normalization permits query strings,
    encoded separators, traversal, method aliases or additional endpoints.
    """
    if not isinstance(path, str) or not isinstance(method, str) or len(path) > 256:
        return None
    if path == "solvers":
        return CoverageRoute("catalog") if method == "GET" else None

    solver_id, service_path = DEFAULT_SOLVER_ID, path
    if path.startswith("solvers/"):
        parts = path.split("/", 2)
        if len(parts) != 3 or parts[1] not in _SOLVER_IDS:
            return None
        solver_id, service_path = parts[1], parts[2]

    allowed = (
        method == "GET" and (service_path == "status" or _JOB_READ.fullmatch(service_path))
        or method == "POST" and (service_path == "jobs" or _JOB_CANCEL.fullmatch(service_path))
    )
    if not allowed:
        return None
    return CoverageRoute(
        "dispatch",
        solver_id,
        service_path,
    )

