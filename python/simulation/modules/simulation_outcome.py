"""Machine-readable outcome semantics shared by solver integrations.

The legacy ``success`` field is intentionally phase-local: validating inputs
can succeed without proving a scientific result.  Terminal solver operations
must therefore use this contract to separate retained operational evidence
from a scientifically accepted result.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional


SIMULATION_OUTCOME_SCHEMA = "metaclaw.simulation-outcome/v1"


def preparation_outcome(status: str = "input_prepared") -> Dict[str, Any]:
    """Describe a successful, non-terminal preparation/preflight phase."""

    return {
        "schema": SIMULATION_OUTCOME_SCHEMA,
        "phase": "preflight",
        "status": status,
        "terminal": False,
        "operation_completed": True,
        "scientific_success": False,
    }


def evidence_only_outcome(evidence_scope: str) -> Dict[str, Any]:
    """Describe terminal operational evidence that is not scientific success."""

    return {
        "schema": SIMULATION_OUTCOME_SCHEMA,
        "phase": "terminal",
        "status": "evidence_only",
        "terminal": True,
        "operation_completed": True,
        "scientific_success": False,
        "evidence_scope": evidence_scope,
    }


def scientific_success_outcome(status: str = "scientific_success") -> Dict[str, Any]:
    """Describe a terminal result whose solver and semantics were verified.

    Callers must also set both ``solver_execution_verified`` and
    ``result_semantics_verified`` on the enclosing payload.  The shared
    validator deliberately checks those independent claims instead of
    trusting this label alone.
    """

    return {
        "schema": SIMULATION_OUTCOME_SCHEMA,
        "phase": "terminal",
        "status": status,
        "terminal": True,
        "operation_completed": True,
        "scientific_success": True,
    }


def failure_outcome(
    status: str = "operation_failed", *, operation_completed: bool = False
) -> Dict[str, Any]:
    """Describe a terminal failure without converting it into evidence success."""

    return {
        "schema": SIMULATION_OUTCOME_SCHEMA,
        "phase": "terminal",
        "status": status,
        "terminal": True,
        "operation_completed": bool(operation_completed),
        "scientific_success": False,
    }


def get_outcome_contract(payload: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """Return a recognized outcome contract, or ``None`` for legacy payloads."""

    candidate = payload.get("outcome_contract")
    if not isinstance(candidate, Mapping):
        return None
    if candidate.get("schema") != SIMULATION_OUTCOME_SCHEMA:
        return None
    return candidate


def outcome_contract_error(payload: Mapping[str, Any]) -> Optional[str]:
    """Return a deterministic error for a present but contradictory contract."""

    candidate = payload.get("outcome_contract")
    if candidate is None:
        return None
    if not isinstance(candidate, Mapping):
        return "outcome_contract must be an object"
    if candidate.get("schema") != SIMULATION_OUTCOME_SCHEMA:
        return "outcome_contract uses an unsupported schema"

    phase = candidate.get("phase")
    status = candidate.get("status")
    terminal = candidate.get("terminal")
    operation_completed = candidate.get("operation_completed")
    scientific_success = candidate.get("scientific_success")
    if not isinstance(phase, str) or not phase.strip():
        return "outcome_contract.phase must be a non-empty string"
    if not isinstance(status, str) or not status.strip():
        return "outcome_contract.status must be a non-empty string"
    if not isinstance(terminal, bool):
        return "outcome_contract.terminal must be a boolean"
    if not isinstance(operation_completed, bool):
        return "outcome_contract.operation_completed must be a boolean"
    if not isinstance(scientific_success, bool):
        return "outcome_contract.scientific_success must be a boolean"
    if terminal and payload.get("success") is not scientific_success:
        return "terminal success must equal outcome_contract.scientific_success"
    if (phase == "terminal") is not terminal:
        return "outcome_contract.phase and terminal are contradictory"
    if not terminal and scientific_success:
        return "a non-terminal outcome cannot claim scientific success"
    if status == "evidence_only" and not (
        phase == "terminal"
        and terminal
        and operation_completed
        and not scientific_success
        and isinstance(candidate.get("evidence_scope"), str)
        and bool(str(candidate.get("evidence_scope")).strip())
    ):
        return "evidence_only outcome fields are contradictory or incomplete"
    if scientific_success and (
        payload.get("solver_execution_verified") is not True
        or payload.get("result_semantics_verified") is not True
    ):
        return "scientific success requires solver and result-semantics verification"
    return None


def is_completed_evidence_outcome(payload: Mapping[str, Any]) -> bool:
    """Recognize the exact fail-closed terminal evidence-only state.

    This predicate is deliberately strict because the control plane uses it to
    retain evidence without converting arbitrary failed backend payloads into
    completed jobs.
    """

    contract = get_outcome_contract(payload)
    return bool(
        contract is not None
        and outcome_contract_error(payload) is None
        and payload.get("success") is False
        and not isinstance(payload.get("failure"), Mapping)
        and contract.get("phase") == "terminal"
        and contract.get("status") == "evidence_only"
        and contract.get("terminal") is True
        and contract.get("operation_completed") is True
        and contract.get("scientific_success") is False
        and isinstance(contract.get("evidence_scope"), str)
        and bool(str(contract.get("evidence_scope")).strip())
    )


__all__ = [
    "SIMULATION_OUTCOME_SCHEMA",
    "evidence_only_outcome",
    "failure_outcome",
    "get_outcome_contract",
    "is_completed_evidence_outcome",
    "outcome_contract_error",
    "preparation_outcome",
    "scientific_success_outcome",
]
