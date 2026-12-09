"""Deterministic text repairs for issues found by :mod:`metaclaw_hfss.diagnose`.

Only edits whose outcome is fully determined by the project text (or by a
frequency the caller supplies) are applied. Everything else is returned in the
receipt as work for the AEDT engine or as a decision the caller must make.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from .aedt_doc import AedtDocument, AedtError, frequency_ghz
from .diagnose import DiagnosticReport, Issue, diagnose_project
from .materials import standard_material

__all__ = [
    "DEFAULT_MAX_DELTA_S", "DEFAULT_MAX_PASSES", "DEFAULT_SWEEP_POINTS", "RepairAction",
    "RepairPlan", "RepairReceipt", "apply_text_repairs", "plan_repairs",
]

DEFAULT_SETUP_NAME = "Setup1"
DEFAULT_SWEEP_NAME = "Sweep1"
DEFAULT_MAX_PASSES = 10
DEFAULT_MAX_DELTA_S = 0.02
DEFAULT_SWEEP_POINTS = 201
DEFAULT_SWEEP_SPAN = (0.5, 1.5)  # fractions of the adaptive frequency


@dataclass(frozen=True)
class RepairAction:
    kind: str
    code: str
    description: str
    design: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepairPlan:
    actions: list[RepairAction] = field(default_factory=list)
    requires_aedt_engine: list[Issue] = field(default_factory=list)
    requires_input: list[Issue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": [a.to_dict() for a in self.actions],
            "requires_aedt_engine": [i.to_dict() for i in self.requires_aedt_engine],
            "requires_input": [i.to_dict() for i in self.requires_input],
        }


@dataclass
class RepairReceipt:
    applied: list[dict[str, Any]] = field(default_factory=list)
    failed: list[dict[str, Any]] = field(default_factory=list)
    requires_aedt_engine: list[dict[str, Any]] = field(default_factory=list)
    requires_input: list[dict[str, Any]] = field(default_factory=list)
    errors_before: int = 0
    errors_after: int = 0
    completed_at: str = ""
    evidence_level: str = "structural"

    @property
    def changed(self) -> bool:
        return bool(self.applied)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "changed": self.changed}


def _span(frequency: float) -> tuple[float, float]:
    return DEFAULT_SWEEP_SPAN[0] * frequency, DEFAULT_SWEEP_SPAN[1] * frequency


def _design_frequency(report_freq: float | None, variables: list[dict[str, Any]]) -> tuple[float | None, str]:
    if report_freq is not None:
        return float(report_freq), "caller"
    for variable in variables:
        try:
            value = frequency_ghz(variable["value"])
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value, f"design variable {variable['name']!r}"
    return None, ""


def plan_repairs(report: DiagnosticReport, *, doc: AedtDocument | None = None,
                 default_freq_ghz: float | None = None) -> RepairPlan:
    """Turn a report into text actions plus the issues that text cannot settle.

    A missing setup needs an adaptive frequency. It comes from ``default_freq_ghz``
    or, when ``doc`` is given, from the first design variable that holds a
    frequency literal. With neither, the issue is returned under ``requires_input``.
    """
    plan = RepairPlan()
    planned_setup: dict[str | None, float] = {}
    for issue in report.issues:
        if issue.severity == "info":
            continue
        data = issue.data
        action = None
        if issue.text_repairable and issue.code == "UNDEFINED_MATERIAL":
            name, properties = standard_material(issue.target)
            action = RepairAction("add_material", issue.code, f"define standard material {name!r}",
                                  issue.design, {"name": issue.target, "properties": properties})
        elif issue.text_repairable and issue.code == "VARIABLE_FORMAT":
            action = RepairAction("set_variable", issue.code,
                                  f"normalize variable {issue.target!r} to {data['value']!r}",
                                  issue.design, {"name": issue.target, "value": data["value"]})
        elif issue.text_repairable and issue.code == "MISSING_SETUP":
            variables = doc.variables(issue.design) if doc is not None else []
            frequency, origin = _design_frequency(default_freq_ghz, variables)
            if frequency is not None and frequency > 0:
                start, stop = _span(frequency)
                planned_setup[issue.design] = frequency
                plan.actions.append(RepairAction(
                    "upsert_setup", issue.code,
                    f"add driven setup {DEFAULT_SETUP_NAME!r} at {frequency:g} GHz (frequency from {origin})",
                    issue.design, {"setup": DEFAULT_SETUP_NAME, "freq_ghz": frequency,
                                   "max_passes": DEFAULT_MAX_PASSES, "max_delta_s": DEFAULT_MAX_DELTA_S}))
                action = RepairAction(
                    "upsert_sweep", issue.code,
                    f"add interpolating sweep {DEFAULT_SWEEP_NAME!r} {start:g}-{stop:g} GHz",
                    issue.design, {"setup": DEFAULT_SETUP_NAME, "sweep": DEFAULT_SWEEP_NAME, "start_ghz": start,
                                   "stop_ghz": stop, "count": DEFAULT_SWEEP_POINTS, "sweep_type": "Interpolating"})
        elif issue.text_repairable and issue.code == "MISSING_SWEEP":
            start, stop = _span(data["frequency_ghz"])
            action = RepairAction(
                "upsert_sweep", issue.code,
                f"add interpolating sweep {DEFAULT_SWEEP_NAME!r} {start:g}-{stop:g} GHz to setup {data['setup']!r}",
                issue.design, {"setup": data["setup"], "sweep": DEFAULT_SWEEP_NAME, "start_ghz": start,
                               "stop_ghz": stop, "count": DEFAULT_SWEEP_POINTS, "sweep_type": "Interpolating"})
        elif issue.text_repairable and issue.code == "INVALID_SWEEP_RANGE":
            start, stop = data.get("start_ghz"), data.get("stop_ghz")
            how = "reorder the reversed range" if data["reason"] == "reversed" else "resample the stated range"
            if start is None or stop is None:
                frequency = None
                if doc is not None:
                    setup = next((s for s in doc.setups(issue.design) if s["name"] == data["setup"]), None)
                    frequency = setup and setup["frequency_ghz"]
                if frequency and frequency > 0:
                    start, stop = _span(frequency)
                    how = f"replace the unusable range with the default span around {frequency:g} GHz"
            if start is not None and stop is not None:
                action = RepairAction(
                    "upsert_sweep", issue.code,
                    f"sweep {issue.target}: {how}, {start:g}-{stop:g} GHz as {DEFAULT_SWEEP_POINTS} linear points",
                    issue.design,
                    {"setup": data["setup"], "sweep": data["sweep"], "start_ghz": start, "stop_ghz": stop,
                     "count": DEFAULT_SWEEP_POINTS, "sweep_type": None})
        if action is not None:
            plan.actions.append(action)
        elif issue.requires_aedt_engine:
            plan.requires_aedt_engine.append(issue)
        else:
            plan.requires_input.append(issue)
    return plan


def _apply(doc: AedtDocument, action: RepairAction) -> None:
    p = action.params
    if action.kind == "add_material":
        doc.add_material(p["name"], **p["properties"])
    elif action.kind == "set_variable":
        doc.set_variable(action.design, p["name"], p["value"])
    elif action.kind == "upsert_setup":
        doc.upsert_setup(action.design, p["setup"], p["freq_ghz"], p["max_passes"], p["max_delta_s"])
    elif action.kind == "upsert_sweep":
        sweep_type = p["sweep_type"]
        if sweep_type is None:  # keep the sweep's own type when repairing only its range
            current = next((w["type"] for s in doc.setups(action.design) if s["name"] == p["setup"]
                            for w in s["sweeps"] if w["name"] == p["sweep"]), None)
            sweep_type = current if current in ("Interpolating", "Discrete", "Fast") else "Interpolating"
        doc.upsert_sweep(action.design, p["setup"], p["sweep"], p["start_ghz"], p["stop_ghz"], p["count"], sweep_type)
    else:
        raise AedtError(f"unknown repair action {action.kind!r}")


def apply_text_repairs(doc: AedtDocument, report: DiagnosticReport | None = None, *,
                       default_freq_ghz: float | None = None) -> RepairReceipt:
    """Apply every planned text action to ``doc`` in place and return what happened.

    The caller decides where to save the document; the source file is not touched.
    """
    if not isinstance(doc, AedtDocument):
        raise TypeError("apply_text_repairs needs a parsed AedtDocument")
    report = report or diagnose_project(doc)
    plan = plan_repairs(report, doc=doc, default_freq_ghz=default_freq_ghz)
    receipt = RepairReceipt(errors_before=len(report.errors))
    for action in plan.actions:
        try:
            _apply(doc, action)
        except AedtError as exc:
            receipt.failed.append({**action.to_dict(), "error": str(exc)})
        else:
            receipt.applied.append(action.to_dict())
    after = diagnose_project(doc)
    still = {(i.code, i.design, i.target) for i in after.issues}
    receipt.requires_aedt_engine = [
        i.to_dict() for i in plan.requires_aedt_engine if (i.code, i.design, i.target) in still]
    receipt.requires_input = [i.to_dict() for i in plan.requires_input if (i.code, i.design, i.target) in still]
    receipt.errors_after = len(after.errors)
    receipt.completed_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
    return receipt
