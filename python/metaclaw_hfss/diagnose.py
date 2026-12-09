"""Static diagnostics for an AEDT HFSS project. Nothing here starts AEDT.

Each issue says whether a deterministic text edit can fix it
(``text_repairable``), whether only the AEDT engine can (``requires_aedt_engine``),
or neither, which means the caller has to supply data or a decision.
A report with no errors is structural evidence; it is not proof that AEDT
opens, meshes or solves the project.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Union

from .aedt_doc import (
    OPEN_BOUNDARY_TYPES, PERIODIC_BOUNDARY_TYPES, AedtDocument, AedtParseError, Block,
    frequency_ghz, normalize_solution_type, parse_quantity,
)
from .materials import standard_material

__all__ = ["DiagnosticReport", "Issue", "diagnose_project", "load_mesh_preflight"]

SEVERITIES = ("error", "warning", "info")
_MESH_PREFLIGHT = Path(__file__).resolve().parents[1] / "simulation" / "adapters" / "hfss_construction" / "mesh_preflight.py"
_NUMBER_UNIT = re.compile(r"(?<![\w$.])(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?[A-Za-z%]*")
_IDENTIFIER = re.compile(r"\$?[A-Za-z_]\w*(?!\w)(?!\s*\()")
_SPACED_QUANTITY = re.compile(r"^([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s+([A-Za-z%]+)$")
_INTRINSICS = frozenset({
    "pi", "Freq", "Phase", "Time", "Distance", "X", "Y", "Z", "Rho", "Theta", "Phi", "R",
    "_t", "_u", "_v", "Budget_Index", "ElectricalDegree", "Temp", "true", "false",
    "and", "or", "not", "if", "then", "else",
})
_AIRBOX_NAME = re.compile(r"air.?box|rad(iation)?.?(box|region)|^region$|^airbox$", re.I)


@dataclass(frozen=True)
class Issue:
    severity: str
    code: str
    message: str
    design: str | None = None
    target: str | None = None
    text_repairable: bool = False
    requires_aedt_engine: bool = False
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DiagnosticReport:
    path: str | None
    issues: list[Issue] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def add(self, severity: str, code: str, message: str, **fields: Any) -> Issue:
        if severity not in SEVERITIES:
            raise ValueError(f"unknown severity {severity!r}")
        issue = Issue(severity, code, message, **fields)
        self.issues.append(issue)
        return issue

    def _of(self, severity: str) -> list[Issue]:
        return [i for i in self.issues if i.severity == severity]

    @property
    def errors(self) -> list[Issue]:
        return self._of("error")

    @property
    def warnings(self) -> list[Issue]:
        return self._of("warning")

    @property
    def infos(self) -> list[Issue]:
        return self._of("info")

    @property
    def ok(self) -> bool:
        return not self.errors

    def codes(self, severity: str | None = None) -> list[str]:
        return [i.code for i in self.issues if severity is None or i.severity == severity]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path, "ok": self.ok,
            "counts": {s: len(self._of(s)) for s in SEVERITIES},
            "issues": [i.to_dict() for i in self.issues], "summary": self.summary,
        }


def load_mesh_preflight():
    """Load the shared STL facet-budget guard by file, without importing its heavy package."""
    name = "metaclaw_hfss._mesh_preflight"
    if name in sys.modules:
        return sys.modules[name]
    if not _MESH_PREFLIGHT.is_file():
        raise ImportError(f"shared STL preflight not found at {_MESH_PREFLIGHT}")
    spec = importlib.util.spec_from_file_location(name, _MESH_PREFLIGHT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _check_stl(report: DiagnosticReport, stl_paths: Iterable[Union[str, os.PathLike]]) -> None:
    try:
        preflight = load_mesh_preflight()
    except Exception as exc:  # fail closed: an unchecked STL is an error
        for path in stl_paths:
            report.add("error", "STL_PREFLIGHT_UNAVAILABLE", f"{path}: STL budget guard unavailable: {exc}",
                       target=str(path))
        return
    budget = preflight.BREP_FACE_BUDGET
    for path in stl_paths:
        try:
            count = preflight.check_stl_budget(path)
        except (ValueError, OSError) as exc:
            over = "face budget" in str(exc)
            report.add(
                "error", "STL_BUDGET_EXCEEDED" if over else "STL_INVALID",
                f"{exc}" if over else f"STL rejected before import: {exc}",
                target=str(path), data={"budget": budget},
            )
        else:
            report.add("info", "STL_WITHIN_BUDGET", f"{path}: {count} triangles (budget {budget})",
                       target=str(path), data={"triangles": count, "budget": budget})


def _references(expression: str) -> set[str]:
    return set(_IDENTIFIER.findall(_NUMBER_UNIT.sub(" ", expression)))


def _check_variables(report: DiagnosticReport, doc: AedtDocument, design: Block, name: str) -> None:
    project_names = {v["name"] for v in doc.project_variables()}
    variables = doc.variables(design)
    known = project_names | {v["name"] for v in variables} | _INTRINSICS
    for variable in variables:
        value, target = variable["value"], variable["name"]
        if not isinstance(value, str):
            continue
        if not value.strip():
            report.add("error", "VARIABLE_EMPTY", f"variable {target!r} has an empty value", design=name, target=target)
            continue
        if value.count("(") != value.count(")"):
            report.add("error", "VARIABLE_UNBALANCED", f"variable {target!r} has unbalanced parentheses: {value!r}",
                       design=name, target=target)
            continue
        spaced = _SPACED_QUANTITY.match(value.strip())
        fixed = f"{spaced.group(1)}{spaced.group(2)}" if spaced else value.strip()
        if fixed != value:
            report.add("warning", "VARIABLE_FORMAT",
                       f"variable {target!r} value {value!r} has stray whitespace; canonical form is {fixed!r}",
                       design=name, target=target, text_repairable=True, data={"value": fixed})
        missing = sorted(_references(fixed) - known)
        if missing:
            report.add("warning", "UNDEFINED_VARIABLE_REFERENCE",
                       f"variable {target!r} = {value!r} refers to {missing}, not found among design or "
                       "project variables or known intrinsics", design=name, target=target,
                       data={"missing": missing})


def _resolve_frequency(doc: AedtDocument, design: Block, raw: Any) -> float | None:
    """Frequency in GHz from a literal, or from one design variable holding a literal."""
    for candidate in (raw, next((v["value"] for v in doc.variables(design) if v["name"] == raw), None)):
        try:
            return frequency_ghz(candidate)
        except (TypeError, ValueError):
            continue
    return None


def _check_sweep(report: DiagnosticReport, doc: AedtDocument, design: Block, name: str,
                 setup: dict[str, Any], sweep: dict[str, Any]) -> None:
    target = f"{setup['name']}:{sweep['name']}"
    base = dict(design=name, target=target)
    data = {"setup": setup["name"], "sweep": sweep["name"]}
    if sweep["range_type"] == "SinglePoints":
        return
    start = _resolve_frequency(doc, design, sweep["start"])
    stop = _resolve_frequency(doc, design, sweep["stop"])
    if start is None or stop is None:
        literal = all(isinstance(v, str) and re.match(r"\s*[-+.\d]", v) for v in (sweep["start"], sweep["stop"]))
        if literal or sweep["start"] is None or sweep["stop"] is None:
            report.add("error", "INVALID_SWEEP_RANGE",
                       f"sweep {target}: range {sweep['start']!r}..{sweep['stop']!r} is not a frequency range",
                       text_repairable=True, data={**data, "reason": "unparsable"}, **base)
        else:
            report.add("info", "SWEEP_RANGE_NOT_LITERAL",
                       f"sweep {target}: range {sweep['start']!r}..{sweep['stop']!r} is an expression and was not evaluated",
                       **base)
        return
    if start > stop and stop > 0:
        report.add("error", "INVALID_SWEEP_RANGE", f"sweep {target}: start {start:g} GHz is above stop {stop:g} GHz",
                   text_repairable=True, data={**data, "reason": "reversed", "start_ghz": stop, "stop_ghz": start}, **base)
    elif start <= 0 or stop <= 0 or start == stop:
        report.add("error", "INVALID_SWEEP_RANGE",
                   f"sweep {target}: range {start:g}..{stop:g} GHz is zero-width or non-positive",
                   text_repairable=True, data={**data, "reason": "zero_or_negative"}, **base)
    else:
        problem = None
        if sweep["range_type"] == "LinearCount" and not (isinstance(sweep["count"], int) and sweep["count"] >= 1):
            problem = f"count {sweep['count']!r}"
        if sweep["range_type"] == "LinearStep":
            try:
                if parse_quantity(sweep["step"])[0] <= 0:
                    problem = f"step {sweep['step']!r}"
            except (TypeError, ValueError):
                problem = f"step {sweep['step']!r}" if _resolve_frequency(doc, design, sweep["step"]) is None else None
        if problem:
            report.add("error", "INVALID_SWEEP_RANGE", f"sweep {target}: invalid {problem}", text_repairable=True,
                       data={**data, "reason": "bad_sampling", "start_ghz": start, "stop_ghz": stop}, **base)


def _check_design(report: DiagnosticReport, doc: AedtDocument, design: Block) -> None:
    name = design.get("Name")
    solution = normalize_solution_type(design.get("SolutionType"))
    driven = solution in ("DrivenModal", "DrivenTerminal")
    if solution is None:
        report.add("warning", "UNKNOWN_SOLUTION_TYPE",
                   f"design {name!r}: solution type {design.get('SolutionType')!r} is missing or not recognized",
                   design=name)
    objects = doc.objects(design)
    model_objects = [o for o in objects if o["model"]]
    if not model_objects:
        report.add("error", "MISSING_GEOMETRY", f"design {name!r} has no model geometry objects",
                   design=name, requires_aedt_engine=True)
    elif not any(part.find("Operations") and any(op.child("OperationIdentity") for op in part.find("Operations").blocks())
                 for part in doc._parts(design).blocks("GeometryPart")):
        report.add("info", "NOT_NATIVE_SAVED",
                   f"design {name!r}: geometry carries no kernel identity, so the file was authored as text; "
                   "whether AEDT opens it is unverified", design=name)
    kernel = [o["name"] for o in objects if o["kernel_dependent"]]
    if kernel:
        report.add("info", "KERNEL_GEOMETRY",
                   f"design {name!r}: {len(kernel)} object(s) are built by kernel operations; "
                   "their shape can only be changed through AEDT", design=name, requires_aedt_engine=True,
                   data={"objects": kernel})

    defined = {m["name"].casefold() for m in doc.materials()}
    for material in sorted({o["material"] for o in model_objects if o["material"]}):
        if material.casefold() in defined:
            continue
        standard = standard_material(material)
        users = [o["name"] for o in model_objects if o["material"] == material]
        report.add("error", "UNDEFINED_MATERIAL",
                   f"design {name!r}: material {material!r} used by {users} has no project definition"
                   + ("" if standard else "; it is not a known standard material, so its properties must be supplied"),
                   design=name, target=material, text_repairable=bool(standard),
                   data={"objects": users, "standard": standard[0] if standard else None})

    boundaries = doc.boundaries(design)
    excitations = [b for b in boundaries if b["excitation"]]
    types = {b["type"] for b in boundaries}
    if driven and not excitations:
        report.add("error", "MISSING_EXCITATION", f"design {name!r} is driven but has no port or excitation",
                   design=name, requires_aedt_engine=True)
    if solution != "Eigenmode" and not types & OPEN_BOUNDARY_TYPES:
        airboxes = [o["name"] for o in model_objects if _AIRBOX_NAME.search(str(o["name"]))]
        far_field = design.find("RadField", "FarFieldSetups")
        radiating = bool(airboxes) or bool(far_field and far_field.blocks())
        periodic = bool(types & PERIODIC_BOUNDARY_TYPES)
        guided = bool(excitations) and all(b["type"] == "Wave Port" for b in excitations)
        if radiating and not periodic:
            report.add("error", "MISSING_RADIATION_BOUNDARY",
                       f"design {name!r} has "
                       + (f"air region {airboxes}" if airboxes else "a far-field setup")
                       + " but no Radiation, PML or FE-BI boundary", design=name, requires_aedt_engine=True,
                       data={"airboxes": airboxes})
        elif not periodic and not guided and model_objects:
            report.add("warning", "NO_OPEN_BOUNDARY",
                       f"design {name!r} has no radiation or periodic boundary; HFSS treats the outer surface as "
                       "a perfect conductor, which is wrong for a radiating model", design=name,
                       requires_aedt_engine=True)

    _check_variables(report, doc, design, name)

    setups = doc.setups(design)
    if not setups:
        report.add("error", "MISSING_SETUP", f"design {name!r} has no analysis setup", design=name,
                   text_repairable=driven, requires_aedt_engine=not driven)
    for setup in setups:
        if setup["type"] != "HfssDriven":
            continue
        frequency = _resolve_frequency(doc, design, setup["frequency"])
        literal = isinstance(setup["frequency"], str) and re.match(r"\s*[-+.\d]", setup["frequency"])
        if (frequency is None and (literal or setup["frequency"] is None)) or (frequency is not None and frequency <= 0):
            report.add("error", "INVALID_SETUP_FREQUENCY",
                       f"setup {setup['name']!r}: adaptive frequency {setup['frequency']!r} is not a positive frequency",
                       design=name, target=setup["name"])
        if not setup["sweeps"]:
            report.add("warning", "MISSING_SWEEP", f"setup {setup['name']!r} has no frequency sweep",
                       design=name, target=setup["name"], text_repairable=frequency is not None and frequency > 0,
                       data={"setup": setup["name"], "frequency_ghz": frequency})
        for sweep in setup["sweeps"]:
            _check_sweep(report, doc, design, name, {**setup, "frequency_ghz": frequency}, sweep)


def diagnose_project(source: Union[str, os.PathLike, AedtDocument], *,
                     stl_paths: Iterable[Union[str, os.PathLike]] | None = None) -> DiagnosticReport:
    """Diagnose a project file or parsed document, and optionally the STL files it will import."""
    doc = source if isinstance(source, AedtDocument) else None
    path = Path(source) if doc is None else doc.path
    report = DiagnosticReport(str(path) if path else None)
    if stl_paths:
        _check_stl(report, list(stl_paths))

    if doc is None:
        if not path.is_file():
            report.add("error", "FILE_MISSING", f"{path}: no such file")
            return report
        if path.suffix.casefold() == ".hfss":
            report.add("error", "LEGACY_HFSS_PROJECT",
                       f"{path.name} is a legacy .hfss project; open and save it in AEDT 2025 R2 to convert it to .aedt",
                       requires_aedt_engine=True)
            return report
        data = path.read_bytes()
        if not data.strip():
            report.add("error", "EMPTY_PROJECT", f"{path.name} is empty")
            return report
        if b"\0" in data:
            report.add("error", "CORRUPT_PROJECT", f"{path.name} contains NUL bytes; it is not an ASCII AEDT project")
            return report
        try:
            doc = AedtDocument.load(path)
        except AedtParseError as exc:
            report.add("error", "CORRUPT_PROJECT", f"{path.name}: block structure is broken at {exc}",
                       data={"line": exc.line})
            return report
    if path is not None and Path(str(path) + ".lock").exists():
        report.add("warning", "PROJECT_LOCKED", f"{path.name}.lock exists; the project is open in AEDT or was left locked")

    if doc.project is None:
        empty = not doc.to_text().strip()
        report.add("error", "EMPTY_PROJECT" if empty else "CORRUPT_PROJECT",
                   "document is empty" if empty else "document has no AnsoftProject block")
        return report
    if doc.is_encrypted:
        report.add("info", "ENCRYPTED_PROJECT", "project is encrypted; its content can only be edited by AEDT",
                   requires_aedt_engine=True)
    designs = doc.designs()
    report.summary = {
        "aedt_version": doc.aedt_version,
        "designs": doc.design_names(),
        "materials": [m["name"] for m in doc.materials()],
    }
    if not designs:
        report.add("error", "MISSING_DESIGN", "project has no HFSS design", requires_aedt_engine=True)
    names = doc.design_names()
    for duplicate in sorted({n for n in names if names.count(n) > 1}):
        report.add("error", "DUPLICATE_DESIGN", f"design name {duplicate!r} appears more than once", design=duplicate,
                   requires_aedt_engine=True)
    for design in designs:
        _check_design(report, doc, design)
    return report
