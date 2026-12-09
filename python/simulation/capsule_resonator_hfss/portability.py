"""Static portability inventory and reviewed builder selection for capsule HFSS.

The component contains historical experimental scripts with mixed launch,
overwrite, and path behavior.  This module parses their source without
importing it, inventories every Python file, reports portability blockers, and
refuses builder selection unless a reviewed contract is both create-only and
registered through the canonical HFSS support path.

No function in this module imports PyAEDT, queries AEDT or a license service,
opens a project, or executes a component entrypoint.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import hashlib
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))

from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence, TextIO


INVENTORY_SCHEMA = "metaclaw.capsule-hfss-static-inventory/2.0"
AUDIT_SCHEMA = "metaclaw.capsule-hfss-portability-audit/2.0"
BUILDER_CONTRACT_SCHEMA = "metaclaw.capsule-hfss-builder-selection/2.0"
CHECK_SCHEMA = "metaclaw.capsule-hfss-portability-check/2.0"

_MAX_SOURCE_BYTES = 2 * 1024 * 1024
_WINDOWS_ABSOLUTE_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])[A-Z]:[\\/]")
_DEVELOPER_ABSOLUTE_RE = re.compile(
    r"(?i)(?:[A-Z]:[\\/]Users[\\/]|/(?:Users|home)/)"
)
_ID_RE = re.compile(r"(?=.{1,64}\Z)[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*$")


class PortabilityError(ValueError):
    """Base error for static inventory and builder-contract failures."""


class BuilderSelectionRefused(PortabilityError):
    """Raised with a structured report when no builder may be selected."""

    def __init__(self, report: Mapping[str, Any]):
        self.report = dict(report)
        reasons = ", ".join(str(item) for item in report.get("refusal_reasons", ()))
        super().__init__(f"builder selection refused: {reasons or 'unspecified policy failure'}")


@dataclass(frozen=True, slots=True)
class BuilderParameter:
    name: str
    value_type: str
    required_by_contract: bool
    cli_option: str


@dataclass(frozen=True, slots=True)
class ReviewedBuilder:
    id: str
    script: str
    callable: str
    parameters: tuple[BuilderParameter, ...]
    review_state: str
    create_only: bool
    hfss_support_state: str
    output_policy: str
    claim_limit: str

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["parameters"] = list(value["parameters"])
        return value


# The existing builder remains a reviewed candidate, not an accepted route.
# Updating these gates requires the HFSS skill's complete extend-support work:
# direct lowering, preflight refusal, semantic verification, and no-launch tests.
_REVIEWED_BUILDERS: tuple[ReviewedBuilder, ...] = (
    ReviewedBuilder(
        id="capsule_four_designs",
        script="build_aedt.py",
        callable="build_project",
        parameters=(
            BuilderParameter("output", "path", True, "--output"),
            BuilderParameter("tags", "string_list", False, "--tags"),
            BuilderParameter("fill_epsr", "finite_float", False, "--fill-epsr"),
            BuilderParameter("fill_tand", "finite_float", False, "--fill-tand"),
            BuilderParameter("shell_epsr", "finite_float", False, "--shell-epsr"),
            BuilderParameter("shell_tand", "finite_float", False, "--shell-tand"),
        ),
        review_state="blocked",
        create_only=False,
        hfss_support_state="not_registered",
        output_policy="caller_path_required_create_new_only",
        claim_limit=(
            "Static review only; this legacy direct builder is not a supported "
            "SimIR lowering or native execution route."
        ),
    ),
)


def _canonical_bytes(value: object) -> bytes:
    return data_protocol.canonical_bytes(value)


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _component_dir() -> Path:
    return Path(__file__).resolve().parent


def _read_source(path: Path, root: Path) -> tuple[bytes, ast.Module]:
    component = root.resolve()
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise PortabilityError(f"cannot stat source {path.name}: {exc}") from exc
    if path.is_symlink() or not path.is_file():
        raise PortabilityError(
            f"source must be a regular non-symbolic-link file: {path.name}"
        )
    resolved = path.resolve()
    if resolved.parent != component:
        raise PortabilityError(f"source escapes component directory: {path}")
    if metadata.st_size > _MAX_SOURCE_BYTES:
        raise PortabilityError(
            f"source exceeds {_MAX_SOURCE_BYTES} bytes: {resolved.name}"
        )
    try:
        source = resolved.read_bytes()
    except OSError as exc:
        raise PortabilityError(f"cannot read source {resolved.name}: {exc}") from exc
    if len(source) != metadata.st_size:
        raise PortabilityError(f"source changed while being read: {resolved.name}")
    try:
        tree = ast.parse(source.decode("utf-8"), filename=str(resolved))
    except (UnicodeError, SyntaxError) as exc:
        raise PortabilityError(f"cannot parse source {resolved.name}: {exc}") from exc
    return source, tree


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _declared_cli_options(tree: ast.Module) -> set[str]:
    options: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not _call_name(node.func).endswith(
            ".add_argument"
        ):
            continue
        for argument in node.args:
            if (
                isinstance(argument, ast.Constant)
                and isinstance(argument.value, str)
                and argument.value.startswith("--")
            ):
                options.add(argument.value)
    return options


def _is_main_guard(node: ast.If) -> bool:
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    values = (test.left, test.comparators[0])
    return any(isinstance(value, ast.Name) and value.id == "__name__" for value in values) and any(
        isinstance(value, ast.Constant) and value.value == "__main__" for value in values
    )


def _docstring_node_ids(tree: ast.Module) -> set[int]:
    result: set[int] = set()
    for parent in ast.walk(tree):
        if not isinstance(parent, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if (
            parent.body
            and isinstance(parent.body[0], ast.Expr)
            and isinstance(parent.body[0].value, ast.Constant)
            and isinstance(parent.body[0].value.value, str)
        ):
            result.add(id(parent.body[0].value))
    return result


def _category(filename: str) -> str:
    stem = Path(filename).stem
    if stem in {"__init__", "portability"}:
        return "component_infrastructure"
    if stem == "geometry":
        return "geometry_library"
    if stem.startswith("export_"):
        return "fabrication_export"
    if stem.startswith("aedt_native_") or stem == "spec_gap_native":
        return "native_aedt_script"
    if stem.startswith("solve") or stem.endswith("native_driver"):
        return "solver_driver"
    if (
        stem.startswith("score_")
        or stem.startswith("optimize_")
        or stem.endswith("_gate")
        or stem.endswith("_figures")
    ):
        return "analysis_or_scoring"
    return "experimental_builder"


def _analyze_file(path: Path, root: Path) -> dict[str, Any]:
    source, tree = _read_source(path, root)
    docstring_nodes = _docstring_node_ids(tree)
    public_symbols: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
            public_symbols.append(
                {
                    "name": node.name,
                    "kind": "class" if isinstance(node, ast.ClassDef) else "function",
                    "line": node.lineno,
                }
            )
    public_symbols.sort(key=lambda item: (item["line"], item["name"]))

    findings: list[dict[str, Any]] = []
    imports_pyaedt = False
    imports_script_env = False
    subprocess_execution = False
    destructive_filesystem = False
    overwrite_enabled = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports_pyaedt = imports_pyaedt or alias.name.startswith("ansys.aedt")
                imports_script_env = imports_script_env or alias.name == "ScriptEnv"
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imports_pyaedt = imports_pyaedt or module.startswith("ansys.aedt")
            imports_script_env = imports_script_env or module == "ScriptEnv"
        elif isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name in {"sys.path.append", "sys.path.insert", "sys.path.extend"}:
                findings.append(
                    {
                        "code": "sys_path_mutation",
                        "line": node.lineno,
                        "scope": "executable",
                        "blocking": True,
                    }
                )
            if name in {
                "subprocess.run",
                "subprocess.Popen",
                "subprocess.call",
                "subprocess.check_call",
                "subprocess.check_output",
            }:
                subprocess_execution = True
            if name in {"shutil.rmtree", "os.remove", "os.unlink"} or name.endswith(".unlink"):
                destructive_filesystem = True
            if any(
                keyword.arg == "overwrite"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is True
                for keyword in node.keywords
            ):
                overwrite_enabled = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            if not _WINDOWS_ABSOLUTE_RE.search(value) and not _DEVELOPER_ABSOLUTE_RE.search(value):
                continue
            scope = "documentation" if id(node) in docstring_nodes else "executable"
            developer_specific = bool(_DEVELOPER_ABSOLUTE_RE.search(value))
            findings.append(
                {
                    "code": (
                        "developer_absolute_path"
                        if developer_specific
                        else "system_absolute_path"
                    ),
                    "line": node.lineno,
                    "scope": scope,
                    "blocking": scope == "executable",
                    "literal_sha256": _sha256(value.encode("utf-8")),
                }
            )

    findings.sort(key=lambda item: (item["line"], item["code"], item["scope"]))
    blocking_findings = [finding for finding in findings if finding["blocking"]]
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": len(source),
        "sha256": _sha256(source),
        "category": _category(path.name),
        "public_symbols": public_symbols,
        "has_main": any(item["name"] == "main" and item["kind"] == "function" for item in public_symbols),
        "has_main_guard": any(isinstance(node, ast.If) and _is_main_guard(node) for node in tree.body),
        "static_signals": {
            "imports_pyaedt": imports_pyaedt,
            "imports_script_env": imports_script_env,
            "subprocess_execution": subprocess_execution,
            "destructive_filesystem": destructive_filesystem,
            "overwrite_enabled": overwrite_enabled,
        },
        "portability": {
            "status": "blocked" if blocking_findings else "pass",
            "findings": findings,
        },
    }


def inventory_payload(*, component_dir: str | Path | None = None) -> dict[str, Any]:
    """Return a complete hash-bound static inventory of direct Python sources."""

    supplied_root = Path(component_dir) if component_dir is not None else _component_dir()
    try:
        supplied_root.lstat()
    except OSError as exc:
        raise PortabilityError(f"cannot stat component directory: {exc}") from exc
    if supplied_root.is_symlink() or not supplied_root.is_dir():
        raise PortabilityError("component directory must be a regular non-symbolic-link directory")
    root = supplied_root.resolve()
    paths = sorted(root.glob("*.py"), key=lambda item: item.name)
    scripts = [_analyze_file(path, root) for path in paths]
    core = {
        "schema": INVENTORY_SCHEMA,
        "component": "capsule_resonator_hfss",
        "script_count": len(scripts),
        "scripts": scripts,
        "execution_performed": False,
        "evidence_notice": (
            "Static source inventory is not HFSS support, native execution, "
            "convergence, or scientific result evidence."
        ),
    }
    return {**core, "inventory_sha256": _sha256(_canonical_bytes(core))}


def portability_audit(*, component_dir: str | Path | None = None) -> dict[str, Any]:
    """Return a fail-closed portability audit without importing any script."""

    inventory = inventory_payload(component_dir=component_dir)
    blocked = [
        script for script in inventory["scripts"] if script["portability"]["status"] == "blocked"
    ]
    finding_counts: dict[str, int] = {}
    for script in inventory["scripts"]:
        for finding in script["portability"]["findings"]:
            finding_counts[finding["code"]] = finding_counts.get(finding["code"], 0) + 1
    return {
        "schema": AUDIT_SCHEMA,
        "status": "blocked" if blocked else "pass",
        "script_count": inventory["script_count"],
        "blocked_script_count": len(blocked),
        "blocked_scripts": [script["path"] for script in blocked],
        "finding_counts": dict(sorted(finding_counts.items())),
        "inventory_sha256": inventory["inventory_sha256"],
        "execution_performed": False,
    }


def _script_by_name(inventory: Mapping[str, Any], filename: str) -> Mapping[str, Any]:
    for script in inventory["scripts"]:
        if script["path"] == filename:
            return script
    raise PortabilityError(f"reviewed builder script is missing: {filename}")


def _builder_review(
    builder: ReviewedBuilder,
    *,
    inventory: Mapping[str, Any],
    component_dir: Path,
) -> dict[str, Any]:
    script = _script_by_name(inventory, builder.script)
    symbols = {item["name"] for item in script["public_symbols"]}
    refusal_reasons: list[str] = []
    if builder.callable not in symbols:
        refusal_reasons.append("reviewed_callable_missing")
    source_path = component_dir / builder.script
    source_bytes, tree = _read_source(source_path, component_dir)
    if (
        len(source_bytes) != script["bytes"]
        or _sha256(source_bytes) != script["sha256"]
    ):
        raise PortabilityError(
            f"reviewed builder source changed during review: {builder.script}"
        )
    declared_options = _declared_cli_options(tree)
    for parameter in builder.parameters:
        if parameter.cli_option not in declared_options:
            refusal_reasons.append(f"reviewed_parameter_missing:{parameter.name}")
    if builder.review_state != "accepted":
        refusal_reasons.append("review_state_not_accepted")
    if not builder.create_only:
        refusal_reasons.append("not_create_only")
    if builder.hfss_support_state != "registered":
        refusal_reasons.append("hfss_support_not_registered")
    blocking_codes = sorted(
        {
            finding["code"]
            for finding in script["portability"]["findings"]
            if finding["blocking"]
        }
    )
    refusal_reasons.extend(f"portability:{code}" for code in blocking_codes)
    signals = script["static_signals"]
    if signals["destructive_filesystem"] or signals["overwrite_enabled"]:
        refusal_reasons.append("destructive_or_overwrite_signal")
    refusal_reasons = sorted(set(refusal_reasons))
    return {
        **builder.to_dict(),
        "accepted": not refusal_reasons,
        "refusal_reasons": refusal_reasons,
        "source": {
            "path": script["path"],
            "bytes": script["bytes"],
            "sha256": script["sha256"],
        },
        "implementation_cli_options": sorted(declared_options),
    }


def builder_selection_contract(
    *, component_dir: str | Path | None = None
) -> dict[str, Any]:
    """Return reviewed candidates and deterministic refusal reasons."""

    supplied_root = Path(component_dir) if component_dir is not None else _component_dir()
    inventory = inventory_payload(component_dir=supplied_root)
    root = supplied_root.resolve()
    reviews = [
        _builder_review(builder, inventory=inventory, component_dir=root)
        for builder in _REVIEWED_BUILDERS
    ]
    return {
        "schema": BUILDER_CONTRACT_SCHEMA,
        "builder_count": len(reviews),
        "accepted_builder_count": sum(review["accepted"] for review in reviews),
        "builders": reviews,
        "inventory_sha256": inventory["inventory_sha256"],
        "execution_performed": False,
        "support_boundary": (
            "No direct capsule lowering is registered. Selection requires the HFSS "
            "extend-support contract before any native capability claim."
        ),
    }


def select_reviewed_builder(
    builder_id: str, *, component_dir: str | Path | None = None
) -> dict[str, Any]:
    """Select an accepted builder or raise a structured fail-closed refusal."""

    if not _ID_RE.fullmatch(builder_id):
        raise PortabilityError("builder id must be a bounded lowercase identifier")
    contract = builder_selection_contract(component_dir=component_dir)
    for review in contract["builders"]:
        if review["id"] != builder_id:
            continue
        if not review["accepted"]:
            raise BuilderSelectionRefused(
                {
                    "schema": BUILDER_CONTRACT_SCHEMA,
                    "builder_id": builder_id,
                    "accepted": False,
                    "refusal_reasons": review["refusal_reasons"],
                    "execution_performed": False,
                }
            )
        return review
    raise PortabilityError(f"unknown reviewed builder: {builder_id!r}")


def validate_portability_contract(
    *, component_dir: str | Path | None = None
) -> dict[str, Any]:
    """Validate inventory completeness and reviewed contract consistency."""

    root = Path(component_dir) if component_dir is not None else _component_dir()
    inventory = inventory_payload(component_dir=root)
    expected = sorted(path.name for path in root.glob("*.py"))
    actual = sorted(script["path"] for script in inventory["scripts"])
    errors: list[str] = []
    if actual != expected:
        errors.append("static inventory does not cover every direct Python source")
    builder_ids = [builder.id for builder in _REVIEWED_BUILDERS]
    if builder_ids != sorted(builder_ids) or len(builder_ids) != len(set(builder_ids)):
        errors.append("reviewed builder ids must be unique and sorted")
    try:
        contract = builder_selection_contract(component_dir=root)
    except PortabilityError as exc:
        errors.append(str(exc))
        contract = {"accepted_builder_count": 0}
    if contract["accepted_builder_count"]:
        errors.append(
            "an accepted direct builder is forbidden until HFSS extend-support evidence exists"
        )
    if errors:
        raise PortabilityError("; ".join(errors))
    return {
        "schema": CHECK_SCHEMA,
        "valid": True,
        "script_count": inventory["script_count"],
        "reviewed_builder_count": len(_REVIEWED_BUILDERS),
        "accepted_builder_count": 0,
        "native_support_claimed": False,
        "validation_mode": "static_ast_no_import_no_launch",
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--inventory", action="store_true")
    action.add_argument("--audit", action="store_true")
    action.add_argument("--builders", action="store_true")
    action.add_argument("--select-builder", metavar="ID")
    action.add_argument("--check", action="store_true")
    return parser


def _emit(value: object, *, stream: TextIO | None = None) -> None:
    print(
        data_protocol.document(value),
        end="",
        file=sys.stdout if stream is None else stream,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.inventory:
            _emit(inventory_payload())
            return 0
        if args.audit:
            audit = portability_audit()
            _emit(audit)
            return 0 if audit["status"] == "pass" else 1
        if args.builders:
            _emit(builder_selection_contract())
            return 0
        if args.select_builder:
            _emit(select_reviewed_builder(args.select_builder))
            return 0
        _emit(validate_portability_contract())
        return 0
    except BuilderSelectionRefused as exc:
        _emit(exc.report, stream=sys.stderr)
        return 3
    except PortabilityError as exc:
        _emit({"schema": CHECK_SCHEMA, "valid": False, "error": str(exc)}, stream=sys.stderr)
        return 2


__all__ = [
    "AUDIT_SCHEMA",
    "BUILDER_CONTRACT_SCHEMA",
    "CHECK_SCHEMA",
    "INVENTORY_SCHEMA",
    "BuilderParameter",
    "BuilderSelectionRefused",
    "PortabilityError",
    "ReviewedBuilder",
    "builder_selection_contract",
    "inventory_payload",
    "main",
    "portability_audit",
    "select_reviewed_builder",
    "validate_portability_contract",
]


if __name__ == "__main__":
    raise SystemExit(main())
