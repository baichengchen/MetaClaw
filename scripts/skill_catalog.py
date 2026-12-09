"""Validate and report the repository-owned Codex solver-skill catalog.

This utility is intentionally standard-library-only and read-only.  It joins
the operational skill procedures under ``skills/`` to their curated catalog
metadata, runtime profile bindings, component registry record, and required
documentation without importing or launching any solver integration.
"""

from __future__ import annotations

import argparse
try:
    from scripts.yaml_data import loads, dumps, YamlError
except ImportError:
    from yaml_data import loads, dumps, YamlError
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence


CATALOG_SCHEMA = "metaclaw.codex-solver-skill-catalog/1.0"
INVENTORY_SCHEMA = "metaclaw.codex-solver-skill-inventory/1.0"
RUNTIME_PROFILE_SCHEMA = "metaclaw.runtime-skill-profile/1.0"
DEFAULT_CATALOG = Path("skills/catalog.yaml")
DEFAULT_REGISTRY = Path("docs/capabilities/registry.yaml")
DEFAULT_RUNTIME_PROFILES = Path("python/simulation/skills")
MAX_TEXT_BYTES = 2 * 1024 * 1024
MAX_SKILLS = 128
MAX_RUNTIME_PROFILES = 512
SKILL_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$")
RUNTIME_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,127}$")
ALLOWED_STATUSES = frozenset(
    {
        "operational",
        "externally_gated",
        "mixed",
        "experimental",
        "draft",
        "reference",
        "generated",
        "legacy",
        "planned",
        "supporting",
    }
)


class SkillCatalogError(RuntimeError):
    """A stable fail-closed catalog error with a machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _reject_duplicate_keys(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SkillCatalogError("duplicate_yaml_key", f"Duplicate YAML key: {key}")
        result[key] = value
    return result


def _read_text(path: Path, *, limit: int = MAX_TEXT_BYTES) -> str:
    try:
        if path.is_symlink():
            raise SkillCatalogError("linked_path", f"Refusing linked input: {path}")
        if not path.is_file():
            raise SkillCatalogError("missing_file", f"Required regular file is missing: {path}")
        size = path.stat().st_size
        if size > limit:
            raise SkillCatalogError(
                "file_too_large", f"Input exceeds {limit} bytes: {path} ({size} bytes)"
            )
        return path.read_text(encoding="utf-8")
    except SkillCatalogError:
        raise
    except (OSError, UnicodeError) as exc:
        raise SkillCatalogError("file_read_failed", f"Cannot read {path}: {exc}") from exc


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        value = loads(_read_text(path))
    except SkillCatalogError:
        raise
    except YamlError as exc:
        raise SkillCatalogError(
            "invalid_yaml", f"Invalid YAML in {path}: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise SkillCatalogError("invalid_document", f"Expected a YAML object: {path}")
    return value


def _require_exact_keys(
    value: dict[str, Any], *, required: set[str], allowed: set[str], context: str
) -> None:
    missing = sorted(required - value.keys())
    unknown = sorted(value.keys() - allowed)
    if missing:
        raise SkillCatalogError("missing_field", f"{context} is missing fields: {missing}")
    if unknown:
        raise SkillCatalogError("unknown_field", f"{context} has unknown fields: {unknown}")


def _string_list(value: Any, *, field: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise SkillCatalogError("invalid_field", f"{field} must be a non-empty array")
    result: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip() or len(item) > 500:
            raise SkillCatalogError(
                "invalid_field", f"{field}[{index}] must be a non-empty bounded string"
            )
        result.append(item.strip())
    if len(set(result)) != len(result):
        raise SkillCatalogError("duplicate_value", f"{field} contains duplicate values")
    return result


def _relative_regular_file(root: Path, relative: str, *, context: str) -> Path:
    candidate = Path(relative)
    if not relative or candidate.is_absolute() or ".." in candidate.parts:
        raise SkillCatalogError("path_escape", f"{context} must be a safe relative path")
    target = root.joinpath(candidate)
    try:
        resolved_root = root.resolve(strict=True)
        resolved_target = target.resolve(strict=True)
    except OSError as exc:
        raise SkillCatalogError("missing_file", f"Required path is unavailable: {target}") from exc
    if not resolved_target.is_relative_to(resolved_root):
        raise SkillCatalogError("path_escape", f"{context} escapes its skill directory")
    _read_text(target)
    return target


def _parse_skill_frontmatter(text: str, *, path: Path) -> dict[str, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise SkillCatalogError("invalid_frontmatter", f"Missing YAML frontmatter in {path}")
    try:
        end = next(index for index in range(1, len(lines)) if lines[index].strip() == "---")
    except StopIteration as exc:
        raise SkillCatalogError("invalid_frontmatter", f"Unclosed YAML frontmatter in {path}") from exc
    values: dict[str, str] = {}
    for line in lines[1:end]:
        if not line.strip():
            continue
        match = re.fullmatch(r"([a-z_][a-z0-9_]*):\s*(.+)", line)
        if match is None:
            raise SkillCatalogError(
                "invalid_frontmatter", f"Unsupported frontmatter line in {path}: {line!r}"
            )
        key, raw = match.groups()
        if key in values:
            raise SkillCatalogError("duplicate_frontmatter_key", f"Duplicate {key!r} in {path}")
        values[key] = raw.strip().strip('"').strip("'")
    if set(values) != {"name", "description"}:
        raise SkillCatalogError(
            "invalid_frontmatter",
            f"{path} frontmatter must contain exactly name and description",
        )
    if not values["description"] or len(values["description"]) > 4096:
        raise SkillCatalogError("invalid_frontmatter", f"Invalid description in {path}")
    return values


def _parse_agent_interface(text: str, *, path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for key in ("display_name", "short_description", "default_prompt"):
        matches = re.findall(rf"^\s{{2}}{key}:\s*([\"'])(.*?)\1\s*$", text, re.MULTILINE)
        if len(matches) != 1 or not matches[0][1].strip():
            raise SkillCatalogError(
                "invalid_agent_manifest", f"Expected one quoted interface.{key} in {path}"
            )
        values[key] = matches[0][1]
    if not re.search(r"^interface:\s*$", text, re.MULTILINE):
        raise SkillCatalogError("invalid_agent_manifest", f"Missing interface mapping in {path}")
    return values


def _validate_matrix(text: str, *, path: Path) -> int:
    if not re.search(r"^#\s+.+Capability Matrix\s*$", text, re.MULTILINE | re.IGNORECASE):
        raise SkillCatalogError("invalid_capability_matrix", f"Missing capability-matrix title: {path}")
    rows = [line for line in text.splitlines() if line.strip().startswith("|")]
    if len(rows) < 4 or "capability" not in rows[0].casefold():
        raise SkillCatalogError(
            "invalid_capability_matrix", f"Capability matrix needs a header and data rows: {path}"
        )
    return len(rows) - 2


def _discover_skill_ids(skills_root: Path) -> list[str]:
    if skills_root.is_symlink() or not skills_root.is_dir():
        raise SkillCatalogError("missing_directory", f"Skills root is unavailable: {skills_root}")
    result: list[str] = []
    for child in sorted(skills_root.iterdir(), key=lambda item: item.name.casefold()):
        if child.is_symlink():
            raise SkillCatalogError("linked_path", f"Refusing linked skill path: {child}")
        if child.is_dir() and (child / "SKILL.md").is_file():
            result.append(child.name)
    if len(result) > MAX_SKILLS:
        raise SkillCatalogError("skill_limit_exceeded", f"More than {MAX_SKILLS} skills found")
    return result


def _runtime_profiles(root: Path) -> dict[str, dict[str, Any]]:
    if root.is_symlink() or not root.is_dir():
        raise SkillCatalogError("missing_directory", f"Runtime profile root is unavailable: {root}")
    paths = sorted(root.glob("*.yaml"), key=lambda item: item.name.casefold())
    if len(paths) > MAX_RUNTIME_PROFILES:
        raise SkillCatalogError(
            "runtime_profile_limit_exceeded",
            f"More than {MAX_RUNTIME_PROFILES} runtime profiles found",
        )
    profiles: dict[str, dict[str, Any]] = {}
    for path in paths:
        value = _read_yaml(path)
        key = value.get("key")
        if not isinstance(key, str) or RUNTIME_KEY_RE.fullmatch(key) is None:
            raise SkillCatalogError("invalid_runtime_profile", f"Invalid runtime key in {path}")
        if key != path.stem:
            raise SkillCatalogError(
                "runtime_filename_mismatch", f"Runtime key {key!r} does not match {path.name}"
            )
        if key in profiles:
            raise SkillCatalogError("duplicate_runtime_key", f"Duplicate runtime profile key: {key}")
        if value.get("catalog_schema_version") != RUNTIME_PROFILE_SCHEMA:
            raise SkillCatalogError(
                "runtime_schema_mismatch", f"Runtime profile {key} has an unsupported schema"
            )
        engine = value.get("engine")
        if not isinstance(engine, str) or not engine:
            raise SkillCatalogError("invalid_runtime_profile", f"Runtime profile {key} has no engine")
        profiles[key] = {
            "key": key,
            "path": f"python/simulation/skills/{path.name}",
            "engine": engine,
            "implemented": value.get("implemented") is True,
            "ui_enabled": value.get("ui_enabled") is True,
            "status": value.get("status"),
            "maturity": value.get("maturity"),
        }
    return profiles


def _component_record(registry: dict[str, Any], component_id: str) -> dict[str, Any]:
    components = registry.get("components")
    if not isinstance(components, list):
        raise SkillCatalogError("invalid_registry", "Component registry has no components array")
    matches = [item for item in components if isinstance(item, dict) and item.get("id") == component_id]
    if len(matches) != 1:
        raise SkillCatalogError(
            "component_registry_mismatch",
            f"Expected exactly one component registry record for {component_id!r}",
        )
    record = matches[0]
    if record.get("path") != "skills" or record.get("status") not in ALLOWED_STATUSES:
        raise SkillCatalogError(
            "component_registry_mismatch", f"Invalid component registry record for {component_id!r}"
        )
    return record


def build_inventory(repository: Path | str) -> dict[str, Any]:
    """Validate all bindings and return a deterministic, repository-relative inventory."""

    repo = Path(repository).resolve()
    if repo.is_symlink() or not repo.is_dir():
        raise SkillCatalogError("missing_directory", f"Repository root is unavailable: {repo}")
    skills_root = repo / "skills"
    component_agents = _relative_regular_file(
        skills_root, "AGENTS.md", context="skills component instructions"
    )
    component_readme = _relative_regular_file(
        skills_root, "README.md", context="skills component README"
    )
    catalog = _read_yaml(repo / DEFAULT_CATALOG)
    _require_exact_keys(
        catalog,
        required={"schema", "component_registry_id", "skills"},
        allowed={"schema", "component_registry_id", "skills"},
        context="skill catalog",
    )
    if catalog["schema"] != CATALOG_SCHEMA:
        raise SkillCatalogError("catalog_schema_mismatch", "Unsupported skill catalog schema")
    component_id = catalog["component_registry_id"]
    if not isinstance(component_id, str) or not component_id:
        raise SkillCatalogError("invalid_field", "component_registry_id must be a string")
    registry_record = _component_record(_read_yaml(repo / DEFAULT_REGISTRY), component_id)
    runtime_profiles = _runtime_profiles(repo / DEFAULT_RUNTIME_PROFILES)

    records = catalog["skills"]
    if not isinstance(records, list) or not records or len(records) > MAX_SKILLS:
        raise SkillCatalogError("invalid_field", "skills must be a non-empty bounded array")
    discovered = _discover_skill_ids(skills_root)
    inventory: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_runtime_bindings: dict[str, str] = {}
    required = {
        "id",
        "status",
        "capability_matrix",
        "runtime_profiles",
        "current_capabilities",
        "future",
        "needs_work",
    }
    for index, raw_record in enumerate(records):
        if not isinstance(raw_record, dict):
            raise SkillCatalogError("invalid_record", f"skills[{index}] must be an object")
        _require_exact_keys(
            raw_record, required=required, allowed=required, context=f"skills[{index}]"
        )
        skill_id = raw_record["id"]
        if not isinstance(skill_id, str) or SKILL_ID_RE.fullmatch(skill_id) is None:
            raise SkillCatalogError("invalid_skill_id", f"Invalid skill id: {skill_id!r}")
        if skill_id in seen_ids:
            raise SkillCatalogError("duplicate_skill_id", f"Duplicate skill id: {skill_id}")
        seen_ids.add(skill_id)
        status = raw_record["status"]
        if status not in ALLOWED_STATUSES:
            raise SkillCatalogError("invalid_status", f"Invalid status for {skill_id}: {status!r}")

        skill_root = skills_root / skill_id
        skill_path = _relative_regular_file(skill_root, "SKILL.md", context=f"{skill_id}.SKILL")
        skill_text = _read_text(skill_path)
        frontmatter = _parse_skill_frontmatter(skill_text, path=skill_path)
        if frontmatter["name"] != skill_id:
            raise SkillCatalogError(
                "skill_name_mismatch", f"{skill_path} name does not match its directory"
            )
        agent_path = _relative_regular_file(
            skill_root, "agents/openai.yaml", context=f"{skill_id}.agent_manifest"
        )
        interface = _parse_agent_interface(_read_text(agent_path), path=agent_path)
        matrix_relative = raw_record["capability_matrix"]
        if not isinstance(matrix_relative, str):
            raise SkillCatalogError(
                "invalid_field", f"{skill_id}.capability_matrix must be a string"
            )
        matrix_path = _relative_regular_file(
            skill_root, matrix_relative, context=f"{skill_id}.capability_matrix"
        )
        matrix_rows = _validate_matrix(_read_text(matrix_path), path=matrix_path)
        if matrix_relative not in skill_text:
            raise SkillCatalogError(
                "undocumented_capability_matrix",
                f"{skill_path} does not link its capability matrix",
            )

        bindings = raw_record["runtime_profiles"]
        # General operational skills can deliberately have no solver runtime
        # binding. The field remains required; every supplied binding retains
        # the same schema, resolution and uniqueness checks below.
        if not isinstance(bindings, list):
            raise SkillCatalogError(
                "invalid_field", f"{skill_id}.runtime_profiles must be an array (explicit [] is allowed)"
            )
        expanded_bindings: list[dict[str, Any]] = []
        for binding_index, binding in enumerate(bindings):
            if not isinstance(binding, dict):
                raise SkillCatalogError(
                    "invalid_binding", f"{skill_id}.runtime_profiles[{binding_index}] must be an object"
                )
            _require_exact_keys(
                binding,
                required={"key", "relationship"},
                allowed={"key", "relationship"},
                context=f"{skill_id}.runtime_profiles[{binding_index}]",
            )
            key = binding["key"]
            relationship = binding["relationship"]
            if not isinstance(key, str) or RUNTIME_KEY_RE.fullmatch(key) is None:
                raise SkillCatalogError("invalid_binding", f"Invalid runtime binding key: {key!r}")
            if not isinstance(relationship, str) or not relationship.strip():
                raise SkillCatalogError(
                    "invalid_binding", f"Runtime binding {key!r} needs a relationship"
                )
            if key in seen_runtime_bindings:
                raise SkillCatalogError(
                    "duplicate_runtime_binding",
                    f"Runtime profile {key!r} is bound by both {seen_runtime_bindings[key]} and {skill_id}",
                )
            seen_runtime_bindings[key] = skill_id
            if key not in runtime_profiles:
                raise SkillCatalogError(
                    "missing_runtime_profile", f"Bound runtime profile does not exist: {key}"
                )
            expanded_bindings.append(
                {**runtime_profiles[key], "relationship": relationship.strip()}
            )

        inventory.append(
            {
                "id": skill_id,
                "status": status,
                "description": frontmatter["description"],
                "interface": interface,
                "documentation": {
                    "instruction": f"skills/{skill_id}/SKILL.md",
                    "agent_manifest": f"skills/{skill_id}/agents/openai.yaml",
                    "capability_matrix": f"skills/{skill_id}/{matrix_relative}",
                    "capability_rows": matrix_rows,
                },
                "runtime_profiles": sorted(expanded_bindings, key=lambda item: item["key"]),
                "current_capabilities": _string_list(
                    raw_record["current_capabilities"], field=f"{skill_id}.current_capabilities"
                ),
                "future": _string_list(raw_record["future"], field=f"{skill_id}.future"),
                "needs_work": _string_list(
                    raw_record["needs_work"], field=f"{skill_id}.needs_work"
                ),
            }
        )

    catalog_ids = sorted(seen_ids)
    if catalog_ids != discovered:
        missing = sorted(set(discovered) - seen_ids)
        stale = sorted(seen_ids - set(discovered))
        raise SkillCatalogError(
            "skill_coverage_mismatch",
            f"Catalog does not exactly cover skill directories: missing={missing}, stale={stale}",
        )
    inventory.sort(key=lambda item: item["id"])
    return {
        "schema": INVENTORY_SCHEMA,
        "ok": True,
        "component": {
            "id": component_id,
            "status": registry_record["status"],
            "documentation": {
                "instructions": component_agents.relative_to(repo).as_posix(),
                "readme": component_readme.relative_to(repo).as_posix(),
                "catalog": DEFAULT_CATALOG.as_posix(),
            },
            "current_capabilities": registry_record.get("current_capabilities", []),
            "future": registry_record.get("future", []),
            "needs_work": registry_record.get("needs_work", []),
        },
        "counts": {
            "skills": len(inventory),
            "runtime_profile_bindings": len(seen_runtime_bindings),
            "capability_rows": sum(item["documentation"]["capability_rows"] for item in inventory),
        },
        "skills": inventory,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render the validated inventory as a compact deterministic Markdown index."""

    lines = [
        "# Codex solver-skill inventory",
        "",
        "| Skill | Status | Runtime profiles | Matrix rows |",
        "|---|---|---|---:|",
    ]
    for skill in report["skills"]:
        bindings = ", ".join(binding["key"] for binding in skill["runtime_profiles"])
        lines.append(
            f"| `{skill['id']}` | `{skill['status']}` | {bindings} | "
            f"{skill['documentation']['capability_rows']} |"
        )
    lines.extend(
        [
            "",
            f"Validated {report['counts']['skills']} skills and "
            f"{report['counts']['runtime_profile_bindings']} unique runtime-profile bindings.",
        ]
    )
    return "\n".join(lines) + "\n"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and inventory repository-owned Codex solver skills without launching tools."
    )
    parser.add_argument(
        "--repository",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root (defaults to the parent of scripts/).",
    )
    parser.add_argument("--format", choices=("yaml", "markdown"), default="yaml")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print only a compact YAML validation summary.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = build_inventory(args.repository)
    except SkillCatalogError as exc:
        print(
            dumps(
                {
                    "schema": INVENTORY_SCHEMA,
                    "ok": False,
                    "error": {"code": exc.code, "message": str(exc)},
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2
    if args.check:
        print(
            dumps(
                {"schema": INVENTORY_SCHEMA, "ok": True, "counts": report["counts"]},
                sort_keys=True,
            )
        )
    elif args.format == "markdown":
        print(render_markdown(report), end="")
    else:
        print(dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
