#!/usr/bin/env python3
"""MetaClaw / metahz.ai system model: import, validate, navigate, render, reorganize.

Standard-library only (plus the repository's dependency-free YAML codec through
``scripts/yaml_data.py``). It never imports runtime or solver modules, never
launches a solver, and never hashes files: source identity is git HEAD plus the
dirty working tree plus (size, modification time) pairs.

Authoritative inputs stay where they are (component registry, engine ids,
adapter catalog, runtime skill profiles, route contracts, runtime release
features, roadmap issue register, UI workflow audit, Studio source literals).
``docs/system-model/model/*.yaml`` adds only organization and traceability:
taxonomy placement, overlay nodes, typed relationships, workflow paths, problems,
issue mappings, evidence bindings and migration aliases.

Commands: inventory, validate, show, trace, impact, context, render, check,
reorganize, checkpoint.  See docs/system-model/README.md.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import io
import json
import os
import posixpath
import re
import subprocess
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Iterable

try:
    from scripts.yaml_data import YamlError, dumps, loads
except ImportError:  # direct execution from any working directory
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from yaml_data import YamlError, dumps, loads  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "docs" / "system-model"
SCHEMA_PATH = MODEL_DIR / "schema.yaml"
SOURCES_PATH = MODEL_DIR / "sources.yaml"
OVERLAY_DIR = MODEL_DIR / "model"
GENERATED_DIR = MODEL_DIR / "generated"
MIGRATIONS_DIR = MODEL_DIR / "migrations"
CHECKPOINT_PATH = MODEL_DIR / "checkpoints" / "CHECKPOINT.yaml"
DEBT_PATH = MODEL_DIR / "debt.yaml"
SCHEMA_ID = "metaclaw.system-model-schema/1"
SOURCES_ID = "metaclaw.system-model-sources/1"
OVERLAY_ID = "metaclaw.system-model-overlay/1"
MIGRATION_ID = "metaclaw.system-model-migration/1"
NODE_ID = re.compile(r"^[a-z_]+:[A-Za-z0-9][A-Za-z0-9_./+-]*$")
ANY = "any"
MAX_LIST = 40
MAX_TEXT = 240
ACCEPTED_MAPPING_BASES = ("verified", "owner_column")
OWNER_GROUP = re.compile(r"\(([^()]*)\)")
# Registry kinds whose meaning maps one-to-one onto a model subkind; anything else stays unset.
REGISTRY_KIND_SUBKINDS = {
    "solver": "solver", "application": "application", "adapter": "adapter", "generated": "generated",
    "research": "research", "research_project": "research", "research_compatibility": "research",
    "production_research": "research", "automation": "tooling", "planning": "tooling",
    "evidence_ingestion": "tooling", "evidence_admission": "tooling", "compatibility": "library",
    "solver_support": "library", "solver_runtime": "worker", "configuration": "preset_family",
}
MODEL_SOURCE_PREFIXES = ("docs/system-model/",)


class ModelError(ValueError):
    """Raised when model inputs are malformed or a write must be refused."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_yaml(path: Path) -> Any:
    try:
        return loads(read_text(path))
    except (OSError, YamlError) as error:
        raise ModelError(f"cannot read YAML {rel(path)}: {error}") from error


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def excerpt(value: Any, limit: int = MAX_TEXT) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def bounded(items: Iterable[Any], limit: int = MAX_LIST) -> list[Any]:
    result = list(items)
    if len(result) > limit:
        return result[:limit] + [f"… {len(result) - limit} more (truncated)"]
    return result


def identity(path: Path) -> dict[str, Any]:
    """Hash-free identity of a file: size and modification time."""
    try:
        stat = path.stat()
    except OSError:
        return {"path": rel(path), "missing": True}
    return {
        "path": rel(path),
        "bytes": stat.st_size,
        "modified": _dt.datetime.fromtimestamp(stat.st_mtime, _dt.timezone.utc).isoformat(timespec="milliseconds"),
    }


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")


def git_binding() -> dict[str, Any]:
    binding: dict[str, Any] = {"head": None, "branch": None, "dirty_entries": None}
    try:
        binding["head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        binding["branch"] = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
        lines = [line for line in status.splitlines() if line.strip()]
        binding["dirty_entries"] = len(lines)
        binding["dirty_paths"] = [line[3:].strip() for line in lines]
        binding["dirty_lines"] = lines
    except (OSError, subprocess.CalledProcessError):
        binding["error"] = "git unavailable"
    return binding


def atomic_write(path: Path, text: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    if isinstance(text, bytes):
        temp.write_bytes(text)
    else:
        temp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temp, path)


# ---------------------------------------------------------------------------
# Schema and sources
# ---------------------------------------------------------------------------

class Schema:
    def __init__(self, data: dict[str, Any]):
        if not isinstance(data, dict) or data.get("schema") != SCHEMA_ID:
            raise ModelError(f"schema.yaml must declare schema: {SCHEMA_ID}")
        self.data = data
        self.kinds: dict[str, dict[str, Any]] = data["node_kinds"]
        self.relations: dict[str, dict[str, Any]] = data["relation_types"]
        self.vocab: dict[str, list[str]] = data["vocabularies"]

    def organizational(self, kind: str) -> bool:
        return bool(self.kinds.get(kind, {}).get("organizational"))

    def root_kind(self, kind: str) -> bool:
        return bool(self.kinds.get(kind, {}).get("roots"))

    def subkinds(self, kind: str) -> list[str]:
        return list(self.kinds.get(kind, {}).get("subkinds") or [])

    def status_vocabulary(self, kind: str) -> list[str] | None:
        name = self.kinds.get(kind, {}).get("status_vocabulary")
        return None if not name else list(self.vocab[name])


def load_schema() -> Schema:
    return Schema(load_yaml(SCHEMA_PATH))


def load_sources() -> dict[str, Any]:
    data = load_yaml(SOURCES_PATH)
    if not isinstance(data, dict) or data.get("schema") != SOURCES_ID:
        raise ModelError(f"sources.yaml must declare schema: {SOURCES_ID}")
    return data


# ---------------------------------------------------------------------------
# Importers: each returns (nodes, relations) from an authoritative source
# ---------------------------------------------------------------------------

def _node(node_id: str, kind: str, title: str, source: str, **fields: Any) -> dict[str, Any]:
    node = {"id": node_id, "kind": kind, "title": title, "origin": "observed", "source": source}
    node.update({k: v for k, v in fields.items() if v is not None})
    return node


def import_registry(spec: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    registry = load_yaml(ROOT / spec["path"])
    nodes = []
    for component in registry.get("components", []):
        nodes.append(_node(
            f"component:{component['id']}", "component", component["id"], spec["id"],
            summary=excerpt(component.get("summary")), path=component.get("path"),
            registry_kind=component.get("kind"), status=component.get("status"),
            entrypoints=list(component.get("entrypoints") or [])[:MAX_LIST],
            read_first=list(component.get("read_first") or [])[:8],
            needs_work_count=len(component.get("needs_work") or []),
            future_count=len(component.get("future") or []),
        ))
    return nodes, []


def import_engines(spec: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    data = load_yaml(ROOT / spec["path"])
    descriptors = _backend_catalog(ROOT / spec["backend_catalog"]) if spec.get("backend_catalog") else {}
    nodes = []
    for engine in data.get("engines", []):
        fields = descriptors.get(engine, {})
        nodes.append(_node(f"engine:{engine}", "engine", engine, spec["id"],
                           backend_kind=fields.get("kind"), current_capability=fields.get("currentCapability"),
                           dispatch_owner=fields.get("dispatchOwner"), flask_protocol=fields.get("flaskProtocol"),
                           scientific_acceptance=fields.get("scientificAcceptance"),
                           native_project_solver=fields.get("nativeProjectSolver"),
                           status="external" if fields.get("kind") in ("legacy_native_alias", "native_project_adapter", "existing_project_adapter", "circuit_synthesis_vendor_tool") else "operational"))
    return nodes, []


def _backend_catalog(path: Path) -> dict[str, dict[str, Any]]:
    text = read_text(path)
    start = text.find("defineBackendCatalog({")
    if start < 0:
        return {}
    body = text[start:]
    end = body.find("\n});")
    body = body[: end if end > 0 else None]
    result: dict[str, dict[str, Any]] = {}
    current = None
    for line in body.splitlines():
        head = re.match(r"^  (\w+): \{\s*$", line)
        if head:
            current = head.group(1)
            result[current] = {}
            continue
        field = re.match(r'^    (\w+): ("([^"]*)"|true|false),?\s*$', line)
        if field and current:
            raw = field.group(2)
            result[current][field.group(1)] = field.group(3) if raw.startswith('"') else raw == "true"
        if re.match(r"^  \},?\s*$", line):
            current = None
    return result


def import_adapters(spec: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    data = load_yaml(ROOT / spec["path"])
    nodes, relations = [], []
    for adapter in data.get("adapters", []):
        node_id = f"adapter:{adapter['id']}"
        nodes.append(_node(node_id, "component", adapter["id"], spec["id"], subkind="adapter",
                           path=f"{Path(spec['path']).parent.as_posix()}/{adapter['module']}",
                           engine=adapter.get("engine"), role=adapter.get("role"), maturity=adapter.get("maturity"),
                           runtime_packaged=adapter.get("runtime_packaged"), runtime_selected=adapter.get("runtime_selected"),
                           status=_adapter_status(adapter), parent=spec.get("parent"),
                           execution_evidence_scope=excerpt(adapter.get("execution_evidence_scope"))))
        if adapter.get("engine"):
            relations.append({"type": "implements", "from": node_id, "to": f"engine:{adapter['engine']}",
                              "status": "verified", "provenance": spec["id"], "unresolved_ok": True})
    return nodes, relations


def _adapter_status(adapter: dict[str, Any]) -> str:
    maturity = str(adapter.get("maturity") or "")
    if "externally_gated" in maturity:
        return "externally_gated"
    if "experimental" in maturity:
        return "experimental"
    if maturity == "stable_contract":
        return "operational"
    return "unknown"


def import_skills(spec: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    nodes, relations = [], []
    for path in sorted((ROOT / spec["path"]).glob("*.yaml")):
        profile = load_yaml(path)
        if not isinstance(profile, dict) or "key" not in profile:
            continue
        node_id = f"skill:{profile['key']}"
        nodes.append(_node(node_id, "component", profile.get("label") or profile["key"], spec["id"], subkind="preset",
                           preset_family="runtime_skill_profile", path=rel(path), engine=profile.get("engine"),
                           status=_skill_status(profile), implemented=profile.get("implemented"),
                           ui_enabled=profile.get("ui_enabled"), maturity=profile.get("maturity"),
                           parent=spec.get("parent")))
        if profile.get("engine"):
            relations.append({"type": "configures", "from": node_id, "to": f"engine:{profile['engine']}",
                              "status": "verified", "provenance": spec["id"], "unresolved_ok": True})
    return nodes, relations


def _skill_status(profile: dict[str, Any]) -> str:
    status = str(profile.get("status") or "unknown")
    mapping = {"operational": "operational", "experimental": "experimental", "draft": "draft", "legacy": "legacy",
               "externally_gated": "externally_gated", "planned": "planned"}
    return mapping.get(status, "experimental" if profile.get("implemented") else "draft")


def import_routes(spec: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    contract = load_yaml(ROOT / spec["path"])
    ownership = load_yaml(ROOT / spec["ownership"]) if spec.get("ownership") else {}
    owner_component: dict[tuple[str, str], str] = {}
    for route in ownership.get("routes", []):
        owner = ownership.get("owners", {}).get(route.get("owner"), {})
        owner_component[(route.get("method"), route.get("rule"))] = owner.get("component", "unknown")
    surfaces: dict[str, dict[str, Any]] = {}
    for route in contract.get("routes", []):
        surface = surfaces.setdefault(route["surface"], {"routes": [], "modules": set(), "owners": set()})
        surface["routes"].append(f"{route['method']} {route['rule']}")
        surface["modules"].add(route["module"])
        surface["owners"].add(owner_component.get((route["method"], route["rule"]), "unknown"))
    nodes = []
    for name in sorted(surfaces):
        surface = surfaces[name]
        owners = sorted(surface["owners"])
        nodes.append(_node(f"surface:{name}", "interface", f"Flask surface '{name}'", spec["id"], subkind="http_surface",
                           routes=sorted(surface["routes"])[:MAX_LIST], route_count=len(surface["routes"]),
                           modules=sorted(surface["modules"]), owner_components=owners,
                           parent=f"component:{owners[0]}" if len(owners) == 1 and owners[0] != "unknown" else spec.get("parent")))
    return nodes, []


def import_runtime_features(spec: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    data = load_yaml(ROOT / spec["path"])
    nodes = []
    for key, required in {**(data.get("featureRequirements") or {}), **(data.get("hostFeatureRequirements") or {})}.items():
        nodes.append(_node(f"feature:{key}", "capability", key, spec["id"], subkind="runtime_feature",
                           required_capabilities=list(required or []), runtime_version=data.get("requiredRuntimeVersion"),
                           status="implemented"))
    return nodes, []


ISSUE_ROW = re.compile(r"^\|(.*)\|\s*$")


def _split_row(line: str) -> list[str]:
    match = ISSUE_ROW.match(line)
    if not match:
        return []
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", match.group(1))]


def import_roadmap(spec: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    text = read_text(ROOT / spec["path"])
    nodes = []
    in_issues = in_requirements = False
    for line in text.splitlines():
        if line.startswith("## ") or line.startswith("### "):
            in_issues = in_requirements = False
        cells = _split_row(line)
        if not cells:
            continue
        if cells[0] == "Issue" and "Status" in cells:
            in_issues = True
            continue
        if cells[0] == "ID" and "Accepted requirement" in cells[1:]:
            in_requirements = True
            continue
        if cells[0].startswith("---"):
            continue
        if in_issues and len(cells) >= 5:
            issue_id = cells[0].strip("*").strip()
            if not re.fullmatch(r"[A-Z]{2,6}-\d{3}", issue_id):
                continue
            priority, _, owner = cells[2].partition(" / ")
            nodes.append(_node(f"issue:{issue_id}", "work_item", issue_id, spec["id"], subkind="roadmap_issue",
                               status=cells[1], priority=priority.strip(), owner_text=excerpt(owner, 400),
                               prefix=issue_id.split("-")[0], state_excerpt=excerpt(cells[3]), next_excerpt=excerpt(cells[4])))
        elif in_requirements and len(cells) >= 2 and re.fullmatch(r"REQ-\d{2}", cells[0]):
            nodes.append(_node(f"req:{cells[0]}", "requirement", cells[0], spec["id"], text_excerpt=excerpt(cells[1], 320)))
    return nodes, []


def import_workflow_audit(spec: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    data = json.loads(read_text(ROOT / spec["path"]))
    observed = data.get("observed_at")
    nodes = []
    group_parent = spec.get("group_parents", {})
    for group, entries in (data.get("workflow_groups") or {}).items():
        for entry in entries:
            entry_id = entry.get("id")
            if not entry_id:
                continue
            listed = [e if isinstance(e, str) else str(e.get("id") or e.get("route") or e) for e in entry.get("entries") or entry.get("entrypoints") or []]
            nodes.append(_node(f"workflow:{entry_id}", "workflow", entry.get("goal") or entry.get("owner") or entry_id, spec["id"],
                               subkind="user_workflow", audit_group=group, observed_at=observed,
                               owner_text=entry.get("owner"), entries=bounded(listed, 12),
                               parent=group_parent.get(group), status="observed"))
    return nodes, []


def import_literals(spec: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """Scan a source file with a bounded regular expression for preset/solver literals."""
    path = ROOT / spec["path"]
    text = read_text(path)
    if spec.get("section_start"):
        start = text.find(spec["section_start"])
        if start >= 0:
            text = text[start:]
            stop = spec.get("section_end")
            if stop:
                end = text.find(stop, len(spec["section_start"]))
                text = text[: end if end > 0 else None]
    constants = {m.group(1): m.group(2) for m in re.finditer(r'^([A-Z_]+)\s*=\s*"([^"]+)"', read_text(path), re.M)}
    nodes = []
    seen = set()
    for match in re.finditer(spec["pattern"], text, re.M if spec.get("multiline") else 0):
        raw_id = match.group("id")
        literal = constants.get(raw_id, raw_id.strip('"\''))
        if literal in seen:
            continue
        seen.add(literal)
        title = match.groupdict().get("label") or literal
        fields = {k: v for k, v in match.groupdict().items() if k not in ("id", "label") and v is not None}
        nodes.append(_node(f"{spec['id_prefix']}{literal}", spec.get("kind", "component"), title, spec["id"],
                           subkind=spec.get("subkind"), preset_family=spec.get("preset_family"), path=rel(path),
                           parent=spec.get("parent"), status=spec.get("status", "operational"), **fields))
    return nodes, []


def import_directory_entries(spec: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    base = ROOT / spec["path"]
    nodes = []
    for entry in sorted(base.iterdir()) if base.exists() else []:
        if entry.name.startswith(".") or entry.name in ("__pycache__",):
            continue
        if spec.get("suffix") and not entry.name.endswith(spec["suffix"]):
            continue
        if spec.get("directories_only") and not entry.is_dir():
            continue
        name = entry.name[: -len(spec["suffix"])] if spec.get("suffix") else entry.name
        nodes.append(_node(f"{spec['id_prefix']}{name}", spec.get("kind", "component"), name, spec["id"],
                           subkind=spec.get("subkind"), preset_family=spec.get("preset_family"), path=rel(entry),
                           parent=spec.get("parent"), status=spec.get("status", "operational")))
    return nodes, []


IMPORTERS = {
    "registry": import_registry,
    "engines": import_engines,
    "adapters": import_adapters,
    "skill_profiles": import_skills,
    "routes": import_routes,
    "runtime_features": import_runtime_features,
    "roadmap": import_roadmap,
    "workflow_audit": import_workflow_audit,
    "literals": import_literals,
    "directory": import_directory_entries,
}


# ---------------------------------------------------------------------------
# Model assembly
# ---------------------------------------------------------------------------

class Model:
    def __init__(self, schema: Schema, sources: dict[str, Any]):
        self.schema = schema
        self.sources = sources
        self.nodes: dict[str, dict[str, Any]] = {}
        self.relations: list[dict[str, Any]] = []
        self.aliases: dict[str, dict[str, Any]] = {}
        self.placements: dict[str, dict[str, Any]] = {}
        self.mappings: dict[str, dict[str, Any]] = {}
        self.paths: dict[str, dict[str, Any]] = {}
        self.support: list[dict[str, Any]] = []
        self.diagnostics: list[dict[str, Any]] = []
        self.loaded_files: list[dict[str, Any]] = []
        self.source_files: list[dict[str, Any]] = []
        self.imported_ids: dict[str, str] = {}
        self.overlay_ids: dict[str, str] = {}

    # -- diagnostics -----------------------------------------------------
    def error(self, code: str, subject: str, message: str) -> None:
        self.diagnostics.append({"severity": "error", "code": code, "subject": subject, "message": message})

    def warn(self, code: str, subject: str, message: str) -> None:
        self.diagnostics.append({"severity": "warning", "code": code, "subject": subject, "message": message})

    def queue(self, code: str, subject: str, message: str) -> None:
        self.diagnostics.append({"severity": "queue", "code": code, "subject": subject, "message": message})

    # -- loading ---------------------------------------------------------
    def load(self) -> "Model":
        for spec in self.sources.get("imports", []):
            importer = IMPORTERS.get(spec["parser"])
            if importer is None:
                self.error("unknown-parser", spec["id"], f"no importer named {spec['parser']!r}")
                continue
            for key in ("path", "ownership", "backend_catalog"):
                if spec.get(key):
                    self.source_files.append(identity(ROOT / spec[key]))
            try:
                nodes, relations = importer(spec)
            except (OSError, KeyError, ModelError, json.JSONDecodeError) as error:
                self.error("import-failed", spec["id"], f"{type(error).__name__}: {error}")
                continue
            for node in nodes:
                self._add_node(node, imported=True)
            self.relations.extend(relations)
        for path in sorted(OVERLAY_DIR.glob("*.yaml")):
            self._load_overlay(path)
        self._apply_placements()
        self._apply_mappings()
        self._derive_containment()
        return self

    def _add_node(self, node: dict[str, Any], *, imported: bool) -> None:
        node_id = node.get("id")
        if not isinstance(node_id, str) or not NODE_ID.match(node_id):
            self.error("invalid-id", str(node_id), "node id must match kind:slug")
            return
        if node_id in self.nodes:
            other = self.imported_ids.get(node_id) or self.overlay_ids.get(node_id)
            self.error("duplicate-id", node_id, f"already defined by {other}")
            return
        node.setdefault("origin", "observed" if imported else "reported")
        self.nodes[node_id] = node
        (self.imported_ids if imported else self.overlay_ids)[node_id] = node.get("source") or node.get("provenance", {}).get("file", "overlay")

    def _load_overlay(self, path: Path) -> None:
        data = load_yaml(path)
        if not isinstance(data, dict) or data.get("schema") != OVERLAY_ID:
            self.error("overlay-schema", rel(path), f"overlay files must declare schema: {OVERLAY_ID}")
            return
        self.loaded_files.append(identity(path))
        for node in data.get("nodes") or []:
            node = dict(node)
            node.setdefault("provenance", {})["file"] = rel(path)
            node["source"] = node.get("source") or rel(path)
            self._add_node(node, imported=False)
        for relation in data.get("relations") or []:
            relation = dict(relation)
            relation.setdefault("provenance", rel(path))
            self.relations.append(relation)
        for node_id, placement in (data.get("placements") or {}).items():
            if node_id in self.placements:
                self.error("duplicate-placement", node_id, f"placed again in {rel(path)}")
            self.placements[node_id] = dict(placement, file=rel(path))
        for node_id, mapping in (data.get("work_item_mappings") or {}).items():
            if node_id in self.mappings:
                self.error("duplicate-mapping", node_id, f"mapped again in {rel(path)}")
            self.mappings[node_id] = dict(mapping, file=rel(path))
        for workflow_id, path_spec in (data.get("workflow_paths") or {}).items():
            if workflow_id in self.paths:
                self.error("duplicate-path", workflow_id, f"path defined again in {rel(path)}")
            self.paths[workflow_id] = dict(path_spec, file=rel(path))
        for entry in data.get("workflow_support") or []:
            self.support.append(dict(entry, file=rel(path)))
        for old_id, alias in (data.get("aliases") or {}).items():
            if old_id in self.aliases:
                self.error("duplicate-alias", old_id, f"alias defined again in {rel(path)}")
            self.aliases[old_id] = dict(alias, file=rel(path))

    def _apply_placements(self) -> None:
        for node_id, placement in self.placements.items():
            node = self.nodes.get(node_id)
            if node is None:
                self.error("placement-unknown-node", node_id, f"placement in {placement['file']} names a node that no source defines (drift: removed or renamed)")
                continue
            for key in ("parent", "subkind", "title", "summary", "status_note"):
                if placement.get(key) is not None:
                    node[key] = placement[key]
            if placement.get("memberships"):
                for target in placement["memberships"]:
                    self.relations.append({"type": "member_of", "from": node_id, "to": target, "status": "verified", "provenance": placement["file"]})
            node["placed"] = True

    def _apply_mappings(self) -> None:
        defaults = self.sources.get("issue_prefix_defaults", {})
        for node_id, node in self.nodes.items():
            if node.get("subkind") != "roadmap_issue":
                continue
            mapping = self.mappings.get(node_id)
            if mapping is None:
                default = defaults.get(node.get("prefix"))
                if default:
                    node["mapping"] = {"target": default, "basis": "inferred", "note": "issue prefix default"}
                    self.relations.append({"type": "affects", "from": node_id, "to": default, "status": "inferred", "provenance": "issue_prefix_defaults"})
                else:
                    node["mapping"] = {"target": None, "basis": "unmapped"}
                continue
            node["mapping"] = {k: v for k, v in mapping.items() if k != "file"}
            node["mapping"].setdefault("basis", "verified")
            relation_status = "verified" if node["mapping"]["basis"] in ACCEPTED_MAPPING_BASES else "inferred"
            if mapping.get("target"):
                self.relations.append({"type": "affects", "from": node_id, "to": mapping["target"], "status": relation_status, "provenance": mapping["file"]})
            for target in mapping.get("affects") or []:
                self.relations.append({"type": "affects", "from": node_id, "to": target, "status": relation_status, "provenance": mapping["file"]})
            for problem in mapping.get("addresses") or []:
                self.relations.append({"type": "addresses", "from": node_id, "to": problem, "status": "verified", "provenance": mapping["file"]})
            for blocker in mapping.get("blocked_by") or []:
                self.relations.append({"type": "blocked_by", "from": node_id, "to": blocker, "status": "verified", "provenance": mapping["file"]})

    def _derive_containment(self) -> None:
        self.children: dict[str, list[str]] = defaultdict(list)
        for node_id, node in self.nodes.items():
            parent = node.get("parent")
            if parent:
                self.children[parent].append(node_id)
        for items in self.children.values():
            items.sort()

    # -- navigation ------------------------------------------------------
    def resolve(self, node_id: str) -> tuple[str | None, list[str], str | None]:
        """Resolve an id through aliases: (resolved id, successors, note)."""
        if node_id in self.nodes:
            return node_id, [], None
        alias = self.aliases.get(node_id)
        if alias is None:
            return None, [], "unknown id"
        successors = list(alias.get("successors") or [])
        if len(successors) == 1 and successors[0] in self.nodes:
            return successors[0], successors, f"alias ({alias.get('kind')}) from migration {alias.get('migration')}"
        if not successors:
            return None, [], f"retired ({alias.get('kind')}) in migration {alias.get('migration')}: {alias.get('reason', '')}"
        return None, successors, f"ambiguous alias ({alias.get('kind')}) with {len(successors)} successors from migration {alias.get('migration')}"

    def ancestors(self, node_id: str) -> list[str]:
        chain, seen = [], set()
        current = self.nodes.get(node_id, {}).get("parent")
        while current and current not in seen and current in self.nodes:
            chain.append(current)
            seen.add(current)
            current = self.nodes[current].get("parent")
        return chain

    def relations_of(self, node_id: str) -> tuple[list[dict], list[dict]]:
        outgoing = [r for r in self.relations if r.get("from") == node_id]
        incoming = [r for r in self.relations if r.get("to") == node_id]
        return outgoing, incoming


# ---------------------------------------------------------------------------
# Deterministic derivations from authoritative data (used by validate advice and reconcile)
# ---------------------------------------------------------------------------

def registry_component_ids(model: "Model") -> dict[str, str]:
    """Registry id -> model node id for every imported registry component."""
    return {n.split(":", 1)[1]: n for n, node in model.nodes.items() if node.get("source") == "registry"}


def derive_owner_mapping(model: "Model", issue_id: str) -> dict[str, Any] | None:
    """Mapping for a roadmap row whose owner column names registered component ids in parentheses.

    The register convention is `P1 / <owner text> (<component_id>, <component_id>)`; prose words
    that happen to equal a component id are ignored, only parenthesized lists count.
    """
    node = model.nodes.get(issue_id) or {}
    ids = registry_component_ids(model)
    found: list[str] = []
    for group in OWNER_GROUP.findall(node.get("owner_text") or ""):
        for token in re.split(r"[,/;]", group):
            token = token.strip()
            if token in ids and ids[token] not in found:
                found.append(ids[token])
    if not found:
        return None
    mapping: dict[str, Any] = {"target": found[0], "basis": "owner_column", "note": "derived from the owner column of the register row"}
    if found[1:]:
        mapping["affects"] = found[1:]
    return mapping


def derive_placement(model: "Model", component_id: str) -> dict[str, Any] | None:
    """Placement of an unplaced registry component under its nearest registered, placed ancestor.

    Uses only the registry's own path nesting (a registry fact), never bare directory names; a
    component whose only ancestor is the workspace root needs an explicit taxonomy decision.
    """
    node = model.nodes.get(component_id) or {}
    path = node.get("path")
    if not path or path == ".":
        return None
    best: tuple[str, str] | None = None
    for other_id, other in model.nodes.items():
        if other.get("source") != "registry" or other_id == component_id:
            continue
        other_path = str(other.get("path") or "")
        if other_path in ("", ".") or not (path == other_path or path.startswith(other_path.rstrip("/") + "/")):
            continue
        if best is None or len(other_path) > len(best[1]):
            best = (other_id, other_path)
    if best is None or not model.nodes[best[0]].get("parent"):
        return None
    placement: dict[str, Any] = {"parent": best[0], "basis": "registry_nesting"}
    subkind = REGISTRY_KIND_SUBKINDS.get(str(node.get("registry_kind")))
    if subkind:
        placement["subkind"] = subkind
    return placement


def reconcile_proposals(model: "Model") -> dict[str, Any]:
    """Deterministic facts the authoritative sources already justify, plus what still needs a decision."""
    proposals: dict[str, Any] = {"placements": {}, "mappings": {}, "undecided": []}
    active = model.schema.vocab["active_work_statuses"]
    for node_id in sorted(model.nodes):
        node = model.nodes[node_id]
        if node.get("kind") == "component" and node.get("source") == "registry" and not node.get("parent"):
            placement = derive_placement(model, node_id)
            if placement:
                proposals["placements"][node_id] = placement
            else:
                proposals["undecided"].append({"id": node_id, "kind": "placement", "reason": "no placed registered ancestor; decide the domain or module", "add_to": "docs/system-model/model/structure.yaml", "line": f"{node_id}: {{parent: <domain|module|component id>, subkind: <subkind>}}"})
        elif node.get("subkind") == "roadmap_issue" and node.get("status") in active and (node.get("mapping") or {}).get("basis") not in ACCEPTED_MAPPING_BASES:
            mapping = derive_owner_mapping(model, node_id)
            if mapping:
                proposals["mappings"][node_id] = mapping
            else:
                proposals["undecided"].append({"id": node_id, "kind": "mapping", "reason": f"owner column '{node.get('owner_text')}' names no registered component; decide the target and problem", "add_to": "docs/system-model/model/work-items.yaml", "line": f"{node_id}: {{target: <component|interface|workflow id>, addresses: [<problem id>], basis: verified}}"})
    return proposals


def _append_records(path: Path, key: str, records: dict[str, Any], expected: dict[str, Any] | None) -> dict[str, Any]:
    """Append records under the last top-level mapping `key` of an overlay file.

    Refuses when the file changed since it was loaded and still contains a conflicting record, when
    the block is not the file's last top-level key, or when a record already exists (idempotent).
    """
    previous_bytes = path.read_bytes() if path.exists() else None
    current = identity(path)
    changed = expected is not None and (current.get("bytes") != expected.get("bytes") or current.get("modified") != expected.get("modified"))
    text = previous_bytes.decode("utf-8") if previous_bytes is not None else f"schema: {OVERLAY_ID}\nfile_purpose: Records appended by `python scripts/system_model.py reconcile --apply`; see docs/system-model/README.md.\n{key}: {{}}\n"
    document = loads(text)
    if list(document.keys())[-1] != key:
        raise ModelError(f"{rel(path)}: `{key}` is not the last top-level key; add the records manually")
    existing = document.get(key) or {}
    fresh = {k: v for k, v in records.items() if k not in existing}
    if not fresh:
        return {"file": rel(path), "written": [], "already_present": sorted(records), "reloaded": changed}
    block = "".join("  " + line + "\n" for line in dumps({k: fresh[k] for k in sorted(fresh)}).splitlines())
    if existing == {} and text.rstrip().endswith(f"{key}: {{}}"):
        text = text.rstrip()[: -len("{}")].rstrip() + "\n"
    new_text = text.rstrip("\n") + "\n" + block
    try:
        merged = loads(new_text)
    except YamlError as error:
        raise ModelError(f"{rel(path)}: appended records do not parse: {error}") from error
    if set(merged.get(key) or {}) != set(existing) | set(fresh):
        raise ModelError(f"{rel(path)}: appended records did not round-trip; nothing written")
    atomic_write(path, new_text)
    return {"file": rel(path), "written": sorted(fresh), "already_present": sorted(set(records) - set(fresh)), "reloaded": changed, "previous_bytes": previous_bytes, "written_bytes": new_text.encode("utf-8")}


def apply_reconcile(model: "Model", proposals: dict[str, Any]) -> dict[str, Any]:
    """Write the deterministic proposals record by record, validate the result, restore on new errors."""
    before = {(d["code"], d["subject"]) for d in model.diagnostics if d["severity"] == "error"}
    loaded = {entry["path"]: entry for entry in model.loaded_files}
    results = []
    touched: list[tuple[Path, bytes | None, bytes]] = []
    targets = (
        (OVERLAY_DIR / "structure.yaml", "placements", proposals.get("placements") or {}),
        (OVERLAY_DIR / "work-items.yaml", "work_item_mappings", proposals.get("mappings") or {}),
    )
    try:
        for path, key, records in targets:
            if not records:
                continue
            result = _append_records(path, key, records, loaded.get(rel(path)))
            if "written_bytes" in result:
                touched.append((path, result.pop("previous_bytes"), result.pop("written_bytes")))
            results.append(result)
        if not touched:
            return {"applied": False, "results": results, "note": "nothing to apply (idempotent)"}
        after = build_model()
        new_errors = [d for d in after.diagnostics if d["severity"] == "error" and (d["code"], d["subject"]) not in before]
        if new_errors:
            raise ModelError("applying the proposals introduced errors: " + "; ".join(f"[{d['code']}] {d['subject']}: {d['message']}" for d in new_errors[:10]))
    except Exception as error:
        conflicts = []
        for path, previous, written in reversed(touched):
            if not path.exists() or path.read_bytes() != written:
                conflicts.append(rel(path))
                continue
            if previous is None:
                path.unlink()
            else:
                atomic_write(path, previous)
        if conflicts:
            raise ModelError("reconcile failed; concurrent edits preserved; review partial appends in " + ", ".join(conflicts)) from error
        raise ModelError(f"reconcile reverted: {error}") from error
    rendered = []
    for name, text in render_views(after).items():
        target = GENERATED_DIR / name
        if not target.exists() or read_text(target) != text:
            atomic_write(target, text)
            rendered.append(rel(target))
    return {"applied": True, "results": results, "rendered": rendered}


# ---------------------------------------------------------------------------
# Task context: what a session should inspect, what its changes affect, what to verify
# ---------------------------------------------------------------------------

def _porcelain_paths(entries: Iterable[str]) -> list[dict[str, str]]:
    """Split `git status --porcelain` lines into (code, path) records; renames yield old and new."""
    records = []
    for line in entries:
        if not line.strip():
            continue
        code, _, remainder = line[:2], line[2], line[3:]
        if " -> " in remainder:
            old, new = remainder.split(" -> ", 1)
            records.append({"code": "D", "path": old.strip()})
            records.append({"code": code.strip() or "R", "path": new.strip()})
        else:
            records.append({"code": code.strip() or "??", "path": remainder.strip()})
    return records


def registry_owner(model: "Model", path: str) -> str | None:
    """Registry component node owning a path by longest registered path prefix (root excluded)."""
    best = None
    for node_id, node in model.nodes.items():
        if node.get("source") != "registry":
            continue
        component_path = str(node.get("path") or "")
        if component_path in ("", "."):
            continue
        if path == component_path or path.startswith(component_path.rstrip("/") + "/"):
            if best is None or len(component_path) > len(best[1]):
                best = (node_id, component_path)
    return best[0] if best else None


def classify_dirty_paths(model: "Model", entries: Iterable[str]) -> dict[str, Any]:
    """Classify working-tree changes by what they mean for the model.

    architectural_fact: a model source or overlay file changed (registry, engine ids, catalogs,
    profiles, routes, features, register, audit, preset literals, model files);
    evidence_claim: a file that an evidence record binds to changed (reassess that claim);
    implementation: a change inside a registered component that touches no model fact;
    unclassified: a change outside every registered component (or only the workspace root).
    """
    source_paths = set()
    for spec in model.sources.get("imports", []):
        for key in ("path", "ownership", "backend_catalog"):
            if spec.get(key):
                source_paths.add(str(spec[key]).rstrip("/"))
    evidence_paths: dict[str, list[str]] = defaultdict(list)
    for node_id, node in model.nodes.items():
        if node.get("kind") not in ("evidence", "assessment"):
            continue
        location = str(node.get("location") or "")
        if location and not location.startswith("http"):
            evidence_paths[location].append(node_id)
        for ref in node.get("source_refs") or []:
            if ref.get("path"):
                evidence_paths[str(ref["path"])].append(node_id)
    result: dict[str, list[dict[str, Any]]] = {"architectural_fact": [], "evidence_claim": [], "implementation": [], "unclassified": []}
    for record in _porcelain_paths(entries):
        path = record["path"].rstrip("/")
        entry: dict[str, Any] = {"path": path, "code": record["code"]}
        if any(path == s or path.startswith(s + "/") for s in source_paths) or path.startswith(MODEL_SOURCE_PREFIXES):
            entry["note"] = "model source or overlay; run `python scripts/system_model.py inventory` and reconcile"
            result["architectural_fact"].append(entry)
            continue
        bound = sorted({e for p, ids in evidence_paths.items() for e in ids if path == p or path.startswith(p.rstrip("/") + "/")})
        if bound:
            entry["evidence"] = bound[:10]
            entry["note"] = "evidence-bound file changed; reassess the listed records before relying on them"
            result["evidence_claim"].append(entry)
            continue
        owner = registry_owner(model, path)
        if owner:
            entry["component"] = owner
            entry["note"] = "implementation change; run the component's tests, no model edit implied"
            result["implementation"].append(entry)
        else:
            entry["note"] = "outside every registered component; register it or confirm it is scratch"
            result["unclassified"].append(entry)
    return result


def issue_component(model: "Model", issue_id: str) -> tuple[str | None, str | None, str]:
    """Registry component that a work item's mapping lands in: (registry id, model target, note)."""
    node = model.nodes.get(issue_id)
    if node is None:
        return None, None, f"{issue_id} is not a roadmap row"
    mapping = node.get("mapping") or {}
    target = mapping.get("target")
    if not target:
        return None, None, "row has no mapping; add one in docs/system-model/model/work-items.yaml"
    resolved = model.resolve(target)[0]
    if resolved is None:
        return None, target, f"mapped target {target} cannot be resolved"
    basis = mapping.get("basis")
    note = f"mapping basis {basis}" + ("" if basis in ACCEPTED_MAPPING_BASES else "; mapping is not verified, scope is uncertain")
    owner = _owning_registry_component(model, resolved)
    if owner:
        return owner, resolved, note
    # A workflow, module or interface target spans several registered components: use the
    # mapping's explicit affects first, then the workflow's own execution path, in that order.
    candidates: list[str] = []
    for other in mapping.get("affects") or []:
        other_resolved = model.resolve(str(other))[0]
        candidate = _owning_registry_component(model, other_resolved) if other_resolved else None
        if candidate and candidate not in candidates:
            candidates.append(candidate)
    if not candidates and model.nodes[resolved].get("kind") == "workflow":
        for stage in model.paths.get(resolved, {}).get("stages") or []:
            for stage_node in stage.get("nodes") or []:
                candidate = _owning_registry_component(model, stage_node) if stage_node in model.nodes else None
                if candidate and candidate not in candidates:
                    candidates.append(candidate)
    if candidates:
        others = f" (also touches {', '.join(candidates[1:])})" if candidates[1:] else ""
        return candidates[0], resolved, f"{note}; target {resolved} spans several components, using {candidates[0]} from the mapping's affects or execution path{others}"
    return None, resolved, f"{note}; target {resolved} has no owning registered component; pass --path <component path> for the component you will edit"


def _owning_registry_component(model: "Model", node_id: str) -> str | None:
    seen = set()
    current: str | None = node_id
    while current and current not in seen and current in model.nodes:
        seen.add(current)
        node = model.nodes[current]
        if node.get("source") == "registry":
            return current.split(":", 1)[1]
        if node.get("implemented_in") and node["implemented_in"] in model.nodes:
            return node["implemented_in"].split(":", 1)[1]
        if node.get("path"):
            owner = registry_owner(model, str(node["path"]))
            if owner:
                return owner.split(":", 1)[1]
        if node.get("kind") in ("module", "domain"):
            direct = [child for child in model.children.get(current, []) if model.nodes[child].get("source") == "registry"]
            if len(direct) == 1:
                return direct[0].split(":", 1)[1]
            return None  # several or no registered components: the caller decides from explicit data
        current = node.get("parent")
    return None


def checkpoint_freshness(model: "Model") -> dict[str, Any]:
    """Compare the execution checkpoint's recorded identities with the current inputs."""
    if not CHECKPOINT_PATH.exists():
        return {"status": "missing", "changed": [], "unresolved": {}}
    try:
        checkpoint = load_yaml(CHECKPOINT_PATH)
    except ModelError as error:
        return {"status": "unreadable", "error": str(error), "changed": [], "unresolved": {}}
    current = {entry["path"]: entry for entry in model.loaded_files + model.source_files}
    changed = []
    for entry in (checkpoint.get("model_files") or []) + (checkpoint.get("source_files") or []):
        now = current.get(entry.get("path"))
        if now is None or now.get("bytes") != entry.get("bytes") or now.get("modified") != entry.get("modified"):
            changed.append(entry.get("path"))
    verification = checkpoint.get("verification") or {}
    return {
        "status": "stale" if changed else "current",
        "updated_at": checkpoint.get("updated_at"),
        "verification": {k: verification.get(k) for k in ("status", "checked_at", "git_head")},
        "changed": sorted(set(changed)),
        "unresolved": {k: checkpoint.get(k) or [] for k in ("pending_queue", "unresolved_ambiguities", "next_actions")},
    }


def task_context(model: "Model", *, component_id: str | None = None, issue_id: str | None = None, dirty: Iterable[str] | None = None) -> dict[str, Any]:
    """Concise model slice for a task: scope, hierarchy, connections, problems, work, evidence, verification."""
    notes: list[str] = []
    focus: str | None = None
    if issue_id:
        owner, target, note = issue_component(model, issue_id)
        notes.append(f"{issue_id}: {note}")
        if owner and not component_id:
            component_id = owner
        focus = target
    if component_id is None and focus and focus in model.nodes:
        node_id = focus  # workflow, module or interface target without a single owning component
        notes.append(f"scope is the mapped target {focus} itself (no single registered component); broader than a component slice")
    elif component_id is None:
        return {"scope": [], "notes": notes + ["no component in scope; use --path or map the row first"]}
    else:
        node_id = f"component:{component_id}"
    node = model.nodes.get(node_id)
    if node is None:
        return {"scope": [], "notes": notes + [f"{node_id} is not in the model; run `python scripts/system_model.py inventory` (registry drift)"]}
    scope = {node_id} | _descendants(model, node_id) | {n for n, other in model.nodes.items() if other.get("implemented_in") == node_id}
    if focus and focus in model.nodes:
        scope.add(focus)
    for member in list(scope):
        if model.nodes[member].get("kind") == "workflow":
            scope.update(n for stage in model.paths.get(member, {}).get("stages") or [] for n in stage.get("nodes") or [] if n in model.nodes)
    if node.get("kind") == "component" and not node.get("parent"):
        notes.append(f"{node_id} is unclassified (no placement); using the registry ancestors as the conservative broader context")
    relation_types = ("uses", "exposes", "implements", "calls", "consumes", "produces", "configures", "depends_on", "falls_back_to", "alternative_to", "requires", "runs_on", "member_of")
    connections: dict[str, set[str]] = defaultdict(set)
    for relation in model.relations:
        if relation.get("type") not in relation_types:
            continue
        source, target = str(relation.get("from")), str(relation.get("to"))
        if source in scope and target not in scope and target in model.nodes:
            connections[f"{relation['type']} ->"].add(target)
        elif target in scope and source not in scope and source in model.nodes:
            connections[f"<- {relation['type']}"].add(source)
    neighbors = {n for targets in connections.values() for n in targets}
    distinctions: dict[str, list[str]] = defaultdict(list)
    for other in sorted(neighbors | scope):
        record = model.nodes[other]
        label = {"designer": "designers", "preset": "presets", "preset_family": "presets", "solver": "solvers", "solver_kernel": "solvers", "external": "external dependencies"}.get(str(record.get("subkind")))
        if record.get("kind") == "runtime_profile":
            label = "runtime profiles"
        elif record.get("kind") == "module" and record.get("subkind") in ("studio_module", "dashboard_module"):
            label = "studio modules"
        if label:
            distinctions[label].append(other)
    workflows = []
    for workflow_id, spec in sorted(model.paths.items()):
        if any(n in scope for stage in spec.get("stages") or [] for n in stage.get("nodes") or []):
            workflows.append({"id": workflow_id, "acceptance": spec.get("acceptance")})
    problems = []
    for problem_id, record in sorted(model.nodes.items()):
        if record.get("kind") == "problem" and ({record.get("target")} | set(record.get("affects") or [])) & scope:
            problems.append({"id": problem_id, "state": record.get("state"), "target": record.get("target"), "closure": excerpt(record.get("closure_conditions"), 160)})
    work_items = []
    for row_id, record in sorted(model.nodes.items()):
        if record.get("subkind") != "roadmap_issue" or record.get("status") not in model.schema.vocab["active_work_statuses"]:
            continue
        mapping = record.get("mapping") or {}
        if row_id == issue_id or ({mapping.get("target")} | set(mapping.get("affects") or [])) & scope:
            work_items.append({"id": row_id, "status": record.get("status"), "priority": record.get("priority"), "basis": mapping.get("basis"), "next": excerpt(record.get("next_excerpt"), 160)})
    evidence = []
    for evidence_id, record in sorted(model.nodes.items()):
        if record.get("kind") in ("evidence", "assessment") and set(record.get("subjects") or []) & scope:
            stale = any(d["code"] == "stale-binding" and d["subject"] == evidence_id for d in model.diagnostics)
            evidence.append({"id": evidence_id, "layer": record.get("layer"), "result": record.get("result"), "as_of": record.get("as_of"), "rejected": bool(record.get("rejected")), "stale_binding": stale})
    files = {rel(ROOT / "docs/capabilities/registry.yaml"), "docs/roadmap/product-roadmap.md", "docs/system-model/model/structure.yaml", "docs/system-model/model/work-items.yaml"}
    for member in scope:
        record = model.nodes[member]
        for ref in record.get("source_refs") or []:
            if ref.get("path"):
                files.add(str(ref["path"]))
        if record.get("provenance", {}).get("file"):
            files.add(record["provenance"]["file"])
    diagnostics = [d for d in model.diagnostics if d["subject"] in scope or d["subject"] == issue_id]
    verification = ["python scripts/repo_context.py --check --strict-components  (registry, navigation and the strict system-model gate)"]
    dirty_impact = classify_dirty_paths(model, dirty or [])
    scope_paths = {str(model.nodes[m].get("path")) for m in scope if model.nodes[m].get("path")}
    in_scope = {}
    for category, entries in dirty_impact.items():
        hits = [e for e in entries if any(e["path"] == p or e["path"].startswith(p.rstrip("/") + "/") for p in scope_paths) or e.get("component") == node_id or set(e.get("evidence") or []) & {x["id"] for x in evidence}]
        if hits:
            in_scope[category] = bounded(hits, 20)
    if in_scope.get("architectural_fact"):
        verification.append("python scripts/system_model.py inventory  (model sources changed: reconcile facts, then render)")
    if in_scope.get("evidence_claim"):
        verification.append("re-run the producer of each listed evidence record before citing it; a structural pass does not refresh a runtime, solver or physical claim")
    if in_scope.get("implementation"):
        verification.append("run the owning component's documented tests (see its README) before completion")
    for workflow in workflows:
        if workflow.get("acceptance"):
            verification.append(f"{workflow['id']}: {workflow['acceptance']}")
    return {
        "scope": sorted(scope),
        "hierarchy": model.ancestors(node_id),
        "notes": notes,
        "connections": {k: bounded(sorted(v), 15) for k, v in sorted(connections.items())},
        "distinctions": {k: bounded(v, 12) for k, v in sorted(distinctions.items())},
        "workflows": bounded(workflows, 10),
        "open_problems": bounded(problems, 15),
        "active_work_items": bounded(work_items, 15),
        "evidence": bounded(evidence, 15),
        "diagnostics": bounded(diagnostics, 15),
        "authoritative_files": sorted(files),
        "dirty_worktree_impact": in_scope,
        "verification": bounded(verification, 12),
        "checkpoint": checkpoint_freshness(model),
    }


def _records(items: Any, lines: list[str], indent: str = "  ") -> Iterable[dict[str, Any]]:
    """Yield the dict entries of a bounded list; print its truncation marker instead of crashing."""
    for item in items or []:
        if isinstance(item, dict):
            yield item
        else:
            lines.append(f"{indent}{item}")


def format_task_context(context: dict[str, Any]) -> list[str]:
    lines = ["System model:"]
    for note in context.get("notes") or []:
        lines.append(f"  note: {note}")
    if not context.get("scope"):
        return lines
    lines.append("  hierarchy: " + " > ".join(reversed(context.get("hierarchy") or [])))
    lines.append(f"  scope: {', '.join(context['scope'][:12])}" + (f" (+{len(context['scope']) - 12} more)" if len(context["scope"]) > 12 else ""))
    for label, items in (context.get("distinctions") or {}).items():
        lines.append(f"  {label}: {', '.join(str(i) for i in items)}")
    for label, items in (context.get("connections") or {}).items():
        lines.append(f"  {label} {', '.join(str(i) for i in items)}")
    for workflow in _records(context.get("workflows"), lines):
        lines.append(f"  workflow {workflow['id']}: acceptance: {workflow.get('acceptance') or 'not recorded'}")
    for problem in _records(context.get("open_problems"), lines):
        lines.append(f"  problem {problem['id']} [{problem['state']}] target {problem['target']}: {problem['closure']}")
    for item in _records(context.get("active_work_items"), lines):
        lines.append(f"  work {item['id']} [{item['status']}, {item['priority']}, mapping {item['basis']}]: {item['next']}")
    for record in _records(context.get("evidence"), lines):
        flags = (" REJECTED" if record.get("rejected") else "") + (" STALE-BINDING" if record.get("stale_binding") else "")
        lines.append(f"  evidence {record['id']} [{record['layer']}: {record['result']}{flags}] as of {record['as_of']}")
    for diagnostic in _records(context.get("diagnostics"), lines):
        lines.append(f"  diagnostic [{diagnostic['code']}] {diagnostic['subject']}: {diagnostic['message']}")
    impact = context.get("dirty_worktree_impact") or {}
    if impact:
        lines.append("  dirty worktree in scope:")
        for category, entries in impact.items():
            for entry in entries:
                if isinstance(entry, dict):
                    extra = f" evidence {', '.join(entry['evidence'])}" if entry.get("evidence") else ""
                    lines.append(f"    {category}: {entry['code']} {entry['path']}{extra}")
                else:
                    lines.append(f"    {category}: {entry}")
    checkpoint = context.get("checkpoint") or {}
    if checkpoint.get("status") == "stale":
        lines.append(f"  checkpoint: stale ({len(checkpoint['changed'])} recorded inputs changed since {checkpoint.get('updated_at')}); last verification {checkpoint.get('verification', {}).get('status')} at {checkpoint.get('verification', {}).get('checked_at')}")
    elif checkpoint.get("status") == "current":
        lines.append(f"  checkpoint: current; last verification {checkpoint.get('verification', {}).get('status')} at {checkpoint.get('verification', {}).get('checked_at')}")
    else:
        lines.append(f"  checkpoint: {checkpoint.get('status')}")
    for key, items in (checkpoint.get("unresolved") or {}).items():
        for item in (items or [])[:4]:
            lines.append(f"  {key.replace('_', ' ')}: {excerpt(item, 140)}")
    lines.append("  authoritative files: " + ", ".join(context.get("authoritative_files") or []))
    lines.append("  verify before completion:")
    for item in context.get("verification") or []:
        lines.append(f"    - {item}")
    return lines


def gate(*, strict: bool = True, out_dir: Path | None = None) -> dict[str, Any]:
    """Read-only strict gate used by repo_context --check: validation plus stale-view detection."""
    model = build_model()
    groups = classify_diagnostics(model.diagnostics, load_debt())
    views = render_views(model)
    stale = []
    for name, text in views.items():
        target = (out_dir or GENERATED_DIR) / name
        if not target.exists() or read_text(target) != text:
            stale.append(rel(target))
    failures = [f"[{d['code']}] {d['subject']}: {d['message']}" for d in groups["errors"]]
    if strict:
        failures += [f"[{d['code']}] {d['subject']}: {d['message']}" for d in groups["queue"]]
    if stale:
        failures.append("stale generated views: " + ", ".join(stale) + " (run `python scripts/system_model.py render`)")
    return {
        "ok": not failures, "failures": failures, "nodes": len(model.nodes), "relations": len(model.relations),
        "errors": len(groups["errors"]), "queue": len(groups["queue"]), "pre_existing": len(groups["pre_existing"]),
        "warnings": len(groups["warnings"]), "stale_views": stale,
        "dirty_impact": {k: len(v) for k, v in classify_dirty_paths(model, git_binding().get("dirty_lines") or []).items()},
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _relation_allows(spec: dict[str, Any], side: str, kind: str) -> bool:
    allowed = spec.get(side) or [ANY]
    return ANY in allowed or kind in allowed


def _find_cycles(edges: dict[str, set[str]]) -> list[list[str]]:
    cycles: list[list[str]] = []
    color: dict[str, int] = {}
    stack: list[str] = []

    def visit(node: str) -> None:
        color[node] = 1
        stack.append(node)
        for target in sorted(edges.get(node, ())):
            state = color.get(target, 0)
            if state == 0:
                visit(target)
            elif state == 1:
                cycles.append(stack[stack.index(target):] + [target])
        stack.pop()
        color[node] = 2

    for node in sorted(edges):
        if color.get(node, 0) == 0:
            visit(node)
    return cycles


def validate(model: Model) -> list[dict[str, Any]]:
    schema = model.schema
    nodes = model.nodes
    for node_id, node in nodes.items():
        kind = node.get("kind")
        if kind not in schema.kinds:
            model.error("unknown-kind", node_id, f"kind {kind!r} is not declared in schema.yaml")
            continue
        if node_id.split(":", 1)[0] not in schema.kinds[kind].get("id_prefixes", [node_id.split(":", 1)[0]]):
            model.error("prefix-kind-mismatch", node_id, f"id prefix is not allowed for kind {kind}")
        subkind = node.get("subkind")
        if subkind and schema.subkinds(kind) and subkind not in schema.subkinds(kind):
            model.error("unknown-subkind", node_id, f"subkind {subkind!r} is not declared for kind {kind}")
        vocabulary = schema.status_vocabulary(kind)
        if vocabulary and node.get("status") is not None and node["status"] not in vocabulary:
            model.error("unknown-status", node_id, f"status {node['status']!r} not in {schema.kinds[kind]['status_vocabulary']}")
        if node.get("origin") not in schema.vocab["origin"]:
            model.error("unknown-origin", node_id, f"origin {node.get('origin')!r} invalid")
        parent = node.get("parent")
        if schema.organizational(kind) and not parent and not schema.root_kind(kind):
            if kind == "component" and node_id in model.imported_ids:
                if derive_placement(model, node_id):
                    advice = "deterministic placement available from registry path nesting: run `python scripts/system_model.py reconcile --apply`"
                else:
                    advice = f"add to docs/system-model/model/structure.yaml under placements: `{node_id}: {{parent: <domain|module|component id>, subkind: <subkind>}}`"
                model.queue("unclassified", node_id, f"imported component from {node['source']} has no taxonomy placement; {advice}")
            else:
                model.error("missing-parent", node_id, "organizational node needs one containment parent")
        if parent:
            resolved, successors, note = model.resolve(parent)
            if resolved is None:
                model.error("broken-parent", node_id, f"parent {parent} cannot be resolved ({note})")
            elif resolved != parent:
                model.warn("alias-parent", node_id, f"parent {parent} resolves through alias to {resolved}")
        for ref in node.get("source_refs") or []:
            path = ROOT / ref.get("path", "")
            if not ref.get("path") or not path.exists():
                model.error("missing-source-ref", node_id, f"source_ref path does not exist: {ref.get('path')}")
                continue
            needle = ref.get("contains")
            if needle and needle not in read_text(path):
                model.warn("stale-binding", node_id, f"{ref['path']} no longer contains {needle!r}; reassess this record")
        if kind == "evidence":
            for field in ("claim", "producer", "result", "layer", "location", "as_of"):
                if not node.get(field):
                    model.error("evidence-incomplete", node_id, f"evidence record lacks {field}")
            if node.get("layer") and node["layer"] not in schema.vocab["evidence_layer"]:
                model.error("unknown-layer", node_id, f"evidence layer {node['layer']!r} invalid")
            for subject in node.get("subjects") or []:
                if model.resolve(subject)[0] is None:
                    model.error("evidence-subject", node_id, f"subject {subject} cannot be resolved")
            location = str(node.get("location") or "")
            if location and not location.startswith(("http", "tmp/")) and not (ROOT / location).exists():
                model.warn("evidence-location-missing", node_id, f"location {location} not found in the checkout")
            if location.startswith("tmp/"):
                model.warn("evidence-ephemeral", node_id, "location is under tmp/ (ignored by git); durable retention is not established")
        if kind == "problem":
            for field in ("statement", "target", "state", "closure_conditions"):
                if not node.get(field):
                    model.error("problem-incomplete", node_id, f"problem lacks {field}")
            if node.get("target") and model.resolve(node["target"])[0] is None:
                model.error("problem-target", node_id, f"target {node['target']} cannot be resolved")
            if not node.get("owner"):
                model.warn("unknown-owner", node_id, "problem has no owner; recorded as unknown")
            for target in node.get("affects") or []:
                if model.resolve(target)[0] is None:
                    model.error("problem-affects", node_id, f"affected entity {target} cannot be resolved")
            active = schema.vocab["active_work_statuses"]
            work = [r for r in model.relations if r.get("type") == "addresses" and r.get("to") == node_id
                    and nodes.get(str(r.get("from")), {}).get("status") in active]
            if node.get("state") in ("open", "blocked") and not work and not node.get("work_items"):
                model.queue("problem-without-work", node_id, "open problem has no active work item addressing it (closed tasks do not close a problem)")
    # relations
    edges_by_type: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for index, relation in enumerate(model.relations):
        rtype = relation.get("type")
        spec = schema.relations.get(rtype)
        subject = f"relation#{index}:{rtype}:{relation.get('from')}->{relation.get('to')}"
        if spec is None:
            model.error("unknown-relation", subject, f"relation type {rtype!r} is not declared")
            continue
        ends = {}
        for side in ("from", "to"):
            resolved, successors, note = model.resolve(str(relation.get(side)))
            if resolved is None:
                if relation.get("unresolved_ok"):
                    model.queue("unresolved-endpoint", subject, f"{side} endpoint {relation.get(side)} not modelled ({note})")
                elif successors:
                    model.error("ambiguous-endpoint", subject, f"{side} endpoint {relation.get(side)} is ambiguous; retarget explicitly to one of {successors}")
                else:
                    model.error("broken-endpoint", subject, f"{side} endpoint {relation.get(side)} cannot be resolved ({note})")
                ends[side] = None
                continue
            if resolved != relation.get(side):
                model.warn("alias-endpoint", subject, f"{side} endpoint resolved through alias to {resolved}")
            ends[side] = resolved
            kind = nodes[resolved]["kind"]
            if not _relation_allows(spec, side, kind):
                model.error("endpoint-kind", subject, f"{side} endpoint kind {kind} not allowed for {rtype} (allowed: {spec.get(side)})")
        if relation.get("status", "verified") not in schema.vocab["relation_status"]:
            model.error("relation-status", subject, f"status {relation.get('status')!r} invalid")
        if ends.get("from") and ends.get("to"):
            edges_by_type[rtype][ends["from"]].add(ends["to"])
    # containment
    parent_edges: dict[str, set[str]] = defaultdict(set)
    for node_id, node in nodes.items():
        if node.get("parent") in nodes:
            parent_edges[node_id].add(node["parent"])
    for cycle in _find_cycles(parent_edges):
        model.error("containment-cycle", " -> ".join(cycle), "containment must be acyclic")
    for rtype, edges in edges_by_type.items():
        rule = schema.relations[rtype].get("cycle_rule", "report")
        for cycle in _find_cycles(edges):
            text = " -> ".join(cycle)
            if rule == "reject":
                model.error("relation-cycle", text, f"{rtype} cycles are rejected ({schema.relations[rtype].get('category')})")
            elif rule == "report":
                model.warn("relation-cycle", text, f"{rtype} cycle reported for review")
            else:
                model.diagnostics.append({"severity": "info", "code": "feedback-cycle", "subject": text, "message": f"{rtype} cycle allowed ({schema.relations[rtype].get('category')})"})
    # work items
    for node_id, node in nodes.items():
        if node.get("subkind") != "roadmap_issue":
            continue
        mapping = node.get("mapping") or {}
        active = node.get("status") in schema.vocab["active_work_statuses"]
        if mapping.get("target") and model.resolve(mapping["target"])[0] is None:
            model.error("mapping-target", node_id, f"mapped target {mapping['target']} cannot be resolved")
        if active and mapping.get("basis") not in ACCEPTED_MAPPING_BASES:
            hint = derive_owner_mapping(model, node_id)
            if hint:
                advice = f"deterministic mapping available from the owner column: run `python scripts/system_model.py reconcile --apply`"
            else:
                advice = f"add to docs/system-model/model/work-items.yaml under work_item_mappings: `{node_id}: {{target: <component|interface|workflow id>, addresses: [<problem id>], basis: verified}}`"
            model.queue("unmapped-active-work", node_id, f"active {node.get('status')} issue has {mapping.get('basis', 'no')} mapping; {advice}")
    for node_id in model.mappings:
        if node_id not in nodes:
            model.error("mapping-unknown-issue", node_id, "work_item mapping names an issue that the roadmap no longer lists (drift)")
    # workflow paths and support
    for workflow_id, path_spec in model.paths.items():
        if model.resolve(workflow_id)[0] is None:
            model.error("path-unknown-workflow", workflow_id, "workflow path for an unknown workflow")
            continue
        for stage in path_spec.get("stages") or []:
            for ref in stage.get("nodes") or []:
                if model.resolve(ref)[0] is None:
                    model.error("path-stage-node", workflow_id, f"stage {stage.get('stage')} references unknown node {ref}")
            if stage.get("status") and stage["status"] not in schema.vocab["stage_status"]:
                model.error("stage-status", workflow_id, f"stage status {stage['status']!r} invalid")
    profiles = {n for n, node in nodes.items() if node.get("kind") == "runtime_profile"}
    for entry in model.support:
        subject = f"support:{entry.get('workflow')}@{entry.get('runtime_profile')}"
        if model.resolve(str(entry.get("workflow")))[0] is None:
            model.error("support-workflow", subject, "unknown workflow")
        if entry.get("runtime_profile") not in profiles:
            model.error("support-profile", subject, f"unknown runtime profile {entry.get('runtime_profile')}")
        verdict = entry.get("verdict")
        if verdict not in schema.vocab["support_verdict"]:
            model.error("support-verdict", subject, f"verdict {verdict!r} invalid")
        if verdict in ("supported", "qualified"):
            good = []
            for evidence_id in entry.get("evidence") or []:
                evidence = nodes.get(evidence_id)
                if evidence is None or evidence.get("kind") != "evidence":
                    model.error("support-evidence", subject, f"evidence {evidence_id} unknown")
                elif evidence.get("result") == "pass" and not evidence.get("rejected") and not _is_stale(model, evidence_id):
                    good.append(evidence_id)
            if not good:
                model.error("support-unbacked", subject, f"verdict {verdict} requires at least one passing, non-rejected, non-stale evidence record")
    # capability status must not claim qualification without evidence
    for node_id, node in nodes.items():
        if node.get("kind") == "capability" and node.get("status") == "qualified":
            backing = [r for r in model.relations if r.get("type") == "qualifies" and r.get("to") == node_id]
            if not any(nodes.get(r["from"], {}).get("result") == "pass" and not nodes.get(r["from"], {}).get("rejected") for r in backing):
                model.error("capability-unbacked", node_id, "status qualified requires a passing qualifies relation from evidence")
    # migration aliases
    for old_id, alias in model.aliases.items():
        if old_id in nodes:
            model.error("alias-collides", old_id, "alias id is also a live node id")
        for successor in alias.get("successors") or []:
            if successor not in nodes and successor not in model.aliases:
                model.error("alias-successor", old_id, f"successor {successor} does not exist")
    return model.diagnostics


def _is_stale(model: Model, evidence_id: str) -> bool:
    return any(d["code"] == "stale-binding" and d["subject"] == evidence_id for d in model.diagnostics)


def load_debt() -> dict[str, Any]:
    if not DEBT_PATH.exists():
        return {"tolerated": []}
    return load_yaml(DEBT_PATH)


def classify_diagnostics(diagnostics: list[dict[str, Any]], debt: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    tolerated = {(item.get("code"), item.get("subject")) for item in debt.get("tolerated") or []}
    result: dict[str, list[dict[str, Any]]] = {"errors": [], "pre_existing": [], "warnings": [], "queue": [], "info": []}
    for item in diagnostics:
        key = (item["code"], item["subject"])
        if item["severity"] == "error":
            (result["pre_existing"] if key in tolerated else result["errors"]).append(item)
        elif item["severity"] == "warning":
            result["warnings"].append(item)
        elif item["severity"] == "queue":
            (result["pre_existing"] if key in tolerated else result["queue"]).append(item)
        else:
            result["info"].append(item)
    return result


def build_model() -> Model:
    model = Model(load_schema(), load_sources()).load()
    validate(model)
    return model


# ---------------------------------------------------------------------------
# Views (deterministic Markdown)
# ---------------------------------------------------------------------------

def _header(title: str, purpose: str) -> list[str]:
    return [f"# {title}", "", f"<!-- Generated by scripts/system_model.py render; do not edit. {purpose} -->", ""]


def _label(model: Model, node_id: str) -> str:
    node = model.nodes.get(node_id)
    if node is None:
        return f"`{node_id}` (unresolved)"
    status = node.get("status")
    return f"`{node_id}`" + (f" — {node['title']}" if node.get("title") and node["title"] != node_id.split(":", 1)[1] else "") + (f" [{status}]" if status else "")


def render_hierarchy(model: Model) -> str:
    lines = _header("System hierarchy", "Containment tree from the system model (one primary parent per organizational node).")
    roots = sorted(n for n, node in model.nodes.items() if node.get("kind") == "system")
    counts = Counter(node.get("kind") for node in model.nodes.values())
    lines.append("Node counts by kind: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + ".")
    lines.append("")

    def walk(node_id: str, depth: int) -> None:
        node = model.nodes[node_id]
        kind = node.get("kind")
        sub = f"/{node['subkind']}" if node.get("subkind") else ""
        path = f" `{node['path']}`" if node.get("path") else ""
        lines.append(f"{'  ' * depth}- **{node_id}** ({kind}{sub}{', ' + node['status'] if node.get('status') else ''}) {node.get('title', '')}{path}")
        for child in model.children.get(node_id, []):
            if model.nodes[child].get("kind") in ("system", "domain", "module", "component", "interface"):
                walk(child, depth + 1)

    for root in roots:
        walk(root, 0)
    unplaced = sorted(n for n, node in model.nodes.items() if node.get("kind") == "component" and not node.get("parent"))
    lines += ["", "## Unclassified components (visible queue)", ""]
    lines += [f"- {_label(model, n)} from `{model.nodes[n].get('source')}`" for n in unplaced] or ["- none"]
    return "\n".join(lines) + "\n"


def render_dependency_map(model: Model) -> str:
    lines = _header("Dependency and interface map", "Typed relationships grouped by source node; containment is in hierarchy.md.")
    by_from: dict[str, list[dict]] = defaultdict(list)
    for relation in model.relations:
        if relation.get("type") in ("affects", "addresses", "member_of"):
            continue
        by_from[str(relation.get("from"))].append(relation)
    for node_id in sorted(by_from):
        if node_id not in model.nodes:
            continue
        lines.append(f"## {node_id}")
        lines.append("")
        for relation in sorted(by_from[node_id], key=lambda r: (r["type"], str(r["to"]))):
            note = f" — {relation['note']}" if relation.get("note") else ""
            cond = f" (when: {relation['condition']})" if relation.get("condition") else ""
            lines.append(f"- {relation['type']} → {_label(model, str(relation['to']))}{cond} [{relation.get('status', 'verified')}]{note}")
        lines.append("")
    lines += ["## Interfaces and who exposes / consumes them", ""]
    for node_id in sorted(n for n, node in model.nodes.items() if node.get("kind") == "interface"):
        outgoing, incoming = model.relations_of(node_id)
        exposers = sorted(r["from"] for r in incoming if r["type"] in ("exposes", "implements"))
        consumers = sorted(r["from"] for r in incoming if r["type"] in ("uses", "calls", "consumes", "requires"))
        node = model.nodes[node_id]
        lines.append(f"- {_label(model, node_id)}: exposed by {', '.join(f'`{e}`' for e in exposers) or 'none recorded'}; consumed by {', '.join(f'`{c}`' for c in consumers) or 'none recorded'}" + (f"; routes {node['route_count']}" if node.get("route_count") else ""))
    return "\n".join(lines) + "\n"


def render_workflow_matrix(model: Model) -> str:
    lines = _header("Workflow and runtime support matrix", "Support verdicts per workflow and runtime profile; a verdict without passing evidence is rejected by validate.")
    profiles = sorted(n for n, node in model.nodes.items() if node.get("kind") == "runtime_profile")
    lines += ["Runtime profiles:", ""]
    for profile in profiles:
        node = model.nodes[profile]
        lines.append(f"- {_label(model, profile)}: frontend `{node.get('frontend_location')}`, execution `{node.get('execution_location')}`, transport `{node.get('transport')}`")
    lines += ["", "| Workflow | " + " | ".join(p.split(":", 1)[1] for p in profiles) + " |", "|---|" + "---|" * len(profiles)]
    support: dict[tuple[str, str], dict] = {(e["workflow"], e["runtime_profile"]): e for e in model.support}
    for workflow in sorted(n for n, node in model.nodes.items() if node.get("kind") == "workflow"):
        cells = []
        for profile in profiles:
            entry = support.get((workflow, profile))
            if entry is None:
                cells.append("unknown")
            else:
                evidence = ",".join(entry.get("evidence") or [])
                cells.append(entry["verdict"] + (f" ({evidence})" if evidence else ""))
        lines.append(f"| `{workflow}` | " + " | ".join(cells) + " |")
    lines += ["", "## Execution paths", ""]
    for workflow_id in sorted(model.paths):
        spec = model.paths[workflow_id]
        lines.append(f"### {workflow_id}")
        lines.append("")
        if spec.get("summary"):
            lines.append(spec["summary"])
            lines.append("")
        for stage in spec.get("stages") or []:
            refs = ", ".join(f"`{n}`" for n in stage.get("nodes") or []) or "none"
            lines.append(f"- **{stage.get('stage')}** [{stage.get('status', 'present')}]: {refs}" + (f" — {stage['note']}" if stage.get("note") else ""))
        lines.append("")
    return "\n".join(lines) + "\n"


def render_roadmap_excerpt(text: str, source: Path) -> str:
    """Keep source-relative evidence links usable in the generated summary."""
    def link(match: re.Match) -> str:
        label, dest = match.groups()
        if re.match(r"^(?:[A-Za-z][A-Za-z0-9+.-]*:|/|\\\\)", dest):
            return match.group()
        path, fragment, anchor = dest.partition("#")
        target = source.parent / path if path else source
        relative = posixpath.relpath(target.as_posix(), GENERATED_DIR.as_posix())
        return f"[{label}]({relative}{fragment}{anchor})"

    # Excerpts can end inside a long destination. Keep the readable label.
    text = re.sub(r"\[([^\]\n]+)\]\([^()\n]*…$", r"\1…", text)
    return re.sub(r"\[([^\]\n]+)\]\(([^()\n]+)\)", link, text)


def render_component_roadmap(model: Model) -> str:
    roadmap_sources = {entry["id"]: ROOT / entry["path"] for entry in model.sources["imports"]
                       if entry["parser"] == "roadmap"}
    lines = _header("Component-centered roadmap", "Work items from docs/roadmap/product-roadmap.md attached to model entities; status text stays authoritative in the register.")
    issues_by_target: dict[str, list[str]] = defaultdict(list)
    for node_id, node in model.nodes.items():
        if node.get("subkind") == "roadmap_issue":
            target = (node.get("mapping") or {}).get("target") or "(unmapped)"
            issues_by_target[target].append(node_id)
    problems = sorted(n for n, node in model.nodes.items() if node.get("kind") == "problem")
    lines += ["## Problems (unresolved conditions)", ""]
    for problem_id in problems:
        node = model.nodes[problem_id]
        work = sorted(r["from"] for r in model.relations if r.get("type") == "addresses" and r.get("to") == problem_id)
        blockers = sorted(r["to"] for r in model.relations if r.get("type") == "blocked_by" and r.get("from") == problem_id)
        lines.append(f"- **{problem_id}** [{node.get('state')}] target `{node.get('target')}` owner `{node.get('owner', 'unknown')}`: {node.get('statement', '')}")
        lines.append(f"  - affects: {', '.join(f'`{a}`' for a in node.get('affects') or []) or 'none'}; work: {', '.join(f'`{w}`' for w in work) or 'none'}; blocked by: {', '.join(f'`{b}`' for b in blockers) or 'none'}")
        lines.append(f"  - closure: {node.get('closure_conditions')}")
    lines += ["", "## Work items by target", ""]
    for target in sorted(issues_by_target):
        active = [i for i in issues_by_target[target] if model.nodes[i].get("status") in model.schema.vocab["active_work_statuses"]]
        historical = [i for i in issues_by_target[target] if i not in active]
        lines.append(f"### {target}")
        lines.append("")
        for issue_id in sorted(active):
            node = model.nodes[issue_id]
            basis = (node.get("mapping") or {}).get("basis")
            source = roadmap_sources[node["source"]]
            state = render_roadmap_excerpt(node["state_excerpt"], source)
            gate = render_roadmap_excerpt(node["next_excerpt"], source)
            lines.append(f"- **{node['title']}** ({node['status']}, {node.get('priority')}, mapping {basis}): {state}")
            lines.append(f"  - next/gate: {gate}")
        if historical:
            lines.append(f"- Retained solved/forfeited rows: {', '.join(model.nodes[i]['title'] for i in sorted(historical))}")
        lines.append("")
    return "\n".join(lines) + "\n"


def render_unresolved(model: Model) -> str:
    groups = classify_diagnostics(model.diagnostics, load_debt())
    lines = _header("Unresolved blockers, unknowns and evidence gaps", "Validation diagnostics, mapping queue and evidence gaps from the current model and sources.")
    lines.append(f"Errors {len(groups['errors'])}; pre-existing tolerated debt {len(groups['pre_existing'])}; warnings {len(groups['warnings'])}; queue {len(groups['queue'])}.")
    lines.append("")
    for name in ("errors", "queue", "pre_existing", "warnings"):
        lines.append(f"## {name.replace('_', ' ')}")
        lines.append("")
        items = sorted(groups[name], key=lambda d: (d["code"], d["subject"]))
        lines += [f"- `{d['code']}` {d['subject']}: {d['message']}" for d in items] or ["- none"]
        lines.append("")
    lines += ["## Evidence gaps and failed results", ""]
    for node_id in sorted(n for n, node in model.nodes.items() if node.get("kind") == "evidence"):
        node = model.nodes[node_id]
        if node.get("result") != "pass" or node.get("rejected"):
            lines.append(f"- `{node_id}` result **{node.get('result')}**{' (rejected session)' if node.get('rejected') else ''}: {node.get('claim')} — {node.get('location')}")
    blocked = sorted(n for n, node in model.nodes.items() if node.get("kind") in ("workflow", "capability") and node.get("status") in ("blocked", "failed", "not_supported"))
    lines += ["", "## Blocked or failed workflows and capabilities", ""]
    lines += [f"- {_label(model, n)}: {model.nodes[n].get('status_note', '')}" for n in blocked] or ["- none"]
    return "\n".join(lines) + "\n"


def inventory(model: Model) -> dict[str, Any]:
    categories = model.sources.get("inventory_categories", {})
    report: dict[str, Any] = {"schema": "metaclaw.system-model-inventory/1", "categories": {}, "sources": [], "drift": []}
    for name, rule in categories.items():
        members = [n for n, node in model.nodes.items() if _matches(node, rule)]
        placed = [n for n in members if model.nodes[n].get("parent")]
        report["categories"][name] = {
            "total": len(members), "classified": len(placed), "unclassified": sorted(set(members) - set(placed)),
            "by_origin": dict(Counter(model.nodes[n].get("origin") for n in members)),
            "members": sorted(members),
        }
    issues = [n for n, node in model.nodes.items() if node.get("subkind") == "roadmap_issue"]
    active = [n for n in issues if model.nodes[n].get("status") in model.schema.vocab["active_work_statuses"]]
    report["work_items"] = {
        "total": len(issues), "active": len(active),
        "active_verified": len([n for n in active if (model.nodes[n].get("mapping") or {}).get("basis") == "verified"]),
        "active_unverified": sorted(n for n in active if (model.nodes[n].get("mapping") or {}).get("basis") != "verified"),
        "historical_inferred": len([n for n in issues if n not in active and (model.nodes[n].get("mapping") or {}).get("basis") == "inferred"]),
        "by_status": dict(Counter(model.nodes[n].get("status") for n in issues)),
    }
    report["relations"] = {"total": len(model.relations), "by_status": dict(Counter(r.get("status", "verified") for r in model.relations)),
                           "by_type": dict(Counter(r.get("type") for r in model.relations))}
    for spec in model.sources.get("imports", []):
        ids = sorted(n for n, node in model.nodes.items() if node.get("source") == spec["id"])
        report["sources"].append({"id": spec["id"], "path": spec.get("path"), "nodes": len(ids), "authority": spec.get("authority")})
    report["work_items"]["active_derived"] = len([n for n in active if (model.nodes[n].get("mapping") or {}).get("basis") == "owner_column"])
    report["work_items"]["active_verified"] = len([n for n in active if (model.nodes[n].get("mapping") or {}).get("basis") == "verified"])
    report["work_items"]["active_unverified"] = sorted(n for n in active if (model.nodes[n].get("mapping") or {}).get("basis") not in ACCEPTED_MAPPING_BASES)
    for node_id, placement in model.placements.items():
        if node_id not in model.nodes:
            report["drift"].append({"kind": "removed", "id": node_id, "file": placement["file"]})
    for node_id in model.mappings:
        if node_id not in model.nodes:
            report["drift"].append({"kind": "removed", "id": node_id, "file": model.mappings[node_id]["file"]})
    for diagnostic in model.diagnostics:
        if diagnostic["code"] in ("unclassified", "stale-binding", "unresolved-endpoint"):
            report["drift"].append({"kind": diagnostic["code"], "id": diagnostic["subject"], "message": diagnostic["message"]})
    return report


def _matches(node: dict[str, Any], rule: dict[str, Any]) -> bool:
    for key, expected in rule.items():
        value = node.get(key)
        if isinstance(expected, list):
            if value not in expected:
                return False
        elif value != expected:
            return False
    return True


def render_inventory(model: Model) -> str:
    report = inventory(model)
    lines = _header("Inventory and coverage", "Denominators per category, classified counts, mapped/unmapped work, relation verification and source drift.")
    lines += ["| Category | Total | Classified | Unclassified | Origins |", "|---|---|---|---|---|"]
    for name, data in report["categories"].items():
        lines.append(f"| {name} | {data['total']} | {data['classified']} | {len(data['unclassified'])} | {', '.join(f'{k} {v}' for k, v in sorted(data['by_origin'].items()))} |")
    work = report["work_items"]
    lines += ["", f"Work items: {work['total']} rows ({', '.join(f'{k} {v}' for k, v in sorted(work['by_status'].items()))}); active {work['active']}, verified mappings {work['active_verified']}, owner-column mappings {work.get('active_derived', 0)}, unmapped active {len(work['active_unverified'])}; historical rows with inferred prefix mapping {work['historical_inferred']}.", ""]
    lines.append(f"Relations: {report['relations']['total']} (" + ", ".join(f"{k} {v}" for k, v in sorted(report['relations']['by_status'].items())) + ").")
    lines += ["", "## Members by category", ""]
    for name, data in report["categories"].items():
        lines.append(f"### {name} ({data['total']})")
        lines.append("")
        lines += [f"- {_label(model, n)}" + ("" if model.nodes[n].get("parent") else " — **unclassified**") for n in data["members"]] or ["- none"]
        lines.append("")
    lines += ["## Sources", ""]
    lines += [f"- `{s['id']}` `{s['path']}`: {s['nodes']} nodes; authority: {s.get('authority')}" for s in report["sources"]]
    lines += ["", "## Drift", ""]
    lines += [f"- {d['kind']} `{d['id']}`: {d.get('message', d.get('file', ''))}" for d in report["drift"]] or ["- none"]
    return "\n".join(lines) + "\n"


VIEWS = {
    "hierarchy.md": render_hierarchy,
    "dependency-map.md": render_dependency_map,
    "workflow-runtime-matrix.md": render_workflow_matrix,
    "component-roadmap.md": render_component_roadmap,
    "unresolved.md": render_unresolved,
    "inventory.md": render_inventory,
}


def render_views(model: Model) -> dict[str, str]:
    return {name: render(model) for name, render in VIEWS.items()}


# ---------------------------------------------------------------------------
# Navigation commands
# ---------------------------------------------------------------------------

def show_node(model: Model, node_id: str) -> dict[str, Any]:
    resolved, successors, note = model.resolve(node_id)
    if resolved is None:
        return {"id": node_id, "resolved": False, "note": note, "successors": successors}
    node = model.nodes[resolved]
    outgoing, incoming = model.relations_of(resolved)
    return {
        "id": resolved, "resolved_from": None if resolved == node_id else node_id, "alias_note": note,
        "record": node, "ancestors": model.ancestors(resolved), "children": bounded(model.children.get(resolved, [])),
        "outgoing": bounded([{"type": r["type"], "to": r["to"], "status": r.get("status", "verified"), "note": r.get("note")} for r in outgoing]),
        "incoming": bounded([{"type": r["type"], "from": r["from"], "status": r.get("status", "verified"), "note": r.get("note")} for r in incoming]),
        "diagnostics": [d for d in model.diagnostics if d["subject"] == resolved],
    }


TRACE_TYPES = ("uses", "calls", "depends_on", "consumes", "requires", "implements", "runs_on", "falls_back_to", "configures", "exposes")
INCOMING_IMPACT = ("uses", "calls", "depends_on", "consumes", "requires", "implements", "runs_on", "falls_back_to", "configures", "exposes", "qualifies", "affects", "addresses", "member_of", "produces")


def trace(model: Model, node_id: str, depth: int = 3) -> dict[str, Any]:
    resolved, successors, note = model.resolve(node_id)
    if resolved is None:
        return {"id": node_id, "resolved": False, "note": note, "successors": successors}
    node = model.nodes[resolved]
    result: dict[str, Any] = {"id": resolved, "kind": node["kind"], "title": node.get("title")}
    if node["kind"] == "workflow":
        result["path"] = model.paths.get(resolved, {}).get("stages", [])
        result["support"] = [e for e in model.support if e["workflow"] == resolved]
        result["problems"] = _problems_touching(model, resolved)
    elif node["kind"] == "problem":
        result["target"] = node.get("target")
        result["affects"] = node.get("affects")
        result["work_items"] = [{"id": r["from"], "status": model.nodes.get(r["from"], {}).get("status")} for r in model.relations if r["type"] == "addresses" and r["to"] == resolved]
        result["blocked_by"] = [r["to"] for r in model.relations if r["type"] == "blocked_by" and r["from"] == resolved]
        result["evidence"] = [{"id": e, "result": model.nodes[e].get("result")} for e in node.get("evidence") or [] if e in model.nodes]
    result["paths"] = _walk(model, resolved, TRACE_TYPES, depth, outgoing=True)
    return result


def impact(model: Model, node_id: str, depth: int = 3) -> dict[str, Any]:
    resolved, successors, note = model.resolve(node_id)
    if resolved is None:
        return {"id": node_id, "resolved": False, "note": note, "successors": successors}
    consumers = _walk(model, resolved, INCOMING_IMPACT, depth, outgoing=False)
    affected = sorted({p["node"] for p in consumers})
    descendants = _descendants(model, resolved)
    claims = []
    for evidence_id, evidence in model.nodes.items():
        if evidence.get("kind") not in ("evidence", "assessment"):
            continue
        subjects = set(evidence.get("subjects") or [])
        touched = subjects & (set(affected) | {resolved} | descendants)
        if touched:
            claims.append({"id": evidence_id, "result": evidence.get("result"), "subjects": sorted(touched), "flag": "reassess when the changed code path is within this evidence's dependency scope"})
    return {"id": resolved, "consumers": consumers, "affected_entities": affected, "contained_descendants": sorted(descendants), "claims_to_reassess": claims}


def _descendants(model: Model, node_id: str) -> set[str]:
    result: set[str] = set()
    queue = deque([node_id])
    while queue:
        current = queue.popleft()
        for child in model.children.get(current, []):
            if child not in result:
                result.add(child)
                queue.append(child)
    return result


def _walk(model: Model, start: str, types: tuple[str, ...], depth: int, *, outgoing: bool) -> list[dict[str, Any]]:
    results = []
    seen = {start}
    frontier = [(start, [])]
    for _ in range(depth):
        next_frontier = []
        for node_id, path in frontier:
            for relation in model.relations:
                if relation.get("type") not in types:
                    continue
                source, target = str(relation.get("from")), str(relation.get("to"))
                if outgoing and source == node_id:
                    other = target
                elif not outgoing and target == node_id:
                    other = source
                else:
                    continue
                if other in seen or other not in model.nodes:
                    continue
                seen.add(other)
                explanation = path + [f"{source} -{relation['type']}-> {target}"]
                results.append({"node": other, "kind": model.nodes[other]["kind"], "status": model.nodes[other].get("status"), "via": explanation})
                next_frontier.append((other, explanation))
        frontier = next_frontier
    return results


def _problems_touching(model: Model, node_id: str) -> list[dict[str, Any]]:
    scope = {node_id} | set(model.ancestors(node_id))
    found = []
    for problem_id, node in model.nodes.items():
        if node.get("kind") != "problem":
            continue
        targets = {node.get("target")} | set(node.get("affects") or [])
        if targets & scope:
            found.append({"id": problem_id, "state": node.get("state"), "target": node.get("target")})
    return found


def context_packet(model: Model, node_id: str, task: str | None = None) -> dict[str, Any]:
    resolved, successors, note = model.resolve(node_id)
    if resolved is None:
        return {"target": node_id, "resolved": False, "note": note, "successors": successors}
    node = model.nodes[resolved]
    outgoing, incoming = model.relations_of(resolved)
    scope = {resolved} | _descendants(model, resolved)
    problems = _problems_touching(model, resolved) + [p for d in scope - {resolved} for p in _problems_touching(model, d)]
    problems = {p["id"]: p for p in problems}
    work_items = []
    for issue_id, issue in model.nodes.items():
        if issue.get("subkind") != "roadmap_issue" or issue.get("status") not in model.schema.vocab["active_work_statuses"]:
            continue
        mapping = issue.get("mapping") or {}
        targets = {mapping.get("target")} | set(mapping.get("affects") or [])
        if targets & scope:
            work_items.append({"id": issue_id, "status": issue.get("status"), "priority": issue.get("priority"), "next": issue.get("next_excerpt")})
    evidence = []
    for evidence_id, record in model.nodes.items():
        if record.get("kind") in ("evidence", "assessment") and set(record.get("subjects") or []) & scope:
            evidence.append({"id": evidence_id, "layer": record.get("layer"), "result": record.get("result"), "as_of": record.get("as_of"), "claim": excerpt(record.get("claim"), 160), "location": record.get("location"), "rejected": record.get("rejected", False)})
    gates = []
    for problem_id in problems:
        gates.append({"problem": problem_id, "closure_conditions": model.nodes[problem_id].get("closure_conditions")})
    for workflow_id, spec in model.paths.items():
        if set(spec.get("gates") or []) or workflow_id in scope:
            if spec.get("acceptance"):
                gates.append({"workflow": workflow_id, "acceptance": spec["acceptance"]})
    uncertainty = [d for d in model.diagnostics if d["subject"] in scope or d["subject"] in problems]
    files = set()
    for member in scope:
        record = model.nodes[member]
        if record.get("path"):
            files.add(record["path"])
        for entry in record.get("entrypoints") or []:
            files.add(entry)
        for ref in record.get("source_refs") or []:
            files.add(ref.get("path"))
    sources = []
    for spec in model.sources.get("imports", []):
        if spec["id"] == node.get("source") or any(model.nodes[m].get("source") == spec["id"] for m in scope):
            sources.append({"id": spec["id"], "path": spec.get("path"), "authority": spec.get("authority")})
    packet = {
        "schema": "metaclaw.system-model-context/1",
        "generated_at": now_iso(),
        "task": task,
        "target": {"id": resolved, "kind": node.get("kind"), "subkind": node.get("subkind"), "title": node.get("title"), "summary": node.get("summary"), "status": node.get("status"), "origin": node.get("origin"), "path": node.get("path")},
        "ancestors": model.ancestors(resolved),
        "children": bounded(model.children.get(resolved, []), 25),
        "neighbors": {
            "outgoing": bounded([{"type": r["type"], "to": r["to"], "status": r.get("status", "verified")} for r in outgoing], 30),
            "incoming": bounded([{"type": r["type"], "from": r["from"], "status": r.get("status", "verified")} for r in incoming], 30),
        },
        "interfaces": bounded(sorted({r["to"] for r in outgoing if r["type"] in ("exposes", "uses", "consumes") and model.nodes.get(r["to"], {}).get("kind") == "interface"} | {r["from"] for r in incoming if r["type"] == "exposes"}), 20),
        "runtime_scope": bounded(sorted({r["to"] for r in outgoing if r["type"] == "runs_on"} | {e["runtime_profile"] for e in model.support if e["workflow"] in scope}), 10),
        "workflows": bounded(sorted(w for w in model.paths if any(m in scope for stage in model.paths[w].get("stages") or [] for m in stage.get("nodes") or [])), 15),
        "open_problems": bounded(sorted(problems.values(), key=lambda p: p["id"]), 20),
        "active_work_items": bounded(sorted(work_items, key=lambda w: w["id"]), 25),
        "acceptance_gates": bounded(gates, 20),
        "evidence": bounded(sorted(evidence, key=lambda e: e["id"]), 25),
        "uncertainty": bounded(sorted(uncertainty, key=lambda d: (d["code"], d["subject"])), 25),
        "authoritative_sources": bounded(sources, 15),
        "proposed_file_scope": bounded(sorted(f for f in files if f), 40),
        "binding": {"git": {k: v for k, v in git_binding().items() if k not in ("dirty_paths", "dirty_lines")}, "model_files": model.loaded_files, "source_files": bounded(model.source_files, 60)},
        "notes": ["Evidence entries are summaries; open the location for detail. Origins inferred/reported/unknown are not established facts.",
                  "Binding identity is hash-free: git HEAD plus dirty-entry count plus (bytes, modified) pairs."],
    }
    dirty = git_binding().get("dirty_paths") or []
    packet["binding"]["dirty_paths_in_scope"] = bounded([p for p in dirty if any(p.startswith(f.rstrip('/')) for f in files if f)], 30)
    packet["task"] = packet.get("task")
    packet["lifecycle"] = task_context(model, component_id=_owning_registry_component(model, resolved), dirty=git_binding().get("dirty_lines") or [])
    return packet


# ---------------------------------------------------------------------------
# Reorganize (migrations)
# ---------------------------------------------------------------------------

def _overlay_documents() -> dict[Path, dict[str, Any]]:
    return {path: load_yaml(path) for path in sorted(OVERLAY_DIR.glob("*.yaml"))}


def _replace_ids(value: Any, mapping: dict[str, str]) -> Any:
    if isinstance(value, str):
        return mapping.get(value, value)
    if isinstance(value, list):
        return [_replace_ids(v, mapping) for v in value]
    if isinstance(value, dict):
        return {mapping.get(k, k) if isinstance(k, str) else k: _replace_ids(v, mapping) for k, v in value.items()}
    return value


def _find_node_document(documents: dict[Path, dict[str, Any]], node_id: str) -> tuple[Path, dict[str, Any]] | None:
    for path, document in documents.items():
        for node in document.get("nodes") or []:
            if node.get("id") == node_id:
                return path, node
    return None


def plan_migration(model: Model, plan: dict[str, Any]) -> dict[str, Any]:
    """Preflight and dry-run a migration plan; returns the diff and any refusals."""
    if plan.get("schema") != MIGRATION_ID:
        raise ModelError(f"migration plan must declare schema: {MIGRATION_ID}")
    for field in ("id", "reason"):
        if not plan.get(field):
            raise ModelError(f"migration plan lacks {field}")
    documents = _overlay_documents()
    refusals, changes, aliases_new, rename_map = [], [], {}, {}
    for operation in plan.get("operations") or []:
        op = operation.get("op")
        target = operation.get("id")
        location = _find_node_document(documents, target) if target else None
        placed = target in model.placements if target else False
        exists = target in model.nodes if target else False
        if op == "reparent":
            new_parent = operation.get("new_parent")
            if not exists:
                refusals.append(f"reparent: {target} does not exist")
            elif new_parent not in model.nodes and new_parent not in model.aliases:
                refusals.append(f"reparent: new parent {new_parent} does not exist")
            elif not (location or placed):
                refusals.append(f"reparent: {target} is imported and has no placement; add a placement first")
            elif new_parent in _descendants(model, target) or new_parent == target:
                refusals.append(f"reparent: {new_parent} is inside {target} (containment cycle)")
            else:
                old_parent = model.nodes[target].get("parent")
                if old_parent == new_parent:
                    changes.append({"op": op, "id": target, "no_op": True})
                else:
                    changes.append({"op": op, "id": target, "old_parent": old_parent, "new_parent": new_parent, "identity_preserved": True})
        elif op == "rename":
            new_id = operation.get("new_id")
            if not new_id or not NODE_ID.match(new_id):
                refusals.append(f"rename: invalid new id {new_id}")
            elif target in model.aliases and model.aliases[target].get("successors") == [new_id]:
                changes.append({"op": op, "id": target, "new_id": new_id, "no_op": True, "note": "already applied"})
            elif not exists:
                refusals.append(f"rename: {target} does not exist")
            elif new_id in model.nodes or new_id in model.aliases:
                refusals.append(f"rename: {new_id} already exists or is a retired alias (never reuse a retired id)")
            elif target in model.imported_ids and not location:
                refusals.append(f"rename: {target} is imported from {model.imported_ids[target]}; rename it in that authoritative source, then update placements")
            elif new_id.split(":", 1)[0] != target.split(":", 1)[0]:
                refusals.append("rename: id prefix (kind) must not change; use split/merge with a new node instead")
            else:
                rename_map[target] = new_id
                aliases_new[target] = {"kind": "rename", "successors": [new_id], "migration": plan["id"], "reason": plan["reason"]}
                changes.append({"op": op, "id": target, "new_id": new_id, "references_updated": "all overlay references"})
        elif op == "merge":
            into, members = operation.get("into"), operation.get("ids") or []
            if into not in model.nodes:
                refusals.append(f"merge: target {into} does not exist")
            for member in members:
                if member == into:
                    refusals.append("merge: cannot merge a node into itself")
                elif member in model.aliases and model.aliases[member].get("successors") == [into]:
                    changes.append({"op": op, "id": member, "into": into, "no_op": True, "note": "already applied"})
                elif member not in model.nodes:
                    refusals.append(f"merge: {member} does not exist")
                elif member in model.imported_ids and not _find_node_document(documents, member):
                    refusals.append(f"merge: {member} is imported; retire it in its authoritative source first")
                else:
                    rename_map[member] = into
                    aliases_new[member] = {"kind": "merge", "successors": [into], "migration": plan["id"], "reason": plan["reason"]}
                    changes.append({"op": op, "id": member, "into": into, "references_updated": "all overlay references", "predecessor_recorded": True})
        elif op == "split":
            successors = operation.get("successors") or []
            if not exists:
                if target in model.aliases and model.aliases[target].get("kind") == "split":
                    changes.append({"op": op, "id": target, "no_op": True, "note": "already applied"})
                else:
                    refusals.append(f"split: {target} does not exist")
            elif len(successors) < 2:
                refusals.append("split: needs at least two successors")
            elif target in model.imported_ids and not location:
                refusals.append(f"split: {target} is imported; split it in its authoritative source first")
            else:
                for successor in successors:
                    if not isinstance(successor, dict) or not successor.get("id") or not NODE_ID.match(successor["id"]):
                        refusals.append(f"split: successor record invalid: {successor}")
                    elif successor["id"] in model.nodes or successor["id"] in model.aliases:
                        refusals.append(f"split: successor {successor['id']} already exists")
                retargets = operation.get("retarget") or {}
                aliases_new[target] = {"kind": "split", "successors": [s.get("id") for s in successors if isinstance(s, dict)], "migration": plan["id"], "reason": plan["reason"]}
                changes.append({"op": op, "id": target, "successors": aliases_new[target]["successors"], "explicit_retargets": retargets,
                                "ambiguity": "references without an explicit retarget keep the old id, which validate reports as ambiguous until retargeted"})
        elif op == "retire":
            if target in model.aliases and model.aliases[target].get("kind") == "retire":
                changes.append({"op": op, "id": target, "no_op": True, "note": "already applied"})
            elif not exists:
                refusals.append(f"retire: {target} does not exist")
            elif target in model.imported_ids and not location:
                refusals.append(f"retire: {target} is imported; remove it from its authoritative source and its placement instead")
            else:
                successor = operation.get("successor")
                aliases_new[target] = {"kind": "retire", "successors": [successor] if successor else [], "migration": plan["id"], "reason": operation.get("reason") or plan["reason"]}
                changes.append({"op": op, "id": target, "successor": successor, "tombstone": True})
        else:
            refusals.append(f"unknown operation {op!r}")
    return {"plan": plan["id"], "refusals": refusals, "changes": changes, "aliases": aliases_new, "rename_map": rename_map,
            "files": [identity(p) for p in documents]}


def apply_migration(model: Model, plan: dict[str, Any], preview: dict[str, Any], loaded_identities: list[dict[str, Any]]) -> dict[str, Any]:
    if preview["refusals"]:
        raise ModelError("migration refused: " + "; ".join(preview["refusals"]))
    current = {entry["path"]: entry for entry in (identity(p) for p in sorted(OVERLAY_DIR.glob("*.yaml")))}
    for recorded in loaded_identities:
        now = current.get(recorded["path"])
        if now is None or now.get("bytes") != recorded.get("bytes") or now.get("modified") != recorded.get("modified"):
            raise ModelError(f"concurrent edit detected: {recorded['path']} changed since the model was loaded; reload and retry")
    documents = _overlay_documents()
    rename_map = preview["rename_map"]
    effective = [c for c in preview["changes"] if not c.get("no_op")]
    if not effective:
        return {"applied": False, "note": "nothing to apply (idempotent)"}
    for change in effective:
        if change["op"] == "reparent":
            found = _find_node_document(documents, change["id"])
            if found:
                found[1]["parent"] = change["new_parent"]
            else:
                for document in documents.values():
                    placements = document.get("placements") or {}
                    if change["id"] in placements:
                        placements[change["id"]]["parent"] = change["new_parent"]
        elif change["op"] == "split":
            found = _find_node_document(documents, change["id"])
            path, old = found  # validated in plan
            document = documents[path]
            document["nodes"] = [n for n in document["nodes"] if n.get("id") != change["id"]]
            for successor in [s for s in plan["operations"] if s.get("op") == "split" and s.get("id") == change["id"]][0]["successors"]:
                record = {k: v for k, v in old.items() if k not in ("id", "provenance")}
                record.update(successor)
                record["predecessor"] = change["id"]
                document["nodes"].append(record)
            for old_ref, new_ref in (change.get("explicit_retargets") or {}).items():
                for other in documents.values():
                    other.update(_replace_ids({k: v for k, v in other.items() if k != "aliases"}, {old_ref: new_ref}))
        elif change["op"] == "retire":
            found = _find_node_document(documents, change["id"])
            if found:
                path, _ = found
                documents[path]["nodes"] = [n for n in documents[path]["nodes"] if n.get("id") != change["id"]]
            for document in documents.values():
                (document.get("placements") or {}).pop(change["id"], None)
    if rename_map:
        for path in list(documents):
            document = documents[path]
            aliases = document.get("aliases")
            replaced = _replace_ids({k: v for k, v in document.items() if k != "aliases"}, rename_map)
            if aliases is not None:
                replaced["aliases"] = aliases
            documents[path] = replaced
        for document in documents.values():
            nodes = document.get("nodes") or []
            merged_targets = {new for old, new in rename_map.items() if any(c.get("op") == "merge" and c.get("id") == old for c in effective)}
            document["nodes"] = [n for n in nodes if not (n.get("id") in merged_targets and n.get("predecessor_of_merge"))]
        # a merged member's own record is retired: remove records whose id is now duplicated with the merge target
        for document in documents.values():
            seen = set()
            kept = []
            for node in document.get("nodes") or []:
                if node.get("id") in seen and node.get("id") in rename_map.values():
                    continue
                seen.add(node.get("id"))
                kept.append(node)
            document["nodes"] = kept
    alias_path = OVERLAY_DIR / "aliases.yaml"
    alias_document = documents.get(alias_path) or {"schema": OVERLAY_ID, "aliases": {}}
    alias_document.setdefault("aliases", {})
    alias_document["aliases"].update(preview["aliases"])
    documents[alias_path] = alias_document
    for path, document in documents.items():
        atomic_write(path, dumps(document))
    record = {
        "schema": "metaclaw.system-model-migration-record/1", "migration": plan["id"], "applied_at": now_iso(), "reason": plan["reason"],
        "old_model_identity": loaded_identities, "new_model_identity": [identity(p) for p in sorted(OVERLAY_DIR.glob("*.yaml"))],
        "affected_entities": sorted({c["id"] for c in effective} | set(preview["aliases"])), "mapping": preview["aliases"], "changes": effective,
        "reference_update_plan": "rename/merge references rewritten across overlay files; split references keep the old id until explicitly retargeted; retired ids become tombstones",
        "compatibility": plan.get("compatibility", "Model-only change; no public import, external identifier, persisted data or runtime behavior changed."),
        "validation": "run: python scripts/system_model.py validate --strict && python scripts/system_model.py check",
        "recovery": "restore docs/system-model/model/*.yaml from git (git checkout -- docs/system-model/model) or apply the inverse operations listed in changes; the applied record stays for history",
    }
    record_path = MIGRATIONS_DIR / "applied" / f"{plan['id']}.yaml"
    atomic_write(record_path, dumps(record))
    return {"applied": True, "record": rel(record_path), "changes": effective}


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

def write_checkpoint(model: Model, note: str | None) -> Path:
    """Record identities, counts and the gate result of the state that was actually checked.

    The verification block is `passed` only when the strict gate passes right now; an interrupted
    or failing task therefore never leaves apparently verified completion metadata behind.
    """
    existing = load_yaml(CHECKPOINT_PATH) if CHECKPOINT_PATH.exists() else {}
    groups = classify_diagnostics(model.diagnostics, load_debt())
    binding = git_binding()
    result = gate(strict=True)
    document = {
        "schema": "metaclaw.system-model-checkpoint/1", "kind": "execution", "updated_at": now_iso(),
        "git": {k: v for k, v in binding.items() if k not in ("dirty_paths", "dirty_lines")},
        "model_files": model.loaded_files, "source_files": model.source_files,
        "node_count": len(model.nodes), "relation_count": len(model.relations),
        "diagnostics": {k: len(v) for k, v in groups.items()},
        "verification": {
            "status": "passed" if result["ok"] else "failed", "checked_at": now_iso(), "git_head": binding.get("head"),
            "dirty_entries": binding.get("dirty_entries"), "failures": bounded(result["failures"], 20),
            "scope": "strict system-model gate and generated-view currency only; not runtime, solver, convergence or scientific evidence",
        },
        "completed_slices": existing.get("completed_slices") or [],
        "pending_queue": existing.get("pending_queue") or [],
        "decisions": existing.get("decisions") or [],
        "unresolved_ambiguities": existing.get("unresolved_ambiguities") or [],
        "next_actions": existing.get("next_actions") or [],
        "notes": ((existing.get("notes") or []) + ([note] if note else []))[-20:],
    }
    atomic_write(CHECKPOINT_PATH, dumps(document))
    return CHECKPOINT_PATH


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _emit(value: Any, as_json: bool) -> None:
    sys.stdout.write(json.dumps(value, indent=2, ensure_ascii=False) if as_json else dumps(value))
    if not as_json:
        sys.stdout.write("\n")


def _print_diagnostics(groups: dict[str, list[dict[str, Any]]], verbose: bool) -> None:
    for name in ("errors", "queue", "pre_existing", "warnings"):
        items = groups[name]
        print(f"{name}: {len(items)}")
        if verbose or name == "errors":
            for item in sorted(items, key=lambda d: (d["code"], d["subject"]))[: (None if verbose else 40)]:
                print(f"  - [{item['code']}] {item['subject']}: {item['message']}")


def main(argv: Iterable[str] | None = None) -> int:
    _utf8_stdout()
    parser = argparse.ArgumentParser(description="MetaClaw system model tooling (standard library only).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inventory", help="compare authoritative sources with the model; report coverage, unclassified entities and drift")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("validate", help="schema, references, typing, mapping coverage, gate bindings and cycle rules")
    p.add_argument("--strict", action="store_true", help="exit 1 on errors or new queue items beyond debt.yaml")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--json", action="store_true")
    for name in ("show", "trace", "impact", "context"):
        p = sub.add_parser(name)
        p.add_argument("node_id")
        p.add_argument("--depth", type=int, default=3)
        p.add_argument("--json", action="store_true")
        if name == "context":
            p.add_argument("--task", help="what the future session intends to do")
            p.add_argument("--out", type=Path, help="write the packet to a file instead of stdout")
    p = sub.add_parser("render", help="regenerate deterministic views under docs/system-model/generated")
    p.add_argument("--out-dir", type=Path, default=GENERATED_DIR)
    p = sub.add_parser("check", help="fail when generated views are stale (no files modified)")
    p.add_argument("--out-dir", type=Path, default=GENERATED_DIR)
    p = sub.add_parser("reorganize", help="validate a migration plan, show the dry-run diff, and apply it with --apply")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--apply", action="store_true")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("checkpoint", help="refresh docs/system-model/checkpoints/CHECKPOINT.yaml identities, counts and the gate result")
    p.add_argument("--note")
    p = sub.add_parser("reconcile", help="apply deterministic placements and owner-column mappings that the authoritative sources justify; list what still needs a decision")
    p.add_argument("--apply", action="store_true", help="write the proposals (record-scoped appends), validate, revert on new errors, re-render views")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("task", help="print the model context slice for a component or roadmap row (what repo_context.py --path/--issue shows)")
    p.add_argument("--component", help="registry component id")
    p.add_argument("--issue", help="roadmap row id such as HARP-002")
    p.add_argument("--json", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        model = build_model()
        groups = classify_diagnostics(model.diagnostics, load_debt())
        if args.command == "inventory":
            report = inventory(model)
            if args.json:
                _emit(report, True)
            else:
                sys.stdout.write(render_inventory(model))
            return 0
        if args.command == "validate":
            if args.json:
                _emit({k: v for k, v in groups.items()}, True)
            else:
                _print_diagnostics(groups, args.verbose)
                print(f"nodes: {len(model.nodes)}; relations: {len(model.relations)}; sources: {len(model.source_files)}")
            failed = bool(groups["errors"]) or (args.strict and bool(groups["queue"]))
            return 1 if failed else 0
        if args.command in ("show", "trace", "impact"):
            function = {"show": show_node, "trace": trace, "impact": impact}[args.command]
            result = function(model, args.node_id) if args.command == "show" else function(model, args.node_id, args.depth)
            _emit(result, args.json)
            return 0 if result.get("resolved", True) else 1
        if args.command == "context":
            packet = context_packet(model, args.node_id, args.task)
            if args.out:
                atomic_write(args.out, dumps(packet))
                print(f"context packet written: {rel(args.out)}")
            else:
                _emit(packet, args.json)
            return 0 if packet.get("resolved", True) else 1
        if args.command in ("render", "check"):
            views = render_views(model)
            stale = []
            for name, text in views.items():
                target = args.out_dir / name
                current = read_text(target) if target.exists() else None
                if args.command == "render":
                    if current != text:
                        atomic_write(target, text)
                        print(f"wrote {rel(target)}")
                elif current != text:
                    stale.append(rel(target))
            if args.command == "check":
                if stale:
                    print("stale generated views: " + ", ".join(stale))
                    return 1
                print(f"generated views current ({len(views)} files)")
            return 0
        if args.command == "reorganize":
            plan = load_yaml(args.plan)
            preview = plan_migration(model, plan)
            if args.apply:
                result = apply_migration(model, plan, preview, model.loaded_files)
                _emit(result, args.json)
                after = build_model()
                after_groups = classify_diagnostics(after.diagnostics, load_debt())
                print(f"post-apply validation: errors {len(after_groups['errors'])}, queue {len(after_groups['queue'])}")
                return 1 if after_groups["errors"] else 0
            _emit(preview, args.json)
            return 1 if preview["refusals"] else 0
        if args.command == "checkpoint":
            path = write_checkpoint(model, args.note)
            status = load_yaml(path).get("verification", {}).get("status")
            print(f"checkpoint written: {rel(path)} (verification {status})")
            return 0 if status == "passed" else 1
        if args.command == "reconcile":
            proposals = reconcile_proposals(model)
            if args.apply:
                result = apply_reconcile(model, proposals)
                result["undecided"] = proposals["undecided"]
                _emit(result, args.json)
                return 1 if proposals["undecided"] else 0
            _emit(proposals, args.json)
            return 0
        if args.command == "task":
            issue_id = f"issue:{args.issue}" if args.issue and not args.issue.startswith("issue:") else args.issue
            context = task_context(model, component_id=args.component, issue_id=issue_id, dirty=git_binding().get("dirty_lines") or [])
            if args.json:
                _emit(context, True)
            else:
                print("\n".join(format_task_context(context)))
            return 0 if context.get("scope") else 1
    except ModelError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
