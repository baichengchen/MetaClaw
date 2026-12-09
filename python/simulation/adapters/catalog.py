"""Read-only validation and reporting for solver-adapter lifecycle metadata."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

from metaclaw_core import yaml_io


CATALOG_SCHEMA = "metaclaw.solver-adapter-catalog/1.0"
REPORT_SCHEMA = "metaclaw.solver-adapter-catalog-report/1.0"
MAX_CATALOG_BYTES = 1024 * 1024
MAX_ADAPTERS = 128
MODULE_RE = re.compile(r"^[a-z][a-z0-9_]*\.py$")
ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,79}$")
ALLOWED_ROLES = {"adapter", "interface"}
ALLOWED_MATURITY = {
    "active_externally_gated",
    "experimental",
    "experimental_parallel",
    "externally_gated",
    "stable_contract",
}
IMPLEMENTATION_FILES = {
    "base.py",
    "comsol_adapter.py",
    "hfss_adapter.py",
    "hfss_adapter_v2.py",
    "sionna_adapter.py",
}


class AdapterCatalogError(RuntimeError):
    """Expected catalog or repository consistency failure."""


def load_catalog(path: Path) -> dict[str, Any]:
    try:
        value = yaml_io.read_yaml(path.expanduser(), max_bytes=MAX_CATALOG_BYTES)
    except (OSError, yaml_io.YamlError) as exc:
        raise AdapterCatalogError(f"catalog YAML is invalid: {exc}") from exc
    if not isinstance(value, dict):
        raise AdapterCatalogError("catalog must contain a YAML mapping")
    return value


def _packaged_modules(runtime_files_path: Path) -> set[str]:
    text = runtime_files_path.read_text(encoding="utf-8")
    return set(re.findall(r'"simulation/adapters/([a-z0-9_]+\.py)"', text))


def _selected_modules(selection_path: Path) -> set[str]:
    text = selection_path.read_text(encoding="utf-8")
    return set(re.findall(r"from adapters\.([a-z0-9_]+) import", text))


def validate_catalog(
    catalog: Mapping[str, Any],
    *,
    adapters_root: Path,
    runtime_files_path: Path,
    selection_path: Path,
) -> dict[str, Any]:
    """Validate declared classifications against files, packaging, and selection."""

    errors: list[str] = []
    if catalog.get("schema") != CATALOG_SCHEMA:
        errors.append(f"schema must equal {CATALOG_SCHEMA!r}")
    raw_adapters = catalog.get("adapters")
    if not isinstance(raw_adapters, list) or not 1 <= len(raw_adapters) <= MAX_ADAPTERS:
        errors.append(f"adapters must contain 1..{MAX_ADAPTERS} records")
        raw_adapters = []
    seen_ids: set[str] = set()
    seen_modules: set[str] = set()
    entries: list[dict[str, Any]] = []
    packaged = _packaged_modules(runtime_files_path)
    selected = _selected_modules(selection_path)
    for index, raw_entry in enumerate(raw_adapters):
        entry_errors: list[str] = []
        if not isinstance(raw_entry, dict):
            errors.append(f"adapters[{index}] must be an object")
            continue
        expected_fields = {
            "id",
            "module",
            "engine",
            "role",
            "variant_group",
            "maturity",
            "runtime_packaged",
            "runtime_selected",
            "execution_evidence_scope",
            "scientific_validity_scope",
        }
        if set(raw_entry) != expected_fields:
            entry_errors.append("fields must match the exact catalog contract")
        adapter_id = raw_entry.get("id")
        module = raw_entry.get("module")
        if not isinstance(adapter_id, str) or not ID_RE.fullmatch(adapter_id):
            entry_errors.append("id has invalid syntax")
        elif adapter_id in seen_ids:
            entry_errors.append(f"duplicate id: {adapter_id}")
        else:
            seen_ids.add(adapter_id)
        if not isinstance(module, str) or not MODULE_RE.fullmatch(module):
            entry_errors.append("module has invalid syntax")
        elif module in seen_modules:
            entry_errors.append(f"duplicate module: {module}")
        else:
            seen_modules.add(module)
        if raw_entry.get("role") not in ALLOWED_ROLES:
            entry_errors.append("role is unsupported")
        if raw_entry.get("maturity") not in ALLOWED_MATURITY:
            entry_errors.append("maturity is unsupported")
        for field in ("runtime_packaged", "runtime_selected"):
            if not isinstance(raw_entry.get(field), bool):
                entry_errors.append(f"{field} must be boolean")
        for field in ("execution_evidence_scope", "scientific_validity_scope"):
            value = raw_entry.get(field)
            if not isinstance(value, str) or not value.strip() or len(value) > 500:
                entry_errors.append(f"{field} must be nonempty bounded text")
        if isinstance(module, str):
            source_path = adapters_root / module
            if source_path.is_symlink() or not source_path.is_file():
                entry_errors.append(f"module file is missing or link-backed: {module}")
                digest = None
                size = None
            else:
                raw = source_path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                size = len(raw)
            actual_packaged = module in packaged
            if raw_entry.get("runtime_packaged") is not actual_packaged:
                entry_errors.append(
                    f"runtime_packaged={raw_entry.get('runtime_packaged')!r} but packaging policy is {actual_packaged}"
                )
            module_stem = Path(module).stem
            actual_selected = module_stem in selected
            if raw_entry.get("runtime_selected") is not actual_selected:
                entry_errors.append(
                    f"runtime_selected={raw_entry.get('runtime_selected')!r} but adapter selection is {actual_selected}"
                )
            if module.endswith("_v2.py") and (
                raw_entry.get("maturity") != "experimental_parallel"
                or raw_entry.get("runtime_packaged") is not False
                or raw_entry.get("runtime_selected") is not False
            ):
                entry_errors.append("parallel *_v2.py adapters must remain unselected, unpackaged, and experimental")
        else:
            digest = None
            size = None
        entries.append(
            {
                **dict(raw_entry),
                "size_bytes": size,
                "sha256": digest,
                "valid": not entry_errors,
                "errors": entry_errors,
            }
        )
        errors.extend(f"{adapter_id or index}: {item}" for item in entry_errors)
    missing = sorted(IMPLEMENTATION_FILES - seen_modules)
    unexpected = sorted(seen_modules - IMPLEMENTATION_FILES)
    if missing:
        errors.append("catalog is missing implementation files: " + ", ".join(missing))
    if unexpected:
        errors.append("catalog declares unexpected implementation files: " + ", ".join(unexpected))
    return {
        "schema": REPORT_SCHEMA,
        "valid": not errors,
        "adapter_count": len(entries),
        "runtime_packaged_count": sum(entry.get("runtime_packaged") is True for entry in entries),
        "runtime_selected_count": sum(entry.get("runtime_selected") is True for entry in entries),
        "experimental_parallel_count": sum(entry.get("maturity") == "experimental_parallel" for entry in entries),
        "errors": errors,
        "adapters": entries,
    }


def default_report(catalog_path: Path | None = None) -> dict[str, Any]:
    adapters_root = Path(__file__).resolve().parent
    repository_root = adapters_root.parents[2]
    return validate_catalog(
        load_catalog(catalog_path or adapters_root / "catalog.yaml"),
        adapters_root=adapters_root,
        runtime_files_path=repository_root / "scripts" / "python-runtime-files.js",
        selection_path=adapters_root.parent / "simir" / "adapter_selection.py",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path)
    args = parser.parse_args(argv)
    try:
        report = default_report(args.catalog)
        print(yaml_io.dumps(report, sort_keys=True), end="")
    except (OSError, AdapterCatalogError) as exc:
        print(f"adapter catalog failed: {exc}", file=sys.stderr)
        return 2
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
