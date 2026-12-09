#!/usr/bin/env python3
"""Validate the non-executable MetaClaw fundamental-limits seed registry."""

from __future__ import annotations

import argparse
try:
    from scripts import yaml_data as yaml_io
except ImportError:
    import yaml_data as yaml_io
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA = "metaclaw.fundamental-limits-seed-registry/2.0"
VERSION = "2.0.0"
EXPECTED_ENTRY_COUNT = 80
ALLOWED_EPISTEMIC_CLASSES = {
    "HARD_LAW",
    "CONDITIONAL_THEOREM",
    "CONSTITUTIVE_MODEL",
    "ASYMPTOTIC_SCALING",
    "EMPIRICAL_SCALING",
    "NUMERICAL_CONDITION",
    "HEURISTIC",
}
ALLOWED_DOMAINS = {
    "cross_domain",
    "electromagnetics_photonics",
    "thermodynamics_heat",
    "fluid_mechanics",
    "mechanics_materials",
    "controls_inverse_problems",
    "information_computation",
    "multiphysics",
}
ALLOWED_CHECKABILITY_CODES = {"C0", "C1", "C2", "C3", "C4"}
REQUIRED_ENTRY_FIELDS = {
    "id",
    "domain",
    "epistemic_class",
    "statement",
    "required_inputs",
    "checkability",
    "trap",
    "source_links",
}
ID_RE = re.compile(r"^(?:X|EM|TH|FL|ME|CI|CS|MP)-\d{2}$")
CATALOG_ID_RE = re.compile(
    r"^\| ((?:X|EM|TH|FL|ME|CI|CS|MP)-\d{2}) \| `[^`]+` \|",
    re.MULTILINE,
)


def validate_registry(
    registry: Mapping[str, Any], catalog_text: str
) -> list[str]:
    """Return deterministic validation errors; an empty list means valid."""

    errors: list[str] = []
    if registry.get("schema") != SCHEMA:
        errors.append(f"schema must be {SCHEMA!r}")
    if registry.get("version") != VERSION:
        errors.append(f"version must be {VERSION!r}")
    if registry.get("executable") is not False:
        errors.append("registry must declare executable=false")

    entries = registry.get("entries")
    if not isinstance(entries, list):
        return errors + ["entries must be a list"]
    if len(entries) != EXPECTED_ENTRY_COUNT:
        errors.append(
            f"entry count must be exactly {EXPECTED_ENTRY_COUNT}, found {len(entries)}"
        )
    if registry.get("entry_count") != len(entries):
        errors.append("entry_count metadata must equal len(entries)")

    identifiers: list[str] = []
    for index, raw_entry in enumerate(entries):
        location = f"entries[{index}]"
        if not isinstance(raw_entry, Mapping):
            errors.append(f"{location} must be an object")
            continue
        missing = sorted(REQUIRED_ENTRY_FIELDS - raw_entry.keys())
        if missing:
            errors.append(f"{location} missing fields: {', '.join(missing)}")

        identifier = raw_entry.get("id")
        if not isinstance(identifier, str) or not ID_RE.fullmatch(identifier):
            errors.append(f"{location}.id is not a stable limit identifier")
        else:
            identifiers.append(identifier)

        if raw_entry.get("domain") not in ALLOWED_DOMAINS:
            errors.append(f"{location}.domain is not allowed")
        if raw_entry.get("epistemic_class") not in ALLOWED_EPISTEMIC_CLASSES:
            errors.append(f"{location}.epistemic_class is not allowed")
        for field in ("statement", "required_inputs", "trap"):
            if not isinstance(raw_entry.get(field), str) or not raw_entry[field].strip():
                errors.append(f"{location}.{field} must be a non-empty string")

        checkability = raw_entry.get("checkability")
        if not isinstance(checkability, Mapping):
            errors.append(f"{location}.checkability must be an object")
        else:
            codes = checkability.get("codes")
            if not isinstance(codes, list) or not codes:
                errors.append(f"{location}.checkability.codes must be non-empty")
            elif any(code not in ALLOWED_CHECKABILITY_CODES for code in codes):
                errors.append(f"{location}.checkability.codes contains an unknown code")
            if not isinstance(checkability.get("description"), str):
                errors.append(f"{location}.checkability.description must be a string")

        sources = raw_entry.get("source_links")
        if not isinstance(sources, list):
            errors.append(f"{location}.source_links must be a list")
        else:
            for source_index, source in enumerate(sources):
                source_location = f"{location}.source_links[{source_index}]"
                if not isinstance(source, Mapping):
                    errors.append(f"{source_location} must be an object")
                    continue
                if not isinstance(source.get("label"), str) or not source["label"]:
                    errors.append(f"{source_location}.label must be non-empty")
                url = source.get("url")
                if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                    errors.append(f"{source_location}.url must be HTTP(S)")

        if "executable_formula" in raw_entry or "evaluator" in raw_entry:
            errors.append(
                f"{location} duplicates executable logic; keep formula evaluators in code"
            )

    duplicates = sorted(
        identifier for identifier, count in Counter(identifiers).items() if count > 1
    )
    if duplicates:
        errors.append(f"duplicate IDs: {', '.join(duplicates)}")

    catalog_ids = CATALOG_ID_RE.findall(catalog_text)
    if len(catalog_ids) != EXPECTED_ENTRY_COUNT:
        errors.append(
            "source catalog must contain exactly "
            f"{EXPECTED_ENTRY_COUNT} limit rows, found {len(catalog_ids)}"
        )
    if identifiers != catalog_ids:
        missing = sorted(set(catalog_ids) - set(identifiers))
        extra = sorted(set(identifiers) - set(catalog_ids))
        errors.append(
            "registry IDs/order must match the Markdown catalog; "
            f"missing={missing}, extra={extra}"
        )

    return errors


def _load_json(path: Path) -> Mapping[str, Any]:
    if path.suffix.lower() not in {'.yaml', '.yml'}:
        raise ValueError('Current registry requires YAML2; original catalog remains separate')
    value = yaml_io.read_yaml(path)
    if not isinstance(value, Mapping):
        raise ValueError("registry root must be an object")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        default=root / "research" / "metaclaw_fundamental_limits_registry_v2.yaml",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=root / "research" / "metaclaw_fundamental_limits_catalog_2026-08-12.md",
    )
    args = parser.parse_args(argv)

    try:
        registry = _load_json(args.registry)
        catalog_text = args.catalog.read_text(encoding="utf-8")
    except (OSError, ValueError, ValueError) as exc:
        print(f"registry validation failed: {exc}", file=sys.stderr)
        return 1

    errors = validate_registry(registry, catalog_text)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1

    counts = Counter(entry["domain"] for entry in registry["entries"])
    summary = ", ".join(f"{name}={counts[name]}" for name in sorted(counts))
    print(
        f"validated {len(registry['entries'])} fundamental-limit seeds "
        f"against {args.catalog.name}: {summary}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
