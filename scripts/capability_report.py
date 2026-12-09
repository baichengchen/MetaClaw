"""Render deterministic audience views from the component capability registry."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
try:
    from scripts.yaml_data import loads, dumps, YamlError
except ImportError:
    from yaml_data import loads, dumps, YamlError
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


REPORT_SCHEMA = "metaclaw.component-status-report/1.0"
REGISTRY_SCHEMA = "metaclaw.repository-components/1.0"
MAX_REGISTRY_BYTES = 4 * 1024 * 1024
MAX_COMPONENTS = 1000
VIEW_NAMES = ("components", "operations", "roadmap", "evidence")
VIEW_OUTPUTS = {
    "components": "components.md",
    "evidence": "evidence-boundaries.md",
    "operations": "operations.md",
    "roadmap": "implementation-roadmap.md",
}
_VIEW_TITLES = {
    "components": "Component status index",
    "evidence": "Capability evidence boundaries",
    "operations": "Operational capability view",
    "roadmap": "Implementation roadmap view",
}


class CapabilityReportError(RuntimeError):
    """Expected registry or output-contract failure."""


def _without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CapabilityReportError(f"duplicate YAML key: {key}")
        result[key] = value
    return result


def load_registry(path: Path) -> tuple[dict[str, Any], str]:
    resolved = path.expanduser().resolve(strict=True)
    if resolved.is_symlink() or not resolved.is_file():
        raise CapabilityReportError(f"registry must be a non-symlink regular file: {resolved}")
    raw = resolved.read_bytes()
    if len(raw) > MAX_REGISTRY_BYTES:
        raise CapabilityReportError(f"registry exceeds the {MAX_REGISTRY_BYTES}-byte limit")
    # Git stores this text registry with LF line endings.
    raw = raw.replace(b"\r\n", b"\n")
    try:
        value = loads(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise CapabilityReportError("registry must be UTF-8") from exc
    except YamlError as exc:
        raise CapabilityReportError(f"registry YAML is invalid: {exc}") from exc
    if not isinstance(value, dict):
        raise CapabilityReportError("registry must contain a YAML object")
    if value.get("schema") != REGISTRY_SCHEMA:
        raise CapabilityReportError(f"unsupported registry schema: {value.get('schema')!r}")
    components = value.get("components")
    if not isinstance(components, list) or not components or len(components) > MAX_COMPONENTS:
        raise CapabilityReportError(f"registry components must contain 1..{MAX_COMPONENTS} records")
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for index, component in enumerate(components):
        if not isinstance(component, dict):
            raise CapabilityReportError(f"components[{index}] must be an object")
        for field in ("id", "path", "kind", "status", "summary"):
            if not isinstance(component.get(field), str) or not component[field].strip():
                raise CapabilityReportError(f"components[{index}].{field} must be nonempty text")
        for field in (
            "capability_docs",
            "current_capabilities",
            "entrypoints",
            "future",
            "needs_work",
        ):
            values = component.get(field)
            if not isinstance(values, list) or any(not isinstance(item, str) or not item.strip() for item in values):
                raise CapabilityReportError(f"components[{index}].{field} must be a string array")
        if component["id"] in seen_ids:
            raise CapabilityReportError(f"duplicate component id: {component['id']}")
        if component["path"] in seen_paths:
            raise CapabilityReportError(f"duplicate component path: {component['path']}")
        seen_ids.add(component["id"])
        seen_paths.add(component["path"])
    return value, hashlib.sha256(raw).hexdigest()


def build_report(registry: Mapping[str, Any], registry_sha256: str) -> dict[str, Any]:
    components = list(registry["components"])
    status_counts = Counter(str(component["status"]) for component in components)
    kind_counts = Counter(str(component["kind"]) for component in components)
    return {
        "schema": REPORT_SCHEMA,
        "registry_schema": registry["schema"],
        "registry_sha256": registry_sha256,
        "registry_updated": registry.get("updated"),
        "component_count": len(components),
        "status_counts": dict(sorted(status_counts.items())),
        "kind_counts": dict(sorted(kind_counts.items())),
        "components": components,
    }


def filter_report(
    report: Mapping[str, Any],
    *,
    component_selectors: Sequence[str] = (),
    statuses: Sequence[str] = (),
) -> dict[str, Any]:
    """Return a lossless, deterministic projection of matching components.

    A component selector is an exact registry component id or path. Repeated
    selectors and statuses are ORed within their field; the two fields are
    ANDed together. The registry digest always remains the digest of the full
    source registry rather than a digest invented for the projection.
    """

    if report.get("filters") is not None:
        raise CapabilityReportError("a filtered capability report cannot be filtered again")

    requested_components = tuple(sorted(set(component_selectors)))
    requested_statuses = tuple(sorted(set(statuses)))
    if not requested_components and not requested_statuses:
        return dict(report)

    components = list(report["components"])
    resolved_components: dict[str, Mapping[str, Any]] = {}
    for selector in requested_components:
        matches = [
            component
            for component in components
            if selector == component["id"] or selector == component["path"]
        ]
        if not matches:
            raise CapabilityReportError(
                f"unknown component filter {selector!r}; use an exact registry id or path"
            )
        if len(matches) > 1:
            matched_ids = ", ".join(str(component["id"]) for component in matches)
            raise CapabilityReportError(
                f"ambiguous component filter {selector!r}; it matches {matched_ids}"
            )
        component = matches[0]
        resolved_components[str(component["id"])] = component

    known_statuses = {str(component["status"]) for component in components}
    unknown_statuses = sorted(set(requested_statuses) - known_statuses)
    if unknown_statuses:
        raise CapabilityReportError(
            "unknown lifecycle status filter(s): " + ", ".join(unknown_statuses)
        )

    resolved_ids = set(resolved_components)
    matching = [
        component
        for component in components
        if (not resolved_ids or component["id"] in resolved_ids)
        and (not requested_statuses or component["status"] in requested_statuses)
    ]
    if not matching:
        raise CapabilityReportError("capability filters matched no components")

    filtered = dict(report)
    filtered["source_component_count"] = report["component_count"]
    filtered["component_count"] = len(matching)
    filtered["status_counts"] = dict(
        sorted(Counter(str(component["status"]) for component in matching).items())
    )
    filtered["kind_counts"] = dict(
        sorted(Counter(str(component["kind"]) for component in matching).items())
    )
    filtered["components"] = matching
    filtered["filters"] = {
        "component_ids": [
            str(component["id"])
            for component in components
            if component["id"] in resolved_ids
        ],
        "statuses": list(requested_statuses),
    }
    return filtered


def _escape_cell(value: Any) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return " ".join(text.split())


def _items(component: Mapping[str, Any], field: str) -> str:
    values = component.get(field, [])
    return "<br>".join(_escape_cell(value) for value in values) if values else "—"


def _path_items(component: Mapping[str, Any], field: str) -> str:
    values = component.get(field, [])
    return "<br>".join(f"`{_escape_cell(value)}`" for value in values) if values else "—"


def _view_header(report: Mapping[str, Any], view: str) -> list[str]:
    navigation = " · ".join(
        f"[{_VIEW_TITLES[name]}]({VIEW_OUTPUTS[name]})" for name in VIEW_NAMES
    )
    filters = report.get("filters")
    generated_notice = (
        (
            "<!-- Read-only filtered projection by scripts/capability_report.py "
            f"(--view {view}); not a canonical generated capability document. -->"
        )
        if filters is not None
        else (
            "<!-- Generated by scripts/capability_report.py "
            f"(--view {view}); edit registry.yaml, not this file. -->"
        )
    )
    lines = [
        generated_notice,
        f"# {_VIEW_TITLES[view]}",
        "",
        navigation,
        "",
        f"- Registry schema: `{report['registry_schema']}`",
        f"- Registry SHA-256: `{report['registry_sha256']}`",
        f"- Registry updated: `{report.get('registry_updated') or 'not recorded'}`",
    ]
    if filters is None:
        lines.extend([f"Registered components: **{report['component_count']}**", ""])
        return lines

    component_filter = ", ".join(filters["component_ids"]) or "all"
    status_filter = ", ".join(filters["statuses"]) or "all"
    lines.extend(
        [
            f"Registry components: **{report['source_component_count']}**  ",
            f"Matching components: **{report['component_count']}**  ",
            f"Component filters (resolved ids): `{_escape_cell(component_filter)}`  ",
            f"Lifecycle status filters: `{_escape_cell(status_filter)}`",
            "",
        ]
    )
    return lines


def _render_components(report: Mapping[str, Any]) -> str:
    lines = _view_header(report, "components")
    lines.extend(
        [
            "This complete index distinguishes implemented capabilities, planned work, and known gaps. A component's status does not imply native-solver, convergence, or scientific validation unless its own evidence contract says so.",
            "",
            "## Status counts",
            "",
            "| Status | Components |",
            "|---|---:|",
        ]
    )
    for status, count in report["status_counts"].items():
        lines.append(f"| `{_escape_cell(status)}` | {count} |")
    lines.extend(
        [
            "",
            "## Components",
            "",
            "| Component | Path | Status | Kind | Works now | Future | Needs work |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for component in report["components"]:
        lines.append(
            "| "
            + " | ".join(
                (
                    f"`{_escape_cell(component['id'])}`",
                    f"`{_escape_cell(component['path'])}`",
                    f"`{_escape_cell(component['status'])}`",
                    _escape_cell(component["kind"]),
                    _items(component, "current_capabilities"),
                    _items(component, "future"),
                    _items(component, "needs_work"),
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def _render_operations(report: Mapping[str, Any]) -> str:
    lines = _view_header(report, "operations")
    lines.extend(
        [
            "Use this view to locate owned entrypoints and current capabilities. Status and text are copied from the registry; this page does not infer runtime availability or authorize an external operation.",
            "",
            "| Component | Path | Status | Entrypoints | Works now | Registry needs work |",
            "|---|---|---|---|---|---|",
        ]
    )
    for component in report["components"]:
        lines.append(
            "| "
            + " | ".join(
                (
                    f"`{_escape_cell(component['id'])}`",
                    f"`{_escape_cell(component['path'])}`",
                    f"`{_escape_cell(component['status'])}`",
                    _path_items(component, "entrypoints"),
                    _items(component, "current_capabilities"),
                    _items(component, "needs_work"),
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def _render_roadmap(report: Mapping[str, Any]) -> str:
    lines = _view_header(report, "roadmap")
    future_count = sum(len(component["future"]) for component in report["components"])
    needs_count = sum(len(component["needs_work"]) for component in report["components"])
    lines.extend(
        [
            "This implementation-oriented view transcribes future and needs-work fields from the registry. It is an inventory of declared direction and gaps, not a schedule, commitment, or priority order.",
            "",
            f"- Future items: **{future_count}**",
            f"- Needs-work items: **{needs_count}**",
            "",
            "| Component | Kind | Status | Declared future | Registry needs work |",
            "|---|---|---|---|---|",
        ]
    )
    for component in report["components"]:
        lines.append(
            "| "
            + " | ".join(
                (
                    f"`{_escape_cell(component['id'])}`",
                    _escape_cell(component["kind"]),
                    f"`{_escape_cell(component['status'])}`",
                    _items(component, "future"),
                    _items(component, "needs_work"),
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def _render_evidence(report: Mapping[str, Any]) -> str:
    lines = _view_header(report, "evidence")
    lines.extend(
        [
            "This view separates registry capability language from evidence claims. Registry status is lifecycle metadata, not an artifact, solver run, convergence certificate, or scientific validation. Read the listed component documents and the [status definitions](status-definitions.md) before making a stronger claim.",
            "",
            "| Component | Status | Capability documents | Registry says works now | Registry needs work / stated limitations |",
            "|---|---|---|---|---|",
        ]
    )
    for component in report["components"]:
        lines.append(
            "| "
            + " | ".join(
                (
                    f"`{_escape_cell(component['id'])}`",
                    f"`{_escape_cell(component['status'])}`",
                    _path_items(component, "capability_docs"),
                    _items(component, "current_capabilities"),
                    _items(component, "needs_work"),
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def render_markdown(report: Mapping[str, Any], view: str = "components") -> str:
    """Render one closed, deterministic audience view."""

    renderers = {
        "components": _render_components,
        "evidence": _render_evidence,
        "operations": _render_operations,
        "roadmap": _render_roadmap,
    }
    try:
        renderer = renderers[view]
    except KeyError as exc:
        raise CapabilityReportError(
            f"unknown capability view: {view!r}; choose one of {VIEW_NAMES}"
        ) from exc
    return renderer(report)


def render_all_markdown(report: Mapping[str, Any]) -> dict[str, str]:
    """Return every generated filename/content pair in stable view order."""

    return {VIEW_OUTPUTS[view]: render_markdown(report, view) for view in VIEW_NAMES}


def check_output(path: Path, expected: str) -> None:
    resolved = path.expanduser().resolve(strict=True)
    try:
        actual = resolved.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise CapabilityReportError(f"generated report must be UTF-8: {resolved}") from exc
    if actual != expected:
        raise CapabilityReportError(
            f"generated report is stale: {resolved}; run python scripts/capability_report.py --view all --write"
        )


def write_output(path: Path, content: str) -> None:
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_name(f".{resolved.name}.tmp")
    if temporary.exists():
        raise CapabilityReportError(f"temporary output already exists: {temporary}")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        temporary.replace(resolved)
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv: Sequence[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    default_registry = root / "docs" / "capabilities" / "registry.yaml"
    default_output_dir = root / "docs" / "capabilities"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=default_registry)
    parser.add_argument("--format", choices=("markdown", "yaml"), default="markdown")
    parser.add_argument("--view", choices=(*VIEW_NAMES, "all"), default="components")
    parser.add_argument(
        "--component",
        action="append",
        default=[],
        metavar="ID_OR_PATH",
        help="read-only exact component id/path filter; repeat to select more components",
    )
    parser.add_argument(
        "--status",
        action="append",
        default=[],
        metavar="LIFECYCLE_STATUS",
        help="read-only exact lifecycle-status filter; repeat to select more statuses",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="refresh the selected generated Markdown view")
    mode.add_argument("--check", action="store_true", help="fail when the selected generated Markdown view is stale")
    parser.add_argument("--output", type=Path, help="single-view output override")
    parser.add_argument("--output-dir", type=Path, help="all-view output directory override")
    args = parser.parse_args(argv)
    try:
        filtering = bool(args.component or args.status)
        if filtering and (
            args.write
            or args.check
            or args.view == "all"
            or args.output is not None
            or args.output_dir is not None
        ):
            raise CapabilityReportError(
                "component/status filters are read-only stdout projections; "
                "they cannot use --write, --check, --output, --output-dir, or --view all"
            )
        registry, digest = load_registry(args.registry)
        report = build_report(registry, digest)
        if filtering:
            report = filter_report(
                report,
                component_selectors=args.component,
                statuses=args.status,
            )
        if args.format == "yaml":
            if args.write or args.check or args.view != "components" or args.output or args.output_dir:
                raise CapabilityReportError(
                    "YAML output supports only the components view on stdout"
                )
            print(dumps(report, indent=2, sort_keys=True))
            return 0
        if args.view == "all":
            if not (args.write or args.check):
                raise CapabilityReportError("--view all requires --write or --check")
            if args.output is not None:
                raise CapabilityReportError("--output cannot be used with --view all")
            output_dir = args.output_dir or default_output_dir
            generated = render_all_markdown(report)
            for filename, content in generated.items():
                path = output_dir / filename
                if args.write:
                    write_output(path, content)
                else:
                    check_output(path, content)
            action = "Wrote" if args.write else "Checked"
            print(
                f"{action} {len(generated)} capability views "
                f"({report['component_count']} components)"
            )
            return 0
        if args.output_dir is not None:
            raise CapabilityReportError("--output-dir requires --view all")
        markdown = render_markdown(report, args.view)
        output = args.output or default_output_dir / VIEW_OUTPUTS[args.view]
        if args.write:
            write_output(output, markdown)
            print(
                f"Wrote {output.resolve()} ({args.view}; "
                f"{report['component_count']} components)"
            )
        elif args.check:
            check_output(output, markdown)
            print(
                f"Capability view is current: {args.view}; "
                f"{report['component_count']} components"
            )
        else:
            print(markdown, end="")
    except (OSError, CapabilityReportError) as exc:
        print(f"capability report failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
