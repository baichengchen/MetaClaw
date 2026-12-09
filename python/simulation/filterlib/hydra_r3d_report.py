"""Deterministic, evidence-bounded reporting for the Hydra-R3D seed.

The report layer is intentionally presentation-only.  It consumes a
``HydraR3DDesign``, its construction-validation record, and the corresponding
stage record.  It does not lower SimIR, launch a solver, or infer performance
from geometry.  Status language is selected from validated stage semantics so
that a free-form claim string cannot promote an artifact.
"""

from __future__ import annotations

from metaclaw_core import yaml_io
from .artifact_io import ENCODING, artifact_identity, plain_data

import hashlib
import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from xml.etree import ElementTree
from xml.sax.saxutils import escape as xml_escape

from .hydra_r3d import (
    CONSTRUCTION_SCHEMA,
    RFABDT_PROVENANCE,
    STAGE_SCHEMA,
    HydraR3DDesign,
    hydra_r3d_cutaway_svg,
    hydra_r3d_isometric_svg,
    hydra_r3d_optimization_contract,
    validate_hydra_r3d_construction,
)


REPORT_SCHEMA = "metaclaw.hydra-r3d-report-bundle/1.1"
REPORT_MARKDOWN = "hydra_r3d_report.md"
REPORT_HTML = "hydra_r3d_report.html"
ARCHITECTURE_SVG = "architecture_mode_map.svg"
CUTAWAY_SVG = "hydra_r3d_cutaway.svg"
VALIDATION_SVG = "validation_ladder.svg"
REPORT_FILES = (
    REPORT_MARKDOWN,
    REPORT_HTML,
    ARCHITECTURE_SVG,
    CUTAWAY_SVG,
    VALIDATION_SVG,
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class StageSemantics:
    """Controlled report vocabulary derived from a validated stage record."""

    stage: str
    badge: str
    headline: str
    caption: str
    evidence_boundary: str
    construction_label: str
    fullwave_label: str
    color: str
    rank: int


_SEMANTIC_TEMPLATES: dict[str, dict[str, Any]] = {
    "generated": {
        "badge": "GENERATED - CONSTRUCTION NOT VALIDATED",
        "headline": "A dimensioned 3-D candidate exists; validation stopped at generation.",
        "caption": (
            "Stage: generated. A dimensioned candidate exists; deterministic "
            "construction validation did not pass, and full-wave was not run."
        ),
        "evidence_boundary": (
            "Geometry generation is evidenced. Construction, electromagnetic "
            "performance, manufacturing, and measurement are not validated."
        ),
        "construction_label": "failed",
        "fullwave_label": "not run",
        "color": "#b91c1c",
        "rank": 1,
    },
    "construction_validated": {
        "badge": "CONSTRUCTION VALIDATED - FULL-WAVE NOT RUN",
        "headline": "Hash-bound geometry passed deterministic construction checks.",
        "caption": (
            "Stage: construction validated. Hash-bound geometry passed deterministic "
            "construction checks; full-wave not run."
        ),
        "evidence_boundary": (
            "Topology, dimensions, contacts, access, and declared manufacturing-rule "
            "checks passed. Full-wave has not run, so no electromagnetic performance "
            "claim is made."
        ),
        "construction_label": "passed",
        "fullwave_label": "not run",
        "color": "#0f766e",
        "rank": 2,
    },
    "fullwave_pending": {
        "badge": "FULL-WAVE PENDING - NO RESULT ADMITTED",
        "headline": "A hash-bound solver job exists, but no scientific result is admitted.",
        "caption": (
            "Stage: full-wave pending. Construction passed and a hash-bound solver job "
            "is queued or running; no S-parameter result is admitted."
        ),
        "evidence_boundary": (
            "Construction evidence is valid and a solver job is identified. The job has "
            "not passed result-integrity and scientific-spec gates."
        ),
        "construction_label": "passed",
        "fullwave_label": "pending",
        "color": "#b45309",
        "rank": 3,
    },
    "fullwave_validated": {
        "badge": "FULL-WAVE VALIDATED - NOT MEASUREMENT",
        "headline": "The hash-bound full-wave result passed its declared scientific gate.",
        "caption": (
            "Stage: full-wave validated. The exact hash-bound geometry passed the "
            "declared full-wave admission gate; manufacturing and measurement remain "
            "outside this claim."
        ),
        "evidence_boundary": (
            "The admitted result applies only to the bound geometry, solver contract, "
            "materials, ports, sweep, and acceptance criteria. It is not hardware data."
        ),
        "construction_label": "passed",
        "fullwave_label": "validated",
        "color": "#166534",
        "rank": 4,
    },
}


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    return value


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _require_string(value: Any, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _check_count(construction: Mapping[str, Any]) -> int:
    checks = construction.get("checks")
    if not isinstance(checks, Sequence) or isinstance(checks, (str, bytes)):
        raise TypeError("construction.checks must be a sequence")
    for index, check in enumerate(checks):
        item = _require_mapping(check, f"construction.checks[{index}]")
        _require_string(item.get("id"), f"construction.checks[{index}].id")
        if not isinstance(item.get("passed"), bool):
            raise TypeError(f"construction.checks[{index}].passed must be boolean")
    return len(checks)


def stage_semantics(
    design: HydraR3DDesign,
    construction: Mapping[str, Any],
    stage: Mapping[str, Any],
) -> StageSemantics:
    """Validate evidence binding and return the only allowed report vocabulary.

    Four stages are understood: ``generated``, ``construction_validated``,
    ``fullwave_pending``, and ``fullwave_validated``.  State combinations that
    could inflate a claim are rejected rather than guessed.
    """

    if not isinstance(design, HydraR3DDesign):
        raise TypeError("design must be a HydraR3DDesign")
    design.validate_integrity()
    construction = _require_mapping(construction, "construction")
    stage = _require_mapping(stage, "stage")

    recomputed_construction = validate_hydra_r3d_construction(design)
    if dict(construction) != recomputed_construction:
        raise ValueError("construction evidence does not exactly recompute from the design")

    if construction.get("schema") != CONSTRUCTION_SCHEMA:
        raise ValueError("construction schema is not Hydra-R3D construction-validation/1.0")
    if stage.get("schema") != STAGE_SCHEMA:
        raise ValueError("stage schema is not Hydra-R3D stage/1.0")

    for record_name, record in (("construction", construction), ("stage", stage)):
        if record.get("artifact_id") != design.artifact_id:
            raise ValueError(f"{record_name}.artifact_id is not bound to the design")
        if _require_sha256(record.get("geometry_sha256"), f"{record_name}.geometry_sha256") != design.geometry_sha256:
            raise ValueError(f"{record_name}.geometry_sha256 is not bound to the design")
        if _require_sha256(
            record.get("circuit_design_sha256"),
            f"{record_name}.circuit_design_sha256",
        ) != design.circuit_design_sha256:
            raise ValueError(f"{record_name}.circuit_design_sha256 is not bound to the design")

    construction_passed = construction.get("passed")
    if not isinstance(construction_passed, bool):
        raise TypeError("construction.passed must be boolean")
    check_count = _check_count(construction)

    construction_stage = _require_mapping(stage.get("construction"), "stage.construction")
    fullwave_stage = _require_mapping(stage.get("fullwave"), "stage.fullwave")
    if construction_stage.get("check_count") != check_count:
        raise ValueError("stage.construction.check_count does not match construction evidence")
    if construction_stage.get("performance_claim") is not False:
        raise ValueError("construction validation cannot make a performance claim")

    blockers = stage.get("blockers")
    if not isinstance(blockers, list) or any(not isinstance(item, str) for item in blockers):
        raise TypeError("stage.blockers must be a list of strings")

    stage_name = stage.get("stage")
    if stage_name not in _SEMANTIC_TEMPLATES:
        raise ValueError(f"unsupported Hydra-R3D stage: {stage_name!r}")
    construction_state = construction_stage.get("state")
    fullwave_state = fullwave_stage.get("state")
    scientific_validated = fullwave_stage.get("scientific_spec_validated")
    if not isinstance(scientific_validated, bool):
        raise TypeError("stage.fullwave.scientific_spec_validated must be boolean")

    if stage_name == "generated":
        if construction_passed or construction_state != "failed":
            raise ValueError("generated stage requires failed construction evidence")
        if fullwave_state not in {"not_requested", "not_run"} or scientific_validated:
            raise ValueError("generated stage cannot contain admitted full-wave evidence")
    else:
        if not construction_passed or construction_state != "passed":
            raise ValueError(f"{stage_name} requires passed construction evidence")

    if stage_name == "construction_validated":
        if fullwave_state not in {"not_requested", "not_run"}:
            raise ValueError("construction_validated requires full-wave not requested/not run")
        if scientific_validated:
            raise ValueError("construction_validated cannot validate a scientific full-wave spec")
        if fullwave_stage.get("job_id") is not None or fullwave_stage.get("simir_sha256") is not None:
            raise ValueError("construction_validated cannot carry a solver job or SimIR digest")
    elif stage_name == "fullwave_pending":
        if fullwave_state not in {"queued", "pending", "running"} or scientific_validated:
            raise ValueError("fullwave_pending requires a queued/pending/running unvalidated job")
        _require_string(fullwave_stage.get("job_id"), "stage.fullwave.job_id")
        _require_sha256(fullwave_stage.get("simir_sha256"), "stage.fullwave.simir_sha256")
    elif stage_name == "fullwave_validated":
        if fullwave_state not in {"validated", "passed", "complete"} or not scientific_validated:
            raise ValueError("fullwave_validated requires an admitted scientific result")
        _require_string(fullwave_stage.get("job_id"), "stage.fullwave.job_id")
        _require_sha256(fullwave_stage.get("simir_sha256"), "stage.fullwave.simir_sha256")

    template = _SEMANTIC_TEMPLATES[stage_name]
    return StageSemantics(stage=stage_name, **template)


def _svg_text(value: Any) -> str:
    return xml_escape(str(value), {'"': "&quot;", "'": "&apos;"})


def _html_text(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _md_text(value: Any) -> str:
    text = str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fmt_ghz(value_hz: Any) -> str:
    return f"{float(value_hz) / 1.0e9:.6g} GHz"


def _fmt_mm_vector(values: Sequence[Any]) -> str:
    return " x ".join(f"{float(item):g}" for item in values) + " mm"


def _binding_value(design: HydraR3DDesign, left: str, right: str) -> float:
    target = {left, right}
    for binding in design.coupling_bindings:
        edge = binding.get("circuit_edge")
        if isinstance(edge, Sequence) and not isinstance(edge, (str, bytes)) and set(edge) == target:
            return float(binding["normalized_matrix_value"])
    raise ValueError(f"missing coupling binding for {left}-{right}")


def _validate_safe_svg(svg: str, label: str) -> None:
    try:
        root = ElementTree.fromstring(svg)
    except ElementTree.ParseError as exc:
        raise ValueError(f"{label} is not well-formed SVG") from exc
    if root.tag.rsplit("}", 1)[-1] != "svg":
        raise ValueError(f"{label} root is not svg")
    forbidden_tags = {"script", "foreignObject", "iframe", "object", "embed"}
    for element in root.iter():
        local_name = element.tag.rsplit("}", 1)[-1]
        if local_name in forbidden_tags:
            raise ValueError(f"{label} contains forbidden element {local_name}")
        for attr_name, attr_value in element.attrib.items():
            attr_local = attr_name.rsplit("}", 1)[-1].lower()
            lowered = str(attr_value).strip().lower()
            if attr_local.startswith("on") or lowered.startswith(("javascript:", "data:", "http:", "https:")):
                raise ValueError(f"{label} contains an unsafe attribute")


def hydra_r3d_architecture_svg(
    design: HydraR3DDesign,
    semantics: StageSemantics,
) -> str:
    """Render the electrical mode map and physical stack without external assets."""

    if not isinstance(semantics, StageSemantics):
        raise TypeError("semantics must be StageSemantics")
    colors = {"A": "#2563eb", "B": "#7c3aed", "C": "#0891b2"}
    path_rows = {"A": 250, "B": 385, "C": 520}
    first_nodes = {"A": "Ax", "B": "Bx", "C": "Cx"}
    second_nodes = {"A": "Ay", "B": "By", "C": "Cy"}

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 700" role="img" aria-labelledby="architecture-title architecture-desc">',
        '<title id="architecture-title">Hydra-R3D architecture and electrical mode map</title>',
        f'<desc id="architecture-desc">{_svg_text(semantics.caption)} The diagram shows a one-to-three divider, three parallel two-mode paths, three output-side cross-couplings, and a three-to-one recombiner.</desc>',
        '<rect width="1200" height="700" fill="#f8fafc"/>',
        '<text x="64" y="54" font-family="Arial,sans-serif" font-size="28" font-weight="700" fill="#0f172a">Hydra-R3D architecture and mode map</text>',
        f'<rect x="64" y="76" width="1072" height="48" rx="8" fill="{semantics.color}"/>',
        f'<text x="84" y="107" font-family="Arial,sans-serif" font-size="16" font-weight="700" fill="#ffffff">{_svg_text(semantics.badge)}</text>',
        '<rect x="50" y="170" width="1100" height="405" rx="18" fill="#ffffff" stroke="#cbd5e1" stroke-width="2"/>',
        '<text x="85" y="205" font-family="Arial,sans-serif" font-size="14" fill="#475569">WR-90 input</text>',
        '<text x="992" y="205" font-family="Arial,sans-serif" font-size="14" fill="#475569">WR-90 output</text>',
        '<circle cx="120" cy="385" r="33" fill="#dbeafe" stroke="#1e3a8a" stroke-width="3"/>',
        '<text x="120" y="392" text-anchor="middle" font-family="Arial,sans-serif" font-size="19" font-weight="700" fill="#1e3a8a">S</text>',
        '<circle cx="1080" cy="385" r="33" fill="#dbeafe" stroke="#1e3a8a" stroke-width="3"/>',
        '<text x="1080" y="392" text-anchor="middle" font-family="Arial,sans-serif" font-size="19" font-weight="700" fill="#1e3a8a">L</text>',
        '<rect x="196" y="218" width="120" height="335" rx="15" fill="#ede9fe" stroke="#7c3aed" stroke-width="2"/>',
        '<text x="256" y="374" text-anchor="middle" font-family="Arial,sans-serif" font-size="16" font-weight="700" fill="#5b21b6">1-to-3</text>',
        '<text x="256" y="397" text-anchor="middle" font-family="Arial,sans-serif" font-size="14" fill="#5b21b6">divider</text>',
        '<rect x="884" y="218" width="120" height="335" rx="15" fill="#ede9fe" stroke="#7c3aed" stroke-width="2"/>',
        '<text x="944" y="374" text-anchor="middle" font-family="Arial,sans-serif" font-size="16" font-weight="700" fill="#5b21b6">3-to-1</text>',
        '<text x="944" y="397" text-anchor="middle" font-family="Arial,sans-serif" font-size="14" fill="#5b21b6">recombine</text>',
        '<line x1="153" y1="385" x2="196" y2="385" stroke="#334155" stroke-width="5"/>',
        '<line x1="1004" y1="385" x2="1047" y2="385" stroke="#334155" stroke-width="5"/>',
    ]

    for path in ("A", "B", "C"):
        y = path_rows[path]
        first = first_nodes[path]
        second = second_nodes[path]
        color = colors[path]
        source_value = _binding_value(design, "S", first)
        internal_value = _binding_value(design, first, second)
        load_value = _binding_value(design, second, "L")
        lines.extend(
            [
                f'<line x1="316" y1="{y}" x2="420" y2="{y}" stroke="{color}" stroke-width="4"/>',
                f'<line x1="480" y1="{y}" x2="720" y2="{y}" stroke="{color}" stroke-width="4"/>',
                f'<line x1="780" y1="{y}" x2="884" y2="{y}" stroke="{color}" stroke-width="4"/>',
                f'<circle cx="450" cy="{y}" r="30" fill="#ffffff" stroke="{color}" stroke-width="4"/>',
                f'<circle cx="750" cy="{y}" r="30" fill="#ffffff" stroke="{color}" stroke-width="4"/>',
                f'<text x="450" y="{y + 7}" text-anchor="middle" font-family="Arial,sans-serif" font-size="18" font-weight="700" fill="{color}">{first}</text>',
                f'<text x="750" y="{y + 7}" text-anchor="middle" font-family="Arial,sans-serif" font-size="18" font-weight="700" fill="{color}">{second}</text>',
                f'<text x="368" y="{y - 12}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" fill="#475569">{source_value:+.4f}</text>',
                f'<text x="600" y="{y - 12}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" fill="#475569">{internal_value:+.4f}</text>',
                f'<text x="832" y="{y - 12}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" fill="#475569">{load_value:+.4f}</text>',
                f'<text x="338" y="{y + 8}" font-family="Arial,sans-serif" font-size="13" font-weight="700" fill="{color}">PATH {path}</text>',
            ]
        )

    cross_specs = (
        ("Ay", "By", 250, 385, 805, 318, "#e11d48"),
        ("By", "Cy", 385, 520, 835, 470, "#0f766e"),
        ("Ay", "Cy", 250, 520, 865, 353, "#0f766e"),
    )
    for left, right, y1, y2, x, label_y, color in cross_specs:
        value = _binding_value(design, left, right)
        lines.extend(
            [
                f'<path d="M 776 {y1} C {x} {y1}, {x} {y2}, 776 {y2}" fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="8 5"/>',
                f'<line x1="690" y1="{label_y - 4}" x2="{x - 5}" y2="{(y1 + y2) / 2:.1f}" stroke="{color}" stroke-width="1" stroke-opacity="0.55"/>',
                f'<text x="682" y="{label_y}" text-anchor="end" font-family="Arial,sans-serif" font-size="11" font-weight="700" fill="{color}">{left}-{right} {value:+.4f}</text>',
            ]
        )

    lines.extend(
        [
            '<rect x="420" y="598" width="360" height="48" rx="8" fill="#fff7ed" stroke="#fdba74"/>',
            '<text x="600" y="618" text-anchor="middle" font-family="Arial,sans-serif" font-size="13" font-weight="700" fill="#9a3412">LOWER: A + B   |   UPPER: C</text>',
            '<text x="600" y="637" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" fill="#9a3412">three local output-side cross-coupling apertures</text>',
            f'<text x="64" y="676" font-family="Arial,sans-serif" font-size="13" fill="#475569">{_svg_text(semantics.caption)}</text>',
            '</svg>',
        ]
    )
    svg = "\n".join(lines) + "\n"
    _validate_safe_svg(svg, ARCHITECTURE_SVG)
    return svg


def hydra_r3d_stage_cutaway_svg(
    design: HydraR3DDesign,
    semantics: StageSemantics,
) -> str:
    """Pair the core isometric/cutaway views with stage-derived status text."""

    svg = hydra_r3d_cutaway_svg(design)
    desc = (
        "Paired lower and upper layer views of the Hydra-R3D dimensioned geometry. "
        + semantics.caption
    )
    svg, desc_count = re.subn(
        r'<desc id="desc">.*?</desc>',
        f'<desc id="desc">{_svg_text(desc)}</desc>',
        svg,
        count=1,
    )
    svg, badge_count = re.subn(
        r'(<text x="70" y="78"[^>]*>).*?(</text>)',
        lambda match: match.group(1) + _svg_text(semantics.badge) + match.group(2),
        svg,
        count=1,
    )
    if desc_count != 1 or badge_count != 1:
        raise ValueError("core cutaway did not expose the expected status slots")
    _validate_safe_svg(svg, "core-cutaway")

    isometric = hydra_r3d_isometric_svg(design)
    isometric, iso_desc_count = re.subn(
        r'<desc id="desc">.*?</desc>',
        f'<desc id="desc">{_svg_text("Isometric Hydra-R3D construction. " + semantics.caption)}</desc>',
        isometric,
        count=1,
    )
    isometric, iso_badge_count = re.subn(
        r'(<text x="70" y="76"[^>]*>).*?(</text>)',
        lambda match: match.group(1) + _svg_text(semantics.badge) + match.group(2),
        isometric,
        count=1,
    )
    if iso_desc_count != 1 or iso_badge_count != 1:
        raise ValueError("core isometric view did not expose the expected status slots")
    _validate_safe_svg(isometric, "core-isometric")

    def nest(source: str, *, prefix: str, x: int, y: int, width: int, height: int) -> str:
        nested = source.strip()
        nested = nested.replace('aria-labelledby="title desc"', f'aria-labelledby="{prefix}-title {prefix}-desc"', 1)
        nested = nested.replace('id="title"', f'id="{prefix}-title"', 1)
        nested = nested.replace('id="desc"', f'id="{prefix}-desc"', 1)
        nested, count = re.subn(
            r'^<svg xmlns="http://www\.w3\.org/2000/svg" ',
            f'<svg xmlns="http://www.w3.org/2000/svg" x="{x}" y="{y}" width="{width}" height="{height}" ',
            nested,
            count=1,
        )
        if count != 1:
            raise ValueError(f"{prefix} SVG cannot be nested")
        return nested

    combined = "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 1580" role="img" aria-labelledby="construction-title construction-desc">',
            '<title id="construction-title">Hydra-R3D isometric construction and layer cutaway</title>',
            f'<desc id="construction-desc">{_svg_text(semantics.caption)} The upper panel is an isometric construction view and the lower panel is a two-layer cutaway.</desc>',
            '<rect width="1280" height="1580" fill="#f8fafc"/>',
            nest(isometric, prefix="isometric", x=0, y=0, width=1280, height=760),
            '<line x1="70" y1="777" x2="1210" y2="777" stroke="#cbd5e1" stroke-width="2"/>',
            nest(svg, prefix="cutaway", x=50, y=790, width=1180, height=790),
            '</svg>',
        ]
    ) + "\n"
    _validate_safe_svg(combined, CUTAWAY_SVG)
    return combined


def hydra_r3d_validation_ladder_svg(
    design: HydraR3DDesign,
    construction: Mapping[str, Any],
    stage: Mapping[str, Any],
    semantics: StageSemantics,
) -> str:
    """Render the evidence ladder with no inference beyond stage semantics."""

    del design  # The validated stage/design binding is represented by its digests below.
    check_count = int(_require_mapping(stage.get("construction"), "stage.construction")["check_count"])
    fullwave = _require_mapping(stage.get("fullwave"), "stage.fullwave")
    stages = [
        ("Circuit target", "exact", "coupling-matrix residual and graph contract", "#166534"),
        ("3-D geometry", "generated", "dimensioned, stable-reference air-volume grammar", "#166534"),
        (
            "Construction checks",
            semantics.construction_label,
            f"{check_count} deterministic checks recorded",
            "#166534" if semantics.rank >= 2 else "#b91c1c",
        ),
        (
            "Full-wave evidence",
            semantics.fullwave_label,
            (
                f"job {_svg_text(fullwave.get('job_id'))}"
                if semantics.rank >= 3
                else "no canonical solver result"
            ),
            "#166534" if semantics.rank >= 4 else ("#b45309" if semantics.rank == 3 else "#64748b"),
        ),
        ("Manufactured hardware", "not claimed", "no tolerance build or measurement evidence", "#64748b"),
    ]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 720" role="img" aria-labelledby="ladder-title ladder-desc">',
        '<title id="ladder-title">Hydra-R3D validation ladder</title>',
        f'<desc id="ladder-desc">{_svg_text(semantics.caption)} Five evidence levels distinguish circuit, geometry, construction, full-wave, and manufactured-hardware claims.</desc>',
        '<rect width="1200" height="720" fill="#f8fafc"/>',
        '<text x="64" y="54" font-family="Arial,sans-serif" font-size="28" font-weight="700" fill="#0f172a">Validation is a ladder, not a single green check</text>',
        f'<rect x="64" y="76" width="1072" height="48" rx="8" fill="{semantics.color}"/>',
        f'<text x="84" y="107" font-family="Arial,sans-serif" font-size="16" font-weight="700" fill="#ffffff">{_svg_text(semantics.badge)}</text>',
        '<line x1="168" y1="185" x2="168" y2="600" stroke="#cbd5e1" stroke-width="8" stroke-linecap="round"/>',
    ]
    for index, (name, status, detail, color) in enumerate(stages):
        y = 190 + index * 98
        lines.extend(
            [
                f'<circle cx="168" cy="{y}" r="25" fill="{color}" stroke="#ffffff" stroke-width="5"/>',
                f'<text x="168" y="{y + 7}" text-anchor="middle" font-family="Arial,sans-serif" font-size="16" font-weight="700" fill="#ffffff">{index + 1}</text>',
                f'<rect x="224" y="{y - 36}" width="912" height="72" rx="12" fill="#ffffff" stroke="#cbd5e1"/>',
                f'<text x="252" y="{y - 7}" font-family="Arial,sans-serif" font-size="18" font-weight="700" fill="#0f172a">{_svg_text(name)}</text>',
                f'<rect x="725" y="{y - 25}" width="178" height="28" rx="14" fill="{color}" fill-opacity="0.13"/>',
                f'<text x="814" y="{y - 6}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" font-weight="700" fill="{color}">{_svg_text(status).upper()}</text>',
                f'<text x="252" y="{y + 20}" font-family="Arial,sans-serif" font-size="13" fill="#475569">{_svg_text(detail)}</text>',
            ]
        )
    lines.extend(
        [
            f'<text x="64" y="682" font-family="Arial,sans-serif" font-size="13" fill="#475569">{_svg_text(semantics.evidence_boundary)}</text>',
            '</svg>',
        ]
    )
    svg = "\n".join(lines) + "\n"
    _validate_safe_svg(svg, VALIDATION_SVG)
    return svg


def _report_values(
    design: HydraR3DDesign,
    construction: Mapping[str, Any],
    stage: Mapping[str, Any],
) -> dict[str, Any]:
    contract = hydra_r3d_optimization_contract(design)
    if contract.get("artifact_id") != design.artifact_id:
        raise ValueError("optimization contract is not bound to the report artifact")
    if contract.get("geometry_sha256") != design.geometry_sha256:
        raise ValueError("optimization contract is not bound to the report geometry")
    if contract.get("design_integrity_sha256") != design.integrity_sha256:
        raise ValueError("optimization contract is not bound to design integrity")
    input_contract = _require_mapping(contract.get("input_contract"), "optimization.input_contract")
    fixture = _require_mapping(input_contract.get("this_fixture"), "optimization.input_contract.this_fixture")
    circuit = _require_mapping(fixture.get("circuit_spec"), "optimization fixture circuit_spec")
    manufacturing = _require_mapping(fixture.get("manufacturing"), "optimization fixture manufacturing")
    material = _require_mapping(fixture.get("material_candidate"), "optimization fixture material_candidate")
    physical = design.physical_spec
    checks = construction["checks"]
    risks = list(physical.get("known_feasibility_risks", []))
    cavities = list(physical["cavities"])
    uncalibrated = sum(1 for item in design.coupling_bindings if item.get("calibrated") is False)
    current_evidence = dict(contract["current_evidence"])
    current_evidence["construction_validated"] = construction.get("passed") is True
    if stage["stage"] == "fullwave_pending":
        current_evidence["hfss_run"] = stage["fullwave"]["state"]
    elif stage["stage"] == "fullwave_validated":
        current_evidence["hfss_run"] = "validated"
        current_evidence["step_readback_validated"] = True
    else:
        current_evidence["hfss_run"] = "not_run"
    return {
        "f0": _fmt_ghz(circuit["f0_hz"]),
        "bandwidth": f"{float(circuit['bw_hz']) / 1.0e6:.3f} MHz",
        "fractional_bandwidth": f"{100.0 * float(circuit['fractional_bandwidth']):.4f}%",
        "return_loss": f"{float(circuit['return_loss_db']):g} dB",
        "residual": f"{float(circuit['dense_complex_residual']):.3e}",
        "topology": str(circuit["topology"]),
        "zero_count": len(circuit["tx_zeros_normalized"]),
        "envelope": _fmt_mm_vector(physical["envelope"]["size_mm"]),
        "process": str(manufacturing["process"]),
        "parts": int(manufacturing["parts"]),
        "material": str(material["alloy"]),
        "cavity_count": len(cavities),
        "binding_count": len(design.coupling_bindings),
        "uncalibrated_count": uncalibrated,
        "check_count": len(checks),
        "passed_checks": sum(item.get("passed") is True for item in checks),
        "risks": risks,
        "artifact_id": design.artifact_id,
        "circuit_sha": design.circuit_design_sha256,
        "geometry_sha": design.geometry_sha256,
        "simir_sha": stage["fullwave"].get("simir_sha256"),
        "job_id": stage["fullwave"].get("job_id"),
        "required_constraints": list(input_contract["required"]),
        "hard_constraints": list(contract["hard_constraints"]),
        "objectives": dict(contract["objectives"]),
        "fast_search": dict(contract["fast_search"]),
        "promotion_ladder": list(contract["promotion_ladder"]),
        "current_evidence": current_evidence,
        "non_guarantees": list(contract["non_guarantees"]),
    }


def hydra_r3d_report_markdown(
    design: HydraR3DDesign,
    construction: Mapping[str, Any],
    stage: Mapping[str, Any],
    semantics: StageSemantics | None = None,
) -> str:
    """Build the deterministic Markdown white paper."""

    semantics = semantics or stage_semantics(design, construction, stage)
    values = _report_values(design, construction, stage)
    risk_lines = "\n".join(f"- {_md_text(item)}" for item in values["risks"])
    borrowed_lines = "\n".join(
        f"- {_md_text(item)}" for item in RFABDT_PROVENANCE["borrowed_concepts"]
    )
    required_lines = "\n".join(
        f"- {_md_text(item)}" for item in values["required_constraints"]
    )
    hard_constraint_lines = "\n".join(
        f"- {_md_text(item)}" for item in values["hard_constraints"]
    )
    fast_search_rows = "\n".join(
        f"| {key.replace('_', ' ').title()} | {_md_text(value)} |"
        for key, value in values["fast_search"].items()
        if key.startswith("stage_")
    )
    promotion_rows = "\n".join(
        f"| `{_md_text(item['stage'])}` | {_md_text(item['guarantee'])} |"
        for item in values["promotion_ladder"]
    )
    current_evidence_lines = "\n".join(
        f"- `{_md_text(key)}`: `{_md_text(value)}`"
        for key, value in values["current_evidence"].items()
    )
    non_guarantee_lines = "\n".join(
        f"- {_md_text(item)}" for item in values["non_guarantees"]
    )
    objective_lines = "\n".join(
        f"- {_md_text(item)}" for item in values["objectives"]["secondary"]
    )
    solver_row = (
        "No full-wave result exists."
        if semantics.rank <= 2
        else (
            f"Job {values['job_id']} is pending; no result is admitted."
            if semantics.rank == 3
            else f"Job {values['job_id']} passed its scientific gate."
        )
    )
    return f"""# Hydra-R3D

## From an exact three-path circuit to an evidence-bounded 3-D filter

> **{_md_text(semantics.badge)}**
>
> {_md_text(semantics.headline)}
> **Evidence boundary:** {_md_text(semantics.evidence_boundary)}

Hydra-R3D is a physical realization seed for a topology that a conventional
cascade does not express: one input divides into three two-resonator paths,
the paths exchange three output-side cross-couplings, and a common manifold
recombines them. The seed is unusual because the electrical graph determines
the architecture. Its appearance is a consequence, not the objective.

Hydra-6 is the project codename, not a literature-standard topology name:
"Hydra" denotes the three parallel path heads that split and recombine, and
"6" denotes the six coupling-matrix resonant modes Ax, Ay, Bx, By, Cx, and Cy.
Hydra-R3D is the physical realization.

![Hydra-R3D architecture and electrical mode map]({ARCHITECTURE_SVG})

*Figure 1. {_md_text(semantics.caption)} The signed labels are normalized
coupling-matrix entries; aperture signs and strengths still require extraction.*

## Introduction: the design contract

| Supplied constraint | Bound value | Why it is required |
|---|---:|---|
| Center frequency | {values['f0']} | Sets waveguide and cavity scale. |
| Bandwidth | {values['bandwidth']} ({values['fractional_bandwidth']}) | Maps the exact normalized circuit target into bandpass frequency. |
| Return-loss target | {values['return_loss']} | Defines the circuit objective; it is not yet a geometry result. |
| Topology | `{_md_text(values['topology'])}` | Prevents an optimizer from silently returning a cascade. |
| Finite zeros / cross-couplings | {values['zero_count']} / Ay-By, Ay-Cy, By-Cy | Pins the non-cascade cycles that create the extra degrees of freedom. |
| Ports | WR-90, reported TE10 excitation | Fixes interfaces and modal accounting over the declared sweep. |
| Envelope | {values['envelope']} | Bounds the physical search. |
| Construction / material candidate | {values['parts']}-piece split block / {_md_text(values['material'])} | Makes cavity and slot access checkable before solver export. |
| Evidence policy | hash-bound staged admission | Separates generated, construction-validated, pending, and validated states. |

The optimization contract requires the caller to supply:

{required_lines}

The contract also pins these hard constraints:

{hard_constraint_lines}

The primary objective is: {_md_text(values['objectives']['primary'])}. Secondary
objectives are:

{objective_lines}

Missing items become blockers or explicit idealizations; they are never guessed
into a performance guarantee.

## An agent, not just a model

The speedup comes from the staged search encoded by the optimization contract,
not from pretending full-wave physics is cheap:

| Search stage | Contracted responsibility |
|---|---|
{fast_search_rows}

The current surrogate state is
`{_md_text(values['fast_search']['surrogate_current_state'])}`. Nuhertz is
contracted as "{_md_text(values['fast_search']['nuhertz_role'])}".

This turns one unconstrained 3-D optimization into a sequence of smaller
problems with early rejection. No wall-clock speed claim is made here because
this report contains no timing benchmark.

This is an early-stage physical prototype: the architecture and construction
contract are concrete, but the coupling coupons, trained surrogate, full-wave
truth model, tolerance ensemble, and hardware measurements remain future work.

## From graph to split-block geometry

![Hydra-R3D lower and upper body cutaway]({CUTAWAY_SVG})

*Figure 2. {_md_text(semantics.caption)} The structured seed contains
{values['cavity_count']} TE101 cavity candidates, {values['binding_count']} physical
coupling bindings, and three local cross-coupling features in a lower/lower/upper
path stack.*

The current physical map uses single-mode cavity seeds. It does not yet claim a
deliberately multimode cavity. A later 3-D extension may introduce TE20/TM11 or
other modal bases, but then modal identity, degeneracy control, mode conversion,
and higher-order port accounting must be explicit optimization constraints.

## What correctness can and cannot mean

![Hydra-R3D validation ladder]({VALIDATION_SVG})

*Figure 3. {_md_text(semantics.caption)} Evidence is promoted one rung at a
time; a geometry or construction check is never relabeled as EM validation.*

| Gate | Evidence in this bundle | Guarantee boundary |
|---|---|---|
| Circuit | Exact graph contract; residual {values['residual']} | Guarantees the normalized circuit model, not a fabricated device. |
| Binding | Circuit `{values['circuit_sha']}` and geometry `{values['geometry_sha']}` | Detects substitution between the reported target and geometry. |
| Construction | {values['passed_checks']} of {values['check_count']} recorded checks passed | Checks declared topology, contacts, access, and rules; no Maxwell solve. |
| Full-wave | {_md_text(solver_row)} | Only an admitted, hash-matched result can support an EM claim. |
| Hardware | No build or measurement evidence | No yield, tolerance, thermal, power, or measured-performance guarantee. |

The optimization contract defines the following promotion ladder:

| Promotion stage | Narrow guarantee |
|---|---|
{promotion_rows}

Current optimization-contract evidence:

{current_evidence_lines}

There is no universal proof that an exotic design is correct. The defensible
guarantee is narrower: every promoted claim names its artifact, model,
assumptions, acceptance mask, and evidence. Cross-solver agreement and mesh
convergence can reduce numerical risk; a tolerance ensemble and measurement
are still needed for manufactured performance.

## Learned solver, HFSS, and Nuhertz roles

| Tool role | Fast responsibility | Claim authority |
|---|---|---|
| Learned model | Propose geometry, rank candidates, estimate sensitivities, identify uncertainty | None outside its calibrated domain; never self-certifying. |
| Circuit-exact filterlib | Synthesize and evaluate the pinned coupling graph | Circuit target only. |
| Nuhertz / FilterSolutions | Independent conventional-filter synthesis or design-entry cross-check where applicable | Useful reference, not a 3-D full-wave oracle for this branched geometry. |
| HFSS or another canonical full-wave solver | Solve the exact hash-bound 3-D model with declared ports, materials, mesh, and sweep | Simulation-level EM evidence after admission gates pass. |
| Fabrication and VNA measurement | Test tolerances and hardware behavior | Hardware evidence for the measured articles and conditions. |

At this stage: {_md_text(solver_row)}

## Challenges ahead

{risk_lines}

All {values['uncalibrated_count']} of {values['binding_count']} aperture bindings are
uncalibrated first-geometry seeds. The housing model uses ideal PEC boundaries;
finite conductivity, roughness, seam loss, tool radii, and tolerance yield have
not been validated. Construction validation is not electromagnetic validation.

The structured optimization contract makes these non-guarantees explicit:

{non_guarantee_lines}

## Why it matters

The essential advance is not a decorative 3-D shape. It is a machine-readable
chain from an exact non-cascade graph, through stable physical references and
construction gates, to a future hash-bound truth solve. That chain makes a
large topology search auditable: failed ideas can be rejected cheaply, and a
successful idea cannot outrun its evidence.

## Conclusions

Hydra-R3D turns the 1-to-3 / parallel-path / recombination idea into a concrete
six-cavity X-band construction seed and a bounded inverse-design contract. The
present stage supports circuit and construction statements only. The next
scientific milestone is calibrated coupling coupons followed by an admitted
full-wave run of the exact bound geometry; robustness and hardware claims come
later.

## References and RFfabDT provenance

The report preserves an explicit, non-runtime provenance boundary:

- Repository: `{_md_text(RFABDT_PROVENANCE['repository'])}`
- Reviewed commit: `{RFABDT_PROVENANCE['commit']}`
- License: `{RFABDT_PROVENANCE['license']}`
- Runtime code imported: `{str(RFABDT_PROVENANCE['runtime_code_imported']).lower()}`
- Ansys translator reused: `{str(RFABDT_PROVENANCE['ansys_translator_reused']).lower()}`

Borrowed architectural concepts:

{borrowed_lines}

## Claim limits

This artifact demonstrates a reproducible circuit-to-geometry design contract.
It does not establish novelty, human impossibility, superiority, machinability
on a specific shop floor, electromagnetic performance, or measured hardware
performance beyond the evidence state shown at the top of this report.
"""


def _html_list(items: Sequence[Any]) -> str:
    return "".join(f"<li>{_html_text(item)}</li>" for item in items)


def hydra_r3d_report_html(
    design: HydraR3DDesign,
    construction: Mapping[str, Any],
    stage: Mapping[str, Any],
    figures: Mapping[str, str],
    semantics: StageSemantics | None = None,
) -> str:
    """Build a self-contained HTML report with the three SVGs inline."""

    semantics = semantics or stage_semantics(design, construction, stage)
    values = _report_values(design, construction, stage)
    for name in (ARCHITECTURE_SVG, CUTAWAY_SVG, VALIDATION_SVG):
        if name not in figures:
            raise ValueError(f"missing report figure {name}")
        _validate_safe_svg(figures[name], name)
    solver_row = (
        "No full-wave result exists."
        if semantics.rank <= 2
        else (
            f"Job {_html_text(values['job_id'])} is pending; no result is admitted."
            if semantics.rank == 3
            else f"Job {_html_text(values['job_id'])} passed its scientific gate."
        )
    )
    rfabdt_concepts = _html_list(RFABDT_PROVENANCE["borrowed_concepts"])
    risks = _html_list(values["risks"])
    required_constraints = _html_list(values["required_constraints"])
    hard_constraints = _html_list(values["hard_constraints"])
    non_guarantees = _html_list(values["non_guarantees"])
    secondary_objectives = _html_list(values["objectives"]["secondary"])
    fast_search_rows = "".join(
        "<tr><td>" + _html_text(key.replace("_", " ").title()) + "</td><td>"
        + _html_text(value) + "</td></tr>"
        for key, value in values["fast_search"].items()
        if key.startswith("stage_")
    )
    promotion_rows = "".join(
        "<tr><td><code>" + _html_text(item["stage"]) + "</code></td><td>"
        + _html_text(item["guarantee"]) + "</td></tr>"
        for item in values["promotion_ladder"]
    )
    current_evidence = _html_list(
        [f"{key}: {value}" for key, value in values["current_evidence"].items()]
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
  <title>Hydra-R3D evidence report</title>
  <style>
    :root {{ color-scheme: light; --ink:#0f172a; --muted:#475569; --line:#cbd5e1; --paper:#ffffff; --wash:#f8fafc; --accent:{semantics.color}; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:#e2e8f0; color:var(--ink); font-family:Georgia,'Times New Roman',serif; line-height:1.62; }}
    main {{ width:min(1120px,calc(100% - 32px)); margin:28px auto; background:var(--paper); box-shadow:0 18px 50px rgba(15,23,42,.14); }}
    header {{ padding:64px 72px 46px; border-bottom:1px solid var(--line); background:linear-gradient(140deg,#fff 58%,#eef2ff); }}
    header h1 {{ margin:0; font-family:Arial,Helvetica,sans-serif; font-size:clamp(2.2rem,5vw,4.4rem); letter-spacing:-.045em; line-height:.98; }}
    header h2 {{ margin:18px 0 30px; max-width:780px; font-size:clamp(1.05rem,2vw,1.4rem); color:var(--muted); font-weight:400; font-style:italic; }}
    .badge {{ display:inline-block; max-width:100%; padding:9px 14px; border-radius:7px; background:var(--accent); color:white; font-family:Arial,Helvetica,sans-serif; font-weight:700; font-size:.82rem; letter-spacing:.04em; }}
    .boundary {{ margin-top:18px; max-width:830px; padding-left:16px; border-left:4px solid var(--accent); color:var(--muted); }}
    article {{ padding:34px 72px 72px; }}
    section {{ margin:38px 0 52px; }}
    h3 {{ margin:0 0 14px; font-family:Arial,Helvetica,sans-serif; font-size:1.65rem; letter-spacing:-.02em; }}
    .kicker {{ display:block; margin:0 0 5px; color:#c2410c; font-family:Arial,Helvetica,sans-serif; font-size:.76rem; font-weight:800; letter-spacing:.11em; text-transform:uppercase; }}
    p {{ margin:12px 0; }}
    figure {{ margin:28px 0 36px; padding:10px; border:1px solid var(--line); background:var(--wash); break-inside:avoid; }}
    figure svg {{ display:block; width:100%; height:auto; }}
    figcaption {{ padding:12px 12px 6px; color:var(--muted); font-size:.9rem; }}
    figcaption strong {{ color:#c2410c; font-family:Arial,Helvetica,sans-serif; font-size:.76rem; letter-spacing:.08em; }}
    table {{ width:100%; border-collapse:collapse; margin:20px 0; font-size:.92rem; }}
    th,td {{ padding:10px 12px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
    th {{ color:#334155; background:#f1f5f9; font-family:Arial,Helvetica,sans-serif; }}
    code {{ overflow-wrap:anywhere; color:#334155; }}
    .grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px; }}
    .card {{ padding:18px; border:1px solid var(--line); background:var(--wash); }}
    .card strong {{ display:block; margin-bottom:5px; }}
    footer {{ padding:30px 72px; background:#0f172a; color:#cbd5e1; font-family:Arial,Helvetica,sans-serif; font-size:.86rem; }}
    @media (max-width:760px) {{ main {{ width:100%; margin:0; box-shadow:none; }} header,article,footer {{ padding-left:22px; padding-right:22px; }} .grid {{ grid-template-columns:1fr; }} table {{ display:block; overflow-x:auto; }} }}
    @media print {{ body {{ background:white; }} main {{ width:100%; margin:0; box-shadow:none; }} figure {{ break-inside:avoid; }} }}
  </style>
</head>
<body>
<main>
  <header>
    <h1>Hydra-R3D</h1>
    <h2>From an exact three-path circuit to an evidence-bounded 3-D filter</h2>
    <div class="badge">{_html_text(semantics.badge)}</div>
    <p class="boundary"><strong>{_html_text(semantics.headline)}</strong><br>{_html_text(semantics.evidence_boundary)}</p>
  </header>
  <article>
    <section>
      <span class="kicker">Introduction</span><h3>The electrical graph becomes the architecture</h3>
      <p>Hydra-R3D is a physical realization seed for a topology a conventional cascade does not express: one input divides into three two-resonator paths, three output-side cross-couplings exchange energy between paths, and a common manifold recombines them. Its appearance is a consequence of the electrical graph, not the objective.</p>
      <p><strong>Naming note:</strong> Hydra-6 is the project codename, not a literature-standard topology name. “Hydra” denotes the three parallel path heads that split and recombine; “6” denotes the six coupling-matrix resonant modes Ax, Ay, Bx, By, Cx, and Cy. Hydra-R3D is the physical realization.</p>
      <figure>{figures[ARCHITECTURE_SVG]}<figcaption><strong>FIGURE 1.</strong> {_html_text(semantics.caption)} Signed labels are normalized coupling-matrix entries; aperture signs and strengths still require extraction.</figcaption></figure>
    </section>
    <section>
      <span class="kicker">Design inputs</span><h3>The supplied contract</h3>
      <table><thead><tr><th>Constraint</th><th>Bound value</th><th>Purpose</th></tr></thead><tbody>
        <tr><td>Center / bandwidth</td><td>{values['f0']} / {values['bandwidth']} ({values['fractional_bandwidth']})</td><td>Maps the normalized target into bandpass frequency.</td></tr>
        <tr><td>Return loss</td><td>{values['return_loss']}</td><td>Circuit target, not a geometry result.</td></tr>
        <tr><td>Topology</td><td><code>{_html_text(values['topology'])}</code></td><td>Prevents silent collapse to a cascade.</td></tr>
        <tr><td>Finite zeros / cross-couplings</td><td>{values['zero_count']} / Ay-By, Ay-Cy, By-Cy</td><td>Pins the non-cascade cycles.</td></tr>
        <tr><td>Ports / envelope</td><td>WR-90 / {values['envelope']}</td><td>Fixes interfaces, modal accounting, and search bounds.</td></tr>
        <tr><td>Construction / material candidate</td><td>{values['parts']}-piece split block / {_html_text(values['material'])}</td><td>Makes pocket and aperture access checkable.</td></tr>
      </tbody></table>
      <p><strong>Required caller inputs, directly from the optimization contract:</strong></p><ul>{required_constraints}</ul>
      <p><strong>Hard constraints:</strong></p><ul>{hard_constraints}</ul>
      <p><strong>Primary objective:</strong> {_html_text(values['objectives']['primary'])}</p>
      <p><strong>Secondary objectives:</strong></p><ul>{secondary_objectives}</ul>
      <p>Missing constraints remain blockers or explicit idealizations; they are never guessed into a performance guarantee.</p>
    </section>
    <section>
      <span class="kicker">An agent, not just a model</span><h3>Fast search means staged search</h3>
      <table><thead><tr><th>Search stage</th><th>Contracted responsibility</th></tr></thead><tbody>{fast_search_rows}</tbody></table>
      <p>The surrogate state is <code>{_html_text(values['fast_search']['surrogate_current_state'])}</code>. Nuhertz is assigned the bounded role: {_html_text(values['fast_search']['nuhertz_role'])}.</p>
      <p>No wall-clock speed claim is made because this bundle contains no timing benchmark.</p>
      <p><strong>Early-stage prototype:</strong> the architecture and construction contract are concrete, but coupling coupons, a trained surrogate, the full-wave truth model, a tolerance ensemble, and hardware measurements remain future work.</p>
    </section>
    <section>
      <span class="kicker">Physical realization</span><h3>A dimensioned split-block seed</h3>
      <figure>{figures[CUTAWAY_SVG]}<figcaption><strong>FIGURE 2.</strong> {_html_text(semantics.caption)} The seed contains {values['cavity_count']} TE101 cavity candidates, {values['binding_count']} physical bindings, and three local cross-coupling features.</figcaption></figure>
      <p>The current map uses single-mode cavity seeds. A later multimode extension may introduce TE20/TM11 bases, but modal identity, degeneracy control, conversion, and higher-order port accounting must then be explicit constraints.</p>
    </section>
    <section>
      <span class="kicker">Correctness</span><h3>Correctness is an evidence ladder</h3>
      <figure>{figures[VALIDATION_SVG]}<figcaption><strong>FIGURE 3.</strong> {_html_text(semantics.caption)} A geometry or construction check is never relabeled as EM validation.</figcaption></figure>
      <table><thead><tr><th>Gate</th><th>Evidence</th><th>Boundary</th></tr></thead><tbody>
        <tr><td>Circuit</td><td>Exact graph contract; residual {values['residual']}</td><td>Normalized circuit only.</td></tr>
        <tr><td>Hash binding</td><td><code>{values['circuit_sha']}</code><br><code>{values['geometry_sha']}</code></td><td>Detects target/geometry substitution.</td></tr>
        <tr><td>Construction</td><td>{values['passed_checks']} of {values['check_count']} checks passed</td><td>Declared topology, contacts, access, and rules; no Maxwell solve.</td></tr>
        <tr><td>Full-wave</td><td>{solver_row}</td><td>Only an admitted, hash-matched result supports an EM claim.</td></tr>
        <tr><td>Hardware</td><td>No build or measurement evidence</td><td>No yield or measured-performance guarantee.</td></tr>
      </tbody></table>
      <p><strong>Promotion ladder, directly from the optimization contract:</strong></p>
      <table><thead><tr><th>Promotion stage</th><th>Narrow guarantee</th></tr></thead><tbody>{promotion_rows}</tbody></table>
      <p><strong>Current contract evidence:</strong></p><ul>{current_evidence}</ul>
      <p>There is no universal proof that an exotic design is correct. The defensible guarantee is that every promoted claim names its artifact, model, assumptions, acceptance mask, and evidence. Cross-solver agreement and mesh convergence reduce numerical risk; tolerance analysis and measurement are still required.</p>
    </section>
    <section>
      <span class="kicker">Verification strategy</span><h3>Put each tool in its proper role</h3>
      <table><thead><tr><th>Tool</th><th>Fast responsibility</th><th>Claim authority</th></tr></thead><tbody>
        <tr><td>Learned model</td><td>Propose, rank, estimate sensitivities, expose uncertainty</td><td>None outside its calibrated domain; never self-certifying.</td></tr>
        <tr><td>Circuit-exact filterlib</td><td>Synthesize the pinned graph</td><td>Circuit target only.</td></tr>
        <tr><td>Nuhertz / FilterSolutions</td><td>Independent conventional-filter synthesis or design-entry cross-check</td><td>Reference, not a 3-D full-wave oracle for this topology.</td></tr>
        <tr><td>HFSS or canonical full-wave solver</td><td>Solve the exact hash-bound 3-D model</td><td>Simulation evidence after admission gates pass.</td></tr>
        <tr><td>Fabrication and VNA</td><td>Test tolerances and hardware behavior</td><td>Hardware evidence for measured articles and conditions.</td></tr>
      </tbody></table>
      <p><strong>Current solver state:</strong> {solver_row}</p>
    </section>
    <section>
      <span class="kicker">Challenges ahead</span><h3>Known risks and claim limits</h3>
      <ul>{risks}</ul>
      <p>All {values['uncalibrated_count']} of {values['binding_count']} aperture bindings are uncalibrated first-geometry seeds. The housing uses ideal PEC boundaries. Finite conductivity, roughness, seam loss, tool radii, and tolerance yield are not validated.</p>
      <p><strong>Structured non-guarantees:</strong></p><ul>{non_guarantees}</ul>
      <p>This artifact does not establish novelty, human impossibility, superiority, shop-floor manufacturability, EM performance, or measured performance beyond the badge at the top of this report.</p>
    </section>
    <section>
      <span class="kicker">Why it matters</span><h3>Make exotic topology auditable</h3>
      <p>The point is not a decorative 3-D shape. It is a machine-readable chain from an exact non-cascade graph, through stable physical references and construction gates, to a future hash-bound truth solve. Failed ideas can be rejected cheaply, and a successful idea cannot outrun its evidence.</p>
    </section>
    <section>
      <span class="kicker">Conclusions</span><h3>A concrete seed, with the hard claims still ahead</h3>
      <p>Hydra-R3D turns the 1-to-3 / parallel-path / recombination idea into a concrete six-cavity X-band construction seed and a bounded inverse-design contract. The next scientific milestone is calibrated coupling coupons followed by an admitted full-wave run of the exact bound geometry; robustness and hardware claims come later.</p>
    </section>
    <section>
      <span class="kicker">References and provenance</span><h3>RFfabDT concept lineage</h3>
      <p>Reviewed repository <code>{_html_text(RFABDT_PROVENANCE['repository'])}</code>, commit <code>{RFABDT_PROVENANCE['commit']}</code>, license {RFABDT_PROVENANCE['license']}. Runtime code imported: {str(RFABDT_PROVENANCE['runtime_code_imported']).lower()}. Ansys translator reused: {str(RFABDT_PROVENANCE['ansys_translator_reused']).lower()}.</p>
      <ul>{rfabdt_concepts}</ul>
    </section>
  </article>
  <footer>Artifact {_html_text(values['artifact_id'])} | deterministic report bundle | {_html_text(semantics.badge)}</footer>
</main>
</body>
</html>
"""


def build_hydra_r3d_report_artifacts(
    design: HydraR3DDesign,
    construction: Mapping[str, Any],
    stage: Mapping[str, Any],
) -> dict[str, str]:
    """Build all five report artifacts in memory and in deterministic order."""

    semantics = stage_semantics(design, construction, stage)
    architecture = hydra_r3d_architecture_svg(design, semantics)
    cutaway = hydra_r3d_stage_cutaway_svg(design, semantics)
    ladder = hydra_r3d_validation_ladder_svg(design, construction, stage, semantics)
    figures = {
        ARCHITECTURE_SVG: architecture,
        CUTAWAY_SVG: cutaway,
        VALIDATION_SVG: ladder,
    }
    markdown = hydra_r3d_report_markdown(design, construction, stage, semantics)
    standalone_html = hydra_r3d_report_html(
        design,
        construction,
        stage,
        figures,
        semantics,
    )
    return {
        REPORT_MARKDOWN: markdown,
        REPORT_HTML: standalone_html,
        ARCHITECTURE_SVG: architecture,
        CUTAWAY_SVG: cutaway,
        VALIDATION_SVG: ladder,
    }


def write_hydra_r3d_report(
    output_dir: str | Path,
    *,
    design: HydraR3DDesign,
    construction: Mapping[str, Any],
    stage: Mapping[str, Any],
) -> dict[str, Any]:
    """Write a deterministic Markdown/HTML/SVG bundle and return its digests."""

    root = Path(output_dir).expanduser()
    if root.exists() and not root.is_dir():
        raise NotADirectoryError(str(root))
    root.mkdir(parents=True, exist_ok=True)
    artifacts = build_hydra_r3d_report_artifacts(design, construction, stage)
    for name in REPORT_FILES:
        (root / name).write_text(artifacts[name], encoding="utf-8", newline="\n")
    semantics = stage_semantics(design, construction, stage)
    return {
        "schema": REPORT_SCHEMA,
        "encoding": ENCODING,
        "artifact_id": design.artifact_id,
        "stage": semantics.stage,
        "badge": semantics.badge,
        "files": [
            {
                "name": name,
                "media_type": (
                    "text/markdown"
                    if name.endswith(".md")
                    else "text/html"
                    if name.endswith(".html")
                    else "image/svg+xml"
                ),
                "sha256": _sha256_text(artifacts[name]),
                "bytes": len(artifacts[name].encode("utf-8")),
            }
            for name in REPORT_FILES
        ],
    }


generate_hydra_r3d_report = write_hydra_r3d_report


__all__ = [
    "ARCHITECTURE_SVG",
    "CUTAWAY_SVG",
    "REPORT_FILES",
    "REPORT_HTML",
    "REPORT_MARKDOWN",
    "REPORT_SCHEMA",
    "StageSemantics",
    "VALIDATION_SVG",
    "build_hydra_r3d_report_artifacts",
    "generate_hydra_r3d_report",
    "hydra_r3d_architecture_svg",
    "hydra_r3d_report_html",
    "hydra_r3d_report_markdown",
    "hydra_r3d_stage_cutaway_svg",
    "hydra_r3d_validation_ladder_svg",
    "stage_semantics",
    "write_hydra_r3d_report",
]
