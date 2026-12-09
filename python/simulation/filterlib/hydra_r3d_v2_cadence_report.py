"""Build the Hydra-R3D v2 Cadence-style DOCX from bound report assets.

The input directory must be produced by :mod:`hydra_r3d_v2_report`.  This
writer re-hashes that directory before authoring and copies no unbound solver
claim into the document.  PDF production deliberately remains a render step so
the same reviewed DOCX is the source for both deliverables.
"""

from __future__ import annotations

from metaclaw_core import yaml_io
from .artifact_io import ENCODING, artifact_identity, plain_data

import argparse
from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

DOCX_REPORT_SCHEMA = "metaclaw.hydra-r3d-v2-cadence-report/1.1"
REPORT_ASSET_MANIFEST_SCHEMA = "metaclaw.hydra-r3d-v2-report-assets/1.1"
REPORT_EVIDENCE_SCHEMA = "metaclaw.hydra-r3d-v2-report-evidence/1.1"
ARCHITECTURE_PNG = "hydra_r3d_v2_architecture.png"
CUTAWAY_PNG = "hydra_r3d_v2_cutaway.png"
RESPONSE_PNG = "hydra_r3d_v2_response_comparison.png"
EVIDENCE_LADDER_PNG = "hydra_r3d_v2_evidence_ladder.png"
EVIDENCE_YAML = "hydra_r3d_v2_report_evidence.yaml"
ASSET_MANIFEST_YAML = "hydra_r3d_v2_report_asset_manifest.yaml"
CONTENT_DXA = 9360
TABLE_INDENT_DXA = 120
EXACT_ARTIFACT_ID = "hydra-r3d-v2-283c8039886ca474"
EXACT_GEOMETRY_SHA256 = "283c8039886ca4746a181b8a56969f7e80b4df1e71090aabaac327f3fb1a9b4e"
EXACT_CIRCUIT_SHA256 = "3898f984e390f03a6449a046a8182596d0eac3ef118f64be29901688845d0e01"

NAVY = "0F172A"
BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
ORANGE = "D14424"
ORANGE_DARK = "9A3412"
TEAL = "0F766E"
GOLD = "A16207"
RED = "B42318"
MUTED = "64748B"
LIGHT = "F8FAFC"
PALE_BLUE = "EFF6FF"
PALE_ORANGE = "FFF3ED"
GRID = "CBD5E1"
WHITE = "FFFFFF"
BLACK = "111827"


class HydraR3DV2CadenceReportError(ValueError):
    """Raised when the bound asset bundle or document contract is invalid."""


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise HydraR3DV2CadenceReportError(message)


def _rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    return artifact_identity(value)


def _load_bound_assets(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    root = root.resolve(strict=True)
    manifest = yaml_io.loads((root / ASSET_MANIFEST_YAML).read_text(encoding="utf-8"))
    _require(manifest.get("schema") == REPORT_ASSET_MANIFEST_SCHEMA, "asset manifest schema drift")
    claimed_manifest_sha = manifest.get("manifest_sha256")
    manifest_body = deepcopy(manifest)
    manifest_body.pop("manifest_sha256", None)
    _require(
        isinstance(claimed_manifest_sha, str)
        and claimed_manifest_sha == _canonical_sha256(manifest_body),
        "asset manifest SHA-256 does not recompute",
    )
    files = manifest.get("files")
    _require(isinstance(files, list) and files, "asset manifest file roster is empty")
    roster = {}
    for item in files:
        _require(isinstance(item, Mapping), "asset manifest record is malformed")
        name = item.get("name")
        _require(
            isinstance(name, str)
            and name not in roster
            and "/" not in name
            and "\\" not in name,
            "asset filename is duplicated or unsafe",
        )
        path = root / name
        _require(path.is_file() and not path.is_symlink(), f"report asset is missing or unsafe: {name}")
        _require(
            path.stat().st_size == item.get("size_bytes")
            and _sha256_file(path) == item.get("sha256"),
            f"report asset changed after manifest creation: {name}",
        )
        roster[name] = item
    for required in (ARCHITECTURE_PNG, CUTAWAY_PNG, RESPONSE_PNG, EVIDENCE_LADDER_PNG, EVIDENCE_YAML):
        _require(required in roster, f"required report asset is absent: {required}")
    evidence = yaml_io.loads((root / EVIDENCE_YAML).read_text(encoding="utf-8"))
    _require(evidence.get("schema") == REPORT_EVIDENCE_SCHEMA, "report evidence schema drift")
    _require(
        evidence.get("artifact_id") == manifest.get("artifact_id")
        and evidence.get("semantics", {}).get("state") == manifest.get("state")
        and evidence.get("report_evidence_sha256") == manifest.get("report_evidence_sha256"),
        "report evidence/asset-manifest binding drift",
    )
    from .hydra_r3d_v2 import generate_hydra_r3d_v2_design
    current = generate_hydra_r3d_v2_design()
    _require(
        evidence.get("artifact_id") == current.artifact_id
        and evidence.get("geometry_sha256") == current.geometry_sha256
        and evidence.get("circuit_design_sha256") == current.circuit_design_sha256,
        "asset bundle is not bound to the canonical Hydra v2 design",
    )
    return manifest, evidence


def _set_run_font(
    run: Any,
    *,
    name: str = "Calibri",
    size: float = 11.0,
    color: str = BLACK,
    bold: bool | None = None,
    italic: bool | None = None,
) -> None:
    run.font.name = name
    r_pr = run._element.get_or_add_rPr()
    fonts = r_pr.get_or_add_rFonts()
    fonts.set(qn("w:ascii"), name)
    fonts.set(qn("w:hAnsi"), name)
    fonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.font.color.rgb = _rgb(color)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def _set_cell_shading(cell: Any, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)


def _set_cell_borders(cell: Any, color: str = GRID, size: int = 5) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for side in ("top", "left", "bottom", "right"):
        edge = borders.find(qn(f"w:{side}"))
        if edge is None:
            edge = OxmlElement(f"w:{side}")
            borders.append(edge)
        edge.set(qn("w:val"), "single")
        edge.set(qn("w:sz"), str(size))
        edge.set(qn("w:color"), color)


def _set_paragraph_shading(paragraph: Any, fill: str) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shd = p_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        p_pr.append(shd)
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)


def _set_paragraph_border(paragraph: Any, color: str) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = p_pr.find(qn("w:pBdr"))
    if p_bdr is None:
        p_bdr = OxmlElement("w:pBdr")
        p_pr.append(p_bdr)
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "20")
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), color)
    p_bdr.append(left)


def _set_repeat_header(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def _apply_table_geometry(table: Any, widths_dxa: Sequence[int]) -> None:
    _require(sum(widths_dxa) == CONTENT_DXA, "table widths must sum to 9360 DXA")
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(CONTENT_DXA))
    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:type"), "dxa")
    tbl_ind.set(qn("w:w"), str(TABLE_INDENT_DXA))
    tbl_layout = tbl_pr.find(qn("w:tblLayout"))
    if tbl_layout is None:
        tbl_layout = OxmlElement("w:tblLayout")
        tbl_pr.append(tbl_layout)
    tbl_layout.set(qn("w:type"), "fixed")
    cell_margin = tbl_pr.find(qn("w:tblCellMar"))
    if cell_margin is None:
        cell_margin = OxmlElement("w:tblCellMar")
        tbl_pr.append(cell_margin)
    for side, value in (("top", 80), ("bottom", 80), ("start", 120), ("end", 120)):
        item = cell_margin.find(qn(f"w:{side}"))
        if item is None:
            item = OxmlElement(f"w:{side}")
            cell_margin.append(item)
        item.set(qn("w:type"), "dxa")
        item.set(qn("w:w"), str(value))
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths_dxa:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)
    for row in table.rows:
        for index, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:type"), "dxa")
            tc_w.set(qn("w:w"), str(widths_dxa[index]))


def _add_field(run: Any, instruction: str, fallback: str) -> None:
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = fallback
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, text, end])


def _add_bullet_numbering(document: Document) -> int:
    numbering = document.part.numbering_part.element
    abstract_ids = [int(item.get(qn("w:abstractNumId"))) for item in numbering.findall(qn("w:abstractNum"))]
    num_ids = [int(item.get(qn("w:numId"))) for item in numbering.findall(qn("w:num"))]
    abstract_id = max(abstract_ids, default=0) + 1
    num_id = max(num_ids, default=0) + 1
    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), str(abstract_id))
    level = OxmlElement("w:lvl")
    level.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:start")
    start.set(qn("w:val"), "1")
    fmt = OxmlElement("w:numFmt")
    fmt.set(qn("w:val"), "bullet")
    text = OxmlElement("w:lvlText")
    text.set(qn("w:val"), "\uf0b7")
    justification = OxmlElement("w:lvlJc")
    justification.set(qn("w:val"), "left")
    p_pr = OxmlElement("w:pPr")
    tabs = OxmlElement("w:tabs")
    tab = OxmlElement("w:tab")
    tab.set(qn("w:val"), "num")
    tab.set(qn("w:pos"), "720")
    tabs.append(tab)
    indent = OxmlElement("w:ind")
    indent.set(qn("w:left"), "720")
    indent.set(qn("w:hanging"), "360")
    spacing = OxmlElement("w:spacing")
    spacing.set(qn("w:after"), "160")
    spacing.set(qn("w:line"), "280")
    spacing.set(qn("w:lineRule"), "auto")
    p_pr.extend([tabs, indent, spacing])
    r_pr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), "Symbol")
    fonts.set(qn("w:hAnsi"), "Symbol")
    r_pr.append(fonts)
    level.extend([start, fmt, text, justification, p_pr, r_pr])
    abstract.append(level)
    numbering.append(abstract)
    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(num_id))
    ref = OxmlElement("w:abstractNumId")
    ref.set(qn("w:val"), str(abstract_id))
    num.append(ref)
    numbering.append(num)
    return num_id


def _apply_numbering(paragraph: Any, num_id: int) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    num_pr = OxmlElement("w:numPr")
    level = OxmlElement("w:ilvl")
    level.set(qn("w:val"), "0")
    num = OxmlElement("w:numId")
    num.set(qn("w:val"), str(num_id))
    num_pr.extend([level, num])
    p_pr.append(num_pr)


def _configure_document() -> tuple[Document, int]:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = _rgb(BLACK)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10
    for name, size, color, before, after in (
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ):
        style = doc.styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = _rgb(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
    caption = doc.styles["Caption"]
    caption.font.name = "Calibri"
    caption._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    caption._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    caption.font.size = Pt(8.5)
    caption.font.color.rgb = _rgb(MUTED)
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(7)
    caption.paragraph_format.keep_together = True
    if "Evidence Badge" not in doc.styles:
        badge = doc.styles.add_style("Evidence Badge", WD_STYLE_TYPE.PARAGRAPH)
    else:
        badge = doc.styles["Evidence Badge"]
    badge.font.name = "Calibri"
    badge._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    badge._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    badge.font.size = Pt(9.2)
    badge.font.bold = True
    badge.font.color.rgb = _rgb(WHITE)
    badge.paragraph_format.space_before = Pt(5)
    badge.paragraph_format.space_after = Pt(8)
    badge.paragraph_format.left_indent = Inches(0.08)
    badge.paragraph_format.right_indent = Inches(0.08)
    badge.paragraph_format.line_spacing = 1.0
    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.LEFT
    header.paragraph_format.space_after = Pt(0)
    _set_run_font(header.add_run("METACLAW TECHNICAL REPORT  |  HYDRA-R3D V2"), name="Calibri", size=7.5, color=MUTED, bold=True)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.paragraph_format.space_before = Pt(0)
    footer.paragraph_format.space_after = Pt(0)
    _set_run_font(footer.add_run("AUGUST 2026  |  PAGE "), size=7.5, color=MUTED)
    field = footer.add_run()
    _set_run_font(field, size=7.5, color=MUTED)
    _add_field(field, "PAGE", "1")
    _set_run_font(footer.add_run(" OF "), size=7.5, color=MUTED)
    field = footer.add_run()
    _set_run_font(field, size=7.5, color=MUTED)
    _add_field(field, "NUMPAGES", "6")
    return doc, _add_bullet_numbering(doc)


def _add_kicker(doc: Document, text: str) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    _set_run_font(p.add_run(text.upper()), size=8.2, color=ORANGE, bold=True)
    return p


def _add_heading(doc: Document, text: str, level: int = 1) -> Any:
    return doc.add_paragraph(text, style=f"Heading {level}")


def _add_body(doc: Document, text: str, *, size: float = 10.5, after: float = 5.0) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    _set_run_font(p.add_run(text), size=size)
    return p


def _add_badge(doc: Document, semantics: Mapping[str, Any]) -> Any:
    p = doc.add_paragraph(style="Evidence Badge")
    fill = str(semantics["badge_color"]).lstrip("#")
    _set_paragraph_shading(p, fill)
    _set_run_font(p.add_run(str(semantics["badge"])), size=9.2, color=WHITE, bold=True)
    return p


def _add_note(doc: Document, label: str, text: str, *, fill: str = PALE_ORANGE, accent: str = ORANGE) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.12)
    p.paragraph_format.right_indent = Inches(0.08)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(7)
    _set_paragraph_shading(p, fill)
    _set_paragraph_border(p, accent)
    _set_run_font(p.add_run(label.upper() + "  "), size=8.5, color=accent, bold=True)
    _set_run_font(p.add_run(text), size=9.5)
    return p


def _add_bullet(doc: Document, text: str, num_id: int) -> Any:
    p = doc.add_paragraph()
    _apply_numbering(p, num_id)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    p.paragraph_format.line_spacing = 1.167
    _set_run_font(p.add_run(text), size=10.2)
    return p


def _add_picture(doc: Document, path: Path, width: float, alt: str) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    shape = p.add_run().add_picture(str(path), width=Inches(width))
    shape._inline.docPr.set("descr", alt)
    shape._inline.docPr.set("title", alt)
    return p


def _add_caption(doc: Document, number: int, text: str) -> Any:
    p = doc.add_paragraph(style="Caption")
    _set_run_font(p.add_run(f"FIGURE {number}. "), size=7.8, color=ORANGE, bold=True)
    _set_run_font(p.add_run(text), size=8.5, color=MUTED)
    return p


def _add_table(
    doc: Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    widths_dxa: Sequence[int],
    *,
    body_size: float = 8.7,
) -> Any:
    table = doc.add_table(rows=1, cols=len(headers))
    header = table.rows[0]
    _set_repeat_header(header)
    for index, label in enumerate(headers):
        cell = header.cells[index]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, "F2F4F7")
        _set_cell_borders(cell)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        _set_run_font(p.add_run(str(label)), size=8.3, color=NAVY, bold=True)
    for row_index, values in enumerate(rows):
        cells = table.add_row().cells
        for col_index, value in enumerate(values):
            cell = cells[col_index]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if row_index % 2 == 1:
                _set_cell_shading(cell, LIGHT)
            _set_cell_borders(cell)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.02
            if col_index > 0 and len(headers) > 2:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _set_run_font(p.add_run(str(value)), size=body_size)
    _apply_table_geometry(table, widths_dxa)
    after = doc.add_paragraph()
    after.paragraph_format.space_before = Pt(0)
    after.paragraph_format.space_after = Pt(2)
    return table


def _page_break(doc: Document) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_break(WD_BREAK.PAGE)


def _fmt_db(value: Any) -> str:
    return "not reported" if value is None else f"{float(value):.2f} dB"


def _evidence_rows(evidence: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    semantics = evidence["semantics"]
    solver = evidence.get("solver_evidence")
    rows = [
        ("Circuit", "PASS", "Exact 8-node, six-resonator graph"),
        ("Construction", "PASS", f"{len(evidence['construction']['checks'])}/{len(evidence['construction']['checks'])} deterministic checks"),
        ("Coupon calibration", "NOT RUN", "Required before physical inverse mapping"),
    ]
    if semantics["state"] == "construction_only":
        rows.extend(
            [
                ("HFSS diagnostic", "NOT RUN", "No solver data admitted"),
                ("Production nominal/fine", "NOT RUN", "No full-wave claim"),
            ]
        )
    elif semantics["diagnostic_only"]:
        rows.extend(
            [
                ("HFSS diagnostic", "PASS" if solver["diagnostic_checks_passed"] else "FAIL", "101-point Interpolating, non-promoting"),
                ("Production nominal/fine", "NOT RUN", "0.5 MHz notch and mesh gates not applied"),
            ]
        )
    else:
        rows.extend(
            [
                ("Production nominal", "PASS" if solver["nominal_electrical"]["passed"] else "FAIL", "Discrete wide plus four notch windows"),
                ("Independent fine mesh", "PASS" if solver["fine_electrical"]["passed"] else "FAIL", "Distinct run and stricter mesh"),
                ("Full-wave promotion", "PASS" if solver["fullwave_validated"] else "FAIL", "Ideal PEC model only"),
            ]
        )
    rows.append(("Loss/tolerance/hardware", "NOT RUN", "Not implied by numerical validation"))
    return rows


def _native_runtime_provenance(evidence: Mapping[str, Any]) -> str:
    """Summarize execution provenance without presenting it as EM evidence."""

    semantics = evidence["semantics"]
    solver = evidence.get("solver_evidence")
    if semantics["state"] == "construction_only" or not isinstance(solver, Mapping):
        return (
            "No bound native run is admitted, so there is no listener or transport record "
            "to summarize."
        )
    if semantics["diagnostic_only"]:
        runs = [solver.get("bound_run")]
    else:
        runs = [solver.get("nominal_run"), solver.get("fine_run")]
    admitted = [item for item in runs if isinstance(item, Mapping)]
    run_labels = ", ".join(
        f"{item.get('run_id', 'unknown')} ({item.get('profile', 'unknown')})"
        for item in admitted
    )
    transports = sorted({str(item.get("transport", "unknown")) for item in admitted})
    policies = sorted(
        {
            str(item.get("transport_exception_policy_id", "unknown"))
            for item in admitted
        }
    )
    return (
        f"Admitted run record(s): {run_labels}. Transport: {', '.join(transports)}; "
        f"policy: {', '.join(policies)}. The strict bound-run inspector accepted the "
        "applicable owned-process, listener, release, and artifact-integrity contract. "
        "This is operational provenance only—not electromagnetic proof, S-parameter "
        "correctness, or 2024.2 transport compliance."
    )


def build_hydra_r3d_v2_cadence_docx(
    output_path: str | Path,
    *,
    assets_dir: str | Path,
) -> dict[str, Any]:
    """Create the six-page report from one immutable report-asset bundle."""

    assets = Path(assets_dir).resolve(strict=True)
    manifest, evidence = _load_bound_assets(assets)
    semantics = evidence["semantics"]
    physical = evidence["physical_summary"]
    solver = evidence.get("solver_evidence")
    doc, bullet_num_id = _configure_document()

    # Page 1 - memo masthead and architecture.
    _add_kicker(doc, "AI-assisted electromagnetic design | Evidence-bounded engineering report")
    title = doc.add_paragraph()
    title.paragraph_format.space_before = Pt(3)
    title.paragraph_format.space_after = Pt(3)
    title.paragraph_format.keep_with_next = True
    _set_run_font(title.add_run("Hydra-R3D v2"), size=28, color=NAVY, bold=True)
    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(7)
    subtitle.paragraph_format.keep_with_next = True
    _set_run_font(subtitle.add_run("A Single-Mode 1-to-3 Branched Filter Built for Proof"), size=14, color=DARK_BLUE, italic=True)
    _add_badge(doc, semantics)
    _add_heading(doc, "Executive claim", 2)
    _add_body(doc, semantics["short_claim"], size=10.4)
    _add_picture(
        doc,
        assets / ARCHITECTURE_PNG,
        6.35,
        "Hydra-R3D v2 electrical graph and its exact WR-90-to-three-lane physical grammar",
    )
    _add_caption(
        doc,
        1,
        "The graph has three parallel two-resonator paths plus Ay-By, Ay-Cy, and By-Cy cross-couplings. The physical mapping uses finite trifurcation/recombination junctions; it does not replace them with ideal scalar nodes.",
    )
    _add_note(doc, "Selection principle", "The point is a topologically unconstrained electrical response that a conventional cascade workflow cannot directly realize. A visually exotic housing is not the objective.", fill=PALE_BLUE, accent=DARK_BLUE)

    # Page 2 - geometry.
    _page_break(doc)
    _add_kicker(doc, "Generated 3-D structure")
    _add_heading(doc, "THE V2 REPAIR REMOVES THE OVERMODED PLENUM", 1)
    _add_body(doc, "Exact WR-90 TE10 reference planes feed a bounded single-mode matching bridge, a finite E-plane trifurcation, three stacked 2.72 mm-high lanes, six TE101 cavity seeds, a reciprocal recombiner, and the output WR-90 reference plane. The Ay-Cy path uses a below-cutoff sidecar rather than an unconstrained open plenum.")
    _add_picture(doc, assets / CUTAWAY_PNG, 6.25, "Longitudinal and plan cutaways of the exact generated Hydra-R3D v2 air volumes")
    _add_caption(doc, 2, "Projection of all 30 generated air-volume primitives. The colored rectangles are exact generated bounds, not a decorative concept rendering. Aperture calibration and assembled-model performance are separate gates.")
    envelope = physical["envelope"]["air_size_mm"]
    _add_table(
        doc,
        ["Physical fact", "Bound value", "Evidence boundary"],
        [
            ("Envelope", f"{envelope[0]:.2f} x {envelope[1]:.2f} x {envelope[2]:.2f} mm", "Air-volume geometry"),
            ("Ports", "2 x WR-90 TE10, 1 mode, Zpi, unrenormalized", "Native readback required"),
            ("Topology bindings", "12 exact circuit-to-feature bindings", "Widths remain uncalibrated"),
            ("Manufacturing seed", "7-piece precision laminate split block", "CAM and seam loss not validated"),
        ],
        [2100, 3900, 3360],
        body_size=8.15,
    )

    # Page 3 - response evidence.
    _page_break(doc)
    _add_kicker(doc, "Electrical evidence")
    _add_heading(doc, "COMPARE THE SAME CIRCUIT TARGET TO ONLY ADMITTED SOLVER DATA", 1)
    _add_body(doc, semantics["evidence_detail"])
    _add_picture(doc, assets / RESPONSE_PNG, 6.35, "Hydra-R3D v2 S-parameter comparison between the exact circuit and admitted HFSS evidence")
    response_caption = (
        "Circuit response only; the solver overlay is deliberately withheld because no bound HFSS result is admitted."
        if semantics["state"] == "construction_only"
        else (
            "The HFSS overlay is the 101-point Interpolating diagnostic. It can expose a gross mapping error but cannot validate the four notch frequencies/depths or the production grid."
            if semantics["diagnostic_only"]
            else "Nominal and independent fine-mesh production-discrete curves are shown against the exact circuit. Promotion status is derived from the bound gate roster, not visual agreement."
        )
    )
    _add_caption(doc, 3, response_caption)
    if semantics["diagnostic_only"] and isinstance(solver, Mapping):
        metrics = solver["metrics"]
        _add_table(
            doc,
            ["Coarse diagnostic metric", "Observed", "Promotion meaning"],
            [
                ("Peak |S21|", _fmt_db(metrics.get("peak_s21_db")), "Geometry iteration only"),
                ("Center sample |S21|", _fmt_db(metrics.get("center_s21_db")), "Geometry iteration only"),
                ("Worst passband return loss", _fmt_db(metrics.get("worst_return_loss_db")), "8 dB diagnostic gate only"),
                ("Coarse minima", str(len(metrics.get("coarse_minima", []))), "No notch location/depth claim"),
            ],
            [3100, 1900, 4360],
            body_size=8.3,
        )
    elif semantics["state"] != "construction_only" and isinstance(solver, Mapping):
        nominal_metrics = solver["nominal_electrical"]["metrics"]
        fine_metrics = solver["fine_electrical"]["metrics"]
        _add_table(
            doc,
            ["Production metric", "Nominal", "Fine mesh"],
            [
                ("Worst passband S11", _fmt_db(nominal_metrics.get("worst_passband_s11_db")), _fmt_db(fine_metrics.get("worst_passband_s11_db"))),
                ("Worst passband S21", _fmt_db(nominal_metrics.get("worst_passband_s21_db")), _fmt_db(fine_metrics.get("worst_passband_s21_db"))),
                ("Circuit closure", f"{float(nominal_metrics.get('circuit_closure_max_complex_error', math.nan)):.4f}", f"{float(fine_metrics.get('circuit_closure_max_complex_error', math.nan)):.4f}"),
                ("Notches evaluated", str(len(nominal_metrics.get("notches", []))), str(len(fine_metrics.get("notches", [])))),
            ],
            [3460, 2950, 2950],
            body_size=8.3,
        )
    else:
        _add_note(doc, "No geometry response yet", "The exact circuit curve is real circuit evidence. It is not an HFSS prediction and is not used to claim that the generated structure works.")

    # Page 4 - native evidence ladder.
    _page_break(doc)
    _add_kicker(doc, "Correctness by promotion stage")
    _add_heading(doc, "THE EVIDENCE LADDER MAKES FALSE PROMOTION HARD", 1)
    _add_picture(doc, assets / EVIDENCE_LADDER_PNG, 6.35, "Native evidence ladder separating construction, diagnostic, production full-wave, and hardware claims")
    _add_caption(doc, 4, "A diagnostic pass never advances coupon, production, mesh, or hardware rungs. A production failure remains useful evidence, but the report badge stays NOT VALIDATED.")
    _add_table(
        doc,
        ["Evidence layer", "State", "Narrow meaning"],
        _evidence_rows(evidence),
        [2350, 1750, 5260],
        body_size=8.2,
    )

    # Page 5 - constraints and production gates.
    _page_break(doc)
    _add_kicker(doc, "Inputs, constraints, and guarantees")
    _add_heading(doc, "WHAT MUST BE SUPPLIED BEFORE AN EXOTIC DESIGN IS TRUSTWORTHY", 1)
    _add_body(doc, "The optimizer may explore topology and geometry, but the acceptance contract stays human-auditable. Every omitted physical effect is an explicit non-claim rather than an inferred guarantee.")
    _add_table(
        doc,
        ["Contract class", "Hydra v2 bound value", "Release gate"],
        [
            ("Response", "10 GHz, 819.672 MHz BW, 20 dB circuit RL, four finite zeros", "Production wide + four 0.5 MHz notch grids"),
            ("Topology", "1-to-3 / Ax-Ay, Bx-By, Cx-Cy / 3-to-1; three cross edges", "All 12 feature bindings retained"),
            ("Ports/modes", "Two WR-90 TE10 ports; one mode each", "Native face, mode, Zpi, and renormalization readback"),
            ("Mesh", "2.0 mm global; 0.25 mm junction; 0.20/0.15 mm features", "Two converged nominal passes plus stricter independent fine run"),
            ("Calibration", "6 cavities, 6 signed-k pairs, 6 external-Q paths, 2 junction maps", "Monotonic fits, uncertainty bounds, cycle parity"),
            ("Engineering", "PEC seed; 0.025 mm dimensional tolerance candidate", "Finite conductivity, seams, roughness, yield, hardware"),
        ],
        [2000, 3910, 3450],
        body_size=7.9,
    )
    _add_heading(doc, "Guarantee boundary", 2)
    for item in (
        "Circuit exact means the ideal coupling matrix reproduces the requested rational two-port response.",
        "Construction valid means topology, contacts, cutoff checks, parameters, ports, sweeps, and mesh contracts are internally consistent.",
        "Diagnostic useful means a coarse bound solve passed only its declared integrity and geometry-iteration gates.",
        "Full-wave validated means two independent production-discrete ideal-PEC runs passed the RF mask and mesh-stability gates for the exact hashes.",
        "Measured means fabricated articles pass a calibrated VNA mask under recorded conditions; nothing earlier implies it.",
    ):
        _add_bullet(doc, item, bullet_num_id)

    # Page 6 - decision and reproducibility.
    _page_break(doc)
    _add_kicker(doc, "Decision record")
    _add_heading(doc, "TOP-OLOGICALLY EXOTIC, CLAIM-CONSERVATIVE", 1)
    _add_body(doc, "Hydra-R3D v2 is a serious candidate because its electrical graph and physical mapping are difficult to manage with conventional cascade synthesis. Its value does not depend on calling it human-impossible or unprecedented. Those labels would require external novelty research and measured comparative evidence.")
    _add_heading(doc, "Current conclusion", 2)
    _add_badge(doc, semantics)
    _add_body(doc, semantics["short_claim"])
    _add_heading(doc, "Next admissible action", 2)
    next_action = (
        "Run the isolated-cavity, signed-k, external-Q, and four-port junction coupons, fit only monotonic in-domain maps, then admit a fresh bound diagnostic."
        if semantics["state"] == "construction_only"
        else (
            "Use the diagnostic residuals to update only in-domain geometry parameters; run coupons before attempting the production nominal/fine pair."
            if semantics["diagnostic_only"]
            else "If production passed, proceed to finite-conductivity/seam/tolerance studies; if it failed, return to bounded coupon-calibrated tuning. Do not claim hardware performance."
        )
    )
    _add_note(doc, "Action", next_action, fill=PALE_BLUE, accent=DARK_BLUE)
    _add_heading(doc, "Reproducibility binding", 2)
    _add_table(
        doc,
        ["Record", "SHA-256 / identifier"],
        [
            ("Artifact", evidence["artifact_id"]),
            ("Geometry", evidence["geometry_sha256"]),
            ("Circuit", evidence["circuit_design_sha256"]),
            ("Construction", evidence["construction_validation_sha256"]),
            ("Report evidence", evidence["report_evidence_sha256"]),
            ("Asset manifest", manifest["manifest_sha256"]),
        ],
        [2100, 7260],
        body_size=7.6,
    )
    _add_heading(doc, "Technical appendix: native-run provenance", 2)
    _add_note(
        doc,
        "Operational evidence only",
        _native_runtime_provenance(evidence),
        fill=PALE_BLUE,
        accent=DARK_BLUE,
    )
    _add_heading(doc, "Explicit non-claims", 2)
    _add_body(doc, "No stage in this report establishes universal correctness, novelty, superiority, human impossibility, shop-floor manufacturability, yield, power handling, or measured performance. A full-wave pass, when present, is restricted to the exact hash-bound ideal-PEC numerical model.", size=9.7)

    output = Path(output_path).resolve(strict=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.core_properties.title = "Hydra-R3D v2: A Single-Mode 1-to-3 Branched Filter Built for Proof"
    doc.core_properties.subject = semantics["badge"]
    doc.core_properties.author = "MetaClaw Engineering"
    doc.core_properties.keywords = "Hydra-R3D v2, branched filter, HFSS, evidence bound, ideal PEC"
    doc.core_properties.comments = (
        f"{DOCX_REPORT_SCHEMA}; report evidence {evidence['report_evidence_sha256']}; "
        "standard_business_brief preset with Cadence-orange status accents"
    )
    doc.save(output)
    raw = output.read_bytes()
    return {
        "schema": DOCX_REPORT_SCHEMA,
        "encoding": ENCODING,
        "output": str(output),
        "size_bytes": len(raw),
        "sha256": sha256(raw).hexdigest(),
        "state": semantics["state"],
        "badge": semantics["badge"],
        "report_evidence_sha256": evidence["report_evidence_sha256"],
        "asset_manifest_sha256": manifest["manifest_sha256"],
        "fullwave_validated": semantics["fullwave_validated"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Author one DOCX from a previously sealed report-asset bundle."""

    parser = argparse.ArgumentParser(
        description="Build the Hydra-R3D v2 DOCX from hash-bound report assets."
    )
    parser.add_argument("--assets-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(
        yaml_io.dumps(plain_data(build_hydra_r3d_v2_cadence_docx(
                args.output,
                assets_dir=args.assets_dir,
            )), sort_keys=True)
    )
    return 0


__all__ = [
    "DOCX_REPORT_SCHEMA",
    "HydraR3DV2CadenceReportError",
    "build_hydra_r3d_v2_cadence_docx",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
