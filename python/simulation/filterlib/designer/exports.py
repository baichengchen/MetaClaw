"""In-memory exports of the canonical top-copper scene and evaluated two-port.

Geometry is metres in the contracts and millimetres in manufacturing files.
Gerber follows Ucamco RS-274X: absolute 4.6 coordinates, linear dark regions,
one simple contour per polygon. DXF uses R2000/AC1015 LWPOLYLINE: R12 has no
LWPOLYLINE entity, so advertising this artwork as R12 would be incorrect.
These are input/inspection artifacts, not fabrication approval or EM results.

The older ``..export`` writers require filenames and a different rectangular
board schema (and its S12 may default to S21). These pure text APIs preserve
arbitrary board outlines, explicit full S, and revision metadata without an
intermediate file or a lossy conversion to that schema.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any
from xml.sax.saxutils import escape

import numpy as np

from .contracts import (ContractError, Evaluation, FilterPhysicalDesign,
                        canonical_json, unpack_s_matrix)


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContractError(f"{name} must be finite") from exc
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(result) or (positive and result <= 0):
        raise ContractError(f"{name} must be finite{' and positive' if positive else ''}")
    return result


def _points(points: Sequence, name: str) -> tuple[tuple[float, float], ...]:
    try:
        result = tuple((_number(p[0], name), _number(p[1], name)) for p in points if len(p) == 2)
    except (TypeError, IndexError) as exc:
        raise ContractError(f"{name} requires finite XY vertices") from exc
    if len(result) != len(points) or len(result) < 3 or len(set(result)) != len(result):
        raise ContractError(f"{name} requires at least three distinct vertices with no repeated closure")
    area = sum(x*b-y*a for (x, y), (a, b) in zip(result, (*result[1:], result[0])))
    if area == 0:
        raise ContractError(f"{name} has zero area")
    return result


def _design(design: FilterPhysicalDesign) -> FilterPhysicalDesign:
    if not isinstance(design, FilterPhysicalDesign) or not design.revision:
        raise ContractError("export requires a finalized FilterPhysicalDesign")
    try:
        FilterPhysicalDesign.from_dict(design.to_dict())
    except (ValueError, TypeError) as exc:
        raise ContractError(f"invalid finalized physical design: {exc}") from exc
    _points(design.board_outline, "board_outline")
    if not design.conductors:
        raise ContractError("export requires top copper polygons")
    for polygon in design.conductors:
        _points(polygon.points, f"polygon {polygon.id}")
    return design


def _comment(value: Any) -> str:
    # Metadata must not inject machine commands or extra lines into exports.
    return str(value).encode("ascii", "backslashreplace").decode("ascii").replace("\r", " ").replace("\n", " ").replace("*", " ")


def scene_json(design: FilterPhysicalDesign) -> str:
    """Return canonical JSON, including the design's finalized revision."""
    try:
        return canonical_json(_design(design).to_dict())
    except (ValueError, TypeError) as exc:
        raise ContractError(f"scene is not finite JSON data: {exc}") from exc


def touchstone_s2p(evaluation: Evaluation) -> str:
    """Return Touchstone 1.1 RI text, rows S11 S21 S12 S22, actual real Zref.

    A 50-ohm evaluation emits ``# HZ S RI R 50``. Other real references are
    retained without pretending the data were renormalized. All four complex
    entries must be present; reciprocity is never filled in by the writer.
    """
    if not isinstance(evaluation, Evaluation):
        raise ContractError("touchstone_s2p requires an Evaluation")
    evaluation.validate()
    if evaluation.status not in ("completed", "unqualified") or not evaluation.design_revision:
        raise ContractError("Touchstone requires completed numerical data and a design revision")
    zref = _number(evaluation.reference_impedance_ohm, "reference_impedance_ohm", positive=True)
    try:
        if np.iscomplexobj(evaluation.frequencies_hz) or np.asarray(evaluation.frequencies_hz).dtype.kind == "b":
            raise ValueError("frequency axis must be real Hz values")
        if np.iscomplexobj(evaluation.s_matrix):
            raise ValueError("S data must be explicit real/imaginary pairs")
        f = np.asarray(evaluation.frequencies_hz, dtype=float)
        packed = np.asarray(evaluation.s_matrix, dtype=float)
        if packed.shape != (f.size, 2, 2, 2):
            raise ValueError("expected full [frequency,2,2,re/im] matrix")
        s = unpack_s_matrix(evaluation.s_matrix)
    except (TypeError, ValueError, IndexError) as exc:
        raise ContractError(f"Touchstone requires full two-port data: {exc}") from exc
    if f.ndim != 1 or not f.size or not np.all(np.isfinite(f)) or np.any(f < 0) or np.any(np.diff(f) <= 0):
        raise ContractError("Touchstone frequencies must be finite, nonnegative, nonempty and strictly increasing")
    if not np.all(np.isfinite(s)):
        raise ContractError("Touchstone S values must be finite")
    lines = ["! MetaClaw Intelligent RF Filter Designer; Touchstone 1.1",
             f"! engine: {_comment(evaluation.engine)}; version: {_comment(evaluation.engine_version)}",
             f"! fidelity: {_comment(evaluation.fidelity)}; status: {_comment(evaluation.status)}",
             f"! design_revision: {_comment(evaluation.design_revision)}",
             f"! frequency_grid_hz: count={f.size}; first={f[0]:.17g}; last={f[-1]:.17g}; explicit rows below",
             *[f"! warning: {_comment(warning)}" for warning in evaluation.warnings],
             f"# HZ S RI R {zref:.17g}", "! Hz S11re S11im S21re S21im S12re S12im S22re S22im"]
    for index, frequency in enumerate(f):
        row = [f"{frequency:.17g}"]
        for value in (s[index, 0, 0], s[index, 1, 0], s[index, 0, 1], s[index, 1, 1]):
            row.extend((f"{value.real:.17g}", f"{value.imag:.17g}"))
        lines.append(" ".join(row))
    return "\n".join(lines)+"\n"


def svg(design: FilterPhysicalDesign) -> str:
    """Return an SVG top view, edge-port normals and dimension/parameter legend."""
    design = _design(design)
    xs, ys = zip(*design.board_outline)
    left, bottom, right, top = min(xs)*1e3, min(ys)*1e3, max(xs)*1e3, max(ys)*1e3
    width, height = right-left, top-bottom
    font = max(.35, min(width, height)/22)
    margin = 3*font
    legend_height = (len(design.parameters)+3)*1.5*font

    def coordinates(points):
        return " ".join(f"{x*1e3:.6f},{-y*1e3:.6f}" for x, y in points)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{left-margin:.6f} {-top-margin:.6f} {width+2*margin:.6f} {height+2*margin+legend_height:.6f}">',
             f'<title>{escape(design.topology)}; revision {escape(design.revision)}</title>',
             f'<metadata>design_revision={escape(design.revision)}; units=mm; top copper inspection only</metadata>',
             f'<polygon points="{coordinates(design.board_outline)}" fill="#183f38" stroke="#52766d" stroke-width="0.05"/>']
    for polygon in design.conductors:
        parts.append(f'<polygon points="{coordinates(polygon.points)}" fill="#d9a85f"><title>{escape(polygon.id)}; net={escape(polygon.net)}; role={escape(polygon.role)}</title></polygon>')
    for port in design.ports:
        x, y = port.reference_plane_xy_m[0]*1e3, -port.reference_plane_xy_m[1]*1e3
        nx, ny = port.normal
        parts += [f'<circle cx="{x:.6f}" cy="{y:.6f}" r="{font/2:.6f}" fill="none" stroke="#b9e9ff" stroke-width="0.08"/>',
                  f'<path d="M{x:.6f},{y:.6f} l{nx*2*font:.6f},{-ny*2*font:.6f}" fill="none" stroke="#b9e9ff" stroke-width="0.08"/>',
                  f'<text x="{x+nx*font:.6f}" y="{y-font:.6f}" font-size="{font:.6f}" fill="#f1f8fb">{escape(port.id)}</text>']
    legend = [f"Board: {width:.6f} x {height:.6f} mm; copper: {design.copper_thickness_m*1e6:.6g} um",
              "Dimensions in mm (SI parameters retained in scene JSON)"]
    legend += [f"{name}: {value*1e3:.6f} mm" if name.endswith("_m") else f"{name}: {value:.9g}" for name, value in sorted(design.parameters.items())]
    for index, text in enumerate(legend):
        parts.append(f'<text x="{left:.6f}" y="{-bottom+(index+2)*1.5*font:.6f}" font-size="{font:.6f}" fill="#263a44">{escape(text)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)+"\n"


def dxf(design: FilterPhysicalDesign) -> str:
    """Return minimal ASCII R2000 DXF, closed LWPOLYLINEs in mm at 1 nm.

    TOP_COPPER and BOARD_OUTLINE are the two layers. R12/AC1009 cannot
    represent LWPOLYLINE; AC1015 is the explicit format deviation. This is
    straight polygon artwork, without arcs, vias, netlist or stack metadata.
    """
    design = _design(design)
    rows: list[str] = []

    def tag(code: int, value: Any):
        rows.extend((str(code), str(value)))

    tag(999, f"MetaClaw design_revision={_comment(design.revision)}; units=mm")
    for code, value in ((0, "SECTION"), (2, "HEADER"), (9, "$ACADVER"), (1, "AC1015"),
                        (9, "$INSUNITS"), (70, 4), (0, "ENDSEC"), (0, "SECTION"), (2, "TABLES"),
                        (0, "TABLE"), (2, "LAYER"), (70, 2)):
        tag(code, value)
    for layer, color in (("TOP_COPPER", 2), ("BOARD_OUTLINE", 7)):
        for code, value in ((0, "LAYER"), (100, "AcDbSymbolTableRecord"), (100, "AcDbLayerTableRecord"),
                            (2, layer), (70, 0), (62, color), (6, "CONTINUOUS")):
            tag(code, value)
    for code, value in ((0, "ENDTAB"), (0, "ENDSEC"), (0, "SECTION"), (2, "ENTITIES")):
        tag(code, value)
    for layer, identifier, points in [("BOARD_OUTLINE", "board", design.board_outline)]+[("TOP_COPPER", p.id, p.points) for p in design.conductors]:
        tag(999, f"polygon={_comment(identifier)}")
        for code, value in ((0, "LWPOLYLINE"), (100, "AcDbEntity"), (8, layer), (100, "AcDbPolyline"),
                            (90, len(points)), (70, 1)):
            tag(code, value)
        for x, y in points:
            tag(10, f"{x*1e3:.6f}")
            tag(20, f"{y*1e3:.6f}")
    tag(0, "ENDSEC")
    tag(0, "EOF")
    return "\n".join(rows)+"\n"


def _gerber_coordinate(value: float) -> str:
    nm = round(_number(value, "Gerber coordinate")*1e9)
    if abs(nm) >= 10**10:
        raise ContractError("Gerber 4.6 mm coordinates require |coordinate| < 10 m")
    return f"{'-' if nm < 0 else ''}{abs(nm):010d}"


def _gerber(design: FilterPhysicalDesign, *, outline: bool) -> str:
    layer = "BOARD_OUTLINE" if outline else "TOP_COPPER"
    rows = [f"G04 MetaClaw {_comment(layer)} design_revision={_comment(design.revision)}*",
            "%FSLAX46Y46*%", "%MOMM*%", "%LPD*%", "%ADD10C,0.010000*%", "D10*", "G01*"]
    shapes = [("board", design.board_outline)] if outline else [(p.id, p.points) for p in design.conductors]
    for identifier, points in shapes:
        rows.append(f"G04 polygon={_comment(identifier)}*")
        if not outline:
            rows.append("G36*")
        for index, (x, y) in enumerate((*points, points[0])):
            rows.append(f"X{_gerber_coordinate(x)}Y{_gerber_coordinate(y)}D{'02' if index == 0 else '01'}*")
        if not outline:
            rows.append("G37*")
    rows.append("M02*")
    return "\n".join(rows)+"\n"


def gerber_copper(design: FilterPhysicalDesign) -> dict[str, str]:
    """Return top_copper.gbr regions and board_outline.gbr 10 um stroked path.

    RS-274X millimetres/4.6, positive polarity. Polygon holes are unsupported
    by the scene contract. Ground artwork, solder mask, plating stack and fab
    tolerances must be supplied independently before manufacturing sign-off.
    """
    design = _design(design)
    return {"top_copper.gbr": _gerber(design, outline=False),
            "board_outline.gbr": _gerber(design, outline=True)}


def excellon_drill(design: FilterPhysicalDesign) -> str:
    """Return metric absolute Excellon drill text, explicit decimals (6 places).

    Empty via lists produce an empty, terminated M48 program. Circular drill
    hits only; blind/buried vias, slots and plating instructions are absent.
    """
    design = _design(design)
    drills = []
    for via in design.vias:
        try:
            drill = _number(via["drill_m"], "via drill_m", positive=True)
            xy = tuple(via["xy_m"])
            if len(xy) != 2:
                raise ValueError("expected XY")
            x, y = (_number(value, "via xy_m") for value in xy)
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(f"invalid via drill: {exc}") from exc
        drills.append((drill, x, y))
    tools = {diameter: index+1 for index, diameter in enumerate(sorted({d for d, _, _ in drills}))}
    rows = ["M48", f"; MetaClaw design_revision={_comment(design.revision)}", "; circular through drills only; coordinates in mm", "METRIC,TZ"]
    rows += [f"T{tool:02d}C{diameter*1e3:.6f}" for diameter, tool in tools.items()]
    rows += ["%", "G90", "M71"]
    for diameter, tool in tools.items():
        rows.append(f"T{tool:02d}")
        rows += [f"X{x*1e3:.6f}Y{y*1e3:.6f}" for d, x, y in drills if d == diameter]
    rows += ["M30"]
    return "\n".join(rows)+"\n"


def harp_bundle(design: FilterPhysicalDesign, settings: Mapping[str, Any]) -> dict[str, str]:
    """Return named scene/settings/README texts for an unexecuted HARP input bundle.

    Admission, solver capabilities, port compilation and convergence belong
    to harp_adapter. Exporting inputs is no evidence that HARP accepted them.
    """
    design = _design(design)
    if not isinstance(settings, Mapping):
        raise ContractError("HARP settings must be a mapping")
    envelope = {"schema": "metaclaw.filter-harp-input/1", "design_revision": design.revision,
                "settings": dict(settings)}
    try:
        settings_text = canonical_json(envelope)
    except (ValueError, TypeError) as exc:
        raise ContractError(f"HARP settings must be finite JSON data: {exc}") from exc
    readme = ("MetaClaw Intelligent RF Filter Designer: HARP INPUT BUNDLE\n"
              f"design_revision: {design.revision}\n"
              "scene.json is the canonical SI copper/stackup/ports design.\n"
              "settings.json contains requested settings, bound to that revision.\n"
              "This is an input bundle, not a result. No HARP run, solver admission,\n"
              "port calibration, convergence, or physical qualification is claimed.\n"
              "Use designer.harp_adapter.preflight before compile/evaluate.\n"
              "Finite ground is the board outline at z=0; top copper is at dielectric h.\n")
    return {"scene.json": scene_json(design), "settings.json": settings_text, "README.txt": readme}
