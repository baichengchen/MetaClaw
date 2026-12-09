"""filterlib.export — Touchstone / SVG / DXF / YAML exporters.

All exporters are dependency-free (stdlib + numpy only) and operate on
the pinned geometry data schema ("metaclaw.filter-geometry/1.0", see the
interface contract) and on S-parameter dicts {"S11","S21","S22"} of
complex arrays.

Touchstone output uses the same dialect that
``python/simulation/touchstone_utils.py`` parses (option line
``# HZ S RI R <z0>``, 9-column 2-port rows), so files written here
round-trip through the repo parser bit-faithfully to ~1e-13 relative.
The DXF writer emits a deliberately minimal ASCII DXF (HEADER +
ENTITIES with one closed LWPOLYLINE per shape plus one for the board
outline) — enough for import into KiCad/AutoCAD-class tools; it does
not attempt full R2000 table/handle bookkeeping.
"""

from __future__ import annotations

from .artifact_io import write_artifact
from typing import Any, Dict, List, Sequence
from xml.sax.saxutils import escape

import numpy as np


# ---------------------------------------------------------------------------
# Touchstone
# ---------------------------------------------------------------------------

def write_touchstone(path: str, f_hz: Sequence[float], S: Dict[str, Any],
                     z0: float = 50.0) -> None:
    """Write a 2-port Touchstone .s2p file in RI format, Hz frequency
    unit (``# HZ S RI R <z0>``).

    ``S`` must contain complex arrays "S11", "S21", "S22"; "S12"
    defaults to S21 (reciprocal network).  Values are written with 13
    significant digits so a parse round-trip agrees to ~1e-13.
    """
    f = np.asarray(f_hz, dtype=float)
    s11 = np.asarray(S["S11"], dtype=complex)
    s21 = np.asarray(S["S21"], dtype=complex)
    s22 = np.asarray(S["S22"], dtype=complex)
    s12 = np.asarray(S.get("S12", S["S21"]), dtype=complex)
    n = f.size
    for name, arr in (("S11", s11), ("S21", s21), ("S12", s12), ("S22", s22)):
        if arr.size != n:
            raise ValueError(f"{name} length {arr.size} != {n} frequencies")

    lines = [
        "! 2-port S-parameters exported by MetaClaw filterlib",
        f"# HZ S RI R {z0:g}",
        "! freq_Hz S11re S11im S21re S21im S12re S12im S22re S22im",
    ]
    for i in range(n):
        vals = [f"{f[i]:.15e}"]
        for s in (s11[i], s21[i], s12[i], s22[i]):
            vals.append(f"{s.real:.12e}")
            vals.append(f"{s.imag:.12e}")
        lines.append(" ".join(vals))
    with open(path, "w", encoding="ascii") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# SVG rendering
# ---------------------------------------------------------------------------

def geometry_svg(geom: dict, annotate: bool = True) -> str:
    """Render the geometry dict as a standalone SVG string (dark metal
    on light substrate, 1 SVG user unit = 1 mm, sized to the board).

    With ``annotate=True``, board dimensions, shape ids and port labels
    are drawn as text.  The output is well-formed XML with no external
    references.
    """
    bw = float(geom["board"]["w_mm"])
    bl = float(geom["board"]["l_mm"])

    def fy(y: float) -> float:  # geometry is y-up, SVG is y-down
        return bl - y

    parts: List[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{bw:.4f}mm" '
        f'height="{bl:.4f}mm" viewBox="0 0 {bw:.4f} {bl:.4f}">'
    )
    parts.append(
        f'<title>{escape(str(geom.get("meta", {}).get("notes", "filter geometry")))}</title>'
    )
    # board (substrate)
    parts.append(
        f'<rect x="0" y="0" width="{bw:.4f}" height="{bl:.4f}" '
        f'fill="#f7f4ea" stroke="#8d8d80" stroke-width="0.08"/>'
    )
    # metal shapes
    for shape in geom.get("shapes", []):
        pts = " ".join(
            f"{float(x):.4f},{fy(float(y)):.4f}" for x, y in shape["points_mm"]
        )
        parts.append(
            f'<polygon points="{pts}" fill="#23262b" stroke="none">'
            f'<title>{escape(str(shape.get("id", "")))}</title></polygon>'
        )
    # ports
    for port in geom.get("ports", []):
        px, py = float(port["x_mm"]), fy(float(port["y_mm"]))
        parts.append(
            f'<circle cx="{px:.4f}" cy="{py:.4f}" r="0.45" '
            f'fill="none" stroke="#b26a00" stroke-width="0.15"/>'
        )
        if annotate:
            tx = px + (1.0 if port.get("edge") == "west" else -3.0)
            parts.append(
                f'<text x="{tx:.4f}" y="{py - 0.8:.4f}" font-size="1.4" '
                f'font-family="sans-serif" fill="#b26a00">'
                f'{escape(str(port.get("id", "")))}</text>'
            )
    if annotate:
        # board dimension labels
        parts.append(
            f'<text x="{bw / 2.0:.4f}" y="{bl - 0.5:.4f}" font-size="1.4" '
            f'text-anchor="middle" font-family="sans-serif" fill="#555">'
            f"{bw:.2f} mm</text>"
        )
        parts.append(
            f'<text x="1.2" y="{bl / 2.0:.4f}" font-size="1.4" '
            f'text-anchor="middle" font-family="sans-serif" fill="#555" '
            f'transform="rotate(-90 1.2 {bl / 2.0:.4f})">{bl:.2f} mm</text>'
        )
        # shape id labels at polygon centroids (vertex mean is fine here)
        for shape in geom.get("shapes", []):
            xs = [float(p[0]) for p in shape["points_mm"]]
            ys = [float(p[1]) for p in shape["points_mm"]]
            cx = sum(xs) / len(xs)
            cy = fy(sum(ys) / len(ys))
            parts.append(
                f'<text x="{cx:.4f}" y="{cy:.4f}" font-size="1.1" '
                f'text-anchor="middle" font-family="sans-serif" fill="#9aa3ad">'
                f'{escape(str(shape.get("id", "")))}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Minimal DXF
# ---------------------------------------------------------------------------

def write_dxf(path: str, geom: dict) -> None:
    """Write a minimal ASCII DXF: HEADER ($ACADVER AC1015, $INSUNITS mm)
    and ENTITIES with one closed LWPOLYLINE per geometry shape (layer =
    shape layer, uppercased) plus one LWPOLYLINE for the board outline
    on layer BOARD_OUTLINE.  No external dependencies; structure only —
    no handles/tables (accepted by common EDA importers)."""
    rows: List[str] = []

    def tag(code: int, value: Any) -> None:
        rows.append(str(code))
        rows.append(str(value))

    # HEADER
    tag(0, "SECTION")
    tag(2, "HEADER")
    tag(9, "$ACADVER")
    tag(1, "AC1015")
    tag(9, "$INSUNITS")
    tag(70, 4)  # millimetres
    tag(0, "ENDSEC")

    # ENTITIES
    tag(0, "SECTION")
    tag(2, "ENTITIES")

    def lwpolyline(points: List[List[float]], layer: str) -> None:
        tag(0, "LWPOLYLINE")
        tag(8, layer)
        tag(90, len(points))
        tag(70, 1)  # closed
        for x, y in points:
            tag(10, f"{float(x):.6f}")
            tag(20, f"{float(y):.6f}")

    bw = float(geom["board"]["w_mm"])
    bl = float(geom["board"]["l_mm"])
    lwpolyline([[0.0, 0.0], [bw, 0.0], [bw, bl], [0.0, bl]], "BOARD_OUTLINE")
    for shape in geom.get("shapes", []):
        lwpolyline(shape["points_mm"], str(shape.get("layer", "top")).upper())

    tag(0, "ENDSEC")
    tag(0, "EOF")

    with open(path, "w", encoding="ascii") as fh:
        fh.write("\n".join(rows) + "\n")


# ---------------------------------------------------------------------------
# Geometry YAML
# ---------------------------------------------------------------------------

def write_geometry_yaml(path: str, geom: dict) -> None:
    """Write a readable YAML artifact without changing the physical schema."""
    write_artifact(path, geom)


def write_geometry_json(path: str, geom: dict) -> None:
    """Retained function alias; all fresh destinations must be .yaml or .yml."""
    write_geometry_yaml(path, geom)
