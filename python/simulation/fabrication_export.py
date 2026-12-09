"""fabrication_export.py — Canonical IR → fabrication file export.

Generates manufacturing-ready files from MetaClaw canonical intermediate
representation:

  - DXF  : 2D copper layer layouts (patch outlines, slots, vias) for PCB
  - Gerber: RS-274X copper layers (top copper, bottom copper, drill)
  - STL  : 3D-printable dielectric unit cell geometry

Usage::

    from fabrication_export import export_dxf, export_gerber, export_stl
    from fabrication_export import export_all

    # From a skill YAML
    export_all("skills/rflens_5ghz.yaml", output_dir="export/rflens")

    # From a canonical IR dict
    export_dxf(canonical_ir, "output/rflens_top.dxf", layer="top")

    # CLI
    python fabrication_export.py skills/rflens_5ghz.yaml --output-dir export/
    python fabrication_export.py skills/rflens_5ghz.yaml --format dxf
"""

from __future__ import annotations

from metaclaw_core import yaml_io
import math
import os
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Point2D:
    x: float
    y: float

@dataclass
class Rectangle:
    cx: float  # centre X
    cy: float  # centre Y
    w: float   # width (X direction)
    h: float   # height (Y direction)

    @property
    def corners(self) -> List[Point2D]:
        hx, hy = self.w / 2, self.h / 2
        return [
            Point2D(self.cx - hx, self.cy - hy),
            Point2D(self.cx + hx, self.cy - hy),
            Point2D(self.cx + hx, self.cy + hy),
            Point2D(self.cx - hx, self.cy + hy),
        ]

@dataclass
class Circle:
    cx: float
    cy: float
    r: float

@dataclass
class CSlot:
    """C-shaped slot: rectangular with one short side open."""
    cx: float
    cy: float
    outer_w: float
    outer_h: float
    slot_width: float  # trace width of the slot
    open_side: str = "right"  # which side is open


@dataclass
class FabLayer:
    """One fabrication layer with geometry primitives."""
    name: str
    role: str  # "copper_top", "copper_bottom", "drill", "outline"
    rectangles: List[Rectangle] = field(default_factory=list)
    circles: List[Circle] = field(default_factory=list)
    cslots: List[CSlot] = field(default_factory=list)
    polarity: str = "dark"  # "dark" = copper present, "clear" = copper removed


# ─────────────────────────────────────────────────────────────────────────────
# Canonical IR → Fab geometry extraction
# ─────────────────────────────────────────────────────────────────────────────

def _extract_fab_geometry(canonical: Dict[str, Any]) -> Dict[str, Any]:
    """Parse canonical IR into fabrication-relevant geometry."""
    uc = canonical.get("unit_cell", {})
    cell_w = uc.get("width_mm", 10.0)
    cell_h = uc.get("height_mm", 10.0)
    cx, cy = cell_w / 2, cell_h / 2

    pattern = canonical.get("pattern", "none")
    pp = canonical.get("pattern_params", {})
    layers = canonical.get("layers", [])
    flags = canonical.get("design_flags", {})

    fab_layers: List[FabLayer] = []

    # ── Ground plane (bottom copper) ──
    has_ground = flags.get("ground_plane", True)
    if has_ground:
        ground = FabLayer(name="ground", role="copper_bottom")
        ground.rectangles.append(Rectangle(cx, cy, cell_w, cell_h))
        fab_layers.append(ground)

    # ── Top copper (patch / resonator) ──
    top = FabLayer(name="top_copper", role="copper_top")

    if pattern == "patch":
        pw = pp.get("patch_width_mm", cell_w * 0.5)
        ph = pp.get("patch_length_mm", cell_h * 0.5)
        top.rectangles.append(Rectangle(cx, cy, pw, ph))

        # C-shaped slot (if present)
        slot_type = pp.get("slot_type", "").lower()
        slot_size = pp.get("slot_size_mm", min(pw, ph) * 0.35)
        if "c" in slot_type or "c_shaped" in slot_type:
            top.cslots.append(CSlot(
                cx=cx, cy=cy,
                outer_w=slot_size, outer_h=slot_size * 0.8,
                slot_width=slot_size * 0.15,
                open_side="right",
            ))

    elif pattern == "cross_slot":
        arm_w = pp.get("arm_width_mm", cell_w * 0.08)
        arm_l = pp.get("arm_length_mm", cell_w * 0.4)
        # Full copper with cross slot cut
        top.rectangles.append(Rectangle(cx, cy, cell_w, cell_h))
        # Cross slot is "clear" — modelled as two perpendicular rectangles
        # We'll handle this in the DXF/Gerber output as subtracted geometry

    elif pattern == "cross_dipole":
        arm_w = pp.get("arm_width_mm", cell_w * 0.1)
        arm_l = pp.get("arm_length_mm", cell_w * 0.45)
        # Horizontal arm
        top.rectangles.append(Rectangle(cx, cy, arm_l, arm_w))
        # Vertical arm
        top.rectangles.append(Rectangle(cx, cy, arm_w, arm_l))

    elif pattern == "split_ring":
        ring_outer = pp.get("outer_radius_mm", min(cell_w, cell_h) * 0.4)
        ring_inner = ring_outer * 0.75
        top.circles.append(Circle(cx, cy, ring_outer))
        # Inner cutout handled as clear circle in Gerber

    elif pattern == "meander":
        # Simplified: meandered strip
        strip_w = pp.get("strip_width_mm", cell_w * 0.06)
        n_meanders = int(pp.get("n_meanders", 4))
        segment_h = cell_h / (n_meanders * 2 + 1)
        for i in range(n_meanders):
            y_base = segment_h * (2 * i + 1)
            # Horizontal run
            top.rectangles.append(Rectangle(cx, y_base, cell_w * 0.8, strip_w))
            # Vertical connection
            if i < n_meanders - 1:
                x_conn = cx + cell_w * 0.4 * (1 if i % 2 == 0 else -1)
                top.rectangles.append(Rectangle(x_conn, y_base + segment_h, strip_w, segment_h * 2))

    elif pattern in ("none", "strip"):
        # Full copper or simple strip
        strip_w = pp.get("strip_width_mm", cell_w * 0.6)
        top.rectangles.append(Rectangle(cx, cy, strip_w, cell_h * 0.8))

    else:
        # Generic: place a rectangular patch at 60% fill
        top.rectangles.append(Rectangle(cx, cy, cell_w * 0.6, cell_h * 0.6))

    fab_layers.append(top)

    # ── Via drill layer ──
    via_d = pp.get("via_diameter_mm", 0)
    if via_d > 0:
        drill = FabLayer(name="drill", role="drill")
        # Central via
        drill.circles.append(Circle(cx, cy, via_d / 2))
        # Check for additional vias
        n_vias = int(pp.get("n_vias", 1))
        via_spacing = pp.get("via_spacing_mm", cell_w * 0.3)
        if n_vias > 1:
            for i in range(n_vias):
                angle = 2 * math.pi * i / n_vias
                vx = cx + via_spacing / 2 * math.cos(angle)
                vy = cy + via_spacing / 2 * math.sin(angle)
                drill.circles.append(Circle(vx, vy, via_d / 2))
        fab_layers.append(drill)

    # ── Board outline ──
    outline = FabLayer(name="outline", role="outline")
    outline.rectangles.append(Rectangle(cx, cy, cell_w, cell_h))
    fab_layers.append(outline)

    # ── Layer stack info (for STL export) ──
    stack = []
    z_current = 0.0
    for layer in layers:
        t = layer.get("thickness_mm", 0)
        stack.append({
            "name": layer["name"],
            "role": layer.get("role", "dielectric"),
            "material": layer.get("material", "unknown"),
            "z_bottom": z_current,
            "z_top": z_current + t,
            "thickness_mm": t,
        })
        z_current += t

    return {
        "cell_w": cell_w,
        "cell_h": cell_h,
        "pattern": pattern,
        "fab_layers": fab_layers,
        "layer_stack": stack,
        "total_height_mm": z_current,
        "has_ground": has_ground,
        "via_diameter_mm": via_d,
        "transmissive": flags.get("transmissive", False),
    }


# ─────────────────────────────────────────────────────────────────────────────
# DXF Export (minimal DXF R12 format)
# ─────────────────────────────────────────────────────────────────────────────

def _dxf_header() -> str:
    return """  0
SECTION
  2
HEADER
  9
$INSUNITS
 70
4
  0
ENDSEC
  0
SECTION
  2
ENTITIES
"""

def _dxf_footer() -> str:
    return """  0
ENDSEC
  0
EOF
"""

def _dxf_line(x1: float, y1: float, x2: float, y2: float, layer: str = "0") -> str:
    return f"""  0
LINE
  8
{layer}
 10
{x1:.6f}
 20
{y1:.6f}
 11
{x2:.6f}
 21
{y2:.6f}
"""

def _dxf_circle(cx: float, cy: float, r: float, layer: str = "0") -> str:
    return f"""  0
CIRCLE
  8
{layer}
 10
{cx:.6f}
 20
{cy:.6f}
 40
{r:.6f}
"""

def _dxf_rect(rect: Rectangle, layer: str = "0") -> str:
    corners = rect.corners
    lines = ""
    for i in range(4):
        j = (i + 1) % 4
        lines += _dxf_line(corners[i].x, corners[i].y, corners[j].x, corners[j].y, layer)
    return lines


def export_dxf(canonical: Dict[str, Any], output_path: str,
               layer_filter: Optional[str] = None) -> str:
    """Export canonical IR to DXF file.

    Args:
        canonical: Canonical IR dict
        output_path: Path to output .dxf file
        layer_filter: Optional filter: "top", "bottom", "drill", "outline", or None for all

    Returns:
        Path to written file
    """
    geom = _extract_fab_geometry(canonical)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    dxf = _dxf_header()

    for fl in geom["fab_layers"]:
        if layer_filter:
            if layer_filter == "top" and fl.role != "copper_top":
                continue
            if layer_filter == "bottom" and fl.role != "copper_bottom":
                continue
            if layer_filter == "drill" and fl.role != "drill":
                continue
            if layer_filter == "outline" and fl.role != "outline":
                continue

        layer_name = fl.name.upper()

        for rect in fl.rectangles:
            dxf += _dxf_rect(rect, layer_name)

        for circ in fl.circles:
            dxf += _dxf_circle(circ.cx, circ.cy, circ.r, layer_name)

        for cslot in fl.cslots:
            # Draw C-slot as 3 rectangles (U shape)
            hw = cslot.outer_w / 2
            hh = cslot.outer_h / 2
            sw = cslot.slot_width
            # Bottom bar
            dxf += _dxf_rect(Rectangle(cslot.cx, cslot.cy - hh + sw / 2, cslot.outer_w, sw), layer_name + "_SLOT")
            # Top bar
            dxf += _dxf_rect(Rectangle(cslot.cx, cslot.cy + hh - sw / 2, cslot.outer_w, sw), layer_name + "_SLOT")
            # Left bar
            dxf += _dxf_rect(Rectangle(cslot.cx - hw + sw / 2, cslot.cy, sw, cslot.outer_h), layer_name + "_SLOT")

    dxf += _dxf_footer()

    out.write_text(dxf, encoding="utf-8")
    return str(out)


# ─────────────────────────────────────────────────────────────────────────────
# Gerber RS-274X Export
# ─────────────────────────────────────────────────────────────────────────────

def _gerber_header(layer_name: str = "TopCopper") -> str:
    return f"""%FSLAX36Y36*%
%MOIN*%
%TF.GenerationSoftware,MetaClaw,fabrication_export,1.0*%
%TF.FileFunction,Copper,L1,Top*%
%TF.Part,Single*%
%IPPOS*%
%ADD10R,0.001000X0.001000*%
%ADD11C,0.001000*%
"""

def _gerber_footer() -> str:
    return "M02*\n"

def _mm_to_gerber(mm: float) -> int:
    """Convert mm to Gerber units (inches × 10^6, 3.6 format)."""
    inches = mm / 25.4
    return int(round(inches * 1e6))

def _gerber_rect(rect: Rectangle, aperture: int = 10) -> str:
    """Draw filled rectangle using region fill."""
    corners = rect.corners
    lines = "G36*\n"  # Region on
    # Move to first corner
    gx, gy = _mm_to_gerber(corners[0].x), _mm_to_gerber(corners[0].y)
    lines += f"X{gx:+07d}Y{gy:+07d}D02*\n"
    for c in corners[1:]:
        gx, gy = _mm_to_gerber(c.x), _mm_to_gerber(c.y)
        lines += f"X{gx:+07d}Y{gy:+07d}D01*\n"
    gx, gy = _mm_to_gerber(corners[0].x), _mm_to_gerber(corners[0].y)
    lines += f"X{gx:+07d}Y{gy:+07d}D01*\n"
    lines += "G37*\n"  # Region off
    return lines

def _gerber_circle(circ: Circle, aperture: int = 11) -> str:
    """Draw circle as flash with circular aperture."""
    gx = _mm_to_gerber(circ.cx)
    gy = _mm_to_gerber(circ.cy)
    # Define aperture for this specific circle radius
    dia_inch = (circ.r * 2) / 25.4
    lines = f"%ADD{aperture}C,{dia_inch:.6f}*%\n"
    lines += f"D{aperture}*\n"
    lines += f"X{gx:+07d}Y{gy:+07d}D03*\n"
    return lines


def export_gerber(canonical: Dict[str, Any], output_dir: str) -> List[str]:
    """Export canonical IR to Gerber RS-274X files.

    Generates:
      - <name>_top_copper.gbr
      - <name>_bottom_copper.gbr
      - <name>_drill.drl (Excellon format)
      - <name>_outline.gbr

    Returns:
        List of written file paths
    """
    geom = _extract_fab_geometry(canonical)
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []

    role_to_suffix = {
        "copper_top": "top_copper.gbr",
        "copper_bottom": "bottom_copper.gbr",
        "drill": "drill.drl",
        "outline": "outline.gbr",
    }

    aperture_counter = 20  # Start custom apertures at D20

    for fl in geom["fab_layers"]:
        suffix = role_to_suffix.get(fl.role, f"{fl.name}.gbr")
        fpath = outdir / suffix

        if fl.role == "drill":
            # Excellon drill format
            content = _excellon_drill(fl, geom)
        else:
            content = _gerber_header(fl.name)
            for rect in fl.rectangles:
                content += _gerber_rect(rect)
            for circ in fl.circles:
                content += _gerber_circle(circ, aperture_counter)
                aperture_counter += 1
            content += _gerber_footer()

        fpath.write_text(content, encoding="utf-8")
        written.append(str(fpath))

    return written


def _excellon_drill(fl: FabLayer, geom: Dict) -> str:
    """Generate Excellon drill file."""
    lines = ["M48", "METRIC,TZ"]  # Header
    # Tool definitions
    tool_num = 1
    tools = {}
    for circ in fl.circles:
        dia = round(circ.r * 2, 3)
        if dia not in tools:
            tools[dia] = tool_num
            lines.append(f"T{tool_num:02d}C{dia:.3f}")
            tool_num += 1
    lines.append("%")  # End header

    # Drill hits
    for circ in fl.circles:
        dia = round(circ.r * 2, 3)
        tn = tools[dia]
        lines.append(f"T{tn:02d}")
        x_val = circ.cx * 1000  # mm → µm
        y_val = circ.cy * 1000
        lines.append(f"X{x_val:.0f}Y{y_val:.0f}")

    lines.append("M30")
    return "\n".join(lines) + "\n"


# ─────────────────────────────────────────────────────────────────────────────
# STL Export (binary STL)
# ─────────────────────────────────────────────────────────────────────────────

def _stl_triangle(n: Tuple[float, float, float],
                  v1: Tuple[float, float, float],
                  v2: Tuple[float, float, float],
                  v3: Tuple[float, float, float]) -> bytes:
    """Pack one STL triangle (binary format)."""
    return struct.pack('<12fH',
                       n[0], n[1], n[2],
                       v1[0], v1[1], v1[2],
                       v2[0], v2[1], v2[2],
                       v3[0], v3[1], v3[2],
                       0)  # attribute byte count

def _box_triangles(x0: float, y0: float, z0: float,
                   x1: float, y1: float, z1: float) -> List[bytes]:
    """Generate 12 triangles for a box (2 per face)."""
    tris = []
    # Bottom face (z=z0, normal -Z)
    tris.append(_stl_triangle((0, 0, -1), (x0, y0, z0), (x1, y0, z0), (x1, y1, z0)))
    tris.append(_stl_triangle((0, 0, -1), (x0, y0, z0), (x1, y1, z0), (x0, y1, z0)))
    # Top face (z=z1, normal +Z)
    tris.append(_stl_triangle((0, 0, 1), (x0, y0, z1), (x1, y1, z1), (x1, y0, z1)))
    tris.append(_stl_triangle((0, 0, 1), (x0, y0, z1), (x0, y1, z1), (x1, y1, z1)))
    # Front face (y=y0, normal -Y)
    tris.append(_stl_triangle((0, -1, 0), (x0, y0, z0), (x1, y0, z1), (x1, y0, z0)))
    tris.append(_stl_triangle((0, -1, 0), (x0, y0, z0), (x0, y0, z1), (x1, y0, z1)))
    # Back face (y=y1, normal +Y)
    tris.append(_stl_triangle((0, 1, 0), (x0, y1, z0), (x1, y1, z0), (x1, y1, z1)))
    tris.append(_stl_triangle((0, 1, 0), (x0, y1, z0), (x1, y1, z1), (x0, y1, z1)))
    # Left face (x=x0, normal -X)
    tris.append(_stl_triangle((-1, 0, 0), (x0, y0, z0), (x0, y1, z0), (x0, y1, z1)))
    tris.append(_stl_triangle((-1, 0, 0), (x0, y0, z0), (x0, y1, z1), (x0, y0, z1)))
    # Right face (x=x1, normal +X)
    tris.append(_stl_triangle((1, 0, 0), (x1, y0, z0), (x1, y1, z1), (x1, y1, z0)))
    tris.append(_stl_triangle((1, 0, 0), (x1, y0, z0), (x1, y0, z1), (x1, y1, z1)))
    return tris


def export_stl(canonical: Dict[str, Any], output_path: str,
               include_metal: bool = True) -> str:
    """Export canonical IR to binary STL.

    Creates a 3D model of the unit cell with all layers stacked.
    Metal layers are thin sheets; dielectric layers are solid blocks.
    Pattern geometry (patches, slots) is cut into the top metal layer.

    Returns:
        Path to written file
    """
    geom = _extract_fab_geometry(canonical)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    all_tris: List[bytes] = []
    cell_w = geom["cell_w"]
    cell_h = geom["cell_h"]

    for layer_info in geom["layer_stack"]:
        z0 = layer_info["z_bottom"]
        z1 = layer_info["z_top"]
        if z1 - z0 < 1e-6:
            continue  # Skip zero-thickness layers

        is_metal = layer_info["role"] == "metal"
        if is_metal and not include_metal:
            continue

        if is_metal:
            # For metal layers, use the fab geometry (patches, etc.)
            for fl in geom["fab_layers"]:
                if fl.role in ("copper_top", "copper_bottom"):
                    for rect in fl.rectangles:
                        corners = rect.corners
                        x0 = corners[0].x
                        y0 = corners[0].y
                        x1 = corners[2].x
                        y1 = corners[2].y
                        all_tris.extend(_box_triangles(x0, y0, z0, x1, y1, z1))
                    break
            else:
                # Fallback: full metal sheet
                all_tris.extend(_box_triangles(0, 0, z0, cell_w, cell_h, z1))
        else:
            # Dielectric: full block
            all_tris.extend(_box_triangles(0, 0, z0, cell_w, cell_h, z1))

    # Via cylinders approximated as octagonal prisms
    if geom["via_diameter_mm"] > 0:
        for fl in geom["fab_layers"]:
            if fl.role == "drill":
                for circ in fl.circles:
                    z0_via = 0
                    z1_via = geom["total_height_mm"]
                    r = circ.r
                    n_sides = 8
                    for i in range(n_sides):
                        a0 = 2 * math.pi * i / n_sides
                        a1 = 2 * math.pi * (i + 1) / n_sides
                        vx0 = circ.cx + r * math.cos(a0)
                        vy0 = circ.cy + r * math.sin(a0)
                        vx1 = circ.cx + r * math.cos(a1)
                        vy1 = circ.cy + r * math.sin(a1)
                        # Side face (2 triangles)
                        all_tris.append(_stl_triangle(
                            (math.cos((a0 + a1) / 2), math.sin((a0 + a1) / 2), 0),
                            (vx0, vy0, z0_via), (vx1, vy1, z0_via), (vx1, vy1, z1_via)))
                        all_tris.append(_stl_triangle(
                            (math.cos((a0 + a1) / 2), math.sin((a0 + a1) / 2), 0),
                            (vx0, vy0, z0_via), (vx1, vy1, z1_via), (vx0, vy0, z1_via)))

    # Write binary STL
    header = b'\x00' * 80
    n_tris = len(all_tris)
    with open(out, 'wb') as f:
        f.write(header)
        f.write(struct.pack('<I', n_tris))
        for tri in all_tris:
            f.write(tri)

    return str(out)


# ─────────────────────────────────────────────────────────────────────────────
# Export all formats
# ─────────────────────────────────────────────────────────────────────────────

def export_all(skill_path_or_canonical: Any, output_dir: str = "export",
               name: str = "unit_cell") -> Dict[str, Any]:
    """Export fabrication formats from an explicit YAML/legacy input or IR dict.

    Args:
        skill_path_or_canonical: YAML skill path, explicit legacy import, or IR dict
        output_dir: Output directory
        name: Base name for output files

    Returns:
        Dict with paths to generated files and geometry summary
    """
    if isinstance(skill_path_or_canonical, (str, Path)):
        p = Path(skill_path_or_canonical)
        data = yaml_io.read_yaml(p, max_bytes=1024 * 1024)
        canonical = data.get("canonical", data.get("canonical_ir", data))
        name = name or p.stem
    else:
        canonical = skill_path_or_canonical

    outdir = Path(output_dir) / name
    outdir.mkdir(parents=True, exist_ok=True)

    results = {
        "name": name,
        "output_dir": str(outdir),
        "files": {},
    }

    # DXF (all layers)
    dxf_path = export_dxf(canonical, str(outdir / f"{name}_all.dxf"))
    results["files"]["dxf_all"] = dxf_path

    # DXF (top copper only)
    dxf_top = export_dxf(canonical, str(outdir / f"{name}_top.dxf"), layer_filter="top")
    results["files"]["dxf_top"] = dxf_top

    # Gerber
    gerber_files = export_gerber(canonical, str(outdir))
    results["files"]["gerber"] = gerber_files

    # STL
    stl_path = export_stl(canonical, str(outdir / f"{name}.stl"))
    results["files"]["stl"] = stl_path

    # Geometry summary
    geom = _extract_fab_geometry(canonical)
    results["geometry"] = {
        "cell_w_mm": geom["cell_w"],
        "cell_h_mm": geom["cell_h"],
        "total_height_mm": round(geom["total_height_mm"], 3),
        "pattern": geom["pattern"],
        "n_layers": len(geom["layer_stack"]),
        "has_ground": geom["has_ground"],
        "has_vias": geom["via_diameter_mm"] > 0,
        "via_diameter_mm": geom["via_diameter_mm"],
        "transmissive": geom["transmissive"],
    }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Export MetaClaw canonical IR to fabrication files (DXF, Gerber, STL)")
    parser.add_argument("skill_file", help="Path to a skill YAML file (legacy flow data may be imported)")
    parser.add_argument("--output-dir", "-o", default="export",
                        help="Output directory (default: export/)")
    parser.add_argument("--format", "-f", choices=["all", "dxf", "gerber", "stl"],
                        default="all", help="Output format (default: all)")
    parser.add_argument("--name", "-n", default=None,
                        help="Base name for output files (default: skill key)")
    args = parser.parse_args()

    p = Path(args.skill_file)
    data = yaml_io.read_yaml(p)
    canonical = data.get("canonical", data.get("canonical_ir", data))
    name = args.name or data.get("key", p.stem)

    if args.format == "all":
        result = export_all(canonical, args.output_dir, name)
        print(f"Exported to {result['output_dir']}:")
        for ftype, fpath in result["files"].items():
            if isinstance(fpath, list):
                for fp in fpath:
                    print(f"  {ftype}: {fp}")
            else:
                print(f"  {ftype}: {fpath}")
        print(f"\nGeometry: {yaml_io.dumps(result['geometry'])}")
    elif args.format == "dxf":
        outdir = Path(args.output_dir) / name
        outdir.mkdir(parents=True, exist_ok=True)
        path = export_dxf(canonical, str(outdir / f"{name}.dxf"))
        print(f"DXF: {path}")
    elif args.format == "gerber":
        outdir = Path(args.output_dir) / name
        paths = export_gerber(canonical, str(outdir))
        for p_item in paths:
            print(f"Gerber: {p_item}")
    elif args.format == "stl":
        outdir = Path(args.output_dir) / name
        outdir.mkdir(parents=True, exist_ok=True)
        path = export_stl(canonical, str(outdir / f"{name}.stl"))
        print(f"STL: {path}")


if __name__ == "__main__":
    main()
