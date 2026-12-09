from __future__ import annotations

from metaclaw_core import yaml_io
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "cad"
INSTALL_HINT = (
    "Install CadQuery with: powershell -ExecutionPolicy Bypass "
    "-File scripts/install-cadquery.ps1"
)


class CadGenerationError(RuntimeError):
    pass


class CadQueryUnavailable(CadGenerationError):
    pass


KERNEL_ENV = "METACLAW_CAD_KERNEL"  # "usd-brep", "cadquery" or unset (USD BRep first, CadQuery second)


def _brep_service():
    """The shared USD BRep geometry service, or None when its interpreter is not installed."""
    from metaclaw_core.geometry import GeometryService

    service = GeometryService()
    return service if service.available() else None


def _load_cadquery():
    try:
        import cadquery as cq  # type: ignore
    except Exception as exc:
        raise CadQueryUnavailable(f"CadQuery is not installed. {INSTALL_HINT}") from exc
    return cq


def _safe_float(value: Any, fallback: float, *, minimum: float = 0.001) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = float(fallback)
    if parsed < minimum:
        raise ValueError(f"Dimension must be >= {minimum}, got {parsed}")
    return parsed


def _safe_name(value: Optional[str], fallback: str) -> str:
    raw = (value or fallback).strip().lower()
    cleaned = re.sub(r"[^a-z0-9_.-]+", "_", raw).strip("._-")
    return cleaned or fallback


def _run_output_dir(output_root: Optional[str | Path], name: str) -> Path:
    root = Path(output_root or os.environ.get("METACLAW_CAD_OUTPUT_DIR") or DEFAULT_OUTPUT_ROOT)
    run_id = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
    out_dir = root / _safe_name(name, "cad_model") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _parse_dimension_text(description: str) -> Dict[str, float]:
    dims: Dict[str, float] = {}
    aliases = {
        "radius": "radius_mm",
        "r": "radius_mm",
        "diameter": "diameter_mm",
        "d": "diameter_mm",
        "height": "height_mm",
        "h": "height_mm",
        "width": "width_mm",
        "w": "width_mm",
        "depth": "depth_mm",
        "length": "depth_mm",
        "l": "depth_mm",
    }
    pattern = re.compile(
        r"\b(radius|diameter|height|width|depth|length|r|d|h|w|l)\s*[:=]?\s*"
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:mm|millimeter|millimeters)?\b",
        re.IGNORECASE,
    )
    for key, raw_value in pattern.findall(description):
        dims[aliases[key.lower()]] = float(raw_value)
    return dims


def _shape_from_description(description: str) -> str:
    text = description.lower()
    if "box" in text or "cube" in text or "block" in text:
        return "box"
    if re.search(r"\b(button|switch|latch(?:ing)?|retro[-\s]?reflect(?:or|ive))\b", text):
        return "button"
    return "cylinder"


def _should_enhance_rf_button(description: str) -> bool:
    text = description.lower()
    return bool(
        re.search(
            r"\b(latch(?:ing)?|switch|retro[-\s]?reflect(?:or|ive)|van\s+atta|ros|metasurface|range[-\s]?spectrum)\b",
            text,
        )
    )


def dimensions_from_request(
    shape: str,
    dimensions_mm: Optional[Mapping[str, Any]] = None,
    description: str = "",
) -> Dict[str, float]:
    dims: Dict[str, Any] = {}
    if dimensions_mm:
        dims.update(dimensions_mm)
    if description:
        dims.update(_parse_dimension_text(description))

    if shape == "box":
        return {
            "width_mm": _safe_float(dims.get("width_mm", dims.get("width", 10.0)), 10.0),
            "depth_mm": _safe_float(dims.get("depth_mm", dims.get("depth", 10.0)), 10.0),
            "height_mm": _safe_float(dims.get("height_mm", dims.get("height", 3.0)), 3.0),
        }

    diameter = dims.get("diameter_mm", dims.get("diameter"))
    radius = dims.get("radius_mm", dims.get("radius"))
    if diameter is not None and radius is None:
        radius = _safe_float(diameter, 10.0) / 2.0

    base = {
        "radius_mm": _safe_float(radius, 5.0),
        "height_mm": _safe_float(dims.get("height_mm", dims.get("height", 2.0)), 2.0),
    }
    if shape == "button":
        base["cap_height_mm"] = _safe_float(dims.get("cap_height_mm", 0.75), 0.75)
    return base


def _build_shape(cq: Any, shape: str, dims: Mapping[str, float]):
    if shape == "box":
        return cq.Workplane("XY").box(
            dims["width_mm"],
            dims["depth_mm"],
            dims["height_mm"],
            centered=(True, True, False),
        )
    if shape == "button":
        base = cq.Workplane("XY").circle(dims["radius_mm"]).extrude(dims["height_mm"])
        return base.faces(">Z").workplane().circle(dims["radius_mm"] * 0.7).extrude(dims["cap_height_mm"])
    if shape == "cylinder":
        return cq.Workplane("XY").circle(dims["radius_mm"]).extrude(dims["height_mm"])
    raise ValueError(f"Unsupported CAD shape '{shape}'. Use cylinder, box, or button.")


def _build_rf_latching_button_shape(cq: Any, dims: Mapping[str, float]):
    """Minimal printable circular RoS/Van Atta-inspired push-push latching button."""
    radius = dims["radius_mm"]
    height = dims["height_mm"]
    cap_height = dims["cap_height_mm"]

    clearance = max(0.35, min(0.50, radius * 0.08))
    base_radius = radius * 1.28
    plunger_radius = radius * 0.48
    cap_radius = radius * 0.82
    shaft_clearance_radius = plunger_radius + clearance
    cap_clearance_radius = cap_radius + clearance
    base_height = max(0.55, height * 0.34)
    guide_height = max(0.30, height * 0.18)
    plunger_bottom_z = max(0.30, clearance * 0.75)
    plunger_height = max(1.20, height * 0.82)
    top_cap_height = max(0.48, cap_height)
    top_z = plunger_bottom_z + plunger_height + top_cap_height
    patch_height = max(0.12, min(0.22, top_cap_height * 0.25))
    latch_height = max(0.14, height * 0.08)
    tab_thickness = max(0.24, min(0.38, height * 0.13))
    tab_width = max(0.62, radius * 0.13)
    flexure_height = max(0.10, min(0.16, height * 0.055))
    flexure_width = max(0.30, radius * 0.07)
    flexure_z = max(0.04, plunger_bottom_z - flexure_height - 0.08)

    def box_part(
        width: float,
        depth: float,
        part_height: float,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        angle_deg: float = 0.0,
    ):
        part = cq.Workplane("XY").box(width, depth, part_height, centered=(True, True, False))
        if angle_deg:
            part = part.rotate((0, 0, 0), (0, 0, 1), angle_deg)
        return part.translate((x, y, z))

    def cylinder(radius_value: float, part_height: float, z: float = 0.0):
        return cq.Workplane("XY").circle(radius_value).extrude(part_height).translate((0, 0, z))

    def ring(outer_radius: float, inner_radius: float, part_height: float, z: float = 0.0):
        return (
            cq.Workplane("XY")
            .circle(outer_radius)
            .circle(inner_radius)
            .extrude(part_height)
            .translate((0, 0, z))
        )

    def ramp_part(width: float, depth: float, part_height: float, x: float, y: float, z: float):
        return (
            cq.Workplane("XZ")
            .polyline([(0, 0), (width, 0), (width, part_height)])
            .close()
            .extrude(depth)
            .translate((x, y + depth / 2.0, z))
        )

    # Round annular housing leaves clearance around the plunger for print-in-place
    # or simple post-print assembly. The plunger remains a separate moving body.
    model = ring(base_radius, shaft_clearance_radius, base_height)
    model = model.union(ring(base_radius * 1.01, cap_clearance_radius, guide_height, base_height))

    # A thin crossed leaf flexure under the plunger provides the conceptual
    # return force for the second-push release state.
    flexure_span = shaft_clearance_radius * 2.12
    model = model.union(box_part(flexure_span, flexure_width, flexure_height, z=flexure_z))
    model = model.union(box_part(flexure_width, flexure_span, flexure_height, z=flexure_z))

    # Central plunger and round press cap travel along the radar line of sight.
    model = model.union(cylinder(plunger_radius, plunger_height, plunger_bottom_z))
    model = model.union(cylinder(cap_radius, top_cap_height, plunger_bottom_z + plunger_height))

    # Two ramped/stepped detents on the plunger side provide a compact push-push
    # latch path: first press catches low, second press rides the release ramp.
    detent_width = max(0.28, radius * 0.065)
    detent_depth = max(0.92, radius * 0.20)
    detent_x = plunger_radius + detent_width * 0.45
    z_unlatched = plunger_bottom_z + base_height * 0.58
    z_latched = min(plunger_height - latch_height * 1.35, z_unlatched + 1.25)
    for detent_z, scale in ((z_unlatched, 1.0), (z_latched, 1.22)):
        model = model.union(
            box_part(
                detent_width * scale,
                detent_depth,
                latch_height,
                x=detent_x,
                y=0.0,
                z=detent_z,
            )
        )
    ramp_width = max(0.30, radius * 0.065)
    ramp_depth = detent_depth * 1.06
    ramp_x = plunger_radius - ramp_width * 0.08
    model = model.union(ramp_part(ramp_width, ramp_depth, latch_height * 1.65, ramp_x, 0.0, z_latched + latch_height * 0.9))
    model = model.union(ramp_part(ramp_width * 0.85, ramp_depth, latch_height * 1.25, ramp_x, 0.0, z_unlatched - latch_height * 0.95))

    # One integrated compliant cantilever snap tab is anchored in the housing and
    # stops just short of the plunger detents with printable FDM-style clearance.
    tab_inner_x = shaft_clearance_radius + clearance * 0.45
    tab_outer_x = base_radius * 0.92
    tab_length = max(1.20, tab_outer_x - tab_inner_x)
    tab_center_x = tab_inner_x + tab_length / 2.0
    tab_z = base_height * 0.72
    snap_bump_width = max(0.30, radius * 0.065)
    model = model.union(
        box_part(
            tab_length,
            tab_width,
            tab_thickness,
            x=tab_center_x,
            y=0.0,
            z=tab_z,
        )
    )
    model = model.union(
        box_part(
            snap_bump_width,
            tab_width * 1.12,
            tab_thickness * 1.25,
            x=tab_inner_x + snap_bump_width / 2.0,
            y=0.0,
            z=tab_z,
        )
    )

    # Two robust state markers on the housing indicate unlatched/latched positions.
    marker_height = max(0.09, radius * 0.028)
    for angle, width_scale in ((82, 1.0), (98, 1.55)):
        radians = math.radians(angle)
        model = model.union(
            box_part(
                max(0.18, radius * 0.055) * width_scale,
                max(0.62, radius * 0.18),
                marker_height,
                x=math.cos(radians) * (base_radius * 0.93),
                y=math.sin(radians) * (base_radius * 0.93),
                z=base_height + guide_height,
                angle_deg=angle,
            )
        )

    # RoS/Van Atta-inspired symmetric patch pairs on the round press surface.
    # Patches are deliberately few and large enough to be visible in STL previews.
    patch = max(0.58, radius * 0.16)
    spacing = patch * 1.75
    patch_z = top_z
    patch_specs = [
        (-spacing, 0.0, patch * 1.45, patch * 0.86, 0),
        (spacing, 0.0, patch * 1.45, patch * 0.86, 0),
        (0.0, -spacing, patch * 0.86, patch * 1.45, 0),
        (0.0, spacing, patch * 0.86, patch * 1.45, 0),
        (-spacing * 0.72, -spacing * 0.72, patch * 1.05, patch * 0.86, 45),
        (spacing * 0.72, spacing * 0.72, patch * 1.05, patch * 0.86, 45),
        (-spacing * 0.72, spacing * 0.72, patch * 1.05, patch * 0.86, -45),
        (spacing * 0.72, -spacing * 0.72, patch * 1.05, patch * 0.86, -45),
    ]
    for x, y, patch_w, patch_d, angle in patch_specs:
        if (x * x + y * y) ** 0.5 + max(patch_w, patch_d) * 0.6 <= cap_radius:
            model = model.union(box_part(patch_w, patch_d, patch_height, x=x, y=y, z=patch_z, angle_deg=angle))

    return model


def _brep_basic_shape(shape: str, dims: Mapping[str, float]) -> Dict[str, Any]:
    """The same three basic shapes as `_build_shape`, as a `metaclaw_core.geometry` shape tree."""
    from metaclaw_core import geometry as g

    if shape == "box":
        width, depth = dims["width_mm"], dims["depth_mm"]
        return g.box((-width / 2.0, -depth / 2.0, 0.0), (width, depth, dims["height_mm"]))
    if shape == "button":
        return g.union(
            g.cylinder((0.0, 0.0, 0.0), dims["radius_mm"], dims["height_mm"]),
            g.cylinder((0.0, 0.0, dims["height_mm"]), dims["radius_mm"] * 0.7, dims["cap_height_mm"]),
        )
    if shape == "cylinder":
        return g.cylinder((0.0, 0.0, 0.0), dims["radius_mm"], dims["height_mm"])
    raise ValueError(f"Unsupported CAD shape '{shape}'. Use cylinder, box, or button.")


def _brep_rf_latching_button_shape(dims: Mapping[str, float]) -> Dict[str, Any]:
    """`_build_rf_latching_button_shape` with the same dimensions, as a shape tree."""
    from metaclaw_core import geometry as g

    radius = dims["radius_mm"]
    height = dims["height_mm"]
    cap_height = dims["cap_height_mm"]

    clearance = max(0.35, min(0.50, radius * 0.08))
    base_radius = radius * 1.28
    plunger_radius = radius * 0.48
    cap_radius = radius * 0.82
    shaft_clearance_radius = plunger_radius + clearance
    cap_clearance_radius = cap_radius + clearance
    base_height = max(0.55, height * 0.34)
    guide_height = max(0.30, height * 0.18)
    plunger_bottom_z = max(0.30, clearance * 0.75)
    plunger_height = max(1.20, height * 0.82)
    top_cap_height = max(0.48, cap_height)
    top_z = plunger_bottom_z + plunger_height + top_cap_height
    patch_height = max(0.12, min(0.22, top_cap_height * 0.25))
    latch_height = max(0.14, height * 0.08)
    tab_thickness = max(0.24, min(0.38, height * 0.13))
    tab_width = max(0.62, radius * 0.13)
    flexure_height = max(0.10, min(0.16, height * 0.055))
    flexure_width = max(0.30, radius * 0.07)
    flexure_z = max(0.04, plunger_bottom_z - flexure_height - 0.08)

    def box_part(width, depth, part_height, x=0.0, y=0.0, z=0.0, angle_deg=0.0):
        part = g.box((-width / 2.0, -depth / 2.0, 0.0), (width, depth, part_height))
        if angle_deg:
            part = g.rotate(part, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), angle_deg)
        return g.translate(part, (x, y, z))

    def cylinder(radius_value, part_height, z=0.0):
        return g.cylinder((0.0, 0.0, z), radius_value, part_height)

    def ring(outer_radius, inner_radius, part_height, z=0.0):
        # The bore tool overshoots both caps so no cut face is coplanar with a cap.
        return g.difference(
            g.cylinder((0.0, 0.0, z), outer_radius, part_height),
            g.cylinder((0.0, 0.0, z - 1.0), inner_radius, part_height + 2.0),
        )

    def ramp_part(width, depth, part_height, x, y, z):
        # Right triangle in the XZ plane, extruded along y and centred on y.
        wedge = g.prism([(0.0, 0.0), (width, 0.0), (width, part_height)], 0.0, depth)
        wedge = g.rotate(wedge, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 90.0)
        return g.translate(wedge, (x, y + depth / 2.0, z))

    parts = [ring(base_radius, shaft_clearance_radius, base_height),
             ring(base_radius * 1.01, cap_clearance_radius, guide_height, base_height)]
    flexure_span = shaft_clearance_radius * 2.12
    parts.append(box_part(flexure_span, flexure_width, flexure_height, z=flexure_z))
    parts.append(box_part(flexure_width, flexure_span, flexure_height, z=flexure_z))
    parts.append(cylinder(plunger_radius, plunger_height, plunger_bottom_z))
    parts.append(cylinder(cap_radius, top_cap_height, plunger_bottom_z + plunger_height))

    detent_width = max(0.28, radius * 0.065)
    detent_depth = max(0.92, radius * 0.20)
    detent_x = plunger_radius + detent_width * 0.45
    z_unlatched = plunger_bottom_z + base_height * 0.58
    z_latched = min(plunger_height - latch_height * 1.35, z_unlatched + 1.25)
    for detent_z, scale in ((z_unlatched, 1.0), (z_latched, 1.22)):
        parts.append(box_part(detent_width * scale, detent_depth, latch_height, x=detent_x, y=0.0, z=detent_z))
    ramp_width = max(0.30, radius * 0.065)
    ramp_depth = detent_depth * 1.06
    ramp_x = plunger_radius - ramp_width * 0.08
    parts.append(ramp_part(ramp_width, ramp_depth, latch_height * 1.65, ramp_x, 0.0, z_latched + latch_height * 0.9))
    parts.append(ramp_part(ramp_width * 0.85, ramp_depth, latch_height * 1.25, ramp_x, 0.0, z_unlatched - latch_height * 0.95))

    tab_inner_x = shaft_clearance_radius + clearance * 0.45
    tab_outer_x = base_radius * 0.92
    tab_length = max(1.20, tab_outer_x - tab_inner_x)
    tab_center_x = tab_inner_x + tab_length / 2.0
    tab_z = base_height * 0.72
    snap_bump_width = max(0.30, radius * 0.065)
    parts.append(box_part(tab_length, tab_width, tab_thickness, x=tab_center_x, y=0.0, z=tab_z))
    parts.append(box_part(snap_bump_width, tab_width * 1.12, tab_thickness * 1.25,
                          x=tab_inner_x + snap_bump_width / 2.0, y=0.0, z=tab_z))

    marker_height = max(0.09, radius * 0.028)
    for angle, width_scale in ((82, 1.0), (98, 1.55)):
        radians = math.radians(angle)
        parts.append(box_part(max(0.18, radius * 0.055) * width_scale, max(0.62, radius * 0.18), marker_height,
                              x=math.cos(radians) * (base_radius * 0.93), y=math.sin(radians) * (base_radius * 0.93),
                              z=base_height + guide_height, angle_deg=angle))

    patch = max(0.58, radius * 0.16)
    spacing = patch * 1.75
    patch_specs = [
        (-spacing, 0.0, patch * 1.45, patch * 0.86, 0),
        (spacing, 0.0, patch * 1.45, patch * 0.86, 0),
        (0.0, -spacing, patch * 0.86, patch * 1.45, 0),
        (0.0, spacing, patch * 0.86, patch * 1.45, 0),
        (-spacing * 0.72, -spacing * 0.72, patch * 1.05, patch * 0.86, 45),
        (spacing * 0.72, spacing * 0.72, patch * 1.05, patch * 0.86, 45),
        (-spacing * 0.72, spacing * 0.72, patch * 1.05, patch * 0.86, -45),
        (spacing * 0.72, -spacing * 0.72, patch * 1.05, patch * 0.86, -45),
    ]
    for x, y, patch_w, patch_d, angle in patch_specs:
        if (x * x + y * y) ** 0.5 + max(patch_w, patch_d) * 0.6 <= cap_radius:
            parts.append(box_part(patch_w, patch_d, patch_height, x=x, y=y, z=top_z, angle_deg=angle))
    return g.union(*parts)


def _export_with_brep(service: Any, shape_tree: Mapping[str, Any], model_name: str, output_dir: Path,
                      step_path: Path, stl_path: Path) -> tuple[float, int]:
    """Build with USD BRep; write the checked STEP file and a binary STL.

    Returns the volume in mm^3 and the number of solids OpenCASCADE reads back from the STEP file.
    """
    from metaclaw_core.geometry import BrepModel, GeometryError, mesh_export

    model = BrepModel(model_name)
    model.add_part(model_name[:64], shape_tree, role="conductor")
    work = output_dir / "_brep"
    try:
        built = service.build(model, work, chord_mm=0.01, step=True)
    except GeometryError as exc:
        raise CadGenerationError(f"USD BRep could not build {model_name}: {exc}") from exc
    (work / built.step[0]["step"]).replace(step_path)
    mesh_export.write_stl(stl_path, built.meshes(), model_name)
    return float(built.parts[0]["volume_mm3"]), int(built.step[0]["opencascade"]["solids"])


def _write_rf_latching_button_previews(output_dir: Path, model_name: str, dims: Mapping[str, float]) -> Dict[str, str]:
    """Write compact side and top previews for the demo RF latching button."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Polygon, Rectangle
    except Exception:
        return {}

    radius = dims["radius_mm"]
    height = dims["height_mm"]
    cap_height = dims["cap_height_mm"]
    clearance = max(0.35, min(0.50, radius * 0.08))
    base_radius = radius * 1.28
    plunger_radius = radius * 0.48
    cap_radius = radius * 0.82
    shaft_clearance_radius = plunger_radius + clearance
    cap_clearance_radius = cap_radius + clearance
    base_height = max(0.55, height * 0.34)
    guide_height = max(0.30, height * 0.18)
    plunger_bottom_z = max(0.30, clearance * 0.75)
    plunger_height = max(1.20, height * 0.82)
    top_cap_height = max(0.48, cap_height)
    latch_height = max(0.14, height * 0.08)
    tab_thickness = max(0.24, min(0.38, height * 0.13))
    tab_width = max(0.62, radius * 0.13)
    flexure_height = max(0.10, min(0.16, height * 0.055))
    flexure_width = max(0.30, radius * 0.07)
    flexure_z = max(0.04, plunger_bottom_z - flexure_height - 0.08)
    top_z = plunger_bottom_z + plunger_height + top_cap_height
    preview_path = output_dir / f"{model_name}.preview.png"
    top_preview_path = output_dir / f"{model_name}.top.preview.png"

    plastic = "#d8e3dc"
    accent = "#58a6ff"
    metal = "#f6c177"
    return_flexure = "#65c7a5"
    edge = "#2f363d"

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((-base_radius, 0), base_radius - shaft_clearance_radius, base_height, facecolor=plastic, edgecolor=edge, linewidth=1.2))
    ax.add_patch(Rectangle((shaft_clearance_radius, 0), base_radius - shaft_clearance_radius, base_height, facecolor=plastic, edgecolor=edge, linewidth=1.2))
    ax.add_patch(Rectangle((-base_radius, base_height), base_radius - cap_clearance_radius, guide_height, facecolor=plastic, edgecolor=edge, linewidth=1.0))
    ax.add_patch(Rectangle((cap_clearance_radius, base_height), base_radius - cap_clearance_radius, guide_height, facecolor=plastic, edgecolor=edge, linewidth=1.0))
    flexure_span = shaft_clearance_radius * 2.12
    ax.add_patch(Rectangle((-flexure_span / 2, flexure_z), flexure_span, flexure_height, facecolor=return_flexure, edgecolor=edge, linewidth=0.8))
    ax.add_patch(Rectangle((-plunger_radius, plunger_bottom_z), plunger_radius * 2, plunger_height, facecolor="#cfd6f6", edgecolor=edge, linewidth=1.0))
    ax.add_patch(Rectangle((-cap_radius, plunger_bottom_z + plunger_height), cap_radius * 2, top_cap_height, facecolor="#b7cdfa", edgecolor=edge, linewidth=1.1))
    detent_w = max(0.28, radius * 0.065)
    detent_depth = max(0.92, radius * 0.20)
    z_unlatched = plunger_bottom_z + base_height * 0.58
    z_latched = min(plunger_height - latch_height * 1.35, z_unlatched + 1.25)
    for detent_z, scale in ((z_unlatched, 1.0), (z_latched, 1.22)):
        ax.add_patch(Rectangle((plunger_radius, detent_z), detent_w * scale, latch_height, facecolor=metal, edgecolor=edge, linewidth=0.7))
    ramp_w = max(0.30, radius * 0.065)
    ramp_x = plunger_radius - ramp_w * 0.08
    ax.add_patch(
        Polygon(
            [
                (ramp_x, z_latched + latch_height * 0.9),
                (ramp_x + ramp_w, z_latched + latch_height * 0.9),
                (ramp_x + ramp_w, z_latched + latch_height * 2.55),
            ],
            closed=True,
            facecolor=metal,
            edgecolor=edge,
            linewidth=0.7,
        )
    )
    ax.add_patch(
        Polygon(
            [
                (ramp_x, z_unlatched - latch_height * 0.95),
                (ramp_x + ramp_w * 0.85, z_unlatched - latch_height * 0.95),
                (ramp_x + ramp_w * 0.85, z_unlatched + latch_height * 0.30),
            ],
            closed=True,
            facecolor=metal,
            edgecolor=edge,
            linewidth=0.7,
        )
    )
    tab_inner_x = shaft_clearance_radius + clearance * 0.45
    tab_outer_x = base_radius * 0.92
    tab_length = max(1.20, tab_outer_x - tab_inner_x)
    tab_z = base_height * 0.72
    snap_bump_width = max(0.30, radius * 0.065)
    ax.add_patch(Rectangle((tab_inner_x, tab_z), tab_length, tab_thickness, facecolor=accent, edgecolor=edge, linewidth=0.8))
    ax.add_patch(Rectangle((tab_inner_x, tab_z), snap_bump_width, tab_thickness * 1.25, facecolor=accent, edgecolor=edge, linewidth=0.8))
    marker_w = max(0.18, radius * 0.055)
    ax.add_patch(Rectangle((-base_radius * 0.52, base_height + guide_height), marker_w, marker_w * 2.2, facecolor=metal, edgecolor=edge, linewidth=0.6))
    ax.add_patch(Rectangle((-base_radius * 0.32, base_height + guide_height), marker_w * 1.55, marker_w * 2.2, facecolor=metal, edgecolor=edge, linewidth=0.6))
    ax.text(0, top_z + 0.25, "minimal circular RF push-push latching button", ha="center", va="bottom", fontsize=9)
    ax.text(0, -0.25, f"return flexure + snap tab + ramped detents; clearance ~= {clearance:.2f} mm", ha="center", va="top", fontsize=7)
    ax.set_xlim(-base_radius * 1.18, base_radius * 1.18)
    ax.set_ylim(-0.55, top_z + 0.75)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(preview_path, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.set_aspect("equal")
    ax.add_patch(Circle((0, 0), base_radius, facecolor=plastic, edgecolor=edge, linewidth=1.2))
    ax.add_patch(Rectangle((-flexure_span / 2, -flexure_width / 2), flexure_span, flexure_width, facecolor=return_flexure, edgecolor=edge, linewidth=0.6, alpha=0.75))
    ax.add_patch(Rectangle((-flexure_width / 2, -flexure_span / 2), flexure_width, flexure_span, facecolor=return_flexure, edgecolor=edge, linewidth=0.6, alpha=0.75))
    ax.add_patch(Circle((0, 0), cap_radius, facecolor="#b7cdfa", edgecolor=edge, linewidth=1.1))
    ax.add_patch(Rectangle((tab_inner_x, -tab_width / 2), tab_length, tab_width, facecolor=accent, edgecolor=edge, linewidth=0.8))
    ax.add_patch(Rectangle((tab_inner_x, -tab_width * 0.56), snap_bump_width, tab_width * 1.12, facecolor=accent, edgecolor=edge, linewidth=0.8))
    patch = max(0.58, radius * 0.16)
    spacing = patch * 1.75
    patch_specs = [
        (-spacing, 0.0, patch * 1.45, patch * 0.86, 0),
        (spacing, 0.0, patch * 1.45, patch * 0.86, 0),
        (0.0, -spacing, patch * 0.86, patch * 1.45, 0),
        (0.0, spacing, patch * 0.86, patch * 1.45, 0),
        (-spacing * 0.72, -spacing * 0.72, patch * 1.05, patch * 0.86, 45),
        (spacing * 0.72, spacing * 0.72, patch * 1.05, patch * 0.86, 45),
        (-spacing * 0.72, spacing * 0.72, patch * 1.05, patch * 0.86, -45),
        (spacing * 0.72, -spacing * 0.72, patch * 1.05, patch * 0.86, -45),
    ]
    for x, y, patch_w, patch_d, angle in patch_specs:
        rect = Rectangle(
            (x - patch_w / 2, y - patch_d / 2),
            patch_w,
            patch_d,
            angle=angle,
            rotation_point="center",
            facecolor=metal,
            edgecolor=edge,
            linewidth=0.7,
        )
        ax.add_patch(rect)
    ax.text(0, -base_radius * 1.14, "RoS / Van Atta-inspired paired top patches", ha="center", va="top", fontsize=8)
    ax.set_xlim(-base_radius * 1.18, base_radius * 1.18)
    ax.set_ylim(-base_radius * 1.28, base_radius * 1.18)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(top_preview_path, dpi=160)
    plt.close(fig)

    return {"preview": str(preview_path), "top_preview": str(top_preview_path)}


def generate_basic_shape(
    *,
    shape: str = "cylinder",
    dimensions_mm: Optional[Mapping[str, Any]] = None,
    description: str = "",
    name: Optional[str] = None,
    output_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    normalized_shape = (shape or "").strip().lower()
    if description and not normalized_shape:
        normalized_shape = _shape_from_description(description)
    if normalized_shape in {"cube", "block"}:
        normalized_shape = "box"
    if normalized_shape in {"retro_button", "retro-reflective-button", "retroreflective_button"}:
        normalized_shape = "button"
    if not normalized_shape:
        normalized_shape = "cylinder"

    dims = dimensions_from_request(normalized_shape, dimensions_mm, description)
    model_name = _safe_name(name, f"{normalized_shape}_test")
    output_dir = _run_output_dir(output_root, model_name)
    step_path = output_dir / f"{model_name}.step"
    stl_path = output_dir / f"{model_name}.stl"
    metadata_path = output_dir / f"{model_name}.yaml"

    enhanced_geometry = normalized_shape == "button" and _should_enhance_rf_button(description)
    # One geometry source: USD BRep through metaclaw_core.geometry.  CadQuery stays as the
    # compatibility kernel for hosts without the geometry interpreter or its STEP converters.
    requested_kernel = (os.environ.get(KERNEL_ENV) or "").strip().lower()
    service = None if requested_kernel == "cadquery" else _brep_service()
    volume_mm3 = None
    step_solids = None
    geometry_kernel = ""
    brep_error: Optional[CadGenerationError] = None
    if service is not None:
        tree = (_brep_rf_latching_button_shape(dims) if enhanced_geometry
                else _brep_basic_shape(normalized_shape, dims))
        try:
            volume_mm3, step_solids = _export_with_brep(service, tree, model_name, output_dir, step_path, stl_path)
            geometry_kernel = "usd-brep"
        except CadGenerationError as exc:
            if requested_kernel == "usd-brep":
                raise
            brep_error = exc
    elif requested_kernel == "usd-brep":
        raise CadGenerationError("USD BRep was requested but its geometry interpreter is not installed")
    if not geometry_kernel:
        try:
            cq = _load_cadquery()
        except CadQueryUnavailable as exc:
            if brep_error is not None:
                raise brep_error from exc
            raise CadQueryUnavailable(
                "No CAD kernel is available. Install the USD BRep geometry environment "
                f"(see python/metaclaw_core/geometry/README.md), or: {INSTALL_HINT}"
            ) from exc
        if enhanced_geometry:
            model = _build_rf_latching_button_shape(cq, dims)
        else:
            model = _build_shape(cq, normalized_shape, dims)
        cq.exporters.export(model, str(step_path), exportType="STEP")
        cq.exporters.export(model, str(stl_path))
        geometry_kernel = "cadquery"
        try:
            volume_mm3 = float(model.val().Volume())
        except Exception:
            volume_mm3 = None

    result = {
        "shape": normalized_shape,
        "geometry_kernel": geometry_kernel,
        "step_solids": step_solids,
        "dimensions_mm": dims,
        "output_dir": str(output_dir),
        "files": {
            "step": str(step_path),
            "stl": str(stl_path),
            "metadata": str(metadata_path),
        },
        "step_file": str(step_path),
        "stl_file": str(stl_path),
        "pyaedt_step_file": str(step_path),
        "units": "mm",
        "volume_mm3": volume_mm3,
        "enhanced_geometry": enhanced_geometry,
        "enhancement": "rf_latching_button_mechanism_retro_reflector_top" if enhanced_geometry else "",
        "geometry_profile": "minimal_circular_push_push_latching_button" if enhanced_geometry else normalized_shape,
        "features": (
            [
                "circular cylindrical base/housing",
                "central cylindrical plunger with printable clearance",
                "round top press cap",
                "short annular guide wall with plunger clearance",
                "single compliant cantilever snap tab",
                "ramped push-push detent ledges on the plunger",
                "integrated compliant return flexure under the plunger",
                "two simple unlatched-up/latched-down state markers",
                "large raised Van Atta / RoS-inspired retroreflective patch pairs on the round top",
            ]
            if enhanced_geometry
            else []
        ),
        "rf_metadata": (
            {
                "frequency_ghz": 60.0,
                "wavelength_mm": 4.9965,
                "concept": "60 GHz RF retro-reflective dual-state push-push latching button",
                "mechanism_type": "two_state_push_push_latching_button",
                "mechanism_visual_style": "minimal circular cylindrical push-push latching button with snap tab and return flexure",
                "geometry_profile": "minimal_circular_push_push_latching_button",
                "planform": "circular",
                "top_surface": "Van Atta / RoS-inspired retroreflective patch array",
                "top_patch_pairs": 4,
                "mechanical_states": ["unlatched_up/far state", "latched_down/near state"],
                "states": ["unlatched_up", "latched_down"],
                "plunger_travel_axis": "vertical +Z, aligned with radar line of sight",
                "travel_axis": "z",
                "travel_distance_mm": 1.25,
                "z_unlatched_mm": 0.0,
                "z_latched_mm": 1.25,
                "clearance_mm": max(0.35, min(0.50, dims["radius_mm"] * 0.08)),
                "latch_type": "push_push_snap_detent",
                "snap_tab_type": "single_compliant_cantilever_snap_tab",
                "return_type": "compliant_return_flexure",
                "spring_type": "integrated_compliant_return_flexure",
                "first_push_action": "moves_down_and_latches",
                "second_push_action": "releases_latch_and_returns_up",
                "mechanical_functionality": "physically_plausible_push_push_latch_not_validated",
                "delta_phi_model": "4*pi*delta_z/lambda",
                "range_spectrum_shift_model": "delta_range ~= delta_z; delta_phi = 4*pi*delta_z/lambda",
                "classification_observable": (
                    "latched_down and unlatched_up positions produce different range-spectrum "
                    "or phase/range signatures"
                ),
                "source_principle": "RoS passive smart surface / Van Atta retrodirective reflector principle",
            }
            if enhanced_geometry
            else {}
        ),
    }
    if enhanced_geometry:
        previews = _write_rf_latching_button_previews(output_dir, model_name, dims)
        if previews:
            result["preview_file"] = previews["preview"]
            result["top_preview_file"] = previews["top_preview"]
            result["files"]["preview"] = previews["preview"]
            result["files"]["top_preview"] = previews["top_preview"]
    yaml_io.write_yaml(metadata_path, result)
    return result


def generate_from_text(
    description: str,
    *,
    name: Optional[str] = None,
    output_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    if not description.strip():
        raise ValueError("description is required for text-to-CAD generation")
    shape = _shape_from_description(description)
    return generate_basic_shape(
        shape=shape,
        description=description,
        name=name or shape,
        output_root=output_root,
    )


def generate_test_cad(output_root: Optional[str | Path] = None) -> Dict[str, Any]:
    return generate_basic_shape(
        shape="cylinder",
        dimensions_mm={"radius_mm": 5.0, "height_mm": 2.0},
        name="cadquery_test_cylinder",
        output_root=output_root,
    )


if __name__ == "__main__":
    print(yaml_io.dumps(generate_test_cad()), end="")
