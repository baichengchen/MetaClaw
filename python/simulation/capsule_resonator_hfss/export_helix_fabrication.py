"""Package the PLA-supported helix HFSS result into fabrication artifacts.

This exporter is intentionally independent of HFSS/PyAEDT.  It reads the
solved helix manifest, copies the matching simulation outputs, and creates a
multi-material 3MF package:

- Bambu PLA support block, extruder 1
- Electrifi conductive PLA resonator/reference conductors, extruder 2

Coordinates are millimeters.  The 3MF is shifted to the center of a 256 mm
Bambu plate, matching the older MetaClaw fabrication exporter.
"""

from __future__ import annotations

import argparse
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))
bambu_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("bambu_protocol.py"))))

import math
import shutil
import subprocess
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape


DEFAULT_PROJECT_STEM = "pla_supported_helix_final_60ghz"
DEFAULT_DESIGN = "helix_r060_n145_h100_c160_g045"
DEFAULT_BAMBU_CLI = Path(r"C:\Program Files\Bambu Studio\bambu-studio.exe")
BED_CENTER_XY_MM = 128.0

PRINT_MATERIALS = {
    "pla": {
        "name": "Bambu PLA Basic",
        "role": "dielectric support, epsr=2.57, tan_delta=0.015 at 60GHz",
        "display_color": "#4691DCFF",
        "extruder": "1",
        "epsr_60ghz": 2.57,
        "loss_tangent_60ghz": 0.015,
    },
    "conductive_pla": {
        "name": "Electrifi Conductive PLA",
        "role": "conductive resonator/reference, modeled as PEC in HFSS",
        "display_color": "#1D1D1DFF",
        "extruder": "2",
        "hfss_model": "PEC",
    },
}


@dataclass(frozen=True)
class HelixSpec:
    name: str
    radius: float
    turns: float
    height: float
    trace_d: float
    cap_size: float
    cap_gap: float
    cap_t: float = 0.12
    z_start: float = 0.35
    support_xy: float = 4.60
    support_z: float = 2.00
    ref_plate_t: float = 0.08
    note: str = ""

    @property
    def theta_end(self) -> float:
        return 2 * math.pi * self.turns

    @property
    def z_end(self) -> float:
        return self.z_start + self.height

    @property
    def start_point(self) -> tuple[float, float, float]:
        return (self.radius, 0.0, self.z_start)

    @property
    def end_point(self) -> tuple[float, float, float]:
        return (
            self.radius * math.cos(self.theta_end),
            self.radius * math.sin(self.theta_end),
            self.z_end,
        )

    @property
    def ref_z(self) -> float:
        return self.z_end + self.cap_t + self.cap_gap

    @property
    def pitch(self) -> float:
        return self.height / self.turns

    @property
    def vertical_clearance(self) -> float:
        return self.pitch - self.trace_d


class Mesh:
    def __init__(self, *, offset_xy: float = BED_CENTER_XY_MM, z_offset: float = 0.0) -> None:
        self.vertices: list[tuple[float, float, float]] = []
        self.triangles: list[tuple[int, int, int]] = []
        self.offset_xy = offset_xy
        self.z_offset = z_offset

    def add_vertex(self, point: tuple[float, float, float]) -> int:
        x, y, z = point
        self.vertices.append((x + self.offset_xy, y + self.offset_xy, z + self.z_offset))
        return len(self.vertices) - 1

    def add_triangle_points(
        self,
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        c: tuple[float, float, float],
    ) -> None:
        self.triangles.append((self.add_vertex(a), self.add_vertex(b), self.add_vertex(c)))

    def add_box(self, x: float, y: float, z: float, dx: float, dy: float, dz: float) -> None:
        x0, y0, z0 = x, y, z
        x1, y1, z1 = x + dx, y + dy, z + dz
        v = {
            "000": (x0, y0, z0),
            "100": (x1, y0, z0),
            "110": (x1, y1, z0),
            "010": (x0, y1, z0),
            "001": (x0, y0, z1),
            "101": (x1, y0, z1),
            "111": (x1, y1, z1),
            "011": (x0, y1, z1),
        }
        faces = [
            ("000", "110", "100"),
            ("000", "010", "110"),
            ("001", "101", "111"),
            ("001", "111", "011"),
            ("000", "100", "101"),
            ("000", "101", "001"),
            ("010", "011", "111"),
            ("010", "111", "110"),
            ("000", "001", "011"),
            ("000", "011", "010"),
            ("100", "110", "111"),
            ("100", "111", "101"),
        ]
        for a, b, c in faces:
            self.add_triangle_points(v[a], v[b], v[c])

    def bounds(self) -> list[float]:
        if not self.vertices:
            return [0, 0, 0, 0, 0, 0]
        xs = [v[0] for v in self.vertices]
        ys = [v[1] for v in self.vertices]
        zs = [v[2] for v in self.vertices]
        return [min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)]


def fmt(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def v_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_mul(a: tuple[float, float, float], scale: float) -> tuple[float, float, float]:
    return (a[0] * scale, a[1] * scale, a[2] * scale)


def v_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_norm(a: tuple[float, float, float]) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_unit(a: tuple[float, float, float]) -> tuple[float, float, float]:
    length = v_norm(a)
    if length <= 1e-12:
        return (1.0, 0.0, 0.0)
    return (a[0] / length, a[1] / length, a[2] / length)


def triangle_normal(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> tuple[float, float, float]:
    return v_unit(v_cross(v_sub(b, a), v_sub(c, a)))


def helix_points(spec: HelixSpec, segments_per_turn: int = 64) -> list[tuple[float, float, float]]:
    count = max(24, int(math.ceil(spec.turns * segments_per_turn)))
    points = []
    for i in range(count + 1):
        u = i / count
        theta = spec.theta_end * u
        points.append(
            (
                spec.radius * math.cos(theta),
                spec.radius * math.sin(theta),
                spec.z_start + spec.height * u,
            )
        )
    return points


def add_tube(mesh: Mesh, points: list[tuple[float, float, float]], radius: float, sides: int = 20) -> None:
    rings: list[list[int]] = []
    up = (0.0, 0.0, 1.0)
    for i, center in enumerate(points):
        if i == 0:
            tangent = v_sub(points[1], points[0])
        elif i == len(points) - 1:
            tangent = v_sub(points[-1], points[-2])
        else:
            tangent = v_sub(points[i + 1], points[i - 1])
        tangent = v_unit(tangent)
        normal = v_cross(tangent, up)
        if v_norm(normal) < 1e-8:
            normal = v_cross(tangent, (1.0, 0.0, 0.0))
        normal = v_unit(normal)
        binormal = v_unit(v_cross(tangent, normal))
        ring = []
        for j in range(sides):
            angle = 2 * math.pi * j / sides
            radial = v_add(v_mul(normal, math.cos(angle) * radius), v_mul(binormal, math.sin(angle) * radius))
            ring.append(mesh.add_vertex(v_add(center, radial)))
        rings.append(ring)

    for i in range(len(rings) - 1):
        for j in range(sides):
            j1 = (j + 1) % sides
            mesh.triangles.append((rings[i][j], rings[i + 1][j], rings[i + 1][j1]))
            mesh.triangles.append((rings[i][j], rings[i + 1][j1], rings[i][j1]))

    start_center = mesh.add_vertex(points[0])
    end_center = mesh.add_vertex(points[-1])
    for j in range(sides):
        j1 = (j + 1) % sides
        mesh.triangles.append((start_center, rings[0][j1], rings[0][j]))
        mesh.triangles.append((end_center, rings[-1][j], rings[-1][j1]))


def add_signal(mesh: Mesh, spec: HelixSpec) -> None:
    sx, sy, sz = spec.start_point
    ex, ey, ez = spec.end_point
    add_tube(mesh, helix_points(spec), radius=spec.trace_d / 2, sides=20)
    mesh.add_box(sx - 0.30, sy - 0.30, sz - spec.trace_d / 2, 0.60, 0.60, spec.trace_d)
    mesh.add_box(ex - spec.cap_size / 2, ey - spec.cap_size / 2, ez, spec.cap_size, spec.cap_size, spec.cap_t)


def add_reference(mesh: Mesh, spec: HelixSpec) -> None:
    half = spec.support_xy / 2
    sx, sy, _ = spec.start_point
    ex, ey, _ = spec.end_point
    ref_size = spec.cap_size + 0.18
    post_w = 0.16
    post_x = ex + ref_size / 2 - post_w
    top_plate_y1 = ey + ref_size / 2
    post_y = half - 0.28
    bridge_dy = post_y - top_plate_y1 + post_w
    bottom_pad = 0.65
    bottom_bridge_y = sy + bottom_pad / 2 - post_w
    boxes = [
        (sx - bottom_pad / 2, sy - bottom_pad / 2, -spec.ref_plate_t, bottom_pad, bottom_pad, spec.ref_plate_t),
        (min(sx, post_x), bottom_bridge_y, -spec.ref_plate_t, abs(post_x - sx) + post_w, post_w, spec.ref_plate_t),
        (post_x, min(bottom_bridge_y, post_y), -spec.ref_plate_t, post_w, abs(post_y - bottom_bridge_y) + post_w, spec.ref_plate_t),
        (ex - ref_size / 2, ey - ref_size / 2, spec.ref_z, ref_size, ref_size, spec.ref_plate_t),
        (post_x, post_y, -spec.ref_plate_t, post_w, post_w, spec.ref_z + 2 * spec.ref_plate_t),
        (post_x, top_plate_y1, spec.ref_z, post_w, bridge_dy, spec.ref_plate_t),
    ]
    for box in boxes:
        mesh.add_box(*box)


def build_meshes(spec: HelixSpec) -> dict[str, Mesh]:
    # Shift all generated fabrication coordinates upward by the HFSS bottom
    # reference thickness so the conductive reference starts at z=0.
    z_offset = spec.ref_plate_t
    pla = Mesh(z_offset=z_offset)
    conductor = Mesh(z_offset=z_offset)
    half = spec.support_xy / 2
    pla.add_box(-half, -half, 0.0, spec.support_xy, spec.support_xy, spec.support_z)
    add_signal(conductor, spec)
    add_reference(conductor, spec)
    return {"pla": pla, "conductive_pla": conductor}


def mesh_to_stl(path: Path, solid_name: str, mesh: Mesh) -> None:
    with path.open("x", encoding="ascii", newline="\n") as fh:
        fh.write(f"solid {solid_name}\n")
        for a_idx, b_idx, c_idx in mesh.triangles:
            a, b, c = mesh.vertices[a_idx], mesh.vertices[b_idx], mesh.vertices[c_idx]
            n = triangle_normal(a, b, c)
            fh.write(f"  facet normal {fmt(n[0])} {fmt(n[1])} {fmt(n[2])}\n")
            fh.write("    outer loop\n")
            for vertex in (a, b, c):
                fh.write(f"      vertex {fmt(vertex[0])} {fmt(vertex[1])} {fmt(vertex[2])}\n")
            fh.write("    endloop\n")
            fh.write("  endfacet\n")
        fh.write(f"endsolid {solid_name}\n")


def mesh_xml(mesh: Mesh) -> str:
    vertex_xml = "\n".join(f'      <vertex x="{fmt(x)}" y="{fmt(y)}" z="{fmt(z)}" />' for x, y, z in mesh.vertices)
    triangle_xml = "\n".join(f'      <triangle v1="{a}" v2="{b}" v3="{c}" />' for a, b, c in mesh.triangles)
    return (
        "   <mesh>\n"
        "    <vertices>\n"
        f"{vertex_xml}\n"
        "    </vertices>\n"
        "    <triangles>\n"
        f"{triangle_xml}\n"
        "    </triangles>\n"
        "   </mesh>"
    )


def write_3mf(path: Path, design: str, meshes: dict[str, Mesh], spec: HelixSpec) -> None:
    object_ids = {"pla": 2, "conductive_pla": 3}
    material_xml = "\n".join(
        f'    <base name="{escape(PRINT_MATERIALS[key]["name"])}" displaycolor="{PRINT_MATERIALS[key]["display_color"]}" />'
        for key in ("pla", "conductive_pla")
    )
    object_blocks = []
    for pindex, key in enumerate(("pla", "conductive_pla")):
        material = PRINT_MATERIALS[key]
        object_blocks.append(
            f'  <object id="{object_ids[key]}" type="model" pid="1" pindex="{pindex}" name="{escape(material["name"])}">\n'
            f'   <metadata name="material_role">{escape(material["role"])}</metadata>\n'
            f"{mesh_xml(meshes[key])}\n"
            "  </object>"
        )
    build_xml = "\n".join(f'  <item objectid="{object_ids[key]}" />' for key in ("pla", "conductive_pla"))
    model_xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US"
 xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
 xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
 xmlns:BambuStudio="http://schemas.bambulab.com/package/2021">
 <metadata name="Application">MetaClaw helix fabrication exporter</metadata>
 <metadata name="BambuStudio:3mfVersion">1</metadata>
 <metadata name="Title">{escape(design)}</metadata>
 <metadata name="Designer">MetaClaw</metadata>
 <metadata name="Description">PLA-supported 60 GHz helical LC resonator</metadata>
 <resources>
  <basematerials id="1">
{material_xml}
  </basematerials>
{chr(10).join(object_blocks)}
 </resources>
 <build>
{build_xml}
 </build>
</model>
'''
    model_settings = f'''<?xml version="1.0" encoding="UTF-8"?>
<config>
  <object id="2">
    <metadata key="name" value="{escape(design)}_Bambu_PLA"/>
    <metadata key="extruder" value="1"/>
    <metadata key="material" value="Bambu PLA Basic; epsr=2.57; tan_delta=0.015 at 60GHz"/>
    <part id="1" subtype="normal_part">
      <metadata key="name" value="{escape(design)}_Bambu_PLA"/>
      <metadata key="extruder" value="1"/>
      <metadata key="material" value="Bambu PLA Basic; epsr=2.57; tan_delta=0.015 at 60GHz"/>
      <mesh_stat face_count="{len(meshes["pla"].triangles)}" edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/>
    </part>
  </object>
  <object id="3">
    <metadata key="name" value="{escape(design)}_Electrifi_conductive_PLA"/>
    <metadata key="extruder" value="2"/>
    <metadata key="material" value="Electrifi Conductive PLA; HFSS model=PEC"/>
    <part id="2" subtype="normal_part">
      <metadata key="name" value="{escape(design)}_Electrifi_conductive_PLA"/>
      <metadata key="extruder" value="2"/>
      <metadata key="material" value="Electrifi Conductive PLA; HFSS model=PEC"/>
      <mesh_stat face_count="{len(meshes["conductive_pla"].triangles)}" edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/>
    </part>
  </object>
</config>
'''
    project_settings = {
        "printer_model": "Bambu Lab H2C",
        "printer_variant": "0.4 nozzle",
        "nozzle_diameter": ["0.4", "0.4"],
        "layer_height": "0.12",
        "sparse_infill_density": "100%",
        "sparse_infill_pattern": "rectilinear",
        "wall_loops": "4",
        "support_enable": "0",
        "filament_settings_id": ["Bambu PLA Basic @BBL H2C", "Electrifi Conductive PLA @custom"],
        "filament_type": ["PLA", "PLA"],
        "filament_colour": ["#4691DC", "#1D1D1D"],
        "metaclaw_design": design,
    }
    all_bounds = combined_bounds(meshes.values())
    plate_json = {
        "version": 2,
        "bed_type": "supertack_plate",
        "nozzle_diameter": 0.4,
        "first_extruder": 0,
        "filament_ids": ["Bambu PLA Basic", "Electrifi Conductive PLA"],
        "filament_colors": ["#4691DC", "#1D1D1D"],
        "bbox_all": [round(all_bounds[0], 6), round(all_bounds[1], 6), round(all_bounds[3], 6), round(all_bounds[4], 6)],
    }
    content_types = '''<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml" />
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml" />
  <Default Extension="config" ContentType="application/octet-stream" />
  <Default Extension="json" ContentType="application/json" />
  <Default Extension="yaml" ContentType="application/yaml" />
</Types>
'''
    rels = '''<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" />
</Relationships>
'''
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", model_xml)
        zf.writestr("Metadata/model_settings.config", model_settings)
        zf.writestr("Metadata/project_settings.config", bambu_protocol.dumps(project_settings))
        zf.writestr("Metadata/plate_1.json", bambu_protocol.dumps(plate_json))
        zf.writestr("Metadata/filament_sequence.json", bambu_protocol.dumps({"plate_1": {"sequence": []}}))
        zf.writestr("Metadata/metaclaw_materials.yaml", material_sidecar(design, spec))


def combined_bounds(meshes: Iterable[Mesh]) -> list[float]:
    bounds = [mesh.bounds() for mesh in meshes if mesh.vertices]
    if not bounds:
        return [0, 0, 0, 0, 0, 0]
    return [
        min(item[0] for item in bounds),
        min(item[1] for item in bounds),
        min(item[2] for item in bounds),
        max(item[3] for item in bounds),
        max(item[4] for item in bounds),
        max(item[5] for item in bounds),
    ]


def load_spec(manifest_path: Path, design: str) -> HelixSpec:
    data = data_protocol.read_record(manifest_path)
    for item in data:
        if item["name"] == design:
            keys = {field.name for field in HelixSpec.__dataclass_fields__.values()}  # type: ignore[attr-defined]
            return HelixSpec(**{key: item[key] for key in keys if key in item})
    raise KeyError(f"Design {design!r} not found in {manifest_path}")


def copy_if_exists(source: Path, target: Path) -> str | None:
    if not source.exists():
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    data_protocol.require_new([target])
    shutil.copy2(source, target)
    return str(target)


def run_bambu_repack(direct_3mf: Path, output_3mf: Path, bambu_cli: Path, export_dir: Path) -> dict[str, object]:
    if not bambu_cli.exists():
        return {"ran": False, "ok": False, "reason": f"Bambu Studio CLI not found at {bambu_cli}"}
    data_protocol.require_new([output_3mf])
    cmd = [str(bambu_cli), "--export-3mf", str(output_3mf), str(direct_3mf)]
    try:
        proc = subprocess.run(cmd, cwd=str(export_dir), text=True, capture_output=True, timeout=180)
    except Exception as exc:
        return {"ran": True, "ok": False, "cmd": cmd, "reason": str(exc)}
    return {
        "ran": True,
        "ok": proc.returncode == 0 and output_3mf.exists() and output_3mf.stat().st_size > 0,
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-4000:],
        "output_path": str(output_3mf) if output_3mf.exists() else None,
    }


def add_or_replace_zip_entry(path: Path, entry_name: str, data: str) -> Path:
    return data_protocol.patch_owned_archive(path, {entry_name: data})


def material_sidecar(design: str, spec: HelixSpec) -> str:
    return data_protocol.document({
            "design": design,
            "geometry_source": "MetaClaw export_helix_fabrication.py",
            "hfss_materials": {
                "pla": PRINT_MATERIALS["pla"],
                "conductive_pla": PRINT_MATERIALS["conductive_pla"],
            },
            "spec": spec.__dict__,
            "fabrication_note": "Model is a two-material 3MF. Conductive objects are embedded in the PLA support body to match the HFSS topology.",
        })


def validate_3mf(path: Path) -> dict[str, object]:
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        model_entries = [name for name in names if name.endswith(".model")]
        model_xml = "\n".join(zf.read(name).decode("utf-8", errors="ignore") for name in model_entries)
    return {
        "ok": path.exists()
        and "3D/3dmodel.model" in names
        and "Metadata/metaclaw_materials.yaml" in names
        and model_xml.count("<object ") >= 2
        and model_xml.count("<triangle ") > 0,
        "entries": sorted(names),
        "object_count": model_xml.count("<object "),
        "triangle_count": model_xml.count("<triangle "),
    }


def write_package_readme(path: Path, manifest: dict[str, object]) -> None:
    summary = manifest.get("simulation_summary", {})
    outputs = manifest["outputs"]
    text = f"""# {manifest['design']}

PLA-supported 60 GHz helical LC resonator fabrication package.

## Simulation

Reactance-zero resonance: {summary.get('reactance_zero_interp_ghz')} GHz
Zin at 60 GHz: {summary.get('zin_r_at_60_ohm')} + j{summary.get('zin_x_at_60_ohm')} ohm
S11 at 60 GHz: {summary.get('s11_db_at_60')} dB

## Files

- AEDT: {outputs.get('aedt')}
- CSV: {outputs.get('simulation_csv')}
- 3MF direct: {outputs.get('direct_3mf')}
- 3MF Bambu repack: {outputs.get('bambu_3mf')}
- PLA STL: {outputs.get('pla_stl')}
- conductive PLA STL: {outputs.get('conductive_pla_stl')}
- plot: {outputs.get('plot_png')}

## Materials

- Extruder 1: Bambu PLA Basic, epsr 2.57, tan_delta 0.015 at 60 GHz
- Extruder 2: Electrifi conductive PLA, modeled as PEC in HFSS
"""
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def export_package(args: argparse.Namespace) -> dict[str, object]:
    hfss_dir = Path(args.hfss_dir).resolve()
    project_stem = args.project_stem
    design = args.design
    manifest_path = Path(args.manifest).resolve() if args.manifest else hfss_dir / f"{project_stem}_manifest.json"
    manifest_path = data_protocol.selected_path(manifest_path)
    spec = load_spec(manifest_path, design)
    export_dir = Path(args.output_dir).resolve() / design
    export_dir.mkdir(parents=True, exist_ok=False)

    meshes = build_meshes(spec)
    pla_stl = export_dir / f"{design}_Bambu_PLA_support.stl"
    cond_stl = export_dir / f"{design}_Electrifi_conductive_PLA.stl"
    mesh_to_stl(pla_stl, f"{design}_Bambu_PLA", meshes["pla"])
    mesh_to_stl(cond_stl, f"{design}_Electrifi_conductive_PLA", meshes["conductive_pla"])

    direct_3mf = export_dir / f"{design}_materials_direct.3mf"
    write_3mf(direct_3mf, design, meshes, spec)
    bambu_3mf = export_dir / f"{design}_bambu_studio_multimaterial.3mf"
    bambu_result = run_bambu_repack(direct_3mf, bambu_3mf, Path(args.bambu_cli), export_dir)
    if bambu_result.get("ok"):
        bambu_3mf = add_or_replace_zip_entry(bambu_3mf, "Metadata/metaclaw_materials.yaml", material_sidecar(design, spec))
        bambu_result["output_path"] = str(bambu_3mf)

    copied = {
        "aedt": copy_if_exists(hfss_dir / f"{project_stem}.aedt", export_dir / f"{project_stem}.aedt"),
        "simulation_csv": copy_if_exists(hfss_dir / f"{design}_helix_impedance.csv", export_dir / f"{design}_simulation.csv"),
        "metrics_record": data_protocol.copy_record_if_exists(hfss_dir / f"{design}_helix_metrics.json", export_dir),
        "solve_summary_record": data_protocol.copy_record_if_exists(hfss_dir / f"{project_stem}_solve_summary.json", export_dir),
        "project_manifest_record": data_protocol.copy_record_if_exists(manifest_path, export_dir),
        "plot_png": copy_if_exists(hfss_dir / f"{project_stem}_impedance.png", export_dir / f"{project_stem}_impedance.png"),
    }
    summary_data = {}
    if copied["solve_summary_record"]:
        raw_summary = data_protocol.read_record(Path(copied["solve_summary_record"]))
        if raw_summary:
            summary_data = raw_summary[0]

    package_manifest = {
        "design": design,
        "created_at_unix": int(time.time()),
        "source_hfss_dir": str(hfss_dir),
        "source_project_stem": project_stem,
        "spec": spec.__dict__,
        "fabrication_geometry": {
            "z_shift_mm": spec.ref_plate_t,
            "physical_bounds_mm": combined_bounds(meshes.values()),
            "pla_triangles": len(meshes["pla"].triangles),
            "conductive_triangles": len(meshes["conductive_pla"].triangles),
            "note": "The whole HFSS geometry is shifted up by ref_plate_t so the bottom reference conductor starts at printer z=0.",
        },
        "simulation_summary": summary_data,
        "outputs": {
            **copied,
            "pla_stl": str(pla_stl),
            "conductive_pla_stl": str(cond_stl),
            "direct_3mf": str(direct_3mf),
            "bambu_3mf": str(bambu_3mf) if bambu_result.get("ok") else None,
        },
        "materials": PRINT_MATERIALS,
        "bambu_repack": bambu_result,
        "validation": {
            "direct_3mf": validate_3mf(direct_3mf),
            "bambu_3mf": validate_3mf(bambu_3mf) if bambu_result.get("ok") else None,
        },
    }
    manifest_out = export_dir / f"{design}_fabrication_manifest.yaml"
    data_protocol.write_record(manifest_out, package_manifest)
    write_package_readme(export_dir / "README.md", package_manifest)
    return package_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", default=DEFAULT_DESIGN)
    parser.add_argument("--project-stem", default=DEFAULT_PROJECT_STEM)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--hfss-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bambu-cli", default=str(DEFAULT_BAMBU_CLI))
    return parser.parse_args()


def main() -> None:
    manifest = export_package(parse_args())
    print(data_protocol.document(manifest["outputs"]))
    print(data_protocol.document(manifest["validation"]))


if __name__ == "__main__":
    main()
