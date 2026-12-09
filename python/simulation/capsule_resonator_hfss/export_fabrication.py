"""Export printable 3MF/STL fabrication packages for capsule resonator tags.

The exporter uses the same parametric geometry as the HFSS generator.  It
exports only the printable tag layers: Bambu PLA support/skin and conductive
PLA resonator conductors.  Capsule fill/shell and air regions are simulation
fixtures and are intentionally excluded.
"""

from __future__ import annotations

import argparse
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))
bambu_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("bambu_protocol.py"))))

import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Iterable
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent))
    from geometry import TAGS, Box, ResonatorTag, pla_boxes  # type: ignore
else:
    from .geometry import TAGS, Box, ResonatorTag, pla_boxes


DEFAULT_BAMBU_CLI = Path(r"C:\Program Files\Bambu Studio\bambu-studio.exe")

BED_CENTER_XY_MM = 128.0

PRINT_MATERIALS = {
    "pla": {
        "hfss_materials": {"Bambu_PLA"},
        "name": "Bambu PLA Basic",
        "role": "dielectric support/skin",
        "display_color": "#4691DCFF",
        "extruder": "1",
        "epsr_60ghz": 2.57,
        "loss_tangent_60ghz": 0.015,
    },
    "conductive_pla": {
        "hfss_materials": {"pec"},
        "name": "Electrifi Conductive PLA",
        "role": "conductive resonator, modeled as PEC in HFSS",
        "display_color": "#1D1D1DFF",
        "extruder": "2",
        "hfss_model": "PEC",
    },
}


def serializable_materials() -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for key, material in PRINT_MATERIALS.items():
        result[key] = {
            item_key: sorted(item_value) if isinstance(item_value, set) else item_value
            for item_key, item_value in material.items()
        }
    return result


def fmt(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def box_bounds(box: Box, offset_xy: float = BED_CENTER_XY_MM) -> tuple[float, float, float, float, float, float]:
    return (
        box.x + offset_xy,
        box.y + offset_xy,
        box.z,
        box.x + box.dx + offset_xy,
        box.y + box.dy + offset_xy,
        box.z + box.dz,
    )


def box_triangles(box: Box, offset_xy: float = BED_CENTER_XY_MM) -> list[tuple[tuple[float, float, float], ...]]:
    x0, y0, z0, x1, y1, z1 = box_bounds(box, offset_xy)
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
    return [
        (v["000"], v["110"], v["100"]),
        (v["000"], v["010"], v["110"]),
        (v["001"], v["101"], v["111"]),
        (v["001"], v["111"], v["011"]),
        (v["000"], v["100"], v["101"]),
        (v["000"], v["101"], v["001"]),
        (v["010"], v["011"], v["111"]),
        (v["010"], v["111"], v["110"]),
        (v["000"], v["001"], v["011"]),
        (v["000"], v["011"], v["010"]),
        (v["100"], v["110"], v["111"]),
        (v["100"], v["111"], v["101"]),
    ]


def normal(triangle: tuple[tuple[float, float, float], ...]) -> tuple[float, float, float]:
    a, b, c = triangle
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    length = (nx * nx + ny * ny + nz * nz) ** 0.5
    if length <= 0:
        return (0.0, 0.0, 0.0)
    return (nx / length, ny / length, nz / length)


def printable_boxes(tag: ResonatorTag) -> dict[str, list[Box]]:
    grouped = {"pla": [], "conductive_pla": []}
    for box in [*pla_boxes(tag), *tag.conductor_boxes]:
        matched = False
        for key, material in PRINT_MATERIALS.items():
            if box.material in material["hfss_materials"]:
                grouped[key].append(box)
                matched = True
                break
        if not matched:
            raise ValueError(f"No print material mapping for HFSS material {box.material!r}")
    return grouped


def write_ascii_stl(path: Path, solid_name: str, boxes: Iterable[Box]) -> dict[str, int]:
    triangles: list[tuple[tuple[float, float, float], ...]] = []
    for box in boxes:
        triangles.extend(box_triangles(box))
    with path.open("x", encoding="ascii", newline="\n") as fh:
        fh.write(f"solid {solid_name}\n")
        for tri in triangles:
            n = normal(tri)
            fh.write(f"  facet normal {fmt(n[0])} {fmt(n[1])} {fmt(n[2])}\n")
            fh.write("    outer loop\n")
            for vertex in tri:
                fh.write(f"      vertex {fmt(vertex[0])} {fmt(vertex[1])} {fmt(vertex[2])}\n")
            fh.write("    endloop\n")
            fh.write("  endfacet\n")
        fh.write(f"endsolid {solid_name}\n")
    return {"triangles": len(triangles)}


def mesh_xml(boxes: Iterable[Box]) -> tuple[str, int]:
    vertices: list[tuple[float, float, float]] = []
    vertex_indices: dict[tuple[float, float, float], int] = {}
    triangles: list[tuple[int, int, int]] = []

    def vertex_index(vertex: tuple[float, float, float]) -> int:
        key = (round(vertex[0], 6), round(vertex[1], 6), round(vertex[2], 6))
        if key not in vertex_indices:
            vertex_indices[key] = len(vertices)
            vertices.append(vertex)
        return vertex_indices[key]

    for box in boxes:
        for tri in box_triangles(box):
            triangles.append(tuple(vertex_index(vertex) for vertex in tri))

    vertex_xml = "\n".join(
        f'      <vertex x="{fmt(x)}" y="{fmt(y)}" z="{fmt(z)}" />'
        for x, y, z in vertices
    )
    triangle_xml = "\n".join(
        f'      <triangle v1="{a}" v2="{b}" v3="{c}" />'
        for a, b, c in triangles
    )
    return (
        "    <mesh>\n"
        "     <vertices>\n"
        f"{vertex_xml}\n"
        "     </vertices>\n"
        "     <triangles>\n"
        f"{triangle_xml}\n"
        "     </triangles>\n"
        "    </mesh>",
        len(triangles),
    )


def write_direct_3mf(path: Path, tag: ResonatorTag, grouped: dict[str, list[Box]]) -> dict[str, int]:
    object_ids = {"pla": 2, "conductive_pla": 3}
    object_blocks: list[str] = []
    face_counts: dict[str, int] = {}
    for pindex, key in enumerate(("pla", "conductive_pla")):
        material = PRINT_MATERIALS[key]
        mesh, face_count = mesh_xml(grouped[key])
        face_counts[key] = face_count
        object_blocks.append(
            f'  <object id="{object_ids[key]}" type="model" pid="1" pindex="{pindex}" name="{escape(str(material["name"]))}">\n'
            f"   <metadata name=\"material_role\">{escape(str(material['role']))}</metadata>\n"
            f"{mesh}\n"
            "  </object>"
        )

    material_xml = "\n".join(
        f'    <base name="{escape(str(PRINT_MATERIALS[key]["name"]))}" displaycolor="{PRINT_MATERIALS[key]["display_color"]}" />'
        for key in ("pla", "conductive_pla")
    )
    build_xml = "\n".join(f'  <item objectid="{object_ids[key]}" />' for key in ("pla", "conductive_pla"))
    model_xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US"
 xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
 xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
 xmlns:BambuStudio="http://schemas.bambulab.com/package/2021">
 <metadata name="Application">MetaClaw fabrication exporter</metadata>
 <metadata name="BambuStudio:3mfVersion">1</metadata>
 <metadata name="Title">{escape(tag.name)}</metadata>
 <metadata name="Designer">MetaClaw</metadata>
 <metadata name="Description">60 GHz finger-open capsule material sensing resonator</metadata>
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
    <metadata key="name" value="{escape(tag.name)}_Bambu_PLA"/>
    <metadata key="extruder" value="1"/>
    <metadata key="material" value="Bambu PLA Basic; epsr=2.57; tan_delta=0.015 at 60GHz"/>
    <part id="1" subtype="normal_part">
      <metadata key="name" value="{escape(tag.name)}_Bambu_PLA"/>
      <metadata key="extruder" value="1"/>
      <metadata key="material" value="Bambu PLA Basic; epsr=2.57; tan_delta=0.015 at 60GHz"/>
      <mesh_stat face_count="{face_counts["pla"]}" edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/>
    </part>
  </object>
  <object id="3">
    <metadata key="name" value="{escape(tag.name)}_Electrifi_conductive_PLA"/>
    <metadata key="extruder" value="2"/>
    <metadata key="material" value="Electrifi Conductive PLA; HFSS model=PEC"/>
    <part id="2" subtype="normal_part">
      <metadata key="name" value="{escape(tag.name)}_Electrifi_conductive_PLA"/>
      <metadata key="extruder" value="2"/>
      <metadata key="material" value="Electrifi Conductive PLA; HFSS model=PEC"/>
      <mesh_stat face_count="{face_counts["conductive_pla"]}" edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/>
    </part>
  </object>
</config>
'''

    project_settings = {
        "printer_model": "Bambu Lab H2C",
        "printer_variant": "0.4 nozzle",
        "nozzle_diameter": ["0.4", "0.4"],
        "layer_height": "0.12",
        "bottom_shell_layers": "5",
        "top_shell_layers": "5",
        "sparse_infill_density": "100%",
        "sparse_infill_pattern": "rectilinear",
        "wall_loops": "4",
        "support_enable": "0",
        "filament_settings_id": ["Bambu PLA Basic @BBL H2C", "Electrifi Conductive PLA @custom"],
        "filament_type": ["PLA", "PLA"],
        "filament_colour": ["#4691DC", "#1D1D1D"],
        "metaclaw_design": tag.name,
    }
    plate_json = {
        "version": 2,
        "bed_type": "supertack_plate",
        "nozzle_diameter": 0.4,
        "first_extruder": 0,
        "filament_ids": ["Bambu PLA Basic", "Electrifi Conductive PLA"],
        "filament_colors": ["#4691DC", "#1D1D1D"],
        "bbox_all": tag_bbox(grouped),
        "bbox_objects": [
            {"id": 2, "name": f"{tag.name}_Bambu_PLA", "bbox": tag_bbox({"pla": grouped["pla"]}), "layer_height": 0.12},
            {
                "id": 3,
                "name": f"{tag.name}_Electrifi_conductive_PLA",
                "bbox": tag_bbox({"conductive_pla": grouped["conductive_pla"]}),
                "layer_height": 0.12,
            },
        ],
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
    slice_info = '''<?xml version="1.0" encoding="UTF-8"?>
<config>
  <header>
    <header_item key="X-BBL-Client-Type" value="slicer"/>
    <header_item key="X-BBL-Client-Version" value="MetaClaw"/>
  </header>
</config>
'''

    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", model_xml)
        zf.writestr("Metadata/model_settings.config", model_settings)
        zf.writestr("Metadata/project_settings.config", bambu_protocol.dumps(project_settings))
        zf.writestr("Metadata/plate_1.json", bambu_protocol.dumps(plate_json))
        zf.writestr("Metadata/slice_info.config", slice_info)
        zf.writestr("Metadata/filament_sequence.json", bambu_protocol.dumps({"plate_1": {"sequence": []}}))
    return face_counts


def tag_bbox(grouped: dict[str, list[Box]]) -> list[float]:
    boxes = [box for boxes in grouped.values() for box in boxes]
    if not boxes:
        return [0, 0, 0, 0]
    mins_x = [box_bounds(box)[0] for box in boxes]
    mins_y = [box_bounds(box)[1] for box in boxes]
    maxs_x = [box_bounds(box)[3] for box in boxes]
    maxs_y = [box_bounds(box)[4] for box in boxes]
    return [round(min(mins_x), 6), round(min(mins_y), 6), round(max(maxs_x), 6), round(max(maxs_y), 6)]


def write_custom_conductive_filament(
    path: Path,
    base_filament_path: Path,
    *,
    inherits: str,
    printer_name: str,
    profile_key: str,
) -> Path:
    data = bambu_protocol.loads(base_filament_path.read_text(encoding="utf-8"))
    data.update(
        {
            "name": f"Electrifi Conductive PLA @custom {profile_key.upper()} 0.4 nozzle",
            "inherits": inherits,
            "from": "User",
            "setting_id": f"META_ELECTRIFI_CONDUCTIVE_PLA_{profile_key.upper()}_04",
            "filament_id": "META_ELECTRIFI_PLA",
            "filament_vendor": ["Electrifi"],
            "filament_colour": ["#1D1D1D"],
            "filament_type": ["PLA"],
            "filament_max_volumetric_speed": ["6", "6"],
            "nozzle_temperature": ["220", "220"],
            "nozzle_temperature_initial_layer": ["220", "220"],
            "compatible_printers": [printer_name],
            "description": "Custom conductive PLA placeholder for Electrifi. RF model in HFSS: PEC.",
        }
    )
    bambu_protocol.write_profile(path, data)
    return path


def write_cli_machine_patch(path: Path, source_path: Path) -> Path:
    data = bambu_protocol.loads(source_path.read_text(encoding="utf-8"))
    if "nozzle_volume_type" not in data:
        candidate_lengths = [
            len(data.get("nozzle_volume", [])),
            len(data.get("nozzle_diameter", [])),
            len(data.get("printer_extruder_variant", [])),
            2,
        ]
        data["nozzle_volume_type"] = ["Standard"] * max(candidate_lengths)
    bambu_protocol.write_profile(path, data)
    return path


def set_bambu_metadata(parent: ET.Element, key: str, value: str) -> None:
    for child in parent.findall("metadata"):
        if child.get("key") == key:
            child.set("value", value)
            return
    ET.SubElement(parent, "metadata", {"key": key, "value": value})


def patch_bambu_project(path: Path, tag: ResonatorTag) -> Path:
    material_map = {
        "pla": serializable_materials()["pla"],
        "conductive_pla": serializable_materials()["conductive_pla"],
    }
    replacements: dict[str, bytes] = {}

    with zipfile.ZipFile(path, "r") as src:
        names = src.namelist()
        if "Metadata/model_settings.config" in names:
            root = ET.fromstring(src.read("Metadata/model_settings.config"))
            objects = root.findall("object")
            for index, obj in enumerate(objects):
                object_name = ""
                for meta in obj.findall("metadata"):
                    if meta.get("key") == "name":
                        object_name = meta.get("value", "")
                is_conductive = index == 1 or "conductive" in object_name.lower() or "electrifi" in object_name.lower()
                extruder = "2" if is_conductive else "1"
                material = (
                    "Electrifi Conductive PLA; HFSS model=PEC"
                    if is_conductive
                    else "Bambu PLA Basic; epsr=2.57; tan_delta=0.015 at 60GHz"
                )
                name = f"{tag.name}_Electrifi_conductive_PLA" if is_conductive else f"{tag.name}_Bambu_PLA"
                set_bambu_metadata(obj, "name", name)
                set_bambu_metadata(obj, "extruder", extruder)
                set_bambu_metadata(obj, "material", material)
                for part in obj.findall("part"):
                    set_bambu_metadata(part, "name", name)
                    set_bambu_metadata(part, "extruder", extruder)
                    set_bambu_metadata(part, "material", material)
            ET.indent(root, space="  ")
            replacements["Metadata/model_settings.config"] = ET.tostring(root, encoding="utf-8", xml_declaration=True)

        if "Metadata/project_settings.config" in names:
            settings = bambu_protocol.loads(src.read("Metadata/project_settings.config").decode("utf-8"))
            settings.update(
                {
                    "filament_colour": ["#4691DC", "#1D1D1D"],
                    "filament_settings_id": ["Bambu PLA Basic @BBL H2C", "Electrifi Conductive PLA @custom"],
                    "filament_type": ["PLA", "PLA"],
                    "filament_vendor": ["Bambu Lab", "Electrifi"],
                    "filament_max_volumetric_speed": ["21", "6"],
                    "nozzle_temperature": ["220", "220"],
                    "nozzle_temperature_initial_layer": ["220", "220"],
                    "printer_model": "Bambu Lab H2C",
                    "printer_variant": "0.4",
                    "nozzle_diameter": ["0.4"],
                    "layer_height": "0.12",
                    "sparse_infill_density": "100%",
                    "support_enable": "0",
                    "metaclaw_design": tag.name,
                }
            )
            replacements["Metadata/project_settings.config"] = bambu_protocol.dumps(settings).encode("utf-8")

        if "Metadata/plate_1.json" in names:
            plate = bambu_protocol.loads(src.read("Metadata/plate_1.json").decode("utf-8"))
            plate["filament_ids"] = ["Bambu PLA Basic", "Electrifi Conductive PLA"]
            plate["filament_colors"] = ["#4691DC", "#1D1D1D"]
            replacements["Metadata/plate_1.json"] = bambu_protocol.dumps(plate).encode("utf-8")

        replacements["Metadata/metaclaw_materials.yaml"] = data_protocol.document({
                "design": tag.name,
                "extruder_1": material_map["pla"],
                "extruder_2": material_map["conductive_pla"],
                "note": "Bambu project metadata patched by MetaClaw after Bambu Studio CLI export.",
            }).encode("utf-8")

    return data_protocol.patch_owned_archive(path, replacements)


def run_bambu_export(
    *,
    tag: ResonatorTag,
    direct_3mf: Path,
    bambu_cli: Path,
    output_3mf: Path,
    export_dir: Path,
) -> dict[str, object]:
    if not bambu_cli.exists():
        return {"ran": False, "ok": False, "reason": f"Bambu Studio CLI not found at {bambu_cli}"}

    repack_output = output_3mf.with_name(output_3mf.name.replace("_bambu_h2c_", "_bambu_studio_"))
    data_protocol.require_new([repack_output])
    cmd = [str(bambu_cli), "--export-3mf", str(repack_output), str(direct_3mf)]
    proc = subprocess.run(cmd, cwd=str(export_dir), text=True, capture_output=True, timeout=120)
    ok = repack_output.exists() and repack_output.stat().st_size > 0 and proc.returncode == 0
    attempt = {
        "profile": "direct_3mf_repack",
        "output_path": str(repack_output),
        "ok": ok,
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-4000:],
        "cmd": cmd,
    }
    if ok:
        repack_output = patch_bambu_project(repack_output, tag)
        attempt["output_path"] = str(repack_output)
        return {"ran": True, "ok": True, "profile": "direct_3mf_repack", "output_path": str(repack_output), "attempts": [attempt]}
    return {"ran": True, "ok": False, "attempts": [attempt]}


def copy_simulation_csv(tag_name: str, hfss_dir: Path, export_dir: Path) -> Path | None:
    source = hfss_dir / f"{tag_name}_sparameters.csv"
    if not source.exists():
        return None
    target = export_dir / f"{tag_name}_simulation.csv"
    data_protocol.require_new([target])
    shutil.copy2(source, target)
    return target


def export_tag(args: argparse.Namespace) -> dict[str, object]:
    tag = TAGS[args.tag]
    output_root = Path(args.output_dir).resolve()
    export_dir = output_root / tag.name
    export_dir.mkdir(parents=True, exist_ok=False)

    grouped = printable_boxes(tag)
    pla_stl = export_dir / f"{tag.name}_Bambu_PLA.stl"
    conductive_stl = export_dir / f"{tag.name}_Electrifi_conductive_PLA.stl"
    pla_stat = write_ascii_stl(pla_stl, f"{tag.name}_Bambu_PLA", grouped["pla"])
    conductive_stat = write_ascii_stl(conductive_stl, f"{tag.name}_Electrifi_conductive_PLA", grouped["conductive_pla"])

    direct_3mf = export_dir / f"{tag.name}_materials_direct.3mf"
    face_counts = write_direct_3mf(direct_3mf, tag, grouped)

    bambu_3mf = export_dir / f"{tag.name}_bambu_h2c_multimaterial.3mf"
    bambu_result = run_bambu_export(
        tag=tag,
        direct_3mf=direct_3mf,
        bambu_cli=Path(args.bambu_cli),
        output_3mf=bambu_3mf,
        export_dir=export_dir,
    )
    bambu_output = Path(str(bambu_result.get("output_path", ""))) if bambu_result.get("ok") else None

    csv_path = copy_simulation_csv(tag.name, Path(args.hfss_dir), export_dir)
    manifest = {
        "tag": {
            "name": tag.name,
            "width_mm": tag.width,
            "height_mm": tag.height,
            "note": tag.note,
        },
        "generated_at_unix": int(time.time()),
        "source_geometry": "MetaClaw python/simulation/capsule_resonator_hfss/geometry.py",
        "print_stack_mm": [
            {"name": "Bambu PLA capsule-side skin", "z_min": 0.0, "z_max": 0.2},
            {"name": "Bambu PLA support frame", "z_min": 0.2, "z_max": 2.0},
            {"name": "Electrifi conductive PLA resonator", "z_min": 0.2, "z_max": 2.0},
        ],
        "materials": serializable_materials(),
        "geometry_boxes": {
            "pla": [asdict(box) for box in grouped["pla"]],
            "conductive_pla": [asdict(box) for box in grouped["conductive_pla"]],
        },
        "outputs": {
            "simulation_csv": str(csv_path) if csv_path else None,
            "pla_stl": str(pla_stl),
            "conductive_pla_stl": str(conductive_stl),
            "direct_3mf": str(direct_3mf),
            "bambu_3mf": str(bambu_output) if bambu_output and bambu_output.exists() else None,
        },
        "stats": {
            "pla_stl": pla_stat,
            "conductive_pla_stl": conductive_stat,
            "direct_3mf_face_counts": face_counts,
        },
        "bambu_export": bambu_result,
    }
    manifest_path = export_dir / f"{tag.name}_fabrication_manifest.yaml"
    data_protocol.write_record(manifest_path, manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, choices=sorted(TAGS))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hfss-dir", required=True)
    parser.add_argument("--bambu-cli", default=str(DEFAULT_BAMBU_CLI))
    return parser.parse_args()


def main() -> None:
    manifest = export_tag(parse_args())
    print(data_protocol.document(manifest["outputs"]))


if __name__ == "__main__":
    main()
