"""Export printable 3MF/STL packages for MetaSticker 60 GHz resonators."""

from __future__ import annotations

import argparse
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))
bambu_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("bambu_protocol.py"))))

import shutil
from dataclasses import asdict
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent))
    from geometry import Box, PortSheet, ResonatorTag  # type: ignore
    from export_fabrication import (  # type: ignore
        DEFAULT_BAMBU_CLI,
        run_bambu_export,
        serializable_materials,
        write_ascii_stl,
        write_direct_3mf,
    )
else:
    from .geometry import Box, PortSheet, ResonatorTag
    from .export_fabrication import (
        DEFAULT_BAMBU_CLI,
        run_bambu_export,
        serializable_materials,
        write_ascii_stl,
        write_direct_3mf,
    )


SKIN_T = 0.20
CONDUCTOR_T = 0.50
FRAME_W = 0.50
MARGIN = 0.70
PLA_COLOR = (70, 145, 220)
COND_COLOR = (255, 135, 20)


def conductor_box(name: str, cx: float, cy: float, sx: float, sy: float) -> Box:
    return Box(
        name=f"cond_{name}",
        material="pec",
        x=cx - sx / 2,
        y=cy - sy / 2,
        z=SKIN_T,
        dx=sx,
        dy=sy,
        dz=CONDUCTOR_T,
        color=COND_COLOR,
        transparency=0.05,
        solve_inside=False,
    )


def pla_boxes(width: float, height: float) -> list[Box]:
    x0 = -width / 2
    y0 = -height / 2
    inner_w = width - 2 * FRAME_W
    inner_h = height - 2 * FRAME_W
    return [
        Box("pla_skin", "Bambu_PLA", x0, y0, 0.0, width, height, SKIN_T, PLA_COLOR, 0.40),
        Box("pla_frame_bottom", "Bambu_PLA", x0, y0, SKIN_T, width, FRAME_W, CONDUCTOR_T, PLA_COLOR, 0.65),
        Box("pla_frame_top", "Bambu_PLA", x0, y0 + height - FRAME_W, SKIN_T, width, FRAME_W, CONDUCTOR_T, PLA_COLOR, 0.65),
        Box("pla_frame_left", "Bambu_PLA", x0, y0 + FRAME_W, SKIN_T, FRAME_W, inner_h, CONDUCTOR_T, PLA_COLOR, 0.65),
        Box(
            "pla_frame_right",
            "Bambu_PLA",
            x0 + width - FRAME_W,
            y0 + FRAME_W,
            SKIN_T,
            FRAME_W,
            inner_h,
            CONDUCTOR_T,
            PLA_COLOR,
            0.65,
        ),
    ]


def bounds(boxes: list[Box]) -> tuple[float, float, float, float]:
    xs = [b.x for b in boxes] + [b.x + b.dx for b in boxes]
    ys = [b.y for b in boxes] + [b.y + b.dy for b in boxes]
    return min(xs), max(xs), min(ys), max(ys)


def with_support(name: str, note: str, conductor_boxes: list[Box]) -> tuple[ResonatorTag, dict[str, list[Box]]]:
    xmin, xmax, ymin, ymax = bounds(conductor_boxes)
    width = xmax - xmin + 2 * MARGIN
    height = ymax - ymin + 2 * MARGIN
    cx = (xmin + xmax) / 2
    cy = (ymin + ymax) / 2
    shifted = [
        Box(
            box.name,
            box.material,
            box.x - cx,
            box.y - cy,
            box.z,
            box.dx,
            box.dy,
            box.dz,
            box.color,
            box.transparency,
            box.solve_inside,
        )
        for box in conductor_boxes
    ]
    tag = ResonatorTag(
        name=name,
        width=width,
        height=height,
        conductor_boxes=tuple(shifted),
        port=PortSheet("NoPortForFabrication", 0.0, 0.0, SKIN_T, 0.0, 0.0),
        note=note,
    )
    return tag, {"pla": pla_boxes(width, height), "conductive_pla": shifted}


def srr_boxes(s_y: float = 2.30, s_z: float = 1.70, gap: float = 0.45) -> list[Box]:
    w = 0.50
    y0 = -s_y / 2
    y1 = s_y / 2
    z0 = -s_z / 2
    z1 = s_z / 2
    upper_h = max(0.05, s_z / 2 - gap / 2)
    return [
        conductor_box("srr_left", y0 + w / 2, 0.0, w, s_z),
        conductor_box("srr_top", 0.0, z1 - w / 2, s_y, w),
        conductor_box("srr_bottom", 0.0, z0 + w / 2, s_y, w),
        conductor_box("srr_right_top", y1 - w / 2, gap / 2 + upper_h / 2, w, upper_h),
        conductor_box("srr_right_bottom", y1 - w / 2, -gap / 2 - upper_h / 2, w, upper_h),
    ]


def toroid_boxes() -> list[Box]:
    s_y = 2.30
    s_z = 1.65
    w = 0.50
    y_offset = 0.30
    y0 = -s_y / 2
    y1 = s_y / 2
    z0 = -s_z / 2
    z1 = s_z / 2
    inner_h = max(0.10, s_z - 2.6 * w)
    sep = max(w * 1.6, s_y * 0.32)
    return [
        conductor_box("toroid_left", y_offset + y0 + w / 2, 0.0, w, s_z),
        conductor_box("toroid_right", y_offset + y1 - w / 2, 0.0, w, s_z),
        conductor_box("toroid_top", y_offset, z1 - w / 2, s_y, w),
        conductor_box("toroid_bottom", y_offset, z0 + w / 2, s_y, w),
        conductor_box("toroid_inner_left", y_offset - sep / 2, 0.0, w, inner_h),
        conductor_box("toroid_inner_right", y_offset + sep / 2, 0.0, w, inner_h),
        conductor_box("toroid_inner_bar", y_offset, 0.0, sep + w, w),
    ]


def cutwire_pair_boxes() -> list[Box]:
    length = 1.745
    w = 0.50
    sep = 0.80
    return [
        conductor_box("cutwire_pair_left", -sep / 2, 0.0, w, length),
        conductor_box("cutwire_pair_right", sep / 2, 0.0, w, length),
    ]


DESIGNS = {
    "ms_srr_3d_rect_y2265_z170_w050_g050_d050": (
        lambda: srr_boxes(s_y=2.265, s_z=1.70, gap=0.50),
        "Strict 60 GHz SRR: final corrected localized S21/S12 notch, 0.50 mm printable conductive PLA traces and 0.50 mm split.",
        "metasticker_60ghz_3d_srr_strict60_final_ms_srr_3d_rect_y2265_z170_w050_g050_d050.csv",
    ),
    "ms_srr_3d_rect_y230_z170_w050_g045_d050": (
        srr_boxes,
        "SRR target: 59.5 GHz S21 notch, 0.50 mm printable conductive PLA traces.",
        "metasticker_60ghz_3d_fine_final_ms_srr_3d_rect_y230_z170_w050_g045_d050.csv",
    ),
    "ms_toroid_3d_rect_y230_z165_o030_w050_d050": (
        toroid_boxes,
        "Matched toroid: 59.5 GHz S21 notch, 0.30 mm lateral offset from HFSS retune.",
        "metasticker_60ghz_3d_srr_matched_ms_toroid_3d_rect_y230_z165_o030_w050_d050.csv",
    ),
    "ms_cutwire_3d_pair_l1745_s080_w050_d050": (
        cutwire_pair_boxes,
        "Cut-wire pair reference: matches attenuation near 60 GHz but not SRR-localized notch shape.",
        "metasticker_60ghz_3d_cutwire_pair_srr_match_ms_cutwire_3d_pair_l1745_s080_w050_d050.csv",
    ),
}


def export_design(design: str, output_root: Path, hfss_dir: Path, bambu_cli: Path) -> dict[str, object]:
    box_factory, note, csv_name = DESIGNS[design]
    tag, grouped = with_support(design, note, box_factory())
    export_dir = output_root / design
    export_dir.mkdir(parents=True, exist_ok=False)

    pla_stl = export_dir / f"{design}_Bambu_PLA.stl"
    conductive_stl = export_dir / f"{design}_Electrifi_conductive_PLA.stl"
    pla_stat = write_ascii_stl(pla_stl, f"{design}_Bambu_PLA", grouped["pla"])
    conductive_stat = write_ascii_stl(conductive_stl, f"{design}_Electrifi_conductive_PLA", grouped["conductive_pla"])

    direct_3mf = export_dir / f"{design}_materials_direct.3mf"
    face_counts = write_direct_3mf(direct_3mf, tag, grouped)
    bambu_3mf = export_dir / f"{design}_bambu_h2c_multimaterial.3mf"
    bambu_result = run_bambu_export(tag=tag, direct_3mf=direct_3mf, bambu_cli=bambu_cli, output_3mf=bambu_3mf, export_dir=export_dir)

    copied_csv = None
    source_csv = hfss_dir / csv_name
    if source_csv.exists():
        copied_csv = export_dir / f"{design}_simulation.csv"
        shutil.copy2(source_csv, copied_csv)

    manifest = {
        "design": design,
        "note": note,
        "materials": serializable_materials(),
        "print_geometry": {
            "total_size_mm": [tag.width, tag.height, SKIN_T + CONDUCTOR_T],
            "pla_skin_thickness_mm": SKIN_T,
            "conductive_pla_thickness_mm": CONDUCTOR_T,
            "minimum_trace_width_mm": 0.50,
            "coordinate_mapping": "HFSS y/z footprint -> printer X/Y; HFSS depth -> printer Z conductor thickness.",
        },
        "tag": asdict(tag),
        "outputs": {
            "pla_stl": str(pla_stl),
            "conductive_pla_stl": str(conductive_stl),
            "direct_3mf": str(direct_3mf),
            "bambu_3mf": str(bambu_result.get("output_path")) if bambu_result.get("ok") else None,
            "simulation_csv": str(copied_csv) if copied_csv else None,
        },
        "stats": {
            "pla_stl": pla_stat,
            "conductive_pla_stl": conductive_stat,
            "direct_3mf_face_counts": face_counts,
        },
        "bambu_export": bambu_result,
    }
    manifest_path = export_dir / f"{design}_fabrication_manifest.yaml"
    data_protocol.write_record(manifest_path, manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", action="append", choices=sorted(DESIGNS), help="Design to export. Repeatable.")
    parser.add_argument("--all", action="store_true", help="Export all known MetaSticker fabrication designs.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hfss-dir", required=True)
    parser.add_argument("--bambu-cli", default=str(DEFAULT_BAMBU_CLI))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    designs = sorted(DESIGNS) if args.all or not args.design else args.design
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifests = [export_design(design, output_root, Path(args.hfss_dir), Path(args.bambu_cli)) for design in designs]
    print(data_protocol.document([manifest["outputs"] for manifest in manifests]))


if __name__ == "__main__":
    main()
