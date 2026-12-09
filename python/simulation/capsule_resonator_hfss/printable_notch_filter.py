"""Build and solve printable two-port 60 GHz notch filters with clean sidebands.

The earlier one-port resonator tags can look like broadband attenuation because
the resonator itself is used as the driven load.  These models instead use a
through waveguide and one or more weakly side-coupled cavities.  Off resonance,
S21 should recover toward 0 dB; near the side-cavity resonance, S21 should form
one localized notch near 60 GHz.

All dimensions are millimeters.  The default wall and coupling aperture are
kept at or above 0.50 mm for X1C/H2C-style 0.4 mm nozzle printing.
"""

from __future__ import annotations

import argparse
import csv
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))

import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import pythonnet  # noqa: F401
    from ansys.aedt.core.generic.settings import settings as pyaedt_settings

    pyaedt_settings.use_grpc_api = False
except Exception:
    pass

try:
    from ansys.aedt.core import Hfss
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"PyAEDT import failed. Activate metaclawsim first. Details: {exc}") from exc

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

from sharp_3d_resonators import (  # noqa: E402
    Box,
    create_box,
    create_reports,
    create_setup_and_sweep,
    extract_sparameter,
    log,
    mm,
    seed_materials,
    set_units,
)





@dataclass(frozen=True)
class MultiSideSpec:
    name: str
    guide_width: float
    guide_height: float
    guide_length: float
    wall_thickness: float
    cavity_x: float
    cavity_depth: float
    coupling_x: float
    cavity_centers_x: tuple[float, ...]
    coupling_z: float | None = None
    note: str = ""

    @property
    def outer_width(self) -> float:
        return self.guide_width + self.wall_thickness + self.cavity_depth + 2 * self.wall_thickness

    @property
    def outer_height(self) -> float:
        return self.guide_height + 2 * self.wall_thickness


def air_boxes(spec: MultiSideSpec) -> list[Box]:
    a = spec.guide_width
    b = spec.guide_height
    wt = spec.wall_thickness
    L = spec.guide_length
    slot_z = min(spec.coupling_z if spec.coupling_z is not None else b, b)
    slot_z0 = (b - slot_z) / 2
    boxes = [Box("air_main_guide", "air", -L / 2, -a / 2, 0.0, L, a, b, (180, 220, 255), 0.88)]
    for idx, cx in enumerate(spec.cavity_centers_x, start=1):
        ap = min(spec.coupling_x, spec.cavity_x)
        boxes.append(Box(f"air_coupling_window_{idx}", "air", cx - ap / 2, a / 2, slot_z0, ap, wt, slot_z, (180, 220, 255), 0.88))
        boxes.append(
            Box(
                f"air_side_cavity_{idx}",
                "air",
                cx - spec.cavity_x / 2,
                a / 2 + wt,
                0.0,
                spec.cavity_x,
                spec.cavity_depth,
                b,
                (180, 220, 255),
                0.88,
            )
        )
    return boxes


def main_right_wall_segments(spec: MultiSideSpec) -> list[Box]:
    a = spec.guide_width
    b = spec.guide_height
    wt = spec.wall_thickness
    x_left = -spec.guide_length / 2
    x_right = spec.guide_length / 2
    slot_z = min(spec.coupling_z if spec.coupling_z is not None else b, b)
    slot_z0 = (b - slot_z) / 2
    windows = sorted(
        (cx - spec.coupling_x / 2, cx + spec.coupling_x / 2)
        for cx in spec.cavity_centers_x
    )
    segments: list[Box] = []
    cursor = x_left
    for idx, (win_l, win_r) in enumerate(windows, start=1):
        seg_l = cursor
        seg_r = max(seg_l, min(win_l, x_right))
        if seg_r - seg_l > 1e-6:
            segments.append(Box(f"cond_main_right_wall_{idx}_left", "pec", seg_l, a / 2, 0.0, seg_r - seg_l, wt, b, solve_inside=False))
        clipped_l = max(win_l, x_left)
        clipped_r = min(win_r, x_right)
        if clipped_r - clipped_l > 1e-6 and slot_z < b - 1e-6:
            if slot_z0 > 1e-6:
                segments.append(Box(f"cond_main_right_wall_{idx}_slot_lower", "pec", clipped_l, a / 2, 0.0, clipped_r - clipped_l, wt, slot_z0, solve_inside=False))
            upper_z = slot_z0 + slot_z
            if b - upper_z > 1e-6:
                segments.append(Box(f"cond_main_right_wall_{idx}_slot_upper", "pec", clipped_l, a / 2, upper_z, clipped_r - clipped_l, wt, b - upper_z, solve_inside=False))
        cursor = max(cursor, win_r)
    if x_right - cursor > 1e-6:
        segments.append(Box("cond_main_right_wall_end", "pec", cursor, a / 2, 0.0, x_right - cursor, wt, b, solve_inside=False))
    return segments


def wall_boxes(spec: MultiSideSpec) -> list[Box]:
    a = spec.guide_width
    b = spec.guide_height
    wt = spec.wall_thickness
    L = spec.guide_length
    x0 = -L / 2
    boxes = [
        Box("cond_main_top", "pec", x0, -a / 2 - wt, b, L, a + 2 * wt, wt, solve_inside=False),
        Box("cond_main_bottom", "pec", x0, -a / 2 - wt, -wt, L, a + 2 * wt, wt, solve_inside=False),
        Box("cond_main_left_wall", "pec", x0, -a / 2 - wt, 0.0, L, wt, b, solve_inside=False),
    ]
    boxes.extend(main_right_wall_segments(spec))
    side_y0 = a / 2 + wt
    side_y1 = side_y0 + spec.cavity_depth
    for idx, cx in enumerate(spec.cavity_centers_x, start=1):
        cav_l = cx - spec.cavity_x / 2
        cav_r = cx + spec.cavity_x / 2
        boxes.extend(
            [
                Box(f"cond_side_{idx}_top", "pec", cav_l - wt, side_y0, b, spec.cavity_x + 2 * wt, spec.cavity_depth + wt, wt, solve_inside=False),
                Box(f"cond_side_{idx}_bottom", "pec", cav_l - wt, side_y0, -wt, spec.cavity_x + 2 * wt, spec.cavity_depth + wt, wt, solve_inside=False),
                Box(f"cond_side_{idx}_far_wall", "pec", cav_l - wt, side_y1, 0.0, spec.cavity_x + 2 * wt, wt, b, solve_inside=False),
                Box(f"cond_side_{idx}_left_end", "pec", cav_l - wt, side_y0, 0.0, wt, spec.cavity_depth, b, solve_inside=False),
                Box(f"cond_side_{idx}_right_end", "pec", cav_r, side_y0, 0.0, wt, spec.cavity_depth, b, solve_inside=False),
            ]
        )
    return boxes


def assign_ports(hfss: Hfss, spec: MultiSideSpec) -> None:
    port1_face = hfss.modeler.get_faceid_from_position(
        [-spec.guide_length / 2, 0.0, spec.guide_height / 2],
        assignment="air_main_guide",
        units="mm",
    )
    port2_face = hfss.modeler.get_faceid_from_position(
        [spec.guide_length / 2, 0.0, spec.guide_height / 2],
        assignment="air_main_guide",
        units="mm",
    )
    if not port1_face or not port2_face:
        raise RuntimeError(f"Could not resolve wave port faces for {spec.name}: {port1_face}, {port2_face}")
    for name, face in (("Port1", port1_face), ("Port2", port2_face)):
        hfss.wave_port(
            assignment=face,
            create_port_sheet=False,
            modes=1,
            impedance=50,
            name=name,
            renormalize=True,
            characteristic_impedance="Zpi",
        )


def build_design(hfss: Hfss, spec: MultiSideSpec, fill_epsr: float, fill_tand: float, fine: bool) -> None:
    set_units(hfss)
    hfss.solution_type = "Modal"
    seed_materials(hfss, fill_epsr, fill_tand)
    hfss["guide_width"] = mm(spec.guide_width)
    hfss["guide_height"] = mm(spec.guide_height)
    hfss["side_cavity_x"] = mm(spec.cavity_x)
    hfss["side_cavity_depth"] = mm(spec.cavity_depth)
    hfss["coupling_x"] = mm(spec.coupling_x)
    for box in air_boxes(spec):
        create_box(hfss, box)
    for box in wall_boxes(spec):
        create_box(hfss, box)
    assign_ports(hfss, spec)
    create_setup_and_sweep(hfss, fine=fine)
    create_reports(hfss)


def cleanup_project(path: Path) -> None:
    data_protocol.prepare_project(path)


def score_clean_notch(freqs: list[float], s21_db: list[float], s11_db: list[float]) -> dict[str, Any]:
    target = 60.0
    window = [i for i, f in enumerate(freqs) if abs(f - target) <= 0.75] or list(range(len(freqs)))
    notch_idx = min(window, key=lambda i: s21_db[i])
    sideband = [i for i, f in enumerate(freqs) if abs(f - target) >= 2.0]
    left = [i for i, f in enumerate(freqs) if 55.0 <= f <= 58.0]
    right = [i for i, f in enumerate(freqs) if 62.0 <= f <= 70.0]
    at60 = min(range(len(freqs)), key=lambda i: abs(freqs[i] - target))

    def value_at(freq: float) -> float:
        return s21_db[min(range(len(freqs)), key=lambda i: abs(freqs[i] - freq))]

    threshold = s21_db[notch_idx] + 3.0
    lo = notch_idx
    while lo > 0 and s21_db[lo - 1] <= threshold:
        lo -= 1
    hi = notch_idx
    while hi < len(freqs) - 1 and s21_db[hi + 1] <= threshold:
        hi += 1
    bw = freqs[hi] - freqs[lo] if hi > lo else None
    side_max = max((s21_db[i] for i in sideband), default=max(s21_db))
    left_max = max((s21_db[i] for i in left), default=side_max)
    right_max = max((s21_db[i] for i in right), default=side_max)
    side_median = sorted(s21_db[i] for i in sideband)[len(sideband) // 2] if sideband else side_max
    return {
        "s21_db_at_60": s21_db[at60],
        "s11_db_at_60": s11_db[at60],
        "notch_freq_ghz": freqs[notch_idx],
        "notch_s21_db": s21_db[notch_idx],
        "sideband_max_s21_db": side_max,
        "left_sideband_max_s21_db": left_max,
        "right_sideband_max_s21_db": right_max,
        "sideband_median_s21_db": side_median,
        "notch_depth_vs_sideband_max_db": side_max - s21_db[notch_idx],
        "notch_3db_bandwidth_ghz": bw,
        "notch_q_from_s21_3db": freqs[notch_idx] / bw if bw and bw > 0 else None,
        "s21_55_db": value_at(55.0),
        "s21_57_db": value_at(57.0),
        "s21_58_db": value_at(58.0),
        "s21_62_db": value_at(62.0),
        "s21_65_db": value_at(65.0),
        "s21_70_db": value_at(70.0),
        "passes_clean_notch": (
            abs(freqs[notch_idx] - 60.0) <= 0.75
            and s21_db[notch_idx] <= -10.0
            and side_max - s21_db[notch_idx] >= 10.0
            and left_max >= -2.0
            and right_max >= -2.0
            and side_median >= -8.0
        ),
    }


def build_project(args: argparse.Namespace, specs: list[MultiSideSpec]) -> Path:
    output = Path(args.output).resolve()
    cleanup_project(output)
    print(f"[build] output: {output}")
    print(f"[build] designs: {', '.join(spec.name for spec in specs)}")
    hfss = Hfss(
        project=str(output),
        design=None,
        solution_type="Modal",
        non_graphical=not args.graphical,
        new_desktop=True,
        close_on_exit=False,
        remove_lock=True,
    )
    try:
        for spec in specs:
            hfss.insert_design(spec.name, solution_type="Modal")
            hfss.set_active_design(spec.name)
            print(f"[build] creating {spec.name}: {spec.note}")
            build_design(hfss, spec, args.fill_epsr, args.fill_tand, args.fine)
        for design_name in list(hfss.design_list):
            if design_name not in {spec.name for spec in specs}:
                try:
                    hfss.delete_design(design_name)
                except Exception:
                    pass
        saved = hfss.save_project(str(output), overwrite=True)
        manifest_path = output.with_name(f"{output.stem}_manifest.yaml")
        manifest = {
            "project": str(output),
            "generated_at_unix": int(time.time()),
            "topology": "printable through waveguide with cascaded weak side-coupled notch cavities",
            "materials": {
                "conductive_PLA": "modeled as PEC",
                "Bambu_PLA": {"epsr": 2.57, "tan_delta": 0.015},
                "minimum_printed_wall_or_aperture_mm": 0.50,
            },
            "sweep_ghz": {"start": 55.0, "stop": 70.0, "step": 0.05 if args.fine else 0.1},
            "designs": [asdict(spec) for spec in specs],
        }
        data_protocol.write_record(manifest_path, manifest)
        print(f"[build] saved AEDT: {output} (saved={saved})")
        print(f"[build] manifest: {manifest_path}")
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=True)
        except Exception:
            pass
    return output


def solve_designs(args: argparse.Namespace, specs: list[MultiSideSpec]) -> list[dict[str, Any]]:
    project = Path(args.output).resolve()
    out_dir = project.parent
    run_log = out_dir / f"{project.stem}_solve.log"
    summary_path = out_dir / f"{project.stem}_solve_summary.yaml"
    data_protocol.require_new([run_log])
    hfss = Hfss(
        project=str(project),
        design=specs[0].name,
        solution_type="Modal",
        non_graphical=True,
        new_desktop=True,
        close_on_exit=False,
        remove_lock=True,
    )
    results: list[dict[str, Any]] = []
    try:
        for spec in specs:
            hfss.set_active_design(spec.name)
            validation = int(hfss.validate_simple(log_file=str(out_dir / f"{spec.name}_validate.log")))
            log(run_log, f"{spec.name}: ValidateDesign returned {validation}")
            if validation != 1:
                raise RuntimeError(f"HFSS ValidateDesign failed for {spec.name}")
            ok = bool(hfss.analyze_setup("Setup60GHz", cores=args.cores, blocking=True))
            log(run_log, f"{spec.name}: analyze_setup returned {ok}")
            if not ok:
                raise RuntimeError(f"HFSS analyze_setup failed for {spec.name}")
            setup_sweep = "Setup60GHz : Sweep55_70GHz"
            freqs, s21_db = extract_sparameter(hfss, "S(Port2,Port1)", setup_sweep)
            _, s11_db = extract_sparameter(hfss, "S(Port1,Port1)", setup_sweep)
            csv_path = out_dir / f"{spec.name}_clean_notch_sparams.csv"
            with csv_path.open("x", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Frequency_GHz", "dB(S(Port2,Port1))", "dB(S(Port1,Port1))"])
                writer.writerows(zip(freqs, s21_db, s11_db))
            metrics = score_clean_notch(freqs, s21_db, s11_db)
            metrics.update({"design": spec.name, "project": str(project), "csv": str(csv_path), "spec": asdict(spec)})
            metrics_path = out_dir / f"{spec.name}_clean_notch_metrics.yaml"
            data_protocol.write_record(metrics_path, metrics)
            print("[result]", data_protocol.document({k: metrics[k] for k in metrics if k not in {"spec"}}))
            results.append(metrics)
        data_protocol.write_progress(summary_path, results)
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=True)
        except Exception as exc:
            log(run_log, f"release_desktop failed: {exc}")
    return results


def plot_results(project: Path, results: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[plot] matplotlib unavailable: {exc}")
        return
    if not results:
        return
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for item in results:
        freqs: list[float] = []
        s21: list[float] = []
        with Path(item["csv"]).open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                freqs.append(float(row["Frequency_GHz"]))
                s21.append(float(row["dB(S(Port2,Port1))"]))
        ax.plot(freqs, s21, label=item["design"])
    ax.axvline(60.0, color="black", lw=0.8, ls=":")
    ax.axhline(-10.0, color="black", lw=0.8, ls="--", alpha=0.35)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("S21 (dB)")
    ax.set_title("Printable 60 GHz notch filters: S21 sideband check")
    ax.set_xlim(55, 70)
    ax.set_ylim(-35, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    png = project.with_name(f"{project.stem}_s21.png")
    data_protocol.save_figure(fig, png, dpi=180)
    print(f"[plot] wrote {png}")


SPEC_LIBRARY: dict[str, MultiSideSpec] = {
    "slot_single_050x050_d335": MultiSideSpec(
        name="slot_single_050x050_d335",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=10.00,
        wall_thickness=0.50,
        cavity_x=3.76,
        cavity_depth=3.35,
        coupling_x=0.50,
        coupling_z=0.50,
        cavity_centers_x=(0.0,),
        note="Single side cavity with localized printable 0.50 x 0.50 mm coupling slot.",
    ),
    "slot_single_080x050_d335": MultiSideSpec(
        name="slot_single_080x050_d335",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=10.00,
        wall_thickness=0.50,
        cavity_x=3.76,
        cavity_depth=3.35,
        coupling_x=0.80,
        coupling_z=0.50,
        cavity_centers_x=(0.0,),
        note="Single side cavity with 0.80 x 0.50 mm coupling slot for stronger narrow coupling.",
    ),
    "slot_single_120x050_d335": MultiSideSpec(
        name="slot_single_120x050_d335",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=10.00,
        wall_thickness=0.50,
        cavity_x=3.76,
        cavity_depth=3.35,
        coupling_x=1.20,
        coupling_z=0.50,
        cavity_centers_x=(0.0,),
        note="Single side cavity with 1.20 x 0.50 mm coupling slot.",
    ),
    "slot_single_080x050_d315": MultiSideSpec(
        name="slot_single_080x050_d315",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=10.00,
        wall_thickness=0.50,
        cavity_x=3.76,
        cavity_depth=3.15,
        coupling_x=0.80,
        coupling_z=0.50,
        cavity_centers_x=(0.0,),
        note="Localized slot cavity tuned slightly upward.",
    ),
    "slot_single_080x050_d355": MultiSideSpec(
        name="slot_single_080x050_d355",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=10.00,
        wall_thickness=0.50,
        cavity_x=3.76,
        cavity_depth=3.55,
        coupling_x=0.80,
        coupling_z=0.50,
        cavity_centers_x=(0.0,),
        note="Localized slot cavity tuned slightly downward.",
    ),
    "single_x250_c080": MultiSideSpec(
        name="single_x250_c080",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=10.00,
        wall_thickness=0.50,
        cavity_x=2.50,
        cavity_depth=3.35,
        coupling_x=0.80,
        cavity_centers_x=(0.0,),
        note="Single side cavity, shorter x length, 0.80 mm aperture.",
    ),
    "single_x320_c080": MultiSideSpec(
        name="single_x320_c080",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=10.00,
        wall_thickness=0.50,
        cavity_x=3.20,
        cavity_depth=3.35,
        coupling_x=0.80,
        cavity_centers_x=(0.0,),
        note="Single side cavity, 3.20 mm x length, 0.80 mm aperture.",
    ),
    "single_x440_c080": MultiSideSpec(
        name="single_x440_c080",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=10.00,
        wall_thickness=0.50,
        cavity_x=4.40,
        cavity_depth=3.35,
        coupling_x=0.80,
        cavity_centers_x=(0.0,),
        note="Single side cavity, longer x length, 0.80 mm aperture.",
    ),
    "single_x500_c120": MultiSideSpec(
        name="single_x500_c120",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=11.00,
        wall_thickness=0.50,
        cavity_x=5.00,
        cavity_depth=3.35,
        coupling_x=1.20,
        cavity_centers_x=(0.0,),
        note="Single side cavity, long x length, 1.20 mm aperture.",
    ),
    "single_x500_c200": MultiSideSpec(
        name="single_x500_c200",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=11.00,
        wall_thickness=0.50,
        cavity_x=5.00,
        cavity_depth=3.35,
        coupling_x=2.00,
        cavity_centers_x=(0.0,),
        note="Single side cavity, long x length, 2.00 mm aperture for strong coupling.",
    ),
    "dual_x500_c120": MultiSideSpec(
        name="dual_x500_c120",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=16.00,
        wall_thickness=0.50,
        cavity_x=5.00,
        cavity_depth=3.35,
        coupling_x=1.20,
        cavity_centers_x=(-3.5, 3.5),
        note="Two long side cavities, 1.20 mm aperture each.",
    ),
    "dual_side_050a": MultiSideSpec(
        name="dual_side_050a",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=14.00,
        wall_thickness=0.50,
        cavity_x=3.76,
        cavity_depth=3.35,
        coupling_x=0.50,
        cavity_centers_x=(-3.0, 3.0),
        note="Two weak 0.50 mm side apertures; printable 2.0 mm outer height.",
    ),
    "dual_side_080a": MultiSideSpec(
        name="dual_side_080a",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=14.00,
        wall_thickness=0.50,
        cavity_x=3.76,
        cavity_depth=3.35,
        coupling_x=0.80,
        cavity_centers_x=(-3.0, 3.0),
        note="Two 0.80 mm side apertures for deeper 60 GHz notch.",
    ),
    "dual_side_120a": MultiSideSpec(
        name="dual_side_120a",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=14.00,
        wall_thickness=0.50,
        cavity_x=3.76,
        cavity_depth=3.35,
        coupling_x=1.20,
        cavity_centers_x=(-3.0, 3.0),
        note="Two 1.20 mm side apertures for stronger notch coupling.",
    ),
    "triple_side_050a": MultiSideSpec(
        name="triple_side_050a",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=18.00,
        wall_thickness=0.50,
        cavity_x=3.76,
        cavity_depth=3.35,
        coupling_x=0.50,
        cavity_centers_x=(-5.0, 0.0, 5.0),
        note="Three weak 0.50 mm side apertures; deeper notch while keeping weak coupling.",
    ),
    "triple_side_080a": MultiSideSpec(
        name="triple_side_080a",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=18.00,
        wall_thickness=0.50,
        cavity_x=3.76,
        cavity_depth=3.35,
        coupling_x=0.80,
        cavity_centers_x=(-5.0, 0.0, 5.0),
        note="Three 0.80 mm side apertures; stronger printable clean-notch candidate.",
    ),
    "triple_side_080_short": MultiSideSpec(
        name="triple_side_080_short",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=18.00,
        wall_thickness=0.50,
        cavity_x=3.76,
        cavity_depth=3.15,
        coupling_x=0.80,
        cavity_centers_x=(-5.0, 0.0, 5.0),
        note="Three 0.80 mm side apertures with shorter cavity depth to tune upward.",
    ),
    "triple_side_080_long": MultiSideSpec(
        name="triple_side_080_long",
        guide_width=3.76,
        guide_height=1.00,
        guide_length=18.00,
        wall_thickness=0.50,
        cavity_x=3.76,
        cavity_depth=3.55,
        coupling_x=0.80,
        cavity_centers_x=(-5.0, 0.0, 5.0),
        note="Three 0.80 mm side apertures with longer cavity depth to tune downward.",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--designs", nargs="+", choices=sorted(SPEC_LIBRARY), default=list(SPEC_LIBRARY))
    parser.add_argument("--fill-epsr", type=float, default=3.0)
    parser.add_argument("--fill-tand", type=float, default=0.02)
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--graphical", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--solve-only", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = [SPEC_LIBRARY[name] for name in args.designs]
    project = Path(args.output).resolve()
    if not args.solve_only:
        project = build_project(args, specs)
    if args.build_only:
        return
    results = solve_designs(args, specs)
    if not args.no_plot:
        plot_results(project, results)
    best = sorted(
        results,
        key=lambda item: (
            not item["passes_clean_notch"],
            abs(item["notch_freq_ghz"] - 60.0),
            -item["notch_depth_vs_sideband_max_db"],
            -(item["notch_q_from_s21_3db"] or 0.0),
        ),
    )[0]
    print("[best]", data_protocol.document({k: best[k] for k in best if k != "spec"}))


if __name__ == "__main__":
    main()
