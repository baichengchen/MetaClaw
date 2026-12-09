"""Build and solve side-coupled 3D waveguide cavity notch sensors at 60 GHz.

This topology is a through waveguide with a weakly coupled side cavity.  The
through guide preserves transmission off resonance, while the side cavity
reflects/absorbs energy at its resonance and produces a narrow S21 dip.
"""

from __future__ import annotations

import argparse
import csv
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))

import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import pythonnet  # noqa: F401
    from ansys.aedt.core.generic.settings import settings as pyaedt_settings

    pyaedt_settings.use_grpc_api = bool(os.environ.get("METACLAW_AEDT_GRPC_PORT"))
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
    plot_results,
    score_filter,
    seed_materials,
    set_units,
)





@dataclass(frozen=True)
class SideCavitySpec:
    name: str
    guide_width: float
    guide_height: float
    guide_length: float
    wall_thickness: float
    cavity_x: float
    cavity_depth: float
    coupling_x: float
    bottom_window_x: float = 0.0
    bottom_window_y: float = 0.0
    pla_window_thickness: float = 0.0
    sample_depth: float = 0.0
    note: str = ""

    @property
    def outer_x(self) -> float:
        return self.guide_length

    @property
    def outer_y(self) -> float:
        return self.guide_width + self.wall_thickness + self.cavity_depth + 2 * self.wall_thickness

    @property
    def outer_z(self) -> float:
        return self.guide_height + 2 * self.wall_thickness


def air_boxes(spec: SideCavitySpec) -> list[Box]:
    a = spec.guide_width
    b = spec.guide_height
    wt = spec.wall_thickness
    L = spec.guide_length
    ap = min(spec.coupling_x, spec.cavity_x)
    boxes = [
        Box("air_main_guide", "air", -L / 2, -a / 2, 0.0, L, a, b, (180, 220, 255), 0.88),
    ]
    if spec.cavity_depth > 0.0 and spec.coupling_x > 0.0 and spec.cavity_x > 0.0:
        boxes.extend(
            [
                Box("air_coupling_window", "air", -ap / 2, a / 2, 0.0, ap, wt, b, (180, 220, 255), 0.88),
                Box(
                    "air_side_cavity",
                    "air",
                    -spec.cavity_x / 2,
                    a / 2 + wt,
                    0.0,
                    spec.cavity_x,
                    spec.cavity_depth,
                    b,
                    (180, 220, 255),
                    0.88,
                ),
            ]
        )
    return boxes


def wall_boxes(spec: SideCavitySpec) -> list[Box]:
    a = spec.guide_width
    b = spec.guide_height
    wt = spec.wall_thickness
    L = spec.guide_length
    ap = min(spec.coupling_x, spec.cavity_x)
    x0 = -L / 2
    side_y0 = a / 2 + wt
    side_y1 = side_y0 + spec.cavity_depth
    if spec.cavity_depth <= 0.0 or spec.coupling_x <= 0.0 or spec.cavity_x <= 0.0:
        return [
            Box("cond_main_top", "pec", x0, -a / 2 - wt, b, L, a + 2 * wt, wt, solve_inside=False),
            Box("cond_main_bottom", "pec", x0, -a / 2 - wt, -wt, L, a + 2 * wt, wt, solve_inside=False),
            Box("cond_main_left_wall", "pec", x0, -a / 2 - wt, 0.0, L, wt, b, solve_inside=False),
            Box("cond_main_right_wall", "pec", x0, a / 2, 0.0, L, wt, b, solve_inside=False),
        ]

    boxes = [
        Box("cond_main_top", "pec", x0, -a / 2 - wt, b, L, a + 2 * wt, wt, solve_inside=False),
        Box("cond_main_bottom", "pec", x0, -a / 2 - wt, -wt, L, a + 2 * wt, wt, solve_inside=False),
        Box("cond_main_left_wall", "pec", x0, -a / 2 - wt, 0.0, L, wt, b, solve_inside=False),
        Box("cond_main_right_wall_left", "pec", x0, a / 2, 0.0, L / 2 - ap / 2, wt, b, solve_inside=False),
        Box("cond_main_right_wall_right", "pec", ap / 2, a / 2, 0.0, L / 2 - ap / 2, wt, b, solve_inside=False),
        Box(
            "cond_side_top",
            "pec",
            -spec.cavity_x / 2 - wt,
            side_y0,
            b,
            spec.cavity_x + 2 * wt,
            spec.cavity_depth + wt,
            wt,
            solve_inside=False,
        ),
        Box(
            "cond_side_far_wall",
            "pec",
            -spec.cavity_x / 2 - wt,
            side_y1,
            0.0,
            spec.cavity_x + 2 * wt,
            wt,
            b,
            solve_inside=False,
        ),
        Box(
            "cond_side_left_end",
            "pec",
            -spec.cavity_x / 2 - wt,
            side_y0,
            0.0,
            wt,
            spec.cavity_depth,
            b,
            solve_inside=False,
        ),
        Box(
            "cond_side_right_end",
            "pec",
            spec.cavity_x / 2,
            side_y0,
            0.0,
            wt,
            spec.cavity_depth,
            b,
            solve_inside=False,
        ),
    ]
    boxes.extend(side_bottom_wall_boxes(spec, side_y0, wt))
    boxes.extend(sample_window_boxes(spec))
    return boxes


def side_bottom_wall_boxes(spec: SideCavitySpec, side_y0: float, wt: float) -> list[Box]:
    x_min = -spec.cavity_x / 2 - wt
    x_max = spec.cavity_x / 2 + wt
    y_min = side_y0
    y_max = side_y0 + spec.cavity_depth + wt
    if spec.bottom_window_x <= 0.0 or spec.bottom_window_y <= 0.0:
        return [Box("cond_side_bottom", "pec", x_min, y_min, -wt, x_max - x_min, y_max - y_min, wt, solve_inside=False)]

    wx = min(spec.bottom_window_x, spec.cavity_x * 0.9)
    wy = min(spec.bottom_window_y, spec.cavity_depth * 0.9)
    y_center = spec.guide_width / 2 + spec.wall_thickness + spec.cavity_depth / 2
    win_x0 = -wx / 2
    win_x1 = wx / 2
    win_y0 = y_center - wy / 2
    win_y1 = y_center + wy / 2
    pieces = [
        ("left", x_min, y_min, win_x0 - x_min, y_max - y_min),
        ("right", win_x1, y_min, x_max - win_x1, y_max - y_min),
        ("front", win_x0, y_min, wx, win_y0 - y_min),
        ("back", win_x0, win_y1, wx, y_max - win_y1),
    ]
    boxes = []
    for suffix, x, y, dx, dy in pieces:
        if dx > 1e-6 and dy > 1e-6:
            boxes.append(Box(f"cond_side_bottom_{suffix}", "pec", x, y, -wt, dx, dy, wt, solve_inside=False))
    return boxes


def sample_window_boxes(spec: SideCavitySpec) -> list[Box]:
    if spec.bottom_window_x <= 0.0 or spec.bottom_window_y <= 0.0:
        return []
    wx = min(spec.bottom_window_x, spec.cavity_x * 0.9)
    wy = min(spec.bottom_window_y, spec.cavity_depth * 0.9)
    y_center = spec.guide_width / 2 + spec.wall_thickness + spec.cavity_depth / 2
    boxes: list[Box] = []
    if spec.pla_window_thickness > 0.0:
        boxes.append(
            Box(
                "pla_side_cavity_window",
                "Bambu_PLA",
                -wx / 2,
                y_center - wy / 2,
                -spec.pla_window_thickness,
                wx,
                wy,
                spec.pla_window_thickness,
                (70, 145, 220),
                0.45,
            )
        )
    if spec.sample_depth > 0.0:
        boxes.append(
            Box(
                "capsule_fill_under_side_window",
                "Capsule_Fill",
                -wx / 2,
                y_center - wy / 2,
                -(spec.pla_window_thickness + spec.sample_depth),
                wx,
                wy,
                spec.sample_depth,
                (230, 180, 90),
                0.45,
            )
        )
    return boxes


def assign_ports(hfss: Hfss, spec: SideCavitySpec) -> None:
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
        raise RuntimeError(f"Could not resolve port faces for {spec.name}: {port1_face}, {port2_face}")
    hfss.wave_port(
        assignment=port1_face,
        create_port_sheet=False,
        modes=1,
        impedance=50,
        name="Port1",
        renormalize=True,
        characteristic_impedance="Zpi",
    )
    hfss.wave_port(
        assignment=port2_face,
        create_port_sheet=False,
        modes=1,
        impedance=50,
        name="Port2",
        renormalize=True,
        characteristic_impedance="Zpi",
    )


def build_design(hfss: Hfss, spec: SideCavitySpec, fill_epsr: float, fill_tand: float, fine: bool) -> None:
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


def build_project(args: argparse.Namespace, specs: list[SideCavitySpec]) -> Path:
    output = Path(args.output).resolve()
    cleanup_project(output)
    print(f"[build] output: {output}")
    print(f"[build] designs: {', '.join(spec.name for spec in specs)}")
    grpc_port = int(args.grpc_port or 0)
    if grpc_port:
        try:
            pyaedt_settings.use_grpc_api = True
        except Exception:
            pass
    hfss = Hfss(
        project=str(output),
        design=None,
        solution_type="Modal",
        non_graphical=False if grpc_port else not args.graphical,
        new_desktop=not bool(grpc_port),
        close_on_exit=False,
        remove_lock=True,
        machine="127.0.0.1" if grpc_port else "",
        port=grpc_port,
    )
    try:
        for index, spec in enumerate(specs):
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
            "topology": "through waveguide with weakly side-coupled resonant cavity",
            "materials": {
                "conductive_PLA": "modeled as PEC",
                "Bambu_PLA": {"epsr": 2.57, "tan_delta": 0.015},
                "Capsule_Fill": {"epsr_variable": "$fill_epsr", "tan_delta_variable": "$fill_tand"},
            },
            "sweep_ghz": {"start": 55.0, "stop": 70.0, "step": 0.05 if args.fine else 0.1},
            "designs": [asdict(spec) for spec in specs],
        }
        data_protocol.write_record(manifest_path, manifest)
        print(f"[build] saved AEDT: {output} (saved={saved})")
        print(f"[build] manifest: {manifest_path}")
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=not bool(grpc_port))
        except Exception:
            pass
    return output


def solve_designs(args: argparse.Namespace, specs: list[SideCavitySpec]) -> list[dict[str, Any]]:
    project = Path(args.output).resolve()
    out_dir = project.parent
    run_log = out_dir / f"{project.stem}_solve.log"
    summary_path = out_dir / f"{project.stem}_solve_summary.yaml"
    data_protocol.require_new([run_log])
    log(run_log, f"opening project {project}")
    grpc_port = int(args.grpc_port or 0)
    if grpc_port:
        try:
            pyaedt_settings.use_grpc_api = True
        except Exception:
            pass
    hfss = Hfss(
        project=str(project),
        design=specs[0].name,
        solution_type="Modal",
        non_graphical=False if grpc_port else True,
        new_desktop=not bool(grpc_port),
        close_on_exit=False,
        remove_lock=True,
        machine="127.0.0.1" if grpc_port else "",
        port=grpc_port,
    )
    results: list[dict[str, Any]] = []
    try:
        for spec in specs:
            hfss.set_active_design(spec.name)
            log(run_log, f"validating {spec.name}")
            validation = int(hfss.validate_simple(log_file=str(out_dir / f"{spec.name}_validate.log")))
            log(run_log, f"{spec.name}: ValidateDesign returned {validation}")
            if validation != 1:
                raise RuntimeError(f"HFSS ValidateDesign failed for {spec.name}")
            log(run_log, f"{spec.name}: solving Setup60GHz with {args.cores} cores")
            ok = bool(hfss.analyze_setup("Setup60GHz", cores=args.cores, blocking=True))
            log(run_log, f"{spec.name}: analyze_setup returned {ok}")
            if not ok:
                raise RuntimeError(f"HFSS analyze_setup failed for {spec.name}")
            setup_sweep = "Setup60GHz : Sweep55_70GHz"
            freqs, s21_db = extract_sparameter(hfss, "S(Port2,Port1)", setup_sweep)
            _, s11_db = extract_sparameter(hfss, "S(Port1,Port1)", setup_sweep)
            csv_path = out_dir / f"{spec.name}_sidecoupled_sparams.csv"
            with csv_path.open("x", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Frequency_GHz", "dB(S(Port2,Port1))", "dB(S(Port1,Port1))"])
                writer.writerows(zip(freqs, s21_db, s11_db))
            metrics = score_filter(freqs, s21_db, s11_db, 60.0)
            metrics.update({"design": spec.name, "project": str(project), "csv": str(csv_path), "spec": asdict(spec)})
            metrics_path = out_dir / f"{spec.name}_sidecoupled_metrics.yaml"
            data_protocol.write_record(metrics_path, metrics)
            log(run_log, f"{spec.name}: metrics {data_protocol.document(metrics)}")
            results.append(metrics)
        data_protocol.write_progress(summary_path, results)
        log(run_log, f"summary written to {summary_path}")
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=not bool(grpc_port))
        except Exception as exc:
            log(run_log, f"release_desktop failed: {exc}")
    return results


SPEC_LIBRARY: dict[str, SideCavitySpec] = {
    "through_guide_baseline": SideCavitySpec(
        name="through_guide_baseline",
        guide_width=3.76,
        guide_height=1.20,
        guide_length=8.00,
        wall_thickness=0.40,
        cavity_x=0.0,
        cavity_depth=0.0,
        coupling_x=0.0,
        note="Straight waveguide baseline with no side cavity.",
    ),
    "side_cavity_60a": SideCavitySpec(
        name="side_cavity_60a",
        guide_width=3.76,
        guide_height=1.20,
        guide_length=8.00,
        wall_thickness=0.40,
        cavity_x=3.76,
        cavity_depth=3.35,
        coupling_x=0.40,
        note="Weak 0.40 mm aperture side cavity, TE101 estimate near 60 GHz.",
    ),
    "side_cavity_60b_short": SideCavitySpec(
        name="side_cavity_60b_short",
        guide_width=3.76,
        guide_height=1.20,
        guide_length=8.00,
        wall_thickness=0.40,
        cavity_x=3.76,
        cavity_depth=3.15,
        coupling_x=0.40,
        note="Shorter side cavity to move the notch upward.",
    ),
    "side_cavity_60c_long": SideCavitySpec(
        name="side_cavity_60c_long",
        guide_width=3.76,
        guide_height=1.20,
        guide_length=8.00,
        wall_thickness=0.40,
        cavity_x=3.76,
        cavity_depth=3.55,
        coupling_x=0.40,
        note="Longer side cavity to move the notch downward.",
    ),
    "side_cavity_60d_midcoupled": SideCavitySpec(
        name="side_cavity_60d_midcoupled",
        guide_width=3.76,
        guide_height=1.20,
        guide_length=8.00,
        wall_thickness=0.40,
        cavity_x=3.76,
        cavity_depth=3.35,
        coupling_x=0.80,
        note="0.80 mm aperture for printable coupling and deeper notch.",
    ),
    "side_cavity_60e_strong": SideCavitySpec(
        name="side_cavity_60e_strong",
        guide_width=3.76,
        guide_height=1.20,
        guide_length=8.00,
        wall_thickness=0.40,
        cavity_x=3.76,
        cavity_depth=3.35,
        coupling_x=1.20,
        note="1.20 mm aperture for stronger coupling, useful if weak aperture under-couples.",
    ),
    "side_cavity_60f_square": SideCavitySpec(
        name="side_cavity_60f_square",
        guide_width=3.76,
        guide_height=1.20,
        guide_length=8.00,
        wall_thickness=0.40,
        cavity_x=3.50,
        cavity_depth=3.50,
        coupling_x=0.80,
        note="Square-ish side cavity with 0.80 mm printable coupling.",
    ),
    "side_cavity_60g_window": SideCavitySpec(
        name="side_cavity_60g_window",
        guide_width=3.76,
        guide_height=1.20,
        guide_length=8.00,
        wall_thickness=0.40,
        cavity_x=3.76,
        cavity_depth=3.35,
        coupling_x=0.80,
        bottom_window_x=1.20,
        bottom_window_y=0.80,
        pla_window_thickness=0.20,
        sample_depth=1.00,
        note="Side cavity with small capsule-facing PLA/sample window for sensing perturbation.",
    ),
    "side_cavity_60h_c180_d355": SideCavitySpec(
        name="side_cavity_60h_c180_d355",
        guide_width=3.76,
        guide_height=1.20,
        guide_length=8.00,
        wall_thickness=0.40,
        cavity_x=3.76,
        cavity_depth=3.55,
        coupling_x=1.80,
        note="Stronger side-cavity coupling with longer depth to move notch toward 60 GHz.",
    ),
    "side_cavity_60i_c220_d355": SideCavitySpec(
        name="side_cavity_60i_c220_d355",
        guide_width=3.76,
        guide_height=1.20,
        guide_length=8.00,
        wall_thickness=0.40,
        cavity_x=3.76,
        cavity_depth=3.55,
        coupling_x=2.20,
        note="Very strong side-cavity coupling, printable aperture.",
    ),
    "side_cavity_60j_c180_d375": SideCavitySpec(
        name="side_cavity_60j_c180_d375",
        guide_width=3.76,
        guide_height=1.20,
        guide_length=8.00,
        wall_thickness=0.40,
        cavity_x=3.76,
        cavity_depth=3.75,
        coupling_x=1.80,
        note="Longer side cavity and strong aperture.",
    ),
    "side_cavity_60k_c220_d375": SideCavitySpec(
        name="side_cavity_60k_c220_d375",
        guide_width=3.76,
        guide_height=1.20,
        guide_length=8.00,
        wall_thickness=0.40,
        cavity_x=3.76,
        cavity_depth=3.75,
        coupling_x=2.20,
        note="Longest strong-coupled side cavity in this pass.",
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
    parser.add_argument("--grpc-port", type=int, default=0)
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
            abs(item["window_min_s21_frequency_ghz"] - 60.0),
            -(item["notch_q_from_s21_3db"] or 0.0),
            -item["s21_notch_depth_vs_offband_db"],
        ),
    )[0]
    print("[best]", data_protocol.document({k: best[k] for k in best if k != "spec"}))


if __name__ == "__main__":
    main()
