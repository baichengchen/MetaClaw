"""Build and solve shielded printable 60 GHz hairpin notch filters.

The through conductor is a shielded stripline-like feed.  A disconnected
U-shaped hairpin resonator sits beside the feed with a printable coupling gap.
This is meant to avoid the wide stopband behavior of directly connected
quarter-wave stubs: the feed remains continuous, and the notch is produced by
resonant cancellation through a weakly coupled high-Q element.

Dimensions are in millimeters.  Conductive PLA is modeled as PEC; support and
dielectric loss can be represented by the optional PLA fill material.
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

from sharp_3d_resonators import Box, create_box, extract_sparameter, log, mm, seed_materials, set_units  # noqa: E402





@dataclass(frozen=True)
class HairpinSpec:
    name: str
    length: float = 6.0
    inner_width: float = 4.5
    inner_height: float = 1.0
    wall: float = 0.50
    trace_w: float = 0.50
    trace_t: float = 0.20
    trace_z: float = 0.40
    coupling_gap: float = 0.50
    coupled_x: float = 1.20
    arm_y: float = 0.65
    fill_material: str = "air"
    note: str = ""

    @property
    def resonator_path_len(self) -> float:
        return self.coupled_x + 2 * self.arm_y

    @property
    def outer_width(self) -> float:
        return self.inner_width + 2 * self.wall

    @property
    def outer_height(self) -> float:
        return self.inner_height + 2 * self.wall


def cleanup_project(path: Path) -> None:
    data_protocol.prepare_project(path)


def add_domain(hfss: Hfss, spec: HairpinSpec) -> None:
    create_box(
        hfss,
        Box(
            "field_channel",
            spec.fill_material,
            -spec.length / 2,
            -spec.inner_width / 2,
            0.0,
            spec.length,
            spec.inner_width,
            spec.inner_height,
            (180, 220, 255) if spec.fill_material == "air" else (235, 210, 120),
            0.82 if spec.fill_material == "air" else 0.55,
        ),
    )


def add_shield(hfss: Hfss, spec: HairpinSpec) -> None:
    x0 = -spec.length / 2
    y0 = -spec.inner_width / 2
    wt = spec.wall
    boxes = [
        Box("cond_bottom_wall", "pec", x0, y0 - wt, -wt, spec.length, spec.inner_width + 2 * wt, wt, solve_inside=False),
        Box("cond_top_wall", "pec", x0, y0 - wt, spec.inner_height, spec.length, spec.inner_width + 2 * wt, wt, solve_inside=False),
        Box("cond_left_wall", "pec", x0, y0 - wt, 0.0, spec.length, wt, spec.inner_height, solve_inside=False),
        Box("cond_right_wall", "pec", x0, y0 + spec.inner_width, 0.0, spec.length, wt, spec.inner_height, solve_inside=False),
    ]
    for box in boxes:
        create_box(hfss, box)


def add_feed_and_resonator(hfss: Hfss, spec: HairpinSpec) -> None:
    z = spec.trace_z
    create_box(
        hfss,
        Box(
            "cond_through_line",
            "pec",
            -spec.length / 2,
            -spec.trace_w / 2,
            z,
            spec.length,
            spec.trace_w,
            spec.trace_t,
            (230, 80, 40),
            0.08,
            solve_inside=False,
        ),
    )
    y_near = spec.trace_w / 2 + spec.coupling_gap
    x_left = -spec.coupled_x / 2
    x_right = spec.coupled_x / 2 - spec.trace_w
    create_box(
        hfss,
        Box(
            "cond_hairpin_coupled_bar",
            "pec",
            -spec.coupled_x / 2,
            y_near,
            z,
            spec.coupled_x,
            spec.trace_w,
            spec.trace_t,
            (60, 180, 80),
            0.08,
            solve_inside=False,
        ),
    )
    for name, x in (("cond_hairpin_left_arm", x_left), ("cond_hairpin_right_arm", x_right)):
        create_box(
            hfss,
            Box(
                name,
                "pec",
                x,
                y_near + spec.trace_w,
                z,
                spec.trace_w,
                spec.arm_y,
                spec.trace_t,
                (60, 180, 80),
                0.08,
                solve_inside=False,
            ),
        )
    try:
        hfss.modeler.unite(["cond_hairpin_coupled_bar", "cond_hairpin_left_arm", "cond_hairpin_right_arm"])
    except Exception:
        pass


def subtract_conductors_from_channel(hfss: Hfss) -> None:
    ok = hfss.modeler.subtract(
        "field_channel",
        ["cond_through_line", "cond_hairpin_coupled_bar"],
        keep_originals=True,
    )
    if not ok:
        raise RuntimeError("HFSS failed to subtract conductors from field_channel")


def assign_ports(hfss: Hfss, spec: HairpinSpec) -> None:
    for name, location in (("Port1", hfss.axis_directions.XNeg), ("Port2", hfss.axis_directions.XPos)):
        port = hfss.circuit_port(
            assignment="cond_through_line",
            reference="cond_bottom_wall",
            port_location=location,
            impedance=50,
            name=name,
            renormalize=True,
            renorm_impedance="50",
            deembed=False,
        )
        if port in (None, False):
            raise RuntimeError(f"HFSS failed to assign {name}")


def create_setup_and_sweep(hfss: Hfss, fine: bool) -> None:
    hfss["center_freq"] = "60GHz"
    setup = hfss.create_setup("Setup60GHz")
    setup.props["Frequency"] = "center_freq"
    setup.props["MaxDeltaS"] = 0.005 if fine else 0.01
    setup.props["MaximumPasses"] = 16
    setup.props["MinimumPasses"] = 3
    setup.props["MinimumConvergedPasses"] = 2
    setup.props["PercentRefinement"] = 30
    setup.props["BasisOrder"] = 1
    try:
        setup.update()
    except Exception:
        pass
    step = 0.025 if fine else 0.1
    hfss.create_linear_step_sweep(
        setup="Setup60GHz",
        unit="GHz",
        start_frequency=55.0,
        stop_frequency=70.0,
        step_size=step,
        name="Sweep55_70GHz",
        sweep_type="Interpolating",
        save_fields=False,
        save_rad_fields=False,
    )


def create_reports(hfss: Hfss) -> None:
    for expression, plot_name in (
        ("dB(S(Port2,Port1))", "S21_dB"),
        ("dB(S(Port1,Port1))", "S11_dB"),
    ):
        try:
            hfss.post.create_report(
                expressions=[expression],
                setup_sweep_name="Setup60GHz : Sweep55_70GHz",
                report_category="Modal Solution Data",
                plot_type="Rectangular Plot",
                plot_name=plot_name,
            )
        except Exception as exc:
            print(f"[warn] report creation skipped for {expression}: {exc}")


def build_design(hfss: Hfss, spec: HairpinSpec, fill_epsr: float, fill_tand: float, fine: bool) -> None:
    set_units(hfss)
    hfss.solution_type = "Modal"
    seed_materials(hfss, fill_epsr, fill_tand)
    hfss["line_length"] = mm(spec.length)
    hfss["trace_w"] = mm(spec.trace_w)
    hfss["coupling_gap"] = mm(spec.coupling_gap)
    hfss["hairpin_path_len"] = mm(spec.resonator_path_len)
    add_domain(hfss, spec)
    add_shield(hfss, spec)
    add_feed_and_resonator(hfss, spec)
    subtract_conductors_from_channel(hfss)
    assign_ports(hfss, spec)
    create_setup_and_sweep(hfss, fine=fine)
    create_reports(hfss)


def build_project(args: argparse.Namespace, specs: list[HairpinSpec]) -> Path:
    project = Path(args.output).resolve()
    cleanup_project(project)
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
        new_desktop=not bool(grpc_port),
        non_graphical=False if grpc_port else not args.graphical,
        close_on_exit=False,
        machine="127.0.0.1" if grpc_port else "",
        port=grpc_port,
        remove_lock=True,
    )
    try:
        for idx, spec in enumerate(specs):
            if idx:
                hfss.insert_design(spec.name, solution_type="DrivenModal")
            hfss.set_active_design(spec.name)
            build_design(hfss, spec, args.fill_epsr, args.fill_tand, args.fine)
        hfss.save_project(str(project))
    finally:
        hfss.release_desktop(close_projects=True, close_desktop=not bool(grpc_port))
    manifest = [
        {
            **asdict(spec),
            "topology": "shielded stripline feed with disconnected side-coupled U hairpin resonator",
            "resonator_path_len": spec.resonator_path_len,
            "outer_cross_section_mm": [spec.outer_width, spec.outer_height],
        }
        for spec in specs
    ]
    data_protocol.write_record(project.with_name(f"{project.stem}_manifest.yaml"), manifest)
    return project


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
            and side_median >= -4.0
        ),
    }


def solve_designs(args: argparse.Namespace, specs: list[HairpinSpec]) -> list[dict[str, Any]]:
    project = Path(args.output).resolve()
    out_dir = project.parent
    run_log = out_dir / f"{project.stem}_solve.log"
    summary_path = out_dir / f"{project.stem}_solve_summary.yaml"
    results: list[dict[str, Any]] = []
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
        new_desktop=not bool(grpc_port),
        non_graphical=False if grpc_port else not args.graphical,
        close_on_exit=False,
        machine="127.0.0.1" if grpc_port else "",
        port=grpc_port,
        remove_lock=True,
    )
    try:
        for spec in specs:
            hfss.set_active_design(spec.name)
            log(run_log, f"{spec.name}: analyze Setup60GHz")
            ok = bool(hfss.analyze_setup("Setup60GHz", cores=args.cores, blocking=True))
            log(run_log, f"{spec.name}: analyze_setup returned {ok}")
            if not ok:
                raise RuntimeError(f"HFSS analyze_setup failed for {spec.name}")
            setup_sweep = "Setup60GHz : Sweep55_70GHz"
            freqs, s21_db = extract_sparameter(hfss, "S(Port2,Port1)", setup_sweep)
            _, s11_db = extract_sparameter(hfss, "S(Port1,Port1)", setup_sweep)
            csv_path = out_dir / f"{spec.name}_hairpin_sparams.csv"
            with csv_path.open("x", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Frequency_GHz", "dB(S(Port2,Port1))", "dB(S(Port1,Port1))"])
                writer.writerows(zip(freqs, s21_db, s11_db))
            metrics = score_clean_notch(freqs, s21_db, s11_db)
            metrics.update({"design": spec.name, "project": str(project), "csv": str(csv_path), "spec": asdict(spec)})
            data_protocol.write_record(out_dir / f"{spec.name}_hairpin_metrics.yaml", metrics)
            print("[result]", data_protocol.document({k: metrics[k] for k in metrics if k != "spec"}))
            results.append(metrics)
            data_protocol.write_progress(summary_path, results)
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=not bool(grpc_port))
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
    ax.set_title("Shielded printable side-coupled hairpin notch filters")
    ax.set_xlim(55, 70)
    ax.set_ylim(-40, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    png = project.with_name(f"{project.stem}_s21.png")
    data_protocol.save_figure(fig, png, dpi=180)
    print(f"[plot] wrote {png}")


def library() -> dict[str, HairpinSpec]:
    specs: dict[str, HairpinSpec] = {}
    for path_len in (1.70, 1.90, 2.10, 2.30, 2.50, 2.70, 3.00, 3.20, 3.40, 3.60, 3.80):
        coupled_x = 1.20
        arm_y = max(0.25, (path_len - coupled_x) / 2)
        key = f"hairpin_air_p{int(round(path_len * 100)):03d}_g050"
        specs[key] = HairpinSpec(
            name=key,
            coupled_x=coupled_x,
            arm_y=arm_y,
            coupling_gap=0.50,
            fill_material="air",
            note=f"Air-filled shielded hairpin, path length {path_len:.2f} mm, 0.50 mm gap.",
        )
    for gap in (0.45, 0.55):
        key = f"hairpin_air_p250_g{int(round(gap * 100)):03d}"
        specs[key] = HairpinSpec(
            name=key,
            coupled_x=1.20,
            arm_y=0.65,
            coupling_gap=gap,
            fill_material="air",
            note=f"Tolerance gap variant, path 2.50 mm, gap {gap:.2f} mm.",
        )
    for path_len in (1.20, 1.35, 1.50, 1.65, 1.80, 1.95, 2.10, 2.30, 2.50):
        coupled_x = 1.00
        arm_y = max(0.25, (path_len - coupled_x) / 2)
        key = f"hairpin_pla_p{int(round(path_len * 100)):03d}_g050"
        specs[key] = HairpinSpec(
            name=key,
            coupled_x=coupled_x,
            arm_y=arm_y,
            coupling_gap=0.50,
            fill_material="Bambu_PLA",
            note=f"PLA-filled shielded hairpin, path length {path_len:.2f} mm, 0.50 mm gap.",
        )
    return specs


SPEC_LIBRARY = library()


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
            not item["passes_clean_notch"],
            abs(item["notch_freq_ghz"] - 60.0),
            -item["notch_depth_vs_sideband_max_db"],
            -(item["notch_q_from_s21_3db"] or 0.0),
        ),
    )[0]
    print("[best]", data_protocol.document({k: best[k] for k in best if k != "spec"}))


if __name__ == "__main__":
    main()
