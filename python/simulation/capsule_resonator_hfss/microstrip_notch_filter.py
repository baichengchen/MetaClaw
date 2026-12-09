"""Build and solve printable 60 GHz transmission-line notch filters.

This generator is intentionally different from the earlier one-port tags and
waveguide side-cavity trials.  It models a through microstrip line with a
printable open-circuited shunt stub.  At roughly one guided quarter wavelength
the open stub transforms to a low shunt impedance, producing a localized S21
notch while the through line recovers away from resonance.

All conductors are modeled as PEC but dimensioned for conductive PLA printing.
Nominal traces are 0.50 mm wide; tolerance variants at 0.45 and 0.55 mm can be
created by selecting the corresponding spec entries.
"""

from __future__ import annotations

import argparse
import csv
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))

import math
import shutil
import sys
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
    extract_sparameter,
    log,
    mm,
    seed_materials,
    set_units,
)





@dataclass(frozen=True)
class StubSpec:
    name: str
    line_length: float = 6.0
    board_width: float = 4.0
    substrate_h: float = 0.30
    trace_w: float = 0.50
    trace_t: float = 0.20
    stub_len: float = 0.95
    stub_w: float = 0.50
    stub_style: str = "straight"
    feed_pad_len: float = 0.35
    note: str = ""

    @property
    def total_height(self) -> float:
        return self.substrate_h + self.trace_t

    @property
    def printable_cross_section(self) -> tuple[float, float]:
        return self.board_width, self.total_height


def cleanup_project(path: Path) -> None:
    data_protocol.prepare_project(path)


def add_air_region(hfss: Hfss, spec: StubSpec) -> None:
    margin_xy = 2.0
    z_below = 1.2
    z_above = 2.0
    create_box(
        hfss,
        Box(
            "air_region",
            "air",
            -spec.line_length / 2 - margin_xy,
            -spec.board_width / 2 - margin_xy,
            -z_below,
            spec.line_length + 2 * margin_xy,
            spec.board_width + spec.stub_len + 2 * margin_xy,
            spec.substrate_h + spec.trace_t + z_above + z_below,
            (180, 220, 255),
            0.88,
        ),
    )
    try:
        hfss.assign_radiation_boundary_to_objects("air_region", name="Radiation_AirRegion")
    except Exception:
        hfss.odesign.GetModule("BoundarySetup").AssignRadiation(["NAME:Radiation_AirRegion", "Objects:=", ["air_region"]])


def add_stackup(hfss: Hfss, spec: StubSpec) -> None:
    create_box(
        hfss,
        Box(
            "pla_substrate",
            "Bambu_PLA",
            -spec.line_length / 2,
            -spec.board_width / 2,
            0.0,
            spec.line_length,
            spec.board_width,
            spec.substrate_h,
            (235, 210, 120),
            0.55,
        ),
    )
    create_box(
        hfss,
        Box(
            "cond_ground",
            "pec",
            -spec.line_length / 2,
            -spec.board_width / 2,
            -spec.trace_t,
            spec.line_length,
            spec.board_width,
            spec.trace_t,
            (60, 60, 60),
            0.10,
            solve_inside=False,
        ),
    )


def add_top_conductors(hfss: Hfss, spec: StubSpec) -> None:
    z0 = spec.substrate_h
    create_box(
        hfss,
        Box(
            "cond_through_line",
            "pec",
            -spec.line_length / 2,
            -spec.trace_w / 2,
            z0,
            spec.line_length,
            spec.trace_w,
            spec.trace_t,
            (230, 80, 40),
            0.08,
            solve_inside=False,
        ),
    )
    if spec.stub_style == "straight":
        create_box(
            hfss,
            Box(
                "cond_open_stub",
                "pec",
                -spec.stub_w / 2,
                spec.trace_w / 2,
                z0,
                spec.stub_w,
                spec.stub_len,
                spec.trace_t,
                (230, 80, 40),
                0.08,
                solve_inside=False,
            ),
        )
    elif spec.stub_style == "t":
        stem_len = max(0.05, spec.stub_len * 0.62)
        cap_len = max(spec.stub_w, spec.stub_len - stem_len + spec.stub_w)
        create_box(
            hfss,
            Box(
                "cond_open_stub_stem",
                "pec",
                -spec.stub_w / 2,
                spec.trace_w / 2,
                z0,
                spec.stub_w,
                stem_len,
                spec.trace_t,
                (230, 80, 40),
                0.08,
                solve_inside=False,
            ),
        )
        create_box(
            hfss,
            Box(
                "cond_open_stub_cap",
                "pec",
                -cap_len / 2,
                spec.trace_w / 2 + stem_len,
                z0,
                cap_len,
                spec.stub_w,
                spec.trace_t,
                (230, 80, 40),
                0.08,
                solve_inside=False,
            ),
        )
    elif spec.stub_style == "folded":
        leg = max(spec.stub_w, (spec.stub_len - spec.stub_w) / 2)
        x_gap = spec.stub_w
        create_box(
            hfss,
            Box(
                "cond_folded_stub_leg1",
                "pec",
                -spec.stub_w / 2,
                spec.trace_w / 2,
                z0,
                spec.stub_w,
                leg,
                spec.trace_t,
                (230, 80, 40),
                0.08,
                solve_inside=False,
            ),
        )
        create_box(
            hfss,
            Box(
                "cond_folded_stub_bridge",
                "pec",
                -spec.stub_w / 2,
                spec.trace_w / 2 + leg - spec.stub_w,
                z0,
                x_gap + spec.stub_w,
                spec.stub_w,
                spec.trace_t,
                (230, 80, 40),
                0.08,
                solve_inside=False,
            ),
        )
        create_box(
            hfss,
            Box(
                "cond_folded_stub_leg2",
                "pec",
                spec.stub_w / 2 + x_gap,
                spec.trace_w / 2,
                z0,
                spec.stub_w,
                leg,
                spec.trace_t,
                (230, 80, 40),
                0.08,
                solve_inside=False,
            ),
        )
    else:
        raise ValueError(f"Unknown stub_style {spec.stub_style}")
    try:
        hfss.modeler.unite([obj for obj in hfss.modeler.object_names if obj.startswith("cond_") and obj != "cond_ground"])
    except Exception:
        pass


def create_port_sheet(hfss: Hfss, name: str, x: float, spec: StubSpec) -> Any:
    sheet = hfss.modeler.create_rectangle(
        orientation="X",
        origin=[mm(x), mm(-spec.trace_w * 1.4), mm(-spec.trace_t)],
        sizes=[mm(spec.trace_w * 2.8), mm(spec.substrate_h + 2 * spec.trace_t)],
        name=name,
        material="vacuum",
        is_covered=True,
    )
    if sheet in (None, False):
        raise RuntimeError(f"HFSS failed to create {name}")
    try:
        sheet.color = (20, 220, 255)
        sheet.transparency = 0.25
    except Exception:
        pass
    return sheet


def assign_ports(hfss: Hfss, spec: StubSpec) -> None:
    for name, location in (("Port1", hfss.axis_directions.XNeg), ("Port2", hfss.axis_directions.XPos)):
        port = hfss.circuit_port(
            assignment="cond_through_line",
            reference="cond_ground",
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


def build_design(hfss: Hfss, spec: StubSpec, fill_epsr: float, fill_tand: float, fine: bool) -> None:
    set_units(hfss)
    hfss.solution_type = "Modal"
    seed_materials(hfss, fill_epsr, fill_tand)
    hfss["line_length"] = mm(spec.line_length)
    hfss["trace_w"] = mm(spec.trace_w)
    hfss["stub_len"] = mm(spec.stub_len)
    hfss["substrate_h"] = mm(spec.substrate_h)
    add_air_region(hfss, spec)
    add_stackup(hfss, spec)
    add_top_conductors(hfss, spec)
    assign_ports(hfss, spec)
    create_setup_and_sweep(hfss, fine=fine)
    create_reports(hfss)


def build_project(args: argparse.Namespace, specs: list[StubSpec]) -> Path:
    project = Path(args.output).resolve()
    cleanup_project(project)
    first = specs[0].name
    hfss = Hfss(
        project=str(project),
        design=first,
        solution_type="Modal",
        new_desktop=True,
        non_graphical=not args.graphical,
        close_on_exit=False,
    )
    try:
        for idx, spec in enumerate(specs):
            if idx:
                hfss.insert_design(spec.name, solution_type="DrivenModal")
            hfss.set_active_design(spec.name)
            build_design(hfss, spec, args.fill_epsr, args.fill_tand, args.fine)
        hfss.save_project(str(project))
    finally:
        hfss.release_desktop(close_projects=True, close_desktop=True)
    manifest = [
        {
            **asdict(spec),
            "topology": "printable microstrip through line with open-circuited shunt stub",
            "cross_section_mm": spec.printable_cross_section,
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


def solve_designs(args: argparse.Namespace, specs: list[StubSpec]) -> list[dict[str, Any]]:
    project = Path(args.output).resolve()
    out_dir = project.parent
    run_log = out_dir / f"{project.stem}_solve.log"
    summary_path = out_dir / f"{project.stem}_solve_summary.yaml"
    results: list[dict[str, Any]] = []
    hfss = Hfss(
        project=str(project),
        design=specs[0].name,
        solution_type="Modal",
        new_desktop=True,
        non_graphical=not args.graphical,
        close_on_exit=False,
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
            csv_path = out_dir / f"{spec.name}_microstrip_sparams.csv"
            with csv_path.open("x", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Frequency_GHz", "dB(S(Port2,Port1))", "dB(S(Port1,Port1))"])
                writer.writerows(zip(freqs, s21_db, s11_db))
            metrics = score_clean_notch(freqs, s21_db, s11_db)
            metrics.update({"design": spec.name, "project": str(project), "csv": str(csv_path), "spec": asdict(spec)})
            metrics_path = out_dir / f"{spec.name}_microstrip_metrics.yaml"
            data_protocol.write_record(metrics_path, metrics)
            print("[result]", data_protocol.document({k: metrics[k] for k in metrics if k != "spec"}))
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
    ax.axhspan(-2.0, 0.2, color="green", alpha=0.05)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("S21 (dB)")
    ax.set_title("Printable 60 GHz microstrip notch filters")
    ax.set_xlim(55, 70)
    ax.set_ylim(-40, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    png = project.with_name(f"{project.stem}_s21.png")
    data_protocol.save_figure(fig, png, dpi=180)
    print(f"[plot] wrote {png}")


def library() -> dict[str, StubSpec]:
    specs: dict[str, StubSpec] = {}
    for length in (0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.35, 1.50):
        key = f"stub_l{int(round(length * 1000)):04d}_w050"
        specs[key] = StubSpec(name=key, stub_len=length, trace_w=0.50, stub_w=0.50, note=f"Straight open stub {length:.2f} mm.")
    for length in (0.85, 0.95, 1.05, 1.15, 1.25):
        key = f"stub_l{int(round(length * 1000)):04d}_w045"
        specs[key] = StubSpec(name=key, stub_len=length, trace_w=0.45, stub_w=0.45, note=f"Minus tolerance straight stub {length:.2f} mm.")
        key = f"stub_l{int(round(length * 1000)):04d}_w055"
        specs[key] = StubSpec(name=key, stub_len=length, trace_w=0.55, stub_w=0.55, note=f"Plus tolerance straight stub {length:.2f} mm.")
    for length in (1.05, 1.20, 1.35, 1.50, 1.65):
        key = f"tstub_l{int(round(length * 1000)):04d}_w050"
        specs[key] = StubSpec(name=key, stub_len=length, trace_w=0.50, stub_w=0.50, stub_style="t", note=f"T-loaded open stub {length:.2f} mm.")
    for length in (1.20, 1.40, 1.60, 1.80):
        key = f"fold_l{int(round(length * 1000)):04d}_w050"
        specs[key] = StubSpec(name=key, stub_len=length, trace_w=0.50, stub_w=0.50, stub_style="folded", note=f"Folded open stub electrical length {length:.2f} mm.")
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
