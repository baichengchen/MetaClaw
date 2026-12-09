"""Build and solve PLA-supported shunt-helix 60 GHz notch filters.

The previous helix model was a directly driven one-port.  That proves only an
input-reactance crossing, not a useful frequency-selective sensor response.

This topology turns the printable helix into a real filter element:

    Port1 -> through conductor -> Port2
                         |
                    helical LC shunt
                         |
                  reference conductor

At resonance the helix branch presents a low impedance to the reference return
and creates a localized S21 notch.  Away from resonance the branch impedance
rises and the through path should recover.  All conductors are embedded in a
Bambu PLA support block and conductive PLA is modeled as PEC.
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

from sharp_3d_resonators import Box, create_box, log, mm, seed_materials, set_units  # noqa: E402
from solve_and_score import coerce_ghz, solution_complex_values  # noqa: E402
from pla_supported_helix_resonator import HelixSpec, add_reference_conductor, add_signal_conductor  # noqa: E402





@dataclass(frozen=True)
class ShuntSpec:
    name: str
    helix: HelixSpec
    line_length: float = 6.0
    line_w: float = 0.50
    line_t: float = 0.20
    ref_w: float = 0.50
    ref_y: float = -0.45
    support_x: float = 6.0
    support_y: float = 5.0
    support_z: float = 2.0
    air_margin: float = 1.8
    note: str = ""


def cleanup_project(path: Path) -> None:
    data_protocol.prepare_project(path)


def add_air_region(hfss: Hfss, spec: ShuntSpec) -> None:
    mx = spec.air_margin
    my = spec.air_margin
    create_box(
        hfss,
        Box(
            "air_region",
            "air",
            -spec.support_x / 2 - mx,
            -spec.support_y / 2 - my,
            -1.2,
            spec.support_x + 2 * mx,
            spec.support_y + 2 * my,
            spec.support_z + 2.4,
            (180, 220, 255),
            0.90,
        ),
    )
    try:
        hfss.assign_radiation_boundary_to_objects("air_region", name="Radiation_AirRegion")
    except Exception:
        hfss.odesign.GetModule("BoundarySetup").AssignRadiation(["NAME:Radiation_AirRegion", "Objects:=", ["air_region"]])


def add_through_signal(hfss: Hfss, spec: ShuntSpec) -> str:
    z = spec.helix.z_start - spec.helix.trace_d / 2
    create_box(
        hfss,
        Box(
            "cond_through_line",
            "pec",
            -spec.line_length / 2,
            -spec.line_w / 2,
            z,
            spec.line_length,
            spec.line_w,
            spec.line_t,
            (230, 80, 40),
            0.08,
            solve_inside=False,
        ),
    )
    signal_names = add_signal_conductor(hfss, spec.helix)
    names = [*signal_names, "cond_through_line"]
    try:
        united = hfss.modeler.unite(names, keep_originals=False)
        if isinstance(united, str):
            return united
    except Exception:
        pass
    return names[0]


def add_reference_return(hfss: Hfss, spec: ShuntSpec) -> str:
    reference_names = add_reference_conductor(hfss, spec.helix)
    create_box(
        hfss,
        Box(
            "cond_ref_through_return",
            "pec",
            -spec.line_length / 2,
            spec.ref_y - spec.ref_w / 2,
            -spec.helix.ref_plate_t,
            spec.line_length,
            spec.ref_w,
            spec.helix.ref_plate_t,
            (60, 60, 65),
            0.08,
            solve_inside=False,
        ),
    )
    names = [*reference_names, "cond_ref_through_return"]
    try:
        united = hfss.modeler.unite(names, keep_originals=False)
        if isinstance(united, str):
            return united
    except Exception:
        pass
    return names[0]


def add_pla_support(hfss: Hfss, spec: ShuntSpec, conductor_names: list[str]) -> None:
    create_box(
        hfss,
        Box(
            "pla_surrounding_support",
            "Bambu_PLA",
            -spec.support_x / 2,
            -spec.support_y / 2,
            0.0,
            spec.support_x,
            spec.support_y,
            spec.support_z,
            (235, 210, 120),
            0.62,
        ),
    )
    ok = hfss.modeler.subtract("pla_surrounding_support", conductor_names, keep_originals=True)
    if not ok:
        raise RuntimeError("Failed to subtract conductive volumes from PLA support")


def add_port_pads(hfss: Hfss, spec: ShuntSpec) -> dict[str, tuple[str, str]]:
    line_z0 = spec.helix.z_start - spec.helix.trace_d / 2
    pad_x = 0.18
    pads: dict[str, tuple[str, str]] = {}
    for name, x0 in (("Port1", -spec.line_length / 2 - pad_x), ("Port2", spec.line_length / 2)):
        signal = f"{name}_signal_pad"
        reference = f"{name}_reference_pad"
        create_box(
            hfss,
            Box(
                signal,
                "pec",
                x0,
                -spec.line_w / 2,
                line_z0,
                pad_x,
                spec.line_w,
                spec.line_t,
                (255, 120, 20),
                0.04,
                solve_inside=False,
            ),
        )
        create_box(
            hfss,
            Box(
                reference,
                "pec",
                x0,
                -spec.line_w / 2,
                -spec.helix.ref_plate_t,
                pad_x,
                spec.line_w,
                spec.helix.ref_plate_t,
                (55, 55, 60),
                0.08,
                solve_inside=False,
            ),
        )
        pads[name] = (signal, reference)
    return pads


def assign_ports(hfss: Hfss, port_pads: dict[str, tuple[str, str]]) -> None:
    for name, (signal, reference) in port_pads.items():
        port = hfss.circuit_port(
            assignment=signal,
            reference=reference,
            port_location=hfss.axis_directions.ZNeg,
            impedance=50,
            name=name,
            renormalize=True,
            renorm_impedance="50",
            deembed=False,
        )
        if port in (None, False):
            raise RuntimeError(f"HFSS failed to assign {name}")


def add_setup(hfss: Hfss, fine: bool) -> None:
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


def build_design(hfss: Hfss, spec: ShuntSpec, fine: bool) -> None:
    set_units(hfss)
    hfss.solution_type = "Modal"
    seed_materials(hfss, fill_epsr=3.0, fill_tand=0.02)
    hfss["line_length"] = mm(spec.line_length)
    hfss["line_w"] = mm(spec.line_w)
    hfss["helix_radius"] = mm(spec.helix.radius)
    hfss["helix_turns"] = str(spec.helix.turns)
    hfss["cap_size"] = mm(spec.helix.cap_size)
    hfss["cap_gap"] = mm(spec.helix.cap_gap)
    add_air_region(hfss, spec)
    signal = add_through_signal(hfss, spec)
    reference = add_reference_return(hfss, spec)
    port_pads = add_port_pads(hfss, spec)
    add_pla_support(hfss, spec, [signal, reference, *[name for pair in port_pads.values() for name in pair]])
    assign_ports(hfss, port_pads)
    add_setup(hfss, fine=fine)
    create_reports(hfss)


def extract_complex(hfss: Hfss, expression: str) -> tuple[list[float], list[complex]]:
    setup_sweep = "Setup60GHz : Sweep55_70GHz"
    solution = hfss.post.get_solution_data(
        expressions=[expression],
        setup_sweep_name=setup_sweep,
        domain="Sweep",
        primary_sweep_variable="Freq",
        report_category="Modal Solution Data",
    )
    if solution in (None, False):
        raise RuntimeError(f"HFSS returned no solution data for {expression}")
    freqs = coerce_ghz([float(v) for v in solution.primary_sweep_values])
    values = solution_complex_values(hfss, solution, expression, setup_sweep)
    return freqs, values


def db(values: list[complex]) -> list[float]:
    return [20 * math.log10(max(abs(v), 1e-15)) for v in values]


def score(freqs: list[float], s21_db: list[float], s11_db: list[float]) -> dict[str, Any]:
    target = 60.0
    at60 = min(range(len(freqs)), key=lambda i: abs(freqs[i] - target))
    window = [i for i, f in enumerate(freqs) if abs(f - target) <= 0.75] or list(range(len(freqs)))
    notch_idx = min(window, key=lambda i: s21_db[i])
    left = [i for i, f in enumerate(freqs) if 55 <= f <= 58]
    right = [i for i, f in enumerate(freqs) if 62 <= f <= 70]
    sideband = left + right
    side_median = sorted(s21_db[i] for i in sideband)[len(sideband) // 2] if sideband else max(s21_db)
    side_best = max((s21_db[i] for i in sideband), default=max(s21_db))
    side_worst = min((s21_db[i] for i in sideband), default=min(s21_db))
    threshold = s21_db[notch_idx] + 3.0
    lo = notch_idx
    while lo > 0 and s21_db[lo - 1] <= threshold:
        lo -= 1
    hi = notch_idx
    while hi < len(freqs) - 1 and s21_db[hi + 1] <= threshold:
        hi += 1
    bw = freqs[hi] - freqs[lo] if hi > lo else None
    return {
        "s21_db_at_60": s21_db[at60],
        "s11_db_at_60": s11_db[at60],
        "notch_freq_ghz": freqs[notch_idx],
        "notch_s21_db": s21_db[notch_idx],
        "notch_3db_bandwidth_ghz": bw,
        "notch_q_from_s21_3db": freqs[notch_idx] / bw if bw and bw > 0 else None,
        "sideband_best_s21_db": side_best,
        "sideband_worst_s21_db": side_worst,
        "sideband_median_s21_db": side_median,
        "notch_depth_vs_sideband_best_db": side_best - s21_db[notch_idx],
        "notch_depth_vs_sideband_median_db": side_median - s21_db[notch_idx],
        "passes_selective_notch": (
            abs(freqs[notch_idx] - 60.0) <= 0.75
            and s21_db[notch_idx] <= -10.0
            and side_median >= -4.0
            and side_best - s21_db[notch_idx] >= 10.0
            and (bw is not None and bw <= 3.0)
        ),
    }


def write_csv(path: Path, freqs: list[float], s21_db: list[float], s11_db: list[float]) -> None:
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Frequency_GHz", "dB(S(Port2,Port1))", "dB(S(Port1,Port1))"])
        writer.writerows(zip(freqs, s21_db, s11_db))


def plot_results(project: Path, results: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[plot] matplotlib unavailable: {exc}")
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
    ax.axhspan(-4.0, 0.5, color="green", alpha=0.04)
    ax.set_xlim(55, 70)
    ax.set_ylim(-35, 1)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("S21 (dB)")
    ax.set_title("PLA-supported shunt helix notch filters")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    png = project.with_name(f"{project.stem}_s21.png")
    data_protocol.save_figure(fig, png, dpi=180)
    print(f"[plot] wrote {png}")


def spec_library() -> dict[str, ShuntSpec]:
    specs: dict[str, ShuntSpec] = {}
    physical_seed = HelixSpec(
        name="shunt_helix_target_seed_helix",
        radius=0.50,
        turns=1.25,
        height=1.00,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.45,
        support_xy=5.0,
        support_z=2.0,
        note="Physical seed from RLC target: Wheeler L about 1.061 nH, printable 0.50 mm bead.",
    )
    specs["shunt_helix_target_seed"] = ShuntSpec(
        name="shunt_helix_target_seed",
        helix=physical_seed,
        ref_y=-0.55,
        support_x=6.0,
        support_y=5.0,
        note="Best physical seed for a high-Q 60 GHz shunt branch; requires HFSS validation.",
    )
    for cap in (1.20, 1.40, 1.60, 1.80):
        name = f"shunt_helix_r060_n145_h100_c{int(cap*100):03d}_g045"
        helix = HelixSpec(
            name=f"{name}_helix",
            radius=0.60,
            turns=1.45,
            height=1.00,
            trace_d=0.50,
            cap_size=cap,
            cap_gap=0.45,
            support_xy=5.0,
            support_z=2.0,
            note="Shunt-connected helix branch.",
        )
        specs[name] = ShuntSpec(
            name=name,
            helix=helix,
            support_x=6.0,
            support_y=max(5.0, cap + 3.0),
            support_z=2.0,
            note=f"Direct shunt helix notch with {cap:.2f} mm top paddle.",
        )
    for ref_y in (-0.35, -0.55, -0.75):
        name = f"shunt_helix_r060_n145_h100_c160_g045_ref{int(abs(ref_y)*100):03d}"
        helix = HelixSpec(
            name=f"{name}_helix",
            radius=0.60,
            turns=1.45,
            height=1.00,
            trace_d=0.50,
            cap_size=1.60,
            cap_gap=0.45,
            support_xy=5.0,
            support_z=2.0,
            note="Reference spacing shunt helix branch.",
        )
        specs[name] = ShuntSpec(
            name=name,
            helix=helix,
            ref_y=ref_y,
            support_x=6.0,
            support_y=5.0,
            note=f"Reference-return spacing variant, ref_y={ref_y:.2f} mm.",
        )
    return specs


SPEC_LIBRARY = spec_library()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--designs", nargs="+", choices=sorted(SPEC_LIBRARY), default=list(SPEC_LIBRARY))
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
    manifest = [
        {
            **asdict(spec),
            "topology": "PLA-supported through line with shunt-connected helical LC resonator",
            "acceptance_target": "S21 notch <= -10 dB near 60 GHz with recovered sidebands",
        }
        for spec in specs
    ]
    if not args.solve_only:
        cleanup_project(project)
        data_protocol.write_record(project.with_name(f"{project.stem}_manifest.yaml"), manifest)

    results: list[dict[str, Any]] = []
    hfss = Hfss(
        project=str(project),
        design=specs[0].name,
        solution_type="Modal",
        new_desktop=True,
        non_graphical=not args.graphical,
        close_on_exit=False,
        remove_lock=True,
    )
    try:
        if not args.solve_only:
            for idx, spec in enumerate(specs):
                if idx:
                    hfss.insert_design(spec.name, solution_type="DrivenModal")
                hfss.set_active_design(spec.name)
                print(f"[build] {spec.name}: {spec.note}")
                build_design(hfss, spec, args.fine)
            hfss.save_project(str(project))
            print(f"[build] saved AEDT: {project}")
            if args.build_only:
                return
        run_log = project.with_name(f"{project.stem}_solve.log")
        summary_path = project.with_name(f"{project.stem}_solve_summary.yaml")
        for spec in specs:
            hfss.set_active_design(spec.name)
            log(run_log, f"{spec.name}: analyze Setup60GHz")
            ok = bool(hfss.analyze_setup("Setup60GHz", cores=args.cores, blocking=True))
            log(run_log, f"{spec.name}: analyze_setup returned {ok}")
            if not ok:
                raise RuntimeError(f"HFSS analyze_setup failed for {spec.name}")
            freqs, s21 = extract_complex(hfss, "S(Port2,Port1)")
            _, s11 = extract_complex(hfss, "S(Port1,Port1)")
            s21_db = db(s21)
            s11_db = db(s11)
            csv_path = project.with_name(f"{spec.name}_shunt_helix_sparams.csv")
            write_csv(csv_path, freqs, s21_db, s11_db)
            metrics = score(freqs, s21_db, s11_db)
            metrics.update({"design": spec.name, "project": str(project), "csv": str(csv_path), "spec": asdict(spec)})
            data_protocol.write_record(project.with_name(f"{spec.name}_shunt_helix_metrics.yaml"), metrics)
            print("[result]", data_protocol.document({k: metrics[k] for k in metrics if k != "spec"}))
            results.append(metrics)
            data_protocol.write_progress(summary_path, results)
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=False)
        except Exception:
            pass
    if not args.no_plot:
        plot_results(project, results)
    if results:
        best = sorted(
            results,
            key=lambda item: (
                not item["passes_selective_notch"],
                abs(item["notch_freq_ghz"] - 60.0),
                -item["notch_depth_vs_sideband_median_db"],
                -(item["notch_q_from_s21_3db"] or 0.0),
            ),
        )[0]
        print("[best]", data_protocol.document({k: best[k] for k in best if k != "spec"}))


if __name__ == "__main__":
    main()
