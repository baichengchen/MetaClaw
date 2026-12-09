"""Build and score printable 3D open-stub 60 GHz notch filters.

This is a stricter replacement candidate for the earlier directly driven
helix.  The topology is a two-port through microstrip line with a vertical
open-ended shunt stub:

    Port1 ---- through signal line ---- Port2
                      |
                 vertical open stub
                      |
                 fringing to ground

An open-circuited transmission-line stub has

    Zin = -j Zc cot(beta l)

so its input impedance becomes small when l is near lambda_g/4.  In shunt
with the through line this creates a narrow S21 notch instead of broadband
attenuation.  The height is therefore the main 3D tuning variable.

All conductors are printable Electrifi conductive PLA modeled as PEC.  The
conductors are embedded in a Bambu PLA support body, epsr=2.57 and
tan(delta)=0.015 at 60 GHz.
"""

from __future__ import annotations

import argparse
import csv
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))

import math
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
    Hfss = None  # type: ignore[assignment]
    _PYAEDT_IMPORT_ERROR = exc
else:
    _PYAEDT_IMPORT_ERROR = None

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

from sharp_3d_resonators import Box, create_box, log, mm, seed_materials, set_units  # noqa: E402
from solve_and_score import coerce_ghz, solution_complex_values  # noqa: E402



EPSR_PLA = 2.57
TAND_PLA = 0.015
C0 = 299_792_458.0


@dataclass(frozen=True)
class StubSpec:
    name: str
    stub_h: float
    trace_w: float = 0.50
    line_t: float = 0.20
    ground_t: float = 0.12
    substrate_h: float = 0.20
    cap_size: float = 0.50
    cap_t: float = 0.12
    line_length: float = 6.0
    ground_w: float = 3.0
    support_x: float = 6.0
    support_y: float = 3.0
    support_z: float = 2.0
    air_margin: float = 1.6
    note: str = ""

    @property
    def signal_z(self) -> float:
        return self.ground_t + self.substrate_h

    @property
    def stub_top_z(self) -> float:
        return self.signal_z + self.line_t + self.stub_h

    @property
    def cap_z(self) -> float:
        return self.stub_top_z

    @property
    def min_printable_feature_mm(self) -> float:
        return min(self.trace_w, self.cap_size, self.substrate_h, self.ground_t)


def cleanup_project(path: Path) -> None:
    data_protocol.prepare_project(path)


def add_air_region(hfss: Hfss, spec: StubSpec) -> None:  # type: ignore[valid-type]
    create_box(
        hfss,
        Box(
            "air_region",
            "air",
            -spec.support_x / 2 - spec.air_margin,
            -spec.support_y / 2 - spec.air_margin,
            -0.8,
            spec.support_x + 2 * spec.air_margin,
            spec.support_y + 2 * spec.air_margin,
            spec.support_z + 1.8,
            (180, 220, 255),
            0.90,
        ),
    )
    try:
        hfss.assign_radiation_boundary_to_objects("air_region", name="Radiation_AirRegion")
    except Exception:
        hfss.odesign.GetModule("BoundarySetup").AssignRadiation(["NAME:Radiation_AirRegion", "Objects:=", ["air_region"]])


def unite_or_first(hfss: Hfss, names: list[str]) -> str:  # type: ignore[valid-type]
    if len(names) == 1:
        return names[0]
    try:
        result = hfss.modeler.unite(names, keep_originals=False)
        if isinstance(result, str):
            return result
    except Exception:
        pass
    return names[0]


def add_signal_conductor(hfss: Hfss, spec: StubSpec) -> str:  # type: ignore[valid-type]
    names: list[str] = []
    create_box(
        hfss,
        Box(
            "cond_signal_through",
            "pec",
            -spec.line_length / 2,
            -spec.trace_w / 2,
            spec.signal_z,
            spec.line_length,
            spec.trace_w,
            spec.line_t,
            (230, 80, 40),
            0.05,
            solve_inside=False,
        ),
    )
    names.append("cond_signal_through")
    if spec.stub_h > 1e-9:
        create_box(
            hfss,
            Box(
                "cond_vertical_open_stub",
                "pec",
                -spec.trace_w / 2,
                -spec.trace_w / 2,
                spec.signal_z,
                spec.trace_w,
                spec.trace_w,
                spec.line_t + spec.stub_h,
                (230, 80, 40),
                0.05,
                solve_inside=False,
            ),
        )
        names.append("cond_vertical_open_stub")
    if spec.stub_h > 1e-9 and spec.cap_size > spec.trace_w + 1e-9:
        create_box(
            hfss,
            Box(
                "cond_open_end_top_hat",
                "pec",
                -spec.cap_size / 2,
                -spec.cap_size / 2,
                spec.cap_z,
                spec.cap_size,
                spec.cap_size,
                spec.cap_t,
                (230, 80, 40),
                0.05,
                solve_inside=False,
            ),
        )
        names.append("cond_open_end_top_hat")
    return unite_or_first(hfss, names)


def add_reference_ground(hfss: Hfss, spec: StubSpec) -> str:  # type: ignore[valid-type]
    create_box(
        hfss,
        Box(
            "cond_reference_ground",
            "pec",
            -spec.line_length / 2,
            -spec.ground_w / 2,
            0.0,
            spec.line_length,
            spec.ground_w,
            spec.ground_t,
            (55, 55, 60),
            0.08,
            solve_inside=False,
        ),
    )
    return "cond_reference_ground"


def add_pla_support(hfss: Hfss, spec: StubSpec, conductor_names: list[str]) -> None:  # type: ignore[valid-type]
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


def assign_ports(hfss: Hfss, signal_name: str, ref_name: str) -> None:  # type: ignore[valid-type]
    for name, location in (("Port1", hfss.axis_directions.XNeg), ("Port2", hfss.axis_directions.XPos)):
        port = hfss.circuit_port(
            assignment=signal_name,
            reference=ref_name,
            port_location=location,
            impedance=50,
            name=name,
            renormalize=True,
            renorm_impedance="50",
            deembed=False,
        )
        if port in (None, False):
            raise RuntimeError(f"HFSS failed to assign {name}")


def add_setup(hfss: Hfss, fine: bool) -> None:  # type: ignore[valid-type]
    hfss["center_freq"] = "60GHz"
    setup = hfss.create_setup("Setup60GHz")
    setup.props["Frequency"] = "center_freq"
    setup.props["MaxDeltaS"] = 0.003 if fine else 0.008
    setup.props["MaximumPasses"] = 18
    setup.props["MinimumPasses"] = 4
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


def create_reports(hfss: Hfss) -> None:  # type: ignore[valid-type]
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


def build_design(hfss: Hfss, spec: StubSpec, fine: bool) -> None:  # type: ignore[valid-type]
    set_units(hfss)
    hfss.solution_type = "Modal"
    seed_materials(hfss, fill_epsr=3.0, fill_tand=0.02)
    hfss["trace_w"] = mm(spec.trace_w)
    hfss["substrate_h"] = mm(spec.substrate_h)
    hfss["stub_h"] = mm(spec.stub_h)
    hfss["cap_size"] = mm(spec.cap_size)
    hfss["support_z"] = mm(spec.support_z)
    add_air_region(hfss, spec)
    signal = add_signal_conductor(hfss, spec)
    reference = add_reference_ground(hfss, spec)
    add_pla_support(hfss, spec, [signal, reference])
    assign_ports(hfss, signal, reference)
    add_setup(hfss, fine=fine)
    create_reports(hfss)


def extract_complex(hfss: Hfss, expression: str) -> tuple[list[float], list[complex]]:  # type: ignore[valid-type]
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
    return [20.0 * math.log10(max(abs(v), 1e-15)) for v in values]


def score(freqs: list[float], s21_db: list[float], s11_db: list[float]) -> dict[str, Any]:
    target = 60.0
    at60 = min(range(len(freqs)), key=lambda i: abs(freqs[i] - target))
    window = [i for i, f in enumerate(freqs) if abs(f - target) <= 0.75] or list(range(len(freqs)))
    notch_idx = min(window, key=lambda i: s21_db[i])
    left = [i for i, f in enumerate(freqs) if 55 <= f <= 58]
    right = [i for i, f in enumerate(freqs) if 62 <= f <= 70]
    sideband = left + right
    side_values = sorted(s21_db[i] for i in sideband) if sideband else sorted(s21_db)
    side_median = side_values[len(side_values) // 2]
    side_best = max(side_values)
    side_worst = min(side_values)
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


def microstrip_eps_eff(trace_w: float, substrate_h: float, epsr: float = EPSR_PLA) -> float:
    u = trace_w / substrate_h
    return (epsr + 1.0) / 2.0 + (epsr - 1.0) / 2.0 / math.sqrt(1.0 + 12.0 / u)


def microstrip_z0(trace_w: float, substrate_h: float, epsr: float = EPSR_PLA) -> float:
    u = trace_w / substrate_h
    ee = microstrip_eps_eff(trace_w, substrate_h, epsr)
    if u <= 1.0:
        return 60.0 / math.sqrt(ee) * math.log(8.0 / u + 0.25 * u)
    return 120.0 * math.pi / (math.sqrt(ee) * (u + 1.393 + 0.667 * math.log(u + 1.444)))


def open_end_extension(spec: StubSpec) -> float:
    ee = microstrip_eps_eff(spec.trace_w, spec.substrate_h)
    u = spec.trace_w / spec.substrate_h
    delta_l = 0.412 * spec.substrate_h * (ee + 0.3) * (u + 0.264) / ((ee - 0.258) * (u + 0.8))
    top_hat_bonus = 0.18 * max(0.0, spec.cap_size - spec.trace_w)
    return delta_l + top_hat_bonus


def predict_tl_response(spec: StubSpec, fine: bool) -> tuple[list[float], list[float], list[float], dict[str, Any]]:
    step = 0.025 if fine else 0.1
    count = int(round((70.0 - 55.0) / step)) + 1
    freqs = [55.0 + i * step for i in range(count)]
    ee = microstrip_eps_eff(spec.trace_w, spec.substrate_h)
    zc = microstrip_z0(spec.trace_w, spec.substrate_h)
    length_m = (spec.stub_h + open_end_extension(spec)) * 1e-3
    s21_db: list[float] = []
    s11_db: list[float] = []
    for f_ghz in freqs:
        omega = 2.0 * math.pi * f_ghz * 1e9
        beta = omega * math.sqrt(ee) / C0
        alpha = beta * TAND_PLA * 0.5
        gamma_l = complex(alpha * length_m, beta * length_m)
        # Open circuit stub: Zin = Zc * coth(gamma*l) = Zc / tanh(gamma*l).
        zin = zc / complex(math.tanh(gamma_l.real), 0.0) if abs(gamma_l.imag) < 1e-12 else zc / cmath_tanh(gamma_l)
        y = 1.0 / zin
        s21 = 2.0 / (2.0 + 50.0 * y)
        s11 = -50.0 * y / (2.0 + 50.0 * y)
        s21_db.append(20.0 * math.log10(max(abs(s21), 1e-15)))
        s11_db.append(20.0 * math.log10(max(abs(s11), 1e-15)))
    prediction = {
        "model": "lossy open-circuited shunt transmission-line stub",
        "eps_eff": ee,
        "z0_stub_ohm": zc,
        "physical_stub_h_mm": spec.stub_h,
        "open_end_extension_mm": open_end_extension(spec),
        "electrical_stub_length_mm": spec.stub_h + open_end_extension(spec),
        "quarter_wave_frequency_ghz": C0 / (4.0 * math.sqrt(ee) * length_m) / 1e9,
        "dielectric_loss_tangent": TAND_PLA,
    }
    return freqs, s21_db, s11_db, prediction


def cmath_tanh(value: complex) -> complex:
    # Keep the dependency footprint tiny; Python's cmath is deliberately not
    # imported globally so the HFSS side of the script stays obvious.
    import cmath

    return cmath.tanh(value)


def plot_results(project: Path, results: list[dict[str, Any]], title: str) -> None:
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
    ax.set_ylim(-40, 1)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("S21 (dB)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    png = project.with_name(f"{project.stem}_s21.png")
    data_protocol.save_figure(fig, png, dpi=180)
    print(f"[plot] wrote {png}")


def spec_library() -> dict[str, StubSpec]:
    specs: dict[str, StubSpec] = {}
    base = [
        StubSpec(
            name="vstub_baseline_no_stub",
            stub_h=0.0,
            trace_w=0.50,
            cap_size=0.50,
            note="Through-line baseline without the vertical resonator.",
        ),
        StubSpec(
            name="vstub_h076_w050_cap050",
            stub_h=0.76,
            trace_w=0.50,
            cap_size=0.50,
            note="Direct open-stub height tuned by the quarter-wave formula with open-end extension.",
        ),
        StubSpec(
            name="vstub_h074_w050_cap065",
            stub_h=0.74,
            trace_w=0.50,
            cap_size=0.65,
            note="Moderately top-loaded direct open-stub target.",
        ),
        StubSpec(
            name="vstub_h068_w050_cap100",
            stub_h=0.68,
            trace_w=0.50,
            cap_size=1.00,
            note="Capacitively top-loaded direct open-stub target.",
        ),
        StubSpec(
            name="vstub_h100_w050_cap050",
            stub_h=1.00,
            trace_w=0.50,
            cap_size=0.50,
            note="Tall direct open-stub sweep point.",
        ),
        StubSpec(
            name="vstub_h120_w050_cap050",
            stub_h=1.20,
            trace_w=0.50,
            cap_size=0.50,
            note="Tall direct open-stub sweep point near the 2 mm package limit.",
        ),
        StubSpec(
            name="vstub_h135_w050_cap050",
            stub_h=1.35,
            trace_w=0.50,
            cap_size=0.50,
            note="Maximum-height direct open-stub sweep point inside the 2 mm package.",
        ),
        StubSpec(
            name="vstub_h086_w050_cap050",
            stub_h=0.86,
            trace_w=0.50,
            cap_size=0.50,
            note="Formula seed: 0.5 mm trace, 0.2 mm PLA substrate, near quarter-wave height.",
        ),
        StubSpec(
            name="vstub_h082_w050_cap080",
            stub_h=0.82,
            trace_w=0.50,
            cap_size=0.80,
            note="Slightly capacitively loaded open end.",
        ),
        StubSpec(
            name="vstub_h076_w050_cap110",
            stub_h=0.76,
            trace_w=0.50,
            cap_size=1.10,
            note="More top capacitance, shorter height.",
        ),
        StubSpec(
            name="vstub_h090_w050_cap050",
            stub_h=0.90,
            trace_w=0.50,
            cap_size=0.50,
            note="Higher height tolerance point.",
        ),
        StubSpec(
            name="vstub_h082_w045_cap080",
            stub_h=0.82,
            trace_w=0.45,
            cap_size=0.80,
            note="Under-extruded trace tolerance for the capacitively loaded seed.",
        ),
        StubSpec(
            name="vstub_h082_w055_cap080",
            stub_h=0.82,
            trace_w=0.55,
            cap_size=0.80,
            note="Over-extruded trace tolerance for the capacitively loaded seed.",
        ),
    ]
    for spec in base:
        specs[spec.name] = spec
    for h in (0.74, 0.78, 0.82, 0.86, 0.90, 0.94):
        name = f"vstub_sweep_h{int(round(h * 100)):03d}_w050_cap080"
        specs[name] = StubSpec(
            name=name,
            stub_h=h,
            trace_w=0.50,
            cap_size=0.80,
            note="Height sweep around the lossy quarter-wave stub target.",
        )
    return specs


SPEC_LIBRARY = spec_library()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--designs", nargs="+", choices=sorted(SPEC_LIBRARY), default=[
        "vstub_h086_w050_cap050",
        "vstub_h082_w050_cap080",
        "vstub_h076_w050_cap110",
    ])
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--graphical", action="store_true")
    parser.add_argument("--grpc-port", type=int, default=0)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--solve-only", action="store_true")
    parser.add_argument("--equivalent-only", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def write_manifest(project: Path, specs: list[StubSpec]) -> None:
    manifest = [
        {
            **asdict(spec),
            "topology": "PLA-supported microstrip through line with vertical open-ended shunt stub",
            "resonance_rule": "open stub Zin = -j Zc cot(beta*l); notch when l ~= lambda_g/4",
            "acceptance_target": "S21 notch <= -10 dB near 60 GHz, sideband median >= -4 dB, 3 dB bandwidth <= 3 GHz",
            "materials": {
                "Bambu_PLA": {"epsr_60ghz": EPSR_PLA, "loss_tangent_60ghz": TAND_PLA},
                "Electrifi_conductive_PLA": "modeled as PEC",
            },
        }
        for spec in specs
    ]
    data_protocol.write_record(project.with_name(f"{project.stem}_manifest.yaml"), manifest)


def run_equivalent(project: Path, specs: list[StubSpec], fine: bool, no_plot: bool) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for spec in specs:
        freqs, s21_db, s11_db, prediction = predict_tl_response(spec, fine=fine)
        csv_path = project.with_name(f"{spec.name}_tl_prediction_sparams.csv")
        write_csv(csv_path, freqs, s21_db, s11_db)
        metrics = score(freqs, s21_db, s11_db)
        metrics.update({"design": spec.name, "csv": str(csv_path), "spec": asdict(spec), "prediction": prediction})
        data_protocol.write_record(project.with_name(f"{spec.name}_tl_prediction_metrics.yaml"), metrics)
        print("[equivalent]", data_protocol.document({k: metrics[k] for k in metrics if k != "spec"}))
        results.append(metrics)
    summary_path = project.with_name(f"{project.stem}_tl_prediction_summary.yaml")
    data_protocol.write_progress(summary_path, results)
    if not no_plot:
        plot_results(project.with_name(f"{project.stem}_tl_prediction.aedt"), results, "3D vertical open-stub TL predictions")
    return results


def main() -> None:
    args = parse_args()
    project = Path(args.output).resolve()
    specs = [SPEC_LIBRARY[name] for name in args.designs]
    if args.equivalent_only:
        write_manifest(project, specs)
        run_equivalent(project, specs, fine=args.fine, no_plot=args.no_plot)
        return
    if Hfss is None:
        raise SystemExit(f"PyAEDT import failed. Activate metaclawsim first. Details: {_PYAEDT_IMPORT_ERROR}")

    if not args.solve_only:
        cleanup_project(project)
        write_manifest(project, specs)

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
            csv_path = project.with_name(f"{spec.name}_vertical_stub_sparams.csv")
            write_csv(csv_path, freqs, s21_db, s11_db)
            metrics = score(freqs, s21_db, s11_db)
            metrics.update({"design": spec.name, "project": str(project), "csv": str(csv_path), "spec": asdict(spec)})
            data_protocol.write_record(project.with_name(f"{spec.name}_vertical_stub_metrics.yaml"), metrics)
            print("[result]", data_protocol.document({k: metrics[k] for k in metrics if k != "spec"}))
            results.append(metrics)
            data_protocol.write_progress(summary_path, results)
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=not bool(grpc_port))
        except Exception:
            pass
    if not args.no_plot:
        plot_results(project, results, "HFSS PLA-supported vertical open-stub notch filters")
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
