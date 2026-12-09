"""Build and solve matched PLA-supported helical S11 resonators at 60 GHz.

The earlier PLA-supported helix had the right physics but not the right port
match: its reactance crossed zero near 60 GHz while its real impedance was only
about 5 ohms, so a direct 50-ohm one-port produced a shallow S11 dip.  This
script keeps the printable helix and adds a physical printed matching section
between the 50-ohm port and the low-impedance helix.

All dimensions are millimeters.  Conductive PLA is modeled as PEC and the
surrounding printable support is Bambu PLA, epsr=2.57 and tan(delta)=0.015 at
60 GHz.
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
    raise SystemExit(f"PyAEDT import failed. Activate metaclawsim first. Details: {exc}") from exc

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

from sharp_3d_resonators import Box, create_box, mm, seed_materials, set_units  # noqa: E402
from solve_and_score import coerce_ghz, solution_complex_values  # noqa: E402



TARGET_GHZ = 60.0
Z0 = 50.0


@dataclass(frozen=True)
class MatchedHelixSpec:
    name: str
    radius: float = 0.60
    turns: float = 1.45
    height: float = 1.00
    trace_d: float = 0.50
    cap_size: float = 1.60
    cap_gap: float = 0.45
    cap_t: float = 0.12
    z_start: float = 0.35
    ref_plate_t: float = 0.08
    transformer_l: float = 0.85
    transformer_w: float = 1.10
    feed_pad_l: float = 0.70
    feed_pad_w: float = 0.90
    support_z: float = 2.00
    air_margin: float = 1.4
    note: str = ""

    @property
    def theta_end(self) -> float:
        return 2.0 * math.pi * self.turns

    @property
    def z_end(self) -> float:
        return self.z_start + self.height

    @property
    def pitch(self) -> float:
        return self.height / self.turns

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
    def input_x0(self) -> float:
        sx, _, _ = self.start_point
        return sx - self.transformer_l - self.feed_pad_l

    @property
    def support_x(self) -> float:
        sx, _, _ = self.start_point
        ex, _, _ = self.end_point
        min_x = min(self.input_x0, ex - self.cap_size / 2, -self.radius - self.trace_d / 2)
        max_x = max(sx + self.trace_d / 2, ex + self.cap_size / 2, self.radius + self.trace_d / 2)
        return max(3.8, (max_x - min_x) + 1.0)

    @property
    def support_y(self) -> float:
        _, ey, _ = self.end_point
        cap_extent = abs(ey) + self.cap_size / 2
        return max(3.2, self.transformer_w + 1.2, 2.0 * cap_extent + 1.2)

    @property
    def min_printable_feature_mm(self) -> float:
        return min(self.trace_d, self.feed_pad_w, self.transformer_w, self.ref_plate_t)


def cleanup_project(path: Path) -> None:
    data_protocol.prepare_project(path)


def unite_or_first(hfss: Hfss, names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    try:
        result = hfss.modeler.unite(names, keep_originals=False)
        if isinstance(result, str):
            return result
    except Exception:
        pass
    return names[0]


def create_helix_polyline(hfss: Hfss, spec: MatchedHelixSpec) -> str:
    segments_per_turn = 44
    count = max(16, int(math.ceil(spec.turns * segments_per_turn)))
    points: list[list[str]] = []
    for i in range(count + 1):
        u = i / count
        theta = spec.theta_end * u
        points.append(
            [
                mm(spec.radius * math.cos(theta)),
                mm(spec.radius * math.sin(theta)),
                mm(spec.z_start + spec.height * u),
            ]
        )
    helix = hfss.modeler.create_polyline(
        points=points,
        segment_type="Line",
        cover_surface=False,
        close_surface=False,
        name="cond_signal_helix",
        material="pec",
        xsection_type="Circle",
        xsection_width=mm(spec.trace_d),
        xsection_num_seg=10,
        xsection_bend_type="Curved",
    )
    if helix in (None, False):
        raise RuntimeError(f"HFSS failed to create helix polyline for {spec.name}")
    try:
        helix.color = (230, 75, 40)
        helix.transparency = 0.05
        helix.solve_inside = False
    except Exception:
        pass
    return "cond_signal_helix"


def add_signal_conductor(hfss: Hfss, spec: MatchedHelixSpec) -> str:
    sx, sy, sz = spec.start_point
    ex, ey, ez = spec.end_point
    signal_z0 = sz - spec.trace_d / 2
    overlap = 0.08
    names = [create_helix_polyline(hfss, spec)]
    boxes = [
        Box(
            "cond_signal_feed_pad",
            "pec",
            spec.input_x0,
            -spec.feed_pad_w / 2,
            signal_z0,
            spec.feed_pad_l + overlap,
            spec.feed_pad_w,
            spec.trace_d,
            (230, 75, 40),
            0.05,
            solve_inside=False,
        ),
        Box(
            "cond_signal_lowz_transformer",
            "pec",
            sx - spec.transformer_l - overlap,
            -spec.transformer_w / 2,
            signal_z0,
            spec.transformer_l + 2 * overlap,
            spec.transformer_w,
            spec.trace_d,
            (230, 75, 40),
            0.05,
            solve_inside=False,
        ),
        Box(
            "cond_signal_helix_start_blend",
            "pec",
            sx - 0.30,
            sy - 0.30,
            signal_z0,
            0.60,
            0.60,
            spec.trace_d,
            (230, 75, 40),
            0.05,
            solve_inside=False,
        ),
        Box(
            "cond_signal_top_cap",
            "pec",
            ex - spec.cap_size / 2,
            ey - spec.cap_size / 2,
            ez,
            spec.cap_size,
            spec.cap_size,
            spec.cap_t,
            (230, 75, 40),
            0.05,
            solve_inside=False,
        ),
    ]
    for box in boxes:
        create_box(hfss, box)
        names.append(box.name)
    return unite_or_first(hfss, names)


def add_reference_conductor(hfss: Hfss, spec: MatchedHelixSpec) -> str:
    half_x = spec.support_x / 2
    half_y = spec.support_y / 2
    ex, ey, _ = spec.end_point
    ref_size = spec.cap_size + 0.18
    post_w = 0.18
    post_x = ex + ref_size / 2 - post_w
    post_y = half_y - 0.30
    top_plate_y1 = ey + ref_size / 2
    bridge_dy = max(post_w, post_y - top_plate_y1 + post_w)
    boxes = [
        Box(
            "cond_ref_bottom_ground",
            "pec",
            -half_x,
            -half_y,
            -spec.ref_plate_t,
            spec.support_x,
            spec.support_y,
            spec.ref_plate_t,
            (55, 55, 60),
            0.08,
            solve_inside=False,
        ),
        Box(
            "cond_ref_top_plate",
            "pec",
            ex - ref_size / 2,
            ey - ref_size / 2,
            spec.ref_z,
            ref_size,
            ref_size,
            spec.ref_plate_t,
            (55, 55, 60),
            0.08,
            solve_inside=False,
        ),
        Box(
            "cond_ref_side_post",
            "pec",
            post_x,
            post_y,
            -spec.ref_plate_t,
            post_w,
            post_w,
            spec.ref_z + 2 * spec.ref_plate_t,
            (55, 55, 60),
            0.08,
            solve_inside=False,
        ),
        Box(
            "cond_ref_top_bridge",
            "pec",
            post_x,
            top_plate_y1,
            spec.ref_z,
            post_w,
            bridge_dy,
            spec.ref_plate_t,
            (55, 55, 60),
            0.08,
            solve_inside=False,
        ),
    ]
    for box in boxes:
        create_box(hfss, box)
    return unite_or_first(hfss, [box.name for box in boxes])


def add_pla_support(hfss: Hfss, spec: MatchedHelixSpec, conductor_names: list[str]) -> None:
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


def add_air_region(hfss: Hfss, spec: MatchedHelixSpec) -> None:
    create_box(
        hfss,
        Box(
            "air_region",
            "air",
            -spec.support_x / 2 - spec.air_margin,
            -spec.support_y / 2 - spec.air_margin,
            -spec.air_margin,
            spec.support_x + 2 * spec.air_margin,
            spec.support_y + 2 * spec.air_margin,
            spec.support_z + 2 * spec.air_margin,
            (180, 220, 255),
            0.90,
        ),
    )
    try:
        hfss.assign_radiation_boundary_to_objects("air_region", name="Radiation_AirRegion")
    except Exception:
        hfss.odesign.GetModule("BoundarySetup").AssignRadiation(["NAME:Radiation_AirRegion", "Objects:=", ["air_region"]])


def assign_port(hfss: Hfss, signal_name: str, reference_name: str) -> None:
    port = hfss.circuit_port(
        assignment=signal_name,
        reference=reference_name,
        port_location=hfss.axis_directions.ZNeg,
        impedance=Z0,
        name="Port1",
        renormalize=True,
        renorm_impedance=str(int(Z0)),
        deembed=False,
    )
    if port in (None, False):
        raise RuntimeError("HFSS failed to assign Port1")


def add_setup(hfss: Hfss, fine: bool) -> None:
    hfss["center_freq"] = "60GHz"
    setup = hfss.create_setup("Setup60GHz")
    setup.props["Frequency"] = "center_freq"
    setup.props["MaxDeltaS"] = 0.004 if fine else 0.008
    setup.props["MaximumPasses"] = 18 if fine else 14
    setup.props["MinimumPasses"] = 4
    setup.props["MinimumConvergedPasses"] = 2
    setup.props["PercentRefinement"] = 30
    setup.props["BasisOrder"] = 1
    try:
        setup.update()
    except Exception:
        pass
    step = 0.025 if fine else 0.10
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
        ("dB(S(Port1,Port1))", "S11_dB"),
        ("re(Z(Port1,Port1))", "Zin_R_ohm"),
        ("im(Z(Port1,Port1))", "Zin_X_ohm"),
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


def build_design(hfss: Hfss, spec: MatchedHelixSpec, fine: bool) -> None:
    set_units(hfss)
    hfss.solution_type = "Modal"
    seed_materials(hfss, fill_epsr=3.0, fill_tand=0.02)
    hfss["helix_radius"] = mm(spec.radius)
    hfss["helix_turns"] = str(spec.turns)
    hfss["helix_height"] = mm(spec.height)
    hfss["trace_d"] = mm(spec.trace_d)
    hfss["cap_gap"] = mm(spec.cap_gap)
    hfss["cap_size"] = mm(spec.cap_size)
    hfss["transformer_l"] = mm(spec.transformer_l)
    hfss["transformer_w"] = mm(spec.transformer_w)
    add_air_region(hfss, spec)
    signal = add_signal_conductor(hfss, spec)
    reference = add_reference_conductor(hfss, spec)
    add_pla_support(hfss, spec, [signal, reference])
    assign_port(hfss, signal, reference)
    add_setup(hfss, fine=fine)
    create_reports(hfss)


def extract_complex_s11(hfss: Hfss) -> tuple[list[float], list[complex]]:
    setup_sweep = "Setup60GHz : Sweep55_70GHz"
    expression = "S(Port1,Port1)"
    solution = hfss.post.get_solution_data(
        expressions=[expression],
        setup_sweep_name=setup_sweep,
        domain="Sweep",
        primary_sweep_variable="Freq",
        report_category="Modal Solution Data",
    )
    if solution in (None, False):
        raise RuntimeError("HFSS returned no solution data for S11")
    freqs = coerce_ghz([float(v) for v in solution.primary_sweep_values])
    return freqs, solution_complex_values(hfss, solution, expression, setup_sweep)


def s_to_z(s11: complex) -> complex:
    denom = 1.0 - s11
    if abs(denom) < 1e-12:
        return complex(float("inf"), float("inf"))
    return Z0 * (1.0 + s11) / denom


def db(values: list[complex]) -> list[float]:
    return [20.0 * math.log10(max(abs(value), 1e-15)) for value in values]


def local_minima(freqs: list[float], values: list[float]) -> list[tuple[float, float]]:
    minima: list[tuple[float, float]] = []
    for i in range(1, len(values) - 1):
        if values[i] <= values[i - 1] and values[i] <= values[i + 1]:
            minima.append((freqs[i], values[i]))
    return minima


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    pos = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return ordered[pos]


def score_s11(freqs: list[float], s11: list[complex]) -> dict[str, Any]:
    s11_db = db(s11)
    target_idx = min(range(len(freqs)), key=lambda i: abs(freqs[i] - TARGET_GHZ))
    search = [i for i, f in enumerate(freqs) if 55.0 <= f <= 70.0] or list(range(len(freqs)))
    notch_idx = min(search, key=lambda i: s11_db[i])
    target_window = [i for i, f in enumerate(freqs) if abs(f - TARGET_GHZ) <= 0.35] or [target_idx]
    target_notch_idx = min(target_window, key=lambda i: s11_db[i])
    sideband = [i for i, f in enumerate(freqs) if 55.0 <= f <= 58.5 or 61.5 <= f <= 70.0]
    side_values = [s11_db[i] for i in sideband] if sideband else s11_db
    side_median = percentile(side_values, 0.50)
    side_p10 = percentile(side_values, 0.10)
    side_worst = min(side_values)
    threshold_3db = s11_db[notch_idx] + 3.0
    lo = notch_idx
    while lo > 0 and s11_db[lo - 1] <= threshold_3db:
        lo -= 1
    hi = notch_idx
    while hi < len(freqs) - 1 and s11_db[hi + 1] <= threshold_3db:
        hi += 1
    bw_3db = freqs[hi] - freqs[lo] if hi > lo else None
    below_10_outside = sum(1 for f, value in zip(freqs, s11_db) if abs(f - TARGET_GHZ) > 1.0 and 55.0 <= f <= 70.0 and value <= -10.0)
    extra_deep_minima = [
        {"freq_ghz": f, "s11_db": value}
        for f, value in local_minima(freqs, s11_db)
        if abs(f - TARGET_GHZ) > 1.0 and 55.0 <= f <= 70.0 and value <= -8.0
    ]
    zin_at_target = s_to_z(s11[target_idx])
    zin_at_notch = s_to_z(s11[notch_idx])
    return {
        "s11_db_at_60": s11_db[target_idx],
        "zin_r_at_60_ohm": zin_at_target.real,
        "zin_x_at_60_ohm": zin_at_target.imag,
        "global_notch_freq_ghz": freqs[notch_idx],
        "global_notch_s11_db": s11_db[notch_idx],
        "target_window_notch_freq_ghz": freqs[target_notch_idx],
        "target_window_notch_s11_db": s11_db[target_notch_idx],
        "zin_r_at_global_notch_ohm": zin_at_notch.real,
        "zin_x_at_global_notch_ohm": zin_at_notch.imag,
        "s11_3db_notch_bandwidth_ghz": bw_3db,
        "s11_q_from_3db": freqs[notch_idx] / bw_3db if bw_3db and bw_3db > 0 else None,
        "sideband_median_s11_db": side_median,
        "sideband_p10_s11_db": side_p10,
        "sideband_worst_s11_db": side_worst,
        "notch_depth_vs_sideband_median_db": side_median - s11_db[notch_idx],
        "outside_target_points_below_minus10_db": below_10_outside,
        "outside_target_local_minima_below_minus8_db": extra_deep_minima,
        "passes_single_60ghz_s11_notch": (
            abs(freqs[notch_idx] - TARGET_GHZ) <= 0.25
            and s11_db[notch_idx] <= -10.0
            and side_median >= -3.5
            and side_median - s11_db[notch_idx] >= 8.0
            and below_10_outside == 0
            and len(extra_deep_minima) == 0
            and (bw_3db is None or bw_3db <= 3.0)
        ),
    }


def write_csv(path: Path, freqs: list[float], s11: list[complex]) -> None:
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Frequency_GHz", "re(S11)", "im(S11)", "dB(S11)", "Zin_R_ohm", "Zin_X_ohm", "abs_Zin_ohm"])
        for freq, value in zip(freqs, s11):
            zin = s_to_z(value)
            writer.writerow([freq, value.real, value.imag, 20.0 * math.log10(max(abs(value), 1e-15)), zin.real, zin.imag, abs(zin)])


def plot_results(project: Path, results: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[plot] matplotlib unavailable: {exc}")
        return
    if not results:
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for item in results:
        freqs: list[float] = []
        s11_db: list[float] = []
        with Path(item["csv"]).open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                freqs.append(float(row["Frequency_GHz"]))
                s11_db.append(float(row["dB(S11)"]))
        ax.plot(freqs, s11_db, label=item["design"])
    ax.axvline(TARGET_GHZ, color="black", lw=0.8, ls=":")
    ax.axhline(-10.0, color="black", lw=0.8, ls="--", alpha=0.35)
    ax.axhspan(-3.5, 0.5, color="green", alpha=0.04)
    ax.set_xlim(55, 70)
    ax.set_ylim(-35, 1)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("S11 (dB)")
    ax.set_title("PLA-supported matched helix one-port S11 sweep")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    png = project.with_name(f"{project.stem}_s11.png")
    data_protocol.save_figure(fig, png, dpi=180)
    print(f"[plot] wrote {png}")


def spec_library() -> dict[str, MatchedHelixSpec]:
    specs: list[MatchedHelixSpec] = []
    seeds = [
        (0.75, 0.80, 1.60, 0.45),
        (0.80, 0.90, 1.60, 0.45),
        (0.85, 1.00, 1.60, 0.45),
        (0.90, 1.10, 1.60, 0.45),
        (0.95, 1.20, 1.60, 0.45),
        (1.00, 1.35, 1.60, 0.45),
        (0.85, 1.10, 1.50, 0.45),
        (0.85, 1.10, 1.70, 0.45),
        (0.85, 1.10, 1.60, 0.40),
        (0.85, 1.10, 1.60, 0.50),
    ]
    for length, width, cap, gap in seeds:
        specs.append(
            MatchedHelixSpec(
                name=f"mhelix_l{int(round(length * 100)):03d}_w{int(round(width * 100)):03d}_c{int(round(cap * 100)):03d}_g{int(round(gap * 100)):03d}",
                transformer_l=length,
                transformer_w=width,
                feed_pad_w=max(0.70, min(width, 1.10)),
                cap_size=cap,
                cap_gap=gap,
                note=(
                    f"Matched helix with {length:.2f} mm long x {width:.2f} mm wide low-Z "
                    f"printed transformer, cap {cap:.2f} mm, gap {gap:.2f} mm."
                ),
            )
        )
    return {spec.name: spec for spec in specs}


SPEC_LIBRARY = spec_library()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--designs", nargs="+", choices=sorted(SPEC_LIBRARY), default=[
        "mhelix_l075_w080_c160_g045",
        "mhelix_l080_w090_c160_g045",
        "mhelix_l085_w100_c160_g045",
        "mhelix_l090_w110_c160_g045",
        "mhelix_l095_w120_c160_g045",
        "mhelix_l100_w135_c160_g045",
        "mhelix_l085_w110_c150_g045",
        "mhelix_l085_w110_c170_g045",
        "mhelix_l085_w110_c160_g040",
        "mhelix_l085_w110_c160_g050",
    ])
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--grpc-port", type=int, default=0)
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project = Path(args.output).resolve()
    specs = [SPEC_LIBRARY[name] for name in args.designs]
    cleanup_project(project)
    grpc_port = int(args.grpc_port or 0)
    if grpc_port:
        pyaedt_settings.use_grpc_api = True
        os.environ["METACLAW_AEDT_GRPC_PORT"] = str(grpc_port)
    manifest = [
        {
            **asdict(spec),
            "support_x_mm": spec.support_x,
            "support_y_mm": spec.support_y,
            "support_z_mm": spec.support_z,
            "topology": "PLA-supported one-port helical LC resonator with printed low-Z matching transformer",
            "printability_note": "Helix bead is 0.50 mm; matching strip is wider than one nozzle line; minimum PEC plate thickness is 0.08 mm in the HFSS model and should be printed as at least one conductive layer.",
        }
        for spec in specs
    ]
    data_protocol.write_record(project.with_name(f"{project.stem}_manifest.yaml"), manifest)

    hfss = Hfss(
        project=str(project),
        design=specs[0].name,
        solution_type="Modal",
        new_desktop=not bool(grpc_port),
        non_graphical=False if grpc_port else True,
        close_on_exit=False,
        remove_lock=True,
        machine="127.0.0.1" if grpc_port else "",
        port=grpc_port,
    )
    results: list[dict[str, Any]] = []
    try:
        for idx, spec in enumerate(specs):
            if idx:
                hfss.insert_design(spec.name, solution_type="DrivenModal")
            hfss.set_active_design(spec.name)
            print(f"[build] {spec.name}: {spec.note}")
            build_design(hfss, spec, args.fine)
        hfss.save_project(str(project))
        print(f"[build] saved AEDT: {project}")
        for spec in specs:
            hfss.set_active_design(spec.name)
            ok = bool(hfss.analyze_setup("Setup60GHz", cores=args.cores, blocking=True))
            if not ok:
                raise RuntimeError(f"HFSS analyze_setup failed for {spec.name}")
            freqs, s11 = extract_complex_s11(hfss)
            csv_path = project.with_name(f"{spec.name}_matched_helix_s11.csv")
            write_csv(csv_path, freqs, s11)
            metrics = score_s11(freqs, s11)
            metrics.update({"design": spec.name, "project": str(project), "csv": str(csv_path), "spec": asdict(spec)})
            data_protocol.write_record(project.with_name(f"{spec.name}_matched_helix_metrics.yaml"), metrics)
            print("[result]", data_protocol.document({k: metrics[k] for k in metrics if k != "spec"}))
            results.append(metrics)
            data_protocol.write_progress(project.with_name(f"{project.stem}_solve_summary.yaml"), results)
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=not bool(grpc_port))
        except Exception:
            pass
    if not args.no_plot:
        plot_results(project, results)
    if results:
        best = sorted(
            results,
            key=lambda item: (
                not item["passes_single_60ghz_s11_notch"],
                abs(item["global_notch_freq_ghz"] - TARGET_GHZ),
                -item["notch_depth_vs_sideband_median_db"],
                item["global_notch_s11_db"],
            ),
        )[0]
        print("[best]", data_protocol.document({k: best[k] for k in best if k != "spec"}))


if __name__ == "__main__":
    main()
