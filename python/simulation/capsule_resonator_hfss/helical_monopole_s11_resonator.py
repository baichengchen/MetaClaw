"""Build and solve printable PLA-supported helical S11 resonators.

This is the pragmatic helix branch for a useful one-port notch: the structure
uses a small floating square helix over a conductive reference plane, with a
separate 0.50 mm printable feed probe placed near the helix.  The probe is
driven against the ground plane through a circuit port, while the helix is only
proximity coupled.  This keeps the off-resonance input reflective instead of
turning the whole 55-70 GHz span into a broadband matched antenna input.

The target behavior is a single deep S11 notch at 60 GHz with reflective
sidebands.  Conductive PLA is modeled as PEC.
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
class HelicalMonopoleSpec:
    name: str
    radius: float
    turns: float
    height: float
    trace_d: float = 0.50
    trace_z: float = 0.35
    substrate_h: float = 0.20
    ground_t: float = 0.20
    ground_xy: float = 3.20
    cap_size: float = 0.00
    cap_t: float = 0.12
    feed_gap: float = 0.30
    feed_w: float = 0.50
    feed_h: float = 0.70
    shield_xy: float = 0.00
    shield_wall_t: float = 0.50
    support_xy: float = 4.20
    support_z: float = 2.00
    air_margin: float = 1.5
    note: str = ""

    @property
    def z_start(self) -> float:
        return self.substrate_h + self.trace_z / 2

    @property
    def z_end(self) -> float:
        return self.z_start + self.height

    @property
    def theta_end(self) -> float:
        return 2.0 * math.pi * self.turns

    @property
    def start_point(self) -> tuple[float, float, float]:
        return (self.radius, -self.radius, self.z_start)

    @property
    def end_point(self) -> tuple[float, float, float]:
        x, y = square_helix_xy(self.radius, 4.0 * self.turns)
        return (x, y, self.z_end)

    @property
    def pitch(self) -> float:
        return self.height / self.turns if self.turns else float("inf")

    @property
    def centerline_length(self) -> float:
        return math.sqrt((8.0 * self.radius * self.turns) ** 2 + self.height**2)

    @property
    def outer_diameter(self) -> float:
        return 2.0 * self.radius + self.trace_d

    @property
    def min_printable_feature_mm(self) -> float:
        return min(self.trace_d, self.trace_z, self.substrate_h, self.ground_t, self.cap_t if self.cap_size else self.trace_d)


def cleanup_project(path: Path) -> None:
    data_protocol.prepare_project(path)


def square_helix_xy(radius: float, quarter_turns: float) -> tuple[float, float]:
    phase = quarter_turns % 4.0
    if phase <= 1.0:
        return radius, -radius + 2.0 * radius * phase
    if phase <= 2.0:
        return radius - 2.0 * radius * (phase - 1.0), radius
    if phase <= 3.0:
        return -radius, radius - 2.0 * radius * (phase - 2.0)
    return -radius + 2.0 * radius * (phase - 3.0), -radius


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


def create_helix_polyline(hfss: Hfss, spec: HelicalMonopoleSpec) -> str:
    total_q = 4.0 * spec.turns
    q_points = [float(i) for i in range(int(math.floor(total_q)) + 1)]
    if not q_points or q_points[-1] < total_q:
        q_points.append(total_q)
    t = spec.trace_d
    tz = spec.trace_z
    names: list[str] = []
    for idx in range(1, len(q_points)):
        q0 = q_points[idx - 1]
        q1 = q_points[idx]
        x0, y0 = square_helix_xy(spec.radius, q0)
        x1, y1 = square_helix_xy(spec.radius, q1)
        z0 = spec.z_start + spec.height * (q0 / total_q)
        z1 = spec.z_start + spec.height * (q1 / total_q)
        if abs(x1 - x0) >= abs(y1 - y0):
            seg = Box(
                f"cond_signal_helix_h{idx:02d}",
                "pec",
                min(x0, x1) - t / 2,
                y0 - t / 2,
                z0 - tz / 2,
                abs(x1 - x0) + t,
                t,
                tz,
                (225, 75, 40),
                0.05,
                solve_inside=False,
            )
        else:
            seg = Box(
                f"cond_signal_helix_h{idx:02d}",
                "pec",
                x0 - t / 2,
                min(y0, y1) - t / 2,
                z0 - tz / 2,
                t,
                abs(y1 - y0) + t,
                tz,
                (225, 75, 40),
                0.05,
                solve_inside=False,
            )
        create_box(hfss, seg)
        names.append(seg.name)
        via = Box(
            f"cond_signal_helix_v{idx:02d}",
            "pec",
            x1 - t / 2,
            y1 - t / 2,
            min(z0, z1) - tz / 2,
            t,
            t,
            abs(z1 - z0) + tz,
            (225, 75, 40),
            0.05,
            solve_inside=False,
        )
        create_box(hfss, via)
        names.append(via.name)
    united = unite_or_first(hfss, names)
    try:
        obj = hfss.modeler[united]
        obj.name = "cond_signal_helix"
    except Exception:
        return united
    return "cond_signal_helix"


def add_signal_caps(hfss: Hfss, spec: HelicalMonopoleSpec) -> list[str]:
    ex, ey, ez = spec.end_point
    names: list[str] = []
    if spec.cap_size > 0:
        create_box(
            hfss,
            Box(
                "cond_signal_top_hat",
                "pec",
                ex - spec.cap_size / 2,
                ey - spec.cap_size / 2,
                ez,
                spec.cap_size,
                spec.cap_size,
                spec.cap_t,
                (225, 75, 40),
                0.05,
                solve_inside=False,
            )
        )
        names.append("cond_signal_top_hat")
    return names


def add_reference_ground(hfss: Hfss, spec: HelicalMonopoleSpec) -> str:
    ground_xy = max(spec.ground_xy, spec.shield_xy)
    create_box(
        hfss,
        Box(
            "cond_reference_ground",
            "pec",
            -ground_xy / 2,
            -ground_xy / 2,
            -spec.ground_t,
            ground_xy,
            ground_xy,
            spec.ground_t,
            (55, 55, 60),
            0.08,
            solve_inside=False,
        ),
    )
    return "cond_reference_ground"


def add_conductive_cup(hfss: Hfss, spec: HelicalMonopoleSpec) -> list[str]:
    if spec.shield_xy <= 0:
        return []
    half = spec.shield_xy / 2
    wall = spec.shield_wall_t
    z0 = 0.0
    z = spec.support_z
    cup = [
        Box("cond_cup_left_wall", "pec", -half, -half, z0, wall, spec.shield_xy, z, (70, 70, 75), 0.07, solve_inside=False),
        Box("cond_cup_right_wall", "pec", half - wall, -half, z0, wall, spec.shield_xy, z, (70, 70, 75), 0.07, solve_inside=False),
        Box("cond_cup_front_wall", "pec", -half + wall, -half, z0, spec.shield_xy - 2 * wall, wall, z, (70, 70, 75), 0.07, solve_inside=False),
        Box("cond_cup_back_wall", "pec", -half + wall, half - wall, z0, spec.shield_xy - 2 * wall, wall, z, (70, 70, 75), 0.07, solve_inside=False),
    ]
    for wall_box in cup:
        create_box(hfss, wall_box)
    return [box.name for box in cup]


def add_proximity_feed(hfss: Hfss, spec: HelicalMonopoleSpec) -> str:
    """Small printable probe beside the first helix leg, not touching it."""
    sx, sy, _ = spec.start_point
    feed_x0 = sx + spec.trace_d / 2 + spec.feed_gap
    feed_z0 = spec.substrate_h
    create_box(
        hfss,
        Box(
            "cond_feed_probe",
            "pec",
            feed_x0,
            sy - spec.feed_w / 2,
            feed_z0,
            spec.feed_w,
            spec.feed_w,
            spec.feed_h,
            (245, 120, 55),
            0.05,
            solve_inside=False,
        ),
    )
    return "cond_feed_probe"


def create_pla_support_block(hfss: Hfss, spec: HelicalMonopoleSpec) -> None:
    half = spec.support_xy / 2
    feed_extent = spec.radius + spec.trace_d / 2 + spec.feed_gap + spec.feed_w
    shield_clearance = spec.shield_xy + 0.40 if spec.shield_xy > 0 else 0.0
    clearance = max(spec.outer_diameter, spec.cap_size, 2.0 * feed_extent, shield_clearance, 1.25) + 0.35
    void_half = min(clearance / 2, half - 0.35)
    walls = [
        Box("pla_wall_left", "Bambu_PLA", -half, -half, 0.0, half - void_half, spec.support_xy, spec.support_z, (235, 210, 120), 0.62),
        Box("pla_wall_right", "Bambu_PLA", void_half, -half, 0.0, half - void_half, spec.support_xy, spec.support_z, (235, 210, 120), 0.62),
        Box("pla_wall_front", "Bambu_PLA", -void_half, -half, 0.0, 2 * void_half, half - void_half, spec.support_z, (235, 210, 120), 0.62),
        Box("pla_wall_back", "Bambu_PLA", -void_half, void_half, 0.0, 2 * void_half, half - void_half, spec.support_z, (235, 210, 120), 0.62),
    ]
    for wall in walls:
        create_box(hfss, wall)


def subtract_pla_support(hfss: Hfss, conductor_names: list[str]) -> None:
    return


def add_air_region(hfss: Hfss, spec: HelicalMonopoleSpec) -> None:
    side = spec.support_xy + 2 * spec.air_margin
    create_box(
        hfss,
        Box(
            "air_region",
            "air",
            -side / 2,
            -side / 2,
            -spec.air_margin,
            side,
            side,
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


def add_setup(
    hfss: Hfss,
    fine: bool,
    start_ghz: float = 55.0,
    stop_ghz: float = 70.0,
    step_ghz: float | None = None,
    sweep_type: str = "Interpolating",
) -> None:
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
    step = step_ghz if step_ghz is not None else (0.025 if fine else 0.10)
    hfss.create_linear_step_sweep(
        setup="Setup60GHz",
        unit="GHz",
        start_frequency=start_ghz,
        stop_frequency=stop_ghz,
        step_size=step,
        name="Sweep55_70GHz",
        sweep_type=sweep_type,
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


def build_design(
    hfss: Hfss,
    spec: HelicalMonopoleSpec,
    fine: bool,
    start_ghz: float = 55.0,
    stop_ghz: float = 70.0,
    step_ghz: float | None = None,
    sweep_type: str = "Interpolating",
) -> None:
    set_units(hfss)
    hfss.solution_type = "Modal"
    seed_materials(hfss, fill_epsr=3.0, fill_tand=0.02)
    hfss["helix_radius"] = mm(spec.radius)
    hfss["helix_turns"] = str(spec.turns)
    hfss["helix_height"] = mm(spec.height)
    hfss["trace_d"] = mm(spec.trace_d)
    hfss["wire_length"] = mm(spec.centerline_length)
    add_air_region(hfss, spec)
    reference = add_reference_ground(hfss, spec)
    cup_names = add_conductive_cup(hfss, spec)
    feed = add_proximity_feed(hfss, spec)
    cap_names = add_signal_caps(hfss, spec)
    create_pla_support_block(hfss, spec)
    signal = [create_helix_polyline(hfss, spec)] + cap_names
    subtract_pla_support(hfss, signal + [feed, reference] + cup_names)
    assign_port(hfss, feed, reference)
    add_setup(hfss, fine=fine, start_ghz=start_ghz, stop_ghz=stop_ghz, step_ghz=step_ghz, sweep_type=sweep_type)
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
    freqs = coerce_ghz([float(value) for value in solution.primary_sweep_values])
    return freqs, solution_complex_values(hfss, solution, expression, setup_sweep)


def s_to_z(s11: complex) -> complex:
    denom = 1.0 - s11
    if abs(denom) < 1e-12:
        return complex(float("inf"), float("inf"))
    return Z0 * (1.0 + s11) / denom


def s_db(values: list[complex]) -> list[float]:
    return [20.0 * math.log10(max(abs(value), 1e-15)) for value in values]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return ordered[idx]


def local_minima(freqs: list[float], values: list[float]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for i in range(1, len(values) - 1):
        if values[i] <= values[i - 1] and values[i] <= values[i + 1]:
            out.append((freqs[i], values[i]))
    return out


def score_s11(freqs: list[float], s11: list[complex]) -> dict[str, Any]:
    values = s_db(s11)
    target_idx = min(range(len(freqs)), key=lambda i: abs(freqs[i] - TARGET_GHZ))
    search = [i for i, freq in enumerate(freqs) if 55.0 <= freq <= 70.0] or list(range(len(freqs)))
    notch_idx = min(search, key=lambda i: values[i])
    target_window = [i for i, freq in enumerate(freqs) if abs(freq - TARGET_GHZ) <= 0.35] or [target_idx]
    target_notch_idx = min(target_window, key=lambda i: values[i])
    sideband = [i for i, freq in enumerate(freqs) if 55.0 <= freq <= 58.5 or 61.5 <= freq <= 70.0]
    side_values = [values[i] for i in sideband] if sideband else values
    threshold = values[notch_idx] + 3.0
    lo = notch_idx
    while lo > 0 and values[lo - 1] <= threshold:
        lo -= 1
    hi = notch_idx
    while hi < len(freqs) - 1 and values[hi + 1] <= threshold:
        hi += 1
    bw = freqs[hi] - freqs[lo] if hi > lo else None
    outside_minus10 = sum(1 for freq, value in zip(freqs, values) if abs(freq - TARGET_GHZ) > 1.0 and 55.0 <= freq <= 70.0 and value <= -10.0)
    extra_minima = [
        {"freq_ghz": freq, "s11_db": value}
        for freq, value in local_minima(freqs, values)
        if abs(freq - TARGET_GHZ) > 1.0 and 55.0 <= freq <= 70.0 and value <= -8.0
    ]
    zin_target = s_to_z(s11[target_idx])
    zin_notch = s_to_z(s11[notch_idx])
    side_median = percentile(side_values, 0.50)
    side_p10 = percentile(side_values, 0.10)
    return {
        "s11_db_at_60": values[target_idx],
        "zin_r_at_60_ohm": zin_target.real,
        "zin_x_at_60_ohm": zin_target.imag,
        "global_notch_freq_ghz": freqs[notch_idx],
        "global_notch_s11_db": values[notch_idx],
        "target_window_notch_freq_ghz": freqs[target_notch_idx],
        "target_window_notch_s11_db": values[target_notch_idx],
        "zin_r_at_global_notch_ohm": zin_notch.real,
        "zin_x_at_global_notch_ohm": zin_notch.imag,
        "s11_3db_notch_bandwidth_ghz": bw,
        "s11_q_from_3db": freqs[notch_idx] / bw if bw and bw > 0 else None,
        "sideband_median_s11_db": side_median,
        "sideband_p10_s11_db": side_p10,
        "sideband_worst_s11_db": min(side_values),
        "notch_depth_vs_sideband_median_db": side_median - values[notch_idx],
        "outside_target_points_below_minus10_db": outside_minus10,
        "outside_target_local_minima_below_minus8_db": extra_minima,
        "passes_single_60ghz_s11_notch": (
            abs(freqs[notch_idx] - TARGET_GHZ) <= 0.25
            and values[notch_idx] <= -10.0
            and side_median >= -3.5
            and side_median - values[notch_idx] >= 8.0
            and outside_minus10 == 0
            and len(extra_minima) == 0
            and (bw is None or bw <= 3.0)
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
        values: list[float] = []
        with Path(item["csv"]).open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                freqs.append(float(row["Frequency_GHz"]))
                values.append(float(row["dB(S11)"]))
        ax.plot(freqs, values, label=item["design"])
    ax.axvline(TARGET_GHZ, color="black", lw=0.8, ls=":")
    ax.axhline(-10.0, color="black", lw=0.8, ls="--", alpha=0.35)
    ax.axhspan(-3.5, 0.5, color="green", alpha=0.04)
    ax.set_xlim(55, 70)
    ax.set_ylim(-35, 1)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("S11 (dB)")
    ax.set_title("PLA-supported proximity-fed floating helix S11 sweep")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    png = project.with_name(f"{project.stem}_s11.png")
    data_protocol.save_figure(fig, png, dpi=180)
    print(f"[plot] wrote {png}")


def spec_library() -> dict[str, HelicalMonopoleSpec]:
    raw = [
        (0.36, 1.50, 1.35, 0.30, 0.70),
        (0.37, 1.50, 1.35, 0.30, 0.70),
        (0.38, 1.50, 1.35, 0.30, 0.70),
        (0.39, 1.50, 1.35, 0.30, 0.70),
        (0.40, 1.45, 1.35, 0.30, 0.70),
        (0.38, 1.45, 1.35, 0.30, 0.70),
        (0.38, 1.50, 1.35, 0.20, 0.70),
        (0.38, 1.50, 1.35, 0.40, 0.70),
        (0.38, 1.50, 1.35, 0.30, 0.50),
        (0.38, 1.50, 1.35, 0.30, 0.95),
        (0.38, 1.50, 1.35, 0.10, 0.20),
        (0.38, 1.50, 1.35, 0.20, 0.20),
        (0.40, 1.50, 1.35, 0.10, 0.20),
        (0.40, 1.50, 1.35, 0.20, 0.20),
        (0.42, 1.50, 1.35, 0.10, 0.20),
        (0.42, 1.50, 1.35, 0.20, 0.20),
        (0.40, 1.45, 1.35, 0.10, 0.20),
        (0.42, 1.45, 1.35, 0.10, 0.20),
        (0.38, 1.50, 1.35, 0.10, 0.20, 4.20),
        (0.40, 1.50, 1.35, 0.10, 0.20, 4.20),
        (0.42, 1.50, 1.35, 0.10, 0.20, 4.20),
        (0.40, 1.45, 1.35, 0.10, 0.20, 4.20),
        (0.42, 1.45, 1.35, 0.10, 0.20, 4.20),
        (0.40, 1.50, 1.35, 0.10, 0.35, 4.20),
        (0.34, 1.50, 1.35, 0.10, 0.50, 4.20),
        (0.35, 1.50, 1.35, 0.10, 0.35, 4.20),
        (0.35, 1.50, 1.35, 0.10, 0.50, 4.20),
        (0.35, 1.50, 1.35, 0.10, 0.70, 4.20),
        (0.36, 1.50, 1.35, 0.10, 0.35, 4.20),
        (0.36, 1.50, 1.35, 0.10, 0.50, 4.20),
        (0.36, 1.50, 1.35, 0.10, 0.70, 4.20),
        (0.37, 1.50, 1.35, 0.10, 0.35, 4.20),
        (0.37, 1.50, 1.35, 0.10, 0.50, 4.20),
        (0.39, 1.50, 1.35, 0.10, 0.60, 4.20),
        (0.40, 1.50, 1.35, 0.10, 0.60, 4.20),
        (0.41, 1.50, 1.35, 0.10, 0.60, 4.20),
        (0.42, 1.50, 1.35, 0.10, 0.60, 4.20),
        (0.40, 1.50, 1.35, 0.10, 0.70, 4.20),
        (0.41, 1.50, 1.35, 0.10, 0.70, 4.20),
        (0.42, 1.50, 1.35, 0.10, 0.70, 4.20),
        (0.43, 1.50, 1.35, 0.10, 0.70, 4.20),
        (0.35, 1.50, 1.45, 0.10, 0.70, 4.20),
        (0.35, 1.60, 1.45, 0.10, 0.60, 4.20),
        (0.35, 1.60, 1.45, 0.10, 0.70, 4.20),
        (0.35, 1.65, 1.45, 0.10, 0.70, 4.20),
        (0.36, 1.50, 1.45, 0.10, 0.70, 4.20),
        (0.36, 1.60, 1.45, 0.10, 0.60, 4.20),
        (0.36, 1.60, 1.45, 0.10, 0.70, 4.20),
        (0.36, 1.65, 1.45, 0.10, 0.70, 4.20),
        (0.35, 1.60, 1.45, 0.10, 0.55, 4.20),
        (0.35, 1.60, 1.45, 0.10, 0.57, 4.20),
        (0.35, 1.60, 1.45, 0.10, 0.58, 4.20),
        (0.35, 1.60, 1.45, 0.10, 0.59, 4.20),
        (0.35, 1.61, 1.45, 0.10, 0.60, 4.20),
        (0.35, 1.62, 1.45, 0.10, 0.60, 4.20),
        (0.35, 1.63, 1.45, 0.10, 0.60, 4.20),
        (0.35, 1.56, 1.45, 0.10, 0.59, 4.20),
        (0.35, 1.57, 1.45, 0.10, 0.59, 4.20),
        (0.35, 1.58, 1.45, 0.10, 0.59, 4.20),
        (0.35, 1.59, 1.45, 0.10, 0.59, 4.20),
        (0.35, 1.58, 1.45, 0.10, 0.57, 4.20),
        (0.35, 1.59, 1.45, 0.10, 0.57, 4.20),
        (0.35, 1.585, 1.45, 0.10, 0.590, 4.20),
        (0.35, 1.588, 1.45, 0.10, 0.590, 4.20),
        (0.35, 1.592, 1.45, 0.10, 0.590, 4.20),
        (0.35, 1.595, 1.45, 0.10, 0.590, 4.20),
        (0.35, 1.590, 1.45, 0.10, 0.595, 4.20),
        (0.35, 1.590, 1.45, 0.10, 0.600, 4.20),
        (0.35, 1.590, 1.45, 0.10, 0.590, 4.10),
        (0.35, 1.590, 1.45, 0.10, 0.590, 4.00),
        (0.35, 1.590, 1.45, 0.10, 0.590, 3.90),
        (0.35, 1.590, 1.45, 0.10, 0.595, 4.10),
        (0.35, 1.590, 1.45, 0.10, 0.595, 4.00),
        (0.35, 1.590, 1.45, 0.09, 0.595, 4.00),
        (0.35, 1.590, 1.45, 0.08, 0.595, 4.00),
        (0.35, 1.590, 1.45, 0.10, 0.597, 4.00),
        (0.35, 1.590, 1.45, 0.10, 0.59725, 4.00),
        (0.35, 1.590, 1.45, 0.10, 0.5975, 4.00),
        (0.35, 1.590, 1.45, 0.10, 0.59775, 4.00),
        (0.35, 1.590, 1.45, 0.10, 0.598, 4.00),
        (0.35, 1.590, 1.45, 0.10, 0.598, 4.05),
        (0.35, 1.590, 1.45, 0.10, 0.598, 4.10),
        (0.35, 1.590, 1.45, 0.10, 0.599, 4.00),
        (0.35, 1.590, 1.45, 0.10, 0.600, 4.00),
        (0.3505, 1.590, 1.45, 0.10, 0.598, 4.00),
        (0.3510, 1.590, 1.45, 0.10, 0.598, 4.00),
        (0.3515, 1.590, 1.45, 0.10, 0.598, 4.00),
        (0.35, 1.590, 1.45, 0.0990, 0.598, 4.00),
        (0.35, 1.590, 1.45, 0.0990, 0.599, 4.00),
        (0.35, 1.590, 1.45, 0.0990, 0.600, 4.00),
        (0.35, 1.590, 1.45, 0.0990, 0.601, 4.00),
        (0.35, 1.590, 1.45, 0.09925, 0.598, 4.00),
        (0.35, 1.590, 1.45, 0.09950, 0.598, 4.00),
        (0.35, 1.590, 1.45, 0.09975, 0.598, 4.00),
        (0.35, 1.590, 1.45, 0.0985, 0.598, 4.00),
        (0.35, 1.590, 1.45, 0.0980, 0.598, 4.00),
        (0.35, 1.590, 1.45, 0.0985, 0.600, 4.00),
        (0.35, 1.590, 1.45, 0.0980, 0.600, 4.00),
        (0.35, 1.590, 1.45, 0.0975, 0.600, 4.00),
        (0.35, 1.590, 1.45, 0.0970, 0.600, 4.00),
        (0.35, 1.590, 1.45, 0.09, 0.598, 4.00),
        (0.35, 1.590, 1.45, 0.10, 0.594, 4.00),
        (0.35, 1.590, 1.45, 0.10, 0.596, 4.00),
        (0.35, 1.590, 1.45, 0.10, 0.5955, 4.00),
        (0.35, 1.590, 1.45, 0.10, 0.5965, 4.00),
        (0.35, 1.590, 1.45, 0.10, 0.596, 3.95),
        (0.35, 1.590, 1.45, 0.10, 0.5965, 3.95),
        (0.35, 1.590, 1.45, 0.10, 0.597, 3.95),
        (0.35, 1.590, 1.45, 0.10, 0.596, 3.90),
        (0.35, 1.590, 1.45, 0.10, 0.5965, 3.90),
        (0.35, 1.590, 1.45, 0.08, 0.595, 3.90),
        (0.35, 1.590, 1.45, 0.08, 0.595, 3.80),
        (0.35, 1.591, 1.45, 0.10, 0.596, 4.00),
        (0.35, 1.592, 1.45, 0.10, 0.596, 4.00),
        (0.35, 1.593, 1.45, 0.10, 0.596, 4.00),
        (0.35, 1.591, 1.45, 0.10, 0.5965, 4.00),
        (0.35, 1.592, 1.45, 0.10, 0.5965, 4.00),
        (0.35, 1.588, 1.45, 0.10, 0.597, 4.00),
        (0.35, 1.589, 1.45, 0.10, 0.597, 4.00),
        (0.35, 1.591, 1.45, 0.10, 0.597, 4.00),
        (0.35, 1.592, 1.45, 0.10, 0.597, 4.00),
        (0.35, 1.593, 1.45, 0.10, 0.597, 4.00),
        (0.35, 1.594, 1.45, 0.10, 0.597, 4.00),
        (0.35, 1.588, 1.45, 0.10, 0.598, 4.00),
        (0.35, 1.589, 1.45, 0.10, 0.598, 4.00),
        (0.35, 1.591, 1.45, 0.10, 0.598, 4.00),
    ]
    specs: list[HelicalMonopoleSpec] = []
    for item in raw:
        radius, turns, height, feed_gap, feed_h = item[:5]
        shield_xy = item[5] if len(item) > 5 else 0.0
        shield_tag = f"_cup{int(round(shield_xy * 100)):03d}" if shield_xy > 0 else ""
        turn_tag = (
            f"n{int(round(turns * 100)):03d}"
            if abs(turns * 100 - round(turns * 100)) < 1e-9
            else f"n{int(round(turns * 1000)):04d}"
        )
        feed_tag = (
            f"f{int(round(feed_h * 100)):03d}"
            if abs(feed_h * 100 - round(feed_h * 100)) < 1e-9
            else (
                f"f{int(round(feed_h * 1000)):04d}"
                if abs(feed_h * 1000 - round(feed_h * 1000)) < 1e-9
                else f"f{int(round(feed_h * 10000)):05d}"
            )
        )
        gap_tag = (
            f"g{int(round(feed_gap * 100)):03d}"
            if abs(feed_gap * 100 - round(feed_gap * 100)) < 1e-9
            else (
                f"g{int(round(feed_gap * 1000)):04d}"
                if abs(feed_gap * 1000 - round(feed_gap * 1000)) < 1e-9
                else f"g{int(round(feed_gap * 10000)):05d}"
            )
        )
        radius_tag = (
            f"r{int(round(radius * 100)):03d}"
            if abs(radius * 100 - round(radius * 100)) < 1e-9
            else (
                f"r{int(round(radius * 1000)):04d}"
                if abs(radius * 1000 - round(radius * 1000)) < 1e-9
                else f"r{int(round(radius * 10000)):05d}"
            )
        )
        spec = HelicalMonopoleSpec(
            name=(
                f"hfloat_{radius_tag}_"
                f"{turn_tag}_"
                f"h{int(round(height * 100)):03d}_"
                f"{gap_tag}_"
                f"{feed_tag}"
                f"{shield_tag}"
            ),
            radius=radius,
            turns=turns,
            height=height,
            feed_gap=feed_gap,
            feed_h=feed_h,
            shield_xy=shield_xy,
            support_xy=6.00 if shield_xy > 0 else 4.20,
            note=(
                f"Floating square helix radius {radius:.2f} mm, {turns:.2f} turns, "
                f"height {height:.2f} mm, feed gap {feed_gap:.2f} mm, "
                f"feed height {feed_h:.2f} mm, wire centerline "
                f"{math.sqrt((8.0 * radius * turns) ** 2 + height**2):.2f} mm"
                f"{', conductive cup %.2f mm' % shield_xy if shield_xy > 0 else ''}."
            ),
        )
        specs.append(spec)
    return {spec.name: spec for spec in specs}


SPEC_LIBRARY = spec_library()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--designs", nargs="+", choices=sorted(SPEC_LIBRARY), default=[
        "hfloat_r036_n150_h135_g030_f070",
        "hfloat_r037_n150_h135_g030_f070",
        "hfloat_r038_n150_h135_g030_f070",
        "hfloat_r039_n150_h135_g030_f070",
        "hfloat_r040_n145_h135_g030_f070",
        "hfloat_r038_n145_h135_g030_f070",
        "hfloat_r038_n150_h135_g020_f070",
        "hfloat_r038_n150_h135_g040_f070",
    ])
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--start-ghz", type=float, default=55.0)
    parser.add_argument("--stop-ghz", type=float, default=70.0)
    parser.add_argument("--step-ghz", type=float, default=None)
    parser.add_argument("--discrete", action="store_true")
    parser.add_argument("--grpc-port", type=int, default=0)
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project = Path(args.output).resolve()
    specs = [SPEC_LIBRARY[name] for name in args.designs]
    sweep_type = "Discrete" if args.discrete else "Interpolating"
    cleanup_project(project)
    grpc_port = int(args.grpc_port or 0)
    if grpc_port:
        pyaedt_settings.use_grpc_api = True
        os.environ["METACLAW_AEDT_GRPC_PORT"] = str(grpc_port)
    manifest = [
        {
            **asdict(spec),
            "centerline_length_mm": spec.centerline_length,
            "outer_diameter_mm": spec.outer_diameter,
            "support_z_mm": spec.support_z,
            "topology": "PLA-supported floating square helix proximity-coupled to a printable feed probe over conductive PLA ground plane",
            "printability_note": "Conductive path uses a 0.50 mm XY bead and 0.35 mm modeled bead height; pitch clearance is set by height/turns minus trace_z; PLA support surrounds the helix/probe central void; ground plane is modeled as a 0.20 mm conductive layer.",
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
            build_design(
                hfss,
                spec,
                args.fine,
                start_ghz=args.start_ghz,
                stop_ghz=args.stop_ghz,
                step_ghz=args.step_ghz,
                sweep_type=sweep_type,
            )
        hfss.save_project(str(project))
        print(f"[build] saved AEDT: {project}")
        for spec in specs:
            hfss.set_active_design(spec.name)
            ok = bool(hfss.analyze_setup("Setup60GHz", cores=args.cores, blocking=True))
            if not ok:
                raise RuntimeError(f"HFSS analyze_setup failed for {spec.name}")
            freqs, s11 = extract_complex_s11(hfss)
            csv_path = project.with_name(f"{spec.name}_floating_helix_s11.csv")
            write_csv(csv_path, freqs, s11)
            metrics = score_s11(freqs, s11)
            metrics.update({"design": spec.name, "project": str(project), "csv": str(csv_path), "spec": asdict(spec)})
            data_protocol.write_record(project.with_name(f"{spec.name}_floating_helix_metrics.yaml"), metrics)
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
