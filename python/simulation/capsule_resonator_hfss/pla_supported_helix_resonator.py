"""Build and solve PLA-supported 60 GHz helical LC resonators.

This model is the first-principles compact version of the helical idea:

    f0 ~= 1 / (2*pi*sqrt(L_helix * C_gap))

The conductive body is a 0.50 mm printable Electrifi/PEC bead.  A Bambu PLA
support block surrounds the resonator, and the conductor volumes are subtracted
from the PLA so the geometry is valid and printable rather than a floating
metal curve in air.

The driven result is a one-port impedance sweep.  For this loss-light PEC
model, the resonance is identified by the input reactance crossing zero rather
than by an S11 magnitude dip.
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



Z0 = 50.0


@dataclass(frozen=True)
class HelixSpec:
    name: str
    radius: float
    turns: float
    height: float
    trace_d: float
    cap_size: float
    cap_gap: float
    cap_t: float = 0.12
    z_start: float = 0.35
    support_xy: float = 2.80
    support_z: float = 2.00
    ref_plate_t: float = 0.08
    note: str = ""

    @property
    def z_end(self) -> float:
        return self.z_start + self.height

    @property
    def pitch(self) -> float:
        return self.height / self.turns

    @property
    def vertical_clearance(self) -> float:
        return self.pitch - self.trace_d

    @property
    def outer_diameter(self) -> float:
        return 2 * self.radius + self.trace_d

    @property
    def theta_end(self) -> float:
        return 2 * math.pi * self.turns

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
    def cap_center(self) -> tuple[float, float, float]:
        x, y, z = self.end_point
        return (x, y, z + self.cap_t / 2)

    @property
    def ref_z(self) -> float:
        return self.z_end + self.cap_t + self.cap_gap

    @property
    def estimated_l_nh(self) -> float:
        # Wheeler single-layer solenoid estimate; r and l are in inches.
        r_in = self.radius / 25.4
        l_in = self.height / 25.4
        return 1e3 * (r_in * r_in * self.turns * self.turns / (9 * r_in + 10 * l_in))

    @property
    def estimated_required_c_ff(self) -> float:
        l_h = self.estimated_l_nh * 1e-9
        return 1e15 / ((2 * math.pi * 60e9) ** 2 * l_h)

    @property
    def estimated_plate_c_ff(self) -> float:
        eps0 = 8.8541878128e-12
        eps_eff = 2.15
        area_m2 = (self.cap_size * 1e-3) ** 2
        gap_m = self.cap_gap * 1e-3
        return 1e15 * eps0 * eps_eff * area_m2 / gap_m


def cleanup_project(path: Path) -> None:
    data_protocol.prepare_project(path)


def create_helix_polyline(hfss: Hfss, spec: HelixSpec) -> Any:
    segments_per_turn = 36
    count = max(12, int(math.ceil(spec.turns * segments_per_turn)))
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
        helix.color = (220, 75, 35)
        helix.transparency = 0.05
        helix.solve_inside = False
    except Exception:
        pass
    return helix


def add_signal_conductor(hfss: Hfss, spec: HelixSpec) -> list[str]:
    create_helix_polyline(hfss, spec)
    sx, sy, sz = spec.start_point
    ex, ey, ez = spec.end_point
    feed_pad = Box(
        "cond_signal_feed_pad",
        "pec",
        sx - 0.30,
        sy - 0.30,
        sz - spec.trace_d / 2,
        0.60,
        0.60,
        spec.trace_d,
        (220, 75, 35),
        0.05,
        solve_inside=False,
    )
    cap = Box(
        "cond_signal_top_cap",
        "pec",
        ex - spec.cap_size / 2,
        ey - spec.cap_size / 2,
        ez,
        spec.cap_size,
        spec.cap_size,
        spec.cap_t,
        (220, 75, 35),
        0.05,
        solve_inside=False,
    )
    create_box(hfss, feed_pad)
    create_box(hfss, cap)
    names = ["cond_signal_helix", "cond_signal_feed_pad", "cond_signal_top_cap"]
    try:
        united = hfss.modeler.unite(names, keep_originals=False)
        return [united if isinstance(united, str) else names[0]]
    except Exception:
        return names


def add_reference_conductor(hfss: Hfss, spec: HelixSpec) -> list[str]:
    half = spec.support_xy / 2
    sx, sy, _ = spec.start_point
    ex, ey, _ = spec.end_point
    ref_size = spec.cap_size + 0.18
    post_w = 0.16
    post_x = ex + ref_size / 2 - post_w
    top_plate_y1 = ey + ref_size / 2
    post_y = half - 0.28
    bridge_dy = post_y - top_plate_y1 + post_w
    bottom_pad = 0.65
    bottom_bridge_y = sy + bottom_pad / 2 - post_w
    boxes = [
        Box(
            "cond_ref_bottom_feed_pad",
            "pec",
            sx - bottom_pad / 2,
            sy - bottom_pad / 2,
            -spec.ref_plate_t,
            bottom_pad,
            bottom_pad,
            spec.ref_plate_t,
            (60, 60, 65),
            0.10,
            solve_inside=False,
        ),
        Box(
            "cond_ref_bottom_x_bridge",
            "pec",
            min(sx, post_x),
            bottom_bridge_y,
            -spec.ref_plate_t,
            abs(post_x - sx) + post_w,
            post_w,
            spec.ref_plate_t,
            (60, 60, 65),
            0.10,
            solve_inside=False,
        ),
        Box(
            "cond_ref_bottom_y_bridge",
            "pec",
            post_x,
            min(bottom_bridge_y, post_y),
            -spec.ref_plate_t,
            post_w,
            abs(post_y - bottom_bridge_y) + post_w,
            spec.ref_plate_t,
            (60, 60, 65),
            0.10,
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
            (60, 60, 65),
            0.10,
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
            (60, 60, 65),
            0.10,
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
            (60, 60, 65),
            0.10,
            solve_inside=False,
        ),
    ]
    for box in boxes:
        create_box(hfss, box)
    names = [box.name for box in boxes]
    try:
        united = hfss.modeler.unite(names, keep_originals=False)
        return [united if isinstance(united, str) else names[0]]
    except Exception:
        return names


def add_pla_support(hfss: Hfss, spec: HelixSpec, conductor_names: list[str]) -> None:
    half = spec.support_xy / 2
    create_box(
        hfss,
        Box(
            "pla_surrounding_support",
            "Bambu_PLA",
            -half,
            -half,
            0.0,
            spec.support_xy,
            spec.support_xy,
            spec.support_z,
            (235, 210, 120),
            0.62,
        ),
    )
    ok = hfss.modeler.subtract("pla_surrounding_support", conductor_names, keep_originals=True)
    if not ok:
        raise RuntimeError("Failed to subtract conductive volumes from PLA support")


def add_air_region(hfss: Hfss, spec: HelixSpec) -> None:
    margin = 1.2
    half = spec.support_xy / 2 + margin
    create_box(
        hfss,
        Box(
            "air_region",
            "air",
            -half,
            -half,
            -margin,
            2 * half,
            2 * half,
            spec.support_z + 2 * margin,
            (180, 220, 255),
            0.90,
        ),
    )
    try:
        hfss.assign_radiation_boundary_to_objects("air_region", name="Radiation_AirRegion")
    except Exception:
        hfss.odesign.GetModule("BoundarySetup").AssignRadiation(["NAME:Radiation_AirRegion", "Objects:=", ["air_region"]])


def assign_port(hfss: Hfss, signal_names: list[str], reference_names: list[str]) -> None:
    port = hfss.circuit_port(
        assignment=signal_names[0],
        reference=reference_names[0],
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
    setup.props["MaxDeltaS"] = 0.01
    setup.props["MaximumPasses"] = 14
    setup.props["MinimumPasses"] = 3
    setup.props["MinimumConvergedPasses"] = 2
    setup.props["PercentRefinement"] = 30
    setup.props["BasisOrder"] = 1
    try:
        setup.update()
    except Exception:
        pass
    step = 0.05 if fine else 0.25
    hfss.create_linear_step_sweep(
        setup="Setup60GHz",
        unit="GHz",
        start_frequency=45.0,
        stop_frequency=80.0,
        step_size=step,
        name="Sweep45_80GHz",
        sweep_type="Interpolating",
        save_fields=False,
        save_rad_fields=False,
    )


def create_reports(hfss: Hfss) -> None:
    for expression, plot_name in (
        ("dB(S(Port1,Port1))", "S11_dB"),
        ("im(Z(Port1,Port1))", "Zin_X_ohm"),
        ("re(Z(Port1,Port1))", "Zin_R_ohm"),
    ):
        try:
            hfss.post.create_report(
                expressions=[expression],
                setup_sweep_name="Setup60GHz : Sweep45_80GHz",
                report_category="Modal Solution Data",
                plot_type="Rectangular Plot",
                plot_name=plot_name,
            )
        except Exception as exc:
            print(f"[warn] report creation skipped for {expression}: {exc}")


def build_design(hfss: Hfss, spec: HelixSpec, fine: bool) -> None:
    set_units(hfss)
    hfss.solution_type = "Modal"
    seed_materials(hfss, fill_epsr=3.0, fill_tand=0.02)
    hfss["helix_radius"] = mm(spec.radius)
    hfss["helix_turns"] = str(spec.turns)
    hfss["helix_height"] = mm(spec.height)
    hfss["trace_d"] = mm(spec.trace_d)
    hfss["cap_gap"] = mm(spec.cap_gap)
    hfss["cap_size"] = mm(spec.cap_size)
    add_air_region(hfss, spec)
    signal = add_signal_conductor(hfss, spec)
    reference = add_reference_conductor(hfss, spec)
    add_pla_support(hfss, spec, signal + reference)
    assign_port(hfss, signal, reference)
    add_setup(hfss, fine=fine)
    create_reports(hfss)


def extract_complex_s11(hfss: Hfss) -> tuple[list[float], list[complex]]:
    setup_sweep = "Setup60GHz : Sweep45_80GHz"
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
    values = solution_complex_values(hfss, solution, expression, setup_sweep)
    return freqs, values


def score_impedance(freqs: list[float], s11: list[complex]) -> dict[str, Any]:
    zin: list[complex] = []
    for s in s11:
        denom = 1 - s
        if abs(denom) < 1e-12:
            zin.append(complex(float("inf"), float("inf")))
        else:
            zin.append(Z0 * (1 + s) / denom)
    window = [i for i, f in enumerate(freqs) if 45 <= f <= 80]
    zero_idx = min(window, key=lambda i: abs(zin[i].imag))
    target_idx = min(range(len(freqs)), key=lambda i: abs(freqs[i] - 60.0))
    s11_db = [20 * math.log10(max(abs(v), 1e-15)) for v in s11]
    # Find all sign-change crossings for tuning visibility.
    crossings: list[float] = []
    for i in range(1, len(freqs)):
        x0 = zin[i - 1].imag
        x1 = zin[i].imag
        if math.isfinite(x0) and math.isfinite(x1) and x0 * x1 <= 0 and x0 != x1:
            f0, f1 = freqs[i - 1], freqs[i]
            crossings.append(f0 + (0 - x0) * (f1 - f0) / (x1 - x0))
    return {
        "reactance_zero_freq_ghz": freqs[zero_idx],
        "reactance_zero_interp_ghz": min(crossings, key=lambda f: abs(f - 60.0)) if crossings else None,
        "zin_r_at_zero_ohm": zin[zero_idx].real,
        "zin_x_at_zero_ohm": zin[zero_idx].imag,
        "zin_r_at_60_ohm": zin[target_idx].real,
        "zin_x_at_60_ohm": zin[target_idx].imag,
        "s11_db_at_60": s11_db[target_idx],
        "min_s11_db": min(s11_db),
        "min_s11_freq_ghz": freqs[min(range(len(s11_db)), key=lambda i: s11_db[i])],
        "all_reactance_crossings_ghz": crossings,
        "passes_60ghz_reactance": abs((min(crossings, key=lambda f: abs(f - 60.0)) if crossings else freqs[zero_idx]) - 60.0) <= 1.0,
    }


def write_csv(path: Path, freqs: list[float], s11: list[complex]) -> None:
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Frequency_GHz", "re(S11)", "im(S11)", "dB(S11)", "Zin_R_ohm", "Zin_X_ohm", "abs_Zin_ohm"])
        for freq, s in zip(freqs, s11):
            z = Z0 * (1 + s) / (1 - s) if abs(1 - s) > 1e-12 else complex(float("inf"), float("inf"))
            writer.writerow([freq, s.real, s.imag, 20 * math.log10(max(abs(s), 1e-15)), z.real, z.imag, abs(z)])


def plot_results(project: Path, results: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[plot] matplotlib unavailable: {exc}")
        return
    if not results:
        return
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True)
    for item in results:
        freqs: list[float] = []
        x: list[float] = []
        s11_db: list[float] = []
        with Path(item["csv"]).open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                freqs.append(float(row["Frequency_GHz"]))
                x.append(float(row["Zin_X_ohm"]))
                s11_db.append(float(row["dB(S11)"]))
        axes[0].plot(freqs, x, label=item["design"])
        axes[1].plot(freqs, s11_db, label=item["design"])
    axes[0].axhline(0, color="black", lw=0.8, ls="--")
    axes[0].axvline(60, color="black", lw=0.8, ls=":")
    axes[0].set_ylabel("Input reactance (ohm)")
    axes[0].grid(True, alpha=0.3)
    axes[1].axvline(60, color="black", lw=0.8, ls=":")
    axes[1].set_ylabel("S11 (dB)")
    axes[1].set_xlabel("Frequency (GHz)")
    axes[1].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle("PLA-supported printable helical LC resonators")
    fig.tight_layout()
    png = project.with_name(f"{project.stem}_impedance.png")
    data_protocol.save_figure(fig, png, dpi=180)
    print(f"[plot] wrote {png}")


SPEC_LIBRARY: dict[str, HelixSpec] = {
    "helix_r060_n145_h100_c200_g045": HelixSpec(
        name="helix_r060_n145_h100_c200_g045",
        radius=0.60,
        turns=1.45,
        height=1.00,
        trace_d=0.50,
        cap_size=2.00,
        cap_gap=0.45,
        support_xy=5.00,
        note="Final 60 GHz bracket with a large printable top paddle and full PLA support.",
    ),
    "helix_r060_n145_h100_c160_g045": HelixSpec(
        name="helix_r060_n145_h100_c160_g045",
        radius=0.60,
        turns=1.45,
        height=1.00,
        trace_d=0.50,
        cap_size=1.60,
        cap_gap=0.45,
        support_xy=4.60,
        note="Final 60 GHz bracket with a larger printable top paddle and full PLA support.",
    ),
    "helix_r060_n145_h100_c120_g045": HelixSpec(
        name="helix_r060_n145_h100_c120_g045",
        radius=0.60,
        turns=1.45,
        height=1.00,
        trace_d=0.50,
        cap_size=1.20,
        cap_gap=0.45,
        support_xy=3.80,
        note="Top-capacitance tune on the best 62.2 GHz branch with a printable 1.20 mm paddle.",
    ),
    "helix_r060_n145_h100_c100_g045": HelixSpec(
        name="helix_r060_n145_h100_c100_g045",
        radius=0.60,
        turns=1.45,
        height=1.00,
        trace_d=0.50,
        cap_size=1.00,
        cap_gap=0.45,
        support_xy=3.70,
        note="Top-capacitance tune on the best 62.2 GHz branch with a printable 1.00 mm paddle.",
    ),
    "helix_r060_n145_h100_c080_g045": HelixSpec(
        name="helix_r060_n145_h100_c080_g045",
        radius=0.60,
        turns=1.45,
        height=1.00,
        trace_d=0.50,
        cap_size=0.80,
        cap_gap=0.45,
        support_xy=3.60,
        note="Top-capacitance tune on the best 62.2 GHz branch with a printable 0.80 mm paddle.",
    ),
    "helix_r066_n145_h100_c050_g045": HelixSpec(
        name="helix_r066_n145_h100_c050_g045",
        radius=0.66,
        turns=1.45,
        height=1.00,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.45,
        support_xy=3.80,
        note="Tight radius sweep on the 62.2 GHz, 0.45 mm-gap branch.",
    ),
    "helix_r064_n145_h100_c050_g045": HelixSpec(
        name="helix_r064_n145_h100_c050_g045",
        radius=0.64,
        turns=1.45,
        height=1.00,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.45,
        support_xy=3.80,
        note="Tight radius sweep on the 62.2 GHz, 0.45 mm-gap branch.",
    ),
    "helix_r062_n145_h100_c050_g045": HelixSpec(
        name="helix_r062_n145_h100_c050_g045",
        radius=0.62,
        turns=1.45,
        height=1.00,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.45,
        support_xy=3.70,
        note="Tight radius sweep on the 62.2 GHz, 0.45 mm-gap branch.",
    ),
    "helix_r060_n145_h110_c050_g035_s420": HelixSpec(
        name="helix_r060_n145_h110_c050_g035_s420",
        radius=0.60,
        turns=1.45,
        height=1.10,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        support_xy=4.20,
        note="Local tune around the 61.9 GHz branch with more surrounding PLA/reference spacing.",
    ),
    "helix_r060_n145_h110_c050_g035_s320": HelixSpec(
        name="helix_r060_n145_h110_c050_g035_s320",
        radius=0.60,
        turns=1.45,
        height=1.10,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        support_xy=3.20,
        note="Local tune around the 61.9 GHz branch with tighter surrounding PLA/reference spacing.",
    ),
    "helix_r060_n145_h100_c050_g045": HelixSpec(
        name="helix_r060_n145_h100_c050_g045",
        radius=0.60,
        turns=1.45,
        height=1.00,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.45,
        support_xy=3.60,
        note="Local tune around the 61.9 GHz branch using the more printable 0.45 mm top gap.",
    ),
    "helix_r060_n135_h110_c050_g035": HelixSpec(
        name="helix_r060_n135_h110_c050_g035",
        radius=0.60,
        turns=1.35,
        height=1.10,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        support_xy=3.60,
        note="Local tune around the 61.9 GHz branch with fewer turns to test the low-frequency branch.",
    ),
    "helix_r075_n145_h110_c050_g035": HelixSpec(
        name="helix_r075_n145_h110_c050_g035",
        radius=0.75,
        turns=1.45,
        height=1.10,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        support_xy=4.20,
        note="60 GHz bracket: larger-radius printable helix in full PLA support, 2.0 mm thick.",
    ),
    "helix_r070_n145_h110_c050_g035": HelixSpec(
        name="helix_r070_n145_h110_c050_g035",
        radius=0.70,
        turns=1.45,
        height=1.10,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        support_xy=4.00,
        note="60 GHz target: extrapolated larger-radius printable helix in full PLA support.",
    ),
    "helix_r065_n145_h110_c050_g035": HelixSpec(
        name="helix_r065_n145_h110_c050_g035",
        radius=0.65,
        turns=1.45,
        height=1.10,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        support_xy=3.80,
        note="60 GHz bracket: between the 0.60 mm and 0.70 mm radius branches.",
    ),
    "helix_r060_n145_h110_c050_g035": HelixSpec(
        name="helix_r060_n145_h110_c050_g035",
        radius=0.60,
        turns=1.45,
        height=1.10,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        support_xy=3.60,
        note="Large-radius tuning branch: longer helical path in PLA, still 0.50 mm conductor and 2.0 mm thick.",
    ),
    "helix_r055_n145_h110_c050_g035": HelixSpec(
        name="helix_r055_n145_h110_c050_g035",
        radius=0.55,
        turns=1.45,
        height=1.10,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        support_xy=3.40,
        note="Mid-large radius tuning branch, same 2.0 mm thickness with larger PLA footprint.",
    ),
    "helix_r035_n145_h120_z030_c050_g030": HelixSpec(
        name="helix_r035_n145_h120_z030_c050_g030",
        radius=0.35,
        turns=1.45,
        height=1.20,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.30,
        z_start=0.30,
        note="Height tune with 0.05 mm feed clearance and 0.30 mm top dielectric gap inside 2.0 mm PLA.",
    ),
    "helix_r035_n145_h115_z030_c050_g035": HelixSpec(
        name="helix_r035_n145_h115_z030_c050_g035",
        radius=0.35,
        turns=1.45,
        height=1.15,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        z_start=0.30,
        note="Height tune with 0.05 mm feed clearance and 0.35 mm top dielectric gap inside 2.0 mm PLA.",
    ),
    "helix_r035_n140_h115_z030_c050_g035": HelixSpec(
        name="helix_r035_n140_h115_z030_c050_g035",
        radius=0.35,
        turns=1.40,
        height=1.15,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        z_start=0.30,
        note="Height tune, lower-turn branch with 0.35 mm top gap and bottom feed clearance.",
    ),
    "helix_r035_n145_h120_z025_c050_g035": HelixSpec(
        name="helix_r035_n145_h120_z025_c050_g035",
        radius=0.35,
        turns=1.45,
        height=1.20,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        z_start=0.25,
        note="Height tune: 1.20 mm helix starting at z=0.25 mm, enclosed by a 2.0 mm PLA support.",
    ),
    "helix_r035_n140_h120_z025_c050_g035": HelixSpec(
        name="helix_r035_n140_h120_z025_c050_g035",
        radius=0.35,
        turns=1.40,
        height=1.20,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        z_start=0.25,
        note="Height tune: slightly fewer turns with 1.20 mm height to avoid the high-frequency turn-count branch.",
    ),
    "helix_r035_n135_h120_z025_c050_g035": HelixSpec(
        name="helix_r035_n135_h120_z025_c050_g035",
        radius=0.35,
        turns=1.35,
        height=1.20,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        z_start=0.25,
        note="Height tune: lower-turn 1.20 mm helix with extra adjacent-turn clearance.",
    ),
    "helix_r035_n160_h110_c050_g035": HelixSpec(
        name="helix_r035_n160_h110_c050_g035",
        radius=0.35,
        turns=1.60,
        height=1.10,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        note="Path-length tune: 1.60-turn helix, 0.188 mm adjacent-turn vertical clearance.",
    ),
    "helix_r035_n155_h110_c050_g035": HelixSpec(
        name="helix_r035_n155_h110_c050_g035",
        radius=0.35,
        turns=1.55,
        height=1.10,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        note="Path-length tune: 1.55-turn helix, 0.210 mm adjacent-turn vertical clearance.",
    ),
    "helix_r035_n150_h110_c050_g035": HelixSpec(
        name="helix_r035_n150_h110_c050_g035",
        radius=0.35,
        turns=1.50,
        height=1.10,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        note="Path-length tune: 1.50-turn helix, 0.233 mm adjacent-turn vertical clearance.",
    ),
    "helix_r035_n145_h110_c050_g035": HelixSpec(
        name="helix_r035_n145_h110_c050_g035",
        radius=0.35,
        turns=1.45,
        height=1.10,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        note="Fine tune: taller printable helix with a PLA-separated 0.35 mm top gap inside a 2.0 mm support.",
    ),
    "helix_r035_n145_h105_c050_g035": HelixSpec(
        name="helix_r035_n145_h105_c050_g035",
        radius=0.35,
        turns=1.45,
        height=1.05,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        note="Fine tune: moderate height increase and stronger top capacitance, still fully inside 2.0 mm PLA.",
    ),
    "helix_r035_n145_h105_c050_g040": HelixSpec(
        name="helix_r035_n145_h105_c050_g040",
        radius=0.35,
        turns=1.45,
        height=1.05,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.40,
        note="Fine tune: 0.40 mm top gap variant for better print tolerance than the 0.35 mm gap.",
    ),
    "helix_r035_n145_h100_c050_g035": HelixSpec(
        name="helix_r035_n145_h100_c050_g035",
        radius=0.35,
        turns=1.45,
        height=1.00,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.35,
        note="Fine tune: same helix as the 63.3 GHz case with increased top capacitance.",
    ),
    "helix_r035_n155_h100_c050_g045": HelixSpec(
        name="helix_r035_n155_h100_c050_g045",
        radius=0.35,
        turns=1.55,
        height=1.00,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.45,
        note="High-inductance 1.55-turn printable helix; tighter but still non-touching pitch.",
    ),
    "helix_r035_n145_h100_c050_g045": HelixSpec(
        name="helix_r035_n145_h100_c050_g045",
        radius=0.35,
        turns=1.45,
        height=1.00,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.45,
        note="Intermediate 1.45-turn printable helix for 60 GHz tuning.",
    ),
    "helix_r035_n135_h100_c050_g045": HelixSpec(
        name="helix_r035_n135_h100_c050_g045",
        radius=0.35,
        turns=1.35,
        height=1.00,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.45,
        note="Intermediate 1.35-turn printable helix for 60 GHz tuning.",
    ),
    "helix_r045_n125_h100_c050_g045": HelixSpec(
        name="helix_r045_n125_h100_c050_g045",
        radius=0.45,
        turns=1.25,
        height=1.00,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.45,
        note="Higher-inductance printable 1.25-turn helix with 0.50 mm capacitive paddle.",
    ),
    "helix_r040_n125_h100_c050_g045": HelixSpec(
        name="helix_r040_n125_h100_c050_g045",
        radius=0.40,
        turns=1.25,
        height=1.00,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.45,
        note="Mid-radius printable 1.25-turn helix with 0.50 mm capacitive paddle.",
    ),
    "helix_r035_n125_h100_c050_g045": HelixSpec(
        name="helix_r035_n125_h100_c050_g045",
        radius=0.35,
        turns=1.25,
        height=1.00,
        trace_d=0.50,
        cap_size=0.50,
        cap_gap=0.45,
        note="Printable tuned 1.25-turn helix with 0.50 mm capacitive paddle.",
    ),
    "helix_r035_n125_h100_c045_g045": HelixSpec(
        name="helix_r035_n125_h100_c045_g045",
        radius=0.35,
        turns=1.25,
        height=1.00,
        trace_d=0.50,
        cap_size=0.45,
        cap_gap=0.45,
        note="Nominal 1.25-turn PLA-supported helical LC resonator.",
    ),
    "helix_r040_n125_h100_c040_g050": HelixSpec(
        name="helix_r040_n125_h100_c040_g050",
        radius=0.40,
        turns=1.25,
        height=1.00,
        trace_d=0.50,
        cap_size=0.40,
        cap_gap=0.50,
        note="Lower capacitance, larger helix radius variant.",
    ),
    "helix_r045_n125_h100_c035_g055": HelixSpec(
        name="helix_r045_n125_h100_c035_g055",
        radius=0.45,
        turns=1.25,
        height=1.00,
        trace_d=0.50,
        cap_size=0.35,
        cap_gap=0.55,
        note="Higher inductance, low gap capacitance variant.",
    ),
}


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
    summary_path = project.with_name(f"{project.stem}_solve_summary.yaml")
    manifest = [
        {
            **asdict(spec),
            "estimated_l_nh": spec.estimated_l_nh,
            "estimated_required_c_ff": spec.estimated_required_c_ff,
            "estimated_plate_c_ff_no_fringe": spec.estimated_plate_c_ff,
            "pitch_mm": spec.pitch,
            "vertical_clearance_mm": spec.vertical_clearance,
            "outer_diameter_mm": spec.outer_diameter,
            "topology": "PLA-supported 1-port helical LC resonator, conductive PLA modeled as PEC",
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
                build_design(hfss, spec, fine=args.fine)
            hfss.save_project(str(project))
            print(f"[build] saved AEDT: {project}")
            if args.build_only:
                return
        for spec in specs:
            hfss.set_active_design(spec.name)
            run_log = project.with_name(f"{project.stem}_solve.log")
            log(run_log, f"{spec.name}: analyze Setup60GHz")
            ok = bool(hfss.analyze_setup("Setup60GHz", cores=args.cores, blocking=True))
            log(run_log, f"{spec.name}: analyze_setup returned {ok}")
            if not ok:
                raise RuntimeError(f"HFSS analyze_setup failed for {spec.name}")
            freqs, s11 = extract_complex_s11(hfss)
            csv_path = project.with_name(f"{spec.name}_helix_impedance.csv")
            write_csv(csv_path, freqs, s11)
            metrics = score_impedance(freqs, s11)
            metrics.update({"design": spec.name, "project": str(project), "csv": str(csv_path), "spec": asdict(spec)})
            metrics_path = project.with_name(f"{spec.name}_helix_metrics.yaml")
            data_protocol.write_record(metrics_path, metrics)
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
                not item["passes_60ghz_reactance"],
                abs((item["reactance_zero_interp_ghz"] or item["reactance_zero_freq_ghz"]) - 60.0),
            ),
        )[0]
        print("[best]", data_protocol.document({k: best[k] for k in best if k != "spec"}))


if __name__ == "__main__":
    main()
