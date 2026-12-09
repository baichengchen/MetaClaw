"""Build a passive wireless floating-helix capsule sensor HFSS model.

This model matches the intended measurement stack more closely than the older
one-port helix files:

    radar antenna/feed
    1 mm air gap
    passive floating helix in PLA support
    capsule material touching the sensing face

Only the radar dipole is port-fed.  The helix is a passive PEC scatterer, so
material sensing is read from the radar-port S11 change as the capsule material
changes.  There is no continuous conductive ground plane between the helix and
the capsule.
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
from dataclasses import asdict, dataclass, replace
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

from sharp_3d_resonators import Box, create_box, mm, set_units  # noqa: E402
from solve_and_score import coerce_ghz, solution_complex_values  # noqa: E402



TARGET_GHZ = 60.0
Z0 = 50.0


@dataclass(frozen=True)
class WirelessHelixSpec:
    name: str
    capsule_epsr: float
    capsule_tand: float
    capsule_label: str
    helix_radius: float = 0.35
    helix_turns: float = 1.59
    helix_height: float = 1.45
    trace_w: float = 0.50
    trace_z: float = 0.35
    support_xy: float = 4.20
    support_void_xy: float = 2.40
    support_z0: float = 1.00
    support_z: float = 2.00
    pla_skin_t: float = 0.10
    radar_air_gap: float = 1.00
    dipole_total_l: float = 2.20
    dipole_gap: float = 0.10
    dipole_w: float = 0.10
    capsule_xy: float = 4.00
    capsule_t: float = 1.00
    air_margin: float = 2.5
    note: str = ""

    @property
    def helix_z_start(self) -> float:
        return self.support_z0 + self.pla_skin_t + self.trace_z / 2

    @property
    def helix_z_end(self) -> float:
        return self.helix_z_start + self.helix_height

    @property
    def support_top(self) -> float:
        return self.support_z0 + self.support_z

    @property
    def capsule_z0(self) -> float:
        return self.support_top

    @property
    def dipole_arm_l(self) -> float:
        return (self.dipole_total_l - self.dipole_gap) / 2

    @property
    def centerline_length(self) -> float:
        return math.sqrt((8.0 * self.helix_radius * self.helix_turns) ** 2 + self.helix_height**2)


def cleanup_project(path: Path) -> None:
    data_protocol.prepare_project(path)


def material_exists(hfss: Hfss, name: str) -> bool:
    existing: set[str] = set()
    try:
        existing.update(str(item).lower() for item in hfss.materials.mat_names_aedt)
    except Exception:
        pass
    try:
        existing.update(str(item).lower() for item in hfss.materials.material_keys.keys())
    except Exception:
        pass
    return name.lower() in existing


def add_or_update_dielectric(hfss: Hfss, name: str, epsr: Any, tand: Any) -> None:
    mat = hfss.materials[name] if material_exists(hfss, name) else hfss.materials.add_material(name)
    mat.permittivity = epsr
    mat.dielectric_loss_tangent = tand


def capsule_material_name(spec: WirelessHelixSpec) -> str:
    return "Capsule_Load_" + "".join(ch if ch.isalnum() else "_" for ch in spec.name)


def seed_materials(hfss: Hfss, spec: WirelessHelixSpec) -> None:
    add_or_update_dielectric(hfss, "Bambu_PLA", 2.57, 0.015)
    add_or_update_dielectric(hfss, capsule_material_name(spec), spec.capsule_epsr, spec.capsule_tand)


def square_helix_xy(radius: float, quarter_turns: float) -> tuple[float, float]:
    phase = quarter_turns % 4.0
    if phase <= 1.0:
        return radius, -radius + 2.0 * radius * phase
    if phase <= 2.0:
        return radius - 2.0 * radius * (phase - 1.0), radius
    if phase <= 3.0:
        return -radius, radius - 2.0 * radius * (phase - 2.0)
    return -radius + 2.0 * radius * (phase - 3.0), -radius


def unite_or_first(hfss: Hfss, names: list[str], final_name: str) -> str:
    if len(names) > 1:
        try:
            result = hfss.modeler.unite(names, keep_originals=False)
            if isinstance(result, str):
                names = [result]
        except Exception:
            pass
    try:
        obj = hfss.modeler[names[0]]
        obj.name = final_name
        return final_name
    except Exception:
        return names[0]


def add_air_region(hfss: Hfss, spec: WirelessHelixSpec) -> None:
    side = max(spec.support_xy, spec.capsule_xy, spec.dipole_total_l) + 2 * spec.air_margin
    z0 = -spec.air_margin
    z1 = spec.capsule_z0 + spec.capsule_t + spec.air_margin
    create_box(
        hfss,
        Box("air_region", "air", -side / 2, -side / 2, z0, side, side, z1 - z0, (180, 220, 255), 0.92),
    )
    try:
        hfss.assign_radiation_boundary_to_objects("air_region", name="Radiation_AirRegion")
    except Exception:
        hfss.odesign.GetModule("BoundarySetup").AssignRadiation(["NAME:Radiation_AirRegion", "Objects:=", ["air_region"]])


def add_radar_dipole(hfss: Hfss, spec: WirelessHelixSpec) -> tuple[str, str]:
    z = -spec.dipole_w / 2
    y = -spec.dipole_w / 2
    left = Box(
        "radar_dipole_left",
        "pec",
        -spec.dipole_gap / 2 - spec.dipole_arm_l,
        y,
        z,
        spec.dipole_arm_l,
        spec.dipole_w,
        spec.dipole_w,
        (230, 90, 40),
        0.02,
        solve_inside=False,
    )
    right = Box(
        "radar_dipole_right",
        "pec",
        spec.dipole_gap / 2,
        y,
        z,
        spec.dipole_arm_l,
        spec.dipole_w,
        spec.dipole_w,
        (230, 90, 40),
        0.02,
        solve_inside=False,
    )
    create_box(hfss, left)
    create_box(hfss, right)
    return left.name, right.name


def add_passive_helix(hfss: Hfss, spec: WirelessHelixSpec) -> str:
    total_q = 4.0 * spec.helix_turns
    q_points = [float(i) for i in range(int(math.floor(total_q)) + 1)]
    if not q_points or q_points[-1] < total_q:
        q_points.append(total_q)
    names: list[str] = []
    t = spec.trace_w
    tz = spec.trace_z
    for idx in range(1, len(q_points)):
        q0 = q_points[idx - 1]
        q1 = q_points[idx]
        x0, y0 = square_helix_xy(spec.helix_radius, q0)
        x1, y1 = square_helix_xy(spec.helix_radius, q1)
        z0 = spec.helix_z_start + spec.helix_height * (q0 / total_q)
        z1 = spec.helix_z_start + spec.helix_height * (q1 / total_q)
        if abs(x1 - x0) >= abs(y1 - y0):
            seg = Box(
                f"passive_helix_h{idx:02d}",
                "pec",
                min(x0, x1) - t / 2,
                y0 - t / 2,
                z0 - tz / 2,
                abs(x1 - x0) + t,
                t,
                tz,
                (245, 110, 40),
                0.03,
                solve_inside=False,
            )
        else:
            seg = Box(
                f"passive_helix_h{idx:02d}",
                "pec",
                x0 - t / 2,
                min(y0, y1) - t / 2,
                z0 - tz / 2,
                t,
                abs(y1 - y0) + t,
                tz,
                (245, 110, 40),
                0.03,
                solve_inside=False,
            )
        create_box(hfss, seg)
        names.append(seg.name)
        via = Box(
            f"passive_helix_v{idx:02d}",
            "pec",
            x1 - t / 2,
            y1 - t / 2,
            min(z0, z1) - tz / 2,
            t,
            t,
            abs(z1 - z0) + tz,
            (245, 110, 40),
            0.03,
            solve_inside=False,
        )
        create_box(hfss, via)
        names.append(via.name)
    return unite_or_first(hfss, names, "passive_floating_helix")


def add_pla_support(hfss: Hfss, spec: WirelessHelixSpec) -> None:
    half = spec.support_xy / 2
    void = spec.support_void_xy / 2
    z0 = spec.support_z0
    z = spec.support_z
    walls = [
        Box("pla_wall_left", "Bambu_PLA", -half, -half, z0, half - void, spec.support_xy, z, (235, 210, 120), 0.55),
        Box("pla_wall_right", "Bambu_PLA", void, -half, z0, half - void, spec.support_xy, z, (235, 210, 120), 0.55),
        Box("pla_wall_front", "Bambu_PLA", -void, -half, z0, 2 * void, half - void, z, (235, 210, 120), 0.55),
        Box("pla_wall_back", "Bambu_PLA", -void, void, z0, 2 * void, half - void, z, (235, 210, 120), 0.55),
        Box("pla_bottom_skin", "Bambu_PLA", -void, -void, z0, 2 * void, 2 * void, spec.pla_skin_t, (235, 210, 120), 0.45),
        Box(
            "pla_capsule_side_skin",
            "Bambu_PLA",
            -void,
            -void,
            spec.support_top - spec.pla_skin_t,
            2 * void,
            2 * void,
            spec.pla_skin_t,
            (235, 210, 120),
            0.45,
        ),
    ]
    for wall in walls:
        create_box(hfss, wall)


def add_capsule_load(hfss: Hfss, spec: WirelessHelixSpec) -> None:
    xy = spec.capsule_xy
    create_box(
        hfss,
        Box(
            "capsule_touching_load",
            capsule_material_name(spec),
            -xy / 2,
            -xy / 2,
            spec.capsule_z0,
            xy,
            xy,
            spec.capsule_t,
            (120, 180, 245),
            0.50,
        ),
    )


def assign_radar_port(hfss: Hfss, left: str, right: str) -> None:
    port = hfss.circuit_port(
        assignment=left,
        reference=right,
        port_location=hfss.axis_directions.XPos,
        impedance=Z0,
        name="RadarPort",
        renormalize=True,
        renorm_impedance=str(int(Z0)),
        deembed=False,
    )
    if port in (None, False):
        raise RuntimeError("HFSS failed to assign RadarPort")


def add_setup(hfss: Hfss, fine: bool, discrete: bool) -> None:
    hfss["center_freq"] = "60GHz"
    setup = hfss.create_setup("Setup60GHz")
    setup.props["Frequency"] = "center_freq"
    setup.props["MaxDeltaS"] = 0.008 if fine else 0.015
    setup.props["MaximumPasses"] = 12 if fine else 8
    setup.props["MinimumPasses"] = 3
    setup.props["MinimumConvergedPasses"] = 2
    setup.props["PercentRefinement"] = 30
    setup.props["BasisOrder"] = 1
    try:
        setup.update()
    except Exception:
        pass
    hfss.create_linear_step_sweep(
        setup="Setup60GHz",
        unit="GHz",
        start_frequency=55.0,
        stop_frequency=70.0,
        step_size=0.1 if fine else 0.25,
        name="Sweep55_70GHz",
        sweep_type="Discrete" if discrete else "Interpolating",
        save_fields=False,
        save_rad_fields=False,
    )


def create_reports(hfss: Hfss) -> None:
    for expression, plot_name in (
        ("dB(S(RadarPort,RadarPort))", "Radar_S11_dB"),
        ("re(Z(RadarPort,RadarPort))", "Radar_Zin_R_ohm"),
        ("im(Z(RadarPort,RadarPort))", "Radar_Zin_X_ohm"),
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


def build_design(hfss: Hfss, spec: WirelessHelixSpec, fine: bool, discrete: bool) -> None:
    set_units(hfss)
    hfss.solution_type = "Modal"
    seed_materials(hfss, spec)
    hfss["radar_air_gap"] = mm(spec.radar_air_gap)
    hfss["helix_centerline_length"] = mm(spec.centerline_length)
    add_air_region(hfss, spec)
    left, right = add_radar_dipole(hfss, spec)
    add_passive_helix(hfss, spec)
    add_pla_support(hfss, spec)
    add_capsule_load(hfss, spec)
    assign_radar_port(hfss, left, right)
    add_setup(hfss, fine=fine, discrete=discrete)
    create_reports(hfss)


def extract_complex_s11(hfss: Hfss) -> tuple[list[float], list[complex]]:
    setup_sweep = "Setup60GHz : Sweep55_70GHz"
    expression = "S(RadarPort,RadarPort)"
    solution = hfss.post.get_solution_data(
        expressions=[expression],
        setup_sweep_name=setup_sweep,
        domain="Sweep",
        primary_sweep_variable="Freq",
        report_category="Modal Solution Data",
    )
    if solution in (None, False):
        raise RuntimeError("HFSS returned no solution data for radar S11")
    freqs = coerce_ghz([float(value) for value in solution.primary_sweep_values])
    return freqs, solution_complex_values(hfss, solution, expression, setup_sweep)


def s_to_z(s11: complex) -> complex:
    denom = 1.0 - s11
    if abs(denom) < 1e-12:
        return complex(float("inf"), float("inf"))
    return Z0 * (1.0 + s11) / denom


def s_db(values: list[complex]) -> list[float]:
    return [20.0 * math.log10(max(abs(value), 1e-15)) for value in values]


def score_s11(freqs: list[float], s11: list[complex]) -> dict[str, Any]:
    values = s_db(s11)
    target_idx = min(range(len(freqs)), key=lambda i: abs(freqs[i] - TARGET_GHZ))
    search = [i for i, freq in enumerate(freqs) if 55.0 <= freq <= 70.0] or list(range(len(freqs)))
    notch_idx = min(search, key=lambda i: values[i])
    target_window = [i for i, freq in enumerate(freqs) if abs(freq - TARGET_GHZ) <= 0.5] or [target_idx]
    target_notch_idx = min(target_window, key=lambda i: values[i])
    return {
        "s11_db_at_60": values[target_idx],
        "global_notch_freq_ghz": freqs[notch_idx],
        "global_notch_s11_db": values[notch_idx],
        "target_window_notch_freq_ghz": freqs[target_notch_idx],
        "target_window_notch_s11_db": values[target_notch_idx],
        "zin_r_at_60_ohm": s_to_z(s11[target_idx]).real,
        "zin_x_at_60_ohm": s_to_z(s11[target_idx]).imag,
        "min_s11_minus_s11_at_60_db": values[notch_idx] - values[target_idx],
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
            for row in csv.DictReader(f):
                freqs.append(float(row["Frequency_GHz"]))
                values.append(float(row["dB(S11)"]))
        ax.plot(freqs, values, label=item["design"])
    ax.axvline(TARGET_GHZ, color="black", lw=0.8, ls=":")
    ax.set_xlim(55, 70)
    ax.set_ylim(-25, 0)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Radar-port S11 (dB)")
    ax.set_title("Passive floating helix between radar and capsule")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    png = project.with_name(f"{project.stem}_s11.png")
    data_protocol.save_figure(fig, png, dpi=180)
    print(f"[plot] wrote {png}")


def spec_library() -> dict[str, WirelessHelixSpec]:
    base = WirelessHelixSpec(
        "wfloat_helix_capsule_air",
        1.0,
        0.0,
        "air control",
        note="Baseline passive wireless helix copied from the earlier 60 GHz proximity-fed geometry.",
    )
    specs = [
        base,
        replace(base, name="wfloat_helix_capsule_powder", capsule_epsr=3.2, capsule_tand=0.04, capsule_label="powder/solid medicine proxy"),
        replace(base, name="wfloat_helix_capsule_solid", capsule_epsr=4.5, capsule_tand=0.02, capsule_label="higher-eps solid medicine proxy"),
        replace(base, name="wfloat_helix_capsule_liquid", capsule_epsr=15.0, capsule_tand=0.20, capsule_label="lossy liquid proxy"),
        replace(
            base,
            name="wfloat_helix_air_r040_n150_h145",
            helix_radius=0.40,
            helix_turns=1.50,
            helix_height=1.45,
            note="Air-control helix geometry sweep: slightly larger radius and slightly fewer turns.",
        ),
        replace(
            base,
            name="wfloat_helix_air_r040_n150_h145_dip205",
            helix_radius=0.40,
            helix_turns=1.50,
            helix_height=1.45,
            dipole_total_l=2.05,
            note="Radar/helix coupled retune: shorten radar dipole from 2.20 to 2.05 mm to shift the wireless S11 minimum upward.",
        ),
        replace(
            base,
            name="wfloat_helix_air_r040_n150_h145_dip200",
            helix_radius=0.40,
            helix_turns=1.50,
            helix_height=1.45,
            dipole_total_l=2.00,
            note="Radar/helix coupled retune: 2.00 mm radar dipole for a near-60 GHz wireless S11 minimum.",
        ),
        replace(
            base,
            name="wfloat_helix_air_r040_n150_h145_dip195",
            helix_radius=0.40,
            helix_turns=1.50,
            helix_height=1.45,
            dipole_total_l=1.95,
            note="Radar/helix coupled retune: 1.95 mm radar dipole to bracket the high-side frequency shift.",
        ),
        replace(
            base,
            name="wfloat_helix_powder_r040_n150_h145_dip200",
            capsule_epsr=3.2,
            capsule_tand=0.04,
            capsule_label="powder/solid medicine proxy",
            helix_radius=0.40,
            helix_turns=1.50,
            helix_height=1.45,
            dipole_total_l=2.00,
            note="Material-load variant of the 2.00 mm radar/helix retune.",
        ),
        replace(
            base,
            name="wfloat_helix_solid_r040_n150_h145_dip200",
            capsule_epsr=4.5,
            capsule_tand=0.02,
            capsule_label="higher-eps solid medicine proxy",
            helix_radius=0.40,
            helix_turns=1.50,
            helix_height=1.45,
            dipole_total_l=2.00,
            note="Material-load variant of the 2.00 mm radar/helix retune.",
        ),
        replace(
            base,
            name="wfloat_helix_liquid_r040_n150_h145_dip200",
            capsule_epsr=15.0,
            capsule_tand=0.20,
            capsule_label="lossy liquid proxy",
            helix_radius=0.40,
            helix_turns=1.50,
            helix_height=1.45,
            dipole_total_l=2.00,
            note="Material-load variant of the 2.00 mm radar/helix retune.",
        ),
        replace(
            base,
            name="wfloat_helix_air_r045_n140_h145",
            helix_radius=0.45,
            helix_turns=1.40,
            helix_height=1.45,
            note="Air-control helix geometry sweep: larger radius, lower turn count, similar centerline length.",
        ),
        replace(
            base,
            name="wfloat_helix_air_r035_n170_h145",
            helix_radius=0.35,
            helix_turns=1.70,
            helix_height=1.45,
            note="Air-control helix geometry sweep: longer centerline for lower resonant frequency.",
        ),
        replace(
            base,
            name="wfloat_helix_air_r035_n159_h170",
            helix_radius=0.35,
            helix_turns=1.59,
            helix_height=1.70,
            support_z=2.30,
            note="Air-control helix geometry sweep: taller helix to weaken inter-turn capacitance and alter coupling.",
        ),
        replace(
            base,
            name="wfloat_helix_air_r030_n175_h145",
            helix_radius=0.30,
            helix_turns=1.75,
            helix_height=1.45,
            note="Air-control helix geometry sweep: smaller radius but more turns to bracket the LC resonance.",
        ),
    ]
    return {spec.name: spec for spec in specs}


SPEC_LIBRARY = spec_library()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--designs", nargs="+", choices=sorted(SPEC_LIBRARY), default=sorted(SPEC_LIBRARY))
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--discrete", action="store_true")
    parser.add_argument("--no-solve", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--graphical", action="store_true")
    parser.add_argument("--grpc-port", type=int, default=0)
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
            "topology": "wireless radar-port driven dipole, 1 mm air gap, passive floating helix, no resonator ground, capsule touching PLA sensing face",
            "radar_port": "RadarPort drives only the radar dipole. The helix is not port-fed.",
            "materials": {
                "Bambu_PLA": {"epsr": 2.57, "tan_delta": 0.015},
                "conductive_PLA": "PEC approximation",
                capsule_material_name(spec): {
                    "epsr": spec.capsule_epsr,
                    "tan_delta": spec.capsule_tand,
                    "label": spec.capsule_label,
                },
            },
        }
        for spec in specs
    ]
    data_protocol.write_record(project.with_name(f"{project.stem}_manifest.yaml"), manifest)

    hfss = Hfss(
        project=str(project),
        design=specs[0].name,
        solution_type="DrivenModal",
        new_desktop=not bool(grpc_port),
        non_graphical=False if (grpc_port or args.graphical) else True,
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
            print(f"[build] {spec.name}: {spec.capsule_label}, eps={spec.capsule_epsr}, tanD={spec.capsule_tand}", flush=True)
            build_design(hfss, spec, fine=args.fine, discrete=args.discrete)
        hfss.save_project(str(project))
        print(f"[build] saved AEDT: {project}")
        if not args.no_solve:
            for spec in specs:
                hfss.set_active_design(spec.name)
                ok = bool(hfss.analyze_setup("Setup60GHz", cores=args.cores, blocking=True))
                if not ok:
                    raise RuntimeError(f"HFSS analyze_setup failed for {spec.name}")
                freqs, s11 = extract_complex_s11(hfss)
                csv_path = project.with_name(f"{spec.name}_wireless_floating_helix_s11.csv")
                write_csv(csv_path, freqs, s11)
                metrics = score_s11(freqs, s11)
                metrics.update({"design": spec.name, "project": str(project), "csv": str(csv_path), "spec": asdict(spec)})
                data_protocol.write_record(project.with_name(f"{spec.name}_wireless_floating_helix_metrics.yaml"), metrics)
                print("[result]", data_protocol.document({k: metrics[k] for k in metrics if k != "spec"}))
                results.append(metrics)
                data_protocol.write_progress(project.with_name(f"{project.stem}_solve_summary.yaml"), results)
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=not bool(grpc_port))
        except Exception:
            pass
    if results and not args.no_plot:
        plot_results(project, results)


if __name__ == "__main__":
    main()
