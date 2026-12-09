"""HFSS two-port waveguide with an explicit 60 GHz lumped-RLC notch sheet.

This is a modeling baseline for the clean sideband requirement.  It is not
claiming the RLC sheet is directly FDM-printable by itself; the surrounding
waveguide dimensions and wall thickness are printable, while the sheet is the
target equivalent impedance that a printable resonator must realize.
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
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import pythonnet  # noqa: F401
    from ansys.aedt.core.generic.settings import settings as pyaedt_settings

    pyaedt_settings.use_grpc_api = bool(os.environ.get("METACLAW_AEDT_GRPC_PORT"))
except Exception:
    pass

from ansys.aedt.core import Hfss

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

from sharp_3d_resonators import Box, create_box, extract_sparameter, mm, set_units  # noqa: E402





@dataclass(frozen=True)
class RlcSpec:
    name: str
    inductance_nh: float
    resistance_ohm: float
    sheet_width_scale: float
    note: str

    @property
    def capacitance_ff(self) -> float:
        f0 = 60e9
        l_h = self.inductance_nh * 1e-9
        c_f = 1.0 / ((2 * math.pi * f0) ** 2 * l_h)
        return c_f * 1e15


def cleanup_project(path: Path) -> None:
    data_protocol.prepare_project(path)


def add_materials(hfss: Hfss) -> None:
    if "Bambu_PLA".lower() not in {str(x).lower() for x in hfss.materials.mat_names_aedt}:
        mat = hfss.materials.add_material("Bambu_PLA")
    else:
        mat = hfss.materials["Bambu_PLA"]
    mat.permittivity = 2.57
    mat.dielectric_loss_tangent = 0.015


def add_waveguide(hfss: Hfss, *, a: float, b: float, wall: float, length: float) -> None:
    x0 = -length / 2
    boxes = [
        Box("air_main_guide", "air", x0, -a / 2, 0.0, length, a, b, (180, 220, 255), 0.88),
        Box("cond_top_wall", "pec", x0, -a / 2 - wall, b, length, a + 2 * wall, wall, solve_inside=False),
        Box("cond_bottom_wall", "pec", x0, -a / 2 - wall, -wall, length, a + 2 * wall, wall, solve_inside=False),
        Box("cond_left_wall", "pec", x0, -a / 2 - wall, 0.0, length, wall, b, solve_inside=False),
        Box("cond_right_wall", "pec", x0, a / 2, 0.0, length, wall, b, solve_inside=False),
    ]
    for box in boxes:
        create_box(hfss, box)


def assign_ports(hfss: Hfss, *, a: float, b: float, length: float) -> None:
    port1_face = hfss.modeler.get_faceid_from_position([-length / 2, 0.0, b / 2], assignment="air_main_guide", units="mm")
    port2_face = hfss.modeler.get_faceid_from_position([length / 2, 0.0, b / 2], assignment="air_main_guide", units="mm")
    if not port1_face or not port2_face:
        raise RuntimeError(f"Could not find wave port faces: {port1_face}, {port2_face}")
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


def add_rlc_sheet(hfss: Hfss, spec: RlcSpec, *, a: float, b: float) -> None:
    sheet_w = a * spec.sheet_width_scale
    c_f = spec.capacitance_ff * 1e-15
    l_h = spec.inductance_nh * 1e-9
    sheet = hfss.modeler.create_rectangle(
        orientation="X",
        origin=["0mm", mm(-sheet_w / 2), "0mm"],
        sizes=[mm(sheet_w), mm(b)],
        name="series_impedance_notch_sheet",
        material="copper",
        is_covered=True,
    )
    if not sheet:
        raise RuntimeError("failed to create series_impedance_notch_sheet")
    try:
        sheet.color = (255, 20, 80)
        sheet.transparency = 0.3
    except Exception:
        pass
    reactance = f"2*pi*Freq*{l_h}H - 1/(2*pi*Freq*{c_f}F)"
    hfss.assign_impedance_to_sheet(
        assignment="series_impedance_notch_sheet",
        name="SeriesLC60GHzImpedance",
        resistance=spec.resistance_ohm,
        reactance=reactance,
    )


def add_setup(hfss: Hfss, fine: bool) -> None:
    hfss["center_freq"] = "60GHz"
    setup = hfss.create_setup("Setup60GHz")
    setup.props["Frequency"] = "center_freq"
    setup.props["MaxDeltaS"] = 0.005
    setup.props["MaximumPasses"] = 15
    setup.props["MinimumPasses"] = 3
    setup.props["MinimumConvergedPasses"] = 2
    setup.props["PercentRefinement"] = 30
    try:
        setup.update()
    except Exception:
        pass
    hfss.create_linear_step_sweep(
        setup="Setup60GHz",
        unit="GHz",
        start_frequency=55.0,
        stop_frequency=70.0,
        step_size=0.025 if fine else 0.05,
        name="Sweep55_70GHz",
        sweep_type="Interpolating",
        save_fields=False,
        save_rad_fields=False,
    )
    for expr, plot_name in (("dB(S(Port2,Port1))", "S21_dB"), ("dB(S(Port1,Port1))", "S11_dB")):
        try:
            hfss.post.create_report(
                expressions=[expr],
                setup_sweep_name="Setup60GHz : Sweep55_70GHz",
                domain="Sweep",
                primary_sweep_variable="Freq",
                plot_name=plot_name,
                report_category="Modal Solution Data",
            )
        except Exception:
            pass


def score(freqs: list[float], s21: list[float], s11: list[float]) -> dict[str, Any]:
    at60 = min(range(len(freqs)), key=lambda i: abs(freqs[i] - 60.0))
    win = [i for i, f in enumerate(freqs) if abs(f - 60.0) <= 0.75]
    notch = min(win, key=lambda i: s21[i])
    side = [i for i, f in enumerate(freqs) if abs(f - 60.0) >= 2.0]
    side_max = max(s21[i] for i in side)
    side_med = sorted(s21[i] for i in side)[len(side) // 2]
    left_max = max(s21[i] for i, f in enumerate(freqs) if 55.0 <= f <= 58.0)
    right_max = max(s21[i] for i, f in enumerate(freqs) if 62.0 <= f <= 70.0)
    threshold = s21[notch] + 3.0
    lo = notch
    while lo > 0 and s21[lo - 1] <= threshold:
        lo -= 1
    hi = notch
    while hi < len(freqs) - 1 and s21[hi + 1] <= threshold:
        hi += 1
    bw = freqs[hi] - freqs[lo] if hi > lo else None
    return {
        "s21_db_at_60": s21[at60],
        "s11_db_at_60": s11[at60],
        "notch_freq_ghz": freqs[notch],
        "notch_s21_db": s21[notch],
        "sideband_max_s21_db": side_max,
        "sideband_median_s21_db": side_med,
        "left_sideband_max_s21_db": left_max,
        "right_sideband_max_s21_db": right_max,
        "notch_depth_vs_sideband_max_db": side_max - s21[notch],
        "notch_3db_bandwidth_ghz": bw,
        "notch_q_from_s21_3db": freqs[notch] / bw if bw else None,
        "passes_clean_notch": abs(freqs[notch] - 60.0) <= 0.5 and s21[notch] <= -10 and side_max - s21[notch] >= 10 and side_med >= -3,
    }


def build_and_solve(args: argparse.Namespace, specs: list[RlcSpec]) -> list[dict[str, Any]]:
    output = Path(args.output).resolve()
    cleanup_project(output)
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
        non_graphical=False if grpc_port else True,
        new_desktop=not bool(grpc_port),
        close_on_exit=False,
        remove_lock=True,
        machine="127.0.0.1" if grpc_port else "",
        port=grpc_port,
    )
    a = 3.76
    b = 1.00
    wall = 0.50
    length = 8.00
    try:
        for spec in specs:
            hfss.insert_design(spec.name, solution_type="Modal")
            hfss.set_active_design(spec.name)
            set_units(hfss)
            add_materials(hfss)
            add_waveguide(hfss, a=a, b=b, wall=wall, length=length)
            add_rlc_sheet(hfss, spec, a=a, b=b)
            assign_ports(hfss, a=a, b=b, length=length)
            add_setup(hfss, args.fine)
        for design_name in list(hfss.design_list):
            if design_name not in {s.name for s in specs}:
                try:
                    hfss.delete_design(design_name)
                except Exception:
                    pass
        hfss.save_project(str(output), overwrite=True)
        manifest = {
            "project": str(output),
            "generated_at_unix": int(time.time()),
            "topology": "printable PEC waveguide plus equivalent series RLC notch sheet",
            "dimensions_mm": {"inner_width": a, "inner_height": b, "wall": wall, "outer_height": b + 2 * wall, "length": length},
            "designs": [{**s.__dict__, "capacitance_ff": s.capacitance_ff} for s in specs],
        }
        data_protocol.write_record(output.with_name(f"{output.stem}_manifest.yaml"), manifest)
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=not bool(grpc_port))
        except Exception:
            pass

    hfss = Hfss(
        project=str(output),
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
            ok = bool(hfss.analyze_setup("Setup60GHz", cores=args.cores, blocking=True))
            if not ok:
                raise RuntimeError(f"HFSS analyze_setup failed for {spec.name}")
            setup_sweep = "Setup60GHz : Sweep55_70GHz"
            freqs, s21 = extract_sparameter(hfss, "S(Port2,Port1)", setup_sweep)
            _, s11 = extract_sparameter(hfss, "S(Port1,Port1)", setup_sweep)
            csv_path = output.parent / f"{spec.name}_rlc_sheet_sparams.csv"
            with csv_path.open("x", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Frequency_GHz", "dB(S(Port2,Port1))", "dB(S(Port1,Port1))"])
                writer.writerows(zip(freqs, s21, s11))
            metrics = score(freqs, s21, s11)
            metrics.update({"design": spec.name, "project": str(output), "csv": str(csv_path), "spec": {**spec.__dict__, "capacitance_ff": spec.capacitance_ff}})
            data_protocol.write_record(output.parent / f"{spec.name}_rlc_sheet_metrics.yaml", metrics)
            print("[result]", data_protocol.document({k: metrics[k] for k in metrics if k != "spec"}))
            results.append(metrics)
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=not bool(grpc_port))
        except Exception:
            pass
    data_protocol.write_progress(output.with_name(f"{output.stem}_solve_summary.yaml"), results)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--grpc-port", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = [
        RlcSpec("rlc_sheet_L1061_R10_Q400", 1.061, 1.0, 0.45, "Target from shunt RLC optimizer: R=1 ohm, Q about 400, C about 6.63 fF."),
        RlcSpec("rlc_sheet_L1061_R20_Q200", 1.061, 2.0, 0.45, "More realistic target from shunt RLC optimizer: R=2 ohm, Q about 200, C about 6.63 fF."),
        RlcSpec("rlc_sheet_L050_R05", 0.50, 0.5, 1.00, "0.50 nH equivalent series resonator"),
        RlcSpec("rlc_sheet_L100_R05", 1.00, 0.5, 1.00, "1.00 nH higher-Q equivalent series resonator"),
        RlcSpec("rlc_sheet_L150_R10", 1.50, 1.0, 0.80, "1.50 nH narrower partial sheet resonator"),
    ]
    results = build_and_solve(args, specs)
    best = sorted(results, key=lambda m: (not m["passes_clean_notch"], -m["notch_depth_vs_sideband_max_db"]))[0]
    print("[best]", data_protocol.document({k: best[k] for k in best if k != "spec"}))


if __name__ == "__main__":
    main()
