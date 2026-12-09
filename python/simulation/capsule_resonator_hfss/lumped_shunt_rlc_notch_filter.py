"""HFSS microstrip target with an explicit shunt series-RLC 60 GHz notch.

This model is a target and debugging fixture, not a direct FDM geometry claim.
It uses the same printable PLA-supported through line as
``vertical_open_stub_notch_filter.py`` but replaces the failed physical post
with an HFSS lumped RLC boundary between the signal trace and the reference
ground.  A passing result here defines the impedance response a printable 3D
resonator must realize.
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

from ansys.aedt.core import Hfss

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

from vertical_open_stub_notch_filter import (  # noqa: E402
    StubSpec,
    add_air_region,
    add_pla_support,
    add_reference_ground,
    add_setup,
    add_signal_conductor,
    assign_ports,
    create_reports,
    db,
    extract_complex,
    plot_results,
    score,
    write_csv,
)
from sharp_3d_resonators import Box, create_box, mm, seed_materials, set_units  # noqa: E402





@dataclass(frozen=True)
class RlcTargetSpec:
    name: str
    inductance_nh: float
    resistance_ohm: float
    coupling_pad_x: float = 0.50
    coupling_pad_y: float = 0.50
    line: StubSpec = StubSpec(name="line_no_physical_stub", stub_h=0.0)
    note: str = ""

    @property
    def capacitance_ff(self) -> float:
        f0 = 60e9
        l_h = self.inductance_nh * 1e-9
        return 1e15 / ((2 * math.pi * f0) ** 2 * l_h)


def cleanup_project(path: Path) -> None:
    data_protocol.prepare_project(path)


def add_center_marker(hfss: Hfss, spec: RlcTargetSpec) -> str:
    line = spec.line
    # A small PEC pad touches the signal trace and gives the RLC boundary a
    # localized assignment object instead of the whole through line.
    create_box(
        hfss,
        Box(
            "cond_signal_rlc_pad",
            "pec",
            -spec.coupling_pad_x / 2,
            -spec.coupling_pad_y / 2,
            line.signal_z,
            spec.coupling_pad_x,
            spec.coupling_pad_y,
            line.line_t,
            (255, 120, 20),
            0.04,
            solve_inside=False,
        ),
    )
    return "cond_signal_rlc_pad"


def add_lumped_target(hfss: Hfss, spec: RlcTargetSpec, signal_name: str, ref_name: str) -> None:
    line = spec.line
    sheet = hfss.modeler.create_rectangle(
        orientation="X",
        origin=["0mm", mm(-spec.coupling_pad_y / 2), mm(line.ground_t)],
        sizes=[mm(spec.coupling_pad_y), mm(line.substrate_h)],
        name="series_rlc_shunt_sheet",
        material="vacuum",
        is_covered=True,
    )
    if not sheet:
        raise RuntimeError("Failed to create series_rlc_shunt_sheet")
    try:
        sheet.color = (255, 20, 80)
        sheet.transparency = 0.15
    except Exception:
        pass
    boundary = hfss.assign_lumped_rlc_to_sheet(
        assignment="series_rlc_shunt_sheet",
        start_direction=hfss.axis_directions.ZNeg,
        name="SeriesRLC_60GHz_Target",
        rlc_type="Series",
        resistance=spec.resistance_ohm,
        inductance=spec.inductance_nh * 1e-9,
        capacitance=spec.capacitance_ff * 1e-15,
    )
    if boundary in (None, False):
        raise RuntimeError("Failed to create SeriesRLC_60GHz_Target")


def build_design(hfss: Hfss, spec: RlcTargetSpec, fine: bool) -> None:
    line = spec.line
    set_units(hfss)
    hfss.solution_type = "Modal"
    seed_materials(hfss, fill_epsr=3.0, fill_tand=0.02)
    hfss["target_l_nh"] = str(spec.inductance_nh)
    hfss["target_c_ff"] = str(spec.capacitance_ff)
    hfss["target_r_ohm"] = str(spec.resistance_ohm)
    add_air_region(hfss, line)
    signal = add_signal_conductor(hfss, line)
    pad = add_center_marker(hfss, spec)
    try:
        united = hfss.modeler.unite([signal, pad], keep_originals=False)
        if isinstance(united, str):
            signal = united
    except Exception:
        pass
    reference = add_reference_ground(hfss, line)
    add_pla_support(hfss, line, [signal, reference])
    assign_ports(hfss, signal, reference)
    add_lumped_target(hfss, spec, signal, reference)
    add_setup(hfss, fine=fine)
    create_reports(hfss)


def spec_library() -> dict[str, RlcTargetSpec]:
    specs = [
        RlcTargetSpec("target_L1061_R01", 1.061, 1.0, note="Optimizer target: deep, narrow 60 GHz shunt series LC."),
        RlcTargetSpec("target_L1061_R02", 1.061, 2.0, note="Slightly lossier target."),
        RlcTargetSpec(
            "target_L10610_R10",
            10.61032953945969,
            10.0,
            note="Strict-gate target from analytical shunt RLC: Q=400, -10.9 dB at 60 GHz, recovered passbands.",
        ),
        RlcTargetSpec("target_L1500_R02", 1.500, 2.0, note="Higher inductance target for narrower reactance slope."),
        RlcTargetSpec("target_L2000_R03", 2.000, 3.0, note="Aggressive high-inductance target."),
    ]
    return {spec.name: spec for spec in specs}


SPEC_LIBRARY = spec_library()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--designs", nargs="+", choices=sorted(SPEC_LIBRARY), default=list(SPEC_LIBRARY))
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
    manifest = [
        {
            **asdict(spec),
            "capacitance_ff": spec.capacitance_ff,
            "topology": "PLA-supported through line with explicit HFSS shunt series-RLC boundary",
            "status": "target model, not direct printable geometry",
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
            freqs, s21 = extract_complex(hfss, "S(Port2,Port1)")
            _, s11 = extract_complex(hfss, "S(Port1,Port1)")
            s21_db = db(s21)
            s11_db = db(s11)
            csv_path = project.with_name(f"{spec.name}_lumped_target_sparams.csv")
            write_csv(csv_path, freqs, s21_db, s11_db)
            metrics = score(freqs, s21_db, s11_db)
            metrics.update(
                {
                    "design": spec.name,
                    "project": str(project),
                    "csv": str(csv_path),
                    "spec": {**asdict(spec), "capacitance_ff": spec.capacitance_ff},
                }
            )
            data_protocol.write_record(project.with_name(f"{spec.name}_lumped_target_metrics.yaml"), metrics)
            print("[result]", data_protocol.document({k: metrics[k] for k in metrics if k != "spec"}))
            results.append(metrics)
            data_protocol.write_progress(project.with_name(f"{project.stem}_solve_summary.yaml"), results)
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=not bool(grpc_port))
        except Exception:
            pass
    if not args.no_plot:
        plot_results(project, results, "HFSS shunt series-RLC target notch")
    if results:
        best = sorted(
            results,
            key=lambda item: (
                not item["passes_selective_notch"],
                abs(item["notch_freq_ghz"] - 60.0),
                -item["notch_depth_vs_sideband_median_db"],
            ),
        )[0]
        print("[best]", data_protocol.document({k: best[k] for k in best if k != "spec"}))


if __name__ == "__main__":
    main()
