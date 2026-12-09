"""HFSS PLA-supported side-coupled microstrip ring notch filters at 60 GHz.

A microstrip ring is a standard compact bandstop resonator: the through line
is continuous, and a nearby closed ring stores energy only near the ring mode.
For PLA at 60 GHz, lambda_g is roughly 3.4 mm, so a square ring with about
0.85 mm centerline side length is a plausible first-order target.  The sweep
below keeps conductive traces at 0.50 mm and includes printable 0.35-0.55 mm
coupling gaps.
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

from ansys.aedt.core import Hfss

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

from sharp_3d_resonators import Box, create_box, mm, seed_materials, set_units  # noqa: E402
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





@dataclass(frozen=True)
class RingSpec:
    name: str
    center_side: float
    coupling_gap: float
    trace_w: float = 0.50
    line: StubSpec = StubSpec(name="line_no_physical_stub", stub_h=0.0, support_y=4.5)
    note: str = ""

    @property
    def outer_side(self) -> float:
        return self.center_side + self.trace_w

    @property
    def inner_side(self) -> float:
        return max(0.0, self.center_side - self.trace_w)

    @property
    def centerline_perimeter(self) -> float:
        return 4.0 * self.center_side


def cleanup_project(path: Path) -> None:
    data_protocol.prepare_project(path)


def unite_or_first(hfss: Hfss, names: list[str]) -> str:
    try:
        result = hfss.modeler.unite(names, keep_originals=False)
        if isinstance(result, str):
            return result
    except Exception:
        pass
    return names[0]


def add_square_ring(hfss: Hfss, spec: RingSpec) -> str:
    line = spec.line
    z = line.signal_z
    t = line.line_t
    w = spec.trace_w
    outer = spec.outer_side
    y0 = line.trace_w / 2 + spec.coupling_gap
    x0 = -outer / 2
    names = []
    boxes = [
        Box("cond_ring_near_bar", "pec", x0, y0, z, outer, w, t, (60, 180, 80), 0.05, solve_inside=False),
        Box("cond_ring_far_bar", "pec", x0, y0 + outer - w, z, outer, w, t, (60, 180, 80), 0.05, solve_inside=False),
        Box("cond_ring_left_bar", "pec", x0, y0, z, w, outer, t, (60, 180, 80), 0.05, solve_inside=False),
        Box("cond_ring_right_bar", "pec", x0 + outer - w, y0, z, w, outer, t, (60, 180, 80), 0.05, solve_inside=False),
    ]
    for box in boxes:
        create_box(hfss, box)
        names.append(box.name)
    return unite_or_first(hfss, names)


def build_design(hfss: Hfss, spec: RingSpec, fine: bool) -> None:
    line = spec.line
    set_units(hfss)
    hfss.solution_type = "Modal"
    seed_materials(hfss, fill_epsr=3.0, fill_tand=0.02)
    hfss["ring_center_side"] = mm(spec.center_side)
    hfss["ring_gap"] = mm(spec.coupling_gap)
    hfss["ring_perimeter"] = mm(spec.centerline_perimeter)
    add_air_region(hfss, line)
    signal = add_signal_conductor(hfss, line)
    reference = add_reference_ground(hfss, line)
    ring = add_square_ring(hfss, spec)
    add_pla_support(hfss, line, [signal, reference, ring])
    assign_ports(hfss, signal, reference)
    add_setup(hfss, fine=fine)
    create_reports(hfss)


def spec_library() -> dict[str, RingSpec]:
    specs = []
    for side in (0.80, 0.90, 1.00, 1.10, 1.20):
        for gap in (0.35, 0.45, 0.55):
            specs.append(
                RingSpec(
                    name=f"ring_s{int(round(side * 100)):03d}_g{int(round(gap * 100)):03d}",
                    center_side=side,
                    coupling_gap=gap,
                    note=f"Square microstrip ring, centerline side {side:.2f} mm, coupling gap {gap:.2f} mm.",
                )
            )
    return {spec.name: spec for spec in specs}


SPEC_LIBRARY = spec_library()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--designs", nargs="+", choices=sorted(SPEC_LIBRARY), default=[
        "ring_s080_g035",
        "ring_s090_g035",
        "ring_s100_g035",
        "ring_s090_g045",
        "ring_s100_g045",
        "ring_s110_g045",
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
    manifest = [
        {
            **asdict(spec),
            "outer_side_mm": spec.outer_side,
            "inner_side_mm": spec.inner_side,
            "centerline_perimeter_mm": spec.centerline_perimeter,
            "topology": "PLA-supported continuous microstrip with side-coupled square ring",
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
            csv_path = project.with_name(f"{spec.name}_ring_sparams.csv")
            write_csv(csv_path, freqs, s21_db, s11_db)
            metrics = score(freqs, s21_db, s11_db)
            metrics.update({"design": spec.name, "project": str(project), "csv": str(csv_path), "spec": asdict(spec)})
            data_protocol.write_record(project.with_name(f"{spec.name}_ring_metrics.yaml"), metrics)
            print("[result]", data_protocol.document({k: metrics[k] for k in metrics if k != "spec"}))
            results.append(metrics)
            data_protocol.write_progress(project.with_name(f"{project.stem}_solve_summary.yaml"), results)
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=not bool(grpc_port))
        except Exception:
            pass
    if not args.no_plot:
        plot_results(project, results, "HFSS PLA-supported side-coupled microstrip ring notch")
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
