"""Build and solve sharp 3D 60 GHz HFSS resonator/filter sensors.

The geometries here are intentionally different from the earlier one-port
metamaterial tags.  They use small iris-coupled waveguide cavities because a
closed 3D cavity can produce a much higher-Q feature than an exposed printed
loop at 60 GHz.

Units are millimeters.  Coordinate convention:

* x: propagation direction through the two-port filter.
* y: broad waveguide dimension.
* z: waveguide height.  The capsule-facing side is the bottom wall at z=0.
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
import time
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
except Exception as exc:  # pragma: no cover - requires the AEDT workstation env
    raise SystemExit(f"PyAEDT import failed. Activate metaclawsim first. Details: {exc}") from exc

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.append(str(HERE))

from solve_and_score import extract_sparameter, log  # noqa: E402





@dataclass(frozen=True)
class Box:
    name: str
    material: str
    x: float
    y: float
    z: float
    dx: float
    dy: float
    dz: float
    color: tuple[int, int, int] = (220, 130, 40)
    transparency: float = 0.15
    solve_inside: bool = True


@dataclass(frozen=True)
class Sheet:
    name: str
    orientation: str
    origin: tuple[float, float, float]
    sizes: tuple[float, float]
    color: tuple[int, int, int] = (20, 220, 255)
    transparency: float = 0.35


@dataclass(frozen=True)
class CavitySpec:
    name: str
    inner_width: float
    inner_height: float
    cavity_length: float
    feed_length: float
    iris_aperture: float
    iris_thickness: float
    wall_thickness: float
    bottom_window_x: float = 0.0
    bottom_window_y: float = 0.0
    pla_window_thickness: float = 0.0
    sample_depth: float = 0.0
    reentrant_post: float = 0.0
    reentrant_gap: float = 0.0
    note: str = ""

    @property
    def total_length(self) -> float:
        return 2 * self.feed_length + self.cavity_length + 2 * self.iris_thickness

    @property
    def outer_width(self) -> float:
        return self.inner_width + 2 * self.wall_thickness

    @property
    def outer_height(self) -> float:
        return self.inner_height + 2 * self.wall_thickness


def mm(value: float) -> str:
    return f"{value:.6f}mm"


def create_box(hfss: Hfss, box: Box) -> Any:
    obj = hfss.modeler.create_box(
        origin=[mm(box.x), mm(box.y), mm(box.z)],
        sizes=[mm(box.dx), mm(box.dy), mm(box.dz)],
        name=box.name,
        material=box.material,
    )
    if obj in (None, False):
        raise RuntimeError(f"HFSS failed to create box {box.name}")
    try:
        obj.color = box.color
        obj.transparency = box.transparency
        obj.solve_inside = box.solve_inside
    except Exception:
        pass
    return obj


def create_sheet(hfss: Hfss, sheet: Sheet) -> Any:
    obj = hfss.modeler.create_rectangle(
        orientation=sheet.orientation,
        origin=[mm(v) for v in sheet.origin],
        sizes=[mm(v) for v in sheet.sizes],
        name=sheet.name,
        material="vacuum",
        is_covered=True,
    )
    if obj in (None, False):
        raise RuntimeError(f"HFSS failed to create sheet {sheet.name}")
    try:
        obj.color = sheet.color
        obj.transparency = sheet.transparency
    except Exception:
        pass
    return obj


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
    if material_exists(hfss, name):
        mat = hfss.materials[name]
    else:
        mat = hfss.materials.add_material(name)
    mat.permittivity = epsr
    mat.dielectric_loss_tangent = tand


def seed_materials(hfss: Hfss, fill_epsr: float, fill_tand: float) -> None:
    hfss["center_freq"] = "60GHz"
    hfss["sweep_start"] = "55GHz"
    hfss["sweep_stop"] = "70GHz"
    hfss["sweep_step"] = "0.1GHz"
    hfss["$fill_epsr"] = str(fill_epsr)
    hfss["$fill_tand"] = str(fill_tand)
    add_or_update_dielectric(hfss, "Bambu_PLA", 2.57, 0.015)
    add_or_update_dielectric(hfss, "Capsule_Fill", "$fill_epsr", "$fill_tand")


def set_units(hfss: Hfss) -> None:
    try:
        hfss.modeler.model_units = "mm"
    except Exception:
        pass
    try:
        hfss.modeler.oeditor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])
    except Exception:
        pass


def waveguide_wall_boxes(spec: CavitySpec) -> list[Box]:
    a = spec.inner_width
    b = spec.inner_height
    wt = spec.wall_thickness
    length = spec.total_length
    x0 = -length / 2
    boxes = [
        Box("cond_top_wall", "pec", x0, -a / 2 - wt, b, length, a + 2 * wt, wt, solve_inside=False),
        Box("cond_left_wall", "pec", x0, -a / 2 - wt, 0.0, length, wt, b, solve_inside=False),
        Box("cond_right_wall", "pec", x0, a / 2, 0.0, length, wt, b, solve_inside=False),
    ]
    boxes.extend(bottom_wall_boxes(spec))
    boxes.extend(iris_boxes(spec))
    boxes.extend(reentrant_boxes(spec))
    boxes.extend(sample_window_boxes(spec))
    return boxes


def air_volume_boxes(spec: CavitySpec) -> list[Box]:
    a = spec.inner_width
    b = spec.inner_height
    ap = min(spec.iris_aperture, a)
    length = spec.total_length
    x_left = -length / 2
    x_right = length / 2
    iris_l0 = -spec.cavity_length / 2 - spec.iris_thickness
    iris_l1 = -spec.cavity_length / 2
    iris_r0 = spec.cavity_length / 2
    iris_r1 = spec.cavity_length / 2 + spec.iris_thickness
    boxes = [
        Box("air_input_guide", "air", x_left, -a / 2, 0.0, iris_l0 - x_left, a, b, (180, 220, 255), 0.88),
        Box("air_left_iris_aperture", "air", iris_l0, -ap / 2, 0.0, spec.iris_thickness, ap, b, (180, 220, 255), 0.88),
        Box("air_right_iris_aperture", "air", iris_r0, -ap / 2, 0.0, spec.iris_thickness, ap, b, (180, 220, 255), 0.88),
        Box("air_output_guide", "air", iris_r1, -a / 2, 0.0, x_right - iris_r1, a, b, (180, 220, 255), 0.88),
    ]
    boxes.extend(cavity_air_boxes(spec))
    return [box for box in boxes if box.dx > 1e-6 and box.dy > 1e-6 and box.dz > 1e-6]


def cavity_air_boxes(spec: CavitySpec) -> list[Box]:
    a = spec.inner_width
    b = spec.inner_height
    x0 = -spec.cavity_length / 2
    if spec.reentrant_post <= 0.0 or spec.reentrant_gap <= 0.0:
        return [Box("air_cavity", "air", x0, -a / 2, 0.0, spec.cavity_length, a, b, (180, 220, 255), 0.88)]

    post = min(spec.reentrant_post, spec.inner_width * 0.8, spec.cavity_length * 0.8)
    post_h = max(spec.inner_height - spec.reentrant_gap, 0.05)
    return [
        Box("air_cavity_y_lower", "air", x0, -a / 2, 0.0, spec.cavity_length, (a - post) / 2, b, (180, 220, 255), 0.88),
        Box("air_cavity_y_upper", "air", x0, post / 2, 0.0, spec.cavity_length, (a - post) / 2, b, (180, 220, 255), 0.88),
        Box("air_cavity_x_lower", "air", x0, -post / 2, 0.0, (spec.cavity_length - post) / 2, post, b, (180, 220, 255), 0.88),
        Box("air_cavity_x_upper", "air", post / 2, -post / 2, 0.0, (spec.cavity_length - post) / 2, post, b, (180, 220, 255), 0.88),
        Box("air_reentrant_gap", "air", -post / 2, -post / 2, post_h, post, post, spec.inner_height - post_h, (180, 220, 255), 0.88),
    ]


def bottom_wall_boxes(spec: CavitySpec) -> list[Box]:
    a = spec.inner_width
    wt = spec.wall_thickness
    length = spec.total_length
    x0 = -length / 2
    y0 = -a / 2 - wt
    z0 = -wt
    if spec.bottom_window_x <= 0.0 or spec.bottom_window_y <= 0.0:
        return [Box("cond_bottom_wall", "pec", x0, y0, z0, length, a + 2 * wt, wt, solve_inside=False)]

    wx = min(spec.bottom_window_x, spec.cavity_length * 0.9)
    wy = min(spec.bottom_window_y, a * 0.9)
    pieces = [
        Box("cond_bottom_inlet", "pec", x0, y0, z0, (length - wx) / 2, a + 2 * wt, wt, solve_inside=False),
        Box("cond_bottom_outlet", "pec", wx / 2, y0, z0, (length - wx) / 2, a + 2 * wt, wt, solve_inside=False),
        Box("cond_bottom_window_left", "pec", -wx / 2, y0, z0, wx, (a - wy) / 2 + wt, wt, solve_inside=False),
        Box("cond_bottom_window_right", "pec", -wx / 2, wy / 2, z0, wx, (a - wy) / 2 + wt, wt, solve_inside=False),
    ]
    return pieces


def iris_boxes(spec: CavitySpec) -> list[Box]:
    a = spec.inner_width
    b = spec.inner_height
    ap = spec.iris_aperture
    iris_side = max((a - ap) / 2, 0.0)
    if iris_side <= 1e-6:
        return []
    boxes: list[Box] = []
    for side, xc in (("left", -spec.cavity_length / 2 - spec.iris_thickness / 2), ("right", spec.cavity_length / 2 + spec.iris_thickness / 2)):
        x = xc - spec.iris_thickness / 2
        boxes.append(
            Box(
                f"cond_{side}_iris_lower_bar",
                "pec",
                x,
                -a / 2,
                0.0,
                spec.iris_thickness,
                iris_side,
                b,
                solve_inside=False,
            )
        )
        boxes.append(
            Box(
                f"cond_{side}_iris_upper_bar",
                "pec",
                x,
                ap / 2,
                0.0,
                spec.iris_thickness,
                iris_side,
                b,
                solve_inside=False,
            )
        )
    return boxes


def reentrant_boxes(spec: CavitySpec) -> list[Box]:
    if spec.reentrant_post <= 0.0 or spec.reentrant_gap <= 0.0:
        return []
    post_w = spec.reentrant_post
    post_h = max(spec.inner_height - spec.reentrant_gap, 0.05)
    return [
        Box(
            "cond_reentrant_center_post",
            "pec",
            -post_w / 2,
            -post_w / 2,
            0.0,
            post_w,
            post_w,
            post_h,
            color=(255, 95, 30),
            transparency=0.05,
            solve_inside=False,
        )
    ]


def sample_window_boxes(spec: CavitySpec) -> list[Box]:
    if spec.bottom_window_x <= 0.0 or spec.bottom_window_y <= 0.0:
        return []
    boxes: list[Box] = []
    wx = min(spec.bottom_window_x, spec.cavity_length * 0.9)
    wy = min(spec.bottom_window_y, spec.inner_width * 0.9)
    if spec.pla_window_thickness > 0.0:
        boxes.append(
            Box(
                "pla_capsule_window",
                "Bambu_PLA",
                -wx / 2,
                -wy / 2,
                -spec.pla_window_thickness,
                wx,
                wy,
                spec.pla_window_thickness,
                color=(70, 145, 220),
                transparency=0.45,
            )
        )
    if spec.sample_depth > 0.0:
        boxes.append(
            Box(
                "capsule_fill_under_window",
                "Capsule_Fill",
                -wx / 2,
                -wy / 2,
                -(spec.pla_window_thickness + spec.sample_depth),
                wx,
                wy,
                spec.sample_depth,
                color=(230, 180, 90),
                transparency=0.45,
            )
        )
    return boxes


def port_sheets(spec: CavitySpec) -> list[Sheet]:
    a = spec.inner_width
    b = spec.inner_height
    x_left = -spec.total_length / 2
    x_right = spec.total_length / 2
    return [
        Sheet("Port1_sheet", "X", (x_left, -a / 2, 0.0), (a, b)),
        Sheet("Port2_sheet", "X", (x_right, -a / 2, 0.0), (a, b)),
    ]


def assign_ports(hfss: Hfss, spec: CavitySpec) -> None:
    port1_face = hfss.modeler.get_faceid_from_position(
        [-spec.total_length / 2, 0.0, spec.inner_height / 2],
        assignment="air_input_guide",
        units="mm",
    )
    port2_face = hfss.modeler.get_faceid_from_position(
        [spec.total_length / 2, 0.0, spec.inner_height / 2],
        assignment="air_output_guide",
        units="mm",
    )
    if not port1_face or not port2_face:
        raise RuntimeError(f"Could not resolve wave port faces for {spec.name}: {port1_face}, {port2_face}")
    hfss.wave_port(
        assignment=port1_face,
        create_port_sheet=False,
        modes=1,
        impedance=50,
        name="Port1",
        renormalize=True,
        characteristic_impedance="Zpi",
    )
    hfss.wave_port(
        assignment=port2_face,
        create_port_sheet=False,
        modes=1,
        impedance=50,
        name="Port2",
        renormalize=True,
        characteristic_impedance="Zpi",
    )


def create_setup_and_sweep(hfss: Hfss, fine: bool = False) -> None:
    setup = hfss.create_setup("Setup60GHz")
    setup.props["Frequency"] = "center_freq"
    setup.props["MaxDeltaS"] = 0.01
    setup.props["MaximumPasses"] = 15
    setup.props["MinimumPasses"] = 3
    setup.props["MinimumConvergedPasses"] = 2
    setup.props["PercentRefinement"] = 30
    setup.props["BasisOrder"] = 1
    try:
        setup.update()
    except Exception:
        pass

    step = 0.05 if fine else 0.1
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


def build_design(hfss: Hfss, spec: CavitySpec, fill_epsr: float, fill_tand: float, fine: bool = False) -> None:
    set_units(hfss)
    hfss.solution_type = "Modal"
    seed_materials(hfss, fill_epsr, fill_tand)

    hfss["wg_inner_width"] = mm(spec.inner_width)
    hfss["wg_inner_height"] = mm(spec.inner_height)
    hfss["cavity_length"] = mm(spec.cavity_length)
    hfss["iris_aperture"] = mm(spec.iris_aperture)
    hfss["wall_thickness"] = mm(spec.wall_thickness)

    for box in air_volume_boxes(spec):
        create_box(hfss, box)
    for box in waveguide_wall_boxes(spec):
        create_box(hfss, box)
    assign_ports(hfss, spec)
    create_setup_and_sweep(hfss, fine=fine)
    create_reports(hfss)


def cleanup_project(path: Path) -> None:
    data_protocol.prepare_project(path)


def open_project(path: Path, first_design: str, graphical: bool) -> Hfss:
    cleanup_project(path)
    hfss = Hfss(
        project=str(path),
        design=None,
        solution_type="Modal",
        non_graphical=not graphical,
        new_desktop=True,
        close_on_exit=False,
        remove_lock=True,
    )
    hfss.insert_design(first_design, solution_type="Modal")
    hfss.set_active_design(first_design)
    return hfss


def write_manifest(path: Path, specs: list[CavitySpec], args: argparse.Namespace) -> Path:
    manifest = {
        "project": str(path),
        "generated_at_unix": int(time.time()),
        "frequency_ghz": 60.0,
        "purpose": "sharp 3D two-port cavity/filter resonators for capsule dielectric sensing",
        "materials": {
            "conductive_PLA": "modeled as PEC",
            "Bambu_PLA": {"epsr": 2.57, "tan_delta": 0.015},
            "Capsule_Fill": {"epsr_variable": "$fill_epsr", "tan_delta_variable": "$fill_tand"},
        },
        "ports": "two wave ports, Port1 and Port2, exciting the TE10-like waveguide mode",
        "recommended_metrics": ["dB(S(Port2,Port1)) peak", "dB(S(Port1,Port1)) dip", "loaded Q from S21 3 dB bandwidth"],
        "sweep_ghz": {"start": 55.0, "stop": 70.0, "step": 0.05 if args.fine else 0.1},
        "defaults": {"fill_epsr": args.fill_epsr, "fill_tand": args.fill_tand},
        "designs": [asdict(spec) for spec in specs],
    }
    manifest_path = path.with_name(f"{path.stem}_manifest.yaml")
    data_protocol.write_record(manifest_path, manifest)
    return manifest_path


def build_project(args: argparse.Namespace, specs: list[CavitySpec]) -> Path:
    output = Path(args.output).resolve()
    print(f"[build] output: {output}")
    print(f"[build] designs: {', '.join(spec.name for spec in specs)}")
    hfss = open_project(output, specs[0].name, args.graphical)
    try:
        for index, spec in enumerate(specs):
            if index > 0:
                hfss.insert_design(spec.name, solution_type="Modal")
                hfss.set_active_design(spec.name)
            print(f"[build] creating {spec.name}: {spec.note}")
            build_design(hfss, spec, args.fill_epsr, args.fill_tand, fine=args.fine)
        saved = hfss.save_project(str(output), overwrite=True)
        manifest_path = write_manifest(output, specs, args)
        print(f"[build] saved AEDT: {output} (saved={saved})")
        print(f"[build] manifest: {manifest_path}")
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=True)
        except Exception:
            pass
    return output


def db_at(freqs: list[float], values: list[float], target: float) -> tuple[float, float]:
    idx = min(range(len(freqs)), key=lambda i: abs(freqs[i] - target))
    return freqs[idx], values[idx]


def contiguous_3db_bandwidth(freqs: list[float], s21_db: list[float], peak_idx: int) -> float | None:
    threshold = s21_db[peak_idx] - 3.0
    left = peak_idx
    while left > 0 and s21_db[left - 1] >= threshold:
        left -= 1
    right = peak_idx
    while right < len(freqs) - 1 and s21_db[right + 1] >= threshold:
        right += 1
    if left == right:
        return None
    return freqs[right] - freqs[left]


def contiguous_notch_3db_bandwidth(freqs: list[float], s21_db: list[float], notch_idx: int) -> float | None:
    threshold = s21_db[notch_idx] + 3.0
    left = notch_idx
    while left > 0 and s21_db[left - 1] <= threshold:
        left -= 1
    right = notch_idx
    while right < len(freqs) - 1 and s21_db[right + 1] <= threshold:
        right += 1
    if left == right:
        return None
    return freqs[right] - freqs[left]


def score_filter(freqs: list[float], s21_db: list[float], s11_db: list[float], target: float) -> dict[str, Any]:
    if not freqs:
        raise RuntimeError("No solution data")
    window = [i for i, f in enumerate(freqs) if abs(f - target) <= 0.75] or list(range(len(freqs)))
    peak_idx = max(window, key=lambda i: s21_db[i])
    notch_idx = min(window, key=lambda i: s21_db[i])
    dip_idx = min(window, key=lambda i: s11_db[i])
    offband = [i for i, f in enumerate(freqs) if abs(f - target) >= 1.5]
    offband_peak = max((s21_db[i] for i in offband), default=max(s21_db))
    bw_3db = contiguous_3db_bandwidth(freqs, s21_db, peak_idx)
    loaded_q = freqs[peak_idx] / bw_3db if bw_3db and bw_3db > 0 else None
    notch_bw_3db = contiguous_notch_3db_bandwidth(freqs, s21_db, notch_idx)
    notch_q = freqs[notch_idx] / notch_bw_3db if notch_bw_3db and notch_bw_3db > 0 else None
    target_freq, s21_target = db_at(freqs, s21_db, target)
    _, s11_target = db_at(freqs, s11_db, target)
    return {
        "target_ghz": target,
        "nearest_frequency_ghz": target_freq,
        "s21_db_at_target": s21_target,
        "s11_db_at_target": s11_target,
        "window_peak_s21_frequency_ghz": freqs[peak_idx],
        "window_peak_s21_db": s21_db[peak_idx],
        "window_min_s21_frequency_ghz": freqs[notch_idx],
        "window_min_s21_db": s21_db[notch_idx],
        "window_min_s11_frequency_ghz": freqs[dip_idx],
        "window_min_s11_db": s11_db[dip_idx],
        "s21_offband_max_db_excluding_1p5ghz": offband_peak,
        "s21_peak_to_offband_db": s21_db[peak_idx] - offband_peak,
        "s21_3db_bandwidth_ghz": bw_3db,
        "loaded_q_from_s21_3db": loaded_q,
        "s21_notch_depth_vs_offband_db": offband_peak - s21_db[notch_idx],
        "s21_notch_3db_bandwidth_ghz": notch_bw_3db,
        "notch_q_from_s21_3db": notch_q,
        "passes_sharp_60ghz_candidate": (
            abs(freqs[notch_idx] - target) <= 0.5
            and s21_db[notch_idx] <= -10.0
            and offband_peak - s21_db[notch_idx] >= 10.0
            and (notch_q is None or notch_q >= 20.0)
        ),
    }


def solve_designs(args: argparse.Namespace, specs: list[CavitySpec]) -> list[dict[str, Any]]:
    project = Path(args.output).resolve()
    out_dir = project.parent
    run_log = out_dir / f"{project.stem}_solve.log"
    summary_path = out_dir / f"{project.stem}_solve_summary.yaml"
    data_protocol.require_new([run_log])
    log(run_log, f"opening project {project}")
    hfss = Hfss(
        project=str(project),
        design=specs[0].name,
        solution_type="Modal",
        non_graphical=True,
        new_desktop=True,
        close_on_exit=False,
        remove_lock=True,
    )
    results: list[dict[str, Any]] = []
    try:
        for spec in specs:
            hfss.set_active_design(spec.name)
            log(run_log, f"validating {spec.name}")
            validation = int(hfss.validate_simple(log_file=str(out_dir / f"{spec.name}_validate.log")))
            log(run_log, f"{spec.name}: ValidateDesign returned {validation}")
            if validation != 1:
                raise RuntimeError(f"HFSS ValidateDesign failed for {spec.name}")
            log(run_log, f"{spec.name}: solving Setup60GHz with {args.cores} cores")
            ok = bool(hfss.analyze_setup("Setup60GHz", cores=args.cores, blocking=True))
            log(run_log, f"{spec.name}: analyze_setup returned {ok}")
            if not ok:
                raise RuntimeError(f"HFSS analyze_setup failed for {spec.name}")

            setup_sweep = "Setup60GHz : Sweep55_70GHz"
            freqs, s21_db = extract_sparameter(hfss, "S(Port2,Port1)", setup_sweep)
            _, s11_db = extract_sparameter(hfss, "S(Port1,Port1)", setup_sweep)
            csv_path = out_dir / f"{spec.name}_sharp3d_sparams.csv"
            with csv_path.open("x", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Frequency_GHz", "dB(S(Port2,Port1))", "dB(S(Port1,Port1))"])
                writer.writerows(zip(freqs, s21_db, s11_db))
            metrics = score_filter(freqs, s21_db, s11_db, 60.0)
            metrics.update({"design": spec.name, "project": str(project), "csv": str(csv_path), "spec": asdict(spec)})
            metrics_path = out_dir / f"{spec.name}_sharp3d_metrics.yaml"
            data_protocol.write_record(metrics_path, metrics)
            log(run_log, f"{spec.name}: metrics {data_protocol.document(metrics)}")
            results.append(metrics)
        data_protocol.write_progress(summary_path, results)
        log(run_log, f"summary written to {summary_path}")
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
    fig, (ax_s21, ax_s11) = plt.subplots(2, 1, figsize=(8.5, 7.0), sharex=True)
    for item in results:
        csv_path = Path(item["csv"])
        freqs: list[float] = []
        s21: list[float] = []
        s11: list[float] = []
        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                freqs.append(float(row["Frequency_GHz"]))
                s21.append(float(row["dB(S(Port2,Port1))"]))
                s11.append(float(row["dB(S(Port1,Port1))"]))
        label = item["design"]
        ax_s21.plot(freqs, s21, label=label)
        ax_s11.plot(freqs, s11, label=label)
    ax_s21.axvline(60.0, color="black", lw=0.8, ls=":")
    ax_s11.axvline(60.0, color="black", lw=0.8, ls=":")
    ax_s21.set_ylabel("S21 (dB)")
    ax_s11.set_ylabel("S11 (dB)")
    ax_s11.set_xlabel("Frequency (GHz)")
    ax_s21.grid(True, alpha=0.3)
    ax_s11.grid(True, alpha=0.3)
    ax_s21.legend(fontsize=7, loc="best")
    fig.tight_layout()
    png = project.with_name(f"{project.stem}_sparams.png")
    data_protocol.save_figure(fig, png, dpi=180)
    print(f"[plot] wrote {png}")


SPEC_LIBRARY: dict[str, CavitySpec] = {
    "wg_iris_60a": CavitySpec(
        name="wg_iris_60a",
        inner_width=3.76,
        inner_height=1.20,
        cavity_length=3.35,
        feed_length=2.00,
        iris_aperture=2.00,
        iris_thickness=0.40,
        wall_thickness=0.40,
        note="2.0 mm outer height, WR-15-width iris-coupled half-wave cavity.",
    ),
    "wg_iris_60b": CavitySpec(
        name="wg_iris_60b",
        inner_width=3.76,
        inner_height=1.20,
        cavity_length=3.15,
        feed_length=2.00,
        iris_aperture=2.00,
        iris_thickness=0.40,
        wall_thickness=0.40,
        note="Shorter cavity to pull the passband above the 60 GHz candidate.",
    ),
    "wg_iris_60c": CavitySpec(
        name="wg_iris_60c",
        inner_width=3.76,
        inner_height=1.20,
        cavity_length=3.55,
        feed_length=2.00,
        iris_aperture=2.00,
        iris_thickness=0.40,
        wall_thickness=0.40,
        note="Longer cavity to pull the passband below the 60 GHz candidate.",
    ),
    "wg_iris_60d_weak": CavitySpec(
        name="wg_iris_60d_weak",
        inner_width=3.76,
        inner_height=1.20,
        cavity_length=3.35,
        feed_length=2.00,
        iris_aperture=1.60,
        iris_thickness=0.40,
        wall_thickness=0.40,
        note="Weaker 1.60 mm iris aperture for a sharper, lower-coupled response.",
    ),
    "wg_iris_60e_tall": CavitySpec(
        name="wg_iris_60e_tall",
        inner_width=3.76,
        inner_height=1.88,
        cavity_length=3.35,
        feed_length=2.00,
        iris_aperture=2.00,
        iris_thickness=0.40,
        wall_thickness=0.40,
        note="WR-15-like inner height; thicker but lower conductor loss/current crowding.",
    ),
    "wg_iris_60f_window": CavitySpec(
        name="wg_iris_60f_window",
        inner_width=3.76,
        inner_height=1.20,
        cavity_length=3.35,
        feed_length=2.00,
        iris_aperture=1.60,
        iris_thickness=0.40,
        wall_thickness=0.40,
        bottom_window_x=1.20,
        bottom_window_y=0.80,
        pla_window_thickness=0.20,
        sample_depth=1.00,
        note="Weak-coupled cavity with a small capsule-facing PLA/sample perturbation window.",
    ),
    "wg_reentrant_60a": CavitySpec(
        name="wg_reentrant_60a",
        inner_width=3.76,
        inner_height=1.20,
        cavity_length=2.45,
        feed_length=2.00,
        iris_aperture=1.60,
        iris_thickness=0.40,
        wall_thickness=0.40,
        reentrant_post=0.60,
        reentrant_gap=0.30,
        note="Compact evanescent/re-entrant loaded cavity, 0.30 mm top gap.",
    ),
    "wg_reentrant_60b": CavitySpec(
        name="wg_reentrant_60b",
        inner_width=3.76,
        inner_height=1.20,
        cavity_length=2.80,
        feed_length=2.00,
        iris_aperture=1.60,
        iris_thickness=0.40,
        wall_thickness=0.40,
        reentrant_post=0.60,
        reentrant_gap=0.45,
        note="Re-entrant loaded cavity with a longer cell and more printable 0.45 mm gap.",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--designs", nargs="+", choices=sorted(SPEC_LIBRARY), default=list(SPEC_LIBRARY))
    parser.add_argument("--fill-epsr", type=float, default=3.0)
    parser.add_argument("--fill-tand", type=float, default=0.02)
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--fine", action="store_true", help="Use 0.05 GHz sweep spacing instead of 0.1 GHz.")
    parser.add_argument("--graphical", action="store_true", help="Build in graphical AEDT.")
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
            abs(item["window_min_s21_frequency_ghz"] - 60.0),
            -(item["notch_q_from_s21_3db"] or 0.0),
            -item["s21_notch_depth_vs_offband_db"],
        ),
    )[0]
    print("[best]", data_protocol.document({k: best[k] for k in best if k != "spec"}))


if __name__ == "__main__":
    main()
