"""Build AEDT/HFSS projects for 60 GHz capsule resonator tags.

Experimental entrypoint; the reviewed builder contract remains refused.
Caller-provided --output is required. See README.md before any native use.

The output must be a new caller-provided AEDT project path.
"""

from __future__ import annotations

import argparse
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))

import os
import shutil
import subprocess
import sys
import time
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
except Exception as exc:  # pragma: no cover - exercised in user's HFSS env
    raise SystemExit(f"PyAEDT import failed. Activate metaclawsim first. Details: {exc}") from exc

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent))
    from geometry import (  # type: ignore
        AIR_MARGIN,
        CAPSULE_FILL_T,
        CAPSULE_SHELL_T,
        TAGS,
        TAG_TOTAL_T,
        Box,
        ResonatorTag,
        air_box,
        pla_boxes,
        sample_boxes,
    )
else:
    from .geometry import (
        AIR_MARGIN,
        CAPSULE_FILL_T,
        CAPSULE_SHELL_T,
        TAGS,
        TAG_TOTAL_T,
        Box,
        ResonatorTag,
        air_box,
        pla_boxes,
        sample_boxes,
    )


ROOT = Path(__file__).resolve().parents[3]
MANIFEST_NAME = "capsule_resonators_60ghz_manifest.yaml"
NATIVE_SCRIPT = Path(__file__).resolve().parent / "aedt_native_build.py"


def mm(value: float) -> str:
    return f"{value:.6f}mm"


def ghz(value: float) -> str:
    return f"{value:.6f}GHz"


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


def seed_variables_and_materials(
    hfss: Hfss,
    *,
    fill_epsr: float,
    fill_tand: float,
    shell_epsr: float,
    shell_tand: float,
) -> None:
    hfss["$fill_epsr"] = str(fill_epsr)
    hfss["$fill_tand"] = str(fill_tand)
    hfss["$shell_epsr"] = str(shell_epsr)
    hfss["$shell_tand"] = str(shell_tand)
    hfss["center_freq"] = "60GHz"
    hfss["sweep_start"] = "55GHz"
    hfss["sweep_stop"] = "70GHz"
    hfss["sweep_step"] = "0.1GHz"

    add_or_update_dielectric(hfss, "Bambu_PLA", 2.57, 0.015)
    add_or_update_dielectric(hfss, "Capsule_Shell", "$shell_epsr", "$shell_tand")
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


def set_visual(obj: Any, box: Box) -> None:
    try:
        obj.color = box.color
    except Exception:
        pass
    try:
        obj.transparency = box.transparency
    except Exception:
        pass


def create_box(hfss: Hfss, box: Box) -> Any:
    obj = hfss.modeler.create_box(
        origin=[mm(box.x), mm(box.y), mm(box.z)],
        sizes=[mm(box.dx), mm(box.dy), mm(box.dz)],
        name=box.name,
        material=box.material,
    )
    if obj is None or obj is False:
        raise RuntimeError(f"HFSS failed to create box: {box.name}")
    set_visual(obj, box)
    try:
        obj.solve_inside = box.solve_inside
    except Exception:
        pass
    return obj


def positive_overlap(a: Box, b: Box) -> bool:
    for axis, size in (("x", "dx"), ("y", "dy"), ("z", "dz")):
        lo = max(getattr(a, axis), getattr(b, axis))
        hi = min(getattr(a, axis) + getattr(a, size), getattr(b, axis) + getattr(b, size))
        if hi - lo <= 1e-9:
            return False
    return True


def conductor_overlap_groups(boxes: tuple[Box, ...]) -> list[list[str]]:
    groups: list[list[Box]] = []
    remaining = list(boxes)
    while remaining:
        group = [remaining.pop(0)]
        changed = True
        while changed:
            changed = False
            keep: list[Box] = []
            for candidate in remaining:
                if any(positive_overlap(candidate, existing) for existing in group):
                    group.append(candidate)
                    changed = True
                else:
                    keep.append(candidate)
            remaining = keep
        if len(group) > 1:
            groups.append(group)
    return [[box.name for box in group] for group in groups]


def unite_objects(hfss: Hfss, object_names: list[str]) -> None:
    if len(object_names) < 2:
        return
    hfss.modeler.oeditor.Unite(
        ["NAME:Selections", "Selections:=", ",".join(object_names)],
        ["NAME:UniteParameters", "KeepOriginals:=", False],
    )


def create_port_sheet(hfss: Hfss, tag: ResonatorTag) -> Any:
    port = tag.port
    sheet = hfss.modeler.create_rectangle(
        orientation="Y",
        origin=[mm(port.x), mm(port.y), mm(port.z)],
        sizes=[mm(port.dx), mm(port.dz)],
        name=port.name,
        material="vacuum",
        is_covered=True,
    )
    if sheet is None or sheet is False:
        raise RuntimeError(f"HFSS failed to create port sheet for {tag.name}")
    try:
        sheet.color = (20, 220, 255)
        sheet.transparency = 0.20
    except Exception:
        pass
    return sheet


def assign_gap_lumped_port(hfss: Hfss, tag: ResonatorTag) -> None:
    port = tag.port
    left_candidates = [
        box
        for box in tag.conductor_boxes
        if box.x + box.dx <= port.x + 1e-6 and box.z <= port.z <= box.z + box.dz
    ]
    right_candidates = [
        box
        for box in tag.conductor_boxes
        if box.x >= port.x + port.dx - 1e-6 and box.z <= port.z <= box.z + box.dz
    ]
    if not left_candidates or not right_candidates:
        raise RuntimeError(f"Could not find conductor objects adjacent to {tag.name} gap port")

    def y_distance(box: Box) -> float:
        if box.y <= port.y <= box.y + box.dy:
            return 0.0
        return min(abs(port.y - box.y), abs(port.y - (box.y + box.dy)))

    left = min(left_candidates, key=lambda box: (y_distance(box), abs((box.x + box.dx) - port.x)))
    right = min(right_candidates, key=lambda box: (y_distance(box), abs(box.x - (port.x + port.dx))))
    print(f"[build] gap port pair for {tag.name}: {left.name} -> {right.name}")
    hfss.circuit_port(
        assignment=left.name,
        reference=right.name,
        port_location=hfss.axis_directions.XPos,
        impedance=50,
        name="GapPort",
        renormalize=True,
        renorm_impedance="50",
        deembed=False,
    )


def assign_radiation(hfss: Hfss) -> None:
    try:
        hfss.assign_radiation_boundary_to_objects("air_region", name="Radiation_AirRegion")
    except Exception:
        boundary = hfss.odesign.GetModule("BoundarySetup")
        boundary.AssignRadiation(["NAME:Radiation_AirRegion", "Objects:=", ["air_region"]])


def create_setup_and_sweep(hfss: Hfss, *, analyze: bool = False) -> None:
    setup = hfss.create_setup("Setup60GHz")
    setup.props["Frequency"] = "center_freq"
    setup.props["MaxDeltaS"] = 0.02
    setup.props["MaximumPasses"] = 12
    setup.props["MinimumPasses"] = 2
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
        step_size=0.1,
        name="Sweep55_70GHz",
        sweep_type="Interpolating",
        save_fields=False,
        save_rad_fields=False,
    )

    if analyze:
        hfss.analyze_setup("Setup60GHz")


def create_s11_report(hfss: Hfss) -> None:
    try:
        hfss.post.create_report(
            expressions=["dB(S(GapPort,GapPort))"],
            setup_sweep_name="Setup60GHz : Sweep55_70GHz",
            report_category="Modal Solution Data",
            plot_type="Rectangular Plot",
            plot_name="GapPort_S11_dB",
        )
    except Exception as exc:
        print(f"[warn] report creation skipped: {exc}")


def build_tag_design(hfss: Hfss, tag: ResonatorTag, *, analyze: bool = False) -> None:
    set_units(hfss)
    hfss.solution_type = "Modal"
    hfss["tag_width"] = mm(tag.width)
    hfss["tag_height"] = mm(tag.height)
    hfss["tag_total_thickness"] = mm(TAG_TOTAL_T)
    hfss["capsule_shell_thickness"] = mm(CAPSULE_SHELL_T)
    hfss["capsule_fill_thickness"] = mm(CAPSULE_FILL_T)
    hfss["air_margin"] = mm(AIR_MARGIN)

    for box in sample_boxes(tag):
        create_box(hfss, box)
    for box in pla_boxes(tag):
        create_box(hfss, box)
    for box in tag.conductor_boxes:
        create_box(hfss, box)
    for group in conductor_overlap_groups(tag.conductor_boxes):
        unite_objects(hfss, group)
    create_port_sheet(hfss, tag)
    create_box(hfss, air_box(tag))

    assign_gap_lumped_port(hfss, tag)
    assign_radiation(hfss)
    create_setup_and_sweep(hfss, analyze=analyze)
    create_s11_report(hfss)


def open_project(output_path: Path, first_design: str, *, non_graphical: bool, new_desktop: bool) -> Hfss:
    clean_aedt_output(output_path)
    hfss = Hfss(
        project=str(output_path),
        design=None,
        solution_type="Modal",
        non_graphical=non_graphical,
        new_desktop=new_desktop,
        close_on_exit=False,
        remove_lock=True,
    )
    if first_design in hfss.design_list:
        hfss.set_active_design(first_design)
    else:
        hfss.insert_design(first_design, solution_type="Modal")
        hfss.set_active_design(first_design)
    return hfss


def write_manifest(output_path: Path, selected_tags: list[ResonatorTag], args: argparse.Namespace) -> Path:
    manifest = {
        "project": str(output_path),
        "generated_at_unix": int(time.time()),
        "frequency_ghz": 60.0,
        "sweep_ghz": {"start": 55.0, "stop": 70.0, "step": 0.1},
        "materials": {
            "Bambu_PLA": {"epsr": 2.57, "tan_delta": 0.015},
            "conductive_PLA": "PEC",
            "Capsule_Shell": {"epsr_variable": "$shell_epsr", "tan_delta_variable": "$shell_tand"},
            "Capsule_Fill": {"epsr_variable": "$fill_epsr", "tan_delta_variable": "$fill_tand"},
        },
        "defaults": {
            "fill_epsr": args.fill_epsr,
            "fill_tand": args.fill_tand,
            "shell_epsr": args.shell_epsr,
            "shell_tand": args.shell_tand,
        },
        "layer_stack_mm": [
            {"name": "capsule_fill_under_test", "z_min": -(CAPSULE_SHELL_T + CAPSULE_FILL_T), "z_max": -CAPSULE_SHELL_T},
            {"name": "capsule_shell", "z_min": -CAPSULE_SHELL_T, "z_max": 0.0},
            {"name": "Bambu_PLA_skin", "z_min": 0.0, "z_max": 0.20},
            {"name": "conductive_PLA_PEC", "z_min": 0.20, "z_max": 2.00},
        ],
        "designs": [
            {"name": tag.name, "width_mm": tag.width, "height_mm": tag.height, "note": tag.note}
            for tag in selected_tags
        ],
        "simulation_setup": {
            "solution_type": "HFSS Driven Modal",
            "excitation": "50 ohm lumped port across central capacitive gap",
            "boundary": "Radiation boundary on enclosing air region",
            "mesh": "Adaptive HFSS mesh; no overlapping helper solids are created",
        },
    }
    manifest_path = output_path.with_name(MANIFEST_NAME)
    data_protocol.write_record(manifest_path, manifest)
    return manifest_path


def build_project(args: argparse.Namespace) -> dict[str, Any]:
    selected_tags = [TAGS[name] for name in args.tags]
    output_path = Path(args.output).resolve()
    print(f"[build] output: {output_path}")
    print(f"[build] tags: {', '.join(tag.name for tag in selected_tags)}")

    hfss = open_project(
        output_path,
        selected_tags[0].name,
        non_graphical=not args.graphical,
        new_desktop=True,
    )
    try:
        seed_variables_and_materials(
            hfss,
            fill_epsr=args.fill_epsr,
            fill_tand=args.fill_tand,
            shell_epsr=args.shell_epsr,
            shell_tand=args.shell_tand,
        )

        for index, tag in enumerate(selected_tags):
            if index > 0:
                hfss.insert_design(tag.name, solution_type="Modal")
                hfss.set_active_design(tag.name)
                seed_variables_and_materials(
                    hfss,
                    fill_epsr=args.fill_epsr,
                    fill_tand=args.fill_tand,
                    shell_epsr=args.shell_epsr,
                    shell_tand=args.shell_tand,
                )
            print(f"[build] creating design: {tag.name}")
            build_tag_design(hfss, tag, analyze=args.analyze)

        selected_names = {tag.name for tag in selected_tags}
        for design_name in list(hfss.design_list):
            if design_name not in selected_names:
                try:
                    hfss.delete_design(design_name)
                except Exception:
                    pass

        saved = hfss.save_project(str(output_path), overwrite=True)
        manifest_path = write_manifest(output_path, selected_tags, args)
        print(f"[build] saved AEDT: {output_path} (saved={saved})")
        print(f"[build] manifest: {manifest_path}")
        return {"project": str(output_path), "manifest": str(manifest_path), "saved": bool(saved)}
    finally:
        if args.close_desktop:
            try:
                hfss.close_desktop()
            except Exception:
                pass


def find_ansysedt() -> Path:
    candidates = []
    for key in ("PYAEDT_SERVER_AEDT_PATH", "AEDT_PATH"):
        value = os.environ.get(key, "").strip()
        if value:
            candidates.append(Path(value))
    for key, value in os.environ.items():
        if key.startswith("ANSYSEM_ROOT") and value:
            candidates.append(Path(value) / "ansysedt.exe")
    candidates.extend(
        [
            Path(r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe"),
            Path(r"C:\Program Files\AnsysEM\v241\Win64\ansysedt.exe"),
            Path(r"C:\Program Files\AnsysEM\v231\Win64\ansysedt.exe"),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not locate ansysedt.exe. Set PYAEDT_SERVER_AEDT_PATH or AEDT_PATH.")


def clean_aedt_output(output_path: Path) -> None:
    data_protocol.require_new([output_path, output_path.with_suffix(".aedt.lock"),
                               output_path.with_suffix(".aedtresults"), output_path.with_name(MANIFEST_NAME)])
    output_path.parent.mkdir(parents=True, exist_ok=True)


def build_project_native(args: argparse.Namespace) -> dict[str, Any]:
    output_path = Path(args.output).resolve()
    manifest_path = output_path.with_name(MANIFEST_NAME)
    log_path = output_path.with_name("capsule_resonators_60ghz_aedt_build.log")
    clean_aedt_output(output_path)
    data_protocol.require_new([log_path])
    stage_module = runpy.run_path(str(NATIVE_SCRIPT.with_name("native_stage.py")))
    stage = stage_module["stage_native"](NATIVE_SCRIPT, output_path.parent / (output_path.stem + "-native-stage"))

    ansysedt = find_ansysedt()
    env = os.environ.copy()
    env["METACLAW_CAPSULE_AEDT_OUTPUT"] = str(output_path)
    env["METACLAW_CAPSULE_AEDT_MANIFEST"] = str(manifest_path)
    env["METACLAW_CAPSULE_TAGS"] = ",".join(args.tags)
    env["METACLAW_CAPSULE_FILL_EPSR"] = str(args.fill_epsr)
    env["METACLAW_CAPSULE_FILL_TAND"] = str(args.fill_tand)
    env["METACLAW_CAPSULE_SHELL_EPSR"] = str(args.shell_epsr)
    env["METACLAW_CAPSULE_SHELL_TAND"] = str(args.shell_tand)
    env["METACLAW_CAPSULE_AEDT_LOG"] = str(log_path)

    command = [str(ansysedt), "-runscriptandexit", stage["staged_script"]]
    if not args.graphical:
        command.insert(1, "-ng")

    print(f"[native] ansysedt: {ansysedt}")
    print(f"[native] output: {output_path}")
    print(f"[native] tags: {', '.join(args.tags)}")
    subprocess.run(command, cwd=str(ROOT), env=env, check=True)

    deadline = time.time() + args.native_wait_sec
    last_size = -1
    stable_count = 0
    while time.time() < deadline:
        if output_path.exists() and manifest_path.exists():
            size = output_path.stat().st_size
            if size > 0 and size == last_size:
                stable_count += 1
            else:
                stable_count = 0
                last_size = size
            if stable_count >= 2:
                break
        time.sleep(2)

    if not output_path.exists():
        raise RuntimeError(f"AEDT did not create expected project: {output_path}")
    if not manifest_path.exists():
        raise RuntimeError(f"AEDT did not create expected manifest: {manifest_path}")

    manifest = data_protocol.read_native_record(manifest_path, stage["execution_id"])
    if manifest.get("project") != str(output_path):
        raise RuntimeError("Native manifest project differs from the requested output")
    print(f"[native] saved AEDT: {output_path}")
    print(f"[native] manifest: {manifest_path}")
    return {"project": str(output_path), "manifest": str(manifest_path), "saved": True}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New AEDT project path to create.")
    parser.add_argument(
        "--tags",
        nargs="+",
        default=list(TAGS.keys()),
        choices=sorted(TAGS.keys()),
        help="Tag designs to include in the AEDT project.",
    )
    parser.add_argument("--fill-epsr", type=float, default=3.0, help="Default capsule fill relative permittivity.")
    parser.add_argument("--fill-tand", type=float, default=0.05, help="Default capsule fill loss tangent.")
    parser.add_argument("--shell-epsr", type=float, default=3.2, help="Default capsule shell relative permittivity.")
    parser.add_argument("--shell-tand", type=float, default=0.02, help="Default capsule shell loss tangent.")
    parser.add_argument("--graphical", action="store_true", help="Launch AEDT graphically instead of non-graphical mode.")
    parser.add_argument("--backend", choices=["native", "pyaedt"], default="native", help="AEDT generation backend.")
    parser.add_argument("--native-wait-sec", type=int, default=900, help="Seconds to wait for native AEDT output files.")
    parser.add_argument("--analyze", action="store_true", help="Run Setup60GHz after building each design.")
    parser.add_argument("--close-desktop", action="store_true", help="Close AEDT after saving the project.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.backend == "pyaedt":
        build_project(args)
    else:
        if args.analyze:
            print("[warn] --analyze is only implemented for the PyAEDT backend; native builder saves setup-ready projects.")
        build_project_native(args)


if __name__ == "__main__":
    main()
