"""Prepare the HARP scene and HFSS STEP import from one draft kernel build.

One build writes the STEP files and supplies the geometry for HARP lowering.
The import command imports the files and runs a read-only check in an owned
AEDT 2024.2 session on CPython 3.11.7. It never analyzes. The gate combines
HFSS readback, HARP voxel volumes, and an optional HARP job in one record.
Preparation and the gate are structural. The AEDT import and HARP solve are
separate native runs.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import socket
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from metaclaw_core.geometry import drafts, scene_lowering
from metaclaw_core.geometry.harp_scene import LumpedPort
from metaclaw_core.geometry.service import GeometryService

from . import brep_step_source
from .brep_step_source import BrepStepSourceError

JOINT_SCHEMA = "metaclaw.brep-joint-preparation/1"
IMPORT_RUN_SCHEMA = "metaclaw.brep-hfss-import-run/1"
GATE_SCHEMA = "metaclaw.brep-joint-volume-check/1"
HARP_SOLVER = "harp_v1"
HFSS_VOLUME_TOLERANCE = brep_step_source.VOLUME_TOLERANCE
HARP_VOLUME_TOLERANCE = 0.05
AEDT_VERSION = "2024.2"
AEDT_EXE = Path(r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe")
DESIGN_NAME = "BrepImport"
FILES = {
    "joint": "joint.json",
    "lowered": "lowered.json",
    "harp_request": "harp-request.json",
    "hfss_source": "hfss-source.json",
}


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _write_json(path: Path, record: Mapping) -> None:
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def harp_evaluation_request(lowered: Mapping) -> dict:
    """Copy a prepared scene into the runtime evaluation request format."""
    request = lowered.get("request")
    if (lowered.get("schema") != scene_lowering.LOWERING_SCHEMA
            or lowered.get("status") != "prepared_not_started"
            or not isinstance(request, Mapping)
            or set(request) != {"scene", "candidate", "settings"}):
        raise BrepStepSourceError("expected a prepared HARP lowering with scene, candidate and settings")
    return {
        "scene": copy.deepcopy(request["scene"]),
        "candidate": copy.deepcopy(request["candidate"]),
        "settings": copy.deepcopy(request["settings"]),
        "solver": HARP_SOLVER,
    }


def prepare_joint_run(draft, out_dir, *, scene_id, frequencies_hz, port, cell_mm,
                      chord_mm=0.01, service=None, allow_pec_conductor_approximation=False,
                      conformal=False, pad_cells=8, pml_cells=8, duration_ns=2.0,
                      volume_tolerance=HARP_VOLUME_TOLERANCE) -> dict:
    """Build once and write the preparation record and both consumers' inputs."""
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise BrepStepSourceError("output folder must be new or empty")
    out_dir.mkdir(parents=True, exist_ok=True)

    build_dir = out_dir / "build"
    document = drafts.export(draft)
    built = (service or GeometryService()).build(document, build_dir, chord_mm=chord_mm, step=True)
    lowered = scene_lowering.lower_draft(
        draft, scene_id=scene_id, frequencies_hz=frequencies_hz, port=port, cell_mm=cell_mm,
        built=built, allow_pec_conductor_approximation=allow_pec_conductor_approximation,
        conformal=conformal, pad_cells=pad_cells, pml_cells=pml_cells, duration_ns=duration_ns,
        chord_mm=chord_mm, volume_tolerance=volume_tolerance,
    )
    source = brep_step_source.step_source_from_build(built, build_dir)
    ids = [part["id"] for part in built.parts]
    if (ids != [row["id"] for row in lowered["voxel_report"]]
            or ids != [part["id"] for part in source["parts"]]
            or any(part["volume_mm3"] != source_part["kernel_volume_mm3"]
                   for part, source_part in zip(built.parts, source["parts"]))):
        raise BrepStepSourceError("the HARP scene and the HFSS source do not come from the same build")

    request = harp_evaluation_request(lowered)
    joint = {
        "schema": JOINT_SCHEMA,
        "created_utc": _utc(),
        "name": str(draft.get("name", "model")),
        "build_dir": str(build_dir),
        "kernel": built.manifest.get("kernel"),
        "kernel_version": built.manifest.get("kernel_version"),
        "chord_mm": float(chord_mm),
        "cell_mm": float(cell_mm),
        "scene_id": scene_id,
        "kernel_parts": [
            {"id": part["id"], "role": part["role"], "material": part["material"],
             "volume_mm3": float(part["volume_mm3"])}
            for part in built.parts
        ],
        "files": dict(FILES),
        "builds": 1,
        "harp_volume_tolerance_relative": float(volume_tolerance),
        "hfss_volume_tolerance_relative": HFSS_VOLUME_TOLERANCE,
        "solve_performed": False,
        "analyze_called": False,
    }
    for key, record in (("lowered", lowered), ("harp_request", request),
                        ("hfss_source", source), ("joint", joint)):
        _write_json(out_dir / FILES[key], record)
    return joint


def run_import_check(hfss, source, *, volume_tolerance=HFSS_VOLUME_TOLERANCE) -> dict:
    """Import into an empty design and read it back without analysis."""
    if list(hfss.modeler.object_names):
        raise BrepStepSourceError("the HFSS design must be empty before the import")
    started = _utc()
    receipts = brep_step_source.import_brep_step_parts(hfss, source, volume_tolerance=volume_tolerance)
    check = brep_step_source.check_brep_hfss_import(hfss, source, volume_tolerance=volume_tolerance)
    return {
        "schema": IMPORT_RUN_SCHEMA,
        "started_utc": started,
        "finished_utc": _utc(),
        "source_name": source.get("name"),
        "volume_tolerance_relative": float(volume_tolerance),
        "receipts": receipts,
        "check": check,
        "passed": bool(check["passed"]),
        "analyze_called": False,
        "solve_performed": False,
    }


def _finite_number(value: Any) -> bool:
    if type(value) is int:
        return True
    return isinstance(value, float) and math.isfinite(value)


def _within_tolerance(value: Any, tolerance: Any) -> bool:
    return _finite_number(value) and _finite_number(tolerance) and abs(value) <= tolerance


def _part_rows(record: Mapping, key: str, reasons: list[str]) -> list:
    rows = record.get(key)
    if (not isinstance(rows, (list, tuple))
            or any(not isinstance(row, Mapping) or not isinstance(row.get("id"), str)
                   for row in rows)):
        reasons.append(f"Invalid {key} records")
        return []
    return rows


def joint_volume_check(joint, lowered, import_run, harp_job=None) -> dict:
    """Compare both consumers against the build and check any supplied job."""
    for record, schema in ((joint, JOINT_SCHEMA), (lowered, scene_lowering.LOWERING_SCHEMA),
                           (import_run, IMPORT_RUN_SCHEMA)):
        if not isinstance(record, Mapping) or record.get("schema") != schema:
            raise BrepStepSourceError(f"expected schema {schema}")

    reasons = []
    check = import_run.get("check")
    if not isinstance(check, Mapping):
        check = {}
    kernel_parts = _part_rows(joint, "kernel_parts", reasons)
    voxel_parts = _part_rows(lowered, "voxel_report", reasons)
    hfss_parts = _part_rows(check, "parts", reasons)
    ids = [part["id"] for part in kernel_parts]
    voxel = {row["id"]: row for row in voxel_parts}
    hfss = {row["id"]: row for row in hfss_parts}
    if [row["id"] for row in voxel_parts] != ids:
        reasons.append("HARP scene parts differ from the build")
    if [row["id"] for row in hfss_parts] != ids:
        reasons.append("HFSS parts differ from the build")
    if not check.get("passed"):
        reasons.append("HFSS import check failed")
    extra = check.get("extra_objects")
    if extra:
        names = extra if isinstance(extra, (list, tuple)) else [extra]
        reasons.append("HFSS design has extra objects: " + ", ".join(map(str, names)))
    analyze_called = bool(import_run.get("analyze_called"))
    if analyze_called:
        reasons.append("the HFSS run called analyze")

    hfss_tolerance = joint.get("hfss_volume_tolerance_relative")
    harp_tolerance = joint.get("harp_volume_tolerance_relative")
    rows = []
    for part in kernel_parts:
        pid = part["id"]
        kernel_volume = part.get("volume_mm3")
        hfss_row = hfss.get(pid, {})
        voxel_row = voxel.get(pid, {})
        hfss_kernel_volume = hfss_row.get("kernel_volume_mm3")
        hfss_difference = hfss_row.get("volume_relative_difference")
        harp_difference = voxel_row.get("volume_relative_error")
        hfss_passed = (
            _finite_number(kernel_volume) and hfss_kernel_volume == kernel_volume
            and _within_tolerance(hfss_difference, hfss_tolerance) and hfss_row.get("passed") is True
        )
        harp_passed = (
            _finite_number(kernel_volume) and voxel_row.get("reference_volume_mm3") == kernel_volume
            and _within_tolerance(harp_difference, harp_tolerance)
        )
        if not hfss_passed:
            reasons.append(f"{pid}: HFSS volume does not match")
        if not harp_passed:
            reasons.append(f"{pid}: HARP voxel volume does not match")
        rows.append({
            "id": pid,
            "role": part.get("role"),
            "kernel_volume_mm3": kernel_volume,
            "hfss_kernel_volume_mm3": hfss_kernel_volume,
            "hfss_volume_mm3": hfss_row.get("hfss_volume_mm3"),
            "hfss_relative_difference": hfss_difference,
            "harp_kind": voxel_row.get("kind"),
            "harp_voxel_volume_mm3": voxel_row.get("voxel_volume_mm3"),
            "harp_relative_difference": harp_difference,
            "hfss_passed": hfss_passed,
            "harp_passed": harp_passed,
        })

    volumes_match = not reasons
    harp = {"supplied": harp_job is not None, "status": None, "scene_matches": None,
            "solver": None, "passed": False}
    if harp["supplied"]:
        job = harp_job if isinstance(harp_job, Mapping) else {}
        request = lowered.get("request")
        scene_matches = isinstance(request, Mapping) and "scene" in request and job.get("scene") == request["scene"]
        status, solver = job.get("status"), job.get("solver")
        harp.update(status=status, solver=solver, scene_matches=scene_matches,
                    passed=status == "succeeded" and solver == HARP_SOLVER and scene_matches)
        if not harp["passed"]:
            reasons.append("HARP job did not solve this scene")
    return {
        "schema": GATE_SCHEMA,
        "checked_utc": _utc(),
        "name": joint.get("name"),
        "builds": joint.get("builds"),
        "parts": rows,
        "harp_job": harp,
        "hfss_volume_tolerance_relative": hfss_tolerance,
        "harp_volume_tolerance_relative": harp_tolerance,
        "volumes_match": volumes_match,
        "passed": volumes_match and harp["passed"],
        "reasons": reasons,
        "analyze_called": analyze_called,
        "scope": "Structural volume agreement of one build across HFSS and HARP; a passed gate is not a field or S-parameter validation.",
    }


@contextmanager
def owned_hfss_session(project_path, *, design_name=DESIGN_NAME, session=None):
    """Open a new local AEDT 2024.2 session and release it on exit.

    `session` (optional dict) is filled in place, so a caller keeps the lease and the
    release outcome even when the session fails before it is yielded. Only a Desktop
    this process launched (a new PID whose parent chain contains this process) is
    released; any other process is left alone.
    """
    import importlib.metadata

    project_path = Path(project_path).resolve()
    if project_path.suffix.lower() != ".aedt" or project_path.exists() or not project_path.parent.is_dir():
        raise BrepStepSourceError("project must be a new .aedt file in an existing directory")
    pin_error = "Pinned CPython 3.11.7 and PyAEDT 1.0.1 are required"
    try:
        if sys.version_info[:3] != (3, 11, 7) or importlib.metadata.version("pyaedt") != "1.0.1":
            raise BrepStepSourceError(pin_error)
    except importlib.metadata.PackageNotFoundError as error:
        raise BrepStepSourceError(pin_error) from error
    for key in ("PYAEDT_PROCESS_ID", "PYAEDT_DESKTOP_PORT", "PYAEDT_SCRIPT_OBJECT",
                "PYAEDT_DOC_GENERATION", "PYAEDT_USE_PRE_GRPC_ARGS"):
        if os.environ.get(key):
            raise BrepStepSourceError("Session redirection is present: " + key)

    import psutil

    from . import process_scan

    preexisting = set(process_scan.native_desktop_pids())
    desktop = None
    launched_by_us = False
    previous_settings = {}
    session = {} if session is None else session
    session.update({"hfss": None, "lease": None, "release": None, "release_error": None})
    os.environ["PYAEDT_USE_PRE_GRPC_ARGS"] = "True"
    try:
        from ansys.aedt.core import Desktop, Hfss
        from ansys.aedt.core.generic.settings import settings

        local_settings = {
            "use_grpc_api": True,
            "grpc_secure_mode": False,
            "grpc_local": False,
            "grpc_listen_all": False,
            "enable_screen_logs": False,
            "enable_error_handler": False,
            "release_on_exception": False,
            "desktop_launch_timeout": 60,
        }
        previous_settings = {key: getattr(settings, key) for key in local_settings}
        for key, value in local_settings.items():
            setattr(settings, key, value)
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        desktop = Desktop(version=AEDT_VERSION, new_desktop=True, non_graphical=True,
                          close_on_exit=False, machine="127.0.0.1", port=port)
        process = psutil.Process(desktop.aedt_process_id)
        launched_by_us = (process.pid not in preexisting
                          and os.getpid() in [parent.pid for parent in process.parents()])
        if (not launched_by_us or Path(process.exe()).resolve() != AEDT_EXE.resolve()
                or desktop.port != port or str(desktop.aedt_version_id) != AEDT_VERSION):
            raise BrepStepSourceError("Desktop ownership mismatch")
        session["lease"] = {
            "pid": process.pid,
            "creation_time": process.create_time(),
            "executable": process.exe(),
            "port": desktop.port,
            "version": str(desktop.aedt_version_id),
            "runner_pid": os.getpid(),
        }
        hfss = Hfss(version=AEDT_VERSION, project=str(project_path), design=design_name,
                    solution_type="DrivenModal", new_desktop=False, non_graphical=True,
                    close_on_exit=False, machine="127.0.0.1", port=port,
                    aedt_process_id=desktop.aedt_process_id)
        if hfss.desktop_class.aedt_process_id != desktop.aedt_process_id:
            raise BrepStepSourceError("HFSS desktop ownership mismatch")
        hfss.modeler.model_units = "mm"
        session["hfss"] = hfss
        yield session
    finally:
        if desktop is not None and not launched_by_us:
            session["release_error"] = "Desktop not proven to be launched by this run; left untouched"
        elif desktop is not None:
            try:
                session["release"] = bool(desktop.release_desktop(close_projects=True, close_on_exit=True))
            except BaseException as error:
                session["release_error"] = str(error)
        try:
            for key, value in previous_settings.items():
                setattr(settings, key, value)
        finally:
            os.environ.pop("PYAEDT_USE_PRE_GRPC_ARGS", None)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--spec", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    import_check = commands.add_parser("import-check")
    import_check.add_argument("--source", type=Path, required=True)
    import_check.add_argument("--project", type=Path, required=True)
    import_check.add_argument("--out", type=Path, required=True)
    gate = commands.add_parser("gate")
    gate.add_argument("--dir", type=Path, required=True)
    gate.add_argument("--import-run", type=Path, required=True)
    gate.add_argument("--harp-job", type=Path)
    gate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "prepare":
        spec = _read_json(args.spec)
        port = spec["port"]
        lumped_port = LumpedPort(
            positive_part=port["positive_part"], negative_part=port["negative_part"],
            start_mm=tuple(port["start_mm"]), end_mm=tuple(port["end_mm"]),
            id=port.get("id", "P1"), width_cells=int(port.get("width_cells", 1)),
        )
        joint = prepare_joint_run(
            spec["draft"], args.out, scene_id=spec["scene_id"], frequencies_hz=spec["frequencies_hz"],
            port=lumped_port, cell_mm=spec["cell_mm"], chord_mm=spec.get("chord_mm", 0.01),
            allow_pec_conductor_approximation=spec.get("allow_pec_conductor_approximation", False),
            conformal=spec.get("conformal", False), pad_cells=spec.get("pad_cells", 8),
            pml_cells=spec.get("pml_cells", 8), duration_ns=spec.get("duration_ns", 2.0),
        )
        print(json.dumps({"out": str(args.out), "parts": len(joint["kernel_parts"])}))
        return 0

    if args.out.exists():
        raise BrepStepSourceError("output file already exists")
    if args.command == "import-check":
        started = _utc()
        project = args.project.resolve()
        run, error = None, None
        session = {}
        try:
            source = _read_json(args.source)
            with owned_hfss_session(project, session=session):
                run = run_import_check(session["hfss"], source)
                session["hfss"].save_project()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        receipt = {
            "command": "import-check",
            "started_utc": started,
            "finished_utc": _utc(),
            "python": sys.version.split()[0],
            "aedt_version": AEDT_VERSION,
            "project_path": str(project),
            "lease": session.get("lease"),
            "release": session.get("release"),
            "release_error": session.get("release_error"),
            "error": error,
            "import_run": run,
            "passed": bool(run and run["passed"] and session.get("release") is True and error is None),
            "analyze_called": False,
        }
        _write_json(args.out, receipt)
        return 0 if receipt["passed"] else 1

    joint = _read_json(args.dir / FILES["joint"])
    lowered = _read_json(args.dir / FILES["lowered"])
    receipt = _read_json(args.import_run)
    import_run = receipt.get("import_run", receipt)
    harp_job = _read_json(args.harp_job) if args.harp_job else None
    result = joint_volume_check(joint, lowered, import_run, harp_job)
    _write_json(args.out, result)
    if result["passed"]:
        return 0
    return 2 if result["volumes_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
