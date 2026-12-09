from __future__ import annotations

import argparse
import importlib
import importlib.util
from metaclaw_core import yaml_io
from .report_storage import write_report
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "tmp" / "hfss_live_smoke"
DEFAULT_REPORT_PATH = REPO_ROOT / ".metaclaw" / "validation" / "hfss_live_smoke_latest.yaml"
DEFAULT_PROJECT_NAME = "metaclaw_hfss_live_smoke.aedt"
DEFAULT_DESIGN_NAME = "MetaClaw_HFSS_LiveSmoke"
DEFAULT_SOURCE_GROUP_NAME = "MetaClaw_Smoke_SourceGroup"
SMOKE_PORT_PREFIX = "MetaClaw_Smoke_Port"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def run_hfss_live_smoke(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Optional[Path] = DEFAULT_REPORT_PATH,
    allow_launch: bool = False,
    graphical: bool = False,
    version: Optional[str] = None,
    project_name: str = DEFAULT_PROJECT_NAME,
    design_name: str = DEFAULT_DESIGN_NAME,
    keep_project: bool = False,
    pyaedt_module: Optional[Any] = None,
    import_module_func: Callable[[str], Any] = importlib.import_module,
) -> Dict[str, Any]:
    """Run an opt-in HFSS smoke check for source groups and Edit Sources.

    Without ``allow_launch=True`` this function records an honest skipped report
    and does not import or launch PyAEDT. With launch enabled, it creates a tiny
    throwaway Terminal HFSS project, creates two real lumped-port sources, adds
    an HFSS radiation source group, applies terminal Edit Sources weighting, and
    then closes AEDT and removes project artifacts unless ``keep_project`` is set.
    """

    if report_path is not None and Path(report_path).suffix.lower() not in {'.yaml', '.yml'}:
        raise ValueError('Current live-smoke metadata requires a YAML path')
    output_dir = Path(output_dir)
    project_path = _project_path(output_dir, project_name)
    report: Dict[str, Any] = {
        "schema": "metaclaw.hfss-live-smoke/2",
        "success": True,
        "status": "pending",
        "created_at": _now_iso(),
        "output_dir": str(output_dir),
        "project_path": str(project_path),
        "design_name": design_name,
        "allow_launch": bool(allow_launch),
        "graphical": bool(graphical),
        "version": version or "",
        "keep_project": bool(keep_project),
        "steps": [],
        "environment": _environment_summary(),
        "cleanup": _empty_cleanup_report(),
    }

    if not allow_launch:
        report.update(
            {
                "status": "skipped",
                "reason": "live_hfss_not_enabled",
                "message": "HFSS live smoke was not launched. Pass --allow-launch to consume an AEDT license and run it.",
            }
        )
        _write_report(report, report_path)
        return report

    output_dir.mkdir(parents=True, exist_ok=True)
    if not keep_project:
        report["cleanup"]["prelaunch_removed_artifacts"] = _safe_remove_project_artifacts(project_path, output_dir)

    hfss = None
    try:
        module = pyaedt_module if pyaedt_module is not None else import_module_func("ansys.aedt.core")
        hfss_class = getattr(module, "Hfss", None)
        if not callable(hfss_class):
            report.update(
                {
                    "status": "skipped",
                    "reason": "pyaedt_hfss_unavailable",
                    "message": "ansys.aedt.core is importable but does not expose a callable Hfss class.",
                }
            )
            return report

        launch_kwargs: Dict[str, Any] = {
            "project": str(project_path),
            "design": design_name,
            "solution_type": "Terminal",
            "non_graphical": not graphical,
            "new_desktop": True,
            "close_on_exit": True,
        }
        if version:
            launch_kwargs["version"] = version
        report["launch_kwargs"] = _json_safe(launch_kwargs)
        hfss = hfss_class(**launch_kwargs)
        report["steps"].append({"name": "launch_hfss", "status": "completed"})

        try:
            hfss.solution_type = "Terminal"
        except Exception as exc:
            report["steps"].append({"name": "set_solution_type", "status": "warning", "message": str(exc)})

        created_ports = _create_smoke_lumped_ports(hfss)
        report["created_ports"] = created_ports
        report["steps"].append({"name": "create_lumped_ports", "status": "completed", "count": len(created_ports)})

        inventory = _hfss_source_inventory(hfss)
        selected_sources = _select_source_tokens(inventory, minimum=2)
        report["source_inventory"] = inventory
        report["selected_sources"] = selected_sources
        if len(selected_sources) < 2:
            raise RuntimeError(
                "HFSS smoke expected at least two source tokens after port creation; "
                f"discovered {inventory!r}."
            )

        _create_hfss_source_group(hfss, DEFAULT_SOURCE_GROUP_NAME, selected_sources)
        report["steps"].append(
            {
                "name": "create_source_group",
                "status": "completed",
                "source_group": DEFAULT_SOURCE_GROUP_NAME,
                "sources": selected_sources,
            }
        )

        assignment = _terminal_edit_sources_assignment(selected_sources)
        edited = hfss.edit_sources(
            assignment,
            include_port_post_processing=True,
            max_available_power="1W",
            use_incident_voltage=False,
        )
        if edited is False:
            raise RuntimeError("HFSS edit_sources returned False for the live smoke assignment.")
        report["steps"].append(
            {
                "name": "edit_sources",
                "status": "completed",
                "assignment": _json_safe(assignment),
                "include_port_post_processing": True,
                "max_available_power": "1W",
                "use_incident_voltage": False,
            }
        )

        if keep_project:
            save_project = getattr(hfss, "save_project", None)
            if callable(save_project):
                report["steps"].append({"name": "save_project", "status": "completed", "result": save_project()})

        report.update(
            {
                "success": True,
                "status": "completed",
                "message": "HFSS live smoke created sources, created a source group, and applied Edit Sources.",
            }
        )
    except ImportError as exc:
        report.update(
            {
                "success": True,
                "status": "skipped",
                "reason": "pyaedt_unavailable",
                "message": f"PyAEDT could not be imported: {exc}",
                "module_error": str(exc),
            }
        )
    except Exception as exc:
        report.update(
            {
                "success": False,
                "status": "failed",
                "message": str(exc),
                "exception": traceback.format_exc(),
            }
        )
    finally:
        cleanup = _cleanup_hfss_session(hfss)
        for key, value in cleanup.items():
            if key == "cleanup_errors":
                report["cleanup"]["cleanup_errors"].extend(value)
            else:
                report["cleanup"][key] = value
        if not keep_project:
            try:
                report["cleanup"]["removed_artifacts"].extend(_safe_remove_project_artifacts(project_path, output_dir))
            except Exception as exc:
                report["cleanup"]["cleanup_errors"].append(str(exc))
                if report.get("success"):
                    report.update(
                        {
                            "success": False,
                            "status": "cleanup_failed",
                            "message": f"HFSS live smoke completed but cleanup failed: {exc}",
                        }
                    )
        _write_report(report, report_path)
    return report


def _project_path(output_dir: Path, project_name: str) -> Path:
    output_dir = Path(output_dir)
    safe_name = Path(str(project_name or DEFAULT_PROJECT_NAME)).name
    if not safe_name.endswith(".aedt"):
        safe_name = f"{safe_name}.aedt"
    project_path = (output_dir / safe_name).resolve()
    output_root = output_dir.resolve()
    if not _is_relative_to(project_path, output_root):
        raise ValueError(f"HFSS smoke project must stay inside output_dir: {project_path}")
    return project_path


def _environment_summary() -> Dict[str, Any]:
    modules: Dict[str, Dict[str, Any]] = {}
    for name in ("ansys.aedt.core",):
        try:
            spec = importlib.util.find_spec(name)
        except Exception as exc:
            modules[name] = {"available": False, "error": str(exc)}
        else:
            modules[name] = {"available": spec is not None, "origin": spec.origin if spec else ""}
    return {"python": sys.executable, "modules": modules}


def _create_smoke_lumped_ports(hfss: Any) -> List[Dict[str, str]]:
    modeler = getattr(hfss, "modeler", None)
    create_box = getattr(modeler, "create_box", None)
    if not callable(create_box):
        raise RuntimeError("HFSS modeler does not expose create_box; cannot create smoke port conductors.")

    created: List[Dict[str, str]] = []
    integration_axis = _axis_direction(hfss, "YPos", 4)
    for index, x_origin in enumerate((0, 8), start=1):
        signal = create_box([x_origin, 0, 0], [2, 2, 1], name=f"MetaClaw_Smoke_Signal_{index}", material="copper")
        reference = create_box(
            [x_origin, 4, 0],
            [2, 2, 1],
            name=f"MetaClaw_Smoke_Reference_{index}",
            material="copper",
        )
        port_name = f"{SMOKE_PORT_PREFIX}_{index}"
        port = hfss.lumped_port(
            assignment=_object_name(signal),
            reference=_object_name(reference),
            create_port_sheet=True,
            port_on_plane=True,
            integration_line=integration_axis,
            impedance=50,
            name=port_name,
            renormalize=True,
            deembed=False,
            terminals_rename=True,
            auto_identify=False,
        )
        if not port:
            raise RuntimeError(f"HFSS lumped-port creation returned a false value for {port_name}.")
        created.append(
            {
                "name": port_name,
                "assignment": _object_name(signal),
                "reference": _object_name(reference),
                "returned": _object_name(port),
            }
        )
    return created


def _axis_direction(hfss: Any, name: str, fallback: int) -> Any:
    directions = getattr(hfss, "axis_directions", None)
    return getattr(directions, name, fallback)


def _object_name(value: Any) -> str:
    if isinstance(value, str):
        return value
    return str(getattr(value, "name", value))


def _hfss_source_inventory(hfss: Any) -> Dict[str, List[str]]:
    inventory = {
        "source_modes": _call_string_list(getattr(hfss, "get_all_source_modes", None)),
        "sources": _call_string_list(getattr(hfss, "get_all_sources", None)),
        "excitation_names": _string_list(getattr(hfss, "excitation_names", [])),
    }
    return {key: _dedupe(values) for key, values in inventory.items()}


def _call_string_list(callback: Any) -> List[str]:
    if not callable(callback):
        return []
    try:
        return _string_list(callback() or [])
    except Exception:
        return []


def _string_list(values: Any) -> List[str]:
    if isinstance(values, str):
        return [values.strip()] if values.strip() else []
    if not isinstance(values, Iterable):
        return []
    result = []
    for value in values:
        text = str(value).strip()
        if text:
            result.append(text)
    return result


def _dedupe(values: Iterable[str]) -> List[str]:
    result: List[str] = []
    seen = set()
    for value in values:
        if value not in seen:
            result.append(value)
            seen.add(value)
    return result


def _select_source_tokens(inventory: Mapping[str, Sequence[str]], *, minimum: int) -> List[str]:
    selected: List[str] = []
    for key in ("source_modes", "excitation_names", "sources"):
        for token in inventory.get(key, []):
            if token not in selected:
                selected.append(str(token))
            if len(selected) >= minimum:
                return selected
    return selected


def _hfss_radiation_child_names(hfss: Any) -> Optional[set[str]]:
    try:
        get_oo_name = getattr(hfss, "get_oo_name")
        get_oo_object = getattr(hfss, "get_oo_object")
        if "Radiation" not in (get_oo_name(hfss.odesign) or []):
            return set()
        radiation_node = get_oo_object(hfss.odesign, "Radiation")
        return {str(item) for item in (get_oo_name(radiation_node) or [])}
    except Exception:
        return None


def _create_hfss_source_group(hfss: Any, group_name: str, sources: Sequence[str]) -> None:
    if not group_name or not sources:
        raise RuntimeError(f"HFSS source group {group_name!r} requires at least one source.")
    radfield = getattr(hfss, "oradfield", None)
    if radfield is None:
        raise RuntimeError("HFSS radiation module is unavailable; cannot create source group.")
    group_args = [f"NAME:{group_name}", ["NAME:Sources", *sources]]
    existing_names = _hfss_radiation_child_names(hfss)
    try:
        if existing_names is not None and group_name in existing_names and hasattr(radfield, "EditRadFieldSourceGroup"):
            try:
                radfield.EditRadFieldSourceGroup(group_name, group_args)
            except TypeError:
                radfield.EditRadFieldSourceGroup(group_args)
        else:
            radfield.AddRadFieldSourceGroup(group_args)
    except Exception as exc:
        raise RuntimeError(f"HFSS source group {group_name!r} could not be created from {list(sources)!r}.") from exc

    refreshed_names = _hfss_radiation_child_names(hfss)
    if refreshed_names is not None and group_name not in refreshed_names:
        raise RuntimeError(f"HFSS source group {group_name!r} was not found after creation.")


def _terminal_edit_sources_assignment(sources: Sequence[str]) -> Dict[str, Any]:
    first, second = sources[:2]
    return {
        str(first): ("1W", "0deg", False),
        str(second): ("0W", "0deg", True, "50ohm", "0ohm"),
    }


def _empty_cleanup_report() -> Dict[str, Any]:
    return {
        "close_project_called": False,
        "close_project_result": None,
        "release_desktop_called": False,
        "release_desktop_result": None,
        "prelaunch_removed_artifacts": [],
        "removed_artifacts": [],
        "cleanup_errors": [],
    }


def _empty_session_cleanup_report() -> Dict[str, Any]:
    return {
        "close_project_called": False,
        "close_project_result": None,
        "release_desktop_called": False,
        "release_desktop_result": None,
        "cleanup_errors": [],
    }


def _cleanup_hfss_session(hfss: Any) -> Dict[str, Any]:
    cleanup = _empty_session_cleanup_report()
    if hfss is None:
        return cleanup

    close_project = getattr(hfss, "close_project", None)
    if callable(close_project):
        cleanup["close_project_called"] = True
        try:
            cleanup["close_project_result"] = close_project(save=False)
        except TypeError:
            try:
                cleanup["close_project_result"] = close_project()
            except Exception as exc:
                cleanup["cleanup_errors"].append(f"close_project failed: {exc}")
        except Exception as exc:
            cleanup["cleanup_errors"].append(f"close_project failed: {exc}")

    release_desktop = getattr(hfss, "release_desktop", None)
    if callable(release_desktop):
        cleanup["release_desktop_called"] = True
        try:
            cleanup["release_desktop_result"] = release_desktop(close_projects=True, close_desktop=True)
        except TypeError:
            try:
                cleanup["release_desktop_result"] = release_desktop(close_projects=True, close_on_exit=True)
            except Exception as exc:
                cleanup["cleanup_errors"].append(f"release_desktop failed: {exc}")
        except Exception as exc:
            cleanup["cleanup_errors"].append(f"release_desktop failed: {exc}")
        return cleanup

    desktop = getattr(hfss, "desktop_class", None)
    release_desktop = getattr(desktop, "release_desktop", None)
    if callable(release_desktop):
        cleanup["release_desktop_called"] = True
        try:
            cleanup["release_desktop_result"] = release_desktop(close_projects=True, close_on_exit=True)
        except Exception as exc:
            cleanup["cleanup_errors"].append(f"desktop_class.release_desktop failed: {exc}")
    return cleanup


def _safe_remove_project_artifacts(project_path: Path, output_root: Path) -> List[str]:
    output_root = Path(output_root).resolve()
    project_path = Path(project_path)
    candidates = [
        project_path,
        Path(str(project_path) + ".lock"),
        project_path.with_suffix(project_path.suffix + ".lock"),
        project_path.with_suffix(".aedtresults"),
        project_path.with_suffix(".aedb"),
        project_path.parent / f"{project_path.stem}.aedtresults",
        project_path.parent / f"{project_path.stem}.aedb",
    ]
    removed: List[str] = []
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if str(resolved) in seen:
            continue
        seen.add(str(resolved))
        if not _is_relative_to(resolved, output_root):
            raise ValueError(f"Refusing to remove HFSS artifact outside output_dir: {candidate}")
        if candidate.is_dir():
            shutil.rmtree(candidate)
            removed.append(str(candidate))
        elif candidate.exists():
            candidate.unlink()
            removed.append(str(candidate))
    return removed


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _write_report(report: Dict[str, Any], report_path: Optional[Path]) -> None:
    if report_path is None:
        return
    report_path = Path(report_path)
    report["report_path"] = str(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(report_path, report)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the opt-in HFSS source-group/Edit Sources live smoke.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--project-name", default=DEFAULT_PROJECT_NAME)
    parser.add_argument("--design-name", default=DEFAULT_DESIGN_NAME)
    parser.add_argument("--version", default=None, help="AEDT version, for example 2026.1 or 261.")
    parser.add_argument("--allow-launch", action="store_true", help="Actually launch AEDT/HFSS and consume a license.")
    parser.add_argument("--graphical", action="store_true", help="Launch graphical AEDT instead of non-graphical mode.")
    parser.add_argument("--keep-project", action="store_true", help="Keep the smoke project artifacts after the run.")
    parser.add_argument("--fail-on-skip", action="store_true", help="Return non-zero when the smoke is skipped.")
    args = parser.parse_args(argv)

    report = run_hfss_live_smoke(
        output_dir=args.output_dir,
        report_path=args.report,
        allow_launch=args.allow_launch,
        graphical=args.graphical,
        version=args.version,
        project_name=args.project_name,
        design_name=args.design_name,
        keep_project=args.keep_project,
    )
    print(yaml_io.dumps(report, sort_keys=True))
    if not report.get("success"):
        return 2
    if args.fail_on_skip and report.get("status") == "skipped":
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
