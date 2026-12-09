from __future__ import annotations

from pathlib import Path
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional
from simulation.adapters.hfss_construction.quantities import parse_quantity

_FREQUENCY_VARIABLE_KEYS = ('centerFrequency', 'frequency', 'frequency_ghz', 'freq_ghz')


def _safe_attr(obj: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(obj, name)
    except Exception:
        return default


def _safe_call(obj: Any, name: str, *args: Any, default: Any = None) -> Any:
    method = _safe_attr(obj, name)
    if not callable(method):
        return default
    try:
        return method(*args)
    except Exception:
        return default


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    try:
        return list(value)
    except Exception:
        return [value]


def _string_list(values: Iterable[Any]) -> List[str]:
    result: List[str] = []
    seen = set()
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _project_name(hfss: Any) -> str:
    for attr in ("project_name", "projectname"):
        value = _safe_attr(hfss, attr)
        if value:
            return str(value)
    value = _safe_call(hfss, "get_project_name")
    return str(value or "")


def _design_name(hfss: Any) -> str:
    for attr in ("design_name", "designname"):
        value = _safe_attr(hfss, attr)
        if value:
            return str(value)
    value = _safe_call(hfss, "get_design_name")
    return str(value or "")


def _design_type(hfss: Any) -> str:
    value = _safe_attr(hfss, "design_type")
    if value:
        return str(value)
    odesign = _safe_attr(hfss, "odesign")
    value = _safe_call(odesign, "GetDesignType")
    return str(value or "")


def _setup_names(hfss: Any) -> List[str]:
    names = _string_list(_as_list(_safe_attr(hfss, "setup_names")))
    names.extend(_string_list(_as_list(_safe_attr(hfss, "existing_analysis_setups"))))
    setups = _as_list(_safe_attr(hfss, "setups"))
    names.extend(_string_list(_safe_attr(setup, "name") for setup in setups))
    odesign = _safe_attr(hfss, "odesign")
    names.extend(_string_list(_as_list(_safe_call(odesign, "GetModule", "AnalysisSetup", default=None) and [])))
    return _string_list(names)


def _sweep_names(hfss: Any) -> List[str]:
    names = _string_list(_as_list(_safe_attr(hfss, "sweep_names")))
    names.extend(_string_list(_as_list(_safe_attr(hfss, "existing_analysis_sweeps"))))
    setups = _as_list(_safe_attr(hfss, "setups"))
    for setup in setups:
        sweeps = _safe_attr(setup, "sweeps")
        names.extend(_string_list(_safe_attr(sweep, "name") for sweep in _as_list(sweeps)))
        props = _safe_attr(setup, "props")
        if isinstance(props, Mapping):
            for key in props:
                if "sweep" in str(key).lower():
                    names.append(str(key))
    return _string_list(names)


def _variable_names(hfss: Any) -> List[str]:
    names = _as_list(_safe_attr(hfss, "variable_names"))
    if names:
        return _string_list(names)
    variable_manager = _safe_attr(hfss, "variable_manager")
    names = _as_list(_safe_attr(variable_manager, "variable_names"))
    if names:
        return _string_list(names)
    names = _as_list(_safe_call(variable_manager, "get_all_variable_names", default=[]))
    return _string_list(names)


def _variables(hfss: Any) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    variable_manager = _safe_attr(hfss, "variable_manager")
    raw = _safe_attr(variable_manager, "variables")
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            values[str(key)] = str(value)
    for name in _variable_names(hfss):
        if name in values:
            continue
        try:
            values[name] = str(hfss[name])
            continue
        except Exception:
            pass
        value = _safe_call(variable_manager, "get_expression", name)
        if value is not None:
            values[name] = str(value)
    return values


def _frequency_from_variables(variables: Mapping[str, Any], fallback: Optional[float]) -> Optional[float]:
    def ghz_value(raw):
        value = parse_quantity(raw, default_unit='GHz', dimension='frequency')
        if value is not None:
            ghz = value[0]*(value[3]/1e9)
            if math.isfinite(ghz) and (ghz != 0 or value[0] == 0):
                return ghz
        return None
    for key in _FREQUENCY_VARIABLE_KEYS:
        if key in variables:
            return ghz_value(variables[key])
    return ghz_value(fallback)


def _reports(hfss: Any) -> List[str]:
    post = _safe_attr(hfss, "post")
    names = _as_list(_safe_attr(post, "report_names"))
    names.extend(_as_list(_safe_call(post, "get_report_names", default=[])))
    return _string_list(names)


def _solution_available(hfss: Any, setup_names: List[str]) -> Optional[bool]:
    if not setup_names:
        return False
    saw_explicit_false = False
    is_solved = _safe_attr(hfss, "is_solved")
    for setup_name in setup_names:
        if callable(is_solved):
            solved = _safe_call(hfss, "is_solved", setup_name, default=None)
            if solved is True:
                return True
            if solved is False:
                saw_explicit_false = True
    if not callable(is_solved) and is_solved is not None:
        return bool(is_solved)

    post = _safe_attr(hfss, "post")
    get_solution_data = _safe_attr(post, "get_solution_data")
    traces = _as_list(_safe_call(hfss, "get_traces_for_plot", default=[]))
    sweep_names = _sweep_names(hfss)
    if callable(get_solution_data) and traces:
        for sweep_name in sweep_names:
            try:
                data = get_solution_data(
                    expressions=[str(traces[0])],
                    setup_sweep_name=sweep_name,
                )
            except TypeError:
                try:
                    data = get_solution_data(str(traces[0]), sweep_name)
                except Exception:
                    continue
            except Exception:
                continue
            for attr_name in ("primary_sweep_values", "primary_sweep_variations"):
                values = _safe_attr(data, attr_name)
                try:
                    if values is not None and len(values) > 0:
                        return True
                except Exception:
                    continue
    return False if saw_explicit_false else None


def _project_file(hfss: Any) -> str:
    for attr in ("_metaclaw_project_file", "project_file", "project_path"):
        value = _safe_attr(hfss, attr)
        if value:
            return str(value)
    oproject = _safe_attr(hfss, "oproject")
    if oproject is None:
        oproject = _safe_attr(hfss, "_oproject")
    project_path = _safe_call(oproject, "GetPath", default="")
    project_name = _safe_call(oproject, "GetName", default="")
    if project_path and project_name:
        candidate = Path(str(project_path)) / f"{project_name}.aedt"
        return str(candidate)
    return ""


def collect_hfss_readback(
    *,
    hfss: Any = None,
    desktop: Any = None,
    pyaedt_payload: Optional[Mapping[str, Any]] = None,
    setup_result: Optional[Mapping[str, Any]] = None,
    result_files: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    warnings: List[str] = []
    payload = dict(pyaedt_payload or {})
    setup_info = dict(setup_result or {})

    desktop = desktop or _safe_attr(hfss, "desktop_class")
    desktop_pid = _safe_attr(desktop, "aedt_process_id")
    desktop_port = _safe_attr(desktop, "port")
    desktop_connected = desktop is not None
    if desktop is not None:
        odesktop = _safe_attr(desktop, "odesktop")
        if odesktop is not None:
            desktop_connected = _safe_call(odesktop, "GetProcessID", default=None) is not None or desktop_connected

    hfss_available = hfss is not None
    if not hfss_available:
        warnings.append("No live HFSS design handle was available for readback.")

    variables = _variables(hfss) if hfss_available else {}
    observed_variable_names = set(variables)
    if setup_info.get("variables") and isinstance(setup_info.get("variables"), Mapping):
        for key, value in dict(setup_info["variables"]).items():
            variables.setdefault(str(key), str(value))

    setup_names = _setup_names(hfss) if hfss_available else []
    if setup_info.get("setup_name"):
        setup_names = _string_list([*setup_names, setup_info.get("setup_name")])

    sweep_names = _sweep_names(hfss) if hfss_available else []
    if setup_info.get("sweep_name"):
        sweep_names = _string_list([*sweep_names, setup_info.get("sweep_name")])

    fallback_frequency = None
    for key in ("frequency_ghz", "frequency"):
        value = parse_quantity(payload.get(key), default_unit='GHz', dimension='frequency')
        if value is not None:
            converted = value[0]*(value[3]/1e9)
            if math.isfinite(converted) and (converted != 0 or value[0] == 0):
                fallback_frequency = converted
                break
    frequency_ghz = _frequency_from_variables(variables, fallback_frequency)
    frequency_variable = next((key for key in _FREQUENCY_VARIABLE_KEYS if key in variables), None)
    kind = ('invalid_observation' if frequency_variable is not None and frequency_ghz is None else
            'native_variable' if frequency_variable in observed_variable_names else
            'declared_variable' if frequency_variable is not None else
            'declared_fallback' if frequency_ghz is not None else 'unavailable')
    frequency_provenance = {'kind': kind, 'variable': frequency_variable,
        'expression': variables.get(frequency_variable) if frequency_variable is not None else None,
        'native_variable_observed': frequency_variable in observed_variable_names,
        'fallback_used': kind == 'declared_fallback'}
    if kind == 'invalid_observation':
        warnings.append(f"Frequency variable {frequency_variable!r} is invalid; declared fallback was not used.")
    report_names = _reports(hfss) if hfss_available else []
    solved = _solution_available(hfss, setup_names) if hfss_available else False

    if not setup_names:
        warnings.append("No HFSS analysis setup names were found during readback.")
    if not sweep_names:
        warnings.append("No HFSS sweep names were found during readback.")
    if solved is not True:
        warnings.append("No solved HFSS solution data was available; readback is setup-level only.")
    if not report_names:
        warnings.append("No HFSS reports were available yet.")

    project_file = _project_file(hfss) if hfss_available else ""
    result_file_map = dict(result_files or {})
    if project_file:
        result_file_map.setdefault("project_file", project_file)
    if payload.get("step_file"):
        result_file_map.setdefault("step_file", str(payload.get("step_file")))

    status = "available" if hfss_available and desktop_connected else "partial"
    if not hfss_available:
        status = "unavailable"

    return {
        "success": hfss_available,
        "status": status,
        "aedt_connection": {
            "backend_namespace": "ansys.aedt.core",
            "desktop_connected": bool(desktop_connected),
            "hfss_handle_available": bool(hfss_available),
            "process_id": desktop_pid,
            "grpc_port": desktop_port,
        },
        "project_name": _project_name(hfss) if hfss_available else "",
        "design_name": _design_name(hfss) if hfss_available else "",
        "design_type": _design_type(hfss) if hfss_available else "",
        "setup_names": setup_names,
        "sweep_names": sweep_names,
        "variables": variables,
        "frequency_ghz": frequency_ghz,
        "frequency_provenance": frequency_provenance,
        "solved": solved,
        "reports": report_names,
        "report_data_available": bool(report_names and solved),
        "sparameters": {},
        "result_files": result_file_map,
        "warnings": warnings,
    }
