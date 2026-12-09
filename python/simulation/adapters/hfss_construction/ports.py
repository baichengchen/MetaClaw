"""Define sources and ports from declared excitation physics and measured geometry."""
from __future__ import annotations
import copy
import math
from . import current_sources


def plan(simir):
    return {"excitations": copy.deepcopy(simir.get("excitations", [])),
            "coordinate_contract": "Integration lines resolve to numeric model-unit coordinates before the PyAEDT lumped-port call",
            "supported_kinds": ["plane_wave", "floquet_port", "lumped_port", "wave_port"],
            "explicit_current_sheet_contract": current_sources.SCHEMA}


def check_line_on_sheet(line, bounds, *, name):
    if len(line) != 2 or any(len(point) != 3 for point in line):
        raise ValueError(f"Port {name!r} requires two 3D integration-line endpoints")
    points = [[float(value) for value in point] for point in line]
    if not all(math.isfinite(value) for point in points for value in point):
        raise ValueError(f"Port {name!r} has a nonfinite integration line")
    if not any(points[0][axis] != points[1][axis] for axis in range(3)):
        raise ValueError(f"Port {name!r} has a zero-length integration line")
    tolerance = max(1e-8, max(abs(float(value)) for value in bounds) * 1e-8)
    if any(not float(bounds[axis])-tolerance <= point[axis] <= float(bounds[axis+3])+tolerance
           for point in points for axis in range(3)):
        raise ValueError(f"Port {name!r} integration line leaves its measured target sheet")
    return points


def apply_declared_sources(hfss, simir, backend, port_records):
    from . import coax_coupling
    if coax_coupling.selected(simir):
        return coax_coupling.source_state(hfss, port_records, quantities=backend.native_quantities)
    ports = [e for e in simir.get("excitations", []) if e.get("kind") in {"lumped_port", "wave_port"}]
    if not ports:
        return {"requested": False}
    two_port = backend.modal_two_port_source_state_spec(simir)
    if two_port.get("accepted") is True:
        return backend.apply_and_verify_modal_source_state(hfss, simir, port_records)
    if hfss.solution_type != "Modal":
        return {"requested": False, "reason": "Terminal source normalization follows its native terminal contract; modal powers were not applied"}
    assignments, defaults = {}, []
    for port in ports:
        power = port.get("power")
        if power is None:
            defaults.append({"excitation_id": port.get("id"), "field": "power", "behavior": "native default"})
            continue
        if (not isinstance(power, dict) or power.get("unit") != "W"
                or isinstance(power.get("value"), bool) or not isinstance(power.get("value"), (int, float))
                or not math.isfinite(power["value"]) or power["value"] < 0):
            raise ValueError("Modal source power must be a finite nonnegative W quantity")
        waveform = port.get("waveform", {})
        if int(waveform.get("modes", 1)) != 1:
            raise ValueError("Explicit multimode source weights require a declared supported contract")
        contract_phase = port.get("modal_contract", {}).get("phase")
        waveform_phase = waveform.get("phase")
        if contract_phase is not None and waveform_phase is not None and contract_phase != waveform_phase:
            raise ValueError("Modal contract and waveform declare conflicting source phases")
        phase = contract_phase if contract_phase is not None else waveform_phase
        if phase is None:
            phase = {"value": 0.0, "unit": "deg"}
            defaults.append({"excitation_id": port.get("id"), "field": "phase", "value": "0deg", "behavior": "native default"})
        if (not isinstance(phase, dict) or phase.get("unit") != "deg"
                or isinstance(phase.get("value"), bool) or not isinstance(phase.get("value"), (int, float))
                or not math.isfinite(phase["value"])):
            raise ValueError("Modal source phase must be a finite degree quantity")
        source = backend.resolve_hfss_edit_source_context(hfss, backend.safe_name(port["id"]) + ":1")
        if not source or source in assignments:
            raise RuntimeError("Modal source context did not resolve uniquely")
        assignments[source] = (str(power["value"]) + "W", str(phase["value"]) + "deg")
    if assignments and hfss.edit_sources(assignments, include_port_post_processing=False,
            max_available_power=None, use_incident_voltage=False) is not True:
        raise RuntimeError("Applying declared modal powers did not return True")
    return {"requested": bool(assignments), "assignments": assignments, "defaults": defaults,
            "edit_sources_returned_true": bool(assignments)}


def apply(hfss, simir, backend, context):
    from . import coax_ports_only
    if coax_ports_only.selected(simir):
        with context['phase']('closed_three_mode_ports_only'):
            return coax_ports_only.apply(hfss,simir,backend,context)
    from . import modal_calibration_ports
    if modal_calibration_ports.selected(simir):
        with context['phase']('closed_two_mode_calibration'):
            return {'closed_modal_calibration': modal_calibration_ports.apply(hfss,simir,context)}
    h, frames, units = backend, context["frames"], context["length_unit"]
    report = {"excitation_plan": plan(simir)}
    measured = {record["node_id"]: record for record in context["measured_geometry"]["objects"]}
    for excitation in simir.get("excitations", []):
        kind = excitation.get("kind")
        if current_sources.is_current(excitation):
            current_sources.spec(excitation, simir)
            continue
        if kind not in report["excitation_plan"]["supported_kinds"]:
            raise ValueError(f"Unsupported excitation kind {kind!r}")
        if kind in {"lumped_port", "wave_port"}:
            spec = getattr(h, kind + "_spec")(excitation, simir, frames, units)
            if spec is None:
                raise ValueError(f"Port {excitation['id']!r} has no complete definition")
            target = measured[spec["target_node"]]
            check_line_on_sheet(spec["integration_line"], target["bounds"], name=excitation["id"])
    operations = [
        ("plane_wave_excitations", h.create_plane_wave_excitations, (hfss, simir, frames, units)),
        ("floquet_port_excitations", h.create_floquet_port_excitations, (hfss, simir, frames, units, context.get("domain"))),
        ("lumped_port_excitations", h.create_lumped_port_excitations, (hfss, simir, frames, units, context["objects"])),
        ("port_excitations", h.create_wave_port_excitations, (hfss, simir, frames, units, context["objects"])),
    ]
    for name, function, args in operations:
        with context["phase"](name):
            if name == 'lumped_port_excitations' and context.get('terminal_sheet_recovery') is not None:
                from .terminal_sheet import apply as explicit_sheet
                report[name],report['terminal_sheet_recovery'] = explicit_sheet(hfss,simir,h,context,context['terminal_sheet_recovery'])
                context['terminal_sheet_setup_binding'] = {
                    key: report['terminal_sheet_recovery'][key] for key in ('plan','names')}
                continue
            report[name] = function(*args)
    if any(current_sources.is_current(e) for e in simir.get("excitations", [])):
        with context["phase"]("explicit_current_sheets"):
            report["current_sheet_excitations"] = current_sources.apply(hfss, simir, context)
    with context["phase"]("source_power_and_groups"):
        from . import coax_coupling
        if coax_coupling.selected(simir):
            report['coax_aperture_binding'] = coax_coupling.aperture_geometry(hfss, simir,
                context['objects'], quantities=h.native_quantities, port_records=report['port_excitations'])
        report["modal_source_state"] = apply_declared_sources(hfss, simir, h, report["port_excitations"])
        h.create_far_field_source_groups(hfss, simir, frames, units)
    return report
