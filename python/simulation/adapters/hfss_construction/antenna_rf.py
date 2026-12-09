"""Exact native one-port complex RF extraction; no interpolated or inferred phase."""
from __future__ import annotations

import math
from pathlib import Path
import re

SCHEMA = "metaclaw.hfss-antenna-complex-rf/1"
_FREQUENCY = {"Hz": 1., "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_saved_sweep(path, expected_hz):
    """Verify native serialized point subranges; never trust setup.props cache."""
    raw = Path(path).read_bytes()
    ending = re.search(rb"(?m)^\s*\$end 'AnsoftProject'\s*\r?$", raw)
    require(ending is not None, "Native project has no complete project block")
    text = raw[:ending.end()].decode("utf-8-sig", errors="strict")
    base = ["AnsoftProject", "HFSSModel", "AnalysisSetup", "SolveSetups", "study_design", "Sweeps", "DesignSweep"]
    stack, records, active, sweep_count = [], [], None, 0
    for line in text.splitlines():
        begin = re.fullmatch(r"\s*\$begin '((?:''|[^'])*)'\s*", line)
        end = re.fullmatch(r"\s*\$end '((?:''|[^'])*)'\s*", line)
        if begin:
            stack.append(begin[1].replace("''", "'"))
            if stack == base:
                sweep_count += 1; active = {}; records.append(active)
            elif stack[:len(base)] == base and stack[-1] == "Subrange":
                active = {}; records.append(active)
        elif end:
            require(stack and stack[-1] == end[1].replace("''", "'"), "Malformed saved native block structure")
            stack.pop()
            if len(stack) < len(base): active = None
            elif stack == base: active = records[0]
        elif active is not None and (stack == base or stack[-1] == "Subrange"):
            match = re.fullmatch(r"\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.*?)\s*", line)
            if match:
                key, value = match.groups()
                require(key not in active, "Duplicate saved native sweep property")
                active[key] = value[1:-1] if value.startswith("'") and value.endswith("'") else value
    require(not stack and sweep_count == 1 and len(records) == len(expected_hz), "Native exact sweep range count differs")
    frequencies = []
    for record in records:
        require(record.get("RangeType") == "SinglePoints", "Native sweep contains another range type")
        pair = []
        for field in ("RangeStart", "RangeEnd"):
            match = re.fullmatch(r"([+\-0-9.eE]+)(Hz|kHz|MHz|GHz|THz)", record.get(field, ""))
            require(match is not None, "Native exact sweep frequency is unparseable")
            pair.append(float(match[1])*_FREQUENCY[match[2]])
        require(pair[0] == pair[1], "Native single-point range has different endpoints")
        frequencies.append(pair[0])
    require(records[0].get("Type") == "Discrete" and records[0].get("IsEnabled") == "true", "Native exact sweep is disabled or not Discrete")
    require(all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(frequencies, expected_hz)), "Saved native exact frequencies differ")
    return {"verified": True, "evidence": "Serialized native AEDT sweep properties", "frequencies_hz": frequencies,
            "convergence_verified": False, "solver_execution_verified": False}


def export(hfss, simir, setup_name, source_binding, destination, backend, *, power_context=None, solution="DesignSweep"):
    """``solution`` is the native solution read: the solved DesignSweep by
    default. ``LastAdaptive`` is a narrow diagnostic selector admitted only for
    the validated retained adaptive-pass snapshot request, whose DesignSweep is
    unsolved; it is never a production or fresh-solve read. Power and field
    helpers follow the resulting ``rf['solution']``."""
    from .antenna_adaptive_pass import SOLUTION as ADAPTIVE_SOLUTION, selected as adaptive_snapshot
    request = simir["metadata"]["canonical_design"]["request"]
    adaptive = adaptive_snapshot(simir)
    require(solution in ("DesignSweep", ADAPTIVE_SOLUTION), "Unknown antenna solution selector")
    require((solution == ADAPTIVE_SOLUTION) == adaptive,
            "LastAdaptive is only the validated retained adaptive-pass snapshot selector; the snapshot cannot read the unsolved DesignSweep")
    expected = request["scene"]["frequencies_hz"]
    source = source_binding["native_source_order"]
    require(len(source) == 1 and source[0] in ("P1", "P1:1"), "Antenna export requires the exact one-port source")
    expressions = [f"S({source[0]},{source[0]})", f"Z({source[0]},{source[0]})"]
    solution = setup_name + " : " + solution
    data = hfss.post.get_solution_data(expressions=expressions, setup_sweep_name=solution,
        domain="Sweep", variations={"Freq": ["All"]}, primary_sweep_variable="Freq")
    require(data is not None and data is not False, "Native complex antenna solution is missing")
    factor = _FREQUENCY.get(data.units_sweeps.get("Freq"))
    require(factor is not None, "Native frequency unit is unknown")
    quantities = []
    actual = None
    for expression in expressions:
        components = []
        for formula in ("real", "imag"):
            values = data.get_expression_data(expression, formula=formula, convert_to_SI=False,
                                              use_quantity=False, sweeps="Freq")
            require(isinstance(values, (list, tuple)) and len(values) == 2, "Native complex quantity shape differs")
            frequency, component = [float(v)*factor for v in values[0]], [float(v) for v in values[1]]
            require(len(frequency) == len(component) == len(expected) and all(math.isfinite(v) for v in frequency+component),
                    "Native complex quantity is missing, truncated or nonfinite")
            require(all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-3) for a, b in zip(frequency, expected)),
                    "Native frequency roster differs; no interpolation or repair is permitted")
            require(actual is None or actual == frequency, "Native complex quantities have different frequency axes")
            actual = frequency
            components.append(component)
        quantities.append([list(pair) for pair in zip(*components)])
    raw_path = Path(destination).with_name('antenna-native-complex-observation.yaml')
    backend.write_json_create_once(raw_path, {'schema': 'metaclaw.hfss-antenna-complex-observation/1',
        'solution': solution, 'expressions': expressions, 'frequencies_hz': actual,
        'units_data': {str(k): str(v) for k, v in data.units_data.items()},
        'units_sweeps': {str(k): str(v) for k, v in data.units_sweeps.items()},
        'complex_quantities': quantities})
    # Keep unitless native Z as a diagnostic. It cannot establish ohms.
    # With the explicitly verified real 50-ohm port, complex S independently
    # defines input impedance by its standard bilinear transformation.
    z_unit = str(data.units_data.get(expressions[1], "")).casefold()
    s11, impedance = quantities
    from . import antenna_power
    native_z_verified = z_unit in ('ohm', 'ohms', 'ω')
    if not native_z_verified:
        require(antenna_power.selected(simir), "Native Z output does not declare ohms")
        require(request['scene']['ports'][0]['reference_ohm'] == 50,
                'Complex-S impedance derivation requires explicit real 50-ohm reference')
        require(all(abs(1-complex(*s)) > 1e-8 for s in s11),
                'Complex-S impedance derivation is ill-conditioned near S=1')
        derived = [50*(1+complex(*s))/(1-complex(*s)) for s in s11]
        impedance = [[z.real, z.imag] for z in derived]
    for pair_s, pair_z in zip(s11, impedance):
        s, z = complex(*pair_s), complex(*pair_z)
        require(abs(s) <= 1.001 and z.real >= -.05 and abs(z+50) > 1e-12 and
                abs(s-(z-50)/(z+50)) <= 1e-5*max(1., abs(s)), "Native one-port passivity or 50-ohm S/Z consistency failed")
    result = {"schema": SCHEMA, "scene": request["scene"], "candidate": request["candidate"],
              "frequencies_hz": list(expected), "native_frequencies_hz": actual,
              "s11": s11, "impedance_ohm": impedance, "reference_ohm": 50,
              "native_expressions": expressions, "solution": solution,
              'native_observation_path': str(raw_path),
              'native_z_unit': z_unit, 'independent_native_z_verified': native_z_verified,
              'impedance_method': 'native complex Z with declared ohms' if native_z_verified else '50*(1+complex native S11)/(1-complex native S11)',
              "normalization": "native modal S; 50 ohm renormalization; zero deembedding"}
    if adaptive:
        from .antenna_adaptive_pass import SUBTYPE
        result.update(extraction_subtype=SUBTYPE, solution_selector=ADAPTIVE_SOLUTION, production_role=None,
                      diagnostic_only=True, numerical_qualification="not conferred by extraction")
    if antenna_power.selected(simir):
        require(isinstance(power_context, dict), 'Finite-copper RF export requires native power context')
        result['power'] = antenna_power.export(hfss, simir, power_context['built'], result,
            Path(destination).parent/'power-integrals', source=power_context['source'],backend=backend)
        if request.get('hfss_numerics', {}).get('field_samples'):
            from . import antenna_field_samples
            result['field_samples'] = antenna_field_samples.export_from_request(hfss, simir,
                power_context['built'], result, Path(destination).parent/'field-samples', backend,
                project_path=power_context['project_path'])
        if request.get('hfss_numerics',{}).get('complex_vector_probe'):
            from . import antenna_vector_probe
            result['complex_vector_probe']=antenna_vector_probe.export_from_request(hfss,simir,
                power_context['built'],result,Path(destination).parent/'complex-vector-probe',backend,
                project_path=power_context['project_path'])
        if request.get('hfss_numerics', {}).get('builtin_power_diagnostic'):
            from . import antenna_builtin_power
            result['native_power_diagnostic']=antenna_builtin_power.export(hfss,result,
                Path(destination).parent/'native-power-diagnostic',backend)
        if request.get('hfss_numerics', {}).get('nested_flux_boxes'):
            from . import antenna_flux_surfaces
            result['nested_vacuum_flux']=antenna_flux_surfaces.export_from_request(hfss,simir,
                power_context['built'],result,Path(destination).parent/'nested-vacuum-flux',backend)
        if request.get('hfss_numerics', {}).get('port_current_contour'):
            from . import antenna_port_current
            result['port_current_observation']=antenna_port_current.export_from_request(hfss,simir,
                power_context['built'],result,Path(destination).parent/'port-current-observation',backend)
        if request.get('hfss_numerics', {}).get('port_profile'):
            from . import antenna_port_fields
            result['port_field_observation'] = antenna_port_fields.export(hfss, simir, result,
                Path(destination).parent/'port-field-observation')
            offset=request.get('hfss_numerics', {}).get('port_profile_offset_m')
            if offset is not None:
                result['above_port_field_observation']=antenna_port_fields.export(hfss,simir,result,
                    Path(destination).parent/'above-port-field-observation',offset_m=offset)
                result['below_port_field_observation']=antenna_port_fields.export(hfss,simir,result,
                    Path(destination).parent/'below-port-field-observation',offset_m=-offset)
    else:
        require(power_context is None, 'Power context cannot relabel historical ideal PEC response')
    backend.write_json_create_once(destination, result)
    return result
