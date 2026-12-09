"""Source-only coherent loss exports. Rust owns planning and all RF numerics.

This module does not launch/open a Desktop, alter geometry/studies, mesh, solve,
or qualify a network. A future typed zero-Analyze owner must supply authority.
"""
from pathlib import Path
import json


def require(ok, message):
    if not ok:
        raise ValueError('HFSS coherent coax loss: '+message)


def _ports(records):
    require(len(records) == 2 and all(p.get('readback_verified') is True for p in records),
            'Two fresh verified physical port definitions required')
    result = {p['excitation_id']: p['boundary_name'] for p in records}
    require(set(result) == {'P1', 'P2'} and len(set(result.values())) == 2,
            'Exact distinct P1/P2 native source names required')
    return result


def apply_and_observe_source(hfss, records, drive, *, quantities, raw_events_path=None):
    """Apply every native source, then independently read actual powers/phases.

    ``drive`` is the retained Rust planner output. No field-weight conversion
    or balanced-source arithmetic is implemented in this Python boundary.
    """
    def retain(event):
        if raw_events_path is not None:
            with Path(raw_events_path).open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(event, allow_nan=False)+'\n')
    names = _ports(records)
    require(isinstance(drive, dict) and set(drive) == {
        'role', 'incident_wave_sqrt_w', 'port_powers_w', 'port_phases_deg'},
        'Exact Rust coherent-source record required')
    require(isinstance(drive['role'], str) and drive['role'] and
        all(isinstance(drive[k], list) and len(drive[k]) == 2
            for k in ['incident_wave_sqrt_w', 'port_powers_w', 'port_phases_deg']),
        'Complete two-port Rust source roster required')
    for i in range(2):
        wave = drive['incident_wave_sqrt_w'][i]
        require(quantities.finite_numeric(drive['port_powers_w'][i])
            and 0 <= drive['port_powers_w'][i] <= 1
            and quantities.finite_numeric(drive['port_phases_deg'][i])
            and isinstance(wave, dict) and set(wave) == {'re', 'im'}
            and all(quantities.finite_numeric(wave[k]) for k in ['re', 'im']),
            'Finite explicit native source powers and phases required')
    assigned = {names[port]+':1': (
        format(drive['port_powers_w'][i], '.17g')+'W',
        format(drive['port_phases_deg'][i], '.17g')+'deg')
        for i, port in enumerate(['P1', 'P2'])}
    require(hfss.edit_sources(assigned, include_port_post_processing=True,
        max_available_power=None, use_incident_voltage=False) is True,
        'Native EditSources did not return True')
    module = hfss.osolution
    raw = {key: list(getattr(module, method)()) for key, method in {
        'names': 'GetAllSources', 'modes': 'GetAllSourceModes',
        'magnitudes': 'GetAllSourceMagnitudes', 'phases': 'GetAllSourcePhases'}.items()}
    retain({'event': 'actual_source_getters',
        'native_representations': {key: [repr(v) for v in values] for key, values in raw.items()}})
    require(len(raw['names']) == 2 and set(raw['names']) == set(names.values())
        and all(len(raw[k]) == 2 for k in ['modes', 'magnitudes', 'phases'])
        and all(quantities.integer_equal(1, value) for value in raw['modes']),
        'Actual native source/mode roster differs')
    scaling = {}
    for i, port in enumerate(['P1', 'P2']):
        index = raw['names'].index(names[port])
        require(quantities.quantities_equal(assigned[names[port]+':1'][0],
            raw['magnitudes'][index], dimension='power', allow_unit_conversion=True),
            'Actual coherent source power differs')
        require(quantities.quantities_equal(assigned[names[port]+':1'][1],
            raw['phases'][index], dimension='angle', allow_unit_conversion=True),
            'Actual coherent source phase differs')
        value = list(module.GetExcitationScaling(names[port], 1))
        retain({'event': 'excitation_scaling', 'port': port, 'native_representations': [repr(v) for v in value]})
        require(value and len(value) <= 32 and all(isinstance(v, str) and 0 < len(v) <= 1024 for v in value),
                'Native source scaling parameter array unavailable')
        scaling[port] = value
    post = module.GetIncludePortPostProcessing()
    retain({'event': 'include_port_post_processing', 'native_representation': repr(post)})
    require(type(post) in (bool, int) and post in (True, 1),
            'Actual IncludePortPostProcessing must be true')
    return {'schema': 'metaclaw.coax-coherent-native-source/1', 'verified': True,
        'rust_drive': drive, 'assigned_complete_roster': assigned, 'actual': raw,
        'excitation_scaling_raw': scaling, 'actual_include_port_post_processing': post,
        'scaling_meaning': 'Native parameter array retained verbatim; physical real-reference authority requires independent Rust V/I calibration.',
        'physical_qualified': False}


def observe_saved_frequency(hfss, solution, frequency_hz, *, quantities, raw_events_path=None,
                            database_project_path=None, expected_frequencies_hz=None):
    """Version-proven HasFields/GetSolveRangeInfo path, with explicit units."""
    def observed(owner, method, *arguments):
        try:
            value = getattr(owner, method)(*arguments)
        except Exception as error:
            if raw_events_path is not None:
                with Path(raw_events_path).open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'method': method, 'argument_representations': [repr(v) for v in arguments],
                        'raised_type': type(error).__name__, 'raised_message': str(error)})+'\n')
            raise
        if raw_events_path is not None:
            with Path(raw_events_path).open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'method': method, 'argument_representations': [repr(v) for v in arguments],
                    'return_type': type(value).__module__+'.'+type(value).__qualname__,
                    'return_representation': repr(value)}, allow_nan=False)+'\n')
        return value
    require(isinstance(solution, str) and solution.count(':') == 1,
            'Exact native setup:sweep identity required')
    native = solution.replace(' : ', ':')
    module = hfss.osolution
    available = [str(v).replace(' : ', ':') for v in observed(module, 'GetValidISolutionList', False)]
    require(native in available, 'Requested native solution is not available')
    variation = str(observed(hfss.odesign, 'GetNominalVariation'))
    flag = observed(module, 'HasFields', native, variation)
    require(type(flag) in (bool, int) and flag in (True, 1), 'Actual saved fields unavailable')
    if database_project_path is not None:
        from .coax_saved_fields import observe_database, C26_IDENTITY
        # This getter remains a raw diagnostic. Its unit/shape is not inferred
        # from frequency magnitude or from the independently documented map.
        try:
            diagnostic = {'return_representation': repr(observed(module, 'GetSolveRangeInfo', native, True))}
        except Exception as error:
            diagnostic = {'raised_type': type(error).__name__, 'raised_message': str(error)}
        require(native == C26_IDENTITY['setup']+':'+C26_IDENTITY['solution']
            and variation == C26_IDENTITY['nominal_variation'], 'Exact database-bound native solution/variation required')
        database = observe_database(database_project_path, expected_frequencies_hz,
            quantities=quantities, identity=C26_IDENTITY)
        matches = [v for v in database['fields'] if quantities.quantities_equal(
            format(frequency_hz, '.17g')+'Hz', str(v['frequency_hz'])+'Hz',
            dimension='frequency', allow_unit_conversion=True)]
        require(quantities.finite_numeric(frequency_hz) and frequency_hz > 0 and len(matches) == 1,
            'Exact requested saved field absent or ambiguous in bound database')
        return {'verified': True, 'native_solution': native, 'actual_nominal_variation': variation,
            'actual_HasFields': flag, 'frequency_hz': frequency_hz,
            'database': database, 'matched_field': matches[0],
            'GetSolveRangeInfo_raw_diagnostic': diagnostic,
            'GetSolveRangeInfo_unit_interpretation_verified': False}
    ranges = list(observed(module, 'GetSolveRangeInfo', native, True))
    require(quantities.finite_numeric(frequency_hz) and frequency_hz > 0
        and ranges and all(quantities.parse_quantity(v, dimension='frequency') is not None for v in ranges),
        'Complete finite unit-bearing saved-field frequency roster required')
    matches = [value for value in ranges if quantities.quantities_equal(
        format(frequency_hz, '.17g')+'Hz', value, dimension='frequency', allow_unit_conversion=True)]
    require(len(matches) == 1, 'Actual saved-field frequency absent or ambiguous')
    return {'verified': True, 'native_solution': native, 'actual_nominal_variation': variation,
        'actual_HasFields': flag, 'actual_saved_field_frequencies': ranges,
        'matched_frequency': matches[0], 'frequency_hz': frequency_hz}


def export_vector_channels(calculator, root, points, solution, intrinsics):
    channels = []
    for vector in ('E', 'H'):
        for axis, operation in zip('xyz', ('ScalarX', 'ScalarY', 'ScalarZ')):
            for part in ('Real', 'Imag'):
                path = root/(vector+axis+'-'+part+'.fld')
                calculator.CalcStack('clear'); calculator.EnterQty(vector)
                calculator.CalcOp(operation); calculator.CalcOp(part)
                calculator.ExportToFile(str(path), str(points), solution, intrinsics,
                    ['NAME:ExportOption', 'IncludePtInOutput:=', True, 'RefCSName:=', 'Global',
                     'PtInSI:=', True, 'FieldInRefCS:=', True])
                calculator.CalcStack('clear')
                require(path.is_file() and 0 < path.stat().st_size <= 8*1024*1024,
                        'Native coherent vector export absent or oversized')
                channels.append({'vector': vector, 'axis': axis, 'part': part,
                    'physical_unit': 'V/m' if vector == 'E' else 'A/m', 'path': str(path)})
    return channels


def export_pattern(hfss, records, objects, drive, solution, frequency_hz,
                   rust_roster, output_dir, *, quantities,
                   database_project_path=None, expected_frequencies_hz=None):
    """Export twelve raw components plus both actual conductor-loss integrals.

    Point locations come from the Rust port-plane API. SurfaceLossDensity is
    already average watts; this module performs no extra factor of one half.
    Every raw native calculator scalar is retained before SI validation.
    """
    require(rust_roster.get('schema') == 'metaclaw.coax-field-loss-reference-operation/1'
        and rust_roster.get('physical_qualified') is False
        and rust_roster.get('native_authority_verified') is False,
        'Exact source-only Rust port-plane roster receipt required')
    roster = rust_roster['result']
    require(set(roster) == {'points_m', 'groups'} and len(roster['points_m']) == 384
        and len(roster['groups']) == 8 and all(len(p) == 3 and
            all(quantities.finite_numeric(v) for v in p) for p in roster['points_m']),
        'Complete finite Rust port-plane roster required')
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    availability = observe_saved_frequency(hfss, solution, frequency_hz, quantities=quantities,
        raw_events_path=root/'raw-saved-frequency-getter-events.jsonl',
        database_project_path=database_project_path, expected_frequencies_hz=expected_frequencies_hz)
    source = apply_and_observe_source(hfss, records, drive, quantities=quantities,
        raw_events_path=root/'raw-source-getter-events.jsonl')
    (root/'source-readback.json').write_text(json.dumps(source, indent=2, allow_nan=False)+'\n')
    (root/'field-availability.json').write_text(json.dumps(availability, indent=2, allow_nan=False)+'\n')
    points = root/'port-plane-points.pts'
    points.write_text('Unit=meter\n'+'\n'.join(' '.join(format(v, '.17g') for v in p)
        for p in roster['points_m'])+'\n', encoding='ascii')
    intrinsics = ['Freq:=', format(frequency_hz, '.17g')+'Hz', 'Phase:=', '0deg']
    calculator = hfss.odesign.GetModule('FieldsReporter')
    channels = export_vector_channels(calculator, root, points, solution, intrinsics)
    losses = []
    for node in ('inner_conductor', 'outer_conductor'):
        from .coax_coupling import native_name
        path = root/(node+'-loss.txt')
        calculator.CalcStack('clear'); calculator.EnterQty('SurfaceLossDensity')
        calculator.EnterSurf(native_name(objects[node])); calculator.CalcOp('Integrate')
        calculator.CalculatorWrite(str(path), ['Solution:=', solution], intrinsics)
        calculator.CalcStack('clear')
        require(path.is_file() and 0 < path.stat().st_size <= 1024*1024,
                'Native coherent conductor-loss export absent or oversized')
        lines = [line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        require(bool(lines), 'Native loss scalar missing')
        item = {'node': node, 'path': str(path), 'raw_scalar': lines[-1],
            'unit_context': 'Native SurfaceLossDensity surface integral, average SI watts; no extra factor half'}
        losses.append(item)
    raw = {'schema': 'metaclaw.coax-coherent-native-pattern/1', 'source': source,
        'field_availability': availability, 'frequency_hz': frequency_hz,
        'point_file': str(points), 'rust_roster': rust_roster, 'channels': channels,
        'conductor_losses': losses, 'physical_qualified': False}
    # Retain raw values even if a later semantic/unit validation refuses them.
    (root/'raw-pattern.json').write_text(json.dumps(raw, indent=2, allow_nan=False)+'\n')
    for item in losses:
        parsed = quantities.parse_quantity(item['raw_scalar'], default_unit='W', dimension='power')
        require(parsed is not None and parsed[0] >= 0., 'Native loss is not finite nonnegative average power')
    return raw
