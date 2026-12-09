"""Read-only Cartesian plane-wave direction, origin and native source checks.

Only one propagating, unit-amplitude, zero-phase plane wave in an untranslated
Global-equivalent excitation frame is covered. Geometry, materials, frequency
setup, solve, field conventions and scientific admission remain separate.
"""
from decimal import Decimal
import hashlib
import re

from . import saved_observation_protocol, quantities
from .saved_planar import _model_tree, child, require
from .saved_cylinder import _center, _decimal, _position, _vector, TOLERANCE


def _same(left, right):
    return len(left) == len(right) and all(abs(Decimal(str(a)) - Decimal(str(b))) <= TOLERANCE for a, b in zip(left, right))


def _source_entry(call):
    require(call['name'] == 'SourceEntry', 'Expected a native SourceEntry')
    result = {}
    for raw in call['raw'].split(','):
        match = re.fullmatch(r"\s*([A-Za-z]+)\s*=\s*('[^']*'|[A-Za-z0-9.+-]+)\s*", raw)
        require(match is not None and match[1] not in result, 'Ambiguous native source entry')
        result[match[1]] = match[2].strip("'")
    require(set(result) == {'ID', 'Index', 'Terminal', 'Terminated', 'Magnitude', 'Phase'}, 'Unsupported native source entry fields')
    return result


def verify_saved_plane_wave(payload, *, expected_sha256, design_name, simir, fresh_design):
    """Bind an explicit Cartesian wave to its saved native source and fresh roster."""
    require(hashlib.sha256(payload).hexdigest() == expected_sha256, 'Saved plane-wave project hash differs')
    require(len(simir['excitations']) == 1 and simir['excitations'][0]['kind'] == 'plane_wave', 'Exactly one plane wave and no ports required')
    excitation = simir['excitations'][0]; wave = excitation['waveform']
    require(set(excitation) <= {'id', 'kind', 'frame', 'frequency', 'polarization', 'waveform', 'phase'}, 'Additional source amplitude or waveform controls are not covered')
    require(set(wave) <= {'incidence', 'propagation_vector', 'origin', 'wave_type'} and
            wave.get('wave_type', 'propagating') == 'propagating', 'Unsupported plane-wave waveform controls')
    phase = excitation.get('phase', {'unit': 'deg', 'value': 0})
    require(set(phase) == {'unit', 'value'} and phase['unit'] == 'deg' and _decimal(phase['value']) == 0,
            'Only literal source zero phase in degrees is covered')
    require(_center({'frame': excitation['frame']}, simir) == [0, 0, 0], 'Translated excitation frames require a separate origin convention')
    electric_vectors = {'linear_x': [1, 0, 0], 'linear_y': [0, 1, 0], 'linear_z': [0, 0, 1]}
    require(excitation['polarization'] in electric_vectors, 'Explicit Cartesian linear polarization required')
    electric = _vector(electric_vectors[excitation['polarization']])
    incidence_vectors = {'top': [0, 0, -1], 'front': [0, -1, 0]}
    if 'propagation_vector' in wave:
        propagation = _vector(wave['propagation_vector'])
        if 'incidence' in wave:
            require(wave['incidence'] in incidence_vectors and _same(propagation, incidence_vectors[wave['incidence']]), 'Conflicting explicit propagation and incidence')
    else:
        require(wave.get('incidence') in incidence_vectors, 'Explicit propagation vector or supported incidence required')
        propagation = _vector(incidence_vectors[wave['incidence']])
    require(abs(sum(v * v for v in propagation) - 1) <= TOLERANCE, 'Source propagation must already be a unit vector')
    require(abs(sum(a * b for a, b in zip(electric, propagation))) <= TOLERANCE, 'Electric polarization is not transverse to propagation')
    origin = _vector(wave.get('origin', [0, 0, 0]))
    unit = simir['units']['length']; name = re.sub(r'[^A-Za-z0-9_]', '_', excitation['id'])
    require(unit in {'mm', 'm'} and fresh_design['units'] == unit and fresh_design['name'] == design_name
            and fresh_design['type'] == 'HFSS', 'Fresh source design identity or model units differ')
    require(fresh_design['excitations'] == [name, 'Plane Incident Wave'], 'Fresh native excitation roster differs')
    model = _model_tree(payload, design_name)
    require(child(child(model, 'ModelSetup'), 'GeometryCore')['assignments']['Units'] == unit, 'Saved source model units differ')
    boundaries = child(child(model, 'BoundarySetup'), 'Boundaries')
    waves = [node for node in boundaries['children'] if node['assignments'].get('BoundType') == 'Plane Incident Wave']
    require(len(waves) == 1 and waves[0]['name'] == name, 'Saved incident-wave identity is absent or duplicated')
    properties = waves[0]['assignments']
    required_flags = {'IsCartesian': 'true', 'IsPropagating': 'true', 'IsEvanescent': 'false', 'IsEllipticallyPolarized': 'false'}
    require(all(properties.get(key) == value for key, value in required_flags.items()), 'Saved Cartesian/propagating/linear flags differ or are absent')
    actual_electric = [_decimal(properties['Eo' + axis]) for axis in 'XYZ']
    actual_propagation = [_decimal(properties['k' + axis]) for axis in 'XYZ']
    actual_origin = [_position(properties['Origin' + axis], unit) for axis in 'XYZ']
    require(_same(actual_electric, electric) and _same(actual_propagation, propagation), 'Saved electric polarization or propagation differs')
    require(_same(actual_origin, origin), 'Saved wave origin differs from the explicit source')
    solutions = child(model, 'Solutions')
    calls = [call for call in solutions['calls'] if call['name'] == 'SourceEntry']
    require(len(calls) == 1, 'Exactly one native incident source entry required')
    entry = _source_entry(calls[0])
    require(re.fullmatch(r'\d+', properties['ID']) is not None and entry['ID'] == properties['ID']
            and entry['Index'] == '0' and entry['Terminal'] == entry['Terminated'] == 'false', 'Native source identity or termination differs')
    require(quantities.quantities_equal('1V/m', entry['Magnitude'], dimension='electric_field', default_unit='V/m') and re.fullmatch(r'[+-]?(?:0+(?:\.0*)?|\.0+)deg', entry['Phase']) is not None,
            'Native source is not unit magnitude and zero phase')
    require(solutions['assignments'].get('UseSpecifiedIncidentPower') == 'false', 'Native incident-power override is absent or enabled')
    return {'schema': 'metaclaw.saved-cartesian-plane-wave/2', 'output_sha256': expected_sha256,
            **saved_observation_protocol.source_fields(simir),
            'design_name': design_name, 'excitation_id': excitation['id'], 'model_unit': unit,
            'electric_vector_decimal': list(map(str, actual_electric)), 'propagation_vector_decimal': list(map(str, actual_propagation)),
            'origin_model_decimal': list(map(str, actual_origin)), 'native_source_entry': entry,
            'source_amplitude_explicit': False, 'source_phase_explicit': 'phase' in excitation,
            'native_field_type': solutions['assignments'].get('FieldType'),
            'saved_assignment_verified': True, 'fresh_roster_verified': True, 'fresh_vector_property_readback_claimed': False,
            'native_unit_source_verified': True, 'frequency_setup_verified': False,
            'native_calls': False, 'source_modified': False, 'training_admitted': False}
