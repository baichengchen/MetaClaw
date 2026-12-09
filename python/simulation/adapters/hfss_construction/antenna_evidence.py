"""Pure validation of retained native antenna readbacks against one scene.

This replays raw observations. It does not trust a producer's `verified` flag,
open a project, establish convergence, or replace artifact/source binding.
"""
from __future__ import annotations

import math
from pathlib import PureWindowsPath


def require(ok, message):
    if not ok:
        raise ValueError('HFSS antenna evidence: ' + message)


def material_scalars(raw, name):
    require(isinstance(raw, list) and raw and raw[0] == 'NAME:' + name,
            'Native material name differs')
    values = {}; index = 1
    while index < len(raw):
        item = raw[index]
        if isinstance(item, list):
            require(item and item[0] not in ('NAME:ModifierData', 'NAME:permittivity',
                'NAME:permeability', 'NAME:conductivity', 'NAME:dielectric_loss_tangent'),
                'Native material has unqualified modifiers or non-scalar properties')
            index += 1
            continue
        require(isinstance(item, str) and item.endswith(':=') and index+1 < len(raw)
                and item not in values, 'Malformed native material scalar')
        values[item] = raw[index+1]; index += 2
    parsed = {}
    for key in ('permittivity', 'permeability', 'conductivity', 'dielectric_loss_tangent'):
        value = values.get(key + ':=')
        require(not isinstance(value, bool), 'Boolean material property')
        try: number = float(value)
        except (TypeError, ValueError): raise ValueError('Missing native material property: ' + key) from None
        require(math.isfinite(number), 'Nonfinite native material property')
        parsed[key] = number
    return parsed


def _vector(actual, expected, label, *, scale=1.):
    require(isinstance(actual, list) and len(actual) == len(expected), label + ' shape differs')
    require(all(type(v) in (int, float) and math.isfinite(v) and abs(v*scale-w) <= 1e-11
                for v,w in zip(actual,expected)), label + ' differs from physical source')


def expected_exterior(source_capture):
    """Vacuum Region the ORIGINAL captured request demanded; never read from the result.

    An explicit ``hfss_numerics.radiation_padding_m`` is a solve numerical
    setting that overrides ``scene.boundary.padding_m`` for the exterior only.
    The enclosure is every body HFSS received: dielectrics, fixed or selected
    conductors and port apertures, matching the generic boundary plan and the
    closed-box export convention. The capture's own lowered ``open_radiation``
    padding must agree with its request, so a stale or edited capture rejects.
    """
    request = source_capture['metadata']['canonical_design']['request']; scene = request['scene']
    numerics = request.get('hfss_numerics', {})
    if 'radiation_padding_m' in numerics:
        padding = numerics['radiation_padding_m']
        require(type(padding) in (int, float) and math.isfinite(padding) and padding > 0,
                'Captured radiation_padding_m override is not a finite positive distance')
        padding, basis = float(padding), 'hfss_numerics.radiation_padding_m'
    else:
        padding, basis = scene['boundary']['padding_m'], 'scene.boundary.padding_m'
    lowered = [b for b in source_capture.get('boundaries', [])
               if b.get('kind') == 'radiation' and b.get('target') == 'domain']
    require(len(lowered) == 1 and lowered[0].get('id') == 'open_radiation'
            and lowered[0].get('properties', {}).get('all_sides') is True, 'Captured radiation boundary roster differs')
    declared = lowered[0]['properties'].get('padding')
    require(isinstance(declared, dict) and declared.get('unit') == 'mm', 'Captured radiation padding is not an explicit millimetre length')
    _vector([declared.get('value')], [padding], 'Captured radiation padding', scale=.001)
    selected = set(request['candidate']['conductor_ids'])
    bodies = [row['bounds_m'] for row in scene['dielectrics']]
    bodies += [row['bounds_m'] for row in scene['conductors'] if row['role'] == 'fixed' or row['id'] in selected]
    bodies += [port['sheet_bounds_m'] for port in scene['ports']]
    # Native bounding-box order: xmin, ymin, zmin, xmax, ymax, zmax (metres).
    expected = [min(b[2*a] for b in bodies) - padding for a in range(3)] + [max(b[2*a+1] for b in bodies) + padding for a in range(3)]
    return {'padding_m': padding, 'basis': basis, 'expected_region_bounding_box_m': expected,
            'enclosure': 'dielectrics, fixed or selected conductors and port apertures'}


def validate_equal_accuracy_native_readback(scene, report, result, *, source_capture):
    from metaclaw_core.aedt_edit import modal_sources
    from .material_assignment import _native_boolean
    from .antenna_isolation import identity
    request = source_capture['metadata']['canonical_design']['request']
    require(request['scene'] == scene == result['scene'] and request['candidate'] == result['candidate'],
            'Source capture, requested scene and result ownership differ')
    require(scene['frequencies_hz'] == [60e9] == result['frequencies_hz'], 'Exact 60 GHz roster required')
    built = report['construction']; reopened = report['native_reopen']
    require(built['model_units'] == 'mm' and not built['perfect_boundaries'], 'Unexpected units or PEC boundary')
    selected = set(request['candidate']['conductor_ids'])
    objects = {f'dielectric_{i}': row for i,row in enumerate(scene['dielectrics'])}
    objects.update({f'conductor_{i}': row for i,row in enumerate(scene['conductors'])
        if row['role'] == 'fixed' or row['id'] in selected})
    geometry = {tuple(row['object_names']): row for row in reopened['geometry']}
    require(len(geometry) == len(objects)+1, 'Native geometry roster differs')
    for name, bounds in [(name,row['bounds_m']) for name,row in objects.items()] + [
            ('port_aperture', scene['ports'][0]['sheet_bounds_m'])]:
        names = built['node_object_map'][name]
        require(names == [name], 'Native object name mapping differs')
        observed = geometry[(name,)]
        require(observed['model_units'] == 'mm', 'Native geometry units differ')
        _vector(sum(observed['actual_bounds'], []), [bounds[0], bounds[2], bounds[4],
            bounds[1], bounds[3], bounds[5]], 'Native ' + name + ' geometry', scale=.001)
    assignments = reopened['materials']['assignments']
    require(len(assignments) == len(objects) and len({r['assignment'] for r in assignments}) == len(objects),
            'Native material assignment roster differs')
    source_materials = {m['id']:m for m in scene['materials']}
    conductor_model = request.get('hfss_numerics', {}).get('conductor_model', 'volume')
    require(conductor_model in ('volume', 'surface_impedance'), 'Unknown conductor representation')
    observations = []
    for row in assignments:
        source = objects[row['assignment']]; material = source_materials[source['material_id']]
        name = str(row['raw_material_readback']).strip('"')
        require(name == row['native_name'], 'Actual native material assignment differs')
        native = material_scalars(row['native_definition_raw'], name)
        expected = dict(permittivity=material['epsilon_r'], permeability=material['mu_r'],
            conductivity=material['loss'].get('sigma_s_m', 0.),
            dielectric_loss_tangent=material['loss'].get('tan_delta', 0.))
        require(native == expected, 'Native material law differs for ' + row['assignment'])
        copper = row['assignment'].startswith('conductor_')
        if copper:
            require(source.get('constitutive_model') == 'finite_conductivity'
                    and native['conductivity'] == 5.8e7, 'Physical conductor is not declared finite copper')
        require(_native_boolean(row['raw_solve_inside_readback']) is (not copper or conductor_model == 'volume'),
                'Native conductor representation differs')
        observations.append({'object': row['assignment'], 'native_properties': native})
    exterior = reopened['antenna_power']['exterior']
    name = str(exterior['raw_material']).strip('"')
    require(name == source_capture['metadata']['antenna_finite_conductivity']['exterior_material_id']
            and _native_boolean(exterior['raw_solve_inside']), 'Exterior material assignment differs')
    require(material_scalars(exterior['native_definition_raw'], name) == dict(
        permittivity=1., permeability=1., conductivity=0., dielectric_loss_tangent=0.),
        'Native exterior is not exact vacuum')
    boundary = built['open_region_boundaries']
    require(len(boundary) == 1 and boundary[0]['native_boundary_type'] == 'Radiation'
            and boundary[0]['region_object_name'] == exterior['region'], 'Native exterior boundary differs')
    # Expected exterior comes from the original captured request (explicit
    # override or scene padding); the raw observed Region coordinates decide.
    truncation = expected_exterior(source_capture)
    _vector(boundary[0]['region_bounding_box'], truncation['expected_region_bounding_box_m'], 'Radiation exterior geometry', scale=.001)
    port = reopened['antenna_ports']; declared = scene['ports'][0]
    flags = port['native_flags']['values']
    require(port['model_unit'] == 'mm' and port['native_registry'] == ['P1:1', 'Lumped Port']
        and flags['Type'] == 'Lumped Port' and str(flags['Num Modes']) == '1'
        and flags['Impedance'] == flags['Renorm Imped'] == '50ohm'
        and _native_boolean(flags['Renorm All Modes']) and not _native_boolean(flags['Deembed'])
        and declared['reference_ohm'] == 50, 'Native port modal settings differ')
    require(len(port['ordered_endpoints']) == 2, 'Native port polarity endpoints missing')
    for row, expected, role in zip(port['ordered_endpoints'], declared['integration_line_m'], ('signal','reference')):
        require(row['contact_role'] == role and type(row['edge_id']) is int, 'Native port ordered contact differs')
        _vector(row['native_midpoint'], expected, 'Native ordered port endpoint', scale=.001)
        _vector(row['saved_coordinates'], expected, 'Saved ordered port endpoint', scale=.001)
    source = reopened['antenna_power']['source']['observation']
    normalized = modal_sources.validate_observation(source, ['P1:1'], {'P1:1':'Lumped Port'}, 0)
    require(normalized['saved_state']['values'] == {'P1:1': [1.,0.]}, 'Native modal incident power or phase differs')
    ownership = report['process_ownership']; process = ownership['process']
    require(PureWindowsPath(process['executable']).name.casefold() == 'ansysedt.exe'
            and process['parent_process_id'] == ownership['runner_process_id'], 'Native process owner differs')
    baseline = {identity(row) for row in ownership['baseline_aedt_processes']}
    require(identity(process) not in baseline and report['release_desktop']['post_grpc_listeners'] == [],
            'Owned process overlaps baseline or listener remained')
    after = {identity(row) for row in report['release_desktop']['post_aedt_processes']}
    require(after == baseline, 'Protected process continuity or owned release differs')
    states = report['release_desktop']['owned_process_states']
    require(any(r['process_id'] == process['process_id'] and r['creation_time'] == process['creation_time']
                and r['state'] == 'exited' for r in states) and all(r['state'] == 'exited' for r in states),
            'Owned process exit observations incomplete')
    return {'verified_sections': ['geometry','materials','conductors','port','source_normalization'],
        'exterior_truncation': truncation,
        'native_material_observations': observations, 'native_source': normalized,
        'native_session_process_id': process['process_id'], 'native_session_creation_time': process['creation_time'],
        'limitations': ['Port geometry and normalization do not establish HARP/HFSS source-space equivalence.',
            'Copper approximation, spatial convergence and reference uncertainty require separate evidence.',
            'Artifact and code-capture binding must be checked by the consuming evidence bridge.']}
