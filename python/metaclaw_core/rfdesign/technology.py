"""Development technology fixtures (process-unqualified) and line initializers.

Neither stack is a foundry PDK or a package design kit. Every thickness and
material value is a development assumption chosen so geometry, ports and
connectivity can be generated and inspected; none supports a fabrication
claim. The two architectures have different stacks and are never relabelled.
"""
from __future__ import annotations

import math

from .records import ARCHITECTURES, RfDesignError, closed, finite_number, identifier
from .conventions import CHANNEL_IDS

TECHNOLOGY_SCHEMA = 'metahz.rfdesign-technology-manifest/v1'
FABRICATION_GRID_M = 1e-8

DEVELOPMENT_LABEL = {
    'process_qualified': False,
    'technology_kind': 'development_fixture',
    'fabrication_claim_allowed': False,
    'statement': 'Development preset on an explicit educational stack. Layer thicknesses, '
                 'materials and dimensions are provisional engineering assumptions, not a '
                 'foundry PDK, package design kit, DRC/LVS-clean layout or simulated design.',
    'unresolved': ['foundry process and metal stack', 'device masters and compact models',
                   'layout rule decks (DRC/LVS)', 'material dispersion and temperature data',
                   'mask mapping'],
}

_PROVENANCE = 'development_assumption'
TECHNOLOGY_OPERATIONS = ('create_development_material', 'update_development_material',
                         'assign_layer_material', 'set_layer_thickness')
USER_PROVENANCE = 'user_defined_development'


def validate_material(material, path='material'):
    """Admit only the existing passive, constant development constitutive laws."""
    closed(material, path, ('kind', 'model', 'label', 'provenance', 'validity'),
           ('relative_permittivity', 'conductivity_s_per_m', 'loss_tangent'))
    for field in ('label', 'provenance', 'validity'):
        value = material[field]
        if not isinstance(value, str) or not value.strip() or value != value.strip() or len(value) > 200:
            raise RfDesignError('INVALID_MATERIAL', f'{field} must be a trimmed string of 1..200 characters', path + '.' + field)
    if material['kind'] == 'conductor' and material['model'] == 'finite_conductivity':
        if set(material) & {'relative_permittivity', 'loss_tangent'} or 'conductivity_s_per_m' not in material:
            raise RfDesignError('INVALID_MATERIAL', 'finite conductor requires conductivity only', path)
        if finite_number(material['conductivity_s_per_m'], path + '.conductivity_s_per_m') <= 0:
            raise RfDesignError('INVALID_MATERIAL', 'conductor conductivity must be positive', path)
    elif material['kind'] == 'dielectric' and material['model'] == 'constant_complex':
        if 'relative_permittivity' not in material or finite_number(material['relative_permittivity'], path + '.relative_permittivity') < 1:
            raise RfDesignError('INVALID_MATERIAL', 'constant dielectric requires relative permittivity >= 1', path)
        for field in ('conductivity_s_per_m', 'loss_tangent'):
            if field in material and finite_number(material[field], path + '.' + field) < 0:
                raise RfDesignError('INVALID_MATERIAL', 'passive dielectric loss must be nonnegative', path + '.' + field)
    else:
        raise RfDesignError('UNSUPPORTED_MATERIAL', 'only finite-conductivity conductors and constant-complex dielectrics are supported', path)
    return material


def _grid_units(value, grid, path):
    scaled = finite_number(value, path) / grid
    if not math.isfinite(scaled) or abs(scaled) > 2**53 - 1 or abs(scaled - round(scaled)) > 1e-6:
        raise RfDesignError('STACK_INVALID', 'layer dimensions must align to the fabrication grid within exact integer range', path)
    return round(scaled)


def apply_technology_operation(doc, op, path):
    """Atomic transaction helper; validation/regeneration are owned by project.py."""
    technology = doc['technology']
    label = technology['development_label']
    if label.get('technology_kind') != 'development_fixture' or label.get('process_qualified') is not False or label.get('fabrication_claim_allowed') is not False:
        raise RfDesignError('TECHNOLOGY_READ_ONLY', 'only unqualified development stacks can be edited', path)
    operation = op['op']
    if operation in TECHNOLOGY_OPERATIONS[:2]:
        closed(op, path, ('op', 'material_id', 'material'))
        mid = identifier(op['material_id'], path + '.material_id')
        material = validate_material(op['material'], path + '.material')
        if material['provenance'] != USER_PROVENANCE or material['validity'] != 'user_defined_unqualified_constant_model':
            raise RfDesignError('INVALID_MATERIAL', 'edits must retain explicit user-defined unqualified provenance', path + '.material')
        previous = technology['materials'].get(mid)
        if operation == 'create_development_material':
            if previous is not None or len(technology['materials']) >= 64:
                raise RfDesignError('DUPLICATE_ID' if previous else 'MATERIAL_LIMIT', 'new material ID must be unique; at most 64 materials are supported', path + '.material_id')
        elif previous is None:
            raise RfDesignError('UNKNOWN_REFERENCE', 'material does not exist', path + '.material_id')
        elif previous['kind'] != material['kind'] or previous['model'] != material['model']:
            raise RfDesignError('INVALID_MATERIAL', 'editing a material cannot change its kind or constitutive model', path + '.material')
        elif previous.get('provenance') not in (_PROVENANCE, USER_PROVENANCE):
            raise RfDesignError('TECHNOLOGY_READ_ONLY', 'process-owned material provenance cannot be overwritten', path)
        if previous == material:
            return None
        technology['materials'][mid] = dict(material)
        return 'material.' + mid, list(CHANNEL_IDS)
    keys = ('op', 'layer_id', 'material_id') if operation == 'assign_layer_material' else ('op', 'layer_id', 'thickness_m')
    closed(op, path, keys)
    layer = next((row for row in technology['layers'] if row['layer_id'] == op['layer_id']), None)
    if layer is None:
        raise RfDesignError('UNKNOWN_REFERENCE', 'layer does not exist', path + '.layer_id')
    if layer['provenance'] not in (_PROVENANCE, USER_PROVENANCE):
        raise RfDesignError('TECHNOLOGY_READ_ONLY', 'process-owned layers cannot be overwritten', path)
    if operation == 'assign_layer_material':
        material = technology['materials'].get(op['material_id']) if isinstance(op['material_id'], str) else None
        if material is None or material['kind'] != layer['kind']:
            raise RfDesignError('INVALID_MATERIAL', 'layer requires an existing material of the same kind', path + '.material_id')
        if layer['material_ref'] == op['material_id']:
            return None
        layer['material_ref'] = op['material_id']
    else:
        grid = technology['fabrication_grid_m']
        units = _grid_units(op['thickness_m'], grid, path + '.thickness_m')
        if units <= 0:
            raise RfDesignError('STACK_INVALID', 'thickness must span at least one fabrication cell', path + '.thickness_m')
        if _grid_units(layer['thickness_m'], grid, path) == units:
            return None
        layer['thickness_m'] = units * grid
        z = _grid_units(technology['layers'][0]['z_bottom_m'], grid, path)
        for row in technology['layers']:
            row['z_bottom_m'] = z * grid
            z += _grid_units(row['thickness_m'], grid, path)
            if abs(z) > 2**53 - 1:
                raise RfDesignError('STACK_INVALID', 'stack exceeds exact integer grid range', path)
    layer['provenance'] = USER_PROVENANCE
    return 'layer.' + layer['layer_id'], list(CHANNEL_IDS)

MATERIALS = {
    'dev_conductor_al': {'kind': 'conductor', 'model': 'finite_conductivity',
                         'conductivity_s_per_m': 3.5e7, 'label': 'aluminium-like development conductor'},
    'dev_conductor_cu': {'kind': 'conductor', 'model': 'finite_conductivity',
                         'conductivity_s_per_m': 5.8e7, 'label': 'copper-like development conductor'},
    'dev_silicon_substrate': {'kind': 'dielectric', 'model': 'constant_complex',
                              'relative_permittivity': 11.7, 'conductivity_s_per_m': 10.0,
                              'label': 'silicon-like lossy development substrate'},
    'dev_oxide': {'kind': 'dielectric', 'model': 'constant_complex', 'relative_permittivity': 4.0,
                  'loss_tangent': 0.001, 'label': 'oxide-like development inter-layer dielectric'},
    'dev_underfill': {'kind': 'dielectric', 'model': 'constant_complex', 'relative_permittivity': 3.5,
                      'loss_tangent': 0.01, 'label': 'underfill-like development fill'},
    'dev_package_dielectric': {'kind': 'dielectric', 'model': 'constant_complex',
                               'relative_permittivity': 3.4, 'loss_tangent': 0.004,
                               'label': 'organic-laminate-like development package dielectric'},
}

_DIE_LAYERS = (
    ('die_substrate', 'dielectric', 100e-6, 'dev_silicon_substrate', ('dielectric_solid',)),
    ('die_ground', 'conductor', 0.5e-6, 'dev_conductor_al', ('ground_region',)),
    ('die_ild', 'dielectric', 10e-6, 'dev_oxide', ('dielectric_solid', 'port_sheet')),
    ('die_top_metal', 'conductor', 3e-6, 'dev_conductor_al',
     ('conductor_rectangle', 'pad', 'device_placeholder_footprint')),
)
_PACKAGE_LAYERS = (
    ('pkg_transition', 'dielectric', 50e-6, 'dev_underfill', ('dielectric_solid', 'via')),
    ('pkg_feed_metal', 'conductor', 15e-6, 'dev_conductor_cu', ('conductor_rectangle', 'pad')),
    ('pkg_core_1', 'dielectric', 100e-6, 'dev_package_dielectric',
     ('dielectric_solid', 'via', 'port_sheet')),
    ('pkg_ground', 'conductor', 15e-6, 'dev_conductor_cu', ('ground_region', 'via')),
    ('pkg_core_2', 'dielectric', 200e-6, 'dev_package_dielectric', ('dielectric_solid', 'via')),
    ('pkg_antenna_metal', 'conductor', 15e-6, 'dev_conductor_cu', ('conductor_rectangle',)),
)


def to_grid(value_m, grid_m=FABRICATION_GRID_M):
    """Snap a length to the fabrication grid (round half away from zero)."""
    scaled = value_m/grid_m
    return int(math.floor(abs(scaled) + 0.5))*(1 if scaled >= 0 else -1)


def development_technology(architecture):
    if architecture not in ARCHITECTURES:
        raise RfDesignError('ARCHITECTURE_MISMATCH', 'unknown architecture', 'architecture')
    layers, z = [], 0.0
    stack = [('die', entry) for entry in _DIE_LAYERS]
    if architecture == 'single_die_aip':
        stack += [('package', entry) for entry in _PACKAGE_LAYERS]
    for body, (layer_id, kind, thickness, material, geometry_kinds) in stack:
        layers.append({'layer_id': layer_id, 'body_id': body, 'kind': kind,
                       'z_bottom_m': to_grid(z)*FABRICATION_GRID_M, 'thickness_m': thickness,
                       'material_ref': material, 'mask_mapping': None,
                       'allowed_geometry_kinds': list(geometry_kinds), 'provenance': _PROVENANCE})
        z += thickness
    used = sorted({layer['material_ref'] for layer in layers})
    radiator_layer = 'die_top_metal' if architecture == 'monolithic_on_die' else 'pkg_antenna_metal'
    return {
        'schema': TECHNOLOGY_SCHEMA,
        'technology_id': 'dev_stack_' + architecture,
        'technology_version': '1.0.0',
        'architecture': architecture,
        'integration_kind': ('radiators_on_active_die' if architecture == 'monolithic_on_die'
                             else 'radiators_in_package_layers_one_active_die'),
        'development_label': dict(DEVELOPMENT_LABEL, unresolved=list(DEVELOPMENT_LABEL['unresolved'])),
        'fabrication_grid_m': FABRICATION_GRID_M,
        'fabrication_grid_note': 'development grid; a real technology declares its own quantum',
        'bodies': [{'body_id': 'die', 'role': 'active_die', 'active': True}]
                  + ([{'body_id': 'package', 'role': 'package', 'active': False}]
                     if architecture == 'single_die_aip' else []),
        'layers': layers,
        'materials': {key: dict(MATERIALS[key], provenance=_PROVENANCE,
                                validity='development_fixture_no_temperature_or_frequency_data')
                      for key in used},
        'radiator_layer_id': radiator_layer,
        'vertical_connections': ([] if architecture == 'monolithic_on_die' else [
            {'id': 'via_chip_package_transition', 'from_layer': 'die_top_metal', 'to_layer': 'pkg_feed_metal',
             'through_layers': ['pkg_transition'], 'provenance': _PROVENANCE},
            {'id': 'via_probe', 'from_layer': 'pkg_feed_metal', 'to_layer': 'pkg_antenna_metal',
             'through_layers': ['pkg_core_1', 'pkg_ground', 'pkg_core_2'], 'provenance': _PROVENANCE}]),
        'omitted_physical_features': ['passivation', 'backside metal', 'die attach', 'seal ring',
                                      'dummy fill', 'solder/bump metallurgy', 'package cavity and mold'],
        'device_masters': [],
        'device_master_status': 'unresolved: no transistor, switch or passive device master is bound',
        'rule_decks': [],
        'rule_deck_status': 'unresolved: project geometry checks are not foundry DRC/LVS',
        'corners': [],
        'model_resolver_status': 'unresolved',
    }


def validate_technology(record, architecture, path='technology'):
    closed(record, path, ('schema', 'technology_id', 'technology_version', 'architecture',
                          'integration_kind', 'development_label', 'fabrication_grid_m',
                          'fabrication_grid_note', 'bodies', 'layers', 'materials',
                          'radiator_layer_id', 'vertical_connections', 'omitted_physical_features',
                          'device_masters', 'device_master_status', 'rule_decks', 'rule_deck_status',
                          'corners', 'model_resolver_status'))
    if record['schema'] != TECHNOLOGY_SCHEMA:
        raise RfDesignError('UNSUPPORTED_SCHEMA', 'unsupported technology schema', path + '.schema')
    if record['architecture'] != architecture:
        raise RfDesignError('ARCHITECTURE_MISMATCH', 'technology manifest belongs to '
                            f'{record["architecture"]}, design is {architecture}', path + '.architecture')
    if finite_number(record['fabrication_grid_m'], path + '.fabrication_grid_m') <= 0:
        raise RfDesignError('OUT_OF_DOMAIN', 'grid quantum must be positive', path + '.fabrication_grid_m')
    if not isinstance(record['materials'], dict) or not 1 <= len(record['materials']) <= 64:
        raise RfDesignError('INVALID_MATERIAL', 'technology requires 1..64 named materials', path + '.materials')
    for mid, material in record['materials'].items():
        identifier(mid, path + '.materials')
        validate_material(material, path + '.materials.' + mid)
    bodies = {body['body_id'] for body in record['bodies']}
    seen, top = set(), None
    for index, layer in enumerate(record['layers']):
        where = f'{path}.layers[{index}]'
        closed(layer, where, ('layer_id', 'body_id', 'kind', 'z_bottom_m', 'thickness_m', 'material_ref',
                              'mask_mapping', 'allowed_geometry_kinds', 'provenance'))
        identifier(layer['layer_id'], where + '.layer_id')
        if layer['layer_id'] in seen:
            raise RfDesignError('DUPLICATE_ID', 'layer IDs are unique', where + '.layer_id')
        seen.add(layer['layer_id'])
        if layer['body_id'] not in bodies:
            raise RfDesignError('UNKNOWN_REFERENCE', 'layer body is not declared', where + '.body_id')
        if finite_number(layer['thickness_m'], where + '.thickness_m') <= 0:
            raise RfDesignError('STACK_INVALID', 'layer thickness must be positive', where + '.thickness_m')
        _grid_units(layer['thickness_m'], record['fabrication_grid_m'], where + '.thickness_m')
        _grid_units(layer['z_bottom_m'], record['fabrication_grid_m'], where + '.z_bottom_m')
        if layer['material_ref'] not in record['materials']:
            raise RfDesignError('MATERIAL_MISSING', 'layer material is not assigned', where + '.material_ref')
        if record['materials'][layer['material_ref']]['kind'] != layer['kind']:
            raise RfDesignError('STACK_INVALID', 'layer kind and material kind disagree', where)
        z = finite_number(layer['z_bottom_m'], where + '.z_bottom_m')
        if top is not None and abs(z - top) > record['fabrication_grid_m']/2:
            raise RfDesignError('STACK_INVALID', 'layers must stack without gaps or overlap', where)
        top = z + layer['thickness_m']
    radiator = next((l for l in record['layers'] if l['layer_id'] == record['radiator_layer_id']), None)
    if radiator is None or radiator['kind'] != 'conductor':
        raise RfDesignError('UNKNOWN_REFERENCE', 'radiator layer must be a declared conductor layer',
                            path + '.radiator_layer_id')
    expected_body = 'die' if architecture == 'monolithic_on_die' else 'package'
    if radiator['body_id'] != expected_body:
        raise RfDesignError('ARCHITECTURE_MISMATCH',
                            f'{architecture} places radiators on the {expected_body}, not on '
                            f'{radiator["body_id"]} layers', path + '.radiator_layer_id')
    if sum(1 for body in record['bodies'] if body.get('active')) != 1:
        raise RfDesignError('ARCHITECTURE_MISMATCH', 'exactly one active die is allowed', path + '.bodies')
    return record


def layer_z_grid(technology):
    """layer_id -> (z_bottom, z_top) in integer grid units."""
    grid = technology['fabrication_grid_m']
    return {layer['layer_id']: (to_grid(layer['z_bottom_m'], grid),
                                to_grid(layer['z_bottom_m'] + layer['thickness_m'], grid))
            for layer in technology['layers']}


# -- quasi-static microstrip initializer (Hammerstad, zero-thickness strip) ----

def microstrip_effective_permittivity(width_over_height, relative_permittivity):
    u, er = width_over_height, relative_permittivity
    if not (u > 0 and er >= 1 and math.isfinite(u) and math.isfinite(er)):
        raise RfDesignError('OUT_OF_DOMAIN', 'need w/h > 0 and er >= 1')
    correction = 0.04*(1.0 - u)**2 if u < 1.0 else 0.0
    return (er + 1.0)/2.0 + (er - 1.0)/2.0*((1.0 + 12.0/u)**-0.5 + correction)


def microstrip_impedance(width_over_height, relative_permittivity):
    u = width_over_height
    ee = microstrip_effective_permittivity(u, relative_permittivity)
    if u <= 1.0:
        return 60.0/math.sqrt(ee)*math.log(8.0/u + u/4.0)
    return 120.0*math.pi/(math.sqrt(ee)*(u + 1.393 + 0.667*math.log(u + 1.444)))


def microstrip_width_for_impedance(target_ohm, height_m, relative_permittivity):
    """Bisection seed for a line width; an initializer, not an extracted impedance."""
    target_ohm = finite_number(target_ohm, 'target_ohm')
    low, high = 0.02, 50.0
    if not microstrip_impedance(high, relative_permittivity) < target_ohm < microstrip_impedance(
            low, relative_permittivity):
        raise RfDesignError('OUT_OF_DOMAIN', 'target impedance outside the initializer range', 'target_ohm')
    for _ in range(80):
        middle = math.sqrt(low*high)
        if microstrip_impedance(middle, relative_permittivity) > target_ohm:
            low = middle
        else:
            high = middle
    return math.sqrt(low*high)*height_m
