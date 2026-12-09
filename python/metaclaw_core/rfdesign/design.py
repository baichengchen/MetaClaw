"""Design document: typed variables, component masters and channel instances.

A master holds shared design parameters; an instance may hold explicit
overrides. An instance edit never rewrites its master, and a master edit never
erases an instance override. The binary phase word is an operating control and
is not stored here.
"""
from __future__ import annotations

import math

from .conventions import CHANNEL_COUNT, CHANNEL_IDS, free_space_wavelength
from .records import RfDesignError, closed, finite_number, identifier
from .technology import microstrip_width_for_impedance
from .units import validate_quantity

FORMULATION_VERSION = '1.0.0'
PARAMETER_SCOPES = ('shared_design', 'per_instance_design', 'per_instance_control', 'environment')
INSTANCE_PREFIX = {'master_radiator': 'ant_', 'master_feed': 'feed_',
                   'master_amplifier_placeholder': 'pa_', 'master_phase_cell_placeholder': 'pc_'}

PLACEHOLDER_STATUS = {
    'kind': 'future_real_device_insertion',
    'is_actual_device': False,
    'electrical_behavior_claimed': 'none',
    'statement': 'Reserved footprint and terminal positions only. No transistor, switch, matching '
                 'network or compact model exists; this is not an ideal switch or gain block.',
    'missing': ['technology device master', 'compact model and validity range',
                'device layout and extraction boundary', 'bias and control circuitry'],
}

# The seven initial catalog entries of Command 03. Interfaces only: the
# expression compiler, analysis plans and capability admission are not built.
FORMULATION_CATALOG = [
    {'formulation_ref': 'patch_radiator_seed', 'role': 'antenna_element', 'multiplicity': 16,
     'status': 'geometry_generated_unextracted', 'model_requirement': 'finite_16_port_with_embedded_fields'},
    {'formulation_ref': 'finite_array_single_polarized', 'role': 'finite_aperture', 'multiplicity': 1,
     'status': 'geometry_generated_unextracted', 'model_requirement': 'finite_16_port_with_embedded_fields'},
    {'formulation_ref': 'switched_binary_phase', 'role': 'binary_phase_cell', 'multiplicity': 16,
     'status': 'placeholder_footprint_only',
     'model_requirement': 'physical_switches_and_state_dependent_networks'},
    {'formulation_ref': 'transistor_pa', 'role': 'amplifier', 'multiplicity': 16,
     'status': 'placeholder_footprint_only',
     'model_requirement': 'process_device_model_and_passive_extraction'},
    {'formulation_ref': 'corporate_distribution_1_to_16', 'role': 'distribution_network', 'multiplicity': 1,
     'status': 'geometry_generated_unextracted', 'model_requirement': 'passive_extraction_17_port'},
    {'formulation_ref': 'channel_assembly', 'role': 'channel_assembly', 'multiplicity': 16,
     'status': 'connectivity_only', 'model_requirement': 'loaded_circuit_em_cosimulation'},
    {'formulation_ref': 'tx_array_4x4_binary', 'role': 'complete_transmitter', 'multiplicity': 1,
     'status': 'connectivity_only', 'model_requirement': 'integrated_cosim'},
]


def _length(value_m):
    return {'value': float(value_m), 'unit': 'm', 'quantity_kind': 'length'}


def _variable(master_id, parameter, lower, upper, label, display_unit, source, *, override=False,
              initializer=None):
    record = {'id': f'{master_id}.{parameter}', 'kind': 'continuous', 'dimension_id': 'length',
              'quantity_kind': 'length', 'canonical_unit_id': 'm', 'lower': lower, 'upper': upper,
              'binding': {'component_id': master_id, 'parameter_path': parameter},
              'scope': 'per_instance_design' if override else 'shared_design',
              'instance_override_allowed': override, 'source': source, 'editable': True,
              'display': {'label': label, 'unit': display_unit, 'group': master_id}}
    if initializer:
        record['initializer'] = initializer
    return record


def _master(master_id, family, name, parameters, realization='generated_geometry'):
    record = {'id': master_id, 'family_id': family, 'formulation_version': FORMULATION_VERSION,
              'name': name, 'realization': realization,
              'parameters': {key: _length(value) for key, value in parameters.items()}}
    if realization == 'device_placeholder':
        record['device_status'] = dict(PLACEHOLDER_STATUS, missing=list(PLACEHOLDER_STATUS['missing']))
    return record


def development_design(architecture, technology, center_hz):
    """Analytical seeds on the development stack; not tuned or extracted values."""
    layers = {layer['layer_id']: layer for layer in technology['layers']}
    materials = technology['materials']
    wavelength = free_space_wavelength(center_hz)
    die_er = materials[layers['die_ild']['material_ref']]['relative_permittivity']
    die_line = microstrip_width_for_impedance(50.0, layers['die_ild']['thickness_m'], die_er)
    if architecture == 'monolithic_on_die':
        patch_er = die_er
    else:
        patch_er = materials[layers['pkg_core_2']['material_ref']]['relative_permittivity']
    seed = 'analytical_seed_not_tuned'
    masters, variables = {}, []

    def add(master, entries):
        masters[master['id']] = master
        variables.extend(entries)

    um, mm = 1e-6, 1e-3
    add(_master('master_array', 'finite_array_single_polarized', '4 x 4 aperture grid',
                {'dx': wavelength/2, 'dy': wavelength/2}),
        [_variable('master_array', 'dx', 0.5*mm, 6*mm, 'Column pitch (x)', 'mm', 'formulation_default',
                   initializer='free_space_half_wavelength_at_center'),
         _variable('master_array', 'dy', 0.5*mm, 6*mm, 'Row pitch (y)', 'mm', 'formulation_default',
                   initializer='free_space_half_wavelength_at_center')])
    add(_master('master_radiator', 'patch_radiator_seed', 'Rectangular patch radiator seed',
                {'patch_length': wavelength/(2*math.sqrt(patch_er)),
                 'patch_width': wavelength/2*math.sqrt(2/(patch_er + 1))}),
        [_variable('master_radiator', 'patch_length', 50*um, 5*mm, 'Patch length (y, resonant)', 'mm',
                   'formulation_default', override=True, initializer='half_wave_in_dielectric_' + seed),
         _variable('master_radiator', 'patch_width', 50*um, 5*mm, 'Patch width (x)', 'mm',
                   'formulation_default', override=True, initializer='patch_width_rule_' + seed)])
    if architecture == 'monolithic_on_die':
        add(_master('master_feed', 'edge_microstrip_feed', 'Edge microstrip feed (unmatched seed)',
                    {'line_width': die_line, 'feed_length': 150*um, 'port_offset': 50*um}),
            [_variable('master_feed', 'line_width', 1*um, 500*um, 'Feed line width', 'um',
                       'formulation_default', override=True,
                       initializer='hammerstad_50_ohm_quasi_static_' + seed),
             _variable('master_feed', 'feed_length', 20*um, 2*mm, 'Feed line length', 'um',
                       'formulation_default', override=True),
             _variable('master_feed', 'port_offset', 0.0, 2*mm, 'Port plane distance from patch edge',
                       'um', 'formulation_default', override=True)])
    else:
        add(_master('master_feed', 'probe_feed', 'Probe feed through package ground (unmatched seed)',
                    {'probe_size': 60*um, 'probe_pad_size': 200*um, 'antipad_size': 300*um,
                     'probe_offset': 250*um}),
            [_variable('master_feed', 'probe_size', 10*um, 500*um, 'Probe via size', 'um',
                       'formulation_default', override=True),
             _variable('master_feed', 'probe_pad_size', 20*um, 1*mm, 'Probe landing pad size', 'um',
                       'formulation_default', override=True),
             _variable('master_feed', 'antipad_size', 20*um, 2*mm, 'Ground antipad size', 'um',
                       'formulation_default'),
             _variable('master_feed', 'probe_offset', 0.0, 2*mm, 'Probe offset from patch centre (-y)',
                       'um', 'formulation_default')])
    add(_master('master_amplifier_placeholder', 'transistor_pa', 'Amplifier placeholder footprint',
                {'footprint_width': 300*um, 'footprint_height': 150*um}, 'device_placeholder'),
        [_variable('master_amplifier_placeholder', 'footprint_width', 20*um, 2*mm,
                   'Reserved footprint width', 'um', 'formulation_default', override=True),
         _variable('master_amplifier_placeholder', 'footprint_height', 20*um, 2*mm,
                   'Reserved footprint height', 'um', 'formulation_default', override=True)])
    add(_master('master_phase_cell_placeholder', 'switched_binary_phase', 'Phase-cell placeholder footprint',
                {'footprint_width': 200*um, 'footprint_height': 100*um}, 'device_placeholder'),
        [_variable('master_phase_cell_placeholder', 'footprint_width', 20*um, 2*mm,
                   'Reserved footprint width', 'um', 'formulation_default', override=True),
         _variable('master_phase_cell_placeholder', 'footprint_height', 20*um, 2*mm,
                   'Reserved footprint height', 'um', 'formulation_default', override=True)])
    add(_master('master_distribution', 'corporate_distribution_1_to_16', 'Corporate 1:16 H-tree',
                {'line_width': die_line, 'interstage_length': 50*um, 'leaf_clearance': 200*um,
                 'input_pad_size': 100*um, 'input_lead_length': 300*um}),
        [_variable('master_distribution', 'line_width', 1*um, 500*um, 'Tree line width', 'um',
                   'formulation_default', initializer='hammerstad_50_ohm_quasi_static_' + seed),
         _variable('master_distribution', 'interstage_length', 5*um, 1*mm,
                   'Phase cell to amplifier line length', 'um', 'formulation_default'),
         _variable('master_distribution', 'leaf_clearance', 10*um, 1*mm, 'Leaf line clearance', 'um',
                   'formulation_default'),
         _variable('master_distribution', 'input_pad_size', 20*um, 500*um, 'RF input pad size', 'um',
                   'formulation_default'),
         _variable('master_distribution', 'input_lead_length', 20*um, 2*mm, 'RF input lead length', 'um',
                   'formulation_default')])
    die = {'edge_margin': 500*um}
    die_variables = [_variable('master_die', 'edge_margin', 50*um, 3*mm, 'Die edge margin', 'um',
                               'formulation_default')]
    if architecture == 'single_die_aip':
        die.update(channel_pitch_x=1.2*mm, channel_pitch_y=1.2*mm, output_stub_length=150*um,
                   output_pad_size=100*um, pillar_size=60*um)
        die_variables += [
            _variable('master_die', 'channel_pitch_x', 0.3*mm, 6*mm, 'Die channel pitch (x)', 'mm',
                      'formulation_default'),
            _variable('master_die', 'channel_pitch_y', 0.3*mm, 6*mm, 'Die channel pitch (y)', 'mm',
                      'formulation_default'),
            _variable('master_die', 'output_stub_length', 20*um, 2*mm, 'Amplifier output stub length',
                      'um', 'formulation_default'),
            _variable('master_die', 'output_pad_size', 20*um, 500*um, 'Die output pad size', 'um',
                      'formulation_default'),
            _variable('master_die', 'pillar_size', 10*um, 500*um, 'Chip-package transition size', 'um',
                      'formulation_default')]
    add(_master('master_die', 'die_outline', 'Active die', die), die_variables)
    if architecture == 'single_die_aip':
        add(_master('master_package', 'package_outline', 'Antenna package',
                    {'edge_margin': 1*mm, 'landing_pad_size': 150*um}),
            [_variable('master_package', 'edge_margin', 50*um, 5*mm, 'Package edge margin', 'um',
                       'formulation_default'),
             _variable('master_package', 'landing_pad_size', 20*um, 1*mm, 'Transition landing pad size',
                       'um', 'formulation_default')])
    names = {'ant_': 'Radiator', 'feed_': 'Feed', 'pa_': 'Amplifier placeholder',
             'pc_': 'Phase-cell placeholder'}
    instances = []
    for index in range(CHANNEL_COUNT):
        for master_id, prefix in INSTANCE_PREFIX.items():
            instances.append({'id': prefix + CHANNEL_IDS[index], 'master_id': master_id,
                              'channel_id': CHANNEL_IDS[index],
                              'name': f'{names[prefix]} {CHANNEL_IDS[index]}', 'overrides': {}})
    return {'formulation_id': 'tx_array_4x4_binary', 'formulation_version': FORMULATION_VERSION,
            'architecture_kind': architecture, 'variables': variables, 'masters': masters,
            'instances': instances}


def variable_for(design, master_id, parameter):
    for variable in design['variables']:
        if variable['id'] == f'{master_id}.{parameter}':
            return variable
    raise RfDesignError('UNKNOWN_PARAMETER', f'{master_id} has no parameter {parameter!r}',
                        'parameter', related_ids=[master_id])


def instance_by_id(design, instance_id):
    for instance in design['instances']:
        if instance['id'] == instance_id:
            return instance
    raise RfDesignError('UNKNOWN_ENTITY', f'no instance {instance_id!r}', 'entity_id')


def check_value(variable, value, path):
    """Validate a wire Quantity against the variable; returns canonical Quantity."""
    canonical = validate_quantity(value, path, variable['quantity_kind'])
    if variable['kind'] == 'integer' and canonical['value'] != round(canonical['value']):
        raise RfDesignError('NONINTEGER_PARAMETER', 'this parameter requires an integer', path)
    if not variable['lower'] <= canonical['value'] <= variable['upper']:
        raise RfDesignError('OUT_OF_BOUNDS',
                            f'{variable["id"]} must lie in [{variable["lower"]}, {variable["upper"]}] '
                            f'{variable["canonical_unit_id"]} (inclusive)', path,
                            related_ids=[variable['id']])
    return canonical


def effective_parameters(design, master_id, instance_id=None):
    """Master parameters with the instance's explicit overrides applied (metres)."""
    values = {key: q['value'] for key, q in design['masters'][master_id]['parameters'].items()}
    if instance_id is not None:
        instance = instance_by_id(design, instance_id)
        if instance['master_id'] != master_id:
            raise RfDesignError('UNKNOWN_ENTITY', 'instance does not belong to this master', 'entity_id')
        values.update({key: q['value'] for key, q in instance['overrides'].items()})
    return values


def validate_design(design, architecture, path='design'):
    closed(design, path, ('formulation_id', 'formulation_version', 'architecture_kind', 'variables',
                          'masters', 'instances'))
    if design['architecture_kind'] != architecture:
        raise RfDesignError('ARCHITECTURE_MISMATCH', 'design formulation belongs to '
                            f'{design["architecture_kind"]}', path + '.architecture_kind')
    variables = {}
    for index, variable in enumerate(design['variables']):
        where = f'{path}.variables[{index}]'
        closed(variable, where, ('id', 'kind', 'dimension_id', 'quantity_kind', 'canonical_unit_id',
                                 'lower', 'upper', 'binding', 'scope', 'instance_override_allowed',
                                 'source', 'editable', 'display'), ('initializer',))
        if variable['id'] in variables:
            raise RfDesignError('DUPLICATE_ID', 'variable IDs are unique', where + '.id')
        if variable['scope'] not in PARAMETER_SCOPES:
            raise RfDesignError('UNKNOWN_ENUM', 'unknown parameter scope', where + '.scope')
        if not finite_number(variable['lower'], where) <= finite_number(variable['upper'], where):
            raise RfDesignError('OUT_OF_DOMAIN', 'bounds must be ordered', where)
        variables[variable['id']] = variable
    bound = set()
    for master_id, master in design['masters'].items():
        where = f'{path}.masters.{master_id}'
        closed(master, where, ('id', 'family_id', 'formulation_version', 'name', 'realization',
                               'parameters'), ('device_status', 'model_binding'))
        if identifier(master['id'], where + '.id') != master_id:
            raise RfDesignError('INVALID_IDENTIFIER', 'master key and id differ', where + '.id')
        if 'model_binding' in master:
            from .component_models import catalog
            kinds = {'master_amplifier_placeholder': 'amplifier', 'master_phase_cell_placeholder': 'phase_cell'}
            if master_id not in kinds:
                raise RfDesignError('UNSUPPORTED_COMPONENT_MODEL', 'this master has no native model catalog', where)
            model = catalog(kinds[master_id])
            expected = {k: model[k] for k in ('component_kind', 'model_variant', 'physical_qualified', 'fixed_conditions', 'note')}
            expected['geometry_scope'] = 'reserved footprint; process polygons are separate artifacts'
            if master['model_binding'] != expected:
                raise RfDesignError('UNSUPPORTED_COMPONENT_MODEL', 'model binding must match the declared compact-fixture catalog', where)
            for row in model['parameters']:
                variable = variables.get(master_id + '.' + row['parameter'], {})
                if (row['parameter'] not in master['parameters']
                        or variable.get('lower') != row['minimum'] or variable.get('upper') != row['maximum']
                        or variable.get('canonical_unit_id') != row['unit']
                        or variable.get('quantity_kind') != row['quantity_kind']
                        or variable.get('kind') != ('integer' if row['integer'] else 'continuous')):
                    raise RfDesignError('UNSUPPORTED_COMPONENT_MODEL', 'model parameters and bounds must retain the catalog contract', where)
        if master['realization'] == 'device_placeholder' and (
                master.get('device_status', {}).get('is_actual_device') is not False):
            raise RfDesignError('PLACEHOLDER_MISLABELLED', 'a placeholder must state that it is not '
                                'an actual device', where + '.device_status')
        for parameter, value in master['parameters'].items():
            key = f'{master_id}.{parameter}'
            if key not in variables:
                raise RfDesignError('UNBOUND_PARAMETER', 'parameter has no variable definition',
                                    f'{where}.parameters.{parameter}')
            check_value(variables[key], value, f'{where}.parameters.{parameter}')
            bound.add(key)
    unbound = sorted(set(variables) - bound)
    if unbound:
        raise RfDesignError('UNBOUND_PARAMETER', 'variables without a master value: ' + ', '.join(unbound),
                            path + '.variables')
    expected = [prefix + channel for channel in CHANNEL_IDS for prefix in INSTANCE_PREFIX.values()]
    if [instance.get('id') for instance in design['instances']] != expected:
        raise RfDesignError('CHANNEL_MAP_INVALID', 'instances are the sixteen channels in stable order',
                            path + '.instances')
    for index, instance in enumerate(design['instances']):
        where = f'{path}.instances[{index}]'
        closed(instance, where, ('id', 'master_id', 'channel_id', 'name', 'overrides'))
        prefix = INSTANCE_PREFIX.get(instance['master_id'])
        if prefix is None or instance['id'] != prefix + str(instance['channel_id']) or \
                instance['channel_id'] not in CHANNEL_IDS:
            raise RfDesignError('CHANNEL_MAP_INVALID', 'instance, master and channel disagree', where)
        if not isinstance(instance['name'], str) or not instance['name'].strip():
            raise RfDesignError('INVALID_TYPE', 'name is a non-empty string', where + '.name')
        for parameter, value in instance['overrides'].items():
            key = f'{instance["master_id"]}.{parameter}'
            if key not in variables:
                raise RfDesignError('UNKNOWN_PARAMETER', 'override names an unknown parameter',
                                    f'{where}.overrides.{parameter}')
            if not variables[key]['instance_override_allowed']:
                raise RfDesignError('INSTANCE_OVERRIDE_NOT_ALLOWED', f'{key} is a shared design parameter',
                                    f'{where}.overrides.{parameter}')
            check_value(variables[key], value, f'{where}.overrides.{parameter}')
    return design
