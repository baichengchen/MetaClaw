"""Pure region-based numerical mesh seed for the unchanged conditional S1 model.

Only local length operations and their explicit policy receipt are changed.
This module creates no geometry, imports no solver and admits no native run.
Initial volume lengths do not establish conductor-loss or field convergence.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import math

POLICY_ID = 'conditional_regions_0p8_5_25_source0p1_cap0p025_v1'
SCHEMA = 'metaclaw.rfic60-conditional-region-mesh/1'
MEMBER = 's1-transparent-halo0p5-depth1-v1'
ROUTING_MEMBER = 'routing-distributed-access-transparent-halo0p5-depth1-v2'
ROUTING_POLICY_ID = 'routing_v2_regions_0p8_5_25_source0p1_cap0p025_v1'
FREQUENCY_HZ = 60e9
AIR_LENGTH_UM = 299792458 / FREQUENCY_HZ * 1e6 / 10
METAL_SIGMA = frozenset((21640000., 27800000., 23190000., 1660000.,
                         2191000., 3143000., 30300000., 58000000.))


def _require(value, message):
    if not value:
        raise ValueError(message)


def _number(value, label, *, positive=False):
    _require(type(value) in (int, float) and math.isfinite(value)
             and (value > 0 if positive else value >= 0), 'Finite real ' + label + ' required')
    return float(value)


def _index(rows, key, label):
    _require(isinstance(rows, list) and rows and all(isinstance(row, dict) for row in rows), label + ' roster required')
    names = [row.get(key) for row in rows]
    _require(all(isinstance(name, str) and name for name in names)
             and len(set(names)) == len(names), 'Distinct ' + label + ' identities required')
    return dict(zip(names, rows))


def _physics(material):
    em = material['domains']['em']
    values = []
    for key in ('relative_permittivity', 'relative_permeability', 'conductivity', 'loss_tangent'):
        quantity = em[key]
        _require(quantity.get('kind') == 'constant', 'Original constant material coefficients required')
        if key == 'conductivity':
            _require(quantity.get('unit') == 'S/m', 'Original conductivity units required')
        values.append(_number(quantity.get('value'), key, positive=key.startswith('relative_')))
    return tuple(values)


def _region(role, physics):
    eps, mu, sigma, tangent = physics
    _require(mu == 1. and tangent == 0., 'This policy requires unchanged conditional permeability/loss model')
    if role == 'conductor' and eps == 1. and sigma in METAL_SIGMA:
        return 'finite_conductor', .8
    if role == 'background' and eps == 11.9 and sigma in (2., 5.):
        return 'semiconductor', 25.
    if role == 'background' and eps in (4.1, 6.6) and sigma == 0.:
        return 'dielectric', 5.
    if role in ('background', 'domain') and eps == 1. and sigma == 0.:
        return ('air_domain' if role == 'domain' else 'air'), AIR_LENGTH_UM
    raise ValueError('Unknown conditional material/region; no inferred mesh default')


def _operation(identifier, target, length, inside):
    return dict(id=identifier, target=target, inside_selection=inside,
                max_cell_size=dict(value=length, unit='um'), maximum_elements=None)


def derive_region_policy(simir, *, policy_id=POLICY_ID, routing_binding=None):
    """Return deterministic operations and a compact receipt; never mutate inputs.

    Material classification is closed to the original conditional coefficients.
    Body counts are derived from the complete finite-volume policy, rather than
    using a fixture-specific mesh result or merging same-material fragments.
    """
    _require(policy_id in (POLICY_ID, ROUTING_POLICY_ID), 'Explicit supported numerical mesh policy required')
    routing = policy_id == ROUTING_POLICY_ID
    member = ROUTING_MEMBER if routing else MEMBER
    if routing:
        _require(isinstance(routing_binding, dict) and set(routing_binding) == {'scene', 'descriptor', 'pdk_root'}
                 and isinstance(routing_binding['pdk_root'], str) and routing_binding['pdk_root'],
                 'Explicit canonical routing-v2 source and PDK binding required')
        from .routing_interface60 import validate_routing_interface
        _require(routing_binding['descriptor'].get('member') == ROUTING_MEMBER,
                 'Only the closed routing-v2 mesh member is supported')
        validate_routing_interface(routing_binding['descriptor'], routing_binding['scene'],
                                   pdk_root=routing_binding['pdk_root'])
    else:
        _require(routing_binding is None, 'Original S1 mesh policy does not accept routing bindings')
    _require(simir.get('units', {}).get('length') == 'um', 'Original micrometre model required')
    meta = simir['metadata']['rfic60_conditional']
    _require(meta.get('member') == member and meta.get('purpose') == 'conditional_diagnostic'
             and meta.get('physical_qualification') is False and meta.get('production_admission') is False
             and meta.get('finite_volume_conductors') is True and meta.get('surface_impedance_substitution') is False,
             'Unqualified original conditional finite-volume model required')
    if routing:
        _require(meta.get('source_candidate_id') == routing_binding['scene']['candidate_id']
                 and meta.get('original_source_incidence') == routing_binding['descriptor']['source_incidence'],
                 'Routing mesh geometry and original source binding differ')
    source = simir['metadata']['rfic60']
    finite = source['finite_volume_material_policy']
    _require(finite.get('schema') == 'metaclaw.rfic60-finite-volume-material-policy/1'
             and finite.get('solve_inside') is True and 'background_union' not in source,
             'Original separate solve-inside finite volumes required')
    nodes = _index(simir['nodes'], 'id', 'node')
    materials = _index(simir['materials'], 'id', 'material')
    bodies = _index(finite['objects'], 'node_id', 'finite-volume body')
    _require(len(bodies) <= (8193 if routing else 4097) and len(simir['studies']) == 1,
             'Bounded single-study body roster required')
    study = simir['studies'][0]
    _require(study.get('frequency') == {'value': FREQUENCY_HZ, 'unit': 'Hz'}, 'Explicit original60GHz adaptive frequency required')
    _require(isinstance(study.get('mesh'), dict) and isinstance(study['mesh'].get('local_refinements'), list),
             'Original explicit mesh settings required')
    operations, regions = [], Counter()
    for identity, binding in bodies.items():
        node = nodes[identity]
        _require(node['geometry']['kind'] == 'box', 'Original separate box volume required')
        size = node['geometry']['parameters']['size']
        _require(isinstance(size, list) and len(size) == 3, 'Original three-dimensional volume required')
        for length in size:
            _number(length, 'box length', positive=True)
        slots = node.get('material_slots')
        _require(isinstance(slots, list) and len(slots) == 1 and slots[0].get('slot') == 'body',
                 'One original body material assignment required')
        region, length = _region(binding['role'], _physics(materials[slots[0]['material_id']]))
        if binding['role'] == 'domain':
            _require(identity == 'physical_domain', 'Original enclosing domain identity required')
        regions[region] += 1
        operations.append(_operation('mesh_' + identity, identity, length, True))
    _require(regions['air_domain'] == 1 and 'physical_domain' in bodies, 'Exactly one original vacuum domain required')
    _require({identity for identity, node in nodes.items() if node['geometry']['kind'] == 'box'} == set(bodies),
             'Every original box must retain one volume mesh assignment')
    excitations = _index(simir['excitations'], 'id', 'source')
    caps = _index(meta['cap_manifest'], 'contact_id', 'cap')
    _require(len(excitations) == 16 and len(caps) == 26, 'Complete16 source and26 cap sheets required')
    boundaries = _index(simir['boundaries'], 'id', 'boundary')
    for source in excitations.values():
        target = source['target_node']
        _require(source.get('kind') == 'lumped_port' and nodes[target]['geometry']['kind'] == 'plane',
                 'Original signed lumped source sheet required')
        operations.append(_operation('mesh_source_' + target, target, .1, False))
    for cap in caps.values():
        target = cap['node_id']; boundary = boundaries[cap['boundary_id']]
        _require(nodes[target]['geometry']['kind'] == 'plane' and boundary.get('kind') == 'pec'
                 and boundary.get('target') == target and cap.get('grounded') is False
                 and cap.get('voltage_fixed') is False and cap.get('added_material') is False,
                 'Original finite floating PEC cap sheet required')
        operations.append(_operation('mesh_cap_' + target, target, .025, False))
    _require(len({row['target'] for row in operations}) == len(operations), 'Distinct volume/source/cap targets required')
    _require(len({row['id'] for row in operations}) == len(operations), 'Distinct mesh operation identities required')
    receipt = dict(schema=SCHEMA, policy_id=policy_id, source_member=member,
                   frequency_hz=FREQUENCY_HZ, volume_region_counts=dict(regions),
                   volume_operations=len(bodies), source_surface_operations=16, cap_surface_operations=26,
                   volume_lengths_um=dict(finite_conductor=.8, dielectric=5., semiconductor=25.,
                                          air=AIR_LENGTH_UM, air_domain=AIR_LENGTH_UM),
                   source_surface_length_um=.1, cap_surface_length_um=.025,
                   air_rule='vacuum_wavelength_at60GHz/10', maximum_elements=None,
                   geometry_changed=False, materials_changed=False, surface_impedance_substitution=False,
                   finite_volume_solve_inside=True, native_mesh_generated=False, physical_qualification=False)
    return dict(local_refinements=operations, receipt=receipt)


def apply_region_policy(simir, *, policy_id=POLICY_ID, routing_binding=None):
    """Copy the input, replace only local lengths, and retain the policy receipt."""
    derived = derive_region_policy(simir, policy_id=policy_id, routing_binding=routing_binding)
    result = deepcopy(simir)
    result['studies'][0]['mesh']['local_refinements'] = derived['local_refinements']
    result['metadata']['rfic60_conditional']['numerical_mesh_policy'] = derived['receipt']
    return result
