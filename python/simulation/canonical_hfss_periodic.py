"""Canonical geometry/materials and selected periodic faces to HFSS SimIR.

This is a shared, no-launch projector. Geometry family names and demo IDs do
not participate in admission. AEDT-specific options are explicit and retained;
they are not added to, or substituted for, the canonical physical model.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Mapping

from . import canonical_hfss_projection as core

OPTIONS_SCHEMA = 'metaclaw.hfss-periodic-options/1'
PROJECTION_SCHEMA = 'metaclaw.canonical-hfss-periodic-projection/1'
OPTION_KEYS = {'schema', 'adaptive_study_id', 'sweep_study_id', 'setup_name',
               'sweep_name', 'renormalize', 'reference_planes_z_mm', 'numerics'}
NUMERIC_KEYS = {'max_delta_s', 'minimum_passes', 'minimum_converged_passes',
                'maximum_passes', 'percent_refinement', 'basis_order'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), 'Finite numeric literal required')
    return float(value)


def _selection(model, selection_id, by_selection):
    item = by_selection.get(str(selection_id).casefold())
    require(item is not None, 'Canonical face selection is absent')
    selector = item.get('selector', {})
    require(item.get('version') == '1.0' and item.get('scope') == 'geometry'
            and item.get('entityKind') == 'face' and item.get('entityDimension') == 2
            and item.get('expectedCardinality') == 1
            and len(item.get('ownerGeometryIds', [])) == 1
            and selector.get('kind') == 'axis_extremum'
            and selector.get('axis') in {'x', 'y', 'z'}
            and selector.get('extremum') in {'minimum', 'maximum'}
            and selector.get('coordinateFrame') == 'project',
            'Periodic projection requires one geometry-owned axis-extremum face')
    require('topologyFingerprint' not in item, 'Precomputed topology fingerprints are not evaluated by this projector')
    return item, selector


def project_periodic_canonical(model: Mapping[str, Any], options: Mapping[str, Any]):
    """Lower a supported canonical periodic two-port model without native calls.

    Admission is geometry-independent: finite scalar materials, existing box /
    cylinder / sphere / rectangular-sheet CSG, one axis-aligned vacuum domain,
    opposite Z Floquet faces, zero-phase X/Y periodic pairs, and explicit single
    adaptive plus linear sweep studies. Arbitrary canonical features reject.
    """
    core.validate_canonical_v1(model, capability_checks=False)
    require(isinstance(options, Mapping) and set(options) == OPTION_KEYS
            and options['schema'] == OPTIONS_SCHEMA, 'Closed versioned HFSS periodic options required')
    require(type(options['renormalize']) is bool, 'Explicit renormalize boolean required')
    require(options['renormalize'] is False, 'This periodic exporter currently admits unrenormalized modal ports only')
    require(isinstance(options['numerics'], Mapping) and set(options['numerics']) == NUMERIC_KEYS,
            'Complete explicit adaptive numerical options required')
    for key in ('setup_name', 'sweep_name'):
        require(isinstance(options[key], str) and core._ID_PATTERN.fullmatch(options[key]),
                'Setup/sweep name must be a bounded native identifier')
    m = core._canonicalize_validated(model)
    require(not m['monitors'], 'Periodic project exporter does not omit field monitors')
    require(len(m['studies']) == 2, 'Exactly one adaptive and one sweep canonical study required')
    studies = {row['id'].casefold(): row for row in m['studies']}
    adaptive = studies.get(str(options['adaptive_study_id']).casefold())
    sweep = studies.get(str(options['sweep_study_id']).casefold())
    require(adaptive is not None and sweep is not None and adaptive is not sweep,
            'Options must bind distinct canonical adaptive and sweep studies')
    for study in (adaptive, sweep):
        require(study['kind'] == 'frequency_domain_em' and study.get('outputs') == ['s_parameters']
                and not study.get('monitorIds'), 'Only requested frequency-domain S-parameter studies are admitted')
        require(not study.get('duration'), 'A time-domain duration cannot be discarded')
        mesh = study.get('mesh', {})
        require(set(mesh) <= {'maxElementSize', 'adaptivePasses', 'convergenceDelta'},
                'Unsupported canonical mesh property')
    require(set(adaptive['geometryIds']) == set(sweep['geometryIds'])
            and set(adaptive['excitationIds']) == set(sweep['excitationIds'])
            and set(adaptive['boundaryIds']) == set(sweep['boundaryIds']),
            'Adaptive and sweep studies must describe the same physical scene')
    require(adaptive['frequencies']['kind'] == 'single' and adaptive['frequencies']['unit'] == 'GHz',
            'Adaptive study must declare one GHz frequency')
    fs = sweep['frequencies']
    require(fs['kind'] == 'linear' and fs['unit'] == 'GHz' and 2 <= fs['points'] <= 10001,
            'Sweep study must declare a bounded linear GHz sampling')
    f = core._value(m, adaptive['frequencies']['value'])
    start, stop = core._value(m, fs['start']), core._value(m, fs['stop'])
    require(0 < start <= f <= stop, 'Adaptive frequency must lie within the requested sweep')
    require(len(m['excitations']) == 2 and len(m['boundaries']) == 2,
            'Two Floquet ports and two periodic boundary pairs are required')
    require(set(adaptive['excitationIds']) == {x['id'] for x in m['excitations']}
            and set(adaptive['boundaryIds']) == {x['id'] for x in m['boundaries']},
            'No source or boundary may be silently omitted')
    by_selection = {s['id'].casefold(): s for s in m.get('selections', [])}
    selected = []
    ports = []
    for source in m['excitations']:
        require(source['kind'] == 'floquet_port' and source.get('modes') == ['TE', 'TM']
                and 'sheetGeometryId' not in source and source.get('apertureSelectionId'),
                'Supported Floquet ports require explicit selected faces and fundamental TE/TM modes')
        require('drivePower' not in source and 'phase' not in source,
                'Explicit multimode source powers/phases are not implemented')
        require(source['referenceImpedance']['unit'] == 'ohm'
                and core._value(m, source['referenceImpedance']['value']) == 50,
                'Only the explicit 50-ohm reference convention is supported')
        selection, selector = _selection(m, source['apertureSelectionId'], by_selection)
        require(selector['axis'] == 'z', 'Floquet aperture must be a Z extremum')
        top = selector['extremum'] == 'maximum'
        require(source['propagationDirection'] == ([0, 0, -1] if top else [0, 0, 1]),
                'Floquet propagation must point into the selected domain face')
        selected.append(selection)
        ports.append((source, 'top' if top else 'bottom'))
    require({location for _, location in ports} == {'top', 'bottom'}, 'Opposite top/bottom Floquet faces required')
    axes = set()
    for boundary in m['boundaries']:
        require(boundary['kind'] == 'periodic' and boundary.get('primarySelectionId')
                and boundary.get('secondarySelectionId') and 'primaryGeometryId' not in boundary,
                'Periodic boundaries require explicit face selections')
        primary, a = _selection(m, boundary['primarySelectionId'], by_selection)
        secondary, b = _selection(m, boundary['secondarySelectionId'], by_selection)
        require(a['axis'] == b['axis'] and a['axis'] in {'x', 'y'}
                and a['extremum'] == 'minimum' and b['extremum'] == 'maximum',
                'Periodic pairs must bind minimum-to-maximum X/Y faces')
        require(core._value(m, boundary['phaseShift']['value']) == 0,
                'Nonzero periodic phase cannot be silently normalized')
        axes.add(a['axis']); selected.extend([primary, secondary])
    require(axes == {'x', 'y'} and len({x['id'] for x in selected}) == 6,
            'Six distinct opposing domain faces required')
    require({x['id'] for x in selected} == {x['id'] for x in m.get('selections', [])},
            'Unused canonical topology selections are not omitted')
    owners = {x['ownerGeometryIds'][0].casefold() for x in selected}
    require(len(owners) == 1, 'Ports and periodic faces must own the same declared domain')
    by_geometry = {g['id'].casefold(): g for g in m['geometry']}
    domain = by_geometry[next(iter(owners))]
    require(domain['kind'] == 'primitive' and domain['definition']['primitive'] == 'box'
            and all(t['kind'] == 'translate' for t in domain.get('transforms', [])),
            'Explicit computational domain must be an axis-aligned translated box')
    require(domain['id'] in adaptive['geometryIds'], 'Declared domain must be study-visible')
    for node in m['geometry']:
        if node['kind'] == 'primitive':
            require(node['definition']['primitive'] in {'box', 'sphere', 'cylinder', 'sheet'},
                    'Unsupported canonical primitive in periodic adapter')
        else:
            require(not node.get('keepOperands'), 'Preserving boolean tools is not supported')
        for transform in node.get('transforms', []):
            require(transform['kind'] in {'translate', 'scale', 'rotate_axis_angle', 'rotate_euler'},
                    'Unsupported transform')
            if transform['kind'] == 'rotate_euler':
                require(transform['convention'] == 'extrinsic_xyz', 'Only extrinsic XYZ Euler transforms supported')
            if transform['kind'] in {'scale', 'rotate_axis_angle', 'rotate_euler'}:
                require(core._vector(m, transform['pivot']) == [0, 0, 0], 'Nonzero transform pivots unsupported')
    materials = {x['id']: x for x in m['materials']}
    for material in m['materials']:
        require(material['kind'] in {'vacuum', 'dielectric', 'conductor'} and 'density' not in material,
                'Unsupported material law in periodic adapter')
        for key, prop in material.get('electromagnetic', {}).items():
            if key == 'frequencyValidity':
                continue
            require(key in {'relativePermittivity', 'relativePermeability', 'conductivity', 'electricLossTangent'}
                    and prop.get('representation') == 'scalar', 'Only constant scalar isotropic EM material laws supported')
    dm = materials[domain['materialId']]
    em = dm.get('electromagnetic', {})
    for key, default in [('relativePermittivity', 1), ('relativePermeability', 1),
                         ('conductivity', 0), ('electricLossTangent', 0)]:
        require(core._value(m, em[key]['value']) == default if key in em else dm['kind'] == 'vacuum',
                'Computational domain must explicitly preserve vacuum constitutive values')
    roots = list(adaptive['geometryIds'])
    nodes, relations = core._composition_plan(m, roots)
    frames = core._emit_frames(m, nodes)
    parameters = core._simir_parameters(m)
    frame_map = {x['id']: x for x in frames}
    domain_node = next(x for x in nodes if x['id'] == domain['id'])
    bounds = core._node_bounds_from_projected(domain_node, frame_map, parameters)
    refs = options['reference_planes_z_mm']
    require(isinstance(refs, Mapping) and set(refs) == {s['id'] for s, _ in ports},
            'Explicit deembedding reference plane for every Floquet port required')
    excitations = []
    for source, side in ports:
        z = bounds[1 if side == 'top' else 0][2]
        reference = number(refs[source['id']])
        require(bounds[0][2] <= reference <= bounds[1][2], 'Reference plane outside declared domain')
        distance = z-reference if side == 'top' else reference-z
        excitations.append({'id': source['id'], 'kind': 'floquet_port', 'frame': 'world',
            'frequency': {'value': f, 'unit': 'GHz'}, 'polarization': 'TE',
            'canonical_reference_impedance': {'value': 50, 'unit': 'ohm', 'native_applied': False},
            'waveform': {'location': side, 'modes': 2, 'renormalize': options['renormalize'],
                         'port_offset': {'value': 0, 'unit': 'mm'},
                         'deembed_distance': {'value': distance, 'unit': 'mm'}}})
    numerics = copy.deepcopy(options['numerics'])
    mesh = adaptive.get('mesh', {})
    if 'adaptivePasses' in mesh:
        require(mesh['adaptivePasses'] == numerics['maximum_passes'], 'Canonical adaptive pass count conflicts with HFSS options')
    if 'convergenceDelta' in mesh:
        require(mesh['convergenceDelta'] == numerics['max_delta_s'], 'Canonical convergence delta conflicts with HFSS options')
    local = []
    if 'maxElementSize' in mesh:
        local = [{'id': 'mesh_'+root, 'target': root,
                  'max_cell_size': {'value': core._simir_scalar(m, mesh['maxElementSize']['value']), 'unit': 'mm'}}
                 for root in roots]
    simir = {'schema': {'name': core.SIMIR_SCHEMA_NAME, 'version': core.SIMIR_SCHEMA_VERSION},
        'metadata': {'id': m['id'], 'created_at': core.DETERMINISTIC_CREATED_AT,
            'intent': {'task_type': 'custom', 'summary': 'Canonical periodic project construction',
                       'audience': 'engineer', 'metrics': ['s_parameters']},
            'source_refs': [{'id': 'source_canonical_projection', 'kind': 'generated', 'label': 'Canonical periodic projection'}],
            'canonical_periodic_projection': {'schema': PROJECTION_SCHEMA,
                'canonical_study_ids': [adaptive['id'], sweep['id']],
                'selection_ids': [x['id'] for x in selected], 'adapter_options': copy.deepcopy(dict(options)),
                'launch_authorized': False}},
        'units': {'length': 'mm', 'frequency': 'GHz', 'angle': 'deg', 'time': 'ns', 'temperature': 'K'},
        'parameters': parameters, 'frames': frames, 'materials': [core._material_to_simir(m, x) for x in m['materials']],
        'nodes': nodes, 'relations': relations, 'sensors': [], 'excitations': excitations,
        'boundaries': [{'id': 'PeriodicXY', 'kind': 'periodic', 'target': 'domain',
            'properties': {'axes': ['x', 'y'], 'reverse_v': False, 'phase_delay': 'UseScanAngle',
                           'phase_delay_param1': '0deg', 'phase_delay_param2': '0deg'}}],
        'studies': [{'id': options['setup_name'], 'kind': 'fem_frequency_domain', 'target_nodes': roots,
            'frequency': {'value': f, 'unit': 'GHz'}, 'mesh': {'resolution': 'adaptive', **({'local_refinements': local} if local else {})},
            'solver_hints': {'hfss_solution_type': 'Modal', 'hfss_domain_node': domain['id'],
                             'evidence_policy': {**numerics, 'current_adapter_applies_setup_policy': True}},
            'sweeps': [{'name': options['sweep_name'], 'start': {'value': start, 'unit': 'GHz'},
                        'stop': {'value': stop, 'unit': 'GHz'}, 'points': fs['points'], 'sweep_type': 'Discrete',
                        'save_fields': False, 'save_rad_fields': False}],
            'outputs': [{'kind': 's_parameters', 'target': 'full_network', 'format': 'touchstone',
                         'properties': {'sweep': options['sweep_name']}}]}],
        'adapter_policy': {'preferred_targets': ['hfss'], 'accuracy_mode': 'engineering',
                           'require_loss_report': True, 'allow_surrogates': False}}
    from .adapters.hfss_adapter import HfssPyaedtAdapter
    assessment = HfssPyaedtAdapter().assess(simir)
    require(assessment.compatible, 'HFSS adapter refused canonical periodic projection: '+str(assessment.to_dict()))
    return {'schema': PROJECTION_SCHEMA, 'canonical': copy.deepcopy(dict(model)), 'adapter_options': copy.deepcopy(dict(options)),
            'simir': simir, 'assessment': assessment.to_dict(), 'native_launches': 0, 'analyze_calls': 0,
            'limitations': ['Fundamental TE/TM roster only; higher-order and global X/Y modal phase binding are unqualified.',
                            'Canonical50ohm reference is retained as inactive renormalization metadata; native Floquet uses unrenormalized Zpi modal impedance, not50ohm normalization.',
                            'Floquet source weights retain AEDT defaults; no explicit multimode drive was requested.',
                            'Project preparation and structural compatibility do not establish RF validity.']}

