"""Source-owned RFIC array patch-element preview and explicit unsolved export.

The existing RFdesign project/generator remains the authority. No model,
Desktop, mesh generator or numerical solver is called by preview/recompilation.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

from metaclaw_core.rfdesign import create_project, validate_project
from simulation import canonical_project_pipeline as shared
from simulation.adapters.hfss_adapter import HfssPyaedtAdapter, _safe_name
from simulation.adapters.hfss_construction.quantities import source_values_equal
from simulation.simir.models import material_from_em_properties
from simulation.simir.validate import validate_simir

from .geometry_sensitivity import patch_length_proposal
from .preparation import lower_aperture

TOOL = 'array_patch.create_design'
SOURCE_SCHEMA = 'metahz.rfdesign-project/v1'
MAX_REQUEST_BYTES = 64 * 1024
MAX_PACKAGE_BYTES = 2 * 1024 * 1024
CREATED_AT = '2026-11-03T00:00:00.000+00:00'  # Source-profile identity, not an execution time.
DEFAULTS = {'patch_length_delta_percent': 0}
MARKER = {'schema': 'metaclaw.hfss-project-file-only/1',
          'scope': 'rfic_array_patch_element_setup_only', 'solve_authorized': False}
ENVIRONMENT = {'id': 'array_patch_air', 'native_material': 'air', 'eps_r_real': 1,
               'mu_r': 1, 'conductivity_s_m': 0, 'additional_loss_tangent': 0,
               'source': 'Explicit unsolved export-profile air assumption'}
OPTIONS = {'schema': 'metaclaw.array-patch-project-options/1', 'setup_name': 'array_aperture',
           'frequency_ghz': 60, 'channel_index': 0, 'scope': MARKER['scope'],
           'environment': ENVIRONMENT,
           'undeclared_material_defaults': {'eps_r_real': 1, 'mu_r': 1,
                                            'conductivity_s_m': 0, 'additional_loss_tangent': 0}}
LIMITATIONS = [
    'One RFIC array patch element (channel00) on the original shared finite die/return; explicitly a reduced pilot, not a sixteen-element array result.',
    'The canonical educational development stack is not a foundry PDK, physical transmitter, matched antenna or fabrication-qualified design.',
    'The optional length change is a bounded canonical geometry proposal with compensated feed/offset and fixed reference plane; it is not an RF optimization or demonstrated improvement.',
    'Upstream amplifier/phase/distribution objects and the other fifteen radiators are omitted from this passive EM partition; all omitted source IDs are retained.',
    'The three physical materials retain their declared finite conductivity/loss. Generic HFSS conductor treatment remains separate from a finite-volume interior-field claim.',
    'Surrounding air is an explicit fresh export-profile assumption and is not claimed as an original process material or as equivalent to historical full-array native settings.',
    'Thin-geometry mesh recommendations remain visible; no mesh generation, Analyze, numerical S-parameter or field export is requested.',
    'Historical full sixteen-port 60GHz results are unconverged and remain attached to their original revision/geometry; they are not results of this reduced/new element export.',
    'Native save, fresh reopen and source/geometry/material/port/setup verification are required independently; preview is source evidence only.',
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _bounded(value):
    require(len(json.dumps(value, allow_nan=False, separators=(',', ':')).encode('utf-8')) <= MAX_PACKAGE_BYTES,
            'Array patch package exceeds2MiB')
    return value


def _parameters(value):
    require(isinstance(value, dict) and set(value) == set(DEFAULTS), 'Exactly one closed array patch parameter required')
    delta = value['patch_length_delta_percent']
    require(type(delta) in (int, float) and math.isfinite(delta) and -1 <= delta <= 1,
            'patch_length_delta_percent must be finite and within[-1,1]')
    return dict(value)


def _node_bounds(simir, node):
    frames = {frame['id']: frame for frame in simir['frames']}
    transform = frames[node['frame']]['transform']
    require(frames[node['frame']]['parent'] == 'world' and transform['scale'] == [1, 1, 1]
            and transform['rotation'] == {'kind': 'euler_xyz', 'value': [0, 0, 0]},
            'Array lowering must retain its literal world-aligned shape frames')
    center = transform['translation']
    geometry = node['geometry']
    size = geometry['parameters']['size']
    if geometry['kind'] == 'plane':
        require(geometry['parameters']['orientation'] == 'ZX', 'Exact source ZX port sheet required')
        size = [size[1], 0, size[0]]
    else:
        require(geometry['kind'] == 'box', 'Exact source box required')
    return [center[k] - size[k] / 2 for k in range(3)] + [center[k] + size[k] / 2 for k in range(3)]


def _facts(project, source, parameters):
    simir = source['simir']
    roles = {'shape.die.substrate': 'substrate', 'shape.die.ground': 'ground',
             'shape.die.ild': 'ild', 'shape.ant_ch_00.patch': 'patch',
             'shape.feed_ch_00.trace_antenna_side': 'feed'}
    solids, sheet = [], None
    for node in simir['nodes']:
        bounds = _node_bounds(simir, node)
        row = {'name': _safe_name(node['label']), 'node_id': node['id'],
               'source_shape_id': node['label'], 'bounds_mm': bounds}
        if node['geometry']['kind'] == 'plane':
            require(sheet is None, 'Exactly one port sheet required')
            sheet = row
        else:
            row.update(role=roles[node['label']], material=node['material_slots'][0]['material_id'],
                       volume_mm3=math.prod(bounds[k + 3] - bounds[k] for k in range(3)))
            solids.append(row)
    require(len(solids) == 5 and sheet is not None, 'Five source solids and one source sheet required')
    b = sheet['bounds_mm']
    port = simir['excitations'][0]
    names = {node['id']: _safe_name(node['label']) for node in simir['nodes']}
    reference = source['port_bindings'][0]['physical_port']
    port_facts = {'name': port['id'], 'kind': 'lumped_face', 'sheet_name': sheet['name'],
                  'node_id': sheet['node_id'], 'source_shape_id': sheet['source_shape_id'], 'orientation': 'ZX',
                  'vertices_mm': [[b[0], b[1], b[2]], [b[3], b[1], b[2]],
                                  [b[3], b[1], b[5]], [b[0], b[1], b[5]]],
                  'integration_line_mm': [deepcopy(port['waveform']['integration_line'][key]) for key in ('start', 'end')],
                  'signal': names[port['waveform']['signal_node']], 'reference': names[port['waveform']['reference_node']],
                  'reference_impedance_ohm': port['waveform']['impedance']['value'],
                  'renormalize': port['waveform']['renormalize'], 'deembed': port['waveform']['deembed'],
                  'reference_plane': {'id': reference['reference_plane_id'],
                                      'origin_mm': [x * 1000 for x in reference['reference_plane']['origin_m']],
                                      'normal': deepcopy(reference['reference_plane']['normal'])}}
    bounds = [min(row['bounds_mm'][k] for row in solids) for k in range(3)] + [max(row['bounds_mm'][k + 3] for row in solids) for k in range(3)]
    padding = simir['boundaries'][0]['properties']['padding']['value']
    materials = []
    for material in simir['materials']:
        em = material['domains']['em']
        def prop(name, default):
            return em[name]['value'] if name in em else default
        materials.append({'id': material['id'], 'eps_r_real': prop('relative_permittivity', 1),
                          'mu_r': prop('relative_permeability', 1), 'conductivity_s_m': prop('conductivity', 0),
                          'additional_loss_tangent': prop('loss_tangent', 0), 'source': 'Canonical educational development stack',
                          'roles': [row['role'] for row in solids if row['material'] == material['id']]})
    return {'geometry': {'kind': 'rfic_array_patch', 'units': 'mm', 'bounds_mm': bounds, 'solids': solids,
                         'port': port_facts, 'radiation_region': {'padding_mm': padding, 'material': 'air',
                             'required_bounds_mm': [bounds[k] - padding for k in range(3)] + [bounds[k + 3] + padding for k in range(3)]}},
            'materials': materials, 'environment': deepcopy(ENVIRONMENT), 'parameters': deepcopy(parameters),
            'source': {'schema': project['schema'], 'project_id': project['project_id'], 'design_id': project['design_id'],
                       'revision_id': project['revision']['design_revision_id'], 'base_revision_id': 'rev_0001',
                       'technology_id': project['technology']['technology_id'], 'channel_index': 0,
                       'scope': 'single_array_element_reduced_pilot', 'reduced_pilot': True, 'full_array_channel_count': 16,
                       'reference_planes_unchanged': True, 'included_shape_ids': deepcopy(source['included_shape_ids']),
                       'omitted_shape_ids': deepcopy(source['omitted_shape_ids'])},
            'study': {'solution_type': 'DrivenModal', 'adaptive_frequency_ghz': 60, 'boundary': 'radiation',
                      'port_type': 'single_lumped_port', 'sweep_kind': 'none', 'max_delta_s': .01},
            'setup_state': 'unsolved_setup_only', 'requested_modes_per_port': 1}


def preview_tool(request):
    require(isinstance(request, dict) and set(request) == {'tool', 'parameters'} and request['tool'] == TOOL,
            'Exactly one registered array patch tool and parameters required')
    parameters = _parameters(request['parameters'])
    base = create_project()
    require(base['schema'] == SOURCE_SCHEMA and base['design_id'] == 'design_monolithic_on_die'
            and base['revision']['design_revision_id'] == 'rev_0001', 'Canonical source identity changed')
    project = base
    delta = parameters['patch_length_delta_percent']
    proposal = None
    if delta != 0:
        proposal = patch_length_proposal(base, channel=0, relative_step=delta / 100, created_at=CREATED_AT)
        require(proposal['reference_planes_unchanged'] is True and proposal['solve_performed'] is False,
                'Source geometry proposal lost its reference-plane/no-solve contract')
        project = proposal['preview_project']
    require(not [issue for issue in validate_project(project) if issue['severity'] == 'error'], 'Invalid canonical project')
    source = lower_aperture(project, created_at=CREATED_AT, channel_indices=[0])
    baseline = lower_aperture(base, created_at=CREATED_AT, channel_indices=[0])
    require(source['source_valid'] is True and source['reduced_pilot'] is True and source['channel_indices'] == [0],
            'Source must be an admitted one-channel reduced aperture')
    old = baseline['port_bindings'][0]['physical_port']
    new = source['port_bindings'][0]['physical_port']
    require(old['reference_plane'] == new['reference_plane'] and old['integration_path'] == new['integration_path'],
            'Source physical reference plane moved')
    facts = _facts(project, source, parameters)
    simir = deepcopy(source['simir'])
    air = material_from_em_properties(ENVIRONMENT['id'], {'eps_r': 1, 'mu_r': 1, 'sigma_S_m': 0, 'loss_tangent': 0}, source_ref='array_patch_environment')
    air['id'] = ENVIRONMENT['id']
    air['backend_names'] = {'hfss': 'air'}
    simir['materials'].append(air)
    simir['metadata']['source_refs'].append({'id': 'array_patch_environment', 'kind': 'assumption', 'label': ENVIRONMENT['source']})
    simir['metadata'].update(project_file_only=deepcopy(MARKER), array_patch={
        'schema': 'metaclaw.array-patch-source-binding/1', 'source_project': deepcopy(project),
        'channel_indices': [0], 'physical_shape_map': deepcopy(source['physical_shape_map']),
        'adapter_options': deepcopy(OPTIONS)})
    simir['studies'][0]['outputs'] = [{'kind': 'custom', 'format': 'native', 'target': 'native_project',
                                      'properties': {'schema': 'metaclaw.native-project-artifact/1', 'project_file_only': True}}]
    errors = validate_simir(simir)
    require(not errors, 'Invalid setup-only array patch SimIR: '+str(errors))
    assessment = HfssPyaedtAdapter().assess(simir)
    require(assessment.compatible, 'HFSS refused array patch projection: '+str(assessment.to_dict()))
    return _bounded({'canonical': project, 'source': source, 'simir': simir, 'adapter_options': deepcopy(OPTIONS),
                     'assessment': assessment.to_dict(), 'facts': facts, 'limitations': list(LIMITATIONS),
                     'generation': {'kind': 'canonical', 'canonical_schema': SOURCE_SCHEMA, 'tool': TOOL,
                                    'parameters': parameters, 'geometry_nodes': len(simir['nodes']), 'preview_derived_from_canonical': True},
                     'native_launches': 0, 'analyze_calls': 0})


def recompile(package):
    require(isinstance(package, dict), 'Bound array patch package required')
    _bounded(package)
    generation = package.get('generation', {})
    expected = preview_tool({'tool': generation.get('tool'), 'parameters': generation.get('parameters')})
    require(set(package) == set(expected), 'Array patch package has missing or unknown members')
    for key, value in expected.items():
        require(source_values_equal(value, package[key]), 'Bound array patch package changed: '+key)
    return expected


def export_package(package, output, run_root, *, timeout_seconds=600, allow_native_prepare=False, **kwargs):
    require('recompiler' not in kwargs and 'timeout_ceiling_seconds' not in kwargs, 'Array patch execution policy is source-owned')
    return shared.export_package(package, output, run_root, timeout_seconds=timeout_seconds,
        allow_native_prepare=allow_native_prepare, recompiler=recompile, **kwargs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('preview')
    export = sub.add_parser('export')
    export.add_argument('--input', required=True, type=Path)
    export.add_argument('--output', required=True, type=Path)
    export.add_argument('--run-root', required=True, type=Path)
    export.add_argument('--timeout-seconds', type=int, default=600)
    export.add_argument('--allow-native-prepare', action='store_true')
    args = parser.parse_args(argv)
    started = time.time_ns()
    fresh = args.command == 'export' and not args.run_root.exists()
    try:
        result = preview_tool(shared.read_json(max_bytes=MAX_REQUEST_BYTES)) if args.command == 'preview' else export_package(
            shared.read_json(args.input, max_bytes=MAX_PACKAGE_BYTES), args.output, args.run_root,
            timeout_seconds=args.timeout_seconds, allow_native_prepare=args.allow_native_prepare)
        _bounded(result)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
        return 0
    except Exception as exc:
        if fresh:
            clean = shared.verify_failed_export_cleanup(args.run_root, started, exc)
            if clean is not None:
                print(json.dumps(clean, allow_nan=False)); return 2
        print(json.dumps({'accepted': False, 'error': str(exc), 'scope': MARKER['scope']}, allow_nan=False), file=sys.stderr)
        return 2


if __name__ == '__main__':
    from importlib import import_module
    raise SystemExit(import_module('metaclaw_solvers.rfic_array_em.project_pipeline').main())
