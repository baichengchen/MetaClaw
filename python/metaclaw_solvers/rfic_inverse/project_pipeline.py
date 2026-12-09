"""Pure source-backed RFIC CAD preview and explicit shared unsolved export.

Physical60 remains the canonical authority. This module creates no Desktop and
does not call a model, mesh generator or numerical solver.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

from .design60 import SEARCH_SPACE, compile_local_access_candidate60, validate_parameters
from .hfss60 import independent_geometry_manifest
from simulation import canonical_project_pipeline as shared
from simulation.simir.models import build_simir_document, make_frame, material_from_em_properties
from simulation.simir.validate import validate_simir
from simulation.adapters.hfss_adapter import HfssPyaedtAdapter
from simulation.adapters.hfss_construction.material_assignment import rfic60_finite_volume_policy
from simulation.adapters.hfss_construction.quantities import source_values_equal

TOOL = 'rfic.create_design'
SOURCE_SCHEMA = 'metahz.rfic-physical60/1'
OPTIONS_SCHEMA = 'metaclaw.rfic-project-options/1'
MARKER = {'schema': 'metaclaw.hfss-project-file-only/1', 'scope': 'rfic_physical60_cad_setup_only', 'solve_authorized': False}
NATIVE_OUTPUT = {'kind': 'custom', 'format': 'native', 'target': 'native_project',
                 'properties': {'schema': 'metaclaw.native-project-artifact/1', 'project_file_only': True}}
MAX_PACKAGE_BYTES = 8*1024*1024
MAX_REQUEST_BYTES = 64*1024
CREATED_AT = '2026-11-03T00:00:00.000+00:00'  # Deterministic source identity, not an execution timestamp.
MATERIAL_SOURCE = 'IHP Academy SG13G2.xml engineering model'
OPTIONS = {'schema': OPTIONS_SCHEMA, 'setup_name': 'Setup1', 'frequency_ghz': 60,
           'scope': 'cad_setup_only', 'finite_volume_solve_inside': True}
CAD_SETUP_POLICY = {'schema': 'metaclaw.rfic-cad-setup-policy/2', 'source_excitation_family': 'unexcited',
                    'native_criterion': 'MaxDeltaE', 'max_delta_energy': .01, 'solve_authorized': False}
LIMITATIONS = [
    'CAD/setup-only synthesis from unchanged source IHP cells and fresh parameterized interconnect; no RF optimization or numerical analysis.',
    'Compact device mask geometry remains source-owned and excluded from native EM volumes; no junction, carrier or compact-interior fields are fabricated.',
    'Thirteen finite metal contact guides remain review-only source coordinates; three semiconductor cuts are unresolved. Native excitations are absent.',
    'Source Academy layer/material values are engineering definitions, not qualified broadband foundry material laws. Nonmagnetic permeability and zero conductor loss tangent follow the existing physical60 lowering.',
    'The original source radiation domain is retained as review metadata only. No radiation boundary, inferred padding or extra region is created.',
    'Finite conductivity and SolveInside=true volume semantics are retained. No PEC or surface-current substitution is made.',
    'The 60 GHz setup is unsolved and unexcited; no sweep, S-parameter, field, mesh generation or Analyze result is requested.',
    'CAD setup policy/2 explicitly declares MaxDeltaE=0.01 for the unexcited native setup; this saved definition is not an energy-convergence result.',
    'Native publication requires fresh owned construction, save, reopen and independent material/geometry/setup verification; source tests are not native evidence.',
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _bounded(value):
    require(len(json.dumps(value, separators=(',', ':'), allow_nan=False).encode('utf-8')) <= MAX_PACKAGE_BYTES,
            'Trusted RFIC package exceeds8MiB')
    return value


def _materials_and_nodes(manifest):
    materials, nodes = [], []
    frames = []  # build_simir_document inserts the root world frame.
    for row in manifest['objects']:
        name, bounds, prop = row['native_id'], row['bounds_um'], row['material']
        material_id = 'material_'+name
        material = material_from_em_properties(material_id, {
            'eps_r': prop['relative_permittivity'], 'mu_r': prop['relative_permeability'],
            'sigma_S_m': prop['conductivity_S_m'], 'loss_tangent': prop['loss_tangent']}, source_ref='physical_source')
        material['id'] = material_id
        material['provenance'] = [{'id': 'physical_source', 'kind': 'vendor_library', 'label': MATERIAL_SOURCE}]
        materials.append(material)
        frame_id = 'frame_'+name
        frames.append(make_frame(frame_id, translation=[(bounds[k]+bounds[k+3])/2 for k in range(3)]))
        nodes.append({'id': name, 'kind': 'object', 'label': name, 'semantic_tags': [row['role']],
                      'frame': frame_id, 'geometry': {'kind': 'box', 'parameters': {'size': [bounds[k+3]-bounds[k] for k in range(3)]}},
                      'material_slots': [{'slot': 'body', 'material_id': material_id}]})
    return materials, nodes, frames


def _facts(scene, manifest):
    objects = manifest['objects']
    solids, materials = [], []
    for row in objects:
        prop, material_id = row['material'], 'material_'+row['native_id']
        solids.append({'name': row['native_id'], 'canonical_object_id': row['canonical_object_id'],
                       'role': row['role'], 'layer_id': row.get('layer_id'), 'net_id': row.get('net_id'),
                       'material': material_id, 'bounds_um': list(row['bounds_um']), 'volume_um3': row['volume_um3']})
        materials.append({'id': material_id, 'eps_r_real': prop['relative_permittivity'], 'mu_r': prop['relative_permeability'],
                          'conductivity_s_m': prop['conductivity_S_m'], 'additional_loss_tangent': prop['loss_tangent'],
                          'source': MATERIAL_SOURCE, 'solve_inside': True})
    guides, unresolved = [], []
    for port in scene['ports']:
        if port['aperture_um'] is not None:
            require(port['integration_line_um'] is not None, 'Finite guide lacks its exact signed source line')
            guides.append({'name': port['id'], 'vertices_um': deepcopy(port['aperture_um']),
                           'integration_line_um': deepcopy(port['integration_line_um']),
                           'native_created': False, 'source_reference_only': True})
        else:
            unresolved.append({'name': port['id'], 'positive_node': port['positive_node'], 'negative_node': port['negative_node'],
                               'reason': 'Source semiconductor aperture, integration line and physical reference plane are unresolved.'})
    bounds = [min(row['bounds_um'][k] for row in objects) for k in range(3)] + [max(row['bounds_um'][k+3] for row in objects) for k in range(3)]
    devices = [{'id': d['id'], 'model': d['model'], 'fields_in_interior': False} for d in scene['partition']['devices']]
    require(all(d.get('fields_in_interior') is False for d in scene['partition']['devices']), 'Compact interior field exclusion changed')
    return {'geometry': {'kind': 'rfic_physical60', 'units': 'um', 'bounds_um': bounds, 'solids': solids,
                         'contact_guides': guides, 'unresolved_contacts': unresolved},
            'materials': materials, 'parameters': deepcopy(scene['parameters']),
            'source': {'schema': scene['schema'], 'family_id': scene['family_id'], 'revision': scene['revision'],
                       'candidate_id': scene['candidate_id'], 'compact_device_count': len(devices), 'compact_devices': devices,
                       'compact_mask_count': sum(s.get('ownership') == 'compact_device' for s in scene['layout']['flattened_shapes']),
                       'finite_contact_count': len(guides), 'unresolved_contact_count': len(unresolved),
                       'source_domain': {**deepcopy(scene['domain']), 'native_boundary_created': False}},
            'study': {'solution_type': 'DrivenModal', 'adaptive_frequency_ghz': 60, 'boundary': 'none',
                      'port_type': 'none', 'output_kind': 'native_project', 'sweep_kind': 'none'},
            'setup_state': 'unsolved_cad_only_unexcited', 'requested_modes_per_port': 0}


def preview_tool(request):
    require(isinstance(request, dict) and set(request) == {'tool', 'parameters'} and request['tool'] == TOOL,
            'Exactly one registered RFIC tool and its parameters are required')
    p = request['parameters']
    require(isinstance(p, dict) and set(p) == {r['id'] for r in SEARCH_SPACE}, 'Complete closed four numeric RFIC parameters required')
    validated = validate_parameters(p)
    scene = compile_local_access_candidate60(validated, candidate_id='rfic_project_local_access',
        source_candidate_id='rfic_project_unique', original_candidate_id='rfic_project_seed')
    manifest = independent_geometry_manifest(scene)
    materials, nodes, frames = _materials_and_nodes(manifest)
    study = {'id': OPTIONS['setup_name'], 'kind': 'fem_frequency_domain', 'target_nodes': [n['id'] for n in nodes],
             'frequency': {'value': OPTIONS['frequency_ghz'], 'unit': 'GHz'}, 'mesh': {'resolution': 'adaptive'},
             'solver_hints': {'hfss_solution_type': 'Modal', 'evidence_policy': {
                 'max_delta_energy': CAD_SETUP_POLICY['max_delta_energy'], 'minimum_passes': 2, 'minimum_converged_passes': 2, 'maximum_passes': 12,
                 'percent_refinement': 30, 'basis_order': 1, 'current_adapter_applies_setup_policy': True}},
             'outputs': [deepcopy(NATIVE_OUTPUT)]}
    simir = build_simir_document(document_id='rfic_project_local_access', task_type='custom',
        summary='Source IHP physical60 CAD/setup-only native project; unexcited and unqualified',
        units={'length': 'um', 'frequency': 'GHz', 'angle': 'deg', 'time': 'ns', 'temperature': 'K'},
        frames=frames, nodes=nodes, materials=materials, studies=[study], boundaries=[], excitations=[],
        source_refs=[{'id': 'physical_source', 'kind': 'vendor_library', 'label': MATERIAL_SOURCE,
                      'uri': 'python/metaclaw_solvers/rfic_amplifier/assets/SG13G2.xml'}],
        adapter_policy={'preferred_targets': ['hfss'], 'accuracy_mode': 'engineering', 'require_loss_report': True, 'allow_surrogates': False})
    simir['metadata'].update(created_at=CREATED_AT, project_file_only=deepcopy(MARKER),
        rfic60={'canonical_scene': deepcopy(scene), 'cad_setup_policy': deepcopy(CAD_SETUP_POLICY), 'finite_volume_material_policy': {
            'schema': 'metaclaw.rfic60-finite-volume-material-policy/1', 'candidate_id': scene['candidate_id'], 'solve_inside': True,
            'objects': [{'node_id': r['native_id'], 'canonical_object_id': r['canonical_object_id'], 'role': r['role']} for r in manifest['objects']]}})
    errors = validate_simir(simir)
    require(not errors, 'Invalid CAD-only RFIC SimIR: '+str(errors))
    require(len(rfic60_finite_volume_policy(simir)) == len(nodes), 'Incomplete finite-volume source binding')
    assessment = HfssPyaedtAdapter().assess(simir)
    require(assessment.compatible, 'HFSS refused CAD-only RFIC projection: '+str(assessment.to_dict()))
    return _bounded({'canonical': scene, 'geometry_manifest': manifest, 'adapter_options': deepcopy(OPTIONS),
                     'simir': simir, 'assessment': assessment.to_dict(), 'facts': _facts(scene, manifest),
                     'limitations': list(LIMITATIONS),
                     'generation': {'kind': 'canonical', 'canonical_schema': SOURCE_SCHEMA, 'tool': TOOL,
                                    'parameters': dict(p), 'geometry_nodes': len(nodes), 'preview_derived_from_canonical': True},
                     'native_launches': 0, 'analyze_calls': 0})


def recompile(package):
    require(isinstance(package, dict), 'Bound RFIC package required')
    _bounded(package)
    generation = package.get('generation', {})
    expected = preview_tool({'tool': generation.get('tool'), 'parameters': generation.get('parameters')})
    require(set(package) == set(expected), 'RFIC package has missing or unknown members')
    for key, value in expected.items():
        require(source_values_equal(value, package[key]), 'Bound RFIC package changed: '+key)
    return expected


def export_package(package, output, run_root, *, timeout_seconds=1800, allow_native_prepare=False, **kwargs):
    require('recompiler' not in kwargs and 'timeout_ceiling_seconds' not in kwargs, 'RFIC execution policy is source-owned')
    return shared.export_package(package, output, run_root, timeout_seconds=timeout_seconds,
        allow_native_prepare=allow_native_prepare, recompiler=recompile, timeout_ceiling_seconds=1800, **kwargs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('preview')
    export = sub.add_parser('export')
    export.add_argument('--input', required=True, type=Path)
    export.add_argument('--output', required=True, type=Path)
    export.add_argument('--run-root', required=True, type=Path)
    export.add_argument('--timeout-seconds', type=int, default=1800)
    export.add_argument('--allow-native-prepare', action='store_true')
    args = parser.parse_args(argv)
    started = time.time_ns()
    fresh = args.command == 'export' and not args.run_root.exists()
    try:
        if args.command == 'preview':
            result = preview_tool(shared.read_json(max_bytes=MAX_REQUEST_BYTES))
        else:
            result = export_package(shared.read_json(args.input, max_bytes=MAX_PACKAGE_BYTES), args.output, args.run_root,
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
    # `python -m` executes this file as __main__. Delegate to the canonical
    # imported owner so its exact registered recompiler function is retained.
    from importlib import import_module
    raise SystemExit(import_module('metaclaw_solvers.rfic_inverse.project_pipeline').main())
