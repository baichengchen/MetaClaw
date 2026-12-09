"""Import actual native observations separately from intent and RF acceptance.

This module consumes the versioned exporter produced by extraction_backend. It
does not parse friendly log text, synthesize devices from SPICE, or perform LVS.
Completed extraction, recognition coverage, comparison and DRC remain separate.
"""
from copy import deepcopy
from pathlib import Path
import json
import math

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import extraction_evidence, extraction_observations
from . import extraction_backend, extraction_profile, extraction_request


def _unique(rows, label):
    if not isinstance(rows, list) or len(rows) > 100_000:
        raise ValueError('Unbounded or absent native ' + label)
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id'] or row['id'] in ids:
            raise ValueError('Invalid or duplicate native ' + label + ' identity')
        ids.add(row['id'])
    return ids


def normalize(request, raw, *, profile, execution, raw_artifacts):
    """Semantic parser boundary; supplied records alone are not execution proof."""
    modern=raw.get('schema') == extraction_backend.RAW_SCHEMA
    if not modern and raw.get('schema') != 'metahz.rfic-native-device-extraction/1':
        raise ValueError('Unknown native extraction output schema')
    if not modern and request.get('native_policy') is not None:
        raise ValueError('Legacy observation cannot satisfy current native policy')
    for key in extraction_backend.IDENTITY_FIELDS:
        if raw.get(key) != request.get(key):
            raise ValueError('Native extraction identity differs: ' + key)
    if raw.get('producer') != {'engine': 'KLayout', 'version': '0.30.5',
                              'scope': 'actual_geometry_derived_native_graph'}:
        raise ValueError('Unsupported native producer')
    if raw.get('recognition_status') != 'completed':
        raise ValueError('Native recognition transaction is incomplete')
    if raw.get('comparison_status') != 'not_run' or raw.get('process_rule_status') != 'not_run':
        raise ValueError('Recognition-only exporter cannot provide LVS or DRC verdicts')
    if raw.get('reduction_map') != []:
        raise ValueError('Unsimplified native exporter cannot admit device reductions')
    _unique(raw.get('devices'), 'device')
    net_ids = _unique(raw.get('nets'), 'net')
    _unique(raw.get('regions'), 'region')
    diagnostics = deepcopy(raw.get('diagnostics'))
    if not isinstance(diagnostics, list) or len(diagnostics) > 100_000:
        raise ValueError('Native diagnostics absent or unbounded')
    incomplete = False
    families = set()
    for device in raw['devices']:
        family = device.get('family')
        if not isinstance(family, str) or not family:
            raise ValueError('Recognized device family is absent')
        families.add(family)
        rule = profile['families'].get(family)
        terminals = device.get('terminals')
        if not isinstance(terminals, list) or len(terminals) > 32:
            raise ValueError('Device terminal inventory is absent or unbounded')
        roles = [t.get('role') for t in terminals]
        if any(not isinstance(r, str) or not r for r in roles) or len(set(roles)) != len(roles):
            raise ValueError('Duplicate or absent native terminal role')
        if rule and roles != rule['raw_terminals']:
            raise ValueError('Native terminal order differs from admitted family: ' + family)
        if not rule:
            incomplete = True
            diagnostics.append({'code': 'UNMAPPED_DEVICE_FAMILY', 'device_id': device['id'], 'family': family})
        for terminal in terminals:
            net_id = terminal.get('net_id')
            if net_id is None:
                incomplete = True
                diagnostics.append({'code': 'UNCONNECTED_RECOGNIZED_TERMINAL', 'device_id': device['id'], 'role': terminal['role']})
            elif net_id not in net_ids:
                raise ValueError('Native terminal references an absent observed net')
        params = device.get('parameters')
        if not isinstance(params, list) or len(params) > 128:
            raise ValueError('Device parameter inventory is absent or unbounded')
        names = set()
        for param in params:
            name, value, unit = param.get('name'), param.get('value'), param.get('unit')
            if not isinstance(name, str) or not name or name in names:
                raise ValueError('Duplicate or absent native parameter name')
            names.add(name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('Native parameter must be a finite scalar')
            expected = rule and rule['parameter_units'].get(name)
            if expected is not None and unit != expected:
                raise ValueError('Native parameter unit differs from process authority')
            if expected is None:
                incomplete = True
                diagnostics.append({'code': 'UNMAPPED_PARAMETER_UNIT', 'device_id': device['id'], 'parameter': name})
        if rule and not set(rule['parameter_units']) <= names:
            incomplete = True
            diagnostics.append({'code': 'MISSING_NATIVE_PARAMETERS', 'device_id': device['id'],
                                'parameters': sorted(set(rule['parameter_units']) - names)})
        if not isinstance(device.get('raw_locator'), dict):
            raise ValueError('Recognized device lacks raw native locator')
    missing = sorted(set(request['required_families']) - families)
    if missing:
        incomplete = True
        diagnostics.append({'code': 'MANDATORY_FAMILY_NOT_RECOGNIZED', 'families': missing})
    if request['context'].get('parent_obligations'):
        diagnostics.append({'code': 'PARENT_CONTEXT_UNCLOSED',
                            'obligations': deepcopy(request['context']['parent_obligations'])})
    observation_fields={}
    if modern:
        from metaclaw_core.rfdesign.extraction_modes import build_requested
        if (request.get('native_policy')!=build_requested(profile)
                or request.get('native_layer_declarations')!=profile.get('layer_declarations')):
            raise ValueError('Frozen native mode/layer policy differs from process profile')
        extraction_observations.validate_observations(raw, request=request)
        from .extraction_regions import interpret_observations
        observation_fields={key:deepcopy(raw[key]) for key in extraction_observations.FIELDS}
        # Without admitted process domain identities/role policy, retain every
        # query and its explicit unavailability; never infer a physical repair.
        observation_fields['geometry_interpretation']=interpret_observations(raw)
    return {'schema': extraction_evidence.SCHEMA_V2 if modern else extraction_evidence.SCHEMA,
        **{key: deepcopy(request[key]) for key in extraction_evidence.BINDING_FIELDS},
        'execution': deepcopy(execution),
        'recognition': {'status': 'incomplete' if incomplete or not raw['devices'] else 'complete'},
        'comparison': {'status': 'not_requested'}, 'process_rules': {'status': 'not_requested'},
        'raw_artifacts': deepcopy(raw_artifacts),
        **{key: deepcopy(raw[key]) for key in ('devices','nets','regions','reduction_map')},
        **observation_fields,
        'diagnostics': diagnostics, 'physical_qualified': False, 'rf_qualified': False}


def import_result(job_dir, *, profile):
    """Reopen a completed owned attempt and retain a create-only normalized file."""
    root = Path(job_dir)
    request = yaml_io.read_yaml(extraction_request.contained(root, 'request.yaml'), max_bytes=extraction_request.LIMIT)
    extraction_request.validate_staged(request, root)
    extraction_profile.validate_profile(profile)
    if request['profile_id'] != profile['profile_id']:
        raise ValueError('Current extraction profile differs from request')
    plan = yaml_io.read_yaml(extraction_request.contained(root, 'extraction-plan.yaml'), max_bytes=extraction_request.LIMIT)
    receipt = yaml_io.read_yaml(extraction_request.contained(root, 'execution.yaml'), max_bytes=extraction_request.LIMIT)
    if receipt.get('status') != 'COLLECTED' or type(receipt.get('exit_code')) is not int or receipt['exit_code'] != 0:
        raise ValueError('Only a completed collected attempt may be semantically imported')
    for key in (*extraction_backend.IDENTITY_FIELDS, 'source_binding'):
        if receipt.get(key) != request.get(key):
            raise ValueError('Execution receipt belongs to a different request: ' + key)
    if receipt.get('producer') != 'klayout_official_ihp':
        raise ValueError('Unrecognized owned execution producer')
    # Recheck native raw file completeness and exact staged command/input binding.
    collected = extraction_backend.collect(plan, exit_code=receipt['exit_code'])
    refs = [{'path': row['path'], 'role': 'native_raw_output',
             'media_type': 'application/json' if row['path'].endswith('.json') else 'application/octet-stream'}
            for row in collected['raw_artifacts']]
    refs += [{'path': 'execution.yaml', 'role': 'execution_receipt', 'media_type': 'application/yaml'},
             {'path': 'inputs/layout.gds', 'role': 'input_layout', 'media_type': 'application/octet-stream'},
             {'path': 'inputs/intended.cir', 'role': 'independent_intent', 'media_type': 'text/plain'}]
    if request.get('layout_representation'):
        refs.append({'path':request['inputs']['layout']['original_path'],
                     'role':'original_input_layout','media_type':'application/octet-stream'})
    result = normalize(request, collected['raw_result'], profile=profile,
                       execution={'status': 'completed','exit_code': 0,'producer': 'klayout_official_ihp'},
                       raw_artifacts=refs)
    extraction_evidence.inspect_result(result, request=request, artifact_root=root)
    yaml_io.write_yaml(root/'result.yaml', result, max_bytes=extraction_request.LIMIT, overwrite=False)
    return result
