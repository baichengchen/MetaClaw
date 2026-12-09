"""Independent IHP source fixtures; preparation never qualifies an extractor.

The reference circuit and expectations come from the retained PDK testcase and
reviewed deck semantics, never from the extraction importer or its output.
Only the explicitly selected original cap_cmim C0 specimen is supported here.
"""
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from pathlib import Path
import json

REVISION = 'ihp-independent-cmim-fixtures-20261002-v1'
POSITIVE = 'ihp_cmim_c0_complete_v1'
NEGATIVE = 'ihp_cmim_c0_missing_recognition_v1'
IDS = (POSITIVE, NEGATIVE)
REFERENCE_LINE = 'C0 PLUS1 MINUS1 74.620f $[cap_cmim] w=6.99u l=6.99u m=1'
SOURCE_BOX_DBU = (-600, -600, 7590, 7590)


def frozen_oracle(fixture_id):
    """Hand-reviewed finite fixture oracle, independent of recognized records."""
    if fixture_id not in IDS:
        raise ValueError('Unsupported process fixture identity')
    positive = fixture_id == POSITIVE
    return {'schema': 'metahz.rfic-independent-extraction-oracle/1',
        'fixture_id': fixture_id, 'revision': REVISION,
        'origin': 'retained_IHP_testcase_CDL_and_reviewed_deck_source',
        'expected_device_count': 1 if positive else 0,
        'family': 'cap_cmim', 'terminal_order': ['mim_top', 'mim_btm'],
        'terminal_net_relation': 'distinct', 'permitted_terminal_permutations': [[0, 1]],
        'expected_parameters_si': {'w': '0.00000699', 'l': '0.00000699',
            'A': '0.0000000000488601', 'P': '0.00002796', 'm': '1'},
        'parameter_comparison': 'decimal_roundtrip; rel_tol=1e-12 solely binary exporter roundoff, not process tolerance',
        'expected_backend_comparison': 'not_requested',
        'expected_reference_comparison': 'match' if positive else 'mismatch',
        'expected_specimen': 'reference_positive_pending_execution' if positive else 'invalid_missing_device',
        'expected_mutation': None if positive else {'operation': 'delete_recognition_polygon',
            'layer': [36, 0], 'count': 1},
        'body_scope': 'cap_cmim has exactly two plate terminals; no standalone body terminal in this deck class',
        'reduction_policy': 'none; one original device with m=1; raw inventory required',
        'drc': 'NOT_EXECUTED; this fixture does not establish full process legality',
        'physical_qualified': False, 'extractor_qualified': False,
        'authority': ['testing/testcases/unit/cap_devices/netlist/cap_cmim.cdl:C0',
            'rule_decks/cap_derivations.lvs:cmim_top/cmim_btm/cmim_dev',
            'rule_decks/custom_mim_extractor.lvs:DeviceCustomMIM and MIMCAPExtractor']}


def validate_oracle(oracle):
    if not isinstance(oracle, dict) or json.dumps(oracle, sort_keys=True, allow_nan=False) != json.dumps(
            frozen_oracle(oracle.get('fixture_id')), sort_keys=True, allow_nan=False):
        raise ValueError('Frozen oracle differs; revise fixture identity and preserve prior execution')
    return deepcopy(oracle)


def _write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def _region_snapshot(layout, cell):
    """Exact merged manufactured/pin polygon regions, not a byte fingerprint."""
    import pya
    result = {}
    for index in layout.layer_indexes():
        info = layout.get_info(index)
        # Materialize polygons: a lazy deep Region can still reference a layout
        # that the controlled mutation subsequently changes.
        region = pya.Region()
        for polygon in pya.Region(cell.begin_shapes_rec(index)).merged().each():
            region.insert(polygon)
        result[(info.layer, info.datatype)] = region
    return result


def prepare_cmim_pair(pdk_root, destination):
    """Export actual whole original C0 masks and one precisely bounded mutation.

    pdk_root is the retained ihp-sg13g2 directory, not a caller-provided deck.
    No shape is clipped to the selection box. Any changed source geometry that
    intersects that box without being fully contained is rejected.
    """
    import pya
    pdk = Path(pdk_root).resolve()
    deck = pdk/'libs.tech/klayout/tech/lvs'
    source_layout = deck/'testing/testcases/unit/cap_devices/layout/cap_cmim.gds'
    source_cdl = deck/'testing/testcases/unit/cap_devices/netlist/cap_cmim.cdl'
    text = source_cdl.read_text(encoding='utf-8')
    if text.splitlines().count(REFERENCE_LINE) != 1:
        raise ValueError('Reviewed independent C0 reference line has changed')
    for name, needle in [('cap_derivations.lvs', 'cmim_dev = mim_drw.covering(cmim_top).and(cmim_btm)'),
                         ('custom_mim_extractor.lvs', 'clear_equivalent_terminal_ids')]:
        if needle not in (deck/'rule_decks'/name).read_text(encoding='utf-8'):
            raise ValueError('Reviewed local MIM recognition semantics unavailable')
    source = pya.Layout(); source.read(str(source_layout)); top = source.top_cell()
    if top is None or top.name != 'cap_cmim' or top.child_instances() or source.dbu != .001:
        raise ValueError('Reviewed flat cap_cmim source and 1nm DBU required')
    selected = pya.Layout(); selected.dbu = source.dbu
    target = selected.create_cell('ihp_cmim_c0_fixture')
    box = pya.Box(*SOURCE_BOX_DBU); counts = {}
    for index in source.layer_indexes():
        info = source.get_info(index); output = selected.layer(info)
        for shape in top.shapes(index).each():
            bbox = shape.bbox()
            if not box.overlaps(bbox):
                continue
            if not (box.contains(bbox.p1) and box.contains(bbox.p2)):
                raise ValueError('Selection would clip source support geometry')
            target.shapes(output).insert(shape)
            if not shape.is_text():
                key = f'{info.layer}/{info.datatype}'
                counts[key] = counts.get(key, 0) + 1
    required = {'36/0': 1, '126/0': 1, '126/2': 1, '67/0': 1, '67/2': 1, '129/0': 25}
    if counts != required:
        raise ValueError(f'Reviewed complete C0 shape inventory differs: {counts}')
    root = Path(destination).resolve(); root.mkdir(parents=True, exist_ok=False)
    reference = '.SUBCKT ihp_cmim_c0_fixture\n'+REFERENCE_LINE+'\n.ENDS ihp_cmim_c0_fixture\n'
    original_regions = _region_snapshot(selected, target)
    results = []
    for fixture_id in IDS:
        out = root/fixture_id; out.mkdir()
        layout_path = out/'layout.gds'
        if fixture_id == NEGATIVE:
            selected.clear_layer(selected.find_layer(36, 0))
        selected.write(str(layout_path))
        reopened = pya.Layout(); reopened.read(str(layout_path))
        regions = _region_snapshot(reopened, reopened.top_cell())
        changed = []
        for layer in set(original_regions) | set(regions):
            delta = original_regions.get(layer, pya.Region()) ^ regions.get(layer, pya.Region())
            if not delta.is_empty():
                changed.append({'layer': list(layer), 'xor_area_dbu2': delta.area()})
        expected = [] if fixture_id == POSITIVE else [{'layer': [36, 0], 'xor_area_dbu2': 6990*6990}]
        if changed != expected:
            raise ValueError(f'Export changed geometry outside the frozen controlled mutation: {changed}')
        (out/'reference.cdl').write_text(reference, encoding='ascii')
        oracle = frozen_oracle(fixture_id); _write_json(out/'oracle.json', oracle)
        record = {'fixture_id': fixture_id, 'fixture_revision': REVISION,
            'layout': str(layout_path), 'reference_netlist': str(out/'reference.cdl'),
            'oracle': str(out/'oracle.json'), 'top_cell': target.name, 'dbu_um': selected.dbu,
            'source_layout': str(source_layout), 'source_reference': str(source_cdl),
            'source_selection_bbox_dbu': list(SOURCE_BOX_DBU), 'source_shape_counts': counts,
            'reopened_xor_against_positive': changed, 'reference_circuit_changed': False,
            'status': 'PREPARED_NOT_EXECUTED', 'physical_qualified': False,
            'process_scope': ['cap_cmim_single_unreduced_primitive'],
            'uncovered_channel_scope': ['rfnmos', 'npn13G2', 'rhigh', 'body_and_parent_access',
                'via_legality', 'transforms', 'reductions', 'unchanged_channel00']}
        _write_json(out/'fixture.json', record); results.append(record)
    _write_json(root/'fixtures.json', results)
    return results


def evaluate_observation(oracle, *, devices, execution, comparison):
    """Check observed semantic records; caller separately authenticates execution.

    Device input: family, parameters_si, terminals {role: observed_net_id}.
    This deterministic check never grants physical/extractor admission and is
    intentionally usable against malformed/synthetic importer test records.
    """
    expected = validate_oracle(oracle); issues = []
    if execution != 'completed':
        return {'assertion': 'NOT_EVALUATED', 'issues': ['EXECUTION_INCOMPLETE'],
            'specimen': 'unknown', 'physical_qualified': False, 'extractor_qualified': False}
    if not isinstance(devices, list):
        raise ValueError('Observed device inventory required; missing is not empty')
    if len(devices) != expected['expected_device_count']:
        issues.append('DEVICE_INVENTORY_MISMATCH')
    if comparison != expected['expected_backend_comparison']:
        issues.append('BACKEND_COMPARISON_SCOPE_MISMATCH')
    if expected['fixture_id'] == POSITIVE and len(devices) == 1:
        device = devices[0]
        if device.get('family') != 'cap_cmim':
            issues.append('DEVICE_FAMILY_MISMATCH')
        terminals = device.get('terminals', {})
        if set(terminals) != set(expected['terminal_order']) or any(
                not isinstance(value, str) or not value for value in terminals.values()):
            issues.append('TERMINAL_INVENTORY_MISMATCH')
        elif len(set(terminals.values())) != 2:
            issues.append('CAPACITOR_PLATE_SHORT')
        params = device.get('parameters_si', {})
        for name, value in expected['expected_parameters_si'].items():
            try:
                observed = params[name]
                if isinstance(observed, bool) or not isinstance(observed, (str, int, float)):
                    raise ValueError('Typed finite scalar required')
                if len(str(observed)) > 128:
                    raise ValueError('Bounded parameter text required')
                actual = Decimal(str(observed)); wanted = Decimal(value)
                if not actual.is_finite() or abs(actual-wanted) > abs(wanted)*Decimal('1e-12'):
                    issues.append('PARAMETER_MISMATCH:'+name)
            except (KeyError, ValueError, InvalidOperation):
                issues.append('PARAMETER_INVALID:'+name)
    return {'assertion': 'PASS' if not issues else 'FAIL', 'issues': issues,
        'specimen': expected['expected_specimen'] if not issues else 'unexpected_result',
        'reference_comparison': expected['expected_reference_comparison'] if not issues else 'not_established',
        'scope': 'independent semantic fixture assertion; execution provenance is a separate caller obligation',
        'physical_qualified': False, 'extractor_qualified': False}


def validate_observation_schema(result, request):
    """Recheck modern semantic fields; actual run/file admission stays upstream."""
    from metaclaw_core.rfdesign import extraction_evidence, extraction_observations
    if result.get('schema') == extraction_evidence.SCHEMA_V2:
        extraction_observations.validate_observations(result, request=request)
        extraction_observations.validate_unadmitted_interpretation(result)
    elif result.get('schema') != extraction_evidence.SCHEMA or request.get('native_policy') is not None:
        raise ValueError('Production normalized extraction result/mode required')


def evaluate_imported_result(oracle, result, *, request):
    """Bridge the production normalized importer to the independent oracle.

    Caller must use extraction_results.import_result for retained execution
    evidence. Matching supplied dictionaries here is not execution authentication.
    No field of a native result is used to construct or modify the oracle.
    """
    if isinstance(oracle, dict) and oracle.get('schema') == 'metahz.rfic-inductor-fixture-oracle/1':
        from .extraction_inductor_fixtures import evaluate_imported_result as evaluate_inductor
        return evaluate_inductor(oracle,result,request=request)
    if isinstance(oracle, dict) and oracle.get('schema') == 'metahz.rfic-parallel-access-oracle/1':
        from .extraction_parallel_fixtures import evaluate_imported_result as evaluate_parallel
        return evaluate_parallel(oracle, result, request=request)
    if isinstance(oracle, dict) and oracle.get('schema') == 'metahz.rfic-channel-device-oracle/1':
        from .extraction_channel_fixtures import evaluate_imported_result as evaluate_channel
        return evaluate_channel(oracle, result, request=request)
    if isinstance(oracle, dict) and oracle.get('schema') == 'metahz.rfic-cmim-occurrence-oracle/1':
        from .extraction_cap_variants import evaluate_imported_result as evaluate_occurrence
        return evaluate_occurrence(oracle, result, request=request)
    if isinstance(oracle, dict) and oracle.get('schema') == 'metahz.rfic-independent-device-oracle/1':
        from .extraction_device_fixtures import evaluate_imported_result as evaluate_device
        return evaluate_device(oracle, result, request=request)
    from metaclaw_core.rfdesign import extraction_evidence
    expected = validate_oracle(oracle)
    validate_observation_schema(result, request)
    for name in extraction_evidence.BINDING_FIELDS:
        if name not in result or name not in request or json.dumps(result[name], sort_keys=True,
                allow_nan=False) != json.dumps(request[name], sort_keys=True, allow_nan=False):
            raise ValueError('Fixture observation/request identity differs: '+name)
    if (request['component_id'] != expected['fixture_id']
            or request['geometry_artifact_id'] != expected['fixture_id']
            or request['source_binding']['design_id'] != expected['fixture_id']
            or request['source_binding']['design_revision_id'] != REVISION
            or request['context'] != {'mode': 'process_fixture', 'parent_obligations': []}
            or request['required_families'] != ['cap_cmim']
            or request['top_cell'] != 'ihp_cmim_c0_fixture' or request['dbu_um'] != .001):
        raise ValueError('Observation is outside the frozen complete C0 fixture context')
    if result.get('reduction_map') != [] or result.get('process_rules') != {'status': 'not_requested'}:
        raise ValueError('Fixture requires unsimplified recognition without invented DRC')
    diagnostics = result.get('diagnostics')
    if not isinstance(diagnostics, list):
        raise ValueError('Actual importer diagnostics required')
    unexpected = []; limitations = []
    for diagnostic in diagnostics:
        code = diagnostic.get('code')
        if code in {'REGION_LOCATORS_UNAVAILABLE', 'NATIVE_DOMAIN_IDENTITY_UNAVAILABLE'}:
            limitations.append(deepcopy(diagnostic))
            continue  # Explicitly outside this one-primitive inventory assertion.
        if (code == 'MANDATORY_FAMILY_NOT_RECOGNIZED' and expected['fixture_id'] == NEGATIVE
                and diagnostic.get('families') == ['cap_cmim']):
            continue
        unexpected.append(code or 'UNCLASSIFIED_DIAGNOSTIC')
    devices = result.get('devices')
    if not isinstance(devices, list):
        raise ValueError('Actual observed devices required')
    converted = []
    units = {'w': ('um', '0.000001'), 'l': ('um', '0.000001'),
        'P': ('um', '0.000001'), 'A': ('um^2', '0.000000000001'), 'm': ('1', '1')}
    for device in devices:
        parameters = {}; terminals = {}
        for param in device['parameters']:
            name = param['name']; rule = units.get(name)
            if rule is None or param['unit'] != rule[0] or name in parameters:
                raise ValueError('Unknown, duplicate or mismatched native MIM parameter unit')
            value = param['value']
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError('Finite native numerical scalar required')
            value = Decimal(str(value))
            if not value.is_finite():
                raise ValueError('Finite native numerical scalar required')
            parameters[name] = str(value * Decimal(rule[1]))
        for terminal in device['terminals']:
            role = terminal['role']
            if role in terminals:
                raise ValueError('Duplicate native MIM terminal role')
            terminals[role] = terminal['net_id']
        converted.append({'family': device['family'], 'parameters_si': parameters, 'terminals': terminals})
    evaluation = evaluate_observation(expected, devices=converted,
        execution=result['execution']['status'], comparison=result['comparison']['status'])
    if unexpected:
        evaluation['assertion'] = 'FAIL'; evaluation['specimen'] = 'unexpected_result'
        evaluation['reference_comparison'] = 'not_established'
        evaluation['issues'].extend('UNEXPECTED_NATIVE_DIAGNOSTIC:'+str(code) for code in unexpected)
    evaluation['request_id'] = request['request_id']
    evaluation['fixture_id'] = expected['fixture_id']
    evaluation['retained_scope_limitations'] = [item['code'] for item in limitations]
    evaluation['scope_limitation_observations'] = limitations
    evaluation['native_limitation'] = 'Plate inventory only; no semiconductor-domain/body-access/DRC/RF qualification'
    return evaluation
