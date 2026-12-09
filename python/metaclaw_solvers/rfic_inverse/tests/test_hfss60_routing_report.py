"""No-launch controls for exact routing report transport and finite expansion."""
from copy import deepcopy
import inspect
import json
import base64
import zlib

import pytest

from metaclaw_core import yaml_io
from simulation.adapters.hfss_construction import routing_report as r


def source_report(root='construction'):
    simir = source()
    simir['source_scalar_control'] = [True, 1, 1.0, -0.0, 'same']
    raw = original(r.REPORT_SCHEMAS[1])
    raw.pop('construction')
    raw[root] = {'lowered_simir': deepcopy(simir), 'native_measurement': {'value': 2.5}}
    return simir, raw


def source_tokens(value):
    if isinstance(value, dict):
        if r.SOURCE in value:
            yield value
        for child in value.values():
            yield from source_tokens(child)
    elif isinstance(value, list):
        for child in value:
            yield from source_tokens(child)


@pytest.mark.parametrize('root', ['construction', 'partial_native_report'])
def test_exact_static_source_packing_preserves_full_report_and_native_fields(root):
    simir, raw = source_report(root)
    packed = r.compact(raw, simir)
    tokens = list(source_tokens(packed))
    assert len(tokens) == 1
    assert tokens[0][r.SOURCE]['schema'] == r.SOURCE_SCHEMA
    logical = r.resolve(yaml_io.loads(r.shared_document_bytes(packed)), simir)
    assert logical == raw
    assert json.dumps(logical[root]['lowered_simir']) == json.dumps(raw[root]['lowered_simir'])
    assert logical[root]['native_measurement'] == {'value': 2.5}
    logical[root]['lowered_simir']['source_scalar_control'][0] = 'local only'
    assert simir['source_scalar_control'][0] is True


@pytest.mark.parametrize('fault', ['unknown_tag', 'extra_key', 'boolean_extent', 'oversize',
    'invalid_base64', 'truncated', 'trailing', 'concatenated', 'invalid_utf8',
    'duplicate_json_key', 'nonfinite', 'deep', 'wrong_same_length_tree'])
def test_packed_source_malformed_or_nonidentical_payload_refuses(fault):
    simir, raw = source_report();packed = r.compact(raw, simir)
    payload = next(source_tokens(packed))[r.SOURCE]
    compressed = base64.b64decode(payload['data'])
    if fault == 'unknown_tag':payload['schema'] = 'unknown'
    elif fault == 'extra_key':payload['callback'] = 'unknown'
    elif fault == 'boolean_extent':payload['decoded_bytes'] = True
    elif fault == 'oversize':payload['decoded_bytes'] = r.MAX_TRANSPORT_BYTES+1
    elif fault == 'invalid_base64':payload['data'] = '!'
    elif fault == 'truncated':payload['data'] = base64.b64encode(compressed[:-1]).decode()
    elif fault == 'trailing':payload['data'] = base64.b64encode(compressed+b'extra').decode()
    elif fault == 'concatenated':payload['data'] = base64.b64encode(compressed+compressed).decode()
    else:
        text = zlib.decompress(compressed)
        if fault == 'invalid_utf8':text = b'\xff'+text[1:]
        elif fault == 'duplicate_json_key':text = b'{"x":1,"x":1}'
        elif fault == 'nonfinite':text = b'{"x":NaN}'
        elif fault == 'deep':text = b'['*70+b'0'+b']'*70
        else:text = text.replace(b'"same"', b'"evil"')
        # Same total bytes prevent a mere declared-size mismatch from being the
        # only refusal for malformed JSON and same-id changed source values.
        text = text+b' '*(payload['decoded_bytes']-len(text))
        payload['data'] = base64.b64encode(zlib.compress(text)).decode()
    with pytest.raises(ValueError):r.resolve(packed, simir)


@pytest.mark.parametrize('fault', ['wrong_source', 'bool_alias', 'signed_zero', 'duplicate_paths',
    'preflight_path', 'misplaced_raw_token', 'missing_table'])
def test_source_pack_paths_types_and_original_source_identity_are_closed(fault):
    simir, raw = source_report()
    if fault == 'wrong_source':raw['construction']['lowered_simir']['metadata']['id'] = 'other'
    elif fault == 'bool_alias':raw['construction']['lowered_simir']['source_scalar_control'][0] = 1
    elif fault == 'signed_zero':raw['construction']['lowered_simir']['source_scalar_control'][3] = 0.0
    elif fault == 'duplicate_paths':raw['partial_native_report'] = deepcopy(raw['construction'])
    elif fault == 'preflight_path':raw['schema'] = r.REPORT_SCHEMAS[0]
    else:
        packed = r.compact(raw, simir)
        if fault == 'missing_table':packed.pop(r.MARKER)
        else:
            token = deepcopy(next(source_tokens(packed)))
            packed['release_desktop'] = token
        with pytest.raises(ValueError):r.resolve(packed, simir)
        return
    with pytest.raises(ValueError):r.compact(raw, simir)


def test_packed_source_inside_result_has_same_full_logical_api():
    simir, raw = source_report()
    result = {'schema':'metaclaw.hfss-simir-result/1','success':False,'native_report':raw}
    packed = r.compact_result(result,simir)
    assert r.resolve_result(yaml_io.loads(r.shared_document_bytes(packed)),simir)==result
    changed=deepcopy(simir);changed['source_scalar_control'][-1]='evil'
    with pytest.raises(ValueError):r.resolve_result(packed,changed)


def test_complete_source_extent_is_admitted_before_any_decompression(monkeypatch):
    simir,raw=source_report()
    simir['bulk']=[0]*2000
    raw['construction']['lowered_simir']=deepcopy(simir)
    packed=r.compact(raw,simir)
    source_extent=r._extent(simir)[0]
    assert source_extent < r._extent(raw)[0]
    monkeypatch.setattr(r,'MAX_LOGICAL_ITEMS',source_extent+1)
    packed[r.MARKER]['evidence_items']=source_extent  # A false cheap header cannot bypass accounting.
    def unexpected(*args,**kwargs):
        raise AssertionError('Decoder ran before complete logical extent admission')
    monkeypatch.setattr(r,'_unpack_source',unexpected)
    with pytest.raises(ValueError,match='extent exceeded'):
        r.resolve(packed,simir)


def source():
    return {'metadata': {'id': 'actual-routing-source', 'canonical_design': {'kind': 'rfic60'},
        'rfic60_conditional': {'member': r.MEMBER, 'partition_profile': r.PARTITION,
            'maximum_finite_fragments': 8192, 'physical_qualification': False,
            'production_admission': False}}}


def original(schema=r.REPORT_SCHEMAS[0]):
    detail = {'node': 'conductor', 'vertices': [[0., 1., -0.], [2., 3., 4.]],
        'material': {'sigma': 3.5e7, 'solve_inside': True, 'source': 'original finite volume'}}
    warning = {'name': 'mesh', 'success': False, 'severity': 'warning',
        'recommendations': [deepcopy(detail), deepcopy(detail)]}
    return {'schema': schema, 'success': True, 'checks': [warning, {'name': 'source', 'success': True}],
        'warnings': [deepcopy(warning)], 'errors': [], 'construction': {'objects': [detail]*3},
        'native_reopen': {'objects': [deepcopy(detail)]*3}, 'release_desktop': {'success': True},
        'setups': [{'resource_solve': {'accepted': False}}], 'exported_files': []}


@pytest.mark.parametrize('schema', r.REPORT_SCHEMAS)
def test_exact_roundtrip_keeps_every_check_and_independent_logical_tree(schema):
    raw = original(schema); before = deepcopy(raw); simir = source()
    packed = r.compact(raw, simir)
    assert raw == before and r.MARKER not in raw
    assert packed['release_desktop'] == raw['release_desktop']
    assert packed['setups'] == raw['setups']
    serialized = yaml_io.dumps(packed, sort_keys=True)
    restored = r.resolve(yaml_io.loads(serialized), simir)
    assert restored == raw
    assert json.dumps(restored['checks'][0]['recommendations'][0]['vertices']) == json.dumps(raw['checks'][0]['recommendations'][0]['vertices'])
    restored['warnings'][0]['recommendations'][0]['node'] = 'mutated local view'
    assert restored['checks'][0]['recommendations'][0]['node'] == 'conductor'
    assert raw == before
    assert r.resolve(packed, simir) == raw


@pytest.mark.parametrize('simir', [{}, {'metadata': {'rfic60_conditional': {'member': 's1-transparent-halo0p5-depth1-v1'}}},
    {'metadata': {'canonical_design': {'kind': 'antenna_scene'}}}])
def test_other_families_unchanged(simir):
    raw = original()
    assert r.compact(raw, simir) is raw
    assert r.resolve(raw, simir) is raw
    with pytest.raises(ValueError):r.resolve(r.compact(raw, source()), simir)


@pytest.mark.parametrize('field,value', [('partition_profile', 'unknown'), ('maximum_finite_fragments', 16384),
    ('physical_qualification', True), ('production_admission', True)])
def test_routing_source_boundaries(field, value):
    simir = source();simir['metadata']['rfic60_conditional'][field] = value
    with pytest.raises(ValueError):r.compact(original(), simir)


@pytest.mark.parametrize('field,value', [('schema', 'unknown'), ('member', 's1'),
    ('source_simir_id', 'different'), ('evidence_items', True), ('evidence_json_bytes', -1),
    ('evidence_items', r.MAX_LOGICAL_ITEMS+1), ('evidence_json_bytes', r.MAX_LOGICAL_BYTES+1),
    ('rows', {}), ('extra', 1)])
def test_closed_table_schema_and_declared_extents(field, value):
    packed = r.compact(original(), source());packed[r.MARKER][field] = value
    with pytest.raises(ValueError):r.resolve(packed, source())


@pytest.mark.parametrize('index', [-1, True, 0.0, '0', 1000000])
def test_reference_is_an_in_range_integer(index):
    packed = r.compact(original(), source());packed['checks'] = {r.REFERENCE: index}
    with pytest.raises(ValueError):r.resolve(packed, source())


def test_forward_reference_and_unreachable_rows_refused():
    packed = r.compact(original(), source())
    packed[r.MARKER]['rows'][0] = [{'key': {r.REFERENCE: 0}}]
    with pytest.raises(ValueError):r.resolve(packed, source())
    packed = r.compact(original(), source());packed[r.MARKER]['rows'].append({'unused': [1, 2, 3]})
    with pytest.raises(ValueError):r.resolve(packed, source())


def test_alias_row_extra_reference_keys_and_plain_field_references_refused():
    for mutation in ('alias_row', 'extra_key', 'status_tree'):
        packed = r.compact(original(), source())
        if mutation == 'alias_row':packed[r.MARKER]['rows'][-1] = {r.REFERENCE: 0}
        elif mutation == 'extra_key':packed['checks'] = {r.REFERENCE: 0, 'other': 2}
        else:packed['release_desktop'] = {r.REFERENCE: 0}
        with pytest.raises(ValueError):r.resolve(packed, source())


def test_exponential_expansion_refused_before_logical_allocation():
    packed = r.compact(original(), source())
    packed[r.MARKER]['rows'] = [[0, 1, 2, 3]]
    for index in range(25):packed[r.MARKER]['rows'].append([{r.REFERENCE: index}]*8)
    packed['checks'] = {r.REFERENCE: 25}
    with pytest.raises(ValueError, match='extent'):r.resolve(packed, source())


def test_depth_cycles_reserved_keys_nonfinite_and_extent_mismatch_refused():
    for bad in ('cycle', 'deep', 'reserved', 'nan'):
        raw = original()
        if bad == 'cycle':raw['checks'].append(raw)
        elif bad == 'deep':
            nested = 0
            for _ in range(65):nested = [nested]
            raw['checks'].append(nested)
        elif bad == 'reserved':raw['checks'].append({r.REFERENCE: 0})
        else:raw['checks'].append(float('nan'))
        with pytest.raises(ValueError):r.compact(raw, source())
    packed = r.compact(original(), source());packed[r.MARKER]['evidence_items'] += 1
    with pytest.raises(ValueError):r.resolve(packed, source())


def test_scalar_types_and_order_are_not_conflated():
    raw = original();raw['checks'].extend([{'values': [True, 1, 1., -0.0, 0.0]}]*2)
    decoded = r.resolve(r.compact(raw, source()), source())
    assert json.dumps(decoded, separators=(',', ':')) == json.dumps(raw, separators=(',', ':'))


def test_normal_post_preflight_authority_additions_remain_plain_and_bounded():
    raw = original();packed = r.compact(raw, source())
    additions = dict(bound_runtime={'manifest': 'opaque bound receipt'}, execution_admission=None,
        resource_contract={'maximum_cores': 4}, host_dso_transaction=None, path_gate={'accepted': True})
    packed.update(additions);raw.update(additions)
    assert r.resolve(packed, source()) == raw
    assert all(packed[key] == value for key, value in additions.items())


def test_native_and_preflight_producers_and_consumers_use_fixed_helper():
    from simulation.adapters import hfss_adapter
    from simulation.adapters.hfss_construction import canonical_design
    from metaclaw_hfss.runtime import design_campaign
    generated = hfss_adapter.render_hfss_pyaedt_script()
    assert 'from simulation.adapters.hfss_construction.routing_report import compact' in generated
    assert 'return compact(report, simir)' in generated
    assert 'compact(backend.json_safe(report),simir)' in inspect.getsource(canonical_design.dispatch)
    for function in (design_campaign.prepare, design_campaign.result_from_run, design_campaign.unsealed_failure):
        assert 'routing_report import resolve' in inspect.getsource(function)
    support = design_campaign.bound_simulation_support()
    assert support['hfss/simulation/adapters/hfss_construction/routing_report.py'].resolve() == __import__('pathlib').Path(r.__file__).resolve()


@pytest.mark.parametrize('success', [True, False])
def test_complete_host_cli_result_keeps_plain_authority_and_lossless_failure(success):
    raw = {'schema': 'metaclaw.hfss-simir-result/1', 'success': success,
        'native_report': original(r.REPORT_SCHEMAS[1]),
        'host_execution': {'process_release_verified': True, 'accepted': success}}
    raw['native_report']['success'] = success
    if not success:
        raw['native_report']['partial_native_report'] = deepcopy(raw['native_report']['construction'])
        raw['native_report']['error'] = {'type': 'NativeError', 'message': 'Original material readback failed'}
    packed = r.compact_result(raw, source())
    envelope = {'schema': 'metaclaw.hfss-design-host-result/2', 'requestSha256': 'opaque original identity', 'result': packed}
    from metaclaw_hfss.runtime import design_host
    written = design_host.native_data.document_bytes(envelope)
    restored = design_host.strict_json(written)
    logical = r.resolve_result(restored['result'], source())
    assert logical == raw
    assert packed['host_execution'] == raw['host_execution'] and packed['success'] is success
    cli = yaml_io.dumps(r.compact_result(logical, source()))
    assert r.resolve_result(yaml_io.loads(cli), source()) == raw
    assert r.compact_result(packed, source()) == packed


def test_wrapper_refuses_changed_family_and_preserves_plain_other_results():
    for raw in ({'success': False}, {'schema': 'metaclaw.rfic60-hfss-stage/1', 'success': False}):
        assert r.compact_result(raw, source()) is raw
    raw = {'schema': 'unknown', 'native_report': original(r.REPORT_SCHEMAS[1])}
    with pytest.raises(ValueError):r.compact_result(raw, source())
    raw['schema'] = 'metaclaw.hfss-simir-result/1'
    packed = r.compact_result(raw, source())
    with pytest.raises(ValueError):r.resolve_result(packed, {})
    packed['native_report']['schema'] = r.REPORT_SCHEMAS[0]
    with pytest.raises(ValueError, match='canonical'):r.resolve_result(packed, source())
    assert r.compact_result(raw, {}) is raw


def test_host_and_cli_use_compact_and_logical_views_at_serialization_boundaries():
    from metaclaw_hfss.runtime import design_host
    from metaclaw_solvers.rfic_inverse import hfss60_native
    assert 'compact_result(result, request["simir"])' in inspect.getsource(design_host.main)
    assert 'resolve_result(envelope["result"], simir)' in inspect.getsource(design_host.launch)
    assert 'compact_result(result, simir)' in inspect.getsource(hfss60_native.main)
    assert 'serialization_options(packed_result)' in inspect.getsource(hfss60_native.main)


def test_result_table_is_at_one_fixed_location_and_never_hides_native_lifecycle():
    raw = dict(schema='metaclaw.hfss-simir-result/1', native_report=original(r.REPORT_SCHEMAS[1]))
    packed = r.compact_result(raw, source())
    assert r.RESULT_MARKER in packed and r.MARKER not in packed['native_report']
    assert packed['native_report']['release_desktop'] == raw['native_report']['release_desktop']
    assert packed['native_report']['setups'] == raw['native_report']['setups']
    missing = deepcopy(packed);missing.pop('native_report')
    with pytest.raises(ValueError):r.resolve_result(missing, source())
    duplicate = deepcopy(packed);duplicate['native_report'][r.MARKER] = duplicate[r.RESULT_MARKER]
    with pytest.raises(ValueError):r.resolve_result(duplicate, source())
    missing_table = deepcopy(packed);missing_table.pop(r.RESULT_MARKER)
    with pytest.raises(ValueError, match='reference'):r.resolve_result(missing_table, source())
    bare = r.compact(original(), source());bare.pop(r.MARKER)
    with pytest.raises(ValueError, match='reference'):r.resolve(bare, source())


def test_plain_routing_reports_cannot_smuggle_reserved_refs_in_lifecycle():
    raw = original();raw['release_desktop'] = {r.REFERENCE: 0}
    with pytest.raises(ValueError):r.resolve(raw, source())
    wrapped = dict(schema='metaclaw.hfss-simir-result/1', native_report=original(r.REPORT_SCHEMAS[1]),
        host_execution={r.REFERENCE: 0})
    with pytest.raises(ValueError):r.resolve_result(wrapped, source())
    assert r.resolve(raw, {}) is raw  # Other families have no new parsing policy.


def test_named_indent1_keeps_ordinary_codec_limits_and_readable_yaml(tmp_path):
    from simulation.adapters.hfss_construction.backend import load_backend
    raw = original(r.REPORT_SCHEMAS[1]);packed = r.compact(raw, source())
    encoded = r.shared_document_bytes(packed)
    assert encoded == yaml_io.dumps(packed, indent=1, sort_keys=True).encode('utf8')
    assert not encoded.startswith(b'{') and r.resolve(yaml_io.loads(encoded), source()) == raw
    backend = load_backend()
    for name, writer in [('preflight', backend.write_json), ('native', backend.write_json_create_once)]:
        path = tmp_path/(name+'.yaml');writer(path, packed)
        assert path.read_bytes() == encoded
    wrapped = dict(schema='metaclaw.hfss-simir-result/1', native_report=raw)
    result = r.compact_result(wrapped, source())
    envelope = dict(schema='metaclaw.hfss-design-host-result/2', requestSha256='opaque', result=result)
    assert r.resolve_result(yaml_io.loads(r.shared_document_bytes(envelope))['result'], source()) == wrapped
    yaml_io.write_yaml(tmp_path/'cli.yaml', result, **r.serialization_options(result))
    assert r.resolve_result(yaml_io.read_yaml(tmp_path/'cli.yaml'), source()) == wrapped
    huge = deepcopy(packed);huge['oversized'] = 'a'*(16*2**20)
    with pytest.raises(ValueError):r.shared_document_bytes(huge)


def test_generic_standalone_writers_remain_unchanged_without_routing_import(tmp_path, monkeypatch):
    import builtins
    from simulation.adapters.hfss_construction.backend import load_backend
    backend = load_backend();actual_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.endswith('routing_report'):raise AssertionError('Generic writer imported routing code')
        return actual_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    value = {'schema': 'generic', 'checks': [{'success': True}]}
    assert r.serialization_options(value) == {} and r.shared_document_bytes(value) is None
    backend.write_json(tmp_path/'ordinary.yaml', value)
    backend.write_json_create_once(tmp_path/'immutable.yaml', value)
    assert (tmp_path/'ordinary.yaml').read_text() == backend.native_data.dumps(value, sort_keys=True)
    assert (tmp_path/'immutable.yaml').read_bytes() == backend.native_data.document_bytes(value)
