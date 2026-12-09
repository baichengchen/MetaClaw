"""Lossless local evidence sharing for the explicitly named RFIC routing report.

Only diagnostic trees are shared. Authority, status, native ownership, resources,
exports and cleanup retain their ordinary representation. Integer references
address earlier rows in this document only; no paths, imports or callbacks exist.
This is transport, not source admission or scientific qualification.
"""
from __future__ import annotations

import json
import base64
import zlib

MEMBER = 'routing-distributed-access-transparent-halo0p5-depth1-v2'
PARTITION = 'routing_v2_exact_partition_8192_v1'
SCHEMA = 'metaclaw.hfss-routing-shared-evidence/1'
MARKER = 'rfic60_shared_evidence'
RESULT_MARKER = 'rfic60_result_shared_evidence'
REFERENCE = 'rfic60_evidence_ref'
SOURCE = 'rfic60_exact_construction_source'
SOURCE_SCHEMA = 'metaclaw.hfss-routing-construction-source-zlib-base64/1'
SOURCE_PATHS = {('construction', 'lowered_simir'), ('partial_native_report', 'lowered_simir')}
REPORT_SCHEMAS = ('metaclaw.hfss_generated_runner_report/3.0', 'metaclaw.hfss-canonical-design-run/2')
FIELDS = ('checks', 'warnings', 'errors', 'construction', 'native_reopen', 'partial_native_report', 'plan')
MAX_LOGICAL_BYTES = 64*2**20
MAX_LOGICAL_ITEMS = 4_000_000
MAX_DEPTH = 64
MAX_ROWS = 131_072
MAX_TRANSPORT_BYTES = 16*2**20
MAX_TRANSPORT_ITEMS = 1_000_000


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _routing(simir):
    metadata = simir.get('metadata', {}) if isinstance(simir, dict) else {}
    conditional = metadata.get('rfic60_conditional', {})
    if conditional.get('member') != MEMBER:
        return False
    _require(metadata.get('canonical_design', {}).get('kind') == 'rfic60'
        and conditional.get('partition_profile') == PARTITION
        and conditional.get('maximum_finite_fragments') == 8192
        and conditional.get('physical_qualification') is False
        and conditional.get('production_admission') is False
        and isinstance(metadata.get('id'), str) and metadata['id'],
        'Exact named routing report source required')
    return True


def _scalar(value):
    _require(value is None or type(value) in (str, int, float, bool), 'JSON report scalar required')
    return json.dumps(value, separators=(',', ':'), allow_nan=False)


def _source_header(value, source_extent):
    _require(type(value) is dict and set(value) == {SOURCE}, 'Closed construction-source token required')
    payload = value[SOURCE]
    _require(type(payload) is dict and set(payload) == {'schema', 'decoded_bytes', 'data'}
        and payload['schema'] == SOURCE_SCHEMA and type(payload['decoded_bytes']) is int
        and 0 < payload['decoded_bytes'] <= MAX_TRANSPORT_BYTES
        and type(payload['data']) is str and 0 < len(payload['data']) <= MAX_TRANSPORT_BYTES,
        'Bounded exact construction-source payload required')
    _require(source_extent is not None and payload['decoded_bytes'] == source_extent[1],
        'Construction-source decoded extent differs from admitted SimIR')
    return payload


def _same_source(left, right):
    # Python equality aliases true/1 and loses signed zero. Compare typed JSON
    # values, while dictionary insertion order is retained in the packed copy.
    return (json.dumps(left, sort_keys=True, separators=(',', ':'), allow_nan=False)
            == json.dumps(right, sort_keys=True, separators=(',', ':'), allow_nan=False))


def _pack_source_fields(report, simir):
    result = dict(report)
    selected = [root for root, leaf in SOURCE_PATHS
        if type(report.get(root)) is dict and leaf in report[root]]
    _require(len(selected) <= 1, 'Duplicate construction source fields refused')
    if not selected:
        return result
    _require(report['schema'] == REPORT_SCHEMAS[1], 'Construction source requires canonical native report')
    root = selected[0]
    original = report[root]['lowered_simir']
    _require(_same_source(original, simir), 'Construction source differs from exact admitted SimIR')
    raw = json.dumps(original, separators=(',', ':'), allow_nan=False).encode('utf8')
    _require(len(raw) <= MAX_TRANSPORT_BYTES, 'Construction source exceeds original source codec bound')
    result[root] = dict(report[root], lowered_simir={SOURCE: dict(schema=SOURCE_SCHEMA,
        decoded_bytes=len(raw), data=base64.b64encode(zlib.compress(raw, level=9)).decode('ascii'))})
    return result


def _unpack_source(value, simir, source_extent):
    payload = _source_header(value, source_extent)
    # Reuse the existing strict, finite, single-stream inert-source decoder.
    # Its canonical ordered JSON check rejects duplicate keys and nonfinite data.
    from metaclaw_solvers.rfic_inverse.hfss60_conditional_native import (
        _decode_routing_binding, ROUTING_BINDING_ENCODING)
    try:
        text = _decode_routing_binding(dict(payload, schema=ROUTING_BINDING_ENCODING))
        decoded = json.loads(text)
        _require(_same_source(decoded, simir), 'Packed construction source differs from admitted SimIR')
    except (RecursionError, UnicodeError, ValueError) as exc:
        raise ValueError('Invalid exact construction-source payload: '+str(exc)) from exc
    return decoded


def _extent(value, rows=(), *, depth=0, active=None, references=None, literal=False, source_extent=None):
    """Compute expanded extent before allocation, including repeated references."""
    _require(depth <= MAX_DEPTH, 'Routing report depth ceiling exceeded')
    active = set() if active is None else active
    if not literal and isinstance(value, dict) and SOURCE in value:
        _source_header(value, source_extent)
        _require(depth+source_extent[2] <= MAX_DEPTH, 'Expanded construction-source depth exceeded')
        return source_extent
    if not literal and isinstance(value, dict) and REFERENCE in value:
        _require(set(value) == {REFERENCE} and type(value[REFERENCE]) is int
            and 0 <= value[REFERENCE] < len(rows), 'Backward local evidence reference required')
        index = value[REFERENCE]
        if references is not None:
            references.add(index)
        result = rows[index]
        _require(depth+result[2] <= MAX_DEPTH, 'Expanded routing report depth exceeded')
        return result
    if type(value) in (dict, list):
        _require(id(value) not in active, 'Cyclic report object refused')
        active.add(id(value))
        items, size, height = 1, 2, 0
        try:
            for index, (key, child) in enumerate(value.items() if type(value) is dict else enumerate(value)):
                if type(value) is dict:
                    _require(type(key) is str, 'String report keys required')
                    items += 1
                    size += len(_scalar(key).encode('utf8'))+1
                child_items, child_size, child_height = _extent(child, rows, depth=depth+1,
                    active=active, references=references, literal=literal, source_extent=source_extent)
                items += child_items
                size += child_size+(index > 0)
                height = max(height, 1+child_height)
                _require(items <= MAX_LOGICAL_ITEMS and size <= MAX_LOGICAL_BYTES,
                    'Expanded routing report extent exceeded')
        finally:
            active.remove(id(value))
        return items, size, height
    return 1, len(_scalar(value).encode('utf8')), 0


def compact(report, simir):
    """Return a new transport view; never mutate the logical report or source."""
    if not _routing(simir):
        return report
    from . import routing_native_records as native
    if report.get('schema') == REPORT_SCHEMAS[1] and native.selected(simir):
        return native.compact(report, simir)
    _require(type(report) is dict and report.get('schema') in REPORT_SCHEMAS
        and MARKER not in report, 'Original supported routing report required')
    _extent(report)  # Also rejects reference-shaped raw data.
    evidence_extent = _extent({name: report[name] for name in FIELDS if name in report})
    transport_source = _pack_source_fields(report, simir)
    # Structural identities use ordinary Python values, not checksums. Ordered
    # dictionary keys and scalar JSON distinguish floats, integers and booleans.
    bank, indices, sizes = [], {}, []
    def scan(value):
        if type(value) is dict:
            _require(REFERENCE not in value, 'Reserved evidence key in original report')
            key = ('d', tuple((name, scan(child)) for name, child in value.items()))
            size = 1+sum(1+sizes[index] for _, index in key[1])
        elif type(value) is list:
            key = ('l', tuple(scan(child) for child in value))
            size = 1+sum(sizes[index] for index in key[1])
        else:
            key, size = ('s', _scalar(value)), 1
        if key not in indices:
            indices[key] = len(bank)
            bank.append(key)
            sizes.append(size)
        return indices[key]
    roots = {name: scan(transport_source[name]) for name in FIELDS if name in report}
    incoming = [0]*len(bank)
    for kind, values in bank:
        for index in ([index for _, index in values] if kind == 'd' else values if kind == 'l' else ()):
            incoming[index] += 1
    for index in roots.values():
        incoming[index] += 1
    rows, mapped = [], {}
    def encode(index):
        kind, values = bank[index]
        shared = kind != 's' and sizes[index] >= 8 and incoming[index] > 1
        if shared and index in mapped:
            return {REFERENCE: mapped[index]}
        if kind == 'd':
            result = {name: encode(child) for name, child in values}
        elif kind == 'l':
            result = [encode(child) for child in values]
        else:
            result = json.loads(values)
        if shared:
            _require(len(rows) < MAX_ROWS, 'Routing evidence row ceiling exceeded')
            mapped[index] = len(rows)
            rows.append(result)
            return {REFERENCE: mapped[index]}
        return result
    result = dict(report)
    result.update({name: encode(index) for name, index in roots.items()})
    result[MARKER] = dict(schema=SCHEMA, member=MEMBER, source_simir_id=simir['metadata']['id'],
        evidence_items=evidence_extent[0], evidence_json_bytes=evidence_extent[1], rows=rows)
    # The ordinary codec still supplies the unchanged final bytes/items gate.
    _require(resolve(result, simir) == report, 'Lossless routing report reconstruction differs')
    return result


def resolve(report, simir):
    """Validate the bounded graph, then return fresh independent logical trees."""
    from . import routing_native_records as native
    if isinstance(report, dict) and native.MARKER in report:
        return native.resolve(report, simir)
    if isinstance(report, dict) and report.get('schema') == REPORT_SCHEMAS[1] and native.selected(simir):
        native.extent(report)  # Orphan v2 tokens cannot become logical evidence.
        return report
    if not isinstance(report, dict) or MARKER not in report:
        if _routing(simir):
            _extent(report)  # No local reference can survive without its table.
        return report
    _require(_routing(simir) and report.get('schema') in REPORT_SCHEMAS,
        'Shared evidence cannot select another report family')
    meta = report[MARKER]
    _require(type(meta) is dict and set(meta) == {'schema', 'member', 'source_simir_id',
        'evidence_items', 'evidence_json_bytes', 'rows'} and meta['schema'] == SCHEMA
        and meta['member'] == MEMBER and meta['source_simir_id'] == simir['metadata']['id']
        and type(meta['evidence_items']) is int and 0 < meta['evidence_items'] <= MAX_LOGICAL_ITEMS
        and type(meta['evidence_json_bytes']) is int and 0 < meta['evidence_json_bytes'] <= MAX_LOGICAL_BYTES
        and type(meta['rows']) is list and len(meta['rows']) <= MAX_ROWS,
        'Closed bounded routing evidence table required')
    # Validate transport shape with reference objects treated as literal mappings.
    encoded_extent = _extent(report, literal=True)
    _require(encoded_extent[0] <= MAX_TRANSPORT_ITEMS and encoded_extent[1] <= MAX_TRANSPORT_BYTES,
        'Routing report exceeds unchanged transport limits')
    rows, used = [], set()
    source_extent = _extent(simir)
    for row in meta['rows']:
        _require(type(row) in (dict, list) and not (type(row) is dict and REFERENCE in row),
            'Evidence rows must contain a concrete JSON container')
        rows.append(_extent(row, rows, references=used, source_extent=source_extent))
    logical = {name: value for name, value in report.items() if name != MARKER}
    for name, value in logical.items():
        if name not in FIELDS:
            _extent(value)  # References cannot hide in authority/lifecycle fields.
    _extent(logical, rows, references=used, source_extent=source_extent)
    extent = _extent({name: logical[name] for name in FIELDS if name in logical}, rows, source_extent=source_extent)
    _require(extent[:2] == (meta['evidence_items'], meta['evidence_json_bytes'])
        and used == set(range(len(rows))), 'Logical report extent or table coverage differs')
    source_count = 0
    def expand(value, path=()):
        nonlocal source_count
        if type(value) is dict:
            if REFERENCE in value:
                return expand(meta['rows'][value[REFERENCE]], path)
            if SOURCE in value:
                source_count += 1
                _require(report['schema'] == REPORT_SCHEMAS[1] and path in SOURCE_PATHS
                    and source_count == 1, 'Misplaced or duplicate construction-source payload')
                return _unpack_source(value, simir, source_extent)
            return {key: expand(child, path+(key,)) for key, child in value.items()}
        return [expand(child, path+(index,)) for index, child in enumerate(value)] if type(value) is list else value
    return expand(logical)


def compact_result(result, simir):
    """Transport the same native report through the host/CLI result envelope."""
    if not _routing(simir) or not isinstance(result, dict) or 'native_report' not in result:
        return result
    _require(result.get('schema') == 'metaclaw.hfss-simir-result/1',
        'Exact native result wrapper required')
    result = resolve_result(result, simir)
    report = result['native_report']
    _require(type(report) is dict and report.get('schema') == REPORT_SCHEMAS[1],
        'Exact canonical native report required')
    _require(MARKER not in report, 'Logical native report required at result boundary')
    packed = compact(report, simir)
    from . import routing_native_records as native
    if native.MARKER in packed:
        return dict(result, native_report=packed)
    # Keep the one table at the result root: YAML envelope indentation must not
    # duplicate megabytes merely because the same report traverses the host.
    return dict(result, native_report={key: value for key, value in packed.items() if key != MARKER},
        **{RESULT_MARKER: packed[MARKER]})


def resolve_result(result, simir):
    """Restore the existing in-process native result API after byte admission."""
    if isinstance(result, dict) and RESULT_MARKER in result:
        _require('native_report' in result, 'Shared result requires its exact native report')
    if not isinstance(result, dict) or 'native_report' not in result:
        return result
    report = result['native_report']
    from . import routing_native_records as native
    if isinstance(report, dict) and native.MARKER in report:
        _require(RESULT_MARKER not in result and result.get('schema') == 'metaclaw.hfss-simir-result/1',
                 'Exact native v2 result wrapper required')
        native.extent(result,max_items=MAX_TRANSPORT_ITEMS,max_bytes=MAX_TRANSPORT_BYTES,reject_tokens=False)
        for key,value in result.items():
            if key!='native_report':native.extent(value)
        logical=dict(result,native_report=native.resolve(report,simir))
        native.extent(logical)
        return logical
    if native.selected(simir) and isinstance(report, dict) and report.get('schema') == REPORT_SCHEMAS[1]:
        native.extent(result)
        return result
    _require(not isinstance(report, dict) or MARKER not in report,
        'Nested table is not the closed result-level representation')
    if RESULT_MARKER not in result:
        if _routing(simir):
            _extent(result)  # Includes the exact nested report and plain fields.
        return result
    _require(result.get('schema') == 'metaclaw.hfss-simir-result/1',
        'Exact native result wrapper required')
    _require(type(report) is dict and report.get('schema') == REPORT_SCHEMAS[1],
        'Exact canonical native report required')
    encoded_extent = _extent(result, literal=True)
    _require(encoded_extent[0] <= MAX_TRANSPORT_ITEMS and encoded_extent[1] <= MAX_TRANSPORT_BYTES,
        'Outer result exceeds unchanged transport bounds')
    for key, value in result.items():
        if key not in ('native_report', RESULT_MARKER):
            _extent(value)
    logical = {key: value for key, value in result.items() if key != RESULT_MARKER}
    logical['native_report'] = resolve(dict(report, **{MARKER: result[RESULT_MARKER]}), simir)
    _extent(logical)
    return logical


def serialization_options(value):
    """Select supported block-YAML indent1 only for this closed transport tag.

    This chooses formatting, not admission. The producing compact/resolve calls
    bind the source and graph; ordinary codec limits and readback still apply.
    """
    if not isinstance(value, dict):
        return {}
    schema = value.get('schema')
    from . import routing_native_records as native
    candidate = value if schema == REPORT_SCHEMAS[1] else value.get('native_report') if schema == 'metaclaw.hfss-simir-result/1' else None
    if schema == 'metaclaw.hfss-design-host-result/2' and type(value.get('result')) is dict:
        candidate=value['result'].get('native_report')
    if isinstance(candidate,dict) and native.MARKER in candidate:
        _require(candidate.get('schema')==REPORT_SCHEMAS[1]
            and candidate[native.MARKER].get('schema')==native.SCHEMA, 'Exact native v2 writer required')
        return {'indent':1}
    if schema in REPORT_SCHEMAS and MARKER in value:
        table = value[MARKER]
    elif schema == 'metaclaw.hfss-simir-result/1' and RESULT_MARKER in value:
        table = value[RESULT_MARKER]
    elif schema == 'metaclaw.hfss-design-host-result/2':
        result = value.get('result')
        if not isinstance(result, dict) or RESULT_MARKER not in result:
            return {}
        _require(set(value) == {'schema', 'requestSha256', 'result'}
            and result.get('schema') == 'metaclaw.hfss-simir-result/1', 'Exact host result envelope required')
        table = result[RESULT_MARKER]
    else:
        return {}
    _require(isinstance(table, dict) and table.get('schema') == SCHEMA
        and table.get('member') == MEMBER, 'Named routing report format required')
    return {'indent': 1}


def shared_document_bytes(value):
    """Return bounded readable YAML bytes, or None for the unchanged writer."""
    options = serialization_options(value)
    if not options:
        return None
    from metaclaw_core import yaml_io
    from . import data_protocol
    raw = yaml_io.dumps(value, sort_keys=True, **options).encode('utf8')
    _require(data_protocol.loads(raw) == value, 'Routing block-YAML codec roundtrip differs')
    return raw
