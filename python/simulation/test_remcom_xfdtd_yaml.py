"""Owned records only; no installed discovery, solver or license calls."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from remcom_xfdtd_data import ENCODING, document_bytes, read_retained_record
from modules.remcom_xfdtd_project_builder import _js, normalize_xfdtd_project_payload
from test_remcom_xfdtd_project_builder import _payload


def test_original_records_remain_read_only_and_current_records_reject_mixed_versions(tmp_path):
    old = tmp_path/'manifest.json'
    original = b'{"schema":"metaclaw.remcom-xfdtd.execution-evidence/v1","claims":{"scientific_success":false}}'
    old.write_bytes(original)
    arguments = dict(current_schema='metaclaw.remcom-xfdtd.execution-evidence/v2',
                     original_schema='metaclaw.remcom-xfdtd.execution-evidence/v1')
    observed = read_retained_record(old, **arguments)
    assert observed['read_only_legacy'] is True and observed['launch_permitted'] is False
    assert old.read_bytes() == original
    current = tmp_path/'manifest.yaml'
    payload = {'schema': arguments['current_schema'], 'encoding': ENCODING,
               'creation_time_ns': 2**60+1, 'claims': {'scientific_success': False}}
    current.write_bytes(document_bytes(payload))
    assert read_retained_record(current, **arguments)['document'] == payload
    for value in ({**payload, 'encoding': 'unknown'}, {**payload, 'schema': arguments['original_schema']}):
        current.write_bytes(document_bytes(value))
        with pytest.raises(ValueError):
            read_retained_record(current, **arguments)
    current.write_text('schema: broken\nschema: duplicate\n', encoding='utf-8')
    with pytest.raises(ValueError):
        read_retained_record(current, **arguments)
    assert old.read_bytes() == original


def test_builder_original_identity_is_explicit_inspection_only_and_js_is_source_literal():
    source = _payload()
    before = deepcopy(source)
    current = normalize_xfdtd_project_payload(source)
    retained = normalize_xfdtd_project_payload(source, legacy_read_only=True)
    assert source == before
    original_bytes = json.dumps(dict(retained.canonical_payload), ensure_ascii=True,
        allow_nan=False, sort_keys=True, separators=(',', ':')).encode()
    assert retained.payload_sha256 == hashlib.sha256(original_bytes).hexdigest()
    assert retained.binding_format == 'legacy-json-read-only/1'
    assert current.payload_sha256 != retained.payload_sha256
    assert current.canonical_payload == retained.canonical_payload
    assert _js('铜 😀 "line"\nC:\\path') == '"\\u94dc \\ud83d\\ude00 \\"line\\"\\nC:\\\\path"'


def test_skill_cli_emits_yaml_from_injected_readonly_backend(tmp_path, monkeypatch, capsys):
    import importlib.util
    from metaclaw_core.yaml_io import dumps, loads
    source = Path(__file__).resolve().parents[2]/'skills/remcom-xfdtd/scripts/xfdtd_case.py'
    spec = importlib.util.spec_from_file_location('xfdtd_yaml_cli_fixture', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected = {'schema': 'metaclaw.remcom-xfdtd.preflight/v2', 'encoding': ENCODING,
                'status': 'fixture', 'claims': {'process_launched': False}}
    monkeypatch.setattr(module, '_load_metaclaw', lambda root: (
        lambda project: deepcopy(expected), None, None, dumps))
    assert module.main(['--repository', str(tmp_path), 'inspect',
                        '--project', str(tmp_path/'fixture.xf')]) == 0
    result = loads(capsys.readouterr().out)
    assert result == {**expected, 'requested_domain': 'near-field', 'skill_key': 'remcom_xfdtd_nearfield'}
