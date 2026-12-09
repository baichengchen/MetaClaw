"""No source audit, native evidence, key creation or signing in these tests."""
import pytest
from metaclaw_core import yaml_io
from scientific_compiler import native_maxwell_external_handoff as handoff
from scientific_compiler import native_maxwell_external_campaign_kit as kit


def test_current_wire_preserves_integer_timestamps_and_rejects_old_paths(tmp_path):
    value={'schema':handoff.PRECOMMIT_SCHEMA,'timestamp_ns':1700000000000000001,'unicode':'α\nβ'}
    encoded=handoff.dump_canonical_json(value)
    assert encoded.startswith(b'# metaclaw.native-maxwell-yaml/2\n')
    assert handoff.load_strict_json(encoded)==value
    path=tmp_path/'record.yaml';path.write_bytes(encoded)
    assert handoff.load_strict_json(path)==value
    original=tmp_path/'original.json';original.write_text('{}',encoding='utf-8')
    with pytest.raises(handoff.NativeMaxwellExternalHandoffError):
        handoff.load_strict_json(original)
    with pytest.raises(handoff.NativeMaxwellExternalHandoffError):
        handoff.load_strict_json('field: 1\nfield: 2\n')


def test_original_authority_does_not_transfer_or_trigger_source_inspection(monkeypatch):
    def forbidden(*a,**k):
        pytest.fail('A current-generation rejection must precede source inspection')
    monkeypatch.setattr(handoff,'_isolated_pinned_module',forbidden)
    with pytest.raises(handoff.NativeMaxwellExternalHandoffError,match='current YAML2'):
        handoff._normalize_precommit({'schema':'metaclaw.native-maxwell-external-precommit/1.0'})
    with pytest.raises(handoff.NativeMaxwellExternalHandoffError,match='no reviewed'):
        handoff._pinned_benchmark_module()
    with pytest.raises(handoff.NativeMaxwellExternalHandoffError,match='no reviewed'):
        kit._pinned_repo_sources()
    assert 'native-maxwell-report.json' in kit.FORBIDDEN_KIT_BASENAMES
    assert 'native-maxwell-report.yaml' in kit.FORBIDDEN_KIT_BASENAMES
