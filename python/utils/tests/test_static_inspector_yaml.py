"""Serialization-only fixtures; these do not scan repository files."""
import json
import hashlib
import pytest

from utils import pdf_dependency_audit


def test_original_inspection_is_read_only_and_current_record_is_strict(tmp_path):
    body = {'schema':pdf_dependency_audit.AUDIT_SCHEMA.replace('/2.0','/1.0'), 'synthetic_only':True}
    old = {**body, 'audit_sha256': hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(',',':')).encode()).hexdigest()}
    path=tmp_path/'original.json'; path.write_text(json.dumps(old),encoding='utf-8'); before=path.read_bytes()
    checked=pdf_dependency_audit.inspect_original_audit(path)
    assert checked['metadata_identity_valid'] and checked['read_only_original']
    assert not checked['current_sources_verified'] and not checked['removal_authorized']
    assert path.read_bytes()==before
    with pytest.raises(Exception,match='requires YAML'):
        pdf_dependency_audit._read_audit(path)
    current=tmp_path/'current.yaml'
    pdf_dependency_audit._atomic_write_create_only(current, {'schema':pdf_dependency_audit.AUDIT_SCHEMA, 'encoding':pdf_dependency_audit.ENCODING})
    assert pdf_dependency_audit._read_audit(current)['encoding']==pdf_dependency_audit.ENCODING
    with pytest.raises(FileExistsError):
        pdf_dependency_audit._atomic_write_create_only(current, {})
    current.write_text('schema: first\nschema: second\n', encoding='utf-8')
    with pytest.raises(Exception,match='valid UTF-8 YAML'):
        pdf_dependency_audit._read_audit(current)
