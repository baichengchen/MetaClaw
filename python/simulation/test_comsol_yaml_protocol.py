"""COMSOL owned-document pairing; fixtures never execute COMSOL or certification."""
from pathlib import Path
import pytest
from metaclaw_core.yaml_io import dumps, loads
from metaclaw_core.source_literal import java_string_literal
from modules import comsol_integration as integration
from modules import comsol_project_builder as builder
from modules import comsol_canonical_projector as projector
from test_comsol_project_builder import _payload
from test_comsol_integration import _problem, _installation
from test_comsol_canonical_projector import _selection_driven_model


@pytest.mark.parametrize(('source', 'expected'), [
    ('a"\\\n\t', '"a\\"\\\\\\n\\t"'),
    ('磁😀', '"\\u78c1\\ud83d\\ude00"'),
    ('\x00\x1f', '"\\u0000\\u001f"'),
])
def test_java_literal_is_source_encoding_not_data_serialization(source, expected):
    assert java_string_literal(source) == expected
    assert integration._java_string(source) == expected


def test_java_literal_rejects_malformed_unicode():
    with pytest.raises(ValueError, match='Unicode'):
        java_string_literal('\ud800')


def test_fresh_and_original_project_bindings_are_explicit_and_separate(tmp_path):
    payload = _payload()
    current = builder.normalize_comsol_project_payload(payload)
    original = builder.normalize_comsol_project_payload(payload, binding_format=builder.LEGACY_PROJECT_BINDING)
    assert current.canonical_payload == original.canonical_payload
    assert loads(current.canonical_yaml) == current.canonical_payload
    assert current.legacy_canonical_json is None
    assert original.canonical_yaml is None
    assert loads(original.legacy_canonical_json) == original.canonical_payload
    assert current.payload_sha256 != original.payload_sha256
    with pytest.raises(ValueError, match='Unknown'):
        builder.normalize_comsol_project_payload(payload, binding_format='unknown')
    for name, binding, suffix in [('current', builder.COMSOL_PROJECT_BINDING, '.yaml'), ('original', builder.LEGACY_PROJECT_BINDING, '.json')]:
        source, manifest_path, contract, _ = builder.write_comsol_project_java(payload, output_directory=tmp_path / name, binding_format=binding)
        manifest = loads(manifest_path.read_bytes())
        assert manifest_path.suffix == suffix
        assert manifest['payload_sha256'] == contract.payload_sha256
        assert contract.payload_sha256 in source.read_text()
        assert manifest.get('storage_schema') == ('metaclaw.comsol.project-manifest/2' if name == 'current' else None)
        assert manifest.get('payload_binding_format') == (binding if name == 'current' else None)


def test_fresh_canonical_projector_pairs_builder_and_normalization(tmp_path):
    from canonical_skill_source_certification import _normalized_text_bytes
    from validation.canonical_advertised_capability_conformance import _emitted_source_witness
    result = projector.write_canonical_comsol_project(_selection_driven_model(), output_directory=tmp_path)
    assert result['builder_payload_binding_format'] == builder.COMSOL_PROJECT_BINDING
    path = Path(result['artifacts']['contract_manifest']['path'])
    assert path.name == 'metaclaw_project.mph.contract.yaml'
    normalized, operations = _normalized_text_bytes(path, tmp_path, path.name)
    assert loads(normalized)['encoding'] == builder.COMSOL_DATA_ENCODING
    assert any('embedded_source_digest' in item for item in operations)
    witness = _emitted_source_witness(solver='comsol', projection=result, summary=result, features=[], case_root=tmp_path)
    assert witness['source_binding_verified'] is True


def test_engine_reads_yaml_without_flattening_and_clears_failed_preparation(tmp_path):
    problem = _problem()
    path = tmp_path / 'problem.yaml'
    path.write_text(dumps(problem), encoding='utf-8')
    backend = integration.ComsolEngineBackend(installation=_installation(tmp_path / 'COMSOL62', '6.2'))
    result = backend.model('comsol_multiphysics', {'problem_yaml_path': str(path)}, lambda _: None)
    assert result['success'] is True
    assert result['problem_document_encoding'] == 'yaml-v2'
    assert backend._problem['parameters'] == problem['parameters']
    assert result['outcome_contract']['scientific_success'] is False
    path.write_text('problem_id: a\nproblem_id: b\n', encoding='utf-8')
    failure = backend.model('comsol_multiphysics', {'problem_yaml_path': str(path)}, lambda _: None)
    assert failure['failure']['category'] == 'invalid_problem_file'
    assert backend._problem is None
    assert backend._problem_document_sha256 is None


@pytest.mark.parametrize('values', [
    {'problem_yaml_path': 'a.yaml', 'problem_json_path': 'b.json'},
    {'problem_yaml_path': 'a.yaml', 'multiphysics_problem': {}},
    {'problem_yaml_path': True},
])
def test_problem_file_never_chooses_between_ambiguous_or_invalid_inputs(tmp_path, values):
    backend = integration.ComsolEngineBackend(installation=_installation(tmp_path / 'COMSOL62', '6.2'))
    result = backend.model('comsol_multiphysics', values, lambda _: None)
    assert result['success'] is False
    assert result['failure']['category'] in {'ambiguous_problem', 'invalid_problem_file'}
    assert backend._problem is None


def test_new_request_identity_rejects_lossy_types_and_old_authorization_format():
    assert integration._hash_mapping({'a': 3.0}) == integration._hash_mapping({'a': 3})
    with pytest.raises(ValueError):
        integration._hash_mapping({'a': Path('not-a-string')})
    with pytest.raises(ValueError, match='binding'):
        integration.ComsolNativeLaunchAuthorization(integration.COMSOL_REVIEWED_NATIVE_PROFILE_ID, *(['a' * 64] * 4), 'fixture', problem_binding_format='legacy-json-v1')


def test_certificate_storage_preserves_original_verification_without_recertifying(tmp_path, monkeypatch):
    import hashlib
    from modules import comsol_certification as c
    current = tmp_path / 'certificate.yaml'
    payload = {'schema': c.CERTIFICATE_SCHEMA, 'encoding': c.DATA_ENCODING,
               'certifier_version': c.CERTIFIER_VERSION, 'status': 'rejected'}
    c.write_immutable_yaml_bundle(current, payload)
    assert c.read_retained_certificate(current) == payload
    original = tmp_path / 'original.json'
    raw = b'{"schema":"metaclaw.comsol.adapter-certification-certificate/v1","certifier_version":"1.0.0","status":"rejected"}\n'
    original.write_bytes(raw)
    original.with_name(original.name + '.sha256').write_bytes((hashlib.sha256(raw).hexdigest() + '  original.json\n').encode('ascii'))
    monkeypatch.setattr(c, 'evaluate_campaign', lambda *_: pytest.fail('retained reading must not recertify'))
    assert c.read_retained_certificate(original)['schema'] == c.LEGACY_CERTIFICATE_SCHEMA
    assert original.read_bytes() == raw
    with pytest.raises(c.ImmutableOutputError, match='path'):
        c.write_immutable_yaml_bundle(tmp_path / 'new.json', payload)
    disguised = tmp_path / 'disguised.yaml'
    c.write_immutable_yaml_bundle(disguised, {'schema': c.LEGACY_CERTIFICATE_SCHEMA, 'certifier_version': '1.0.0'})
    with pytest.raises(c.CertificationInputError, match='generation'):
        c.read_retained_certificate(disguised)


def test_certificate_capture_emits_versioned_yaml_using_only_stubbed_artifact_records(tmp_path, monkeypatch):
    from modules import comsol_certification as c
    monkeypatch.setattr(c, '_artifact_record', lambda root, relative, role: {'path': relative, 'bytes': 3, 'sha256': 'a' * 64})
    monkeypatch.setattr(c, '_implementation_hashes', lambda: {'certifier_source_sha256': 'b' * 64, 'comsol_integration_source_sha256': 'c' * 64})
    path = tmp_path / 'campaign.yaml'
    payload = c.capture_campaign(tmp_path, path)
    assert payload['schema'] == c.CAMPAIGN_SCHEMA
    assert payload['encoding'] == c.DATA_ENCODING
    assert loads(path.read_bytes()) == payload
    assert len(payload['mesh_levels']) == 3
    assert c._load_and_validate_manifest(path)[1] == payload


def test_invalid_request_binding_is_structured_before_discovery(tmp_path, monkeypatch):
    monkeypatch.setattr(integration, 'comsol_doctor', lambda **_: pytest.fail('invalid input must reject before discovery'))
    invalid = _problem()
    invalid['parameters']['bad'] = Path('not-a-string')
    result = integration.run_comsol_problem(invalid, tmp_path)
    assert result['failure']['category'] == 'invalid_problem'
    assert result['success'] is False
