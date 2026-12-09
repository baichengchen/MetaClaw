"""Tiny current-storage/authority fixtures; no native or research campaign."""
from dataclasses import replace
from pathlib import Path
import pytest
import numpy as np

from metaclaw_core import yaml_io
from maxwell_certification import data_protocol as data
from maxwell_certification import dataset, pipeline, publication_suite, publication_gate
from maxwell_certification.fixtures import build_fixture_case


def small_case():
    case = build_fixture_case('waveguide', 0, dimension=16, constraint_count=2)
    return replace(case, candidates=case.candidates[:1])


def test_tiny_dataset_current_pair_and_original_mutation_refusal(tmp_path):
    case = small_case()
    public, private = tmp_path/'public', tmp_path/'private'
    identity = dataset.write_experiment_dataset([case], public_root=public, private_root=private, release_id='synthetic')
    loaded, replayed = dataset.load_experiment_dataset(public, private)
    assert replayed == identity and identity['encoding'] == data.ENCODING
    np.testing.assert_array_equal(loaded[0].reference_field, case.reference_field)
    np.testing.assert_array_equal(loaded[0].problem.operator, case.problem.operator)
    assert (public/'public-manifest.yaml').is_file()
    assert not (public/'public-manifest.json').exists()
    original = public/'public-manifest.json'; original.write_text('{}', encoding='utf-8')
    with pytest.raises(dataset.DatasetError, match='read-only'):
        dataset.load_experiment_dataset(public, private)
    assert original.read_bytes() == b'{}'


def test_current_report_and_attestation_are_bound_and_original_cannot_be_resigned(tmp_path, monkeypatch):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    # Scope is the storage/authority seam, not an agent-run source audit.
    source = {'schema':'synthetic-fixture-source/2', 'manifest_sha256':'a'*64}
    monkeypatch.setattr(pipeline, 'build_source_manifest', lambda: source)
    monkeypatch.setattr(pipeline, 'verify_source_manifest', lambda value: {'valid':value == source})
    case = build_fixture_case('waveguide', 0, dimension=16, constraint_count=2)
    report = pipeline.run_experiment_campaign([case], methods=('always_native',),
                                             max_workers=1, output_dir=tmp_path, write_figures=False)
    assert report['evaluation_count'] == 6
    assert yaml_io.read_yaml(tmp_path/'experiment-report.yaml') == report
    assert pipeline.verify_experiment_report(report)['valid']
    report['dataset_identity'] = {'schema':'metaclaw.maxwell-experiment-dataset-identity/2.0',
        'encoding':data.ENCODING, 'release_class':'repository_protocol_calibration','release_digest':'a'*64}
    report['report_sha256'] = data.identity({k:v for k,v in report.items() if k != 'report_sha256'})
    key = Ed25519PrivateKey.generate()
    args = dict(evaluator_id='synthetic', key_id='fixture', private_key=key,
                evidence_sha256_by_kind={kind:'b'*64 for kind in publication_gate.REQUIRED_EVIDENCE_KINDS})
    attestation = publication_gate.build_publication_attestation(report, **args)
    assert publication_gate.verify_publication_attestation(attestation, report, trusted_public_keys={'fixture':key.public_key()})['valid']
    gate = publication_gate.evaluate_publication_gate(report, attestation=attestation, trusted_public_keys={'fixture':key.public_key()})
    assert not gate['result_publication_authorized']
    original = {**report, 'schema':'metaclaw.maxwell-certification-experiment-report/1.0'}
    with pytest.raises(ValueError, match='re-signed'):
        publication_gate.build_publication_attestation(original, **args)


def test_current_suite_writer_and_current_validation(tmp_path):
    public, private = tmp_path/'public.yaml', tmp_path/'private.yaml'
    result = publication_suite.write_publication_suite(public, private, evaluator_seed='synthetic-fixture-only')
    assert result['valid']
    pub, priv = yaml_io.read_yaml(public), yaml_io.read_yaml(private)
    assert pub['encoding'] == priv['encoding'] == data.ENCODING
    assert publication_suite.validate_publication_suite(pub, priv)['valid']
    with pytest.raises(ValueError, match='YAML path'):
        publication_suite.write_publication_suite(tmp_path/'reject.json', private, evaluator_seed='synthetic-fixture-only')
