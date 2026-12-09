"""Tiny source-format fixtures; no generated corpus or native execution."""
import copy
import hashlib
import json

import pytest

from simulation.adapters.hfss_construction import data_protocol as data
from simulation.adapters.hfss_construction import generated_cohort as cohort
from simulation.adapters.hfss_construction import mesh_policy as mesh
from simulation.adapters.hfss_construction import scene_families as scenes
from simulation.test_hfss_construction_mesh_policy import source
from simulation.test_hfss_construction_generated_cohort import fixture, write


def test_tiny_scene_export_is_yaml_and_preserves_physical_generator(tmp_path, monkeypatch):
    # One in-memory geometry fixture, not the thousand-case corpus generator.
    scene = scenes.Scene('antenna-radiation', 'free_space_dipole', 0, 20260906,
                         None, copy.deepcopy(scenes.COPPER), 8e9, None)
    scenes._antenna(scene)
    case = scene.finish()
    assert scenes.VERSION == 'metaclaw.procedural-em-families/2'
    assert case['identity_encoding'] == data.ENCODING
    assert case['simir']['metadata']['procedural_generation']['version'] == scenes.VERSION
    assert case['simir']['metadata']['mesh_policy']['schema'] == mesh.SCHEMA
    before = copy.deepcopy(case)
    monkeypatch.setattr(scenes, 'generate_specs', lambda *a, **k: [case])
    monkeypatch.setattr(scenes, 'preflight', lambda *a, **k: {
        'schema': scenes.PREFLIGHT_SCHEMA, 'encoding': data.ENCODING,
        'passed': True, 'results': [], 'fixture_only': True})
    root = tmp_path/'tiny-fixture'
    manifest = scenes.write_dataset(root, {'materials': [], 'fixture_only': True})
    assert case == before
    raw = (root/'generation-manifest.yaml').read_bytes()
    assert not raw.startswith(b'{')
    assert data.loads(raw) == manifest
    _, restored = cohort.load_specs(root, cohort.sha(root/'generation-manifest.yaml'))
    assert restored == manifest
    assert data.loads((root/manifest['cases'][0]['input']['path']).read_bytes()) == case['simir']
    assert not list(root.rglob('*.json'))
    with pytest.raises(FileExistsError):
        scenes.write_dataset(root, {'materials': []})


def test_original_cohort_retention_is_readonly_and_bad_current_does_not_fallback(tmp_path):
    root, binding, bundle = fixture(tmp_path)
    _, original = cohort.load_specs(root, binding, original_readonly=True)
    assert original['schema'] == 'metaclaw.generated-em-dataset/1'
    with pytest.raises(ValueError, match='read-only'):
        cohort.plan_continuation(root, binding, bundle)
    current = root/'generation-manifest.yaml'
    current.write_text('schema: malformed\n', encoding='utf-8')
    with pytest.raises(ValueError, match='schema/encoding'):
        cohort.load_specs(root, cohort.sha(current), original_readonly=True)


def test_current_review_rejects_original_auditor_authority(tmp_path):
    _, _, bundle = fixture(tmp_path, current=True)
    audit = cohort.read_data(bundle['audit_path'])
    audit['rows'][0]['rf_audit'].pop('encoding')
    write(bundle['audit_path'], audit)
    with pytest.raises(ValueError, match='original auditor authority'):
        cohort.completed_reviews(bundle['root'], bundle['audit_path'],
            expected_manifest_sha256=bundle['manifest_sha256'],
            expected_audit_sha256=cohort.sha(bundle['audit_path']))


def test_mesh_current_identity_and_original_inspection_are_separate():
    original = source()
    derived, receipt = mesh.derive(original)
    assert data.loads(data.dumps(receipt)) == receipt
    assert receipt['schema'] == mesh.SCHEMA and receipt['encoding'] == data.ENCODING
    assert mesh.verify_applied_policy(derived)['operations']
    old_receipt = copy.deepcopy(receipt)
    old_receipt['schema'] = mesh.ORIGINAL_SCHEMA
    old_receipt.pop('encoding')
    old_receipt['source_canonical_sha256'] = hashlib.sha256(json.dumps(original, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    assert mesh.verify_original_source_binding(original, old_receipt)
    derived['metadata']['mesh_policy'] = old_receipt
    checked = mesh.inspect_original_policy(derived)
    assert checked['geometric_limits_verified'] and not checked['current_authorization_granted']
    with pytest.raises(ValueError, match='versioned'):
        mesh.verify_applied_policy(derived)
    changed = copy.deepcopy(original); changed['metadata']['id'] = 'changed'
    with pytest.raises(ValueError, match='binding differs'):
        mesh.verify_original_source_binding(changed, old_receipt)


def test_mesh_application_refuses_original_receipt_before_reading_project(tmp_path):
    from metaclaw_hfss.preparation.mesh_derivative import apply_mesh_derivative
    with pytest.raises(ValueError, match='Current mesh policy'):
        apply_mesh_derivative(tmp_path/'missing.aedt', 'a'*64,
                              {'schema': mesh.ORIGINAL_SCHEMA}, tmp_path/'never.aedt')
    assert not (tmp_path/'never.aedt').exists()
