"""Storage-generation fixtures only; no model, training, native or torch work."""
from dataclasses import replace
from pathlib import Path
import h5py
import numpy as np
import pytest
from metaclaw_core import yaml_io
from distillation import dataset as d
from distillation.dataset_legacy import canonical_json
from distillation.comsol_runner import ComsolDatasetRunner
from test_dataset import _sample


def _original_store(root: Path):
    root.mkdir()
    (root / 'shards').mkdir()
    (root / 'splits').mkdir()
    sample = replace(_sample(3), binding_format=d.LEGACY_BINDING)
    sample_id = sample.resolved_sample_id
    shard = root / 'shards/shard-000000.h5'
    record = d._sample_index_record(sample, shard='shards/shard-000000.h5', completed_at='2026-01-01T00:00:00Z')
    with h5py.File(shard, 'w') as handle:
        handle.attrs['schema_version'] = d.LEGACY_DATASET_SCHEMA_VERSION
        handle.attrs['dataset_id'] = 'retained-fixture'
        handle.attrs['complete'] = True
        group = handle.create_group('samples').create_group(sample_id)
        for name in ('geometry_family', 'template_id', 'template_version'):
            group.attrs[name] = getattr(sample, name)
        group.attrs['sample_id'] = sample_id
        group.attrs['complete'] = True
        for name in ('problem', 'provenance', 'fidelity', 'requested_fidelity', 'scalars', 'metadata'):
            d._write_text_dataset(group, name + '_json', canonical_json(getattr(sample, name)))
        d._write_text_dataset(group, 'identity_inputs_json', canonical_json(sample.fingerprint_inputs))
        d._write_text_dataset(group, 'index_json', canonical_json(record))
        d._write_hdf5_value(group, 'inputs', sample.inputs)
        d._write_hdf5_value(group, 'outputs', sample.outputs)
    entry = {'shard_id': shard.stem, 'path': 'shards/' + shard.name, 'sample_ids': [sample_id],
             'sample_count': 1, 'size_bytes': shard.stat().st_size, 'sha256': d._sha256_file(shard), 'complete': True}
    manifest = {'schema_version': d.LEGACY_DATASET_SCHEMA_VERSION, 'dataset_id': 'retained-fixture',
                'shards': [entry], 'sample_count': 1, 'failure_count': 0, 'splits': {}, 'next_shard_index': 1}
    (root / 'manifest.json').write_text(canonical_json(manifest), encoding='utf-8')
    (root / 'scalar_index.jsonl').write_text(canonical_json(record) + '\n', encoding='utf-8')
    (root / 'failures.jsonl').write_text('', encoding='utf-8')
    for split in ('train', 'validation', 'test'):
        selected = split == 'train'
        payload = {'schema_version': d.LEGACY_DATASET_SCHEMA_VERSION, 'dataset_id': 'retained-fixture',
                   'split': split, 'sample_count': int(selected), 'group_count': int(selected),
                   'sample_ids': [sample_id] if selected else [],
                   'groups': [sample.geometry_family] if selected else []}
        payload['sha256'] = d._identity(payload, 'split', d.LEGACY_BINDING)
        (root / 'splits' / (split + '.json')).write_text(canonical_json(payload), encoding='utf-8')
    return sample


def test_fresh_metadata_is_yaml_and_binary_arrays_preserve_dtype_and_complex_values(tmp_path):
    store = d.DistillationDataset(tmp_path)
    sample = _sample(1)
    report = store.append([sample])
    assert not list(tmp_path.glob('*.json*'))
    manifest = yaml_io.read_yaml(store.manifest_path)
    assert manifest['schema_version'] == d.DATASET_SCHEMA_VERSION
    assert manifest['encoding'] == d.DATASET_BINDING
    with h5py.File(report.shard_paths[0], 'r') as handle:
        assert handle.attrs['encoding'] == d.DATASET_BINDING
        group = handle['samples'][sample.resolved_sample_id]
        assert 'problem_yaml' in group and 'problem_json' not in group
        assert yaml_io.loads(d._read_text_dataset(group['problem_yaml'])) == sample.problem
    result = store.load_sample(sample.resolved_sample_id)
    assert result.outputs['electric_field'].dtype == sample.outputs['electric_field'].dtype
    np.testing.assert_array_equal(result.outputs['electric_field'], sample.outputs['electric_field'])
    assert store.contains(sample.problem, template_id=sample.template_id, template_version=sample.template_version,
                          fidelity=sample.requested_fidelity, inputs=sample.fingerprint_inputs)
    records = store.index_records()
    records[0]['provenance']['backend'] = 'changed'
    assert store.index_records()[0]['provenance']['backend'] == 'comsol'


def test_original_store_read_only_preserves_bytes_and_fingerprint(tmp_path):
    root = tmp_path / 'original'
    original = _original_store(root)
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    store = d.DistillationDataset(root)
    assert store.read_only and store.schema_version == d.LEGACY_DATASET_SCHEMA_VERSION
    loaded = store.load_sample(original.resolved_sample_id)
    assert loaded.binding_format == d.LEGACY_BINDING
    assert loaded.resolved_sample_id == original.resolved_sample_id
    np.testing.assert_array_equal(loaded.outputs['temperature'], original.outputs['temperature'])
    assert store.contains(original.problem, template_id=original.template_id, template_version=original.template_version,
                          fidelity=original.requested_fidelity, inputs=original.fingerprint_inputs)
    assert store.validate_integrity().ok
    assert store.sample_ids('train') == [original.resolved_sample_id]
    assert store.sample_ids('test') == []
    for operation in (lambda: store.append([_sample(1)]), store.recover_orphan_shards,
                      store.build_grouped_splits,
                      lambda: store.record_failure(d.SimulationFailure('old', 'failure', 'retained', False, 'old')),
                      lambda: ComsolDatasetRunner(lambda *_: pytest.fail('backend must not run'), store, tmp_path / 'work')):
        with pytest.raises(d.DatasetValidationError, match='read-only'):
            operation()
    assert not (tmp_path / 'work').exists()
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def test_bad_current_manifest_does_not_fall_back_to_original(tmp_path):
    root = tmp_path / 'original'
    _original_store(root)
    (root / 'manifest.yaml').write_text('schema_version: one\nschema_version: two\n', encoding='utf-8')
    with pytest.raises(d.DatasetCorruptionError):
        d.DistillationDataset(root, create=False)


def test_new_store_rejects_old_identity_and_corrupt_generation(tmp_path):
    store = d.DistillationDataset(tmp_path)
    with pytest.raises(d.DatasetValidationError, match='generation'):
        store.append([replace(_sample(1), binding_format=d.LEGACY_BINDING)])
    report = store.append([_sample(1)])
    with h5py.File(report.shard_paths[0], 'r+') as handle:
        handle.attrs['encoding'] = 'unknown'
    with pytest.raises(d.DatasetCorruptionError, match='generation'):
        store.load_sample(_sample(1).resolved_sample_id)


@pytest.mark.parametrize('value', [{'a': float('inf')}, {1: 'not-string-key'}, {'a': object()}])
def test_new_metadata_refuses_lossy_types(value):
    with pytest.raises(d.DatasetValidationError):
        d.canonical_yaml(value)
