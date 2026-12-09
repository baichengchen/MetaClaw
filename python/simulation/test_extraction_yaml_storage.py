"""Inert storage fixtures, no profile extraction or native work."""
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from simulation import extract_canonical as cli
from simulation.simir import skill_converter as converter


def test_current_extraction_pair_uses_yaml_and_rolls_back_failed_publish(tmp_path, monkeypatch):
    bundle = {'metadata': {'content_sha256': 'x' * 64}, 'simir': {'document': {'label': '铜', 'layers': [1, 2]}}}
    target = tmp_path / 'bundle.yaml'; sidecar = tmp_path / 'input.yaml'
    cli._atomic_write_artifacts(target, sidecar, bundle, tmp_path)
    assert yaml_io.read_yaml(target) == bundle
    assert yaml_io.read_yaml(sidecar) == bundle['simir']['document']
    assert not target.read_text(encoding='utf-8').startswith('{')
    old_bundle, old_sidecar = target.read_bytes(), sidecar.read_bytes()
    original_replace = Path.replace
    def fail_bundle(path, destination):
        if path.name.endswith('-bundle.tmp'):
            raise OSError('synthetic failed publication')
        return original_replace(path, destination)
    monkeypatch.setattr(Path, 'replace', fail_bundle)
    changed = {**bundle, 'simir': {'document': {'label': 'changed'}}}
    with pytest.raises(OSError, match='synthetic'):
        cli._atomic_write_artifacts(target, sidecar, changed, tmp_path)
    assert target.read_bytes() == old_bundle
    assert sidecar.read_bytes() == old_sidecar


def test_original_paths_and_schema_do_not_inherit_current_extraction(tmp_path):
    with pytest.raises(cli.CanonicalExtractionError, match='yaml'):
        cli._resolve_output(tmp_path, 'original.json', argument='--output')
    assert converter.validate_canonical_extraction({'schema': {'name': converter.EXTRACTION_SCHEMA_NAME, 'version': '1.0'}}) == ['Current extraction requires schema 2.0; original v1 evidence requires its retained verifier.']
    encoded = converter.canonical_yaml_bytes({'b': 2, 'a': 'µ'})
    assert encoded.startswith(b'# metaclaw.canonical-extraction-yaml/2\n')
    assert yaml_io.loads(encoded) == {'a': 'µ', 'b': 2}
    assert converter.load_canonical_extraction_schema()['properties']['schema']['properties']['version']['const'] == '2.0'
