"""Synthetic inventory records only; no real result-tree scan or solver."""
from copy import deepcopy
import json  # Explicit original test fixture only.

import pytest
from scripts import result_artifacts as artifacts, yaml_data


def synthetic(tmp_path, monkeypatch):
    root=tmp_path/'results';root.mkdir()
    rows=[{'path':'fixture.bin','size_bytes':3,'sha256':'a'*64}]
    monkeypatch.setattr(artifacts,'inventory_tree',lambda *args,**kwargs:(deepcopy(rows),root))
    return root, artifacts.build_manifest(root,producer='synthetic.fixture',
        parameters={'integer':2**60,'flag':False,'text':'µm\nline'})


def test_current_manifest_publish_read_verify_compare_and_cli(tmp_path,monkeypatch,capsys):
    root,document=synthetic(tmp_path,monkeypatch)
    path=tmp_path/'manifest.yaml'
    artifacts.publish_manifest(root,path,document)
    assert artifacts.read_manifest(path)==document
    assert document['encoding']==artifacts.ENCODING
    assert artifacts.verify_manifest(root,path)['manifest_schema']==artifacts.SCHEMA
    assert all(value is False for value in document['claims'].values())
    with pytest.raises(artifacts.ArtifactManifestError,match='overwrite'):
        artifacts.publish_manifest(root,path,document)
    assert artifacts.main(['compare','--baseline-manifest',str(path),'--candidate-manifest',str(path)])==0
    comparison=yaml_data.loads(capsys.readouterr().out)
    assert comparison['schema']==artifacts.COMPARISON_SCHEMA and comparison['identical_inventory']
    assert comparison['baseline']['encoding']==artifacts.ENCODING
    output=tmp_path/'cli.yaml'
    assert artifacts.main(['create','--root',str(root),'--output',str(output),
        '--producer','synthetic.fixture','--parameters-yaml','count: 7'])==0
    assert yaml_data.loads(capsys.readouterr().out)['encoding']==artifacts.ENCODING
    assert artifacts.read_manifest(output)['parameters']=={'count':7}


def test_original_manifest_inspection_cannot_publish_or_inherit_current_identity(tmp_path,monkeypatch):
    root,current=synthetic(tmp_path,monkeypatch)
    original=deepcopy(current);original.pop('encoding');original['schema']=artifacts.legacy.SCHEMA
    original['inventory_sha256']=artifacts._inventory_sha256(original['files'],original=True)
    path=tmp_path/'original.json';path.write_text(json.dumps(original),encoding='utf-8')
    before=path.read_bytes()
    assert artifacts.read_manifest(path)==original
    assert artifacts.verify_manifest(root,path)['manifest_schema']==artifacts.legacy.SCHEMA
    with pytest.raises(artifacts.ArtifactManifestError,match='cannot be republished'):
        artifacts.publish_manifest(root,tmp_path/'new.yaml',original)
    with pytest.raises(artifacts.ArtifactManifestError,match='reseal'):
        artifacts.publish_manifest(root,path.with_suffix('.yaml'),current)
    comparison=artifacts.compare_manifests(original,current)
    assert comparison['baseline']['schema']==artifacts.legacy.SCHEMA
    assert comparison['candidate']['schema']==artifacts.SCHEMA
    assert comparison['identical_inventory'] and not comparison['identical_manifest']
    assert path.read_bytes()==before


def test_format_version_duplicate_and_path_mismatches_fail_without_fallback(tmp_path,monkeypatch):
    root,current=synthetic(tmp_path,monkeypatch)
    wrong=deepcopy(current);wrong['encoding']='unknown'
    with pytest.raises(artifacts.ArtifactManifestError):artifacts.validate_manifest_document(wrong)
    wrong=deepcopy(current);wrong['schema']=artifacts.legacy.SCHEMA
    with pytest.raises(artifacts.ArtifactManifestError):artifacts.validate_manifest_document(wrong)
    path=tmp_path/'bad.yaml';path.write_text('schema: first\nschema: second\n',encoding='utf-8')
    path.with_suffix('.json').write_text('{}',encoding='utf-8')
    with pytest.raises(artifacts.ArtifactManifestError):artifacts.read_manifest(path)
    wrongpath=tmp_path/'wrong.json';wrongpath.write_text(json.dumps(current),encoding='utf-8')
    with pytest.raises(artifacts.ArtifactManifestError,match='requires original'):
        artifacts.read_manifest(wrongpath)
    with pytest.raises(artifacts.ArtifactManifestError,match='require .yaml'):
        artifacts.publish_manifest(root,tmp_path/'output.json',current)
    with pytest.raises(artifacts.ArtifactManifestError,match='outside'):
        artifacts.publish_manifest(root,root/'inside.yaml',current)
