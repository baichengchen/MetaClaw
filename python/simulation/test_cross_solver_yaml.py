"""Owned cross-adapter format checks, without adapters or optional runtimes."""
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from simulation.validation import cross_solver, report_storage


def test_current_fixture_wins_and_report_alias_preserves_original(tmp_path, monkeypatch):
    fixtures=tmp_path/'fixtures';fixtures.mkdir()
    (fixtures/'sample.simir.json').write_text('{"source":"original"}',encoding='utf-8')
    current=fixtures/'sample.simir.yaml'
    current.write_text('source: current\n',encoding='utf-8')
    original=tmp_path/'report.json';raw=b'{"old":true}\n';original.write_bytes(raw)
    monkeypatch.setattr(cross_solver,'_available_adapters',lambda: [])
    monkeypatch.setattr(cross_solver,'_environment_summary',lambda: {'fixture':True})
    seen=[]
    def validate(path, *args, **kwargs):
        seen.append(path)
        return {'status':'fixture','source':cross_solver._read_data(path)}
    monkeypatch.setattr(cross_solver,'_validate_fixture',validate)
    result=cross_solver.run_cross_solver_validation(fixtures_dir=fixtures,output_dir=tmp_path/'out',report_path=original,clean_output=False)
    assert result['fixture_count']==1 and seen==[current]
    assert result['fixtures'][0]['source']=={'source':'current'}
    assert Path(result['report_path'])==tmp_path/'report.yaml'
    assert report_storage.read_report(original)==result
    assert original.read_bytes()==raw


def test_yaml_artifact_rejects_duplicates_and_fixture_does_not_fall_back(tmp_path,monkeypatch):
    fixture=tmp_path/'sample.simir.yaml'
    fixture.write_text('value: 1\nvalue: 2\n',encoding='utf-8')
    fixture.with_suffix('.json').write_text('{"value":1}',encoding='utf-8')
    with pytest.raises(ValueError,match='Duplicate'):
        cross_solver._validate_artifact_file(fixture,'application/yaml')
    result=cross_solver._validate_fixture(fixture,[],tmp_path,load_sionna_scene=False)
    assert result['status']=='invalid_yaml' and result['artifact_failures']


def test_report_discovery_uses_current_without_relabeling_original(tmp_path):
    path=tmp_path/'cross_solver_latest.json'
    path.write_text('{"success":false}',encoding='utf-8')
    assert report_storage.is_report_path(path)
    assert report_storage.read_report(path)=={'success':False}
    report_storage.write_report(path,{'success':True})
    assert report_storage.preferred_report_path(path)==path.with_suffix('.yaml')
    assert path.read_text(encoding='utf-8')=='{"success":false}'
