"""Format checks without real inventory, source audit or solver execution."""
from pathlib import Path
from types import SimpleNamespace
import pytest
from metaclaw_core import yaml_io
from scripts import skill_mirror_audit, remcom_environment_certification as remcom
from scripts import verify_scientific_research_kernels as kernels
from scripts import validate_fundamental_limits_registry as limits


def test_current_report_output_and_no_dispatch_on_invalid_path(tmp_path, monkeypatch, capsys):
    calls=[]
    monkeypatch.setattr(skill_mirror_audit, 'audit_skill_mirror', lambda *a, **k: {'schema':skill_mirror_audit.SCHEMA, 'accepted':True})
    assert skill_mirror_audit.main(['--repository',str(tmp_path),'--destination',str(tmp_path)]) == 0
    assert yaml_io.loads(capsys.readouterr().out)['schema'].endswith('/2.0')
    monkeypatch.setattr(remcom, 'inventory_wireless_insite_fixtures', lambda *a, **k: calls.append(1))
    assert remcom.main(['inventory','--root',str(tmp_path),'--output',str(tmp_path/'old.json')]) == 2
    assert calls == []
    assert yaml_io.loads(capsys.readouterr().err)['schema'].endswith('/v2')
    destination=tmp_path/'new.yaml'
    kernels._atomic_write(destination, {'schema':kernels.SCHEMA})
    assert yaml_io.read_yaml(destination)['schema'].endswith('/2.0')
    with pytest.raises(FileExistsError):
        kernels._atomic_write(destination, {'overwritten':True})


def test_current_catalog_rejects_old_path_and_duplicate_keys(tmp_path):
    with pytest.raises(ValueError, match='YAML2'):
        limits._load_json(tmp_path/'old.json')
    path=tmp_path/'current.yaml'
    path.write_text('a: 1\na: 2\n',encoding='utf-8')
    with pytest.raises(ValueError):
        limits._load_json(path)
    path.write_text('schema: metaclaw.fundamental-limits-seed-registry/2.0\n',encoding='utf-8')
    assert limits._load_json(path)['schema']==limits.SCHEMA
