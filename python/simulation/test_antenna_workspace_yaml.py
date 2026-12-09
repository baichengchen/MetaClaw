import pytest
from metaclaw_core import yaml_io
from simulation.antenna_workspace import AntennaWorkspace
from simulation.antenna_hfss import _write as write_hfss_record


def test_legacy_restart_receipt_is_preserved_and_invalid_yaml_never_falls_back(tmp_path):
    ident = 'a'*32
    root = tmp_path/ident
    root.mkdir()
    original = b'{"id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","status":"running","created_at":"old","candidates":[]}'
    legacy = root/'job.json'
    legacy.write_bytes(original)
    owner = AntennaWorkspace(tmp_path, adapters={}, default_model=lambda: None)
    assert owner.get(ident)['status'] == 'interrupted'
    current = root/'job.yaml'
    document = yaml_io.read_yaml(current)
    assert document['storage_schema'] == 'metaclaw.antenna-workspace-job/2'
    assert document['payload']['status'] == 'interrupted'
    assert legacy.read_bytes() == original
    current.write_text('storage_schema: unknown\npayload: {}\n', encoding='utf-8')
    reopened = AntennaWorkspace(tmp_path, adapters={}, default_model=lambda: None)
    with pytest.raises(KeyError):
        reopened.get(ident)
    assert legacy.read_bytes() == original


def test_hfss_record_is_yaml_create_only_without_native_execution(tmp_path):
    path = tmp_path/'hfss-input.yaml'
    value = {'schema': 'fixture', 'finite_value': 77.0, 'rows': [{'name': 'λ'}]}
    write_hfss_record(path, value)
    assert yaml_io.read_yaml(path) == value
    with pytest.raises(FileExistsError):
        write_hfss_record(path, {'replaced': True})
    with pytest.raises(ValueError, match='YAML'):
        write_hfss_record(tmp_path/'new.json', value)
