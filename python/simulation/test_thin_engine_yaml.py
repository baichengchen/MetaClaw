"""No native calls: retained typed engine data and output allocation only."""
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from modules import nuhertz_integration as nuhertz
from modules import witwin_integration as witwin
from filterlib import hfss_firewall_containment as firewall


def test_create_only_current_engine_records(monkeypatch, tmp_path):
    monkeypatch.setattr(nuhertz, 'NUHERTZ_DESIGNS_DIR', tmp_path)
    data = {'schema':'metaclaw.nuhertz-lumped-filter-spec/v2','spec':{'order':3}}
    paths = [nuhertz._retain_design_spec_artifact('fixture', data) for _ in range(2)]
    assert paths[0] != paths[1]
    assert all(path.suffix == '.yaml' and yaml_io.read_yaml(path) == data for path in paths)
    target=tmp_path/'firewall.yaml'
    firewall._write_new_yaml(target, {'schema':firewall.SCHEMA, 'accepted':False})
    assert yaml_io.read_yaml(target)['schema'].endswith('/2.0')
    with pytest.raises((FileExistsError, PermissionError)):
        firewall._write_new_yaml(target, {})
    with pytest.raises(ValueError, match='requires YAML'):
        firewall._write_new_yaml(tmp_path/'old.json', {})
    assert not (tmp_path/'old.json').exists()
    assert witwin._owned_metadata({'points':(1, 2.0)}) == {'points':[1, 2.0]}
    with pytest.raises(ValueError, match='Unsupported WiTwin'):
        witwin._owned_metadata({'bad':Path('opaque')})
