from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import physical_components as physical


def test_real_pdk_device_pins_lines_and_ownership(phase_request,tmp_path):
    pytest.importorskip('pya')
    pytest.importorskip('cni.dlo')
    root=Path(__file__).resolve().parents[4]
    source=root/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    if not source.is_dir(): pytest.skip('Pinned PCell sources not installed')
    manifest=physical.build_phase_cell(phase_request,tmp_path/'cell',pdk_source=source)
    scene=yaml_io.read_yaml(tmp_path/'cell/phase-cell-scene.yaml')
    assert len(manifest['devices'])==8 and len(manifest['terminals'])==32
    assert {p['terminal'] for p in manifest['terminals']}=={'D','G','S','TIE'}
    assert len({p['id'] for p in manifest['terminals']})==32
    assert len(manifest['ports'])==4
    for port in manifest['ports']:
        assert port['integration_path_m'][0][:2]==port['integration_path_m'][1][:2]
        assert port['integration_path_m'][0][2]<port['integration_path_m'][1][2]
    assert manifest['qualification']['physical_rf'] is False
    assert manifest['connectivity']['status']=='incomplete'
    assert len(manifest['connectivity']['unresolved_connections'])==32
    assert len(scene['flattened_shapes'])>100
    assert any(s['external_em_included'] for s in scene['flattened_shapes'])
    assert all(not s['external_em_included'] for s in scene['flattened_shapes'] if s['ownership']=='compact_model')
    assert len([s for s in scene['flattened_shapes'] if s['ownership']=='passive_em'])==4
    assert manifest['lines'][1]['length_m']>manifest['lines'][0]['length_m']


def test_undersized_phase_floorplan_is_rejected(phase_request,tmp_path):
    pytest.importorskip('pya'); pytest.importorskip('cni.dlo')
    root=Path(__file__).resolve().parents[4]
    source=root/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    if not source.is_dir(): pytest.skip('Pinned PCell sources not installed')
    phase_request['parameters']['reference_length_um']=20
    with pytest.raises(ValueError,match='floorplan'):
        physical.build_phase_cell(phase_request,tmp_path/'cell',pdk_source=source)
