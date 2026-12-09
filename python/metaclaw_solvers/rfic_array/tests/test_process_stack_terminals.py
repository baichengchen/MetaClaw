import ast
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import process_stack,process_terminals

ROOT=Path(__file__).resolve().parents[4]
SOURCE=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


def stack():
    if not SOURCE.is_dir():pytest.skip('Pinned PDK unavailable')
    return process_stack.manifest(SOURCE)


def test_cross_section_expression_cannot_execute_code():
    with pytest.raises(ValueError):process_stack._arithmetic(ast.parse('__import__("os")',mode='eval').body,{})


def test_official_mim_via_layer_elevations_and_separate_material_scope():
    value=stack();layers={v['name']:v for v in value['layers']}
    assert layers['Metal1']['z_min_m']==pytest.approx(1.04e-6)
    assert layers['TopMetal2']['z_min_m']==pytest.approx(11.23e-6)
    assert layers['MIM_dielectric']['z_min_m']==pytest.approx(5.58e-6)
    assert layers['MIM_dielectric']['thickness_m']==pytest.approx(40e-9)
    assert layers['MIM']['z_min_m']==pytest.approx(5.62e-6)
    assert layers['MIM']['thickness_m']==pytest.approx(150e-9)
    assert layers['Vmim']['z_min_m']==pytest.approx(5.77e-6)
    assert layers['Vmim']['thickness_m']==pytest.approx(660e-9)
    assert layers['Vmim']['gds_layer']==129
    assert layers['MIM']['material'] is None
    assert value['substrate']['thickness_m'] is None
    assert any(r['layer']=='MIM' for r in value['academy_comparison'])
    assert len(process_stack.drawing_layers(value,36,0))==2
    assert process_stack.drawing_layers(value,134,2)==[]


def test_missing_actual_pin_contact_fails_instead_of_nearest_conductor():
    pya=pytest.importorskip('pya');kl=pya.Layout();kl.dbu=.001;c=kl.create_cell('bad')
    c.shapes(kl.layer(8,0)).insert(pya.Box(0,0,500,1000))
    with pytest.raises(ValueError,match='fully covered'):
        process_terminals._contact(kl,c,[[0,0],[1,0],[1,1],[0,1]],8)


def test_actual_phase_line_ports_follow_vertical_delay_path_and_faces():
    pytest.importorskip('pya');value=stack()
    folder=ROOT/'research/artifacts/rfic-array4x4-process-design-20261002/pilot-02/process_master_001'
    if not folder.is_dir():pytest.skip('Retained physical phase candidate absent')
    manifest=yaml_io.read_yaml(folder/'phase-cell-manifest.yaml')
    ports=process_terminals.line_characterization_ports(manifest,value,gds_file=folder/'phase-cell.gds')
    assert [p['reference_plane']['normal'] for p in ports]==[[-1,0,0],[1,0,0],[0,-1,0],[0,-1,0]]
    for port in ports:
        assert port['integration_path_m'][0][2]==pytest.approx(1.46e-6)
        assert port['integration_path_m'][1][2]==pytest.approx(11.23e-6)
        assert port['solver_admission']=='blocked'
    manifest['lines'][0]['centerline_m'][0]=[.1,.1]
    with pytest.raises(ValueError,match='actual signal/return'):
        process_terminals.line_characterization_ports(manifest,value,gds_file=folder/'phase-cell.gds')
