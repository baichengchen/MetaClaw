"""Source-only regressions; no PCell, extraction, native circuit or RF launch."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import pytest
from metaclaw_solvers.rfic_array import whitebox_sources as sources, physical_components as physical

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
CASE=ROOT/'research/artifacts/rfic-whitebox-v2-20261002/worker-06/geometry'

@pytest.fixture
def retained():
    if not (CASE/'project.json').exists():pytest.skip('Retained worker06 source unavailable')
    return json.loads((CASE/'project.json').read_text()),json.loads((CASE/'geometry-projection.json').read_text())

def test_hbt_metal_pins_do_not_complete_four_terminal_model(retained):
    project,projection=retained
    result=sources.build_sources(project,pdk_source=PDK,component_ids=['pa_ch_00'],layout_projection=projection,recipe_variant='historical_fixture')
    hbt=result['cells'][0]['devices'][0]
    assert hbt['connections']['bn']=='SUBSTRATE'
    assert hbt['layout_ref']['status']=='unresolved'

def test_misbound_body_pin_is_not_mapped(retained):
    project,projection=retained
    instance=next(x for x in projection['instances'] if x['component_id']=='pc_ch_00')
    pin=next(t for t in instance['terminals'] if t['id']=='pc_ch_00.m_in_ref_ser.TIE')
    pin['circuit_binding']['net']='WRONG_NET'
    result=sources.build_sources(project,pdk_source=PDK,component_ids=['pc_ch_00'],layout_projection=projection,recipe_variant='historical_fixture')
    assert result['cells'][0]['devices'][0]['layout_ref']['status']=='unresolved'

def test_correct_explicit_mos_body_correspondence_still_maps(retained):
    project,projection=retained
    result=sources.build_sources(project,pdk_source=PDK,component_ids=['pc_ch_00'],layout_projection=projection,recipe_variant='historical_fixture')
    assert result['cells'][0]['devices'][0]['layout_ref']['status']=='mapped'

def test_canonical_finger_edit_rejected_before_source_or_layout_mismatch(retained):
    from metaclaw_core import rfdesign
    from metaclaw_solvers.rfic_array.component_mapping import candidate_transaction
    project,_=retained
    edited=rfdesign.apply_transaction(project,candidate_transaction(project,'pc_ch_00',
        {'series_fingers':7},idempotency_key='finger_agreement_test'))['project']
    with pytest.raises(ValueError,match='model/PCell width mismatch'):
        sources.build_sources(edited,pdk_source=PDK,component_ids=['pc_ch_00'],recipe_variant='historical_fixture')

def test_model_pin_permutation_rejected_at_binding(tmp_path):
    copied=tmp_path/'libs.tech/klayout/python/sg13g2_pycell_lib'
    shutil.copytree(PDK/'ihp',copied/'ihp',ignore=shutil.ignore_patterns('__pycache__'))
    models=copied.parents[2]/'ngspice/models';models.mkdir(parents=True)
    for name in ('sg13g2_hbt_mod.lib','sg13g2_moslv_mod.lib','resistors_mod.lib','capacitors_mod.lib'):
        shutil.copyfile(PDK.parents[2]/'ngspice/models'/name,models/name)
    path=models/'resistors_mod.lib'
    path.write_text(path.read_text(encoding='latin1').replace('.subckt rhigh 1 2 bn','.subckt rhigh 1 bn 2'),encoding='latin1')
    with pytest.raises(ValueError,match='signature differs: rhigh'):
        sources.primitive_bindings(copied)

def test_per_finger_grid_never_silently_changes_circuit_width():
    # Independent expected answer: 40/7 um truncates to 5.710 um/finger on
    # the documented 5 nm source grid, giving only 39.970 um total.
    with pytest.raises(ValueError,match='39.97'):
        physical.mos_parameter_agreement(PDK,40.,.13,7)
    result=physical.mos_parameter_agreement(PDK,44.,.13,8)
    assert result['drawn_finger_width_um']==5.5
    assert result['drawn_total_width_um']==44.

def test_body_recognition_is_separate_from_metal_access():
    result=physical.body_interface(PDK,'npn13G2')
    assert result['compact_terminal']=='bn'
    assert result['extraction_terminal']=='S'
    assert result['recognition_region']=='npn_sub'
    assert result['pcell_default_node']=='sub!'
    assert result['intended_node']=='SUBSTRATE'
    assert result['physical_access_verified'] is False
    assert result['extraction_executed'] is False
    assert result['implicit_net_merge_enabled'] is False
    resistor=physical.body_interface(PDK,'rhigh')
    assert resistor['extraction_terminal']=='rhigh_sub'
    assert resistor['recognition_region']=='rhigh_sub'


@pytest.mark.parametrize('mirror,expected',[(False,[[7,22],[7,24],[5,24]]),(True,[[13,22],[13,24],[15,24]])])
def test_rotated_mirrored_terminal_keeps_identity(mirror,expected):
    pya=pytest.importorskip('pya')
    from metaclaw_solvers.rfic_array.process_terminals import transform_terminal
    # Independent hand calculation: mirror x maps (x,y)->(x,-y), then
    # counterclockwise90 maps to (y,x); otherwise (-y,x); translate(10,20).
    pin={'terminal':'TIE','polygon_um':[[2,3],[4,3],[4,5]],'anchor_um':[4,3],
         'position_3d_m':[4e-6,3e-6,1.04e-6]}
    result=transform_terminal(pin,component_id='pc_ch_00',device_id='m_in_ref_ser',
        transform=pya.DTrans(1,mirror,10,20),circuit_binding={'pin':'b','net':'0'})
    assert result['polygon_um']==expected
    assert result['anchor_um']==expected[1]
    assert result['id']=='pc_ch_00.m_in_ref_ser.TIE'
    assert result['circuit_binding']=={'pin':'b','net':'0','physical_net_verified':False}


def test_fresh_static_candidate_aligns_metadata_but_keeps_ten_body_accesses_open():
    from metaclaw_core import yaml_io
    folder=ROOT/'research/artifacts/rfic-rigorous-continuation-03-20261002/body-binding/geometry-01/geometry'
    if not folder.exists():pytest.skip('Fresh bounded static regeneration absent')
    candidate=json.loads((folder/'process-geometry.json').read_text())
    manifests=[m['manifest'] for m in candidate['masters'].values()]
    amplifier=next(m for m in manifests if 'device' in m)
    phase=next(m for m in manifests if 'gate_resistors' in m)
    assert amplifier['device']['pcell_parameters']['bn']=='SUBSTRATE'
    resistor=next(m for m in amplifier['matching_cells'] if m['circuit_instance_id']=='R1')
    assert resistor['parameters']['bn']=='SUBSTRATE'
    assert all(r['parameters']['bn']=='SUBSTRATE' for r in phase['gate_resistors'])
    assert len(amplifier['unresolved_terminals'])==2
    assert len(phase['unresolved_terminals'])==8
    result=yaml_io.read_yaml(folder.parent/'result.yaml')['result']
    assert result['summary']['routing']['missing_device_terminal_count']==10
    assert result['summary']['routing']['open_net_count']==19
    assert result['physical_qualified'] is False
