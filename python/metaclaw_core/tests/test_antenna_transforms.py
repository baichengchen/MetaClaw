"""Physical transform and actual shared-lowering checks; no solve or RF claim."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from metaclaw_core.antenna_transforms import transform_antenna_geometry, validate_transform
from metaclaw_solvers.workspace_geometry import lower_scene, candidate_mask

CASES = json.loads((Path(__file__).parent/'fixtures'/'antenna-transform-cases.json').read_text())


def scene():
    # Byte-identical copy of the archived Python HARP solver's free-space example (HARP-033).
    return json.loads((Path(__file__).parent/'fixtures'/'free_space_port.json').read_text())


@pytest.mark.parametrize('case', CASES, ids=lambda case: case['name'])
def test_exact_geometry_reaches_shared_yee_lowering(case):
    original = scene()
    frozen = deepcopy(original)
    transformed = transform_antenna_geometry(original, case['operation'])
    left = next(c for c in transformed['conductors'] if c['id'] == 'left')
    assert left['bounds_m'] == pytest.approx(case['left_bounds_m'], abs=1e-15)
    assert len(transformed['conductors']) == case['conductor_count']
    lowered = lower_scene(transformed, port_convention='positive_to_negative')
    assert lowered['scene'] == transformed
    assert lowered['grid_cells'] == 8000
    assert lowered['port']['axis'] == case['port_axis']
    assert len(lowered['port']['source_edges']) == 4
    assert len(lowered['fixed_pec_edges']) == 14
    mask = candidate_mask(lowered, {'id': 'changed', 'conductor_ids': transformed['initial_conductor_ids']})
    assert any(mask)
    assert original == frozen and transformed['revision'] == original['revision']
    # The signed voltage integral remains exactly the physical 2 mm gap.
    assert abs(sum(lowered['port']['voltage_weights_m'])) == pytest.approx(.002)


@pytest.mark.parametrize('case', CASES, ids=lambda case: case['name'])
def test_transformed_geometry_reaches_canonical_hfss_input(case):
    from simulation.simir.antenna_scene import build_antenna_scene
    transformed = transform_antenna_geometry(scene(), case['operation'])
    result = build_antenna_scene({'scene': transformed, 'candidate': {'id': 'changed', 'conductor_ids': transformed['initial_conductor_ids']}}, created_at='2026-10-08T00:00:00.000Z')
    assert result['request']['scene'] == transformed
    assert not result['solver_execution_verified']
    waveform = result['simir']['excitations'][0]['waveform']
    assert waveform['integration_line']['start'] == [n*1000 for n in transformed['ports'][0]['integration_line_m'][0]]
    assert waveform['integration_line']['end'] == [n*1000 for n in transformed['ports'][0]['integration_line_m'][1]]


@pytest.mark.parametrize('operation,reason', [
    ({'kind':'move','object_ids':['positive'],'include_port':False,'offset_m':[0,0,.001]}, 'together'),
    ({'kind':'move','object_ids':['positive'],'include_port':True,'offset_m':[0,0,.001]}, 'together'),
    ({'kind':'linear-array','object_ids':['positive'],'include_port':False,'offset_m':[0,0,.001],'copies':1}, 'multiport'),
    ({'kind':'move','object_ids':['left'],'include_port':False,'offset_m':[0,0,.0005]}, 'mesh node'),
    ({'kind':'move','object_ids':['left'],'include_port':False,'offset_m':[0,0,.007]}, 'PML'),
    ({'kind':'move','object_ids':['left'],'include_port':False,'offset_m':[.004,0,0]}, 'source gap'),
    ({'kind':'move','object_ids':['missing'],'include_port':False,'offset_m':[0,0,.001]}, 'no longer'),
])
def test_invalid_transforms_fail_atomically(operation, reason):
    original = scene()
    frozen = deepcopy(original)
    with pytest.raises(ValueError, match=reason):
        transform_antenna_geometry(original, operation)
    assert original == frozen


def test_diagonal_material_axes_rotate_without_changing_other_assignments():
    original = scene()
    original['materials'] = [{'id':'anisotropic','epsilon_r_diagonal':[2,3,4],'mu_r_diagonal':[1,2,3],'loss':{'kind':'conductivity','sigma_s_m':0}}]
    original['dielectrics'] = [
        {'id':'rotated','material_id':'anisotropic','bounds_m':[-.004,-.002,-.003,-.001,-.002,-.001]},
        {'id':'untouched','material_id':'anisotropic','bounds_m':[-.004,-.002,-.003,-.001,-.004,-.003]}]
    op = {'kind':'rotate','object_ids':['rotated'],'include_port':False,'axis':'z','origin_m':[0,0,0],'quarter_turns':1}
    output = transform_antenna_geometry(original, op)
    assert output['materials'][0] == original['materials'][0]
    assert output['materials'][1]['epsilon_r_diagonal'] == [3,2,4]
    assert output['materials'][1]['mu_r_diagonal'] == [2,1,3]
    assert output['dielectrics'][0]['material_id'] == 'anisotropic-copy1'
    assert output['dielectrics'][1] == original['dielectrics'][1]


def test_array_membership_names_and_overlap_refusal():
    output = transform_antenna_geometry(scene(), CASES[-1]['operation'])
    assert output['initial_conductor_ids'] == ['left','left-copy1','left-copy2']
    assert output['conductors'][-1]['bounds_m'][4:] == [.002,.002]
    original = scene()
    original['materials'] = [{'id':'m','epsilon_r':2,'mu_r':1,'loss':{'kind':'conductivity','sigma_s_m':0}}]
    original['dielectrics'] = [{'id':'volume','material_id':'m','bounds_m':[-.004,.004,-.003,.003,-.004,-.002]}]
    with pytest.raises(ValueError, match='overlap'):
        transform_antenna_geometry(original, {'kind':'linear-array','object_ids':['volume'],'include_port':False,'offset_m':[0,0,.001],'copies':1})


@pytest.mark.parametrize('patch', [{'quarter_turns': 1.5}, {'quarter_turns': True}, {'quarter_turns':4}, {'axis':'arbitrary'}, {'origin_m':[0,float('nan'),0]}, {'unknown':1}])
def test_closed_bounded_operation(patch):
    operation = deepcopy(CASES[3]['operation'])
    operation.update(patch)
    with pytest.raises(ValueError):
        validate_transform(operation)
