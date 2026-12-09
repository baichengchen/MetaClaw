"""Real native export parsing and negative controls, without solver imports."""
from copy import deepcopy
from pathlib import Path

import pytest

from metaclaw_solvers.rfic_inverse import hfss60_mesh_stats as subject
from metaclaw_solvers.rfic_inverse import hfss60_mesh_policy
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_mesh_policy import fixture

FIXTURES = Path(__file__).parent/'fixtures'/'hfss_mesh_stats'
PARTS = ['PLA_left', 'PLA_right', 'PLA_front', 'PLA_back', 'PLA_bottom', 'PLA_top',
         'Ground_bottom', 'Signal_front', 'Capacitive_plate', 'RadiatingSurface']


def bindings(parts=PARTS, phase=subject.PHASES[0]):
    return dict(project='cube', design='CubeAntenna', setup='AntennaSetup',
                expected_parts=parts, model_unit='mm', observation_phase=phase)


def source():
    return (FIXTURES/'cube_7339.mstat').read_text()


def test_real_retained_native_exports_exact_independent_counts_and_telemetry():
    first = subject.read_mesh_stats(FIXTURES/'cube_7339.mstat', **bindings())
    expected = dict(zip(PARTS, (114,116,714,61,74,693,152,134,49,5232)))
    assert first['total_tetrahedra'] == 7339 == sum(expected.values())
    assert {name: row['tetrahedra'] for name,row in first['parts'].items()} == expected
    assert first['parts']['PLA_left']['rms_edge_length'] == 7.64923
    assert first['parts']['RadiatingSurface']['minimum_tetrahedron_volume'] == .000175337
    assert first['model_length_unit'] == 'mm' and first['volume_unit'] == 'mm^3'
    second = subject.read_mesh_stats(FIXTURES/'cube_7285.mstat',
        **bindings([name for name in PARTS if name != 'Capacitive_plate']))
    assert second['total_tetrahedra'] == 7285
    assert second['part_count'] == 9
    assert first['adaptive_pass_history'] is None
    for key in ('native_generation_verified', 'saved_mesh_persistence_verified',
                'network_solution_verified', 'convergence_verified', 'physical_qualification', 'production_admission'):
        assert first[key] is False


@pytest.mark.parametrize('old,new', [
    ('Project:           cube', 'Project:           other'),
    ('Design:            CubeAntenna', 'Design:            Wrong'),
    ('Solution setup:    AntennaSetup', 'Solution setup:    Setup2'),
    ('elements: 7339', 'elements: 7338'),
    ('Num Tets', 'Solved Elements'),
    ('PLA_right', 'PLA_left'),
    ('PLA_right', 'unadmitted_body'),
    ('114  |', '0  |'),
    ('114  |', '114.0  |'),
    ('1.4828  |', 'nan  |'),
    ('1.4828  |', '1e999  |'),
    ('1.4828  |', '-1  |'),
    ('7.64923  |', '20  |'),
    ('3.50877  |', '0  |'),
    ('3.60796  |', '-1  |'),
])
def test_changed_identity_count_roster_or_nonphysical_telemetry_refuses(old,new):
    original = source(); assert old in original
    with pytest.raises(ValueError):
        subject.parse_mesh_stats(original.replace(old,new,1), **bindings())


@pytest.mark.parametrize('change', [
    {'expected_parts': PARTS[:-1]},
    {'expected_parts': PARTS+['extra']},
    {'expected_parts': PARTS+[PARTS[0]]},
    {'model_unit': None},
    {'model_unit': 'guessed_um'},
    {'observation_phase': 'adaptive_solved'},
    {'setup': 'AntennaSetup\nother'},
])
def test_unbound_units_phase_and_incomplete_expected_roster_refuse(change):
    expected=bindings(); expected.update(change)
    with pytest.raises(ValueError):subject.parse_mesh_stats(source(), **expected)


def test_extra_table_truncated_row_and_unknown_trailing_text_refuse():
    original=source()
    for text in (original+original, original+'unexpected', original.replace(' 3.60796  |','',1)):
        with pytest.raises(ValueError):subject.parse_mesh_stats(text, **bindings())


def test_save_reopen_comparison_accepts_order_and_requires_exact_full_inventory():
    before=subject.parse_mesh_stats(source(), **bindings())
    after=subject.parse_mesh_stats(source(), **bindings(phase=subject.PHASES[1]))
    after['parts']=dict(reversed(list(after['parts'].items())))
    result=subject.compare_saved_mesh_stats(before,after)
    assert result['saved_inventory_equal'] is True and result['total_tetrahedra']==7339
    assert result['owned_reopen_verified'] is False
    with pytest.raises(ValueError):subject.compare_saved_mesh_stats(before,before)
    for key, value in [('model_length_unit','um'),('total_tetrahedra',7340),('setup','wrong')]:
        mutated=deepcopy(after);mutated[key]=value
        with pytest.raises(ValueError):subject.compare_saved_mesh_stats(before,mutated)
    mutated=deepcopy(after);mutated['parts']['PLA_left']['minimum_edge_length']+=.000001
    with pytest.raises(ValueError):subject.compare_saved_mesh_stats(before,mutated)


def test_bounded_regular_export_and_bom_support(tmp_path, monkeypatch):
    path=tmp_path/'mesh.ms'; path.write_text(source(),encoding='utf-8-sig')
    assert subject.read_mesh_stats(path,**bindings())['total_tetrahedra']==7339
    with pytest.raises(ValueError):subject.read_mesh_stats(tmp_path,**bindings())
    monkeypatch.setattr(subject,'MAXIMUM_BYTES',8)
    with pytest.raises(ValueError):subject.read_mesh_stats(path,**bindings())
    with pytest.raises(ValueError):subject.parse_mesh_stats(source(),**bindings())


def test_empty_export_refuses(tmp_path):
    path=tmp_path/'mesh.ms';path.write_bytes(b'')
    with pytest.raises(ValueError):subject.read_mesh_stats(path,**bindings())


def test_actual_conditional_volume_roster_includes_finite_conductors_and_domain_only():
    simir=hfss60_mesh_policy.apply_region_policy(fixture())
    mapping={node['id']:['native_'+node['id']] for node in simir['nodes']}
    names=['native_'+row['node_id'] for row in simir['metadata']['rfic60']['finite_volume_material_policy']['objects']]
    result=subject.bind_conditional_mesh_roster(simir,mapping,names,model_unit='um')
    assert result['setup']=='original' and result['expected_parts']==names
    assert len(names)==7 and 'native_metal' in names and 'native_physical_domain' in names
    for mutated in (names[:-1],names+['native_cap_0'],names+[names[0]]):
        with pytest.raises(ValueError):subject.bind_conditional_mesh_roster(simir,mapping,mutated,model_unit='um')
    with pytest.raises(ValueError):subject.bind_conditional_mesh_roster(simir,mapping,names,model_unit='mm')
    changed=deepcopy(simir);changed['studies'][0]['mesh']['local_refinements'][0]['max_cell_size']['value']=2.
    with pytest.raises(ValueError):subject.bind_conditional_mesh_roster(changed,mapping,names,model_unit='um')
    changed=deepcopy(mapping);changed['metal']=changed['oxide']
    with pytest.raises(ValueError):subject.bind_conditional_mesh_roster(simir,changed,names,model_unit='um')
