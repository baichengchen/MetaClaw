"""Real technology mutations, geometry regeneration and immutable replay."""
from copy import deepcopy
import pytest
from metaclaw_core import rfdesign as r
from metaclaw_core.rfdesign import physical, process_geometry


def material(er=3.1):
    return dict(kind='dielectric', model='constant_complex', relative_permittivity=er,
                loss_tangent=0.002, label='Custom development dielectric',
                provenance='user_defined_development', validity='user_defined_unqualified_constant_model')


def transact(p, operations, key='technology'):
    return r.apply_transaction(p, dict(expected_revision_id=p['revision']['design_revision_id'],
                                      idempotency_key=key, operations=operations))


@pytest.mark.parametrize('architecture', ['monolithic_on_die', 'single_die_aip'])
def test_complete_technology_edit_regenerates_real_layers_and_ports(architecture):
    p = r.create_project(architecture)
    original = deepcopy(p)
    old = r.generate_physical(p)
    binding = process_geometry.make_binding(p, 'test_process', ['pa_ch_00'])
    ops = [dict(op='create_development_material', material_id='my_dielectric', material=material()),
           dict(op='assign_layer_material', layer_id='die_ild', material_id='my_dielectric'),
           dict(op='set_layer_thickness', layer_id='die_ild', thickness_m=12e-6)]
    answer = transact(p, ops)
    assert answer['status'] == 'applied', answer
    new = answer['project']
    geometry = r.generate_physical(new)
    assert p == original
    assert new['revision']['design_revision_id'] == 'rev_0002'
    assert not process_geometry.current(new, binding)
    assert {'physical_model', 'port_map', 'aperture_extraction', 'distribution_extraction', 'channel_state_models'} <= set(answer['invalidation']['stale_products'])
    assert physical.validate_port_map(geometry) == []
    assert [s['id'] for s in geometry['shapes']] == [s['id'] for s in old['shapes']]
    assert [p['id'] for p in geometry['port_map']['ports']] == [p['id'] for p in old['port_map']['ports']]
    assert all(s['material_ref'] == 'my_dielectric' for s in geometry['shapes'] if s['layer_id'] == 'die_ild' and s['realization'] == 'generated_geometry')
    assert geometry['port_map']['ports'][0]['integration_path'] != old['port_map']['ports'][0]['integration_path']
    reopened = r.reopen_bundle(r.export_bundle(new))
    assert reopened['project'] == new
    assert reopened['verification']['history_replayed'] and reopened['verification']['stored_geometry_matches']
    assert transact(new, ops)['status'] == 'replayed'
    updated = transact(new, [dict(op='update_development_material', material_id='my_dielectric', material=material(3.3))], 'update')
    assert updated['status'] == 'applied'
    assert updated['project']['technology']['materials']['my_dielectric']['relative_permittivity'] == 3.3


@pytest.mark.parametrize('operation', [
    dict(op='set_layer_thickness', layer_id='die_ild', thickness_m=v) for v in (0, -1, 1e-9, 10.001e-6, float('nan'), float('inf'), 1e20)
] + [
    dict(op='assign_layer_material', layer_id='die_ild', material_id='dev_conductor_al'),
    dict(op='assign_layer_material', layer_id='absent', material_id='dev_oxide'),
    dict(op='create_development_material', material_id='dev_oxide', material=material()),
    dict(op='update_development_material', material_id='absent', material=material()),
    dict(op='create_development_material', material_id='new', material=dict(material(), relative_permittivity=-1)),
    dict(op='create_development_material', material_id='new', material=dict(material(), loss_tangent=-1)),
    dict(op='create_development_material', material_id='new', material=dict(material(), model='drude')),
    dict(op='create_development_material', material_id='new', material=dict(material(), provenance='foundry')),
    dict(op='set_port_impedance', port_id='port_rf_in', impedance=75),
])
def test_invalid_technology_operation_is_atomic(operation):
    p = r.create_project(); original = deepcopy(p)
    result = transact(p, [dict(op='set_layer_thickness', layer_id='die_ild', thickness_m=12e-6), operation])
    assert result['status'] == 'rejected', result
    assert p == original
    assert result['new_revision_id'] is None


def test_material_conflict_and_process_authority_are_preserved():
    p = r.create_project()
    op = dict(op='update_development_material', material_id='dev_oxide', material=material())
    new = transact(p, [op])['project']
    conflict = r.apply_transaction(new, dict(expected_revision_id='rev_0001', idempotency_key='other', operations=[op]))
    assert conflict['status'] == 'conflict'
    assert conflict['conflict']['conflicting_entity_ids'] == ['material.dev_oxide']
    p['technology']['materials']['dev_oxide']['provenance'] = 'foundry_owned'
    assert transact(p, [op])['issues'][0]['code'] == 'TECHNOLOGY_READ_ONLY'


def test_old_development_bundle_reopens_without_new_operations():
    for architecture in ('monolithic_on_die', 'single_die_aip'):
        p = r.create_project(architecture)
        assert r.reopen_bundle(r.export_bundle(p))['project'] == p


def test_bound_process_geometry_stays_historical_after_technology_change():
    p = r.create_project()
    binding = process_geometry.make_binding(p, 'recorded_process', ['pa_ch_00'])
    bound = transact(p, [dict(op='bind_process_geometry', binding=binding)], 'bind')['project']
    assert r.generate_physical(bound)['process_geometry_current'] is True
    edited = transact(bound, [dict(op='set_layer_thickness', layer_id='die_ild', thickness_m=12e-6)])['project']
    geometry = r.generate_physical(edited)
    assert geometry['process_geometry_binding'] == binding
    assert geometry['process_geometry_current'] is False
    assert r.generate_physical(bound)['process_geometry_current'] is True
    assert r.reopen_bundle(r.export_bundle(edited))['project'] == edited
