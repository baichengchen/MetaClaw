from copy import deepcopy
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import process_geometry
import pytest


def test_source_device_contract_retains_recorded_not_native_parameters():
    record = {'id': 'pc_ch_00.m_in_ref_ser', 'model': 'sg13_lv_nmos', 'cell_name': 'm_in_ref_ser',
              'parameters': {'w': '40u', 'ws': '5u', 'l': '0.13u', 'ng': 8, 'model': 'sg13_lv_nmos'}}
    assert process_geometry.validate_source_devices([record], 'pc_ch_00') == [record]
    assert 'generator' not in record
    mutations = [('id', 'pc_ch_01.m_in_ref_ser'), ('native_verified', True), ('model', 'different_model')]
    for key, value in mutations:
        changed = deepcopy(record); changed[key] = value
        with pytest.raises(ValueError): process_geometry.validate_source_devices([changed], 'pc_ch_00')
    for key, value in [('w', float('inf')), ('l', 'NaNu'), ('ng', False), ('ws', '0u')]:
        changed = deepcopy(record); changed['parameters'][key] = value
        with pytest.raises(ValueError): process_geometry.validate_source_devices([changed], 'pc_ch_00')


def test_geometry_reference_replays_and_becomes_stale_after_physical_edit():
    project=rfdesign.create_project()
    binding=process_geometry.make_binding(project,'process_fixture',['pa_ch_05'])
    bound=rfdesign.apply_transaction(project,{'expected_revision_id':'rev_0001','idempotency_key':'bind-geometry',
        'operations':[{'op':'bind_process_geometry','binding':binding}]})
    assert bound['status']=='applied'
    assert rfdesign.generate_physical(bound['project'])['process_geometry_current']
    change=rfdesign.apply_transaction(bound['project'],{'expected_revision_id':'rev_0002','idempotency_key':'wider',
        'operations':[{'op':'set_parameter','scope':'instance','entity_id':'pa_ch_05',
        'parameter':'footprint_width','value':{'value':310e-6,'unit':'m'}}]})
    assert change['status']=='applied'
    assert not rfdesign.generate_physical(change['project'])['process_geometry_current']
    # Reference-only snapshots cannot claim that native polygons are embedded.
    assert rfdesign.reopen_bundle(rfdesign.export_bundle(change['project']))['verification']['history_replayed']


def test_wrong_architecture_or_stale_geometry_binding_is_rejected():
    project=rfdesign.create_project()
    binding=process_geometry.make_binding(project,'process_fixture',['pa_ch_05'])
    for key,value in [('architecture','single_die_aip'),('source_revision_id','rev_9999'),('physical_qualified',True)]:
        invalid=deepcopy(binding);invalid[key]=value
        result=rfdesign.apply_transaction(project,{'expected_revision_id':'rev_0001','idempotency_key':'bad-'+key,
            'operations':[{'op':'bind_process_geometry','binding':invalid}]})
        assert result['status']=='rejected'
