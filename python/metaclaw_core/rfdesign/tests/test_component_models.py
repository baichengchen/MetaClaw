from copy import deepcopy
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign.design import effective_parameters


def bind(project):
    return rfdesign.apply_transaction(project, {'expected_revision_id': project['revision']['design_revision_id'],
        'idempotency_key': 'bind-native', 'operations': [
            {'op': 'bind_component_model', 'entity_id': master,
             'model_variant': 'ihp_sg13g2_compact_fixture'} for master in
            ('master_amplifier_placeholder','master_phase_cell_placeholder')]})


def test_binding_is_explicit_revision_and_preserves_unqualified_physical_stack():
    project = rfdesign.create_project()
    before = deepcopy(project)
    result = bind(project)
    assert result['status'] == 'applied'
    assert project == before
    bound = result['project']
    assert bound['technology'] == project['technology']
    assert bound['revision']['design_revision_id'] == 'rev_0002'
    assert bound['design']['masters']['master_amplifier_placeholder']['realization'] == 'device_placeholder'
    assert 'channel_state_models' in result['invalidation']['stale_products']
    bundle = rfdesign.export_bundle(bound)
    assert rfdesign.reopen_bundle(bundle)['verification']['history_replayed']


def test_native_quantities_are_independently_editable_without_changing_neighbor():
    project = bind(rfdesign.create_project())['project']
    request = {'expected_revision_id': 'rev_0002', 'idempotency_key':'change-pa5', 'operations':[
        {'op':'set_parameter','scope':'instance','entity_id':'pa_ch_05','parameter':'cq',
         'value':{'value':41e-15,'unit':'F'}}]}
    result = rfdesign.apply_transaction(project, request)
    assert result['status'] == 'applied'
    design = result['project']['design']
    assert effective_parameters(design,'master_amplifier_placeholder','pa_ch_05')['cq'] == 41e-15
    assert effective_parameters(design,'master_amplifier_placeholder','pa_ch_04')['cq'] == 40e-15
    assert result['affected_channel_ids'] == ['ch_05']
    replay = rfdesign.apply_transaction(result['project'], request)
    assert replay['status'] == 'replayed' and replay['project'] == result['project']


def test_integral_finger_count_is_enforced():
    project = bind(rfdesign.create_project())['project']
    result = rfdesign.apply_transaction(project, {'expected_revision_id':'rev_0002',
        'idempotency_key':'bad-fingers','operations':[{'op':'set_parameter','scope':'instance',
            'entity_id':'pc_ch_03','parameter':'series_fingers','value':{'value':2.5,'unit':'1'}}]})
    assert result['status'] == 'rejected'
    assert any(i['code'] == 'NONINTEGER_PARAMETER' for i in result['issues'])


def test_physical_inspector_preserves_electrical_and_dimensionless_quantities():
    project=bind(rfdesign.create_project())['project']
    components={row['id']:row for row in rfdesign.generate_physical(project)['components']}
    for cid in ('pa_ch_05','pc_ch_10'):
        master=project['design']['masters'][components[cid]['master_id']]
        assert components[cid]['parameter_values']==master['parameters']
    assert components['pc_ch_10']['parameter_values']['series_fingers']['unit']=='1'
    assert components['pc_ch_10']['parameter_values']['gate_high']['unit']=='V'
    assert components['pa_ch_05']['parameter_values']['cq']['unit']=='F'
    assert components['pa_ch_05']['parameter_values']['lq']['unit']=='H'


def test_process_sized_phase_reservations_reroute_distribution_without_intrusion():
    project = rfdesign.create_project()
    result = rfdesign.apply_transaction(project, {'expected_revision_id':'rev_0001',
        'idempotency_key':'fit-real-phase-cell','operations':[{'op':'set_parameter','scope':'master',
            'entity_id':'master_phase_cell_placeholder','parameter':key,'value':{'value':value,'unit':'m'}}
            for key,value in [('footprint_width',300e-6),('footprint_height',800e-6)]]})
    assert result['status']=='applied',result.get('issues')
    physical = rfdesign.generate_physical(result['project'])
    report = physical['connectivity_report']
    assert not report['footprint_intrusions'] and not report['shorts'] and not report['opens']
    initial = {s['id']:s for s in rfdesign.generate_physical(project)['shapes']}
    changed = {s['id']:s for s in physical['shapes']}
    assert changed['shape.distribution.level1_w']['bbox_m'] != initial['shape.distribution.level1_w']['bbox_m']
    assert changed['shape.ant_ch_05.patch'] == initial['shape.ant_ch_05.patch']
    assert rfdesign.reopen_bundle(rfdesign.export_bundle(result['project']))['verification']['geometry_regenerated']
