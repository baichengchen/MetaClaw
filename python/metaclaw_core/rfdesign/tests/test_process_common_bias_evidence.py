"""Synthetic closed-contract fixtures; no actual native or body qualification."""
from copy import deepcopy
import pytest
from metaclaw_core.rfdesign import process_evidence as e,process_geometry as g
from metaclaw_core.rfdesign.tests.test_process_selector_evidence import supplied_selector
from metaclaw_core.rfdesign.tests.test_process_compound import supplied_compound


def supplied_common_bias():
    q,v=supplied_selector();spec=e.ROUTED_OBSERVATIONS[e.COMMON_BIAS_OBSERVATION]
    v.update(schema=e.COMMON_BIAS_OBSERVATION,**deepcopy(e.COMMON_BIAS_CLAIMS))
    q['context'].update(scope=spec['scope'],**{k:deepcopy(e.COMMON_BIAS_CLAIMS[k]) for k in ('intended_circuit_changed','port_mapping','circuit_lowering_status')})
    a=v['assessment'];a.update(schema=spec['assessment'],scope=spec['scope'],**deepcopy(e.COMMON_BIAS_CLAIMS))
    a['native_endpoint_relation']=a.pop('endpoint_relation');a.pop('wire_support')
    for d in v['saved_inventory']['devices']:
        if d['family']=='sg13_lv_pmos':continue
        for t in d['terminals']:
            if t['role'] in ('B','rhigh_sub'):t['net_id']='saved.c0.n0'
    for group in a['primitive_correspondence']['groups']:
        if group['family']=='sg13_lv_pmos':continue
        for d in group['source_devices']:d['body_native_net']='old.n0'
        for d in group['parent_devices']:d['body_native_net']='saved.c0.n0'
    support=deepcopy(a['original_conductor_support']['polygon_support'][0]['support']);support['native_layer_symbol']='metal1_con'
    a['semantic_metal1_support']=[deepcopy(support) for _ in range(3)]
    a['hard_metal_path']=dict(full_polygon_support=[dict(id=i,full_connected_island_indices=[0]) for i in
        ('control_driver_ch_00.VSS','pc_ch_00.GND','finite_return_wire_0')],complete=True,endpoints_same_island=True,wire_faces_attached=True,
        scope='Geometric connected components of actual saved semantic Metal1; independent of native net labels')
    return q,v


def test_scoped_common_bias_keeps_raw_strict_and_unchanged_circuit():
    q,v=supplied_common_bias();before=deepcopy(v);e.validate_local_observation(v,q)
    assert v==before and not v['intended_circuit_changed'] and v['raw_saved_replay']['inventory_relation']=='NOT_ESTABLISHED'
    assert v['circuit_lowering_status']=='blocked_missing_finite_substrate_network'


@pytest.mark.parametrize('bad',['alias','body','lowered','ground','rf','unknown','different_body','driver_source',
    'old_body','disconnected','partial','bool_index','extra_face','wrong_endpoint','missing_support','wrong_layer','strict','foreign_revision','gap'])
def test_common_bias_does_not_equate_semiconductor_net_with_hard_metal(bad):
    q,v=supplied_common_bias();a=v['assessment'];hard=a['hard_metal_path']
    if bad=='alias':v['port_mapping']['VSS_DRIVER']='GND'
    elif bad=='body':a['body_domain_qualified']=True
    elif bad=='lowered':q['context']['circuit_lowering_status']='ready'
    elif bad=='ground':v['external_ground_connected']=True
    elif bad=='rf':a['rf_qualified']=True
    elif bad=='unknown':a['trusted']=True
    elif bad in ('different_body','driver_source'):
        d=v['saved_inventory']['devices'][0 if bad=='different_body' else 48]
        next(t for t in d['terminals'] if t['role']==('B' if bad=='different_body' else 'S'))['net_id']='saved.c0.n2'
    elif bad=='old_body':a['primitive_correspondence']['groups'][0]['source_devices'][0]['body_native_net']='old.n2'
    elif bad=='disconnected':hard['full_polygon_support'][-1]['full_connected_island_indices']=[1]
    elif bad=='partial':hard['complete']=False
    elif bad=='bool_index':hard['full_polygon_support'][0]['full_connected_island_indices']=[True]
    elif bad=='extra_face':hard['full_polygon_support'].append(deepcopy(hard['full_polygon_support'][0]))
    elif bad=='wrong_endpoint':hard['full_polygon_support'][0]['id']='pc_ch_00.SUBSTRATE'
    elif bad=='missing_support':a['semantic_metal1_support'].pop()
    elif bad=='wrong_layer':a['semantic_metal1_support'][0]['native_layer_symbol']='metal2_con'
    elif bad=='strict':a['original_conductor_support']['full_polygons_and_partition_preserved']=True
    elif bad=='foreign_revision':v['request_binding']['source_revision_id']='rev_9999'
    else:a['wire_gap']=True
    with pytest.raises(ValueError):e.validate_local_observation(v,q)


def supplied_common_bias_projection():
    project,p=supplied_compound(routes=True);c=p['compound']
    c['source_parent'].update(schema='metahz.rfic-driver-common-bias-finite-return/1',version='ihp-driver-common-bias-finite-m1-return-v1')
    c['circuit_intent']=deepcopy(g.COMMON_BIAS_INTENT)
    return project,p


def test_common_bias_projection_preserves_original_child_pins():
    _,p=supplied_common_bias_projection();before=deepcopy(p)
    g.validate_projection(p);assert p==before and 'circuit_change' not in p['compound']


def test_common_bias_new_private_binding_roundtrip_preserves_old_geometry():
    from metaclaw_core import rfdesign
    from metaclaw_core.rfdesign import delivery
    from metaclaw_core.rfdesign.records import has_errors
    project,old=supplied_compound(routes=True);p=deepcopy(old)
    p['artifact_id']='synthetic_common_bias';p['source_revision_id']=project['revision']['design_revision_id']
    p['compound']['source_parent'].update(schema='metahz.rfic-driver-common-bias-finite-return/1',version='ihp-driver-common-bias-finite-m1-return-v1',artifact_id=p['artifact_id'])
    p['compound']['circuit_intent']=deepcopy(g.COMMON_BIAS_INTENT)
    binding=g.make_binding(project,p['artifact_id'],['ch_00'],compound=p['compound'])
    result=rfdesign.apply_transaction(project,dict(expected_revision_id=project['revision']['design_revision_id'],idempotency_key='synthetic-common-bias',operations=[dict(op='bind_process_geometry',binding=binding)]))
    assert result['status']=='applied'
    bundle=delivery.export_bundle(result['project'],process_geometry_artifacts={old['artifact_id']:old,p['artifact_id']:p})
    opened=delivery.reopen_bundle(bundle)
    assert opened['project']==result['project'] and not has_errors(opened['issues'])
    assert bundle['process_geometry_artifacts'][old['artifact_id']]==old


@pytest.mark.parametrize('bad',['missing','alias','old23','extra','ground','lowered','changed','ports'])
def test_common_bias_projection_closed_intent(bad):
    _,p=supplied_common_bias_projection();c=p['compound'];i=c['circuit_intent']
    if bad=='missing':del c['circuit_intent']
    elif bad=='alias':i['port_mapping']['VSS_DRIVER']='GND'
    elif bad=='old23':c['circuit_change']=deepcopy(g.COMMON_RETURN_INTENT)
    elif bad=='extra':i['verified']=True
    elif bad=='ground':i['external_ground_connected']=True
    elif bad=='lowered':i['circuit_lowering_status']='ready'
    elif bad=='changed':i['intended_circuit_changed']=True
    else:i['parent_ports'].remove('VSS_DRIVER')
    with pytest.raises(ValueError):g.validate_compound(c,p['artifact_id'])
