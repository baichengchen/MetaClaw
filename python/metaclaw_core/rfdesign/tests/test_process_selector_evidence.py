"""Portable recorded selector consistency; no native execution or RF claim."""
from copy import deepcopy
import pytest
from metaclaw_core.rfdesign import process_evidence as e
from metaclaw_core.rfdesign.tests.test_process_driver_evidence import supplied_driver


def supplied_selector(sel=False):
    request,value=supplied_driver()
    schema='metahz.rfic-driver-selector-'+('access' if sel else 'route')+'-observation/1'
    spec=e.ROUTED_OBSERVATIONS[schema];value['schema']=schema
    context=request['context'];context.pop('omit_via1');context.update(scope=spec['scope'])
    context[spec['control']]=spec['control_value']
    if sel:context['operation_kind']='sel_pin1_access'
    a=value['assessment'];a.pop('landings');a.pop('omit_via1');a.pop('all_original_native_partitions_preserved')
    a.update(schema=spec['assessment'],scope=spec['scope'],parent_adopted=False,endpoint_relation='SAME_SAVED_NATIVE_NET')
    a[spec['control']]=spec['control_value']
    mapping=a['original_conductor_support']
    mapping['net_map']['old.endpoint_b']='saved.c0.n0'
    union=dict(code='ORIGINAL_OCCURRENCE_CONDUCTOR_NETS_MERGED',parent_net='saved.c0.n0',source_nets=['old.endpoint_b','old.n0'])
    mapping['diagnostics']=[union];mapping['full_polygons_and_partition_preserved']=False
    extra=deepcopy(mapping['polygon_support'][0]);extra.update(source_region_index=3,source_native_net='old.endpoint_b')
    mapping['polygon_support'].append(extra);a['accepted_declared_union']=[deepcopy(union)]
    for group in a['primitive_correspondence']['groups']:
        for d in group['source_devices']:d['component_id']='source'
    support=deepcopy(extra['support'])
    if not sel:a['wire_support']=[support]
    else:
        a['access_and_wire_support']=[]
        for sid,symbol in [('sel_access_metal1','metal1_con'),('sel_access_metal2','metal2_con'),('sel_wire_0','metal2_con')]:
            item=deepcopy(support);item['native_layer_symbol']=symbol
            a['access_and_wire_support'].append(dict(shape_id=sid,symbol=symbol,support=item))
    return request,value


@pytest.mark.parametrize('sel',[False,True])
def test_explicit_selector_union_preserves_strict_history_and_all_devices(sel):
    request,value=supplied_selector(sel);before=deepcopy(value)
    e.validate_local_observation(value,request)
    assert value==before and value['assessment']['original_conductor_support']['full_polygons_and_partition_preserved'] is False
    assert value['raw_saved_replay']['inventory_relation']=='NOT_ESTABLISHED'
    assert len(value['saved_inventory']['devices'])==56 and not value['physical_qualified']


@pytest.mark.parametrize('sel',[False,True])
@pytest.mark.parametrize('defect',['undeclared_union','third_net','union_diagnostic','false_strict','different_endpoint',
 'missing_union','body_source','wrong_wire','partial_wire','empty_wire','rf_mode','source_group','request_scope','control','physical'])
def test_selector_portable_boundary_rejects_inconsistent_report(sel,defect):
    request,value=supplied_selector(sel);a=value['assessment'];mapping=a['original_conductor_support']
    support=a['access_and_wire_support'][0]['support'] if sel else a['wire_support'][0]
    if defect=='undeclared_union':mapping['net_map']['old.n1']='saved.c0.n0'
    elif defect=='third_net':mapping['net_map']['old.extra']='saved.c0.n0'
    elif defect=='union_diagnostic':mapping['diagnostics']=[]
    elif defect=='false_strict':mapping['full_polygons_and_partition_preserved']=True
    elif defect=='different_endpoint':a['endpoint_relation']='DISTINCT_SAVED_NATIVE_NETS'
    elif defect=='missing_union':a['accepted_declared_union']=[]
    elif defect=='body_source':a['primitive_correspondence']['groups'][0]['source_devices'][0]['body_native_net']='old.n0'
    elif defect=='wrong_wire':support['net_ids']=['saved.c0.n1']
    elif defect=='partial_wire':support.update(status='FULL_POLYGON_NATIVE_SUPPORT_UNAVAILABLE_OR_AMBIGUOUS',net_ids=[])
    elif defect=='empty_wire':a['access_and_wire_support' if sel else 'wire_support']=[]
    elif defect=='rf_mode':next(p for p in value['saved_inventory']['devices'][0]['parameters'] if p['name']=='rfmode')['value']=0.
    elif defect=='source_group':a['primitive_correspondence']['groups'][0]['source_devices'][0]['component_id']='parent'
    elif defect=='request_scope':request['context']['scope']='unreviewed'
    elif defect=='control':a['control' if sel else 'wire_gap']=True
    else:value['physical_qualified']=True
    with pytest.raises(ValueError):e.validate_local_observation(value,request)


@pytest.mark.parametrize('defect',['metal1_missing','duplicate','wrong_layer','no_wire'])
def test_sel_access_requires_both_faces_and_actual_wire(defect):
    request,value=supplied_selector(True);rows=value['assessment']['access_and_wire_support']
    if defect=='metal1_missing':rows.pop(0)
    elif defect=='duplicate':rows.append(deepcopy(rows[0]))
    elif defect=='wrong_layer':rows[0]['symbol']='metal3_con'
    else:rows.pop()
    with pytest.raises(ValueError):e.validate_local_observation(value,request)
