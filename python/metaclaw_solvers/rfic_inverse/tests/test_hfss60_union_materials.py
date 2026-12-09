"""Explicit v2 union reader controls; manufactured readbacks, no native proof."""
from copy import deepcopy

import pytest

from metaclaw_solvers.rfic_inverse.hfss60_results import require_finite_volume_material_readbacks
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_background_union import union_request, union_record
from simulation.adapters.hfss_construction import background_union as u


def retained_union():
    simir=union_request()['simir'];meta=simir['metadata']['rfic60'];policy=meta['finite_volume_material_policy']
    nodes={r['id']:r for r in simir['nodes']};record=union_record(simir);mapping=u.member_map(u.plan(simir))
    origins={r['node_id']:r for g in record['groups'] for r in g['original_members']}
    original=[]
    for i,b in enumerate(policy['objects']):
        identity=origins.get(b['node_id'],{'native_name':b['node_id'],'native_id':i+1})
        material='native_'+b['node_id']
        original.append({**b,'candidate_id':policy['candidate_id'],'native_object_name':identity['native_name'],
            'native_object_id':identity['native_id'],'source_material_id':nodes[b['node_id']]['material_slots'][0]['material_id'],
            'native_material_name':material,'raw_material_readback':'"'+material+'"','raw_solve_inside_readback':True,
            'solve_inside':True,'native_definition_raw':['NAME:'+material,'conductivity:=','5']})
    surviving=[r for r in original if mapping.get(r['node_id'],r['node_id'])==r['node_id']]
    report={}
    for section,phase in [('construction','construction'),('native_reopen','reopened_pre_solve')]:
        observed=deepcopy(record);observed['phase']=phase
        report[section]={'rfic60_background_union':observed,'rfic60_finite_volume_materials':{
            'schema':'metaclaw.rfic60-finite-volume-material-readback/2','verified':True,'phase':phase,
            'candidate_id':policy['candidate_id'],'wrapper_cache_used_as_evidence':False,'objects':deepcopy(surviving),
            'union_readback':observed,'original_node_to_survivor_node':{r['node_id']:mapping.get(r['node_id'],r['node_id']) for r in policy['objects']}}}
    report['construction']['rfic60_pre_union_materials']={'schema':'metaclaw.rfic60-finite-volume-material-readback/1',
        'phase':'construction','candidate_id':policy['candidate_id'],'verified':True,'wrapper_cache_used_as_evidence':False,'objects':original}
    material_by_node={r['node_id']:r for r in surviving};applied=[];native=[];saved=[];fresh=[]
    for r in u.mesh_document(simir)['studies'][0]['mesh']['local_refinements']:
        row=material_by_node[r['target']];name=r['id'];body=row['native_object_name'];identity=str(row['native_object_id']);length=str(r['max_cell_size']['value'])+'um'
        applied.append({'name':name,'target_node':r['target'],'assignment_names':[body],'inside_selection':True,
            'maximum_elements':None,'requires_pre_union_named_selection':False,'named_selection':None,'maximum_length':length})
        native.append({'name':name,'assignment_names':[body],'native_assignment_id_tokens':[identity],
            'expected_assignment_id_tokens':[identity],'maximum_elements':None,'element_ceiling_disabled':True,
            'verified_after_boolean_union':True,'maximum_length':length})
        saved.append({'name':name,'verified':True,'saved_props':{'Type':'LengthBased','Enabled':'true','RefineInside':'true',
            'RestrictElem':'false','NumMaxElem':'1000','RestrictLength':'true','Objects':[identity],'MaxLength':length}})
        fresh.append({'name':name,'target_names':[body],'native_assignment_id_tokens':[identity],'fresh_target_id_tokens':[identity]})
    report['construction'].update(mesh_refinements=applied,native_mesh_readback={'operations':native},saved_mesh_verification={'verified':True,'operations':saved})
    report['native_reopen']['mesh']={'verified':True,'operations':fresh}
    return simir,report


def test_explicit_v2_complete_topology_material_consumed_mapping_and_mesh_pass():
    simir,report=retained_union()
    result=require_finite_volume_material_readbacks(simir,report)
    assert result['native_material_bodies']==4
    assert not result['physical_amplifier_qualified']


@pytest.mark.parametrize('change',[
    lambda r:r['construction'].pop('rfic60_pre_union_materials'),
    lambda r:r['construction']['rfic60_pre_union_materials']['objects'].pop(),
    lambda r:r['construction']['rfic60_pre_union_materials']['objects'][3].update(raw_solve_inside_readback=False),
    lambda r:r['construction']['rfic60_pre_union_materials']['objects'][3].update(native_object_id=999),
    lambda r:r['construction']['rfic60_pre_union_materials']['objects'][3]['native_definition_raw'].__setitem__(-1,'6'),
    lambda r:r['construction']['rfic60_finite_volume_materials']['original_node_to_survivor_node'].pop('body_2_1'),
    lambda r:r['construction']['rfic60_finite_volume_materials']['objects'].append(deepcopy(r['construction']['rfic60_finite_volume_materials']['objects'][-1])),
    lambda r:r['native_reopen']['rfic60_background_union']['groups'][0]['topology']['faces'].pop(),
    lambda r:r['native_reopen']['rfic60_finite_volume_materials']['objects'][2].update(raw_solve_inside_readback=False),
    lambda r:r['construction']['mesh_refinements'][-1].update(maximum_length='1um'),
    lambda r:r['construction']['native_mesh_readback']['operations'][-1].update(native_assignment_id_tokens=['999']),
    lambda r:r['construction']['saved_mesh_verification']['operations'][-1]['saved_props'].update(RefineInside='false'),
    lambda r:r['construction']['saved_mesh_verification']['operations'][-1]['saved_props'].update(MaxLength='1um'),
    lambda r:r['native_reopen']['mesh']['operations'][-1].update(fresh_target_id_tokens=['999']),
    lambda r:r['native_reopen']['mesh']['operations'].pop(),
])
def test_v2_cannot_hide_consumed_material_topology_or_mesh_drift(change):
    simir,report=retained_union();change(report)
    with pytest.raises(ValueError):require_finite_volume_material_readbacks(simir,report)


def test_v1_cannot_be_used_to_bypass_union_provenance():
    simir,report=retained_union();simir['metadata']['rfic60']['finite_volume_material_policy']['schema']='metaclaw.rfic60-finite-volume-material-policy/1'
    with pytest.raises(ValueError):require_finite_volume_material_readbacks(simir,report)


def test_compensating_lowered_source_change_cannot_redefine_canonical_shape():
    simir,report=retained_union()
    simir['frames'][3]['transform']['translation'][0]+=.125
    # A modified declaration cannot be presented as a new native geometry proof.
    with pytest.raises(ValueError):require_finite_volume_material_readbacks(simir,report)
