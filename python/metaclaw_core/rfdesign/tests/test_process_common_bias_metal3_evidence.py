"""Portable synthetic v5 consistency, not native execution or qualification."""
from copy import deepcopy
import pytest
from metaclaw_core.rfdesign import process_evidence as e,process_geometry as g
from metaclaw_core.rfdesign.tests.test_process_common_bias_evidence import supplied_common_bias,supplied_common_bias_projection


def supplied_metal3():
    q,v=supplied_common_bias();a=v['assessment'];spec=e.ROUTED_OBSERVATIONS[e.COMMON_BIAS_METAL3_OBSERVATION]
    v['schema']=e.COMMON_BIAS_METAL3_OBSERVATION
    for obj in (q['context'],a):
        del obj['wire_gap'];obj.update(control=None,source_route_version=g.COMMON_BIAS_METAL3_VERSION,scope=spec['scope'])
    a['schema']=spec['assessment'];support=a.pop('semantic_metal1_support')[0]
    ids=[('vss_face','metal1_con'),('phase_gnd_face','metal1_con'),('common_bias_driver_metal1','metal1_con'),
         ('common_bias_driver_metal2','metal2_con'),('common_bias_metal3_wire_0','metal3_con'),('source_phase_m2','metal2_con'),('source_phase_m3','metal3_con')]
    a['semantic_conductor_support']=[dict(id=id,symbol=s,support=dict(deepcopy(support),native_layer_symbol=s)) for id,s in ids]
    cuts=[]
    for prefix,i in [('source_phase',1),('common_bias_driver',0)]:
        for kind,lo,hi,upper in [('via1','metal1_con','metal2_con',i),('via2','metal2_con','metal3_con',0)]:
            cuts.append(dict(id=prefix+'_'+kind,kind=kind,lower=[[lo,i]],upper=[[hi,upper]],finite_faces_complete=True))
    a['hard_metal_path']=dict(complete=True,endpoints_same_island=True,wire_faces_attached=True,
        endpoints=[[['metal1_con',0]],[['metal1_con',1]]],cut_faces=cuts,
        conductor_faces=[dict(id=id,islands=[[s,1 if id=='source_phase_m2' else 0]]) for id,s in ids[2:]],
        scope='Finite saved M1/M2/M3 and exact declared cuts only; no semiconductor or net-name graph edges')
    _,p=supplied_common_bias_projection();p['compound']['source_parent']['version']=g.COMMON_BIAS_METAL3_VERSION
    return q,v,p


def test_v5_closed_record_and_projection_preserve_old_strict_and_intent():
    q,v,p=supplied_metal3();before=deepcopy((q,v,p))
    e.validate_local_observation(v,q);g.validate_projection(p)
    assert (q,v,p)==before and v['raw_saved_replay']['inventory_relation']=='NOT_ESTABLISHED'


@pytest.mark.parametrize('bad',['version','context_version','control','omit_cut','wrong_cut_kind','bool_index','disconnected',
    'wrong_layer','duplicate_cut','partial','unknown','body','alias','support_layer','missing_conductor','detached_wire','v4'])
def test_metal3_mutations_cannot_replace_finite_graph_or_scope(bad):
    q,v,p=supplied_metal3();e.validate_local_observation(v,q);g.validate_projection(p)
    a=v['assessment'];h=a['hard_metal_path']
    if bad=='version':a['source_route_version']='v4'
    elif bad=='context_version':q['context']['source_route_version']='v4'
    elif bad=='control':a['control']='driver_via2'
    elif bad=='omit_cut':h['cut_faces'].pop()
    elif bad=='wrong_cut_kind':h['cut_faces'][-1]['kind']='via1'
    elif bad=='bool_index':h['endpoints'][0][0][1]=True
    elif bad=='disconnected':h['cut_faces'][-1]['upper'][0][1]=1
    elif bad=='wrong_layer':h['cut_faces'][0]['lower'][0][0]='metal3_con'
    elif bad=='duplicate_cut':h['cut_faces'][1]['id']=h['cut_faces'][0]['id']
    elif bad=='partial':h['cut_faces'][0]['finite_faces_complete']=False
    elif bad=='unknown':h['trusted']=True
    elif bad=='body':a['body_domain_qualified']=True
    elif bad=='alias':v['port_mapping']['VSS_DRIVER']='GND'
    elif bad=='support_layer':a['semantic_conductor_support'][-1]['support']['native_layer_symbol']='metal2_con'
    elif bad=='missing_conductor':h['conductor_faces'].pop()
    elif bad=='detached_wire':h['conductor_faces'][2]['islands'][0][1]=7
    else:
        p['compound']['source_parent']['version']='ihp-driver-common-bias-existing-phase-via1-metal2-return-v4'
        with pytest.raises(ValueError):g.validate_projection(p)
        return
    with pytest.raises(ValueError):e.validate_local_observation(v,q)
