"""Synthetic routing/readback boundaries, not process/extractor qualification."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import amplifier_feedback_route as subject
from metaclaw_solvers.rfic_array import phase_delay_branch as branch

CID='pa_ch_00'
TIDS=[CID+'.'+r for r in subject.ROLES]


def rect(x0,y0,x1,y1):return [[x0,y0],[x1,y0],[x1,y1],[x0,y1]]


def shape(box):return {'id':'source','layer_id':'gds:8:0','outer_um':rect(*box),'holes_um':[]}


@pytest.fixture
def rule():
    pytest.importorskip('pya')
    # Synthetic numerical rule fixture; real planner reads retained PDK source.
    return {'grid_um':.005,'width_um':.16,'control_gap_um':.6,'minimum_area_um2':.09,
            'masks':{'metal1_drw':'gds:8:0'}}


@pytest.mark.parametrize('opened',[False,True])
def test_real_conductor_and_independent_gap(rule,opened):
    import pya
    original=shape((0.,0.,10.,.16));before=deepcopy(original)
    pieces,gap=subject.controlled_route([original],rule=rule,dbu=.005,conductor_open=opened)
    assert original==before and len(pieces)==(2 if opened else 1)
    region=pya.Region()
    for piece in pieces:region+=branch._region(piece,.005)
    assert region.merged().count()==(2 if opened else 1)
    if opened:
        assert gap is not None
        assert region.area()*.005**2==pytest.approx((10.-.6)*.16)
        assert (region&branch._region(gap,.005)).is_empty()
    else:assert gap is None and region.area()*.005**2==pytest.approx(1.6)
    assert all(p['ownership']=='passive_em_pending' and p['external_em_included'] is False for p in pieces)


@pytest.mark.parametrize('change',[
    'bool_control','bool_dbu','nan_dbu','wrong_layer','hole','offgrid','narrow',
    'vertical','nonrectangle','negative_rule','bool_rule','nan_rule','gap_too_long','small_area'])
def test_control_cannot_hide_invalid_geometry_or_rules(rule,change):
    item=shape((0.,0.,10.,.16));dbu=.005;opened=True
    if change=='bool_control':opened=1
    elif change=='bool_dbu':dbu=True
    elif change=='nan_dbu':dbu=float('nan')
    elif change=='wrong_layer':item['layer_id']='gds:10:0'
    elif change=='hole':item['holes_um']=[rect(2.,.02,3.,.14)]
    elif change=='offgrid':item['outer_um'][0][0]=.001
    elif change=='narrow':item=shape((0.,0.,10.,.1))
    elif change=='vertical':item=shape((0.,0.,.16,10.))
    elif change=='nonrectangle':item['outer_um']=[[0.,0.],[10.,0.],[9.,.16],[0.,.16]]
    elif change=='negative_rule':rule['grid_um']=-.005
    elif change=='bool_rule':rule['width_um']=True
    elif change=='nan_rule':rule['minimum_area_um2']=float('nan')
    elif change=='gap_too_long':rule['control_gap_um']=12.
    else:rule['minimum_area_um2']=2.
    with pytest.raises(ValueError):subject.controlled_route([item],rule=rule,dbu=dbu,conductor_open=opened)


def poly(box):return {'outer_dbu':rect(*box),'holes_dbu':[]}


@pytest.fixture
def observations(monkeypatch):
    pytest.importorskip('pya')
    # Only source/PDK re-generation is substituted. The actual native roster,
    # full-polygon support and entire terminal/device partition checks execute.
    monkeypatch.setattr(subject,'validate_geometry',lambda *a,**kw: {'source_geometry_consistent':True,'physical_qualified':False})
    source={'design_id':'synthetic_design','design_revision_id':'rev_8','architecture':'monolithic_on_die','source_input':{'synthetic':True}}
    binding={'component_id':CID,'source_revision_id':'rev_8','geometry_artifact_id':'before',
             'attempt_id':'before_attempt','dbu_um':.001,'profile_id':'synthetic_profile','top_cell':'SYNTHETIC'}
    physical={TIDS[0]:('a',(0,0,1000,1000)),TIDS[1]:('b',(10000,0,11000,1000)),
              CID+'.npn13G3.B':('a',(0,2000,1000,3000)),CID+'.foreign':('c',(5000,5000,6000,6000))}
    terminals=[{'terminal_id':tid,'status':'STRICT_INTERIOR_ONE_NATIVE_NET','net_ids':[net]} for tid,(net,_) in physical.items()]
    terminals.append({'terminal_id':CID+'.body_missing','status':'NO_NATIVE_SUPPORT','net_ids':[]})
    devices=[]
    for i,family in enumerate(['npn13G2','cap_cmim','cap_cmim','cap_cmim','rhigh','rhigh','inductor']):
        devices.append({'id':str(i),'name':'d'+str(i),'family':family,'parameters':{'synthetic_dimension':1.},
                        'raw_locator':{'device_id':i,'transform':'r0'},
                        'terminals':[{'role':'p','net_id':['a','b','c'][i%3]},{'role':'body','net_id':None}]})
    before={'physical_qualified':False,'request_binding':binding,'source_binding':{k:source[k] for k in ('design_id','architecture')},
        'source_input':source['source_input'],'unavailable_layers':[],
        'terminal_observations':terminals,'saved_inventory':{'devices':devices},
        'contact_regions':[{'net_id':net,'native_layer_symbol':'metal1_con','polygons':[poly(box)]} for net,box in physical.values()],
        'replay_comparison':{'status':'NOT_ESTABLISHED','issues':['synthetic retained stage distinction']}}
    manifest={'component_id':CID,'terminals':[{'id':tid,'polygon_um':[[x*.001,y*.001] for x,y in rect(*box)]} for tid,(_,box) in physical.items()]}
    scene={'source':{'precision_m':1e-9}}
    def make(opened):
        now=deepcopy(before);now['request_binding'].update(geometry_artifact_id='after',attempt_id='after_attempt')
        if not opened:
            for row in now['terminal_observations']:
                if row['net_ids']==['b']:row['net_ids']=['a']
            for device in now['saved_inventory']['devices']:
                for terminal in device['terminals']:
                    if terminal['net_id']=='b':terminal['net_id']='a'
            for row in now['contact_regions']:
                if row['net_id']=='b':row['net_id']='a'
        boxes=[(500,400,10500,600)] if not opened else [(500,400,4500,600),(6500,400,10500,600)]
        for i,box in enumerate(boxes):now['contact_regions'].append({'net_id':'a' if i==0 else 'b','native_layer_symbol':'metal1_con','polygons':[poly(box)]})
        mf=deepcopy(manifest);mf[subject.KEY]={'baseline_request_binding':deepcopy(binding),'diagnostic_open':opened,'terminal_ids':TIDS,
            'installed':[shape(tuple(v*.001 for v in box)) for box in boxes]}
        return now,mf
    return source,scene,before,make


def evaluate(data,opened=False,mutate=None):
    source,scene,before,make=data;now,manifest=make(opened)
    if mutate:mutate(now,manifest,before)
    return subject.assess(now,manifest,scene,candidate=source,baseline_observation=before,pdk_source='SYNTHETIC_NOT_USED')


@pytest.mark.parametrize('opened',[False,True])
def test_independent_native_partition_positive_and_actual_gap(observations,opened):
    report=evaluate(observations,opened)
    assert report['expected_topology_observed'] is True
    assert report['feedback_resistor_to_base_joined'] is (not opened)
    assert report['full_original_query_polygons_preserved'] is True
    assert report['strict_replay']['status']=='NOT_ESTABLISHED'
    assert all(report[k] is False for k in ('physical_qualified','body_access_verified','feedback_complete','adopted'))


@pytest.mark.parametrize('mutation',['foreign_short','primitive_parameter','missing_old_region','wrong_endpoint_region','lost_body_status','primitive_pin','missing_wire'])
def test_complete_native_partition_and_finite_support_mutations(observations,mutation):
    def change(now,mf,before):
        if mutation=='foreign_short':
            for p in now['terminal_observations']:
                if p['terminal_id']==CID+'.foreign':p['net_ids']=['a']
        elif mutation=='primitive_parameter':now['saved_inventory']['devices'][0]['parameters']['synthetic_dimension']=2.
        elif mutation=='missing_old_region':now['contact_regions'].pop(2)
        elif mutation=='wrong_endpoint_region':now['contact_regions'][1]['net_id']='wrong'
        elif mutation=='lost_body_status':now['terminal_observations'][-1]['status']='CLAIMED_TIE'
        elif mutation=='primitive_pin':now['saved_inventory']['devices'][0]['terminals'][0]['net_id']='c'
        else:now['contact_regions'].pop()
    assert evaluate(observations,mutate=change)['expected_topology_observed'] is False


@pytest.mark.parametrize('mutation',['same_artifact','same_attempt','dbu','profile','top','revision','source','missing_family','extra_family','unavailable_layer'])
def test_stale_or_unadmitted_native_source_is_rejected(observations,mutation):
    def change(now,mf,before):
        if mutation=='same_artifact':now['request_binding']['geometry_artifact_id']='before'
        elif mutation=='same_attempt':now['request_binding']['attempt_id']='before_attempt'
        elif mutation=='dbu':now['request_binding']['dbu_um']=.005
        elif mutation=='profile':now['request_binding']['profile_id']='other'
        elif mutation=='top':now['request_binding']['top_cell']='other'
        elif mutation=='revision':now['request_binding']['source_revision_id']='rev_9'
        elif mutation=='source':now['source_input']={'synthetic':False}
        elif mutation=='missing_family':now['saved_inventory']['devices'].pop()
        elif mutation=='extra_family':now['saved_inventory']['devices'].append(deepcopy(now['saved_inventory']['devices'][0]))
        else:now['unavailable_layers']=['metal1_con']
    with pytest.raises(ValueError):evaluate(observations,mutate=change)


def test_missing_body_does_not_become_implicit_ground(observations):
    report=evaluate(observations)
    assert report['expected_topology_observed'] is True and report['body_access_verified'] is False


def test_old_metal2_support_is_not_silently_skipped(observations):
    source,scene,before,make=observations
    before['contact_regions'].append({'net_id':'c','native_layer_symbol':'metal2_con','polygons':[poly((100,5000,200,6000))]})
    now,mf=make(False);now['contact_regions']=[r for r in now['contact_regions'] if r['native_layer_symbol']!='metal2_con']
    report=subject.assess(now,mf,scene,candidate=source,baseline_observation=before,pdk_source='SYNTHETIC_NOT_USED')
    assert report['expected_topology_observed'] is False and report['full_original_query_polygons_preserved'] is False
