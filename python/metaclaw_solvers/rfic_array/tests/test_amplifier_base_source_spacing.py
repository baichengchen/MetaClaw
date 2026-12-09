"""Synthetic exact polygon/source-rule tests; no native or RF qualification."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import amplifier_two_stage_routes as r
from metaclaw_solvers.rfic_array.tests.test_amplifier_base_finite_access import blocked_center


def source_rule(tmp_path):
    _,_,_,rule=blocked_center()
    table=tmp_path/'rules.json';deck=tmp_path/'metal1.drc'
    table.write_text(json.dumps({'drc_rules':r._M1_VALUES}),encoding='utf-8')
    deck.write_text(r._M1_CODE+'\n',encoding='utf-8')
    rule.update(minimum_area_um2=.09,control_gap_um=.6,
        values={k:v for k,v in r._M1_VALUES.items() if k not in ('M1_g','M1_g_min','M1_i')},
        authority={'rule_table':str(table),'metal1_rules':str(deck)})
    return rule


@pytest.mark.parametrize('edit',['width','length','new_statement','table','caller'])
def test_changed_executable_or_table_cannot_admit_spacing_policy(tmp_path,edit):
    rule=source_rule(tmp_path);deck=Path(rule['authority']['metal1_rules'])
    if edit=='width':deck.write_text(r._M1_CODE.replace('m1_e_width.um)','m1_f_width.um)'),encoding='utf-8')
    elif edit=='length':deck.write_text(r._M1_CODE.replace('0.001.um','0.002.um'),encoding='utf-8')
    elif edit=='new_statement':deck.write_text(r._M1_CODE+'\nmetal1_drw = metal1_drw.not(npn13g2)\n',encoding='utf-8')
    elif edit=='table':
        values=dict(r._M1_VALUES,M1_b=.17);Path(rule['authority']['rule_table']).write_text(json.dumps({'drc_rules':values}),encoding='utf-8')
    else:rule['values']['M1_b']=False
    with pytest.raises(ValueError):r._spacing_rule(rule)


@pytest.mark.parametrize('width,clearance',[(.24,.18),(.31,.22),(10.01,.6)])
def test_keepout_uses_full_merged_width_not_bbox_or_length(tmp_path,width,clearance):
    import pya
    rule=r._spacing_rule(source_rule(tmp_path));dbu=.005
    # Short and long lines intentionally receive the same conservative width
    # envelope; no projected-length exemption is taken.
    for length in (max(1.,width+1.),30.):
        metal=pya.Region(pya.Box(0,0,round(length/dbu),round(width/dbu)))
        keep=r._conditional_keepout(metal,rule,dbu);distance=round(clearance/dbu)
        assert keep.bbox().bottom==-distance
        assert keep.bbox().top==round(width/dbu)+distance
    # Two touching sub-width source objects must be merged before classifying.
    metal=pya.Region(pya.Box(0,0,6000,31))+pya.Region(pya.Box(0,31,6000,62))
    assert r._conditional_keepout(metal,rule,dbu).bbox().bottom==-44


def test_hollow_large_bbox_is_not_wide_solid_metal(tmp_path):
    import pya
    rule=r._spacing_rule(source_rule(tmp_path))
    ring=pya.Region(pya.Box(0,0,4000,4000))-pya.Region(pya.Box(40,40,3960,3960))
    assert r._width_core(ring,10.,.005).is_empty()
    assert r._conditional_keepout(ring,rule,.005).bbox().left==-36


def test_prospective_endpoint_widening_and_notch_fail(tmp_path):
    import pya
    rule=r._spacing_rule(source_rule(tmp_path));dbu=.005
    foreign=pya.Region(pya.Box(0,100,600,140))
    narrow=pya.Region(pya.Box(0,0,600,40))
    assert r._prospective_spacing(narrow,foreign,pya.Region(),rule,dbu)==[]
    widened=pya.Region(pya.Box(0,0,600,62))  # .19 gap, .31 wide -> M1.e
    assert 'M1.e' in r._prospective_spacing(widened,foreign,pya.Region(),rule,dbu)
    notched=pya.Region(pya.Box(0,0,400,400))-pya.Region(pya.Box(100,100,120,400))
    assert 'M1.b' in r._prospective_spacing(notched,pya.Region(),pya.Region(),rule,dbu)


def test_non_manhattan_outer_or_hole_fails_closed(tmp_path):
    import pya
    rule=r._spacing_rule(source_rule(tmp_path))
    triangle=pya.Region(pya.Polygon([pya.Point(0,0),pya.Point(100,0),pya.Point(0,100)]))
    with pytest.raises(ValueError,match='Manhattan'):r._conditional_keepout(triangle,rule,.005)
    shape=pya.Polygon(pya.Box(0,0,400,400));shape.insert_hole([pya.Point(40,40),pya.Point(140,40),pya.Point(40,140)])
    with pytest.raises(ValueError,match='Manhattan'):r._conditional_keepout(pya.Region(shape),rule,.005)


def test_v3_is_explicit_and_preserves_legacy_source_and_pins(tmp_path):
    scene,record,stack,_=blocked_center();rule=source_rule(tmp_path);before=deepcopy((scene,record,rule))
    old=r.plan_base_route(scene,record,stack,rule=rule,finite_access=True)
    new=r.plan_base_route(scene,record,stack,rule=rule,finite_access=True,source_rule_spacing=True)
    assert old['version']==r.ACCESS_VERSION and 'spacing_policy' not in old['rule']
    assert new['version']==r.SPACING_VERSION and new['rule']['spacing_policy']['id']==r.SPACING_POLICY
    assert new['status']=='screened_local_metal_only',new['diagnostics']
    assert new['path']['endpoint_union_screen']=='complete_island_plus_access_tile_width_and_notch'
    assert (scene,record,rule)==before
    assert r.plan_base_route(scene,record,stack,rule=rule,finite_access=True)==old
    gap=r.plan_base_route(scene,record,stack,rule=rule,finite_access=True,source_rule_spacing=True,conductor_open=True)
    assert gap['status']=='screened_local_metal_only' and gap['path']==new['path']


@pytest.mark.parametrize('value',[None,0,1,'true'])
def test_exact_policy_type(value,tmp_path):
    scene,record,stack,_=blocked_center()
    with pytest.raises(ValueError):r.plan_base_route(scene,record,stack,rule=source_rule(tmp_path),finite_access=True,source_rule_spacing=value)


def test_spacing_policy_requires_explicit_finite_access(tmp_path):
    scene,record,stack,_=blocked_center()
    with pytest.raises(ValueError,match='requires explicit'):r.plan_base_pair(scene,record,stack,rule=source_rule(tmp_path),source_rule_spacing=True)


def test_endpoint_tiles_cannot_pass_with_width_or_notch_violation(tmp_path):
    import pya
    rule=r._spacing_rule(source_rule(tmp_path));island=pya.Region(pya.Box(0,0,3720,48))
    found,reason=r._finite_access_centers(island,pya.Region(),anchor=[9.3,.12],dbu=.005,
        width_um=.16,grid_um=.005,bounds=[-2,-2,22,2],screen_rule=rule)
    assert found and reason is None
    for x,y in found:
        x,y=round(x/.005),round(y/.005);joined=(island+pya.Region(pya.Box(x-16,y-16,x+16,y+16))).merged()
        assert joined.width_check(32).is_empty() and joined.notch_check(36).is_empty()


def test_bounded_v3_candidates_are_screened_and_deterministic(tmp_path):
    import pya
    rule=r._spacing_rule(source_rule(tmp_path));dbu=.005
    boxes=[pya.Box(0,0,32000,200)]+[pya.Box(i*400,200,i*400+200,400) for i in range(80)]
    def region(items):
        value=pya.Region()
        for box in items:value.insert(box)
        return value.merged()
    island=region(boxes)
    args=dict(anchor=[.5,.5],dbu=dbu,width_um=.16,grid_um=.005,
        bounds=[-2,-2,175,5],screen_rule=rule)
    # Legacy callers still fail at the return bound; only the explicit v3
    # nearest-target policy selects a bounded subset of already screened points.
    assert r._finite_access_centers(island,pya.Region(),**args)==([],'ACCESS_CANDIDATE_BOUND')
    selected,reason=r._finite_access_centers(island,pya.Region(),target_anchor=[170.,1.],**args)
    assert reason is None and len(selected)==512
    assert r._finite_access_centers(region(reversed(boxes)),pya.Region(),target_anchor=[170.,1.],**args)==(selected,None)
    def rank(point):
        x,y=(round(v/dbu) for v in point)
        return (abs(x-34000)+abs(y-200),abs(x-100)+abs(y-100),(x,y))
    assert selected==sorted(selected,key=rank)
    for x,y in selected:
        x,y=round(x/dbu),round(y/dbu);tile=pya.Region(pya.Box(x-16,y-16,x+16,y+16))
        overlap=(tile&island).merged();joined=(island+tile).merged()
        assert not overlap.is_empty()
        assert joined.width_check(32).is_empty() and joined.notch_check(36).is_empty()


def test_target_on_distant_foreign_island_cannot_grant_access(tmp_path):
    import pya
    rule=r._spacing_rule(source_rule(tmp_path));dbu=.005
    island=pya.Region(pya.Box(0,0,800,200))
    other=pya.Region(pya.Box(20000,0,20800,200))
    selected,reason=r._finite_access_centers(island,other.sized(36),anchor=[2.,.5],
        target_anchor=[102.,.5],dbu=dbu,width_um=.16,grid_um=.005,
        bounds=[-2,-2,110,5],screen_rule=rule)
    assert selected and reason is None
    for x,y in selected:
        x,y=round(x/dbu),round(y/dbu);tile=pya.Region(pya.Box(x-16,y-16,x+16,y+16))
        assert not (tile&island).is_empty()
        assert (tile&other.sized(36)).is_empty()
        assert tile.bbox().right<20000


def test_shared_screened_caller_without_v3_policy_keeps_legacy_selection(monkeypatch,tmp_path):
    import pya
    rule=source_rule(tmp_path);calls=[]
    def capture(*args,**kwargs):
        calls.append(kwargs)
        return [],'ACCESS_CANDIDATE_BOUND'
    monkeypatch.setattr(r,'_finite_access_centers',capture)
    result=r._finite_access_path([pya.Region(),pya.Region()],pya.Region(),
        anchors=[[0.,0.],[1.,0.]],bounds=[-2,-2,2,2],rule=rule,dbu=.005,screen_endpoints=True)
    assert result==dict(status='blocked',reason='ACCESS_CANDIDATE_BOUND',visited_nodes=0)
    assert calls[0]['target_anchor'] is None and calls[0]['screen_rule'] is rule


def test_v3_backtracks_after_complete_join_has_a_notch(monkeypatch,tmp_path):
    import pya
    rule=r._spacing_rule(source_rule(tmp_path));dbu=.005
    islands=[pya.Region(pya.Box(0,0,200,200)),pya.Region(pya.Box(800,0,1000,200))]
    allowed=(islands[0]+islands[1]).merged();calls=[]
    def centers(island,foreign,**kwargs):
        return ([[.5,.5],[.5,.6]] if kwargs['anchor'][0]<1 else [[4.5,.5]]),None
    def planner(a,b,**kwargs):
        calls.append((a,b))
        # This first route has supported endpoints, but its horizontal span
        # creates a .02 um notch above the right island. The next route is direct.
        line=[a,[2.,.5],[2.,1.1],[4.5,1.1],b] if len(calls)==1 else [a,[a[0],b[1]],b]
        return dict(status='proposed',centerline_um=line,visited_nodes=3)
    monkeypatch.setattr(r,'_finite_access_centers',centers)
    monkeypatch.setattr(r.process_repair,'plan_metal2_path',planner)
    def screen(path):
        return r._base_wire_screen(r._base_wire(path,rule,dbu),allowed,pya.Region(),pya.Region(),pya.Region(),rule,dbu,source_rule_spacing=True)
    result=r._finite_access_path(islands,pya.Region(),anchors=[[.5,.5],[4.5,.5]],
        bounds=[-1,-1,6,3],rule=rule,dbu=dbu,screen_endpoints=True,candidate_screen=screen)
    assert result['status']=='proposed' and len(calls)==2
    rejected=result['access_attempts'][0]
    assert rejected['status']=='rejected_prospective_metal'
    assert 'ENDPOINT_WIDTH_OR_NOTCH' in {d['code'] for d in rejected['diagnostics']}
    assert rejected['centerline_um'][2]==[2.,1.1]
    assert screen(result)==[]


def test_v3_rejected_prospective_paths_consume_the_same_64_attempt_bound(monkeypatch,tmp_path):
    import pya
    rule=r._spacing_rule(source_rule(tmp_path));calls=[]
    def centers(island,foreign,**kwargs):
        return [[kwargs['anchor'][0],i*.005] for i in range(9)],None
    def planner(a,b,**kwargs):
        calls.append((a,b));return dict(status='proposed',centerline_um=[a,b],visited_nodes=2)
    monkeypatch.setattr(r,'_finite_access_centers',centers)
    monkeypatch.setattr(r.process_repair,'plan_metal2_path',planner)
    result=r._finite_access_path([pya.Region(),pya.Region()],pya.Region(),anchors=[[0.,0.],[5.,0.]],
        bounds=[-1,-1,6,3],rule=rule,dbu=.005,screen_endpoints=True,
        candidate_screen=lambda path:[dict(code='PROSPECTIVE_SOURCE_METAL1_SPACING',rules=['M1.e'])])
    assert result['status']=='blocked' and result['reason']=='ACCESS_ROUTE_SEARCH_BOUND'
    assert len(calls)==len(result['access_attempts'])==64 and result['visited_nodes']==128
    assert all(a['status']=='rejected_prospective_metal' for a in result['access_attempts'])
    assert result['endpoint_candidate_selection']['search_completeness'] is False


def test_prospective_callback_is_not_admitted_for_legacy_shared_policy(tmp_path):
    import pya
    with pytest.raises(ValueError,match='explicit v3'):
        r._finite_access_path([pya.Region(),pya.Region()],pya.Region(),anchors=[[0.,0.],[1.,0.]],
            bounds=[-1,-1,2,2],rule=source_rule(tmp_path),dbu=.005,screen_endpoints=True,
            candidate_screen=lambda path:[])
