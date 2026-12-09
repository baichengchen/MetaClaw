"""Finite endpoint access without moving pins or reducing foreign keepouts."""
from copy import deepcopy
import json
import os
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import amplifier_two_stage_routes as r
from metaclaw_solvers.rfic_array.tests.test_amplifier_two_stage_routes import fixture
from metaclaw_solvers.rfic_array.tests.test_process_routing import rectangle


def blocked_center():
    scene,record,stack,rule=fixture();rule.update(width_um=.16,clearance_um=.6);rule['values']['M1_a']=.16
    scene['flattened_shapes']=[scene['flattened_shapes'][0],rectangle('b',8,10,5,20,5.24)]
    # Full selected B strip remains accessible at its ends, while the display
    # anchor is inside the unchanged clearance expansion of another conductor.
    scene['flattened_shapes'].append(rectangle('foreign',8,10.625,5.475,19.375,6.5))
    pin=record['terminals'][1];pin.update(polygon_um=[[10,5],[20,5],[20,5.24],[10,5.24]],anchor_um=[15,5.12])
    return scene,record,stack,rule


def test_center_blocked_source_has_separate_finite_access_without_pin_edits():
    scene,record,stack,rule=blocked_center();before=deepcopy((scene,record,rule))
    old=r.plan_base_route(scene,record,stack,rule=rule)
    assert old['path']['reason']=='ANCHOR_CLEARANCE_BLOCKED' and old['version']==r.VERSION
    new=r.plan_base_route(scene,record,stack,rule=rule,finite_access=True)
    assert new['status']=='screened_local_metal_only' and new['version']==r.ACCESS_VERSION
    assert new['path']['source_anchors_um']==[p['anchor_um'] for p in record['terminals']]
    assert new['path']['access_centers_um'][1]!=record['terminals'][1]['anchor_um']
    assert (scene,record,rule)==before
    import pya
    foreign=r._region(scene['flattened_shapes'][2],.005).sized(120)
    wire=pya.Region()
    for shape in new['new_polygons']:wire+=r._region(shape,.005)
    assert (wire&foreign).is_empty()


def test_independent_gap_uses_same_access_and_preserves_all_old_metal():
    scene,record,stack,rule=blocked_center()
    positive=r.plan_base_route(scene,record,stack,rule=rule,finite_access=True)
    negative=r.plan_base_route(scene,record,stack,rule=rule,finite_access=True,conductor_open=True)
    assert positive['status']==negative['status']=='screened_local_metal_only'
    assert positive['path']==negative['path'] and negative['control_polygon']
    import pya
    def region(shapes):
        value=pya.Region()
        for shape in shapes:value+=r._region(shape,.005)
        return value.merged()
    old=region(scene['flattened_shapes'][:2]);a=region(positive['new_polygons']);b=region(negative['new_polygons'])
    assert (b-a).is_empty() and (old&(a-b)).is_empty()
    assert (old+a).merged().count()==1 and (old+b).merged().count()==2


def test_pair_reuses_cumulative_screens_and_keeps_other_stage_unchanged():
    from metaclaw_solvers.rfic_array.tests.test_amplifier_base_pair import pair_fixture
    scene,record,stack,rule=pair_fixture()
    positive=r.plan_base_pair(scene,record,stack,rule=rule,finite_access=True)
    assert positive['status']=='screened_local_metal_only' and positive['version']==r.PAIR_ACCESS_VERSION
    for stage in (1,2):
        control=r.plan_base_pair(scene,record,stack,rule=rule,open_stage=stage,finite_access=True)
        assert control['status']=='screened_local_metal_only'
        assert control['routes'][2-stage]==positive['routes'][2-stage]
        assert control['routes'][stage-1]['path']==positive['routes'][stage-1]['path']


@pytest.mark.parametrize('kind',['slit','edge_touch','clearance'])
def test_candidate_centers_require_full_width_overlap_and_complete_clearance(kind):
    import pya
    island=pya.Region(pya.Box(100,100,300,148));foreign=pya.Region()
    if kind=='slit':island=pya.Region(pya.Box(100,100,300,101))
    elif kind=='edge_touch':foreign=pya.Region(pya.Box(0,0,1000,1000))-pya.Region(pya.Box(300,0,1000,1000))
    else:foreign=island.sized(200)
    found,reason=r._finite_access_centers(island,foreign,anchor=[1.,.62],dbu=.005,width_um=.16,grid_um=.005,bounds=[0,0,5,5])
    # A one-grid horizontal slit can contain a full-width strip, so deliberately
    # use an off-grid one-DBU slit under a coarser source grid for this case.
    if kind=='slit':
        found,reason=r._finite_access_centers(island,foreign,anchor=[1.,.62],dbu=.005,width_um=.16,grid_um=.01,bounds=[0,0,5,5])
    assert found==[] and reason is None


@pytest.mark.parametrize('policy',[None,0,1,'true'])
def test_policy_is_exact_boolean(policy):
    scene,record,stack,rule=fixture()
    with pytest.raises(ValueError):r.plan_base_route(scene,record,stack,rule=rule,finite_access=policy)


def test_opt_in_actual_blocked01_source_replays_old_and_new_policies():
    location=os.environ.get('METACLAW_PA_BASE_SOURCE')
    if not location:pytest.skip('Root must set METACLAW_PA_BASE_SOURCE inside its isolated worker')
    root=Path(location);record=json.loads((root/'physical.json').read_text(encoding='utf-8'));scene=json.loads((root/'scene.json').read_text(encoding='utf-8'))
    pdk=Path(os.environ['METACLAW_PA_BASE_PDK']);rule=r.phase_return_join.rules(pdk);stack=r.process_stack.manifest(pdk)
    old=r.plan_base_pair(scene,record,stack,rule=rule)
    assert old['status']=='blocked' and old['diagnostics'][0]['detail']['path']['reason']=='ANCHOR_CLEARANCE_BLOCKED'
    retained=r.plan_base_pair(scene,record,stack,rule=rule,finite_access=True)
    assert retained['version']==r.PAIR_ACCESS_VERSION
    # Actual363 established a path followed by a real endpoint rule rejection.
    # Preserve that v2 replay; v3 is a separately requested source policy.
    assert retained['status']=='blocked'
    blocked=retained['diagnostics'][0]['detail']
    assert blocked['path']['status']=='proposed'
    assert blocked['diagnostics']==[{'code':'ENDPOINT_WIDTH_OR_NOTCH'}]
    new=r.plan_base_pair(scene,record,stack,rule=rule,finite_access=True,source_rule_spacing=True)
    assert new['version']==r.PAIR_SPACING_VERSION
    assert new['status']=='screened_local_metal_only',new['diagnostics']
    assert record['terminals'] and not new['physical_qualified']
