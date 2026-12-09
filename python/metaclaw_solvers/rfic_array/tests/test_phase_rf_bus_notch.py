"""Actual13 endpoint notch is not exempt merely because its rail is permitted."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import phase_rf_bus as subject,phase_delay_branch as branch
from metaclaw_solvers.rfic_array import physical_design,process_stack,process_repair,process_routing
ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'

@pytest.fixture(scope='module')
def actual():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Actual13 source unavailable')
    root=Path(pointer.read_text().strip());path=root/'phase-rf-input-positive-13/process-geometry.json'
    if not path.is_file():pytest.skip('Actual failed13 source unavailable')
    master=next(iter(json.loads(path.read_text())['masters'].values()));mf=master['manifest'];scene=master['scene']
    old=mf[subject.KEY];assert old['generator_version']==subject.LEGACY_VERSION
    base=deepcopy(scene);base['flattened_shapes']=[s for s in base['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]!=subject.CELL]
    manifest=deepcopy(mf);manifest.pop(subject.KEY);stack=process_stack.manifest(PDK);rule=process_repair.gate_metal3_rules(PDK)
    audit=process_routing.audit_component(branch._candidate(base,manifest,stack),'pc_ch_00')
    selected,shapes,_=subject._select(base,manifest,stack,rule,audit);dbu=scene['source']['precision_m']*1e6
    return old,selected,[(s,branch._region(s,dbu)) for s in shapes],rule,dbu


def region(shapes,dbu):
    import pya
    result=pya.Region()
    for s in shapes:result+=branch._region(s,dbu)
    return result.merged()


def test_actual13_notch_geometry_and_source_rule_then_exact_fill(actual):
    import pya
    old,ends,rows,rule,dbu=actual;before=region(old['installed']['polygons']+ends,dbu)
    threshold=round(float(rule['authority']['values_um']['Mn_b'])/dbu)
    assert threshold*dbu==pytest.approx(.21)
    assert before.notch_check(threshold).size()==1
    # Independent expected polygon from official actual13 marker, not generated recipe.
    expected=process_routing._polygon([[-30.41,121.775],[-30.28,121.775],[-30.28,122.785],[-30.41,122.785]],[],dbu)
    assert (pya.Region(expected)&before).is_empty()
    fixed=subject._install_endpoint_safe(old['plan'],rule=rule,dbu=dbu,source_shapes=ends,shape_regions=rows)
    filled=region(fixed['polygons']+ends,dbu);added=filled-before
    assert (added^pya.Region(expected)).is_empty()
    assert filled.notch_check(threshold).is_empty()
    assert len(fixed['endpoint_notch_repair']['fills'])==1
    assert fixed['endpoint_notch_repair']['fills'][0]['added_area_um2']==pytest.approx(.13*1.01)


def test_actual13_gap_remains_independent_after_same_endpoint_fill(actual):
    old,ends,rows,rule,dbu=actual
    pos=subject._install_endpoint_safe(old['plan'],rule=rule,dbu=dbu,source_shapes=ends,shape_regions=rows)
    neg=subject._install_endpoint_safe(old['plan'],rule=rule,dbu=dbu,source_shapes=ends,shape_regions=rows,conductor_open=True)
    assert pos['endpoint_notch_repair']==neg['endpoint_notch_repair']
    positive=region(pos['polygons'],dbu);negative=region(neg['polygons'],dbu)
    assert positive.count()==1 and negative.count()==2 and (negative-positive).is_empty()
    assert (positive-negative).area()*dbu**2==pytest.approx(.2*.6)


@pytest.mark.parametrize('mask',['metal3_drw','metal3_filler','via2_drw','via3_drw'])
def test_fill_rejects_actual_foreign_geometry_without_endpoint_waiver(actual,mask):
    old,ends,rows,rule,dbu=actual
    foreign={'id':'actual_foreign','layer_id':rule['source_masks'][mask],
        'outer_um':[[-30.40,121.80],[-30.30,121.80],[-30.30,121.90],[-30.40,121.90]],'holes_um':[]}
    with pytest.raises(ValueError,match='foreign metal/filler/cut'):
        subject._install_endpoint_safe(old['plan'],rule=rule,dbu=dbu,source_shapes=ends,
            shape_regions=rows+[(foreign,branch._region(foreign,dbu))])


def test_historical13_is_inspectable_but_not_claimed_rule_pass(actual):
    old,*_=actual
    assert old['installed'].get('endpoint_notch_repair') is None
    assert old['physical_qualified'] is False


def test_reimport_polygon_numbers_do_not_change_endpoint_semantics(actual):
    old,ends,rows,rule,dbu=actual
    first=subject._install_endpoint_safe(old['plan'],rule=rule,dbu=dbu,source_shapes=ends,shape_regions=rows)
    changed=deepcopy(ends);mapping={s['id']:s['id']+'.reimport_17' for s in ends}
    for s in changed:s['id']=mapping[s['id']]
    renamed=[]
    for s,r in rows:
        s=deepcopy(s)
        if s['id'] in mapping:s['id']=mapping[s['id']]
        renamed.append((s,r))
    second=subject._install_endpoint_safe(old['plan'],rule=rule,dbu=dbu,source_shapes=changed,shape_regions=renamed)
    assert first==second
    endpoint=first['endpoint_notch_repair']['fills'][0]['endpoint']
    assert endpoint['terminal_id']=='pc_ch_00.m_in_dly_ser.D'
    assert endpoint['layer_id']=='gds:30:0' and endpoint['occurrence'].endswith(':m_in_dly_ser')
    assert endpoint['polygon_dbu']['outer_dbu']==[[-6056,24355],[-6056,25037],[-5998,25037],[-5998,24355]]


def test_real_endpoint_region_change_is_not_renumbering(actual):
    old,ends,rows,rule,dbu=actual
    first=subject._install_endpoint_safe(old['plan'],rule=rule,dbu=dbu,source_shapes=ends,shape_regions=rows)
    changed=deepcopy(ends)
    # Keep the semantic terminal but move one complete side by one source DBU.
    for p in changed[1]['outer_um']:
        if abs(p[0]+30.28)<1e-8:p[0]+=dbu
    altered={s['id']:s for s in changed}
    newrows=[(altered[s['id']],branch._region(altered[s['id']],dbu)) if s['id'] in altered else (s,r) for s,r in rows]
    second=subject._install_endpoint_safe(old['plan'],rule=rule,dbu=dbu,source_shapes=changed,shape_regions=newrows)
    assert first['endpoint_notch_repair']['fills'][0]['endpoint']!=second['endpoint_notch_repair']['fills'][0]['endpoint']
    assert first['endpoint_notch_repair']['polygons']!=second['endpoint_notch_repair']['polygons']
