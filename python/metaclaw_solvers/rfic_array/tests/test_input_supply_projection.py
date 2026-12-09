"""Actual integer GDS boundary for the non-additive25b display conversion."""
from copy import deepcopy
from types import SimpleNamespace
import json
import pytest
from metaclaw_core.rfdesign import process_geometry
from metaclaw_solvers.rfic_array import parent_projection as subject,driver_input_access as access
from metaclaw_solvers.rfic_array.tests.test_parent_projection import fixture


def supplied_projection(tmp_path,monkeypatch,*,geometry='current'):
    import pya
    base,phase,scene,driver,project=fixture()
    def shape(name,y):return dict(id=name,layer_id='gds:10:0',outer_um=[[95.,y],[110.,y],[110.,y+.2],[95.,y+.2]],holes_um=[])
    removed=shape('sel_wire_0',195.);retained=shape('retained_common_wire',197.);new=shape('input_rerouted_sel_wire_0',199.)
    old_record=dict(base,schema=access.common.SCHEMA,version=access.common.METAL3_VERSION,artifact_id='synthetic_common24')
    old=subject._project(old_record,base,phase,scene,driver,project,additions=[dict(removed,source_cell_path=base['top_cell']+'/'+access.common.selector.SEL_CELL),retained],circuit_intent=deepcopy(process_geometry.COMMON_BIAS_INTENT))
    owned=dict(removed=[removed],retained=[],identity_map={})
    record=dict(schema=access.SCHEMA,version=access.REROUTE_VERSION,artifact_id='synthetic_input25b',control=None,top_cell=base['top_cell'],installed=[new],sel_reroute=deepcopy(owned))
    root=tmp_path/'source';root.mkdir()
    (root/'input-access.yaml').write_text(json.dumps(record),encoding='utf-8')
    (root/'project.json').write_text(json.dumps(project),encoding='utf-8')
    kl=pya.Layout();kl.dbu=.001;top=kl.create_cell(base['top_cell'])
    def insert(s,offset=(0.,0.),holes=True):
        _,l,d=s['layer_id'].split(':')
        def ring(points):return [pya.Point(round((x+offset[0])*1000),round((y+offset[1])*1000)) for x,y in points]
        poly=pya.Polygon(ring(s['outer_um']))
        if holes:
            for h in s.get('holes_um',[]):poly.insert_hole(ring(h))
        top.shapes(kl.layer(int(l),int(d))).insert(poly)
    insert(phase['scene']['flattened_shapes'][0],(100.,200.),holes=geometry!='filled_source_hole')
    insert(scene['flattened_shapes'][0],(80.,190.));insert(retained);insert(new)
    if geometry=='additive_old_wire':insert(removed)
    if geometry=='foreign_mask':insert(dict(new,id='extra',layer_id='gds:999:7'))
    kl.write(str(root/'parent.gds'))
    w=subject.parent._InspectionInputs();w.tree(root)
    ctx=SimpleNamespace(batch=SimpleNamespace(inputs=w),record=old_record,base=SimpleNamespace(record={'marker':'exact_SEL22'}),source=tmp_path/'old24',check=w.current)
    monkeypatch.setattr(subject,'_routed_projection',lambda *args,**kwargs:deepcopy(old))
    monkeypatch.setattr(access,'reroute_wire_objects',lambda r:deepcopy(owned) if r==ctx.base.record else (_ for _ in ()).throw(ValueError('wrong ancestor')))
    return record,ctx,root,old


def test_exact_reroute_replaces_old_owned_wire_and_preserves_children_ports_holes(tmp_path,monkeypatch):
    r,ctx,root,old=supplied_projection(tmp_path,monkeypatch)
    result=subject._input_supply_projection_current(r,ctx,root);p=result['projection']
    assert p['compound']['source_parent']['version']==access.REROUTE_VERSION
    assert p['masters']['pc_ch_00']==old['projection']['masters']['pc_ch_00']
    assert p['instances']==old['projection']['instances']
    masks=p['masters']['ch_00.interconnect']['mask_polygons_2d']
    assert {m['id'] for m in masks}=={'retained_common_wire','input_rerouted_sel_wire_0'}
    assert p['compound']['parent_transform'] is None and p['physical_qualified'] is False
    assert p['compound']['circuit_intent']==process_geometry.COMMON_BIAS_INTENT


@pytest.mark.parametrize('geometry',['additive_old_wire','filled_source_hole','foreign_mask'])
def test_whole_gds_cannot_be_replaced_by_additive_or_partial_route_checks(tmp_path,monkeypatch,geometry):
    baseline=tmp_path/'baseline';baseline.mkdir()
    r,c,p,_=supplied_projection(baseline,monkeypatch);subject._input_supply_projection_current(r,c,p)
    bad=tmp_path/'bad';bad.mkdir();r,c,p,_=supplied_projection(bad,monkeypatch,geometry=geometry)
    with pytest.raises(ValueError,match='polygons'):subject._input_supply_projection_current(r,c,p)


@pytest.mark.parametrize('bad',['negative','version','ownership','source_mutation'])
def test_foreign_source_and_replayed_legacy_version_cannot_be_renamed25b(tmp_path,monkeypatch,bad):
    r,c,p,_=supplied_projection(tmp_path,monkeypatch);subject._input_supply_projection_current(r,c,p)
    if bad=='negative':r['control']='sel_a_via1'
    elif bad=='version':r['version']=access.VERSION
    elif bad=='ownership':r['sel_reroute']['removed']=[]
    else:(p/'project.json').write_bytes(b'{}')
    with pytest.raises(ValueError):subject._input_supply_projection_current(r,c,p)
