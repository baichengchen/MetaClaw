"""Whole real synthetic GDS + captured publication boundary; no native runs."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core.rfdesign import circuit_diagnostic as contract,delivery,bundle_transport
from metaclaw_solvers.rfic_array import circuit_diagnostic_export as subject,amplifier_input_feedback as current
from metaclaw_solvers.rfic_array import amplifier_two_stage_physical as physical
from metaclaw_solvers.rfic_array.tests.test_stage2_c13_development_export import source_fixture as c13_source,author_fixture as c13_author
from metaclaw_core.rfdesign.tests.test_circuit_current_routes import continuation


def source_fixture(tmp_path,monkeypatch):
    import pya
    prior_root,old,original,witness,parent,entry,candidate=c13_source(tmp_path,monkeypatch)
    parent['stage2_c13']=subject._stage2_c13_projection_current(prior_root,old,original,witness,parent)
    sample=continuation(parent);modules=[current.access.input_route,current.access,current]
    previous=old;previous_root=prior_root;previous_module=current.access.input_route.feedback
    for i,module in enumerate(modules):
        stage=sample['stages'][i];kl=pya.Layout();kl.read(str(previous_root/previous_module.GDS));top=kl.cell(physical.source.TOP)
        cell=kl.create_cell(module.CELL);polygons=[]
        for p in stage['route']['polygons']:
            poly=pya.Polygon([pya.Point(*q) for q in p['hull_dbu']])
            for h in p['holes_dbu']:poly.insert_hole([pya.Point(*q) for q in h])
            cell.shapes(kl.layer(p['layer'],p['datatype'])).insert(poly)
            polygons.append(dict(id=p['id'],layer_id=f'gds:{p["layer"]}:{p["datatype"]}',outer_um=[[v*.005 for v in q] for q in p['hull_dbu']],
                holes_um=[[[v*.005 for v in q] for q in h] for h in p['holes_dbu']]))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));out=tmp_path/f'current{i}';out.mkdir();kl.write(str(out/module.GDS))
        plan=dict(status=['screened_input_matching_access','screened_input_access','screened_c13_branches'][i],new_polygons=polygons,terminal_ids=stage['terminal_ids'])
        if i==1:
            pin=sample['access_terminals'][0]
            plan.update(control_polygon=None,landing=dict(id=pin['id'],layer=pin['layer'],gds_layer=126,datatype=0,holes_um=[],
                polygon_um=[[v*.005 for v in p] for p in pin['polygon_dbu']],circuit_binding=dict(net='RF_IN',physical_net_verified=False)))
        if i==2:plan.update(omitted_polygons=[],parts=[dict(branch='plus',status='screened'),dict(branch='minus',status='screened')])
        record=dict(schema=module.SCHEMA,version=module.VERSION,case='positive',artifact_id=stage['artifact_id'],parent=deepcopy(previous),
            source_root=str(previous_root),source_artifact_id=previous['artifact_id'],source_binding=deepcopy(parent['source_binding']),
            source_request_binding=deepcopy(stage['parent_native_binding']),dbu_um=.005,top_cell=physical.source.TOP,
            expected_device_count=11,parent_transform=None,plan=plan,**module._claims())
        witness.tree(out);previous,previous_root,previous_module=record,out,module
    return previous_root,previous,original,witness,parent,entry,candidate


def test_current_projection_reconstructs_all_twenty_occurrences_and_whole_masks(tmp_path,monkeypatch):
    root,r,o,w,parent,entry,candidate=source_fixture(tmp_path,monkeypatch);before=deepcopy(parent)
    v=subject._current_routes_projection_current(root,r,o,w,parent)
    contract.validate_development(dict(parent,current_routes=v),entry['reports'][0],candidate=candidate,ancestor=entry['physical_development'])
    assert parent==before and len(v['stages'])==3 and len(v['access_terminals'])==1
    assert [s['route']['id'] for s in v['stages']]==[m.CELL for m in (current.access.input_route,current.access,current)]
    import pya
    from metaclaw_solvers.rfic_array.tests.test_matching_development_export import _dbu_region
    # GDS stores the hole with a zero-width seam in its boundary contour.
    # Test complete material, not the first serialized polygon's hole list.
    expected=pya.Region(pya.Box(710,110,810,210))-pya.Region(pya.Box(730,130,750,150))
    for index in (0,2):
        polygons=v['stages'][index]['route']['polygons']
        assert {(p['layer'],p['datatype']) for p in polygons}=={(8,0)}
        region=_dbu_region(polygons).merged()
        assert (region^expected).is_empty() and region.area()==9600
        assert sum(p.holes() for p in region.each())==1


@pytest.mark.parametrize('change',['old_mask','old_route','old_text','old_transform','new_hole','new_extra','new_transform','extra_cell','missing_cell','control','wrong_parent','source_revision','foreign_face'])
def test_current_projection_refuses_true_geometry_or_source_changes(tmp_path,monkeypatch,change):
    import pya
    root,r,o,w,parent,_,_=source_fixture(tmp_path,monkeypatch)
    subject._current_routes_projection_current(root,r,o,w,parent)
    kl=pya.Layout();kl.read(str(root/current.GDS));top=kl.cell(physical.source.TOP);cell=kl.cell(current.CELL)
    if change=='old_mask':
        retained=kl.cell('XS1_R1');layer=kl.layer(8,0)
        before_mask=pya.Region(retained.begin_shapes_rec(layer)).merged()
        added=pya.Region(pya.Box(20,20,30,30))
        assert (added&before_mask).is_empty() and added.area()==100
        retained.shapes(layer).insert(pya.Box(20,20,30,30))
        after_mask=pya.Region(retained.begin_shapes_rec(layer)).merged()
        assert (after_mask^before_mask).area()==100 and (before_mask-after_mask).is_empty()
    elif change=='old_route':kl.cell(current.access.input_route.CELL).shapes(kl.layer(8,0)).clear()
    elif change=='old_text':kl.cell('XS1_R1').shapes(kl.layer(8,0)).insert(pya.Text('foreign',pya.Trans()))
    elif change=='old_transform':next(top.each_inst()).trans=pya.Trans(1,0)
    elif change=='new_hole':cell.shapes(kl.layer(8,0)).insert(pya.Box(730,130,750,150))
    elif change=='new_extra':cell.shapes(kl.layer(999,0)).insert(pya.Box(0,0,2,2))
    elif change=='new_transform':next(i for i in top.each_inst() if i.cell_index==cell.cell_index()).trans=pya.Trans(1,0)
    elif change=='extra_cell':top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
    elif change=='missing_cell':next(i for i in top.each_inst() if i.cell_index==cell.cell_index()).delete()
    elif change=='control':r['case']='missing_plus_via1'
    elif change=='wrong_parent':r['source_artifact_id']='foreign'
    elif change=='source_revision':r['source_binding']['design_revision_id']='foreign'
    else:r['parent']['plan']['landing']['layer']='Metal5'
    kl.write(str(root/current.GDS))
    if change=='old_mask':
        reopened=pya.Layout();reopened.read(str(root/current.GDS))
        disk_mask=pya.Region(reopened.cell('XS1_R1').begin_shapes_rec(reopened.layer(8,0))).merged()
        assert (disk_mask^before_mask).area()==100 and (disk_mask^after_mask).is_empty()
    fresh=physical._Witness()
    for folder in w.trees:fresh.tree(folder)
    with pytest.raises(ValueError):subject._current_routes_projection_current(root,r,o,fresh,parent)


def author_fixture(tmp_path,monkeypatch):
    bundle,root,entry,old,source,pdk,c13,calls=c13_author(tmp_path,monkeypatch)
    candidate=bundle['circuit_diagnostics'][entry['id']]['cmim_candidates'][0]
    candidate['physical_development']['stage2_c13']=c13;value=continuation(candidate['physical_development'])
    matching=old['parent']['parent']['parent'];record=dict(parent={},pdk_source=str(pdk))
    original=dict(artifact_id=entry['physical_development']['artifact_id'],source_report=deepcopy(entry['reports'][0]))
    witness=physical._Witness();witness.tree(root);witness.tree(pdk);events=[]
    class Operation:
        _original=original;_witness=witness;closed=False
        def verify(self,path):events.append('verify');self.check();return record
        def check(self):
            if self.closed:raise ValueError('closed')
            witness.current()
    @contextmanager
    def owned(path,*,cancelled=None):
        op=Operation();events.append('admit')
        try:yield op;op.check()
        finally:op.closed=True
    monkeypatch.setattr(current,'_record_operation',owned);monkeypatch.setattr(current,'_matching',lambda _:matching)
    monkeypatch.setattr(subject,'_current_routes_projection_current',lambda *_:deepcopy(value))
    return bundle,root,entry,source,pdk,value,events


def test_current_author_preserves_every_old_member_through_publication(tmp_path,monkeypatch):
    bundle,root,entry,_,_,value,events=author_fixture(tmp_path,monkeypatch);before=deepcopy(bundle);out=tmp_path/'published'
    with subject._current_routes_development(bundle,interstage_root=root,comparison_id=entry['id'],publication_root=out) as (result,check):
        out.mkdir();file=out/'inspection.json';wire=delivery.serialize_bundle(result,compact=True);file.write_text(wire,encoding='utf-8');check()
        assert bundle_transport.load_bundle_transport(file.read_text(encoding='utf-8'))==result
        stripped=deepcopy(result);assert stripped['circuit_diagnostics'][entry['id']]['cmim_candidates'][0]['physical_development'].pop('current_routes')==value
        assert stripped==before and bundle==before and events==['admit','verify']
    with pytest.raises(ValueError,match='closed'):check()


@pytest.mark.parametrize('change',['captured_byte','pcell_membership','cancel'])
def test_current_author_keeps_owned_ancestry_live_after_projection(tmp_path,monkeypatch,change):
    bundle,root,entry,source,pdk,_,_=author_fixture(tmp_path,monkeypatch)
    subject.extend_current_routes_development(bundle,interstage_root=root,comparison_id=entry['id'])
    cancelled=[False]
    with pytest.raises((ValueError,InterruptedError)):
        with subject._current_routes_development(bundle,interstage_root=root,comparison_id=entry['id'],cancelled=lambda:cancelled[0]) as (_,check):
            if change=='captured_byte':source.write_bytes(source.read_bytes()+b' changed')
            elif change=='pcell_membership':(pdk/'foreign.py').write_text('# unadmitted',encoding='utf-8')
            else:cancelled[0]=True
            check()
