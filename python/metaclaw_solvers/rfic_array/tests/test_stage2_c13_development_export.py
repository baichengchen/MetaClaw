"""Actual GDS boundary with synthetic ancestry; no native execution."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import circuit_diagnostic as contract
from metaclaw_core.rfdesign.tests.test_circuit_stage2_c13_development import supplied_stage2_c13_development
from metaclaw_solvers.rfic_array import amplifier_interstage_feedback as route,circuit_diagnostic_export as exporter
from metaclaw_solvers.rfic_array import amplifier_two_stage_physical as physical
from metaclaw_solvers.rfic_array.tests.test_second_interstage_development_export import source_fixture as second_source,author_fixture as second_author


def source_fixture(tmp_path,monkeypatch):
    import pya
    prior_root,first,original,witness,matching,entry,candidate=second_source(tmp_path,monkeypatch)
    parent=deepcopy(matching)
    parent['second_interstage']=exporter._second_interstage_projection_current(prior_root,first,original,witness,matching)
    _,sample=supplied_stage2_c13_development();second=sample['cmim_candidates'][0]['physical_development']['stage2_c13']
    kl=pya.Layout();kl.read(str(prior_root/route.second.GDS));top=kl.cell(physical.source.TOP);cell=kl.create_cell(route.CELL)
    polygons=[]
    for p in second['route']['polygons']:
        poly=pya.Polygon([pya.Point(*v) for v in p['hull_dbu']])
        for h in p['holes_dbu']:poly.insert_hole([pya.Point(*v) for v in h])
        cell.shapes(kl.layer(p['layer'],p['datatype'])).insert(poly)
        polygons.append(dict(id=p['id'],layer_id=f'gds:{p["layer"]}:{p["datatype"]}',outer_um=[[v*.005 for v in q] for q in p['hull_dbu']],
            holes_um=[[[v*.005 for v in q] for q in h] for h in p['holes_dbu']]))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));root=tmp_path/'c13';root.mkdir();kl.write(str(root/route.GDS));witness.tree(root)
    record=dict(schema=route.SCHEMA,version=route.VERSION,artifact_id=second['artifact_id'],case='positive',parent=first,
        source_root=str(prior_root),source_artifact_id=first['artifact_id'],source_binding=deepcopy(first['source_binding']),
        source_request_binding=deepcopy(second['parent_native_binding']),expected_device_count=11,parent_transform=None,**route._claims(),
        plan=dict(status='screened_c13_branches',omitted_polygons=[],parts=[dict(branch='plus',status='screened'),dict(branch='minus',status='screened')],new_polygons=polygons,terminal_ids=list(contract.STAGE2_C13_TERMINALS)))
    return root,record,original,witness,parent,entry,candidate


def test_c13_projection_keeps_all_old_masks_occurrences_and_holes(tmp_path,monkeypatch):
    root,r,o,w,parent,entry,candidate=source_fixture(tmp_path,monkeypatch);before=deepcopy(parent)
    value=exporter._stage2_c13_projection_current(root,r,o,w,parent)
    assert parent==before and value['parent_artifact_id']==parent['second_interstage']['artifact_id']
    contract.validate_development(dict(parent,stage2_c13=value),entry['reports'][0],candidate=candidate,ancestor=entry['physical_development'])
    from metaclaw_solvers.rfic_array.tests.test_matching_development_export import _dbu_region
    region=_dbu_region(value['route']['polygons']).merged()
    assert region.area()==19200 and sum(p.holes() for p in region.each())==2


@pytest.mark.parametrize('defect',['top','old_mask','old_first_route','old_text','old_transform','hole','layer','transform','duplicate','control','parent_projection'])
def test_c13_projection_rejects_whole_geometry_and_parent_changes(tmp_path,monkeypatch,defect):
    import pya
    root,r,o,w,parent,_,_=source_fixture(tmp_path,monkeypatch)
    exporter._stage2_c13_projection_current(root,r,o,w,parent)
    kl=pya.Layout();kl.read(str(root/route.GDS));top=kl.cell(physical.source.TOP);cell=kl.cell(route.CELL)
    if defect=='top':top.shapes(kl.layer(8,0)).insert(pya.Box(10000,0,10010,10))
    elif defect=='old_mask':kl.cell(route.first.matching.base.CELL).shapes(kl.layer(8,0)).insert(pya.Box(60,110,70,120))
    elif defect=='old_first_route':kl.cell(route.second.CELL).shapes(kl.layer(8,0)).clear()
    elif defect=='old_text':kl.cell('XS1_R1').shapes(kl.layer(8,0)).insert(pya.Text('changed',pya.Trans()))
    elif defect=='old_transform':next(top.each_inst()).trans=pya.Trans(1,0)
    elif defect=='hole':cell.shapes(kl.layer(8,0)).insert(pya.Box(730,130,750,150))
    elif defect=='layer':cell.shapes(kl.layer(999,0)).insert(pya.Box(1,1,10,10))
    elif defect=='transform':next(i for i in top.each_inst() if i.cell_index==cell.cell_index()).trans=pya.Trans(1,0)
    elif defect=='duplicate':top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
    elif defect=='control':r['case']='missing_plus_via1'
    else:parent['second_interstage']['route']['polygons'][0]['hull_dbu'][0][0]+=1
    kl.write(str(root/route.GDS));fresh=physical._Witness();fresh.tree(root);fresh.tree(Path(r['source_root']))
    with pytest.raises(ValueError):exporter._stage2_c13_projection_current(root,r,o,fresh,parent)


def author_fixture(tmp_path,monkeypatch):
    bundle,root,entry,first,source,pdk,prior_delta,_=second_author(tmp_path,monkeypatch)
    candidate=bundle['circuit_diagnostics'][entry['id']]['cmim_candidates'][0]
    candidate['physical_development']['second_interstage']=deepcopy(prior_delta)
    second=supplied_stage2_c13_development()[1]['cmim_candidates'][0]['physical_development']['stage2_c13']
    original=dict(artifact_id=entry['physical_development']['artifact_id'],source_report=deepcopy(entry['reports'][0]))
    record=dict(parent=deepcopy(first),pdk_source=str(pdk))
    witness=physical._Witness();witness.tree(root);witness.tree(pdk);calls=[]
    class Operation:
        _original=original;_witness=witness;closed=False
        def verify(self,path):calls.append(('verify',path));self.check();return record
        def check(self):
            if self.closed:raise ValueError('closed')
            witness.current()
    @contextmanager
    def owned(path,*,cancelled=None):
        calls.append(('admit',path));op=Operation()
        try:yield op;op.check()
        finally:op.closed=True
    monkeypatch.setattr(route,'_record_operation',owned)
    monkeypatch.setattr(exporter,'_stage2_c13_projection_current',lambda *_:deepcopy(second))
    return bundle,root,entry,record,source,pdk,second,calls


def test_c13_author_preserves_every_retained_member(tmp_path,monkeypatch):
    bundle,root,entry,_,_,_,second,calls=author_fixture(tmp_path,monkeypatch);before=deepcopy(bundle)
    result=exporter.extend_stage2_c13_development(bundle,interstage_root=root,comparison_id=entry['id'])
    assert result['circuit_diagnostics'][entry['id']]['cmim_candidates'][0]['physical_development'].pop('stage2_c13')==second
    assert result==before and bundle==before and [r[0] for r in calls]==['admit','verify']


def test_c13_publication_holds_one_operation_through_actual_file_reopen(tmp_path,monkeypatch):
    from metaclaw_core.rfdesign import bundle_transport,delivery
    from metaclaw_core.rfdesign.records import has_errors
    bundle,root,entry,_,_,_,_,calls=author_fixture(tmp_path,monkeypatch);out=tmp_path/'published'
    with exporter._stage2_c13_development(bundle,interstage_root=root,comparison_id=entry['id'],publication_root=out) as (result,current):
        out.mkdir();target=out/'inspection.json';wire=delivery.serialize_bundle(result,compact=True)
        target.write_text(wire,encoding='utf-8');current()
        reopened=bundle_transport.load_bundle_transport(target.read_text(encoding='utf-8'))
        assert reopened==result and not has_errors(delivery.reopen_bundle(reopened)['issues'])
        current();assert [r[0] for r in calls]==['admit','verify']
    with pytest.raises(ValueError,match='closed'):current()


def test_c13_publication_refuses_consumed_input_destination(tmp_path,monkeypatch):
    bundle,root,entry,_,_,pdk,_,_=author_fixture(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='overlaps'):
        with exporter._stage2_c13_development(bundle,interstage_root=root,comparison_id=entry['id'],publication_root=pdk):
            pytest.fail('Must reject publication over an admitted source')


@pytest.mark.parametrize('defect',['missing_first','duplicate','execution','source_bytes','pcell_membership'])
def test_c13_author_rejects_foreign_or_mutated_inputs(tmp_path,monkeypatch,defect):
    bundle,root,entry,record,source,pdk,second,_=author_fixture(tmp_path,monkeypatch)
    exporter.extend_stage2_c13_development(bundle,interstage_root=root,comparison_id=entry['id'])
    d=bundle['circuit_diagnostics'][entry['id']]['cmim_candidates'][0]['physical_development']
    if defect=='missing_first':d.pop('first_interstage')
    elif defect=='duplicate':d['stage2_c13']=deepcopy(second)
    elif defect=='execution':record['parent']['parent']['parent']['selected_execution_receipt']['ledger_receipt']['id']='wrong'
    else:
        def changed(*args):
            (source if defect=='source_bytes' else pdk/'new.py').write_bytes(b'changed');return deepcopy(second)
        monkeypatch.setattr(exporter,'_stage2_c13_projection_current',changed)
    with pytest.raises(ValueError):exporter.extend_stage2_c13_development(bundle,interstage_root=root,comparison_id=entry['id'])


@pytest.mark.parametrize('defect',['source_bytes','source_member','pcell_bytes','pcell_member','cancel','caller_error'])
def test_c13_publication_lifetime_cannot_escape_or_rebase(tmp_path,monkeypatch,defect):
    bundle,root,entry,_,source,pdk,_,_=author_fixture(tmp_path,monkeypatch);stop=[False]
    with exporter._stage2_c13_development(bundle,interstage_root=root,comparison_id=entry['id']) as (_,current):current()
    expected=InterruptedError if defect=='cancel' else RuntimeError if defect=='caller_error' else ValueError
    with pytest.raises(expected):
        with exporter._stage2_c13_development(bundle,interstage_root=root,comparison_id=entry['id'],cancelled=lambda:stop[0]) as (_,current):
            current()
            if defect=='cancel':stop[0]=True
            elif defect=='caller_error':raise RuntimeError('synthetic publication failure')
            else:
                p={'source_bytes':source,'source_member':root/'new','pcell_bytes':pdk/'a.py','pcell_member':pdk/'new.py'}[defect]
                p.write_bytes(b'X'*len(p.read_bytes()) if p.exists() else b'new')
    with pytest.raises(ValueError,match='closed'):current()


@pytest.mark.parametrize('defect',['missing_minus_control','omitted_cut','minus_unscreened','branch_alias'])
def test_c13_projection_rejects_control_or_incomplete_branch_source(tmp_path,monkeypatch,defect):
    root,r,o,w,parent,_,_=source_fixture(tmp_path,monkeypatch)
    exporter._stage2_c13_projection_current(root,r,o,w,parent)
    if defect=='missing_minus_control':r['case']='missing_minus_via1'
    elif defect=='omitted_cut':r['plan']['omitted_polygons']=['c13.plus.stack.Via1.0']
    elif defect=='minus_unscreened':r['plan']['parts'][1]['status']='blocked'
    else:r['plan']['parts'][1]['branch']='plus'
    with pytest.raises(ValueError):exporter._stage2_c13_projection_current(root,r,o,w,parent)
