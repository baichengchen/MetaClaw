"""Actual GDS kernel plus synthetic author boundary; no native dispatch."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import circuit_diagnostic as contract
from metaclaw_core.rfdesign.tests.test_circuit_interstage_development import supplied_interstage_development
from metaclaw_solvers.rfic_array import amplifier_two_stage_physical as physical,amplifier_interstage_route as route,circuit_diagnostic_export as exporter
from metaclaw_solvers.rfic_array.tests.test_matching_development_export import kernel_fixture


def source_fixture(tmp_path,monkeypatch):
    import pya
    parent_root,parent,original,entry,candidate=kernel_fixture(tmp_path,monkeypatch)
    witness=physical._Witness();witness.tree(parent_root)
    retained=physical._matching_projection_current(parent_root,parent,original,witness)
    _,sample=supplied_interstage_development();continuation=sample['cmim_candidates'][0]['physical_development']['first_interstage']
    layout=pya.Layout();layout.read(str(parent_root/route.matching.GDS));top=layout.cell(physical.source.TOP)
    cell=layout.create_cell(route.CELL);planned=[]
    for p in continuation['route']['polygons']:
        polygon=pya.Polygon([pya.Point(*v) for v in p['hull_dbu']])
        for hole in p['holes_dbu']:polygon.insert_hole([pya.Point(*v) for v in hole])
        cell.shapes(layout.layer(p['layer'],p['datatype'])).insert(polygon)
        planned.append(dict(id=p['id'],layer_id=f'gds:{p["layer"]}:{p["datatype"]}',outer_um=[[v*.005 for v in q] for q in p['hull_dbu']],
            holes_um=[[[v*.005 for v in q] for q in h] for h in p['holes_dbu']]))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));root=tmp_path/'interstage';root.mkdir();layout.write(str(root/route.GDS))
    witness.tree(root)
    record=dict(schema=route.SCHEMA,version=route.VERSION,case='positive',artifact_id=continuation['artifact_id'],parent=parent,
        source_root=str(parent_root),source_artifact_id=parent['artifact_id'],source_binding=deepcopy(parent['source_binding']),
        source_request_binding=deepcopy(continuation['parent_native_binding']),expected_device_count=11,parent_transform=None,
        physical_qualified=False,rf_qualified=False,adopted=False,full_lvs=False,body_access_qualified=False,
        second_interstage_leg_connected=False,external_supply_connected=False,external_return_connected=False,
        plan=dict(status='screened_first_interstage_access',omitted_polygon=None,new_polygons=planned,terminal_ids=continuation['terminal_ids']))
    return root,record,original,witness,retained,entry,candidate


def test_first_interstage_projection_proves_complete_parent_plus_route_gds(tmp_path,monkeypatch):
    root,r,original,w,parent,entry,candidate=source_fixture(tmp_path,monkeypatch)
    before=deepcopy(parent);value=physical._first_interstage_projection_current(root,r,original,w,parent)
    assert parent==before and value['artifact_id']!=parent['artifact_id']
    continued=dict(parent,first_interstage=value)
    contract.validate_development(continued,entry['reports'][0],candidate=candidate,ancestor=entry['physical_development'])
    import pya
    from metaclaw_solvers.rfic_array.tests.test_matching_development_export import _dbu_region
    region=_dbu_region(value['route']['polygons']).merged()
    assert region.area()==9600 and sum(p.holes() for p in region.each())==1
    assert (region&pya.Region(pya.Box(130,130,150,150))).is_empty()


@pytest.mark.parametrize('defect',['extra_top','lost_old_hole','changed_old_text','moved_old','route_hole','route_layer','route_transform','extra_occurrence','control','retained_parent'])
def test_first_interstage_projection_rejects_independent_geometry_or_identity_changes(tmp_path,monkeypatch,defect):
    import pya
    root,r,original,w,parent,_,_=source_fixture(tmp_path,monkeypatch)
    physical._first_interstage_projection_current(root,r,original,w,parent)
    layout=pya.Layout();layout.read(str(root/route.GDS));top=layout.cell(physical.source.TOP);cell=layout.cell(route.CELL)
    if defect=='extra_top':top.shapes(layout.layer(8,0)).insert(pya.Box(7000,0,7010,10))
    elif defect=='lost_old_hole':layout.cell(route.matching.base.CELL).shapes(layout.layer(8,0)).insert(pya.Box(60,110,70,120))
    elif defect=='changed_old_text':layout.cell('XS1_R1').shapes(layout.layer(8,0)).insert(pya.Text('foreign',pya.Trans()))
    elif defect=='moved_old':next(i for i in top.each_inst() if layout.cell(i.cell_index).name=='XS1_R1').trans=pya.Trans(1,0)
    elif defect=='route_hole':cell.shapes(layout.layer(8,0)).insert(pya.Box(130,130,150,150))
    elif defect=='route_layer':cell.shapes(layout.layer(999,0)).insert(pya.Box(110,110,210,210))
    elif defect=='route_transform':next(i for i in top.each_inst() if i.cell_index==cell.cell_index()).trans=pya.Trans(1,0)
    elif defect=='extra_occurrence':top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
    elif defect=='control':r['case']='missing_via1'
    else:parent['interconnect'][0]['polygons'][0]['hull_dbu'][0][0]+=1
    layout.write(str(root/route.GDS));w=physical._Witness();w.tree(root);w.tree(Path(r['source_root']))
    with pytest.raises(ValueError):physical._first_interstage_projection_current(root,r,original,w,parent)


def author_fixture(tmp_path,monkeypatch):
    project,entry=supplied_interstage_development();candidate=entry['cmim_candidates'][0];d=candidate['physical_development'];continuation=d.pop('first_interstage')
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    root=tmp_path/'interstage';root.mkdir();source=root/'source';source.write_bytes(b'synthetic source')
    selected=tmp_path/'selected';selected.mkdir();pdk=tmp_path/'pdk';pdk.mkdir();pcell=pdk/'a.py';pcell.write_bytes(b'fixture')
    witness=physical._Witness();witness.tree(root);witness.tree(selected);witness.file(pcell)
    parent=dict(selected_request={'development_artifact_id':candidate['id']},selected_root=str(selected),selected_execution_receipt=deepcopy(candidate['execution_receipt']))
    record=dict(parent=parent,pdk_source=str(pdk));original=dict(artifact_id=entry['physical_development']['artifact_id'],source_report=deepcopy(entry['reports'][0]))
    monkeypatch.setattr(route,'_verify',lambda _: (record,original,[],witness,None,None,None,None))
    parsed=dict(request=deepcopy(parent['selected_request']),execution_receipt=deepcopy(parent['selected_execution_receipt']))
    monkeypatch.setattr(route.matching.match,'parse',lambda _:deepcopy(parsed))
    exact_candidate={k:deepcopy(v) for k,v in candidate.items() if k!='physical_development'}
    monkeypatch.setattr(exporter,'_cmim_candidate',lambda *_:deepcopy(exact_candidate))
    monkeypatch.setattr(route.matching.match.output,'_pcell_files',lambda _:sorted((p.name,p) for p in pdk.glob('*.py')))
    monkeypatch.setattr(physical,'_first_interstage_projection_current',lambda *_:deepcopy(continuation))
    return bundle,root,entry,record,source,pdk,continuation


def test_monotonic_interstage_author_preserves_every_original_member(tmp_path,monkeypatch):
    bundle,root,entry,_,_,_,expected=author_fixture(tmp_path,monkeypatch);before=deepcopy(bundle)
    result=exporter.extend_first_interstage_development(bundle,interstage_root=root,comparison_id=entry['id'])
    assert result['circuit_diagnostics'][entry['id']]['cmim_candidates'][0]['physical_development'].pop('first_interstage')==expected
    assert result==before and bundle==before


@pytest.mark.parametrize('defect',['duplicate','parent_identity','selected_execution','source_bytes','pcell_membership'])
def test_interstage_author_rejects_stale_identity_or_publication_lifetime_changes(tmp_path,monkeypatch,defect):
    bundle,root,entry,record,source,pdk,continuation=author_fixture(tmp_path,monkeypatch)
    exporter.extend_first_interstage_development(bundle,interstage_root=root,comparison_id=entry['id'])
    if defect=='duplicate':bundle['circuit_diagnostics'][entry['id']]['cmim_candidates'][0]['physical_development']['first_interstage']=deepcopy(continuation)
    elif defect=='parent_identity':continuation['parent_artifact_id']='foreign'
    elif defect=='selected_execution':record['parent']['selected_execution_receipt']['ledger_receipt']['id']='foreign'
    else:
        def mutated(*_):
            (source if defect=='source_bytes' else pdk/'added.py').write_bytes(b'changed')
            return deepcopy(continuation)
        monkeypatch.setattr(physical,'_first_interstage_projection_current',mutated)
    with pytest.raises(ValueError):exporter.extend_first_interstage_development(bundle,interstage_root=root,comparison_id=entry['id'])


def test_publication_context_keeps_one_fresh_admission_through_disk_reopen(tmp_path,monkeypatch):
    from metaclaw_core.rfdesign import bundle_transport,delivery
    from metaclaw_core.rfdesign.records import has_errors
    bundle,root,entry,_,_,_,_=author_fixture(tmp_path,monkeypatch);calls=[];verify=route._verify
    monkeypatch.setattr(route,'_verify',lambda path:(calls.append(path),verify(path))[1])
    out=tmp_path/'published'
    with exporter._first_interstage_development(bundle,interstage_root=root,comparison_id=entry['id'],publication_root=out) as (result,current):
        out.mkdir();target=out/'inspection.json';wire=bundle_transport.encode_bundle_transport(result)
        target.write_text(wire,encoding='utf-8');current()
        reopened=bundle_transport.load_bundle_transport(target.read_text(encoding='utf-8'))
        assert reopened==result and not has_errors(delivery.reopen_bundle(reopened)['issues'])
        current();assert len(calls)==1
    with pytest.raises(ValueError,match='closed'):current()


@pytest.mark.parametrize('defect',['ancestor_bytes','ancestor_membership','source_bytes','source_membership'])
def test_publication_rejects_earlier_consumed_inputs_changed_after_projection(tmp_path,monkeypatch,defect):
    bundle,root,entry,_,source,pdk,_=author_fixture(tmp_path,monkeypatch)
    # Establish successful authoring before introducing any late mutation.
    with exporter._first_interstage_development(bundle,interstage_root=root,comparison_id=entry['id']) as (_,current):current()
    with pytest.raises(ValueError):
        with exporter._first_interstage_development(bundle,interstage_root=root,comparison_id=entry['id']) as (_,current):
            current()
            path={'ancestor_bytes':pdk/'a.py','ancestor_membership':pdk/'late.py','source_bytes':source,'source_membership':root/'late'}[defect]
            old=path.read_bytes() if path.exists() else b''
            path.write_bytes(b'X'*len(old) if old else b'new member')
            # Scope exit must reject even when the caller omits its explicit final check.
    with pytest.raises(ValueError,match='closed'):current()


@pytest.mark.parametrize('reason',['cancel','exception'])
def test_publication_callback_cannot_escape_error_or_cancellation_scope(tmp_path,monkeypatch,reason):
    bundle,root,entry,_,_,_,_=author_fixture(tmp_path,monkeypatch);stop=[False]
    expected=InterruptedError if reason=='cancel' else RuntimeError
    with pytest.raises(expected):
        with exporter._first_interstage_development(bundle,interstage_root=root,comparison_id=entry['id'],cancelled=lambda:stop[0]) as (_,current):
            current()
            if reason=='cancel':stop[0]=True;current()
            else:raise RuntimeError('caller publication failed')
    with pytest.raises(ValueError,match='closed'):current()


def test_publication_destination_cannot_overlap_consumed_ancestor(tmp_path,monkeypatch):
    bundle,root,entry,_,_,pdk,_=author_fixture(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='overlaps'):
        with exporter._first_interstage_development(bundle,interstage_root=root,comparison_id=entry['id'],publication_root=pdk):
            pytest.fail('Overlapping destination must never be published')
