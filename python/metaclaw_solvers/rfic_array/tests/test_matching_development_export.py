"""Synthetic source/kernel and author boundaries; no native execution."""
from copy import deepcopy
import json
import os
from pathlib import Path
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import circuit_diagnostic as contract,delivery
from metaclaw_core.rfdesign.tests.test_circuit_matching_development import supplied_matching_development
from metaclaw_solvers.rfic_array import amplifier_two_stage_physical as physical,amplifier_matching_layout as matching,circuit_diagnostic_export as exporter


def _dbu_region(polygons):
    """Independent fixture reconstruction of complete filled polygons/holes."""
    import pya
    region=pya.Region()
    for row in polygons:
        polygon=pya.Polygon([pya.Point(*p) for p in row['hull_dbu']])
        for hole in row['holes_dbu']:polygon.insert_hole([pya.Point(*p) for p in hole])
        region.insert(polygon)
    return region


def kernel_fixture(tmp_path,monkeypatch):
    import pya
    project,entry=supplied_matching_development();candidate=entry['cmim_candidates'][0];d=candidate.pop('physical_development');old=entry['physical_development']
    layout=pya.Layout();layout.dbu=.005;top=layout.create_cell(physical.source.TOP)
    def cell_geometry(name,polygons,texts):
        cell=layout.create_cell(name)
        for row in polygons:
            polygon=pya.Polygon([pya.Point(*p) for p in row['hull_dbu']])
            for hole in row['holes_dbu']:polygon.insert_hole([pya.Point(*p) for p in hole])
            cell.shapes(layout.layer(row['layer'],row['datatype'])).insert(polygon)
        for row in texts:cell.shapes(layout.layer(row['layer'],row['datatype'])).insert(pya.Text(row['text'],pya.Trans(0,False,*row['point_dbu'])))
        return cell
    rows=[];pins=[]
    for o in d['occurrences']:
        master=d['masters'][o['master_id']];cell=cell_geometry(o['id'],master['polygons'],master['texts'])
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans(0,False,*o['translation_dbu'])))
        rows.append(dict(id=o['id'],source_cell=o['master_id'],source_parameters=deepcopy(master['source_parameters']),
            translation_dbu=deepcopy(o['translation_dbu']),source_leaf=deepcopy(o['source_leaf']),ownership=o['ownership']))
        for p in master['pins']:
            pins.append(dict(id=f'pa_ch_00.{o["id"]}.{p["terminal"]}',device_id='pa_ch_00.'+o['id'],terminal=p['terminal'],layer=p['layer'],
                gds_layer=p['gds_layer'],datatype=p['datatype'],polygon_um=[[(v[i]+o['translation_dbu'][i])*.005 for i in (0,1)] for v in p['polygon_dbu']],
                circuit_binding={'net':o['connections'][p['terminal']]}))
    route_plans={}
    for route in d['interconnect']:
        cell=cell_geometry(route['id'],route['polygons'],route['texts']);top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
        route_plans[route['source_kind']]=[dict(id=p['id'],layer_id=f'gds:{p["layer"]}:{p["datatype"]}',
            outer_um=[[v*.005 for v in q] for q in p['hull_dbu']],holes_um=[[[v*.005 for v in q] for q in h] for h in p['holes_dbu']]) for p in route['polygons']]
    def face(p):return dict(id=p['id'],layer=p['layer'],gds_layer=p['gds_layer'],datatype=p['datatype'],
        polygon_um=[[v*.005 for v in q] for q in p['polygon_dbu']],circuit_binding={'net':p['net']})
    base={'plan':{'new_polygons':route_plans['base']}}
    prior=dict(schema=matching.emitter.PAIR_SCHEMA,prior_base_route=base,plan={'new_polygons':route_plans['emitter']})
    record=dict(version=matching.FINITE_COLLECTOR_VERSION,status='screened_selected_matching',omit_via1=False,prior_routes=prior,
        current_primitives=dict(occurrences=rows[:-1],terminals=[p for p in pins if p['device_id']!='pa_ch_00.XS2_C12']),
        capacitor=dict(placement={'rotation_deg':0,'translation_dbu':d['occurrences'][-1]['translation_dbu']},
            actual_source={'actual_pcell_parameters':d['masters']['C12']['source_parameters']},terminals=[p for p in pins if p['device_id']=='pa_ch_00.XS2_C12']),
        topology={'leaves':d['source_leaves']},plan=dict(new_polygons=route_plans['output'],external_face=face(d['access_terminals'][-1])),
        artifact_id=d['artifact_id'],source_binding=d['source_binding'],selected_request={'development_artifact_id':candidate['id']},
        selected_execution_receipt=candidate['execution_receipt'],reservation_bounds_um=d['reservation_bounds_um'],unimplemented_fixture_leaves=d['unimplemented_fixture_leaves'])
    original=dict(artifact_id=old['artifact_id'],source_geometry_artifact_id=old['source_geometry_artifact_id'],source_report=entry['reports'][0],
        topology=entry['reports'][0]['topology'],unresolved_body_terminals=old['unresolved_body_terminals'],placement_policy=old['placement_policy'],
        process_stack={'layers':[dict(gds_layer=l['layer'],datatype=l['datatype'],name=l['name'],role=l['role']) for l in d['source_layers']]})
    monkeypatch.setattr(matching.base,'positive_routes',lambda _:[])
    monkeypatch.setattr(matching.emitter,'access_plans',lambda _,positive_only:[{'landing':face(p)} for p in d['access_terminals'][:2]])
    root=tmp_path/'matching';root.mkdir();layout.write(str(root/matching.GDS))
    # A real retained ancestor projection is authored from saved GDS, not from
    # the pre-serialization Polygon-with-hole used above. GDS encodes this hole
    # as a cut-line hull. Keep the unchanged nine ancestors in that actual saved
    # representation without replacing or simplifying their filled geometry.
    saved=pya.Layout();saved.read(str(root/matching.GDS));seen=set()
    for occurrence in old['occurrences']:
        name=occurrence['master_id']
        if occurrence['id']=='XS1_CQ' or name in seen:continue
        seen.add(name);master=old['masters'][name];cell=saved.cell(occurrence['id']);observed=[]
        for index in saved.layer_indices():
            info=saved.get_info(index);iterator=cell.begin_shapes_rec(index);iterator.shape_flags=pya.Shapes.SRegions
            # Match the established ancestor author in physical.projection;
            # do not copy values from the new matching projection under test.
            for polygon in pya.Region(iterator).each():
                observed.append(dict(id=name+'/saved/'+str(len(observed)),layer=info.layer,datatype=info.datatype,
                    hull_dbu=[[p.x,p.y] for p in polygon.each_point_hull()],
                    holes_dbu=[[[p.x,p.y] for p in polygon.each_point_hole(i)] for i in range(polygon.holes())]))
        pairs={(p['layer'],p['datatype']) for p in master['polygons']}
        assert pairs=={(p['layer'],p['datatype']) for p in observed}
        for layer,datatype in pairs:
            before=_dbu_region([p for p in master['polygons'] if (p['layer'],p['datatype'])==(layer,datatype)])
            after=_dbu_region([p for p in observed if (p['layer'],p['datatype'])==(layer,datatype)])
            assert (before^after).is_empty(), 'Fixture GDS must preserve the entire original filled geometry'
        master['polygons']=observed
    contract.validate_entries({entry['id']:entry},project=project)
    return root,record,original,entry,candidate


def test_projection_proves_whole_integer_gds_and_real_owned_route_groups(tmp_path,monkeypatch):
    root,r,original,entry,candidate=kernel_fixture(tmp_path,monkeypatch)
    witness=physical._Witness();witness.tree(root)
    projected=physical._matching_projection_current(root,r,original,witness)
    contract.validate_development(projected,entry['reports'][0],candidate=candidate,ancestor=entry['physical_development'])
    assert len(projected['occurrences'])==11 and len(projected['masters'])==6
    import pya
    for route in projected['interconnect']:
        region=_dbu_region(route['polygons']).merged()
        assert region.area()==2400 and sum(p.holes() for p in region.each())==1
        assert (region&pya.Region(pya.Box(60,110,70,120))).is_empty()
    assert len(projected['access_terminals'])==3 and 'native_readback' not in projected


@pytest.mark.parametrize('mutation',['extra_top_mask','route_hole','route_layer','route_text','route_transform','primitive_duplicate'])
def test_projection_rejects_whole_gds_or_owned_route_deviation(tmp_path,monkeypatch,mutation):
    import pya
    root,r,original,_,_=kernel_fixture(tmp_path,monkeypatch);layout=pya.Layout();layout.read(str(root/matching.GDS));top=layout.cell(physical.source.TOP)
    cell=layout.cell(matching.base.CELL);index=layout.layer(8,0)
    if mutation=='extra_top_mask':top.shapes(index).insert(pya.Box(8000,0,8010,10))
    elif mutation=='route_hole':cell.shapes(index).insert(pya.Box(60,110,70,120))
    elif mutation=='route_layer':cell.shapes(layout.layer(999,0)).insert(pya.Box(50,100,100,150))
    elif mutation=='route_text':cell.shapes(index).insert(pya.Text('undeclared',pya.Trans()))
    elif mutation=='route_transform':next(i for i in top.each_inst() if i.cell_index==cell.cell_index()).trans=pya.Trans(0,False,1,0)
    else:top.insert(pya.CellInstArray(layout.cell('XS1_CQ').cell_index(),pya.Trans()))
    layout.write(str(root/matching.GDS));witness=physical._Witness();witness.tree(root)
    with pytest.raises(ValueError):physical._matching_projection_current(root,r,original,witness)


def export_fixture(tmp_path,monkeypatch):
    project,entry=supplied_matching_development();candidate=entry['cmim_candidates'][0];projection=candidate.pop('physical_development')
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry});root=tmp_path/'matching';root.mkdir();selected=tmp_path/'selected';selected.mkdir()
    path=root/'source';path.write_bytes(b'synthetic-source');witness=physical._Witness();witness.tree(root);witness.tree(selected)
    pdk=tmp_path/'pdk';pdk.mkdir();pcell=pdk/'source.py';pcell.write_bytes(b'synthetic-pcell-source');witness.file(pcell)
    monkeypatch.setattr(matching.match.output,'_pcell_files',lambda raw:sorted((p.name,p) for p in Path(raw).glob('*.py')))
    record=dict(selected_request={'development_artifact_id':candidate['id']},selected_root=str(selected),pdk_source=str(pdk),selected_execution_receipt=deepcopy(candidate['execution_receipt']))
    original=dict(artifact_id=entry['physical_development']['artifact_id'],source_report=deepcopy(entry['reports'][0]))
    monkeypatch.setattr(matching,'_verify',lambda _: (record,original,{},witness))
    parsed=dict(request=deepcopy(record['selected_request']),execution_receipt=deepcopy(record['selected_execution_receipt']))
    retained_candidate=deepcopy(candidate)
    monkeypatch.setattr(matching.match,'parse',lambda _:deepcopy(parsed))
    monkeypatch.setattr(exporter,'_cmim_candidate',lambda report,root:deepcopy(retained_candidate))
    monkeypatch.setattr(physical,'_matching_projection_current',lambda *args:deepcopy(projection))
    return bundle,root,entry,record,original,path,projection


def test_monotonic_author_preserves_every_existing_bundle_member(tmp_path,monkeypatch):
    bundle,root,entry,_,_,_,projection=export_fixture(tmp_path,monkeypatch);before=deepcopy(bundle)
    result=exporter.extend_matching_development(bundle,matching_root=root,comparison_id=entry['id'])
    assert bundle==before
    added=result['circuit_diagnostics'][entry['id']]['cmim_candidates'][0].pop('physical_development')
    assert added==projection and result==before


@pytest.mark.parametrize('mutation',['duplicate','selected_execution','retained_execution','baseline','bytes','projection_identity'])
def test_monotonic_author_refuses_stale_or_replaced_sources(tmp_path,monkeypatch,mutation):
    bundle,root,entry,record,original,path,projection=export_fixture(tmp_path,monkeypatch)
    # First prove the unchanged independent source/report fixtures are admitted;
    # neither mocked parser may echo a subsequently mutated caller record.
    exporter.extend_matching_development(bundle,matching_root=root,comparison_id=entry['id'])
    if mutation=='duplicate':bundle['circuit_diagnostics'][entry['id']]['cmim_candidates'][0]['physical_development']=deepcopy(projection)
    elif mutation=='selected_execution':record['selected_execution_receipt']['ledger_receipt']['id']='other'
    elif mutation=='retained_execution':bundle['circuit_diagnostics'][entry['id']]['cmim_candidates'][0]['execution_receipt']['ledger_receipt']['id']='other'
    elif mutation=='baseline':original['artifact_id']='other'
    elif mutation=='bytes':path.write_bytes(b'changed!!-source')
    else:projection['selected_candidate_id']='other'
    with pytest.raises(ValueError):exporter.extend_matching_development(bundle,matching_root=root,comparison_id=entry['id'])


def test_monotonic_author_rejects_pcell_roster_change_after_fresh_projection(tmp_path,monkeypatch):
    bundle,root,entry,record,_,_,projection=export_fixture(tmp_path,monkeypatch)
    def changed(*args):
        (Path(record['pdk_source'])/'new_source.py').write_bytes(b'new source file')
        return deepcopy(projection)
    monkeypatch.setattr(physical,'_matching_projection_current',changed)
    with pytest.raises(ValueError,match='PCell source membership changed'):
        exporter.extend_matching_development(bundle,matching_root=root,comparison_id=entry['id'])


def test_monotonic_author_rejects_pcell_added_outside_admitted_witness(tmp_path,monkeypatch):
    bundle,root,entry,record,_,_,_=export_fixture(tmp_path,monkeypatch)
    (Path(record['pdk_source'])/'new_source.py').write_bytes(b'new source file')
    with pytest.raises(ValueError,match='PCell membership differs'):
        exporter.extend_matching_development(bundle,matching_root=root,comparison_id=entry['id'])


@pytest.mark.skipif(not os.environ.get('METACLAW_MATCHING_DEVELOPMENT_ROOT'),reason='Explicit root-controlled actual matching source replay only')
def test_opt_in_actual_matching02_projection():
    projected=physical.matching_projection(Path(os.environ['METACLAW_MATCHING_DEVELOPMENT_ROOT']))
    assert len(projected['occurrences'])==11 and len(projected['interconnect'])==3 and len(projected['access_terminals'])==3
    assert 'native_readback' not in projected
    assert not projected['physical_qualified'] and not projected['rf_qualified'] and not projected['adopted']
