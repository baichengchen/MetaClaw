"""Finite emitter faces and independent source-preserving metal-gap control."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import amplifier_emitter_access as subject
from metaclaw_solvers.rfic_array.tests.test_process_routing import rectangle,pin,stack


def fixture(stage=1):
    identity=f'pa_ch_00.XS{stage}_npn13G3.E'
    terminal=pin(identity,'M2',f'S{stage}_EMITTER',5.,5.,11.,6.995)
    terminal.update(terminal='E',device_id=identity.rsplit('.',1)[0],layer='Metal2',gds_layer=10,
        anchor_um=[8.,5.9975],evidence={'kind':'original_cni_device_pin'})
    terminal['circuit_binding']['pin']='e'
    scene=dict(source={'precision_m':5e-9},flattened_shapes=[rectangle('emitter',10,5.,5.,11.,6.995)])
    record=dict(terminals=[terminal],reservation_size_dbu=[4000,3000])
    rule=dict(grid_um=.005,width_um=.2,minimum_area_um2=.1,clearance_um=.3,wide_clearance_um=.6,
        wide_threshold_um=10.,source_masks={'metal2_drw':'gds:10:0','metal2_filler':'gds:10:22','via1_drw':'gds:19:0','via2_drw':'gds:29:0'},
        raw_values={'Mn_a':.2,'Mn_b':.2})
    return scene,record,stack(),rule


def union(rows):
    import pya
    region=pya.Region()
    for row in rows:region+=subject.base._region(row,.005)
    return region.merged()


@pytest.mark.parametrize('stage',[1,2])
def test_finite_source_and_gap_have_independent_partition_and_unsnapped_centroid(stage):
    scene,record,technology,rule=fixture(stage);before=deepcopy((scene,record))
    positive=subject.plan(scene,record,technology,rule=rule,stage=stage)
    negative=subject.plan(scene,record,technology,rule=rule,stage=stage,conductor_open=True)
    assert positive['status']==negative['status']=='screened_local_emitter_access'
    source=union(scene['flattened_shapes']);p=union(positive['new_polygons']);n=union(negative['new_polygons'])
    assert (source+p).merged().count()==1 and (source+n).merged().count()==2
    assert (n-p).is_empty() and not (p-n).is_empty() and ((p-n)&source).is_empty()
    assert (scene,record)==before and positive['original_anchor_unchanged']==[8.,5.9975]
    assert positive['source_terminal']==record['terminals'][0]
    port=positive['landing']
    assert port['anchor_um'] is None and port['evidence']['compact_device_terminal'] is False
    assert port['evidence']['source_terminal_id']==record['terminals'][0]['id'] and not port['is_wave_port']
    assert port['circuit_binding']['net']==f'S{stage}_EMITTER'
    assert positive['extracted_resistance_ohm'] is None and positive['extracted_inductance_H'] is None
    assert not positive['external_return_connected'] and not positive['body_access_qualified']


@pytest.mark.parametrize('mask',[10,19,29])
def test_foreign_complete_polygon_or_orphan_cut_ring_blocks_every_escape(mask):
    scene,record,technology,rule=fixture()
    for name,box in [('left',(4.8,4.8,4.995,7.2)),('right',(11.005,4.8,11.2,7.2)),
                     ('lower',(4.8,4.8,11.2,4.995)),('upper',(4.8,7.,11.2,7.2))]:
        scene['flattened_shapes'].append(rectangle(name,mask,*box))
    result=subject.plan(scene,record,technology,rule=rule)
    assert result['status']=='blocked' and result['new_polygons']==[] and result['landing'] is None
    assert all('FOREIGN_METAL_OR_CUT' in row['codes'] for row in result['rejected_candidates'])


@pytest.mark.parametrize('field,value',[('terminal','B'),('layer','Metal1'),('gds_layer',8)])
def test_no_wrong_model_or_source_face(field,value):
    scene,record,technology,rule=fixture();record['terminals'][0][field]=value
    with pytest.raises(ValueError,match='correspondence'):subject.plan(scene,record,technology,rule=rule)


def test_extra_pin_or_partial_pin_is_not_an_emitter_access():
    scene,record,technology,rule=fixture();extra=deepcopy(record['terminals'][0]);extra['id']='foreign';record['terminals'].append(extra)
    with pytest.raises(ValueError,match='another declared'):subject.plan(scene,record,technology,rule=rule)
    scene,record,technology,rule=fixture();record['terminals'][0]['polygon_um'][0][0]=4.995
    with pytest.raises(ValueError,match='finite emitter'):subject.plan(scene,record,technology,rule=rule)


@pytest.mark.parametrize('extension',[True,float('nan'),float('inf'),0.,3.001,.4])
def test_invalid_or_nondiscriminating_design_extension_refused(extension):
    scene,record,technology,rule=fixture()
    with pytest.raises(ValueError):subject.plan(scene,record,technology,rule=rule,extension_um=extension)


def test_reopened_all_mask_text_and_occurrence_equality(tmp_path):
    import pya
    scene,record,technology,rule=fixture();planned=subject.plan(scene,record,technology,rule=rule)
    old=tmp_path/'source.gds';new=tmp_path/'candidate.gds'
    layout=pya.Layout();layout.dbu=.005;top=layout.create_cell(subject.base.source.TOP);device=layout.create_cell('actual_emitter')
    device.shapes(layout.layer(10,0)).insert(subject.process_routing._polygon(scene['flattened_shapes'][0]['outer_um'],[],layout.dbu))
    device.shapes(layout.layer(10,25)).insert(pya.Text('original emitter annotation',pya.Trans(0,False,1600,1200)))
    top.insert(pya.CellInstArray(device.cell_index(),pya.Trans()));layout.write(str(old))
    cell=layout.create_cell(subject.CELL)
    for row in planned['new_polygons']:cell.shapes(layout.layer(10,0)).insert(subject.process_routing._polygon(row['outer_um'],row['holes_um'],layout.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));layout.write(str(new))
    subject._verify_gds(old,new,{'plan':planned})
    device.shapes(layout.layer(10,0)).insert(pya.Box(1,1,2,2));layout.write(str(new))
    with pytest.raises(ValueError):subject._verify_gds(old,new,{'plan':planned})


@pytest.mark.parametrize('stage',[1,2])
def test_actual_finite_hbt_face_both_stages_retains_source_and_reports_obstacles(stage):
    repo=Path(__file__).resolve().parents[4]
    task=Path((repo/'tmp/rfic-codesign08/current-root.txt').read_text().strip())
    root=task/'pa-two-stage-layout-01'
    scene=json.loads((root/'scene.json').read_text());record=json.loads((root/'physical.json').read_text())
    pdk=repo/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    technology=subject.base.process_stack.manifest(pdk);rule=subject.process_repair.gate_metal2_rules(pdk)
    before=deepcopy((scene,record));result=subject.plan(scene,record,technology,rule=rule,stage=stage)
    assert result['source_terminal']['id']==f'pa_ch_00.XS{stage}_npn13G3.E'
    assert (scene,record)==before
    assert result['status'] in ('blocked','screened_local_emitter_access')
    if result['status']=='blocked':assert result['rejected_candidates'] and not result['new_polygons']
    else:assert result['new_polygons'] and result['landing']['evidence']['compact_device_terminal'] is False
    assert not result['physical_qualified'] and not result['rf_qualified']


def native_fixture():
    from metaclaw_solvers.rfic_array.tests.test_amplifier_two_stage_routes import native_fixture as ten_primitives
    baseline,_,_=ten_primitives();source_id='pa_ch_00.XS1_npn13G3.E'
    baseline['pin_observations'][source_id]={'full_pin_net_ids':['n1_E']}
    scene,original,technology,rule=fixture();plan=subject.plan(scene,original,technology,rule=rule)
    record={'plan':plan,'prior_base_route':None};current=deepcopy(baseline)
    current['request_binding']={'request_id':'new_emitter'}
    current['landing_observation']={'full_pin_net_ids':['n1_E'],'source_terminal':deepcopy(plan['landing']),'support_status':'OBSERVED'}
    return baseline,current,record


def test_native_emitter_landing_union_and_gap_preserve_all_primitives_and_pins():
    before,positive,record=native_fixture();negative=deepcopy(positive)
    negative['landing_observation']['full_pin_net_ids']=['new_independent_landing']
    for current,control in [(positive,False),(negative,True)]:
        source=deepcopy(record);source['plan']['conductor_open']=control
        report=subject.assess_native(before,current,source)
        assert report['expected_topology_observed'] and report['device_count']==10
        assert report['emitter_landing_same_saved_net'] is not control
        assert report['extracted_resistance_ohm'] is None and report['extracted_inductance_H'] is None
        assert all(report[k] is False for k in ('body_access_qualified','external_return_connected','full_lvs','physical_qualified','rf_qualified','adopted'))
    assert not subject.assess_native(before,negative,record)['expected_topology_observed']
    record['plan']['conductor_open']=True
    assert not subject.assess_native(before,positive,record)['expected_topology_observed']


@pytest.mark.parametrize('mutation',['missing_landing','ambiguous_landing','wrong_landing','landing_unknown','foreign_gap_net',
    'missing_pin','missing_emitter','primitive_emitter_mismatch','body_merge','old_split','parameter','role','duplicate_role',
    'device_count','reused_correspondence','failed_association'])
def test_native_unknown_or_unintended_change_is_failed_observation(mutation):
    before,current,record=native_fixture()
    if mutation=='missing_landing':current.pop('landing_observation')
    elif mutation=='ambiguous_landing':current['landing_observation']['full_pin_net_ids']=['n1_E','foreign']
    elif mutation=='wrong_landing':current['landing_observation']['source_terminal']['id']='other_face'
    elif mutation=='landing_unknown':current['landing_observation']['support_status']='UNKNOWN'
    elif mutation=='foreign_gap_net':
        record['plan']['conductor_open']=True;current['landing_observation']['full_pin_net_ids']=['n9_a']
    elif mutation=='missing_pin':current['pin_observations'].pop('original_other')
    elif mutation=='missing_emitter':current['pin_observations'][record['plan']['source_terminal']['id']]['full_pin_net_ids']=[]
    elif mutation=='primitive_emitter_mismatch':current['saved_inventory']['devices'][1]['terminals'][2]['net_id']='not_emitter_face'
    elif mutation=='body_merge':current['saved_inventory']['devices'][1]['terminals'][-1]['net_id']='n0_rhigh_sub'
    elif mutation=='old_split':
        before['pin_observations']['old_shared']={'full_pin_net_ids':['n9_a']};current['pin_observations']['old_shared']={'full_pin_net_ids':['split']}
    elif mutation=='parameter':current['saved_inventory']['devices'][4]['parameters'][0]['value']=2.
    elif mutation=='role':current['saved_inventory']['devices'][4]['terminals'][0]['role']='invented'
    elif mutation=='duplicate_role':current['saved_inventory']['devices'][4]['terminals'].append(deepcopy(current['saved_inventory']['devices'][4]['terminals'][0]))
    elif mutation=='device_count':current['saved_inventory']['devices'].pop()
    elif mutation=='reused_correspondence':current['assessment']['occurrence_matches'][9]['native_device_ids']=['d0']
    elif mutation=='failed_association':current['assessment']['status']='NOT_ESTABLISHED'
    value=subject.assess_native(before,current,record)
    assert not value['expected_topology_observed'] and value['diagnostics']
    if mutation in ('missing_landing','ambiguous_landing','landing_unknown','missing_emitter'):assert value['landing_support']=='UNKNOWN'


def test_native_prior_base_union_is_explicit_not_a_body_or_arbitrary_net_waiver():
    before,current,record=native_fixture()
    record['prior_base_route']={'stage':1,'conductor_open':False,'plan':{'terminal_ids':['pa_ch_00.XS1_R1.MINUS0','pa_ch_00.XS1_npn13G3.B']}}
    current['pin_observations']['pa_ch_00.XS1_npn13G3.B']['full_pin_net_ids']=['n0_rhigh_2']
    current['saved_inventory']['devices'][1]['terminals'][1]['net_id']='n0_rhigh_2'
    assert subject.assess_native(before,current,record)['expected_topology_observed']
    record['prior_base_route']=None
    assert not subject.assess_native(before,current,record)['expected_topology_observed']


@pytest.mark.parametrize('variant',['full','partial','hole','wrong_layer','ambiguous','unavailable'])
def test_landing_query_requires_whole_named_metal_polygon_not_center_point(variant):
    import pya
    from metaclaw_solvers.rfic_array import extraction_database as database
    _,_,record=native_fixture();landing=record['plan']['landing']
    poly=database.source_polygon_dbu(landing['polygon_um'],[],source_dbu_um=.005,native_dbu_um=.005)
    face=subject.base.reader._polygon_region(poly);box=face.bbox()
    if variant=='partial':face-=pya.Region(pya.Box(box.left,box.bottom,box.left+1,box.top))
    elif variant=='hole':face-=pya.Region(pya.Box(box.left+1,box.bottom+1,box.left+2,box.bottom+2))
    polygons=[{'outer_dbu':[[p.x,p.y] for p in polygon.each_point_hull()],
        'holes_dbu':[[[p.x,p.y] for p in polygon.each_point_hole(i)] for i in range(polygon.holes())]} for polygon in face.each()]
    row={'id':'region','net_id':'observed','native_layer_symbol':'metal2_con','coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL','dbu_um':.005,'polygons':polygons}
    if variant=='wrong_layer':row['native_layer_symbol']='metal1_con'
    rows=[] if variant=='unavailable' else [row]
    if variant=='ambiguous':rows.append(dict(row,id='region2',net_id='other'))
    observed=subject.observe_landing(landing,rows,source_dbu_um=.005,native_dbu_um=.005)
    assert (observed['support_status']=='OBSERVED')==(variant=='full')
    assert not observed['body_access_qualified'] and not observed['physical_qualified']


def test_native_producer_uses_real_signature_and_exact_captured_expectation(tmp_path,monkeypatch):
    from unittest.mock import create_autospec
    from metaclaw_core import yaml_io
    source=tmp_path/'source';source.mkdir();out=tmp_path/'native';out.mkdir()
    class Witness:
        checks=0
        def current(self):self.checks+=1
    witness=Witness();profile={'profile_id':'actual_profile','frozen_value':42}
    report={'status':'screened_local_emitter_access','artifact_id':'new_emitter','source_binding':{'design_revision_id':'rev_8'}}
    expectation={'primitive_expectation':{'devices':['original_ten']},'external_landing':{'id':'source_face'}}
    monkeypatch.setattr(subject,'_verify_inputs',lambda root:(report,{'actual':'source'},{'positive':{}},witness))
    monkeypatch.setattr(subject,'_baseline_profile',lambda rows:deepcopy(profile))
    monkeypatch.setattr(subject.base,'_destination',lambda root,witness:root)
    monkeypatch.setattr(subject,'_context',lambda r,o:{'exact':'context'})
    monkeypatch.setattr(subject,'_oracle',lambda r,o:deepcopy(expectation))
    producer=create_autospec(subject.base.extraction_request.prepare,return_value={'request_id':'prepared'})
    monkeypatch.setattr(subject.base.extraction_request,'prepare',producer)
    assert subject.prepare_native(source,out,profile=profile)=={'request_id':'prepared'}
    producer.assert_called_once_with('emitter-access.gds','intended.sp',input_root=source.resolve(),top_cell=subject.base.source.TOP,
        profile=profile,destination=out,context={'exact':'context'},source_binding=report['source_binding'],
        geometry_artifact_id='new_emitter',component_id='pa_ch_00',required_families=subject.base.reader.FAMILIES)
    assert yaml_io.read_yaml(out/'source-expectation.yaml')==expectation and witness.checks==1
    producer.reset_mock()
    with pytest.raises(ValueError,match='Exact original'):subject.prepare_native(source,out,profile=dict(profile,frozen_value=43))
    producer.assert_not_called()
    report['status']='blocked'
    with pytest.raises(ValueError,match='Blocked'):subject.prepare_native(source,out,profile=profile)
    producer.assert_not_called()
