"""Finite SEL pair must preserve the resistors and all existing native partitions."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import phase_control_bus as subject,phase_delay_branch as branch,phase_return_join
from metaclaw_solvers.rfic_array import physical_design,physical_rf_access as access,process_routing,process_stack,process_repair

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
CID='pc_ch_00'


@pytest.fixture(scope='module')
def retained():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Retained positive14 unavailable')
    root=Path(pointer.read_text().strip());base=root/'phase-rf-output-positive-14'
    if not (root/'phase-rf-output-readback-14/positive-summary.yaml').is_file():pytest.skip('Actual positive14 readback unavailable')
    data=json.loads((base/'process-geometry.json').read_text());master=next(iter(data['masters'].values()))
    ob=json.loads((root/'phase-rf-output-readback-14/positive-native-observation.json').read_text())
    summary=yaml_io.read_yaml(root/'phase-rf-output-readback-14/positive-summary.yaml',max_bytes=64*1024**2)
    drc=yaml_io.read_yaml(root/'process-phase-rf-output-main_core-14/process-rule-result.yaml',max_bytes=64*1024**2)
    control=yaml_io.read_yaml(root/'phase-rf-output-readback-14/conductor-open-summary.yaml',max_bytes=64*1024**2)
    return base,data,master,ob,summary,drc,control


@pytest.fixture(scope='module')
def generated(retained,tmp_path_factory):
    base,data,master,ob,summary,drc,control=retained;original=(base/master['gds_path']).read_bytes();cases=[]
    for opened in (False,True):
        directory=tmp_path_factory.mktemp('sel_pair_open' if opened else 'sel_pair_positive')
        copy=physical_design.copy_master(master,base,directory);gds=directory/copy['gds_path']
        scene,manifest=subject.join_sel_pair(copy['scene'],copy['manifest'],gds,pdk_source=PDK,
            source_observation=ob,prior_assessment=summary,process_assessment=drc,control_assessment=control,conductor_open=opened)
        record=manifest[subject.KEY];assert record['status']=='generated_sel_input_pair',json.dumps({k:record.get(k) for k in ('status','reason','detail')})
        assert all(manifest[k]==v for k,v in master['manifest'].items())
        assert gds.read_bytes()!=original and Path(record['baseline_gds']).read_bytes()==original
        copy.update(scene=scene,manifest=manifest);candidate=deepcopy(data);candidate['masters'][copy['id']]=copy
        candidate['components'][0].update(translation_um=[0.,0.],rotation_deg=0,scale=1)
        cases.append((candidate,manifest,scene,gds))
    assert (base/master['gds_path']).read_bytes()==original
    return cases


def test_actual_positive_gap_only_new_m1_changes(generated):
    import pya
    records=[c[1][subject.KEY] for c in generated];assert records[0]['plan']['centerline_um']==records[1]['plan']['centerline_um']
    assert records[0]['plan']['length_um']==pytest.approx(35.) and records[0]['plan']['width_um']==pytest.approx(.16)
    assert records[1]['installed']['gap']['length_um']==pytest.approx(.6)
    def layers(path):
        kl=pya.Layout();kl.read(str(path));return kl,{(kl.get_info(i).layer,kl.get_info(i).datatype):pya.Region(kl.top_cell().begin_shapes_rec(i)) for i in kl.layer_indexes()}
    kl,a=layers(generated[0][3]);_,b=layers(generated[1][3])
    assert {k for k in set(a)|set(b) if not (a.get(k,pya.Region())^b.get(k,pya.Region())).is_empty()}=={(8,0)}
    assert (b[(8,0)]-a[(8,0)]).is_empty()
    assert (a[(8,0)]-b[(8,0)]).area()*kl.dbu**2==pytest.approx(.16*.6)


@pytest.mark.parametrize('opened',[False,True])
def test_reopened_exact_input_union_and_inherited_classifications(generated,opened):
    data,manifest,scene,_=generated[int(opened)];audit=process_routing.audit_component(data,CID)
    pins={p['id']:p for p in audit['terminal_contacts']};groups=[pins[CID+'.'+r]['conductive_group_id'] for r in subject.ROLES]
    assert (groups[0]==groups[1]) is (not opened)
    assert not audit['unexpected_multinet_groups'] and len(audit['raw_unexpected_multinet_groups'])==2
    assert len([r for r in audit['distributed_access_validation'] if r['status']=='geometrically_classified'])==2
    assert pins[CID+'.tl_ref.return_a']['conductive_group_id']==pins[CID+'.tl_dly.return_a']['conductive_group_id']
    assert all(g!=pins[CID+'.tl_ref.return_a']['conductive_group_id'] for g in groups)
    assert subject.validate_geometry(scene,manifest,pdk_source=PDK)['exact_selector_pair_route_control']
    projection=physical_design.geometry_projection(data,artifact_id='selector_pair_test',z_translation_m=0.)
    projected=next(iter(projection['masters'].values()))
    assert projected[subject.KEY]==manifest[subject.KEY]
    for key in ('common_rf_input_bus','common_rf_output_bus','local_return_sheet_join'):
        assert projected[key]==manifest[key]
    projected[subject.KEY]['terminal_ids'][0]='mutated_projection_only'
    assert manifest[subject.KEY]['terminal_ids'][0]==CID+'.'+subject.ROLES[0]



@pytest.mark.parametrize('change',['negative_source','process_source','wrong_drain','native_extra_member','missing_control','wrong_model_pin','wrong_control_source'])
def test_actual_admission_fails_before_write(retained,tmp_path,change):
    base,_,master,ob,summary,drc,control=retained;ob=deepcopy(ob);summary=deepcopy(summary);drc=deepcopy(drc)
    copy=physical_design.copy_master(master,base,tmp_path);gds=tmp_path/copy['gds_path'];old=gds.read_bytes()
    control=deepcopy(control)
    if change=='missing_control':control['expected_topology_observed']=False
    if change=='wrong_control_source':control['baseline_request_binding']['geometry_artifact_id']='foreign'
    if change=='wrong_model_pin':next(t for t in copy['manifest']['terminals'] if t['id']==CID+'.m_in_ref_sh_gate.PLUS0')['circuit_binding']['pin']='2'
    if change=='negative_source':summary['diagnostic_open']=True
    if change=='process_source':drc['source_binding']['artifact_id']='foreign'
    if change=='wrong_drain':next(t for t in copy['manifest']['terminals'] if t['id']==CID+'.m_in_ref_sh_gate.PLUS0')['circuit_binding']['net']='REF_A'
    if change=='native_extra_member':
        pin=next(p for p in ob['phase']['observation']['terminal_observations'] if p['terminal_id']==CID+'.m_in_ref_sh_gate.PLUS0')
        extra=deepcopy(pin);extra['terminal_id']=CID+'.foreign.D';ob['phase']['observation']['terminal_observations'].append(extra)
    with pytest.raises(ValueError):subject.join_sel_pair(copy['scene'],copy['manifest'],gds,pdk_source=PDK,
        source_observation=ob,prior_assessment=summary,process_assessment=drc,control_assessment=control)
    assert gds.read_bytes()==old


@pytest.mark.parametrize('change',['port','source','conductor','cut','ownership'])
def test_geometry_mutations_do_not_inherit_admission(generated,change):
    _,mf,sc,_=generated[0];manifest=deepcopy(mf);scene=deepcopy(sc);record=manifest[subject.KEY]
    if change=='port':manifest['ports'][0]['reference_plane']['origin_m'][0]+=1e-6
    if change=='source':record['terminal_ids'][0]=CID+'.m_in_ref_sh_gate.MINUS0'
    if change in ('conductor','ownership'):
        s=next(s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==subject.CELL)
        if change=='conductor':s['outer_um'][0][0]+=.005
        else:s['ownership']='compact_model'
    if change=='cut':record['diagnostic_open']=True
    with pytest.raises(ValueError):subject.validate_geometry(scene,manifest,pdk_source=PDK)


def synthetic_observation(generated,retained,opened,*,key=None):
    from metaclaw_solvers.rfic_array import extraction_database as database
    _,manifest,scene,_=generated[int(opened)];baseline=retained[3];ob=deepcopy(baseline);record=manifest[key or subject.KEY]
    nets=[phase_return_join._support(s,baseline,.005,symbol='metal1_con')['net_ids'][0] for s in record['source_shapes']]
    ob['request_binding']['geometry_artifact_id']='synthetic_sel_open' if opened else 'synthetic_sel_joined'
    def merge(value):
        if isinstance(value,dict):
            for k,v in value.items():
                if k=='net_id' and v==nets[1]:value[k]=nets[0]
                elif k=='net_ids' and isinstance(v,list):value[k]=[nets[0] if n==nets[1] else n for n in v]
                else:merge(v)
        elif isinstance(value,list):
            for v in value:merge(v)
    if not opened:merge(ob)
    for i,s in enumerate(record['installed']['polygons']):
        net=nets[0]
        if opened:
            r=branch._region(s,.005);ends=[(r&branch._region(e,.005)).area()>0 for e in record['source_shapes']]
            assert sum(ends)==1;net=nets[ends.index(True)]
        ob['phase']['observation']['contact_regions'].append({'native_layer_symbol':'metal1_con','net_id':net,
            'polygons':[database.source_polygon_dbu(s['outer_um'],s['holes_um'],source_dbu_um=.005,native_dbu_um=.001)]})
    return ob,manifest,scene,baseline


@pytest.mark.parametrize('opened',[False,True])
def test_full_native_oracle_with_independent_cut(generated,retained,opened):
    ob,mf,sc,base=synthetic_observation(generated,retained,opened);result=subject.assess(ob,mf,sc,baseline_observation=base,pdk_source=PDK)
    assert result['expected_topology_observed'] is True
    assert result['selector_pair_same_saved_net'] is (not opened)
    assert result['prior_common_input_bus_preserved'] is result['prior_common_output_bus_preserved'] is True
    assert result['prior_joined_local_return_preserved'] is result['separate_native_body_net_preserved'] is True
    assert result['physical_qualified'] is result['body_access_verified'] is result['external_ground_connected'] is False


@pytest.mark.parametrize('change',['changed_device','lost_line','bypass_switch'])
def test_native_oracle_rejects_other_changes(generated,retained,change):
    ob,mf,sc,base=synthetic_observation(generated,retained,False)
    if change=='changed_device':ob['phase']['observation']['saved_inventory']['devices'][0]['parameters'][0]['value']+=1
    if change=='lost_line':ob['native_regions']=[r for r in ob['native_regions'] if r['native_layer_symbol']!='topmetal2_con']
    if change=='bypass_switch':
        pins=subject._pins(ob);pins[CID+'.m_in_ref_sh_gate.MINUS0']['net_ids']=deepcopy(pins[CID+'.m_in_ref_sh_gate.PLUS0']['net_ids'])
    result=subject.assess(ob,mf,sc,baseline_observation=base,pdk_source=PDK)
    assert result['expected_topology_observed'] is False



@pytest.fixture(scope='module')
def source_geometry():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Retained geometry unavailable')
    root=Path(pointer.read_text().strip());path=root/'phase-return-join-positive-12/process-geometry.json'
    if not path.is_file():pytest.skip('Retained12 masks unavailable')
    master=next(iter(json.loads(path.read_text())['masters'].values()));mf=master['manifest'];scene=master['scene']
    stack=process_stack.manifest(PDK);rule=phase_return_join.rules(PDK);dbu=scene['source']['precision_m']*1e6
    audit=process_routing.audit_component(branch._candidate(scene,mf,stack),CID)
    ends,shapes,_=subject._select(scene,mf,stack,rule,audit)
    return ends,shapes,rule,dbu,scene['bounds_um']


def test_actual_same_row_source_plan_and_independent_gap(source_geometry):
    import pya
    ends,shapes,rule,dbu,bounds=source_geometry
    positive=subject.plan_pair(ends,shapes,rule=rule,dbu=dbu,bounds=bounds)
    negative=subject.plan_pair(ends,shapes,rule=rule,dbu=dbu,bounds=bounds,conductor_open=True)
    assert positive['status']==negative['status']=='proposed'
    assert positive['centerline_um'][0]==pytest.approx([56.2,32.33])
    assert positive['centerline_um'][1]==pytest.approx([91.2,32.33])
    expected=pya.Region(process_routing._polygon([[56.12,32.25],[91.28,32.25],[91.28,32.41],[56.12,32.41]],[],dbu))
    actual=branch._region(positive['installed'][0],dbu)
    assert (actual^expected).is_empty()
    cut=pya.Region()
    for s in negative['installed']:cut+=branch._region(s,dbu)
    assert cut.merged().count()==2 and (cut-actual).is_empty()
    assert (actual-cut).area()*dbu**2==pytest.approx(.16*.6)
    assert positive['new_contact_count']==positive['new_via_count']==0


@pytest.mark.parametrize('mask',['metal1_drw','metal1_filler','cont_drw','via1_drw'])
def test_source_foreign_conductor_cut_blocks_control_pair(source_geometry,mask):
    ends,shapes,rule,dbu,bounds=source_geometry
    foreign={'id':'foreign','layer_id':rule['masks'][mask],'instance_id':'other',
        'outer_um':[[70.,32.2],[70.2,32.2],[70.2,32.5],[70.,32.5]],'holes_um':[]}
    result=subject.plan_pair(ends,shapes+[foreign],rule=rule,dbu=dbu,bounds=bounds)
    assert result['status']=='blocked'
    assert any(v['object_id']=='foreign' for v in result['screen_diagnostics'])


def test_endpoint_is_not_a_blanket_contact_waiver(source_geometry):
    ends,shapes,rule,dbu,bounds=source_geometry
    foreign={'id':'foreign_cut','layer_id':rule['masks']['cont_drw'],'instance_id':'other_device',
        'outer_um':[[56.15,32.28],[56.25,32.28],[56.25,32.38],[56.15,32.38]],'holes_um':[]}
    result=subject.plan_pair(ends,shapes+[foreign],rule=rule,dbu=dbu,bounds=bounds)
    assert result['status']=='blocked'
    assert any(v['code']=='SELECTOR_FOREIGN_CUT_CONTACT' for v in result['screen_diagnostics'])


@pytest.fixture(scope='module')
def retained_output():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Retained selector15 unavailable')
    root=Path(pointer.read_text().strip());base=root/'phase-sel-input-positive-15'
    if not (root/'phase-sel-input-readback-15/positive-summary.yaml').is_file():pytest.skip('Actual selector15 readback unavailable')
    data=json.loads((base/'process-geometry.json').read_text());master=next(iter(data['masters'].values()))
    ob=json.loads((root/'phase-sel-input-readback-15/positive-native-observation.json').read_text())
    summary=yaml_io.read_yaml(root/'phase-sel-input-readback-15/positive-summary.yaml',max_bytes=64*1024**2)
    control=yaml_io.read_yaml(root/'phase-sel-input-readback-15/conductor-open-summary.yaml',max_bytes=64*1024**2)
    drc=yaml_io.read_yaml(root/'process-phase-sel-input-main_core-15/process-rule-result.yaml',max_bytes=64*1024**2)
    return base,data,master,ob,summary,drc,control


@pytest.fixture(scope='module')
def generated_output(retained_output,tmp_path_factory):
    base,data,master,ob,summary,drc,control=retained_output;original=(base/master['gds_path']).read_bytes();cases=[]
    for opened in (False,True):
        directory=tmp_path_factory.mktemp('sel_output_open' if opened else 'sel_output_positive')
        copy=physical_design.copy_master(master,base,directory);gds=directory/copy['gds_path']
        scene,manifest=subject.join_sel_output_pair(copy['scene'],copy['manifest'],gds,pdk_source=PDK,
            source_observation=ob,prior_assessment=summary,process_assessment=drc,control_assessment=control,conductor_open=opened)
        record=manifest[subject.OUTPUT_KEY]
        assert record['status']=='generated_sel_output_pair',json.dumps({k:record.get(k) for k in ('status','reason','detail','plan')})
        assert record['source_geometry_modified'] is True
        assert all(manifest[k]==v for k,v in master['manifest'].items())
        assert gds.read_bytes()!=original and Path(record['baseline_gds']).read_bytes()==original
        copy.update(scene=scene,manifest=manifest);candidate=deepcopy(data);candidate['masters'][copy['id']]=copy
        candidate['components'][0].update(translation_um=[0.,0.],rotation_deg=0,scale=1)
        cases.append((candidate,manifest,scene,gds))
    assert (base/master['gds_path']).read_bytes()==original
    return cases


def test_actual_output_row_positive_and_gap_only_new_m1(generated_output,retained_output):
    import pya
    record=generated_output[0][1][subject.OUTPUT_KEY];plan=record['plan']
    assert plan['centerline_um'][0]==pytest.approx([56.2,62.33])
    assert plan['centerline_um'][1]==pytest.approx([91.2,62.33])
    assert plan['new_via_count']==plan['new_contact_count']==0
    dbu=generated_output[0][2]['source']['precision_m']*1e6
    expected=pya.Region(process_routing._polygon([[56.12,62.25],[91.28,62.25],[91.28,62.41],[56.12,62.41]],[],dbu))
    assert (branch._region(plan['installed'][0],dbu)^expected).is_empty()
    def regions(path):
        kl=pya.Layout();kl.read(str(path))
        masks={}
        for i in kl.layer_indexes():
            # Materialize polygon values. On the admitted KLayout build a lazy
            # empty layer63 region can have count()==area()==0 yet a false
            # is_empty() answer after boolean subtraction (retained job244).
            region=pya.Region()
            for polygon in pya.Region(kl.top_cell().begin_shapes_rec(i)).each():
                region.insert(polygon)
            masks[(kl.get_info(i).layer,kl.get_info(i).datatype)]=region
        return kl,masks
    # Regions from recursive iterators retain a dependency on their Layout.
    # Keep all three owners alive until every mask comparison is complete.
    base,_,master,*_=retained_output;old_layout,old=regions(base/master['gds_path'])
    kl,positive=regions(generated_output[0][3]);negative_layout,negative=regions(generated_output[1][3])
    assert old_layout.dbu==kl.dbu==negative_layout.dbu
    for layer in set(old)|set(positive)|set(negative):
        a=positive.get(layer,pya.Region());b=negative.get(layer,pya.Region());prior=old.get(layer,pya.Region())
        assert (prior-a).is_empty() and (prior-b).is_empty(), (layer,prior.count(),a.count(),b.count(),(prior-a).area(),(prior-b).area())
        if layer!=(8,0):assert (a^b).is_empty() and (a^prior).is_empty(), (layer,prior.count(),a.count(),b.count())
    assert (negative[(8,0)]-positive[(8,0)]).is_empty()
    assert (positive[(8,0)]-negative[(8,0)]).area()*kl.dbu**2==pytest.approx(.16*.60)


@pytest.mark.parametrize('opened',[False,True])
def test_output_reopened_partition_preserves_separate_input_pair(generated_output,opened):
    data,mf,scene,_=generated_output[int(opened)];audit=process_routing.audit_component(data,CID)
    pins={p['id']:p for p in audit['terminal_contacts']}
    inputs=[pins[CID+'.'+r]['conductive_group_id'] for r in subject.ROLES]
    outputs=[pins[CID+'.'+r]['conductive_group_id'] for r in subject.OUTPUT_ROLES]
    assert inputs[0]==inputs[1] and not set(inputs)&set(outputs)
    assert (outputs[0]==outputs[1]) is (not opened)
    assert not audit['unexpected_multinet_groups'] and len(audit['raw_unexpected_multinet_groups'])==2
    assert subject.validate_geometry(scene,mf,pdk_source=PDK)['exact_selector_pair_route_control']
    assert subject.validate_output_geometry(scene,mf,pdk_source=PDK)['exact_selector_pair_route_control']
    projection=physical_design.geometry_projection(data,artifact_id='selector_output_pair_test',z_translation_m=0.)
    projected=next(iter(projection['masters'].values()))
    for key in (subject.KEY,subject.OUTPUT_KEY,'common_rf_input_bus','common_rf_output_bus','local_return_sheet_join'):
        assert projected[key]==mf[key]
    projected[subject.OUTPUT_KEY]['terminal_ids'][0]='projection_only_mutation'
    assert mf[subject.OUTPUT_KEY]['terminal_ids'][0]==CID+'.'+subject.OUTPUT_ROLES[0]


@pytest.mark.parametrize('change',['control_not_passed','wrong_positive','wrong_rules','pin2','foreign_cut'])
def test_output_requires_actual15_and_source_support(retained_output,tmp_path,change):
    base,_,master,ob,summary,drc,control=retained_output
    ob=deepcopy(ob);summary=deepcopy(summary);drc=deepcopy(drc);control=deepcopy(control)
    copy=physical_design.copy_master(master,base,tmp_path);gds=tmp_path/copy['gds_path'];original=gds.read_bytes()
    if change=='control_not_passed':control['expected_topology_observed']=False
    if change=='wrong_positive':summary['request_binding']['geometry_artifact_id']='different'
    if change=='wrong_rules':drc['source_binding']['artifact_id']='different'
    if change=='pin2':next(t for t in copy['manifest']['terminals'] if t['id']==CID+'.'+subject.OUTPUT_ROLES[0])['circuit_binding']['pin']='2'
    if change=='foreign_cut':
        stack=process_stack.manifest(PDK);rule=phase_return_join.rules(PDK);scene=copy['scene'];mf=copy['manifest']
        audit=process_routing.audit_component(branch._candidate(scene,mf,stack),CID)
        ends,shapes,_=subject._select(scene,mf,stack,rule,audit,row='output')
        for mask in ('metal1_drw','metal1_filler','cont_drw','via1_drw'):
            foreign={'id':'foreign','layer_id':rule['masks'][mask],'instance_id':'different',
                'outer_um':[[70.,62.20],[70.2,62.20],[70.2,62.50],[70.,62.50]],'holes_um':[]}
            plan=subject.plan_pair(ends,shapes+[foreign],rule=rule,dbu=scene['source']['precision_m']*1e6,bounds=scene['bounds_um'])
            assert plan['status']=='blocked' and any(d.get('object_id')=='foreign' for d in plan['screen_diagnostics'])
        assert gds.read_bytes()==original
        return
    with pytest.raises(ValueError):subject.join_sel_output_pair(copy['scene'],copy['manifest'],gds,pdk_source=PDK,
        source_observation=ob,prior_assessment=summary,process_assessment=drc,control_assessment=control)
    assert gds.read_bytes()==original


@pytest.mark.parametrize('opened',[False,True])
def test_output_native_oracle_preserves_actual_input15(generated_output,retained_output,opened):
    ob,mf,scene,baseline=synthetic_observation(generated_output,retained_output,opened,key=subject.OUTPUT_KEY)
    result=subject.assess_output(ob,mf,scene,baseline_observation=baseline,pdk_source=PDK)
    assert result['schema']=='metahz.phase-sel-output-pair-observation/1'
    assert result['expected_topology_observed'] is True
    assert result['selector_pair_same_saved_net'] is (not opened)
    assert result['prior_selector_input_pair_preserved'] is True
    assert result['physical_qualified'] is result['body_access_verified'] is result['external_ground_connected'] is False


@pytest.mark.parametrize('change',['input_disconnected','input_merged','resistor_bypassed','device_changed','lost_m2','m2_partition_changed','unadmitted_m4'])
def test_output_native_oracle_rejects_other_partition_changes(generated_output,retained_output,change):
    ob,mf,scene,baseline=synthetic_observation(generated_output,retained_output,False,key=subject.OUTPUT_KEY)
    pins=subject._pins(ob)
    if change=='input_disconnected':pins[CID+'.'+subject.ROLES[1]]['net_ids']=['synthetic_disconnected']
    if change=='input_merged':pins[CID+'.'+subject.ROLES[0]]['net_ids']=deepcopy(pins[CID+'.'+subject.OUTPUT_ROLES[0]]['net_ids'])
    if change=='resistor_bypassed':pins[CID+'.m_out_ref_sh_gate.MINUS0']['net_ids']=deepcopy(pins[CID+'.'+subject.OUTPUT_ROLES[0]]['net_ids'])
    if change=='device_changed':ob['phase']['observation']['saved_inventory']['devices'][0]['parameters'][0]['value']+=1
    if change in ('lost_m2','m2_partition_changed'):
        rows=ob['phase']['observation']['contact_regions']
        assert any(r['native_layer_symbol']=='metal2_con' for r in rows)
        if change=='lost_m2':
            ob['phase']['observation']['contact_regions']=[r for r in rows if r['native_layer_symbol']!='metal2_con']
            ob['native_regions']=[r for r in ob['native_regions'] if r['native_layer_symbol']!='metal2_con']
        else:
            row=next(r for r in rows if r['native_layer_symbol']=='metal2_con')
            row['net_id']='synthetic_changed_M2_partition'
    if change=='unadmitted_m4':
        row=deepcopy(ob['native_regions'][0]);row['native_layer_symbol']='metal4_con';ob['native_regions'].append(row)
    result=subject.assess_output(ob,mf,scene,baseline_observation=baseline,pdk_source=PDK)
    assert result['expected_topology_observed'] is False
    if change=='unadmitted_m4':
        assert result['full_original_native_polygons_preserved'] is False
        assert any(r.get('reason')=='UNADMITTED_NATIVE_LAYER_SYMBOL' for r in result['diagnostics'])


def test_output_masks_cannot_silently_remove_input_pair(generated_output):
    _,mf,scene,_=generated_output[0];scene=deepcopy(scene)
    scene['flattened_shapes']=[s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]!=subject.CELL]
    with pytest.raises(ValueError):subject.validate_output_geometry(scene,mf,pdk_source=PDK)


