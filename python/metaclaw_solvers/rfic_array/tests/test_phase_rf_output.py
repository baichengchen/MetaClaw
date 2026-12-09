"""Common output needs a real detour; never short through the reference shunt."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import phase_rf_output as subject,phase_delay_branch as branch,phase_return_join
from metaclaw_solvers.rfic_array import physical_design,physical_rf_access as access,process_routing,process_stack,process_repair

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
CID='pc_ch_00'


@pytest.fixture(scope='module')
def retained():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Retained positive13b unavailable')
    root=Path(pointer.read_text().strip());base=root/'phase-rf-input-positive-13b'
    if not (root/'phase-rf-input-readback-13b/positive-summary.yaml').is_file():pytest.skip('Actual positive13b readback unavailable')
    data=json.loads((base/'process-geometry.json').read_text());master=next(iter(data['masters'].values()))
    ob=json.loads((root/'phase-rf-input-readback-13b/positive-native-observation.json').read_text())
    summary=yaml_io.read_yaml(root/'phase-rf-input-readback-13b/positive-summary.yaml',max_bytes=64*1024**2)
    drc=yaml_io.read_yaml(root/'process-phase-rf-input-main_core-13b/process-rule-result.yaml',max_bytes=64*1024**2)
    return base,data,master,ob,summary,drc


@pytest.fixture(scope='module')
def generated(retained,tmp_path_factory):
    base,data,master,ob,summary,drc=retained;original=(base/master['gds_path']).read_bytes();cases=[]
    for opened in (False,True):
        directory=tmp_path_factory.mktemp('rf_output_open' if opened else 'rf_output_positive')
        copy=physical_design.copy_master(master,base,directory);gds=directory/copy['gds_path']
        scene,manifest=subject.join_output_bus(copy['scene'],copy['manifest'],gds,pdk_source=PDK,
            source_observation=ob,prior_assessment=summary,process_assessment=drc,conductor_open=opened)
        record=manifest[subject.KEY];assert record['status']=='generated_common_rf_output',record
        assert all(manifest[k]==v for k,v in master['manifest'].items())
        assert gds.read_bytes()!=original and Path(record['baseline_gds']).read_bytes()==original
        copy.update(scene=scene,manifest=manifest);candidate=deepcopy(data);candidate['masters'][copy['id']]=copy
        candidate['components'][0].update(translation_um=[0.,0.],rotation_deg=0,scale=1)
        cases.append((candidate,manifest,scene,gds))
    assert (base/master['gds_path']).read_bytes()==original
    return cases


def test_actual_straight_output_short_is_rejected(retained):
    _,_,master,*_=retained;scene=master['scene'];manifest=master['manifest'];stack=process_stack.manifest(PDK)
    rule=process_repair.gate_metal3_rules(PDK);dbu=scene['source']['precision_m']*1e6
    audit=process_routing.audit_component(branch._candidate(scene,manifest,stack),CID)
    selected,shapes,_=subject._select(scene,manifest,stack,rule,audit)
    centers=[]
    for s in selected:
        b=branch._region(s,dbu).bbox();centers.append([(b.left+b.right)*dbu/2,(b.bottom+b.top)*dbu/2])
    assert centers[0]==pytest.approx([222.415,23.48]) and centers[1]==pytest.approx([222.415,123.48])
    plan=access.plan_reference_shunt([(s,branch._region(s,dbu)) for s in shapes],endpoint_ids=[s['id'] for s in selected],
        rule=rule,dbu=dbu,bounds=scene['bounds_um'],fixed_plan={'centerline_um':centers,'length_um':100.,'width_um':.2})
    assert plan['status']=='blocked'
    assert any(d['code']=='SHUNT_FOREIGN_METAL_CLEARANCE' for d in plan['screen_diagnostics'])


def test_actual_positive_gap_only_new_m3_changes(generated):
    import pya
    records=[c[1][subject.KEY] for c in generated];assert records[0]['plan']==records[1]['plan']
    assert records[0]['plan']['length_um']>100 and records[0]['plan']['width_um']==pytest.approx(.2)
    assert records[1]['installed']['gap']['length_um']==pytest.approx(.6)
    def layers(path):
        kl=pya.Layout();kl.read(str(path));return kl,{(kl.get_info(i).layer,kl.get_info(i).datatype):pya.Region(kl.top_cell().begin_shapes_rec(i)) for i in kl.layer_indexes()}
    kl,a=layers(generated[0][3]);_,b=layers(generated[1][3])
    assert {k for k in set(a)|set(b) if not (a.get(k,pya.Region())^b.get(k,pya.Region())).is_empty()}=={(30,0)}
    assert (b[(30,0)]-a[(30,0)]).is_empty()
    assert (a[(30,0)]-b[(30,0)]).area()*kl.dbu**2==pytest.approx(.2*.6)


@pytest.mark.parametrize('opened',[False,True])
def test_reopened_exact_output_union_and_inherited_classifications(generated,opened):
    data,manifest,scene,_=generated[int(opened)];audit=process_routing.audit_component(data,CID)
    pins={p['id']:p for p in audit['terminal_contacts']};groups=[pins[CID+'.'+r]['conductive_group_id'] for r in subject.ROLES]
    assert (groups[0]==groups[1]) is (not opened)
    assert not audit['unexpected_multinet_groups'] and len(audit['raw_unexpected_multinet_groups'])==2
    assert len([r for r in audit['distributed_access_validation'] if r['status']=='geometrically_classified'])==2
    assert pins[CID+'.tl_ref.return_a']['conductive_group_id']==pins[CID+'.tl_dly.return_a']['conductive_group_id']
    assert all(g!=pins[CID+'.tl_ref.return_a']['conductive_group_id'] for g in groups)
    assert subject.validate_geometry(scene,manifest,pdk_source=PDK)['exact_output_rail_route_control']
    projection=physical_design.geometry_projection(data,artifact_id='rf_output_test',z_translation_m=0.)
    assert next(iter(projection['masters'].values()))[subject.KEY]==manifest[subject.KEY]


@pytest.mark.parametrize('change',['negative_source','process_source','wrong_source','native_extra_member','input_not_joined','input_negative_geometry'])
def test_actual_admission_fails_before_write(retained,tmp_path,change):
    base,_,master,ob,summary,drc=retained;ob=deepcopy(ob);summary=deepcopy(summary);drc=deepcopy(drc)
    copy=physical_design.copy_master(master,base,tmp_path);gds=tmp_path/copy['gds_path'];old=gds.read_bytes()
    if change=='negative_source':summary['diagnostic_open']=True
    if change=='input_not_joined':summary['input_drains_same_saved_net']=False
    if change=='input_negative_geometry':copy['manifest']['common_rf_input_bus']['diagnostic_open']=True
    if change=='process_source':drc['source_binding']['artifact_id']='foreign'
    if change=='wrong_source':next(t for t in copy['manifest']['terminals'] if t['id']==CID+'.m_out_ref_ser.S')['circuit_binding']['net']='REF_A'
    if change=='native_extra_member':
        pin=next(p for p in ob['phase']['observation']['terminal_observations'] if p['terminal_id']==CID+'.m_out_ref_ser.S')
        extra=deepcopy(pin);extra['terminal_id']=CID+'.foreign.D';ob['phase']['observation']['terminal_observations'].append(extra)
    with pytest.raises(ValueError):subject.join_output_bus(copy['scene'],copy['manifest'],gds,pdk_source=PDK,
        source_observation=ob,prior_assessment=summary,process_assessment=drc)
    assert gds.read_bytes()==old


@pytest.mark.parametrize('change',['port','source','conductor','cut','ownership'])
def test_geometry_mutations_do_not_inherit_admission(generated,change):
    _,mf,sc,_=generated[0];manifest=deepcopy(mf);scene=deepcopy(sc);record=manifest[subject.KEY]
    if change=='port':manifest['ports'][0]['reference_plane']['origin_m'][0]+=1e-6
    if change=='source':record['terminal_ids'][0]=CID+'.m_out_ref_ser.D'
    if change in ('conductor','ownership'):
        s=next(s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==subject.CELL)
        if change=='conductor':s['outer_um'][0][0]+=.005
        else:s['ownership']='compact_model'
    if change=='cut':record['diagnostic_open']=True
    with pytest.raises(ValueError):subject.validate_geometry(scene,manifest,pdk_source=PDK)


def synthetic_observation(generated,retained,opened):
    from metaclaw_solvers.rfic_array import extraction_database as database
    _,manifest,scene,_=generated[int(opened)];baseline=retained[3];ob=deepcopy(baseline);record=manifest[subject.KEY]
    nets=[phase_return_join._support(s,baseline,.005,symbol='metal3_con')['net_ids'][0] for s in record['source_shapes']]
    ob['request_binding']['geometry_artifact_id']='synthetic_output_open' if opened else 'synthetic_output_joined'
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
        ob['native_regions'].append({'native_layer_symbol':'metal3_con','net_id':net,
            'polygons':[database.source_polygon_dbu(s['outer_um'],s['holes_um'],source_dbu_um=.005,native_dbu_um=.001)]})
    return ob,manifest,scene,baseline


@pytest.mark.parametrize('opened',[False,True])
def test_full_native_oracle_with_independent_cut(generated,retained,opened):
    ob,mf,sc,base=synthetic_observation(generated,retained,opened);result=subject.assess(ob,mf,sc,baseline_observation=base,pdk_source=PDK)
    assert result['expected_topology_observed'] is True
    assert result['output_sources_same_saved_net'] is (not opened)
    assert result['prior_common_input_bus_preserved'] is True
    assert result['prior_joined_local_return_preserved'] is result['separate_native_body_net_preserved'] is True
    assert result['physical_qualified'] is result['body_access_verified'] is result['external_ground_connected'] is False


@pytest.mark.parametrize('change',['changed_device','lost_line','bypass_switch','input_partition'])
def test_native_oracle_rejects_other_changes(generated,retained,change):
    ob,mf,sc,base=synthetic_observation(generated,retained,False)
    if change=='changed_device':ob['phase']['observation']['saved_inventory']['devices'][0]['parameters'][0]['value']+=1
    if change=='lost_line':ob['native_regions']=[r for r in ob['native_regions'] if r['native_layer_symbol']!='topmetal2_con']
    if change=='input_partition':subject._pins(ob)[CID+'.m_in_dly_ser.D']['net_ids']=['foreign_input_partition']
    if change=='bypass_switch':
        pins=subject._pins(ob);pins[CID+'.m_out_ref_ser.D']['net_ids']=deepcopy(pins[CID+'.m_out_ref_ser.S']['net_ids'])
    result=subject.assess(ob,mf,sc,baseline_observation=base,pdk_source=PDK)
    assert result['expected_topology_observed'] is False




@pytest.mark.parametrize('opened',[False,True])
def test_fixed_output_rail_notches_use_shared_installer(opened):
    """Synthetic fixed approach with exact output rail dimensions; no routing claim."""
    import pya
    from metaclaw_solvers.rfic_array import phase_rf_bus
    assert subject._install_endpoint_safe is phase_rf_bus._install_endpoint_safe
    rule=process_repair.gate_metal3_rules(PDK);dbu=.005;ends=[]
    for index,y in enumerate((21.255,121.255)):
        ends.append({'id':'fixed_output_'+str(index),'endpoint_terminal_id':CID+'.'+subject.ROLES[index],
            'cell_path':'fixed/'+subject.ROLES[index].rsplit('.',1)[0],'instance_id':CID+'.'+subject.ROLES[index].rsplit('.',1)[0],
            'layer_id':rule['source_masks']['metal3_drw'],
            'outer_um':[[222.27,y],[222.56,y],[222.56,y+4.45],[222.27,y+4.45]],'holes_um':[]})
    rows=[(s,branch._region(s,dbu)) for s in ends]
    points=[[222.415,23.48],[222.8,23.48],[222.8,123.48],[222.415,123.48]]
    plan=access.plan_reference_shunt(rows,endpoint_ids=[s['id'] for s in ends],rule=rule,dbu=dbu,
        bounds=[220.,20.,225.,127.],fixed_plan={'centerline_um':points,'width_um':.2,'length_um':100.77})
    assert plan['status']=='proposed'  # Foreign screening alone missed this class.
    def region(shapes):
        result=pya.Region()
        for s in shapes:result+=branch._region(s,dbu)
        return result.merged()
    raw=access.shunt_route_polygons(plan,rule=rule,dbu=dbu,source_shapes=ends)
    before=region(raw['polygons']+ends);threshold=round(.21/dbu)
    assert before.notch_check(threshold).size()==2
    installed=subject._install_endpoint_safe(plan,rule=rule,dbu=dbu,source_shapes=ends,shape_regions=rows,conductor_open=opened)
    expected=pya.Region(process_routing._polygon([[222.56,23.58],[222.70,23.58],[222.70,25.705],[222.56,25.705]],[],dbu))
    expected+=pya.Region(process_routing._polygon([[222.56,121.255],[222.70,121.255],[222.70,123.38],[222.56,123.38]],[],dbu))
    actual=region(installed['endpoint_notch_repair']['polygons'])
    assert (actual^expected).is_empty()
    assert region(installed['polygons']+ends).notch_check(threshold).is_empty()
    assert region(installed['polygons']).count()==(2 if opened else 1)
    # The repair must not infer that an adjacent foreign conductor is permitted.
    foreign={'id':'foreign','layer_id':rule['source_masks']['metal3_drw'],
        'outer_um':[[222.60,24.0],[222.65,24.0],[222.65,24.1],[222.60,24.1]],'holes_um':[]}
    with pytest.raises(ValueError,match='foreign metal/filler/cut'):
        subject._install_endpoint_safe(plan,rule=rule,dbu=dbu,source_shapes=ends,
            shape_regions=rows+[(foreign,branch._region(foreign,dbu))],conductor_open=opened)


def test_actual_output_record_has_endpoint_notch_policy(generated):
    for _,manifest,scene,_ in generated:
        record=manifest[subject.KEY]
        assert record['installed']['endpoint_notch_repair']['policy']=='connected_endpoint_parallel_gap_v1'
        assert subject.validate_geometry(scene,manifest,pdk_source=PDK)['prior_input_geometry_preserved']

