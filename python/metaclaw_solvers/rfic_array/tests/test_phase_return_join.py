"""Full source sheets, selective new-metal gap and body-independent partitions."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import phase_return_join as subject,phase_delay_branch as branch,physical_design,process_routing

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
CID='pc_ch_00'


@pytest.fixture(scope='module')
def retained():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Retained positive11 unavailable')
    root=Path(pointer.read_text().strip());base=root/'phase-delay-branch-positive-11'
    if not (root/'phase-delay-branch-readback-11/positive-summary.yaml').is_file():pytest.skip('Actual positive11 readback unavailable')
    data=json.loads((base/'process-geometry.json').read_text());master=next(iter(data['masters'].values()))
    ob=json.loads((root/'phase-delay-branch-readback-11/positive-native-observation.json').read_text())
    summary=yaml_io.read_yaml(root/'phase-delay-branch-readback-11/positive-summary.yaml',max_bytes=64*1024**2)
    drc=yaml_io.read_yaml(root/'process-phase-delay-branch-main_core-11/process-rule-result.yaml',max_bytes=64*1024**2)
    return base,data,master,ob,summary,drc


@pytest.fixture(scope='module')
def generated(retained,tmp_path_factory):
    base,data,master,ob,summary,drc=retained;original=(base/master['gds_path']).read_bytes();cases=[]
    for opened in (False,True):
        directory=tmp_path_factory.mktemp('return_open' if opened else 'return_join')
        copy=physical_design.copy_master(master,base,directory);gds=directory/copy['gds_path']
        scene,manifest=subject.join_local_return_sheets(copy['scene'],copy['manifest'],gds,pdk_source=PDK,
            source_observation=ob,prior_assessment=summary,process_assessment=drc,conductor_open=opened)
        record=manifest[subject.KEY];assert record['status']=='generated_local_return_sheet_join',record
        assert all(manifest[k]==v for k,v in master['manifest'].items())
        assert gds.read_bytes()!=original and Path(record['baseline_gds']).read_bytes()==original
        copy.update(scene=scene,manifest=manifest);candidate=deepcopy(data);candidate['masters'][copy['id']]=copy
        candidate['components'][0].update(translation_um=[0.,0.],rotation_deg=0,scale=1)
        cases.append((candidate,manifest,scene,gds))
    assert (base/master['gds_path']).read_bytes()==original
    return cases


def test_actual_entrypoint_positive_and_gap_change_only_new_metal(generated):
    import pya
    def layers(path):
        kl=pya.Layout();kl.read(str(path));top=kl.top_cell()
        return kl,{(kl.get_info(i).layer,kl.get_info(i).datatype):pya.Region(top.begin_shapes_rec(i)) for i in kl.layer_indexes()}
    kl,a=layers(generated[0][3]);_,b=layers(generated[1][3])
    assert {k for k in set(a)|set(b) if not (a.get(k,pya.Region())^b.get(k,pya.Region())).is_empty()}=={(8,0)}
    expected=pya.Region(process_routing._polygon([[99.92,49.7],[100.08,49.7],[100.08,50.3],[99.92,50.3]],[],kl.dbu))
    assert ((a[(8,0)]-b[(8,0)])^expected).is_empty()
    assert (b[(8,0)]-a[(8,0)]).is_empty()
    for _,manifest,_,_ in generated:
        record=manifest[subject.KEY]
        assert record['plan']['length_um']==pytest.approx(76.32)
        assert record['plan']['width_um']==pytest.approx(.16)
        assert record['new_via_count']==record['new_contact_count']==0
        assert record['body_access_verified'] is record['external_ground_connected'] is False


@pytest.mark.parametrize('opened',[False,True])
def test_actual_old_groups_ports_and_projection_preserved(generated,opened):
    data,manifest,scene,_=generated[int(opened)];audit=process_routing.audit_component(data,CID)
    pins={p['id']:p for p in audit['terminal_contacts']}
    a,b=[pins[CID+'.tl_'+line+'.return_a']['conductive_group_id'] for line in ('ref','dly')]
    assert (a==b) is (not opened)
    assert audit['unexpected_multinet_groups']==[] and len(audit['raw_unexpected_multinet_groups'])==2
    assert len([v for v in audit['distributed_access_validation'] if v['status']=='geometrically_classified'])==2
    assert manifest['ports']==manifest[subject.KEY]['original_ports']
    assert subject.validate_geometry(scene,manifest,pdk_source=PDK)['exact_masks_and_source_sheets']
    projection=physical_design.geometry_projection(data,artifact_id='return_join_test',z_translation_m=0.)
    assert next(iter(projection['masters'].values()))[subject.KEY]==manifest[subject.KEY]


@pytest.mark.parametrize('mask',['metal1_drw','metal1_filler','cont_drw','via1_drw'])
def test_same_named_foreign_geometry_is_not_waived(retained,mask):
    _,_,master,*_=retained;scene=master['scene'];rule=subject.rules(PDK);dbu=scene['source']['precision_m']*1e6
    sheets=subject._sheets(scene,master['manifest'],rule,dbu)
    foreign={'id':'foreign','layer_id':rule['masks'][mask],'outer_um':[[99.95,48],[100.05,48],[100.05,52],[99.95,52]],'holes_um':[],
        'ownership':'passive_em','intended_net':'0'}
    plan=subject.plan_join(sheets,[*scene['flattened_shapes'],foreign],rule=rule,dbu=dbu,bounds=scene['bounds_um'])
    assert plan['status']=='blocked' and any(d.get('object_id')=='foreign' for d in plan['screen_diagnostics'])


@pytest.mark.parametrize('change',['same_native_body','negative_baseline','wrong_process','same_path'])
def test_source_admission_fails_before_write(retained,tmp_path,change):
    base,data,master,ob,summary,drc=retained;ob=deepcopy(ob);summary=deepcopy(summary);drc=deepcopy(drc)
    copy=physical_design.copy_master(master,base,tmp_path);gds=tmp_path/copy['gds_path'];old=gds.read_bytes()
    if change=='same_native_body':
        body=subject._body_nets(ob)[0]
        for device in ob['phase']['observation']['saved_inventory']['devices']:
            for pin in device['terminals']:
                if pin['role'] in ('B','rhigh_sub'):pin['net_id']=subject._support(master['manifest']['local_reference_return']['return_sheet'],ob,.005)['net_ids'][0]
    if change=='negative_baseline':summary['control']='input_pair_open'
    if change=='wrong_process':drc['source_binding']['artifact_id']='different'
    if change=='same_path':gds=base/master['gds_path']
    with pytest.raises(ValueError):subject.join_local_return_sheets(copy['scene'],copy['manifest'],gds,pdk_source=PDK,
        source_observation=ob,prior_assessment=summary,process_assessment=drc)
    assert gds.read_bytes()==old


@pytest.mark.parametrize('change',['port','body','conductor','control'])
def test_reopened_geometry_rejects_tampering(generated,change):
    _,mf,sc,_=generated[0];manifest=deepcopy(mf);scene=deepcopy(sc)
    if change=='port':manifest['ports'][0]['reference_plane']['origin_m'][0]+=1e-6
    if change=='body':manifest['body_contract']['hard_return_net']='SUBSTRATE'
    if change=='conductor':
        shape=next(s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==subject.CELL)
        shape['outer_um'][0][0]+=.005
    if change=='control':manifest[subject.KEY]['diagnostic_open']=True
    with pytest.raises(ValueError):subject.validate_geometry(scene,manifest,pdk_source=PDK)


def synthetic_observation(generated,retained,opened):
    from metaclaw_solvers.rfic_array import extraction_database as database
    _,manifest,scene,_=generated[int(opened)];baseline=retained[3];ob=deepcopy(baseline);record=manifest[subject.KEY]
    nets=[subject._support(s,baseline,.005)['net_ids'][0] for s in record['source_sheets']]
    ob['request_binding']['geometry_artifact_id']='synthetic_join_open' if opened else 'synthetic_join_positive'
    def merge(value):
        if isinstance(value,dict):
            for key,v in value.items():
                if key=='net_id' and v==nets[1]:value[key]=nets[0]
                elif key=='net_ids' and isinstance(v,list):value[key]=[nets[0] if n==nets[1] else n for n in v]
                else:merge(v)
        elif isinstance(value,list):
            for v in value:merge(v)
    if not opened:merge(ob)
    for index,shape in enumerate(record['plan']['installed']):
        # Independent expectation: cut midpoint is y50; each piece reaches
        # only the lower/reference or upper/delay original source sheet.
        net=nets[1] if opened and min(p[1] for p in shape['outer_um'])>50 else nets[0]
        ob['phase']['observation']['contact_regions'].append({'id':'synthetic_wire_'+str(index),'net_id':net,
            'native_layer_symbol':'metal1_con','polygons':[database.source_polygon_dbu(shape['outer_um'],shape['holes_um'],source_dbu_um=.005,native_dbu_um=.001)]})
    return ob,manifest,scene,baseline


@pytest.mark.parametrize('opened',[False,True])
def test_native_oracle_full_inventory_and_selective_control(generated,retained,opened):
    ob,manifest,scene,baseline=synthetic_observation(generated,retained,opened)
    result=subject.assess(ob,manifest,scene,baseline_observation=baseline,pdk_source=PDK)
    assert result['expected_topology_observed'] is True
    assert result['local_sheets_same_saved_net'] is (not opened)
    assert result['separate_native_body_net_preserved'] is True
    assert result['body_access_verified'] is result['physical_qualified'] is result['external_ground_connected'] is False


@pytest.mark.parametrize('change',['lost_line','changed_device','lost_wire','body_short'])
def test_native_oracle_rejects_unrelated_changes(generated,retained,change):
    ob,manifest,scene,baseline=synthetic_observation(generated,retained,False)
    if change=='lost_line':ob['native_regions']=[r for r in ob['native_regions'] if r['native_layer_symbol']!='topmetal2_con']
    if change=='changed_device':ob['phase']['observation']['saved_inventory']['devices'][0]['parameters'][0]['value']+=1
    if change=='lost_wire':ob['phase']['observation']['contact_regions']=[r for r in ob['phase']['observation']['contact_regions'] if not r.get('id','').startswith('synthetic_wire_')]
    if change=='body_short':
        return_net=subject._support(manifest[subject.KEY]['source_sheets'][0],ob,.005)['net_ids'][0]
        for device in ob['phase']['observation']['saved_inventory']['devices']:
            for pin in device['terminals']:
                if pin['role'] in ('B','rhigh_sub'):pin['net_id']=return_net
    result=subject.assess(ob,manifest,scene,baseline_observation=baseline,pdk_source=PDK)
    assert result['expected_topology_observed'] is False
