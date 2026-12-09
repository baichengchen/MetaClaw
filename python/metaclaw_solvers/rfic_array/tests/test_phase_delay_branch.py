"""Actual frozen10 entrypoint and independent branch/defect expectations."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import phase_delay_branch as subject,physical_design,process_routing

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
CID='pc_ch_00'


@pytest.fixture(scope='module')
def retained():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Retained positive10 not available')
    root=Path(pointer.read_text().strip());base=root/'phase-output-delay-shunt-candidate-10'
    if not (root/'phase-output-delay-shunt-readback-10/positive-summary.yaml').is_file():pytest.skip('Actual positive10 readback unavailable')
    data=json.loads((base/'process-geometry.json').read_text());master=next(iter(data['masters'].values()))
    observed=json.loads((root/'phase-output-delay-shunt-readback-10/positive-native-observation.json').read_text())
    assessment=yaml_io.read_yaml(root/'phase-output-delay-shunt-readback-10/positive-summary.yaml')
    process=yaml_io.read_yaml(root/'process-phase-output-delay-shunt-main_core-10/process-rule-result.yaml',max_bytes=64*1024**2)
    return base,data,master,observed,assessment,process


@pytest.fixture(scope='module')
def planned(retained):
    base,data,master,observed,assessment,process=retained
    value=subject.prepare_plan(master['scene'],master['manifest'],base/master['gds_path'],pdk_source=PDK,
        source_observation=observed,prior_assessment=assessment,process_assessment=process)
    assert value['status']=='proposed',value
    return value


def test_actual_south_planes_and_full_u_are_unchanged(retained,planned):
    import pya
    ports=planned['ports'];assert ports['line']['length_m']==pytest.approx(.00144914)
    assert ports['ports']['a']['reference_plane']['normal']==[0.,-1.,0.]
    assert ports['ports']['b']['reference_plane']['normal']==[0.,-1.,0.]
    original=subject._region(ports['signal_shape'],planned['source_dbu_um'])
    for identity,window in [('input_access',[[-1,100],[1,100],[1,102],[-1,102]]),
            ('output_access',[[199,100],[201,100],[201,102],[199,102]])]:
        op=next(o for o in planned['operations'] if o['id']==identity);wire=pya.Region()
        for s in op['shapes']:wire+=subject._region(s,planned['source_dbu_um'])
        contact=pya.Region(process_routing._polygon(window,[],planned['source_dbu_um']))
        assert ((wire&original)^contact).is_empty()
        assert min(p[1] for p in op['plan']['centerline_um'])<100
        assert op['plan']['original_port']==ports['ports']['a' if identity=='input_access' else 'b']


@pytest.mark.parametrize('control',subject.CONTROLS[1:])
def test_one_independent_defect_in_frozen_positive_masks(planned,control):
    import pya
    positive=subject.controlled_shapes(planned);negative=subject.controlled_shapes(planned,control)
    changed=[(a,b) for a,b in zip(positive['operations'],negative['operations']) if a!=b]
    assert len(changed)==1 and negative['defect']['operation']==changed[0][0]['id']
    def layers(ops):
        result={}
        for op in ops:
            for shape in op['shapes']:result.setdefault(shape['layer_id'],pya.Region()).insert(process_routing._polygon(shape['outer_um'],shape['holes_um'],planned['source_dbu_um']))
        return result
    a,b=layers(positive['operations']),layers(negative['operations'])
    expected=planned['rules']['masks']['Via4'] if control.endswith('via4') else planned['return_rules']['masks']['via1_drw'] if control.endswith('via1') else planned['rules']['masks']['TopMetal2'] if '_access_' in control else planned['metal3_rules']['source_masks']['metal3_drw']
    assert {key for key in set(a)|set(b) if not (a.get(key,pya.Region())^b.get(key,pya.Region())).is_empty()}=={expected}
    assert (b.get(expected,pya.Region())-a[expected]).is_empty()
    assert subject.controlled_shapes(planned)==positive


@pytest.fixture(scope='module',params=[None,'input_access_open','input_return_via1'])
def generated(retained,planned,tmp_path_factory,request):
    base,data,master,ob,assessment,process=retained;directory=tmp_path_factory.mktemp('branch_'+str(request.param))
    copy=physical_design.copy_master(master,base,directory);gds=directory/copy['gds_path'];old=gds.read_bytes()
    scene,manifest=subject.complete_delay_branch(copy['scene'],copy['manifest'],gds,pdk_source=PDK,
        source_observation=ob,prior_assessment=assessment,process_assessment=process,control=request.param,plan=planned)
    record=manifest['delay_branch_routes'];assert record['status']=='generated_delay_branch',record
    assert gds.read_bytes()!=old and Path(record['baseline_gds']).read_bytes()==old
    assert all(manifest[k]==v for k,v in master['manifest'].items())
    copy.update(scene=scene,manifest=manifest);candidate=deepcopy(data);candidate['masters'][copy['id']]=copy
    candidate['components'][0].update(translation_um=[0.,0.],rotation_deg=0,scale=1)
    assert (base/master['gds_path']).read_bytes()==old
    return candidate,manifest,request.param


def test_actual_reopened_production_and_projection(generated):
    candidate,manifest,control=generated;audit=process_routing.audit_component(candidate,CID)
    assert audit['unexpected_multinet_groups']==[]
    assert len(audit['raw_unexpected_multinet_groups'])==2
    assert len([v for v in audit['distributed_access_validation'] if v['status']=='geometrically_classified'])==2
    contacts={p['id']:p['conductive_group_id'] for p in audit['terminal_contacts']}
    same=lambda a,b:contacts[CID+'.'+a]==contacts[CID+'.'+b]
    assert same('m_in_dly_ser.S','m_in_dly_sh.D')
    assert same('m_in_dly_ser.S','tl_dly.signal_a') is (control!='input_access_open')
    assert same('m_out_dly_ser.D','tl_dly.signal_b')
    assert same('m_in_dly_sh.S','tl_dly.return_a') is (control!='input_return_via1')
    assert same('m_out_dly_sh.S','tl_dly.return_b')
    assert not same('tl_ref.signal_a','tl_dly.signal_a')
    assert not same('tl_ref.return_a','tl_dly.return_a')
    projection=physical_design.geometry_projection(candidate,artifact_id='branch_test',z_translation_m=0.)
    assert next(iter(projection['masters'].values()))['delay_branch_routes']==manifest['delay_branch_routes']


@pytest.mark.parametrize('change',['missing_cut','extra_metal','wrong_window','wrong_role','wrong_port'])
def test_classification_rejects_masks_and_semantic_tampering(generated,change):
    candidate,_,_=generated;candidate=deepcopy(candidate);master=next(iter(candidate['masters'].values()))
    scene=master['scene'];manifest=master['manifest'];record=manifest['delay_branch_routes'];plan=record['plan']
    if change=='missing_cut':
        cut=next(s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==subject.CELL and s['layer_id']==plan['rules']['masks']['Via4'])
        scene['flattened_shapes'].remove(cut)
    if change=='extra_metal':
        shape=deepcopy(next(s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==subject.CELL))
        shape['id']+='extra';scene['flattened_shapes'].append(shape)
    if change=='wrong_window':next(o for o in plan['operations'] if o['id']=='input_access')['plan']['centerline_um'][-1][1]+=4
    if change=='wrong_role':next(o for o in plan['operations'] if o['id']=='input_pair')['terminals'][0]=CID+'.m_in_dly_ser.D'
    if change=='wrong_port':next(p for p in manifest['ports'] if p['id']==CID+'.tl_dly.a')['reference_plane']['normal']=[-1.,0.,0.]
    audit=process_routing.audit_component(candidate,CID)
    assert not any(v['status']=='geometrically_classified' and v['relation']['kind']=='finite_access_to_distributed_delay' for v in audit['distributed_access_validation'])
    assert any(b['code']=='DISTRIBUTED_ACCESS_GEOMETRY_INVALID' for b in audit['blockers'])


@pytest.mark.parametrize('field',['drc','negative','binding','rail'])
def test_actual_prerequisite_rejection_before_geometry_write(retained,tmp_path,field):
    base,data,master,ob,assessment,process=retained;copy=physical_design.copy_master(master,base,tmp_path)
    path=tmp_path/copy['gds_path'];original=path.read_bytes();ob=deepcopy(ob);assessment=deepcopy(assessment);process=deepcopy(process)
    if field=='drc':process['violation_count']=1
    if field=='negative':assessment['diagnostic_open']=True
    if field=='binding':assessment['request_binding']['geometry_artifact_id']='foreign'
    if field=='rail':next(p for p in ob['phase']['observation']['terminal_observations'] if p['terminal_id']==CID+'.m_in_dly_ser.S')['net_ids']=['foreign']
    with pytest.raises(ValueError):subject.complete_delay_branch(copy['scene'],copy['manifest'],path,pdk_source=PDK,
        source_observation=ob,prior_assessment=assessment,process_assessment=process)
    assert path.read_bytes()==original and not list(path.parent.glob(subject.CELL+'*'))


def test_partition_oracle_preserves_unrelated_groups_and_unknowns():
    old={'a':'one','b':'two','c':'two','return':'three','unknown':None}
    joined={'a':'new','b':'new','c':'new','return':'ret','unknown':None}
    subject.check_partition(old,joined,[('a','b')])
    for key,value in [('return','new'),('unknown','invented'),('a','isolated')]:
        bad=dict(joined);bad[key]=value
        with pytest.raises(ValueError):subject.check_partition(old,bad,[('a','b')])
