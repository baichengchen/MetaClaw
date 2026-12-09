"""Actual delay D/D production path, independent new-metal gap and native oracle."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import physical_rf_access as subject,physical_design,process_routing,process_repair

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
CID='pc_ch_00';TIDS=[CID+'.m_out_dly_ser.D',CID+'.m_out_dly_sh.D']
SIX={CID+'.'+t for t in ('m_in_ref_ser.S','m_in_ref_sh.D','tl_ref.signal_a','tl_ref.signal_b','m_out_ref_ser.D','m_out_ref_sh.D')}


@pytest.fixture(scope='module')
def retained():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Local source unavailable')
    root=Path(pointer.read_text().strip());base=root/'phase-output-local-return-candidate-09'
    if not (base/'process-geometry.json').is_file():pytest.skip('Actual positive09 unavailable')
    geometry=json.loads((base/'process-geometry.json').read_text())
    observed=json.loads((root/'phase-output-local-return-readback-09/positive-native-observation.json').read_text())
    summary=yaml_io.read_yaml(root/'phase-output-local-return-readback-09/positive-summary.yaml')
    drc=yaml_io.read_yaml(root/'process-phase-output-local-return-main_core-09/process-rule-result.yaml',max_bytes=64*1024**2)
    return base,geometry,observed,summary,drc


@pytest.fixture(scope='module')
def generated(retained,tmp_path_factory):
    base,geometry,observed,summary,drc=retained;original=next(iter(geometry['masters'].values()))
    old=(base/original['gds_path']).read_bytes();circuit=(base/'pc_ch_00.sp').read_bytes();cases=[]
    for opened in (False,True):
        destination=tmp_path_factory.mktemp('delay_open' if opened else 'delay_complete')
        master=physical_design.copy_master(original,base,destination);gds=destination/master['gds_path']
        scene,manifest=subject.route_output_delay_shunt(master['scene'],master['manifest'],gds,pdk_source=PDK,
            source_observation=observed,return_assessment=summary,process_assessment=drc,conductor_open=opened)
        r=manifest['output_delay_shunt_route']
        assert r['status']==('generated_output_delay_shunt_open_control' if opened else 'generated_output_delay_shunt_access'),r
        assert r['source_geometry_modified'] is True and r['original_polygons_preserved'] is True
        assert r['new_via_count']==0
        assert {k:manifest[k] for k in original['manifest']}==original['manifest']
        assert master['manifest']==original['manifest']
        assert Path(r['baseline_gds']).read_bytes()==old and gds.read_bytes()!=old
        master.update(scene=scene,manifest=manifest);candidate=deepcopy(geometry);candidate['masters'][master['id']]=master
        candidate['components'][0].update(translation_um=[0.,0.],rotation_deg=0,scale=1)
        cases.append((candidate,manifest,gds))
    assert (base/original['gds_path']).read_bytes()==old and (base/'pc_ch_00.sp').read_bytes()==circuit
    return cases


def test_actual_production_pair_only_new_metal_gap_changes(generated):
    import pya
    a,b=[case[1]['output_delay_shunt_route'] for case in generated]
    assert a['plan']==b['plan'] and a['plan']['length_um']==pytest.approx(18.44)
    assert a['plan']['width_um']==.2 and a['terminal_ids']==TIDS
    assert a['installed']['gap'] is None and b['installed']['gap']['length_um']==.6
    def layers(path):
        kl=pya.Layout();kl.read(str(path))
        return kl,{(kl.get_info(i).layer,kl.get_info(i).datatype):pya.Region(kl.top_cell().begin_shapes_rec(i)) for i in kl.layer_indexes()}
    kl,pos=layers(generated[0][2]);_,neg=layers(generated[1][2])
    changed={key for key in set(pos)|set(neg) if not (pos.get(key,pya.Region())^neg.get(key,pya.Region())).is_empty()}
    assert changed=={(30,0)} and (neg[(30,0)]-pos[(30,0)]).is_empty()
    # Independent expected removed area from actual rail centers and local
    # conservative .6um clearance: no source rail or Via2 is removed.
    expected=pya.Region(process_routing._polygon([[224.765,132.4],[224.965,132.4],
        [224.965,133.0],[224.765,133.0]],[],kl.dbu))
    assert ((pos[(30,0)]-neg[(30,0)])^expected).is_empty()


@pytest.mark.parametrize('opened',[False,True])
def test_reopened_groups_and_export_preserve_previous_six_pin_relation(generated,opened):
    data,manifest,_=generated[int(opened)];audit=process_routing.audit_component(data,CID)
    assert not audit['unexpected_multinet_groups']
    contacts={p['id']:p for p in audit['terminal_contacts']}
    assert (contacts[TIDS[0]]['conductive_group_id']==contacts[TIDS[1]]['conductive_group_id']) is (not opened)
    paths=[r for r in audit['distributed_element_dc_paths'] if r.get('kind')=='finite_access_to_distributed_input']
    assert len(paths)==1 and set(paths[0]['terminal_ids'])==SIX
    assert contacts[CID+'.m_in_ref_sh.S']['conductive_group_id']==contacts[CID+'.m_out_ref_sh.S']['conductive_group_id']
    projection=physical_design.geometry_projection(data,artifact_id='synthetic_delay_projection',z_translation_m=0.)
    master=next(iter(projection['masters'].values()))
    assert master['output_delay_shunt_route']==manifest['output_delay_shunt_route']
    assert master['output_local_reference_return']==manifest['output_local_reference_return']


@pytest.mark.parametrize('mutation',['wrong_intent','source_instead','joined','unavailable','extra_member'])
def test_exact_delay_drain_endpoint_semantics(mutation):
    contacts={t:{'net':'DLY_B','contact_status':'resolved'} for t in TIDS}
    native={t:{'status':'STRICT_INTERIOR_ONE_NATIVE_NET','net_ids':['n'+str(i)]} for i,t in enumerate(TIDS)}
    assert subject._output_shunt_endpoints(CID,contacts,native,delay=True)==TIDS
    if mutation=='wrong_intent':contacts[TIDS[0]]['net']='RF_OUT'
    if mutation=='source_instead':contacts[TIDS[0][:-1]+'S']=contacts.pop(TIDS[0])
    if mutation=='joined':native[TIDS[1]]['net_ids']=native[TIDS[0]]['net_ids']
    if mutation=='unavailable':native[TIDS[1]]['status']='NO_STRICT_INTERIOR_NATIVE_SUPPORT'
    if mutation=='extra_member':native[CID+'.foreign.D']=deepcopy(native[TIDS[0]])
    with pytest.raises((ValueError,KeyError)):subject._output_shunt_endpoints(CID,contacts,native,delay=True)


@pytest.mark.parametrize('mask',['metal3_drw','metal3_filler','via2_drw','via3_drw'])
def test_same_named_foreign_barrier_still_blocks(mask):
    import pya
    rule=process_repair.gate_metal3_rules(PDK)
    def row(name,layer,box):
        a,b,c,d=box;return {'id':name,'layer_id':rule['source_masks'][layer],'intended_net':'DLY_B'},pya.Region(process_routing._polygon([[a,b],[c,b],[c,d],[a,d]],[],.005))
    regions=[row('series','metal3_drw',[224.72,121.775,225.01,125.185]),row('shunt','metal3_drw',[224.72,141.775,225.01,142.065]),
        row('foreign',mask,[218,131,228,132])]
    plan=subject.plan_reference_shunt(regions,endpoint_ids=['series','shunt'],rule=rule,dbu=.005,bounds=[218,118,228,146])
    assert plan['status']=='blocked'


@pytest.mark.parametrize('mutation',['drc_artifact','drc_failed','drc_scope','negative_baseline','wrong_rail'])
def test_actual_source_prerequisites_fail_before_write(retained,tmp_path,mutation):
    base,data,ob,assessment,process=retained;master=physical_design.copy_master(next(iter(data['masters'].values())),base,tmp_path)
    gds=tmp_path/master['gds_path'];old=gds.read_bytes();ob=deepcopy(ob);assessment=deepcopy(assessment);process=deepcopy(process)
    if mutation=='drc_artifact':process['source_binding']['artifact_id']='different_source'
    if mutation=='drc_failed':process['violation_count']=1
    if mutation=='drc_scope':process['rule_set']='access_beol'
    if mutation=='negative_baseline':assessment['diagnostic_omitted_cut']='Via1'
    if mutation=='wrong_rail':
        next(p for p in ob['phase']['observation']['terminal_observations'] if p['terminal_id']==TIDS[0])['net_ids']=['wrong_net']
    with pytest.raises(ValueError):subject.route_output_delay_shunt(master['scene'],master['manifest'],gds,pdk_source=PDK,
        source_observation=ob,return_assessment=assessment,process_assessment=process)
    assert gds.read_bytes()==old and not list(gds.parent.glob('output_delay_shunt*.gds'))


def synthetic_native(generated,retained,opened):
    from metaclaw_solvers.rfic_array import extraction_database as database
    baseline=retained[2];ob=deepcopy(baseline);manifest=generated[int(opened)][1];r=manifest['output_delay_shunt_route']
    old={p['terminal_id']:p for p in baseline['phase']['observation']['terminal_observations']}
    left=old[TIDS[0]]['net_ids'][0];right=old[TIDS[1]]['net_ids'][0]
    ob['request_binding']['geometry_artifact_id']='synthetic_delay_open' if opened else 'synthetic_delay_joined'
    def merge(value):
        if isinstance(value,dict):
            for key,v in value.items():
                if key=='net_ids' and isinstance(v,list):value[key]=[left if n==right else n for n in v]
                elif key=='net_id' and v==right:value[key]=left
                else:merge(v)
        elif isinstance(value,list):
            for v in value:merge(v)
    if not opened:merge(ob)
    for s in r['installed']['polygons']:
        # Independent physical order: all first-piece vertices are below
        # the midpoint, all second-piece vertices above it for this source.
        net=right if opened and min(p[1] for p in s['outer_um'])>132.7 else left
        ob['native_regions'].append({'native_layer_symbol':'metal3_con','net_id':net,
            'polygons':[database.source_polygon_dbu(s['outer_um'],s['holes_um'],source_dbu_um=.005,native_dbu_um=.001)]})
    return ob,manifest,baseline


@pytest.mark.parametrize('opened',[False,True])
def test_scoped_native_oracle(generated,retained,opened):
    ob,manifest,baseline=synthetic_native(generated,retained,opened)
    result=subject.assess_output_delay_shunt(ob,manifest,baseline_observation=baseline)
    assert result['expected_topology_observed'] is True
    assert result['declared_drain_pair_same_saved_net'] is (not opened)
    assert result['physical_qualified'] is False and result['external_ground_connected'] is False


@pytest.mark.parametrize('mutation',['source_short','changed_device','lost_line_support','lost_wire_support'])
def test_scoped_native_oracle_rejects_extra_changes(generated,retained,mutation):
    ob,manifest,baseline=synthetic_native(generated,retained,False)
    rows={p['terminal_id']:p for p in ob['phase']['observation']['terminal_observations']}
    if mutation=='source_short':rows[CID+'.m_out_dly_ser.S']['net_ids']=rows[TIDS[0]]['net_ids']
    if mutation=='changed_device':ob['phase']['observation']['saved_inventory']['devices'][0]['parameters'][0]['value']+=.01
    if mutation=='lost_line_support':ob['native_regions']=[r for r in ob['native_regions'] if r['native_layer_symbol']!='topmetal2_con']
    if mutation=='lost_wire_support':ob['native_regions']=ob['native_regions'][:-1]
    assert subject.assess_output_delay_shunt(ob,manifest,baseline_observation=baseline)['expected_topology_observed'] is False
