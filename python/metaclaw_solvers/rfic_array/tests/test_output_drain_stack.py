"""Output-D stack/source controls; geometry oracles are not native qualification."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_solvers.rfic_array import physical_rf_access as subject,physical_design,process_routing,process_stack

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
CID='pc_ch_00'


@pytest.fixture(scope='module')
def retained():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Local source fixture unavailable')
    root=Path(pointer.read_text().strip());path=root/'phase-output-reference-shunt-readback-05/native-observation.json'
    if not path.is_file():pytest.skip('Accepted05 fixture unavailable')
    observed=json.loads(path.read_text());base=root/'phase-output-reference-shunt-candidate-05'
    geometry=json.loads((base/'process-geometry.json').read_text());geometry['components'][0]['translation_um']=[0.,0.]
    audit=json.loads((base/'routing-audit.json').read_text())['masters']['process_master_000']['report']
    shapes=list(physical_design.component_shapes(geometry,CID))
    rail=next(s for s in shapes if s.get('instance_id')==CID+'.m_out_ref_ser' and s['layer_id']=='gds:30:0'
        and s['id'].endswith('polygon:1/region:0'))
    return observed,audit,shapes,rail,subject.rules(PDK)


def test_actual_output_group_requires_full_rail_and_existing_route_support(retained):
    observed,audit,shapes,rail,rule=retained
    result=subject.validate_output_stack_source(audit,observed,shapes,rail,rule=rule,dbu=.005)
    assert result['terminal_ids']==[CID+'.m_out_ref_ser.D',CID+'.m_out_ref_sh.D']
    assert result['native_net_ids']==['saved.c0.n7']
    assert len(result['allowed_metal3_objects'])==3  # two D rails plus the actual single-segment05 wire


@pytest.mark.parametrize('change',['wrong_pin','unknown','extra_terminal','partial_native','forged_allowed_polygon'])
def test_lower_face_allowance_cannot_come_from_labels_or_incomplete_native_support(retained,change):
    observed,audit,shapes,rail,rule=deepcopy(retained)
    if change=='wrong_pin':rail=next(s for s in shapes if s.get('instance_id')==CID+'.m_out_ref_ser'
        and s['layer_id']=='gds:30:0' and s['id'].endswith('polygon:0/region:0'))
    if change=='unknown':next(r for r in observed['phase']['observation']['terminal_observations']
        if r['terminal_id']==CID+'.m_out_ref_ser.D')['status']='NO_STRICT_INTERIOR_NATIVE_SUPPORT'
    if change=='extra_terminal':observed['phase']['observation']['terminal_observations'].append(
        {'terminal_id':CID+'.foreign.D','status':'STRICT_INTERIOR_ONE_NATIVE_NET','net_ids':['saved.c0.n7']})
    if change=='partial_native':
        observed['native_regions']=[r for r in observed['native_regions'] if not(r['native_layer_symbol']=='metal3_con' and r['net_id']=='saved.c0.n7')]
    if change=='forged_allowed_polygon':
        extra=deepcopy(rail);extra['id']='forged';extra['outer_um']=[[x+100,y] for x,y in extra['outer_um']];shapes.append(extra)
        group=next(r['conductive_group_id'] for r in audit['terminal_contacts'] if r['id']==CID+'.m_out_ref_ser.D')
        next(r for r in audit['conductive_islands'] if r['conductive_group_id']==group)['source_shape_ids'].append('forged')
    with pytest.raises(ValueError):subject.validate_output_stack_source(audit,observed,shapes,rail,rule=rule,dbu=.005)


def stack_fixture():
    pya=pytest.importorskip('pya');rule=subject.rules(PDK);value=subject.proposal([224.865,23.48],rule)
    rail={'id':'d_rail','layer_id':rule['masks']['Metal3'],'outer_um':[[224.72,21.775],[225.01,21.775],[225.01,25.185],[224.72,25.185]],'holes_um':[]}
    route={'id':'d_route','layer_id':rule['masks']['Metal3'],'outer_um':[[224.765,23.38],[224.965,23.38],[224.965,42.02],[224.765,42.02]],'holes_um':[]}
    def region(s):return pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],.005))
    return rule,value,rail,route,region


def test_source_group_allowed_but_foreign_m3_contact_not_named_away():
    rule,value,rail,route,region=stack_fixture()
    rows=[(rail,region(rail)),(route,region(route))]
    assert subject.screen(value,source_metal3=region(rail),allowed_source_ids={'d_rail','d_route'},shape_regions=rows,
        rule=rule,dbu=.005,bounds=[218,18,228,46])==[]
    errors=subject.screen(value,source_metal3=region(rail),allowed_source_ids={'d_rail'},shape_regions=rows,
        rule=rule,dbu=.005,bounds=[218,18,228,46])
    assert 'STACK_FOREIGN_SOURCE_CONTACT' in {r['code'] for r in errors}


@pytest.mark.parametrize('mask',['Metal3_filler','Metal4','Metal4_filler','Metal5','Metal5_filler','TopMetal1',
    'TopMetal1_filler','TopMetal2','TopMetal2_filler','Via3','Via4','TopVia1','TopVia2','Vmim'])
def test_foreign_cut_or_upper_drawing_filler_blocks_output_stack(mask):
    rule,value,rail,route,region=stack_fixture();foreign=deepcopy(rail)
    foreign.update(id='foreign',layer_id=rule['masks'][mask],intended_net='REF_B')
    foreign['outer_um']=[[224.82,23.43],[224.91,23.43],[224.91,23.53],[224.82,23.53]]
    assert subject.screen(value,source_metal3=region(rail),allowed_source_ids={'d_rail','d_route'},
        shape_regions=[(rail,region(rail)),(route,region(route)),(foreign,region(foreign))],rule=rule,dbu=.005,bounds=[218,18,228,46])


def test_real_process_stack_missing_via4_disconnects_only_new_upper_landing():
    rule,value,rail,route,_=stack_fixture();stack=process_stack.manifest(PDK)
    shunt={'id':'shunt','layer_id':rule['masks']['Metal3'],'outer_um':[[224.72,41.775],[225.01,41.775],[225.01,42.065],[224.72,42.065]],'holes_um':[]}
    foreign={'id':'rf_out','layer_id':rule['masks']['Metal3'],'outer_um':[[222.27,21.255],[222.56,21.255],[222.56,25.705],[222.27,25.705]],'holes_um':[]}
    base=[rail,route,shunt,foreign]
    def pin(s,net):return {'id':s['id'],'physical_layer_id':'process:Metal3','polygon_um':s['outer_um'],'circuit_binding':{'net':net}}
    pins=[pin(rail,'REF_B'),pin(shunt,'REF_B'),pin(foreign,'RF_OUT')]
    upper={'id':'upper','physical_layer_id':'process:TopMetal2','polygon_um':value['polygons_um']['TopMetal2'],'circuit_binding':{'net':'REF_B'}}
    added=[{'id':name,'layer_id':rule['masks'][name],'outer_um':p,'holes_um':[]} for name,p in value['polygons_um'].items()]
    def audit(s,p):return process_routing.audit_geometry(stack,s,p,geometry_precision_m=5e-9)
    before=audit(base,pins);positive=audit(base+added,pins+[upper]);negative=audit(base+[s for s in added if s['id']!='Via4'],pins+[upper])
    subject._same_partition(before,positive);subject._same_partition(before,negative)
    def connected(record):
        rows={r['id']:r for r in record['terminal_contacts']}
        assert rows['d_rail']['conductive_group_id']==rows['shunt']['conductive_group_id']
        assert rows['rf_out']['conductive_group_id']!=rows['d_rail']['conductive_group_id']
        return rows['upper']['conductive_group_id']==rows['d_rail']['conductive_group_id']
    assert connected(positive) and not connected(negative)
    assert len(positive['via_continuity'])==4 and len(negative['via_continuity'])==3
    assert all(v['conductive_union_admitted'] for v in positive['via_continuity'])


@pytest.mark.parametrize('omitted,foreign_upper,foreign_merge',[(False,False,False),(True,False,False),(True,True,False),(False,False,True)])
def test_readback_comparison_preserves_all_old_groups_and_rejects_control_on_foreign_net(retained,omitted,foreign_upper,foreign_merge):
    """Synthetic observation variations test admission logic, not actual native execution."""
    from metaclaw_solvers.rfic_array import extraction_database as database
    before,_,_,rail,rule=retained;after=deepcopy(before)
    root=Path((ROOT/'tmp/rfic-codesign08/current-root.txt').read_text().strip())
    master=json.loads((root/'phase-output-reference-shunt-candidate-05/process-geometry.json').read_text())['masters']['process_master_000']
    manifest=deepcopy(master['manifest']);scene=deepcopy(master['scene'])
    value=subject.proposal([224.865,23.48],rule);name='output_drain_topmetal_access_'+('missing_via4' if omitted else 'complete')
    record={'generator_version':subject.OUTPUT_STACK_VERSION,'source_terminal_id':CID+'.m_out_ref_ser.D','intended_net':'REF_B',
        'status':'generated_output_drain_missing_via4_control' if omitted else 'generated_output_drain_topmetal_stack',
        'diagnostic_omitted_cut':'Via4' if omitted else None,'source_observation_binding':deepcopy(before['request_binding']),
        'rules':rule,'proposal':value,'source_rail':rail,'upper_terminal':{'polygon_um':value['polygons_um']['TopMetal2']}}
    manifest['output_drain_topmetal_access']=record
    for layer,points in value['polygons_um'].items():
        if omitted and layer=='Via4':continue
        scene['flattened_shapes'].append({'id':'synthetic.'+layer,'layer_id':rule['masks'][layer],
            'cell_path':'array_binary_phase_process/reference:100[0]:'+name,'outer_um':points,'holes_um':[],
            'ownership':'passive_em_pending'})
    after['request_binding']['geometry_artifact_id']='synthetic_comparison_only'
    upper_net='saved.c0.n5' if foreign_upper else 'synthetic.floating' if omitted else 'saved.c0.n7'
    after['native_regions'].append({'native_layer_symbol':'topmetal2_con','net_id':upper_net,
        'polygons':[database.source_polygon_dbu(value['polygons_um']['TopMetal2'],[],source_dbu_um=.005,native_dbu_um=.001)]})
    if foreign_merge:next(r for r in after['phase']['observation']['terminal_observations']
        if r['terminal_id']==CID+'.m_out_ref_ser.S')['net_ids']=['saved.c0.n7']
    result=subject.assess_output_drain_stack(after,manifest,scene,baseline_observation=before,pdk_source=PDK)
    assert result['expected_topology_observed'] is (not foreign_upper and not foreign_merge)
    assert result['physical_qualified'] is False and result['body_access_verified'] is False
    assert result['prior_input_access_preserved'] is True and result['prior_local_return_preserved'] is True
