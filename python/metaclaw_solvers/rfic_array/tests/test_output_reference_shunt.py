"""Output D/D semantics and independent source-owned Metal3 route negatives."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_solvers.rfic_array import physical_rf_access as subject,process_repair,process_routing

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
CID='pc_ch_00'
TIDS=[CID+'.m_out_ref_ser.D',CID+'.m_out_ref_sh.D']


def contacts():
    electrical={t:{'net':'REF_B','contact_status':'resolved'} for t in TIDS}
    native={t:{'status':'STRICT_INTERIOR_ONE_NATIVE_NET','net_ids':['native.'+str(i)]} for i,t in enumerate(TIDS)}
    return electrical,native


def test_output_recipe_requires_two_drains_not_copied_input_source():
    electrical,native=contacts()
    assert subject.output_reference_endpoints(CID,electrical,native)==TIDS


@pytest.mark.parametrize('change',['rf_out','ground','unknown','joined','extra_member','source_instead'])
def test_wrong_intent_or_native_endpoint_rejects(change):
    electrical,native=contacts()
    if change=='rf_out':electrical[TIDS[0]]['net']='RF_OUT'
    if change=='ground':electrical[TIDS[1]]['net']='0'
    if change=='unknown':native[TIDS[1]]['status']='NO_STRICT_INTERIOR_NATIVE_SUPPORT'
    if change=='joined':native[TIDS[1]]['net_ids']=native[TIDS[0]]['net_ids']
    if change=='extra_member':native[CID+'.foreign.D']=deepcopy(native[TIDS[0]])
    if change=='source_instead':electrical[TIDS[0][:-1]+'S']=electrical.pop(TIDS[0])
    with pytest.raises((ValueError,KeyError)):subject.output_reference_endpoints(CID,electrical,native)


def fixture():
    pya=pytest.importorskip('pya');rule=process_repair.gate_metal3_rules(PDK)
    def row(name,mask,box):
        x0,y0,x1,y1=box;p=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]
        return {'id':name,'layer_id':rule['source_masks'][mask]},pya.Region(process_routing._polygon(p,[],.005))
    rows=[row('series_D','metal3_drw',[224.72,21.775,225.01,25.185]),
          row('shunt_D','metal3_drw',[224.72,41.775,225.01,42.065]),
          row('foreign_RF_OUT_S','metal3_drw',[222.27,21.255,222.56,25.705]),
          row('foreign_GND_S','metal3_drw',[222.27,41.255,222.56,42.585])]
    return rows,rule,row


def test_actual_endpoint_dimensions_allow_finite_metal3_path_without_source_join():
    rows,rule,_=fixture()
    plan=subject.plan_reference_shunt(rows,endpoint_ids=['series_D','shunt_D'],rule=rule,dbu=.005,bounds=[218,18,228,46])
    assert plan['status']=='proposed' and not plan['screen_diagnostics'] and plan['new_via_count']==0
    assert plan['centerline_um'][0]==pytest.approx([224.865,23.48])
    assert plan['centerline_um'][-1]==pytest.approx([224.865,41.92])


@pytest.mark.parametrize('mask',['metal3_drw','metal3_filler','via2_drw','via3_drw'])
def test_foreign_metal_or_cut_is_not_waived_by_same_ref_b_name(mask):
    rows,rule,row=fixture();foreign=row('foreign',mask,[218,30,228,31]);foreign[0]['intended_net']='REF_B';rows.append(foreign)
    plan=subject.plan_reference_shunt(rows,endpoint_ids=['series_D','shunt_D'],rule=rule,dbu=.005,bounds=[218,18,228,46])
    assert plan['status']=='blocked'


def test_retained_return04_exact_output_pin_role_and_native_distinctness():
    pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Retained local source unavailable')
    base=Path(pointer.read_text().strip())
    path=base/'phase-local-return-readback-04/positive-native-observation.json'
    if not path.is_file():pytest.skip('Retained positive04 unavailable')
    observed=json.loads(path.read_text())
    audit=json.loads((base/'phase-local-return-candidate-04/routing-audit.json').read_text())
    report=audit['masters']['process_master_000']['report']
    electrical={t['id']:t for t in report['terminal_contacts']}
    native={t['terminal_id']:t for t in observed['phase']['observation']['terminal_observations']}
    assert subject.output_reference_endpoints(CID,electrical,native)==TIDS
    assert native[TIDS[0]]['net_ids']==['saved.c0.n7'] and native[TIDS[1]]['net_ids']==['saved.c0.n17']
    assert electrical[CID+'.m_out_ref_ser.S']['net']=='RF_OUT'
    assert electrical[CID+'.m_out_ref_sh.S']['net']=='0'


def test_partition_oracle_permits_only_output_drains_and_rejects_source_short():
    def audit(groups):
        return {'terminal_contacts':[{'id':t,'conductive_group_id':g,'contact_status':'resolved'} for t,g in groups.items()],
                'unexpected_multinet_groups':[]}
    before=audit({TIDS[0]:'a',TIDS[1]:'b',CID+'.m_out_ref_ser.S':'c',CID+'.m_out_ref_sh.S':'d'})
    after=audit({TIDS[0]:'joined',TIDS[1]:'joined',CID+'.m_out_ref_ser.S':'out',CID+'.m_out_ref_sh.S':'ground'})
    process_repair.validate_gate_route_partition(before,after,TIDS)
    after['terminal_contacts'][2]['conductive_group_id']='joined'
    with pytest.raises(ValueError):process_repair.validate_gate_route_partition(before,after,TIDS)


@pytest.mark.parametrize('foreign_merge',[False,True])
def test_observation_comparison_allows_only_declared_output_merge(foreign_merge):
    """Synthetic net relabeling of retained records tests the oracle, not native evidence."""
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Local source unavailable')
    root=Path(pointer.read_text().strip());path=root/'phase-local-return-readback-04/positive-native-observation.json'
    if not path.is_file():pytest.skip('Local positive04 unavailable')
    before=json.loads(path.read_text());after=deepcopy(before)
    master=json.loads((root/'phase-local-return-candidate-04/process-geometry.json').read_text())['masters']['process_master_000']
    manifest=deepcopy(master['manifest'])
    shapes=[next(s for s in master['scene']['flattened_shapes'] if s.get('instance_id')==CID+'.'+device
        and s['layer_id']=='gds:30:0' and s['id'].endswith('polygon:1/region:0')) for device in ('m_out_ref_ser','m_out_ref_sh')]
    manifest['output_reference_shunt_route']={'status':'generated_output_reference_shunt_access',
        'generator_version':subject.OUTPUT_SHUNT_VERSION,'terminal_ids':TIDS,'source_shapes':shapes,
        'source_observation_binding':deepcopy(before['request_binding']),'rules':{'grid_um':.005}}
    after['request_binding']['geometry_artifact_id']='synthetic_comparison_only'
    for row in after['phase']['observation']['terminal_observations']:
        if row['net_ids']==['saved.c0.n17'] or foreign_merge and row['terminal_id']==CID+'.m_out_ref_ser.S':
            row['net_ids']=['saved.c0.n7']
    for row in after['native_regions']:
        if row['net_id']=='saved.c0.n17':row['net_id']='saved.c0.n7'
    result=subject.assess_output_reference_shunt(after,manifest,baseline_observation=before)
    assert result['observed_connection_and_prior_relations'] is (not foreign_merge)
    assert result['prior_local_return_preserved'] is True
    assert result['physical_qualified'] is False and result['external_ground_connected'] is False
