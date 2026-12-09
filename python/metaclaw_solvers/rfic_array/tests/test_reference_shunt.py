"""Actual source consumer regressions and independent shunt-route obstacles."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_solvers.rfic_array import physical_rf_access as subject,process_repair,process_routing

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


@pytest.fixture(scope='module')
def retained():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Retained local engineering source fixture unavailable')
    path=Path(pointer.read_text().strip())/'phase-reference-input-candidate-02/process-geometry.json'
    if not path.is_file():pytest.skip('Retained reference access candidate02 unavailable')
    value=json.loads(path.read_text());component=value['components'][0]
    assert component['component_id']=='pc_ch_00'
    component.update(translation_um=[0.,0.],rotation_deg=0,scale=1)
    assert value['masters'][component['master_id']]['manifest']['reference_input_route']['generator_version']==subject.REFERENCE_VERSION
    return value


def test_actual_reference_source_is_classified_but_raw_finding_and_rf_boundaries_remain(retained):
    record=process_routing.audit_component(retained,'pc_ch_00')
    assert len(record['raw_unexpected_multinet_groups'])==1 and record['unexpected_multinet_groups']==[]
    assert record['distributed_access_validation'][0]['status']=='geometrically_classified'
    relation=record['distributed_access_validation'][0]['relation']
    assert set(relation['terminal_ids'])=={'pc_ch_00.m_in_ref_ser.S','pc_ch_00.tl_ref.signal_a','pc_ch_00.tl_ref.signal_b'}
    assert relation['rf_node_merge'] is False and relation['native_evidence_admitted'] is False
    assert record['admission']=='blocked' and record['lowering']['solver_dispatch_permitted'] is False


@pytest.mark.parametrize('mutation',['missing','unknown','extra_route','plane','line','foreign_pin','missing_cut'])
def test_actual_mutated_reference_access_cannot_grant_a_generic_exception(retained,mutation):
    value=deepcopy(retained);master=next(iter(value['masters'].values()));manifest=master['manifest'];scene=master['scene']
    if mutation=='missing':manifest.pop('reference_input_route')
    elif mutation=='unknown':manifest['reference_input_route']['generator_version']='unknown'
    elif mutation=='extra_route':
        extra=deepcopy(next(s for s in scene['flattened_shapes'] if s['cell_path'].endswith(':reference_input_tm2_access_v2')))
        extra['id']+='injected';extra['outer_um']=[[x+40,y] for x,y in extra['outer_um']];scene['flattened_shapes'].append(extra)
    elif mutation=='plane':next(p for p in manifest['ports'] if p['id']=='pc_ch_00.tl_ref.a')['reference_plane']['origin_m'][0]=1e-6
    elif mutation=='line':
        line=next(s for s in scene['flattened_shapes'] if s['id']=='array_binary_phase_process/path:0/polygon:0/region:0')
        line['outer_um']=[[x if x==0 else x-1,y] for x,y in line['outer_um']]
    elif mutation=='foreign_pin':
        extra=deepcopy(next(p for p in manifest['terminals'] if p['id']=='pc_ch_00.m_in_ref_ser.S'))
        extra['id']='pc_ch_00.foreign_source.S';manifest['terminals'].append(extra)
    elif mutation=='missing_cut':
        scene['flattened_shapes']=[s for s in scene['flattened_shapes'] if not
            (s['layer_id']=='gds:66:0' and s['cell_path'].endswith(':source_topmetal_access_complete'))]
    record=process_routing.audit_component(value,'pc_ch_00')
    assert not any(r['status']=='geometrically_classified' for r in record['distributed_access_validation'])
    if mutation!='missing':assert 'DISTRIBUTED_ACCESS_GEOMETRY_INVALID' in {b['code'] for b in record['blockers']}
    if mutation=='line':
        # Shortening x=200 to199 leaves the declared output plane at x=200
        # physically disconnected. REF_B therefore leaves this observed
        # island; absence of a multinet join is expected, not acceptance.
        output=next(p for p in record['terminal_contacts'] if p['id']=='pc_ch_00.tl_ref.signal_b')
        assert output['contact_status']=='missing_or_ambiguous' and output.get('conductive_group_id') is None
        assert any(b['code']=='TERMINAL_CONTACT_UNRESOLVED' and output['id'] in b['object_ids'] for b in record['blockers'])
        assert any(b['code']=='PHYSICAL_NET_OPEN' and output['id'] in b['object_ids'] for b in record['blockers'])
        assert record['unexpected_multinet_groups']==[]
    elif mutation!='missing_cut':assert record['unexpected_multinet_groups']
    assert record['admission']=='blocked' and record['lowering']['solver_dispatch_permitted'] is False


def shunt_fixture():
    pya=pytest.importorskip('pya');rule=process_repair.gate_metal3_rules(PDK);dbu=.005
    def r(points):return pya.Region(process_routing._polygon(points,[],dbu))
    def row(name,mask,box):
        x0,y0,x1,y1=box
        return ({'id':name,'layer_id':mask},r([[x0,y0],[x1,y0],[x1,y1],[x0,y1]]))
    mask=rule['source_masks']['metal3_drw']
    rows=[row('series_s',mask,[-32.73,21.255,-32.44,25.705]),
          row('shunt_d',mask,[-30.28,41.775,-29.99,42.065]),
          row('series_d_foreign',mask,[-30.28,21.775,-29.99,25.185]),
          row('shunt_s_foreign',mask,[-32.73,41.255,-32.44,42.585])]
    return rows,rule,dbu,row


def test_source_supported_metal3_path_avoids_foreign_drain_and_hard_return():
    rows,rule,dbu,_=shunt_fixture()
    plan=subject.plan_reference_shunt(rows,endpoint_ids=['series_s','shunt_d'],rule=rule,dbu=dbu,bounds=[-35.,-12.,228.,737.])
    assert plan['status']=='proposed' and plan['new_via_count']==0 and not plan['screen_diagnostics']
    assert plan['centerline_um'][0]==[-32.585,23.48]
    assert plan['centerline_um'][-1]==[-30.135,41.92]
    assert plan['width_um']==.2


@pytest.mark.parametrize('mask',['metal3_drw','metal3_filler','via2_drw','via3_drw'])
def test_foreign_actual_conductor_or_cut_barrier_blocks_shunt_access(mask):
    rows,rule,dbu,row=shunt_fixture()
    # Full-width barrier between actual endpoints, so no graph-order luck.
    rows.append(row('foreign_barrier',rule['source_masks'][mask],[-35.,30.,228.,31.]))
    plan=subject.plan_reference_shunt(rows,endpoint_ids=['series_s','shunt_d'],rule=rule,dbu=dbu,bounds=[-35.,-12.,228.,737.])
    assert plan['status']=='blocked'


def test_wrong_drain_source_binding_rejected_by_current_source_validator(retained):
    scene=deepcopy(next(iter(retained['masters'].values()))['scene'])
    manifest=deepcopy(next(iter(retained['masters'].values()))['manifest'])
    manifest['reference_shunt_route']={'status':'generated_reference_shunt_access','generator_version':subject.SHUNT_VERSION,
        'terminal_ids':['pc_ch_00.m_in_ref_ser.S','pc_ch_00.m_in_ref_sh.S']}
    with pytest.raises(ValueError,match='drain recipe'):
        subject.validate_shunt_source_geometry(scene,manifest,{},component_id='pc_ch_00')


def observation_fixture():
    cid='pc_ch_00';tids=[cid+'.m_in_ref_ser.S',cid+'.m_in_ref_sh.D'];names=tids+['ground','gate']
    def observations(nets):return [{'terminal_id':name,'status':'STRICT_INTERIOR_ONE_NATIVE_NET','net_ids':[net]} for name,net in zip(names,nets)]
    binding={'component_id':cid,'source_revision_id':'rev_0008','geometry_artifact_id':'before'}
    before={'request_binding':binding,'phase':{'observation':{'terminal_observations':observations(['a','b','c','d'])}}}
    polygons=[[[0,0],[1,0],[1,1],[0,1]],[[0,2],[1,2],[1,3],[0,3]]]
    contact=[[2,0],[3,0],[3,1],[2,1]]
    record={'status':'generated_reference_shunt_access','generator_version':subject.SHUNT_VERSION,
        'terminal_ids':tids,'source_observation_binding':binding,'rules':{'grid_um':.005},
        'source_shapes':[{'outer_um':p,'holes_um':[]} for p in polygons]}
    manifest={'component_id':cid,'reference_shunt_route':record,
        'reference_input_route':{'endpoint':{'contact_polygon_um':contact}}}
    assessment={k:True for k in ('parallel_finger_grouping_verified','gate_resistor_anchor_connections_verified',
        'gate_escape_anchor_connections_verified','body_escape_guard_connections_verified')}
    def raw(p):return {'outer_dbu':[[round(x/.005),round(y/.005)] for x,y in p],'holes_dbu':[]}
    after={'request_binding':{**binding,'geometry_artifact_id':'after','dbu_um':.005},
        'source_to_landing_relation':'SAME_SAVED_NATIVE_NET',
        'native_regions':[{'native_layer_symbol':'metal3_con','net_id':'x','polygons':[raw(p) for p in polygons]},
                          {'native_layer_symbol':'topmetal2_con','net_id':'x','polygons':[raw(contact)]}],
        'phase':{'assessment':assessment,'observation':{'terminal_observations':observations(['x','x','y','z']),
            'saved_inventory':{'devices':[{} for _ in range(48)]}}}}
    return before,after,manifest


def test_saved_observation_admits_only_declared_two_group_merge():
    pytest.importorskip('pya');before,after,manifest=observation_fixture()
    result=subject.assess_reference_shunt(after,manifest,baseline_observation=before)
    assert result['observed_connection_and_prior_relations'] is True
    assert result['physical_qualified'] is False and result['hard_ground_return_verified'] is False


@pytest.mark.parametrize('mutation',['ground_short','unjoined','partial_support','finger_failure','wrong_revision'])
def test_saved_observation_rejects_foreign_short_missing_contact_or_stale_revision(mutation):
    pytest.importorskip('pya');before,after,manifest=observation_fixture()
    if mutation=='ground_short':after['phase']['observation']['terminal_observations'][2]['net_ids']=['x']
    elif mutation=='unjoined':after['phase']['observation']['terminal_observations'][1]['net_ids']=['b']
    elif mutation=='partial_support':after['native_regions'][0]['polygons'][1]['holes_dbu']=[[[20,420],[180,420],[180,580],[20,580]]]
    elif mutation=='finger_failure':after['phase']['assessment']['parallel_finger_grouping_verified']=False
    elif mutation=='wrong_revision':
        after['request_binding']['source_revision_id']='rev_0009'
        with pytest.raises(ValueError):subject.assess_reference_shunt(after,manifest,baseline_observation=before)
        return
    assert subject.assess_reference_shunt(after,manifest,baseline_observation=before)['observed_connection_and_prior_relations'] is False
