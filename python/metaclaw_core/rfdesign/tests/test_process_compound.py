"""Synthetic parent-frame tests; no process/native source is implied."""
from copy import deepcopy
import json
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import process_geometry as geometry


def return_intent():
    return dict(kind='private_common_return',
        source_ports=['RF_IN','RF_OUT','CTRL_SEL','CTRL_SEL_N','VDD_DRIVER','VSS_DRIVER','GND','SUBSTRATE'],
        parent_ports=['RF_IN','RF_OUT','CTRL_SEL','CTRL_SEL_N','VDD_DRIVER','GND','SUBSTRATE'],
        port_mapping={'VSS_DRIVER':'GND','GND':'GND','SUBSTRATE':'SUBSTRATE'},
        original_circuit_member='source-intended-parent.cir',current_circuit_member='intended-parent.cir',
        original_bytes_retained=True,phase_substrate_separate=True,external_ground_connected=False,
        body_access_verified=False,physical_qualified=False)


def test_common_return_intent_reuses_binding_without_relabelling_child_pins():
    project,projection=supplied_compound(routes=True);before=deepcopy(projection['instances'])
    compound=projection['compound']
    compound['source_parent'].update(schema='metahz.rfic-driver-common-return/1',version='ihp-driver-vss-phase-gnd-metal1-20261005-v1')
    compound['circuit_change']=return_intent()
    # The inspection transaction advanced project history; the source masks
    # still belong to their recorded original revision.
    source=rfdesign.delivery.source_at_revision(project,projection['source_revision_id'])
    binding=geometry.make_binding(source,projection['artifact_id'],['ch_00'],compound=compound)
    geometry.validate_projection(projection,binding=binding)
    assert projection['instances']==before and projection['physical_qualified'] is False
    wrong=geometry.make_binding(project,projection['artifact_id'],['ch_00'],compound=compound)
    with pytest.raises(ValueError,match='artifact identity differs'):
        geometry.validate_projection(projection,binding=wrong)


@pytest.mark.parametrize('mutation',['missing','substrate','old_port','source_order','external_ground','body','qualified','retained_int','extra','foreign_producer'])
def test_common_return_closed_source_intent_cannot_promote_or_hide_topology(mutation):
    _,projection=supplied_compound(routes=True);compound=projection['compound']
    compound['source_parent'].update(schema='metahz.rfic-driver-common-return/1',version='ihp-driver-vss-phase-gnd-metal1-20261005-v1')
    compound['circuit_change']=change=return_intent()
    if mutation=='missing':del compound['circuit_change']
    if mutation=='substrate':change['port_mapping']['SUBSTRATE']='GND'
    if mutation=='old_port':change['parent_ports'].insert(-2,'VSS_DRIVER')
    if mutation=='source_order':change['source_ports'].reverse()
    if mutation=='external_ground':change['external_ground_connected']=True
    if mutation=='body':change['body_access_verified']=True
    if mutation=='qualified':change['physical_qualified']=True
    if mutation=='retained_int':change['original_bytes_retained']=1
    if mutation=='extra':change['native_authenticated']=True
    if mutation=='foreign_producer':compound['source_parent'].update(schema='metahz.rfic-driver-output-access/1',version='ihp-driver-output-via1-20261004-v1')
    with pytest.raises(ValueError):geometry.validate_compound(compound,projection['artifact_id'])


def supplied_compound(*, routes=False):
    project=rfdesign.create_project();artifact='synthetic_parent_with_routes' if routes else 'synthetic_parent_unrouted'
    members=[dict(component_id='pc_ch_00',source_translation_dbu=[100000,200000]),
             dict(component_id='control_driver_ch_00',source_translation_dbu=[115000,205000])]
    if routes:members.append(dict(component_id='ch_00.interconnect',source_translation_dbu=[100000,200000]))
    compound=dict(owner_component_id='ch_00',coordinate_frame='CHANNEL_BLOCK_LOCAL_M',parent_transform=None,canonical_project_adopted=False,
        fit_source=dict(component_id='pc_ch_00',reservation_bounds_um=[0,0,30,30]),
        source_parent=dict(schema='metahz.rfic-driver-output-access/1' if routes else 'metahz.rfic-private-phase-driver-parent/1',
            version='ihp-driver-output-via1-20261004-v1' if routes else 'phase-driver-unrouted-parent-20261004-v1',
            artifact_id=artifact,top_cell='SYNTHETIC_PARENT',dbu_um=.001,display_origin_dbu=[100000,200000]),occurrences=members)
    masters={};instances=[]
    for member in members:
        cid=member['component_id'];shift=[(n-compound['source_parent']['display_origin_dbu'][j])*.001*1e-6 for j,n in enumerate(member['source_translation_dbu'])]+[0.]
        polygon=dict(id=cid+'.mask',source_shape_id=cid+'.mask',layer_id='mask:8:0',
            outer_m=[[0.,0.],[10e-6,0.],[10e-6,10e-6],[0.,10e-6]],holes_m=[[[2e-6,2e-6],[3e-6,2e-6],[3e-6,3e-6],[2e-6,3e-6]]],
            z_min_m=None,thickness_m=None,source_cell_path='SYNTHETIC/'+cid,source_instance_id=None,
            external_em_included=False,render_scope='top_view_only')
        masters[cid]=dict(id=cid,source_component_id=cid,polygons=[],mask_polygons_2d=[polygon])
        terminal=dict(id=cid+'.finite_pin',component_id=cid,terminal='A',layer='Metal1',position_m=shift[:2],
            polygon_um=[[shift[0]*1e6+x,shift[1]*1e6+y] for x,y in ((0,0),(1,0),(1,1),(0,1))],
            circuit_binding=dict(device=cid,pin='A',net='SYNTHETIC_UNROUTED',physical_net_verified=False),external_routing='unresolved')
        instances.append(dict(component_id=cid,channel_id='ch_00',body_id=None,master_id=cid,translation_m=shift,
            rotation_rad=0,scale=1,replaces_shape_id=None,fits_reserved_footprint=True,terminals=[terminal],source_ports=[]))
    projection=dict(schema='metahz.rfic-array-process-projection/1',artifact_id=artifact,source_revision_id=project['revision']['design_revision_id'],
        architecture=project['architecture'],technology_ref='ihp_sg13g2_open_preview',units='m',
        source_layers=[dict(id='mask:8:0',name='Synthetic source Metal1 mask',role='source_mask_2d',material=None,color='#b49248',z_min_m=None,thickness_m=None)],
        masters=masters,instances=instances,source_z_reference='source_xy_only',z_translation_m=0.,z_alignment_scope='no shared stack admission',
        fit_passed=True,fit_issues=[],omitted_unknown_elevation_shapes=[],physical_qualified=False,fabrication_ready=False,solver_admission='blocked',
        connectivity='Synthetic unrouted fixture; no native evidence',source_input=geometry.source_input(project),compound=compound)
    binding=geometry.make_binding(project,artifact,['ch_00'],compound=compound)
    committed=rfdesign.apply_transaction(project,dict(expected_revision_id=project['revision']['design_revision_id'],idempotency_key='synthetic-parent-inspection',
        operations=[dict(op='bind_process_geometry',binding=binding)]))
    assert committed['status']=='applied'
    return committed['project'],projection


@pytest.mark.parametrize('routes',[False,True])
def test_parent_reuses_existing_bundle_without_canonical_driver_or_die_adoption(routes):
    project,projection=supplied_compound(routes=routes)
    bundle=rfdesign.export_bundle(project,process_geometry_artifacts={projection['artifact_id']:projection})
    opened=rfdesign.reopen_bundle(json.dumps(bundle))
    assert not [i for i in opened['issues'] if i['severity']=='error']
    assert opened['process_geometry_artifacts'][projection['artifact_id']]==projection
    canonical=rfdesign.generate_physical(project)
    channel=next(c for c in canonical['components'] if c['id']=='ch_00')
    assert channel['child_instance_ids']==['ant_ch_00','feed_ch_00','pa_ch_00','pc_ch_00']
    assert project['process_geometry_binding']['compound']['parent_transform'] is None


@pytest.mark.parametrize('mutation',[
    lambda p:p['compound'].update(parent_transform=[0,0,0]),
    lambda p:p['compound'].update(canonical_project_adopted=True),
    lambda p:p['compound']['source_parent'].update(version='unreviewed'),
    lambda p:p['compound']['source_parent'].update(display_origin_dbu=[0,0]),
    lambda p:p['instances'][1].update(component_id='control_driver_ch_01'),
    lambda p:p['instances'][1].update(translation_m=[0,0,0]),
    lambda p:p['instances'][1].update(body_id='die'),
    lambda p:p['instances'][0].update(replaces_shape_id='shape.pc_ch_00.footprint'),
    lambda p:p['masters']['pc_ch_00']['mask_polygons_2d'][0]['outer_m'][0].__setitem__(0,1.),
    lambda p:p['masters']['pc_ch_00'].update(mask_polygons_2d=[]),
    lambda p:p['masters']['pc_ch_00']['mask_polygons_2d'][0]['holes_m'][0][0].__setitem__(0,1.),
    lambda p:p['instances'][0]['terminals'][0].update(position_m=[1.,1.]),
    lambda p:p['instances'][0]['terminals'][0].update(is_wave_port=True),
    lambda p:p['instances'][0]['terminals'][0]['circuit_binding'].update(physical_net_verified=True),
    lambda p:p['masters'].update(unused=deepcopy(p['masters']['pc_ch_00'])),
    lambda p:p.update(compound=None),
])
def test_compound_mutations_fail_closed(mutation):
    project,p=supplied_compound();mutation(p)
    with pytest.raises(ValueError):geometry.validate_projection(p,binding=project['process_geometry_binding'])


def test_ordinary_binding_cannot_claim_a_driver_or_channel_owner():
    project=rfdesign.create_project()
    for cid in ('ch_00','control_driver_ch_00'):
        with pytest.raises(ValueError):geometry.make_binding(project,'synthetic',[cid])


def supplied_history():
    """Two independently recorded synthetic views; no native evidence or files."""
    project,old=supplied_compound()
    _,new=supplied_compound(routes=True)
    new['source_revision_id']=project['revision']['design_revision_id']
    binding=geometry.make_binding(project,new['artifact_id'],['ch_00'],compound=new['compound'])
    outcome=rfdesign.apply_transaction(project,dict(expected_revision_id=project['revision']['design_revision_id'],
        idempotency_key='synthetic-parent-access-inspection',operations=[dict(op='bind_process_geometry',binding=binding)]))
    assert outcome['status']=='applied'
    return rfdesign.export_bundle(outcome['project'],process_geometry_artifacts={old['artifact_id']:old,new['artifact_id']:new})
