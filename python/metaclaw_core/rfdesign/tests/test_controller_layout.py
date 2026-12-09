"""Portable synthetic controller snapshots, never native evidence or authority."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import controller_layout as subject, process_geometry
from metaclaw_core.rfdesign.records import has_errors


def supplied():
    project=rfdesign.create_project()
    pins={name:dict(direction=direction,use=use,rectangles=[dict(layer='Metal1',bounds_um=[0,.1,.1,.2])])
        for name,direction,use in [('A','INPUT','SIGNAL'),('X','OUTPUT','SIGNAL'),('VDD','INOUT','POWER'),('VSS','INOUT','GROUND')]}
    row=dict(instance_id='control_cell_00000',canonical_instance_id='digital_control/control_cell_00000',
        source_cell_id='synthetic_source',master_id='synthetic_buf',origin_um=[0,0],orientation='N',
        connections=dict(A='n1',X='n2',VDD='VDD',VSS='VSS'))
    ports=[dict(port_id=name,net_id=net,direction=direction,physical_terminal=None,status='pad_or_rf_driver_binding_required')
        for name,net,direction in [('input','n1','input'),('output','n2','output')]]
    nets={net:[dict(instance_id=row['instance_id'],pin=pin,direction=pins[pin]['direction'])] for pin,net in row['connections'].items()}
    for port in ports:nets[port['net_id']].append(dict(top_port=port['port_id'],direction=port['direction']))
    value=dict(schema=subject.SCHEMA,artifact_id='synthetic_controller',source_binding=dict(project_id=project['project_id'],
        design_id=project['design_id'],design_revision_id=project['revision']['design_revision_id'],architecture=project['architecture'],
        component_id='digital_control',parent_component_id='tx',body_id='die'),source_input=process_geometry.source_input(project),
        coordinate_frame='CONTROLLER_BLOCK_LOCAL_UM',units='um',dbu_um=.001,site=dict(width_um=.48,height_um=3.78),
        bounds_um=[0,0,.48,3.78],parent_placement=None,canonical_project_adopted=False,physical_qualified=False,
        fabrication_ready=False,solver_admission='blocked',masters={'synthetic_buf':dict(id='synthetic_buf',width_um=.48,
        height_um=3.78,pins=pins,spice_terminal_order=['X','A','VDD','VSS'],
        spice_subcircuit='.subckt synthetic_buf X A VDD VSS\n* Synthetic, no actual model\n.ends',
        polygons=[dict(id='synthetic_buf/mask/0',layer=8,datatype=0,hull_dbu=[[0,0],[480,0],[480,3780],[0,3780]],holes_dbu=[])],
        texts=[dict(layer=8,datatype=25,text='A',point_dbu=[20,100])])},instances=[row],ports=ports,nets=nets,
        cell_count=1,master_count=1,provenance=dict(source_record_ref='absent/physical.json',source_record_bytes=100,
        source_gds_ref='absent/control.gds',source_gds_bytes=100,execution_ids=['synthetic_'+str(i) for i in range(14)],
        verification='author_time_source_and_geometry_checked',raw_members='reference_only',offline_native_authentication=False),
        limitations=['Synthetic test snapshot; no physical qualification'])
    return project,value


def test_offline_reopen_preserves_all_cells_without_reading_raw_or_running_native(monkeypatch):
    project,value=supplied()
    bundle=rfdesign.export_bundle(project,controller_layout_artifacts={value['artifact_id']:value})
    def forbidden(*a,**k):raise AssertionError('Offline must not read raw files')
    monkeypatch.setattr(Path,'open',forbidden)
    opened=rfdesign.reopen_bundle(bundle)
    assert not has_errors(opened['issues']) and opened['controller_layout_artifacts'][value['artifact_id']]==value
    assert opened['verification']['solver_executed'] is False
    assert opened['physical_model']==rfdesign.generate_physical(project)


def test_historical_source_is_replayed_not_relabelled_or_adopted():
    source,value=supplied()
    changed=rfdesign.apply_transaction(source,{'expected_revision_id':source['revision']['design_revision_id'],
        'idempotency_key':'changed','operations':[{'op':'set_parameter','scope':'instance','entity_id':'pa_ch_00',
        'parameter':'footprint_width','value':{'value':.00031,'unit':'m'}}]})
    assert changed['status']=='applied'
    project=changed['project']
    bundle=rfdesign.export_bundle(project,controller_layout_artifacts={value['artifact_id']:value})
    assert not has_errors(rfdesign.reopen_bundle(bundle)['issues'])
    assert value['source_input']!=process_geometry.source_input(project)
    value['source_binding']['design_revision_id']=project['revision']['design_revision_id']
    with pytest.raises(ValueError):subject.validate_projection(value,project=project)


@pytest.mark.parametrize('mutation',[
    lambda v:v.update(physical_qualified=True),lambda v:v.update(canonical_project_adopted=True),
    lambda v:v.update(parent_placement={'x':0}),lambda v:v.update(coordinate_frame='DIE'),
    lambda v:v.update(cell_count=True),lambda v:v.update(master_count=2),
    lambda v:v['source_binding'].update(component_id='pc_ch_00'),
    lambda v:v['source_binding'].update(project_id='wrong'),
    lambda v:v['provenance'].update(offline_native_authentication=True),
    lambda v:v['provenance']['execution_ids'].append('extra'),
    lambda v:v['instances'].append(deepcopy(v['instances'][0])),
    lambda v:v['instances'][0].update(orientation='R90'),
    lambda v:v['instances'][0].update(origin_um=[float('nan'),0]),
    lambda v:v['instances'][0].update(origin_um=[1,0]),
    lambda v:v['instances'][0]['connections'].update(A='wrong'),
    lambda v:v['instances'][0]['connections'].pop('VDD'),
    lambda v:v['nets']['n1'].clear(),
    lambda v:v['ports'][0].update(physical_terminal='invented'),
    lambda v:v['masters']['synthetic_buf']['polygons'][0].update(hull_dbu=[[0,0],[1,1],[2,2]]),
    lambda v:v['masters']['synthetic_buf']['polygons'][0].update(layer=True),
    lambda v:v['masters']['synthetic_buf']['pins']['A']['rectangles'][0].update(bounds_um=[0,0,0,1]),
    lambda v:v['masters']['synthetic_buf'].update(spice_terminal_order=['A','X','VDD','VSS']),
])
def test_offline_attachment_rejects_identity_graph_geometry_or_scope_mutation(mutation):
    project,value=supplied();bundle=rfdesign.export_bundle(project,controller_layout_artifacts={value['artifact_id']:value})
    mutation(bundle['controller_layout_artifacts'][value['artifact_id']])
    opened=rfdesign.reopen_bundle(bundle)
    assert has_errors(opened['issues']) and opened['controller_layout_artifacts']=={}


def test_artifact_key_mismatch_and_unreviewed_optional_fields_rejected():
    project,value=supplied()
    with pytest.raises(ValueError):subject.validate_entries({'wrong':value},project=project)
    value['native_execution_authenticated']=True
    with pytest.raises(ValueError):subject.validate_projection(value,project=project)
