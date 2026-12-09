"""Exact original 3D planes and six-pin geometry classification, no native launch."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_solvers.rfic_array import physical_rf_access as subject,process_routing,physical_design,process_stack

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
CID='pc_ch_00'
SIX={CID+'.'+t for t in ('m_in_ref_ser.S','m_in_ref_sh.D','tl_ref.signal_a','tl_ref.signal_b','m_out_ref_ser.D','m_out_ref_sh.D')}


@pytest.fixture(scope='module')
def retained():
    pytest.importorskip('pya');pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Local retained source unavailable')
    root=Path(pointer.read_text().strip());path=root/'phase-output-drain-stack-candidate-06/process-geometry.json'
    if not path.is_file():pytest.skip('Positive06 source unavailable')
    data=json.loads(path.read_text());data['components'][0].update(translation_um=[0.,0.],rotation_deg=0,scale=1)
    return data


def endpoint(data):
    m=next(iter(data['masters'].values()))['manifest'];line=next(l for l in m['lines'] if l['id']==CID+'.tl_ref')
    a=next(p for p in m['ports'] if p['id']==CID+'.tl_ref.a');b=next(p for p in m['ports'] if p['id']==CID+'.tl_ref.b')
    return line,a,b


@pytest.mark.parametrize('opened',[False,True])
def test_actual_copy_on_write_production_entrypoint(retained,tmp_path,opened):
    """Exercise actual source copying, PDK rule binding and GDS reopening.

    Pure planner/classifier fixtures cannot catch a broken production adapter.
    This deliberately calls the real entrypoint with the frozen positive06
    evidence; neither the adapter nor its dependencies are mocked.
    """
    from metaclaw_core import yaml_io
    root=Path((ROOT/'tmp/rfic-codesign08/current-root.txt').read_text().strip())
    base=root/'phase-output-drain-stack-candidate-06'
    original=next(iter(retained['masters'].values()))
    source=base/original['gds_path'];source_bytes=source.read_bytes()
    circuit_bytes=(base/'pc_ch_00.sp').read_bytes()
    master=physical_design.copy_master(original,base,tmp_path)
    target=tmp_path/master['gds_path'];before=deepcopy(master['manifest'])
    observed=json.loads((root/'phase-output-drain-stack-readback-06/positive-native-observation.json').read_text())
    assessment=yaml_io.read_yaml(root/'phase-output-drain-stack-readback-06/positive-summary.yaml')
    scene,manifest=subject.route_reference_output(master['scene'],master['manifest'],target,
        pdk_source=PDK,source_observation=observed,stack_assessment=assessment,conductor_open=opened)
    record=manifest['reference_output_route']
    assert record['status']==('generated_reference_output_open_control' if opened else 'generated_reference_output_access'),record
    assert record['source_geometry_modified'] is True
    assert record['original_polygons_preserved'] is True
    assert record['reference_planes_unchanged'] is True
    assert record['diagnostic_open'] is opened
    assert {key:manifest[key] for key in before}==before
    assert master['manifest']==before
    assert Path(record['baseline_gds']).read_bytes()==source_bytes
    assert target.read_bytes()!=source_bytes
    assert Path(scene['source']['path'])==target.resolve()
    assert source.read_bytes()==source_bytes
    assert (base/'pc_ch_00.sp').read_bytes()==circuit_bytes


def test_original_full_3d_output_window(retained):
    line,a,b=endpoint(retained)
    r=subject.reference_output_geometry(line,b,input_port=a,stack=process_stack.manifest(PDK),width_um=2.,dbu=.005)
    assert r['target_um']==[199.,0.]
    assert r['contact_polygon_um']==[[198.,-1.],[200.,-1.],[200.,1.],[198.,1.]]
    assert r['port']==b and r['input_port']==a and r['line']==line


@pytest.mark.parametrize('change',['input_instead','normal','signal_z','return_z','return_id','length','ownership','impedance','input_z'])
def test_full_reference_port_or_original_line_mutation_rejected(retained,change):
    line,a,b=deepcopy(endpoint(retained))
    if change=='input_instead':b=deepcopy(a)
    if change=='normal':b['reference_plane']['normal']=[-1.,0.,0.]
    if change=='signal_z':b['reference_plane']['origin_m'][2]+=1e-6;b['integration_path_m'][1][2]+=1e-6
    if change=='return_z':b['integration_path_m'][0][2]+=1e-6
    if change=='return_id':b['return_terminal_id']=CID+'.tl_dly.return_b'
    if change=='length':line['length_m']-=1e-6
    if change=='ownership':line['ownership']='compact_model'
    if change=='impedance':b['reference_impedance_ohm']=49.
    if change=='input_z':a['reference_plane']['origin_m'][2]+=1e-6;a['integration_path_m'][1][2]+=1e-6
    with pytest.raises(ValueError):subject.reference_output_geometry(line,b,input_port=a,stack=process_stack.manifest(PDK),width_um=2.,dbu=.005)


def proposal(data,opened=False):
    import pya
    data=deepcopy(data);master=next(iter(data['masters'].values()));m=master['manifest'];scene=master['scene']
    rule=subject.rules(PDK);line,a,b=endpoint(data)
    end=subject.reference_output_geometry(line,b,input_port=a,stack=process_stack.manifest(PDK),width_um=2.,dbu=.005)
    before=process_routing.audit_component(data,CID)
    landing=subject.validate_output_stack_geometry(scene,m,before,component_id=CID,pdk_source=PDK)
    shapes=list(physical_design.component_shapes(data,CID))
    def region(s):return pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],.005))
    line_shape=next(s for s in shapes if s['id']==CID+'.process.array_binary_phase_process/path:0/polygon:0/region:0')
    args={'source_polygon':m['output_drain_topmetal_access']['upper_terminal']['polygon_um'],'endpoint':end,
        'shape_regions':[(s,region(s)) for s in shapes],'source_id':CID+'.process.'+landing['id'],'line_id':line_shape['id'],
        'rule':rule,'dbu':.005,'bounds':scene['bounds_um']}
    plan=subject.plan_reference_output(**args);assert plan['status']=='proposed'
    installed=subject.output_route_polygons(plan,rule=rule,dbu=.005,conductor_open=opened,source_polygon=args['source_polygon'],endpoint=end)
    pins={r['id']:r for r in before['terminal_contacts']};groups={pins[t]['conductive_group_id'] for t in SIX}
    ids={sid for r in before['conductive_islands'] if r['conductive_group_id'] in groups for sid in r['source_shape_ids']}
    originals=[deepcopy(s) for s in scene['flattened_shapes'] if CID+'.process.'+s['id'] in ids]
    m['reference_output_route']={'generator_version':subject.OUTPUT_ROUTE_VERSION,'diagnostic_open':opened,
        'status':'generated_reference_output_open_control' if opened else 'generated_reference_output_access',
        'rules':rule,'endpoint':end,'plan':plan,'installed':installed,'original_ports':[a,b],'original_group_shapes':originals}
    name='reference_output_tm2_'+('open' if opened else 'complete')+'_v1'
    for i,shape in enumerate(installed['polygons']):
        scene['flattened_shapes'].append({'id':'test_output/polygon:'+str(i),'cell_path':'array_binary_phase_process/reference:100[0]:'+name,
            'layer_id':rule['masks']['TopMetal2'],'instance_id':CID+'.'+name,'ownership':'passive_em_pending',
            'external_em_included':False,'mapping':'finite_reference_output_access_external_parasitics_pending',**shape})
    return data,args,plan


@pytest.fixture(scope='module')
def positive(retained):return proposal(retained)[0]


def test_exact_six_terminal_raw_finding_retained_without_rf_node_merge(positive):
    audit=process_routing.audit_component(positive,CID)
    assert audit['unexpected_multinet_groups']==[]
    assert len(audit['raw_unexpected_multinet_groups'])==1
    assert set(audit['raw_unexpected_multinet_groups'][0]['terminal_ids'])==SIX
    relation=audit['distributed_access_validation'][0]['relation']
    assert relation['rf_node_merge'] is False and relation['physical_qualified'] is False
    assert audit['admission']=='blocked' and audit['lowering']['solver_dispatch_permitted'] is False


def test_open_control_has_source_sized_gap_and_retains_four_terminal_input_group(retained):
    data,_,_=proposal(retained,True);audit=process_routing.audit_component(data,CID)
    record=next(iter(data['masters'].values()))['manifest']['reference_output_route']
    assert record['installed']['gap']['length_um']==subject.rules(PDK)['metals']['TopMetal2']['spacing']
    assert len(record['installed']['polygons'])==2
    assert audit['unexpected_multinet_groups']==[]
    assert set(audit['raw_unexpected_multinet_groups'][0]['terminal_ids'])==SIX-{CID+'.m_out_ref_ser.D',CID+'.m_out_ref_sh.D'}
    assert next(n for n in audit['nets'] if n['net']=='REF_B')['status']=='open'


@pytest.mark.parametrize('change',['removed_route','extra_route','seventh_terminal','missing_via4','source_pin','plane_z','bypass','shunt_removed'])
def test_mutated_geometry_never_grants_six_terminal_exception(positive,change):
    data=deepcopy(positive);master=next(iter(data['masters'].values()));m=master['manifest'];scene=master['scene']
    route=[s for s in scene['flattened_shapes'] if s['id'].startswith('test_output/')]
    if change=='removed_route':scene['flattened_shapes'].remove(route[0])
    if change=='extra_route':
        extra=deepcopy(route[0]);extra['id']='extra';scene['flattened_shapes'].append(extra)
    if change=='seventh_terminal':
        pin=deepcopy(next(p for p in m['terminals'] if p['id']==CID+'.m_out_ref_ser.D'));pin['id']=CID+'.foreign.D';m['terminals'].append(pin)
    if change=='missing_via4':scene['flattened_shapes']=[s for s in scene['flattened_shapes'] if not
        (s['cell_path'].endswith(':output_drain_topmetal_access_complete') and s['layer_id']=='gds:66:0')]
    if change=='source_pin':m['output_drain_topmetal_access']['source_terminal_id']=CID+'.m_out_ref_ser.S'
    if change=='plane_z':
        b=next(p for p in m['ports'] if p['id']==CID+'.tl_ref.b');b['reference_plane']['origin_m'][2]+=1e-6
    if change=='bypass':
        extra=deepcopy(route[0]);extra.update(id='bypass',cell_path='array_binary_phase_process/reference:101[0]:foreign_bypass');scene['flattened_shapes'].append(extra)
    if change=='shunt_removed':scene['flattened_shapes']=[s for s in scene['flattened_shapes'] if not s['cell_path'].endswith(':output_reference_shunt_metal3_access_v1')]
    audit=process_routing.audit_component(data,CID)
    assert not any(v['status']=='geometrically_classified' for v in audit['distributed_access_validation'])
    assert 'DISTRIBUTED_ACCESS_GEOMETRY_INVALID' in {b['code'] for b in audit['blockers']}
    assert audit['admission']=='blocked'


@pytest.mark.parametrize('mask',['TopMetal2','TopMetal2_filler','TopVia2'])
def test_foreign_object_at_output_window_cannot_be_named_into_ref_b(retained,mask):
    import pya
    _,args,_=proposal(retained)
    polygon=pya.Region(process_routing._polygon([[198.5,-.5],[199.5,-.5],[199.5,.5],[198.5,.5]],[],.005))
    args['shape_regions'].append(({'id':'foreign','layer_id':args['rule']['masks'][mask],'intended_net':'REF_B'},polygon))
    assert subject.plan_reference_output(**args)['status']=='blocked'


def test_output_pad_hole_and_route_entering_line_away_from_plane_reject(retained):
    import pya
    _,args,_=proposal(retained)
    copied=dict(args);copied['shape_regions']=list(args['shape_regions'])
    index=next(i for i,(s,_) in enumerate(copied['shape_regions']) if s['id']==args['source_id'])
    shape,region=copied['shape_regions'][index]
    hole=pya.Region(process_routing._polygon([[224.6,23.2],[225.1,23.2],[225.1,23.7],[224.6,23.7]],[],.005))
    copied['shape_regions'][index]=(shape,region-hole)
    with pytest.raises(ValueError,match='polygon differs'):subject.plan_reference_output(**copied)
    # Correct endpoints, but enters the original conductor at x150 first.
    points=[[224.865,23.48],[150.,23.48],[150.,0.],[199.,0.]]
    length=sum(abs(a[0]-b[0])+abs(a[1]-b[1]) for a,b in zip(points,points[1:]))
    rejected=subject.plan_reference_output(**args,fixed_plan={'centerline_um':points,'length_um':length,'width_um':2.})
    assert rejected['status']=='blocked'
    assert 'CONTACT_BEYOND_REFERENCE_OUTPUT_WINDOW' in {r['code'] for r in rejected['screen_diagnostics']}


@pytest.mark.parametrize('mutation',[None,'foreign_merge','device_parameter'])
def test_native_comparison_requires_exact_primitive_inventory_and_only_declared_merge(positive,mutation):
    """Synthetic record edits exercise the oracle; they are never retained as native evidence."""
    from metaclaw_solvers.rfic_array import extraction_database as database
    root=Path((ROOT/'tmp/rfic-codesign08/current-root.txt').read_text().strip())
    before=json.loads((root/'phase-output-drain-stack-readback-06/positive-native-observation.json').read_text());after=deepcopy(before)
    manifest=deepcopy(next(iter(positive['masters'].values()))['manifest']);record=manifest['reference_output_route']
    record['source_observation_binding']=deepcopy(before['request_binding']);record['raw_distributed_relation']={'terminal_ids':sorted(SIX),'rf_node_merge':False}
    after['request_binding']['geometry_artifact_id']='synthetic_comparison_only'
    for row in after['phase']['observation']['terminal_observations']:
        if row['net_ids']==['saved.c0.n7']:row['net_ids']=['saved.c0.n3']
        if mutation=='foreign_merge' and row['terminal_id']==CID+'.m_out_ref_ser.S':row['net_ids']=['saved.c0.n3']
    for device in after['phase']['observation']['saved_inventory']['devices']:
        for terminal in device['terminals']:
            if terminal['net_id']=='saved.c0.n7':terminal['net_id']='saved.c0.n3'
    if mutation=='device_parameter':after['phase']['observation']['saved_inventory']['devices'][0]['parameters'][0]['value']+=.01
    for row in after['native_regions']:
        if row['net_id']=='saved.c0.n7':row['net_id']='saved.c0.n3'
    for shape in record['installed']['polygons']:
        after['native_regions'].append({'native_layer_symbol':'topmetal2_con','net_id':'saved.c0.n3',
            'polygons':[database.source_polygon_dbu(shape['outer_um'],shape['holes_um'],source_dbu_um=.005,native_dbu_um=.001)]})
    result=subject.assess_reference_output(after,manifest,baseline_observation=before)
    assert result['expected_topology_observed'] is (mutation is None)
    assert result['rf_node_merge'] is False and result['physical_qualified'] is False
