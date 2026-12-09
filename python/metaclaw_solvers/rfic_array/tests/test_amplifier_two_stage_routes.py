"""Independent finite-geometry cases plus unchanged actual PA source planning."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import amplifier_two_stage_routes as routes
from metaclaw_solvers.rfic_array.tests.test_process_routing import rectangle,pin,stack


def fixture():
    shapes=[rectangle('r',8,1,1,3,2),rectangle('b',8,15,10,18,11),rectangle('foreign',8,6,4,10,7)]
    ids=['pa_ch_00.XS1_R1.MINUS0','pa_ch_00.XS1_npn13G3.B']
    pins=[pin(ids[0],'M1','S1_BASE',1.5,1.2,2.5,1.8),pin(ids[1],'M1','S1_BASE',15.5,10.2,17.5,10.8)]
    for row,terminal,role,anchor in zip(pins,('MINUS0','B'),('2','b'),([2.,1.5],[16.5,10.5])):
        row.update(terminal=terminal,layer='Metal1',gds_layer=8,anchor_um=anchor,device_id=row['id'].rsplit('.',1)[0]);row['circuit_binding']['pin']=role
    record=dict(terminals=pins,reservation_bounds_um=[0,0,20,15])
    scene=dict(flattened_shapes=shapes,source=dict(precision_m=5e-9))
    rule=dict(width_um=.2,minimum_area_um2=.1,clearance_um=.3,control_gap_um=.6,grid_um=.005,
        values=dict(M1_a=.2,M1_b=.2),masks=dict(metal1_drw='gds:8:0',metal1_filler='gds:8:22',cont_drw='gds:6:0',via1_drw='gds:19:0'))
    return scene,record,stack(),rule


def test_real_polygon_plan_joins_only_exact_base_pair_and_gap_disconnects():
    scene,record,technology,rule=fixture();before=deepcopy((scene,record))
    positive=routes.plan_base_route(scene,record,technology,rule=rule)
    negative=routes.plan_base_route(scene,record,technology,rule=rule,conductor_open=True)
    assert positive['status']==negative['status']=='screened_local_metal_only'
    assert positive['path']==negative['path'] and positive['control_polygon'] is None and negative['control_polygon']
    assert (scene,record)==before
    import pya
    def union(rows):
        result=pya.Region()
        for row in rows:result+=routes._region(row,.005)
        return result.merged()
    original=union(scene['flattened_shapes'][:2]);p=union(positive['new_polygons']);n=union(negative['new_polygons'])
    assert (p+original).merged().count()==1 and (n+original).merged().count()==2
    assert (n-p).is_empty() and not (p-n).is_empty() and (original&(p-n)).is_empty()
    assert all(not result['physical_qualified'] and not result['canonical_parent_fit'] for result in (positive,negative))


@pytest.mark.parametrize('mask',[8,6,19])
def test_foreign_full_barrier_or_cut_cannot_be_crossed(mask):
    scene,record,technology,rule=fixture()
    scene['flattened_shapes'].append(rectangle('barrier',mask,4,0,5,15))
    result=routes.plan_base_route(scene,record,technology,rule=rule)
    assert result['status']=='blocked' and result['new_polygons']==[]
    assert result['diagnostics'][0]['code']=='NO_ADMITTED_METAL1_PATH'


@pytest.mark.parametrize('field,value',[('terminal','PLUS0'),('layer','Metal2')])
def test_wrong_finite_endpoint_is_never_a_substitute(field,value):
    scene,record,technology,rule=fixture();record['terminals'][0][field]=value
    with pytest.raises(ValueError,match='Only exact'):routes.plan_base_route(scene,record,technology,rule=rule)


def test_wrong_net_and_extra_terminal_on_endpoint_group_fail():
    scene,record,technology,rule=fixture();record['terminals'][0]['circuit_binding']['net']='S1_MATCH'
    with pytest.raises(ValueError,match='Only exact'):routes.plan_base_route(scene,record,technology,rule=rule)
    scene,record,technology,rule=fixture();extra=deepcopy(record['terminals'][0]);extra['id']='extra';record['terminals'].append(extra)
    with pytest.raises(ValueError,match='another source terminal'):routes.plan_base_route(scene,record,technology,rule=rule)


def test_reopened_gds_preserves_original_occurrence_holes_texts_and_exact_added_metal(tmp_path):
    import pya
    scene,record,technology,rule=fixture();plan=routes.plan_base_route(scene,record,technology,rule=rule)
    original=tmp_path/'original';output=tmp_path/'output';original.mkdir();output.mkdir()
    kl=pya.Layout();kl.dbu=.005;top=kl.create_cell(routes.source.TOP);cell=kl.create_cell('retained_device')
    poly=pya.Polygon(pya.Box(0,0,200,200));poly.insert_hole([pya.Point(20,20),pya.Point(20,40),pya.Point(40,40),pya.Point(40,20)])
    cell.shapes(kl.layer(8,0)).insert(poly);cell.shapes(kl.layer(8,25)).insert(pya.Text('original label',pya.Trans(0,False,50,60)))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));kl.write(str(original/'two-stage.gds'))
    route=kl.create_cell(routes.CELL)
    for row in plan['new_polygons']:route.shapes(kl.layer(8,0)).insert(routes.process_routing._polygon(row['outer_um'],row['holes_um'],kl.dbu))
    top.insert(pya.CellInstArray(route.cell_index(),pya.Trans()));kl.write(str(output/'routed.gds'))
    routes._verify_gds(original,output,plan)
    cell.shapes(kl.layer(8,0)).insert(pya.Box(300,300,301,301));kl.write(str(output/'routed.gds'))
    with pytest.raises(ValueError):routes._verify_gds(original,output,plan)


def test_actual_retained_source_plan_has_exact_roles_and_honest_blockers():
    root=Path(__file__).resolve().parents[4];pointer=root/'tmp/rfic-codesign08/current-root.txt'
    task=Path(pointer.read_text().strip());original=task/'pa-two-stage-layout-01'
    record=json.loads((original/'physical.json').read_text());scene=json.loads((original/'scene.json').read_text())
    pdk=root/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    rule=routes.phase_return_join.rules(pdk);technology=routes.process_stack.manifest(pdk)
    actual=routes.plan_base_route(scene,record,technology,rule=rule,stage=1)
    assert actual['terminal_ids']==['pa_ch_00.XS1_R1.MINUS0','pa_ch_00.XS1_npn13G3.B']
    assert actual['private_bounds_um']==pytest.approx([0.,0.,300.,150.],rel=0,abs=1e-9)
    assert actual['status'] in ('blocked','screened_local_metal_only')
    assert bool(actual['diagnostics'])==(actual['status']=='blocked')
    assert len(routes.fixture_obligations(record))==11
    assert all(not row['external_testbench_boundary'] and row['physical_realization']=='unresolved' for row in routes.fixture_obligations(record))


def native_fixture():
    """Independent ten-leaf role inventory; labels alone do not close pins."""
    ids=['pa_ch_00.XS1_R1.MINUS0','pa_ch_00.XS1_npn13G3.B']
    devices=[];matches=[]
    for index in range(10):
        source_id=['XS1_R1','XS1_npn13G3'][index] if index<2 else f'original_{index}'
        roles=['rhigh_1','rhigh_2','rhigh_sub'] if index==0 else ['C','B','E','S'] if index==1 else ['a','b','body']
        devices.append(dict(id=f'd{index}',family='rhigh' if index==0 else 'npn13G2' if index==1 else 'synthetic',
            parameters=[dict(name='dimension',value=1.,unit='um')],terminals=[dict(role=r,net_id=f'n{index}_{r}') for r in roles]))
        matches.append(dict(source_occurrence_id=source_id,native_device_ids=[f'd{index}']))
    pins={ids[0]:dict(full_pin_net_ids=['n0_rhigh_2']),ids[1]:dict(full_pin_net_ids=['n1_B']),
        'original_other':dict(full_pin_net_ids=['n9_a'])}
    baseline=dict(request_binding={'request_id':'before'},saved_inventory={'devices':devices},pin_observations=pins,
        assessment=dict(status='PASS',issues=[],occurrence_matches=matches))
    current=deepcopy(baseline);current['request_binding']={'request_id':'after'}
    current['pin_observations'][ids[1]]['full_pin_net_ids']=['n0_rhigh_2']
    current['saved_inventory']['devices'][1]['terminals'][1]['net_id']='n0_rhigh_2'
    plan=dict(stage=1,terminal_ids=ids,conductor_open=False)
    return baseline,current,plan


def test_native_full_role_union_and_independent_gap_have_distinct_expected_topology():
    baseline,current,plan=native_fixture()
    positive=routes.assess_native(baseline,current,plan)
    negative=routes.assess_native(baseline,deepcopy(baseline),dict(plan,conductor_open=True))
    assert positive['expected_topology_observed'] and positive['base_pair_same_saved_net']
    assert negative['expected_topology_observed'] and not negative['base_pair_same_saved_net']
    assert not routes.assess_native(baseline,current,dict(plan,conductor_open=True))['expected_topology_observed']
    assert not routes.assess_native(baseline,baseline,plan)['expected_topology_observed']
    assert all(value[key] is False for value in (positive,negative) for key in ('body_access_qualified','external_return_connected','full_lvs','physical_qualified','rf_qualified','adopted'))


@pytest.mark.parametrize('mutation',['body_join','old_split','missing_pin','ambiguous_pin','dimension','role','device','correspondence','association'])
def test_native_failed_preservation_retained_as_failed_observation(mutation):
    baseline,current,plan=native_fixture()
    if mutation=='body_join':current['saved_inventory']['devices'][1]['terminals'][-1]['net_id']='n0_rhigh_sub'
    elif mutation=='old_split':
        baseline['pin_observations']['old_shared']=dict(full_pin_net_ids=['n9_a'])
        current['pin_observations']['old_shared']=dict(full_pin_net_ids=['split'])
    elif mutation=='missing_pin':current['pin_observations'].pop('original_other')
    elif mutation=='ambiguous_pin':current['pin_observations'][plan['terminal_ids'][0]]['full_pin_net_ids']=['one','two']
    elif mutation=='dimension':current['saved_inventory']['devices'][4]['parameters'][0]['value']=2.
    elif mutation=='role':current['saved_inventory']['devices'][4]['terminals'][0]['role']='wrong'
    elif mutation=='device':current['saved_inventory']['devices'].pop()
    elif mutation=='correspondence':current['assessment']['occurrence_matches'][9]['native_device_ids']=['d0']
    elif mutation=='association':current['assessment'].update(status='NOT_ESTABLISHED',issues=[{'code':'actual_failure'}])
    result=routes.assess_native(baseline,current,plan)
    assert not result['expected_topology_observed'] and result['diagnostics']


def test_protected_output_refused_without_source_mutation(tmp_path):
    source=tmp_path/'source';source.mkdir();(source/'kept').write_text('original')
    witness=routes.reader._Witness();witness.tree(source)
    for path in (source,source/'new',tmp_path):
        with pytest.raises(ValueError,match='overlaps'):routes._destination(path,witness)
    witness.current();assert sorted(p.name for p in source.iterdir())==['kept']
