"""Independent geometry and saved-record oracles; no PCell/native dispatch."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import driver_output_access as subject


def rect(x0,y0,x1,y1):return [[x0,y0],[x1,y0],[x1,y1],[x0,y1]]


def source_rules():
    # Independent local SG13G2 rule expectations, not inferred from a route.
    return {'lower':{'grid_um':.005,'width_um':.16,'clearance_um':.6,'values':{'M1_b':.18},
        'masks':{'metal1_drw':'gds:8:0','metal1_filler':'gds:8:22','via1_drw':'gds:19:0','cont_drw':'gds:6:0'}},
        'upper':{'grid_um':.005,'width_um':.2,'wide_clearance_um':.6,'raw_values':{'Mn_b':.21},
        'source_masks':{'metal2_drw':'gds:10:0','metal2_filler':'gds:10:22','via1_drw':'gds:19:0','via2_drw':'gds:29:0'}},
        'escape':{'grid_um':.005,'cut_width_um':.19,'pad_width_um':.29,'metal2_length_um':.50,
        'metal1_clearance_um':.22,'metal2_clearance_um':.24,'via1_clearance_um':.29,
        'raw_values_um':{'M1_a':.16,'M1_d':.09,'Mn_d':.144,'V1_c1':.05,'M2_c1':.05}}}


def native(shape,net,symbol='metal1_con'):
    return {'net_id':net,'native_layer_symbol':symbol,'polygons':[subject._poly(shape,.001)]}


@pytest.fixture
def fixture():
    pytest.importorskip('pya');terminals=[];shapes=[];regions=[]
    for i,tid in enumerate(subject.TERMINALS):
        # Actual first LEF X rectangle dimensions, translated into a tiny
        # independent source fixture; source net identities remain explicit.
        polygon=rect(1.30+2.4*i,2.02,1.60+2.4*i,3.18)
        shape=subject._plain('original_X_'+str(i),'gds:8:0',polygon)
        terminals.append({'id':tid,'terminal':'X','native_net_id':'n'+str(i),
            'polygons':[{'layer':'Metal1','outer_um':polygon,'holes_um':[]}]})
        shapes.append(shape);regions.append(native(shape,'n'+str(i)))
    return terminals,shapes,regions,source_rules()


def make_plan(fixture):
    terminals,shapes,regions,rule=fixture
    result=subject.plan(terminals,shapes,regions,rule=rule,dbu=.001,bounds=[-1.,-1.,7.,5.])
    assert result['status']=='proposed',result
    return result


def test_two_source_rectangles_produce_independent_finite_faces(fixture):
    plan=make_plan(fixture);rule=fixture[3]
    assert [r['terminal_id'] for r in plan['landings']]==list(subject.TERMINALS)
    for i,row in enumerate(plan['landings']):
        assert row['proposal']['center_um']==pytest.approx([1.45+2.4*i,2.6])
        assert row['source_native_support']['net_ids']==['n'+str(i)]
    positive=subject.installed(plan,rule)
    assert len(positive)==6 and all(s['ownership']=='external_access_partition_pending' for s in positive)
    for index in (0,1):
        control=subject.installed(plan,rule,index)
        assert control==[s for s in positive if s['id']!=f'driver_escape_{index}_via1']
        # Independent integer polygon face checks; both cut enclosures are
        # finite. Missing-cut controls preserve all four metal polygons.
        for i in (0,1):
            rows={s['id']:s for s in control}
            assert rows[f'driver_escape_{i}_metal1']==positive[3*i]
            assert rows[f'driver_escape_{i}_metal2']==positive[3*i+2]
            if i!=index:
                cut=subject._region(rows[f'driver_escape_{i}_via1'],.001)
                for face in ('metal1','metal2'):
                    assert (cut.sized(50)-subject._region(rows[f'driver_escape_{i}_{face}'],.001)).is_empty()


@pytest.mark.parametrize('layer',['gds:8:0','gds:8:22','gds:10:0','gds:10:22','gds:19:0','gds:29:0','gds:6:0'])
def test_foreign_metal_filler_and_cut_faces_are_screened(fixture,layer):
    terminals,shapes,regions,rule=fixture;proposal=make_plan(fixture)['landings'][0]['proposal']
    # Put a cut/drawing across newly added M1 outside the original X island;
    # no annotation is used to waive its physical contact.
    proposal=deepcopy(proposal)
    for kind in ('metal1','metal2','via1'):
        for point in proposal[kind]:point[0]-=.10
    foreign=subject._plain('foreign',layer,rect(1.25,2.56,1.30,2.64))
    errors=subject._screen(proposal,shapes[0],shapes+[foreign],rule=rule,dbu=.001,bounds=[-1.,-1.,7.,5.])
    assert errors
    assert any('foreign' in str(row) for row in errors)


@pytest.mark.parametrize('mutation',['hole','wrong_net','ambiguous','partial','wrong_terminal'])
def test_whole_source_native_support_required(fixture,mutation):
    terminals,shapes,regions,rule=deepcopy(fixture)
    if mutation=='hole':regions[0]['polygons'][0]['holes_dbu']=[[[1400,2400],[1500,2400],[1500,2500],[1400,2500]]]
    if mutation=='wrong_net':regions[0]['net_id']='other'
    if mutation=='ambiguous':regions.append(dict(deepcopy(regions[0]),net_id='other'))
    if mutation=='partial':regions[0]['polygons'][0]['outer_dbu'][0][0]+=1
    if mutation=='wrong_terminal':terminals[0]['terminal']='A'
    with pytest.raises(ValueError):subject.plan(terminals,shapes,regions,rule=rule,dbu=.001,bounds=[-1.,-1.,7.,5.])


@pytest.mark.parametrize('control',[True,False,-1,2,'0'])
def test_control_is_exact_single_new_via_index(fixture,control):
    with pytest.raises(ValueError):subject.installed(make_plan(fixture),fixture[3],control)


def native_case(fixture,control):
    plan=make_plan(fixture);_,shapes,regions,rule=fixture
    body=subject._plain('original_body','gds:8:0',rect(5.,0.,6.,1.))
    regions=deepcopy(regions)+[native(body,'body')]
    devices=[{'id':f'old{i}','family':'sg13_lv_nmos','parameters':[{'name':'W','value':1.,'unit':'um'}],
        'terminals':[{'role':role,'net_id':net} for role,net in [('D','n0'),('G','n1'),('S','n1'),('B','body')]]} for i in range(56)]
    old={'native_regions':regions,'saved_inventory':{'devices':devices,'dbu_um':.001},
        'driver_pin_support':{tid:['n'+str(i)] for i,tid in enumerate(subject.TERMINALS)}}
    record={'status':'generated_driver_output_access','plan':plan,'rules':rule,'omit_via1':control,'dbu_um':.001}
    current=deepcopy(regions)
    for i,row in enumerate(plan['landings']):
        shape=subject._plain('new','gds:10:0',row['proposal']['metal2'])
        current.append(native(shape,'isolated' if control==i else 'n'+str(i),'metal2_con'))
    saved={'devices':deepcopy(devices),'dbu_um':.001}
    for d in saved['devices']:d['id']='new'+d['id']
    return record,old,saved,current


@pytest.mark.parametrize('control',[None,0,1])
def test_full_saved_partition_oracle_and_two_independent_controls(fixture,control):
    result=subject.assess(*native_case(fixture,control))
    assert result['expected_topology_observed'] and result['all_original_native_partitions_preserved']
    assert result['device_count']==56 and not result['body_access_verified']
    assert [r['relation'] for r in result['landings']]==[
        'DISTINCT_SAVED_NATIVE_NETS' if control==i else 'SAME_SAVED_NATIVE_NET' for i in range(2)]


@pytest.mark.parametrize('change',['body','gate','parameter','count','old_split','old_merge','upper_wrong','negative_old_net','query_unavailable'])
def test_native_assessor_rejects_unintended_changes(fixture,change):
    args=native_case(fixture,0 if change=='negative_old_net' else None);record,old,saved,regions=args
    if change=='body':saved['devices'][0]['terminals'][-1]['net_id']='n0'
    if change=='gate':saved['devices'][0]['terminals'][1]['net_id']='n0'
    if change=='parameter':saved['devices'][0]['parameters'][0]['value']=2.
    if change=='count':saved['devices'].pop()
    if change=='old_split':regions[0]['polygons'][0]['outer_dbu'][0][0]+=1
    if change=='old_merge':regions[1]['net_id']='n0'
    if change=='upper_wrong':regions[-1]['net_id']='n0'
    if change=='negative_old_net':regions[-2]['net_id']='body'
    result=subject.assess(*args,unavailable=[{'symbol':'metal2_con'}] if change=='query_unavailable' else [])
    assert not result['expected_topology_observed'] and result['diagnostics']
    if change=='old_split':
        assert not result['all_original_native_partitions_preserved']
        assert any(r['code']=='ORIGINAL_X_SUPPORT_UNAVAILABLE' for r in result['diagnostics'])
        landing=result['landings'][0]
        assert landing['original_lower_net']=='n0' and landing['current_lower_net'] is None
        assert landing['relation']=='NOT_ESTABLISHED' and not landing['expected_relation_observed']
        assert not result['body_access_verified'] and not result['physical_qualified']


@pytest.mark.parametrize('control',[None,0,1])
def test_missing_whole_original_x_never_passes_even_cut_control(fixture,control):
    args=native_case(fixture,control)
    args[3][0]['polygons'][0]['outer_dbu'][0][0]+=1
    result=subject.assess(*args)
    assert not result['expected_topology_observed']
    assert not result['all_original_native_partitions_preserved']
    assert result['landings'][0]['current_lower_net'] is None
    assert result['landings'][0]['relation']=='NOT_ESTABLISHED'
    assert any(r['code']=='ORIGINAL_X_SUPPORT_UNAVAILABLE' for r in result['diagnostics'])


@pytest.mark.parametrize('change',['duplicate_device','duplicate_role','missing_body','null_nonbody',
    'duplicate_parameter','missing_parameter_field','unknown_family'])
def test_invalid_primitive_inventory_retains_failed_diagnostic(fixture,change):
    args=native_case(fixture,None);saved=args[2];device=saved['devices'][0]
    if change=='duplicate_device':saved['devices'][1]['id']=device['id']
    if change=='duplicate_role':device['terminals'].append(deepcopy(device['terminals'][0]))
    if change=='missing_body':device['terminals'].pop()
    if change=='null_nonbody':device['terminals'][0]['net_id']=None
    if change=='duplicate_parameter':device['parameters'].append(deepcopy(device['parameters'][0]))
    if change=='missing_parameter_field':del device['parameters'][0]['unit']
    if change=='unknown_family':device['family']='invented_device'
    result=subject.assess(*args)
    assert not result['expected_topology_observed'] and not result['all_original_native_partitions_preserved']
    assert any(r['code']=='PRIMITIVE_CORRESPONDENCE_INVALID' for r in result['diagnostics'])


def test_missing_actual_parent_refuses_before_new_output(tmp_path):
    pytest.importorskip('pya')
    with pytest.raises(FileNotFoundError):
        subject.generate(tmp_path/'missing',tmp_path/'never',native_job=tmp_path/'native',readback=tmp_path/'readback',
            rule_result=tmp_path/'rule',pdk_source=tmp_path/'pdk',artifact_id='new_driver_access')
    assert not (tmp_path/'never').exists()


@pytest.mark.parametrize('mutation',[None,'translation','direct_mask','text','duplicate_owned_mask','relabel_child'])
def test_gds_ownership_and_occurrence_preservation(tmp_path,mutation):
    pya=pytest.importorskip('pya');original=pya.Layout();original.dbu=.001
    top=original.create_cell('TOP');child=original.create_cell('driver_SEL')
    child.shapes(original.layer(8,0)).insert(pya.Box(0,0,300,1160))
    child.shapes(original.layer(8,2)).insert(pya.Text('X',pya.Trans(150,500)))
    top.shapes(original.layer(8,0)).insert(pya.Box(-500,-500,-200,-200))
    top.insert(pya.CellInstArray(child.cell_index(),pya.Trans(1000,2000)))
    path=tmp_path/'source.gds';original.write(str(path));current=pya.Layout();current.read(str(path))
    owned=current.create_cell(subject.CELL);current.cell('TOP').insert(pya.CellInstArray(owned.cell_index(),pya.Trans()))
    additions=[subject._plain('new','gds:10:0',rect(1.005,2.35,1.295,2.85))]
    owned.shapes(current.layer(10,0)).insert(subject._region(additions[0],.001))
    if mutation=='translation':next(current.cell('TOP').each_inst()).trans=pya.Trans(1001,2000)
    if mutation=='direct_mask':current.cell('TOP').shapes(current.layer(8,0)).clear()
    if mutation=='text':current.cell('driver_SEL').shapes(current.layer(8,2)).clear()
    if mutation=='duplicate_owned_mask':owned.shapes(current.layer(8,0)).insert(pya.Box(1000,2000,1300,3160))
    if mutation=='relabel_child':current.cell('driver_SEL').name='wrong_occurrence'
    def validate():
        subject._preserved_hierarchy(original,current,'TOP')
        subject._owned_cell(current,additions,.001)
        subject._delta(subject.layout._observed(original,top,pya.Trans()),
            subject.layout._observed(current,current.cell('TOP'),pya.Trans()),additions,.001)
    if mutation is None:validate()
    else:
        with pytest.raises(ValueError):validate()
