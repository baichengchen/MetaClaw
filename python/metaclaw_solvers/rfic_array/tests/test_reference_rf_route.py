"""Independent finite access geometry and exact distributed-boundary controls."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import physical_rf_access as subject,process_routing

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


def endpoint():
    line={'id':'pc_ch_00.tl_ref','branch':'reference','ownership':'passive_em','layer_id':'layer.TopMetal2',
        'return_layer_id':'layer.Metal1','centerline_m':[[0.,0.],[200e-6,0.]],'length_m':200e-6,'width_m':4e-6}
    port={'id':'pc_ch_00.tl_ref.a','signal_terminal_id':'pc_ch_00.tl_ref.signal_a',
        'signal_layer_id':'process:TopMetal2','return_layer_id':'process:Metal1',
        'reference_plane':{'origin_m':[0.,0.,11.23e-6],'normal':[-1.,0.,0.]},
        'integration_path_m':[[0.,0.,1.46e-6],[0.,0.,11.23e-6]]}
    return line,port


def fixture():
    pya=pytest.importorskip('pya');rule=subject.rules(PDK);line,port=endpoint()
    end=subject.reference_input_geometry(line,port,width_um=2.,dbu=.005)
    source=[[-33.585,22.48],[-31.585,22.48],[-31.585,24.48],[-33.585,24.48]]
    def region(p,holes=()):return pya.Region(process_routing._polygon(p,list(holes),.005))
    rows=[({'id':'source','layer_id':rule['masks']['TopMetal2']},region(source)),
          ({'id':'line','layer_id':rule['masks']['TopMetal2'],'ownership':'passive_em'},region(end['line_polygon_um'])),
          ({'id':'delay','layer_id':rule['masks']['TopMetal2']},region([[-2,100],[2,100],[2,725],[-2,725]]))]
    kwargs={'source_polygon':source,'endpoint':end,'shape_regions':rows,'source_id':'source','line_id':'line',
            'rule':rule,'dbu':.005,'bounds':[-35.,-12.,228.,737.]}
    return kwargs,region


def test_reference_input_plane_and_finite_contact_have_independent_exact_coordinates():
    line,port=endpoint();record=subject.reference_input_geometry(line,port,width_um=2.,dbu=.005)
    assert record['target_um']==[1.,0.]
    assert record['contact_polygon_um']==[[0.,-1.],[2.,-1.],[2.,1.],[0.,1.]]
    assert record['line_polygon_um']==[[0.,-2.],[200.,-2.],[200.,2.],[0.,2.]]
    assert record['reference_plane']==port['reference_plane'] and record['line']==line


@pytest.mark.parametrize('change',['output','normal','moved_plane','line_length','ownership','wide_access'])
def test_wrong_endpoint_plane_length_or_ownership_cannot_authorize_access(change):
    line,port=endpoint();width=2.
    if change=='output':port['id']='pc_ch_00.tl_ref.b';port['signal_terminal_id']='pc_ch_00.tl_ref.signal_b'
    elif change=='normal':port['reference_plane']['normal']=[1.,0.,0.]
    elif change=='moved_plane':port['reference_plane']['origin_m'][0]=100e-6
    elif change=='line_length':line['length_m']=199e-6
    elif change=='ownership':line['ownership']='compact_model'
    elif change=='wide_access':width=4.
    with pytest.raises(ValueError):subject.reference_input_geometry(line,port,width_um=width,dbu=.005)


def test_planned_access_touches_only_input_window_not_rest_of_original_line():
    args,region=fixture();plan=subject.plan_reference_input(**args)
    assert plan['status']=='proposed' and plan['contact_only_at_input']
    pya=pytest.importorskip('pya');wire=pya.Region()
    for p in plan['polygons_um']:wire+=region(p)
    line=region(args['endpoint']['line_polygon_um']);contact=region(args['endpoint']['contact_polygon_um'])
    assert ((wire&line)^contact).is_empty()
    assert (wire&region([[198,-2],[200,-2],[200,2],[198,2]])).is_empty()
    assert (args['shape_regions'][1][1]^line).is_empty()  # exact polygon equality, not wrapper identity


@pytest.mark.parametrize('layer',['TopMetal2','TopMetal2_filler','TopVia2'])
def test_foreign_object_at_input_blocks_even_with_matching_intended_name(layer):
    args,region=fixture()
    args['shape_regions'].append(({'id':'foreign','layer_id':args['rule']['masks'][layer],'intended_net':'REF_A'},
        region([[.5,-.5],[1.5,-.5],[1.5,.5],[.5,.5]])))
    assert subject.plan_reference_input(**args)['status']=='blocked'


def test_input_polygon_hole_is_not_bbox_or_net_label_support():
    args,region=fixture();shape,_=args['shape_regions'][1]
    args['shape_regions'][1]=(shape,region(args['endpoint']['line_polygon_um'],[[[.5,-.5],[1.5,-.5],[1.5,.5],[.5,.5]]]))
    with pytest.raises(ValueError,match='polygon differs'):subject.plan_reference_input(**args)


def partition_fixture():
    def pin(i,g):return {'id':i,'conductive_group_id':g}
    before={'terminal_contacts':[pin('source','a'),pin('input','b'),pin('output','b'),pin('ground','c')],
        'unexpected_multinet_groups':[],'via_continuity':[{'id':'Via4','conductive_union_admitted':True}]}
    after=deepcopy(before)
    for p in after['terminal_contacts'][:3]:p['conductive_group_id']='merged'
    after['unexpected_multinet_groups']=[{'terminal_ids':['input','output','source'],'net_labels':['REF_A','REF_B']}]
    return before,after


def test_exact_distributed_merge_retains_raw_finding_and_does_not_merge_rf_nodes():
    before,after=partition_fixture()
    result=subject.validate_reference_partition(before,after,source_id='source',input_id='input',output_id='output')
    assert result['raw_unexpected_multinet_groups']==after['unexpected_multinet_groups']
    assert result['generic_audit_acceptance']=='pending_scoped_consumer_integration'
    assert result['rf_node_merge'] is False and result['physical_qualified'] is False


@pytest.mark.parametrize('change',['ground_join','source_split','extra_pin','other_conflict'])
def test_partition_rejects_foreign_join_split_and_extra_source(change):
    before,after=partition_fixture()
    if change=='ground_join':after['terminal_contacts'][3]['conductive_group_id']='merged'
    elif change=='source_split':after['terminal_contacts'][0]['conductive_group_id']='a'
    elif change=='extra_pin':
        before['terminal_contacts'].append({'id':'shunt','conductive_group_id':'a'})
        after['terminal_contacts'].append({'id':'shunt','conductive_group_id':'merged'})
    elif change=='other_conflict':after['unexpected_multinet_groups'].append({'terminal_ids':['ground'],'net_labels':['GND','SUBSTRATE']})
    with pytest.raises(ValueError):subject.validate_reference_partition(before,after,source_id='source',input_id='input',output_id='output')


def via_fixture():
    shape={'id':'old_polygon_23','cell_path':'root/reference:3:access','layer_id':'gds:66:0',
        'outer_um':[[0.,0.],[.19,0.],[.19,.19],[0.,.19]],'holes_um':[]}
    via={'id':shape['id'],'via_layer_id':'process:Via4','continuity':'both_faces_covered',
        'conductive_union_admitted':True,'design_rule_enclosure_checked':False,
        'contacts':[{'island_id':'old_m4','layer_id':'process:Metal4','face':'lower','cut_fully_covered':True},
                    {'island_id':'old_m5','layer_id':'process:Metal5','face':'upper','cut_fully_covered':True}]}
    changed=deepcopy(shape);changed['id']='new_polygon_91'
    changed['outer_um']=[[.19,.19],[.19,0.],[0.,0.],[0.,.19]]
    after=deepcopy(via);after['id']=changed['id'];after['contacts'].reverse()
    for face in after['contacts']:face['island_id']='reimported_'+face['island_id']
    return {'via_continuity':[via]},{'via_continuity':[after]},[shape],[changed]


def test_reimported_ids_winding_start_and_island_numbers_do_not_change_exact_via_binding():
    pytest.importorskip('pya');before,after,old,new=via_fixture()
    result=subject.validate_reference_vias(before,after,before_shapes=old,after_shapes=new,dbu=.005)
    assert result['cut_count']==result['renumbered_count']==1
    assert result['bindings'][0]['before_id']=='old_polygon_23'
    assert result['bindings'][0]['after_id']=='new_polygon_91'
    assert result['all_original_cuts_and_face_admissions_preserved'] is True
    assert result['physical_qualified'] is False
    from metaclaw_core import yaml_io
    assert yaml_io.loads(yaml_io.dumps(result))==result


@pytest.mark.parametrize('change',['removed','added','moved','mask','occurrence','ambiguous','face','partial',
    'admission','continuity','interior','off_grid'])
def test_via_geometry_or_face_change_remains_rejected_despite_id_independence(change):
    pytest.importorskip('pya');before,after,old,new=via_fixture()
    if change=='removed':after['via_continuity']=[];new=[]
    elif change in ('added','ambiguous'):
        added=deepcopy(new[0]);added['id']='extra_cut'
        if change=='added':added['outer_um']=[[x+1.,y] for x,y in added['outer_um']]
        new.append(added);record=deepcopy(after['via_continuity'][0]);record['id']='extra_cut';after['via_continuity'].append(record)
    elif change=='moved':new[0]['outer_um']=[[x+.005,y] for x,y in new[0]['outer_um']]
    elif change=='mask':new[0]['layer_id']='gds:49:0'
    elif change=='occurrence':new[0]['cell_path']='root/reference:4:other_device'
    elif change=='face':after['via_continuity'][0]['contacts'][0]['layer_id']='process:TopMetal1'
    elif change=='partial':after['via_continuity'][0]['contacts'][0]['cut_fully_covered']=False
    elif change=='admission':after['via_continuity'][0]['conductive_union_admitted']=False
    elif change=='continuity':after['via_continuity'][0]['continuity']='incomplete_face_coverage'
    elif change=='interior':after['via_continuity'][0]['contacts'].append(
        {'island_id':'extra','layer_id':'process:Metal4','face':'interior','cut_fully_covered':True})
    elif change=='off_grid':new[0]['outer_um'][0][0]+=.001
    with pytest.raises(ValueError):subject.validate_reference_vias(before,after,before_shapes=old,after_shapes=new,dbu=.005)


def test_actual_four_cut_stack_positive_and_removed_via4_fail_source_readiness_independently():
    # Actual rule-derived cuts with independent synthetic conductor stack, no
    # native invocation. Equal net annotations never close the missing cut.
    pytest.importorskip('pya');rule=subject.rules(PDK);proposal=subject.proposal([0.,0.],rule)
    names=['Metal3','Via3','Metal4','Via4','Metal5','TopVia1','TopMetal1','TopVia2','TopMetal2']
    layers=[{'id':'process:'+name,'name':name,'gds_layer':int(rule['masks'][name].split(':')[1]),
        'role':'via' if 'Via' in name else 'conductor','z_min_m':i*1e-6,'thickness_m':1e-6} for i,name in enumerate(names)]
    stack={'stack_id':'independent','fabrication_grid_m':5e-9,'layers':layers}
    lower=[[-.145,-2.225],[.145,-2.225],[.145,2.225],[-.145,2.225]]
    shapes=[{'id':'source','layer_id':rule['masks']['Metal3'],'outer_um':lower,'holes_um':[]}]
    shapes += [{'id':name,'layer_id':rule['masks'][name],'outer_um':p,'holes_um':[]} for name,p in proposal['polygons_um'].items()]
    pins=[{'id':name,'physical_layer_id':'process:'+layer,'polygon_um':polygon,'circuit_binding':{'net':'REF_A'}}
        for name,layer,polygon in [('S','Metal3',lower),('landing','TopMetal2',proposal['polygons_um']['TopMetal2'])]]
    source={'source_terminal_id':'S','upper_terminal':{'id':'landing'}}
    positive=process_routing.audit_geometry(stack,shapes,pins,geometry_precision_m=5e-9)
    subject.validate_reference_source_contact(positive,source)
    negative=process_routing.audit_geometry(stack,[s for s in shapes if s['id']!='Via4'],pins,geometry_precision_m=5e-9)
    with pytest.raises(ValueError,match='continuity absent'):subject.validate_reference_source_contact(negative,source)
