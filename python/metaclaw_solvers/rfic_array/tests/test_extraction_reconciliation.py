from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import json
import pytest
from metaclaw_solvers.rfic_array import extraction_reconciliation as subject


def polygon():
    return {'outer_dbu':[[0,0],[10,0],[10,10],[0,10]],
            'holes_dbu':[[[4,4],[6,4],[6,6],[4,6]]]}


def test_scene_source_path_is_independent_of_worker_cwd(tmp_path,monkeypatch):
    repo=Path(subject.__file__).resolve().parents[3]
    target=Path(subject.__file__).resolve()
    monkeypatch.chdir(tmp_path)
    assert subject._scene_source_path(target.relative_to(repo).as_posix())==target
    assert subject._scene_source_path(str(target))==target
    with pytest.raises((ValueError,FileNotFoundError)):
        subject._scene_source_path('../outside-repository.gds')


@pytest.mark.parametrize('point,expected',[
    ((2,2),True),((5,5),False),((4,5),False),((0,5),False),((-1,5),False),
    ((Fraction(1,2),Fraction(1,2)),True),((10,10),False)])
def test_exact_polygon_interior_holes_and_boundaries(point,expected):
    assert subject.strictly_inside(tuple(map(Fraction,point)),polygon()) is expected


def terminal():
    return {'id':'pa_ch_00.R1.PLUS0','device_id':'pa_ch_00.R1','anchor_um':[.002,.002],
            'polygon_um':[[.001,.001],[.003,.001],[.003,.003],[.001,.003]],'layer':'Metal1'}


def region(net='n1'):
    return {'id':'region_'+net,'native_layer_symbol':'metal1_con','dbu_um':.001,
            'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL','net_id':net,'polygons':[polygon()]}


def test_actual_containment_without_rounding_or_transform():
    t=terminal();t['anchor_um']=[.0015,.0015]
    result=subject.observe_anchor(t,[region()],dbu_um=.001)
    assert result['status']=='STRICT_INTERIOR_ONE_NATIVE_NET'
    assert result['net_ids']==['n1'] and result['placement_applied'] is False
    assert result['physical_qualified'] is False and result['body_access_verified'] is False


def test_nearest_outside_net_does_not_match():
    r=region();r['polygons']=[{'outer_dbu':[[20,20],[30,20],[30,30],[20,30]],'holes_dbu':[]}]
    assert subject.observe_anchor(terminal(),[r],dbu_um=.001)['net_ids']==[]


def test_two_overlapping_net_regions_remain_ambiguous():
    result=subject.observe_anchor(terminal(),[region(),region('n2')],dbu_um=.001)
    assert result['status']=='AMBIGUOUS_MULTIPLE_NATIVE_NETS'


def test_same_xy_on_other_metal_is_not_contact():
    r=region();r['native_layer_symbol']='metal2_con'
    assert subject.observe_anchor(terminal(),[r],dbu_um=.001)['net_ids']==[]


def test_source_anchor_outside_declared_pin_is_rejected():
    t=terminal();t['anchor_um']=[.007,.007]
    assert subject.observe_anchor(t,[region()],dbu_um=.001)['status']=='SOURCE_ANCHOR_NOT_STRICTLY_INSIDE_PIN'


@pytest.mark.parametrize('field,value',[('dbu_um',.005),('coordinate_frame','PLACED_GLOBAL')])
def test_no_cross_grid_or_double_transform(field,value):
    r=region();r[field]=value
    with pytest.raises(ValueError,match='coordinate frame'):
        subject.observe_anchor(terminal(),[r],dbu_um=.001)


def test_native_polygon_fractional_vertices_rejected():
    p=deepcopy(polygon());p['outer_dbu'][0][0]=.5
    with pytest.raises(ValueError,match='integer DBU'):
        subject.strictly_inside((Fraction(2),Fraction(2)),p)


def test_retained_populations_and_ids_never_closed_by_missing_native_data():
    repo=Path(__file__).resolve().parents[4]
    path=repo/'research/artifacts/rfic-rigorous-continuation-03-20261002/body-binding/geometry-01/geometry/routing-audit.json'
    if not path.exists():pytest.skip('Retained local evidence is not in portable package')
    audit=json.loads(path.read_text())
    original=subject.finding_reconciliation.from_routing_audit(audit,source_ref=str(path))
    result=subject.reconcile(audit,[],source_ref=str(path))
    assert result['baseline']['counts']=={'open_logical_nets':19,'unresolved_device_accesses':10}
    assert [r['id'] for r in result['baseline']['findings']]==[r['id'] for r in original['findings']]
    assert result['population_overlap']=='unknown' and result['unique_physical_defect_count'] is None
    assert result['closed_finding_count']==0
    assert all(r['status']=='unresolved' and not r['native_observation']['finding_closed']
               for r in result['baseline']['findings'])


def inductor_source(tmp_path):
    """Synthetic contract fixture; never native execution evidence."""
    from metaclaw_solvers.rfic_array.extraction_profile import families_for_policy, INDUCTOR_FAMILY_POLICY
    from metaclaw_solvers.rfic_array.extraction_inductor_fixtures import DIMENSIONS
    terms=[]
    for role in ('LA','LB'):
        t=terminal();t.update(id='pa_ch_00.LQ1.'+role,device_id='pa_ch_00.LQ1',
                             terminal=role,layer='TopMetal2');terms.append(t)
    manifest={'component_id':'pa_ch_00','terminals':terms,'matching_cells':[{
        'id':'pa_ch_00.LQ1','circuit_instance_id':'LQ1','source_generator':'inductor2',
        'parameters':dict(DIMENSIONS,model='inductor2')}]}
    rules={
        'ind_derivations.lvs':[
            'ind_ports_ = ind_pin.and(ind_core_).interacting(ind_edges)',
            'ind_port_la = ind_ports_.interacting(ind_text.texts(la_patt))',
            'ind_port_lb = ind_ports_.interacting(ind_text.texts(lb_patt))',
            'ind2_ports = ind_port_la.join(ind_port_lb)'],
        'ind_connections.lvs':['connect(ind2_ports, ind_pin)','connect(ind_pin, ind_text)'],
        'ind_extraction.lvs':["extract_devices(GeneralNTerminalExtractor.new('inductor', 2), {",
            "'ports' => ind2_ports,"]}
    (tmp_path/'rule_decks').mkdir()
    for path,lines in rules.items():(tmp_path/'rule_decks'/path).write_text('\n'.join(lines))
    binding={'derived_expression':'get_polygons(27, 2)',
        'source_locator':{'path':'rule_decks/layers_definitions.lvs','line':420},
        'semantic_role':'terminal_annotation','original_gds':{'layer':27,'datatype':2}}
    return manifest,{'ind_pin':binding},[{'name':'ind_pin','original_gds':{'layer':27,'datatype':2}}],families_for_policy(INDUCTOR_FAMILY_POLICY)


def test_inductor_uses_only_exact_persisted_port_layer_and_keeps_annotation_scope(tmp_path):
    m,b,l,f=inductor_source(tmp_path)
    plan=subject.inductor_port_plan(m,b,l,tmp_path,families=f)['pa_ch_00.LQ1.LA']
    assert plan['symbols']==['ind_pin']
    assert plan['unavailable'][0]['symbol']=='ind2_ports'
    r=region();r['native_layer_symbol']='ind_pin'
    result=subject.observe_inductor_port(m['terminals'][0],[r],plan,dbu_um=.001)
    assert result['status']=='STRICT_INTERIOR_ONE_NATIVE_NET'
    assert result['net_ids']==['n1'] and result['source_layer']=='TopMetal2'
    assert not result['physical_open_inferred'] and not result['hard_conductor_access_verified']
    assert not result['body_access_verified'] and not result['physical_qualified']


@pytest.mark.parametrize('defect',['binding','saved_name','unavailable_query','empty','boundary','hole','other_metal'])
def test_inductor_unavailable_support_never_becomes_open(tmp_path,defect):
    m,b,l,f=inductor_source(tmp_path);r=region();r['native_layer_symbol']='ind_pin';unavailable=[]
    if defect=='binding':b={}
    if defect=='saved_name':l[0]['name']='l77'
    if defect=='unavailable_query':unavailable=[{'symbol':'ind_pin','reason':'QUERY_ERROR'}]
    if defect=='other_metal':r['native_layer_symbol']='topmetal2_con'
    if defect=='boundary':r['polygons'][0]['outer_dbu']=[[2,0],[10,0],[10,10],[2,10]]
    if defect=='hole':r['polygons'][0]['holes_dbu']=[[[1,1],[3,1],[3,3],[1,3]]]
    p=subject.inductor_port_plan(m,b,l,tmp_path,families=f)['pa_ch_00.LQ1.LA']
    result=subject.observe_inductor_port(m['terminals'][0],[] if defect=='empty' else [r],p,
        dbu_um=.001,unavailable=unavailable)
    assert result['status'] in ('SEMANTIC_PORT_SUPPORT_UNAVAILABLE','SEMANTIC_PORT_QUERY_PARTIALLY_UNAVAILABLE')
    assert result['physical_open_inferred'] is False


@pytest.mark.parametrize('defect',['role','gds','expression','source','saved_gds','generator','dimension','pin','rule'])
def test_inductor_source_semantics_cannot_be_substituted(tmp_path,defect):
    m,b,l,f=inductor_source(tmp_path)
    if defect=='role':b['ind_pin']['semantic_role']='hard_conductor'
    if defect=='gds':b['ind_pin']['original_gds']['datatype']=0
    if defect=='expression':b['ind_pin']['derived_expression']='get_polygons(134, 0)'
    if defect=='source':b['ind_pin']['source_locator']['path']='other.lvs'
    if defect=='saved_gds':l[0]['original_gds']['datatype']=0
    if defect=='generator':m['matching_cells'][0]['source_generator']='inductor3'
    if defect=='dimension':m['matching_cells'][0]['parameters']['d']='35u'
    if defect=='pin':m['terminals'][0]['terminal']='LC'
    if defect=='rule':(tmp_path/'rule_decks/ind_connections.lvs').write_text('connect(ind_pin, topmetal2_con)')
    with pytest.raises(ValueError):subject.inductor_port_plan(m,b,l,tmp_path,families=f)


def test_inductor_legacy_profile_does_not_change_old_queries(tmp_path):
    from metaclaw_solvers.rfic_array.extraction_profile import FAMILIES
    m,b,l,_=inductor_source(tmp_path)
    assert subject.inductor_port_plan(m,b,l,tmp_path,families=FAMILIES)=={}


def test_inductor_overlapping_saved_nets_remain_ambiguous(tmp_path):
    m,b,l,f=inductor_source(tmp_path)
    p=subject.inductor_port_plan(m,b,l,tmp_path,families=f)['pa_ch_00.LQ1.LA']
    a=region();a['native_layer_symbol']='ind_pin';other=deepcopy(a);other['net_id']='n2'
    row=subject.observe_inductor_port(m['terminals'][0],[a,other],p,dbu_um=.001)
    assert row['status']=='AMBIGUOUS_MULTIPLE_NATIVE_NETS'
    assert not row['physical_open_inferred']


def test_saved_port_support_reused_without_inventing_source_device(tmp_path):
    _,bindings,layers,families=inductor_source(tmp_path)
    support=subject.inductor_port_support(bindings,layers,tmp_path,families=families)
    assert support['symbols']==['ind_pin']
    assert support['unavailable']==[{'symbol':'ind2_ports','reason':'SOURCE_BOUND_PERSISTED_LAYER_UNAVAILABLE'}]
    assert len(support['source_rules'])==8
    assert 'source_device_id' not in support


def test_no_saved_port_support_remains_unavailable(tmp_path):
    _,_,_,families=inductor_source(tmp_path)
    support=subject.inductor_port_support({},[],tmp_path,families=families)
    assert support['symbols']==[] and len(support['unavailable'])==2


def tie_regions_case():
    """Synthetic hollow guard; source pin center is deliberately inside the hole."""
    manifest={'component_id':'pc_ch_00','devices':[],'terminals':[]}
    scene={'source':{'precision_m':1e-6},'layers':[
        {'id':f'gds:{g}:{d}','gds_layer':g,'datatype':d} for g,d in ((8,0),(8,2),(6,0))],
        'flattened_shapes':[]}
    rings=[];cuts=[]
    for i in range(8):
        name=f'm{i}';did='pc_ch_00.'+name;x=i*20
        outer=[[x,0],[x+10,0],[x+10,10],[x,10]];hole=[[x+2,2],[x+8,2],[x+8,8],[x+2,8]]
        cut=[[x,0],[x+1,0],[x+1,1],[x,1]]
        manifest['devices'].append({'id':did,'name':name,'parameters':{'model':'sg13_lv_nmos','rfmode':1}})
        manifest['terminals'].append({'id':did+'.TIE','device_id':did,'layer':'Metal1',
            'anchor_um':[x+5,5],'polygon_um':outer})
        for suffix,layer,poly,holes in [('pin','gds:8:2',outer,[]),('guard','gds:8:0',outer,[hole]),('cont','gds:6:0',cut,[])]:
            scene['flattened_shapes'].append({'id':did+'.'+suffix,'instance_id':did,'cell_path':'top:'+name,
                'layer_id':layer,'outer_um':deepcopy(poly),'holes_um':deepcopy(holes)})
        rings.append({'outer_dbu':outer,'holes_dbu':[hole]});cuts.append({'outer_dbu':cut,'holes_dbu':[]})
    bindings={}
    for s,r in [('metal1_con','hard_conductor'),('cont_drw','cut_contact'),('ptap','tap_region'),('pwell','body_region')]:
        bindings[s]={'symbol':s,'semantic_role':r,'original_gds':{'layer':6,'datatype':0} if s=='cont_drw' else None,
            'source_locator':{'path':'rule_decks/layers_definitions.lvs' if s=='cont_drw' else 'rule_decks/general_derivations.lvs','line':1}}
    saved={'database_id':'saved','dbu_um':1.,'top_cell':'top','body_net_regions':[]}
    for symbol in bindings:
        saved['body_net_regions'].append({'id':'region.'+symbol,'symbol':symbol,'native_net_id':'n1',
            'database_id':'saved','dbu_um':1.,'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL',
            'additional_transform':'IDENTITY','occurrence_path':'top','source_binding':deepcopy(bindings[symbol]),
            'query_status':'OBSERVED','polygons':deepcopy(cuts if symbol=='cont_drw' else rings)})
    return manifest,scene,saved,bindings


def test_hollow_guard_full_pin_recovers_geometric_support_without_body_claim():
    pytest.importorskip('pya');m,s,n,b=tie_regions_case()
    result=subject.mos_tie_region_observations(m,s,n,b)
    assert len(result)==8
    for row in result:
        assert row['status']=='SOURCE_GUARD_ON_ONE_SAVED_NET'
        assert row['source_pin_area_dbu2']==100 and row['source_pin_guard_overlap_dbu2']==64
        assert row['net_region_observations'][0]['same_net_guard_contact_tap_well_overlap_dbu2']==1
        assert row['net_ids']==['n1'] and row['native_domain_id'] is None
        assert not row['physical_open_inferred'] and not row['body_access_verified'] and not row['physical_qualified']


@pytest.mark.parametrize('defect',['pin','owner','grid','native_frame','native_database','native_role','duplicate_query'])
def test_tie_region_source_binding_tamper_rejected(defect):
    pytest.importorskip('pya');m,s,n,b=tie_regions_case()
    if defect=='pin':m['terminals'][0]['polygon_um'][0]=[-1,0]
    if defect=='owner':s['flattened_shapes'][0]['instance_id']='foreign'
    if defect=='grid':m['terminals'][0]['polygon_um'][0]=[.5,0]
    if defect=='native_frame':n['body_net_regions'][0]['coordinate_frame']='PLACED_GLOBAL'
    if defect=='native_database':n['body_net_regions'][0]['database_id']='raw'
    if defect=='native_role':b['ptap']['semantic_role']='terminal_annotation'
    if defect=='duplicate_query':n['body_net_regions'].append(deepcopy(n['body_net_regions'][0]))
    with pytest.raises(ValueError):subject.mos_tie_region_observations(m,s,n,b)


@pytest.mark.parametrize('defect',['missing_layer','empty','query_error','ambiguous','partial','missing_source_guard','no_contact'])
def test_tie_region_absence_and_ambiguity_remain_nonqualifying(defect):
    pytest.importorskip('pya');m,s,n,b=tie_regions_case()
    if defect=='missing_layer':b.pop('ptap')
    if defect=='empty':n['body_net_regions'][0].update(query_status='EMPTY_NATIVE_QUERY',polygons=[])
    if defect=='query_error':n['body_net_regions'][0].update(query_status='QUERY_ERROR',polygons=[])
    if defect=='ambiguous':
        for row in deepcopy(n['body_net_regions']):
            row['native_net_id']='n2';row['id']='second.'+row['id'];n['body_net_regions'].append(row)
    if defect=='partial':n['body_net_regions'][0]['polygons'][0]['holes_dbu'][0]=[[1,1],[9,1],[9,9],[1,9]]
    if defect=='missing_source_guard':s['flattened_shapes']=[r for r in s['flattened_shapes'] if r['id']!='pc_ch_00.m0.guard']
    if defect=='no_contact':n['body_net_regions'][1].update(query_status='EMPTY_NATIVE_QUERY',polygons=[])
    row=subject.mos_tie_region_observations(m,s,n,b)[0]
    expected={'missing_layer':'SOURCE_BOUND_NATIVE_LAYERS_UNAVAILABLE','empty':'SOURCE_GUARD_NATIVE_SUPPORT_UNAVAILABLE',
        'query_error':'NATIVE_QUERY_PARTIALLY_UNAVAILABLE','ambiguous':'AMBIGUOUS_MULTIPLE_NATIVE_NETS',
        'partial':'PARTIAL_SOURCE_GUARD_SUPPORT','missing_source_guard':'SOURCE_PIN_GUARD_INTERSECTION_UNAVAILABLE',
        'no_contact':'SOURCE_GUARD_ON_ONE_SAVED_NET'}
    assert row['status']==expected[defect]
    assert row['body_access_verified'] is False and row['physical_open_inferred'] is False
    if defect=='no_contact':assert row['net_region_observations'][0]['same_net_guard_contact_tap_well_overlap_dbu2']==0
