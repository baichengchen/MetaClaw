"""Synthetic supplied-object/finite-geometry regressions; no extraction jobs."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import extraction_database as current_db


@pytest.fixture
def db():return current_db


@pytest.fixture
def subject():
    from metaclaw_solvers.rfic_array import extraction_body_fixtures
    return extraction_body_fixtures


def polygon(x0,y0,x1,y1):
    return {'outer_dbu':[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],'holes_dbu':[]}


def pmos_fixture():
    pya=pytest.importorskip('pya')
    names=['nwell_drw','ntap','cont_drw','metal1_con']
    bindings={s:{'symbol':s,'original_gds':None,'native_layer_name':s,
        'source_locator':{'path':'synthetic.lvs','line':i+1},
        'derived_expression':'synthetic_'+s,'semantic_role':'synthetic_only'} for i,s in enumerate(names)}
    layers=[{'name':s,'original_gds':None} for s in names]
    regions={s:pya.Region(pya.Box(0,0,100,100)) for s in names};calls=[]
    class Native:
        def polygons_by_name(self,s):return s
        def shapes_of_net(self,n,s,recursive):
            assert recursive is False;calls.append(s);return regions[s]
    devices=[{'id':'p0','family':'sg13_lv_pmos','terminals':[{'role':'B','net_id':'n1'}],
        'raw_locator':{'circuit_id':'c0','circuit_name':'top'}}]
    return Native(),devices,{'n1':object()},layers,bindings,regions,calls


def test_pmos_scope_is_explicit_and_historical_queries_unchanged(db):
    native,devices,nets,layers,bindings,regions,calls=pmos_fixture()
    old=db.body_net_observations(native,devices,nets,layers,bindings,database_id='x',dbu_um=.001)
    assert old==current_db.body_net_observations(native,devices,nets,layers,bindings,database_id='x',dbu_um=.001)
    assert old=={'body_terminal_net_observations':[],'body_net_regions':[]} and calls==[]
    assert db.body_query_plan(devices,layers)==[]
    result=db.body_net_observations(native,devices,nets,layers,bindings,database_id='x',dbu_um=.001,
        body_policy=db.BODY_OBSERVATION_PMOS)
    assert calls==['nwell_drw','ntap','cont_drw','metal1_con']
    assert result['body_observation_policy']=='body-net-observation/2'
    row=result['body_terminal_net_observations'][0]
    assert row['body_terminal_role']=='B' and row['query_status']=='NET_REGIONS_QUERIED'
    assert row['native_domain_id'] is None and row['physical_open_inferred'] is False
    assert row['body_access_verified'] is False
    assert 'sg13_lv_pmos' not in db.BODY_PLANS


@pytest.mark.parametrize('defect,status',[('binding','SOURCE_BINDING_UNAVAILABLE'),
    ('layer','SEMANTIC_LAYER_NOT_PERSISTED'),('empty','EMPTY_NATIVE_QUERY'),('error','QUERY_ERROR')])
def test_pmos_unavailable_or_empty_is_never_a_physical_open(db,defect,status):
    native,devices,nets,layers,bindings,regions,calls=pmos_fixture()
    if defect=='binding':bindings.pop('ntap')
    elif defect=='layer':layers[:]=[r for r in layers if r['name']!='ntap']
    elif defect=='empty':regions['ntap']=pytest.importorskip('pya').Region()
    else:regions.pop('ntap')
    result=db.body_net_observations(native,devices,nets,layers,bindings,database_id='x',dbu_um=.001,
        body_policy=db.BODY_OBSERVATION_PMOS)
    row=next(r for r in result['body_net_regions'] if r['symbol']=='ntap')
    assert row['query_status']==status and not row['physical_open_inferred']


def test_unknown_scope_or_unadmitted_family_table_refused_before_native_read(db):
    with pytest.raises(ValueError,match='policy'):
        db.body_query_plan([],[],body_policy='future')
    with pytest.raises(ValueError,match='admitted control'):
        db.inventory(object(),database_id='x',top_cell='t',dbu_um=.001,body_policy=db.BODY_OBSERVATION_PMOS)


@pytest.mark.parametrize('defect',['missing','duplicate','unknown'])
def test_pmos_requires_the_actual_unique_B_terminal(db,defect):
    native,devices,nets,layers,bindings,regions,calls=pmos_fixture()
    if defect=='missing':devices[0]['terminals']=[]
    elif defect=='duplicate':devices[0]['terminals']*=2
    else:devices[0]['terminals'][0]['role']='WELL'
    with pytest.raises(ValueError,match='unique native body'):
        db.body_net_observations(native,devices,nets,layers,bindings,database_id='x',dbu_um=.001,
            body_policy=db.BODY_OBSERVATION_PMOS)
    assert calls==[]


def data(subject,negative=False):
    expected=subject.oracle('rfnmos_ng2_w10',negative=negative)
    base=expected['base_device_oracle']
    guard=polygon(0,0,200,200);guard['holes_dbu']=[polygon(40,40,160,160)['outer_dbu']]
    cuts=[polygon(10,10,30,30),polygon(170,170,190,190)]
    selection={'drawing_layer':[6,0],'selected_contact_count':2,'selected_contacts':cuts,
        'guard_metal':[guard],'source_pin':{'polygon_um':[[.05,.05],[.15,.05],[.15,.15],[.05,.15]]},
        'selection':'exact guard component and full cut containment','body_access_verified':False}
    names={'d':'D','g':'G','s':'S','body':'BODY','floating_body':''}
    devices=[{'id':f'm{i}','family':'rfnmos',
        'parameters':[{'name':k,'value':v,'unit':base['parameter_units'][k]} for k,v in base['expected_parameters_native'].items()],
        'terminals':[{'role':k,'net_id':v} for k,v in {'D':'d','G':'g','S':'s','B':'floating_body' if negative else 'body'}.items()]}
        for i in range(base['expected_device_count'])]
    def scale(p):return {'outer_dbu':[[5*x,5*y] for x,y in p['outer_dbu']],
        'holes_dbu':[[[5*x,5*y] for x,y in h] for h in p['holes_dbu']]}
    rows=[]
    for net in names:
        for symbol in ('metal1_con','cont_drw'):
            polygons=([scale(guard)] if symbol=='metal1_con' else [] if negative else [scale(p) for p in cuts]) if net=='body' else []
            rows.append({'net_id':net,'native_layer_symbol':symbol,'database_id':'synthetic.saved','dbu_um':.001,
                'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL','polygons':polygons,
                'query_status':'OBSERVED' if polygons else 'EMPTY_NATIVE_QUERY',
                'source_binding':{'symbol':symbol}})
    saved={'database_id':'synthetic.saved','dbu_um':.001,'devices':devices,
        'nets':[{'id':n,'name':v} for n,v in names.items()]}
    observation={'scope_version':subject.FINITE_GUARD_SCOPE,'saved_inventory':saved,'native_regions':rows,
        'native_domain_id':None,'body_access_qualified':False,'physical_qualified':False,
        'rf_qualified':False,'physical_open_inferred':False}
    return expected,dict(selection=selection,source_dbu_um=.005,observation=observation,
        execution='completed',comparison='not_requested')


@pytest.mark.parametrize('negative',[False,True])
def test_independent_whole_ring_guard_and_all_cuts(subject,negative):
    expected,kw=data(subject,negative)
    before=deepcopy(kw);out=subject.evaluate_finite_observation(expected,**kw)
    assert kw==before and out['assertion']=='PASS'
    assert out['finite_contact_relation_matches'] is True
    assert out['selected_cut_geometry_absent'] is negative
    assert out['full_guard_support']['net_ids']==['body']
    assert out['native_domain_id'] is None
    assert all(out[k] is False for k in ('physical_open_inferred','rf_qualified','body_access_qualified','physical_qualified'))


@pytest.mark.parametrize('key,value',[('execution','failed'),('execution','timed_out'),
    ('comparison','passed'),('comparison','failed')])
def test_finite_guard_does_not_admit_failed_or_different_execution_scope(subject,key,value):
    expected,kw=data(subject)
    assert subject.evaluate_finite_observation(expected,**kw)['assertion']=='PASS'
    kw[key]=value
    with pytest.raises(ValueError,match='Completed recognition-only'):
        subject.evaluate_finite_observation(expected,**kw)


@pytest.mark.parametrize('defect',['guard_hole','guard_split','guard_foreign_overlap','contact_hole',
    'contact_partial','contact_foreign_overlap','missing_device','body_to_gate'])
def test_named_same_net_is_not_complete_finite_support(subject,defect):
    expected,kw=data(subject)
    assert subject.evaluate_finite_observation(expected,**kw)['assertion']=='PASS'
    obs=kw['observation'];rows=obs['native_regions']
    guard=next(r for r in rows if r['net_id']=='body' and r['native_layer_symbol']=='metal1_con')
    contact=next(r for r in rows if r['net_id']=='body' and r['native_layer_symbol']=='cont_drw')
    if defect=='guard_hole':guard['polygons'][0]['holes_dbu'].append(polygon(50,300,100,350)['outer_dbu'])
    elif defect=='guard_split':guard['polygons']=[polygon(0,0,1000,99)]
    elif defect=='guard_foreign_overlap':
        row=next(r for r in rows if r['net_id']=='g' and r['native_layer_symbol']=='metal1_con')
        row.update(polygons=[polygon(0,0,50,50)],query_status='OBSERVED')
    elif defect=='contact_hole':contact['polygons'][0]['holes_dbu']=[polygon(70,70,80,80)['outer_dbu']]
    elif defect=='contact_partial':contact['polygons'][0]=polygon(50,50,149,150)
    elif defect=='contact_foreign_overlap':
        row=next(r for r in rows if r['net_id']=='s' and r['native_layer_symbol']=='cont_drw')
        row.update(polygons=[polygon(60,60,90,90)],query_status='OBSERVED')
    elif defect=='missing_device':obs['saved_inventory']['devices'].pop()
    else:obs['saved_inventory']['devices'][0]['terminals'][-1]['net_id']='g'
    assert subject.evaluate_finite_observation(expected,**kw)['assertion']=='FAIL'


@pytest.mark.parametrize('defect',['retained_cut','cut_on_foreign_net','unavailable','missing_query','wrong_unit','scope'])
def test_cut_control_requires_observed_absence_not_missing_evidence(subject,defect):
    expected,kw=data(subject,True)
    assert subject.evaluate_finite_observation(expected,**kw)['assertion']=='PASS'
    obs=kw['observation'];row=next(r for r in obs['native_regions'] if r['native_layer_symbol']=='cont_drw' and r['net_id']=='body')
    if defect in ('retained_cut','cut_on_foreign_net'):
        if defect=='cut_on_foreign_net':row=next(r for r in obs['native_regions'] if r['native_layer_symbol']=='cont_drw' and r['net_id']=='g')
        row.update(query_status='OBSERVED',polygons=[polygon(50,50,150,150)])
        assert subject.evaluate_finite_observation(expected,**kw)['assertion']=='FAIL'
    elif defect=='unavailable':
        row['query_status']='QUERY_ERROR'
        out=subject.evaluate_finite_observation(expected,**kw)
        assert out['assertion']=='NOT_ESTABLISHED' and out['selected_cut_geometry_absent'] is None
    else:
        if defect=='missing_query':obs['native_regions'].pop()
        elif defect=='wrong_unit':obs['saved_inventory']['devices'][0]['parameters'][0]['unit']='m'
        else:obs['scope_version']='legacy'
        with pytest.raises(ValueError):subject.evaluate_finite_observation(expected,**kw)


@pytest.mark.parametrize('defect',['outside_hole','degenerate_ring'])
def test_malformed_native_polygons_are_not_support(subject,defect):
    expected,kw=data(subject)
    assert subject.evaluate_finite_observation(expected,**kw)['assertion']=='PASS'
    row=next(r for r in kw['observation']['native_regions'] if r['net_id']=='body' and r['native_layer_symbol']=='cont_drw')
    if defect=='outside_hole':row['polygons'][0]['holes_dbu']=[polygon(500,500,600,600)['outer_dbu']]
    else:row['polygons'][0]['outer_dbu']=[[50,50],[50,50],[50,50]]
    with pytest.raises(ValueError):subject.evaluate_finite_observation(expected,**kw)


def test_source_selection_is_actual_full_region_not_bbox(subject):
    pya=pytest.importorskip('pya')
    expected,kw=data(subject);selection=kw['selection']
    layout=pya.Layout();layout.dbu=.005;cell=layout.create_cell('synthetic_guard')
    from metaclaw_solvers.rfic_array.extraction_regions import _polygon_region
    guard=_polygon_region(selection['guard_metal']);cuts=_polygon_region(selection['selected_contacts'])
    cell.shapes(layout.layer(8,0)).insert(guard)
    cell.shapes(layout.layer(6,0)).insert(cuts)
    for layer in (1,14):cell.shapes(layout.layer(layer,0)).insert(guard)
    anchors={'B':selection['source_pin']}
    for i,role in enumerate(('D','G','S')):
        x=2.+i;anchors[role]={'polygon_um':[[x,0],[x+.1,0],[x+.1,.1],[x,.1]]}
    actual,record=subject._contact_selection(layout,cell,{'anchors':anchors})
    assert (actual^cuts).is_empty() and record['selected_contact_count']==2
    # A cut in the guard bounding box but in its hole must never join selection.
    cell.shapes(layout.layer(6,0)).insert(pya.Box(80,80,100,100))
    actual,record=subject._contact_selection(layout,cell,{'anchors':anchors})
    assert (actual^cuts).is_empty() and record['selected_contact_count']==2


def test_reader_covers_every_net_and_empty_status_is_distinct(subject,monkeypatch):
    pya=pytest.importorskip('pya')
    from types import SimpleNamespace as Obj
    expected,kw=data(subject);obs=kw['observation'];saved=deepcopy(obs['saved_inventory'])
    # Lower inventory fixture is explicitly synthetic; the new reader itself
    # calls native shapes_of_net with real independent KLayout Regions.
    original_ids=[r['id'] for r in saved['nets']]
    replacements={n:f'saved.c0.n{i}' for i,n in enumerate(original_ids)}
    for row in saved['nets']:row['id']=replacements[row['id']]
    for d in saved['devices']:
        for t in d['terminals']:t['net_id']=replacements[t['net_id']]
    saved['layers']=[{'name':s,'original_gds':None} for s in ('metal1_con','cont_drw')]
    monkeypatch.setattr(current_db,'inventory',lambda *a,**k:deepcopy(saved))
    refs=[Obj(cluster_id=i) for i in range(len(original_ids))];calls=[]
    from metaclaw_solvers.rfic_array.extraction_regions import _polygon_region
    class Native:
        def netlist(self):return Obj(each_circuit=lambda:iter([Obj(each_net=lambda:iter(refs))]))
        def polygons_by_name(self,name):return name
        def shapes_of_net(self,net,symbol,recursive):
            assert recursive is False;calls.append((net.cluster_id,symbol))
            row=next(r for r in obs['native_regions'] if r['net_id']==original_ids[net.cluster_id] and r['native_layer_symbol']==symbol)
            return _polygon_region(row['polygons']) if row['polygons'] else pya.Region()
    result=subject.observe_finite_guard(Native(),database_id='synthetic.saved',top_cell='top',dbu_um=.001,
        source_bindings={s:{'symbol':s,'original_gds':None} for s in ('metal1_con','cont_drw')})
    assert len(calls)==2*len(original_ids) and len(set(calls))==len(calls)
    kw['observation']=result
    assert subject.evaluate_finite_observation(expected,**kw)['assertion']=='PASS'
