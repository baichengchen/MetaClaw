"""Finite two-signal and independent cut controls; no native execution."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
from metaclaw_solvers.rfic_array import phase_decoder_routes as subject
from metaclaw_solvers.rfic_array.tests.test_driver_output_access import source_rules,rect,native


def fixture_data():
    rule=source_rules();rule['upper'].update(minimum_area_um2=.144,clearance_um=.4)
    rule['upper']['raw_values']['Mn_f_w']=2.
    endpoints=[];shapes=[];regions=[]
    for i,key in enumerate(subject.KEYS):
        y=2.6+4*i;pin=rect(1.3,y-.58,1.6,y+.58)
        lower=subject.metal._plain('source_'+str(i),'gds:8:0',pin)
        upper=subject.metal._plain('target_'+str(i),'gds:10:0',rect(11.75,y-.25,12.25,y+.25))
        shapes.extend((lower,upper));regions.extend((native(lower,'d'+str(i)),native(upper,'t'+str(i),'metal2_con')))
        endpoints.append(dict(key=key,source=dict(terminal_id=subject.SOURCE_PINS[i],native_net_id='d'+str(i),
            polygons=[dict(layer='Metal1',outer_um=pin,holes_um=[])]),
            target=dict(access_key=subject.TARGET_KEYS[i],native_net_id='t'+str(i),anchor_um=[12.,y],face=deepcopy(upper))))
    return endpoints,shapes,regions,rule


@pytest.fixture(scope='module')
def planned():
    pytest.importorskip('pya');data=fixture_data()
    result=subject.plan(*data[:3],rule=data[3],bounds=[0.,0.,14.,9.])
    assert result['status']=='proposed',result
    return data,result


@pytest.mark.parametrize('control',subject.CONTROLS)
def test_two_source_regions_and_independent_causal_controls(planned,control):
    import pya
    data,proposal=deepcopy(planned);before=deepcopy(data)
    rows=subject.installed(proposal,control)
    assert subject.validate_installed(proposal,data[1],rows,control=control)
    cuts=[s for s in rows if s['layer_id']=='gds:19:0']
    expected=3 if control else 2
    graph=subject._hard_groups(data[0],data[1]+rows,cuts,data[3])
    assert len(graph)==expected
    positive=subject.installed(proposal)
    if control and control.endswith('via1'):
        index=0 if control=='sel_via1' else 1
        assert rows==[s for s in positive if s['id']!=f'decoder_{index}_via1']
    elif control:
        index=0 if control=='sel_wire_gap' else 1
        unchanged=lambda seq:[s for s in seq if not s['id'].startswith(f'decoder_signal_{index}_')]
        assert unchanged(rows)==unchanged(positive)
        gap=subject.metal._region(proposal['wires'][index]['gap'],.001)
        for old in data[1]:assert (gap&subject.metal._region(old,.001)).is_empty()
    assert data==before
    assert proposal['physical_qualified'] is proposal['body_domain_qualified'] is False


@pytest.mark.parametrize('change',['pin','native_net','partial_native','anchor','layer','grid','duplicate'])
def test_exact_source_faces_not_names_or_points(change):
    pytest.importorskip('pya');endpoints,shapes,regions,rule=fixture_data()
    if change=='pin':endpoints[0]['source']['terminal_id']='AND_SEL.A'
    if change=='native_net':endpoints[0]['source']['native_net_id']='t0'
    if change=='partial_native':regions[0]['polygons'][0]['holes_dbu']=[[[1400,2400],[1500,2400],[1500,2500],[1400,2500]]]
    if change=='anchor':endpoints[0]['target']['anchor_um']=[13.,2.6]
    if change=='layer':shapes[0]['layer_id']='gds:10:0'
    if change=='grid':shapes[0]['outer_um'][0][0]+=.0005
    if change=='duplicate':shapes[1]['id']=shapes[0]['id']
    with pytest.raises(ValueError):subject.plan(endpoints,shapes,regions,rule=rule,bounds=[0,0,14,9])


def test_remote_equal_native_name_is_still_foreign_geometry(planned,monkeypatch):
    import pya
    data,p=deepcopy(planned);old=subject.selector._wire_plan;seen=[]
    foreign=subject.metal._plain('remote_same_name','gds:10:0',rect(5,2.4,5.5,2.8))
    data[1].append(foreign);data[2].append(native(foreign,'t0','metal2_con'))
    def inspect(anchors,groups,forbidden,**kwargs):
        assert not (forbidden&subject.metal._region(foreign,.001)).is_empty()
        seen.append(True);return old(anchors,groups,forbidden,**kwargs)
    monkeypatch.setattr(subject.selector,'_wire_plan',inspect)
    reserved=[s for i,l in enumerate(p['landings']) for s in subject._landing_shapes(i,l['proposal'],data[3])]
    list(subject._wire_candidates(0,p['landings'][0]['proposal'],p['targets'][0],data[1],reserved,[],rule=data[3],bounds=[0,0,14,9]))
    assert seen


def test_cancellation_and_catalogue_block_are_not_global_impossibility(monkeypatch):
    pytest.importorskip('pya');data=fixture_data()
    with pytest.raises(InterruptedError):subject.plan(*data[:3],rule=data[3],bounds=[0,0,14,9],cancelled=lambda:True)
    monkeypatch.setattr(subject,'MAX_SITE_PAIRS',0)
    result=subject.plan(*data[:3],rule=data[3],bounds=[0,0,14,9])
    assert result['status']=='blocked' and result['global_geometric_impossibility'] is False


def native_case(planned,control):
    import pya
    data,proposal=deepcopy(planned);added=subject.installed(proposal,control)
    omit,kind=subject._control(control);mapping={}
    for i in range(2):
        for key in ('d','t'):mapping[key+str(i)]=(key+str(i) if i==omit else 'joined'+str(i))
    mapping['body']='body_new';mapping['other']='other_new'
    extra=[subject.metal._plain('body','gds:8:0',rect(0,10,1,11)),subject.metal._plain('other','gds:8:0',rect(3,10,4,11))]
    original_regions=data[2]+[native(s,s['id']) for s in extra]
    buckets={}
    def add(shape,net,symbol):buckets.setdefault((net,symbol),pya.Region()).insert(subject.metal._region(shape,.001))
    for row in original_regions:
        for poly in row['polygons']:
            from metaclaw_solvers.rfic_array.extraction_regions import _polygon_region
            buckets.setdefault((mapping[row['net_id']],row['native_layer_symbol']),pya.Region()).insert(_polygon_region([poly]))
    for s in added:
        i=0 if s['id'].startswith(('decoder_0_','decoder_signal_0_')) else 1
        if i!=omit:net='joined'+str(i)
        elif s['id']==f'decoder_{i}_metal1':net='d'+str(i)
        elif kind=='via1':net='t'+str(i)
        elif s['id'].startswith(f'decoder_signal_{i}_'):
            # Independent straight fixture: the finite central gap divides
            # left (decoder) and right (driver), never infer from reported nets.
            cut=subject.metal._region(proposal['wires'][i]['gap'],.001).bbox()
            net=('d' if subject.metal._region(s,.001).bbox().right<=cut.left else 't')+str(i)
        else:net='d'+str(i)
        symbol={'gds:8:0':'metal1_con','gds:10:0':'metal2_con','gds:19:0':'via1_drw'}[s['layer_id']]
        add(s,net,symbol)
    regions=[dict(net_id=net,native_layer_symbol=symbol,polygons=subject.database._region_polygons(r.merged(),[10000,100000])) for (net,symbol),r in buckets.items()]
    devices=[];new=[]
    for i in range(70):
        d=dict(id='old'+str(i),family='sg13_lv_nmos',parameters=[dict(name='W',value=1.,unit='um')],
            terminals=[dict(role=r,net_id=n) for r,n in [('D','d'+str(i%2)),('G','t'+str(i%2)),('S','other'),('B','body')]])
        devices.append(d);c=deepcopy(d);c['id']='new'+str(i)
        for terminal in c['terminals']:terminal['net_id']=mapping[terminal['net_id']]
        new.append(c)
    original=dict(saved_inventory=dict(dbu_um=.001,devices=devices),native_regions=original_regions)
    record=dict(schema=subject.SCHEMA,version=subject.VERSION,status='generated_unqualified',ports=list(subject.parent.DECODER_PORTS),
        control=control,plan=proposal,installed=added,**subject._claims())
    return record,original,dict(dbu_um=.001,devices=new),regions


@pytest.mark.parametrize('control',subject.CONTROLS)
def test_actual_reader_assessor_retains70_and_other_signal_for_every_control(planned,control):
    args=native_case(planned,control);before=deepcopy(args);report=subject.assess(*args)
    assert report['expected_topology_observed'],report['diagnostics']
    assert report['device_count']==70 and len(report['accepted_declared_unions'])==(2 if control is None else 1)
    assert report['finite_hard_partition']==subject.expected_groups(control)
    assert args==before and report['physical_qualified'] is report['body_domain_qualified'] is False


@pytest.mark.parametrize('change',['device','parameter','body','missing_cut','partial_cut','missing_metal','unknown_query','other_net_merge'])
def test_failed_native_support_cannot_be_replaced_by_labels(planned,change):
    args=list(native_case(planned,None));assert subject.assess(*args)['expected_topology_observed']
    record,old,saved,regions=args
    if change=='device':saved['devices'].pop()
    if change=='parameter':saved['devices'][0]['parameters'][0]['value']=2.
    if change=='body':saved['devices'][0]['terminals'][-1]['net_id']='other_new'
    if change=='missing_cut':regions[:]=[r for r in regions if r['native_layer_symbol']!='via1_drw']
    if change=='partial_cut':
        row=next(r for r in regions if r['native_layer_symbol']=='via1_drw');p=row['polygons'][0]
        x=(min(q[0] for q in p['outer_dbu'])+max(q[0] for q in p['outer_dbu']))//2
        y=(min(q[1] for q in p['outer_dbu'])+max(q[1] for q in p['outer_dbu']))//2
        p['holes_dbu']=[[[x-1,y-1],[x+1,y-1],[x+1,y+1],[x-1,y+1]]]
    if change=='missing_metal':regions[:]=[r for r in regions if r['native_layer_symbol']!='metal2_con']
    if change=='other_net_merge':next(r for r in regions if r['net_id']=='other_new')['net_id']='joined0'
    report=subject.assess(*args,unavailable=['via1 query unavailable'] if change=='unknown_query' else [])
    assert report['expected_topology_observed'] is False and report['diagnostics']


def test_no_actual_parent_no_source_mutation(tmp_path):
    rows=[dict(name=n,control=c,source=str(tmp_path/n),artifact_id='case_'+n) for n,c in zip(subject.NAMES,subject.CONTROLS)]
    with pytest.raises(FileNotFoundError):subject.generate_cases(tmp_path/'missing26',native=tmp_path/'missing_native',readback=tmp_path/'missing_readback',selected_rule_result=tmp_path/'missing_rules',cases=rows)
    assert not any((tmp_path/n).exists() for n in subject.NAMES)


@pytest.mark.parametrize('change',['artifact','nested','control'])
def test_closed_disjoint_five_case_inventory(tmp_path,change):
    rows=[dict(name=n,control=c,source=str(tmp_path/n),artifact_id='case_'+n) for n,c in zip(subject.NAMES,subject.CONTROLS)]
    assert len(subject._rows(rows,new=True))==5
    if change=='artifact':rows[1]['artifact_id']=rows[0]['artifact_id']
    if change=='nested':rows[1]['source']=str(tmp_path/'positive'/'nested')
    if change=='control':rows[1]['control']='sel_n_via1'
    with pytest.raises(ValueError):subject._rows(rows,new=True)


@pytest.mark.parametrize('control',subject.CONTROLS)
def test_route_metadata_rejects_baseline_artifact_identity(tmp_path,control):
    ctx=SimpleNamespace(source=tmp_path/'source',native=tmp_path/'native',readback=tmp_path/'readback',rules=tmp_path/'rules',
        record={'artifact_id':'baseline26','source_binding':{'design_revision_id':8},'occurrences':[]},
        original={'request_binding':{'request_id':'fixture_baseline_request'}})
    proposal={'status':'blocked','reason':'SYNTHETIC_BOUNDARY_ONLY'}
    assert subject._metadata(ctx,'fresh27',proposal,control)['artifact_id']=='fresh27'
    with pytest.raises(ValueError,match='differ from its baseline parent artifact'):
        subject._metadata(ctx,'baseline26',proposal,control)


@pytest.mark.parametrize('control',subject.CONTROLS)
def test_real_source_writer_reopens_exact_old_hierarchy_and14_port_bytes(planned,tmp_path,control):
    import pya
    data,proposal=deepcopy(planned);source=tmp_path/'baseline';source.mkdir()
    original=pya.Layout();original.dbu=.001;top=original.create_cell(subject.parent.DECODER_TOP)
    cell=original.create_cell('immutable_source_master')
    for shape in data[1]:
        _,layer,datatype=shape['layer_id'].split(':')
        cell.shapes(original.layer(int(layer),int(datatype))).insert(subject.metal._region(shape,.001))
    cell.shapes(original.layer(8,25)).insert(pya.Text('EXACT_ORIGINAL_PIN',pya.Trans(1450,2600)))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));original.write(str(source/'parent.gds'))
    for name in ('intended-parent.cir','source-intended-parent.cir','source-decoder.cir','project.json'):
        (source/name).write_bytes(('original-bytes:'+name).encode())
    ctx=SimpleNamespace(source=source,native=tmp_path/'native26',readback=tmp_path/'read26',rules=tmp_path/'rules26',
        record={'artifact_id':'fixture_parent26','source_binding':{'design_revision_id':8},'occurrences':[]},original={'request_binding':{'request_id':'actual_fixture_request'}},check=lambda:None)
    geometry=(original,top,data[1],data[0],data[3],[0,0,14,9]);out=tmp_path/'new'
    with pytest.raises(ValueError,match='differ from its baseline parent artifact'):
        subject._write(ctx,out,'fixture_parent26',control,geometry,proposal)
    assert not out.exists()
    record=subject._write(ctx,out,'fixture_route27',control,geometry,proposal)
    assert record['status']=='generated_unqualified'
    current=pya.Layout();current.read(str(out/'parent.gds'))
    subject.selector._preserved(original,current,top.name,record['installed'],owned_cell=subject.CELL)
    for name in ('intended-parent.cir','source-intended-parent.cir','source-decoder.cir','project.json'):
        assert (out/name).read_bytes()==(source/name).read_bytes()
    current.cell('immutable_source_master').shapes(current.layer(31,0)).insert(pya.Box(0,0,1,1))
    with pytest.raises(ValueError):subject.selector._preserved(original,current,top.name,record['installed'],owned_cell=subject.CELL)


@pytest.mark.parametrize('where',['source','nested_native','duplicate_native'])
def test_native_namespace_cannot_alias_any_current_or_future_source(tmp_path,where):
    rows=[dict(name=n,control=c,source=str(tmp_path/n),artifact_id='case_'+n) for n,c in zip(subject.NAMES,subject.CONTROLS)]
    destinations={n:str(tmp_path/('native_'+n)) for n in subject.NAMES}
    assert len(subject._native_destinations(rows,destinations,new=True))==5
    if where=='source':destinations['positive']=rows[-1]['source']
    if where=='nested_native':destinations['positive']=str(tmp_path/'sel_via1'/'child')
    if where=='duplicate_native':destinations['sel_via1']=destinations['positive']
    with pytest.raises(ValueError):subject._native_destinations(rows,destinations,new=True)
