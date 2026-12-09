"""Independent synthetic source/circuit/geometry/native-record regressions."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import driver_common_return as subject


def rect(a,b,c,d):return [[a,b],[c,b],[c,d],[a,d]]
def shape(identity,layer,points):return subject.output._plain(identity,layer,points)
def region(s,net):return {'net_id':net,'native_layer_symbol':'metal1_con','polygons':[subject.output._poly(s,.001)]}


def original_circuit(newline=b'\n'):
    return newline.join([
        b'* SYNTHETIC unit fixture; not a retained actual native circuit',
        b'.subckt pc_ch_00 RF_IN RF_OUT SEL SEL_N GND SUBSTRATE',
        b'X1 RF_IN SEL GND SUBSTRATE sg13_lv_nmos w=1e-5 l=1.3e-7',b'.ends pc_ch_00',
        b'* Intended future signal routes only; this parent has NO added interconnect.',
        f'.subckt {subject.parent.TOP} RF_IN RF_OUT CTRL_SEL CTRL_SEL_N VDD_DRIVER VSS_DRIVER GND SUBSTRATE'.encode(),
        f'XDRIVER CTRL_SEL CTRL_SEL_N VDD_DRIVER VSS_DRIVER SEL SEL_N {subject.parent.driver.TOP}'.encode(),
        b'XPHASE RF_IN RF_OUT SEL SEL_N GND SUBSTRATE pc_ch_00',f'.ends {subject.parent.TOP}'.encode(),b''])


@pytest.mark.parametrize('newline',[b'\n',b'\r\n'])
def test_private_common_return_changes_only_explicit_parent_interface(newline):
    before=original_circuit(newline);after=subject.common_return_circuit(before)
    a=before.splitlines();b=after.splitlines();changed=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
    assert changed==[4,5,6] and len(a)==len(b)
    assert b[5].split()[2:]==b'RF_IN RF_OUT CTRL_SEL CTRL_SEL_N VDD_DRIVER GND SUBSTRATE'.split()
    assert b[6].split()[4]==b'GND' and b[7]==a[7]
    assert b[2]==a[2] and b'SUBSTRATE' in b[2]
    assert after.count(newline)==before.count(newline) and before==original_circuit(newline)
    assert subject.PORT_MAPPING=={'VSS_DRIVER':'GND','GND':'GND','SUBSTRATE':'SUBSTRATE'}


@pytest.mark.parametrize('mutation',['duplicate','already_tied','wrong_vss','substrate','wrong_phase','missing_comment'])
def test_private_circuit_refuses_ambiguous_or_already_modified_source(mutation):
    raw=original_circuit()
    if mutation=='duplicate':raw+=raw
    elif mutation=='already_tied':raw=subject.common_return_circuit(raw)
    elif mutation=='wrong_vss':raw=raw.replace(b'VSS_DRIVER',b'VSS_OTHER')
    elif mutation=='substrate':raw=raw.replace(b'GND SUBSTRATE pc_ch_00',b'SUBSTRATE SUBSTRATE pc_ch_00')
    elif mutation=='wrong_phase':raw=raw.replace(b'XPHASE ',b'XUNKNOWN ')
    else:raw=raw.replace(b'* Intended future signal routes only; this parent has NO added interconnect.',b'* unbound')
    with pytest.raises(ValueError):subject.common_return_circuit(raw)


@pytest.fixture
def fixture():
    pytest.importorskip('pya')
    rule={'grid_um':.005,'width_um':.16,'minimum_area_um2':.09,'clearance_um':.6,'control_gap_um':.6,
        'values':{'M1_b':.18},'masks':{'metal1_drw':'gds:8:0','metal1_filler':'gds:8:22','cont_drw':'gds:6:0','via1_drw':'gds:19:0'}}
    faces=[shape('vss','gds:8:0',rect(.5,.78,1.5,1.22)),shape('gnd','gds:8:0',rect(8.5,.86,9.5,1.14))]
    endpoints=[{'id':identity,'native_net_id':net,'faces':[face],'anchor_um':[x,1.]}
        for identity,net,face,x in zip(subject.ENDPOINTS,('vss','gnd'),faces,(1.,9.))]
    return endpoints,faces,[region(s,n) for s,n in zip(faces,('vss','gnd'))],rule


def make_plan(fixture,gap=False):
    ends,shapes,regions,rule=fixture
    result=subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.],wire_gap=gap)
    assert result['status']=='proposed',result
    return result


@pytest.mark.parametrize('gap',[False,True])
def test_actual_hard_metal_union_and_source_preserving_control(fixture,gap):
    import pya
    plan=make_plan(fixture,gap);old=pya.Region();wire=pya.Region()
    for s in fixture[1]:old+=subject.output._region(s,.001)
    for s in plan['installed']:wire+=subject.output._region(s,.001)
    assert (old+wire).merged().count()==(2 if gap else 1)
    assert (old-(old+wire)).is_empty() and (subject.output._region(plan['gap'],.001)&old).is_empty()
    assert plan['added_cuts']==0 and plan['expected_old_net_union']==([] if gap else ['vss','gnd'])


@pytest.mark.parametrize('mutation',['wrong_pin','same_net','no_faces','wrong_layer','ambiguous','partial','no_mask','anchor'])
def test_return_plan_needs_complete_source_faces_not_net_labels(fixture,mutation):
    ends,shapes,regions,rule=deepcopy(fixture)
    if mutation=='wrong_pin':ends[0]['id']='control_driver_ch_00.VDD'
    elif mutation=='same_net':ends[1]['native_net_id']='vss'
    elif mutation=='no_faces':ends[0]['faces']=[]
    elif mutation=='wrong_layer':ends[0]['faces'][0]['layer_id']='gds:1:0'
    elif mutation=='ambiguous':regions.append(dict(deepcopy(regions[0]),net_id='well'))
    elif mutation=='partial':regions[0]['polygons'][0]['outer_dbu'][0][0]+=1
    elif mutation=='no_mask':shapes.pop()
    else:ends[0]['anchor_um']=[3.,1.]
    with pytest.raises(ValueError):subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.])


@pytest.mark.parametrize('layer',['gds:8:0','gds:8:22','gds:6:0','gds:19:0'])
def test_return_foreign_cuts_and_metal_block(fixture,layer):
    ends,shapes,regions,rule=deepcopy(fixture);wall=shape('wall',layer,rect(4.8,0.,5.2,4.));shapes.append(wall)
    if layer=='gds:8:0':regions.append(region(wall,'foreign'))
    assert subject.plan(ends,shapes,regions,rule=rule,bounds=[0.,0.,10.,4.])['status']=='blocked'


def native_case(fixture,gap):
    ends,shapes,regions,rule=deepcopy(fixture);proposal=make_plan(fixture,gap);old=deepcopy(regions)
    for i,n in enumerate(('phase_body','driver_vdd','sel','sel_n')):old.append(region(shape(n,'gds:8:0',rect(2+i,3.,2.3+i,3.3)),n))
    devices=[]
    # Match the actual saved-stage vocabulary, including rfmode after native
    # RF-to-base model mapping; do not substitute a raw alias-only population.
    for i in range(56):
        family='rhigh' if 40<=i<48 else 'sg13_lv_pmos' if i>=52 else 'sg13_lv_nmos'
        parameters=[{'name':'L','value':.13,'unit':'um'}]
        if family=='rhigh':terms=[('rhigh_1','sel'),('rhigh_2','sel_n'),('rhigh_sub','phase_body')]
        else:
            parameters.append({'name':'rfmode','value':1. if i<40 else 0.,'unit':'unknown'})
            driver_body='driver_vdd' if i>=52 else 'vss'
            terms=[('D','sel'),('G','sel_n'),('S','gnd' if i<40 else driver_body),('B','phase_body' if i<40 else driver_body)]
        devices.append({'id':f'd{i}','family':family,'parameters':parameters,
            'terminals':[{'role':r,'net_id':n} for r,n in terms]})
    original={'saved_inventory':{'dbu_um':.001,'devices':devices},'native_regions':old};saved=deepcopy(original['saved_inventory']);new=deepcopy(old)
    if not gap:
        for r in new:
            if r['net_id'] in ('vss','gnd'):r['net_id']='joined'
        for d in saved['devices']:
            for t in d['terminals']:
                if t['net_id'] in ('vss','gnd'):t['net_id']='joined'
    for s in proposal['installed']:
        net=('vss' if max(p[0] for p in s['outer_um'])<5 else 'gnd') if gap else 'joined';new.append(region(s,net))
    record={'status':'generated_common_return','wire_gap':gap,'port_mapping':deepcopy(subject.PORT_MAPPING),'endpoints':ends,'plan':proposal}
    return record,original,saved,new


@pytest.mark.parametrize('gap',[False,True])
def test_local_return_only_intended_union_with_driver_body_roles_observed(fixture,gap):
    report=subject.assess(*native_case(fixture,gap))
    assert report['expected_topology_observed'] and not report['diagnostics']
    assert not report['external_ground_connected'] and not report['body_access_verified'] and not report['rf_qualified']


@pytest.mark.parametrize('mutation',['phase_body_endpoint','phase_body_changed','driver_body_changed','selector_merge','count','wire_lost','false_gap','port_mapping'])
def test_return_body_and_original_partition_scope_is_not_blanket_relaxed(fixture,mutation):
    args=list(native_case(fixture,False));r,old,saved,regions=args
    if mutation=='phase_body_endpoint':
        for d in old['saved_inventory']['devices'][:48]:d['terminals'][-1]['net_id']='gnd'
    elif mutation=='phase_body_changed':saved['devices'][0]['terminals'][-1]['net_id']='joined'
    elif mutation=='driver_body_changed':saved['devices'][-1]['terminals'][-1]['net_id']='phase_body'
    elif mutation=='selector_merge':
        for row in regions:
            if row['net_id']=='sel':row['net_id']='joined'
    elif mutation=='count':saved['devices'].pop()
    elif mutation=='wire_lost':regions.pop()
    elif mutation=='false_gap':r['wire_gap']=True
    else:r['port_mapping']['SUBSTRATE']='GND'
    if mutation in ('phase_body_endpoint','port_mapping','count'):
        with pytest.raises(ValueError):subject.assess(*args)
    else:assert not subject.assess(*args)['expected_topology_observed']
