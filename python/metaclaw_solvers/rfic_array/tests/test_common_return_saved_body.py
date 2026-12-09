"""Synthetic full-population saved-stage tests; never native evidence.

The reviewed IHP rfmos_model_mapping.lvs renames RF MOS to base classes and
sets rfmode=1. The four ordinary NMOS/PMOS of two buffers retain rfmode=0.
"""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import driver_common_return as subject


def saved_inventory():
    devices=[]
    for family,count,mode,body in [('sg13_lv_nmos',40,1,'phase_rf_body'),
        ('rhigh',8,None,'phase_resistor_body'),('sg13_lv_nmos',4,0,'vss'),
        ('sg13_lv_pmos',4,0,'driver_vdd')]:
        for i in range(count):
            if family=='rhigh':
                params=[dict(name='W',value=2.,unit='um'),dict(name='L',value=1.33,unit='um')]
                terms=[('rhigh_1','sel'),('rhigh_2','sel_n'),('rhigh_sub',body)]
            else:
                params=[dict(name='L',value=.13,unit='um'),dict(name='W',value=5. if mode else .74,unit='um'),
                    dict(name='rfmode',value=float(mode),unit='unknown')]
                terms=[('S','gnd' if mode else body),('G','sel_n'),('D','sel'),('B',body)]
            devices.append(dict(id='synthetic.'+str(len(devices)),family=family,parameters=params,
                terminals=[dict(role=r,net_id=n) for r,n in terms]))
    return dict(dbu_um=.001,devices=devices)


def _poly(x,y,w=1000,h=1000):
    return dict(outer_dbu=[[x,y],[x+w,y],[x+w,y+h],[x,y+h]],holes_dbu=[])


def assessment_case(gap=False):
    def region(poly,net):return dict(net_id=net,native_layer_symbol='metal1_con',polygons=[poly])
    old=[region(_poly(0,0),'vss'),region(_poly(4000,0),'gnd')]
    for i,net in enumerate(('phase_rf_body','phase_resistor_body','driver_vdd','sel','sel_n')):
        old.append(region(_poly(i*2000,3000),net))
    original=dict(saved_inventory=saved_inventory(),native_regions=old)
    saved=deepcopy(original['saved_inventory']);regions=deepcopy(old)
    if not gap:
        for r in regions:
            if r['net_id'] in ('vss','gnd'):r['net_id']='joined'
        for d in saved['devices']:
            for t in d['terminals']:
                if t['net_id'] in ('vss','gnd'):t['net_id']='joined'
    segments=[(1000,1000,'vss'),(3000,1000,'gnd')] if gap else [(1000,3000,'joined')]
    installed=[]
    for i,(x,w,net) in enumerate(segments):
        poly=_poly(x,0,w);regions.append(region(poly,net))
        installed.append(dict(id='wire'+str(i),layer_id='gds:8:0',
            outer_um=[[a*.001,b*.001] for a,b in poly['outer_dbu']],holes_um=[]))
    record=dict(status='generated_common_return',wire_gap=gap,port_mapping=deepcopy(subject.PORT_MAPPING),
        endpoints=[dict(id=k,native_net_id=n) for k,n in zip(subject.ENDPOINTS,('vss','gnd'))],
        plan=dict(installed=installed))
    return record,original,saved,regions


@pytest.mark.parametrize('gap',[False,True])
def test_complete_renamed_inventory_retains_phase_and_driver_body_roles(gap):
    pytest.importorskip('pya')
    args=assessment_case(gap);before=deepcopy(args)
    result=subject.assess(*args)
    assert result['expected_topology_observed'] and result['device_count']==56
    assert args==before
    assert all(result[k] is False for k in ('body_access_verified','external_ground_connected','physical_qualified','rf_qualified','parent_adopted'))


@pytest.mark.parametrize('endpoint',['vss','gnd'])
@pytest.mark.parametrize('gap',[False,True])
def test_renamed_rf_body_on_return_is_refused_even_when_resistor_body_separate(endpoint,gap):
    pytest.importorskip('pya')
    record,original,saved,regions=assessment_case(gap)
    # Preserve the body relation across source/current records. A generic
    # partition-preservation check alone would accept this forbidden source.
    original['saved_inventory']['devices'][0]['terminals'][-1]['net_id']=endpoint
    saved['devices'][0]['terminals'][-1]['net_id']=endpoint if gap else 'joined'
    assert original['saved_inventory']['devices'][40]['terminals'][-1]['net_id']=='phase_resistor_body'
    with pytest.raises(ValueError,match='Phase SUBSTRATE'):
        subject.assess(record,original,saved,regions)


@pytest.mark.parametrize('mutation',['missing_mode','unknown_mode','boolean_mode','nan_mode','duplicate_mode',
    'wrong_unit','raw_alias','rf_pmos','wrong_population','missing_body','duplicate_body','null_body','duplicate_id','missing_device'])
@pytest.mark.parametrize('stage',['original','current'])
def test_unreviewed_saved_stage_inventory_is_refused_before_correspondence(mutation,stage,monkeypatch):
    args=assessment_case();inventory=args[1]['saved_inventory'] if stage=='original' else args[2];d=inventory['devices'][0]
    mode=d['parameters'][-1]
    if mutation=='missing_mode':d['parameters'].pop()
    elif mutation=='unknown_mode':mode['value']=2
    elif mutation=='boolean_mode':mode['value']=True
    elif mutation=='nan_mode':mode['value']=float('nan')
    elif mutation=='duplicate_mode':d['parameters'].append(deepcopy(mode))
    elif mutation=='wrong_unit':mode['unit']='1'
    elif mutation=='raw_alias':d['family']='rfnmos'
    elif mutation=='rf_pmos':d['family']='sg13_lv_pmos'
    elif mutation=='wrong_population':mode['value']=0
    elif mutation=='missing_body':d['terminals'].pop()
    elif mutation=='duplicate_body':d['terminals'].append(deepcopy(d['terminals'][-1]))
    elif mutation=='null_body':d['terminals'][-1]['net_id']=None
    elif mutation=='duplicate_id':d['id']=inventory['devices'][1]['id']
    else:inventory['devices'].pop()
    def forbidden(*a,**k):pytest.fail('Invalid saved inventory reached polygon/correspondence work')
    monkeypatch.setattr(subject.parent,'_map_conductors',forbidden)
    with pytest.raises(ValueError):subject.assess(*args)


def test_current_rf_body_on_return_is_explicit_failure_with_rhigh_still_separate():
    pytest.importorskip('pya')
    args=assessment_case();args[2]['devices'][0]['terminals'][-1]['net_id']='joined'
    report=subject.assess(*args)
    assert not report['expected_topology_observed']
    assert 'PHASE_BODY_ON_LOCAL_RETURN' in {d['code'] for d in report['diagnostics']}
    assert args[2]['devices'][40]['terminals'][-1]['net_id']=='phase_resistor_body'


def test_retained_actual20_shared_saved_body_identity_blocks_without_claiming_metal_short(monkeypatch):
    """Read retained JSON only; the second endpoint below is explicitly synthetic.

    This proves the conservative source admission block from the real inventory,
    not a native query, finite-metal short, substrate access or GND identity.
    """
    import json
    from pathlib import Path
    repo=Path(__file__).resolve().parents[4]
    pointer=repo/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Retained campaign pointer unavailable')
    path=Path(pointer.read_text().strip())/'driver-output-access-readback-20/positive-native-observation.json'
    if not path.is_file():pytest.skip('Retained actual20 JSON unavailable')
    original=json.loads(path.read_text(encoding='utf-8'))
    saved=original['saved_inventory'];body=subject._phase_body_nets(saved)
    base=[]
    for d in saved['devices']:
        modes=[p['value'] for p in d['parameters'] if p['name']=='rfmode']
        if d['family']=='sg13_lv_nmos' and modes==[0.]:
            base.append({t['role']:t['net_id'] for t in d['terminals']})
    assert len(base)==4 and {d['B'] for d in base}=={'saved.c0.n1'}
    assert {d['S'] for d in base}=={'saved.c0.n1'} and body=={'saved.c0.n1'}
    record=dict(status='generated_common_return',wire_gap=False,port_mapping=deepcopy(subject.PORT_MAPPING),
        endpoints=[dict(id=k,native_net_id=n) for k,n in zip(subject.ENDPOINTS,('saved.c0.n1','SYNTHETIC_UNBOUND_GND'))])
    def forbidden(*a,**k):pytest.fail('Body-scope blocked source reached geometry inference')
    monkeypatch.setattr(subject.parent,'_map_conductors',forbidden)
    with pytest.raises(ValueError,match='Phase SUBSTRATE must remain separate'):
        subject.assess(record,original,deepcopy(saved),[])
