"""Synthetic geometry and graph controls; actual PDK/native runs are separate."""
from copy import deepcopy
from decimal import Decimal
import pytest

from metaclaw_solvers.rfic_array import physical_parallel_access as access
from metaclaw_solvers.rfic_array import extraction_parallel_fixtures as fixtures


@pytest.fixture
def specimen(monkeypatch):
    pya=pytest.importorskip('pya')
    values={k:Decimal(v) for k,v in {'Vn_a':'.19','Vn_b':'.22','Vn_c':'.005',
        'Vn_c1':'.05','Mn_a':'.20','Mn_b':'.21','Mn_c':'.005'}.items()}
    monkeypatch.setattr(access,'_rules',lambda source:(values,{'synthetic':True}))
    def make(fingers):
        layout=pya.Layout();layout.dbu=.005;cell=layout.create_cell('MOS')
        for index in range(fingers+1):
            y=31+104*index
            cell.shapes(layout.layer(10,0)).insert(pya.Box(10,y-20,990,y+20))
        cell.shapes(layout.layer(8,0)).insert(pya.Box(-100,-100,-50,1200))
        cell.shapes(layout.layer(63,0)).insert(pya.Text('rfnmos',pya.Trans(500,1200)))
        pins=[{'terminal':'S','anchor_um':[2.5,.155]},
              {'terminal':'D','anchor_um':[2.5,.675]}]
        return pya,layout,cell,pins
    return make


@pytest.mark.parametrize('fingers',[2,8])
def test_access_adds_only_approved_layers_and_missing_cut_is_exact(specimen,fingers):
    pya,layout,cell,pins=specimen(fingers)
    original=pya.Region(cell.begin_shapes_rec(layout.layer(10,0)))
    m1=str(list(cell.shapes(layout.layer(8,0)).each()))
    positive=access.apply(layout,cell,pdk_source='synthetic',fingers=fingers,pins=pins)
    assert positive['via_count']==fingers+1 and not positive['physical_rf_qualified']
    assert (original-pya.Region(cell.begin_shapes_rec(layout.layer(10,0)))).is_empty()
    assert str(list(cell.shapes(layout.layer(8,0)).each()))==m1
    assert [s.text.string for s in cell.shapes(layout.layer(63,0)).each()]==['rfnmos']
    _,other,negative,other_pins=specimen(fingers)
    report=access.apply(other,negative,pdk_source='synthetic',fingers=fingers,pins=other_pins,omit_last_via=True)
    assert report['via_count']==fingers
    for pair in ((10,0),(30,0)):
        a=pya.Region(cell.begin_shapes_rec(layout.layer(*pair)))
        b=pya.Region(negative.begin_shapes_rec(other.layer(*pair)))
        assert (a^b).is_empty()
    cuts=pya.Region(cell.begin_shapes_rec(layout.layer(29,0)))
    removed=cuts-pya.Region(negative.begin_shapes_rec(other.layer(29,0)))
    assert removed.count()==1 and removed.area()==38*38


@pytest.mark.parametrize('defect',['existing_m3','anchor','strip_count','pitch'])
def test_wrong_source_geometry_is_refused_before_access_mutation(specimen,defect):
    pya,layout,cell,pins=specimen(8)
    if defect=='existing_m3':cell.shapes(layout.layer(30,0)).insert(pya.Box(0,0,100,100))
    if defect=='anchor':pins[0]['anchor_um']=[2.5,.675]
    if defect=='strip_count':cell.shapes(layout.layer(10,0)).insert(pya.Box(10,1100,990,1140))
    if defect=='pitch':
        layout.clear_layer(layout.layer(10,0))
        for i in range(9):cell.shapes(layout.layer(10,0)).insert(pya.Box(10,11+i*80,990,51+i*80))
    with pytest.raises(ValueError):access.apply(layout,cell,pdk_source='synthetic',fingers=8,pins=pins)


def test_unsafe_grid_and_boolean_finger_count_fail_before_candidate_write(specimen):
    pya,layout,cell,pins=specimen(8)
    with pytest.raises(ValueError,match='two/eight'):
        access.apply(layout,cell,pdk_source='synthetic',fingers=True,pins=pins)
    layout.dbu=.003
    with pytest.raises(ValueError,match='off source grid'):
        access.apply(layout,cell,pdk_source='synthetic',fingers=8,pins=pins)
    assert pya.Region(cell.begin_shapes_rec(layout.layer(29,0))).is_empty()
    assert pya.Region(cell.begin_shapes_rec(layout.layer(30,0))).is_empty()


def test_fixture_adapter_reuses_admitted_anchors_after_native_label_annotation(specimen,monkeypatch):
    """Base preparation adds label copies; never rediscover already bound pins."""
    from metaclaw_solvers.rfic_array import physical_components
    pya,layout,cell,pins=specimen(8)
    anchors={}
    for pin in pins:
        point=[round(coordinate/layout.dbu) for coordinate in pin['anchor_um']]
        for layer in ((63,0),(8,25)):
            cell.shapes(layout.layer(*layer)).insert(pya.Text(pin['terminal'],pya.Trans(*point)))
        anchors[pin['terminal']]={'pin_name':pin['terminal'],'point_dbu':point,
            'polygon_um':[],'authority':{'kind':'synthetic_admitted_anchor'}}
    def forbid_rediscovery(*args,**kwargs):
        raise AssertionError('Annotated fixture must not rerun production pin discovery')
    monkeypatch.setattr(physical_components,'_mos_pins',forbid_rediscovery)
    result=fixtures._apply(layout,cell,{'anchors':anchors},'rfnmos_ng8_w40',False,'synthetic')
    assert result['parallel_access']['via_count']==9
    assert result['base_source_generation']['anchors']==anchors


def graph():
    devices=[{'family':'rfnmos','parameters':{'W':5,'L':.13},
              'terminals':{'S':'s','D':'d','G':'g','B':'b'}} for _ in range(8)]
    return devices,{'s':['S'],'d':['D'],'g':['G'],'b':['BODY'],'open':[]}


def test_repaired_positive_keeps_original_intended_parallel_expectation():
    oracle=fixtures.frozen_oracle(fixtures.fixture_id('rfnmos_ng8_w40'))
    assert oracle['intended_reference_lines']==oracle['base_intended_oracle']['intended_reference_lines']
    devices,names=graph()
    result=fixtures.evaluate_observation(oracle,devices=devices,net_names=names,execution='completed',comparison='not_requested')
    assert result['assertion']=='PASS' and result['intended_circuit_verdict']=='PASS'
    assert not result['physical_qualified']
    devices[-1]['terminals']['S']='open'
    assert fixtures.evaluate_observation(oracle,devices=devices,net_names=names,execution='completed',comparison='not_requested')['assertion']=='FAIL'


def test_missing_endpoint_is_defect_detection_pass_but_intended_circuit_fail():
    oracle=fixtures.frozen_oracle(fixtures.fixture_id('rfnmos_ng8_w40',True))
    devices,names=graph();devices[-1]['terminals']['S']='open'
    result=fixtures.evaluate_observation(oracle,devices=devices,net_names=names,execution='completed',comparison='not_requested')
    assert result['assertion']=='PASS' and result['defect_observed']
    assert result['intended_circuit_verdict']=='FAIL' and not result['physical_qualified']
    devices[0]['parameters']['W']=4
    assert fixtures.evaluate_observation(oracle,devices=devices,net_names=names,execution='completed',comparison='not_requested')['assertion']=='FAIL'


def test_negative_does_not_accept_two_disconnections_or_good_geometry():
    oracle=fixtures.frozen_oracle(fixtures.fixture_id('rfnmos_ng8_w40',True))
    devices,names=graph()
    assert fixtures.evaluate_observation(oracle,devices=devices,net_names=names,execution='completed',comparison='not_requested')['assertion']=='FAIL'
    devices[-1]['terminals']['S']='open';devices[0]['terminals']['D']='open2';names['open2']=[]
    assert fixtures.evaluate_observation(oracle,devices=devices,net_names=names,execution='completed',comparison='not_requested')['assertion']=='FAIL'


def test_unchanged_oracle_and_unknown_adapter_variant_are_not_silently_accepted(tmp_path):
    oracle=fixtures.frozen_oracle(fixtures.fixture_id('rfnmos_ng8_w40'));oracle['expected_parameters_native']['W']='4'
    with pytest.raises(ValueError):fixtures.validate_oracle(oracle)
    from metaclaw_solvers.rfic_array.physical_components import build_phase_cell
    destination=tmp_path/'must-not-be-created'
    with pytest.raises(ValueError,match='variant'):
        build_phase_cell({},destination,pdk_source='unused',access_variant='invented')
    assert not destination.exists()
