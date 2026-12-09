"""Adversarial BEOL graph tests, not foundry device-extractor qualification."""
import pytest
from metaclaw_solvers.rfic_array import process_routing as routing
from metaclaw_solvers.rfic_array.tests.test_process_routing import rectangle,pin,stack,audit


@pytest.fixture(autouse=True)
def geometry_api():pytest.importorskip('pya')


@pytest.mark.parametrize('partial_face',['upper','both'])
def test_incomplete_via_cannot_merge_declared_net_islands(partial_face):
    bottom=rectangle('bottom',8,x1=1 if partial_face=='both' else 2)
    top=rectangle('top',10,x1=1)
    result=audit([bottom,top,rectangle('cut',19,.7,.7,1.3,1.3)],
        [pin('lower','M1','SIGNAL',.1,.1,.4,.4),pin('upper','M2','SIGNAL',.1,.1,.4,.4)])
    assert result['via_continuity'][0]['continuity']=='incomplete_face_coverage'
    assert result['nets'][0]['status']=='open'
    assert len(result['nets'][0]['conductive_group_ids'])==2


def test_via_intersecting_undeclared_intermediate_metal_does_not_admit_bridge():
    data=stack();data['layers'].append({'id':'process:interior','name':'interior','gds_layer':12,
        'datatype':0,'role':'conductor','z_min_m':1.25e-6,'thickness_m':.25e-6})
    result=routing.audit_geometry(data,[rectangle('bottom',8),rectangle('top',10),
        rectangle('interior',12),rectangle('cut',19,.7,.7,1.3,1.3)],
        [pin('a','M1','SIGNAL'),pin('b','M2','SIGNAL')],geometry_precision_m=1e-9)
    assert result['nets'][0]['status']=='open'
    assert result['via_continuity'][0]['continuity']!='both_faces_covered'


def test_unadmitted_partial_via_preserves_possible_signal_return_short():
    result=audit([rectangle('ground',8),rectangle('signal',10,x1=1),rectangle('cut',19,.7,.7,1.3,1.3)],
        [pin('gnd','M1','0',.1,.1,.4,.4),pin('sig','M2','RF',.1,.1,.4,.4)])
    assert result['via_continuity'][0]['conductive_union_admitted'] is False
    assert result['possible_unadmitted_via_joins'][0]['net_labels']==['0','RF']
    assert result['qualification']['device_aware_extractor']=='NOT_EXECUTED'


def test_same_name_or_global_looking_label_cannot_join_separated_root_conductors():
    for name in ('SIGNAL','sub!','SUBSTRATE','0'):
        result=audit([rectangle('a',8),rectangle('b',8,4,0,6,2)],
            [pin('a','M1',name),pin('b','M1',name,4.5,.5,5.5,1.5)])
        assert result['nets'][0]['status']=='open'


def test_missing_declared_body_contact_is_not_nearest_metal_or_implicit_ground():
    result=audit([rectangle('device_source',8)],
        [pin('Q.source','M1','0'),pin('Q.body','M1','sub!',5,5,6,6)])
    body=next(p for p in result['terminal_contacts'] if p['id']=='Q.body')
    assert body['contact_status']=='missing_or_ambiguous' and body['island_id'] is None
    assert next(n for n in result['nets'] if n['net']=='sub!')['status']=='open'


def test_capacitor_plate_semantics_do_not_create_a_conductive_edge():
    shapes=[rectangle('lower_plate',8),rectangle('upper_plate',10)]
    pins=[pin('C.minus','M1','MINUS'),pin('C.plus','M2','PLUS')]
    separated=audit(shapes,pins)
    assert not separated['unexpected_multinet_groups']
    assert separated['terminal_contacts'][0]['conductive_group_id']!=separated['terminal_contacts'][1]['conductive_group_id']
    shorted=audit(shapes+[rectangle('wrong_plate_bridge',19,.7,.7,1.3,1.3)],pins)
    assert shorted['unexpected_multinet_groups'][0]['net_labels']==['MINUS','PLUS']
    assert shorted['qualification']['lvs'] is False


@pytest.mark.parametrize('device,pins',[('resistor',['1','2']),('transistor',['d','g','s','b'])])
def test_device_identity_does_not_wire_distinct_terminals_or_remove_off_devices(device,pins):
    shapes=[rectangle(device+'.'+name,8,4*i,0,4*i+2,2) for i,name in enumerate(pins)]
    terminals=[]
    for i,name in enumerate(pins):
        record=pin(device+'.'+name,'M1',name,4*i+.5,.5,4*i+1.5,1.5)
        record['device_id']=device;terminals.append(record)
    result=audit(shapes,terminals)
    assert len(result['terminal_contacts'])==len(pins)
    assert len({p['conductive_group_id'] for p in result['terminal_contacts']})==len(pins)
    assert result['qualification']['process_deck_admission']=='UNQUALIFIED'


@pytest.mark.parametrize('transform',[{'rotation_deg':90},{'scale':-1}])
def test_unadmitted_transform_cannot_reuse_old_terminal_coordinates(transform):
    candidate={'components':[{'component_id':'pc_ch_00',**transform}]}
    with pytest.raises(ValueError,match='unscaled translated'):
        routing.audit_component(candidate,'pc_ch_00')
