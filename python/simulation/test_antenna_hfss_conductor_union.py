"""No-launch copper union provenance, topology and loss-roster contracts."""
from copy import deepcopy
import math
from types import SimpleNamespace
import pytest
from simulation.adapters.hfss_construction import antenna_conductor_union as u
from simulation.adapters.hfss_construction import antenna_skin_mesh as skin
from simulation.simir.antenna_scene import build_antenna_scene
from metaclaw_core.patch_eng_v2_contract import build_scene
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_background_union import observed_from_boxes


def document(name='D0', model='volume'):
    numerics={'conductor_model':model,'copper_union':'face_connected_v1'}
    if model=='volume':numerics.update(copper_skin_depth_m=1e-6,copper_skin_layers=3,copper_skin_surface_length_m=.0001)
    return build_antenna_scene({'scene':build_scene(name),'candidate':{'id':name,'conductor_ids':[]},
        'hfss_numerics':numerics},
        created_at='2026-10-11T05:00:00.000+00:00')['simir']


def retained(doc):
    value=u.plan(doc); groups=[]
    for g in value['groups']:
        origins=[{'node_id':m['node_id'],'native_name':m['node_id'],'native_id':100+i,
            'material_receipt':{'assignment':m['node_id'],'verified':True,'finite_volume_binding':m['binding']}}
            for i,m in enumerate(g['members'])]
        raw=observed_from_boxes([m['bounds_um'] for m in g['members']],origins[0]['native_name'],100)
        groups.append({'survivor_node_id':g['survivor_node_id'],'survivor_name':origins[0]['native_name'],
            'survivor_id':100,'original_members':origins,'consumed_names':[o['native_name'] for o in origins[1:]],
            'topology':raw,'proof':u.topology.verify_topology([m['bounds_um'] for m in g['members']],raw)})
    return {'schema':u.SCHEMA,'plan':value,'verified':True,'groups':groups}


@pytest.mark.parametrize('name,count',[('D0',39),('C01',38),('C07',40)])
def test_actual_union_preserves_source_and_complete_boundary(name,count):
    doc=document(name); before=deepcopy(doc); value=u.plan(doc)
    assert len(value['groups'])==1 and len(value['groups'][0]['members'])==count
    assert doc==before
    record=retained(doc); assert u.verify_retained(doc,record)==value
    mapping=u.member_map(value)
    built={'antenna_conductor_union':record,'node_object_map':{
        r['node_id']:[mapping.get(r['node_id'],r['node_id'])]
        for r in doc['metadata']['antenna_finite_conductivity']['objects']}}
    assert u.unique_copper_names(doc,built)==['conductor_0','conductor_1']
    assert len(skin.plan(doc))==2 and skin.plan(doc)[1]['united_conductor'] is True
    reduced=u.mesh_document(doc)
    assert len(reduced['studies'][0]['mesh']['local_refinements'])==len(doc['studies'][0]['mesh']['local_refinements'])-count+1
    assert reduced['nodes']==doc['nodes'] and reduced['materials']==doc['materials']
    for m in value['groups'][0]['members']:
        assert all(abs(a-b)<=8*max(math.ulp(a),math.ulp(b)) for a,b in zip(m['bounds_um'],m['raw_source_bounds_um']))


@pytest.mark.parametrize('fault',['overlap','material','edgeonly'])
def test_incompatible_physics_rejects(fault):
    doc=document(); scene=doc['metadata']['canonical_design']['request']['scene']
    if fault=='overlap':scene['conductors'][3]['bounds_m'][2]-=1e-6
    elif fault=='material':
        scene['materials'].append(dict(deepcopy(scene['materials'][-1]),id='other'))
        scene['conductors'][3]['material_id']='other';scene['materials'][-1]['mu_r']=2
    else:
        b=scene['conductors'][3]['bounds_m'];b[2]+=.00005;b[3]+=.00005
    with pytest.raises(ValueError):u.plan(doc)


@pytest.mark.parametrize('fault',['missing_face','wrong_binding','wrong_identity','missing_member'])
def test_incomplete_proof_rejects(fault):
    doc=document(); record=retained(doc); g=record['groups'][0]
    if fault=='missing_face':g['topology']['faces'].pop()
    elif fault=='wrong_binding':g['original_members'][1]['material_receipt']['finite_volume_binding']={}
    elif fault=='wrong_identity':g['survivor_id']=999
    else:g['original_members'].pop()
    with pytest.raises(ValueError):u.verify_retained(doc,record)


def test_native_mm_conversion_is_explicit(monkeypatch):
    raw=observed_from_boxes([[0,0,0,1,2,3]])
    monkeypatch.setattr(u.topology,'observe_native',lambda *_:raw)
    hfss=SimpleNamespace(oeditor=SimpleNamespace(GetModelUnits=lambda:'mm'))
    got,original=u.observe_um(hfss,'x')
    assert original==raw and got['native_volume_um3']==6e9
    assert got['faces'][0]['area_um2']==raw['faces'][0]['area_um2']*1e6
    assert got['edges']['1']['length_um']==raw['edges']['1']['length_um']*1000


def test_no_union_keeps_historical_coupon_unchanged():
    from simulation.test_antenna_hfss_copper import compiled
    doc=compiled()['simir'];assert u.plan(doc) is None and u.mesh_document(doc) is doc


def test_measurement_aliases_require_proved_exact_native_map():
    doc=document(); proof=retained(doc); mapping=u.member_map(u.plan(doc))
    names={n['id']:[mapping.get(n['id'],n['id'])] for n in doc['nodes']}
    aliases=u.measurement_aliases(doc,names,proof)
    assert len(aliases)==38 and set(aliases.values())=={'conductor_1'}
    assert len({names[n][0] for n in names if n not in aliases})==len(names)-38
    bad=deepcopy(names);bad['conductor_2']=['unrelated']
    with pytest.raises(ValueError,match='measurement alias'):u.measurement_aliases(doc,bad,proof)
    with pytest.raises(ValueError,match='union proof'):u.measurement_aliases(doc,names,{})


@pytest.mark.parametrize('name',['D0','C01','C07'])
def test_surface_union_preserves_thickness_topology_and_unique_loss_roster(name):
    volume=document(name); surface=document(name,'surface_impedance')
    assert surface['metadata']['canonical_design']['request']['scene']==volume['metadata']['canonical_design']['request']['scene']
    assert surface['nodes']==volume['nodes'] and surface['materials']==volume['materials']
    record=retained(surface);u.verify_retained(surface,record)
    mapping=u.member_map(u.plan(surface))
    built={'antenna_conductor_union':record,'node_object_map':{
        row['node_id']:[mapping.get(row['node_id'],row['node_id'])]
        for row in surface['metadata']['antenna_finite_conductivity']['objects']}}
    assert u.unique_copper_names(surface,built)==['conductor_0','conductor_1']
    assert skin.plan(surface)==[]
    copper_ids={row['node_id'] for row in surface['metadata']['antenna_finite_conductivity']['objects']}
    surface_mesh=u.mesh_document(surface)['studies'][0]['mesh']['local_refinements']
    volume_mesh=u.mesh_document(volume)['studies'][0]['mesh']['local_refinements']
    assert all(r.get('inside_selection') is False for r in surface_mesh if r['target'] in copper_ids)
    assert all(r.get('inside_selection',True) is True for r in volume_mesh if r['target'] in copper_ids)
    assert all(m['binding']['model']=='surface_impedance' for g in record['plan']['groups'] for m in g['members'])
    with pytest.raises(ValueError,match='source-bound union'):u.verify_retained(surface,retained(volume))
