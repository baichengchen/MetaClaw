"""Geometry- and workload-preservation checks for the generated mesh correction."""
import copy

import pytest

from simulation.adapters.hfss_construction.mesh_policy import derive, plan, verify_applied_policy


def source():
    def material(name, epsilon, sigma):
        return {"id": name, "domains": {"em": {key: {"kind": "constant", "value": val}
                for key, val in [("relative_permittivity", epsilon), ("relative_permeability", 1), ("conductivity", sigma)]}}}
    nodes, frames = [], []
    for name, size, center, mat in [("ground", [10, 16, .035], [0, 0, -.0175], "copper"),
                                    ("substrate", [10, 16, .48], [0, 0, .24], "dielectric"),
                                    ("trace", [10, 1.2, .035], [0, 0, .4975], "copper")]:
        nodes.append({"id": name, "kind": "object", "frame": name,
                      "geometry": {"kind": "box", "parameters": {"size": size}}, "material_slots": [{"material_id": mat}]})
        frames.append({"id": name, "parent": "world", "transform": {"translation": center, "scale": [1,1,1], "rotation": {"kind": "euler_xyz", "value": [0,0,0]}}})
    return {"units": {"length": "mm"}, "nodes": nodes, "frames": frames,
            "materials": [material("copper",1,58e6), material("dielectric",3.55,0)],
            "boundaries": [{"id": "radiation"}], "excitations": [{"id": "port1"}],
            "studies": [{"id": "Setup1", "frequency": {"value":8,"unit":"GHz"},
                         "sweeps": [{"start":{"value":8,"unit":"GHz"}, "stop":{"value":9.2,"unit":"GHz"}, "points":31,"save_fields":True}],
                         "outputs":["E","H","S"], "mesh":{"local_refinements":[
                             {"id":"mesh_"+n,"target":n,"inside_selection":n=="substrate","max_cell_size":{"value":.24 if n=="substrate" else .0175,"unit":"mm"}}
                             for n in ["ground","substrate","trace"]]}}],
            "metadata":{"id":"original","claims":{"converged":False},"assumption_ledger":{"mesh":"old"}}}


def test_thickness_does_not_force_broad_surface_and_dielectric_is_unchanged():
    original=source(); before=copy.deepcopy(original)
    derived,receipt=derive(original)
    assert original==before
    assert len(receipt['operations'])==2
    assert all(op['candidate_mm']==pytest.approx(.12) for op in receipt['operations'])
    assert derived['studies'][0]['mesh']['local_refinements'][1]==original['studies'][0]['mesh']['local_refinements'][1]
    for key in ('nodes','frames','materials','boundaries','excitations'):
        assert derived[key]==original[key]
    a=copy.deepcopy(derived['studies']);b=copy.deepcopy(original['studies'])
    for study in a+b:study.pop('mesh')
    assert a==b
    assert derived['metadata']['id']!=original['metadata']['id']
    assert not receipt['accuracy_verified'] and not receipt['native_verified']


def test_comparison_refinement_halves_lengths_and_is_deterministic():
    a=plan(source());b=plan(source(),refinement=2)
    assert [op['candidate_mm'] for op in b['operations']]==[op['candidate_mm']/2 for op in a['operations']]
    assert derive(source())==derive(source())


def test_applied_policy_is_recomputed_and_cannot_be_claimed_by_metadata():
    item, _ = derive(source())
    verify_applied_policy(item)
    item['studies'][0]['mesh']['local_refinements'][0]['max_cell_size']['value'] *= 2
    with pytest.raises(ValueError): verify_applied_policy(item)


def test_explicit_vacuum_is_supported_but_missing_physics_is_not_defaulted():
    item = source()
    item['materials'].append({'id':'mat_vacuum','name':'vacuum','backend_names':{'hfss':'vacuum','ansys_aedt':'vacuum'},'domains':{'em':{}}})
    assert plan(item)['operations']
    item['materials'][-1]['id'] = 'unknown'
    with pytest.raises((ValueError, KeyError)): plan(item)


def test_narrow_gap_is_retained_as_resolution_limit():
    item=source(); item['frames'][2]['transform']['translation'][2]=.0275
    # Trace bottom .01 mm above ground top: global conservative gap/4 target.
    result=plan(item)
    assert all(op['candidate_mm']==pytest.approx(.0025) for op in result['operations'])


def test_short_cross_section_of_rod_is_not_ignored():
    item=source();item['nodes'][2]['geometry']['parameters']['size']=[10,.035,.035]
    trace=next(op for op in plan(item)['operations'] if op['target']=='trace')
    assert not trace['thin_plate'] and trace['candidate_mm']==pytest.approx(.035/4)


@pytest.mark.parametrize('mutation', ['rotation','scale','frequency','material','inside','refinement'])
def test_unsupported_physics_or_scope_is_rejected(mutation):
    item=source();kw={}
    if mutation=='rotation':item['frames'][0]['transform']['rotation']['value'][0]=1
    if mutation=='scale':item['frames'][0]['transform']['scale'][0]=2
    if mutation=='frequency':item['studies'][0]['frequency']['value']=float('nan')
    if mutation=='material':item['materials'][1]['domains']['em']['relative_permittivity']['kind']='tensor'
    if mutation=='inside':item['studies'][0]['mesh']['local_refinements'][0]['inside_selection']=True
    if mutation=='refinement':kw['refinement']=.5
    with pytest.raises(ValueError):plan(item,**kw)
