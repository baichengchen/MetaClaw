"""Shared definitions retain separate conditional finite-volume assignments."""
from copy import deepcopy
import json

import pytest

from simulation.adapters.hfss_construction import geometry, material_assignment
from simulation.adapters.hfss_construction.backend import load_backend
from simulation.test_hfss_construction_material_assignment_integration import fixture


def document():
    ids=['body_0_0','body_1_0','physical_domain']
    bindings={identity:dict(candidate_id='candidate',node_id=identity,
        canonical_object_id=identity,role='domain' if identity=='physical_domain' else 'conductor') for identity in ids}
    mapping={'mat_material_body_0_0':'mat_material_body_0_0',
             'mat_material_body_1_0':'mat_material_body_0_0',
             'mat_physical_vacuum':'mat_physical_vacuum'}
    materials=[{'id':name} for name in dict.fromkeys(mapping.values())]
    nodes=[dict(id=identity,geometry={'kind':'box'},material_slots=[{'slot':'body','material_id':
        mapping['mat_physical_vacuum' if identity=='physical_domain' else 'mat_material_'+identity]}]) for identity in ids]
    receipt=dict(schema='metaclaw.rfic60-conditional-material-sharing/1',original_definition_count=3,
        shared_definition_count=2,original_material_id_to_shared_id=mapping,
        exact_nonidentity_definition_fields_preserved=True,geometry_or_material_coefficients_changed=False)
    simir=dict(materials=materials,nodes=nodes,relations=[],metadata=dict(canonical_design={'kind':'rfic60'},
        rfic60_conditional=dict(member='s1-transparent-halo0p5-depth1-v1',purpose='conditional_diagnostic',
            physical_qualification=False,production_admission=False,material_definition_sharing=receipt)))
    return simir,bindings


def test_complete_node_identity_routes_share_definition_without_sharing_binding():
    simir,bindings=document();original=deepcopy(simir)
    routes=geometry.conditional_shared_volume_materials(simir,bindings)
    assert routes['body_0_0']==routes['body_1_0']=='mat_material_body_0_0'
    assert bindings['body_0_0']!=bindings['body_1_0']
    assert simir==original


@pytest.mark.parametrize('fault',['member','qualification','unknown_field','missing_original','wrong_material',
    'wrong_count','boolean_count','extra_definition','missing_node','union'])
def test_unbound_or_changed_sharing_refuses(fault):
    simir,bindings=document();meta=simir['metadata']['rfic60_conditional'];receipt=meta['material_definition_sharing']
    if fault=='member':meta['member']='other'
    elif fault=='qualification':meta['physical_qualification']=True
    elif fault=='unknown_field':receipt['other']=True
    elif fault=='missing_original':receipt['original_material_id_to_shared_id'].pop('mat_material_body_1_0')
    elif fault=='wrong_material':simir['nodes'][1]['material_slots'][0]['material_id']='mat_physical_vacuum'
    elif fault=='wrong_count':receipt['shared_definition_count']=3
    elif fault=='boolean_count':receipt['shared_definition_count']=True
    elif fault=='extra_definition':simir['materials'].append({'id':'unbound'})
    elif fault=='missing_node':simir['nodes'].pop()
    else:simir['relations']=[{'kind':'unite'}]
    with pytest.raises(ValueError):geometry.conditional_shared_volume_materials(simir,bindings)


def test_nonconditional_route_has_no_sharing_exception():
    simir,bindings=document();simir['metadata'].pop('rfic60_conditional')
    assert geometry.conditional_shared_volume_materials(simir,bindings) is None


def test_assignment_uses_exact_individual_binding_and_preserves_finite_metal_inside():
    app,obj,context=fixture()
    receipt=[]
    binding=dict(candidate_id='original',node_id='body_1_0',canonical_object_id='metal1',role='conductor')
    assign=geometry.box_material_assigner(app,load_backend(),context,receipt,
        finite_volume_materials={'mat_copper':binding},require_finite_volume_material=True)
    assert assign(app,obj,'mc_copper_nominal') is True
    assert receipt[0]['finite_volume_binding']==binding and receipt[0]['solve_inside'] is True
    assert receipt[0]['source_material_id']=='mat_copper'


def test_wrong_object_material_cannot_fall_back_to_generic_assignment():
    app,obj,context=fixture()
    assign=geometry.box_material_assigner(app,load_backend(),context,[],
        finite_volume_materials={'other_material':{}},require_finite_volume_material=True)
    with pytest.raises(ValueError,match='exact finite-volume object'):
        assign(app,obj,'mc_copper_nominal')
    assert app.oeditor.calls==[]


def routing_document(monkeypatch):
    from metaclaw_solvers.rfic_inverse import hfss60_conditional_native, routing_interface60
    simir, bindings = document()
    meta = simir['metadata']['rfic60_conditional']
    meta.update(member=routing_interface60.MEMBER_V2, original_pdk_root='D:/explicit-original-pdk')
    descriptor = dict(member=meta['member'], source_scene={'candidate_id': 'exact-routing-root'})
    calls = []
    def source(actual, *, reconstruct):
        assert actual is simir and reconstruct is False
        calls.append('closed_native_source')
        return {'conditional_binding_json': json.dumps({'conditional_interface': descriptor})}
    def interface(actual, scene, *, pdk_root):
        assert actual == descriptor and scene == descriptor['source_scene']
        assert pdk_root == meta['original_pdk_root']
        calls.append('canonical_routing_interface')
    monkeypatch.setattr(hfss60_conditional_native, 'validate_input', source)
    monkeypatch.setattr(routing_interface60, 'validate_routing_interface', interface)
    return simir, bindings, calls


def test_routing_material_exception_replays_closed_source_and_explicit_pdk(monkeypatch):
    simir, bindings, calls = routing_document(monkeypatch)
    original = deepcopy(simir)
    routes = geometry.conditional_shared_volume_materials(simir, bindings)
    assert calls == ['closed_native_source', 'canonical_routing_interface']
    assert len(routes) == 3 and routes['body_0_0'] == routes['body_1_0']
    assert simir == original


@pytest.mark.parametrize('gate', ['native_source', 'routing_interface'])
def test_routing_source_or_descriptor_refusal_precedes_material_sharing(monkeypatch, gate):
    from metaclaw_solvers.rfic_inverse import hfss60_conditional_native, routing_interface60
    simir, bindings, calls = routing_document(monkeypatch)
    def refuse(*args, **kwargs):
        raise ValueError('changed original source')
    target, name = ((hfss60_conditional_native, 'validate_input') if gate == 'native_source'
                    else (routing_interface60, 'validate_routing_interface'))
    monkeypatch.setattr(target, name, refuse)
    with pytest.raises(ValueError, match='changed original source'):
        geometry.conditional_shared_volume_materials(simir, bindings)
    assert calls == ([] if gate == 'native_source' else ['closed_native_source'])
