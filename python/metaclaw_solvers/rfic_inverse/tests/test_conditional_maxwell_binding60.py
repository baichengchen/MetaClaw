"""Binding consumer controls; manufactured mesh results are not native proof."""
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import conditional_material_contacts60 as subject
from metaclaw_solvers.rfic_inverse import conditional_mesh60 as mesh_module
from metaclaw_solvers.rfic_inverse.conditional_interface60 import compile_conditional_interface


@pytest.fixture(scope='module')
def original():
    with gzip.open(Path(__file__).parent/'fixtures/conditional_s1_source.json.gz', 'rt') as f:
        scene = json.load(f)
    descriptor = compile_conditional_interface(scene)
    contract = subject.compile_contact_contract(descriptor, scene, frequency_hz=60e9)
    return scene, descriptor, contract


@pytest.fixture
def bound_case(monkeypatch, original):
    scene, descriptor, contract = deepcopy(original)
    raw = dict(nodes_um=np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], float),
               tetrahedra=np.array([[0,1,2,3]], np.int64),
               surface_triangles=np.array([[0,1,2]], np.int64))
    arrays = dict(nodes_m=raw['nodes_um']*1e-6, tetrahedra=raw['tetrahedra'],
        cell_region_codes=np.zeros(1, np.int32), outer_radiation_triangles=raw['surface_triangles'],
        outer_radiation_owner_cells=np.zeros(1, np.int64),
        outer_radiation_outward_normals=np.array([[0.,0.,-1.]]))
    finite = {'cap:'+c['id']: {} for c in contract['contacts']}
    finite.update({'source:'+s['id']: {} for s in contract['sources']})
    for name in finite:
        finite[name] = dict(triangles=raw['surface_triangles'], triangle_tags=np.array([1], np.int64),
            cad_surface_tags=np.array([1], np.int32), owner_cells=np.array([[0,0]], np.int64),
            nodes=np.array([0,1,2], np.int64))
    mesh = dict(arrays=arrays, finite_face_arrays=finite, region_ids=['diagnostic_material'],
        region_catalog={'diagnostic_material': dict(role='semiconductor', epsilon_F_m=2e-11,
            mu_H_m=1e-6, sigma_S_m=3.)}, counts={'tetrahedra':1},
        volume_checks=[], original_contributor_checks=[], surface_checks=[], finite_faces=[],
        exterior_checks=[], minimum_determinant_over_diameter_cubed=.2)
    calls = []
    def validate(*args, **kw):
        calls.append((args, kw))
        assert args[0] is raw and args[2] is contract and args[3] is descriptor and args[4] is scene
        return mesh
    monkeypatch.setattr(mesh_module, 'validate_mesh', validate)
    return raw, {}, contract, descriptor, scene, mesh, calls


def bind(case, **kwargs):
    return subject.bind_candidate_mesh(*case[:5], memory_budget_bytes=kwargs.pop('budget', 2**30), **kwargs)


def test_binding_calls_original_geometry_reader_and_keeps_all_physical_roles(bound_case):
    output = bind(bound_case)
    call = bound_case[-1][0]
    assert call[1]['policy']['profile'] == mesh_module.FULL_S1_PROFILE
    assert call[1]['policy']['memory_budget_bytes'] < 2**30
    assert len(output['contact_ids']) == 26 and len(output['source_ids']) == 16
    assert len(output['finite_face_arrays']) == 42 and len(output['compact_devices']) == 6
    assert output['polynomial_order'] is None and output['exterior'] == 'radiation'
    assert output['incidence_rank'] == 16
    for key in ('source_load_rank_verified', 'current_rank_verified', 'maxwell_execution',
                'physical_interface_qualified', 'production_admission', 'boundary_operator_applied'):
        assert output[key] is False
    np.testing.assert_array_equal(output['source_incidence'], bound_case[3]['source_incidence'])
    for name, expected in [('epsilon_F_m', 2e-11), ('mu_H_m', 1e-6), ('sigma_S_m', 3.)]:
        np.testing.assert_array_equal(output['coefficients'][name], [expected])


def test_owned_arrays_and_metadata_do_not_mutate_original_inputs(bound_case):
    output = bind(bound_case)
    for value in list(output['arrays'].values()) + list(output['coefficients'].values()) + [output['source_incidence']]:
        assert not value.flags.writeable
    for row in output['finite_face_arrays'].values():
        assert all(not v.flags.writeable for v in row.values())
    bound_case[0]['tetrahedra'][0,0] = 3
    assert output['arrays']['tetrahedra'][0,0] == 0
    output['contacts'][0]['id'] = 'changed-copy'
    assert bound_case[2]['contacts'][0]['id'] != 'changed-copy'
    assert bound_case[0]['tetrahedra'].flags.writeable


def test_byte_refusal_precedes_original_geometry_reader(bound_case):
    with pytest.raises(MemoryError, match='Combined'):
        bind(bound_case, budget=1024)
    assert bound_case[-1] == []


@pytest.mark.parametrize('budget', [True, 0, -1, 8*2**30+1, 1.5])
def test_closed_binding_budget(bound_case, budget):
    with pytest.raises(ValueError):
        bind(bound_case, budget=budget)
    assert bound_case[-1] == []


def test_original_mesh_failure_propagates_without_ready_flag_substitution(bound_case, monkeypatch):
    def fail(*args, **kw):
        raise ValueError('Original contributor lost')
    monkeypatch.setattr(mesh_module, 'validate_mesh', fail)
    with pytest.raises(ValueError, match='Original contributor lost'):
        bind(bound_case)


@pytest.mark.parametrize('change', ['missing_face', 'source_order', 'incidence_sign', 'cycle'])
def test_complete_roles_and_original_polarity_are_required(bound_case, change):
    if change == 'missing_face':
        bound_case[5]['finite_face_arrays'].pop('source:RF_IN')
    elif change == 'source_order':
        bound_case[2]['sources'].reverse()
    elif change == 'incidence_sign':
        bound_case[3]['source_incidence'][0][0] *= -1
    else:
        first, second = bound_case[2]['sources'][:2]
        second['negative_contact'] = first['negative_contact']
        second['positive_contact'] = first['positive_contact']
    with pytest.raises(ValueError):
        bind(bound_case)
