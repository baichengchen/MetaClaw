"""Input/native geometry checks; no physical RF qualification is claimed."""
from copy import deepcopy

import numpy as np
import pytest

from metaclaw_core.flexible_antenna_contract import default_project
from metaclaw_solvers.flexible_antenna.geometry import BendMap, DemoDimensions
from metaclaw_solvers.flexible_antenna.harp_scene import (
    BINDING_SCHEMA, UnsupportedFlexibleHarpGeometry, build_scene, diagnostic_mesh,
)
from metaclaw_solvers.workspace_geometry import lower_scene


def mesh():
    def axis(extent_mm, step_mm, extra_mm):
        return sorted(set(round(i*step_mm*1e-3, 12) for i in range(-extent_mm//step_mm, extent_mm//step_mm+1))
                      | {x*1e-3 for x in extra_mm})
    return dict(axes_m=dict(x=axis(60, 2, [-32, -29, -1, 1, 29, 32]),
                           y=axis(30, 2, [-6, -1, 1, 6]), z=axis(30, 2, [-.125, .125])), pml_cells=7)


def scene(**kwargs):
    return build_scene(default_project('printed'), 15, mesh=mesh(),
                       boundary=dict(type='open', padding_m=.01), **kwargs)


def test_flat_physical_surfaces_match_existing_material_coordinate_geometry():
    actual = scene()
    dims = DemoDimensions()
    # Independent physical map, rather than reproducing the scene arithmetic.
    left = BendMap(0).coordinates(np.array([[-.029, -.001], [-.001, .001]]), dims.laminate_thickness_m/2)
    right = BendMap(0).coordinates(np.array([[.001, -.001], [.029, .001]]), dims.laminate_thickness_m/2)
    for conductor, points in zip(actual['conductors'], (left, right)):
        np.testing.assert_allclose(conductor['bounds_m'], points.T.ravel(), rtol=0, atol=0)
        assert conductor['kind'] == 'sheet' and conductor['role'] == 'fixed'
    assert actual['dielectrics'][0]['bounds_m'] == [-.032, .032, -.006, .006, -.000125, .000125]
    assert actual['initial_conductor_ids'] == []
    assert len(actual['conductors']) == 2  # No invented ground or PEC across the source.
    binding = actual['provenance']['flexible_harp']
    assert binding['schema'] == BINDING_SCHEMA
    assert binding['physical_project'] == default_project('printed')
    assert not binding['qualified_mom_result_reused']
    assert not binding['source_equivalence_qualified']


def test_named_diagnostic_builder_has_declared_roster_and_no_shared_mutable_state():
    assert diagnostic_mesh() == mesh()
    first = diagnostic_mesh(); first['axes_m']['x'][0] = -99
    assert diagnostic_mesh() == mesh()


def test_source_uses_complete_finite_gap_and_power_conjugate_native_weights():
    actual = scene()
    assert actual['excitations'][0]['amplitude_v'] == 20
    lowered = lower_scene(actual, port_convention='positive_to_negative')
    assert len(lowered['port']['source_edges']) == 6
    assert lowered['port']['orientation_convention'] == 'positive_to_negative'
    # A constant E field integrates to the declared gap voltage despite the
    # series edges and area-weighted parallel columns.
    assert sum(lowered['port']['voltage_weights_m']) == pytest.approx(.002)
    assert all(weight > 0 for weight in lowered['port']['voltage_weights_m'])
    fixed = {tuple(edge) for edge in lowered['fixed_pec_edges']}
    source = {tuple(lowered['design_edges'][i]) for i in lowered['port']['source_edges']}
    assert not fixed & source


# HARP-033: the check that compiled this scene with the Python HARP compiler
# (antenna_evaluation.contract.compile_case, harp.antenna.compile_scene) left
# with that archived solver. The Rust scene worker now compiles the scene; the
# tests here cover what this package still owns: the scene and its lowering.


@pytest.mark.parametrize('model,state,code', [
    ('wire', 15, 'HARP_FLEXIBLE_ROUND_WIRE'),
    ('wire', 0, 'HARP_FLEXIBLE_ROUND_WIRE'),
    ('printed', 0, 'HARP_FLEXIBLE_CURVED_LAMINATE'),
    ('printed', 30, 'HARP_FLEXIBLE_CURVED_LAMINATE'),
])
def test_unsupported_shapes_are_never_replaced(model, state, code):
    with pytest.raises(UnsupportedFlexibleHarpGeometry) as caught:
        build_scene(default_project(model), state, mesh=mesh(), boundary=dict(type='open', padding_m=.01))
    assert caught.value.code == code


def test_caller_mesh_boundary_and_frequency_roster_are_preserved_without_aliasing():
    grid = mesh(); exterior = dict(type='open', padding_m=.013); frequencies = [2e9, 2.4e9, 3e9]
    actual = build_scene(default_project(), 15, mesh=grid, boundary=exterior, frequencies_hz=frequencies)
    expected = deepcopy(actual)
    grid['axes_m']['x'][0] = -99
    exterior['padding_m'] = 99
    frequencies[0] = 1
    assert actual == expected
    assert actual['frequencies_hz'] == [2e9, 2.4e9, 3e9]
    assert actual['boundary']['padding_m'] == .013


@pytest.mark.parametrize('frequencies', [[], None, [3e9, 2e9], [float('nan')], '2.4 GHz'])
def test_invalid_explicit_frequency_rosters_fail(frequencies):
    if frequencies is None:
        assert scene()['frequencies_hz'] == [2.4e9]
    else:
        with pytest.raises(ValueError):
            scene(frequencies_hz=frequencies)


def test_changed_physical_project_does_not_silently_keep_fixed_binding():
    project = default_project(); project['epsilon_r'] = 4
    with pytest.raises(ValueError):
        build_scene(project, 15, mesh=mesh(), boundary=dict(type='open', padding_m=.01))


def test_invalid_state_and_source_touching_pml_are_rejected():
    with pytest.raises(ValueError):
        build_scene(default_project(), True, mesh=mesh(), boundary=dict(type='open', padding_m=.01))
    grid = mesh(); grid['pml_cells'] = 20
    with pytest.raises(ValueError):
        build_scene(default_project(), 15, mesh=grid, boundary=dict(type='open', padding_m=.01))
