import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import fem_stellar60 as stellar
from metaclaw_solvers.rfic_inverse import fem_overlap60 as overlap


def case():
    x = np.array([[0., 0, 0], [1., 0, 0], [0, 1., 0], [0, 0, 1.], [0, 0, -1.]])
    t = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], np.int64)
    m = np.array([3, 7], np.int64)
    r = {'select:cap': np.array([[0, 1, 3]], np.int64),
         'preserve:source': np.array([[0, 1, 2]], np.int64)}
    a, _ = stellar.subdivide(x, t, m, r, memory_budget_bytes=2**30)
    return x, t, m, r, {k: v.copy() for k, v in a.items()}


def test_complete_graph_includes_unchanged_parent_and_integrates_original_volume():
    x, t, m, r, a = case()
    g, proof = overlap.stellar_candidate_graph(x, t, m, r, a, memory_budget_bytes=2**30)
    np.testing.assert_array_equal(g['indptr'], [0, 4, 5])
    np.testing.assert_array_equal(g['indices'], np.arange(5))
    assert g['indptr'].dtype == g['indices'].dtype == np.int64
    assert not g['indices'].flags.writeable
    assert proof['parent_conforming_nonoverlap_is_required_input']
    assert not proof['parent_global_nonoverlap_independently_proved']
    parent = np.repeat(np.arange(2), np.diff(g['indptr']))
    v = overlap.intersection_moments_batch(x[t[parent]], a['nodes_m'][a['tetrahedra']])[2][:, 0, 0]
    independent = abs(np.linalg.det(x[t][:, 1:]-x[t][:, :1]))/6
    np.testing.assert_allclose(np.bincount(parent, weights=v), independent, rtol=5e-15)
    assert np.all(g['fine_material'] == m[parent])


@pytest.mark.parametrize('key', ['nodes_m', 'tetrahedra', 'material_ids',
                               'parent_map', 'parent_child_offsets', 'selected_parents'])
def test_rejects_changed_geometry_material_or_incomplete_lineage(key):
    x, t, m, r, a = case()
    a[key].flat[-1] += 1
    with pytest.raises(ValueError, match='Exact original stellar array differs'):
        overlap.stellar_candidate_graph(x, t, m, r, a, memory_budget_bytes=2**30)


def test_exact_int32_offsets_are_widened_but_float_offsets_are_refused():
    x, t, m, r, a = case()
    a['parent_child_offsets'] = a['parent_child_offsets'].astype(np.int32)
    graph, _ = overlap.stellar_candidate_graph(x, t, m, r, a, memory_budget_bytes=2**30)
    assert graph['indptr'].dtype == np.int64
    a['parent_child_offsets'] = a['parent_child_offsets'].astype(float)
    with pytest.raises(ValueError, match='signed original child offsets'):
        overlap.stellar_candidate_graph(x, t, m, r, a, memory_budget_bytes=2**30)


def test_refuses_changed_selection_and_signed_zero_geometry():
    x, t, m, r, a = case()
    changed = dict(r, **{'select:cap': np.array([[0, 1, 2]], np.int64)})
    with pytest.raises(ValueError, match='Exact original stellar array differs'):
        overlap.stellar_candidate_graph(x, t, m, changed, a, memory_budget_bytes=2**30)
    a['nodes_m'][0, 0] = -0.
    with pytest.raises(ValueError, match='nodes_m'):
        overlap.stellar_candidate_graph(x, t, m, r, a, memory_budget_bytes=2**30)


def test_memory_is_admitted_before_regeneration(monkeypatch):
    x, t, m, r, a = case()
    def forbidden(*args, **kwargs):
        raise AssertionError('unadmitted regeneration')
    monkeypatch.setattr(stellar, 'subdivide', forbidden)
    with pytest.raises(MemoryError):
        overlap.stellar_candidate_graph(x, t, m, r, a, memory_budget_bytes=1)
