"""Independent small affine controls; no native or RFIC qualification."""
from dataclasses import replace
import itertools
import math

import numpy as np
import pytest
from scipy import sparse

from metaclaw_solvers.rfic_inverse.fem_maxwell60 import assemble_mesh, sheet_port_load
from metaclaw_solvers.rfic_inverse.fem_fields60 import project_fields_twofold as electric_fields
from metaclaw_solvers.rfic_inverse.fem_mixed60 import (MixedAssemblyPolicy, assemble_mixed,
    assemble_mixed_bounded, port_system, project_fields_twofold)


BUDGET = 8*1024**2


def cube(*, permute=False, pec_edges=()):
    nodes = np.array(list(itertools.product([0., 1.], repeat=3)))
    lookup = {tuple(point): index for index, point in enumerate(nodes)}
    cells = []
    for order in itertools.permutations(range(3)):
        point = np.zeros(3); row = [lookup[tuple(point)]]
        for axis in order:
            point[axis] = 1; row.append(lookup[tuple(point)])
        cells.append(row)
    cells = np.array(cells)
    if permute:
        cells = cells[:, [3, 1, 0, 2]]
    return assemble_mesh(nodes, cells, frequency_hz=.2,
        epsilon_F_m=np.linspace(.7, 1.3, 6), mu_H_m=np.linspace(.9, 1.5, 6),
        conductivity_S_m=np.arange(1., 7.), loss_tangent=.13, pec_edges=pec_edges)


def loads(mesh):
    columns = []
    for x in (0., 1.):
        faces = [list(face) for face in mesh.face_owners if np.all(mesh.nodes_m[list(face), 0] == x)]
        columns.append(sheet_port_load(mesh, face_nodes=faces,
            corners_m=[[x, 0, 0], [x, 1, 0], [x, 1, 1], [x, 0, 1]]))
    return np.column_stack(columns)


def rule():
    a = (5+3*math.sqrt(5))/20; b = (5-math.sqrt(5))/20
    return np.array([[a if r == c else b for c in range(4)] for r in range(4)])


@pytest.mark.parametrize('permuted,pec', [(False, ()), (True, ()), (True, [[0, 1]])])
def test_mathematical_schur_matches_independent_affine_curl_and_full_material(permuted, pec):
    mesh = cube(permute=permuted, pec_edges=pec)
    mixed = assemble_mixed(mesh, memory_budget_bytes=BUDGET)
    d = mixed.incidence.toarray()
    w = np.linalg.inv(mixed.inverse_curl_metric.toarray())
    expected_k = mesh.curl_matrix.toarray()
    assert np.allclose(d.T @ w @ d, expected_k, rtol=5e-15, atol=3e-15)
    schur = mixed.material_block.toarray()+d.T @ w @ d
    assert np.allclose(schur, mesh.operator.toarray(), rtol=5e-15, atol=3e-15)
    assert np.array_equal(mixed.material_block.toarray(),
        (-mesh.omega_rad_s**2*mesh.electric_mass+1j*mesh.omega_rad_s*mesh.conduction_mass).toarray())
    ne = mixed.electric_size
    assert np.array_equal(mixed.operator.toarray()[:ne, ne:], d.T)
    assert np.array_equal(mixed.operator.toarray()[ne:, :ne], d)
    assert mixed.qualification['equivalent_to_historical_rounded_CSR'] is False
    assert mixed.qualification['physical_qualification'] is False


def test_integer_circulation_annihilates_global_gradient_exactly_with_PEC():
    mesh = cube(permute=True, pec_edges=[[0, 1]])
    mixed = assemble_mixed(mesh, memory_budget_bytes=BUDGET)
    gradient = np.zeros((len(mesh.edges), len(mesh.nodes_m)), dtype=np.int64)
    gradient[np.arange(len(mesh.edges)), mesh.edges[:, 0]] = -1
    gradient[np.arange(len(mesh.edges)), mesh.edges[:, 1]] = 1
    # PEC fixes the excluded edge to zero, so retained nodal potential must
    # assign equal values on its endpoints. The full boundary-aware map is
    # independently reduced by merging those two columns.
    gradient[:, 0] += gradient[:, 1]; gradient[:, 1] = 0
    assert mixed.incidence.dtype.kind in 'iu'
    assert np.array_equal(mixed.incidence @ gradient[mesh.free_edges], np.zeros((18, 8), dtype=np.int64))


def test_local_metric_positive_and_orientation_independent_physical_curl_energy():
    mesh = cube(permute=True)
    mixed = assemble_mixed(mesh, memory_budget_bytes=BUDGET)
    rng = np.random.default_rng(481)
    e = rng.normal(size=len(mesh.free_edges))+1j*rng.normal(size=len(mesh.free_edges))
    z = np.linalg.solve(mixed.inverse_curl_metric.toarray(), mixed.incidence @ e)
    curl_energy = np.vdot(z, mixed.inverse_curl_metric @ z)
    # Independent analytic curls of barycentric gradients, no face metric.
    direct = 0.
    for t, element in enumerate(mesh.elements):
        u = e[mesh.element_edges[t]]*mesh.element_signs[t]
        curl = u @ element.curls_per_m2
        direct += element.volume_m3/mesh.mu_H_m[t]*np.vdot(curl, curl)
    assert np.allclose(curl_energy, direct, rtol=3e-15)
    assert np.linalg.eigvalsh(mixed.inverse_curl_metric.toarray()).min() > 0


def test_independent_and_coherent_finite_sheets_preserve_signed_RMS_power():
    mesh = cube(); mixed = assemble_mixed(mesh, memory_budget_bytes=BUDGET)
    currents = np.column_stack((np.eye(2), np.array([1, np.exp(1j*np.pi/3)])/math.sqrt(2)))
    ports = port_system(mixed, loads(mesh), source_currents=currents)
    u = np.linalg.solve(mixed.operator.toarray(), ports['sources'].toarray())
    voltage = ports['observations'] @ u
    assert np.array_equal(ports['sources'].toarray()[mixed.electric_size:], np.zeros((18, 3)))
    assert np.array_equal(ports['observations'].toarray()[:, mixed.electric_size:], np.zeros((2, 18)))
    assert np.allclose(u[:, 2], u[:, :2] @ currents[:, 2], rtol=3e-14, atol=3e-14)
    assert np.allclose(voltage[:, :2], voltage[:, :2].T, rtol=3e-14)
    power = np.sum(voltage*currents.conj(), axis=0)
    joule = np.zeros(3); electric = np.zeros(3); magnetic = np.zeros(3)
    for t, element in enumerate(mesh.elements):
        obs = project_fields_twofold(mixed, u, np.zeros_like(u), np.full(4, t), rule(), memory_budget_bytes=BUDGET)
        e2 = np.sum(abs(obs['E_V_m'])**2, axis=1).mean(axis=0)*element.volume_m3
        h2 = np.sum(abs(obs['H_A_m'])**2, axis=1).mean(axis=0)*element.volume_m3
        joule += mesh.sigma_S_m[t]*e2
        electric += mesh.epsilon_F_m[t]*e2
        magnetic += mesh.mu_H_m[t]*h2
    assert np.allclose(power, joule+1j*mesh.omega_rad_s*(magnetic-electric), rtol=5e-14, atol=1e-14)
    assert np.min(joule) > 0
    assert np.linalg.eigvalsh((voltage[:, :2]+voltage[:, :2].conj().T)/2).min() > 0
    reverse = port_system(mixed, -loads(mesh), source_currents=currents)
    assert np.array_equal(reverse['sources'].toarray(), -ports['sources'].toarray())
    assert np.array_equal(reverse['observations'].toarray(), -ports['observations'].toarray())


def test_auxiliary_H_agrees_with_independent_electric_Stokes_field():
    mesh = cube(); mixed = assemble_mixed(mesh, memory_budget_bytes=BUDGET)
    rng = np.random.default_rng(608)
    e = rng.normal(size=(mixed.electric_size, 3))+1j*rng.normal(size=(mixed.electric_size, 3))
    z = np.linalg.solve(mixed.inverse_curl_metric.toarray(), mixed.incidence @ e)
    u = np.vstack((e, z)); ids = np.arange(6); lam = np.full((6, 4), .25)
    obs = project_fields_twofold(mixed, u, np.zeros_like(u), ids, lam, memory_budget_bytes=BUDGET)
    reference = electric_fields(mesh, e, np.zeros_like(e), ids, lam, memory_budget_bytes=BUDGET)
    assert np.allclose(obs['E_V_m'], reference['E_V_m'], rtol=3e-15, atol=1e-15)
    assert np.allclose(obs['H_A_m'], reference['H_A_m'], rtol=3e-15, atol=2e-15)
    assert obs['state_recombined_before_projection'] is False


def test_compensated_pair_retains_tiny_curl_on_large_gradient_and_low_only_auxiliary():
    mesh = assemble_mesh([[.13, .07, .11], [1.17, .29, .09], [.27, 1.19, .23], [.31, .17, 1.37]],
        [[3, 1, 0, 2]], frequency_hz=.25, epsilon_F_m=.7, mu_H_m=1.3, conductivity_S_m=2.)
    mixed = assemble_mixed(mesh, memory_budget_bytes=BUDGET)
    phi = np.array([0, 1, -2, 3])*2.**50
    gradient = phi[mesh.edges[:, 1]]-phi[mesh.edges[:, 0]]
    hi = np.zeros((9, 8), complex); lo = np.zeros_like(hi)
    hi[:6] = (gradient+1j*gradient)[:, None]; lo[1] = np.arange(1, 9)*(1+2j)
    # The large component is an exact gradient. Only the retained low electric
    # component drives the physical magnetic variables; do not collapse it.
    assert np.array_equal(mixed.incidence @ hi[:6], np.zeros((3, 8)))
    lo[6:] = np.linalg.solve(mixed.inverse_curl_metric.toarray(), mixed.incidence @ lo[:6])
    actual = project_fields_twofold(mixed, hi, lo, np.array([0]), [[.25]*4], memory_budget_bytes=BUDGET)
    expected = electric_fields(mesh, hi[:6], lo[:6], np.array([0]), [[.25]*4], memory_budget_bytes=BUDGET)
    assert np.allclose(actual['H_A_m'], expected['H_A_m'], rtol=4e-15, atol=2e-15)
    assert np.array_equal(actual['E_V_m'], expected['E_V_m'])
    # Independent low-state auxiliary cancellation through the same physical
    # observation contract, checked by comparing project_twofold directly.
    assert np.linalg.norm(actual['H_A_m']) > 0
    assert actual['physical_qualification'] is False


def test_operator_does_not_read_or_reuse_historical_rounded_curl_or_operator_entries():
    mesh = cube()
    poison = replace(mesh, curl_matrix=mesh.curl_matrix*100, operator=mesh.operator*33)
    mixed = assemble_mixed(mesh, memory_budget_bytes=BUDGET)
    other = assemble_mixed(poison, memory_budget_bytes=BUDGET)
    assert np.array_equal(mixed.operator.toarray(), other.operator.toarray())
    assert mixed.diagnostics['curl_ownership'].endswith('historical rounded K unused')


@pytest.mark.parametrize('bad', ['memory', 'cap', 'orientation', 'free', 'degenerate', 'frequency', 'mu', 'mass', 'cancel'])
def test_admission_rejects_invalid_bound_inputs(bad):
    mesh = cube(); budget = BUDGET; check = None
    if bad == 'memory': budget = 1
    if bad == 'cap': mesh = replace(mesh, tetrahedra=np.zeros((4097, 4), dtype=int))
    if bad == 'orientation': mesh = replace(mesh, element_signs=-mesh.element_signs)
    if bad == 'free': mesh = replace(mesh, free_edges=np.zeros_like(mesh.free_edges))
    if bad == 'degenerate': mesh = replace(mesh, nodes_m=np.zeros_like(mesh.nodes_m))
    if bad == 'frequency': mesh = replace(mesh, omega_rad_s=np.complex64(2+1j))
    if bad == 'mu': mesh = replace(mesh, mu_H_m=np.zeros(6))
    if bad == 'mass':
        matrix = mesh.electric_mass.copy(); matrix.data[0] = complex(0, 1).imag*np.nan
        mesh = replace(mesh, electric_mass=matrix)
    if bad == 'cancel':
        def check(): raise InterruptedError('owned cancellation')
    with pytest.raises((ValueError, MemoryError, InterruptedError)):
        assemble_mixed(mesh, memory_budget_bytes=budget, checkpoint=check)


@pytest.mark.parametrize('bad', ['complex_load', 'zero_load', 'source_shape', 'zero_source', 'low', 'memory'])
def test_projection_and_ports_refuse_invalid_sources_or_missing_pair(bad):
    mixed = assemble_mixed(cube(), memory_budget_bytes=BUDGET)
    f = loads(mixed.electric_system); currents = None
    if bad == 'complex_load': f = f.astype(complex)+1j
    if bad == 'zero_load': f[:] = 0
    if bad == 'source_shape': currents = np.ones((3, 1))
    if bad == 'zero_source': currents = np.zeros((2, 1))
    with pytest.raises((ValueError, MemoryError)):
        if bad in ('low', 'memory'):
            hi = np.ones((mixed.operator.shape[0], 1), complex)
            project_fields_twofold(mixed, hi, None if bad == 'low' else hi, np.array([0]), [[.25]*4],
                                   memory_budget_bytes=BUDGET if bad == 'low' else 1)
        else:
            port_system(mixed, f, source_currents=currents)


@pytest.mark.parametrize('chunk', [1, 2, 5, 256])
def test_explicit_larger_policy_is_bitwise_equivalent_to_tiny_path(chunk):
    mesh = cube(permute=True, pec_edges=[[0, 1]])
    reference = assemble_mixed(mesh, memory_budget_bytes=BUDGET)
    calls = []
    result = assemble_mixed_bounded(mesh, MixedAssemblyPolicy(6, 8, 19, BUDGET, 5, chunk),
                                   checkpoint=lambda: calls.append(True))
    for key in ['operator', 'incidence', 'inverse_curl_metric', 'material_block']:
        actual = getattr(result, key); expected = getattr(reference, key)
        assert np.array_equal(actual.indptr, expected.indptr)
        assert np.array_equal(actual.indices, expected.indices)
        assert np.array_equal(actual.data, expected.data)
    assert np.array_equal(result.area_vectors_m2, reference.area_vectors_m2)
    assert np.array_equal(result.volumes_m3, reference.volumes_m3)
    assert result.diagnostics['explicit_larger_policy'] is True
    assert len(calls) >= math.ceil(6/chunk)+2


@pytest.mark.parametrize('bad', ['tetrahedra', 'nodes', 'edges', 'memory', 'deadline', 'complex_time', 'boolean', 'policy'])
def test_explicit_larger_policy_does_not_bypass_count_memory_or_time(monkeypatch, bad):
    import metaclaw_solvers.rfic_inverse.fem_mixed60 as module
    mesh = cube(); values = [6, 8, 19, BUDGET, 5.]
    if bad == 'tetrahedra': values[0] = 5
    if bad == 'nodes': values[1] = 7
    if bad == 'edges': values[2] = 18
    if bad == 'memory': values[3] = 1
    if bad == 'deadline':
        clock = iter([0., 0., 6.])
        monkeypatch.setattr(module.time, 'monotonic', lambda: next(clock))
    if bad == 'complex_time': values[4] = np.complex64(1+2j)
    if bad == 'boolean': values[0] = True
    with pytest.raises((ValueError, MemoryError, TimeoutError)):
        policy = None if bad == 'policy' else MixedAssemblyPolicy(*values)
        assemble_mixed_bounded(mesh, policy)
