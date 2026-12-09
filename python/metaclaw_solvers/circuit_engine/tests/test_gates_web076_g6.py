"""Deterministic algebra fixtures for WEB-076's G6 evidence evaluator."""
from dataclasses import replace

import numpy as np
import pytest

from metaclaw_solvers.circuit_engine import gates_web076_g6 as gate
from metaclaw_solvers.rfic_amplifier.ports import PHASOR_CONVENTION


@pytest.fixture
def evidence():
    ports = ('p1', 'p2', 'p3', 'p4')
    setup = gate.FieldSetup(
        'synthetic-core', {'width_m': 2e-6}, 'mesh-1', 50e9, ports,
        ('plane-1', 'plane-2', 'plane-3', 'plane-4'),
        (50., 50., 45., 60.), PHASOR_CONVENTION, ('metal', 'via'),
    )
    xyz = 1e-6 * np.array([[0., 0., 2.], [1., 0., 2.], [2., 0., 2.]])
    mask = np.array([True, True, False])
    # The field operators act on actual incident waves. Cross-port waves,
    # unequal drive amplitudes and quadrature produce complex interference.
    a = np.array([[2., 0.5j, 0., 0.], [.2, 1., .1j, 0.],
                  [0., 0., 3., .5], [.1j, 0., 0., 2.]])
    e = np.array([[[1., 0., 0.], [0., 2., 1.], [0., 0., 0.]],
                  [[1j, 1., 0.], [1., 0., 2.], [0., 0., 0.]],
                  [[0., 1., 1.], [1j, 1., 0.], [0., 0., 0.]],
                  [[1., 2., 0.], [0., 0., 1.], [0., 0., 0.]]])
    h = np.roll(e.conj(), shift=1, axis=-1) / 377.

    def solve(run_id, drives, incident):
        return gate.FieldRun(
            run_id, setup, drives, True, incident, 0.2j * incident, xyz, mask,
            np.einsum('p,pxc->xc', incident, e),
            np.einsum('p,pxc->xc', incident, h),
        )

    basis = {port: solve(f'basis-{port}', (port,), a[:, i])
             for i, port in reversed(list(enumerate(ports)))}
    coherent = solve('independent', ('p1', 'p2'), np.array([1, 1j, .05, .1j]))
    return setup, xyz, mask, basis, coherent


def test_complete_complex_basis_passes_with_declared_coverage(evidence):
    setup, xyz, mask, basis, coherent = evidence
    outside = coherent.e_rms.copy()
    outside[-1] = 1000 + 1000j
    result = gate.evaluate(setup, xyz, mask, basis, replace(coherent, e_rms=outside))
    assert result['status'] == 'pass'
    assert result['basis_run_ids'] == ('basis-p1', 'basis-p2', 'basis-p3', 'basis-p4')
    assert result['coherent_run_id'] == 'independent'
    assert result['valid_samples'] == 2
    assert result['setup'] == setup
    assert [row['value'] for row in result['checks']] == pytest.approx([0., 0.], abs=1e-13)
    assert [row['threshold'] for row in result['checks']] == [0.05, 0.05]


@pytest.mark.parametrize('field', ['e_rms', 'h_rms'])
@pytest.mark.parametrize(('relative_error', 'status'), [(.049, 'pass'), (.051, 'fail'), (2., 'fail')])
def test_each_field_uses_the_frozen_limit_and_complex_phase(evidence, field, relative_error, status):
    setup, xyz, mask, basis, coherent = evidence
    reference = getattr(coherent, field) / (1 - relative_error)
    result = gate.evaluate(setup, xyz, mask, basis, replace(coherent, **{field: reference}))
    affected = next(row for row in result['checks'] if row['id'] == f'g6.{field[0]}_error')
    assert affected['value'] == pytest.approx(relative_error)
    assert result['status'] == status


def test_missing_native_evidence_blocks(evidence):
    setup, xyz, mask, basis, _ = evidence
    del basis['p2']
    assert gate.evaluate(setup, xyz, mask, basis, None) == {
        'status': 'blocked', 'missing_basis_ports': ('p2',), 'missing_coherent_run': True,
    }


@pytest.mark.parametrize(('key', 'different'), [
    ('geometry_revision', 'another geometry'), ('physical_parameters', {'width_m': 3e-6}),
    ('mesh_id', 'refined'), ('frequency_hz', 100e9), ('port_order', ('p2', 'p1', 'p3', 'p4')),
    ('reference_planes', ('different', 'plane-2', 'plane-3', 'plane-4')),
    ('zref_ohms', (75., 50., 45., 60.)), ('phasor_convention', 'peak'),
    ('covered_object_ids', ('metal',)),
])
def test_run_binding_must_match(evidence, key, different):
    setup, xyz, mask, basis, coherent = evidence
    changed = replace(coherent, setup=replace(setup, **{key: different}))
    with pytest.raises(ValueError, match='setup differs'):
        gate.evaluate(setup, xyz, mask, basis, changed)


@pytest.mark.parametrize(('key', 'different', 'reason'), [
    ('native_complete', False, 'completed native'),
    ('run_id', 'basis-p1', 'separate native'),
    ('coordinates_m', np.zeros((3, 3)), 'spatial coordinates'),
    ('valid_mask', np.array([True, False, False]), 'valid mask'),
    ('driven_ports', ('p1', 'p1'), 'multiple distinct'),
    ('incident', np.ones(3), 'shape'),
    ('reflected', np.full(4, np.nan), 'finite complex'),
    ('e_rms', np.zeros((3, 3)), 'nonzero coherent reference'),
])
def test_invalid_coherent_run_is_refused(evidence, key, different, reason):
    setup, xyz, mask, basis, coherent = evidence
    with pytest.raises(ValueError, match=reason):
        gate.evaluate(setup, xyz, mask, basis, replace(coherent, **{key: different}))


def test_rank_deficient_basis_is_refused(evidence):
    setup, xyz, mask, basis, coherent = evidence
    basis['p4'] = replace(basis['p4'], incident=basis['p1'].incident.copy())
    with pytest.raises(ValueError, match='rank deficient or ill-conditioned'):
        gate.evaluate(setup, xyz, mask, basis, coherent)


def test_relabelled_single_basis_excitation_is_refused(evidence):
    setup, xyz, mask, basis, coherent = evidence
    changed = replace(coherent, incident=2j * basis['p2'].incident)
    with pytest.raises(ValueError, match='combination of basis drives'):
        gate.evaluate(setup, xyz, mask, basis, changed)


def test_basis_port_label_must_match_its_drive(evidence):
    setup, xyz, mask, basis, coherent = evidence
    basis['p1'], basis['p2'] = basis['p2'], basis['p1']
    with pytest.raises(ValueError, match='separately driven basis'):
        gate.evaluate(setup, xyz, mask, basis, coherent)
