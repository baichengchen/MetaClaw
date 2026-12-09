"""Shared request builders and a retained-run writer. Nothing here starts a solver."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from metaclaw_solvers.rfic_amplifier import native_boundary, study60
from metaclaw_solvers.rfic_array import phase_cell, records

BAND = [58e9, 59e9, 60e9, 61e9, 62e9]


@pytest.fixture
def amplifier_request():
    return {'schema': records.REQUEST_SCHEMA, 'component': 'amplifier', 'architecture': 'monolithic_on_die',
            'design_revision_id': 'rev_0001', 'component_id': 'pa_ch_05', 'channel_id': None,
            'parameters': {'cq_ff': 40.0, 'lq_ph': 100.0, 'vcc_v': 1.4, 'vbias_v': 1.10},
            'analysis': {'kind': 'small_signal', 'frequencies_hz': list(BAND)}}


@pytest.fixture
def phase_request():
    surrogate = phase_cell.explanatory_surrogate()
    return {'schema': records.REQUEST_SCHEMA, 'component': 'phase_cell', 'architecture': 'monolithic_on_die',
            'design_revision_id': 'rev_0001', 'component_id': 'pc_ch_05', 'channel_id': None,
            'parameters': {'series_width_um': 40.0, 'series_fingers': 8, 'shunt_width_um': 20.0, 'shunt_fingers': 4,
                           'gate_length_um': 0.13, 'reference_length_um': 200.0,
                           'delay_extra_length_um': phase_cell.initial_delay_length_m(60e9, 4.0) * 1e6},
            'analysis': {'kind': 'surrogate_small_signal', 'frequencies_hz': list(BAND),
                         'design_frequency_hz': 60e9, 'surrogate_model': surrogate}}


def _raw(path, variables, values):
    """ngspice ASCII raw with one point, in the layout ``rfic_amplifier.circuit.parse_raw`` reads."""
    lines = ['Title: synthetic retained fixture', 'Plotname: synthetic', 'Flags: complex',
             f'No. Variables: {len(variables)}', 'No. Points: 1', 'Variables:']
    lines += [f'\t{index}\t{name}\tvoltage' for index, name in enumerate(variables)]
    lines.append('Values:')
    for index, value in enumerate(values):
        z = complex(value)
        lines.append(('0\t' if index == 0 else '\t') + f'{z.real!r},{z.imag!r}')
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_retained_run(root, parameters, frequencies, s_matrix, *, vbe=0.9, vce=1.3, collector_current=0.017,
                       thermal_rise=4.0):
    """A run directory holding the exact deck and raw files a completed native launch would retain."""
    root = Path(root)
    root.mkdir(parents=True)
    fixture = study60.proposal_fixture(parameters)
    (root / 'circuit.cir').write_text(native_boundary.compile_reference_deck(fixture, frequencies), encoding='ascii')
    vcc, vbias = fixture['supplies']['VCC'], fixture['supplies']['VBIAS']
    _raw(root / 'op.raw',
         ['v(collector)', 'v(base)', 'v(emitter)', 'v(substrate)', 'i(vt0)', 'i(vt1)', 'v(xq.t)',
          'v(vcc)', 'v(vbias)', 'i(vcc_source)', 'i(vbias_source)'],
         [vce + 0.004, vbe + 0.004, 0.004, 0.0, collector_current, 1e-4, thermal_rise,
          vcc, vbias, -collector_current, -1e-4])
    root_r = math.sqrt(50.0)
    for fi, frequency in enumerate(frequencies):
        for column in range(2):
            a = np.zeros(2, complex)
            a[column] = 1.0
            b = np.asarray(s_matrix[fi]) @ a
            voltage, current = root_r * (a + b), (a - b) / root_r
            _raw(root / f'reference_{fi}_{column}.raw', ['frequency', 'v(rf_in)', 'v(rf_out)', 'i(vp0)', 'i(vp1)'],
                 [frequency, voltage[0], voltage[1], -current[0], -current[1]])
    return fixture


class FakeLedger:
    """Allocation holder only; any attempt to reserve a run is a test failure."""

    def __init__(self, families):
        self.allocation = {'families': dict(families), 'ram_bytes': 8 * 1024**3, 'bank_storage_bytes': 1024**3,
                           'per_job_seconds': 600, 'total_seconds': 6000}

    def run(self, **_):
        raise AssertionError('The test ledger must not be charged')


@pytest.fixture
def requirement():
    '''Complete core Requirement record for one metric.'''
    def build(metric, comparator, target, evidence=None, **scope):
        # Synthetic tests declare their actual producer domain. Explicit lists
        # retain conjunctive meaning and are never weakened by this helper.
        if evidence is None:
            evidence=('device_circuit',) if metric.startswith('amplifier.') else ('surrogate',)
        return {'id': 'req_' + metric.replace('.', '_'), 'metric': metric, 'comparator': comparator,
                'target': target, 'scope': dict({'statistic': 'worst_case'}, **scope), 'role': 'hard_constraint',
                'origin': 'provisional_engineering', 'rationale': 'software fixture target',
                'required_evidence': list(evidence)}
    return build


@pytest.fixture
def retained_run():
    return write_retained_run


@pytest.fixture
def fake_ledger():
    return FakeLedger
