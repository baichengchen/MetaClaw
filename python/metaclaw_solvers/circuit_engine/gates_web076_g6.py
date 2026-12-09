"""Score retained WEB-076 G6 complex E/H evidence at one declared frequency."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np

from metaclaw_solvers.rfic_amplifier.fields import reconstruct_fields
from metaclaw_solvers.rfic_amplifier.ports import PHASOR_CONVENTION, basis_system, complex_array

from .gate_artifacts import check

# Frozen in the amplifier's 2026-09-21 run plan and retained in the G4 receipt.
NORMALIZED_FIELD_ERROR_LIMIT = 0.05


@dataclass(frozen=True)
class FieldSetup:
    """Common EM setup with collocated XYZ sample coordinates in metres."""

    geometry_revision: str
    physical_parameters: Mapping[str, object]
    mesh_id: str
    frequency_hz: float
    port_order: tuple[str, str, str, str]
    reference_planes: tuple[str, str, str, str]
    zref_ohms: tuple[float, float, float, float]
    phasor_convention: str
    covered_object_ids: tuple[str, ...]


@dataclass(frozen=True)
class FieldRun:
    """One native run's port waves [sqrt(W)] and RMS fields E [V/m], H [A/m]."""

    run_id: str
    setup: FieldSetup
    driven_ports: tuple[str, ...]
    native_complete: bool
    incident: np.ndarray
    reflected: np.ndarray
    coordinates_m: np.ndarray
    valid_mask: np.ndarray
    e_rms: np.ndarray
    h_rms: np.ndarray


def _stack(runs, field, shape):
    arrays = [complex_array(getattr(run, field), field) for run in runs]
    if any(array.shape != shape for array in arrays):
        raise ValueError(f'G6 {field} must match declared shape {shape}')
    return np.stack(arrays)


def _field_error(reconstructed, measured):
    # Scale before taking the norm so a small nonzero reference cannot underflow.
    scale = np.max(np.abs(measured))
    if not math.isfinite(scale) or scale == 0:
        raise ValueError('A finite, nonzero coherent reference is required for each field')
    with np.errstate(over='ignore', invalid='ignore'):
        reference = measured / scale
        error = np.linalg.norm(reconstructed / scale - reference) / np.linalg.norm(reference)
    if not math.isfinite(error):
        raise ValueError('Normalized field error must be finite')
    return float(error)


def evaluate(setup: FieldSetup, coordinates_m: np.ndarray, valid_mask: np.ndarray,
             basis: Mapping[str, FieldRun], coherent: FieldRun | None) -> dict:
    """Compare same-setup complex fields against an independent native multiport run.

    Supply the declared setup and spatial coverage independently of the runs.
    Missing runs yield a blocked result. Mismatched evidence raises ValueError.
    A passing comparison covers only the declared samples and frequency. The
    caller owns native provenance and conversion to the declared convention.
    """
    ports = setup.port_order
    labels = (setup.geometry_revision, setup.mesh_id, *ports,
              *setup.reference_planes, *setup.covered_object_ids)
    if (not all(isinstance(value, str) and value.strip() for value in labels)
            or len(ports) != 4 or len(set(ports)) != 4
            or len(setup.reference_planes) != 4 or len(setup.zref_ohms) != 4
            or not all(not isinstance(z, bool) and math.isfinite(z) and z > 0 for z in setup.zref_ohms)
            or isinstance(setup.frequency_hz, bool) or not math.isfinite(setup.frequency_hz)
            or setup.frequency_hz <= 0 or setup.phasor_convention != PHASOR_CONVENTION
            or not setup.covered_object_ids or not isinstance(setup.physical_parameters, Mapping)):
        raise ValueError('G6 requires a declared four-port geometry, mesh, planes, impedance, convention and coverage')

    coordinates = np.asarray(coordinates_m)
    mask = np.asarray(valid_mask)
    if (mask.dtype != bool or mask.ndim < 1 or not mask.any()
            or coordinates.shape != (*mask.shape, 3) or coordinates.dtype.kind not in 'fiu'
            or not np.isfinite(coordinates).all()):
        raise ValueError('G6 requires finite XYZ sample coordinates and a nonempty spatial mask')

    if set(basis).difference(ports):
        raise ValueError('Unexpected G6 basis port')
    missing = tuple(port for port in ports if port not in basis)
    if missing or coherent is None:
        return {'status': 'blocked', 'missing_basis_ports': missing, 'missing_coherent_run': coherent is None}

    basis_runs = [basis[port] for port in ports]
    runs = [*basis_runs, coherent]
    for run in runs:
        if not isinstance(run.run_id, str) or not run.run_id.strip() or run.native_complete is not True:
            raise ValueError('G6 requires completed native run identities')
        if run.setup != setup:
            raise ValueError('G6 run setup differs from the declared setup')
        if (not np.array_equal(run.coordinates_m, coordinates)
                or np.asarray(run.valid_mask).dtype != bool or not np.array_equal(run.valid_mask, mask)):
            raise ValueError('G6 run spatial coordinates or valid mask differ from the declared coverage')
    run_ids = tuple(run.run_id for run in basis_runs)
    if len(set((*run_ids, coherent.run_id))) != len(runs):
        raise ValueError('G6 requires separate native basis and coherent runs')
    if any(run.driven_ports != (port,) for port, run in zip(ports, basis_runs)):
        raise ValueError('G6 requires one separately driven basis for each port')
    driven = set(coherent.driven_ports)
    if len(driven) < 2 or len(driven) != len(coherent.driven_ports) or not driven.issubset(ports):
        raise ValueError('G6 coherent run requires multiple distinct driven ports')

    incident = _stack(runs, 'incident', (len(ports),))
    reflected = _stack(runs, 'reflected', (len(ports),))
    e = _stack(runs, 'e_rms', coordinates.shape)
    h = _stack(runs, 'h_rms', coordinates.shape)

    system = basis_system(incident[:-1].T, reflected[:-1].T)
    binding = dict(geometry_revision=setup.geometry_revision, physical_parameters=setup.physical_parameters,
                   frequency_Hz=setup.frequency_hz, port_order=ports,
                   run_id=run_ids, phasor_convention=setup.phasor_convention)
    result = reconstruct_fields(e[:-1], h[:-1], system['A'], incident[-1], native_binding=binding,
                                requested_binding=binding, valid_mask=mask)
    weights = np.abs(result['coefficients'])
    # Numerical zeros can appear when solving a dense basis for one of its own columns.
    noise = np.finfo(weights.dtype).eps * len(ports) * system['condition_number'] * weights.max()
    if np.count_nonzero(weights > noise) < 2:
        raise ValueError('The measured coherent waves do not resolve a combination of basis drives')

    checks = [
        check(f'g6.{component.lower()}_error', _field_error(result[f'{component}_rms'][mask], measured[-1][mask]),
              '<=', NORMALIZED_FIELD_ERROR_LIMIT, f'Complex {component} L2 error normalized by native reference')
        for component, measured in (('E', e), ('H', h))
    ]
    return {
        'status': 'pass' if all(row['status'] == 'pass' for row in checks) else 'fail',
        'checks': checks,
        'setup': setup,
        'basis_run_ids': run_ids,
        'coherent_run_id': coherent.run_id,
        'condition_number': system['condition_number'],
        'valid_samples': int(mask.sum()),
    }
