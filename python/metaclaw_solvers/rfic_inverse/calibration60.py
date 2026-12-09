"""Read official IHP ICCAP data and compare an unchanged compact-device model.

These numerical helpers never run a solver or promote an EM boundary. A
measured two-port common-emitter fixture cannot qualify an arbitrary four-port
substrate interface. Reference impedance is always an explicit caller input.
"""
from __future__ import annotations

from pathlib import Path
import re
import numpy as np


def read_mdm(path):
    """Read finite, complete ICCAP databases without interpolating measurements."""
    text = Path(path).read_text(encoding="latin1")
    if text.count("BEGIN_HEADER") != 1 or text.count("END_HEADER") != 1:
        raise ValueError("One ICCAP header required")
    header = text.split("BEGIN_HEADER", 1)[1].split("END_HEADER", 1)[0]
    metadata = dict(re.findall(r'^\s+(\w+)\s+"([^"\n]*)"\s*$', header, re.M))
    frequency = re.search(r'^\s*freq\s+F\s+LIST\s+\d+\s+(\d+)\s+(.+)$', header, re.M)
    if frequency is None:
        raise ValueError("Declared ICCAP frequency list required")
    declared = np.array([float(x) for x in frequency[2].split()])
    if len(declared) != int(frequency[1]) or not np.isfinite(declared).all() or not (np.diff(declared) > 0).all() or (declared <= 0).any():
        raise ValueError("Invalid ICCAP frequency list")
    parts = re.findall(r'BEGIN_DB\s*(.*?)\s*END_DB', text, re.S)
    if not parts or text.count("BEGIN_DB") != len(parts) or text.count("END_DB") != len(parts):
        raise ValueError("Complete ICCAP databases required")
    databases = []
    for part in parts:
        bias = {name: float(value) for name, value in re.findall(r'^\s*ICCAP_VAR\s+(\w+)\s+(\S+)\s*$', part, re.M)}
        if not bias or not np.isfinite(list(bias.values())).all():
            raise ValueError("Finite ICCAP bias required")
        lines = part.splitlines()
        indices = [i for i, line in enumerate(lines) if line.lstrip().startswith('#freq')]
        if len(indices) != 1:
            raise ValueError("One ICCAP data column roster required")
        i = indices[0]
        names = lines[i].strip()[1:].split()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate ICCAP column")
        try:
            values = np.array([[float(x) for x in line.split()] for line in lines[i + 1:] if line.strip()])
        except ValueError as exc:
            raise ValueError("Invalid ICCAP numeric row") from exc
        if values.shape != (len(declared), len(names)) or not np.isfinite(values).all():
            raise ValueError("Incomplete or nonfinite ICCAP data")
        columns = dict(zip(names, values.T))
        if not np.array_equal(columns['freq'], declared):
            raise ValueError("ICCAP database does not match declared frequencies")
        databases.append(dict(bias=bias, columns=columns))
    return dict(metadata=metadata, header=header, frequency_Hz=declared, databases=databases)


def select_bias(measurement, *, vc, vb, ve=0., vs=0.):
    wanted = dict(vc=vc, vb=vb, ve=ve, vs=vs)
    matches = [d for d in measurement['databases'] if set(d['bias']) == set(wanted)
               and all(abs(d['bias'][k] - v) <= 1e-12 for k, v in wanted.items())]
    if len(matches) != 1:
        raise ValueError("Exactly one measured database at the requested bias is required")
    return matches[0]


def s_parameters(database, name='S_deemb'):
    """Use ICCAP's explicit (row,column) labels, not Touchstone column order."""
    c = database['columns']
    try:
        result = np.stack([c[f'R:{name}({i},{j})'] + 1j * c[f'I:{name}({i},{j})']
                           for i in (1, 2) for j in (1, 2)], axis=-1).reshape(-1, 2, 2)
    except KeyError as exc:
        raise ValueError("Complete complex two-port roster required") from exc
    return result


def _matrix(value):
    a = np.asarray(value, dtype=complex)
    if a.ndim < 2 or a.shape[-2:] != (2, 2) or not np.isfinite(a).all():
        raise ValueError("Finite complex two-port matrices required")
    return a


def _reference(reference_ohm):
    if type(reference_ohm) not in (int, float) or not np.isfinite(reference_ohm) or reference_ohm <= 0:
        raise ValueError("Explicit positive real reference impedance required")
    return float(reference_ohm)


def _right_solve(a, b):
    return np.swapaxes(np.linalg.solve(np.swapaxes(b, -2, -1), np.swapaxes(a, -2, -1)), -2, -1)


def s_to_y(s, *, reference_ohm):
    s = _matrix(s)
    return _right_solve(np.eye(2) - s, np.eye(2) + s) / _reference(reference_ohm)


def y_to_s(y, *, reference_ohm):
    y = _matrix(y) * _reference(reference_ohm)
    return _right_solve(np.eye(2) - y, np.eye(2) + y)


def open_short_deembed(raw, open_dummy, short_dummy, *, reference_ohm):
    """Standard shunt-open then series-short removal, explicitly a hypothesis.

    Comparing this calculation with retained S_deemb tests whether that
    convention explains the source. It does not infer a physical reference plane.
    """
    yd, yo, ys = (s_to_y(x, reference_ohm=reference_ohm) for x in (raw, open_dummy, short_dummy))
    if yd.shape != yo.shape or yd.shape != ys.shape:
        raise ValueError("Aligned DUT and dummy frequency matrices required")
    z = np.linalg.inv(yd - yo) - np.linalg.inv(ys - yo)
    return y_to_s(np.linalg.inv(z), reference_ohm=reference_ohm)


def exact_frequency_indices(native_Hz, measured_Hz):
    """Allow floating representation error only; never interpolate or extrapolate."""
    native = np.asarray(native_Hz, dtype=float)
    measured = np.asarray(measured_Hz, dtype=float)
    for f in (native, measured):
        if f.ndim != 1 or not len(f) or not np.isfinite(f).all() or (f <= 0).any() or not (np.diff(f) > 0).all():
            raise ValueError("Strictly increasing finite positive frequency roster required")
    indices = []
    for f in measured:
        matches = np.flatnonzero(np.abs(native - f) <= max(1e-5, f * 1e-12))
        if len(matches) != 1:
            raise ValueError("Native sample missing or ambiguous; interpolation is not allowed")
        indices.append(int(matches[0]))
    return np.array(indices)


def comparison_metrics(predicted, measured, *, phase_floor_dB=-30.):
    """Descriptive residuals; no post-hoc threshold or physical pass is assigned."""
    a, b = _matrix(predicted), _matrix(measured)
    if a.shape != b.shape or a.ndim != 3 or not len(a):
        raise ValueError("Matching nonempty frequency-dependent two-port arrays required")
    if not np.isfinite(phase_floor_dB):
        raise ValueError("Finite phase floor required")
    delta = a - b
    mask = (abs(b[:, 1, 0]) >= 10 ** (phase_floor_dB / 20)) & (abs(a[:, 1, 0]) > 0)
    gain = 20 * np.log10(np.maximum(abs(a[:, 1, 0]), np.finfo(float).tiny) /
                         np.maximum(abs(b[:, 1, 0]), np.finfo(float).tiny))
    phase = np.angle(a[mask, 1, 0] / b[mask, 1, 0], deg=True)
    return dict(max_abs_complex_S=float(abs(delta).max()),
                rms_abs_complex_S=float(np.sqrt(np.mean(abs(delta) ** 2))),
                max_abs_complex_by_entry=abs(delta).max(axis=0).tolist(),
                max_abs_S21_gain_error_dB=float(abs(gain).max()),
                mean_S21_gain_error_dB=float(gain.mean()),
                max_abs_S21_phase_error_deg=float(abs(phase).max()) if len(phase) else None,
                phase_floor_dB=float(phase_floor_dB), phase_sample_count=int(mask.sum()),
                frequency_sample_count=len(a), scientific_accuracy_pass=None)


def differential_device_basis(y4, *, reference_terminal=2, relative_tolerance=1e-10):
    """Exact N−1 device coordinates after explicit KCL and voltage-gauge checks.

    Input terminal order is C,B,E,BN. With E as reference, the returned order is
    C−E,B−E,BN−E. This is only a compact-device coordinate change: it never joins
    spatially distinct EM return cuts or grounds the physical emitter conductor.
    """
    y = np.asarray(y4, dtype=complex)
    if y.ndim != 3 or y.shape[1:] != (4, 4) or not len(y) or not np.isfinite(y).all():
        raise ValueError("Finite frequency-dependent native four-terminal Y required")
    if type(reference_terminal) is not int or not 0 <= reference_terminal < 4:
        raise ValueError("One actual terminal must be the coordinate reference")
    if type(relative_tolerance) not in (int, float) or not 0 < relative_tolerance <= 1e-6:
        raise ValueError("A finite strict gauge tolerance is required")
    scale = np.maximum(np.max(abs(y), axis=(1, 2)), np.finfo(float).tiny)
    if np.any(np.max(abs(y.sum(axis=1)), axis=1) > relative_tolerance * scale):
        raise ValueError("Native terminal current conservation failed")
    if np.any(np.max(abs(y.sum(axis=2)), axis=1) > relative_tolerance * scale):
        raise ValueError("Native terminal voltage gauge invariance failed")
    retained = [i for i in range(4) if i != reference_terminal]
    return y[:, retained][:, :, retained]


def terminate_bulk_for_screen(y4, bulk_to_emitter_admittance_S):
    """Schur-reduce an explicitly declared BN−E load for a device-only screen.

    E remains the reference coordinate; B,C are the measured order. This is a
    sensitivity diagnostic, not a surrogate for the exterior substrate Maxwell
    solve. A finite zero load is floating BN, not clamped BN.
    """
    yd = differential_device_basis(y4)
    load = np.asarray(bulk_to_emitter_admittance_S, dtype=complex)
    if load.shape != (len(yd),) or not np.isfinite(load).all() or (load.real < 0).any():
        raise ValueError("Explicit finite passive BN load at every frequency required")
    denominator = yd[:, 2, 2] + load
    if (abs(denominator) < 1e-30).any():
        raise ValueError("Bulk termination makes the screen singular")
    reduced = yd[:, :2, :2] - yd[:, :2, 2, None] * yd[:, None, 2, :2] / denominator[:, None, None]
    return reduced[:, [1, 0]][:, :, [1, 0]]
