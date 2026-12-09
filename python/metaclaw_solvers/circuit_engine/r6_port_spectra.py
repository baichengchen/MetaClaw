"""Pass measured R6 terminal histories and spectra to the Rust HARP diagnostics."""
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .r6_native import build_example


@lru_cache(maxsize=1)
def prepare(repo):
    """Prepare the offline worker before a probe acquires native GPU resources."""
    return build_example(repo, 'r6_port_spectra')


def _invoke(repo, payload, *args):
    child = subprocess.run([str(prepare(repo)), *args], input=json.dumps(payload, allow_nan=False),
                           capture_output=True, text=True, check=True)
    reply = json.loads(child.stdout)
    if 'refused' in reply:
        raise ValueError(reply['refused'])
    return reply['result']


def _complex_parts(result, name, shape):
    parts = np.asarray(result[name], dtype=float)
    if parts.shape != (*shape, 2) or not np.isfinite(parts).all():
        raise ValueError(f'Invalid Rust output for {name}')
    return parts[..., 0] + 1j * parts[..., 1]


def observe(repo, history, driven, frequencies_hz, dt_s, reference_ohm):
    """Read full/prefix Fourier observations of one recorded excitation."""
    history = np.asarray(history)
    if (history.ndim != 3 or history.shape[0] == 0 or history.shape[1] not in (1, 2)
            or history.shape[2] != 3 or history.dtype.kind != 'f' or history.dtype.itemsize != 8):
        raise ValueError('Complete aligned FP64 history for one or two ports required')
    steps, ports, _ = history.shape
    frequencies = np.asarray(frequencies_hz, dtype=float)
    if frequencies.ndim != 1 or not frequencies.size:
        raise ValueError('A finite positive frequency vector is required')
    if not isinstance(driven, (int, np.integer)) or not 0 <= driven < ports:
        raise ValueError('Driven column is outside measured terminal history')
    payload = dict(steps=steps, ports=ports, driven=int(driven),
                   frequencies_hz=frequencies.tolist(), dt_s=float(dt_s),
                   reference_ohm=float(reference_ohm))
    with TemporaryDirectory(prefix='harp-r6-history-') as directory:
        path = Path(directory) / 'history.f64le'
        history.astype('<f8', copy=False).tofile(path)
        result = _invoke(repo, payload, '--observe-history', str(path))
    for name in ('voltage', 'prefix_voltage'):
        result[name] = _complex_parts(result, name, (frequencies.size, ports))
    for name in ('source_current', 'prefix_source_current'):
        result[name] = _complex_parts(result, name, (frequencies.size,))
    valid = np.asarray(result['source_valid'])
    scale = result['source_scale']
    tail = result['last_tenth_voltage_over_peak']
    if (valid.dtype != np.bool_ or valid.shape != (frequencies.size,)
            or result['prefix_samples'] != max(1, 3 * steps // 4)
            or scale is None or not np.isfinite(scale) or scale < 0.
            or (tail is not None and (not np.isfinite(tail) or not 0. <= tail <= 1.))):
        raise ValueError('Incomplete Rust aperture observations')
    result['source_valid'] = valid
    return result


def field_energy(repo, electric, magnetic):
    """Reduce one complete energy-normalized field observation in Rust."""
    electric, magnetic = np.asarray(electric), np.asarray(magnetic)
    width = electric.dtype.itemsize
    if (electric.ndim != 1 or magnetic.ndim != 1 or not electric.size or not magnetic.size
            or electric.dtype.kind != 'f' or magnetic.dtype.kind != 'f'
            or width != magnetic.dtype.itemsize or width not in (4, 8)):
        raise ValueError('Nonempty FP32 or FP64 field vectors of matching precision required')
    dtype = np.dtype(f'<f{width}')
    command = [str(prepare(repo)), '--field-energy', str(electric.size), str(magnetic.size),
               f'f{width * 8}']
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            with child.stdin as stream:
                for field in (electric, magnetic):
                    stream.write(memoryview(np.ascontiguousarray(field, dtype=dtype)).cast('B'))
        except BrokenPipeError:
            # The worker can refuse content before consuming the entire frame.
            pass
        payload = child.stdout.read()
        if child.wait():
            raise RuntimeError('Rust field-energy observation failed')
    result = json.loads(payload)
    if not isinstance(result, dict):
        raise ValueError('Invalid Rust field-energy reply')
    if 'refused' in result:
        raise ValueError(result['refused'])
    energy = result.get('result')
    if type(energy) is not float or not np.isfinite(energy) or energy < 0.:
        raise ValueError('Invalid Rust field-energy output')
    return energy


def pulse_end_seconds(repo, source_width_hz):
    """Return the original R6 observation cutoff for a finite source width."""
    seconds = _invoke(repo, None, '--pulse-end-seconds', repr(float(source_width_hz)))
    if seconds is None:
        return np.inf
    if type(seconds) is not float or not np.isfinite(seconds) or seconds < 0.:
        raise ValueError('Invalid Rust pulse-end time')
    return seconds


def extract(repo, voltage, source_current, resistances):
    v = np.asarray(voltage, dtype=complex)
    source = np.asarray(source_current, dtype=complex)
    r = np.asarray(resistances, dtype=float)
    if v.ndim != 3 or v.shape != source.shape or v.shape[1:] != (r.size, r.size) or r.ndim != 1:
        raise ValueError('Complete aligned voltage/current port matrices required')
    if not (np.isfinite(v).all() and np.isfinite(source).all() and np.isfinite(r).all()):
        raise ValueError('Finite spectra and positive resistances required')
    payload = {
        'voltage': np.stack((v.real, v.imag), axis=-1).tolist(),
        'source_current': np.stack((source.real, source.imag), axis=-1).tolist(),
        'resistances': r.tolist(),
    }
    result = _invoke(repo, payload)
    for name in ('S', 'incident', 'reflected', 'current_into'):
        result[name] = _complex_parts(result, name, v.shape)
    conditions = np.asarray(result['incident_condition'], dtype=float)
    power_error = result['power_identity_absolute_error']
    if (conditions.shape != (v.shape[0],) or not np.isfinite(conditions).all()
            or not isinstance(power_error, (int, float)) or not np.isfinite(power_error)):
        raise ValueError('Incomplete Rust Norton diagnostics')
    return result
