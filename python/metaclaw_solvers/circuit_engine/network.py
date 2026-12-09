"""Lossless file IO for explicitly normalized frequency-tabulated S networks.

``metaclaw.passive-network/1`` is a self-contained JSON network-file format,
not Touchstone. Rows are frequencies; matrix axes are outgoing, incoming in
``ports`` order. Frequencies in the file are exact decimal strings in
``frequency_unit``; the API uses Hz. This preserves the exact float64 sample
grid through unit conversion, including off-integer frequencies. Real positive
reference impedances and RMS power waves use +j omega t,
currents entering the network, a=(V+R I)/(2 sqrt(R)), b=(V-R I)/(2 sqrt(R)).
Port reference planes and source provenance are required, never inferred.

IO preserves data and conventions; passivity/reciprocity admission belongs to
the coupling layer. No interpolation, extrapolation or model fitting occurs.
The existing measurement Touchstone reader cannot express this full metadata
contract (including unequal port references); it is deliberately not reused.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
from types import MappingProxyType
from collections.abc import Mapping

import numpy as np


SCHEMA = 'metaclaw.passive-network/1'
WAVE_CONVENTION = 'power-rms:+jwt'
FREQUENCY_UNITS = {'Hz': 1., 'kHz': 1e3, 'MHz': 1e6, 'GHz': 1e9}
_FREQUENCY_EXPONENTS = {'Hz': 0, 'kHz': 3, 'MHz': 6, 'GHz': 9}


def _shift_decimal(value, exponent):
    # Constructing from the tuple shifts an exact decimal without consulting
    # the caller's Decimal precision or rounding mode.
    parts = value.as_tuple()
    return Decimal((parts.sign, parts.digits, parts.exponent+exponent))


def _read_frequencies(values, unit):
    if not isinstance(values, list) or any(not isinstance(x, str) for x in values):
        raise ValueError('frequency entries must be exact decimal strings in the declared unit')
    try:
        decimal = [Decimal(x) for x in values]
    except InvalidOperation as exc:
        raise ValueError('invalid decimal frequency string') from exc
    if any(not x.is_finite() for x in decimal):
        raise ValueError('finite decimal frequency strings required')
    return np.asarray([float(_shift_decimal(x, _FREQUENCY_EXPONENTS[unit])) for x in decimal],
                      dtype=np.float64)


def _labels(values, name, *, unique=False):
    if isinstance(values, (str, bytes)):
        raise ValueError(f'{name} must be an ordered sequence of labels')
    labels = tuple(values)
    if (not labels or any(not isinstance(x, str) or not x.strip() or x != x.strip()
                          for x in labels) or (unique and len(set(labels)) != len(labels))):
        raise ValueError(f'{name} requires nonempty' + (' unique' if unique else '') + ' labels')
    return labels


def _freeze(value):
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError('provenance keys must be strings')
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and np.isfinite(value):
        return value
    raise ValueError('provenance must contain finite JSON values only')


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class NetworkData:
    frequency_hz: np.ndarray
    scattering: np.ndarray
    ports: tuple[str, ...]
    reference_ohms: np.ndarray
    frequency_unit: str = 'GHz'
    wave_convention: str = WAVE_CONVENTION
    reference_plane: tuple[str, ...] = ()
    provenance: Mapping = field(default_factory=dict)

    def __post_init__(self):
        ports = _labels(self.ports, 'ports', unique=True)
        planes = _labels(self.reference_plane, 'reference_plane')
        if len(planes) != len(ports):
            raise ValueError('one reference plane per ordered port required')
        if self.frequency_unit not in FREQUENCY_UNITS:
            raise ValueError('explicit Hz, kHz, MHz or GHz frequency unit required')
        if self.wave_convention != WAVE_CONVENTION:
            raise ValueError('only power-rms:+jwt with entering currents is admitted')
        if np.iscomplexobj(self.frequency_hz) or np.iscomplexobj(self.reference_ohms):
            raise ValueError('frequencies and reference impedances must be real')
        f = np.asarray(self.frequency_hz, dtype=np.float64)
        s = np.asarray(self.scattering, dtype=np.complex128)
        r = np.asarray(self.reference_ohms, dtype=np.float64)
        if (f.ndim != 1 or not f.size or not np.isfinite(f).all() or np.any(f <= 0)
                or np.any(np.diff(f) <= 0)):
            raise ValueError('positive finite strictly increasing frequency_hz required')
        if s.shape != (f.size, len(ports), len(ports)) or not np.isfinite(s).all():
            raise ValueError('finite full frequency-by-outgoing-by-incoming S matrix required')
        if r.shape != (len(ports),) or not np.isfinite(r).all() or np.any(r <= 0):
            raise ValueError('one finite real positive reference impedance per port required')
        if not isinstance(self.provenance, Mapping) or not self.provenance:
            raise ValueError('explicit nonempty source provenance required')
        object.__setattr__(self, 'ports', ports)
        object.__setattr__(self, 'reference_plane', planes)
        object.__setattr__(self, 'provenance', _freeze(self.provenance))
        for name, value in (('frequency_hz', f), ('scattering', s), ('reference_ohms', r)):
            value = value.copy(); value.flags.writeable = False
            object.__setattr__(self, name, value)

    def permuted(self, order):
        """Reorder both matrix axes and all port metadata consistently."""
        order = tuple(order)
        if order and all(isinstance(x, str) for x in order):
            if set(order) != set(self.ports) or len(order) != len(self.ports):
                raise ValueError('order must be a complete port permutation')
            indices = tuple(self.ports.index(x) for x in order)
        else:
            if (any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer))
                    for x in order) or sorted(order) != list(range(len(self.ports)))):
                raise ValueError('order must be a complete port permutation')
            indices = order
        return NetworkData(self.frequency_hz, self.scattering[:, indices, :][:, :, indices],
            tuple(self.ports[x] for x in indices), self.reference_ohms[list(indices)],
            self.frequency_unit, self.wave_convention,
            tuple(self.reference_plane[x] for x in indices), self.provenance)


def write_network(path, network):
    """Write one explicit JSON network file with unrounded complex128 values."""
    if not isinstance(network, NetworkData):
        raise TypeError('NetworkData required')
    row = {'schema': SCHEMA, 'parameter_type': 'S', 'ports': list(network.ports),
           'reference_ohms': network.reference_ohms.tolist(),
           'reference_plane': list(network.reference_plane),
           'frequency_unit': network.frequency_unit,
           'frequency': [str(_shift_decimal(Decimal.from_float(float(x)),
                         -_FREQUENCY_EXPONENTS[network.frequency_unit])) for x in network.frequency_hz],
           'wave_convention': network.wave_convention,
           'scattering_real': network.scattering.real.tolist(),
           'scattering_imag': network.scattering.imag.tolist(),
           'provenance': _plain(network.provenance)}
    path = Path(path)
    path.write_text(json.dumps(row, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return path


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate network field: {key}')
        result[key] = value
    return result


def read_network(path):
    """Read only the explicit versioned format; unknown/missing metadata rejects."""
    row = json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=_unique_object,
                     parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON number')))
    fields = {'schema', 'parameter_type', 'ports', 'reference_ohms', 'reference_plane',
              'frequency_unit', 'frequency', 'wave_convention', 'scattering_real',
              'scattering_imag', 'provenance'}
    if not isinstance(row, dict) or set(row) != fields:
        raise ValueError('network file fields missing or unknown')
    if row['schema'] != SCHEMA or row['parameter_type'] != 'S':
        raise ValueError('unsupported network schema or parameter type')
    if row['frequency_unit'] not in FREQUENCY_UNITS:
        raise ValueError('unsupported network frequency unit')
    real = np.asarray(row['scattering_real'], dtype=np.float64)
    imag = np.asarray(row['scattering_imag'], dtype=np.float64)
    if real.shape != imag.shape:
        raise ValueError('S real/imaginary matrix shapes must match exactly')
    return NetworkData(_read_frequencies(row['frequency'], row['frequency_unit']),
        real+1j*imag, row['ports'], row['reference_ohms'], row['frequency_unit'],
        row['wave_convention'], row['reference_plane'], row['provenance'])
