"""SI dimensional algebra, semantic quantity kinds and unit conversion.

Command 03 section 3: a dimension is an exact seven-entry rational exponent
vector in the order [kg, m, s, A, K, mol, cd]. Kinds separate quantities that
share exponents (Hz vs rad/s, angle vs ratio, absolute temperature vs
temperature difference, power vs power-wave amplitude). Unknown IDs are
errors, never a fallback to dimensionless.
"""
from __future__ import annotations

from fractions import Fraction
import math

from .records import RfDesignError, closed, finite_number

REGISTRY_VERSION = '1.0.0'
BASE_ORDER = ('kg', 'm', 's', 'A', 'K', 'mol', 'cd')
SPEED_OF_LIGHT_M_S = 299792458.0
VACUUM_PERMEABILITY_H_M = 1.25663706212e-6
VACUUM_PERMITTIVITY_F_M = 1.0/(VACUUM_PERMEABILITY_H_M*SPEED_OF_LIGHT_M_S**2)
FREE_SPACE_IMPEDANCE_OHM = VACUUM_PERMEABILITY_H_M*SPEED_OF_LIGHT_M_S


def _dim(*exponents):
    if len(exponents) != 7:
        raise ValueError('seven exponents required')
    return tuple(Fraction(e) for e in exponents)


H = Fraction(1, 2)
DIMENSIONS = {
    'dimensionless': _dim(0, 0, 0, 0, 0, 0, 0),
    'length': _dim(0, 1, 0, 0, 0, 0, 0),
    'area': _dim(0, 2, 0, 0, 0, 0, 0),
    'time': _dim(0, 0, 1, 0, 0, 0, 0),
    'inverse_time': _dim(0, 0, -1, 0, 0, 0, 0),
    'inverse_length': _dim(0, -1, 0, 0, 0, 0, 0),
    'current': _dim(0, 0, 0, 1, 0, 0, 0),
    'temperature': _dim(0, 0, 0, 0, 1, 0, 0),
    'resistance': _dim(1, 2, -3, -2, 0, 0, 0),
    'conductance': _dim(-1, -2, 3, 2, 0, 0, 0),
    'capacitance': _dim(-1, -2, 4, 2, 0, 0, 0),
    'inductance': _dim(1, 2, -2, -2, 0, 0, 0),
    'conductivity': _dim(-1, -3, 3, 2, 0, 0, 0),
    'resistivity': _dim(1, 3, -3, -2, 0, 0, 0),
    'permittivity': _dim(-1, -3, 4, 2, 0, 0, 0),
    'permeability': _dim(1, 1, -2, -2, 0, 0, 0),
    'voltage': _dim(1, 2, -3, -1, 0, 0, 0),
    'electric_field': _dim(1, 1, -3, -1, 0, 0, 0),
    'magnetic_field': _dim(0, -1, 0, 1, 0, 0, 0),
    'power': _dim(1, 2, -3, 0, 0, 0, 0),
    'power_wave': _dim(H, 1, -3*H, 0, 0, 0, 0),
    'thermal_conductivity': _dim(1, 1, -3, 0, -1, 0, 0),
    'thermal_resistance': _dim(-1, -2, 3, 0, 1, 0, 0),
    'magnetic_flux': _dim(1, 2, -2, -1, 0, 0, 0),
    'current_density': _dim(0, -2, 0, 1, 0, 0, 0),
    'power_density': _dim(1, 0, -3, 0, 0, 0, 0),
}

# kind -> (dimension, canonical unit, role)
KINDS = {
    'length': ('length', 'm', 'linear'),
    'area': ('area', 'm^2', 'linear'),
    'time': ('time', 's', 'linear'),
    'frequency': ('inverse_time', 'Hz', 'linear'),
    'angular_frequency': ('inverse_time', 'rad/s', 'linear'),
    'wavenumber': ('inverse_length', 'rad/m', 'linear'),
    'angle': ('dimensionless', 'rad', 'angle'),
    'solid_angle': ('dimensionless', 'sr', 'solid_angle'),
    'count': ('dimensionless', '1', 'linear'),
    'linear_power_ratio': ('dimensionless', '1', 'linear'),
    'linear_amplitude_ratio': ('dimensionless', '1', 'linear'),
    'relative_permittivity': ('dimensionless', '1', 'linear'),
    'relative_permeability': ('dimensionless', '1', 'linear'),
    'loss_tangent': ('dimensionless', '1', 'linear'),
    'log_power_ratio': ('dimensionless', 'dB', 'log_power_ratio'),
    'log_amplitude_ratio': ('dimensionless', 'dB', 'log_amplitude_ratio'),
    'log_absolute_power': ('power', 'dBm', 'log_absolute_power'),
    'absolute_temperature': ('temperature', 'K', 'absolute_temperature'),
    'temperature_difference': ('temperature', 'K', 'temperature_difference'),
    'current': ('current', 'A', 'linear'),
    'voltage': ('voltage', 'V', 'linear'),
    'resistance': ('resistance', 'ohm', 'linear'),
    'conductance': ('conductance', 'S', 'linear'),
    'capacitance': ('capacitance', 'F', 'linear'),
    'inductance': ('inductance', 'H', 'linear'),
    'conductivity': ('conductivity', 'S/m', 'linear'),
    'resistivity': ('resistivity', 'ohm m', 'linear'),
    'permittivity': ('permittivity', 'F/m', 'linear'),
    'permeability': ('permeability', 'H/m', 'linear'),
    'electric_field': ('electric_field', 'V/m', 'linear'),
    'magnetic_field': ('magnetic_field', 'A/m', 'linear'),
    'power': ('power', 'W', 'linear'),
    'power_wave_amplitude': ('power_wave', 'sqrt(W)', 'linear'),
    'thermal_conductivity': ('thermal_conductivity', 'W/(m K)', 'linear'),
    'thermal_resistance': ('thermal_resistance', 'K/W', 'linear'),
    'magnetic_flux': ('magnetic_flux', 'V s', 'linear'),
    'current_density': ('current_density', 'A/m^2', 'linear'),
    'power_density': ('power_density', 'W/m^2', 'linear'),
}

# unit -> (kinds it may express, scale into the kind's canonical unit, affine offset)
UNITS = {
    'm': (('length',), 1.0, 0.0), 'mm': (('length',), 1e-3, 0.0),
    'um': (('length',), 1e-6, 0.0), 'nm': (('length',), 1e-9, 0.0),
    'm^2': (('area',), 1.0, 0.0), 'mm^2': (('area',), 1e-6, 0.0),
    's': (('time',), 1.0, 0.0), 'ns': (('time',), 1e-9, 0.0), 'ps': (('time',), 1e-12, 0.0),
    'Hz': (('frequency',), 1.0, 0.0), 'kHz': (('frequency',), 1e3, 0.0),
    'MHz': (('frequency',), 1e6, 0.0), 'GHz': (('frequency',), 1e9, 0.0),
    'rad/s': (('angular_frequency',), 1.0, 0.0),
    'rad/m': (('wavenumber',), 1.0, 0.0),
    'rad': (('angle',), 1.0, 0.0), 'deg': (('angle',), math.pi/180.0, 0.0),
    'sr': (('solid_angle',), 1.0, 0.0),
    '1': (('count', 'linear_power_ratio', 'linear_amplitude_ratio', 'relative_permittivity',
           'relative_permeability', 'loss_tangent'), 1.0, 0.0),
    'dB': (('log_power_ratio', 'log_amplitude_ratio'), 1.0, 0.0),
    'dBm': (('log_absolute_power',), 1.0, 0.0),
    'K': (('absolute_temperature', 'temperature_difference'), 1.0, 0.0),
    'degC': (('absolute_temperature',), 1.0, 273.15),
    'delta_degC': (('temperature_difference',), 1.0, 0.0),
    'A': (('current',), 1.0, 0.0), 'mA': (('current',), 1e-3, 0.0),
    'V': (('voltage',), 1.0, 0.0), 'mV': (('voltage',), 1e-3, 0.0),
    'ohm': (('resistance',), 1.0, 0.0), 'S': (('conductance',), 1.0, 0.0),
    'F': (('capacitance',), 1.0, 0.0), 'pF': (('capacitance',), 1e-12, 0.0),
    'fF': (('capacitance',), 1e-15, 0.0),
    'H': (('inductance',), 1.0, 0.0), 'nH': (('inductance',), 1e-9, 0.0),
    'pH': (('inductance',), 1e-12, 0.0),
    'S/m': (('conductivity',), 1.0, 0.0), 'ohm m': (('resistivity',), 1.0, 0.0),
    'F/m': (('permittivity',), 1.0, 0.0), 'H/m': (('permeability',), 1.0, 0.0),
    'V/m': (('electric_field',), 1.0, 0.0), 'A/m': (('magnetic_field',), 1.0, 0.0),
    'W': (('power',), 1.0, 0.0), 'mW': (('power',), 1e-3, 0.0),
    'sqrt(W)': (('power_wave_amplitude',), 1.0, 0.0),
    'W/(m K)': (('thermal_conductivity',), 1.0, 0.0),
    'K/W': (('thermal_resistance',), 1.0, 0.0),
    'V s': (('magnetic_flux',), 1.0, 0.0),
    'A/m^2': (('current_density',), 1.0, 0.0),
    'W/m^2': (('power_density',), 1.0, 0.0),
}


def register_dimension(dimension_id, exponents):
    if dimension_id in DIMENSIONS:
        raise RfDesignError('DUPLICATE_REGISTRY_ENTRY', 'dimension already registered', dimension_id)
    DIMENSIONS[dimension_id] = _dim(*exponents)


def register_kind(kind_id, dimension_id, canonical_unit, role='linear'):
    if kind_id in KINDS:
        raise RfDesignError('DUPLICATE_REGISTRY_ENTRY', 'quantity kind already registered', kind_id)
    if dimension_id not in DIMENSIONS:
        raise RfDesignError('UNKNOWN_DIMENSION', 'dimension is not registered', dimension_id)
    KINDS[kind_id] = (dimension_id, canonical_unit, role)


def register_unit(unit_id, kinds, scale, offset=0.0):
    if unit_id in UNITS:
        raise RfDesignError('DUPLICATE_REGISTRY_ENTRY', 'unit already registered', unit_id)
    for kind in kinds:
        if kind not in KINDS:
            raise RfDesignError('UNKNOWN_QUANTITY_KIND', 'quantity kind is not registered', kind)
    if not (math.isfinite(scale) and scale > 0 and math.isfinite(offset)):
        raise RfDesignError('INVALID_UNIT', 'scale must be positive and finite', unit_id)
    UNITS[unit_id] = (tuple(kinds), float(scale), float(offset))


def dimension_of(kind):
    if kind not in KINDS:
        raise RfDesignError('UNKNOWN_QUANTITY_KIND', f'quantity kind {kind!r} is not registered')
    return DIMENSIONS[KINDS[kind][0]]


def dimension_to_record(dimension_id):
    if dimension_id not in DIMENSIONS:
        raise RfDesignError('UNKNOWN_DIMENSION', 'dimension is not registered', dimension_id)
    return {'id': dimension_id, 'base_order': list(BASE_ORDER),
            'exponents': [{'numerator': e.numerator, 'denominator': e.denominator}
                          for e in DIMENSIONS[dimension_id]]}


def dimension_from_record(record):
    closed(record, 'dimension', ('id', 'base_order', 'exponents'))
    if list(record['base_order']) != list(BASE_ORDER) or len(record['exponents']) != 7:
        raise RfDesignError('INVALID_DIMENSION', 'base order must be ' + ','.join(BASE_ORDER))
    result = []
    for index, entry in enumerate(record['exponents']):
        closed(entry, f'dimension.exponents[{index}]', ('numerator', 'denominator'))
        n, d = entry['numerator'], entry['denominator']
        if type(n) is not int or type(d) is not int or d <= 0 or math.gcd(n, d) != 1:
            raise RfDesignError('INVALID_DIMENSION', 'exponents are reduced rationals with a '
                                'positive denominator', f'dimension.exponents[{index}]')
        result.append(Fraction(n, d))
    return tuple(result)


def registry_record():
    """Serializable registry; exponents are exact rationals, not floats."""
    return {
        'schema': 'metahz.rfdesign-unit-registry/v1', 'registry_version': REGISTRY_VERSION,
        'dimensions': [dimension_to_record(key) for key in sorted(DIMENSIONS)],
        'quantity_kinds': [{'id': key, 'dimension_id': KINDS[key][0], 'canonical_unit_id': KINDS[key][1],
                            'role': KINDS[key][2],
                            'allowed_unit_ids': sorted(u for u, spec in UNITS.items() if key in spec[0])}
                           for key in sorted(KINDS)],
        'units': [{'id': key, 'quantity_kinds': list(UNITS[key][0]), 'scale': UNITS[key][1],
                   'offset': UNITS[key][2]} for key in sorted(UNITS)],
    }


def _resolve(unit, kind, path):
    if not isinstance(unit, str) or unit not in UNITS:
        raise RfDesignError('UNKNOWN_UNIT', f'unit {unit!r} is not registered', path)
    kinds = UNITS[unit][0]
    if kind is None:
        if len(kinds) != 1:
            raise RfDesignError('MISSING_QUANTITY_KIND', f'unit {unit!r} needs quantity_kind '
                                f'(one of {", ".join(kinds)})', path)
        kind = kinds[0]
    elif kind not in KINDS:
        raise RfDesignError('UNKNOWN_QUANTITY_KIND', f'quantity kind {kind!r} is not registered', path)
    elif kind not in kinds:
        raise RfDesignError('UNIT_MISMATCH', f'unit {unit!r} cannot express {kind}', path)
    return kind


def to_canonical(value, unit, kind=None, path='quantity'):
    """Return (canonical value, canonical unit, kind). dB/dBm stay logarithmic."""
    value = finite_number(value, path + '.value')
    kind = _resolve(unit, kind, path)
    _, scale, offset = UNITS[unit]
    if kind == 'temperature_difference':
        offset = 0.0
    canonical = finite_number(value*scale + offset, path + '.canonical_value')
    if kind == 'absolute_temperature' and canonical < 0:
        raise RfDesignError('OUT_OF_DOMAIN', 'absolute temperature below 0 K', path)
    return canonical, KINDS[kind][1], kind


def from_canonical(value, unit, kind=None, path='quantity'):
    """Display conversion; the inverse of ``to_canonical``."""
    value = finite_number(value, path + '.value')
    kind = _resolve(unit, kind, path)
    _, scale, offset = UNITS[unit]
    if kind == 'temperature_difference':
        offset = 0.0
    return finite_number((value - offset)/scale, path + '.display_value')


def quantity(value, unit, kind=None, path='quantity'):
    canonical, canonical_unit, kind = to_canonical(value, unit, kind, path)
    return {'value': canonical, 'unit': canonical_unit, 'quantity_kind': kind}


def validate_quantity(record, path='quantity', kind=None):
    """Validate a wire Quantity and return its canonical form."""
    closed(record, path, ('value', 'unit'), ('quantity_kind',))
    declared = record.get('quantity_kind')
    if kind is not None and declared is not None and declared != kind:
        raise RfDesignError('UNIT_MISMATCH', f'expected {kind}, got {declared}', path)
    return quantity(record['value'], record['unit'], kind if kind is not None else declared, path)


# -- logarithmic conversions: explicit, never an ordinary scale entry ---------

def db_from_power_ratio(ratio):
    ratio = finite_number(ratio, 'ratio')
    if ratio <= 0:
        raise RfDesignError('OUT_OF_DOMAIN', 'power ratio must be positive', 'ratio')
    return 10.0*math.log10(ratio)


def db_from_amplitude_ratio(ratio):
    ratio = finite_number(ratio, 'ratio')
    if ratio <= 0:
        raise RfDesignError('OUT_OF_DOMAIN', 'amplitude ratio must be positive', 'ratio')
    return 20.0*math.log10(ratio)


def power_ratio_from_db(db):
    return _power_of_ten(finite_number(db, 'db')/10.0)


def amplitude_ratio_from_db(db):
    return _power_of_ten(finite_number(db, 'db')/20.0)


def watts_from_dbm(dbm):
    return _power_of_ten(finite_number(dbm, 'dbm')/10.0 - 3.0)


def _power_of_ten(exponent):
    try:
        return finite_number(10.0**exponent, 'log_conversion')
    except OverflowError:
        raise RfDesignError('NON_FINITE_NUMBER', 'logarithmic conversion exceeds finite range') from None


def dbm_from_watts(watts):
    watts = finite_number(watts, 'watts')
    if watts <= 0:
        raise RfDesignError('OUT_OF_DOMAIN', 'power must be positive for dBm', 'watts')
    return 10.0*math.log10(watts/1e-3)


def linear_from_log(record, path='quantity'):
    """Convert a dB/dBm Quantity to its linear Quantity; the kind is mandatory."""
    closed(record, path, ('value', 'unit'), ('quantity_kind',))
    kind = record.get('quantity_kind')
    if kind is None:
        raise RfDesignError('MISSING_QUANTITY_KIND', 'a logarithmic conversion needs the '
                            'power/amplitude kind', path)
    canonical = validate_quantity(record, path)
    if kind == 'log_power_ratio':
        return quantity(power_ratio_from_db(canonical['value']), '1', 'linear_power_ratio')
    if kind == 'log_amplitude_ratio':
        return quantity(amplitude_ratio_from_db(canonical['value']), '1', 'linear_amplitude_ratio')
    if kind == 'log_absolute_power':
        return quantity(watts_from_dbm(canonical['value']), 'W', 'power')
    raise RfDesignError('UNIT_MISMATCH', f'{kind} is not logarithmic', path)


# -- dimensional algebra -------------------------------------------------------

_LOG_ROLES = ('log_power_ratio', 'log_amplitude_ratio', 'log_absolute_power')


class Q:
    """A canonical-SI value with an exact dimension and an optional semantic kind."""

    __slots__ = ('value', 'dim', 'kind')

    def __init__(self, value, dim, kind=None):
        if isinstance(value, complex):
            if not (math.isfinite(value.real) and math.isfinite(value.imag)):
                raise RfDesignError('NON_FINITE_NUMBER', 'value must be finite')
        elif type(value) not in (int, float) or not math.isfinite(value):
            raise RfDesignError('NON_FINITE_NUMBER', 'value must be a finite number')
        self.value, self.dim, self.kind = value, tuple(dim), kind

    @classmethod
    def of(cls, value, unit, kind=None):
        canonical, _, kind = to_canonical(value, unit, kind)
        if KINDS[kind][2] in _LOG_ROLES:
            raise RfDesignError('UNIT_MISMATCH', 'convert logarithmic values with linear_from_log '
                                'before dimensional algebra')
        return cls(canonical, dimension_of(kind), kind)

    def _algebra(self, other, sign):
        if not isinstance(other, Q):
            other = Q(other, DIMENSIONS['dimensionless'], None)
        return other, tuple(a + sign*b for a, b in zip(self.dim, other.dim))

    def __mul__(self, other):
        other, dim = self._algebra(other, 1)
        return Q(self.value*other.value, dim)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other, dim = self._algebra(other, -1)
        if other.value == 0:
            raise RfDesignError('OUT_OF_DOMAIN', 'division by zero')
        return Q(self.value/other.value, dim)

    def __pow__(self, exponent):
        exponent = Fraction(exponent)
        if isinstance(self.value, complex) or (self.value < 0 and exponent.denominator != 1):
            raise RfDesignError('OUT_OF_DOMAIN', 'fractional power of a non-real or negative value')
        return Q(self.value**float(exponent), tuple(e*exponent for e in self.dim))

    def sqrt(self):
        return self**Fraction(1, 2)

    def abs2(self):
        """|x|^2, e.g. a sqrt(W) wave amplitude squared is watts."""
        return Q(abs(self.value)**2, tuple(2*e for e in self.dim))

    def _additive(self, other, subtract):
        if not isinstance(other, Q):
            raise RfDesignError('UNIT_MISMATCH', 'cannot combine a quantity with a bare number')
        if self.dim != other.dim:
            raise RfDesignError('UNIT_MISMATCH', 'addition requires equal dimensions')
        a, b = self.kind, other.kind
        absolute, delta = 'absolute_temperature', 'temperature_difference'
        if absolute in (a, b) or delta in (a, b):
            if subtract and a == b == absolute:
                kind = delta
            elif a == absolute and b == delta:
                kind = absolute
            elif not subtract and a == delta and b == absolute:
                kind = absolute
            elif a == b == delta:
                kind = delta
            else:
                raise RfDesignError('UNIT_MISMATCH', 'undefined temperature combination')
        elif a is not None and b is not None and a != b:
            raise RfDesignError('UNIT_MISMATCH', f'cannot combine {a} with {b}')
        else:
            kind = a if a is not None else b
        return Q(self.value - other.value if subtract else self.value + other.value, self.dim, kind)

    def __add__(self, other):
        return self._additive(other, False)

    def __sub__(self, other):
        return self._additive(other, True)

    def as_kind(self, kind):
        """Attach a semantic kind after algebra; the dimension must already agree."""
        if dimension_of(kind) != self.dim:
            raise RfDesignError('UNIT_MISMATCH', f'dimension does not match {kind}')
        if 'angle' in (kind,) or KINDS[kind][2] in _LOG_ROLES:
            raise RfDesignError('UNIT_MISMATCH', f'{kind} needs an explicit conversion, not a relabel')
        return Q(self.value, self.dim, kind)

    def has_dimension(self, dimension_id):
        return self.dim == DIMENSIONS[dimension_id]

    def record(self):
        if self.kind is None:
            raise RfDesignError('MISSING_QUANTITY_KIND', 'attach a kind before serializing')
        return {'value': self.value, 'unit': KINDS[self.kind][1], 'quantity_kind': self.kind}


def omega_from_frequency(frequency):
    """The only route from Hz to rad/s; dimensional equality cannot supply 2*pi."""
    if not isinstance(frequency, Q) or frequency.kind != 'frequency':
        raise RfDesignError('UNIT_MISMATCH', 'omega_from_frequency needs a frequency in Hz')
    return Q(2.0*math.pi*frequency.value, frequency.dim, 'angular_frequency')


def _angle_argument(q, name):
    if not isinstance(q, Q) or q.kind != 'angle':
        raise RfDesignError('UNIT_MISMATCH', f'{name} requires an angle, not '
                            + (str(q.kind) if isinstance(q, Q) else 'a bare number'))
    return q.value


def sin(q):
    return Q(math.sin(_angle_argument(q, 'sin')), DIMENSIONS['dimensionless'], 'linear_amplitude_ratio')


def cos(q):
    return Q(math.cos(_angle_argument(q, 'cos')), DIMENSIONS['dimensionless'], 'linear_amplitude_ratio')


def log10(q):
    if not isinstance(q, Q) or not q.has_dimension('dimensionless') or q.kind in ('angle', 'solid_angle'):
        raise RfDesignError('UNIT_MISMATCH', 'log10 requires a dimensionless ratio')
    if isinstance(q.value, complex) or q.value <= 0:
        raise RfDesignError('OUT_OF_DOMAIN', 'log10 requires a positive real input')
    return math.log10(q.value)


def phase_error(a_rad, b_rad):
    """Circular difference atan2(sin(a-b), cos(a-b)) in (-pi, pi]."""
    delta = finite_number(a_rad, 'a') - finite_number(b_rad, 'b')
    return math.atan2(math.sin(delta), math.cos(delta))
