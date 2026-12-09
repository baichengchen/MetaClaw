"""Semantic numeric quantities at native HFSS readback boundaries.

This module has no native, file or solver side effects. Callers own tolerances.
When no numerical tolerance is supplied, only 64 ULP serialization differences
between finite nonzero literals are allowed; zero values and symbolic references
remain exact. Unit conversion requires an explicit per-property opt-in.
"""
import math
import re
import struct
from decimal import Decimal, InvalidOperation

_QUANTITY_LITERAL = re.compile(r'([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*([A-Za-z_µμ][A-Za-z0-9_/^µμ]*|)')
_NONFINITE_QUANTITY = re.compile(r'([+-]?\s*(?:nan|infinity|inf))\s*([A-Za-z_µμ][A-Za-z0-9_/^µμ]*|)', re.I)
_QUANTITY_UNITS = {
    '': ('dimensionless', '', 1.), '1': ('dimensionless', '', 1.),
    'm': ('length', 'm', 1.), 'meter': ('length', 'm', 1.),
    'cm': ('length', 'cm', .01), 'centimeter': ('length', 'cm', .01),
    'mm': ('length', 'mm', .001), 'millimeter': ('length', 'mm', .001),
    'um': ('length', 'um', 1e-6), 'µm': ('length', 'um', 1e-6), 'μm': ('length', 'um', 1e-6),
    'micrometer': ('length', 'um', 1e-6), 'nm': ('length', 'nm', 1e-9),
    'in': ('length', 'in', .0254), 'mil': ('length', 'mil', .0000254),
    'Hz': ('frequency', 'Hz', 1.), 'kHz': ('frequency', 'kHz', 1e3),
    'MHz': ('frequency', 'MHz', 1e6), 'GHz': ('frequency', 'GHz', 1e9), 'THz': ('frequency', 'THz', 1e12),
    's': ('time', 's', 1.), 'ms': ('time', 'ms', 1e-3), 'us': ('time', 'us', 1e-6), 'ns': ('time', 'ns', 1e-9),
    'deg': ('angle', 'deg', math.pi/180), 'rad': ('angle', 'rad', 1.),
    'S/m': ('conductivity', 'S/m', 1.), 'S_per_meter': ('conductivity', 'S/m', 1.),
    'siemens/m': ('conductivity', 'S/m', 1.), 'siemens_per_meter': ('conductivity', 'S/m', 1.),
    'ohm': ('impedance', 'ohm', 1.), 'W': ('power', 'W', 1.), 'mW': ('power', 'mW', .001),
    'V/m': ('electric_field', 'V/m', 1.), 'V_per_meter': ('electric_field', 'V/m', 1.),
    'kg/m^3': ('density', 'kg/m^3', 1.), 'kg_per_meter_cubed': ('density', 'kg/m^3', 1.),
    # Native HFSS Gamma=alpha+j beta; nepers/radians are dimensionless, while
    # both components carry inverse length. Callers retain component semantics.
    'Np/m': ('inverse_length', 'per_meter', 1.), 'rad/m': ('inverse_length', 'per_meter', 1.),
    'Np_per_meter': ('inverse_length', 'per_meter', 1.),
    'rad_per_meter': ('inverse_length', 'per_meter', 1.),
    'per_meter': ('inverse_length', 'per_meter', 1.),
    'Np/mm': ('inverse_length', 'per_millimeter', 1000.),
    'rad/mm': ('inverse_length', 'per_millimeter', 1000.),
    'per_mm': ('inverse_length', 'per_millimeter', 1000.),
}


def finite_numeric(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return False
    try:
        number = float(value)
        return math.isfinite(number) and (number != 0 or value == 0)
    except (ValueError, OverflowError):
        return False


def _quantity_text(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        return None
    text = str(value).strip()
    if len(text) > 256:
        return None
    if text and (text[0] in ('\"', "'") or text[-1] in ('\"', "'")):
        if len(text) < 2 or text[0] != text[-1] or text[0] not in ('\"', "'"):
            return None
        text = text[1:-1].strip()
    return text


def parse_quantity(value, *, default_unit=None, dimension=None, unit_aliases=None):
    """Return finite (number, dimension, canonical_unit, SI scale), or None.

    A default unit is used only when the native value is a literal with no unit.
    It must be declared by the property caller; dimensions are never guessed.
    """
    text = _quantity_text(value)
    match = _QUANTITY_LITERAL.fullmatch(text) if text is not None else None
    if match is None:
        return None
    token = match[2] or (default_unit if default_unit is not None else '')
    if unit_aliases is not None:
        token = unit_aliases.get(token, token)
    unit = _QUANTITY_UNITS.get(token)
    if unit is None or dimension is not None and unit[0] != dimension:
        return None
    try:
        decimal = Decimal(match[1]); number = float(decimal)
    except (ValueError, InvalidOperation, OverflowError):
        return None
    if not decimal.is_finite() or not math.isfinite(number) or decimal != 0 and number == 0:
        return None
    return number, unit[0], unit[1], unit[2]


def source_quantity_value(value, expected_unit):
    """Native source getter aliases only; no SI-prefix case folding or tolerance."""
    aliases = {'w': 'W', 'deG': 'deg', 'dEg': 'deg', 'dEG': 'deg',
               'Deg': 'deg', 'DeG': 'deg', 'DEg': 'deg', 'DEG': 'deg'}
    parsed = parse_quantity(value, unit_aliases=aliases)
    return parsed[0] if parsed is not None and parsed[2] == expected_unit else None


def numeric_equal(expected, observed, *, rel_tol=None, abs_tol=None):
    """Caller tolerance, or a declared finite 64 ULP serialization bound."""
    if not finite_numeric(expected) or not finite_numeric(observed):
        return False
    a, b = float(expected), float(observed)
    if rel_tol is None and abs_tol is None:
        if a == 0 or b == 0:
            return a == b
        # Count representable IEEE-754 steps, including across exponent edges.
        # A magnitude-based ULP estimate can admit >64 steps below powers of 2.
        bits_a, bits_b = (struct.unpack('>Q', struct.pack('>d', value))[0] for value in (a, b))
        return math.copysign(1., a) == math.copysign(1., b) and abs(bits_a-bits_b) <= 64
    relative, absolute = 0. if rel_tol is None else rel_tol, 0. if abs_tol is None else abs_tol
    if not finite_numeric(relative) or not finite_numeric(absolute) or relative < 0 or absolute < 0:
        return False
    return abs(a-b) <= max(float(absolute), float(relative)*abs(a))


def quantities_equal(expected, observed, *, dimension=None, default_unit=None,
                     allow_unit_conversion=False, rel_tol=None, abs_tol=None):
    left = parse_quantity(expected, dimension=dimension, default_unit=default_unit)
    right = parse_quantity(observed, dimension=dimension, default_unit=default_unit)
    if left is None or right is None or left[1] != right[1]:
        return False
    if not allow_unit_conversion and left[2] != right[2]:
        return False
    # Preserve the caller's absolute tolerance in the expected property's unit.
    # Ratio first avoids changing even an identity conversion by rounding twice.
    a, b = left[0], right[0]*(right[3]/left[3]) if allow_unit_conversion else right[0]
    if right[0] != 0 and b == 0:
        return False
    return numeric_equal(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def expressions_equal(expected, observed, **policy):
    """Convenience for an unambiguous admitted literal-or-reference subset.

    This cannot admit arbitrary expression syntax. Callers with a prevalidated
    expression binding must use admitted_expression_equal instead.
    """
    if isinstance(expected, bool) or isinstance(observed, bool):
        return False
    a, b = _quantity_text(expected), _quantity_text(observed)
    if a is None or b is None:
        return False
    # Reject nonfinite/overflow/unknown-unit literal text before any shortcut.
    for text in (a, b):
        nf = _NONFINITE_QUANTITY.fullmatch(text)
        if nf:
            return False
    literal_a, literal_b = _QUANTITY_LITERAL.fullmatch(a), _QUANTITY_LITERAL.fullmatch(b)
    if literal_a is not None or literal_b is not None:
        return quantities_equal(expected, observed, **policy)
    return type(expected) is str and type(observed) is str and expected == observed


def admitted_expression_equal(expected, observed):
    """Exact identity only; the caller owns prior expression/name admission."""
    return type(expected) is str and type(observed) is str and expected == observed


def conductivity_class_equal(expected, observed):
    """Preserve the pinned native conductor classification, using exact decimals."""
    if any(parse_quantity(value, dimension='conductivity', default_unit='S/m') is None for value in (expected, observed)):
        return False
    values = [Decimal(_QUANTITY_LITERAL.fullmatch(_quantity_text(value))[1]) for value in (expected, observed)]
    return (values[0] < Decimal('100000')) == (values[1] < Decimal('100000'))


def integer_equal(expected, observed):
    def exact_integer(value):
        text = _quantity_text(value)
        match = _QUANTITY_LITERAL.fullmatch(text) if text is not None else None
        if match is None or match[2]:
            return None
        try:
            number = Decimal(match[1])
            return number if finite_numeric(number) and number == number.to_integral_value() else None
        except InvalidOperation:
            return None
    left, right = exact_integer(expected), exact_integer(observed)
    return left is not None and right is not None and left == right


def source_values_equal(expected, observed):
    """Exact typed source binding: no readback tolerance or unit conversion."""
    if isinstance(expected, bool) or isinstance(observed, bool):
        return type(expected) is bool and type(observed) is bool and expected is observed
    if type(expected) in (int, float) or type(observed) in (int, float):
        return (type(expected) in (int, float) and type(observed) in (int, float)
                and finite_numeric(expected) and finite_numeric(observed)
                and expected == observed)
    if isinstance(expected, dict):
        return isinstance(observed, dict) and set(expected) == set(observed) and all(source_values_equal(expected[k], observed[k]) for k in expected)
    if isinstance(expected, (list, tuple)):
        return type(expected) is type(observed) and len(expected) == len(observed) and all(source_values_equal(a,b) for a,b in zip(expected, observed))
    return type(expected) is type(observed) and expected == observed


def material_arguments_equal(expected, observed, *, symbolic_properties=()):
    """Native material argument tree; names/keys/order/other values stay exact."""
    if not isinstance(expected, (list, tuple)) or not isinstance(observed, (list, tuple)) or len(expected) != len(observed):
        return False
    properties = {'permittivity:=': ('dimensionless', ''), 'permeability:=': ('dimensionless', ''),
                  'conductivity:=': ('conductivity', 'S/m'), 'dielectric_loss_tangent:=': ('dimensionless', ''),
                  'magnetic_loss_tangent:=': ('dimensionless', '')}
    index = 0
    while index < len(expected):
        a, b = expected[index], observed[index]
        if isinstance(a, (list, tuple)):
            if not material_arguments_equal(a, b, symbolic_properties=symbolic_properties):
                return False
        elif isinstance(a, str) and a in properties and index+1 < len(expected):
            if a != b:
                return False
            dimension, unit = properties[a]
            match = (admitted_expression_equal(expected[index+1], observed[index+1]) if a in symbolic_properties
                     else quantities_equal(expected[index+1], observed[index+1], dimension=dimension, default_unit=unit))
            if not match:
                return False
            if dimension == 'conductivity':
                before = parse_quantity(expected[index+1], dimension=dimension, default_unit=unit)
                after = parse_quantity(observed[index+1], dimension=dimension, default_unit=unit)
                if before is not None and after is not None:
                    if not conductivity_class_equal(expected[index+1], observed[index+1]):
                        return False
            index += 1
        elif type(a) is not type(b) or a != b:
            return False
        index += 1
    return True


def native_inventory_equal(expected, observed, *, literal_variable_names=(), conductivity_variable_names=(), symbolic_material_properties=None):
    """Saved/reopened HFSS inventory with explicit quantity fields only.

    Project/design/object identities, rosters/order, IDs, booleans, enum values,
    setup/sweep names and symbolic dependencies remain exact.
    """
    def walk(a, b, path=(), unit=None):
        if path and path[-1] == 'units':
            return (type(a) is str and type(b) is str
                    and quantities_equal('1'+a, '1'+b, dimension='length'))
        if isinstance(a, dict):
            if not isinstance(b, dict) or set(a) != set(b):
                return False
            if path and path[-1] == 'material_definitions':
                return all(material_arguments_equal(a[key], b[key],
                    symbolic_properties=(symbolic_material_properties or {}).get(key, ())) for key in a)
            if path and path[-1] in {'variables', 'project_variables'}:
                return all((quantities_equal(a[key], b[key])
                            and (key not in conductivity_variable_names or conductivity_class_equal(a[key], b[key]))) if key in literal_variable_names
                           else admitted_expression_equal(a[key], b[key]) for key in a)
            local_unit = a.get('units', unit)
            return all(walk(a[key], b[key], path+(key,), local_unit) for key in a)
        if isinstance(a, (list, tuple)):
            if not isinstance(b, type(a)) or len(a) != len(b):
                return False
            if path and path[-1] == 'bounds':
                return all(quantities_equal(x, y, dimension='length', default_unit=unit or 'mm') for x, y in zip(a,b))
            return all(walk(x, y, path+(str(index),), unit) for index,(x,y) in enumerate(zip(a,b)))
        return type(a) is type(b) and a == b
    return walk(expected, observed)
