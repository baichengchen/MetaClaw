"""Source-bound saved cylinder operand checks; no CSG or native admission.

Uses the shared AEDT scanner and the existing bounded saved-history tree.
Only circular cylinders in untranslated-axis, unit-scale source frames and
literal native translations are covered. Full Boolean graph and RF audits
remain separate, including when a consumed operand retains valid history.
"""
from decimal import Decimal, InvalidOperation, localcontext
import hashlib
import re

from . import saved_observation_protocol
from .saved_planar import _model_tree, child, require

SCALES = {key: Decimal(value) for key, value in
          {'m': '1', 'meter': '1', 'cm': '.01', 'mm': '.001', 'um': '.000001', 'nm': '.000000001', 'in': '.0254'}.items()}
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
TOLERANCE = Decimal('1e-8')


def _decimal(value):
    require(type(value) in (str, int, float), 'Expected a finite literal scalar')
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError('Expected a finite literal scalar') from error
    require(result.is_finite(), 'Nonfinite cylinder scalar')
    return result


def _vector(value):
    require(type(value) in (list, tuple) and len(value) == 3, 'Expected a three-component vector')
    return [_decimal(v) for v in value]


def _length(raw, model_unit):
    match = re.fullmatch(r'\s*(' + NUMBER + r')\s*([A-Za-z]+)\s*', str(raw))
    require(match is not None and match[2] in SCALES and model_unit in SCALES, 'Unresolved saved cylinder length')
    return _decimal(match[1]) * SCALES[match[2]] / SCALES[model_unit]


def _position(raw, unit):
    half = re.fullmatch(r'-\(([^()]*)\)/2', str(raw))
    return -_length(half[1], unit) / 2 if half else _length(raw, unit)


def _center(node, simir):
    frames = {frame['id']: frame for frame in simir['frames']}
    require(len(frames) == len(simir['frames']), 'Duplicate source frame')
    current = node['frame']; seen = set(); center = [Decimal(0)] * 3
    while current is not None:
        require(current in frames and current not in seen and len(seen) < 128, 'Missing or cyclic source frame')
        seen.add(current); frame = frames[current]; transform = frame['transform']
        rotation = transform['rotation']
        require(rotation['kind'] == 'euler_xyz' and _vector(rotation['value']) == [0, 0, 0], 'Rotated cylinder needs separate coverage')
        require(_vector(transform['scale']) == [1, 1, 1], 'Scaled source cylinder needs separate coverage')
        center = [a + b for a, b in zip(center, _vector(transform['translation']))]
        current = frame['parent']
    return center


def verify_cylinder_history(part, *, node, simir, initial_native):
    """Check one initial cylinder, before any separately audited subtraction."""
    require(node['geometry']['kind'] == 'cylinder', 'Source operand is not a cylinder')
    parameters = node['geometry']['parameters']
    require(set(parameters) == {'axis', 'radius', 'height'}, 'Unknown cylinder parameter contract')
    axis = parameters['axis'].upper()
    require(axis in ('X', 'Y', 'Z'), 'Unknown source cylinder axis')
    radius, height = _decimal(parameters['radius']), _decimal(parameters['height'])
    require(radius > 0 and height > 0, 'Cylinder radius and height must be positive')
    unit = simir['units']['length']; require(unit in SCALES, 'Unknown source length unit')
    name = re.sub(r'[^A-Za-z0-9_]', '_', node['id'])
    attributes = child(part, 'Attributes')['assignments']
    require(attributes['Name'] == name and attributes['PartCoordinateSystem'] == '1', 'Saved cylinder identity/frame differs')
    operations = child(part, 'Operations')['children']
    require(operations and all(op['name'] == 'Operation' for op in operations), 'Malformed cylinder operation history')
    types = [op['assignments']['OperationType'] for op in operations]
    require(types[0] == 'Cylinder' and types.count('Cylinder') == 1 and
            all(kind in {'Cylinder', 'Move', 'Substract', 'Subtract'} for kind in types), 'Unsupported cylinder operation history')
    body = operations[0]['assignments']['ParentPartID']
    require(re.fullmatch(r'[1-9]\d*', body) is not None, 'Invalid saved cylinder body identity')
    translation = [Decimal(0)] * 3; subtracted = False
    for operation in operations:
        attrs = operation['assignments']; kind = attrs['OperationType']
        require(attrs['ParentPartID'] == body and attrs['IsSuppressed'] == 'false', 'Suppressed or wrong-body cylinder operation')
        if kind in {'Substract', 'Subtract'}:
            subtracted = True
            continue  # The caller must independently verify the full CSG graph.
        require(not subtracted and attrs['ReferenceCoordSystemID'] == '1', 'Post-Boolean or non-Global cylinder transform')
        if kind == 'Move':
            move = child(operation, 'TranslateParameters')['assignments']
            require(move['TargetID'] == body, 'Cylinder move targets another body')
            translation = [a + _length(move['TranslateVector' + key], unit) for a, key in zip(translation, 'XYZ')]
    saved = child(operations[0], 'CylinderParameters')['assignments']
    require(saved['WhichAxis'] == axis and saved['NumSides'] == '0', 'Saved cylinder axis or circularity differs')
    require(abs(_length(saved['Radius'], unit) - radius) <= TOLERANCE and
            abs(_length(saved['Height'], unit) - height) <= TOLERANCE, 'Saved cylinder dimensions differ')
    base = [_position(saved[key + 'Center'], unit) + shift for key, shift in zip('XYZ', translation)]
    direction = 'XYZ'.index(axis)
    actual = [v - (0 if i == direction else radius) for i, v in enumerate(base)]
    actual += [v + (height if i == direction else radius) for i, v in enumerate(base)]
    center = _center(node, simir)
    half = [height / 2 if i == direction else radius for i in range(3)]
    expected = [a - b for a, b in zip(center, half)] + [a + b for a, b in zip(center, half)]
    require(all(abs(a - b) <= TOLERANCE for a, b in zip(actual, expected)), 'Saved cylinder placement differs from source')
    require(initial_native['node_id'] == node['id'] and initial_native['object_names'] == [name], 'Initial native cylinder identity differs')
    require(initial_native['readback'].get('verified') is True and initial_native['readback'].get('bounds_checked') is True
            and initial_native['readback'].get('model_units') == unit, 'Initial native readback lacks verified bounds/units')
    initial_bounds = initial_native['readback']['actual_bounds']
    require(type(initial_bounds) in (list, tuple) and len(initial_bounds) == 2, 'Missing initial native cylinder bounds')
    observed = _vector(initial_bounds[0]) + _vector(initial_bounds[1])
    require(all(abs(a - b) <= TOLERANCE for a, b in zip(observed, expected)), 'Initial native cylinder bounds differ')
    return {'node_id': node['id'], 'assignment': name, 'body_id': int(body), 'axis': axis,
            'radius_model_decimal': str(radius), 'height_model_decimal': str(height),
            'bounds_model_decimal': list(map(str, expected)), 'model_unit': unit,
            'tolerance_model_decimal': str(TOLERANCE), 'initial_readback_matched': True,
            'saved_initial_cylinder_verified': True, 'boolean_graph_verified': False,
            'final_topology_verified': False, 'native_calls': False, 'training_admitted': False}


def verify_saved_cylinders(payload, *, expected_sha256, design_name, simir, initial_readbacks, node_ids):
    """Bind saved bytes/source and check an explicit nonempty cylinder subset.

    Caller authentication of the initial/reopened native evidence is separate.
    This helper never clears the enclosing source, RF or publication gates.
    """
    require(hashlib.sha256(payload).hexdigest() == expected_sha256, 'Saved project hash differs')
    require(type(node_ids) in (list, tuple) and node_ids and len(set(node_ids)) == len(node_ids), 'Explicit unique cylinder roster required')
    source = {node['id']: node for node in simir['nodes']}
    initial = {row['node_id']: row for row in initial_readbacks}
    require(len(source) == len(simir['nodes']) and len(initial) == len(initial_readbacks), 'Duplicate source/readback identity')
    tree = _model_tree(payload, design_name)
    pending = [tree]; parts = {}
    while pending:
        node = pending.pop(); pending.extend(node['children'])
        if node['name'] == 'GeometryPart':
            name = child(node, 'Attributes')['assignments']['Name']
            require(name not in parts, 'Duplicate saved geometry name')
            parts[name] = node
    with localcontext() as context:
        context.prec = 128
        checks = [verify_cylinder_history(parts[re.sub(r'[^A-Za-z0-9_]', '_', identity)], node=source[identity],
                  simir=simir, initial_native=initial[identity]) for identity in node_ids]
    return {'schema': 'metaclaw.saved-cylinder-operand-history/2', 'output_sha256': expected_sha256,
            **saved_observation_protocol.source_fields(simir),
            'design_name': design_name, 'checks': checks, 'native_calls': False, 'source_modified': False,
            'boolean_graph_verified': False, 'final_topology_verified': False, 'training_admitted': False}
