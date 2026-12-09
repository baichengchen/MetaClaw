"""Saved EdgeCenter wave-port contacts on explicit box conductors and rectangles.

Read-only geometry evidence; the caller authenticates saved/reopened lifecycle.
Mode normalization, electrical material validation, solving and publication are
separate. Arbitrary OnEdge points and curved conductors are not supported.
"""
from decimal import Decimal, localcontext
import hashlib
import re

from . import saved_observation_protocol
from .saved_planar import _model_tree, _numbers, child, require
from .saved_cylinder import _center, _decimal, _length, _position, _vector, TOLERANCE


def _flat(node):
    yield node
    for item in node['children']:
        yield from _flat(item)


def _same(a, b):
    def number(value):
        if type(value) is Decimal:
            require(value.is_finite(), 'Nonfinite internal geometric value')
            return value
        return _decimal(value)
    return len(a) == len(b) and all(abs(number(x) - number(y)) <= TOLERANCE for x, y in zip(a, b))


def _inside(point, bounds):
    return all(bounds[i] - TOLERANCE <= point[i] <= bounds[i + 3] + TOLERANCE for i in range(3))


def _surface(point, bounds):
    return _inside(point, bounds) and any(abs(point[i] - bounds[i + offset]) <= TOLERANCE for i in range(3) for offset in (0, 3))


def _name(value):
    return re.sub(r'[^A-Za-z0-9_]', '_', value)


def _primitive(part, node, simir, fresh):
    """Independently check uncut box or rectangular-sheet history and placement."""
    geometry = node['geometry']; kind = geometry['kind']; parameters = geometry['parameters']; unit = simir['units']['length']
    require(kind in {'box', 'plane'}, 'Contact geometry requires a box or rectangular plane')
    attributes = child(part, 'Attributes')['assignments']
    require(attributes['Name'] == _name(node['id']) and attributes['PartCoordinateSystem'] == '1', 'Saved contact part identity/frame differs')
    operations = child(part, 'Operations')['children']
    require(operations and all(op['name'] == 'Operation' for op in operations), 'Invalid contact geometry history')
    types = [op['assignments']['OperationType'] for op in operations]
    prefix = ['Box'] if kind == 'box' else ['Rectangle', 'CoverLines']
    require(types[:len(prefix)] == prefix and all(t == 'Move' for t in types[len(prefix):]), 'Unsupported transformed or cut contact geometry')
    body = operations[0]['assignments']['ParentPartID']
    require(re.fullmatch(r'[1-9]\d*', body) is not None, 'Invalid saved contact body identity')
    shift = [Decimal(0)] * 3
    for op in operations:
        props = op['assignments']; operation_type = props['OperationType']
        require(props['ParentPartID'] == body and props['IsSuppressed'] == 'false', 'Suppressed or wrong-body contact operation')
        if operation_type == 'CoverLines':
            require(child(op, 'LocalOperationParameters')['assignments']['LocalOpPart'] == body,
                    'CoverLines targets another contact body')
            require(props['ParentOperationID'] == operations[0]['assignments']['ID'], 'CoverLines references another rectangle')
        else:
            require(props['ReferenceCoordSystemID'] == '1', 'Non-Global contact operation')
        if operation_type == 'Move':
            move = child(op, 'TranslateParameters')['assignments']
            require(move['TargetID'] == body, 'Contact move targets another body')
            shift = [v + _length(move['TranslateVector' + key], unit) for v, key in zip(shift, 'XYZ')]
    if kind == 'box':
        require(set(parameters) == {'size'}, 'Unknown source box parameters')
        size = _vector(parameters['size'])
        saved = child(operations[0], 'BoxParameters')['assignments']
        require(_same([_length(saved[key + 'Size'], unit) for key in 'XYZ'], size), 'Saved contact box dimensions differ')
        origin = [_position(saved[key + 'Position'], unit) for key in 'XYZ']
        require(fresh['group'] == 'Solids', 'Contact conductor is not a reopened solid')
        materials = {m['id']: m for m in simir['materials']}
        require(len(node['material_slots']) == 1, 'Ambiguous source contact material')
        material = materials[node['material_slots'][0]['material_id']]['backend_names']['hfss']
        require(attributes['MaterialValue'].strip('"').lower() == material.lower() == fresh['material'].strip('"').lower(),
                'Saved/source/reopened contact material assignment differs')
    else:
        require(set(parameters) == {'orientation', 'size'}, 'Unknown source plane parameters')
        orientation = parameters['orientation'].upper()
        require(orientation in {'XY', 'YZ', 'ZX'} and len(parameters['size']) == 2, 'Unsupported source plane orientation')
        dimensions = [_decimal(v) for v in parameters['size']]
        size = [Decimal(0)] * 3
        for key, value in zip(orientation, dimensions): size['XYZ'.index(key)] = value
        saved = child(operations[0], 'RectangleParameters')['assignments']
        require(saved['WhichAxis'] == {'XY': 'Z', 'YZ': 'X', 'ZX': 'Y'}[orientation], 'Saved port plane orientation differs')
        require(_same([_length(saved['Width'], unit), _length(saved['Height'], unit)], dimensions), 'Saved rectangle dimensions differ')
        origin = [_position(saved[key + 'Start'], unit) for key in 'XYZ']
        require(fresh['group'] == 'Sheets', 'Port carrier is not a reopened sheet')
    require(all(v > 0 for v in size if v != 0) and (sum(v > 0 for v in size) == (3 if kind == 'box' else 2)), 'Degenerate source contact dimensions')
    center = _center(node, simir)
    expected = [a - b / 2 for a, b in zip(center, size)] + [a + b / 2 for a, b in zip(center, size)]
    start = [a + b for a, b in zip(origin, shift)]
    actual = start + [a + b for a, b in zip(start, size)]
    require(_same(actual, expected) and _same(fresh['bounds'], expected), 'Saved/source/reopened contact bounds differ')
    return {'body_id': int(body), 'bounds': expected, 'name': attributes['Name'], 'kind': kind}


def _edge_center(position, edge, owner):
    props = position['assignments']
    require(props['IsAttachedToEntity'] == props['hasXYZ'] == 'true' and props['PositionType'] == 'EdgeCenter',
            'Only explicit attached EdgeCenter positions are supported')
    point = [_decimal(props[key + 'Position']) for key in 'XYZ']
    data = child(edge, 'EdgeData')
    require(int(data['assignments']['ParentObjectID']) == owner['body_id'], 'Saved edge owner differs from the selected body')
    geometry = child(data, 'EdgeGeomTopol')
    midpoint = _numbers(geometry, 'EdgeMidPoint', 3)
    vertices = [_numbers({'calls': [call]}, 'TolVt', 4) for call in child(geometry, 'EdTolVts')['calls'] if call['name'] == 'TolVt']
    require(len(vertices) == 2 and all(v[3] >= 0 for v in vertices), 'Contact edge lacks two native endpoints')
    vertices = [v[:3] for v in vertices]
    require(_same(point, midpoint) and _same(midpoint, [(a + b) / 2 for a, b in zip(*vertices)]), 'EdgeCenter position differs from saved midpoint/endpoints')
    bounds = owner['bounds']
    varying = [i for i in range(3) if abs(vertices[0][i] - vertices[1][i]) > TOLERANCE]
    require(len(varying) == 1, 'Contact edge is not a straight axis-aligned primitive edge')
    axis = varying[0]
    require(_same(sorted(v[axis] for v in vertices), [bounds[axis], bounds[axis + 3]]), 'Contact edge does not span the primitive side')
    for i in range(3):
        if i != axis:
            require(any(abs(vertices[0][i] - bounds[i + end]) <= TOLERANCE for end in (0, 3)), 'Contact edge is not on the primitive boundary')
    require(all(_inside(v, bounds) for v in vertices) and _inside(point, bounds), 'Contact edge lies outside its verified owner')
    return point


def verify_wave_port_edge_centers(payload, *, expected_sha256, design_name, simir, excitation_id, fresh_design):
    """Verify two geometric contacts without assuming edges belong to the sheet.

    Each endpoint must touch exactly one declared signal/reference box. Its
    attached edge must belong to that box or the declared rectangular port
    sheet. Native line order is preserved and no electrical-mode claim is made.
    """
    require(hashlib.sha256(payload).hexdigest() == expected_sha256, 'Saved project hash differs')
    require(fresh_design['name'] == design_name and fresh_design['type'] == 'HFSS' and
            fresh_design['units'] == simir['units']['length'], 'Reopened design identity/units differ')
    tree = _model_tree(payload, design_name)
    require(child(child(tree, 'ModelSetup'), 'GeometryCore')['assignments']['Units'] == simir['units']['length'], 'Saved model units differ')
    nodes = list(_flat(tree)); source = {node['id']: node for node in simir['nodes']}
    require(len(source) == len(simir['nodes']), 'Duplicate source node identity')
    excitations = [e for e in simir['excitations'] if e['id'] == excitation_id]
    require(len(excitations) == 1 and excitations[0]['kind'] == 'wave_port', 'Explicit wave-port identity required')
    excitation = excitations[0]; wave = excitation['waveform']
    require(wave['modes'] == 1 and type(wave['modes']) is int and _center({'frame': excitation['frame']}, simir) == [0, 0, 0], 'Only a single mode with Global source line coordinates is covered')
    parts = {}
    for node in nodes:
        if node['name'] == 'GeometryPart':
            name = child(node, 'Attributes')['assignments']['Name']
            require(name not in parts, 'Duplicate saved part identity')
            parts[name] = node
    ids = {'sheet': excitation['target_node'], 'signal': wave['signal_node'], 'reference': wave['reference_node']}
    require(len(set(ids.values())) == 3, 'Port sheet/signal/reference identities must be distinct')
    with localcontext() as context:
        context.prec = 128
        owners = {role: _primitive(parts[_name(identity)], source[identity], simir, fresh_design['objects'][_name(identity)]) for role, identity in ids.items()}
        require(owners['sheet']['kind'] == 'plane' and owners['signal']['kind'] == owners['reference']['kind'] == 'box', 'Port contact shape roster differs')
        boundaries = [n for n in nodes if n['name'] == _name(excitation_id) and n['assignments'].get('BoundType') == 'Wave Port']
        require(len(boundaries) == 1, 'Saved wave-port identity is absent or duplicated')
        boundary = boundaries[0]
        require(_numbers(boundary, 'Objects', 1) == [owners['sheet']['body_id']] and boundary['assignments']['NumModes'] == '1', 'Saved port sheet/mode count differs')
        modes = child(boundary, 'Modes')['children']
        require(len(modes) == 1 and modes[0]['assignments']['UseIntLine'] == 'true', 'Saved integration mode is absent')
        positions = child(modes[0], 'IntLine')['children']
        require(len(positions) == 2 and all(p['name'] == 'GeometryPosition' for p in positions), 'Saved integration line is not two positions')
        edges = {}
        for node in nodes:
            if node['name'] == 'AssignedEdge':
                identity = node['assignments']['kID']; require(identity not in edges, 'Duplicate saved edge identity')
                edges[identity] = node
        expected = [_vector(wave['integration_line'][key]) for key in ('start', 'end')]
        checks = []
        for index, (position, source_point) in enumerate(zip(positions, expected)):
            contacts = [role for role in ('signal', 'reference') if _surface(source_point, owners[role]['bounds'])]
            require(len(contacts) == 1 and _inside(source_point, owners['sheet']['bounds']), 'Source endpoint contact is missing or ambiguous')
            contact = contacts[0]
            edge = edges[position['assignments']['EntityID']]
            body = int(child(edge, 'EdgeData')['assignments']['ParentObjectID'])
            allowed = [role for role in ('sheet', contact) if owners[role]['body_id'] == body]
            require(len(allowed) == 1, 'Endpoint edge belongs to an unrelated body')
            owner = allowed[0]; actual = _edge_center(position, edge, owners[owner])
            require(_same(actual, source_point), 'Native integration endpoint differs from the ordered source line')
            checks.append({'endpoint_index': index, 'contact_role': contact, 'edge_owner_role': owner,
                           'edge_id': int(position['assignments']['EntityID']), 'owner_body_id': body,
                           'point_model_decimal': list(map(str, actual))})
        require({row['contact_role'] for row in checks} == {'signal', 'reference'}, 'Integration line does not join distinct declared contacts')
    return {'schema': 'metaclaw.saved-wave-port-edge-center-contacts/2', 'output_sha256': expected_sha256,
            **saved_observation_protocol.source_fields(simir),
            'design_name': design_name, 'excitation_id': excitation_id, 'model_unit': simir['units']['length'], 'checks': checks,
            'geometric_contacts_verified': True, 'line_order_preserved': True, 'electrical_mode_verified': False,
            'native_calls': False, 'source_modified': False, 'training_admitted': False}
