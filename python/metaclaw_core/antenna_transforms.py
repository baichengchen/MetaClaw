"""Bounded copy-on-write physical scene transforms, matching the desktop editor.

No solver imports, launches, implicit mesh snapping, or scientific claims.
The caller owns project revision/history. Scene/v1 remains the solve input.
"""
from __future__ import annotations

from copy import deepcopy
import math

from .antenna_scene import validate_scene, boundary_faces
from .orthogonal_geometry import transform_bounds, transform_point


def _point(value):
    return (isinstance(value, list) and len(value) == 3
            and all(type(n) in (int, float) and abs(n) <= 100 and math.isfinite(n) for n in value))


def validate_transform(value):
    extras = {'move': ('offset_m',), 'mirror': ('axis', 'origin_m'),
              'rotate': ('axis', 'origin_m', 'quarter_turns'), 'linear-array': ('offset_m', 'copies')}
    if not isinstance(value, dict) or not isinstance(value.get('kind'), str) or value['kind'] not in extras:
        raise ValueError('Unknown geometry operation')
    kind = value['kind']
    if set(value) != {'kind', 'object_ids', 'include_port', *extras[kind]}:
        raise ValueError('Unknown or incomplete geometry operation')
    ids = value['object_ids']
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 4096
            or any(not isinstance(n, str) for n in ids) or len(set(ids)) != len(ids)
            or type(value['include_port']) is not bool):
        raise ValueError('Select distinct existing geometry objects')
    if kind in ('move', 'linear-array'):
        if not _point(value['offset_m']) or not any(value['offset_m']):
            raise ValueError('A finite, nonzero XYZ offset in metres is required')
    elif value['axis'] not in ('x', 'y', 'z') or not _point(value['origin_m']):
        raise ValueError('Choose an axis and finite XYZ origin in metres')
    if kind == 'rotate' and (type(value['quarter_turns']) is not int or not 1 <= abs(value['quarter_turns']) <= 3):
        raise ValueError('Rotation supports one, two or three quarter turns only')
    if kind == 'linear-array' and (type(value['copies']) is not int or not 1 <= value['copies'] <= 32 or value['include_port']):
        raise ValueError('A linear array creates 1–32 additional copies, without duplicating a port')
    return deepcopy(value)


def validate_transform_mesh(scene):
    """Match shared native Yee incidence without enumerating large edge arrays."""
    faces = boundary_faces(scene)
    objects = [(o['id'], o['bounds_m'], True) for o in scene['conductors']]
    objects += [(o['id'], o['bounds_m'], False) for o in scene['dielectrics']]
    port = scene['ports'][0]
    objects.append((port['id'], port['sheet_bounds_m'], True))
    for name, bounds, pec in objects:
        for q, axis in enumerate('xyz'):
            nodes = scene['mesh']['axes_m'][axis]
            for value in bounds[2*q:2*q+2]:
                matches = [i for i, n in enumerate(nodes) if abs(n-value) <= 1e-12]
                if len(matches) != 1:
                    raise ValueError(f'{name}: {axis.upper()} boundary {value} m must coincide with exactly one mesh node; no automatic snapping')
                low = scene['mesh']['pml_cells'] if faces[axis+'_low'] == 'pml' else 0
                high = scene['mesh']['pml_cells'] if faces[axis+'_high'] == 'pml' else 0
                if pec and not low < matches[0] < len(nodes)-1-high-1:
                    raise ValueError(f'{name}: conductor or port enters the native PML exclusion region or outer boundary')
    start, end = port['integration_line_m']
    direction = next(i for i in range(3) if start[i] != end[i])
    if sorted((start[direction], end[direction])) != port['sheet_bounds_m'][2*direction:2*direction+2]:
        raise ValueError('The voltage line must span the complete declared port aperture')


def _name(original, names):
    prefix = original[:114]
    index = 1
    while f'{prefix}-copy{index}' in names:
        index += 1
    result = f'{prefix}-copy{index}'
    names.add(result)
    return result


def transform_antenna_geometry(value, operation):
    """Return an independent validated scene; failed operations leave input intact."""
    scene = validate_scene(value, enforce_worker_limits=False)
    op = validate_transform(operation)
    selected = set(op['object_ids'])
    objects = scene['conductors'] + scene['dielectrics']
    if selected - {o['id'] for o in objects}:
        raise ValueError('A selected geometry object no longer exists')
    port = scene['ports'][0]
    terminals = set(port['positive_conductor_ids'] + port['negative_conductor_ids'])
    if op['kind'] == 'linear-array' and terminals & selected:
        raise ValueError('Port terminal arrays require a multiport contract; select nonterminal objects')
    if op['kind'] != 'linear-array' and (terminals & selected or op['include_port']) and (not op['include_port'] or terminals - selected):
        raise ValueError('Move the port and all positive and negative terminal objects together; partial terminal transforms are not supported')
    if op['kind'] == 'linear-array':
        for collection in ('conductors', 'dielectrics'):
            if len(scene[collection]) + sum(o['id'] in selected for o in scene[collection])*op['copies'] > 4096:
                raise ValueError('The array exceeds the 4096-object collection limit')
        names = {o['id'] for o in objects}
        for copy in range(1, op['copies']+1):
            for collection in ('conductors', 'dielectrics'):
                for obj in value[collection]:
                    if obj['id'] not in selected:
                        continue
                    new = deepcopy(obj)
                    new['id'] = _name(obj['id'], names)
                    new['bounds_m'] = transform_bounds(obj['bounds_m'], op, copy)
                    scene[collection].append(new)
                    if collection == 'conductors' and obj['id'] in value['initial_conductor_ids']:
                        scene['initial_conductor_ids'].append(new['id'])
    else:
        for obj in objects:
            if obj['id'] in selected:
                obj['bounds_m'] = transform_bounds(obj['bounds_m'], op)
        if op['include_port']:
            port['sheet_bounds_m'] = transform_bounds(port['sheet_bounds_m'], op)
            port['integration_line_m'] = [transform_point(p, op) for p in port['integration_line_m']]
        if op['kind'] == 'rotate' and abs(op['quarter_turns']) % 2:
            axis = 'xyz'.index(op['axis'])
            a, b = (axis+1) % 3, (axis+2) % 3
            replacements, names = {}, {m['id'] for m in scene['materials']}
            for obj in scene['dielectrics']:
                if obj['id'] not in selected:
                    continue
                material = next(m for m in scene['materials'] if m['id'] == obj['material_id'])
                if not any(k in material and material[k][a] != material[k][b] for k in ('epsilon_r_diagonal', 'mu_r_diagonal')):
                    continue
                if material['id'] not in replacements:
                    rotated = deepcopy(material)
                    rotated['id'] = _name(material['id'], names)
                    for key in ('epsilon_r_diagonal', 'mu_r_diagonal'):
                        if key in rotated:
                            rotated[key][a], rotated[key][b] = rotated[key][b], rotated[key][a]
                    scene['materials'].append(rotated)
                    replacements[material['id']] = rotated['id']
                obj['material_id'] = replacements[material['id']]
    scene = validate_scene(scene, enforce_worker_limits=False)
    validate_transform_mesh(scene)
    return scene
