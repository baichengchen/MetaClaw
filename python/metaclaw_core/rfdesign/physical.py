"""Deterministic physical generation, connectivity, ports and ownership.

Command 05 foundation slice. Geometry is axis-aligned boxes on the fabrication
grid; integer grid coordinates are authoritative, so contact tests are exact.
Three realizations are kept apart in every record:

- ``generated_geometry``: actual conductors and dielectrics that were built;
- ``future_device_insertion``: reserved amplifier/phase-cell footprints with
  terminals but no device, model or electrical behaviour;
- ``analysis_object``: port sheets, which are simulation objects, not metal.

The contact check is a project geometry check. It is not foundry DRC or LVS.
"""
from __future__ import annotations

import math

from .conventions import (CHANNEL_COUNT, CHANNEL_IDS, COLUMNS, CONVENTION_RECORD,
                          COORDINATE_CONVENTION, ROWS, row_column)
from .design import PLACEHOLDER_STATUS, effective_parameters
from .records import RfDesignError, issue, sorted_issues
from .technology import layer_z_grid, to_grid

PHYSICAL_SCHEMA = 'metahz.rfdesign-physical-model/v1'
REALIZATIONS = ('generated_geometry', 'future_device_insertion', 'analysis_object')
CONDUCTOR_KINDS = ('conductor_rectangle', 'pad', 'ground_region', 'via')
WAVE_DEFINITION = 'rms_real_reference_power'


def _fail(message, field_path='', related=()):
    raise RfDesignError('GEOMETRY_INVALID', message, field_path, related)


class _Builder:
    def __init__(self, technology):
        self.grid = technology['fabrication_grid_m']
        self.z = layer_z_grid(technology)
        self.layers = {layer['layer_id']: layer for layer in technology['layers']}
        self.shapes, self.terminals, self.shape_index = [], [], {}

    def g(self, metres):
        return to_grid(metres, self.grid)

    def m(self, units):
        return round(units*self.grid, 11)

    def box(self, shape_id, kind, realization, component_id, layer_id, net_id, x0, y0, x1, y1,
            created_by, z=None, positive_area=True):
        if positive_area and (x1 <= x0 or y1 <= y0):
            _fail(f'{shape_id} has no positive area', related=[shape_id])
        z0, z1 = self.z[layer_id] if z is None else z
        if z1 <= z0:
            _fail(f'{shape_id} has no positive thickness', related=[shape_id])
        if shape_id in self.shape_index:
            raise RfDesignError('DUPLICATE_ID', 'shape IDs are unique', shape_id)
        grid_box = [x0, y0, z0, x1, y1, z1]
        material = self.layers[layer_id]['material_ref'] if realization == 'generated_geometry' else None
        shape = {'id': shape_id, 'kind': kind, 'realization': realization,
                 'component_id': component_id, 'layer_id': layer_id, 'net_id': net_id,
                 'material_ref': material, 'bbox_grid': grid_box,
                 'bbox_m': [self.m(v) for v in grid_box], 'created_by': created_by,
                 'analysis_included': realization != 'future_device_insertion'}
        self.shape_index[shape_id] = shape
        self.shapes.append(shape)
        return shape

    def segment(self, shape_id, component_id, layer_id, net_id, p, q, half_width, created_by,
                extend=True):
        """Manhattan line segment as a box; ends extend by the half width for corners."""
        (x0, y0), (x1, y1) = p, q
        if x0 != x1 and y0 != y1:
            _fail(f'{shape_id} is not axis aligned', related=[shape_id])
        e = half_width if extend else 0
        if x0 == x1:
            lo, hi = sorted((y0, y1))
            return self.box(shape_id, 'conductor_rectangle', 'generated_geometry', component_id,
                            layer_id, net_id, x0 - half_width, lo - e, x0 + half_width, hi + e, created_by)
        lo, hi = sorted((x0, x1))
        return self.box(shape_id, 'conductor_rectangle', 'generated_geometry', component_id,
                        layer_id, net_id, lo - e, y0 - half_width, hi + e, y0 + half_width, created_by)

    def terminal(self, terminal_id, component_id, net_id, role, shape_id, position, selector):
        box = self.shape_index[shape_id]['bbox_grid']
        if not all(box[a] <= position[a] <= box[a + 3] for a in range(3)):
            _fail(f'terminal {terminal_id} is not on {shape_id}', related=[terminal_id, shape_id])
        self.terminals.append({'id': terminal_id, 'component_id': component_id, 'net_id': net_id,
                               'role': role, 'shape_id': shape_id,
                               'layer_id': self.shape_index[shape_id]['layer_id'],
                               'position_grid': list(position),
                               'position_m': [self.m(v) for v in position],
                               'semantic_selector': selector})
        return terminal_id


def _created(master_id, *parameters):
    return {'master_id': master_id, 'parameters': list(parameters)}


def _plate_with_holes(builder, prefix, component_id, layer_id, net_id, outline, columns, rows, created):
    """Tile a rectangle around a regular grid of rectangular holes with abutting boxes."""
    x0, y0, x1, y1 = outline
    for (a, b), (lo, hi) in ((columns, (x0, x1)), (rows, (y0, y1))):
        previous = lo
        for start, stop in zip(a, b):
            if not previous < start < stop:
                _fail('antipad holes overlap each other or leave the ground outline', related=[prefix])
            previous = stop
        if not previous < hi:
            _fail('antipad holes leave the ground outline', related=[prefix])
    ids, y_edges = [], [y0] + [v for pair in zip(*rows) for v in pair] + [y1]
    x_edges = [x0] + [v for pair in zip(*columns) for v in pair] + [x1]
    for j in range(len(y_edges) - 1):
        if j % 2 == 0:  # band between hole rows: one full-width tile
            ids.append(builder.box(f'{prefix}.band_{j//2}', 'ground_region', 'generated_geometry',
                                   component_id, layer_id, net_id, x0, y_edges[j], x1, y_edges[j + 1],
                                   created)['id'])
            continue
        for i in range(0, len(x_edges) - 1, 2):  # hole row: tiles between the holes
            ids.append(builder.box(f'{prefix}.row_{j//2}_tile_{i//2}', 'ground_region',
                                   'generated_geometry', component_id, layer_id, net_id, x_edges[i],
                                   y_edges[j], x_edges[i + 1], y_edges[j + 1], created)['id'])
    return ids


def _bbox_xy(shapes):
    return (min(s['bbox_grid'][0] for s in shapes), min(s['bbox_grid'][1] for s in shapes),
            max(s['bbox_grid'][3] for s in shapes), max(s['bbox_grid'][4] for s in shapes))


def _touch(a, b):
    """Boxes conduct when they overlap or share a face; edge/corner contact does not."""
    overlaps = [min(a[i + 3], b[i + 3]) - max(a[i], b[i]) for i in range(3)]
    return min(overlaps) >= 0 and sum(1 for o in overlaps if o == 0) <= 1


def _area_overlap(a, b):
    return all(min(a[i + 3], b[i + 3]) - max(a[i], b[i]) > 0 for i in range(3))


def check_connectivity(physical):
    """Compare extracted conductor clusters with the expected nets.

    Reports shorts between distinct nets, opens inside one net, unassigned
    conductive islands, terminals off their conductor, and conductors that
    intrude into reserved device footprints. Intentional gaps (unrouted
    connections) are listed, never bridged.
    """
    conductors = [s for s in physical['shapes']
                  if s['kind'] in CONDUCTOR_KINDS and s['realization'] == 'generated_geometry']
    parent = list(range(len(conductors)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(conductors):
        for j in range(i + 1, len(conductors)):
            if _touch(a['bbox_grid'], conductors[j]['bbox_grid']):
                parent[find(j)] = find(i)
    clusters = {}
    for i, shape in enumerate(conductors):
        clusters.setdefault(find(i), []).append(shape)
    shorts, islands, by_net = [], [], {}
    for members in clusters.values():
        nets = sorted({s['net_id'] for s in members if s['net_id'] is not None})
        if len(nets) > 1:
            shorts.append({'net_ids': nets, 'shape_ids': sorted(s['id'] for s in members)})
        if any(s['net_id'] is None for s in members):
            islands.append(sorted(s['id'] for s in members if s['net_id'] is None))
        for net in nets:
            by_net.setdefault(net, []).append(sorted(s['id'] for s in members))
    opens = [{'net_id': net, 'cluster_count': len(groups), 'clusters': sorted(groups)}
             for net, groups in sorted(by_net.items()) if len(groups) > 1]
    shapes = {s['id']: s for s in physical['shapes']}
    terminal_errors = []
    for terminal in physical['terminals']:
        shape = shapes.get(terminal['shape_id'])
        if shape is None:
            terminal_errors.append({'terminal_id': terminal['id'], 'reason': 'shape_missing'})
        elif shape['realization'] == 'generated_geometry' and shape['net_id'] != terminal['net_id']:
            terminal_errors.append({'terminal_id': terminal['id'], 'reason': 'net_mismatch',
                                    'shape_net_id': shape['net_id']})
        elif not all(shape['bbox_grid'][a] <= terminal['position_grid'][a] <= shape['bbox_grid'][a + 3]
                     for a in range(3)):
            terminal_errors.append({'terminal_id': terminal['id'], 'reason': 'off_shape'})
    footprints = [s for s in physical['shapes'] if s['realization'] == 'future_device_insertion']
    overlaps = [{'conductor_shape_id': c['id'], 'footprint_shape_id': f['id']}
                for f in footprints for c in conductors if _area_overlap(c['bbox_grid'], f['bbox_grid'])]
    routed_nets = set(by_net)
    unrouted_nets = sorted(n['id'] for n in physical['nets'] if n['id'] not in routed_nets)
    unresolved = [{'connection_id': c['id'], 'kind': c['kind'], 'reason': c['route_note']}
                  for c in physical['connections'] if c['route_status'] != 'routed']
    failed = bool(shorts or opens or islands or terminal_errors or overlaps)
    return {'method': 'project_geometry_contact_check',
            'is_foundry_lvs': False,
            'contact_rule': 'boxes conduct when they overlap or share a face on the fabrication grid; '
                            'projection overlap across a dielectric is not a connection',
            'status': 'fail' if failed else 'pass',
            'conductor_shape_count': len(conductors), 'cluster_count': len(clusters),
            'shorts': sorted(shorts, key=lambda e: e['net_ids']), 'opens': opens,
            'unassigned_islands': sorted(islands), 'terminal_errors': terminal_errors,
            'footprint_intrusions': overlaps, 'unrouted_net_ids': unrouted_nets,
            'unresolved_routes': unresolved,
            'complete': not failed and not unresolved,
            'completeness_note': 'pass means generated conductors match their nets; "complete" also '
                                 'requires every logical connection to have a physical route'}


def check_ownership(physical):
    """Every generated or reserved region has exactly one electrical owner."""
    owners = {}
    for record in physical['ownership']:
        for shape_id in record['shape_ids']:
            owners.setdefault(shape_id, []).append(record['ownership_id'])
    owned = [s['id'] for s in physical['shapes'] if s['realization'] != 'analysis_object']
    known = {s['id'] for s in physical['shapes']}
    duplicates = [{'shape_id': key, 'ownership_ids': sorted(value)}
                  for key, value in sorted(owners.items()) if len(value) > 1]
    gaps = sorted(shape_id for shape_id in owned if shape_id not in owners)
    unknown = sorted(shape_id for shape_id in owners if shape_id not in known)
    unresolved = sorted(r['ownership_id'] for r in physical['ownership']
                        if r['status'] != 'resolved')
    return {'status': 'fail' if duplicates or gaps or unknown else 'pass',
            'duplicate_owners': duplicates, 'unowned_shape_ids': gaps, 'unknown_shape_ids': unknown,
            'unresolved_boundary_ids': unresolved,
            'note': 'an unresolved boundary blocks integrated physical claims, not layout work'}


def validate_port_map(physical):
    """Signal/return, polarity and ordering checks for the authoritative port map."""
    issues = []
    terminals = {t['id']: t for t in physical['terminals']}
    shapes = {s['id']: s for s in physical['shapes']}
    ports = physical['port_map']['ports']

    def bad(code, message, port_id):
        issues.append(issue(code, message, f'port_map.ports.{port_id}', affected_commands=['05'],
                            related_ids=[port_id]))

    ids = [p['id'] for p in ports]
    if len(set(ids)) != len(ids):
        bad('DUPLICATE_ID', 'port IDs are unique', 'port_map')
    antenna = [p for p in ports if p.get('channel_id')]
    if [p['channel_id'] for p in antenna] != list(CHANNEL_IDS):
        bad('PORT_BINDING_MISSING', 'exactly sixteen antenna ports ordered by stable channel ID', 'port_map')
    if [p['id'] for p in ports if not p.get('channel_id')] != ['port_rf_in']:
        bad('PORT_BINDING_MISSING', 'the common RF input is the only non-channel RF port', 'port_map')
    for port in ports:
        pid = port['id']
        signal, ret = port['signal_terminal_ids'], port['return_terminal_ids']
        if not signal:
            bad('PORT_BINDING_MISSING', 'a port needs a signal terminal', pid)
        if not ret:
            bad('PORT_RETURN_MISSING', 'a port needs an actual local return conductor; an unqualified '
                'global ground label is not a return terminal', pid)
        missing = [t for t in signal + ret if t not in terminals]
        if missing:
            bad('PORT_BINDING_MISSING', 'unknown terminal(s): ' + ', '.join(missing), pid)
            continue
        if not signal or not ret:
            continue
        nets = {'signal': {terminals[t]['net_id'] for t in signal}, 'return': {terminals[t]['net_id'] for t in ret}}
        if nets['signal'] & nets['return']:
            bad('PORT_SHORTED', 'signal and return terminals are on the same net', pid)
        for role, group in (('signal', signal), ('return', ret)):
            for terminal_id in group:
                terminal = terminals[terminal_id]
                shape = shapes.get(terminal['shape_id'])
                if terminal['role'] != role:
                    bad('PORT_BINDING_MISSING', f'{terminal_id} is not a {role} terminal', pid)
                if shape is None or shape['kind'] not in CONDUCTOR_KINDS or \
                        shape['realization'] != 'generated_geometry':
                    bad('PORT_RETURN_MISSING' if role == 'return' else 'PORT_BINDING_MISSING',
                        f'{terminal_id} is not attached to a generated conductor', pid)
        path = port['integration_path']['points_m']
        if path[0] != terminals[ret[0]]['position_m'] or path[-1] != terminals[signal[0]]['position_m']:
            bad('PORT_REFERENCE_MISMATCH', 'integration path must run from the return terminal to the '
                'signal terminal', pid)
        length = math.dist(path[0], path[-1])
        if length <= 0:
            bad('PORT_REFERENCE_MISMATCH', 'integration path has zero length', pid)
        else:
            unit = [(b - a)/length for a, b in zip(path[0], path[-1])]
            if any(abs(u - v) > 1e-9 for u, v in zip(unit, port['positive_voltage_direction'])):
                bad('PORT_REFERENCE_MISMATCH', 'positive voltage direction disagrees with the '
                    'integration path', pid)
        if abs(math.hypot(*port['reference_plane']['normal']) - 1.0) > 1e-12:
            bad('PORT_REFERENCE_MISMATCH', 'reference-plane normal must be a unit vector', pid)
        z0 = port['reference_impedance_ohm']
        if type(z0) not in (int, float) or not math.isfinite(z0) or z0 <= 0:
            bad('PORT_REFERENCE_MISMATCH', 'reference impedance must be real positive', pid)
        if port['wave_definition'] != WAVE_DEFINITION or port['current_direction'] != 'into_component':
            bad('PORT_REFERENCE_MISMATCH', 'canonical ports use RMS real-reference power waves with '
                'current into the component', pid)
        if port['geometric_surface_id'] not in shapes or \
                shapes[port['geometric_surface_id']]['realization'] != 'analysis_object':
            bad('PORT_BINDING_MISSING', 'port surface must be a declared analysis object', pid)
    return sorted_issues(issues)


def _port(builder, port_id, owner, channel, signal_terminal, return_terminal, sheet_id, normal,
          selector, frame, binding, role, reference_ohm, kind_note):
    terminals = {t['id']: t for t in builder.terminals}
    start, end = terminals[return_terminal]['position_m'], terminals[signal_terminal]['position_m']
    length = math.dist(start, end)
    direction = [(b - a)/length for a, b in zip(start, end)]
    origin = [round((a + b)/2, 11) for a, b in zip(start, end)]
    record = {
        'id': port_id, 'owner_component_id': owner, 'physical_kind': 'lumped_terminal',
        'extraction_role': role,
        'signal_terminal_ids': [signal_terminal], 'return_terminal_ids': [return_terminal],
        'geometric_surface_id': sheet_id,
        'anchor': {'frame_id': frame, 'semantic_selector': selector},
        'reference_plane': {'origin_m': origin, 'normal': list(normal), 'frame_id': frame},
        'reference_plane_id': 'plane.' + port_id,
        'integration_path': {'points_m': [start, end],
                             'voltage_polarity': 'signal_positive_at_path_end'},
        'positive_voltage_direction': direction,
        'normal': list(normal),
        'mode_id': 'quasi_tem_signal_over_return',
        'modes': [{'id': 'quasi_tem_signal_over_return', 'field_convention': 'exp_positive_jwt'}],
        'reference_impedance_ohm': reference_ohm,
        'reference_ohm': {'kind': 'real', 'values': [reference_ohm]},
        'wave_definition': WAVE_DEFINITION, 'current_direction': 'into_component',
        'circuit_terminal_binding': list(binding),
        'deembedding': None,
        'implementation_status': 'development_lumped_gap; solver port admission and mode '
                                 'qualification are not performed (' + kind_note + ')',
        'termination_note': 'matched reference termination is an analysis boundary condition, '
                            'not a fabricated resistor',
    }
    if channel is not None:
        record['channel_id'] = channel
    return record


def build_physical(architecture, technology, design, reference_ohm, development_label, provenance):
    """Pure builder: returns the PhysicalModel record or raises GEOMETRY_INVALID."""
    b = _Builder(technology)
    g = b.g
    aip = architecture == 'single_die_aip'
    array = effective_parameters(design, 'master_array')
    dist = effective_parameters(design, 'master_distribution')
    die = effective_parameters(design, 'master_die')
    xs = [g((c - (COLUMNS - 1)/2)*array['dx']) for c in range(COLUMNS)]
    ys = [g((r - (ROWS - 1)/2)*array['dy']) for r in range(ROWS)]
    if aip:
        xd = [g((c - (COLUMNS - 1)/2)*die['channel_pitch_x']) for c in range(COLUMNS)]
        yd = [g((r - (ROWS - 1)/2)*die['channel_pitch_y']) for r in range(ROWS)]
    else:
        xd, yd = xs, ys
    die_top, die_ground, ild = b.z['die_top_metal'], b.z['die_ground'], b.z['die_ild']
    tw = g(dist['line_width']/2)
    if tw <= 0:
        _fail('distribution line width is below the fabrication grid', 'master_distribution.line_width')
    frame_ant = 'frame_package' if aip else 'frame_die'
    channel_layout, ports, components, connections = [], [], [], []
    nets = [{'id': 'net_rf_in', 'kind': 'rf', 'role': 'common coherent RF input and distribution tree'},
            {'id': 'gnd_die', 'kind': 'ground', 'role': 'die ground plane; actual return conductor'}]
    if aip:
        nets.append({'id': 'gnd_pkg', 'kind': 'ground', 'role': 'package ground plane; actual return '
                                                                'conductor of the probe feeds'})
    nets += [{'id': 'net_vdd_pa', 'kind': 'dc', 'role': 'amplifier supply (unrouted)'}]

    for index in range(CHANNEL_COUNT):
        row, column = row_column(index)
        ch = CHANNEL_IDS[index]
        ant, feed, pa, pc = (prefix + ch for prefix in ('ant_', 'feed_', 'pa_', 'pc_'))
        rad = effective_parameters(design, 'master_radiator', ant)
        fd = effective_parameters(design, 'master_feed', feed)
        amp = effective_parameters(design, 'master_amplifier_placeholder', pa)
        cell = effective_parameters(design, 'master_phase_cell_placeholder', pc)
        xc, yc, xa = xs[column], ys[row], xd[column]
        half_w, half_l = g(rad['patch_width']/2), g(rad['patch_length']/2)
        feed_net, pc_out = f'net_{ch}_feed', f'net_{ch}_pc_out'
        radiator_layer = technology['radiator_layer_id']
        b.box(f'shape.{ant}.patch', 'conductor_rectangle', 'generated_geometry', ant, radiator_layer,
              f'net_{ch}_feed_pkg' if aip else feed_net, xc - half_w, yc - half_l, xc + half_w,
              yc + half_l, _created('master_radiator', 'patch_length', 'patch_width'))
        if not aip:
            nets.append({'id': feed_net, 'kind': 'rf', 'channel_id': ch,
                         'role': 'amplifier output, feed line and radiator'})
            fw = g(fd['line_width']/2)
            if fw <= 0:
                _fail('feed line width is below the fabrication grid', f'{feed}.line_width', [feed])
            y_edge = yc - half_l
            length, offset = g(fd['feed_length']), g(fd['port_offset'])
            if not 0 <= offset <= length:
                _fail('the port plane must lie on the feed line (0 <= port_offset <= feed_length)',
                      f'{feed}.port_offset', [feed])
            y_top, y_port = y_edge - length, y_edge - offset
            created = _created('master_feed', 'line_width', 'feed_length', 'port_offset')
            antenna_side = amplifier_side = None
            if offset > 0:
                antenna_side = b.box(f'shape.{feed}.trace_antenna_side', 'conductor_rectangle',
                                     'generated_geometry', feed, 'die_top_metal', feed_net, xc - fw,
                                     y_port, xc + fw, y_edge, created)['id']
            if length > offset:
                amplifier_side = b.box(f'shape.{feed}.trace_amplifier_side', 'conductor_rectangle',
                                       'generated_geometry', feed, 'die_top_metal', feed_net, xc - fw,
                                       y_top, xc + fw, y_port, created)['id']
            signal_shape = antenna_side or amplifier_side
            b.box(f'shape.{feed}.port_sheet', 'port_sheet', 'analysis_object', feed, 'die_ild', None,
                  xc - fw, y_port, xc + fw, y_port, created, z=(die_ground[1], die_top[0]),
                  positive_area=False)
            signal = b.terminal(f'term.{feed}.port_signal', feed, feed_net, 'signal', signal_shape,
                                (xc, y_port, die_top[0]), f'{feed}.trace.port_plane.signal_face')
            ret = (xc, y_port, die_ground[1])
            ports.append((f'port_ant_{ch}', feed, ch, signal, ret, f'shape.{feed}.port_sheet',
                          (0.0, 1.0, 0.0), f'{feed}.trace.port_plane', [f'{pa}.rf_out', f'{ant}.feed'],
                          'partition_boundary', 'gnd_die'))
            out_shape, out_net, half_block = amplifier_side or antenna_side, feed_net, half_w
            feed_shapes = [s for s in (antenna_side, amplifier_side) if s]
        else:
            die_net, pkg_net = f'net_{ch}_feed_die', f'net_{ch}_feed_pkg'
            nets += [{'id': die_net, 'kind': 'rf', 'channel_id': ch,
                      'role': 'amplifier output, die pad, chip-package transition and landing'},
                     {'id': pkg_net, 'kind': 'rf', 'channel_id': ch,
                      'role': 'probe pad, probe via and radiator'}]
            pkg = effective_parameters(design, 'master_package')
            yc_die = yd[row]
            pad, pillar, landing = g(die['output_pad_size']/2), g(die['pillar_size']/2), \
                g(pkg['landing_pad_size']/2)
            probe, probe_pad, antipad = g(fd['probe_size']/2), g(fd['probe_pad_size']/2), \
                g(fd['antipad_size']/2)
            if not 0 < pillar <= min(pad, landing):
                _fail('transition must land inside the die pad and package landing', 'master_die.pillar_size')
            if not 0 < probe <= probe_pad < antipad:
                _fail('need probe <= probe pad < antipad', f'{feed}.probe_pad_size', [feed])
            y_top = yc_die - g(die['output_stub_length'])
            created_die = _created('master_die', 'output_stub_length', 'output_pad_size', 'pillar_size')
            stub = b.box(f'shape.{feed}.die_output_stub', 'conductor_rectangle', 'generated_geometry',
                         feed, 'die_top_metal', die_net, xa - tw, y_top, xa + tw, yc_die, created_die)['id']
            feed_shapes = [stub] + [
                b.box(f'shape.{feed}.die_output_pad', 'pad', 'generated_geometry', feed, 'die_top_metal',
                      die_net, xa - pad, yc_die - pad, xa + pad, yc_die + pad, created_die)['id'],
                b.box(f'shape.{feed}.chip_package_transition', 'via', 'generated_geometry', feed,
                      'pkg_transition', die_net, xa - pillar, yc_die - pillar, xa + pillar,
                      yc_die + pillar, created_die)['id'],
                b.box(f'shape.{feed}.package_landing', 'pad', 'generated_geometry', feed,
                      'pkg_feed_metal', die_net, xa - landing, yc_die - landing, xa + landing,
                      yc_die + landing, _created('master_package', 'landing_pad_size'))['id']]
            yp = yc - g(fd['probe_offset'])
            if not (yc - half_l < yp - probe and yp + probe < yc + half_l):
                _fail('probe must land inside the patch', f'{feed}.probe_offset', [feed])
            created = _created('master_feed', 'probe_size', 'probe_pad_size', 'antipad_size', 'probe_offset')
            probe_pad_id = b.box(f'shape.{feed}.probe_pad', 'pad', 'generated_geometry', feed,
                                 'pkg_feed_metal', pkg_net, xc - probe_pad, yp - probe_pad,
                                 xc + probe_pad, yp + probe_pad, created)['id']
            probe_id = b.box(f'shape.{feed}.probe_via', 'via', 'generated_geometry', feed, 'pkg_core_1',
                             pkg_net, xc - probe, yp - probe, xc + probe, yp + probe, created,
                             z=(b.z['pkg_feed_metal'][1], b.z['pkg_antenna_metal'][0]))['id']
            feed_shapes += [probe_pad_id, probe_id]
            z_feed, z_ground = b.z['pkg_feed_metal'][1], b.z['pkg_ground'][0]
            b.box(f'shape.{feed}.port_sheet', 'port_sheet', 'analysis_object', feed, 'pkg_core_1', None,
                  xc - probe_pad, yp - antipad, xc + probe_pad, yp - probe_pad, created,
                  z=(z_feed, z_ground))
            signal = b.terminal(f'term.{feed}.port_signal', feed, pkg_net, 'signal', probe_pad_id,
                                (xc, yp - probe_pad, z_feed), f'{feed}.probe_pad.edge_toward_return')
            ret = (xc, yp - antipad, z_ground)
            ports.append((f'port_ant_{ch}', feed, ch, signal, ret, f'shape.{feed}.port_sheet',
                          (0.0, 0.0, 1.0), f'{feed}.probe.port_plane',
                          [f'{pa}.rf_out', f'{ant}.feed'], 'partition_boundary', 'gnd_pkg'))
            out_shape, out_net, half_block = stub, die_net, pad
            landing_terminal = b.terminal(f'term.{feed}.package_landing', feed, die_net, 'signal',
                                          f'shape.{feed}.package_landing',
                                          (xa, yc_die, b.z['pkg_feed_metal'][0]),
                                          f'{feed}.package_landing.centre')
            probe_terminal = b.terminal(f'term.{feed}.probe_pad', feed, pkg_net, 'signal', probe_pad_id,
                                        (xc, yp, b.z['pkg_feed_metal'][0]), f'{feed}.probe_pad.centre')
        nets.append({'id': pc_out, 'kind': 'rf', 'channel_id': ch,
                     'role': 'phase-cell output to amplifier input'})
        nets.append({'id': f'net_ctrl_bit_{index:02d}', 'kind': 'digital', 'channel_id': ch,
                     'role': f'phase control bit {index} (unrouted)'})
        aw, ah = g(amp['footprint_width']/2), g(amp['footprint_height'])
        pw, ph = g(cell['footprint_width']/2), g(cell['footprint_height'])
        inter = g(dist['interstage_length'])
        if min(aw, ah, pw, ph, inter) <= 0:
            _fail('placeholder footprints and interstage line need positive size', pa, [pa, pc])
        y_amp, y_mid, y_in = y_top - ah, y_top - ah - inter, y_top - ah - inter - ph
        y_entry = y_in - tw  # entry line abuts the footprint edge instead of entering it
        b.box(f'shape.{pa}.footprint', 'device_placeholder_footprint', 'future_device_insertion', pa,
              'die_top_metal', None, xa - aw, y_amp, xa + aw, y_top,
              _created('master_amplifier_placeholder', 'footprint_width', 'footprint_height'))
        inter_id = b.box(f'shape.{pc}.interstage_line', 'conductor_rectangle', 'generated_geometry', pc,
                         'die_top_metal', pc_out, xa - tw, y_mid, xa + tw, y_amp,
                         _created('master_distribution', 'line_width', 'interstage_length'))['id']
        b.box(f'shape.{pc}.footprint', 'device_placeholder_footprint', 'future_device_insertion', pc,
              'die_top_metal', None, xa - pw, y_in, xa + pw, y_mid,
              _created('master_phase_cell_placeholder', 'footprint_width', 'footprint_height'))
        z_t = die_top[0]
        b.terminal(f'term.{pa}.rf_out', pa, out_net, 'signal', out_shape, (xa, y_top, z_t),
                   f'{pa}.footprint.top_centre')
        b.terminal(f'term.{pa}.rf_in', pa, pc_out, 'signal', inter_id, (xa, y_amp, z_t),
                   f'{pa}.footprint.bottom_centre')
        b.terminal(f'term.{pc}.rf_out', pc, pc_out, 'signal', inter_id, (xa, y_mid, z_t),
                   f'{pc}.footprint.top_centre')
        b.terminal(f'term.{pa}.supply', pa, 'net_vdd_pa', 'supply', f'shape.{pa}.footprint',
                   (xa - aw, y_amp + ah//2, z_t), f'{pa}.footprint.left_centre')
        b.terminal(f'term.{pc}.control_bit', pc, f'net_ctrl_bit_{index:02d}', 'control',
                   f'shape.{pc}.footprint', (xa - pw, y_in + ph//2, z_t), f'{pc}.footprint.left_centre')
        channel_layout.append({'index': index, 'row': row, 'column': column, 'channel_id': ch,
                               'xa': xa, 'y_in': y_in, 'y_entry': y_entry, 'half_block': max(half_block, aw, pw),
                               'feed_shapes': feed_shapes, 'inter_id': inter_id,
                               'return_points': (xa, y_top, y_amp, y_mid, y_in),
                               'aip_terminals': (landing_terminal, probe_terminal) if aip else None})

    # -- corporate 1:16 tree on the die top metal -------------------------------
    created_tree = _created('master_distribution', 'line_width', 'leaf_clearance')
    clearance = g(dist['leaf_clearance'])
    tree, lengths = [], {}
    def row_corridor(lower_row, upper_row, preferred):
        """Keep the existing path when clear; otherwise use the actual free gap.

        Component reservations are obstacles just like their eventual cells.
        This is geometric routing only, not an electrical-length match.
        """
        def extents(row):
            owners = {prefix + CHANNEL_IDS[COLUMNS*row + column]
                      for column in range(COLUMNS) for prefix in ('ant_', 'feed_', 'pa_', 'pc_')}
            return [s['bbox_grid'] for s in b.shapes if s['component_id'] in owners
                    and s['layer_id'] == 'die_top_metal' and s['realization'] != 'analysis_object']
        below, above = extents(lower_row), extents(upper_row)
        low, high = max(box[4] for box in below), min(box[1] for box in above)
        margin = max(2*tw, g(10e-6))
        if high-low <= 2*margin:
            _fail('no clear distribution corridor between physical channel rows; increase row pitch '
                  'or reduce component extent', 'master_array.dy')
        return preferred if low+margin < preferred < high-margin else (low+high)//2

    x_root = (xd[1] + xd[2])//2
    y_root = row_corridor(1, 2, (yd[1] + yd[2])//2)
    pad_half, lead = g(dist['input_pad_size']/2), g(dist['input_lead_length'])
    if pad_half <= 0:
        _fail('RF input pad is below the fabrication grid', 'master_distribution.input_pad_size')
    y_pad = min(entry['y_entry'] for entry in channel_layout) - tw - lead - pad_half

    def line(name, p, q):
        if p == q:
            return
        tree.append(b.segment(f'shape.distribution.{name}', 'distribution', 'die_top_metal', 'net_rf_in',
                              p, q, tw, created_tree)['id'])

    line('trunk', (x_root, y_pad), (x_root, y_root))
    for sx, columns in (('w', (0, 1)), ('e', (2, 3))):
        x_group = (xd[columns[0]] + xd[columns[1]])//2
        line(f'level1_{sx}', (x_root, y_root), (x_group, y_root))
        for sy, rows in (('s', (0, 1)), ('n', (2, 3))):
            y_group = row_corridor(rows[0], rows[1], (yd[rows[0]] + yd[rows[1]])//2)
            line(f'level2_{sx}{sy}', (x_group, y_root), (x_group, y_group))
            leaf_x = {}
            for row in rows:
                for position, column in enumerate(columns):
                    entry = channel_layout[COLUMNS*row + column]
                    offset = entry['half_block'] + clearance
                    x_leaf = entry['xa'] + offset if position == 0 else entry['xa'] - offset
                    if not (entry['xa'] < x_leaf < x_group - tw if position == 0
                            else x_group + tw < x_leaf < entry['xa']):
                        _fail('leaf line does not fit between the channel block and the group trunk; '
                              'reduce block width/clearance or increase pitch',
                              'master_distribution.leaf_clearance', [entry['channel_id']])
                    leaf_x[entry['index']] = x_leaf
            for position, column in enumerate(columns):
                reach = [leaf_x[COLUMNS*row + column] for row in rows]
                far = min(reach) if position == 0 else max(reach)
                line(f'level3_{sx}{sy}_{"w" if position == 0 else "e"}', (x_group, y_group), (far, y_group))
            for row in rows:
                for column in columns:
                    entry = channel_layout[COLUMNS*row + column]
                    ch, x_leaf = entry['channel_id'], leaf_x[entry['index']]
                    line(f'leaf_{ch}', (x_leaf, y_group), (x_leaf, entry['y_entry']))
                    jog = b.segment(f'shape.distribution.entry_{ch}', 'distribution', 'die_top_metal',
                                    'net_rf_in', (x_leaf, entry['y_entry']), (entry['xa'], entry['y_entry']),
                                    tw, created_tree)['id']
                    tree.append(jog)
                    b.terminal(f'term.pc_{ch}.rf_in', 'pc_' + ch, 'net_rf_in', 'signal', jog,
                               (entry['xa'], entry['y_in'], die_top[0]), f'pc_{ch}.footprint.bottom_centre')
                    lengths[ch] = b.m((y_root - y_pad) + abs(x_group - x_root) + abs(y_group - y_root)
                                      + abs(x_leaf - x_group) + abs(entry['y_entry'] - y_group)
                                      + abs(entry['xa'] - x_leaf))
    pad_id = b.box('shape.rf_input_launch.pad', 'pad', 'generated_geometry', 'rf_input_launch',
                   'die_top_metal', 'net_rf_in', x_root - pad_half, y_pad - pad_half, x_root + pad_half,
                   y_pad + pad_half, _created('master_distribution', 'input_pad_size', 'input_lead_length'))['id']

    # -- outlines, ground planes and dielectrics --------------------------------
    die_metal = [s for s in b.shapes if s['layer_id'] == 'die_top_metal']
    margin = g(die['edge_margin'])
    x0, y0, x1, y1 = _bbox_xy(die_metal)
    die_outline = (x0 - margin, y0 - margin, x1 + margin, y1 + margin)
    created_die = _created('master_die', 'edge_margin')
    b.box('shape.die.substrate', 'dielectric_solid', 'generated_geometry', 'die', 'die_substrate', None,
          *die_outline, created_die)
    b.box('shape.die.ground', 'ground_region', 'generated_geometry', 'die', 'die_ground', 'gnd_die',
          *die_outline, created_die)
    b.box('shape.die.ild', 'dielectric_solid', 'generated_geometry', 'die', 'die_ild', None,
          *die_outline, created_die)
    package_outline, ground_ids = None, ['shape.die.ground']
    if aip:
        pkg = effective_parameters(design, 'master_package')
        fd = effective_parameters(design, 'master_feed')
        package_metal = [s for s in b.shapes if s['layer_id'] in ('pkg_feed_metal', 'pkg_antenna_metal')]
        px0, py0, px1, py1 = _bbox_xy(package_metal)
        pm = g(pkg['edge_margin'])
        package_outline = (min(px0, die_outline[0]) - pm, min(py0, die_outline[1]) - pm,
                           max(px1, die_outline[2]) + pm, max(py1, die_outline[3]) + pm)
        created_pkg = _created('master_package', 'edge_margin')
        for layer_id in ('pkg_transition', 'pkg_core_1', 'pkg_core_2'):
            b.box(f'shape.package.{layer_id}', 'dielectric_solid', 'generated_geometry', 'package',
                  layer_id, None, *package_outline, created_pkg)
        antipad, offset = g(fd['antipad_size']/2), g(fd['probe_offset'])
        ground_tiles = _plate_with_holes(
            b, 'shape.package.ground', 'package', 'pkg_ground', 'gnd_pkg', package_outline,
            ([x - antipad for x in xs], [x + antipad for x in xs]),
            ([y - offset - antipad for y in ys], [y - offset + antipad for y in ys]),
            _created('master_feed', 'antipad_size', 'probe_offset'))
        ground_ids += ground_tiles

    # -- return terminals and ports ----------------------------------------------
    def return_shape(point, net_id):
        for shape_id in ground_ids:
            shape = b.shape_index[shape_id]
            box = shape['bbox_grid']
            if shape['net_id'] == net_id and all(box[a] <= point[a] <= box[a + 3] for a in range(3)):
                return shape_id
        _fail('no ground conductor exists at the port return location', related=[net_id])

    port_records = []
    for (port_id, owner, ch, signal, point, sheet, normal, selector, binding, role, ground_net) in ports:
        ret = b.terminal(f'term.{owner}.port_return', owner, ground_net, 'return',
                         return_shape(point, ground_net), point,
                         f'{ground_net}.conductor_at({selector})')
        port_records.append(_port(b, port_id, owner, ch, signal, ret, sheet, normal, selector, frame_ant,
                                  binding, role, reference_ohm,
                                  'probe gap to package ground' if aip else 'trace to die ground'))
    b.box('shape.rf_input_launch.port_sheet', 'port_sheet', 'analysis_object', 'rf_input_launch',
          'die_ild', None, x_root - pad_half, y_pad, x_root + pad_half, y_pad, created_tree,
          z=(die_ground[1], die_top[0]), positive_area=False)
    launch_signal = b.terminal('term.rf_input_launch.signal', 'rf_input_launch', 'net_rf_in', 'signal',
                               pad_id, (x_root, y_pad, die_top[0]), 'rf_input_launch.pad.centre')
    launch_return = b.terminal('term.rf_input_launch.return', 'rf_input_launch', 'gnd_die', 'return',
                               'shape.die.ground', (x_root, y_pad, die_ground[1]),
                               'gnd_die.conductor_at(rf_input_launch.pad.centre)')
    port_records.append(_port(b, 'port_rf_in', 'rf_input_launch', None, launch_signal, launch_return,
                              'shape.rf_input_launch.port_sheet', (0.0, 1.0, 0.0),
                              'rf_input_launch.pad.centre', 'frame_die', ['external_source', 'distribution.in'],
                              'external', reference_ohm,
                              'a real probe/bump launch such as GSG is unresolved'))
    for entry in channel_layout:
        ch = entry['channel_id']
        xa, y_top, y_amp, y_mid, y_in = entry['return_points']
        for owner, y in (('pa_' + ch, (y_top + y_amp)//2), ('pc_' + ch, (y_mid + y_in)//2)):
            b.terminal(f'term.{owner}.return', owner, 'gnd_die', 'return', 'shape.die.ground',
                       (xa, y, die_ground[1]), f'gnd_die.conductor_under({owner}.footprint)')

    # -- hierarchy, connections, ownership, channel map ---------------------------
    def component(cid, family, name, parent, host, realization, master=None, channel=None, children=()):
        record = {'id': cid, 'family_id': family, 'name': name, 'parent_id': parent,
                  'host_body_id': host, 'realization': realization, 'master_id': master,
                  'child_instance_ids': list(children),
                  'shape_ids': [s['id'] for s in b.shapes if s['component_id'] == cid],
                  'terminal_ids': [t['id'] for t in b.terminals if t['component_id'] == cid]}
        if channel:
            record['channel_id'] = channel
        if realization == 'device_placeholder':
            record['device_status'] = dict(PLACEHOLDER_STATUS, missing=list(PLACEHOLDER_STATUS['missing']))
        if master:
            record['formulation_version'] = design['masters'][master]['formulation_version']
            instance = next((i for i in design['instances'] if i['id'] == cid), None)
            parameters = dict(design['masters'][master]['parameters'])
            if instance:
                parameters.update(instance['overrides'])
            record['parameter_values'] = {key: dict(value) for key, value in parameters.items()}
            record['instance_overrides'] = sorted(instance['overrides']) if instance else []
            record['name'] = instance['name'] if instance else design['masters'][master]['name']
        return record

    host_ant = 'package' if aip else 'die'
    top_children = ['die'] + (['package'] if aip else []) + list(CHANNEL_IDS) + [
        'distribution', 'rf_input_launch', 'power_ground', 'digital_control']
    components.append(component('tx', 'tx_array_4x4_binary', '4 x 4 binary transmitter', None, None,
                                'assembly', children=top_children))
    components.append(component('die', 'die_outline', 'Active die', 'tx', 'die', 'generated_geometry',
                                master='master_die'))
    if aip:
        components.append(component('package', 'package_outline', 'Antenna package', 'tx', 'package',
                                    'generated_geometry', master='master_package'))
    components.append(component('distribution', 'corporate_distribution_1_to_16', 'RF distribution tree',
                                'tx', 'die', 'generated_geometry', master='master_distribution'))
    components.append(component('rf_input_launch', 'rf_input_launch', 'Common RF input launch', 'tx',
                                'die', 'generated_geometry'))
    components.append(component('power_ground', 'power_distribution', 'Power and ground', 'tx', 'die',
                                'unrouted_interface'))
    components.append(component('digital_control', 'digital_control', 'Digital control', 'tx', 'die',
                                'unrouted_interface'))
    channel_map = []
    for entry in channel_layout:
        index, ch = entry['index'], entry['channel_id']
        ant, feed, pa, pc = (prefix + ch for prefix in ('ant_', 'feed_', 'pa_', 'pc_'))
        components.append(component(ch, 'channel_assembly', f'Channel {ch}', 'tx', None, 'logical_group',
                                    channel=ch, children=[ant, feed, pa, pc]))
        components.append(component(ant, 'patch_radiator_seed', '', ch, host_ant, 'generated_geometry',
                                    'master_radiator', ch))
        components.append(component(feed, design['masters']['master_feed']['family_id'], '', ch, host_ant,
                                    'generated_geometry', 'master_feed', ch))
        components.append(component(pa, 'transistor_pa', '', ch, 'die', 'device_placeholder',
                                    'master_amplifier_placeholder', ch))
        components.append(component(pc, 'switched_binary_phase', '', ch, 'die', 'device_placeholder',
                                    'master_phase_cell_placeholder', ch))
        feed_connection = {
            'id': f'conn_pa_ant_{ch}', 'kind': 'rf', 'channel_id': ch,
            'terminal_ids': [f'term.{pa}.rf_out', f'term.{feed}.port_signal'],
            'net_id': f'net_{ch}_feed_die' if aip else f'net_{ch}_feed',
            'physical_route_ids': entry['feed_shapes'] + [f'shape.{ant}.patch'],
            'intended_reference_id': 'gnd_pkg' if aip else 'gnd_die',
            'route_status': 'routed', 'route_note': ''}
        if aip:
            landing, probe = entry['aip_terminals']
            feed_connection.update(
                net_ids=[f'net_{ch}_feed_die', f'net_{ch}_feed_pkg'], route_status='unrouted',
                unrouted_segment={'from_terminal_id': landing, 'to_terminal_id': probe,
                                  'layer_id': 'pkg_feed_metal'},
                route_note='package redistribution from the transition landing to the probe pad is not '
                           'generated; the two nets are deliberately left open')
        connections.append(feed_connection)
        connections.append({'id': f'conn_pc_pa_{ch}', 'kind': 'rf', 'channel_id': ch,
                            'terminal_ids': [f'term.{pc}.rf_out', f'term.{pa}.rf_in'],
                            'net_id': f'net_{ch}_pc_out', 'physical_route_ids': [entry['inter_id']],
                            'intended_reference_id': 'gnd_die', 'route_status': 'routed', 'route_note': ''})
        connections.append({'id': f'conn_bias_{ch}', 'kind': 'dc', 'channel_id': ch,
                            'terminal_ids': [f'term.{pa}.supply'], 'net_id': 'net_vdd_pa',
                            'physical_route_ids': [], 'intended_reference_id': 'gnd_die',
                            'route_status': 'unrouted',
                            'route_note': 'supply routing, decoupling and pads are not generated'})
        connections.append({'id': f'conn_ctrl_{ch}', 'kind': 'digital', 'channel_id': ch,
                            'terminal_ids': [f'term.{pc}.control_bit'], 'net_id': f'net_ctrl_bit_{index:02d}',
                            'physical_route_ids': [], 'intended_reference_id': 'gnd_die',
                            'route_status': 'unrouted',
                            'route_note': 'control register, level shifting and routing are not generated'})
        channel_map.append({
            'channel_id': ch, 'index': index, 'row': entry['row'], 'column': entry['column'],
            'register_bit': index,
            'position_m': [b.m(xs[entry['column']]), b.m(ys[entry['row']]),
                           b.shape_index[f'shape.{ant}.patch']['bbox_m'][5]],
            'radiator_id': ant, 'feed_id': feed, 'amplifier_id': pa, 'phase_cell_id': pc,
            'antenna_port_id': f'port_ant_{ch}',
            'rf_branch_net_ids': ['net_rf_in', f'net_{ch}_pc_out']
                                 + ([f'net_{ch}_feed_die', f'net_{ch}_feed_pkg'] if aip else [f'net_{ch}_feed']),
            'control_bit_terminal_id': f'term.{pc}.control_bit',
            'control_net_id': f'net_ctrl_bit_{index:02d}',
            'bias_connection_id': f'conn_bias_{ch}', 'control_connection_id': f'conn_ctrl_{ch}',
            'distribution_path_length_m': lengths[ch]})
    connections.append({'id': 'conn_distribution', 'kind': 'rf',
                        'terminal_ids': ['term.rf_input_launch.signal']
                                        + [f'term.pc_{ch}.rf_in' for ch in CHANNEL_IDS],
                        'net_id': 'net_rf_in', 'physical_route_ids': [pad_id] + tree,
                        'intended_reference_id': 'gnd_die', 'route_status': 'routed', 'route_note': ''})
    if aip:
        connections.append({'id': 'conn_ground_die_package', 'kind': 'rf',
                            'terminal_ids': [], 'net_id': 'gnd_die', 'net_ids': ['gnd_die', 'gnd_pkg'],
                            'physical_route_ids': [], 'intended_reference_id': None,
                            'route_status': 'unrouted',
                            'route_note': 'no ground transition joins the die ground and the package '
                                          'ground; the RF return path across the chip-package '
                                          'transition is unresolved'})

    unresolved = 'requires_model_boundary_confirmation'
    ownership = [{
        'ownership_id': 'own_aperture', 'owner_kind': 'em_extraction',
        'owner_model': 'finite_aperture_16_port (planned, not extracted)',
        'component_ids': ['ant_' + ch for ch in CHANNEL_IDS],
        'shape_ids': [], 'boundary_port_ids': [p['id'] for p in port_records if p.get('channel_id')],
        'status': 'resolved',
        'note': 'conductors on the antenna side of each port plane belong to the aperture extraction'}]
    distribution_owner = {
        'ownership_id': 'own_distribution', 'owner_kind': 'em_extraction',
        'owner_model': 'distribution_1_to_16 (planned, not extracted)',
        'component_ids': ['distribution', 'rf_input_launch'], 'shape_ids': [pad_id] + tree,
        'boundary_port_ids': ['port_rf_in'], 'status': unresolved,
        'note': 'the sixteen phase-cell input boundaries need a device terminal definition'}
    stack_owner = {
        'ownership_id': 'own_stack_and_ground', 'owner_kind': 'em_extraction',
        'owner_model': 'shared substrate, dielectrics and ground conductors',
        'component_ids': ['die'] + (['package'] if aip else []),
        'shape_ids': [s['id'] for s in b.shapes if s['component_id'] in ('die', 'package')],
        'boundary_port_ids': [], 'status': unresolved, 'shared_reference': True,
        'note': 'shared ground must stay in one extraction or use a justified multi-terminal partition; '
                'it must not be split and shorted to an ideal circuit ground'}
    ownership += [distribution_owner, stack_owner]
    for entry in channel_layout:
        ch = entry['channel_id']
        feed, pa, pc = 'feed_' + ch, 'pa_' + ch, 'pc_' + ch
        if aip:
            antenna_side = [f'shape.{feed}.probe_pad', f'shape.{feed}.probe_via']
        else:
            antenna_side = [s for s in entry['feed_shapes'] if s.endswith('antenna_side')]
        amplifier_side = [s for s in entry['feed_shapes'] if s not in antenna_side]
        ownership[0]['shape_ids'] += [f'shape.ant_{ch}.patch'] + antenna_side
        ownership.append({
            'ownership_id': f'own_pa_output_{ch}', 'owner_kind': 'em_extraction',
            'owner_model': 'amplifier output route to the antenna port plane (planned, not extracted)',
            'component_ids': [feed], 'shape_ids': amplifier_side, 'boundary_port_ids': [f'port_ant_{ch}'],
            'device_model_ref': 'unresolved', 'terminal_boundary': 'unresolved',
            'included_by_device_model': 'unresolved_until_model_documentation_read', 'status': unresolved,
            'note': ''})
        ownership.append({
            'ownership_id': f'own_interstage_{ch}', 'owner_kind': 'em_extraction',
            'owner_model': 'phase-cell to amplifier interstage route (planned, not extracted)',
            'component_ids': [pc], 'shape_ids': [entry['inter_id']], 'boundary_port_ids': [],
            'status': unresolved, 'note': ''})
        for device in (pa, pc):
            ownership.append({
                'ownership_id': f'own_device_{device}', 'owner_kind': 'device_model',
                'owner_model': 'unresolved', 'component_ids': [device],
                'shape_ids': [f'shape.{device}.footprint'], 'boundary_port_ids': [],
                'device_model_ref': 'unresolved', 'terminal_boundary': 'unresolved',
                'included_by_device_model': 'unresolved_until_model_documentation_read',
                'status': unresolved, 'note': 'reserved footprint; no device is inserted'})

    values = sorted(lengths.values())
    die_size = [b.m(die_outline[2] - die_outline[0]), b.m(die_outline[3] - die_outline[1])]
    derived = {
        'die_outline_m': [b.m(v) for v in die_outline], 'die_size_m': die_size,
        'die_area_m2': die_size[0]*die_size[1],
        'package_outline_m': [b.m(v) for v in package_outline] if package_outline else None,
        'aperture_element_centres_m': [[b.m(xs[c]), b.m(ys[r])] for r in range(ROWS) for c in range(COLUMNS)],
        'aperture_centre_span_m': [b.m(xs[-1] - xs[0]), b.m(ys[-1] - ys[0])],
        'snapping': [{'parameter': 'master_array.dx', 'requested_m': array['dx'], 'realized_m': b.m(xs[1] - xs[0])},
                     {'parameter': 'master_array.dy', 'requested_m': array['dy'], 'realized_m': b.m(ys[1] - ys[0])}],
        'distribution_path_length_m': lengths,
        'distribution_path_length_imbalance_m': round(values[-1] - values[0], 11),
        'radiators_host_body': host_ant, 'active_die_count': 1,
    }
    physical = {
        'schema': PHYSICAL_SCHEMA, 'architecture': architecture,
        'integration_kind': technology['integration_kind'],
        'development_label': development_label,
        'coordinate_convention': COORDINATE_CONVENTION, 'conventions': dict(CONVENTION_RECORD),
        'fabrication_grid_m': b.grid,
        'stackup': {'layers': technology['layers'], 'materials': technology['materials'],
                    'technology_id': technology['technology_id'],
                    'omitted_physical_features': technology['omitted_physical_features']},
        'frames': [{'id': 'frame_die', 'parent': None, 'origin_m': [0.0, 0.0, 0.0],
                    'note': 'array centre at x=y=0; z=0 at the die substrate bottom'}]
                  + ([{'id': 'frame_package', 'parent': 'frame_die', 'origin_m': [0.0, 0.0, 0.0],
                       'note': 'package layers stacked above the die top metal; same xy origin'}]
                     if aip else []),
        'bodies': technology['bodies'],
        'components': components, 'shapes': b.shapes, 'terminals': b.terminals, 'nets': nets,
        'connections': connections,
        'port_map': {'wave_definition': WAVE_DEFINITION, 'antenna_port_order': 'stable channel ID',
                     'ports': port_records},
        'channel_map': channel_map, 'ownership': ownership, 'derived': derived,
        'provenance': provenance,
    }
    physical['connectivity_report'] = check_connectivity(physical)
    physical['ownership_report'] = check_ownership(physical)
    physical['diagnostics'] = _diagnostics(physical, aip)
    return physical


def _diagnostics(physical, aip):
    out = [issue('PROCESS_UNQUALIFIED_DEVELOPMENT_STACK', physical['development_label']['statement'],
                 'technology', severity='warning', affected_commands=['02', '05'],
                 repair_action='bind a real technology manifest; regenerate and re-check'),
           issue('DEVICE_PLACEHOLDERS_PRESENT',
                 'Sixteen amplifier and sixteen phase-cell footprints are reserved placeholders without '
                 'devices, models or electrical behaviour. Phase bits cannot be evaluated as RF states '
                 'from this model.', 'components', severity='warning', affected_commands=['07', '08'],
                 repair_action='insert designed device cells through Commands 07 and 08')]
    report = physical['connectivity_report']
    for short in report['shorts']:
        out.append(issue('NET_SHORT', 'distinct nets are physically connected: ' + ', '.join(short['net_ids']),
                         'connectivity_report.shorts', affected_commands=['05'],
                         repair_action='increase spacing or pitch; the edit is rejected',
                         related_ids=short['net_ids']))
    for gap in report['opens']:
        out.append(issue('NET_OPEN', f'net {gap["net_id"]} is split into {gap["cluster_count"]} pieces',
                         'connectivity_report.opens', affected_commands=['05'], related_ids=[gap['net_id']]))
    for island in report['unassigned_islands']:
        out.append(issue('CONDUCTIVE_ISLAND', 'conductor without a net', 'connectivity_report',
                         affected_commands=['05'], related_ids=island))
    for entry in report['terminal_errors']:
        out.append(issue('PORT_BINDING_MISSING', f'terminal {entry["terminal_id"]}: {entry["reason"]}',
                         'connectivity_report.terminal_errors', affected_commands=['05'],
                         related_ids=[entry['terminal_id']]))
    for entry in report['footprint_intrusions']:
        out.append(issue('FOOTPRINT_INTRUSION', 'a conductor overlaps a reserved device footprint',
                         'connectivity_report.footprint_intrusions', affected_commands=['05'],
                         related_ids=[entry['conductor_shape_id'], entry['footprint_shape_id']]))
    ownership = physical['ownership_report']
    for entry in ownership['duplicate_owners']:
        out.append(issue('DUPLICATE_PARASITIC_OWNER', 'a physical region has two electrical owners',
                         'ownership', affected_commands=['05', '10'], related_ids=[entry['shape_id']]))
    if ownership['unowned_shape_ids']:
        out.append(issue('OWNERSHIP_GAP', 'physical regions without an electrical owner', 'ownership',
                         affected_commands=['05', '10'], related_ids=ownership['unowned_shape_ids']))
    out.extend(validate_port_map(physical))
    kinds = sorted({c['kind'] for c in physical['connections'] if c['route_status'] != 'routed'})
    out.append(issue('ROUTE_UNRESOLVED',
                     f'{len(report["unresolved_routes"])} logical connections have no generated route '
                     f'(kinds: {", ".join(kinds)}). Supply and control routing are not generated'
                     + ('; package redistribution and the die-to-package ground transition are not '
                        'generated, so the RF path from each amplifier to its radiator is open.' if aip
                        else '.'),
                     'connections', severity='warning', affected_commands=['09', '10'],
                     repair_action='generate the routes in Command 09/10 before any integrated claim'))
    derived = physical['derived']
    out.append(issue('DISTRIBUTION_PATH_IMBALANCE',
                     'Leaf lengths of the single-layer tree differ by '
                     f'{derived["distribution_path_length_imbalance_m"]*1e3:.4f} mm between row pairs; '
                     'the generated network is not phase balanced and the ideal analytical beam '
                     'evaluation does not include this.', 'derived.distribution_path_length_m',
                     severity='warning', affected_commands=['09', '11'],
                     repair_action='equalize branch electrical length in the distribution design'))
    out.append(issue('DIE_AREA_REVIEW',
                     f'Generated die outline {derived["die_size_m"][0]*1e3:.3f} mm x '
                     f'{derived["die_size_m"][1]*1e3:.3f} mm; feasibility of this die size is not assessed.',
                     'derived.die_size_m', severity='info', affected_commands=['02']))
    return sorted_issues(out)


def geometry_manifest(physical):
    """Export view separating built geometry from future device insertions."""
    groups = {name: [] for name in REALIZATIONS}
    for shape in physical['shapes']:
        groups[shape['realization']].append(shape['id'])
    return {
        'schema': 'metahz.rfdesign-geometry-manifest/v1',
        'architecture': physical['architecture'],
        'development_label': physical['development_label'],
        'actual_generated_geometry': {
            'shape_ids': groups['generated_geometry'],
            'meaning': 'conductor and dielectric boxes that exist in the generated model'},
        'future_real_device_insertions': {
            'shape_ids': groups['future_device_insertion'],
            'component_ids': [c['id'] for c in physical['components']
                              if c['realization'] == 'device_placeholder'],
            'meaning': 'reserved footprints; not transistors, switches, phase cells or amplifiers',
            'status': dict(PLACEHOLDER_STATUS, missing=list(PLACEHOLDER_STATUS['missing']))},
        'analysis_objects': {
            'shape_ids': groups['analysis_object'],
            'meaning': 'port sheets used by a solver; not fabricated'},
        'unrouted_connections': [{'connection_id': c['id'], 'kind': c['kind'], 'reason': c['route_note']}
                                 for c in physical['connections'] if c['route_status'] != 'routed'],
        'counts': {name: len(ids) for name, ids in groups.items()},
    }
