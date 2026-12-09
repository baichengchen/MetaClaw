"""Deterministic scene-to-Yee incidence shared by native antenna adapters.

Only declared boxes/sheets are compiled. No display mesh, preset or guessed feed
enters this representation. Coordinates and material values remain in SI.
"""
from __future__ import annotations

import itertools
import math

import numpy as np


def _node(axis, value):
    matches = [i for i, x in enumerate(axis) if abs(x - value) <= 1e-12]
    if len(matches) != 1:
        raise ValueError('Every physical boundary must coincide with exactly one declared mesh node')
    return matches[0]


def box_edges(axes, bounds):
    """Whole Yee edges in a closed solid or tangential to a zero-thickness sheet."""
    indices = [(_node(a, bounds[2*q]), _node(a, bounds[2*q+1])) for q, a in enumerate(axes)]
    answer = []
    for component in range(3):
        if indices[component][0] == indices[component][1]:
            continue
        ranges = [range(lo, hi + (q != component)) for q, (lo, hi) in enumerate(indices)]
        answer.extend((component, *point) for point in itertools.product(*ranges))
    return answer


def _box_nodes(axes, bounds):
    """Node index ranges touched by box_edges(axes, bounds); None when it has no edge.

    Every edge of a box joins two nodes of its closed index box, and every node
    of that box ends one, unless no axis spans a cell.
    """
    indices = [(_node(a, bounds[2*q]), _node(a, bounds[2*q+1])) for q, a in enumerate(axes)]
    return indices if any(lo != hi for lo, hi in indices) else None


def _joined(edges, first, second, nodes):
    """Whether conductor edges connect any node of the first boxes to any node of the second.

    Nodes are flat indices; components are labelled by repeated minimum-root
    hooking and pointer jumping, so the answer is the breadth-first one.
    """
    stride = np.array([nodes[1]*nodes[2], nodes[2], 1], dtype=np.int64)

    def flat(boxes):
        parts = [np.stack(np.meshgrid(*[np.arange(lo, hi+1) for lo, hi in box], indexing='ij'), -1).reshape(-1, 3)@stride
                 for box in boxes if box is not None]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

    source, target = flat(first), flat(second)
    if np.intersect1d(source, target).size:
        return True
    array = np.asarray(edges, dtype=np.int64).reshape(-1, 4)
    if not len(array) or not len(source) or not len(target):
        return False
    a = array[:, 1:]@stride
    b = a + stride[array[:, 0]]
    _, inverse = np.unique(np.concatenate((a, b, source, target)), return_inverse=True)
    m = len(a)
    ia, ib = inverse[:m], inverse[m:2*m]
    parent = np.arange(inverse.max()+1)
    while True:
        ra, rb = parent[ia], parent[ib]
        split = ra != rb
        if not split.any():
            break
        np.minimum.at(parent, np.maximum(ra, rb)[split], np.minimum(ra, rb)[split])
        while True:
            jumped = parent[parent]
            if np.array_equal(jumped, parent):
                break
            parent = jumped
    roots = parent[inverse[2*m:]]
    return bool(np.isin(roots[len(source):], roots[:len(source)]).any())


def lower_scene(value, *, enforce_worker_limits=True, port_convention='legacy_native', allow_unaligned_materials=False,
                allow_finite_conductivity=False, allow_uniform_electric_port=False):
    from metaclaw_core.antenna_scene import validate_scene, boundary_faces
    scene = validate_scene(value, enforce_worker_limits=enforce_worker_limits)
    axes = [scene['mesh']['axes_m'][q] for q in 'xyz']
    counts = [len(a)-1 for a in axes]
    pml = scene['mesh']['pml_cells']
    faces = boundary_faces(scene)
    if enforce_worker_limits and math.prod(counts) > 4_000_000:
        raise ValueError('Workspace grid exceeds the 4 million-cell worker limit')
    fixed, finite, elements = set(), set(), {}
    for conductor in scene['conductors']:
        is_finite=conductor.get('constitutive_model')=='finite_conductivity'
        if is_finite and not allow_finite_conductivity:
            raise ValueError('This native adapter has not admitted finite-conductivity physical conductors')
        edges = set(box_edges(axes, conductor['bounds_m']))
        if not edges:
            raise ValueError('A conductor has no whole native Yee edges')
        if conductor['role'] == 'fixed':
            (finite if is_finite else fixed).update(edges)
        else:
            elements[conductor['id']] = edges
    materials = {row['id']: row for row in scene['materials']}
    for volume in scene['dielectrics']:
        for q, axis in enumerate(axes):
            if not allow_unaligned_materials:
                _node(axis, volume['bounds_m'][2*q]); _node(axis, volume['bounds_m'][2*q+1])
        # Constitutive-model admission is solver-owned. This lowering only
        # checks interface alignment by default. The HARP whole-device offline
        # exporter explicitly admits its exact fractional-overlap material law;
        # conductor/port incidence remains strictly grid aligned on every route.
    port = scene['ports'][0]
    representation=port.get('representation','uniform_current_profile_v1')
    if representation in ('uniform_tangential_electric_mode_v1','single_mode_tangential_trace_v1') and not allow_uniform_electric_port:
        raise ValueError('This native adapter has not admitted the uniform tangential electric port mode')
    start, end = port['integration_line_m']
    varying = [q for q in range(3) if start[q] != end[q]]
    if len(varying) != 1:
        raise ValueError('The native lumped port requires an axis-aligned integration line')
    direction = varying[0]
    polarity = 1 if end[direction] > start[direction] else -1
    if port_convention not in ('legacy_native','positive_to_negative'):
        raise ValueError('Unknown physical port orientation convention')
    # The original native adapter defined +V as the negative-to-positive E
    # integral. The assessment instead uses physical terminal potential:
    # Vpositive-Vnegative = integral positive-to-negative E.dl. Impressed J
    # is opposite the electric injection because Ampere contains -J.
    voltage_polarity=polarity if port_convention=='positive_to_negative' else -polarity
    bounds = port['sheet_bounds_m']
    if sorted((start[direction], end[direction])) != bounds[2*direction:2*direction+2]:
        raise ValueError('Port integration line must span the complete declared source aperture')
    source = sorted(e for e in box_edges(axes, bounds) if e[0] == direction)
    if not source:
        raise ValueError('The port aperture has no complete source edges')
    if (fixed | finite).intersection(source):
        raise ValueError('Fixed conductor shorts the physical source aperture')
    protected = []
    for key, edges in elements.items():
        if edges.intersection(source):
            protected.append(key)
        elements[key] = edges - fixed
    selected = set(source)
    for edges in elements.values():
        selected.update(edges)
    if not len(selected) or (enforce_worker_limits and len(selected) > 1_000_000):
        raise ValueError('Workspace declared conductor incidence exceeds its one-million-edge representation limit')
    (lx, hx), (ly, hy), (lz, hz) = [((pml if faces['xyz'[q]+'_low'] == 'pml' else 0),
                                     counts[q] - (pml if faces['xyz'[q]+'_high'] == 'pml' else 0) - 1) for q in range(3)]
    for _, i, j, k in itertools.chain(selected, fixed, finite):
        if not (lx < i < hx and ly < j < hy and lz < k < hz):
            raise ValueError('Conductor or port enters the PML exclusion region or outer boundary')
    ordered = sorted(selected)
    lookup = {e: i for i, e in enumerate(ordered)}
    # Parallel columns carry area-weighted fractions of one ampere; every
    # series edge in a column has the same current. Voltage is power conjugate.
    columns = {}
    for e in source:
        key = tuple(index for q, index in enumerate(e[1:]) if q != direction)
        widths = []
        for q, index in enumerate(e[1:]):
            if q == direction:
                continue
            lo, hi = (axes[q][index-1]+axes[q][index])/2, (axes[q][index]+axes[q][index+1])/2
            # The zero-thickness plane uses the native dual-cell thickness;
            # the finite aperture width is clipped at its declared endpoints.
            if bounds[2*q] != bounds[2*q+1]:
                lo, hi = max(lo, bounds[2*q]), min(hi, bounds[2*q+1])
            widths.append(hi-lo)
        area = math.prod(widths)
        columns[key] = area
    total_area = sum(columns.values())
    weights, density = [], []
    for e in source:
        key = tuple(index for q, index in enumerate(e[1:]) if q != direction)
        fraction = columns[key]/total_area
        i = e[direction+1]
        dual_area = math.prod((axes[q][index+1]-axes[q][index-1])/2
                             for q, index in enumerate(e[1:]) if q != direction)
        density.append(-voltage_polarity*fraction/dual_area)
        weights.append(voltage_polarity*fraction*(axes[direction][i+1]-axes[direction][i]))
    return {'scene': scene, 'axes_m': axes, 'design_edges': [list(e) for e in ordered],
            'fixed_pec_edges': [list(e) for e in sorted(fixed)],
            'finite_conductor_edges': [list(e) for e in sorted(finite)],
            'elements': {key: sorted(lookup[e] for e in edges) for key, edges in elements.items()},
            'port': {'axis': direction, 'source_edges': [lookup[e] for e in source],
                     'current_density_a_per_m2': density, 'voltage_weights_m': weights,
                     'orientation_convention':port_convention,
                     'reference_ohm': 50.0},
            'protected_conductor_ids': protected,
            'grid_cells': math.prod(counts), 'conductor_model': 'explicit finite conductivity solids' if finite else 'declared PEC sheets and solids'}


def candidate_mask(lowered, candidate):
    from metaclaw_core.antenna_scene import validate_candidate
    candidate = validate_candidate(lowered['scene'], candidate)
    if set(candidate['conductor_ids']) & set(lowered['protected_conductor_ids']):
        raise ValueError('Candidate overlaps the protected finite port aperture')
    chosen = set()
    for key in candidate['conductor_ids']:
        chosen.update(lowered['elements'][key])
    design = lowered['design_edges']
    edges = [*lowered['fixed_pec_edges'], *lowered.get('finite_conductor_edges', []), *(design[i] for i in chosen)]
    # No galvanic path may bridge either end of a driven source chain.
    port = lowered['scene']['ports'][0]
    axes = lowered['axes_m']
    conductors = {row['id']: row for row in lowered['scene']['conductors']}
    terminals = [[_box_nodes(axes, conductors[key]['bounds_m']) for key in port[field]]
                 for field in ('positive_conductor_ids', 'negative_conductor_ids')]
    if _joined(edges, *terminals, [len(a) for a in axes]):
        raise ValueError('Candidate galvanically shorts the declared port terminals')
    return [i in chosen for i in range(len(design))]
