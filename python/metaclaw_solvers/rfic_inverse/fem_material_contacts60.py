"""Explicit constitutive-material variant of finite floating sheet contacts.

This additive source constructor preserves the original volume operators. Each
cell's object and isotropic coefficients are bound to a supplied material
catalog; rectangular sheets may cross conforming dielectric interfaces. It is
not semiconductor calibration, native current validation, or mesh admission.
The existing exact-vacuum and exclusive-contact entrypoints are unchanged.
"""
from copy import deepcopy
from dataclasses import replace
import math

import numpy as np

from .fem_contacts60 import ContactSystem, _triangles
from .fem_maxwell60 import sheet_port_load
from .fem_prepared_fields60 import _bytes
from .fem_shared_contacts60 import (
    VACUUM_EPSILON_F_M, VACUUM_MU_H_M, _corners_header,
    _graph_rank, _inside, _rectangle,
)


def _catalog_header(catalog):
    if type(catalog) is not dict or not 1 <= len(catalog) <= 2048:
        raise ValueError('Explicit bounded object/material catalog required')
    for identity, row in catalog.items():
        if (type(identity) is not str or not 1 <= len(identity) <= 256 or type(row) is not dict
                or set(row) != {'role', 'epsilon_F_m', 'mu_H_m', 'sigma_S_m'}
                or type(row['role']) is not str
                or row['role'] not in ('vacuum', 'dielectric', 'semiconductor', 'conductor')):
            raise ValueError('Exact object role and complete material coefficients required')
        for name in ('epsilon_F_m', 'mu_H_m', 'sigma_S_m'):
            value = row[name]
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError('Finite real scalar material coefficients required')
            if value < 0 or name != 'sigma_S_m' and value == 0:
                raise ValueError('Positive epsilon/mu and nonnegative conductivity required')
        if row['role'] == 'conductor' and row['sigma_S_m'] <= 0:
            raise ValueError('Finite conducting contact object required')
        if (identity == 'VACUUM' or row['role'] == 'vacuum') and (
                row['role'] != 'vacuum' or row['epsilon_F_m'] != VACUUM_EPSILON_F_M
                or row['mu_H_m'] != VACUUM_MU_H_M or row['sigma_S_m'] != 0):
            raise ValueError('Vacuum identity requires exact physical coefficients')
    return sum(len(identity.encode('utf8'))+len(row['role'])+1024 for identity, row in catalog.items())


def _catalog(mesh, objects, catalog, checkpoint):
    """Linear bounded-chunk binding without sorting/copying wide cell strings."""
    for name in ('epsilon_F_m', 'mu_H_m', 'sigma_S_m'):
        values = getattr(mesh, name)
        if (not isinstance(values, np.ndarray) or values.dtype != np.dtype('float64')
                or values.shape != objects.shape):
            raise ValueError('Stored binary64 original constitutive arrays required')
    identities = list(catalog)
    index = {identity: position for position, identity in enumerate(identities)}
    codes = np.empty(len(objects), dtype=np.int32)
    seen = np.zeros(len(catalog), dtype=bool)
    for start in range(0, len(objects), 8192):
        if checkpoint:
            checkpoint()
        stop = min(start+8192, len(objects))
        for cell in range(start, stop):
            value = index.get(str(objects[cell]))
            if value is None:
                raise ValueError('Original cell object has no catalog entry')
            codes[cell] = value
            seen[value] = True
    if not np.all(seen):
        raise ValueError('Catalog contains unused cell objects')
    for name in ('epsilon_F_m', 'mu_H_m', 'sigma_S_m'):
        coefficients = np.array([catalog[identity][name] for identity in identities], dtype=np.float64)
        values = getattr(mesh, name)
        for start in range(0, len(objects), 8192):
            if checkpoint:
                checkpoint()
            stop = min(start+8192, len(objects))
            if not np.array_equal(values[start:stop], coefficients[codes[start:stop]]):
                raise ValueError('Original per-cell material differs from declared catalog')


def apply_material_contacts(mesh, *, contacts, contact_faces, cell_object_ids,
                            sources, source_faces, material_catalog,
                            memory_budget_bytes, checkpoint=None):
    """Construct all signed sheet columns with exact piecewise material binding.

    Catalog roles specify geometric ownership, not physical qualification.
    Source triangles must be internal mesh faces with two non-contact-conductor
    owners. Each finite PEC cap separates its named conductor from an explicitly
    declared background cell. Repeated reference patches are constrained once.
    """
    if (not isinstance(contacts, (list, tuple)) or not 2 <= len(contacts) <= 32
            or not isinstance(sources, (list, tuple)) or not 1 <= len(sources) <= 16
            or any(type(row) is not dict for row in (*contacts, *sources))):
        raise ValueError('Bounded explicit contact/source rosters required')
    cids = [row.get('id') for row in contacts]
    sids = [row.get('id') for row in sources]
    if (any(type(item) is not str or not 1 <= len(item) <= 256 for item in cids+sids)
            or len(set(cids)) != len(cids) or len(set(sids)) != len(sids)
            or type(contact_faces) is not dict or set(contact_faces) != set(cids)
            or type(source_faces) is not dict or set(source_faces) != set(sids)):
        raise ValueError('Exact distinct source/contact identity rosters required')
    for row in contacts:
        if (set(row) != {'id', 'object_id', 'corners_m', 'condition', 'potential', 'grounded', 'voltage_fixed'}
                or row['condition'] != 'tangential_E_zero'
                or row['potential'] != 'independent_floating_unknown'
                or row['grounded'] is not False or row['voltage_fixed'] is not False
                or type(row['object_id']) is not str or not 1 <= len(row['object_id']) <= 256):
            raise ValueError('Independent floating finite cap contract required')
        _corners_header(row['corners_m'])
    used = set()
    for row in sources:
        if set(row) != {'id', 'corners_m', 'negative_contact', 'positive_contact'}:
            raise ValueError('Exact signed source rectangle contract required')
        a, b = row['negative_contact'], row['positive_contact']
        if type(a) is not str or type(b) is not str or a == b or a not in cids or b not in cids:
            raise ValueError('Distinct finite source endpoint patches required')
        used.update((a, b))
        _corners_header(row['corners_m'])
    if used != set(cids):
        raise ValueError('Every admitted patch must bind a source')
    if not 1 <= len(mesh.tetrahedra) <= 300000 or not 1 <= len(mesh.edges) <= 500000:
        raise ValueError('Bounded conforming original mesh required')
    faces = tuple(contact_faces.values())+tuple(source_faces.values())
    if any(not isinstance(row, np.ndarray) or row.dtype not in (np.dtype('int32'), np.dtype('int64'))
           or row.ndim != 2 or row.shape[1] != 3 or not 1 <= len(row) <= 8192 for row in faces):
        raise ValueError('Bounded original signed-integer face arrays required')
    objects = cell_object_ids
    if (not isinstance(objects, np.ndarray) or objects.dtype.kind != 'U' or objects.dtype.itemsize > 256*4
            or objects.shape != (len(mesh.tetrahedra),)):
        raise ValueError('Complete bounded Unicode cell/object mapping required')
    catalog_bytes = _catalog_header(material_catalog)
    names = ('operator', 'electric_mass', 'conduction_mass', 'curl_matrix')
    estimate = (_bytes(mesh)+_bytes(faces)+objects.nbytes+128*2**20
                + 4*len(objects)+4*catalog_bytes+4*2**20
                + len(mesh.edges)*1024+sum(len(row) for row in faces)*1024
                + sum(getattr(mesh, name).nnz for name in names)*48
                + len(mesh.free_edges)*len(sources)*16*3)
    if type(memory_budget_bytes) is not int or memory_budget_bytes < estimate:
        raise MemoryError('Aggregate material contact construction exceeds byte admission')
    if checkpoint:
        checkpoint()
    _catalog(mesh, objects, material_catalog, checkpoint)
    frames = {row['id']: _rectangle(row['corners_m']) for row in contacts}
    source_frames = {row['id']: _rectangle(row['corners_m']) for row in sources}
    free = set(int(edge) for edge in mesh.free_edges)
    existing = set(range(len(mesh.edges)))-free
    occupied = set(int(node) for node in mesh.edges[sorted(existing)].ravel())
    edge_index = {tuple(int(node) for node in pair): index for index, pair in enumerate(mesh.edges)}
    constrained = set()
    cap_edges = {}
    node_cap = {}
    for cap in contacts:
        if checkpoint:
            checkpoint()
        if cap['object_id'] not in material_catalog or material_catalog[cap['object_id']]['role'] != 'conductor':
            raise ValueError('Cap must name an admitted finite conductor object')
        triangles = _triangles(mesh, contact_faces[cap['id']], cap['corners_m'], cap['id'])
        nodes = set(int(node) for node in triangles.ravel())
        if nodes & occupied:
            raise ValueError('Distinct floating caps must not touch each other or existing PEC')
        occupied.update(nodes)
        node_cap.update({node: cap['id'] for node in nodes})
        edges = set()
        for triangle in triangles:
            owners = mesh.face_owners[tuple(sorted(int(node) for node in triangle))]
            labels = [objects[index] for index in owners]
            if (len(owners) != 2 or labels.count(cap['object_id']) != 1
                    or sum(material_catalog[label]['role'] == 'conductor' for label in labels) != 1):
                raise ValueError('Cap must separate its exact conductor from declared background')
            for i, j in ((0, 1), (0, 2), (1, 2)):
                edges.add(edge_index[tuple(sorted((int(triangle[i]), int(triangle[j]))))])
        if not edges <= free:
            raise ValueError('Cap overlaps an existing constraint')
        cap_edges[cap['id']] = np.array(sorted(edges), dtype=np.int64)
        constrained.update(edges)
    keep = np.array([index for index, edge in enumerate(mesh.free_edges) if int(edge) not in constrained], dtype=np.int64)
    if not len(keep):
        raise ValueError('Contacts removed every electric degree of freedom')
    new_free = mesh.free_edges[keep].copy()
    new_free.flags.writeable = False
    restricted = replace(mesh, free_edges=new_free,
        **{name: getattr(mesh, name)[keep][:, keep].tocsr() for name in names})
    incidence = np.zeros((len(cids), len(sources)), dtype=np.int64)
    index = {identity: offset for offset, identity in enumerate(cids)}
    columns = []
    ownership = []
    for column, source in enumerate(sources):
        if checkpoint:
            checkpoint()
        negative, positive = source['negative_contact'], source['positive_contact']
        corners, _, direction, _, length = source_frames[source['id']]
        if not _inside(corners[:2], frames[negative]) or not _inside(corners[[3, 2]], frames[positive]):
            raise ValueError('Signed source endpoints leave the named finite patches')
        triangles = source_faces[source['id']]
        load = sheet_port_load(restricted, face_nodes=triangles, corners_m=corners)
        pair_counts = {}
        for triangle in triangles:
            owners = mesh.face_owners[tuple(sorted(int(node) for node in triangle))]
            if len(owners) != 2 or any(material_catalog[objects[o]]['role'] == 'conductor' for o in owners):
                raise ValueError('Source must be an internal sheet in declared background materials')
            pair = tuple(sorted(str(objects[o]) for o in owners))
            pair_counts[pair] = pair_counts.get(pair, 0)+1
        for node in np.unique(triangles):
            position = float((mesh.nodes_m[node]-corners[0])@direction/length)
            expected = negative if abs(position) <= 1e-12 else positive if abs(position-1) <= 1e-12 else None
            if node_cap.get(int(node)) != expected:
                raise ValueError('Source intersects an unintended or missing patch')
        incidence[index[negative], column] = -1
        incidence[index[positive], column] = 1
        columns.append(load)
        ownership.append(dict(source_id=source['id'], adjacent_object_pairs=[
            dict(objects=list(pair), triangle_count=count) for pair, count in sorted(pair_counts.items())]))
    rank, components = _graph_rank(cids, sources)
    metadata = dict(schema='metahz.finite-material-contact-source/1',
        contact_order=cids, source_order=sids, incidence=incidence.tolist(),
        graph_incidence_rank=rank, graph_components=components,
        material_catalog=deepcopy(material_catalog), source_face_ownership=ownership,
        original_volume_coefficients_and_operators_preserved=True,
        shared_patches_restricted_once=True, scalar_voltage_or_ground_inserted=False,
        estimated_aggregate_bytes=estimate, discrete_load_rank_verified=False,
        native_current_rank_verified=False, bounded_continuum_lifting_verified=False,
        semiconductor_reference_calibrated=False, physical_qualification=False,
        native_execution=False)
    return ContactSystem(restricted, cap_edges, tuple(deepcopy(contacts)), metadata), np.column_stack(columns)
