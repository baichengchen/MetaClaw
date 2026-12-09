"""Shared helpers for the metaclaw-fem NGSolve oracle scripts (W1-10).

Oracle-only code: run with the isolated NGSolve 6.2.2608 interpreter
(C:/MetaClaw/tmp/environments/harp-helix-fem/Scripts/python.exe -I). It is
never imported by the Rust crate or by any runtime.

Mesh exchange format ``metaclaw-fem-mesh/1`` (NPZ, entries stored):
  tet: points.npy (n,3) <f8, tets.npy (m,4) <u4, tet_region.npy (m,) <u4,
       boundary_tris.npy (k,3) <u4, boundary_label.npy (k,) <u4, meta.json
  tri: points.npy (n,2) <f8, tris.npy (m,3) <u4, tri_region.npy (m,) <u4,
       boundary_edges.npy (k,2) <u4, boundary_label.npy (k,) <u4, meta.json
  meta.json: {"schema": "metaclaw-fem-mesh/1", "kind": "tet"|"tri",
              "length_unit": "m", "region_names": [...], "boundary_names": [...]}
Region and boundary indices are 0-based into the name lists. Tetrahedra are
positively oriented (det[p1-p0, p2-p0, p3-p0] > 0); triangles are
counter-clockwise. Boundary triangles keep Netgen's orientation (normal from
the inner domain to the outer one); boundary edges keep the domain on the left.

Netgen conventions (measured on NGSolve 6.2.2608): volume tetrahedra have a
negative determinant, surface element normals point from ``domin`` to
``domout``, 2D triangles are counter-clockwise and 1D boundary segments keep
their domain on the left.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import zipfile
from datetime import datetime, timezone

SCHEMA = 'metaclaw-fem-mesh/1'


def set_thread_env(threads):
    """Set the BLAS/OpenMP thread variables; call before importing ngsolve."""
    value = str(int(threads))
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = value


def pre_parse_threads(argv=None):
    """Read ``--threads`` before the full parser so the env is set before ngsolve loads."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--threads', type=int, default=1)
    args, _ = parser.parse_known_args(argv)
    if args.threads < 1:
        raise SystemExit('--threads must be at least 1')
    set_thread_env(args.threads)
    return args.threads


def import_ngsolve(threads):
    """Import ngsolve after the thread environment is set and fix its thread count."""
    import ngsolve
    ngsolve.SetNumThreads(int(threads))
    return ngsolve


def utc_now():
    """ISO 8601 UTC timestamp with milliseconds."""
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def write_json(path, payload):
    """Write one JSON result file (the only output of a script besides --out meshes)."""
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write('\n')


def parse_assignments(items, what):
    """Parse ``name=value`` pairs into a dict of floats."""
    result = {}
    for item in items or ():
        if '=' not in item:
            raise SystemExit(f'{what} must be name=value, got {item!r}')
        name, value = item.split('=', 1)
        if not name or name in result:
            raise SystemExit(f'{what}: empty or repeated name {name!r}')
        try:
            number = float(value)
        except ValueError:
            raise SystemExit(f'{what}: invalid value for {name!r}: {value!r}') from None
        if not math.isfinite(number) or number <= 0:
            raise SystemExit(f'{what}: {name!r} must be positive and finite')
        result[name] = number
    return result


def complex_json(value):
    """JSON form of a complex number: [re, im]."""
    value = complex(value)
    return [value.real, value.imag]


# ---------------------------------------------------------------- NPZ I/O

def write_mesh_npz(path, *, kind, points, elements, element_region, boundary,
                   boundary_label, region_names, boundary_names):
    """Write a ``metaclaw-fem-mesh/1`` NPZ (stored entries, uint32 indices, float64 points)."""
    import numpy as np

    if kind not in ('tet', 'tri'):
        raise ValueError('kind must be tet or tri')
    dim = 3 if kind == 'tet' else 2
    nv = 4 if kind == 'tet' else 3
    nb = 3 if kind == 'tet' else 2
    points = np.asarray(points, dtype='<f8').reshape(-1, dim)
    elements = np.asarray(elements, dtype='<u4').reshape(-1, nv)
    element_region = np.asarray(element_region, dtype='<u4').reshape(-1)
    boundary = np.asarray(boundary, dtype='<u4').reshape(-1, nb)
    boundary_label = np.asarray(boundary_label, dtype='<u4').reshape(-1)
    if len(element_region) != len(elements) or len(boundary_label) != len(boundary):
        raise ValueError('label arrays do not match element arrays')
    if not np.isfinite(points).all():
        raise ValueError('nonfinite coordinate')
    if elements.size and elements.max() >= len(points) or boundary.size and boundary.max() >= len(points):
        raise ValueError('vertex index out of range')
    if element_region.size and element_region.max() >= len(region_names):
        raise ValueError('region index out of range')
    if boundary_label.size and boundary_label.max() >= len(boundary_names):
        raise ValueError('boundary label out of range')
    meta = dict(schema=SCHEMA, kind=kind, length_unit='m',
                region_names=list(region_names), boundary_names=list(boundary_names))
    names = (('tets', 'tet_region', 'boundary_tris') if kind == 'tet'
             else ('tris', 'tri_region', 'boundary_edges'))
    arrays = dict(points=points, boundary_label=boundary_label)
    arrays.update(zip(names, (elements, element_region, boundary)))
    with open(path, 'wb') as handle:
        np.savez(handle, **{name: np.ascontiguousarray(array) for name, array in arrays.items()})
    with zipfile.ZipFile(path, 'a', compression=zipfile.ZIP_STORED) as archive:
        archive.writestr('meta.json', json.dumps(meta))


def read_mesh_npz(path):
    """Read a ``metaclaw-fem-mesh/1`` NPZ into a dict (kind, points, elements, ...)."""
    import numpy as np

    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        if 'meta.json' not in names:
            raise ValueError('meta.json missing')
        meta = json.loads(archive.read('meta.json').decode('utf-8'))
        if meta.get('schema') != SCHEMA or meta.get('length_unit') != 'm' or meta.get('kind') not in ('tet', 'tri'):
            raise ValueError('unsupported mesh schema, unit or kind: ' + repr(meta))
        kind = meta['kind']
        keys = (('tets', 'tet_region', 'boundary_tris') if kind == 'tet'
                else ('tris', 'tri_region', 'boundary_edges'))

        def load(name):
            if name + '.npy' not in names:
                raise ValueError(name + '.npy missing')
            return np.lib.format.read_array(io.BytesIO(archive.read(name + '.npy')), allow_pickle=False)

        dim = 3 if kind == 'tet' else 2
        mesh = dict(kind=kind,
                    points=np.asarray(load('points'), dtype=np.float64).reshape(-1, dim),
                    elements=np.asarray(load(keys[0]), dtype=np.int64).reshape(-1, dim + 1),
                    element_region=np.asarray(load(keys[1]), dtype=np.int64).reshape(-1),
                    boundary=np.asarray(load(keys[2]), dtype=np.int64).reshape(-1, dim),
                    boundary_label=np.asarray(load('boundary_label'), dtype=np.int64).reshape(-1),
                    region_names=list(meta['region_names']),
                    boundary_names=list(meta['boundary_names']))
    if len(mesh['element_region']) != len(mesh['elements']) or len(mesh['boundary_label']) != len(mesh['boundary']):
        raise ValueError('label arrays do not match element arrays')
    for key, limit in (('elements', len(mesh['points'])), ('boundary', len(mesh['points'])),
                       ('element_region', len(mesh['region_names'])),
                       ('boundary_label', len(mesh['boundary_names']))):
        array = mesh[key]
        if array.size and (array.min() < 0 or array.max() >= limit):
            raise ValueError(key + ' index out of range')
    return mesh


# ------------------------------------------------------- Netgen conversion

def _tet_det(points, tet):
    import numpy as np

    p = points[list(tet)]
    return float(np.linalg.det(np.array([p[1] - p[0], p[2] - p[0], p[3] - p[0]])))


def boundary_roles(data):
    """Split boundary label names into exterior (one adjacent element) and interior ones.

    A label used on both exterior and interior entities is refused.
    """
    simplex = 3 if data['kind'] == 'tet' else 2
    counts = {}
    for element in data['elements']:
        element = [int(v) for v in element]
        for i in range(len(element)):
            key = tuple(sorted(element[:i] + element[i + 1:]))
            if len(key) == simplex:
                counts[key] = counts.get(key, 0) + 1
    exterior, interior = set(), set()
    for entity, label in zip(data['boundary'], data['boundary_label']):
        key = tuple(sorted(int(v) for v in entity))
        count = counts.get(key, 0)
        if count == 1:
            exterior.add(data['boundary_names'][int(label)])
        elif count == 2:
            interior.add(data['boundary_names'][int(label)])
        else:
            raise ValueError('labelled boundary entity is not a mesh face/edge: ' + repr(key))
    if exterior & interior:
        raise ValueError('labels used on exterior and interior faces: ' + repr(sorted(exterior & interior)))
    return sorted(exterior), sorted(interior)


def ngsolve_mesh_from_npz(path):
    """Build a Netgen mesh from a metaclaw-fem-mesh/1 NPZ and return ``ngsolve.Mesh``.

    One material per region (1-based index), one FaceDescriptor per distinct
    (boundary label, domin, domout) triple, boundary triangles oriented with
    normals from domin to domout. 2D: Element2D per region, Element1D per
    labelled edge. Materials and boundary names are verified after building.
    """
    return ngsolve_mesh_from_arrays(read_mesh_npz(path))


def ngsolve_mesh_from_arrays(data):
    """Same as :func:`ngsolve_mesh_from_npz` for an in-memory mesh dict (as read_mesh_npz returns)."""
    import ngsolve
    import numpy as np
    from netgen.meshing import Element1D, Element2D, Element3D, FaceDescriptor, MeshPoint
    from netgen.meshing import Mesh as NetgenMesh
    from netgen.meshing import Pnt

    points = data['points']
    regions = data['region_names']
    bnames = data['boundary_names']
    if data['kind'] == 'tet':
        ngm = NetgenMesh(dim=3)
        pids = [ngm.Add(MeshPoint(Pnt(*map(float, p)))) for p in points]
        # Face -> adjacent tets (region and centroid).
        adjacent = {}
        for t, (tet, region) in enumerate(zip(data['elements'], data['element_region'])):
            for face in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)):
                key = tuple(sorted(int(tet[i]) for i in face))
                adjacent.setdefault(key, []).append(t)
        descriptors = {}
        surface = []
        for tri, label in zip(data['boundary'], data['boundary_label']):
            key = tuple(sorted(int(v) for v in tri))
            tets = adjacent.get(key, [])
            if len(tets) not in (1, 2):
                raise ValueError('boundary triangle is not a mesh face: ' + repr(key))
            sides = []
            for t in tets:
                centroid = points[data['elements'][t]].mean(axis=0)
                sides.append((int(data['element_region'][t]) + 1, centroid))
            p = points[list(tri)]
            normal = np.cross(p[1] - p[0], p[2] - p[0])
            # domin is the first adjacent tet's region; the normal must point away from it.
            domin, first_centroid = sides[0]
            domout = sides[1][0] if len(sides) == 2 else 0
            if np.dot(normal, first_centroid - p.mean(axis=0)) < 0:
                oriented = [int(v) for v in tri]
            else:
                oriented = [int(tri[0]), int(tri[2]), int(tri[1])]
            triple = (int(label), domin, domout)
            if triple not in descriptors:
                descriptors[triple] = len(descriptors) + 1
            surface.append((descriptors[triple], oriented))
        for (label, domin, domout), index in sorted(descriptors.items(), key=lambda item: item[1]):
            ngm.Add(FaceDescriptor(surfnr=index, domin=domin, domout=domout, bc=index))
            ngm.SetBCName(index - 1, bnames[label])
        for index, name in enumerate(regions):
            ngm.SetMaterial(index + 1, name)
        for index, tri in surface:
            ngm.Add(Element2D(index, [pids[v] for v in tri]))
        for tet, region in zip(data['elements'], data['element_region']):
            tet = [int(v) for v in tet]
            if _tet_det(points, tet) > 0:  # Netgen volume elements are negatively oriented.
                tet = [tet[1], tet[0], tet[2], tet[3]]
            ngm.Add(Element3D(int(region) + 1, [pids[v] for v in tet]))
    else:
        ngm = NetgenMesh(dim=2)
        pids = [ngm.Add(MeshPoint(Pnt(float(p[0]), float(p[1]), 0.0))) for p in points]
        for index, name in enumerate(regions):
            ngm.SetMaterial(index + 1, name)
        edge_owner = {}
        for tri, region in zip(data['elements'], data['element_region']):
            tri = [int(v) for v in tri]
            p = points[tri]
            if np.cross(p[1] - p[0], p[2] - p[0]) < 0:
                tri = [tri[0], tri[2], tri[1]]
            for i in range(3):
                edge_owner.setdefault(tuple(sorted((tri[i], tri[(i + 1) % 3]))), []).append((tri[i], tri[(i + 1) % 3]))
            ngm.Add(Element2D(int(region) + 1, [pids[v] for v in tri]))
        for index, name in enumerate(bnames):
            ngm.SetBCName(index, name)
        for edge, label in zip(data['boundary'], data['boundary_label']):
            key = tuple(sorted(int(v) for v in edge))
            owners = edge_owner.get(key)
            if not owners:
                raise ValueError('boundary edge is not a mesh edge: ' + repr(key))
            v0, v1 = owners[0]  # domain on the left, as Netgen's geom2d writes it
            ngm.Add(Element1D([pids[v0], pids[v1]], index=int(label) + 1))
    mesh = ngsolve.Mesh(ngm)
    got_regions = list(mesh.GetMaterials())
    if got_regions != regions:
        raise ValueError(f'material round trip failed: {got_regions} != {regions}')
    used = sorted({bnames[int(i)] for i in data['boundary_label']})
    got_boundaries = sorted(set(mesh.GetBoundaries()) - {''})
    if got_boundaries != used:
        raise ValueError(f'boundary name round trip failed: {got_boundaries} != {used}')
    return mesh


def npz_from_ngsolve_mesh(mesh, path):
    """Export a Netgen-generated ``ngsolve.Mesh`` (or netgen mesh) to metaclaw-fem-mesh/1.

    Vertices, volume elements with their material index and boundary elements
    with their bc names. Tetrahedra are re-oriented positively; triangles of a
    2D mesh counter-clockwise. Unnamed boundary elements are refused.
    """
    import ngsolve
    import numpy as np
    ngm = mesh.ngmesh if isinstance(mesh, ngsolve.Mesh) else mesh
    dim = ngm.dim
    points = np.array([p.p[:dim] for p in ngm.Points()], dtype=np.float64)
    if dim == 3:
        domain_names = [ngm.GetMaterial(i + 1) for i in range(ngm.GetNDomains())]
        regions = list(dict.fromkeys(domain_names))  # Netgen domains sharing a name become one region
        elements, element_region = [], []
        for el in ngm.Elements3D():
            v = [p.nr - 1 for p in el.vertices]
            if len(v) != 4:
                raise ValueError('only linear tetrahedra are exported')
            if _tet_det(points, v) < 0:
                v = [v[1], v[0], v[2], v[3]]
            elements.append(v)
            element_region.append(regions.index(domain_names[el.index - 1]))
        boundary, labels, bnames = [], [], []
        for el in ngm.Elements2D():
            v = [p.nr - 1 for p in el.vertices]
            if len(v) != 3:
                raise ValueError('only linear boundary triangles are exported')
            name = ngm.FaceDescriptor(el.index).bcname
            if not name:
                raise ValueError('unnamed boundary face in Netgen mesh')
            if name not in bnames:
                bnames.append(name)
            boundary.append(v)
            labels.append(bnames.index(name))
        kind = 'tet'
    else:
        domain_names = [ngm.GetMaterial(i + 1) for i in range(max(el.index for el in ngm.Elements2D()))]
        regions = list(dict.fromkeys(domain_names))
        elements, element_region = [], []
        for el in ngm.Elements2D():
            v = [p.nr - 1 for p in el.vertices]
            if len(v) != 3:
                raise ValueError('only linear triangles are exported')
            p = points[v]
            if np.cross(p[1] - p[0], p[2] - p[0]) < 0:
                v = [v[0], v[2], v[1]]
            elements.append(v)
            element_region.append(regions.index(domain_names[el.index - 1]))
        boundary, labels, bnames = [], [], []
        for el in ngm.Elements1D():
            v = [p.nr - 1 for p in el.vertices]
            name = ngm.GetBCName(el.index - 1)
            if not name:
                raise ValueError('unnamed boundary edge in Netgen mesh')
            if name not in bnames:
                bnames.append(name)
            boundary.append(v)
            labels.append(bnames.index(name))
        kind = 'tri'
    write_mesh_npz(path, kind=kind, points=points, elements=elements, element_region=element_region,
                   boundary=np.asarray(boundary, dtype=np.int64).reshape(-1, dim),
                   boundary_label=labels, region_names=regions, boundary_names=bnames)
    return dict(kind=kind, points=len(points), elements=len(elements), boundary=len(boundary),
                region_names=regions, boundary_names=bnames)


def base_record(script, ngsolve_module, threads, started, inputs):
    """Common JSON keys for every oracle output."""
    return dict(script=script, ngsolve_version=ngsolve_module.__version__, threads=int(threads),
                started_utc=started, finished_utc=None, inputs=inputs)
