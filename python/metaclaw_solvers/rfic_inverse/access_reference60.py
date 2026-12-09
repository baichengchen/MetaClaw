"""Exact retained IHP access-reference description, with no solver admission.

The Academy's four finite port prisms and removed compact instance are source
facts. Their equivalence to a sheet or finite-volume FE load is not assumed.
Independent BN ownership is explicitly unresolved by clamped two-port data.
"""
from __future__ import annotations

import ast
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

SCHEMA = 'metahz.rfic60-ihp-access-reference/1'
MAX_MEMORY = 2 * 2**30
INPUT_NAMES = ('full_gds', 'passive_gds', 'stack_xml', 'simulation_py',
               'port_setup_py', 'compact_lib', 'pcell_py', 'academy_readme')
MARKERS_NM = {
    201: (-72460, -44175, -71960, -41175),
    202: (-12440, -44080, -11940, -41080),
    203: (-48335, -51925, -44935, -33330),
    204: (-39930, -51875, -36065, -33375),
}
FULL_MARKERS_NM = dict(MARKERS_NM)
FULL_MARKERS_NM.update({201: (-72460,-44175,-71540,-41175),
                        202: (-12860,-44080,-11940,-41080)})
PORTS = (
    dict(portnumber=1, voltage=1, port_Z0=50, source_layernum=201,
         from_layername='Metal3', to_layername='TopMetal2', direction='z'),
    dict(portnumber=2, voltage=1, port_Z0=50, source_layernum=202,
         from_layername='Metal3', to_layername='TopMetal2', direction='z'),
    dict(portnumber=3, voltage=1, port_Z0=50, source_layernum=203,
         target_layername='Metal2', direction='-x'),
    dict(portnumber=4, voltage=1, port_Z0=50, source_layernum=204,
         target_layername='Metal2', direction='x'),
)


def _checkpoint(checkpoint):
    if checkpoint is not None:
        checkpoint()


def _number(text, label):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(label + ' must be finite')
    return value


def _ring_nm(points):
    if not 3 <= len(points) <= 2048:
        raise ValueError('Bounded complete source ring required')
    values = []
    for point in points:
        if len(point) != 2:
            raise ValueError('Two source coordinates required')
        pair = []
        for x in point:
            x = _number(x, 'GDS coordinate') * 1000
            n = round(x)
            if abs(x - n) > 1e-6:
                raise ValueError('Original one-nanometre source grid required')
            pair.append(n)
        values.append(tuple(pair))
    if values[0] == values[-1]:
        values.pop()
    if len(values) < 3:
        raise ValueError('Degenerate source polygon')
    return min(tuple(p[k:] + p[:k]) for p in (values, values[::-1]) for k in range(len(p)))


def _key(polygon):
    return int(polygon.layer), int(polygon.datatype), _ring_nm(polygon.points)


def _count_cell(cell, active=(), depth=0):
    if depth > 12 or cell.name in active or cell.paths:
        raise ValueError('Only bounded acyclic original boundary geometry admitted')
    total = len(cell.polygons)
    for ref in cell.references:
        repeat = int(ref.repetition.size) if ref.repetition.size else 1
        if repeat < 1 or repeat > 4096 or not hasattr(ref.cell, 'polygons'):
            raise ValueError('Bounded resolved source reference required')
        total += repeat * _count_cell(ref.cell, active + (cell.name,), depth + 1)
        if total > 4096:
            raise ValueError('Original access polygon admission exceeded')
    if total > 4096:
        raise ValueError('Original access polygon admission exceeded')
    return total


def _count_vertices(cell):
    # Called only after the complete acyclic/depth/reference count check.
    count=sum(len(p.points) for p in cell.polygons)
    for ref in cell.references:
        repeat=int(ref.repetition.size) if ref.repetition.size else 1
        count+=repeat*_count_vertices(ref.cell)
        if count>65536:
            raise ValueError('Expanded source vertices exceed parser workspace admission')
    if count>65536:
        raise ValueError('Expanded source vertices exceed parser workspace admission')
    return count


def _load_gds(path, gdstk, checkpoint):
    lib = gdstk.read_gds(path)
    if lib.unit != 1e-6 or lib.precision != 1e-9 or len(lib.cells) > 128:
        raise ValueError('Original GDS units/grid and bounded hierarchy required')
    tops = [c for c in lib.top_level() if c.name != '$$$CONTEXT_INFO$$$']
    if len(tops) != 1 or tops[0].name != '50_ghz_mpa_core':
        raise ValueError('Exact Academy source top required')
    top = tops[0]
    expected = _count_cell(top)
    _count_vertices(top)
    _checkpoint(checkpoint)
    polygons = top.get_polygons()
    if len(polygons) != expected:
        raise ValueError('Hierarchy expansion count differs')
    return top, polygons


def _removal(full, passive, removed):
    """Exact polygon multiplicities, including layers and winding-neutral rings."""
    a, b, c = map(Counter, (full, passive, removed))
    if b - a or a - b != c or not c:
        raise ValueError('Passive geometry must remove exactly the compact instance')


def _markers(keys, expected):
    markers = {}
    for layer, datatype, ring in keys:
        if layer not in expected:
            continue
        if layer in markers or datatype != 0 or len(ring) != 4:
            raise ValueError('One exact rectangle per original source marker required')
        bounds = (*map(min, zip(*ring)), *map(max, zip(*ring)))
        x0,y0,x1,y1=expected[layer]
        if bounds != expected[layer] or set(ring) != {(x0,y0),(x0,y1),(x1,y0),(x1,y1)}:
            raise ValueError('Original marker plane/extent changed')
        markers[layer]=ring
    if set(markers) != set(expected):
        raise ValueError('Complete source-marker roster required')
    return markers


def _inside(ring, x, y):
    inside = False
    for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
        cross = (x-ax)*(by-ay) - (y-ay)*(bx-ax)
        if cross == 0 and min(ax,bx) <= x <= max(ax,bx) and min(ay,by) <= y <= max(ay,by):
            return True
        if (ay > y) != (by > y) and x < Fraction(bx-ax, by-ay)*(y-ay)+ax:
            inside = not inside
    return inside


def _line_contacts(keys, layer, x, y0, y1):
    """Exact original-grid line coverage, with all contributing primitive IDs."""
    pieces = []
    for index, (number, dtype, ring) in enumerate(keys):
        if (number, dtype) != (layer, 0) or not min(v[0] for v in ring) <= x <= max(v[0] for v in ring):
            continue
        cuts = {Fraction(y0), Fraction(y1)}
        for (ax, ay), (bx, by) in zip(ring, ring[1:]+ring[:1]):
            if ax == bx == x:
                cuts.update((max(Fraction(y0), min(Fraction(y1), ay)),
                             max(Fraction(y0), min(Fraction(y1), by))))
            elif ax != bx and min(ax,bx) <= x <= max(ax,bx):
                v = Fraction(ay) + Fraction(x-ax, bx-ax)*(by-ay)
                if y0 < v < y1:
                    cuts.add(v)
        cuts = sorted(cuts)
        for a, b in zip(cuts, cuts[1:]):
            if a < b and _inside(ring, Fraction(x), (a+b)/2):
                pieces.append((a,b,index))
    cuts = sorted({Fraction(y0), Fraction(y1)} | {v for a,b,_ in pieces for v in (a,b)})
    coverage = Fraction(0)
    for a,b in zip(cuts,cuts[1:]):
        if any(lo <= (a+b)/2 <= hi for lo,hi,_ in pieces):
            coverage += b-a
    return dict(covered_length_um=float(coverage/1000), requested_length_um=(y1-y0)/1000,
                complete=coverage == y1-y0, primitive_indices=sorted({i for _,_,i in pieces}),
                covered_length_nm_fraction=[coverage.numerator, coverage.denominator],
                positive_area_claim=False)


def _area_contacts(keys, layer, bounds):
    """Exact rectangular patch / polygon-union area by rational vertical strips."""
    x0,y0,x1,y1 = bounds
    eligible = [(i,r) for i,(l,d,r) in enumerate(keys) if (l,d)==(layer,0) and
                max(p[0] for p in r)>x0 and min(p[0] for p in r)<x1 and
                max(p[1] for p in r)>y0 and min(p[1] for p in r)<y1]
    edges = [(a,b) for _,r in eligible for a,b in zip(r,r[1:]+r[:1])]
    # Include rectangle boundaries: crossing a horizontal clipping boundary
    # also changes the piecewise-affine union length.
    rect = ((x0,y0),(x1,y0),(x1,y1),(x0,y1))
    edges += list(zip(rect,rect[1:]+rect[:1]))
    if len(edges)>256:
        raise ValueError('Bounded exact contact-face union exceeded')
    cuts = {Fraction(x0),Fraction(x1)}
    cuts.update(Fraction(x) for a,b in edges for x,_ in (a,b) if x0<x<x1)
    def cross(a,b):return a[0]*b[1]-a[1]*b[0]
    for j,(a,b) in enumerate(edges):
        u=(b[0]-a[0],b[1]-a[1])
        for c,d in edges[j+1:]:
            v=(d[0]-c[0],d[1]-c[1]);den=cross(u,v)
            if not den:continue
            w=(c[0]-a[0],c[1]-a[1]);t=Fraction(cross(w,v),den);s=Fraction(cross(w,u),den)
            if 0<=t<=1 and 0<=s<=1:
                x=a[0]+t*u[0]
                if x0<x<x1:cuts.add(x)
    cuts=sorted(cuts);area=Fraction(0);owners=set()
    for a,b in zip(cuts,cuts[1:]):
        row=_line_contacts(keys,layer,(a+b)/2,y0,y1)
        area+=(b-a)*Fraction(*row['covered_length_nm_fraction'])
        owners.update(row['primitive_indices'])
    return dict(area_um2=float(area/10**6),requested_area_um2=(x1-x0)*(y1-y0)/10**6,
                area_nm2_fraction=[area.numerator,area.denominator],
                complete=area==(x1-x0)*(y1-y0),primitive_indices=sorted(owners))


def _stack(text):
    root = ET.fromstring(text)
    if root.tag != 'Stackup' or root.attrib.get('schemaVersion') != '2.0':
        raise ValueError('Original declared stack schema required')
    if root.find('./ELayers') is None or root.find('./ELayers').attrib.get('LengthUnit') != 'um':
        raise ValueError('Explicit original micrometre stack units required')
    mats = {}
    for row in root.findall('./Materials/Material'):
        name = row.attrib['Name']
        if name in mats:
            raise ValueError('Duplicate material')
        mats[name] = {k: _number(row.attrib[k], k) for k in
                      ('Permittivity', 'DielectricLossTangent', 'Conductivity')}
        if mats[name]['Permittivity'] <= 0 or min(mats[name]['DielectricLossTangent'], mats[name]['Conductivity']) < 0:
            raise ValueError('Physical original material required')
    layers = {}
    for row in root.findall('./ELayers/Layers/Layer'):
        v = dict(row.attrib); name = v['Name']
        if name in layers or v['Material'] not in mats:
            raise ValueError('Unique declared layer/material required')
        v['Zmin'] = _number(v['Zmin'], 'zmin'); v['Zmax'] = _number(v['Zmax'], 'zmax')
        v['Layer'] = int(v['Layer'])
        if v['Zmax'] <= v['Zmin']:
            raise ValueError('Positive original layer thickness required')
        layers[name] = v
    for name, z in {'Metal2': (2., 2.49), 'Metal3': (3.03, 3.52), 'TopMetal2': (11.2303, 14.2303)}.items():
        if name not in layers or (layers[name]['Zmin'], layers[name]['Zmax']) != z:
            raise ValueError('Actual source port elevations changed')
    dielectrics = []
    for row in root.findall('./ELayers/Dielectrics/Dielectric'):
        if row.attrib['Material'] not in mats:
            raise ValueError('Declared dielectric material required')
        dielectrics.append(dict(name=row.attrib['Name'], material=row.attrib['Material'],
                                thickness_um=_number(row.attrib['Thickness'], 'thickness')))
    if any(r['thickness_um'] <= 0 for r in dielectrics):
        raise ValueError('Positive dielectric thickness required')
    return dict(materials=mats, layers=layers, dielectrics=dielectrics,
                native_z_offset_um=_number(root.find('./ELayers/Layers/Substrate').attrib['Offset'], 'offset'))


def _script(text):
    tree = ast.parse(text)
    ports, settings = [], {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
            isinstance(node.func.value, ast.Name) and node.func.value.id == 'simulation_setup' and
                node.func.attr == 'simulation_port'):
            if node.args or any(k.arg is None for k in node.keywords):
                raise ValueError('Explicit keyword source port declaration required')
            port={k.arg: ast.literal_eval(k.value) for k in node.keywords}
            if len(port)!=len(node.keywords) or any(type(port.get(k)) is not int for k in ('portnumber','source_layernum')):
                raise ValueError('Unique exact integer source identifiers required')
            if any(type(port.get(k)) not in (int,float) or not math.isfinite(port[k]) for k in ('voltage','port_Z0')):
                raise ValueError('Finite real source/reference values required')
            ports.append(port)
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and
                        target.value.id == 'settings' and isinstance(target.slice, ast.Constant)):
                    key = target.slice.value
                    if key in ('margin', 'Boundaries', 'purpose', 'preprocess_gds', 'merge_polygon_size', 'unit'):
                        if key in settings:
                            raise ValueError('Duplicate source setting')
                        settings[key] = ast.literal_eval(node.value)
    if ports != list(PORTS):
        raise ValueError('Exact four ordered original source port definitions required')
    expected = dict(margin=20, Boundaries=['PEC'] * 5 + ['MUR'], purpose=[0],
                    preprocess_gds=False, merge_polygon_size=.5, unit=1e-6)
    if settings != expected:
        raise ValueError('Recorded original source boundaries/settings changed')
    return settings


def _bn_ownership(model, pcell):
    matches = list(re.finditer(r'(?im)^\.subckt\s+npn13G2\s+c\s+b\s+e\s+bn\s*$', model))
    if len(matches)!=1:
        raise ValueError('Unchanged four-terminal npn13G2 definition required')
    match=matches[0]
    block = re.split(r'(?im)^\.ends\b', model[match.end():], maxsplit=1)[0]
    r = re.search(r"(?im)^Rsub\s+s1\s+bn\s+R\s*=\s*'([^']+)'\s*$", block)
    c = re.search(r"(?im)^Csub\s+s1\s+bn\s+C\s*=\s*'([^']+)'\s*$", block)
    q = re.search(r'(?im)^Qnpn13G2\s+c\s+b\s+e\s+s1\s+t\s+npn13G2_NX_vbic\b[^\n]*', block)
    if any(len(re.findall(r'(?im)^'+name+r'\s',block))!=1 for name in ('Rsub','Csub','Qnpn13G2')):
        raise ValueError('One exact native substrate element/device statement required')
    if not r or not c or not q or r[1] != '300+100*Nx' or c[1] != '2.30E-14-(1.50E-15*Nx)':
        raise ValueError('Exact unchanged native substrate elements required')
    pin_calls = [n for n in ast.walk(ast.parse(pcell)) if isinstance(n, ast.Call) and
                 isinstance(n.func, ast.Name) and n.func.id == 'MkPin']
    pin_names = {n.args[1].value for n in pin_calls if len(n.args) > 1 and isinstance(n.args[1], ast.Constant)}
    if pin_names != {'C', 'B', 'E'} or "specs('bn', 'sub!'" not in pcell:
        raise ValueError('Exact retained C/B/E geometric pins and electrical bulk convention required')
    return dict(native_terminals=['C', 'B', 'E', 'BN'], internal_substrate_node='s1',
        elements=[dict(name='Rsub', nodes=['s1', 'bn'], expression=r[1], topology='parallel'),
                  dict(name='Csub', nodes=['s1', 'bn'], expression=c[1], topology='parallel')],
        intrinsic_device_statement=q[0], model_owned='Complete unchanged c/b/e/s1 VBIC, access, junction and thermal response',
        Nx8=dict(Rsub_ohm=1100., Csub_F=11e-15), Nx10=dict(Rsub_ohm=1300., Csub_F=8e-15),
        geometric_pin_names=['C', 'B', 'E'], electrical_default_bulk='sub!',
        BN_physical_reference=None, independent_BN_measured=False,
        possible_overlap='Exterior silicon spreading/contact admittance between an artificial BN electrode and a tap may include a portion already represented by empirical Rsub/Csub; the source does not identify that portion.',
        qualification_condition='Require an independent terminal-plane/extraction ownership definition or independently driven substrate transfer data at known contact geometry; otherwise only a declared engineering-family uncertainty study is possible. Clamped BN=E two-port agreement is insufficient.',
        prohibited='Do not subtract, fit, rescale or delete compact Rsub/Csub or add an ideal BN-to-E short.')


def compile_access_reference(inputs, *, memory_budget_bytes, checkpoint=None):
    """Read explicit retained originals; return a static, unqualified descriptor.

    ``inputs`` maps every INPUT_NAMES key to its retained path. No script is
    executed, no GDS simplification/merging is performed, and no job is started.
    gdstk must be supplied by the caller's already admitted environment.
    """
    if type(memory_budget_bytes) is not int or not 128 * 2**20 <= memory_budget_bytes <= MAX_MEMORY:
        raise MemoryError('Explicit bounded source-descriptor memory required')
    if type(inputs) is not dict or set(inputs) != set(INPUT_NAMES):
        raise ValueError('Complete original source roster required')
    paths, sizes = {}, {}
    for key in INPUT_NAMES:
        p = Path(inputs[key])
        if p.is_symlink() or not p.is_file():
            raise ValueError('Regular retained source file required')
        size = p.stat().st_size
        if not 0 < size <= (4 * 2**20 if key.endswith('gds') else 2**20):
            raise ValueError('Source byte admission exceeded')
        paths[key], sizes[key] = p, size
    estimate = 96 * 2**20 + sum(sizes.values()) * 12
    if estimate > memory_budget_bytes:
        raise MemoryError('Source parser/geometry workspace admission')
    _checkpoint(checkpoint)
    # The retained legacy model card includes non-UTF8 comment bytes. Latin1
    # preserves every byte reversibly; this text is never rewritten/executed.
    encodings = {k: ('latin1' if k == 'compact_lib' else 'utf-8') for k in paths if not k.endswith('gds')}
    text = {k: paths[k].read_bytes().decode(encoding, errors='strict') for k, encoding in encodings.items()}
    stack, settings = _stack(text['stack_xml']), _script(text['simulation_py'])
    ownership = _bn_ownership(text['compact_lib'], text['pcell_py'])
    # Bind complete implementation text but do not execute/claim equivalence of
    # its FDTD lumped source, resistor, or sampling with a future FE source mode.
    setup_tree = ast.parse(text['port_setup_py'])
    if not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'AddLumpedPort'
               for n in ast.walk(setup_tree)):
        raise ValueError('Original lumped source implementation missing')
    import gdstk
    full, full_polys = _load_gds(paths['full_gds'], gdstk, checkpoint)
    passive, passive_polys = _load_gds(paths['passive_gds'], gdstk, checkpoint)
    refs = [r for r in full.references if r.cell_name == 'npn13G2$1']
    if len(refs) != 1 or any(r.cell_name == 'npn13G2$1' for r in passive.references):
        raise ValueError('Unique removed original transistor instance required')
    removed = refs[0].get_polygons()
    if (len(full_polys), len(passive_polys), len(removed)) != (2881, 2722, 159):
        raise ValueError('Complete original polygon rosters differ')
    full_keys, passive_keys, removed_keys = [list(map(_key, p)) for p in (full_polys, passive_polys, removed)]
    # The source no-BJT revision also narrows its two *marker* rectangles.
    # Bind both exact versions; never hide this by changing geometry tolerance.
    if any(k[0] in MARKERS_NM for k in removed_keys):
        raise ValueError('Compact-owned port markers are not part of this source case')
    _removal([k for k in full_keys if k[0] not in MARKERS_NM],
             [k for k in passive_keys if k[0] not in MARKERS_NM],removed_keys)
    full_markers=_markers(full_keys,FULL_MARKERS_NM)
    markers=_markers(passive_keys,MARKERS_NM)
    ports = []
    for p in PORTS:
        x0, y0, x1, y1 = [v / 1000 for v in MARKERS_NM[p['source_layernum']]]
        if 'target_layername' in p:
            layer = stack['layers'][p['target_layername']]; z0, z1 = layer['Zmin'], layer['Zmax']
        else:
            z0 = stack['layers'][p['from_layername']]['Zmax']; z1 = stack['layers'][p['to_layername']]['Zmin']
        axis = 'xyz'.index(p['direction'][-1]); direction = [0,0,0]; direction[axis] = -1 if p['direction'].startswith('-') else 1
        lengths = (x1-x0, y1-y0, z1-z0)
        ports.append(dict(p, bounds_um=[x0,y0,z0,x1,y1,z1], direction_vector=direction,
            transverse_area_um2=math.prod(lengths[k] for k in range(3) if k != axis),
            source_support='Original finite 3D lumped-port prism; no sheet-equivalence claim'))
        if axis == 0:
            xn0, yn0, xn1, yn1 = MARKERS_NM[p['source_layernum']]
            sides = [_line_contacts(passive_keys, 10, x, yn0, yn1) for x in (xn0, xn1)]
            # Extrusion through the entire declared Metal2 thickness turns the
            # exact line coverage into the finite vertical contact-face area.
            ports[-1]['endpoint_geometry'] = [dict(s, area_um2=s['covered_length_um']*(z1-z0),
                physical_patch_id=f"P{p['portnumber']}:x{'min' if j==0 else 'max'}", x_um=x,
                finite_vertical_extrusion=True) for j,(s,x) in enumerate(zip(sides,(x0,x1)))]
            ports[-1]['endpoint_coverage_complete'] = all(s['complete'] for s in sides)
        else:
            sides=[_area_contacts(passive_keys,stack['layers'][p[name]]['Layer'],MARKERS_NM[p['source_layernum']])
                   for name in ('from_layername','to_layername')]
            ports[-1]['endpoint_geometry']=[dict(s,physical_patch_id=f"P{p['portnumber']}:z{'min' if j==0 else 'max'}",
                z_um=z) for j,(s,z) in enumerate(zip(sides,(z0,z1)))]
            ports[-1]['endpoint_coverage_complete']=all(s['complete'] for s in sides)
    _checkpoint(checkpoint)
    return dict(schema=SCHEMA, source_case='IHP-AnalogAcademy-core1-Nx10', units='um',
        physical_qualification=False, native_execution_allowed=False, measured_BN_calibrated=False,
        original_grid_nm=1, source_byte_counts=sizes, source_text=text, source_text_encodings=encodings,
        original_source_settings=settings, stack=stack, ports=ports,
        passive_polygon_roster=[dict(layer=l,datatype=d,vertices_nm=[list(v) for v in r]) for l,d,r in passive_keys],
        compact_owned_polygon_roster=[dict(layer=l,datatype=d,vertices_nm=[list(v) for v in r]) for l,d,r in removed_keys],
        original_polygon_count=len(full_polys), passive_polygon_count=len(passive_polys),
        removed_compact_polygon_count=len(removed), exact_physical_removed_instance_multiset_verified=True,
        original_marker_revisions=dict(full={str(k):[list(p) for p in v] for k,v in full_markers.items()},
            passive={str(k):[list(p) for p in v] for k,v in markers.items()},changed_layers=[201,202],
            meaning='External extraction markers narrow0.92 to0.50um; all physical polygons preserve exact removed-instance ownership.'),
        BN_ownership=ownership, native_source_mode_equivalence_verified=False,
        return_reference='Physical emitter strip and its Metal3 via return; distinct finite patches are not ideal-shorted by labels',
        reference_transfer_to_S1_qualified=False,
        source_versions='This retained script uses PEC*5/MUR, not the PML4/PEC example described in EM_Simulation_Overview.',
        no_simplification=True, estimated_workspace_bytes=estimate)


def validate_access_reference(record, inputs, *, memory_budget_bytes, checkpoint=None):
    """Independently rebuild source mapping; no imported qualification flags."""
    expected = compile_access_reference(inputs, memory_budget_bytes=memory_budget_bytes, checkpoint=checkpoint)
    if type(record) is not dict or record != expected:
        raise ValueError('Access descriptor differs from exact original source reconstruction')
    return deepcopy(expected)
