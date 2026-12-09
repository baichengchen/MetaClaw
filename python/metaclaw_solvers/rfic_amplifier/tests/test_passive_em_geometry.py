"""Exact source-to-extrusion boundary; no native process, material fit or RF solve."""
from copy import deepcopy
from types import SimpleNamespace
import builtins
import importlib.metadata
import sys

import numpy as np
import pytest

from metaclaw_solvers.rfic_amplifier import passive_em as subject


OUTER = [[0, 0], [20, 0], [20, 16], [0, 16]]
HOLES = [[[3, 3], [7, 3], [7, 8], [3, 8]], [[11, 5], [17, 5], [17, 13], [11, 13]]]


class Material:
    def __init__(self):
        self.polygons = []
        self.boxes = []

    def AddLinPoly(self, **kwargs):
        self.polygons.append(deepcopy(kwargs))
        return object()

    def AddBox(self, **kwargs):
        self.boxes.append(deepcopy(kwargs))


def region(ring):
    import pya
    return pya.Region(pya.Polygon([pya.Point(*point) for point in ring]))


def expected_region():
    import pya
    # Independent hard-coded boxes and arithmetic, not the producer's ring path.
    return pya.Region(pya.Box(0, 0, 20, 16))-pya.Region(pya.Box(3, 3, 7, 8))-pya.Region(pya.Box(11, 5, 17, 13))


def test_two_holes_preserve_exact_region_area_and_extrusion():
    import pya
    original = deepcopy([OUTER, HOLES])
    pieces = subject.polygon_prisms(OUTER, HOLES, dbu_um=.005, z_min_um=6.125, thickness_um=2.8)
    union = pya.Region()
    for piece in pieces:
        part = region(piece['outer_dbu'])
        assert (union & part).is_empty()
        union += part
        assert piece['z_min_um'] == 6.125 and piece['thickness_um'] == 2.8
        assert np.array_equal(piece['points_um'], np.array(piece['outer_dbu'])*.005)
    assert (union ^ expected_region()).is_empty()
    assert sum(p['area2_dbu2'] for p in pieces) == 2*(320-20-48)
    assert sum(p['area2_dbu2']*.005**2*2.8/2 for p in pieces) == pytest.approx(.01764)
    assert [OUTER, HOLES] == original


@pytest.mark.parametrize('turns', [0, 1, 2, 3])
def test_source_occurrence_rotation_translation_and_ring_orientation(turns):
    import pya
    transform = pya.Trans(turns, True, 137, -41)
    def move(ring):
        points = [transform*pya.Point(*p) for p in ring]
        return [[p.x, p.y] for p in reversed(points)]
    pieces = subject.polygon_prisms(move(OUTER), [move(h) for h in HOLES],
        dbu_um=.01, z_min_um=-3.75, thickness_um=.49)
    actual = pya.Region()
    for p in pieces:
        actual += region(p['outer_dbu'])
    assert (actual ^ expected_region().transformed(transform)).is_empty()
    assert sum(p['area2_dbu2'] for p in pieces) == 504


def test_half_dbu_squared_area_is_not_rounded_away():
    pieces = subject.polygon_prisms([[0, 0], [1, 0], [0, 1]], [], dbu_um=.005, z_min_um=2., thickness_um=.49)
    assert len(pieces) == 1 and pieces[0]['area2_dbu2'] == 1


def test_hole_free_native_emission_never_imports_klayout(monkeypatch):
    original_import = builtins.__import__
    def no_klayout(name, *args, **kwargs):
        if name == 'pya' or name == 'klayout' or name.startswith('klayout.'):
            raise AssertionError('Hole-free Academy path must not require KLayout')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', no_klayout)
    # Include a valid collinear vertex and ordinary binary multiplication noise.
    outer = [[0., 0.], [.015, 0.], [.030, 0.], [.030, .020], [0., .020]]
    material = Material()
    pieces = subject.add_polygon_prism(material, outer, [], dbu_um=.005,
        z_min_um=11.2303, thickness_um=3., priority=200)
    assert len(pieces) == len(material.polygons) == 1
    assert pieces[0]['outer_dbu'] == [[0, 0], [3, 0], [6, 0], [6, 4], [0, 4]]
    assert pieces[0]['area2_dbu2'] == 48
    assert np.array_equal(material.polygons[0]['points'], np.asarray(outer).T)
    assert material.polygons[0]['elevation'] == 11.2303
    assert material.polygons[0]['length'] == 3.


@pytest.mark.parametrize('holes', [
    [[[19, 2], [22, 2], [22, 4], [19, 4]]],
    [[[0, 2], [2, 2], [2, 4], [0, 4]]],
    [HOLES[0], HOLES[0]],
    [HOLES[0], [[4, 4], [6, 4], [6, 6], [4, 6]]],
    [HOLES[0], [[7, 3], [9, 3], [9, 8], [7, 8]]],
])
def test_outside_touching_overlapping_or_nested_holes_refused(holes):
    with pytest.raises(ValueError, match='strictly inside'):
        subject.polygon_prisms(OUTER, holes, dbu_um=.005, z_min_um=0., thickness_um=1.)


@pytest.mark.parametrize('outer', [
    [[0, 0], [10, 10], [0, 10], [10, 0]],
    [[0, 0], [10, 0], [5, 0], [10, 10], [0, 10]],
    [[0, 0], [10, 0], [10, 10], [10, 0], [0, 10]],
    [[0, 0], [1, 0], [2, 0]],
    [[0, 0], [1.5, 0], [0, 1]],
    [[False, 0], [1, 0], [0, 1]],
])
def test_malformed_contours_refused(outer):
    with pytest.raises(ValueError):
        subject.polygon_prisms(outer, [], dbu_um=.005, z_min_um=0., thickness_um=1.)


@pytest.mark.parametrize('change', ['fill_holes', 'same_area_shift', 'overlap', 'empty'])
def test_native_decomposition_cannot_change_or_duplicate_source(monkeypatch, change):
    import pya
    original = subject._decompose_polygon
    def defective(polygon):
        if change == 'fill_holes':
            return [pya.SimplePolygon(pya.Box(0, 0, 20, 16))]
        if change == 'empty':
            return []
        pieces = original(polygon)
        if change == 'overlap':
            return pieces+[pieces[0]]
        return [p.transformed(pya.Trans(1, 0)) for p in pieces]
    monkeypatch.setattr(subject, '_decompose_polygon', defective)
    material = Material()
    with pytest.raises(ValueError):
        subject.add_polygon_prism(material, OUTER, HOLES, dbu_um=1., z_min_um=3., thickness_um=.2)
    assert material.polygons == []


@pytest.mark.parametrize('key,value', [('dbu_um', 0), ('dbu_um', float('nan')),
    ('z_min_um', float('inf')), ('thickness_um', 0), ('thickness_um', -1),
    ('thickness_um', float('nan')), ('thickness_um', True)])
def test_no_implicit_units_or_degenerate_extrusions(key, value):
    kwargs = dict(dbu_um=.005, z_min_um=1., thickness_um=.2)
    kwargs[key] = value
    material = Material()
    with pytest.raises(ValueError):
        subject.add_polygon_prism(material, OUTER, [], **kwargs)
    assert not material.polygons


def test_native_calls_use_supplied_material_and_exact_z_and_um():
    material = Material()
    outer = (np.array(OUTER)*.005).tolist()
    holes = [(np.array(h)*.005).tolist() for h in HOLES]
    pieces = subject.add_polygon_prism(material, outer, holes, dbu_um=.005,
        z_min_um=12.345, thickness_um=.875, priority=173)
    assert len(material.polygons) == len(pieces)
    for call, piece in zip(material.polygons, pieces):
        assert set(call) == {'points', 'norm_dir', 'elevation', 'length', 'priority'}
        assert np.array_equal(call['points'], np.array(piece['points_um']).T)
        assert call['norm_dir'] == 'z' and call['elevation'] == 12.345 and call['length'] == .875
        assert call['priority'] == 173


def test_off_grid_does_not_snap_and_invalid_material_does_not_emit():
    material = Material()
    bad = deepcopy(OUTER); bad[0][0] = .0001
    with pytest.raises(ValueError, match='off its declared DBU'):
        subject.add_polygon_prism(material, bad, [], dbu_um=.005, z_min_um=1., thickness_um=.2)
    assert not material.polygons
    with pytest.raises(ValueError, match='Caller-provided'):
        subject.add_polygon_prism(object(), OUTER, [], dbu_um=.005, z_min_um=1., thickness_um=.2)


def test_existing_academy_hole_free_calls_preserve_source_points_and_stack():
    layout = subject.import_gds(subject.ASSETS/'gds/50_ghz_mpa_core_no_BJT.gds', subject.ASSETS/'SG13G2.xml')
    layers = {row['id']: row for row in layout['layers']}
    checked = 0
    for shape in layout['flattened_shapes']:
        layer = layers[shape['layer_id']]
        if not layer.get('passive_em_eligible'):
            continue
        material = Material()
        subject.add_polygon_prism(material, shape['outer_um'], shape['holes_um'],
            dbu_um=layout['source']['precision_m']*1e6,
            z_min_um=layer['z_min_um'], thickness_um=layer['thickness_um'])
        if not shape['holes_um']:
            assert len(material.polygons) == 1
            assert np.array_equal(material.polygons[0]['points'], np.asarray(shape['outer_um']).T)
        assert all(p['elevation'] == layer['z_min_um'] and p['length'] == layer['thickness_um']
                   and p['norm_dir'] == 'z' and p['priority'] == 200 for p in material.polygons)
        checked += 1
    assert checked > 0


def test_prepare_case_calls_lowering_without_inventing_ports_or_solving(tmp_path, monkeypatch):
    materials = {}; calls = []
    class Grid:
        def __init__(self): self.lines = {}
        def SetDeltaUnit(self, value): assert value == 1e-6
        def AddLine(self, axis, values): self.lines[axis] = np.asarray(values)
        def SmoothMeshLines(self, *args): pass
        def GetLines(self, axis, **kwargs): return self.lines[axis]
    class CSX:
        def __init__(self): self.grid = Grid()
        def AddMaterial(self, name, **kwargs):
            material = Material(); materials[name] = (material, kwargs); return material
        def GetGrid(self): return self.grid
        def AddDump(self, *args, **kwargs): return Material()
        def Write2XML(self, path): calls.append(('write', path))
    class Solver:
        def __init__(self, **kwargs): calls.append(('settings', kwargs))
        def SetGaussExcite(self, *args): calls.append(('pulse', args))
        def SetBoundaryCond(self, values): calls.append(('boundaries', values))
        def SetCSX(self, value): pass
        def AddLumpedPort(self, *args, **kwargs): calls.append(('port', args, kwargs)); return object()
        def Run(self, *args, **kwargs): pytest.fail('Geometry preparation must not run a solver')
    monkeypatch.setitem(sys.modules, 'CSXCAD', SimpleNamespace(ContinuousStructure=CSX))
    monkeypatch.setitem(sys.modules, 'openEMS', SimpleNamespace(openEMS=Solver))
    monkeypatch.setattr(importlib.metadata, 'version', lambda name: 'test-geometry-only')
    monkeypatch.setattr(subject, 'export_variant_gds', lambda *args, **kwargs: None)
    shape = dict(id='exact.holed.conductor', layer_id='gds:134:0', outer_um=OUTER, holes_um=HOLES)
    markers = [dict(id=f'marker.{i}', layer_id=f'gds:{200+i}:0', outer_um=[[i, 0], [i+1, 0], [i+1, 1], [i, 1]], holes_um=[])
               for i in range(1, 5)]
    source = dict(source={'precision_m':1e-6}, flattened_shapes=[shape, *markers], bounds_um=[0, 0, 20, 16],
        layers=[dict(id='gds:134:0', passive_em_eligible=True, material='explicit-metal', conductivity_S_m=2.5e7,
                     z_min_um=3., thickness_um=.25),
                *[dict(id=f'gds:{200+i}:0', passive_em_eligible=False) for i in range(1, 5)]],
        technology={'dielectrics':[]})
    monkeypatch.setattr(subject, 'import_gds', lambda *args, **kwargs: deepcopy(source))
    _, ports, case = subject.prepare_case(tmp_path/'case')
    material, properties = materials['explicit-metal']
    assert properties == {'kappa':2.5e7, 'epsilon':1.0}
    assert len(material.polygons) > 1 and len(ports) == 4
    assert case['included_shape_ids'] == ['exact.holed.conductor']
    assert case['excluded_shape_ids'] == [m['id'] for m in markers]
    assert case['port_order'] == subject.PORT_ORDER and case['ports'] == subject.source_ports(source)
    assert case['frequency_Hz'] == 50e9 and case['status'] == 'prepared_not_solved'
    assert case['boundaries'] == ['PEC', 'PEC', 'PEC', 'PEC', 'PEC', 'MUR']
    assert len([c for c in calls if c[0] == 'port']) == 4
