import math
import numpy as np
import pytest
from metaclaw_solvers.rfic_amplifier.layout import (
    ASSETS, import_gds, resolve_layout, resolve_candidate_layout, export_variant_gds, polygon_regions, _area,
)


def test_real_source_hierarchy_stack_holes_and_explicit_mapping():
    layout = resolve_layout()
    assert len(layout['flattened_shapes']) == 2881
    assert len(layout['instances']) == 3
    assert sum(len(p['holes_um']) for p in layout['flattened_shapes']) == 2
    assert layout['bounds_um'] == pytest.approx([-74.41, -63.9, -9.99, -21.36])
    layers = {x['id']: x for x in layout['layers']}
    assert layers['gds:134:0']['thickness_um'] == pytest.approx(3)
    assert layers['gds:134:0']['z_min_um'] == pytest.approx(11.2303)
    assert layers['gds:201:0']['role'] == 'port_marker'
    assert not layers['gds:201:0']['passive_em_eligible']
    assert layers['gds:8:2']['name'] == 'Metal1.pin'
    assert not layers['gds:8:2']['passive_em_eligible']
    assert layout['instance_map']['npn13G3']['correspondence'] == 'provisional'
    assert layout['instance_map']['CQ1']['correspondence'] == 'missing'
    assert all(x['lateral_bounds_um'] is None for x in layout['technology']['dielectrics'])


def test_routed_candidate_is_distinct_and_every_component_shape_is_linkable():
    source=resolve_layout();candidate=resolve_candidate_layout()
    assert candidate['source']['revision_id']!=source['source']['revision_id']
    assert candidate['variant']['kind']=='new_pdk_layout'
    assert candidate['coverage']['passive_em']=='not_extracted'
    for instance_id in ('CQ1','C13','R1','LQ1'):
        instance=next(x for x in candidate['instances'] if x['circuit_instance_id']==instance_id)
        shapes=[s for s in candidate['flattened_shapes'] if s['instance_id']==instance['id']]
        assert shapes and all(s['mapping']=='provisional' for s in shapes)
        assert instance['coverage']['physical_representation']=='new_pdk_layout'
    assert candidate['instance_map']['npn13G3']['device_parameter_identity']['status']=='confirmed'
    assert candidate['instance_map']['npn13G3']['correspondence']=='provisional'


def test_actual_candidate_external_routes_and_source_terminal_contacts():
    pytest.importorskip('gdstk');pytest.importorskip('pya')
    from metaclaw_solvers.rfic_amplifier.assets.check_candidate_contacts import verify
    receipt=verify(persist=False)
    assert receipt['passed']
    assert receipt['via_connections']>2700
    assert not receipt['unexpected_external_net_shorts']
    assert not receipt['disconnected_nets']
    from metaclaw_solvers.rfic_amplifier.layout import resolve_candidate_layout
    candidate=resolve_candidate_layout()
    inductor=next(row for row in candidate['candidate_components'] if row['circuit_instance_id']=='LQ1')
    assert inductor['pdk_dimension_estimate']==pytest.approx(96e-12,rel=2e-4)
    assert inductor['parameters']['d']=='35.87u'
    assert inductor['estimate_evidence']['source_procedure']=='inductor_L'
    assert inductor['em']=='not_extracted'


def test_actual_native_variant_matches_rendered_edit(tmp_path):
    pytest.importorskip('gdstk')
    baseline = resolve_layout()
    edited = resolve_layout({'access_widening_um': 1})
    changed = edited['variant']['changed_source_object_ids']
    assert len(changed) == 2
    assert baseline['parameters']['access_widening_um'] == 0
    for passive in (False, True):
        destination = tmp_path/f'variant-{passive}.gds'
        export_variant_gds(destination, {'access_widening_um': 1}, passive_only=passive)
        native = import_gds(destination, ASSETS/'SG13G2.xml')
        polygons = [p for p in native['flattened_shapes'] if p['layer_id']=='gds:134:0']
        widths = [np.ptp(np.asarray(p['outer_um'])[:,1]) for p in polygons if len(p['outer_um'])==4]
        assert sum(math.isclose(w,4,abs_tol=1e-8) for w in widths)==2
        markers = [p for p in native['flattened_shapes'] if p['layer_id']=='gds:201:0']
        source = import_gds(ASSETS/'gds'/('50_ghz_mpa_core_no_BJT.gds' if passive else '50_ghz_mpa_core.gds'),ASSETS/'SG13G2.xml')
        original = [p for p in source['flattened_shapes'] if p['layer_id']=='gds:201:0']
        assert np.allclose(markers[0]['outer_um'], original[0]['outer_um'])
        with pytest.raises(FileExistsError):
            export_variant_gds(destination)


def test_reader_preserves_units_arrays_reflections_paths_and_holes(tmp_path):
    gdstk = pytest.importorskip('gdstk')
    lib = gdstk.Library(unit=1e-3, precision=1e-9)
    child = lib.new_cell('child')
    child.add(gdstk.rectangle((0,0),(.002,.001),layer=134))
    child.add(gdstk.FlexPath([(.004,0),(.006,0),(.006,.002)],.0002,layer=134,simple_path=True,tolerance=.000001))
    top = lib.new_cell('50_ghz_mpa_core')
    top.add(gdstk.Reference(child,origin=(.010,.020),rotation=math.pi/2,magnification=2,x_reflection=True,
                            columns=2,rows=2,spacing=(.020,.030)))
    path = tmp_path/'transforms.gds'
    lib.write_gds(path)
    actual = import_gds(path, ASSETS/'SG13G2.xml')
    assert len(actual['instances']) == 4
    assert len(actual['flattened_shapes']) == 8
    native = gdstk.read_gds(path).top_level()[0].get_polygons()
    expected_area = sum(p.area() for p in native)*1e6
    actual_area = sum(abs(_area(p['outer_um'])) for p in actual['flattened_shapes'])
    assert actual_area == pytest.approx(expected_area)
    expected_bounds = np.asarray(gdstk.read_gds(path).top_level()[0].bounding_box()).ravel()*1000
    assert actual['bounds_um'] == pytest.approx(expected_bounds)
    assert len([p for c in actual['cells'] for p in c['paths']]) == 1
    hole_polygon = gdstk.boolean(gdstk.rectangle((0,0),(4,4)),gdstk.rectangle((1,1),(3,3)),'not')[0]
    regions = polygon_regions(hole_polygon.points, expected_area=12)
    assert len(regions)==1 and len(regions[0]['holes_um'])==1


@pytest.mark.parametrize('parameters',[{'access_widening_um':True},{'access_widening_um':float('nan')},{'access_widening_um':-1},{'access_widening_um':2},{'made_up':1}])
def test_rejects_non_admitted_physical_edit(parameters):
    with pytest.raises(ValueError):
        resolve_layout(parameters)
