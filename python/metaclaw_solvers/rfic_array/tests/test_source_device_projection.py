"""Synthetic geometry contract tests: no PDK, native execution or RF claims."""
from copy import deepcopy
import pytest
from metaclaw_core.rfdesign.process_geometry import validate_projection
from metaclaw_solvers.rfic_array.physical_design import geometry_projection


def candidate():
    return {'design_revision_id': 'rev_0008', 'architecture': 'monolithic_on_die',
        'technology_ref': 'ihp_sg13g2_open_preview', 'z_reference': 'synthetic contract fixture', 'fit_issues': [],
        'masters': {'master': {'kind': 'phase_cell', 'source_component_id': 'pc_ch_00', 'gds_path': 'fixture.gds',
            'manifest': {'qualification': {}, 'devices': [{'id': 'pc_ch_00.m_in_ref_ser',
                'cell_name': 'm_in_ref_ser', 'model': 'sg13_lv_nmos',
                'parameters': {'model': 'sg13_lv_nmos', 'w': '40u', 'ws': '5u', 'l': '0.13u', 'ng': 8, 'calculate': True}}]},
            'scene': {'source': {'top_cell': 'fixture', 'precision_m': 1e-9}, 'labels': [],
                'layers': [{'id': 'layer:8:0', 'name': 'Metal1', 'role': 'conductor', 'material': 'metal', 'color': '#8997aa',
                    'gds_layer': 8, 'datatype': 0, 'z_min_um': 0, 'thickness_um': 1}],
                'flattened_shapes': [{'id': 'shape', 'layer_id': 'layer:8:0', 'outer_um': [[0, 0], [1, 0], [1, 1]],
                    'holes_um': [], 'instance_id': 'pc_ch_00.m_in_ref_ser'}]}}},
        'components': [{'component_id': 'pc_ch_15', 'master_id': 'master', 'channel_id': 'ch_15',
            'translation_um': [100, 200], 'parameter_binding': {}, 'bounds_um': [100, 200, 101, 201],
            'replaces_shape_id': 'fixture', 'fits_reserved_footprint': True}]}


def test_actual_projection_entrypoint_preserves_only_recorded_device_inputs():
    source = candidate(); before = deepcopy(source)
    projection = geometry_projection(source, artifact_id='fixture', z_translation_m=0)
    validate_projection(projection)
    record = projection['masters']['master']['source_devices'][0]
    assert record == source['masters']['master']['manifest']['devices'][0]
    assert 'generator' not in record
    assert source == before
    record['parameters']['ng'] = 2
    assert source == before  # No alias back into source manifest.
    source['masters']['master']['manifest']['devices'][0]['source_generator'] = 'recorded/source.py'
    assert geometry_projection(source, artifact_id='fixture', z_translation_m=0)['masters']['master']['source_devices'][0]['generator'] == 'recorded/source.py'


@pytest.mark.parametrize('field,value', [('w', float('nan')), ('l', 'NaNu'), ('w', '-40u'), ('ws', False), ('ng', 1.5)])
def test_producer_and_core_reject_malformed_source_dimensions(field, value):
    source = candidate()
    projection = geometry_projection(source, artifact_id='fixture', z_translation_m=0)
    projection['masters']['master']['source_devices'][0]['parameters'][field] = value
    with pytest.raises(ValueError): validate_projection(projection)
    source['masters']['master']['manifest']['devices'][0]['parameters'][field] = value
    with pytest.raises(ValueError): geometry_projection(source, artifact_id='fixture', z_translation_m=0)


def test_projection_rejects_foreign_owner_duplicate_and_unrecorded_claim_fields():
    projection = geometry_projection(candidate(), artifact_id='fixture', z_translation_m=0)
    for mutation in ('owner', 'duplicate', 'claim', 'model'):
        changed = deepcopy(projection); rows = changed['masters']['master']['source_devices']
        if mutation == 'owner': rows[0]['id'] = 'pc_ch_01.m_in_ref_ser'
        elif mutation == 'duplicate': rows.append(deepcopy(rows[0]))
        elif mutation == 'claim': rows[0]['native_verified'] = True
        else: rows[0]['model'] = 'different_model'
        with pytest.raises(ValueError): validate_projection(changed)
    del projection['masters']['master']['source_devices']
    validate_projection(projection)  # Historical projections remain admitted.


def test_source_verifier_accepts_legacy_absence_but_never_changes_present_inputs_or_geometry(tmp_path):
    pya = pytest.importorskip('pya')
    import json
    from metaclaw_solvers.rfic_array.extraction_request import verify_master_geometry
    source = candidate()
    (tmp_path/'process-geometry.json').write_text(json.dumps(source, allow_nan=False), encoding='utf-8')
    layout = pya.Layout(); layout.dbu = .001; top = layout.create_cell('fixture')
    top.shapes(layout.layer(8, 0)).insert(pya.Polygon([pya.Point(0, 0), pya.Point(1000, 0), pya.Point(1000, 1000)]))
    layout.write(str(tmp_path/'fixture.gds'))
    current = geometry_projection(source, artifact_id='fixture', z_translation_m=0)
    legacy = deepcopy(current); del legacy['masters']['master']['source_devices']
    for projection in (current, legacy):
        assert verify_master_geometry(tmp_path, projection, 'master')['mask_comparison'] == 'exact_dbu_region_xor_equal'
    for mutation in ('parameter', 'polygon', 'placement'):
        changed = deepcopy(current)
        if mutation == 'parameter': changed['masters']['master']['source_devices'][0]['parameters']['w'] = '41u'
        elif mutation == 'polygon': changed['masters']['master']['polygons'][0]['outer_m'][0][0] += 1e-6
        else: changed['instances'][0]['translation_m'][0] += 1e-6
        with pytest.raises(ValueError, match='Source process scene differs'):
            verify_master_geometry(tmp_path, changed, 'master')
    top.shapes(layout.layer(8, 0)).insert(pya.Box(2000, 2000, 2100, 2100)); layout.write(str(tmp_path/'fixture.gds'))
    with pytest.raises(ValueError, match='Actual GDS masks differ'):
        verify_master_geometry(tmp_path, legacy, 'master')


def test_opt_in_retained_phase17_source_still_verifies_without_metadata():
    import os
    from pathlib import Path
    from metaclaw_core import yaml_io
    from metaclaw_solvers.rfic_array.extraction_request import verify_master_geometry
    configured = os.environ.get('METACLAW_PHASE17_GEOMETRY')
    if not configured: pytest.skip('Explicit retained phase17 source integration path not supplied')
    pytest.importorskip('pya')
    root = Path(configured).resolve(strict=True)
    projection = yaml_io.read_yaml(root/'geometry-projection.json', max_bytes=16*1024**2)
    assert projection['artifact_id'] == 'process_channel00_sel_pair_stem_positive_v1'
    assert all('source_devices' not in master for master in projection['masters'].values())
    for mid in projection['masters']: verify_master_geometry(root, projection, mid)
