"""Static native text recipe tests; explicit retained inputs never run a solver."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile

import pytest

from metaclaw_core.aedt_edit import selected_boxes as exporter
from simulation.adapters.hfss_construction.quantities import quantities_equal


@pytest.fixture
def retained():
    paths = [os.environ.get(key) for key in ('METACLAW_SELECTED_BOX_BASELINE',
             'METACLAW_SELECTED_BOX_CHANGED', 'METACLAW_SELECTED_BOX_DONORS')]
    if not all(paths):
        pytest.skip('Explicit retained baseline, changed mask and prior-native donors required')
    return [Path(p).resolve(strict=True) for p in paths]


@pytest.fixture
def scratch():
    root = Path(os.environ.get('METACLAW_SELECTED_BOX_SCRATCH', 'D:/GitHub/MetaClaw/tmp/tri-center-geometry'))
    root.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.TemporaryDirectory(prefix='selected-box-test-', dir=root)
    path = Path(temporary.name).resolve(strict=True)
    assert path.is_relative_to(root.resolve(strict=True))
    try:
        yield path
    finally:
        assert path.is_relative_to(root.resolve(strict=True))
        temporary.cleanup()


def request(path, band=0):
    return json.loads((path / f'band{band}.json').read_text(encoding='utf-8-sig'))['model']


def donor(root, band=0):
    return root / ('low', 'mid', 'high')[band] / 'outputs/0001/model.aedt'


def test_shared_reader_is_required_before_any_file_or_native_operation(scratch):
    with pytest.raises(ValueError, match='Shared native quantity'):
        exporter.export_selected_boxes({}, scratch / 'missing.aedt', scratch / 'new.aedt')
    assert list(scratch.iterdir()) == []


def test_real_baseline_and_changed_masks_three_static_bands(retained, scratch):
    baseline, changed, donors = retained
    masks = []
    for case_index, case in enumerate((baseline, changed)):
        for band in range(3):
            model = request(case, band)
            target = scratch / f'case{case_index}_band{band}.aedt'
            result = exporter.export_selected_boxes(model, donor(donors, band), target,
                quantity_equal=quantities_equal)
            selected = model['candidate']['conductor_ids']
            fixed = [c for c in model['scene']['conductors'] if c['role'] == 'fixed']
            assert len(result['selected_geometry']) == len(fixed) + len(selected)
            assert len(result['selected_geometry']) < len(model['scene']['conductors'])
            assert result['source_candidate'] == model['candidate']
            assert result['native_launches'] == result['analyze_calls'] == result['mesh_generation_calls'] == 0
            assert not result['native_open_checked_this_delivery']
            assert result['validation']['reopened_file_quantity_readback_passed']
            assert result['materials'] == model['scene']['materials']
            assert result['frequencies_hz'] == model['scene']['frequencies_hz']
            assert target.is_file() and Path(str(target) + '.export.json').is_file()
        masks.append(request(case)['candidate']['conductor_ids'])
    assert masks[0] != masks[1]


def test_changed_material_selection_frequency_or_copper_thickness_refuses(retained, scratch):
    baseline, _, donors = retained
    original = request(baseline)
    changes = [lambda m: m['scene']['materials'][0].update(epsilon_r=3.3),
               lambda m: m['scene']['materials'][0]['loss'].update(sigma_s_m=float('nan')),
               lambda m: m['candidate']['conductor_ids'].pop(),
               lambda m: m['scene']['frequencies_hz'].__setitem__(0, 2400000001),
               lambda m: m['scene']['conductors'][0]['bounds_m'].__setitem__(5, .00005),
               lambda m: m['scene']['ports'][0]['integration_line_m'][0].__setitem__(0, .0007),
               lambda m: m['scene']['ports'][0].update(deembed_m=False)]
    for index, change in enumerate(changes):
        model = deepcopy(original)
        change(model)
        target = scratch / f'refused{index}.aedt'
        with pytest.raises(ValueError):
            exporter.export_selected_boxes(model, donor(donors), target, quantity_equal=quantities_equal)
        assert not target.exists()


def test_existing_target_and_opaque_cad_are_preserved_or_refused(retained, scratch):
    baseline, _, donors = retained
    target = scratch / 'existing.aedt'
    target.write_text('keep', encoding='utf-8')
    with pytest.raises(Exception, match='existing target'):
        exporter.export_selected_boxes(request(baseline), donor(donors), target, quantity_equal=quantities_equal)
    assert target.read_text(encoding='utf-8') == 'keep'
    opaque = scratch / 'opaque.aedt'
    opaque.write_bytes(donor(donors).read_bytes() + b'\x00opaqueCAD')
    with pytest.raises(ValueError, match='Opaque'):
        exporter.export_selected_boxes(request(baseline), opaque, scratch / 'new.aedt', quantity_equal=quantities_equal)
    assert not (scratch / 'new.aedt').exists()


def test_actual_caller_reopen_accepts_503_rounding_and_rejects_real_changes(retained, scratch):
    baseline, _, donors = retained
    model = request(baseline)
    identity = model['candidate']['conductor_ids'][0]
    model['candidate']['conductor_ids'] = [identity]
    model['scene']['initial_conductor_ids'] = [identity]
    cell = next(c for c in model['scene']['conductors'] if c['id'] == identity)
    cell['bounds_m'][1] = cell['bounds_m'][0] + 5.029999999999999 / 1000
    target = scratch / 'quantities.aedt'
    result = exporter.export_selected_boxes(model, donor(donors), target, quantity_equal=quantities_equal)
    doc = exporter.AedtDocument(target.read_bytes())
    part = exporter.parts(doc)['Copper_0002']
    old = exporter.literal(part, 'XSize')
    assert quantities_equal(old, '5.03mm', dimension='length')
    for text, passed in [('5.03mm', True), ('5.04mm', False), ('5.0300000005mm', False),
                         ('nanmm', False), ('1e-9999mm', False)]:
        altered = exporter.replace_literal(part, 'XSize', text)
        candidate = scratch / (text.replace('-', '_') + '.aedt')
        candidate.write_bytes(doc.payload.replace(part.encode(), altered.encode()))
        if passed:
            assert exporter.verify(candidate, model, result['selected_geometry'], quantities_equal)['reopened_file_quantity_readback_passed']
        else:
            with pytest.raises(ValueError):
                exporter.verify(candidate, model, result['selected_geometry'], quantities_equal)


def test_saved_material_source_and_dependency_corruption_is_detected(retained, scratch):
    baseline, _, donors = retained
    model = request(baseline)
    target = scratch / 'valid.aedt'
    result = exporter.export_selected_boxes(model, donor(donors), target, quantity_equal=quantities_equal)
    raw = target.read_bytes()
    changes = [(b"permittivity='3.2'", b"permittivity='3.3'"),
               (b"Magnitude='1W'", b"Magnitude='2W'"),
               (b"DependencyObject('GeometryBodyOperation', 1100)", b"DependencyObject('GeometryBodyOperation', 999999)")]
    for index, (before, after) in enumerate(changes):
        assert before in raw
        altered = scratch / f'corrupt{index}.aedt'
        altered.write_bytes(raw.replace(before, after, 1))
        with pytest.raises(ValueError):
            exporter.verify(altered, model, result['selected_geometry'], quantities_equal)
