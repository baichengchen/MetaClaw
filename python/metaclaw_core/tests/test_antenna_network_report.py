"""Software-only arithmetic and binding checks, not native RF evidence."""
from copy import deepcopy
import json
import math
from pathlib import Path

import pytest

from metaclaw_core.antenna_network_report import calculate_report, validate_report, create_report, QUANTITIES


def fixture():
    return json.loads((Path(__file__).parent/'fixtures/antenna-network-report-software.json').read_text())


@pytest.mark.parametrize('solver', ['harp_v1', 'witwin_maxwell', 'pngf', 'ansys_pyaedt'])
def test_all_recorded_solver_types_preserve_exact_arrays(solver):
    report = fixture(); report['source']['solver'] = solver
    before = deepcopy(report)
    accepted = validate_report(report, report['source'])
    rows = calculate_report(accepted)
    assert report == before and accepted == before
    assert [r['frequency_hz'] for r in rows] == report['source']['frequencies_hz']
    assert [[r['s11_real'], r['s11_imag']] for r in rows] == report['source']['s11']
    assert [[r['zin_real_ohm'], r['zin_imag_ohm']] for r in rows] == report['source']['impedance_ohm']
    result = {k:v for k,v in report['source'].items() if k not in ('job_id', 'settings')}
    assert create_report('a'*32, result, definition=report['definition']) == report


def test_undefined_values_and_unwrap_are_explicit_without_clamps():
    rows = calculate_report(fixture())
    assert rows[0]['s11_db'] is None and rows[0]['s11_phase_deg'] is None
    assert 's11_db:negative_infinity_at_zero' in rows[0]['flags']
    assert rows[0]['vswr'] == 1 and rows[0]['yin_real_s'] == .02
    assert rows[1]['s11_db'] == pytest.approx(-6.020599913279624)
    assert rows[1]['vswr'] == 3
    assert rows[2]['yin_real_s'] is None and rows[2]['vswr'] is None
    assert 'admittance:pole_at_zero_impedance' in rows[2]['flags']
    assert rows[3]['vswr'] is None and rows[3]['yin_real_s'] == 1e-308
    assert rows[4]['s11_magnitude'] == 1.1 and rows[4]['vswr'] is None
    assert rows[4]['flags'] == ['vswr:non_passive_reflection', 'impedance:negative_resistance']
    assert rows[5]['s11_phase_deg'] == pytest.approx(179)
    assert rows[6]['s11_phase_deg'] == pytest.approx(181)
    assert rows[7]['s11_phase_deg'] == pytest.approx(270)


def test_phase_unwrap_resets_at_zero_reflection():
    report = fixture(); report['source']['s11'][6] = [0, 0]
    assert calculate_report(report)[7]['s11_phase_deg'] == -90
    report = fixture(); report['definition']['unwrap_phase'] = False
    assert calculate_report(report)[6]['s11_phase_deg'] == pytest.approx(-179)


@pytest.mark.parametrize('field', ['job_id', 'scene', 'candidate', 's11', 'impedance_ohm', 'settings', 'evidence', 'solver'])
def test_same_named_but_changed_source_cannot_reopen(field):
    report = fixture(); other = deepcopy(report['source'])
    if field == 'scene': other[field]['name'] += ' changed'
    elif field == 'candidate': other[field]['id'] += '-changed'
    elif field in ('s11', 'impedance_ohm'): other[field][0][0] += .01
    elif field == 'settings': other[field] = {'duration_ns': 2}
    elif field == 'evidence': other[field]['native_run_id'] += '-changed'
    elif field == 'solver': other[field] = 'pngf'
    else: other[field] = 'b'*32
    with pytest.raises(ValueError, match='Report source differs'):
        validate_report(report, other)


@pytest.mark.parametrize('mutation', ['nan', 'missing', 'expression', 'schema', 'frequencies', 'executing', 'phase_boolean', 'unknown', 'cycle'])
def test_malformed_report_fails_closed(mutation):
    report = fixture()
    if mutation == 'nan': report['source']['s11'][0][0] = math.nan
    elif mutation == 'missing': report['source']['s11'].pop()
    elif mutation == 'expression': report['definition']['quantity'] = '__import__("os")'
    elif mutation == 'schema': report['schema'] += '0'
    elif mutation == 'frequencies': report['source']['frequencies_hz'][0] += 1
    elif mutation == 'executing': report['source']['evidence']['execution'] = 'running'
    elif mutation == 'phase_boolean': report['definition']['unwrap_phase'] = 1
    elif mutation == 'unknown': report['definition']['expression'] = 'arbitrary'
    else: report['source']['settings'] = report
    with pytest.raises(ValueError): validate_report(report)


def test_extreme_finite_input_never_exports_nonfinite_derived_values():
    report = fixture()
    report['source']['s11'][0] = [1.7976931348623157e308]*2
    report['source']['impedance_ohm'][0] = [5e-324, 0]
    row = calculate_report(report)[0]
    assert row['s11_magnitude'] is None and row['yin_real_s'] is None
    assert all(row[key] is None or math.isfinite(row[key]) for key in QUANTITIES)
    json.dumps(row, allow_nan=False)
