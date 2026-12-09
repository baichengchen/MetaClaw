"""Independent native currents/powers and strict no-solve evidence rebinding."""
from copy import deepcopy
from pathlib import Path
import re

import numpy as np
import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.flexible_antenna.wire import WireNumericalError, build_wire_mesh, solve_wire
from metaclaw_solvers.flexible_antenna.wire_current_power import (
    current_center_error, current_mesh_error, parse_nec_current_power, upgraded_profile,
)
from metaclaw_solvers.flexible_antenna.wire_qualification import bind_wire_qualification

ROOT = Path(__file__).resolve().parents[4]
EVIDENCE = ROOT/'research/flexible-antenna/wire-current-power-20261005'


@pytest.fixture(scope='module')
def native_text():
    return (EVIDENCE/'nec-state-15/reference.out').read_text(encoding='utf-8')


def test_actual_native_full_sphere_is_independent_of_power_budget(native_text):
    result = parse_nec_current_power(native_text, build_wire_mesh(0), radiation_orders=(24, 48))
    assert result['segment_center_current_peak_a'].shape == (116,)
    assert result['radiation_angular_refinement_relative'] < .0005
    assert result['radiation_balance_relative'] < .001
    # Alter bookkeeping only: integration must still use the actual RP fields.
    changed = re.sub(r'(RADIATED POWER\s*=\s*)[+\-\d.Ee]+', r'\g<1>1.2345E-01', native_text)
    second = parse_nec_current_power(changed, build_wire_mesh(0), radiation_orders=(24, 48))
    assert second['radiated_power_w'] == result['radiated_power_w']
    assert second['radiation_budget_power_w'] != result['radiation_budget_power_w']


@pytest.mark.parametrize('mutation', ['missing_current', 'swapped_current', 'geometry', 'source_work', 'loss', 'angular_coverage', 'angular_order'])
def test_native_reference_rejects_mismatched_or_missing_evidence(native_text, mutation):
    text = native_text
    if mutation == 'missing_current':
        text = text.replace('CURRENTS AND LOCATION', 'REMOVED TABLE')
    elif mutation in ('swapped_current', 'geometry'):
        lines = text.splitlines()
        start = next(i for i, line in enumerate(lines) if 'CURRENTS AND LOCATION' in line)
        rows = [i for i in range(start+1, len(lines)) if re.match(r'\s+\d+\s+\d+\s+[-.\d]+\s+', lines[i])][:116]
        if mutation == 'swapped_current':
            lines[rows[0]], lines[rows[1]] = lines[rows[1]], lines[rows[0]]
        else:
            tokens = lines[rows[0]].split(); tokens[2] = '0.99'; lines[rows[0]] = ' '.join(tokens)
        text = '\n'.join(lines)
    elif mutation == 'source_work':
        text = re.sub(r'(INPUT POWER\s*=\s*)[+\-\d.Ee]+', r'\g<1>1.2345E-01', text)
    elif mutation == 'loss':
        text = re.sub(r'(STRUCTURE LOSS\s*=\s*)[+\-\d.Ee]+', r'\g<1>1.2345E-01', text)
    elif mutation == 'angular_coverage':
        text = text.replace('RADIATION PATTERNS', 'REMOVED', 1)
    else:
        text = text.replace('176.25', '175.25')
    with pytest.raises(WireNumericalError):
        parse_nec_current_power(text, build_wire_mesh(0), radiation_orders=(24, 48))


def test_current_metrics_retain_complex_phase_and_include_end_source_segments():
    # Identical triangular functions on different partitions integrate exactly.
    u1 = np.array([-1., 0., 1.]); c1 = np.array([1+2j])
    u2 = np.array([-1., -.5, 0., .5, 1.]); c2 = np.array([.5+1j, 1+2j, .5+1j])
    assert current_mesh_error(u1, c1, u2, c2) < 1e-15
    assert current_mesh_error(u1, 1j*c1, u2, c2) == pytest.approx(np.sqrt(2))
    assert current_mesh_error(u1, 1.01*c1, u2, c2) == pytest.approx(.01)
    mesh = build_wire_mesh(0)
    coefficients = np.ones(115, complex)
    centers = np.r_[.5, np.ones(114), .5].astype(complex)
    assert current_center_error(mesh, coefficients, centers) == 0
    for index in (0, 57, 115):
        altered = centers.copy(); altered[index] += 1j
        assert current_center_error(mesh, coefficients, altered) > 0


@pytest.fixture(scope='module')
def actual_flat():
    return solve_wire(0, [[0, .005, 0]])


def test_live_qualification_binds_all_current_coefficients_and_powers(actual_flat):
    bound = bind_wire_qualification(actual_flat)
    assert bound['qualified'] and bound['profile_id'].endswith('-current-power-v2')
    for key, value in [('current_coefficients_a', actual_flat['current_coefficients_a']*1.001),
                       ('radiated_power_w', actual_flat['radiated_power_w']*1.001)]:
        changed = dict(actual_flat, **{key:value})
        rejected = bind_wire_qualification(changed)
        assert not rejected['qualified'] and 'reproduce' in rejected['reason']


def test_flat_fields_cannot_be_substituted_for_actual_bent_currents():
    # Non-symmetric valid off-wire observations test saved-field identity only.
    points = np.array([[x, .003, z] for x in np.linspace(-.031,.025,7) for z in (-.019,.007,.026)])
    flat = solve_wire(0, points)
    bent = solve_wire(40, points)
    assert bind_wire_qualification(bent)['qualified']
    changed = dict(bent, e_v_per_m=flat['e_v_per_m'], h_a_per_m=flat['h_a_per_m'])
    rejected = bind_wire_qualification(changed)
    assert not rejected['qualified'] and 'saved fields' in rejected['reason']
    # Rigidly relabelled observation positions likewise cannot reuse fields.
    changed = dict(bent, points_m=points+np.array([.002,0,.001]))
    rejected = bind_wire_qualification(changed)
    assert not rejected['qualified'] and 'saved fields' in rejected['reason']


def test_complete_retained_evidence_produces_current_power_profile():
    profile = upgraded_profile(ROOT/'research/flexible-antenna/wire-qualification-20261005', EVIDENCE)
    assert profile == yaml_io.read_yaml(ROOT/'python/metaclaw_solvers/flexible_antenna/wire_qualification.yaml')
    assert len(profile['states']) == 31
    assert profile['reference_maxima']['current_relative'] < .02


def test_failed_missing_or_bookkeeping_only_gate_cannot_promote(monkeypatch):
    original_read = yaml_io.read_yaml
    prior = ROOT/'research/flexible-antenna/wire-qualification-20261005'
    actual = original_read(EVIDENCE/'qualification.yaml')
    for mutation in ('current', 'power', 'missing', 'angular'):
        changed = deepcopy(actual)
        if mutation == 'missing':
            changed['independent_comparisons'].pop()
        elif mutation == 'angular':
            changed['independent_comparisons'][0]['reference']['radiation_budget_is_integrated_far_field'] = True
        else:
            changed['independent_comparisons'][0]['errors']['current_relative' if mutation == 'current' else 'radiated_power_relative'] = .1
        monkeypatch.setattr(yaml_io, 'read_yaml', lambda path: changed if Path(path) == EVIDENCE/'qualification.yaml' else original_read(path))
        with pytest.raises(WireNumericalError):
            upgraded_profile(prior, EVIDENCE)
