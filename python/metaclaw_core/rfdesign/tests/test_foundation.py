"""Independent boundary fixtures: physical identity, normalization and replay."""
from copy import deepcopy
from fractions import Fraction
import math
import subprocess
import sys

import pytest

from metaclaw_core import rfdesign as r, yaml_io
from metaclaw_core.rfdesign import beam, budget, conventions as c, physical, units as u, waves
from metaclaw_core.rfdesign.expressions import evaluate_expression, resolve_derived


def edit(project, op, key='edit'):
    request = {'expected_revision_id': project['revision']['design_revision_id'],
               'idempotency_key': key, 'operations': [op]}
    if op['op'] in ('set_phase_word', 'toggle_phase_bit', 'set_phase_bits'):
        request['expected_state_revision'] = project['operating_state']['state_revision']
    return r.apply_transaction(project, request)


def parameter(entity='ant_ch_05', value=.0011, scope='instance', name='patch_length'):
    return {'op': 'set_parameter', 'scope': scope, 'entity_id': entity,
            'parameter': name, 'value': {'value': value, 'unit': 'm'}}


@pytest.mark.parametrize('architecture', ['monolithic_on_die', 'single_die_aip'])
def test_generated_geometry_ports_and_architecture(architecture):
    p = r.create_project(architecture)
    assert r.validate_project(p) == []
    g = r.generate_physical(p)
    assert len(g['channel_map']) == 16
    assert physical.validate_port_map(g) == []
    assert g['connectivity_report']['status'] == 'pass'
    assert not g['connectivity_report']['complete']  # no concealed missing routes
    assert not g['connectivity_report']['is_foundry_lvs']
    assert g['ownership_report']['status'] == 'pass'
    assert g['ownership_report']['unresolved_boundary_ids']
    ports = [p for p in g['port_map']['ports'] if p.get('channel_id')]
    assert [p['channel_id'] for p in ports] == list(c.CHANNEL_IDS)
    patch = next(s for s in g['shapes'] if s['id'] == 'shape.ant_ch_05.patch')
    assert patch['layer_id'].startswith('die_' if architecture == 'monolithic_on_die' else 'pkg_')
    assert len(physical.geometry_manifest(g)['future_real_device_insertions']['component_ids']) == 32
    assert not r.reopen_bundle(r.dumps(r.export_bundle(p)))['issues']


def test_exact_channel_bit_orientation_and_conjugate_pair():
    bits = c.bits_from_word(1 << 5)
    assert bits == [0]*5 + [1] + [0]*10
    assert c.channel_index(1, 1) == 5
    assert c.row_column(5) == (1, 1)
    assert c.word_from_bits(bits) == 32
    d = u.SPEED_OF_LIGHT_M_S/60e9/2
    positions = beam.element_positions([d, d*1.1])
    assert positions[0] == pytest.approx((-1.5*d, -1.65*d))
    assert positions[5] == pytest.approx((-.5*d, -.55*d))
    theta, phi = .37, .61
    af = beam.array_factor(bits, positions, 60e9, theta, phi)
    opposite = beam.array_factor(bits, positions, 60e9, theta, phi + math.pi)
    assert opposite == pytest.approx(af.conjugate())
    phasors = beam.element_phasors(positions, 60e9, c.direction(theta, phi))
    seed = beam.steering_seed(positions, 60e9, theta, phi)
    assert sum(a*b for a, b in zip(phasors, seed)) == pytest.approx(16)


@pytest.mark.parametrize('word', [-1, 65536, True, 1.0, '32'])
def test_invalid_words(word):
    with pytest.raises(r.RfDesignError):
        c.bits_from_word(word)


def test_analytical_normalization_and_search_complement():
    p = r.create_project()
    request = {'target': {'theta_rad': 0., 'phi_rad': 0.},
               'grid': {'theta_count': 11, 'phi_count': 12}}
    result = r.evaluate_beam_analytical(p, request)
    assert [w['position_m'] for w in result['weights']] == r.generate_physical(p)['derived']['aperture_element_centres_m']
    assert result['metrics']['requested_direction']['response']['value']['value'] == 1
    assert result['metrics']['requested_direction']['array_factor_power_gain'] == 16
    assert not result['physical_rf_evidence']
    assert result['normalization']['not_reported'] == ['EIRP', 'realized gain', 'radiation efficiency', 'absolute field']
    search = r.search_binary_word_analytical(p, request)
    assert search['selected']['register_word'] == 0
    assert search['candidates_evaluated'] == 65536
    assert search['tie_count'] == 2
    assert p['operating_state']['register_word'] == 0


def test_instance_master_immutable_edits_and_staleness():
    p = r.create_project()
    before = deepcopy(p)
    g = r.generate_physical(p)
    result = edit(p, parameter())
    assert result['status'] == 'applied', result
    assert p == before
    new = result['project']
    assert result['affected_channel_ids'] == ['ch_05']
    assert new['design']['masters'] == p['design']['masters']
    assert not r.evidence_currency(new, g)['current']
    result = edit(new, parameter('master_radiator', .00115, 'master'), 'master')
    assert result['status'] == 'applied', result
    assert 'ch_05' not in result['affected_channel_ids']
    instance = next(i for i in result['project']['design']['instances'] if i['id'] == 'ant_ch_05')
    assert instance['overrides']['patch_length']['value'] == .0011
    state = edit(new, {'op': 'set_phase_word', 'word': 32}, 'word')['project']
    assert state['revision'] == new['revision']
    assert r.evidence_currency(state, r.generate_physical(new))['current']
    assert r.generate_physical(state)['shapes'] == r.generate_physical(new)['shapes']


def test_replay_order_and_corruption_rejection():
    p = r.create_project()
    for key, op in [('z-state', {'op': 'set_phase_word', 'word': 32}),
                    ('a-design', parameter()), ('x-state', {'op': 'set_phase_word', 'word': 64}),
                    ('b-design', {'op': 'rename_entity', 'entity_id': 'ant_ch_05', 'name': 'Test patch'})]:
        result = edit(p, op, key)
        assert result['status'] == 'applied', result
        p = result['project']
    exported = r.export_bundle(p)
    reopened = r.reopen_bundle(r.dumps(exported))
    assert reopened['issues'] == []
    assert reopened['project'] == p
    assert reopened['verification']['history_replayed']
    altered = deepcopy(exported)
    altered['physical_model']['shapes'][0]['bbox_grid'][0] += 1
    assert r.reopen_bundle(altered)['issues'][0]['code'] == 'GEOMETRY_REGENERATION_MISMATCH'
    altered = deepcopy(exported)
    altered['project']['idempotency'].pop('x-state')
    assert r.reopen_bundle(altered)['issues'][0]['code'] == 'HISTORY_REPLAY_MISMATCH'


def test_conflicts_replays_and_rejected_edits():
    p = r.create_project()
    result = edit(p, parameter())
    new = result['project']
    request = {'expected_revision_id': 'rev_0001', 'idempotency_key': 'edit', 'operations': [parameter()]}
    assert r.apply_transaction(new, request)['status'] == 'replayed'
    request['idempotency_key'] = 'other'
    assert r.apply_transaction(new, request)['status'] == 'conflict'
    request['expected_revision_id'] = 'rev_9000'
    assert r.apply_transaction(new, request)['status'] == 'conflict'
    for op in [parameter(value=-1), parameter(name='patch_lenght'),
               parameter(scope='master'), dict(parameter(), typo=1)]:
        assert edit(p, op)['status'] == 'rejected'
    assert edit(p, parameter(value=.005))['status'] == 'rejected'  # contacts/placement invalid


def test_port_return_short_and_duplicate_ownership():
    g = r.generate_physical(r.create_project())
    broken = deepcopy(g)
    broken['port_map']['ports'][1]['return_terminal_ids'] = []
    assert any(i['code'] == 'PORT_RETURN_MISSING' for i in physical.validate_port_map(broken))
    broken = deepcopy(g)
    shape = next(s for s in broken['shapes'] if s['kind'] == 'conductor_rectangle')
    short = deepcopy(shape)
    short['id'], short['net_id'] = 'deliberate_short', 'different_net'
    broken['shapes'].append(short)
    assert physical.check_connectivity(broken)['shorts']
    broken = deepcopy(g)
    broken['ownership'].append(deepcopy(broken['ownership'][0]))
    assert physical.check_ownership(broken)['duplicate_owners']


def test_units_exact_dimensions_and_semantics():
    assert (u.Q.of(50, 'ohm')*u.Q.of(1, 'pF')).has_dimension('time')
    assert (u.Q.of(1, 'nH')*u.Q.of(1, 'A')).has_dimension('magnetic_flux')
    assert (u.Q.of(1, 'S/m')*u.Q.of(1, 'V/m')).has_dimension('current_density')
    mu, epsilon = u.Q.of(u.VACUUM_PERMEABILITY_H_M, 'H/m'), u.Q.of(u.VACUUM_PERMITTIVITY_F_M, 'F/m')
    k = u.omega_from_frequency(u.Q.of(60, 'GHz'))*(mu*epsilon).sqrt()
    assert k.has_dimension('inverse_length')
    assert k.value == pytest.approx(2*math.pi*60e9/u.SPEED_OF_LIGHT_M_S)
    assert u.Q.of(2, 'sqrt(W)').abs2().has_dimension('power')
    assert u.dimension_of('power_wave_amplitude')[0] == Fraction(1, 2)
    for dim in u.DIMENSIONS:
        assert u.dimension_from_record(u.dimension_to_record(dim)) == u.DIMENSIONS[dim]
    assert u.Q.of(1, 'pF').value == 1e-12
    assert u.Q.of(1, 'nH').value == 1e-9
    cold, hot = u.Q.of(25, 'degC'), u.Q.of(70, 'degC')
    assert cold.value == 298.15
    assert (hot - cold).value == 45
    assert (hot - cold).kind == 'temperature_difference'
    assert u.db_from_power_ratio(2) == pytest.approx(3.0102999566)
    assert u.db_from_amplitude_ratio(2) == pytest.approx(6.0205999133)
    assert u.watts_from_dbm(10) == .01
    with pytest.raises(r.RfDesignError):
        u.Q.of(1, 'ohm') + u.Q.of(1, 'pF')
    with pytest.raises(r.RfDesignError):
        u.sin(u.Q.of(1, 'GHz'))
    with pytest.raises(r.RfDesignError):
        u.quantity(3, 'dB')


def test_source_mismatch_and_rms_radiation():
    # Independent circuit Ohm-law result for 2Vrms Thevenin, Zs=75+j20, Zl=35-j10.
    vs, zs, zl, z0 = 2., 75+20j, 35-10j, 50.
    gs, e, available = waves.thevenin_source(vs, zs, z0)
    solved = waves.solve_source_load(e, gs, waves.reflection_from_impedance(zl, z0))
    current = vs/(zs + zl)
    expected = abs(current)**2*zl.real
    assert solved['net_delivered_power_w'] == pytest.approx(expected)
    assert abs(e)**2 == pytest.approx(available*(1-abs(gs)**2))
    assert abs(e)**2 != pytest.approx(available)
    a, b = waves.power_waves(current*zl, current, z0)
    assert waves.net_power(a, b) == pytest.approx(expected)
    assert waves.radiation_intensity(1, 0) == pytest.approx(2*waves.radiation_intensity(1, 0, 'peak'))
    assert waves.efficiency(1, 0)[1] == 'invalid'
    assert waves.efficiency(-1, 2)[1] == 'invalid'
    assert waves.active_reflection(0, 1)[1] == 'unavailable'
    with pytest.raises(r.RfDesignError):
        waves.solve_source_load(1, 1, 0)


def test_budget_and_incomplete_coverage_cannot_pass():
    b = budget.branch_power_budget(5, distribution_excess_loss_db=4, phase_cell_loss_db=6,
                                   amplifier_gain_db=20, transition_loss_db=1.5)
    assert b['plane_power_dbm']['antenna_feed'] == pytest.approx(1.45880017344)
    assert budget.ideal_broadside_eirp(0, 4)['eirp_dbm'] == pytest.approx(28.0823996531)
    requirement = next(x for x in r.create_project()['system_spec']['requirements']
                       if x['metric'] == 'phase_cell_insertion_loss')
    sample = {'coverage_id': 'f1', 'value': 5., 'validity': 'valid'}
    assert budget.evaluate_requirement(requirement, [], ['f1', 'f2'])['outcome'] == 'not_evaluated'
    assert budget.evaluate_requirement(requirement, [sample], ['f1', 'f2'])['outcome'] == 'inconclusive'
    sample['value'] = 7.
    assert budget.evaluate_requirement(requirement, [sample], ['f1', 'f2'])['outcome'] == 'fail'


def test_malformed_labels_finite_yaml_and_cli_relocation(tmp_path):
    p = r.create_project()
    p['development_label'] = None
    assert r.validate_project(p)
    with pytest.raises(r.RfDesignError):
        r.dumps({'invalid': float('nan')})
    with pytest.raises(r.RfDesignError):
        r.loads('value: 1\nvalue: 2\n')
    output = tmp_path/'project.yaml'
    completed = subprocess.run([sys.executable, '-m', 'metaclaw_core.rfdesign', 'preset', '--out',
                                str(output)], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    project = yaml_io.read_yaml(output)
    assert r.validate_project(project) == []
    completed = subprocess.run([sys.executable, '-m', 'metaclaw_core.rfdesign', 'validate', '--project',
                                str(output)], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert yaml_io.loads(completed.stdout)['valid']


def test_scalar_ast_compilation_dimensions_cycles_and_no_execution():
    ref = lambda name: {'op': 'ref', 'id': name}
    ast = {'op': 'multiply', 'left': ref('R'), 'right': ref('C')}
    result = evaluate_expression(ast, {'R': u.Q.of(50, 'ohm'), 'C': u.Q.of(2, 'pF')})
    assert result.has_dimension('time') and result.value == pytest.approx(100e-12)
    with pytest.raises(r.RfDesignError, match='UNIT_MISMATCH'):
        evaluate_expression(dict(ast, op='add'), {'R': u.Q.of(50, 'ohm'), 'C': u.Q.of(2, 'pF')})
    with pytest.raises(r.RfDesignError, match='DERIVED_CYCLE'):
        resolve_derived({}, {'a': ref('b'), 'b': ref('a')})
    with pytest.raises(r.RfDesignError, match='UNSUPPORTED_EXPRESSION'):
        evaluate_expression({'op': 'eval', 'source': '__import__("os").system("false")'})
    with pytest.raises(r.RfDesignError, match='OUT_OF_DOMAIN'):
        evaluate_expression({'op': 'divide', 'left': ref('a'), 'right': ref('b')},
                             {'a': u.Q.of(1, 'V'), 'b': u.Q.of(0, 'A')})


def test_compilation_partial_readiness_determinism_and_native_blocks():
    p = r.create_project()
    a, b = r.compile_project(p), r.compile_project(p)
    assert a == b
    assert a['status'] == 'partially_ready'
    assert len(a['compiled_formulation']['catalog']) == 7
    assert a['compiled_formulation']['circuit_model'] is None
    nodes = {n['id']: n for n in a['analysis_plan']['nodes']}
    assert nodes['physical_model']['state'] == 'ready'
    for name in ('aperture_extraction', 'channel_state_models', 'loaded_state_solution', 'beam_codebook'):
        assert nodes[name]['state'] == 'blocked'
        assert not nodes[name]['execution_admitted']
    assert a['analysis_plan']['native_jobs_launched'] == 0
    assert r.loads(r.dumps(a)) == a
