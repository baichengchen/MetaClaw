"""R6 preparation controls; synthetic arrays never qualify a physical fixture."""
import json
import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from metaclaw_solvers.circuit_engine import gates_r6 as gates
from metaclaw_solvers.circuit_engine import rfic_fixture_r6 as fixture
from metaclaw_solvers.circuit_engine.gates_r2 import ideal_network
from metaclaw_solvers.circuit_engine.netlist import parse, serialize, graph_identity
from metaclaw_solvers.circuit_engine.network import NetworkData, write_network


@pytest.fixture
def python_harp(request):
    import importlib.util

    try:
        present = importlib.util.find_spec('metaclaw_solvers.harp.antenna') is not None
    except ImportError:
        present = False
    if not present:
        counterpart = {
            'test_onchip_resource_projection_matches_native_field_counts': 'scene.rs',
        }.get(request.node.originalname, 'cpml_admission_parity.rs')
        pytest.skip('HARP-033: Python solver archived; covered by '
                    f'rust/metaclaw-harp/tests/{counterpart}')


@pytest.fixture(autouse=True)
def remove_owned_test_tree(tmp_path):
    yield
    target = tmp_path.resolve()
    if target.is_relative_to(tmp_path.parent.resolve()) and target != tmp_path.parent.resolve():
        shutil.rmtree(target)


def test_frozen_manifest_retains_real_stack_and_separates_physical_blockers():
    target = fixture.frozen_target()
    assert target['device']['model'] == 'npn13G2'
    assert target['device']['Nx'] == 4
    assert target['harmonic_count'] == 0
    assert target['temperature_c'] == 27.
    assert target['frequencies_hz'] == [58e9, 60e9, 62e9]
    assert target['tolerances'] == gates.requirements()['thresholds']
    assert target['physical_admission']['status'] == 'blocked'
    technology = target['stack']
    tm2 = next(r for r in technology['layers'] if r['name'] == 'TopMetal2')
    assert tm2['thickness_um'] == pytest.approx(3.)
    assert tm2['conductivity_S_m'] == 30.3e6
    assert target['technology']['separate_copper']['conductivity_s_m'] == 58e6
    assert target['technology']['separate_copper']['substrate'].startswith('vacuum')
    for citation in target['technology']['citations']:
        assert (gates.REPO/citation['path']).is_file()
        assert citation['line'] > 0


def test_layout_is_primary_and_schematic_follows_pin_mutation():
    layout = fixture.generate_layout()
    circuit = fixture.derive_circuit(layout)
    restored = parse(serialize(circuit))
    assert graph_identity(restored) == graph_identity(circuit)
    first = next(r for r in layout['parts'] if r['id'] == 'CIN')
    first['pins'][0]['net_id'] = 'changed_physical_pin'
    changed = fixture.derive_circuit(layout)
    capacitor = next(d for d in changed.devices if d.name == 'CIN')
    assert capacitor.pins[0] == 'changed_physical_pin'
    assert graph_identity(changed) != graph_identity(circuit)


@pytest.mark.parametrize('mutation', ['width', 'spacing', 'layer', 'duplicate', 'stack_z', 'pin_order'])
def test_declared_drc_subset_detects_mutation(mutation):
    layout = fixture.generate_layout()
    assert fixture.validate_layout(layout)['passed']
    if mutation == 'width':
        bounds = layout['conductors'][0]['bounds_um']
        bounds[3] = bounds[2]+.01
    elif mutation == 'spacing':
        layout['conductors'][1]['bounds_um'] = layout['conductors'][0]['bounds_um'].copy()
    elif mutation == 'layer':
        layout['conductors'][0]['layer'] = 'invented_copper_in_ihp'
    elif mutation == 'duplicate':
        layout['conductors'][1]['id'] = layout['conductors'][0]['id']
    elif mutation == 'stack_z':
        layout['conductors'][0]['bounds_um'][4] += .1
    else:
        transistor = next(p for p in layout['parts'] if p['kind'] == 'X')
        transistor['pins'][0], transistor['pins'][1] = transistor['pins'][1], transistor['pins'][0]
    drc = fixture.validate_layout(layout)
    assert not drc['passed']
    assert drc['violation_count'] > 0
    assert drc['physical_layout_sealed'] is False


@pytest.mark.parametrize('mutation', ['swap', 'reference', 'zref', 'missing', 'duplicate'])
def test_mapping_detects_wrong_physical_boundary(mutation):
    layout = fixture.generate_layout()
    proposal = fixture.port_mapping(layout)
    assert proposal['passed']
    assert proposal['permutation_max_error'] <= 1e-12
    assert proposal['permutation']['negative_control_detected']
    assert proposal['native_em_binding_verified'] is False
    if mutation == 'swap':
        layout['ports'][0]['positive_net'], layout['ports'][1]['positive_net'] = (
            layout['ports'][1]['positive_net'], layout['ports'][0]['positive_net'])
    elif mutation == 'reference':
        layout['ports'][0]['negative_net'] = 'b'
    elif mutation == 'zref':
        layout['ports'][0]['zref_ohm'] = 75.
    elif mutation == 'missing':
        layout['ports'].pop()
    else:
        layout['ports'][1]['positive_net'] = layout['ports'][0]['positive_net']
    with pytest.raises(ValueError):
        fixture.port_mapping(layout)


def test_exports_are_frozen_and_never_overwritten(tmp_path):
    out = fixture.export_fixture(tmp_path)
    assert set(('TARGET_MANIFEST.json', 'PHYSICAL_LAYOUT.json', 'PORT_MAPPING.json',
                'DRC_PROPOSAL.json', 'DERIVED_SCHEMATIC.cir')).issubset(out['paths'])
    with pytest.raises(FileExistsError):
        fixture.export_fixture(tmp_path)


def accepted_status():
    return {'gates': {'G-XCHECK': {'status': 'pass', 'checks': {'xc.test': {'status': 'pass'}},
                                  'reviews': [{'verdict': 'accepted'}]}}}


@pytest.mark.parametrize('mutation', ['missing', 'unreviewed', 'failed_check', 'rejected', 'not_run'])
def test_xcheck_admission_does_not_trust_unaccepted_artifact(mutation):
    status = accepted_status()
    assert gates.require_xcheck(status)['status'] == 'pass'
    row = status['gates']['G-XCHECK']
    if mutation == 'missing':
        status['gates'] = {}
    elif mutation == 'unreviewed':
        row['reviews'] = []
    elif mutation == 'failed_check':
        row['checks']['xc.test']['status'] = 'fail'
    elif mutation == 'rejected':
        row['reviews'][0]['verdict'] = 'rejected'
    else:
        row['status'] = 'not_run'
    with pytest.raises(gates.DependencyMissing, match='G-XCHECK_ACCEPTED_ARTIFACT_REQUIRED'):
        gates.require_xcheck(status)


def test_bias_only_inventory_and_rf_proposals_never_admit_device(tmp_path, monkeypatch):
    # Only coordinator-applied rf_admissions records admit (detailed scope tests: test_gates_r6_admission.py).
    target = fixture.frozen_target()
    path = tmp_path/'raw.txt'; path.write_text('synthetic admission receipt')
    monkeypatch.setattr(gates, 'REPO', tmp_path)
    record = dict(device='npn13G2', rf_admitted=True, corner=target['corner'],
        temperature_c=target['temperature_c'], band_hz=[58e9, 62e9], bias=target['bias'], evidence=['raw.txt'])
    record.update({k:target['device'][k] for k in ('pdk_id','pdk_revision','model_library','model_library_bytes')})
    for pdk in ({'rf_admission_records': [record]},
                {'verified_devices': [{'device': 'npn13G2', 'status': 'verified'}], 'rf_admission_proposals': [record]},
                {'rf_admissions': []},
                {'rf_admissions': [{**record, 'rf_admitted': False}]}):
        with pytest.raises(gates.DependencyMissing, match='RF_DEVICE_ADMISSION_REQUIRED'):
            gates.admitted_device(pdk, target)


def test_every_declared_check_emitted_and_missing_prerequisites_block(tmp_path):
    target = fixture.frozen_target(); layout = fixture.generate_layout(target)
    suite = gates.R6Suite(tmp_path, target, layout, {'gates': {}})
    suite.pdk = {'rf_admissions': []}  # exercise the RF-device blocker independently of the repository record
    # pytest's basetemp is inside the checkout, as required by the lane.
    suite.execute()
    assert tuple(c['id'] for c in suite.checks) == gates.CHECK_IDS
    assert suite.checks[0]['status'] == 'pass'
    assert all(c['status'] == 'blocked' and c['value'] is None for c in suite.checks[1:])
    assert any('RF_DEVICE_ADMISSION_REQUIRED' in c['detail'] for c in suite.checks)
    assert any('G-XCHECK_ACCEPTED_ARTIFACT_REQUIRED' in c['detail'] for c in suite.checks)
    assert not list(tmp_path.glob('*.failure.txt'))


@pytest.mark.parametrize('mutation', ['future', 'threshold', 'missing'])
def test_target_freeze_detects_changed_contract(mutation, tmp_path):
    target = fixture.frozen_target()
    if mutation == 'future':
        target['created_at'] = '2099-01-01T00:00:00.000+00:00'
    elif mutation == 'threshold':
        target['tolerances']['r6.passive_em_convergence'] = 'looser after observation'
    else:
        target.pop('reference_planes')
    suite = gates.R6Suite(tmp_path, target, fixture.generate_layout(), {})
    with pytest.raises(ValueError):
        suite.target_frozen()


def network(delta=0.):
    source = ideal_network()
    return NetworkData(source.frequency_hz, source.scattering+delta, source.ports, source.reference_ohms,
                       reference_plane=source.reference_plane, provenance={'source_engine': 'synthetic-control'})


def test_mesh_ladder_uses_full_complex_finest_change_and_needs_three_levels():
    result = gates.convergence_metrics([network(.006j), network(.002j), network()], [100, 800, 6400])
    assert result['finest_max_complex_s_change'] == pytest.approx(.002)
    bad = gates.convergence_metrics([network(.02j), network(.015j), network()], [100, 800, 6400])
    assert bad['finest_max_complex_s_change'] > .01
    with pytest.raises(ValueError, match='three'):
        gates.convergence_metrics([network(), network()], [100, 800])
    with pytest.raises(ValueError, match='increasing'):
        gates.convergence_metrics([network()]*3, [100, 100, 200])


@pytest.mark.parametrize('mutation', ['phase', 'order', 'plane', 'reference', 'frequency'])
def test_independent_em_comparison_detects_definition_and_complex_response_mismatch(mutation):
    a = network()
    assert gates.compare_networks(a, network()) == 0.
    if mutation == 'phase':
        assert gates.compare_networks(a, network(.025j)) > .02
        return
    kwargs = dict(frequency_hz=a.frequency_hz, scattering=a.scattering, ports=a.ports,
                  reference_ohms=a.reference_ohms, reference_plane=a.reference_plane,
                  provenance={'source_engine': 'independent synthetic'})
    if mutation == 'order': kwargs['ports'] = a.ports[::-1]
    if mutation == 'plane': kwargs['reference_plane'] = ('wrong plane', a.reference_plane[1])
    if mutation == 'reference': kwargs['reference_ohms'] = [50., 75.]
    if mutation == 'frequency': kwargs['frequency_hz'] = a.frequency_hz+1.
    with pytest.raises(ValueError, match='mismatch'):
        gates.compare_networks(a, NetworkData(**kwargs))


def circuit_arrays():
    s = np.array([[[.1, .02], [2., .1]]]*3, dtype=np.complex128)
    v = np.sqrt(50.)*(np.eye(2)[None]+s)
    i = (np.eye(2)[None]-s)/np.sqrt(50.)
    return dict(voltage_ngspice=v, current_ngspice=i, voltage_xyce=v.copy(), current_xyce=i.copy(),
                dc_node_voltage_v=np.array([1.]), dc_branch_current_a=np.array([.001, .001]),
                gain=np.array([2+.1j]*3), independent_gain=np.array([2+.1j]*3))


def test_circuit_baseline_detects_kcl_phase_and_incomplete_columns():
    a = circuit_arrays()
    reference = gates.baseline_metrics(a, ['x'], [('0', 'x'), ('x', '0')], [50., 50.])
    assert reference['dc_kcl_scaled_residual'] == 0.
    assert reference['max_complex_s_delta'] == 0.
    a['dc_branch_current_a'][0] *= 1.1
    assert gates.baseline_metrics(a, ['x'], [('0', 'x'), ('x', '0')], [50., 50.])['dc_kcl_scaled_residual'] > 1e-8
    a = circuit_arrays(); a['voltage_xyce'] *= np.exp(.1j)
    assert gates.baseline_metrics(a, ['x'], [('0', 'x'), ('x', '0')], [50., 50.])['max_complex_s_delta'] > .01
    a = circuit_arrays(); a['voltage_xyce'] = a['voltage_xyce'][:, :, :1]
    with pytest.raises(ValueError, match='two-port'):
        gates.baseline_metrics(a, ['x'], [('0', 'x'), ('x', '0')], [50., 50.])


def test_cosim_uses_independent_complex_gain_and_reports_stability():
    a = circuit_arrays(); result = gates.cosim_metrics(a, [50., 50.])
    assert result['gain_relative_error'] == 0.
    assert result['max_complex_s_delta'] == 0.
    assert len(result['rollet_k']) == 3 and all(result['unconditionally_stable'])
    a['gain'] *= 1.02j
    assert gates.cosim_metrics(a, [50., 50.])['gain_relative_error'] > .01
    a = circuit_arrays(); a['voltage_xyce'] *= 1.1
    assert gates.cosim_metrics(a, [50., 50.])['max_complex_s_delta'] > .01


def fields():
    return dict(accepted_w=np.ones(3), radiated_w=np.full(3,.8), dissipated_w=np.full(3,.2),
                gain=np.full(3,2.), realized_gain=np.full(3,1.92), s11=np.full(3,.2+0j))


@pytest.mark.parametrize('mutation', ['balance', 'realized', 'negative', 'nan', 'zero'])
def test_field_validity_detects_power_and_gain_errors(mutation):
    a = fields(); good = gates.field_metrics(a)
    assert good['power_balance_relative_error'] < 1e-15
    assert good['realized_gain_relative_error'] < 1e-15
    np.testing.assert_allclose(good['radiation_efficiency'], .8)
    if mutation == 'balance':
        a['radiated_w'] *= 1.1
        assert gates.field_metrics(a)['power_balance_relative_error'] > .01
    elif mutation == 'realized':
        a['realized_gain'] *= 1.1
        assert gates.field_metrics(a)['realized_gain_relative_error'] > .01
    else:
        key, value = {'negative':('dissipated_w',-.1), 'nan':('gain',np.nan), 'zero':('accepted_w',0.)}[mutation]
        a[key][0] = value
        with pytest.raises(ValueError):
            gates.field_metrics(a)


def test_cost_case_contains_all_authored_solids_and_real_dielectrics():
    layout = fixture.generate_layout()
    cases = [fixture.passive_case(layout, level=k) for k in range(3)]
    cells = [np.prod([len(a)-1 for a in c['scene']['mesh']['axes_m'].values()]) for c in cases]
    assert cells[0] < cells[1] < cells[2]
    assert cells[1] <= 300_000
    for c in cases:
        assert {m['id'] for m in c['scene']['conductors']} == {m['id'] for m in layout['conductors']}
        assert {d['material_id'] for d in c['scene']['dielectrics']} == {
            'mat.Substrate', 'mat.EPI', 'mat.SiO2', 'mat.Passive'}
        assert c['cost_probe']['physical_evidence'] is False
        for axis in c['scene']['mesh']['axes_m'].values():
            assert np.all(np.diff(axis) > 0)
    with pytest.raises(ValueError):
        fixture.passive_case(layout, level=3)


def test_evidence_binding_and_exports_fail_closed(tmp_path):
    layout = fixture.generate_layout(); target = layout['target']
    suite = gates.R6Suite(tmp_path, target, layout, accepted_status())
    suite.prerequisites = lambda: None
    suite.physical = lambda: None
    with pytest.raises(gates.DependencyMissing, match='RAW_EVIDENCE_REQUIRED'):
        suite.receipt('exports')
    suite.evidence = {'schema':'metaclaw.r6-evidence/1', 'target_manifest':target, 'layout':layout, 'exports':{}}
    assert suite.receipt('exports') == {}
    suite.evidence['layout'] = {**layout, 'physical_layout_sealed':True}
    with pytest.raises(ValueError, match='exact frozen'):
        suite.receipt('exports')
    with pytest.raises(ValueError, match='existing file under'):
        suite.evidence_path(gates.REPO/'README.md')


def test_changing_admission_label_cannot_seal_unrouted_layout(tmp_path):
    layout = fixture.generate_layout()
    layout['target']['physical_admission']['status'] = 'admitted'
    suite = gates.R6Suite(tmp_path, layout['target'], layout, {})
    with pytest.raises(gates.DependencyMissing, match='PHYSICAL_STACK_AND_TRANSITION_REQUIRED'):
        suite.physical()


def test_native_evidence_needs_locked_frequency_coverage_and_references(tmp_path):
    layout = fixture.generate_layout(); suite = gates.R6Suite(tmp_path, layout['target'], layout, {})
    path = tmp_path/'arrays.npz'
    suite.evidence_path = lambda value: path
    np.savez(path, frequency_hz=[58e9,60e9,62e9], gain=np.ones(2))
    with pytest.raises(ValueError, match='frequency coverage'):
        suite.arrays({'arrays':'synthetic'})
    assert suite.reference_ohms({'reference_ohms':[50.,50.]}) == [50.,50.]
    with pytest.raises(ValueError, match='reference impedances'):
        suite.reference_ohms({'reference_ohms':[50.,75.]})


@pytest.mark.parametrize(('allocation', 'projection'), [
    ('numpy_unique_bytes', 'estimated_numpy_bytes'),
    ('direct_dynamic_reserved_bytes', 'estimated_rust_direct_dynamic_reserved_bytes'),
])
def test_projection_distinguishes_measured_horizon_and_conditional_full_cost(allocation, projection):
    layout = fixture.generate_layout()
    measured = [dict(level=0, cells=10353, time_steps=1024, solve_seconds=1., **{allocation: 1000000})]
    result = gates.project_cost(layout, measured, 1e-12, planning_horizon_s=200e-12)
    assert result['scope'] == 'COST_PROBE_ONLY_NOT_R6_EVIDENCE'
    assert result['planning_assumptions']['independent_excitation_columns'] == 2
    assert result['projected_planning_ladder_seconds'] > 399*result['projected_one_excitation_ladder_seconds']
    assert result['three_level_projection'][-1]['measured'] is False
    assert result['three_level_projection'][0][projection] == 1000000
    assert ('estimated_numpy_bytes' in result['three_level_projection'][0]) == (allocation == 'numpy_unique_bytes')


def test_rust_cost_probe_refuses_over_budget_before_launch(tmp_path):
    from metaclaw_solvers.circuit_engine import r6_cost
    case = fixture.passive_case(fixture.generate_layout(), level=0)
    case['resource']['required_time_steps_per_forward'] = 5001
    with pytest.raises(MemoryError, match='5000 steps'):
        r6_cost.run_level(tmp_path/'no-worker', tmp_path, case)


def test_native_engine_warning_or_dialect_swap_never_admitted(tmp_path):
    layout = fixture.generate_layout(); suite = gates.R6Suite(tmp_path, layout['target'], layout, {})
    suite.evidence_path = lambda path: Path(path)
    receipt = dict(state='accepted', temperature_c=27., corner='hbt_typ', raw=['retained.log'],
                   model_files=[{'path':'external-model.lib', 'bytes':100, 'revision':'test-input'}])
    row = dict(native_receipts=[{**receipt, 'engine':'ngspice-47'}, {**receipt, 'engine':'Xyce'}])
    suite.native_receipts(row, ['ngspice-47','Xyce'])
    row['native_receipts'][1]['state'] = 'failed'
    with pytest.raises(gates.DependencyMissing, match='NATIVE_RECEIPTS_REQUIRED'):
        suite.native_receipts(row, ['ngspice-47','Xyce'])
    row['native_receipts'][1] = {**receipt, 'engine':'Xyce', 'model_files':[{'path':'different-dialect.lib'}]}
    with pytest.raises(ValueError, match='same model files'):
        suite.native_receipts(row, ['ngspice-47','Xyce'])


def test_exports_check_validates_primary_view_and_actual_graph_crosslinks(tmp_path):
    layout = fixture.generate_layout(); target = layout['target']
    mapping = fixture.port_mapping(layout)
    suite = gates.R6Suite(tmp_path, target, layout, {})
    suite.evidence_path = lambda p: Path(p)
    row = dict(fabrication_grade=False, port_to_nodes=mapping['port_to_nodes'])
    content = {'geometry':layout, 'port_mapping':mapping, 'raw_evidence':[],
        'ui_data':dict(primary_view='physical_layout', secondary_view='schematic',
                       net_port_crosslinks=mapping['pin_links'])}
    for key, value in content.items():
        row[key] = str(tmp_path/(key+'.json'))
        Path(row[key]).write_text(json.dumps(value))
    row['netlist'] = str(tmp_path/'derived.cir')
    Path(row['netlist']).write_text(serialize(fixture.derive_circuit(layout)))
    network = NetworkData(np.array(target['frequencies_hz']), np.zeros((3,2,2), dtype=np.complex128),
        tuple(mapping['ports']), np.array(mapping['zref_ohm']),
        reference_plane=tuple(p['plane'] for p in mapping['reference_planes']),
        provenance={'source_engine':'synthetic export control', 'geometry_identity':layout['id']})
    row['sparameters'] = str(write_network(tmp_path/'network.json', network))
    suite.receipt = lambda section: row
    assert suite.exports()[0] is True
    content['ui_data']['primary_view'] = 'schematic'
    Path(row['ui_data']).write_text(json.dumps(content['ui_data']))
    assert suite.exports()[0] is False
    changed = fixture.generate_layout(target)
    changed['parts'][1]['pins'][0]['net_id'] = 'different_net'
    Path(row['netlist']).write_text(serialize(fixture.derive_circuit(changed)))
    with pytest.raises(ValueError, match='crosslinks'):
        suite.exports()


def onchip_module():
    from metaclaw_solvers.circuit_engine import rfic_onchip_antenna
    return rfic_onchip_antenna


def sync_onchip_flat_exports(layout):
    layout['conductors'] = [dict(r, block_id=b['id']) for b in layout['blocks'].values()
                            for r in b['conductors']]
    layout['ports'] = [dict(p, block_id=b['id']) for b in layout['blocks'].values()
                       for p in b['ports']]


def test_onchip_target_keeps_retained_metals_and_copper_missing_inputs_separate():
    chip = onchip_module(); target = fixture.frozen_onchip_target()
    assert target['fixture_id'] == chip.FIXTURE_ID != fixture.FIXTURE_ID
    assert fixture.frozen_target()['fixture_id'] == fixture.FIXTURE_ID
    assert target['backend_id'] == 'harp_v1'
    assert target['tolerances'] == gates.requirements()['thresholds']
    metals = {r['name']: r for r in target['stack']['layers']}
    assert metals['TopMetal2']['conductivity_S_m'] == 30.3e6
    assert metals['TopMetal1']['conductivity_S_m'] == 27.8e6
    assert target['stack'] == target['technology']['stack']
    assert 'separate_copper' not in target['technology']
    assert target['copper_variant']['status'] == 'blocked'
    assert tuple(target['copper_variant']['missing_inputs']) == chip.COPPER_MISSING
    assert target['copper_variant']['retained_vacuum_coupon_is_transition'] is False
    assert target['antenna']['radiating_geometry_present'] is True
    assert target['antenna']['physical_performance_admitted'] is False
    assert target['matching']['physical_values_extracted'] is False
    assert target['matching']['qualified'] is False
    assert 'input_c_f' not in target['matching'] and 'input_l_h' not in target['matching']


@pytest.mark.parametrize('mutation', ['width', 'spacing', 'conductivity', 'height', 'layer',
    'volume', 'duplicate', 'pin_order', 'model', 'instance', 'port_reference', 'missing_block',
    'flat_export', 'stack', 'port_disconnect'])
def test_onchip_structural_controls_detect_physical_mutations(mutation):
    chip = onchip_module(); layout = fixture.generate_onchip_layout()
    assert fixture.validate_layout(layout)['passed']
    antenna = layout['blocks']['antenna']; metal = antenna['conductors'][0]
    if mutation == 'width':
        metal['bounds_um'][3] = metal['bounds_um'][2]+1.
    elif mutation == 'spacing':
        antenna['conductors'][1]['bounds_um'][1] = metal['bounds_um'][0]-1.
    elif mutation == 'conductivity':
        metal['conductivity_s_m'] = 58e6
    elif mutation == 'height':
        metal['bounds_um'][4] += .1
    elif mutation == 'layer':
        metal['layer'] = 'invented_copper'
    elif mutation == 'volume':
        metal['bounds_um'][1] = metal['bounds_um'][0]
    elif mutation == 'duplicate':
        antenna['conductors'][1]['id'] = metal['id']
    elif mutation == 'pin_order':
        pins = layout['parts'][0]['pins']; pins[0], pins[1] = pins[1], pins[0]
    elif mutation == 'model':
        layout['parts'][0]['model'] = 'unadmitted_device'
    elif mutation == 'instance':
        layout['parts'][0]['parameters'][0][1] = 99
    elif mutation == 'port_reference':
        antenna['ports'][0]['negative_net'] = 'wrong_return'
    elif mutation == 'missing_block':
        layout['blocks'].pop('input_match')
    elif mutation == 'stack':
        for stack in (layout['target']['stack'], layout['target']['technology']['stack']):
            next(r for r in stack['layers'] if r['name'] == 'TopMetal2')['conductivity_S_m'] = 58e6
    elif mutation == 'port_disconnect':
        metal['bounds_um'][0] += 20.
    sync_onchip_flat_exports(layout)
    if mutation == 'flat_export':
        layout['conductors'][0]['bounds_um'] = [0., 1., 0., 1., 0., 1.]
    drc = fixture.validate_layout(layout)
    assert not drc['passed'], mutation
    assert drc['violation_count'] > 0
    assert drc['physical_layout_sealed'] is False
    with pytest.raises(ValueError):
        fixture.port_mapping(layout)


def test_onchip_mapping_and_export_remain_unsealed_and_immutable(tmp_path):
    chip = onchip_module(); target = fixture.frozen_onchip_target()
    layout = fixture.generate_layout(target)
    assert layout['fixture_id'] == chip.FIXTURE_ID
    assert layout['coordinate_system'].startswith('each block')
    mapping = fixture.port_mapping(layout)
    assert len(mapping['ports']) == 5
    assert len(set(mapping['ports'])) == len(mapping['ports'])
    assert mapping['passed'] and mapping['permutation_max_error'] <= 1e-12
    assert mapping['permutation']['negative_control_detected']
    assert mapping['native_em_binding_verified'] is False
    output = fixture.export_onchip_fixture(tmp_path, target)
    before = {name: Path(path).read_bytes() for name,path in output['paths'].items()}
    assert json.loads(before['PHYSICAL_LAYOUT.json']) == output['layout']
    assert graph_identity(parse(before['DERIVED_SCHEMATIC.cir'].decode('ascii'))) == graph_identity(
        fixture.derive_circuit(output['layout']))
    with pytest.raises(FileExistsError):
        fixture.export_onchip_fixture(tmp_path, target)
    assert before == {name: Path(path).read_bytes() for name,path in output['paths'].items()}
    with pytest.raises(ValueError, match='Legacy access cost probe'):
        fixture.passive_case(layout)


def test_onchip_proposal_cannot_upgrade_r6_measurements(tmp_path):
    layout = fixture.generate_onchip_layout(); target = layout['target']
    suite = gates.R6Suite(tmp_path, target, layout, {'gates': {}})
    suite.execute()
    assert tuple(c['id'] for c in suite.checks) == gates.CHECK_IDS
    assert suite.checks[0]['status'] == 'pass'
    assert all(c['status'] == 'blocked' and c['value'] is None for c in suite.checks[1:])
    assert not list(tmp_path.glob('*.failure.txt'))
    target['physical_admission'] = {'status': 'admitted', 'reasons': []}
    with pytest.raises(gates.DependencyMissing):
        suite.physical()


@pytest.mark.parametrize('block_name', ['antenna', 'input_match', 'output_match'])
def test_onchip_scene_preserves_stack_and_all_conformal_physical_planes(block_name):
    chip = onchip_module(); block = chip.block_specs()[block_name]
    cases = [chip.build_case(block_name, level=level) for level in (0,1,2)]
    cells = []
    for case in cases:
        scene = case['scene']; axes = {a: np.asarray(v) for a,v in scene['mesh']['axes_m'].items()}
        cells.append(np.prod([len(v)-1 for v in axes.values()]))
        assert all(np.all(np.diff(v) > 0) for v in axes.values())
        assert chip.exterior_admission(case)['admitted']
        assert case['cost_probe']['physical_evidence'] is False
        assert scene['frequencies_hz'] == [58e9,60e9,62e9]
        assert {r['material_id'] for r in scene['dielectrics']} == {'Substrate','EPI','SiO2','Passive'}
        assert {r['id'] for r in scene['conductors']} == {r['id'] for r in block['conductors']}
        materials = {r['id']: r for r in scene['materials']}
        for source, solid in zip(block['conductors'], scene['conductors']):
            np.testing.assert_allclose(solid['bounds_m'], np.asarray(source['bounds_um'])*1e-6,
                                       rtol=0, atol=1e-15)
            assert solid['constitutive_model'] == 'finite_conductivity'
            assert materials[solid['material_id']]['loss']['sigma_s_m'] == source['conductivity_s_m']
        bounds = [r['bounds_m'] for r in scene['conductors']]
        bounds += [p['sheet_bounds_m'] for p in scene['ports']]
        for bound in bounds:
            for q,axis in enumerate(axes.values()):
                for value in bound[2*q:2*q+2]:
                    assert np.min(abs(axis-value)) <= 1e-15
        for p in scene['ports']:
            for point in p['integration_line_m']:
                for q,axis in enumerate(axes.values()):
                    assert np.min(abs(axis-point[q])) <= 1e-15
    assert cells[0] < cells[1] < cells[2]
    assert cases[0]['resource']['dt_seconds'] > cases[-1]['resource']['dt_seconds']
    for driven,p in enumerate(block['ports']):
        assert chip.build_case(block_name, driven=driven)['scene']['ports'][0]['id'] == p['id']
    with pytest.raises(ValueError):
        chip.build_case(block_name, driven=len(block['ports']))


@pytest.mark.parametrize('mutation', ['few_layers', 'thin_shell', 'clearance', 'shift', 'kappa'])
def test_onchip_exterior_rule_rejects_underresolved_or_unqualified_boundary(mutation):
    chip = onchip_module(); case = chip.build_case('antenna')
    assert chip.exterior_admission(case)['admitted']
    mesh = case['scene']['mesh']
    if mutation == 'few_layers':
        mesh['pml_cells'] = 2
    elif mutation == 'thin_shell':
        n = mesh['pml_cells']; axis = mesh['axes_m']['x']; interface = axis[n]
        axis[:n] = np.linspace(interface-100e-6, interface, n+1)[:-1].tolist()
    elif mutation == 'clearance':
        n = mesh['pml_cells']; interface = mesh['axes_m']['x'][n]
        case['scene']['conductors'][0]['bounds_m'][0] = interface+1e-6
    elif mutation == 'shift':
        case['numerical_boundary']['pml_profile']['alpha_max'] = 2*np.pi*60e9
    else:
        case['numerical_boundary']['pml_profile']['kappa_max'] = 2.
    refused = chip.exterior_admission(case)
    assert not refused['admitted'] and refused['reasons']


def test_onchip_rust_planner_preserves_refusal_and_dense_buffer_inventory():
    chip = onchip_module()
    case = chip.build_case('antenna')
    case['scene']['mesh']['axes_m']['x'] = np.asarray(case['scene']['mesh']['axes_m']['x'])
    assert chip.exterior_admission(case)['admitted']
    case['numerical_boundary']['pml_profile']['grading_order'] = np.inf
    assert chip.exterior_admission(case)['reasons'] == ['invalid_profile_settings']
    del case['numerical_boundary']['pml_profile']['grading_order']
    with pytest.raises(KeyError, match='grading_order'):
        chip.exterior_admission(case)

    inventory = dict(native_static=115, native_dynamic=928, corrected_dft=256,
                     diagnostic_history_and_phase=560, profiles_and_small_buffers=1048576)
    plan = chip._cuda_resource_estimate(3, 5, 7, frequencies=2)
    assert plan['inventory_bytes'] == inventory
    assert plan['inventory_total_bytes'] == sum(inventory.values())
    assert plan['estimated_device_bytes'] == 2*sum(inventory.values()) + 2**30
    with pytest.raises(ValueError, match='counts must be positive'):
        chip._cuda_resource_estimate(3, 0, 7, frequencies=2)
    with pytest.raises(RuntimeError, match='resource byte inventory overflow'):
        chip._cuda_resource_estimate(2**63, 5, 7, frequencies=2)


def test_onchip_pi_extraction_recovers_lossy_symmetric_network_and_rejects_invalid_inputs():
    chip = onchip_module(); f = np.asarray(chip.FREQUENCIES)
    r,l,g,c = 1.5, 60e-12, 2e-4, 8e-15
    scattering = []
    for frequency in f:
        ys = 1/(r+2j*np.pi*frequency*l); yp = g+2j*np.pi*frequency*c
        y = np.array([[ys+yp,-ys],[-ys,ys+yp]], dtype=np.complex128)
        scattering.append(np.linalg.solve(np.eye(2)+50*y, np.eye(2)-50*y))
    result = chip.pi_extraction(scattering)
    for key,value in [('series_r_ohm',r),('series_l_h',l),('input_shunt_g_s',g),
                      ('input_shunt_c_f',c),('output_shunt_g_s',g),('output_shunt_c_f',c)]:
        np.testing.assert_allclose(result[key],value,rtol=1e-11,atol=abs(value)*1e-11)
    for invalid in (np.zeros((2,2,2)), np.full((3,2,2),np.nan), np.zeros((3,2,2))):
        with pytest.raises(ValueError):
            chip.pi_extraction(invalid)
    with pytest.raises(ValueError):
        chip.pi_extraction(scattering, [58e9,np.nan,62e9])


@pytest.mark.usefixtures('python_harp')
def test_onchip_resource_projection_matches_native_field_counts():
    from metaclaw_solvers.harp.antenna import compile_scene
    chip = onchip_module()
    mesh = compile_scene(chip.build_case('input_match'))
    row = chip.ladder_plan('input_match')[0]
    assert row['electric_states'] == mesh.ne
    assert row['magnetic_states'] == mesh.nh


def test_onchip_refreeze_rejects_missing_or_wrong_geometry_matching_evidence(tmp_path):
    chip = onchip_module()
    with pytest.raises(ValueError, match='retained native raw network'):
        chip.frozen_target({'input_match': {'series_l_h': [1e-10]*3}})
    path=tmp_path/'scattering.npz'
    np.savez(path, S=np.zeros((3,2,2)), frequencies_hz=chip.FREQUENCIES)
    (tmp_path/'block.json').write_text(json.dumps(chip.block_specs()['output_match']))
    with pytest.raises(ValueError):
        chip.frozen_target({'input_match': {'raw_complex_network':str(path)}})


def test_onchip_probe_rejects_evidence_outside_physical_root_before_compilation(monkeypatch):
    chip = onchip_module()
    def forbidden(*args, **kwargs):
        pytest.fail('invalid evidence location must be refused before scene compilation')
    monkeypatch.setattr(chip, 'build_case', forbidden)
    path = gates.REPO/'tmp/harp/handover/raw/r6-prep/l37-invalid-probe'
    with pytest.raises(ValueError, match='Probe evidence must be a new child'):
        chip.probe_block('input_match', path, duration_s=1e-12)
    assert not path.exists()


@pytest.mark.parametrize('level,horizon', [(3,120e-12),(True,120e-12),(0,0.),(0,np.nan),(0,3e-9)])
def test_onchip_probe_refuses_outside_declared_ladder_or_horizon(level, horizon):
    with pytest.raises(ValueError):
        onchip_module().build_case('antenna', level=level, duration_s=horizon)


def test_onchip_ladder_cost_is_a_capped_projection_with_admitted_exteriors():
    rows = onchip_module().ladder_plan('input_match', duration_s=120e-12)
    assert [r['level'] for r in rows] == [0,1,2]
    assert np.all(np.diff([r['cells'] for r in rows]) > 0)
    assert np.all(np.diff([r['steps'] for r in rows]) > 0)
    for row in rows:
        assert row['cap_bytes'] == 8*2**30
        assert row['estimated_device_bytes'] > 0
        assert row['within_cap'] == (row['estimated_device_bytes'] <= row['cap_bytes'])
        assert row['exterior']['admitted'] is True


@pytest.mark.parametrize('mutation', ['missing','order','plane','deembed'])
def test_onchip_mapping_rejects_changed_reference_plane_metadata(mutation):
    layout = fixture.generate_onchip_layout()
    planes = layout['target']['reference_planes']
    if mutation == 'missing':
        planes.pop()
    elif mutation == 'order':
        planes[0], planes[1] = planes[1], planes[0]
    elif mutation == 'plane':
        planes[0]['plane'] = 'different physical aperture'
    else:
        planes[0]['deembed_m'] = 1e-6
    with pytest.raises(ValueError):
        fixture.port_mapping(layout)


def test_onchip_pi_refuses_nonreciprocal_network():
    scattering=np.tile(np.array([[.1,.2],[.3,.1]],dtype=complex),(3,1,1))
    with pytest.raises(ValueError,match='Reciprocal pi'):
        onchip_module().pi_extraction(scattering)


@pytest.mark.parametrize('mutation', ['none','precision','scene','frequency','shape','nonfinite'])
def test_onchip_precision_comparison_requires_opposite_precision_same_scene(tmp_path,mutation):
    chip=onchip_module(); paths=[tmp_path/'a',tmp_path/'b']
    for index,path in enumerate(paths):
        path.mkdir()
        precision='float32' if index==0 or mutation=='precision' else 'float64'
        (path/'probe.json').write_text(json.dumps(dict(precision=precision)))
        (path/'cases.json').write_text(json.dumps([dict(scene=2 if index and mutation=='scene' else 1)]))
        frequency=np.asarray(chip.FREQUENCIES).copy(); s=np.full((3,1,1),.1+index*1e-5,dtype=complex)
        if index:
            if mutation=='frequency': frequency[1]+=1.
            if mutation=='shape': s=np.zeros((3,2,2),dtype=complex)
            if mutation=='nonfinite': s[0,0,0]=np.nan
        np.savez(path/'scattering.npz',frequencies_hz=frequency,S=s)
    if mutation!='none':
        with pytest.raises(ValueError): chip.precision_comparison(*paths)
    else:
        row=chip.precision_comparison(*paths)
        assert row['status']=='pass' and row['max_complex_s_change']==pytest.approx(1e-5)
        assert (row['probe_precision'],row['reference_precision'])==('float32','float64')


def test_onchip_relaunch_ladder_uses_explicit_four_gib_cap():
    chip = onchip_module()
    assert chip.DEVICE_CAP_BYTES == 4*2**30
    rows = chip.ladder_plan('input_match', cap_bytes=chip.DEVICE_CAP_BYTES)
    assert all(r['cap_bytes'] == 4*2**30 for r in rows)
    assert all(r['within_cap'] == (r['estimated_device_bytes'] <= 4*2**30) for r in rows)
    with pytest.raises(ValueError):
        chip.ladder_plan('input_match', cap_bytes=0)


@pytest.mark.parametrize('mutation', [
    'none', 'case', 'block', 'incomplete', 'precision', 'clock', 'history', 'spectrum',
    'nonfinite', 'energy', 'legacy-no-energy', 'legacy-integer-zero', 'invalid-energy',
])
def test_onchip_resume_accepts_only_completed_exact_column(tmp_path, mutation):
    chip = onchip_module(); block = chip.block_specs()['input_match']
    # Resume admission checks the exact supplied request and arrays, independently
    # of Maxwell scene preparation or exterior qualification.
    cases = [dict(scene=dict(port_id=p['id']),
                  resource=dict(required_time_steps_per_forward=16, dt_seconds=2e-15))
             for p in block['ports']]
    steps = cases[0]['resource']['required_time_steps_per_forward']; dt = cases[0]['resource']['dt_seconds']
    (tmp_path/'block.json').write_text(json.dumps({} if mutation=='block' else block))
    (tmp_path/'cases.json').write_text(json.dumps([] if mutation=='case' else cases))
    row = dict(native_steps_complete=mutation!='incomplete', finite_fields=True, driven_column=0,
               port=block['ports'][0]['id'], steps=steps, dt_s=dt,
               final_field_energy_j=2. if mutation=='energy' else 1.)
    if mutation == 'legacy-no-energy':
        del row['final_field_energy_j']
    elif mutation == 'legacy-integer-zero':
        row['final_field_energy_j'] = 0
    elif mutation == 'invalid-energy':
        row['final_field_energy_j'] = True
    (tmp_path/'P1.json').write_text(json.dumps(row))
    history = np.zeros((steps,2,3), dtype=float)
    if mutation=='history': history = history[:-1]
    field = np.zeros(4, dtype='float32' if mutation=='precision' else 'float64')
    if mutation != 'legacy-integer-zero':
        field[0] = np.nan if mutation=='nonfinite' else 1.
    np.savez(tmp_path/'P1.npz', frequencies_hz=np.asarray(chip.FREQUENCIES),
        times_s=(np.arange(steps)+(.6 if mutation=='clock' else .5))*dt, history=history,
        voltage=np.zeros((3,2),dtype=complex), source_current=np.zeros((3,2),dtype=complex),
        source_valid=np.full(3,mutation!='spectrum'), e=field,h=field,dft=field)
    if mutation in ('none', 'legacy-no-energy', 'legacy-integer-zero'):
        saved, arrays = chip._retained_column(tmp_path,block,cases,0,'float64')
        assert saved['steps']==steps and arrays['history'].shape==(steps,2,3)
    else:
        with pytest.raises(ValueError):
            chip._retained_column(tmp_path,block,cases,0,'float64')


@pytest.mark.parametrize('dtype', ['float32','float64'])
def test_onchip_endpoint_energy_uses_fp64_square_sum(dtype):
    chip = onchip_module()
    # A float32 square would overflow before accumulating into double.
    e = np.array([-1e20,4.,0.], dtype=dtype)
    h = np.array([2.,-1e20], dtype=dtype)
    expected = float(e[0]) * float(e[0])
    assert chip._final_field_energy(dict(e=e,h=h)) == expected
    e[0] = np.inf
    with pytest.raises(ValueError, match='Nonfinite field'):
        chip._final_field_energy(dict(e=e,h=h))

def test_current_rf_admission_preserves_legacy_fixture_api():
    target = fixture.frozen_target()
    assert target['fixture_id'] == fixture.FIXTURE_ID
    assert 'passive_blocks' not in target
    pdk = json.loads((gates.REPO/'docs/harp/PDK_ADMISSION.json').read_text())
    assert gates.admitted_device(pdk,target)['device']=='npn13G2'


def test_r6_explicit_missing_admission_remains_blocked_with_current_reader(tmp_path):
    suite = gates.R6Suite(tmp_path,fixture.frozen_target(),fixture.generate_layout(),dict(gates={}))
    suite.pdk = dict(rf_admissions=[])
    with pytest.raises(gates.DependencyMissing, match='RF_DEVICE_ADMISSION_REQUIRED'):
        suite.device_admission()


def test_onchip_probe_refuses_float32_and_unknown_device(tmp_path, monkeypatch):
    chip = onchip_module()
    def forbidden(*args, **kwargs):
        pytest.fail('invalid probe options must be refused before building a case')
    monkeypatch.setattr(chip, 'build_case', forbidden)
    monkeypatch.setattr(chip, 'PROBE_EVIDENCE_ROOT', tmp_path)
    raw = tmp_path/'refused'
    for device in ('cpu', 'cuda'):
        with pytest.raises(ValueError, match='FP64 fields only'):
            chip.probe_block('input_match', raw, device=device, precision='float32')
    with pytest.raises(ValueError, match='Explicit cuda or cpu'):
        chip.probe_block('input_match', raw, device='gpu')
    for threads in (0, True):
        with pytest.raises(ValueError, match='CPU probe threads'):
            chip.probe_block('input_match', raw, device='cpu', cpu_threads=threads)
    assert not raw.exists()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_onchip_probe_refuses_overlapping_apertures_without_archive(tmp_path, monkeypatch, device):
    from copy import deepcopy

    chip = onchip_module()
    block = chip.block_specs()['input_match']
    block['ports'][1] = deepcopy(block['ports'][0])
    block['ports'][1]['id'] = 'duplicate_support'
    def forbidden(*args, **kwargs):
        pytest.fail('overlapping apertures must be refused before execution or GPU inventory')
    monkeypatch.setattr(chip, '_rust_column', forbidden)
    monkeypatch.setattr(chip, '_gpu_snapshot', forbidden)
    monkeypatch.setattr(chip, 'PROBE_EVIDENCE_ROOT', tmp_path)
    with pytest.raises(ValueError, match='terminal supports overlap'):
        chip.probe_block(block, tmp_path/'overlapping', duration_s=1e-12, device=device)


@pytest.mark.parametrize('fenced', [True, False])
def test_onchip_cuda_column_binds_device_limit_and_completion(tmp_path, monkeypatch, fenced):
    from types import SimpleNamespace

    chip = onchip_module()
    budget = 3 * 2**30
    cases = [{'resource': {'required_time_steps_per_forward': 1},
              'scene': {'frequencies_hz': [60e9]}}]
    worker = tmp_path/'r6_onchip_probe.exe'

    def select_worker(repo, device):
        assert device == 'cuda'
        return worker

    def run(command, **kwargs):
        assert command[0] == str(worker)
        request = json.loads(Path(command[1]).read_text(encoding='utf-8'))
        assert request['device'] == 'cuda'
        assert request['device_memory_limit_bytes'] == budget
        output = Path(command[2])
        output.mkdir()
        for name, size in [('history', 3), ('e', 1), ('h', 1), ('dft', 6)]:
            np.zeros(size, dtype='<f8').tofile(output/f'{name}.f64')
        receipt = dict(schema='metaclaw.r6.onchip-probe/1', device='cuda:0',
                       precision='float64', driven=0, chunk=128, electric_states=1,
                       magnetic_states=1, completed_steps=1, steps=1, terminal_counters=[1],
                       device_memory_limit_bytes=budget,
                       cuda_receipt=dict(device_ordinal=0, completed_steps=1,
                           completion_fence=fenced, context_closed=True,
                           device_peak_bytes=1024, device_admitted_bytes=2**30))
        (output/'result.json').write_text(json.dumps(receipt), encoding='utf-8')
        return SimpleNamespace(stdout='{"ok": true}', stderr='', returncode=0)

    monkeypatch.setattr(chip, '_probe_worker', select_worker)
    monkeypatch.setattr(chip.subprocess, 'run', run)
    options = dict(threads=1, chunk=128, pulse_end_s=None, timeout_s=10.,
                   device='cuda', device_memory_limit_bytes=budget)
    if not fenced:
        with pytest.raises(ValueError, match='bounded, fenced execution'):
            chip._rust_column(cases, 0, tmp_path, **options)
        return
    _, history, arrays = chip._rust_column(cases, 0, tmp_path, **options)
    assert history.shape == (1, 1, 3)
    assert arrays['dft'].shape == (1, 3, 2)


def test_onchip_rust_column_records_complete_fp64_trajectory(tmp_path):
    chip = onchip_module()
    cases = [chip.build_case('input_match', 0, 0.1e-12, driven=i) for i in range(2)]
    dt = cases[0]['resource']['dt_seconds']
    steps = cases[0]['resource']['required_time_steps_per_forward']
    frequencies = cases[0]['scene']['frequencies_hz']
    pulse_step = math.ceil(40/16)*16
    t1, t2 = tmp_path/'t1', tmp_path/'t2'
    t1.mkdir()
    t2.mkdir()
    for driven in (0, 1):
        receipt, history, arrays = chip._rust_column(cases, driven, t1, threads=1, chunk=16,
            pulse_end_s=40*dt, timeout_s=600.)
        assert history.shape == (steps, 2, 3)
        assert np.isfinite(history).all()
        assert receipt['terminal_counters'] == [steps, steps]
        assert receipt['pulse_end_sample_s'] == (pulse_step*dt if pulse_step <= steps else None)

        expected = np.zeros((len(frequencies), 3, 2))
        n = np.arange(steps)
        for i, f in enumerate(frequencies):
            phase = -6.283185307179586476925286766559*f*(n+0.5)*dt
            re = np.cos(phase)*dt
            im = np.sin(phase)*dt
            for step in range(steps):
                expected[i, :, 0] += history[step, driven]*re[step]
                expected[i, :, 1] += history[step, driven]*im[step]
        assert np.allclose(arrays['dft'], expected, rtol=1e-12, atol=1e-300)
        assert np.isclose(chip._final_field_energy(arrays),
                          receipt['final_field_energy_j'], rtol=2e-12, atol=0.)

        _, parallel_history, parallel_arrays = chip._rust_column(cases, driven, t2, threads=2,
            chunk=16, pulse_end_s=40*dt, timeout_s=600.)
        assert np.array_equal(history, parallel_history)
        for name in ('e', 'h', 'dft'):
            assert np.array_equal(arrays[name], parallel_arrays[name])


def test_onchip_rust_column_refuses_mismatched_clocks(tmp_path):
    chip = onchip_module()
    cases = [chip.build_case('input_match', 0, 0.1e-12, driven=0),
             chip.build_case('input_match', 0, 0.2e-12, driven=1)]
    with pytest.raises(ValueError, match='different clocks'):
        chip._rust_column(cases, 0, tmp_path, threads=1, chunk=16, pulse_end_s=None, timeout_s=600.)
