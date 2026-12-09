"""Circuit-driven field overlay admission: exact binding or refusal.

Algebra fixtures only. The small arrays below stand in for retained native
columns so the binding logic can be exercised; they are not EM results.
"""
from copy import deepcopy

import numpy as np
import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier import fields, layout, run_policy, worker
from metaclaw_solvers.rfic_amplifier.ports import PHASOR_CONVENTION

DIE = fields.ROUTED_FIELD_DIE
PORTS = ['RF_IN', 'COLLECTOR', 'B']
SETTINGS = dict(frequency_Hz=50e9, temperature_C=27.0, available_power_dBm=-20.0,
                collector_supply_V=1.3, base_bias_supply_V=1.1)
PROJECT = dict(analysis=dict(kind='dc_ac', frequency_Hz=50e9, temperature_C=27.0),
               source=dict(available_power_dBm=-20.0, enabled=True, reference_resistance_ohm=50.0),
               parameters=dict(collector_supply_V=1.3, base_bias_supply_V=1.1),
               physical_parameters={'access_widening_um': 0.5})
LAYOUT = dict(source=dict(revision_id='ihp-sg13g2-routed-candidate-20260921'),
              variant=dict(kind='new_pdk_layout', geometry_revision=DIE), parameters={'access_widening_um': 0.5})
RAW_A = np.array([[1.0, 0.1j, 0.0], [0.05, 0.9, 0.1], [0.0, 0.2j, 1.1]], complex)
WEIGHTS = np.array([0.5, -0.25j, 2.0])


def write_evidence(root, **changes):
    """A three-port basis on a 2 x 3 plane with one masked sample."""
    root.mkdir(parents=True, exist_ok=True)
    mask = np.ones((2, 3), bool)
    mask[1, 2] = False
    x, y = np.meshgrid(np.arange(3)*1e-6, np.arange(2)*2e-6)
    coordinates = np.stack([x, y, np.full_like(x, 16.1303e-6)], axis=-1)
    names = []
    for index in range(3):
        e = np.zeros((2, 3, 3), complex)
        e[..., 2] = (index + 1)*(1 + 0.5j)
        e[1, 2] = np.nan                      # outside the mask: must never be read
        names.append(f'port{index + 1}.npz')
        np.savez(root/names[-1], E_rms_V_per_m=e, H_rms_A_per_m=e/377, incident_sqrt_W=RAW_A[:, index],
                 coordinates_m=coordinates, valid_mask=mask, frequency_Hz=np.float64(50e9))
    incident = RAW_A @ WEIGHTS
    manifest = dict(schema=fields.FIELD_EVIDENCE_SCHEMA,
        basis=dict(geometry_revision=DIE, physical_parameters={'access_widening_um': 0.5}, frequency_Hz=50e9,
                   port_order=list(PORTS), run_id='basis-run-A', phasor_convention=PHASOR_CONVENTION, columns=names),
        coupled=dict(run_id='coupled-hb-20', field_basis_run_id='basis-run-A', geometry_revision=DIE,
                     frequency_Hz=50e9, port_order=list(PORTS), phasor_convention=PHASOR_CONVENTION,
                     network_qualified=True, circuit_terminal_correspondence=dict.fromkeys(PORTS, 'qualified'),
                     circuit_settings=dict(SETTINGS),
                     incident_sqrt_W=[dict(re=float(v.real), im=float(v.imag)) for v in incident]))
    for path, value in changes.items():
        section, key = path.split('.')
        manifest[section][key] = value
    yaml_io.write_yaml(root/'manifest.yaml', manifest, overwrite=True)
    return root


def capability(root, layout_value=LAYOUT, project=PROJECT):
    return worker.field_overlay_capability(layout_value, project, root, dict(ready=False, reason='fallback'))


def test_bound_reconstruction_is_ready_and_superposes_the_coupled_waves(tmp_path):
    state, artifact = capability(write_evidence(tmp_path/'field-overlay'))
    assert state == dict(ready=True, reason='')
    assert artifact['schema'] == fields.FIELD_OVERLAY_SCHEMA
    assert artifact['binding'] == dict(geometry_revision=DIE, physical_parameters={'access_widening_um': 0.5},
        frequency_Hz=50e9, port_order=PORTS, field_basis_run_id='basis-run-A', coupled_run_id='coupled-hb-20',
        phasor_convention=PHASOR_CONVENTION, circuit_settings=SETTINGS)
    assert artifact['sample_count'] == 5 == len(artifact['x_um']) == len(artifact['E_rms_V_m']['z']['re'])
    # Column k carries Ez = (k+1)(1+0.5j); the coupled waves ask for WEIGHTS of each column.
    expected = (WEIGHTS @ np.array([1, 2, 3]))*(1 + 0.5j)
    ez = np.array(artifact['E_rms_V_m']['z']['re']) + 1j*np.array(artifact['E_rms_V_m']['z']['im'])
    assert np.allclose(ez, expected)
    hz = np.array(artifact['H_rms_A_m']['z']['re']) + 1j*np.array(artifact['H_rms_A_m']['z']['im'])
    assert np.allclose(hz, expected/377)
    assert np.allclose([c['re'] + 1j*c['im'] for c in artifact['basis_coefficients']], WEIGHTS)
    assert artifact['z_um'] == pytest.approx([16.1303]*5)
    assert artifact['harmonic_scope'] == 'fundamental_only'
    yaml_io.write_yaml(tmp_path/'artifact.yaml', artifact)   # transportable as plain YAML


@pytest.mark.parametrize('change', [
    {'basis.geometry_revision': 'ihp-sg13g2-routed-candidate-20261130-grounded-substrate-access0p5'},
    {'coupled.geometry_revision': 'ihp-academy-core-20260921'},
    {'coupled.field_basis_run_id': 'basis-run-B'},
    {'basis.run_id': 'basis-run-B'},
    {'coupled.port_order': ['COLLECTOR', 'RF_IN', 'B']},
    {'coupled.port_order': PORTS + ['SUB']},
    {'coupled.frequency_Hz': 60e9},
    {'coupled.phasor_convention': 'peak exp(-j omega t)'},
    {'coupled.network_qualified': False},
    {'coupled.circuit_terminal_correspondence': {**dict.fromkeys(PORTS, 'qualified'), 'B': 'provisional'}},
    {'coupled.circuit_settings': {**SETTINGS, 'collector_supply_V': 1.5}},
    {'coupled.incident_sqrt_W': [dict(re=1.0, im=0.0)]*2},
    {'coupled.incident_sqrt_W': [dict(re=0.0, im=0.0)]*3},
    {'basis.physical_parameters': {'access_widening_um': 0.0}},
    {'basis.columns': ['port1.npz', 'port2.npz']},
    {'basis.columns': ['port1.npz', 'port2.npz', '../port3.npz']},
])
def test_any_die_run_port_or_setting_mismatch_fails_closed(tmp_path, change):
    state, artifact = capability(write_evidence(tmp_path/'field-overlay', **change))
    assert state['ready'] is False and state['reason'] and artifact is None


def test_displayed_geometry_or_draft_settings_that_differ_fail_closed(tmp_path):
    root = write_evidence(tmp_path/'field-overlay')
    source_core = dict(source=dict(revision_id='ihp-academy-core-20260921'), parameters={'access_widening_um': 0.5})
    state, artifact = capability(root, layout_value=source_core)
    assert state['ready'] is False and artifact is None
    assert DIE in state['reason'] and 'ihp-academy-core-20260921' in state['reason']
    assert capability(root, layout_value=None)[0]['ready'] is False
    for section, key, value in [('parameters', 'base_bias_supply_V', 1.0), ('source', 'available_power_dBm', -30.0),
                                ('analysis', 'frequency_Hz', 51e9)]:
        project = deepcopy(PROJECT)
        project[section][key] = value
        state, artifact = capability(root, project=project)
        assert state['ready'] is False and 'different bias' in state['reason'] and artifact is None
    widened = {**LAYOUT, 'parameters': {'access_widening_um': 0.25}}
    assert capability(root, layout_value=widened)[0]['ready'] is False


def test_inconsistent_or_singular_basis_columns_fail_closed(tmp_path):
    root = write_evidence(tmp_path/'field-overlay')
    with np.load(root/'port2.npz') as data:
        column = dict(data)
    np.savez(root/'port2.npz', **{**column, 'frequency_Hz': np.float64(49e9)})
    assert capability(root)[0]['ready'] is False
    np.savez(root/'port2.npz', **{**column, 'coordinates_m': column['coordinates_m'] + 1e-9})
    assert capability(root)[0]['ready'] is False
    with np.load(root/'port1.npz') as data:
        np.savez(root/'port2.npz', **dict(data))            # two identical excitations: rank deficient
    state, artifact = capability(root)
    assert state['ready'] is False and artifact is None and 'rank deficient' in state['reason']


def test_no_evidence_keeps_the_existing_reason(tmp_path):
    assert capability(tmp_path/'absent') == (dict(ready=False, reason='fallback'), None)


SOURCE_CORE = dict(source=dict(revision_id=layout.SOURCE_REVISION), parameters={'access_widening_um': 0.5})


def describe_fixture(tmp_path, monkeypatch, **changes):
    """describe() on fixture evidence; the routed asset is the small LAYOUT stand-in."""
    write_evidence(tmp_path/'evidence'/'field-overlay', **changes)
    profile = dict(project=dict(deepcopy(PROJECT), layout_revision=layout.SOURCE_REVISION),
        admitted_settings={'physical_parameters.access_widening_um': dict(min=0.0, max=1.0)},
        capabilities={'dc_ac': dict(ready=True, reason=''), 'nonlinear': dict(ready=True, reason='')})
    monkeypatch.delenv('METACLAW_RFIC_QUALIFICATION_ROOT', raising=False)
    monkeypatch.setattr(worker, 'reference_profile', lambda: deepcopy(profile))
    monkeypatch.setattr(worker, 'validate_project', lambda project, model: project)
    monkeypatch.setattr(run_policy, 'remaining_allowance', lambda: dict(families={
        'circuit': dict(allowed=True), 'nonlinear': dict(allowed=True)}))
    monkeypatch.setattr(run_policy, 'EVIDENCE', tmp_path/'evidence')
    monkeypatch.setattr(layout, 'resolve_layout', lambda _: deepcopy(SOURCE_CORE))
    monkeypatch.setattr(layout, 'resolve_candidate_layout', lambda: dict(deepcopy(LAYOUT), parameters={}))
    return profile['project']


def test_describe_resolves_the_routed_die_and_is_ready_when_its_evidence_is_present(tmp_path, monkeypatch):
    describe_fixture(tmp_path, monkeypatch)
    model = worker.describe()
    assert worker.layout_geometry_revision(model['layout']) == DIE
    assert model['project']['layout_revision'] == layout.CANDIDATE_REVISION
    # One fixed geometry: it shows the preset parameters and admits no physical edit.
    assert model['layout']['parameters'] == model['project']['physical_parameters']
    assert not any(key.startswith('physical_parameters.') for key in model['admitted_settings'])
    assert model['capabilities']['fields'] == dict(ready=True, reason='')
    assert model['field_overlay']['schema'] == fields.FIELD_OVERLAY_SCHEMA
    assert model['field_overlay']['binding']['geometry_revision'] == DIE
    assert model['field_overlay']['binding']['coupled_run_id'] == 'coupled-hb-20'
    assert model['capabilities']['dc_ac']['ready'] is True


def test_describe_stays_closed_on_the_source_core(tmp_path, monkeypatch):
    preset = describe_fixture(tmp_path, monkeypatch)
    # A project, or a request, that names the source core is described on it and gets no field.
    for model in (worker.describe(deepcopy(preset)), worker.describe(layout_revision=layout.SOURCE_REVISION)):
        assert worker.layout_geometry_revision(model['layout']) == layout.SOURCE_REVISION
        assert model['project']['layout_revision'] == layout.SOURCE_REVISION
        assert 'physical_parameters.access_widening_um' in model['admitted_settings']
        assert model['capabilities']['fields']['ready'] is False and 'field_overlay' not in model
        assert DIE in model['capabilities']['fields']['reason']


def test_describe_on_the_routed_die_refuses_other_circuit_settings(tmp_path, monkeypatch):
    preset = describe_fixture(tmp_path, monkeypatch)
    project = dict(deepcopy(preset), layout_revision=layout.CANDIDATE_REVISION)
    project['parameters']['collector_supply_V'] = 1.5
    model = worker.describe(project)
    assert worker.layout_geometry_revision(model['layout']) == DIE
    assert model['capabilities']['fields']['ready'] is False and 'field_overlay' not in model
    assert 'different bias' in model['capabilities']['fields']['reason']


@pytest.mark.parametrize('case', ['absent', 'other_die', 'unreadable', 'asset_revision', 'asset_missing'])
def test_the_routed_die_is_not_offered_without_matching_evidence(tmp_path, monkeypatch, case):
    change = {'basis.geometry_revision': DIE + '-access0p5'} if case == 'other_die' else {}
    describe_fixture(tmp_path, monkeypatch, **change)
    manifest = tmp_path/'evidence'/'field-overlay'/'manifest.yaml'
    if case == 'absent':
        manifest.unlink()
    elif case == 'unreadable':
        manifest.write_text('basis: [unterminated', encoding='utf-8')
    elif case == 'asset_revision':
        stale = dict(deepcopy(LAYOUT), variant=dict(kind='new_pdk_layout', geometry_revision='ihp-sg13g2-routed-candidate-20261130'))
        monkeypatch.setattr(layout, 'resolve_candidate_layout', lambda: stale)
    elif case == 'asset_missing':
        def missing():
            raise ValueError('The routed candidate has not been generated')
        monkeypatch.setattr(layout, 'resolve_candidate_layout', missing)
    assert worker.routed_field_die_layout(manifest.parent) is None
    model = worker.describe()
    assert worker.layout_geometry_revision(model['layout']) == layout.SOURCE_REVISION
    assert model['project']['layout_revision'] == layout.SOURCE_REVISION
    assert model['capabilities']['fields']['ready'] is False and 'field_overlay' not in model
