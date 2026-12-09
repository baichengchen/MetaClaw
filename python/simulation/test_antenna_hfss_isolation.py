"""Ownership and unchanged-resource regressions for the opt-in native route."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import antenna_isolation as isolation
from simulation.test_antenna_hfss_copper import compiled


def process(pid=100, **changes):
    return dict(identity_readable=True, process_id=pid, creation_time=1234.5,
                executable='C:/Ansys/ansysedt.exe', parent_process_id=10,
                windows_session_id=1, name='ansysedt.exe', **changes)


def backend(rows):
    return SimpleNamespace(inventory_aedt_family_processes=lambda: rows)


def test_policy_is_explicit_exact_frequency_and_finite_source():
    doc = compiled()['simir']
    assert isolation.selected(doc) is False
    doc['metadata']['canonical_design']['request']['hfss_numerics']['execution_policy'] = isolation.POLICY
    assert isolation.selected(doc) is True
    for mutation in ('frequency', 'family', 'finite', 'policy'):
        bad = deepcopy(doc)
        if mutation == 'frequency': bad['metadata']['canonical_design']['request']['scene']['frequencies_hz'] = [59e9]
        elif mutation == 'family': bad['metadata']['canonical_design']['kind'] = 'planar_filter'
        elif mutation == 'finite': del bad['metadata']['antenna_finite_conductivity']
        else: bad['metadata']['canonical_design']['request']['hfss_numerics']['execution_policy'] = 'arbitrary'
        with pytest.raises(ValueError): isolation.selected(bad)


T21_RF = [57e9 + i*300e6 for i in range(21)]
T21_ANCHORS = [57e9, 60e9, 63e9]


def patch_document(workload, design='D0', **overrides):
    """Compiled frozen patch request under the isolated policy; T21 declares its contract and anchors."""
    from metaclaw_core.patch_eng_v2_contract import build_scene, field_contract
    from simulation.simir.antenna_scene import build_antenna_scene
    fc = field_contract(workload)
    numerics = {'execution_policy': isolation.POLICY, 'conductor_model': 'volume',
                'copper_union': 'face_connected_v1', 'field_samples': fc['hfss_request']}
    if workload == 'T21':
        numerics.update(power_frequencies_hz=list(fc['power_frequencies_hz']),
                        radiation_flux_box={'id': 'production', 'bounds_m': [-.004, .004, -.004, .004, -.0012, .0022],
                                            'samples_per_axis': [8]})
    numerics.update(overrides)
    request = {'scene': build_scene(design, workload=workload), 'candidate': {'id': design, 'conductor_ids': []},
               'hfss_numerics': numerics}
    return build_antenna_scene(request, created_at='2026-10-11T00:00:00.000+00:00')['simir']


def test_explicit_frozen_t21_patch_sweep_is_admitted_and_t1_default_is_unchanged():
    t21 = patch_document('T21'); request = t21['metadata']['canonical_design']['request']
    assert request['scene']['frequencies_hz'] == T21_RF and request['hfss_numerics']['power_frequencies_hz'] == T21_ANCHORS
    assert isolation.explicit_t21_request(request) is True
    assert isolation.selected(t21) is True
    for design in ('C01', 'C07', 'C20'):
        assert isolation.selected(patch_document('T21', design)) is True
    t1 = patch_document('T1'); t1_request = t1['metadata']['canonical_design']['request']
    assert t1_request['scene']['frequencies_hz'] == [60e9] and 'power_frequencies_hz' not in t1_request['hfss_numerics']
    assert isolation.explicit_t21_request(t1_request) is False
    assert isolation.selected(t1) is True
    assert isolation.explicit_t21_request({}) is False and isolation.explicit_t21_request({'hfss_numerics': {}}) is False
    unselected = deepcopy(t21); del unselected['metadata']['canonical_design']['request']['hfss_numerics']['execution_policy']
    assert isolation.selected(unselected) is False


@pytest.mark.parametrize('mutation', ['band_shift', 'extra_point', 'dropped_point', 'reversed_band', 't1_contract_on_sweep',
    'anchors_missing', 'anchors_changed', 'anchors_reordered', 'field_anchor_changed', 'field_point_moved',
    'foreign_contract_id', 'tile_geometry', 'material', 'source', 'port', 'unknown_design', 'wrong_design_label',
    'selected_conductor', 'coupon_geometry_with_t21_contract', 'family', 'finite', 'policy'])
def test_isolation_refuses_every_band_contract_or_geometry_relaxation_of_the_t21_sweep(mutation):
    from metaclaw_core.patch_eng_v2_contract import build_scene, field_contract
    doc = patch_document('T21'); request = doc['metadata']['canonical_design']['request']
    scene = request['scene']; numerics = request['hfss_numerics']
    if mutation == 'band_shift': scene['frequencies_hz'][3] += 1e6
    elif mutation == 'extra_point': scene['frequencies_hz'].append(63.3e9)
    elif mutation == 'dropped_point': scene['frequencies_hz'].pop(5)
    elif mutation == 'reversed_band': scene['frequencies_hz'] = [f - 3e9 for f in T21_RF]
    elif mutation == 't1_contract_on_sweep': numerics['field_samples'] = field_contract('T1')['hfss_request']
    elif mutation == 'anchors_missing': numerics.pop('power_frequencies_hz')
    elif mutation == 'anchors_changed': numerics['power_frequencies_hz'] = [57e9, 59.1e9, 63e9]
    elif mutation == 'anchors_reordered': numerics['power_frequencies_hz'] = [57e9, 63e9, 60e9]
    elif mutation == 'field_anchor_changed': numerics['field_samples']['frequencies_hz'] = [57e9, 60e9]
    elif mutation == 'field_point_moved': numerics['field_samples']['points_m'][0][0] += 1e-6
    elif mutation == 'foreign_contract_id':
        numerics['field_samples']['output_contract_id'] = numerics['field_samples']['output_contract_id'].replace(':T21:', ':T41:')
    elif mutation == 'tile_geometry': scene['conductors'][-1]['bounds_m'][1] -= 1e-6
    elif mutation == 'material': scene['materials'][0]['epsilon_r'] += .1
    elif mutation == 'source': scene['excitations'][0]['amplitude_v'] *= 2
    elif mutation == 'port': scene['ports'][0]['reference_ohm'] = 75
    elif mutation == 'unknown_design': request['candidate']['id'] = 'D99'
    elif mutation == 'wrong_design_label': request['candidate']['id'] = 'C01'
    elif mutation == 'selected_conductor': request['candidate']['conductor_ids'] = ['feed']
    elif mutation == 'coupon_geometry_with_t21_contract':
        doc = compiled()['simir']; request = doc['metadata']['canonical_design']['request']
        request['scene']['frequencies_hz'] = list(T21_RF)
        request['hfss_numerics'].update(execution_policy=isolation.POLICY, field_samples=field_contract('T21')['hfss_request'],
                                        power_frequencies_hz=list(T21_ANCHORS))
    elif mutation == 'family': doc['metadata']['canonical_design']['kind'] = 'planar_filter'
    elif mutation == 'finite': del doc['metadata']['antenna_finite_conductivity']
    else: numerics['execution_policy'] = 'arbitrary'
    with pytest.raises(ValueError):
        isolation.selected(doc)
    if mutation in ('band_shift', 'extra_point', 'dropped_point', 'reversed_band', 'tile_geometry', 'material', 'source', 'port',
                    'unknown_design', 'wrong_design_label', 'selected_conductor', 'anchors_missing', 'anchors_changed',
                    'anchors_reordered', 'field_anchor_changed', 'field_point_moved', 'coupon_geometry_with_t21_contract'):
        with pytest.raises(ValueError):
            isolation.explicit_t21_request(request)
    if mutation in ('t1_contract_on_sweep', 'foreign_contract_id'):
        assert isolation.explicit_t21_request(request) is False
    assert build_scene('D0', workload='T21')['frequencies_hz'] == T21_RF


def test_existing_ui_is_protected_while_new_identity_is_owned():
    protected = process(); owned = process(200)
    assert isolation.capture(backend([protected])) == [protected]
    assert isolation.protected_unchanged(backend([protected, owned]), [protected], owned=[owned])['verified']
    assert isolation.protected_unchanged(backend([protected]), [protected])['verified']


@pytest.mark.parametrize('mutation', ['missing', 'reuse', 'unexpected', 'overlap', 'unreadable', 'duplicate', 'owned_reuse'])
def test_process_continuity_refuses_ambiguity(mutation):
    protected = process(); own = process(200)
    current = [deepcopy(protected), deepcopy(own)]; owned = [own]
    if mutation == 'missing': current.pop(0)
    elif mutation == 'reuse': current[0]['creation_time'] += 1
    elif mutation == 'unexpected': current.append(process(300))
    elif mutation == 'overlap': owned.append(protected)
    elif mutation == 'unreadable': current[0]['identity_readable'] = False
    elif mutation == 'duplicate': current.append(deepcopy(protected))
    else: current[1]['creation_time'] += 1
    with pytest.raises(ValueError): isolation.protected_unchanged(backend(current), [protected], owned=owned)


def test_external_solver_process_is_not_admitted():
    active = process(); active['name'] = 'hf3d.exe'
    with pytest.raises(ValueError, match='solve process'): isolation.capture(backend([active]))


def test_shared_configuration_comparison_never_restores_or_writes(tmp_path):
    path = tmp_path/'config.XML'; path.write_bytes(b'<original/>')
    before = isolation.configuration_snapshot(path)
    assert isolation.configuration_unchanged(before)['verified']
    path.write_bytes(b'<external-change/>')
    with pytest.raises(ValueError, match='configuration changed'): isolation.configuration_unchanged(before)
    assert path.read_bytes() == b'<external-change/>'


def test_configuration_failure_reports_only_keys_and_never_preference_values(tmp_path):
    path=tmp_path/'config.XML'
    path.write_bytes(b'<ROOT><VALUE ObjectName="windowPos" Value="private-before"/></ROOT>')
    before=isolation.configuration_snapshot(path)
    path.write_bytes(b'<ROOT><VALUE ObjectName="windowPos" Value="private-after"/></ROOT>')
    with pytest.raises(ValueError) as error:isolation.configuration_unchanged(before)
    assert 'windowPos' in str(error.value)
    assert 'private-before' not in str(error.value) and 'private-after' not in str(error.value)


def test_direct_native_solve_never_calls_resource_wrapper_or_registry_setter(tmp_path, monkeypatch):
    config = tmp_path/'config.XML'; config.write_bytes(b'<original/>')
    monkeypatch.setattr(isolation, 'user_config_path', lambda: config)
    calls = []
    class Desktop:
        def GetRegistryString(self, key): calls.append(('get', key)); return 'ExistingConfig'
        def __getattr__(self, key): raise AssertionError('Global mutation/API is forbidden: ' + key)
    class Design:
        def Analyze(self, name, blocking): calls.append(('analyze', name, blocking)); return 0
    class Hfss:
        odesktop = Desktop(); odesign = Design()
        def export_profile(self, setup, variation, output_file):
            Path(output_file).write_text('Number of cores: 6\nStop Time: example, Status: Normal Completion\n')
            return output_file
        def __getattr__(self, key): raise AssertionError('Unreviewed wrapper: ' + key)
    result = isolation.solve(Hfss(), SimpleNamespace(name='study_design'), tmp_path, backend=None)
    assert result['native_analyze_completed'] is True
    assert result['analyze_setup_returned_true'] is False
    assert result['requested_cores'] is None and result['observed_core_counts'] == [6]
    assert result['convergence_verified'] is False
    assert calls == [('get', 'Desktop/ActiveDSOConfigurations/HFSS'), ('analyze', 'study_design', True),
                     ('get', 'Desktop/ActiveDSOConfigurations/HFSS')]


def test_readonly_journal_check_does_not_create_missing_root(tmp_path):
    target = tmp_path/'not-created'
    assert isolation.inspect_existing_journal(None, target)['existing'] is False
    assert not target.exists()


def test_readonly_journal_refuses_unresolved_even_if_terminal_filename_exists(tmp_path):
    (tmp_path/'transactions'/'old').mkdir(parents=True); (tmp_path/'blocks').mkdir()
    (tmp_path/'transactions'/'old'/'terminal.yaml').write_text('not a valid terminal')
    journal = SimpleNamespace(_require_no_linked_components=lambda *a, **k: None,
        _require_regular_directory=lambda *a, **k: None,
        _load_transaction=lambda *a: SimpleNamespace(terminal=None))
    with pytest.raises(ValueError, match='Unresolved'): isolation.inspect_existing_journal(journal, tmp_path)
