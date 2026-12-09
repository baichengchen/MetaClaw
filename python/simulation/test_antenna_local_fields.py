"""Static candidate admission through the runtime's fixed local bridge.

Most tests launch the real configured runtime worker, whose Session performs
exact lowering admission. Admission starts no numerical worker, device or
solve; nothing here is Maxwell, field-accuracy or optimizer evidence. Timeout
coverage reuses the inert fixture program from test_antenna_local.
"""
import sys
import threading

import pytest

from metaclaw_core import yaml_io
from metaclaw_core.tests.test_antenna_scene import scene_fixture
from simulation import antenna_local as local

SETTINGS = {'seconds': 30}
# HARP-033: the real runtime worker these tests launched is the retired Python
# antenna evaluation worker; Rust owns HARP candidate admission now.
RETIRED_BRIDGE = pytest.mark.skip(reason='HARP-033: the Python antenna evaluation worker is retired and no longer '
                                         'launched; Rust owns HARP candidate admission')


def adapter(tmp_path):
    config = local._configuration('harp_v1', {'python_executable': sys.executable, 'threads': 1,
                                              'cache_root': str(tmp_path/'cache')}, tmp_path)
    return local.LocalAdapter('harp_v1', config, tmp_path/'owner')


def candidate(*ids):
    return {'id': 'trial', 'conductor_ids': list(ids)}


def scene(*extra):
    value = scene_fixture()
    value['conductors'] += [{'id': ident, 'kind': 'sheet', 'role': 'design', 'bounds_m': bounds} for ident, bounds in extra]
    return value


APERTURE = ('aperture-border', [-.001, .001, 0, .001, 0, 0])
BRIDGE = (('riser-left', [-.003, -.002, 0, .002, 0, 0]), ('riser-right', [.002, .003, 0, .002, 0, 0]),
          ('bridge-top', [-.002, .002, .001, .002, 0, 0]))
ALIAS = ('left-alias', [-.004, -.003, -.001, 0, 0, 0])


@RETIRED_BRIDGE
def test_idle_bridge_is_released_after_static_admission(tmp_path):
    owner = adapter(tmp_path)
    answer = owner.candidate_admission(scene(), candidate('right'), SETTINGS)
    assert answer['ready'] and answer['native_mask']['schema'] == local.MASK_SCHEMA
    assert len(answer['native_mask']['selected']) == len(answer['native_mask']['design_edges'])
    assert owner.process is None
    request = next((owner.directory/'requests').glob('*/request.yaml'))
    assert yaml_io.read_yaml(request)['output_dir'] is None
    assert (owner.root/'sessions').is_dir()
    assert not (owner.root/'sessions'/'workers').exists()  # No numerical worker was started.


@RETIRED_BRIDGE
def test_real_bridge_applies_exact_lowering_admission(tmp_path):
    owner = adapter(tmp_path)
    owner._start()
    process = owner.process
    try:
        protected = owner.candidate_admission(scene(APERTURE), candidate('aperture-border'), SETTINGS)
        assert protected == {'ready': False, 'protected_conductor_ids': ['aperture-border'], 'requirements': [
            {'code': 'PROTECTED_PORT_APERTURE',
             'message': 'Candidate overlaps the protected finite port aperture: aperture-border'}]}
        bridged = scene(*BRIDGE)
        for part in ('riser-left', 'riser-right', 'bridge-top'):
            assert owner.candidate_admission(bridged, candidate(part), SETTINGS)['ready']
        short = owner.candidate_admission(bridged, candidate('riser-left', 'riser-right', 'bridge-top'), SETTINGS)
        assert not short['ready'] and short['requirements'][0]['code'] == 'PORT_GALVANIC_SHORT'
        aliased = scene(ALIAS)
        first = owner.candidate_admission(aliased, candidate('left'), SETTINGS)
        second = owner.candidate_admission(aliased, candidate('left-alias'), SETTINGS)
        assert first['native_mask'] == second['native_mask']
        assert owner.process is process  # A resident job bridge is preserved.
    finally:
        owner.close()
    assert process.poll() is not None


@RETIRED_BRIDGE
def test_readiness_through_real_bridge_exposes_protected_conductors(tmp_path):
    owner = adapter(tmp_path)
    readiness = owner.capabilities(scene(APERTURE), SETTINGS)
    assert readiness['ready'], readiness.get('requirements')
    assert readiness['resource']['protected_conductor_ids'] == ['aperture-border']
    assert readiness['convergence_qualified'] is False and owner.process is None


@RETIRED_BRIDGE
def test_unknown_bridge_operation_fails_and_closes_owned_process(tmp_path):
    owner = adapter(tmp_path)
    owner._start()
    process = owner.process
    with pytest.raises(ValueError, match='Invalid runtime bridge request'):
        owner._request('compile_native_code', scene(), candidate('right'), SETTINGS)
    assert owner.process is None and process.poll() is not None
    assert list(owner.directory.glob('requests/*/owner-failure.yaml'))


def test_admission_settings_cannot_select_runtime_paths(tmp_path):
    owner = adapter(tmp_path)
    for settings in ({'device': 'cuda:0'}, {'seconds': float('inf')}, {'cache_root': 'elsewhere'}):
        with pytest.raises(ValueError):
            owner.candidate_admission(scene(), candidate('right'), settings)
    assert owner.process is None


def test_configured_unavailable_route_cannot_admit_candidates():
    unavailable = local.UnavailableAdapter('harp_v1', 'Local harp_v1 configuration rejected: test')
    with pytest.raises(ValueError, match='configuration rejected'):
        unavailable.candidate_admission(scene(), candidate('right'), SETTINGS)


def fixture_adapter(tmp_path, monkeypatch):
    owner = adapter(tmp_path)
    monkeypatch.setattr(owner, '_command', lambda: [sys.executable, '-B', '-m', 'simulation.test_antenna_local',
                                                    '--fixture-directory', str(owner.directory)])
    return owner


def test_static_admission_deadline_closes_a_hung_bridge(tmp_path, monkeypatch):
    owner = fixture_adapter(tmp_path, monkeypatch)
    hung = scene()
    hung['id'] = 'hang'
    with pytest.raises(TimeoutError):
        owner.candidate_admission(hung, candidate('right'), {'seconds': 1})
    assert owner.process is None
    assert list(owner.directory.glob('requests/*/cancel.yaml'))


def test_static_admission_cancellation_closes_a_hung_bridge(tmp_path, monkeypatch):
    owner = fixture_adapter(tmp_path, monkeypatch)
    hung = scene()
    hung['id'] = 'hang'
    cancel = threading.Event()
    timer = threading.Timer(.4, cancel.set)
    timer.start()
    try:
        with pytest.raises(InterruptedError):
            owner.candidate_admission(hung, candidate('right'), SETTINGS, cancellation=cancel)
    finally:
        timer.cancel()
    assert owner.process is None
    assert list(owner.directory.glob('requests/*/cancel.yaml'))


def test_malformed_bridge_admission_is_not_accepted(tmp_path, monkeypatch):
    owner = fixture_adapter(tmp_path, monkeypatch)
    # The inert fixture program answers ready with foreign fields and no mask.
    with pytest.raises(ValueError, match='invalid contract'):
        owner.candidate_admission(scene(), candidate('right'), SETTINGS)
    assert owner.process is None
    for forged in ({'ready': True, 'requirements': [], 'protected_conductor_ids': []},
                   {'ready': True, 'requirements': [], 'protected_conductor_ids': [],
                    'native_mask': {'schema': local.MASK_SCHEMA, 'design_edges': [[0, 1, 1, 1]],
                                    'fixed_pec_edges': [], 'selected': []}},
                   {'ready': False, 'requirements': []},
                   {'ready': False, 'requirements': [{'code': 'X', 'message': 'y', 'detail': 'z'}]},
                   {'ready': False, 'requirements': ['PROTECTED_PORT_APERTURE']},
                   {'ready': False, 'requirements': [{'code': 'X', 'message': 'y'}], 'protected_conductor_ids': [1]},
                   {'ready': False, 'requirements': [{'code': 'X', 'message': 'y'}], 'protected_conductor_ids': 'a'}):
        with pytest.raises(ValueError):
            local._admission(forged)


def observer():
    return {'schema': 'metaclaw.harp-field-observer/1',
            'points': [{'id': 'above-gap', 'position_m': [0.0, 0.0025, 0.0035]}],
            'components': ['Ex', 'Hy'], 'frequencies_hz': [2.45e9], 'source_floor_abs_v_s': 1e-15,
            'source_floor_relative': 1e-3, 'available_power_w': 1.0, 'max_accumulator_bytes': 1024}


@RETIRED_BRIDGE
def test_observer_settings_reach_exact_admission_in_the_bridge(tmp_path):
    from simulation.antenna_workspace import _settings
    try:
        _settings({'field_observer': observer()}, 'harp_v1')
    except ValueError:
        pytest.skip('antenna_workspace._settings does not yet admit field_observer (workspace-owned integration pending)')
    owner = adapter(tmp_path)
    owner._start()
    try:
        admitted = owner.candidate_admission(scene(), candidate('right'), {**SETTINGS, 'field_observer': observer()})
        hybrid = owner.candidate_admission(scene(), candidate('right'),
                                           {**SETTINGS, 'harp_mode': 'hybrid', 'field_observer': observer()})
        malformed = owner.candidate_admission(scene(), candidate('right'),
                                              {**SETTINGS, 'field_observer': {**observer(), 'frequencies_hz': [2.41e9]}})
    finally:
        owner.close()
    assert admitted['ready']
    assert [row['code'] for row in hybrid['requirements']] == ['FIELD_OBSERVER']
    assert [row['code'] for row in malformed['requirements']] == ['FIELD_OBSERVER']
