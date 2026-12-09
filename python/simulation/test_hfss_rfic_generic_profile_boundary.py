"""Canonical RFIC cannot enter generic antenna/waveguide native admission."""
from copy import deepcopy

import pytest

from simulation.adapters.hfss_construction import canonical_design
from simulation.adapters.hfss_construction.backend import load_backend


MATCHERS = (
    'periodic_floquet_metasurface_acceptance_plan',
    'native_two_port_waveguide_acceptance_plan',
    'wearable_single_port_acceptance_plan',
    'wearable_compact_v2_acceptance_plan',
)


@pytest.fixture(scope='module')
def backend():
    load_backend.cache_clear()
    return load_backend()


def test_rfic_early_rejection_never_calls_generic_matchers(backend, monkeypatch):
    def forbidden(_):
        raise AssertionError('Unrelated generic matcher entered')
    for name in MATCHERS:
        monkeypatch.setattr(backend, name, forbidden)
    source = {'metadata': {'canonical_design': {'kind': 'rfic60'}},
              'nodes': [{'id': str(i)} for i in range(4097)]}
    before = deepcopy(source)
    result = backend.generic_native_solve_acceptance_plan(source)
    assert result['accepted'] is False
    assert result['canonical_admission_verified'] is False
    assert result['candidate_profiles'] == {}
    assert result['reasons'] == [{'code': 'canonical_rfic_requires_separate_bound_route'}]
    assert source == before
    assert backend.native_data.loads(backend.native_data.dumps(result)) == result


@pytest.mark.parametrize('winner', range(4))
@pytest.mark.parametrize('metadata', [{}, {'canonical_design': {'kind': 'antenna_scene'}}])
def test_all_generic_profile_selection_paths_remain_identical(backend, monkeypatch, winner, metadata):
    calls = []
    expected = None
    for index, name in enumerate(MATCHERS):
        result = dict(profile=name, accepted=index == winner,
                      live_solve_admitted=index == winner,
                      saved_aedt_checkpoint_verified=index == winner,
                      touchstone_port_and_grid_verified=index == winner, reasons=[])
        if index == winner:
            expected = result
        def matcher(_, index=index, result=result):
            calls.append(index)
            return result
        monkeypatch.setattr(backend, name, matcher)
    assert backend.generic_native_solve_acceptance_plan({'metadata': metadata}) is expected
    assert calls == list(range(winner+1))


def test_failed_generic_profiles_keep_original_full_rejection(backend, monkeypatch):
    plans = {}
    for name in MATCHERS:
        plan = dict(profile=name, accepted=False, reasons=[{'code': name}])
        plans[name] = plan
        monkeypatch.setattr(backend, name, lambda _, plan=plan: plan)
    result = backend.generic_native_solve_acceptance_plan({'metadata': {}})
    assert result['accepted'] is False
    assert result['candidate_profiles'] == plans
    assert result['reasons'][0]['code'] == 'no_supported_generic_native_profile'


def test_claiming_rfic_cannot_gain_generic_or_canonical_admission(backend):
    spoof = {'metadata': {'canonical_design': {'kind': 'rfic60'}}}
    assert backend.generic_native_solve_acceptance_plan(spoof)['accepted'] is False
    with pytest.raises((ValueError, KeyError)):
        canonical_design.validate_design(spoof, rebuild=True)


def test_periodic_requires_all_original_live_evidence(backend, monkeypatch):
    periodic = dict(profile='periodic', accepted=True, live_solve_admitted=True,
                    saved_aedt_checkpoint_verified=False, touchstone_port_and_grid_verified=True)
    monkeypatch.setattr(backend, MATCHERS[0], lambda _: periodic)
    selected = dict(profile='waveguide', accepted=True)
    monkeypatch.setattr(backend, MATCHERS[1], lambda _: selected)
    assert backend.generic_native_solve_acceptance_plan({'metadata': {}}) is selected


@pytest.mark.parametrize('marker', [
    {'schema': 'metaclaw.hfss-project-file-only/1',
     'scope': 'rfic_physical60_cad_setup_only', 'solve_authorized': False},
    {}, False, None, 'malformed',
])
def test_project_file_scope_never_enters_simulation_profiles(backend, monkeypatch, marker):
    def forbidden(_):
        raise AssertionError('Simulation admission entered for a CAD delivery')
    for name in MATCHERS:
        monkeypatch.setattr(backend, name, forbidden)
    source = {'metadata': {'project_file_only': marker}}
    before = deepcopy(source)
    plan = backend.generic_native_solve_acceptance_plan(source)
    assert plan['accepted'] is False
    assert plan['candidate_profiles'] == {}
    assert plan['canonical_admission_verified'] is False
    assert plan['reasons'] == [{'code': 'project_file_only_has_no_simulation_authority'}]
    with pytest.raises(ValueError, match='no canonical simulation authority'):
        canonical_design.validate_design(source, rebuild=True)
    assert source == before


def test_project_file_runner_refuses_before_runtime_or_native_actions(backend, tmp_path, monkeypatch, capsys):
    source = {'metadata': {'project_file_only': {
        'schema': 'metaclaw.hfss-project-file-only/1',
        'scope': 'rfic_physical60_cad_setup_only', 'solve_authorized': False}}}
    input_path = tmp_path/'cad-only.yaml'
    input_path.write_text(backend.native_data.dumps(source), encoding='utf-8')
    def forbidden(*args, **kwargs):
        raise AssertionError('Runtime/native work entered before CAD refusal')
    monkeypatch.setattr(backend, 'verify_bound_runtime_context', forbidden)
    monkeypatch.setattr(backend, 'generic_native_solve_acceptance_plan', forbidden)
    with pytest.raises(SystemExit) as error:
        backend.main(['--input', str(input_path), '--preflight', '--require-bound-runtime'])
    assert error.value.code == 2
    assert 'preparation-only owner' in capsys.readouterr().err
    assert sorted(path.name for path in tmp_path.iterdir()) == ['cad-only.yaml']
