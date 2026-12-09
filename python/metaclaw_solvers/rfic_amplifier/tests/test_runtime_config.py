"""Installed-runtime configuration tests; no native solver is launched."""
from copy import deepcopy

import pytest

from metaclaw_core import yaml_io
from metaclaw_core.rfic_amplifier_contract import PROJECT_ID
from metaclaw_solvers.rfic_amplifier import runtime_config as config
from metaclaw_solvers.rfic_amplifier import run_policy, source_model, worker, layout


@pytest.fixture(autouse=True)
def isolate_operator_configuration(monkeypatch):
    for name in (config.QUALIFICATION_ENV, config.PLAN_ENV, config.LEDGER_ENV, 'METACLAW_RFIC_NGSPICE'):
        monkeypatch.delenv(name, raising=False)


def allocation():
    return dict(schema=config.PLAN_SCHEMA, project_id=PROJECT_ID,
        recorded_at='2026-09-24T12:00:00.000+00:00', ownership='Isolated test allocation',
        limits=dict(aggregate_native_runs=3, aggregate_native_seconds=180,
            **{family: dict(maximum_runs=3 if family == 'circuit' else 0,
                timeout_seconds=60, memory_bytes=1024 * 1024,
        artifact_bytes=1024 * 1024, threads=2) for family in config.FAMILIES}))


def test_public_reference_profile_omits_operator_executable_path():
    profile = source_model.reference_profile()
    assert profile['solver']['engine'] == 'ngspice'
    assert 'executable' not in profile['solver']


def test_invalid_operator_executable_error_omits_absolute_path(tmp_path, monkeypatch):
    missing = tmp_path / 'missing-ngspice'
    monkeypatch.setenv('METACLAW_RFIC_NGSPICE', str(missing))
    with pytest.raises(FileNotFoundError) as failure:
        source_model.native_executable()
    assert str(missing) not in str(failure.value)


def configure_allocation(tmp_path, monkeypatch):
    plan = tmp_path / 'operator-plan.yaml'
    ledger = tmp_path / 'operator-ledger'
    ledger.mkdir()
    yaml_io.write_yaml(plan, allocation())
    monkeypatch.setenv(config.PLAN_ENV, str(plan))
    monkeypatch.setenv(config.LEDGER_ENV, str(ledger))
    return plan, ledger


def configure_qualification(tmp_path, monkeypatch):
    root = tmp_path / 'qualification'
    circuit = root / 'circuit'
    circuit.mkdir(parents=True)
    yaml_io.write_yaml(circuit / 'model-admission.yaml', dict(
        native_model_load_passed=True, model_revision=source_model.MODEL_REVISION,
        solver_version='ngspice-47 : Circuit level simulation program'))
    yaml_io.write_yaml(circuit / 'numerical-qualification.yaml', dict(
        model_revision=source_model.MODEL_REVISION, dc_ac_passed=True, nonlinear_passed=True))
    monkeypatch.setenv(config.QUALIFICATION_ENV, str(root))
    return root


def test_legacy_locations_and_lightweight_campaign_plan_still_work(tmp_path):
    plan = tmp_path / 'legacy.yaml'
    yaml_io.write_yaml(plan, {'limits': {'legacy': True}})
    selected, ledger = config.load_allocation(plan, tmp_path / 'legacy-ledger')
    assert selected == {'limits': {'legacy': True}}
    assert ledger == tmp_path / 'legacy-ledger'
    assert config.qualification_root(tmp_path / 'legacy-evidence') == tmp_path / 'legacy-evidence'
    assert not ledger.exists()


@pytest.mark.parametrize('name', [config.PLAN_ENV, config.LEDGER_ENV])
def test_partial_allocation_never_falls_back(tmp_path, monkeypatch, name):
    monkeypatch.setenv(name, str(tmp_path))
    with pytest.raises(ValueError, match='configured together'):
        config.load_allocation(tmp_path / 'must-not-read.yaml', tmp_path / 'must-not-create')


@pytest.mark.parametrize('value', ['', 'relative/plan.yaml'])
def test_explicit_plan_requires_absolute_existing_path(tmp_path, monkeypatch, value):
    _, ledger = configure_allocation(tmp_path, monkeypatch)
    monkeypatch.setenv(config.PLAN_ENV, value)
    with pytest.raises(ValueError, match='absolute'):
        config.load_allocation(None, None)
    assert list(ledger.iterdir()) == []


def test_description_does_not_create_missing_explicit_ledger(tmp_path, monkeypatch):
    configure_allocation(tmp_path, monkeypatch)
    missing = tmp_path / 'unprovisioned-ledger'
    monkeypatch.setenv(config.LEDGER_ENV, str(missing))
    with pytest.raises(FileNotFoundError, match=config.LEDGER_ENV):
        run_policy.remaining_allowance()
    assert not missing.exists()


@pytest.mark.parametrize('change', [
    {'schema': 'unknown'}, {'project_id': 'another-project'}, {'ownership': ''},
    {'recorded_at': '2026-09-24T12:00:00'}, {'limits': {}},
])
def test_invalid_explicit_allocation_is_rejected(tmp_path, monkeypatch, change):
    plan, _ = configure_allocation(tmp_path, monkeypatch)
    value = allocation()
    value.update(change)
    yaml_io.write_yaml(plan, value, overwrite=True)
    with pytest.raises(ValueError):
        run_policy.remaining_allowance()


@pytest.mark.parametrize('field,value', [
    ('aggregate_native_runs', True), ('aggregate_native_seconds', float('inf')),
    ('aggregate_native_seconds', -1),
])
def test_invalid_aggregate_limits_are_rejected(field, value):
    plan = allocation()
    plan['limits'][field] = value
    with pytest.raises(ValueError):
        config.validate_plan(plan)


@pytest.mark.parametrize('field,value', [
    ('maximum_runs', -1), ('timeout_seconds', 0), ('memory_bytes', None),
    ('artifact_bytes', 1.5), ('threads', True),
])
def test_invalid_native_limits_are_rejected(field, value):
    plan = allocation()
    plan['limits']['circuit'][field] = value
    with pytest.raises(ValueError):
        config.validate_plan(plan)


@pytest.mark.parametrize('family', ['circuit', 'nonlinear'])
@pytest.mark.parametrize('threads', [1, 3])
def test_allocation_cannot_misstate_enforced_native_thread_limit(family, threads):
    plan = allocation()
    plan['limits'][family]['threads'] = threads
    with pytest.raises(ValueError, match='enforced native limit of 2'):
        config.validate_plan(plan)


@pytest.mark.parametrize('selection', ['missing', 'directory', 'relative', 'empty'])
def test_invalid_explicit_executable_never_uses_available_fallback(tmp_path, monkeypatch, selection):
    fallback = tmp_path / 'ngspice-47' / 'Spice64' / 'bin' / 'ngspice_con.exe'
    fallback.parent.mkdir(parents=True)
    fallback.write_bytes(b'test-only file; never executed')
    monkeypatch.setattr(source_model, 'DEPENDENCIES', tmp_path)
    choices = dict(missing=str(tmp_path / 'missing.exe'), directory=str(tmp_path),
                   relative='relative.exe', empty='')
    monkeypatch.setenv('METACLAW_RFIC_NGSPICE', choices[selection])
    with pytest.raises((FileNotFoundError, ValueError), match='METACLAW_RFIC_NGSPICE'):
        source_model.native_executable()


def test_valid_explicit_executable_is_selected_without_fallback_search(tmp_path, monkeypatch):
    selected = tmp_path / 'operator-ngspice.exe'
    selected.write_bytes(b'test-only file; never executed')
    monkeypatch.setenv('METACLAW_RFIC_NGSPICE', str(selected))
    assert source_model.native_executable() == selected.resolve()


def test_unconfigured_executable_never_uses_path(tmp_path, monkeypatch):
    monkeypatch.setattr(source_model, 'DEPENDENCIES', tmp_path)
    monkeypatch.setenv('PATH', str(tmp_path))
    (tmp_path / 'ngspice.exe').write_bytes(b'not an admitted executable')
    assert source_model.native_executable() is None


def test_explicit_ledger_accounting_preserves_history(tmp_path, monkeypatch):
    _, ledger = configure_allocation(tmp_path, monkeypatch)
    yaml_io.write_yaml(ledger / 'prior.yaml', dict(family='circuit', timeout_seconds=60,
        elapsed_seconds=10, status='process_completed'))
    # These unusable legacy paths demonstrate that no source-tree fallback is read.
    monkeypatch.setattr(run_policy, 'EVIDENCE', tmp_path / 'absent-source')
    monkeypatch.setattr(run_policy, 'PLAN', tmp_path / 'absent-plan.yaml')
    before = (ledger / 'prior.yaml').read_bytes()
    allowance = run_policy.remaining_allowance()
    assert allowance['aggregate_runs_remaining'] == 2
    assert allowance['aggregate_seconds_remaining'] == 170
    assert allowance['families']['circuit'] == dict(runs_remaining=2, allowed=True)
    assert not allowance['families']['nonlinear']['allowed']
    assert (ledger / 'prior.yaml').read_bytes() == before
    assert len(list(ledger.iterdir())) == 1


def test_qualification_never_substitutes_missing_receipts(tmp_path, monkeypatch):
    root = configure_qualification(tmp_path, monkeypatch)
    assert config.qualification_root(tmp_path / 'unused-source') == root
    (root / 'circuit' / 'numerical-qualification.yaml').unlink()
    with pytest.raises(FileNotFoundError, match='numerical-qualification.yaml'):
        config.qualification_root(tmp_path / 'unused-source')


def test_external_receipts_preserve_model_revision_gate(tmp_path, monkeypatch):
    root = configure_qualification(tmp_path, monkeypatch)
    monkeypatch.setattr(source_model, 'EVIDENCE', config.qualification_root(None) / 'circuit')
    monkeypatch.setattr(source_model, 'admitted_models', lambda: ())
    monkeypatch.setattr(source_model, 'native_executable', lambda: tmp_path / 'operator-ngspice.exe')
    monkeypatch.setattr(source_model, 'native_version', lambda _: 'ngspice-47 : Circuit level simulation program')
    assert source_model.reference_profile()['capabilities']['dc_ac']['ready']
    monkeypatch.setattr(source_model, 'native_version', lambda _: 'ngspice-99 : unrelated binary')
    mismatch = source_model.reference_profile()
    assert not mismatch['capabilities']['dc_ac']['ready']
    assert 'differs from recorded qualification' in mismatch['capabilities']['dc_ac']['reason']
    monkeypatch.setattr(source_model, 'native_version', lambda _: 'ngspice-47 : Circuit level simulation program')
    path = root / 'circuit' / 'numerical-qualification.yaml'
    invalid = yaml_io.read_yaml(path)
    invalid['model_revision'] = 'unqualified-model'
    yaml_io.write_yaml(path, invalid, overwrite=True)
    assert not source_model.reference_profile()['capabilities']['dc_ac']['ready']


def test_worker_reads_passive_diagnostic_from_qualification_not_ledger(tmp_path, monkeypatch):
    root = configure_qualification(tmp_path, monkeypatch)
    configure_allocation(tmp_path, monkeypatch)
    diagnostic = root / 'layout-em' / 'native-refinement.yaml'
    diagnostic.parent.mkdir()
    yaml_io.write_yaml(diagnostic, dict(native_execution=True,
        admitted_for_circuit_or_UI_fields=False, geometry_fidelity=False))
    profile = dict(project={}, admitted_settings={}, capabilities={
        'dc_ac': dict(ready=True), 'nonlinear': dict(ready=True)})
    monkeypatch.setattr(worker, 'reference_profile', lambda: deepcopy(profile))
    monkeypatch.setattr(layout, 'resolve_layout', lambda _: {})
    monkeypatch.setattr(run_policy, 'EVIDENCE', tmp_path / 'absent-source')
    model = worker.describe()
    assert model['readiness']['passive_diagnostic']['geometry_fidelity'] is False
    assert model['capabilities']['dc_ac']['ready']
    assert not model['capabilities']['nonlinear']['ready']
    assert not model['capabilities']['passive_em']['ready']
    assert 'via solids' in model['capabilities']['passive_em']['reason']
