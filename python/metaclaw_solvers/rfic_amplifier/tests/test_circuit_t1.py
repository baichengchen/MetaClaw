"""T1 evaluator, journal, snapshot binding and crash windows with a fake ngspice process."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from metaclaw_core import yaml_io
from metaclaw_core import rfic_circuit_t1_contract as contract
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_core.ado.persistence import encode, timestamp
from metaclaw_solvers.rfic_amplifier import circuit_t1 as t1
from metaclaw_solvers.rfic_amplifier import native_boundary, study60
from metaclaw_solvers.rfic_amplifier.circuit_t1 import ArmBlocked, ReplayFailed, TrialJournal

TARGETS = deepcopy(contract.TARGETS)


def _ledger(root, families=None, total=None):
    families = families or {'t1_trial': 38}
    return CampaignLedger(root, {'schema': 'metahz.ado-campaign-allocation/1', 'campaign_id': 't1test_ledger',
                                 'created_at': '2026-09-30T00:00:00.000+00:00',
                                 'total_seconds': total or 120 * sum(families.values()),
                                 'per_job_seconds': 180, 'ram_bytes': 1024 ** 3, 'vram_bytes': 1,
                                 'bank_storage_bytes': 32 * 1024 ** 2, 'families': families})


def _snapshot(tmp_path, fake):
    return t1.capture_snapshot(tmp_path / 'arm' / 'snapshot', repo_root=fake.repo_root, model_root=fake.model_root,
                               validate_live=False)


def _evaluate(tmp_path, fake, indices=contract.BASELINE_INDICES, case='t1ado_b00_t01_a1', ledger=None, **kw):
    arm = tmp_path / 'arm'
    if not (arm / 'snapshot').exists():
        _snapshot(tmp_path, fake)
    ledger = ledger or _ledger(arm)
    run_dir = arm / 'trials' / case
    return t1.evaluate_point(indices, run_dir, ledger=ledger, case=case, model_snapshot=arm / 'snapshot' / 'models',
                             targets=TARGETS, **kw), ledger, run_dir


# ----- native boundary forwarding (legacy defaults preserved) ------------------------
def test_run_reference_fixture_default_forwarding_is_legacy_and_explicit_forwarding_is_exact(monkeypatch, tmp_path):
    seen = []

    class Stop(Exception):
        pass

    def record(deck, run_dir, **kwargs):
        seen.append(kwargs)
        raise Stop
    monkeypatch.setattr(native_boundary, 'execute_native', record)
    fixture = native_boundary.reference_fixture()
    with pytest.raises(Stop):
        native_boundary.run_reference_fixture(fixture, study60.FREQUENCIES_HZ, tmp_path / 'a', ledger='L')
    with pytest.raises(Stop):
        native_boundary.run_reference_fixture(fixture, t1.FREQUENCIES_HZ, tmp_path / 'b', ledger='L', family='t1_trial',
                                              timeout_seconds=120, case='t1ado_r03_t02_a1', model_snapshot='snap')
    legacy, explicit = seen
    assert (legacy['family'], legacy['timeout_seconds'], legacy['case'], legacy['model_snapshot']) == \
        ('qualification', 180, 'direct_native_vbic_RLC_fixture', None)
    assert (explicit['family'], explicit['timeout_seconds'], explicit['case'], explicit['model_snapshot']) == \
        ('t1_trial', 120, 't1ado_r03_t02_a1', 'snap')
    assert explicit['resources']['source_rhs'] == 28 and explicit['resources']['dc_points'] == 1


def test_study60_default_launch_binding_is_unchanged(monkeypatch, tmp_path):
    captured = []

    def fake_execute(deck, run_dir, **kwargs):
        captured.append(kwargs)
        raise RuntimeError('stop')
    monkeypatch.setattr(native_boundary, 'execute_native', fake_execute)
    with pytest.raises(RuntimeError):
        native_boundary.characterize_terminal_network({'c': 1.5, 'b': .9, 'e': 0., 'bn': 0.}, [60e9],
                                                      tmp_path / 'x', ledger='L')
    assert captured[0]['case'] == 'four_terminal_vbic_linearization' and 'family' not in captured[0]


def test_ledger_receipt_is_running_before_process_spawn_and_evaluation_is_charged(fake_native, tmp_path):
    observed = []
    fake_native.hooks.append(lambda index, run_dir: observed.append(
        [(e['case'], e['status'], e['family'], e['timeout_seconds'])
         for e in CampaignLedger(tmp_path / 'arm').snapshot()['executions']]))
    outcome, ledger, run_dir = _evaluate(tmp_path, fake_native)
    assert observed == [[('t1ado_b00_t01_a1', 'running', 't1_trial', 120)]]
    receipt = ledger.snapshot()['executions'][0]
    assert receipt['status'] == 'process_completed' and receipt['resources']['native_launches'] == 1
    assert outcome['status'] in contract.KNOWN_OUTCOMES and len(outcome['S']) == 14
    assert yaml_io.read_yaml(run_dir / 'native-receipt.yaml')['id'] == receipt['id']


def test_native_timeout_uses_forwarded_120_seconds_and_kills_the_owned_process(fake_native, tmp_path, monkeypatch):
    fake_native.default_mode = 'hang'
    clock = {'now': 0.0}

    def monotonic():
        clock['now'] += 7.0
        return clock['now']
    monkeypatch.setattr(native_boundary, 'time', SimpleNamespace(monotonic=monotonic, sleep=lambda s: None))
    with pytest.raises(TimeoutError, match='Native boundary timeout'):
        _evaluate(tmp_path, fake_native)
    receipt = CampaignLedger(tmp_path / 'arm').snapshot()['executions'][0]
    assert receipt['status'] == 'failed_or_interrupted' and receipt['timeout_seconds'] == 120
    assert 120 < clock['now'] <= 150 and len(fake_native.killed) == 1
    assert t1.classify_failure(TimeoutError('Native boundary timeout'), tmp_path) == 'fatal'


def test_cancel_check_inside_watchdog_kills_process_and_classifies_interrupted(fake_native, tmp_path):
    fake_native.default_mode = 'hang'
    calls = {'n': 0}

    def cancel():
        calls['n'] += 1
        return calls['n'] > 3
    with pytest.raises(InterruptedError) as error:
        _evaluate(tmp_path, fake_native, cancel_check=cancel)
    assert len(fake_native.killed) == 1
    assert t1.classify_failure(error.value, tmp_path) == 'interrupted'
    assert CampaignLedger(tmp_path / 'arm').snapshot()['executions'][0]['status'] == 'failed_or_interrupted'


def test_cancel_before_launch_creates_no_ledger_charge(fake_native, tmp_path):
    with pytest.raises(InterruptedError):
        _evaluate(tmp_path, fake_native, cancel_check=lambda: True)
    assert CampaignLedger(tmp_path / 'arm').snapshot()['executions'] == [] and not fake_native.calls


# ----- snapshot binding (direct bytes, no hash workflow) ------------------------------
def test_consumed_models_are_snapshot_copies_and_deck_references_only_them(fake_native, tmp_path):
    outcome, _, run_dir = _evaluate(tmp_path, fake_native)
    snapshot = tmp_path / 'arm' / 'snapshot' / 'models'
    for name in ('cornerHBT.lib', 'sg13g2_hbt_mod.lib', 'sg13g2_hbt_mod_mismatch.lib', 'sg13g2_hbt_stat.lib'):
        assert (run_dir / 'models' / name).read_bytes() == (snapshot / 'ngspice' / name).read_bytes()
    assert outcome['model_binding']['deck_includes'] == ['models/cornerHBT.lib']
    # A live-root edit after capture changes nothing that the run consumed.
    (fake_native.model_root / 'ngspice' / 'sg13g2_hbt_stat.lib').write_text('* edited live\n', encoding='ascii')
    t1.verify_consumed_models(run_dir, snapshot)
    (run_dir / 'models' / 'sg13g2_hbt_stat.lib').write_text('* tampered\n', encoding='ascii')
    with pytest.raises(ValueError, match='differs from the campaign snapshot'):
        t1.verify_consumed_models(run_dir, snapshot)


def test_deck_including_a_non_snapshot_model_is_rejected(fake_native, tmp_path):
    _, _, run_dir = _evaluate(tmp_path, fake_native)
    deck = (run_dir / 'circuit.cir').read_text(encoding='ascii')
    (run_dir / 'circuit.cir').write_text(deck.replace('.lib "models/cornerHBT.lib"', '.lib "D:/live/cornerHBT.lib"'),
                                         encoding='ascii')
    with pytest.raises(ValueError, match='outside the campaign snapshot'):
        t1.verify_consumed_models(run_dir, tmp_path / 'arm' / 'snapshot' / 'models')


def test_snapshot_capture_and_byte_drift_detection(fake_native, tmp_path):
    snapshot = _snapshot(tmp_path, fake_native)
    assert snapshot['comparison'] == 'direct_byte_equality' and len(snapshot['sources']) == len(t1.SNAPSHOT_SOURCES)
    manifest = yaml_io.read_yaml(tmp_path / 'arm' / 'snapshot' / 'manifest.yaml')
    assert manifest['hash_workflow'] == 'none' and 'sha' not in yaml_io.dumps(manifest).lower()
    root = tmp_path / 'arm'
    kw = dict(repo_root=fake_native.repo_root, model_root=fake_native.model_root)
    assert t1.compare_snapshot(root, snapshot, **kw) == []
    target = fake_native.repo_root / 'python/metaclaw_solvers/rfic_amplifier/study60.py'
    target.write_text(target.read_text(encoding='utf-8') + '\n# edit\n', encoding='utf-8')
    (fake_native.model_root / 'LICENSE').write_text('changed\n', encoding='ascii')
    drift = t1.compare_snapshot(root, snapshot, **kw)
    assert any('study60.py' in item for item in drift) and any('models:LICENSE' in item for item in drift)
    with pytest.raises(FileExistsError):
        _snapshot(tmp_path, fake_native)


def test_snapshot_cap_and_missing_inputs_fail_closed(fake_native, tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(contract, 'SNAPSHOT_MAX_BYTES', 1000)
        with pytest.raises(ValueError, match='64 MiB cap'):
            t1.capture_snapshot(tmp_path / 's1', repo_root=fake_native.repo_root, model_root=fake_native.model_root,
                                validate_live=False)
    assert not (tmp_path / 's1').exists() and not (tmp_path / 's1.partial').exists()
    (fake_native.model_root / 'academy' / 'LICENSE').unlink()
    with pytest.raises(FileNotFoundError):
        t1.capture_snapshot(tmp_path / 's2', repo_root=fake_native.repo_root, model_root=fake_native.model_root,
                            validate_live=False)


def test_snapshot_model_list_matches_admitted_models_when_dependencies_exist():
    try:
        live = [p.name for p in t1.admitted_models()]
    except FileNotFoundError:
        pytest.skip('Admitted IHP model dependencies are not installed on this host')
    assert live == [Path(p).name for p in t1.MODEL_FILES if p.startswith('ngspice/')]


# ----- operating point, heat and model limits -------------------------------------------
def _raw(**values):
    base = {'v(collector)': 1.5, 'v(base)': .9, 'v(emitter)': .004, 'v(substrate)': 0.,
            'i(vt0)': .0178, 'i(vt1)': 4e-5, 'v(xq.t)': 35.}
    base.update(values)
    return {key: np.array([complex(value)]) for key, value in base.items()}


def test_operating_point_limits_and_heat_bounds():
    fixture = t1.trial_fixture(contract.BASELINE_INDICES)
    ok = t1.operating_point(_raw(), fixture)
    assert ok['model_limit_violations'] == [] and ok['junction_temperature_C'] == pytest.approx(62.)
    assert ok['VCE_V'] == pytest.approx(1.496) and ok['collector_current_A'] == .0178
    assert any('Junction temperature' in v for v in t1.operating_point(_raw(**{'v(xq.t)': 98.1}), fixture)['model_limit_violations'])
    assert t1.operating_point(_raw(**{'v(xq.t)': 97.9}), fixture)['model_limit_violations'] == []
    assert any('Junction temperature' in v for v in t1.operating_point(_raw(**{'v(xq.t)': -67.1}), fixture)['model_limit_violations'])
    assert any('VCE' in v for v in t1.operating_point(_raw(**{'v(collector)': 1.7}), fixture)['model_limit_violations'])
    assert any('VBE' in v for v in t1.operating_point(_raw(**{'v(base)': .6}), fixture)['model_limit_violations'])
    assert any('Collector current' in v for v in t1.operating_point(_raw(**{'i(vt0)': .030}), fixture)['model_limit_violations'])
    assert t1.operating_point(_raw(**{'i(vt0)': .0299}), fixture)['model_limit_violations'] == []
    with pytest.raises(ValueError, match='Nonfinite'):
        t1.operating_point(_raw(**{'v(xq.t)': math.inf}), fixture)


def test_self_heating_beyond_model_range_makes_point_ineligible(fake_native, tmp_path):
    fake_native.thermal_resistance = 5000.0
    outcome, _, _ = _evaluate(tmp_path, fake_native)
    assert outcome['status'] == 'model_limit_violation' and outcome['rank'] is None and not outcome['eligible']
    assert outcome['dc']['junction_temperature_C'] > 125


def test_fixture_and_catalog_bind_the_existing_study_without_drift():
    assert {k: [c['minimum'] / c['scale'], c['maximum'] / c['scale']] for c in contract.CONTROLS for k in [c['name']]} == \
        {k: list(v) for k, v in study60.PROPOSAL_BOUNDS.items()}
    fixture = t1.trial_fixture(contract.BASELINE_INDICES)
    reference = native_boundary.reference_fixture(1.5, 1.10)
    fixed = {e['id']: e['value'] for e in reference['elements'] if e['id'] not in ('CQ', 'LQ', 'RCQ', 'RLQ')}
    assert {e['id']: e['value'] for e in fixture['elements'] if e['id'] in fixed} == fixed
    boundary = contract._frozen('ado', 120)['model_boundary']['fixed_fixtures']
    assert boundary == {'R1_ohm': fixed['R1'], 'C13_F': fixed['C13'], 'L8_H': fixed['L8'], 'C12_F': fixed['C12'],
                        'RE_ohm': fixed['RE'], 'LE_H': fixed['LE'], 'RSUB_ohm': fixed['RSUB']}
    # Q=13 at 60 GHz for every T1 point, including the T1 baseline.
    parts = {e['id']: e['value'] for e in fixture['elements']}
    assert parts['RCQ'] == pytest.approx(1 / (2 * math.pi * 60e9 * 45e-15 * 13))
    assert contract.MODEL_REVISION == t1.contract.MODEL_REVISION
    from metaclaw_solvers.rfic_amplifier.source_model import MODEL_REVISION
    assert contract.MODEL_REVISION == MODEL_REVISION


def test_targets_spec_is_exactly_the_amplifier_metrics_validator_key_set():
    from metaclaw_core.rfic_inverse_contract import validate_specification
    assert set(contract.TARGETS['spec']) == set(contract.SPEC_KEYS)
    validate_specification(contract.TARGETS['spec'])
    with pytest.raises(ValueError):
        validate_specification({**contract.TARGETS['spec'], **contract.TARGETS['metadata']})


# ----- failure classification -----------------------------------------------------------
def _log(tmp_path, text):
    directory = tmp_path / 'log'
    directory.mkdir(exist_ok=True)
    (directory / 'native.log').write_text(text, encoding='utf-8')
    return directory


@pytest.mark.parametrize('text,expected', [
    ('Warning: Dynamic gmin stepping failed\nUnknown model type npn13g2 - ignored\n', 'fatal'),
    ('doAnalyses: something went wrong\n', 'fatal'),
    ('Warning: Dynamic gmin stepping failed\nWarning: source stepping failed\ndoAnalyses: iteration limit reached\n',
     'native_nonconvergence'),
    ('Warning: True gmin stepping failed\n', 'native_nonconvergence'),
    ('iteration limit reached\nsingular matrix: check node base\n', 'fatal'),
    ('Warning: source stepping failed\nError: unknown subckt: npn13g2\n', 'fatal'),
    ('', 'fatal'),
])
def test_convergence_classification_precedence(tmp_path, text, expected):
    run_dir = _log(tmp_path, text)
    exc = RuntimeError(f'Native boundary failed; inspect {run_dir / "native.log"}')
    assert t1.classify_failure(exc, run_dir) == expected


def test_only_the_native_process_failure_can_be_nonconvergence(tmp_path):
    run_dir = _log(tmp_path, 'Warning: Dynamic gmin stepping failed\n')
    from metaclaw_core.ado.campaign import AllocationExceeded
    for exc in (ValueError('Rank-deficient or ill-conditioned incident-wave basis'),
                RuntimeError('Native boundary artifact ceiling exceeded'), AllocationExceeded('Native boundary failed'),
                TimeoutError('Native boundary timeout'), MemoryError('Native boundary memory ceiling exceeded')):
        assert t1.classify_failure(exc, run_dir) == 'fatal'
    assert t1.classify_failure(InterruptedError('cancel'), run_dir) == 'interrupted'


def test_fake_native_nonconvergence_and_fatal_logs_propagate_as_native_failures(fake_native, tmp_path):
    fake_native.modes = {0: 'nonconvergence', 1: 'mixed'}
    ledger = None
    for index, expected in ((0, 'native_nonconvergence'), (1, 'fatal')):
        case = f't1ado_b00_t01_a{index + 1}'
        with pytest.raises(RuntimeError, match='Native boundary failed') as error:
            _, ledger, run_dir = _evaluate(tmp_path, fake_native, case=case, ledger=ledger)
        ledger = ledger or CampaignLedger(tmp_path / 'arm')
        assert t1.classify_failure(error.value, tmp_path / 'arm' / 'trials' / case) == expected


# ----- journal and crash windows ------------------------------------------------------
@pytest.fixture
def arm(fake_native, tmp_path):
    root = tmp_path / 'arm'
    _snapshot(tmp_path, fake_native)
    ledger = _ledger(root)
    journal = TrialJournal(ledger.store, 't1ado_testarm', 'ado')
    return SimpleNamespace(root=root, ledger=ledger, journal=journal, fake=fake_native,
                           models=root / 'snapshot' / 'models')


def _reserve(arm, sequence=1, attempt=1, indices=contract.BASELINE_INDICES):
    return arm.journal.reserve(candidate_id='t1ado_b00', sequence=sequence, attempt=attempt, indices=indices,
                               attribution={'plan': 'fixed_protocol', 'point': 'fixed_protocol',
                                            'model_execution_id': None}, purpose='fixed_point')


def _launch(arm, trial, **kw):
    return t1.evaluate_point(trial['indices'], arm.root / trial['run_directory'], ledger=arm.ledger, case=trial['id'],
                             model_snapshot=arm.models, targets=TARGETS, **kw)


def _resolve(arm, trial):
    return t1.resolve_reserved(arm.journal, trial, arm.ledger, arm.root, TARGETS, arm.models)


def test_reservation_is_immutable_and_ids_are_never_reused(arm):
    trial = _reserve(arm)
    assert trial['status'] == 'reserved' and trial['id'] == 't1ado_b00_t01_a1'
    with pytest.raises(ValueError):
        _reserve(arm)
    assert [t['id'] for t in arm.journal.trials_for('t1ado_b00')] == ['t1ado_b00_t01_a1']


def test_crash_window_reserved_without_receipt_becomes_uncharged_not_launched(arm):
    trial = _reserve(arm)
    resolved = _resolve(arm, trial)
    assert resolved['status'] == 'not_launched' and resolved['charged'] is False
    assert arm.ledger.snapshot()['executions'] == []
    retry = _reserve(arm, attempt=2)
    assert retry['id'] == 't1ado_b00_t01_a2'


def test_crash_window_running_receipt_blocks_without_mutation(arm):
    trial = _reserve(arm)
    receipt = {'schema': 'metahz.ado-native-execution/1', 'id': 'exec_hardcrash0000001', 'campaign_id': 't1test_ledger',
               'family': 't1_trial', 'case': trial['id'], 'engine': 'ngspice', 'timeout_seconds': 120, 'heavy': False,
               'parent_pid': 1, 'started_at': timestamp(), 'status': 'running', 'resources': {}}
    with sqlite3.connect(arm.ledger.store.database) as db:  # emulate power loss inside ledger.run
        db.execute('INSERT INTO campaign_executions VALUES(?,?,?,?,?,?,?)',
                   (receipt['id'], 't1_trial', 'running', 0, 120, None, encode(receipt)))
    before = arm.ledger.snapshot()
    with pytest.raises(ArmBlocked, match='native_running_unclosed'):
        _resolve(arm, trial)
    assert arm.ledger.snapshot() == before and arm.journal.get(trial['id'])['status'] == 'reserved'


def test_crash_window_completed_receipt_is_recovered_by_reparse_without_launch(arm):
    trial = _reserve(arm)
    live = _launch(arm, trial)  # journal commit "crashes" after the receipt closed
    launches = len(arm.fake.calls)
    recovered = _resolve(arm, trial)
    assert len(arm.fake.calls) == launches and recovered['recovered_from_retained'] is True
    assert recovered['S'] == live['S'] and recovered['metrics'] == live['metrics'] and recovered['rank'] == live['rank']
    assert recovered['charged'] is True and recovered['native']['execution_id'] == live['solver']['receipt_id']


def test_crash_window_completed_receipt_with_missing_output_blocks(arm):
    trial = _reserve(arm)
    _launch(arm, trial)
    (arm.root / trial['run_directory'] / 'reference_3_1.raw').unlink()
    with pytest.raises(ArmBlocked, match='missing or unparsable'):
        _resolve(arm, trial)


def test_crash_window_completed_receipt_without_native_receipt_file_is_still_recovered(arm):
    trial = _reserve(arm)
    _launch(arm, trial)
    (arm.root / trial['run_directory'] / 'native-receipt.yaml').unlink()
    assert _resolve(arm, trial)['status'] in contract.KNOWN_OUTCOMES


def test_crash_window_failed_with_cancel_marker_is_charged_interruption(arm):
    arm.fake.default_mode = 'hang'
    trial = _reserve(arm)
    run_dir = arm.root / trial['run_directory']
    calls = {'n': 0}

    def cancel():
        calls['n'] += 1
        if calls['n'] > 2:
            (run_dir / 'cancel.observed').write_text('reason: user_cancel\n', encoding='ascii')
            return True
        return False
    with pytest.raises(InterruptedError):
        _launch(arm, trial, cancel_check=cancel)
    resolved = _resolve(arm, trial)
    assert resolved['status'] == 'interrupted' and resolved['charged'] is True


def test_crash_window_failed_without_marker_uses_log_classification(arm):
    arm.fake.modes = {0: 'nonconvergence', 1: 'doanalyses_only'}
    first = _reserve(arm)
    with pytest.raises(RuntimeError):
        _launch(arm, first)
    assert _resolve(arm, first)['status'] == 'native_nonconvergence'
    second = _reserve(arm, sequence=1, attempt=2)
    with pytest.raises(RuntimeError):
        _launch(arm, second)
    with pytest.raises(ArmBlocked, match='pinned convergence signature'):
        _resolve(arm, second)


def test_duplicate_ledger_receipts_for_one_attempt_block(arm):
    trial = _reserve(arm)
    for _ in range(2):
        with arm.ledger.run(family='t1_trial', case=trial['id'], engine='ngspice', timeout_seconds=120):
            pass
    with pytest.raises(ArmBlocked, match='multiple ledger receipts'):
        _resolve(arm, trial)


def test_journal_terminal_status_contract_is_enforced(arm):
    trial = _reserve(arm)
    error = {'type': 'InterruptedError', 'message': 'cancelled'}
    with pytest.raises(ValueError, match='never charged'):
        arm.journal.finish(trial, status='not_launched', charged=True, native=None, error=error)
    with pytest.raises(ValueError, match='hold a ledger charge'):
        arm.journal.finish(trial, status='interrupted', charged=False, native=None, error=error)
    with pytest.raises(ValueError, match='error type and message'):
        arm.journal.finish(trial, status='interrupted', charged=True, native={'execution_id': 'exec_x'})
    done = arm.journal.finish(trial, status='interrupted', charged=True, native={'execution_id': 'exec_x'}, error=error)
    with pytest.raises(ValueError, match='Only a reserved trial'):
        arm.journal.finish(done, status='completed', charged=True, native=None)


def _completed(arm):
    trial = _reserve(arm)
    outcome = _launch(arm, trial)
    receipt = arm.ledger.snapshot()['executions'][0]
    return arm.journal.finish(trial, status=outcome['status'], charged=True, native=t1.native_summary(receipt),
                              outcome=outcome)


def test_stored_trials_are_revalidated_on_read_including_s_rederivation(arm):
    done = _completed(arm)
    fresh = TrialJournal(arm.ledger.store, 't1ado_testarm', 'ado')
    assert fresh.get(done['id'])['rank'] == done['rank']
    # An aggregate-invisible row edit: contract aggregates stay consistent, but the
    # row no longer follows from the stored S matrix.
    rows = [dict(row) for row in done['metrics']['band']]
    rows[0]['K'] = (rows[0]['K'] or 0.0) + 1.0
    tampered = {key: value for key, value in done.items() if key not in ('revision', 'updated_at')}
    tampered['metrics'] = dict(done['metrics'], band=rows)
    arm.ledger.store.save(t1.TRIAL_KIND, tampered, done['revision'], 'test_tamper')
    with pytest.raises(ValueError, match='re-derived from its stored S matrix'):
        TrialJournal(arm.ledger.store, 't1ado_testarm', 'ado').get(done['id'])
    with pytest.raises(ValueError, match='another journal'):
        TrialJournal(arm.ledger.store, 't1ado_otherarm', 'ado').get(done['id'])


def test_snapshot_source_list_covers_the_static_import_closure_with_documented_exclusions():
    import ast
    python_root = t1.ROOT / 'python'

    def module_file(name):
        base = python_root / Path(*name.split('.'))
        for candidate in (base.with_suffix('.py'), base / '__init__.py'):
            if candidate.is_file():
                return candidate
        return None

    seen, stack = {}, ['metaclaw_solvers.rfic_amplifier.circuit_t1', 'metaclaw_solvers.rfic_amplifier.circuit_t1_ado']
    while stack:
        name = stack.pop()
        path = module_file(name)
        if path is None or name in seen or not name.startswith(('metaclaw_core', 'metaclaw_solvers')):
            continue
        seen[name] = path
        package = name if path.name == '__init__.py' else name.rsplit('.', 1)[0]
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.Import):
                stack += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                parts = package.split('.')
                module = ('.'.join(parts[:len(parts) - node.level + 1] + ([node.module] if node.module else []))
                          if node.level else node.module)
                stack += [module] + [module + '.' + alias.name for alias in node.names]
    closure = {path.relative_to(t1.ROOT).as_posix() for path in seen.values() if path.name != '__init__.py'}
    captured = set(t1.SNAPSHOT_SOURCES)
    assert closure - captured == set(t1.SNAPSHOT_EXCLUDED_IMPORTS), sorted(closure - captured)
    assert captured <= closure and not captured & set(t1.SNAPSHOT_EXCLUDED_IMPORTS)
    assert t1.SMOKE_SOURCES[:-1] == t1.SNAPSHOT_SOURCES and t1.SMOKE_REFERENCE.endswith('circuit-t1-retained-s1.yaml')


def test_packaged_retained_reference_is_admitted_and_tampering_is_rejected(tmp_path):
    loaded = t1.load_retained_reference(t1.ROOT / t1.SMOKE_REFERENCE)
    assert loaded['frequencies_Hz'] == [58_000_000_000, 60_000_000_000, 62_000_000_000]
    assert loaded['S'].shape == (3, 2, 2) and loaded['case']['Pdc_total_W'] > 0
    from metaclaw_core import yaml_io as yio
    original = yio.read_yaml(t1.ROOT / t1.SMOKE_REFERENCE)
    for name, change in (('fixture', lambda r: r['cases'][0]['fixture']['supplies'].update(VCC=1.5)),
                         ('schema', lambda r: r.update(schema='other/1')),
                         ('frequency', lambda r: r.update(frequencies_Hz=[57e9, 60e9, 62e9])),
                         ('power', lambda r: r['cases'][0].update(Pdc_total_W=-1.0))):
        mutated = deepcopy(original)
        change(mutated)
        path = tmp_path / f'{name}.yaml'
        yio.write_yaml(path, mutated)
        with pytest.raises(ValueError):
            t1.load_retained_reference(path)


def test_study60_forwards_optional_cancellation_and_frozen_models_only_when_given(monkeypatch, tmp_path):
    seen = []

    def direct(fixture, frequencies, directory, **kwargs):
        seen.append(('direct', kwargs))
        raise RuntimeError('stop after recording')
    monkeypatch.setattr(study60, 'run_reference_fixture', direct)
    ledger = _ledger(tmp_path / 'ledger', families={'qualification': 8})
    with pytest.raises(RuntimeError):
        study60.run_study(tmp_path / 'legacy', dict(cq_ff=40.0, lq_ph=100.0, vcc_v=1.4, vbias_v=1.1), ledger)
    check = lambda: False
    with pytest.raises(RuntimeError):
        study60.run_study(tmp_path / 'frozen', dict(cq_ff=40.0, lq_ph=100.0, vcc_v=1.4, vbias_v=1.1), ledger,
                          cancel_check=check, model_snapshot='snap')
    assert seen[0] == ('direct', {'ledger': ledger})
    assert seen[1] == ('direct', {'ledger': ledger, 'cancel_check': check, 'model_snapshot': 'snap'})
    assert yaml_io.read_yaml(tmp_path / 'legacy' / 'study-report.yaml')['status'] == 'failed'


# ----- retained replay ------------------------------------------------------------------
def test_replay_trial_reproduces_the_committed_record_exactly_and_detects_tampering(arm):
    done = _completed(arm)
    launches = len(arm.fake.calls)
    assert t1.replay_trial(done, arm.root, TARGETS, arm.models)['native_launches'] == 0
    assert len(arm.fake.calls) == launches
    raw = arm.root / done['run_directory'] / 'reference_8_0.raw'
    lines = raw.read_text(encoding='ascii').splitlines()
    real, imag = (float(x) for x in lines[-1].split()[-1].split(','))
    lines[-1] = f'\t{real * 1.001!r},{imag!r}'  # one retained current sample changes by 0.1 %
    raw.write_text('\n'.join(lines) + '\n', encoding='ascii')
    with pytest.raises(ReplayFailed, match='differs from the committed trial'):
        t1.replay_trial(done, arm.root, TARGETS, arm.models)


def test_replay_rejects_a_deck_for_a_different_point(arm):
    done = _completed(arm)
    moved = dict(done, indices=dict(contract.PERTURBATION_INDICES))
    with pytest.raises(ReplayFailed, match='deck differs'):
        t1.replay_trial(moved, arm.root, TARGETS, arm.models)
