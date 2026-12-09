"""End-to-end T1 arms through the real FeedbackController with fake native and model processes.

Only process creation (ngspice) and the Ollama HTTP transport are replaced.
Journals, ledgers, search events, controller state, replay and comparison are
the production implementations. No test launches ngspice or model inference.
"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from metaclaw_core import yaml_io
from metaclaw_core import rfic_circuit_t1_contract as contract
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_core.ado.ollama import ModelIntervention, OllamaClient
from metaclaw_core.ado.persistence import encode, timestamp
from metaclaw_solvers.rfic_amplifier import circuit_t1 as t1
from metaclaw_solvers.rfic_amplifier import circuit_t1_ado as ado
from metaclaw_solvers.rfic_amplifier.circuit_t1 import ArmBlocked, ReplayFailed, TrialJournal

CONTROL_SETS = (['cq_ff', 'lq_ph'], ['vcc_v', 'vbias_v'], ['lq_ph'], ['cq_ff', 'lq_ph', 'vcc_v', 'vbias_v'],
                ['cq_ff'], ['lq_ph', 'vbias_v'])


class Crash(BaseException):
    """Abrupt worker death between two commits (not an ordinary Exception)."""


def default_plan(evidence):
    rejected = evidence['previous_rejection']
    shift = 1 if rejected else 0
    controls = CONTROL_SETS[(evidence['round'] - 1 + shift) % len(CONTROL_SETS)]
    return {'schema': contract.PLAN_SCHEMA, 'parent_candidate_id': evidence['parent']['candidate_id'],
            'start_trial_id': evidence['offered_trials'][0]['trial_id'], 'controls': controls,
            'initial_step': 2 if rejected else 4,
            'hypothesis': f'Round {evidence["round"]}: move {"/".join(controls)} from the best offered trial.'}


class FakeModel:
    """Scripted local model that reads the real evidence; no inference happens."""

    def __init__(self, script=(), installed=('gemma4:e4b',)):
        self.script, self.installed, self.chats, self.tags = list(script), installed, [], 0
        self.client = OllamaClient('http://127.0.0.1:11434', synthetic_transport=True, transport=self.transport, clock=lambda: 0.0)

    def transport(self, path, body, timeout):
        if path == '/api/tags':
            self.tags += 1
            return {'models': [{'name': name, 'digest': 'fake', 'size': 1} for name in self.installed]}
        evidence = yaml_io.loads(body['messages'][1]['content'])['evidence']
        self.chats.append({'timeout': timeout, 'evidence': evidence, 'body': deepcopy(body)})
        item = self.script.pop(0) if self.script else default_plan
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            item = item(evidence)
        if isinstance(item, dict) and item.get('__provider__'):
            return item['response']
        content = item if isinstance(item, str) else yaml_io.dumps(item)
        return {'model': 'gemma4:e4b', 'done': True, 'done_reason': 'stop', 'total_duration': 1,
                'message': {'role': 'assistant', 'content': content}}


def init_arm(fake, root, arm, pair='t1pair_test'):
    return ado.init_campaign(root, arm=arm, pair_id=pair, repo_root=fake.repo_root, model_root=fake.model_root,
                             validate_live=False, native_probe=fake.probe)


def run(fake, root, **kw):
    return ado.run_arm(root, repo_root=fake.repo_root, model_root=fake.model_root, native_probe=fake.probe, **kw)


def reference_prefix(paired, root):
    """The resumed arm must equal the uninterrupted reference over the same charged prefix."""
    mine = history(root, 'control')
    assert mine == history(paired.control, 'control')[:len(mine)]
    return mine


def reconcile(root, reason='explicit test reconciliation after an observed interruption'):
    return ado.reconcile_arm(root, reason)


def stop_after(monkeypatch, rounds):
    """Write the real cancel file once N feedback rounds completed (round boundary)."""
    original = ado.CircuitT1Domain.cancelled

    def cancelled(self):
        state = self.controller_state()
        if state and state['live_feedback_rounds'] >= rounds:
            self.cancel_path.write_text('stop requested by test\n', encoding='ascii')
        return original(self)
    monkeypatch.setattr(ado.CircuitT1Domain, 'cancelled', cancelled)


def history(root, arm):
    """Observed and cached search points of all rounds in commit order."""
    store = CampaignLedger(root).store
    items = []
    for index in range(1, 7):
        candidate = contract.candidate_id(arm, 'round', index)
        for sequence in range(1, 10_000):
            try:
                event = store.get(contract.event_id(candidate, sequence))
            except KeyError:
                break
            if event['kind'] in ('observe', 'cache_hit'):
                items.append((event['kind'], event['point_key']))
    return items


def events_of(root, candidate):
    store = CampaignLedger(root).store
    result = []
    for sequence in range(1, 10_000):
        try:
            result.append(store.get(contract.event_id(candidate, sequence)))
        except KeyError:
            return result
    return result


def executions(root, family=None):
    return [e for e in CampaignLedger(root).snapshot()['executions'] if family is None or e['family'] == family]


def state_of(root):
    campaign = ado.load_campaign(root)
    return CampaignLedger(root).store.get(campaign['id'])


def emulate_power_loss(root, case, family='t1_trial'):
    """Insert a running receipt exactly as a hard crash inside ledger.run would leave it."""
    receipt = {'schema': 'metahz.ado-native-execution/1', 'id': 'exec_powerloss000001',
               'campaign_id': ado.load_campaign(root)['id'], 'family': family, 'case': case, 'engine': 'ngspice',
               'timeout_seconds': 120, 'heavy': False, 'parent_pid': os.getpid(), 'started_at': timestamp(),
               'status': 'running', 'resources': {}}
    with sqlite3.connect(Path(root) / 'ado.sqlite3') as db:
        db.execute('INSERT INTO campaign_executions VALUES(?,?,?,?,?,?,?)',
                   (receipt['id'], family, 'running', 0, 120, None, encode(receipt)))


@pytest.fixture(scope='module')
def paired(module_fake):
    fake = module_fake
    control, ado_root = fake.base / 'control', fake.base / 'ado'
    init_arm(fake, control, 'control')
    init_arm(fake, ado_root, 'ado')
    control_status = run(fake, control)
    model = FakeModel()
    ado_status = run(fake, ado_root, client=model.client)
    return SimpleNamespace(fake=fake, control=control, ado=ado_root, control_status=control_status,
                           ado_status=ado_status, model=model)


# ----- reference arms -------------------------------------------------------------
def test_control_arm_spends_exactly_its_charged_budget_without_any_model(paired):
    status = paired.control_status
    assert status['derived_status'] == 'completed' and status['live_feedback_rounds'] == 6
    assert status['charged_native_attempts'] == 38 and status['model_requests'] == 0
    assert ado.load_campaign(paired.control)['allocation']['families'] == {'t1_trial': 38}
    state = state_of(paired.control)
    assert all(p['receipt']['model_calls'] == 0 and p['receipt']['planner'] == 'deterministic_control'
               for row in state['rounds'] for p in row['proposals'])
    for candidate in state['candidates'][2:]:
        assert candidate['attribution'] == 'deterministic_control' and candidate['model_execution_id'] is None
    assert not (paired.control / 'model-requests').exists()
    evaluations = state['evaluations']
    assert [e['charged_attempts'] for e in evaluations] == [1, 1, 6, 6, 6, 6, 6, 6]
    for evaluation in evaluations:
        contract.validate_batch(evaluation)
    # Persistent state: each round starts exactly where the previous one stopped.
    for index in range(2, 7):
        previous = events_of(paired.control, contract.candidate_id('control', 'round', index - 1))
        current = events_of(paired.control, contract.candidate_id('control', 'round', index))[0]
        assert current['kind'] == 'start' and current['start_state'] == previous[-1]['state_after']


def test_ado_arm_records_real_model_receipts_and_attributes_every_trial(paired):
    status, model = paired.ado_status, paired.model
    assert status['derived_status'] == 'completed' and status['live_feedback_rounds'] == 6
    assert status['charged_native_attempts'] <= 38 and status['model_requests'] == len(model.chats) >= 6
    model_receipts = executions(paired.ado, 'model')
    assert all(e['timeout_seconds'] == 90 and e['heavy'] for e in model_receipts)
    assert [chat['timeout'] for chat in model.chats] == [90] * len(model.chats)
    state = state_of(paired.ado)
    retained = sorted((paired.ado / 'model-requests').glob('*.yaml'))
    assert len(retained) == len(model_receipts)
    for row in state['rounds']:
        accepted = [p for p in row['proposals'] if not p.get('rejection')]
        receipt = accepted[-1]['receipt']
        assert receipt['prompt_version'] == 'ado.rfic.circuit-plan.v1' and receipt['automatic_retries'] == 0
        record = yaml_io.read_yaml(paired.ado / receipt['retained_request'], max_bytes=2 * 1024 * 1024)
        assert record['outcome'] == 'accepted' and record['execution_id'] == receipt['execution_id']
        chat = next(call for call in record['calls'] if call['path'] == '/api/chat')
        assert chat['timeout_seconds'] == 90 and chat['request']['options']['temperature'] == 0
        assert chat['response']['message']['content']
    journal = TrialJournal(CampaignLedger(paired.ado).store, ado.load_campaign(paired.ado)['id'], 'ado')
    for candidate in state['candidates'][2:]:
        assert candidate['attribution'] == 'model_proposal' and candidate['model_execution_id'].startswith('exec_')
        for trial in journal.trials_for(candidate['id']):
            assert trial['attribution'] == {'plan': 'model_proposal', 'point': 'optimizer_refinement',
                                            'model_execution_id': candidate['model_execution_id']}


def test_model_consumes_prior_numerical_feedback_from_its_own_arm_only(paired):
    chats = paired.model.chats
    first_ids = {t['trial_id'] for t in chats[0]['evidence']['offered_trials']}
    assert first_ids == {'t1ado_b00_t01_a1', 't1ado_p00_t01_a1'}
    later = {t['trial_id'] for chat in chats[1:] for t in chat['evidence']['offered_trials']}
    assert any(identity.startswith('t1ado_r0') for identity in later)
    assert all(len(chat['evidence']['offered_trials']) <= 8 for chat in chats)
    assert chats[-1]['evidence']['recent_plans'] and chats[-1]['evidence']['budget']['remaining_model_requests'] >= 0
    for chat in chats:
        text = chat['body']['messages'][1]['content']
        assert 't1ctl' not in text and len(text.encode('utf-8')) + len(chat['body']['messages'][0]['content']) <= 16384


def test_perturbation_causality_and_replay_only_verification(paired):
    for root in (paired.control, paired.ado):
        state = state_of(root)
        causality = state['geometry_causality']
        assert causality['passed'] and causality['dc_agreement']['passed']
        assert causality['complete_S_relative_change'] > 1e-6
        verification = state['verification']
        assert verification['native_launches'] == 0 and verification['model_calls'] == 0 and verification['passed']
        assert verification['replayed_trials'] == sum(1 for e in executions(root, 't1_trial'))


def test_status_and_readiness_are_read_only(paired):
    before = CampaignLedger(paired.control).snapshot()
    calls = len(paired.fake.calls)
    status = ado.arm_status(paired.control)
    readiness = ado.arm_readiness(paired.control, repo_root=paired.fake.repo_root, model_root=paired.fake.model_root,
                                  native_probe=paired.fake.probe)
    assert readiness['ready'] and not readiness['native_launched'] and not readiness['model_inference_requested']
    assert status['best_trial_id'] and status['partial'] is False
    assert CampaignLedger(paired.control).snapshot() == before and len(paired.fake.calls) == calls


# ----- model failures ---------------------------------------------------------------
def test_malformed_reply_is_a_counted_rejection_with_retained_raw_output(fake_native, tmp_path, monkeypatch):
    root = tmp_path / 'ado'
    init_arm(fake_native, root, 'ado')
    stop_after(monkeypatch, 1)
    model = FakeModel(script=['- [unclosed', {'__provider__': True, 'response': {
        'model': 'gemma4:e4b', 'done': False, 'done_reason': 'length', 'message': {'role': 'assistant', 'content': 'x'}}}])
    status = run(fake_native, root, client=model.client)
    assert status['derived_status'] == 'paused' and status['live_feedback_rounds'] == 1
    row = state_of(root)['rounds'][0]
    assert [p['receipt'].get('outcome') for p in row['proposals'][:2]] == ['rejected_output', 'rejected_output']
    assert 'MODEL_OUTPUT_INVALID' in row['proposals'][0]['rejection']
    assert 'MODEL_OUTPUT_INCOMPLETE' in row['proposals'][1]['rejection']
    assert all('proposal' not in p['receipt'] and 'prompt_version' not in p['receipt'] for p in row['proposals'][:2])
    assert row['proposals'][2]['receipt']['prompt_version'] == 'ado.rfic.circuit-plan.v1'
    first = yaml_io.read_yaml(root / row['proposals'][0]['receipt']['retained_request'], max_bytes=2 * 1024 * 1024)
    chat = next(call for call in first['calls'] if call['path'] == '/api/chat')
    assert chat['response']['message']['content'] == '- [unclosed' and first['intervention_code'] == 'MODEL_OUTPUT_INVALID'
    assert len(executions(root, 'model')) == 3 and status['model_requests'] == 3


def test_model_unavailable_is_fatal_retained_and_not_resumable(fake_native, tmp_path):
    root = tmp_path / 'ado'
    init_arm(fake_native, root, 'ado')
    model = FakeModel(script=[ModelIntervention('MODEL_UNAVAILABLE', 'Local Ollama failed')])
    status = run(fake_native, root, client=model.client)
    assert status['derived_status'] == 'failed' and status['terminal']['reason'] == 'model_intervention_model_unavailable'
    receipts = executions(root, 'model')
    assert len(receipts) == 1 and receipts[0]['status'] == 'failed_or_interrupted'
    record = yaml_io.read_yaml(next((root / 'model-requests').glob('*.yaml')), max_bytes=2 * 1024 * 1024)
    assert record['outcome'] == 'fatal_intervention'
    assert next(c for c in record['calls'] if c['path'] == '/api/chat')['transport_error']['code'] == 'MODEL_UNAVAILABLE'
    with pytest.raises(ArmBlocked, match='terminal'):
        reconcile(root)
    with pytest.raises(ArmBlocked, match='terminal'):
        run(fake_native, root, client=model.client)


def test_three_rejected_plans_end_the_ado_arm_without_fallback(fake_native, tmp_path):
    root = tmp_path / 'ado'
    init_arm(fake_native, root, 'ado')
    stale = lambda evidence: dict(default_plan(evidence), parent_candidate_id='t1ado_r09')
    foreign = lambda evidence: dict(default_plan(evidence), start_trial_id='t1ctl_b00_t01_a1')
    extra = lambda evidence: dict(default_plan(evidence), cq_ff=45.0)
    model = FakeModel(script=[stale, foreign, extra])
    status = run(fake_native, root, client=model.client)
    assert status['derived_status'] == 'failed' and 'ado_model_or_contract_failed' in status['error']
    row = state_of(root)['rounds'][0]
    assert ['stale' in row['proposals'][0]['rejection'], 'offered' in row['proposals'][1]['rejection'],
            'exactly' in row['proposals'][2]['rejection']] == [True, True, True]
    assert status['charged_native_attempts'] == 2 and len(executions(root, 'model')) == 3
    again = run(fake_native, root, client=model.client)
    assert again['derived_status'] == 'failed' and len(model.chats) == 3  # no new model request on re-run


def test_exhausted_plan_is_rejected_and_a_continuation_is_not_a_duplicate(fake_native, tmp_path, monkeypatch):
    root = tmp_path / 'ado'
    init_arm(fake_native, root, 'ado')
    stop_after(monkeypatch, 2)
    single = lambda evidence: {'schema': contract.PLAN_SCHEMA, 'parent_candidate_id': evidence['parent']['candidate_id'],
                               'start_trial_id': 't1ado_b00_t01_a1', 'controls': ['vcc_v'], 'initial_step': 1,
                               'hypothesis': 'Lower collector supply by one lattice step.'}
    model = FakeModel(script=[single, single])
    status = run(fake_native, root, client=model.client)
    state = state_of(root)
    first = state['evaluations'][2]
    if first['compass']['termination'] == 'converged':
        rejection = state['rounds'][1]['proposals'][0]['rejection']
        assert 'exhausted' in rejection and first['unspent_attempts'] == 6 - first['charged_attempts']
    else:  # the downward move improved: the identical plan continues with a new first point
        assert state['rounds'][1]['proposals'][0].get('rejection') is None
    assert status['live_feedback_rounds'] == 2


# ----- cancellation, deadline and crash windows -------------------------------------------
def test_round_boundary_cancel_pauses_and_resumes_without_reconcile(fake_native, tmp_path, monkeypatch):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    with monkeypatch.context() as patch:
        stop_after(patch, 2)
        paused = run(fake_native, root)
    assert paused['derived_status'] == 'paused' and paused['pending'] is None and paused['live_feedback_rounds'] == 2
    (root / 'cancel.requested').unlink()
    resumed = run(fake_native, root)
    assert resumed['derived_status'] == 'completed' and resumed['charged_native_attempts'] == 38


def test_cancel_during_native_is_charged_and_the_same_point_relaunches_after_reconcile(fake_native, tmp_path, module_fake, paired):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')

    def cancel_on(index, run_dir):
        if index == 5:
            (root / 'cancel.requested').write_text('user stop\n', encoding='ascii')
    fake_native.hooks.append(cancel_on)
    paused = run(fake_native, root)
    assert paused['derived_status'] == 'paused' and paused['pending']['kind'] == 'evaluation'
    interrupted = [t for t in TrialJournal(CampaignLedger(root).store, ado.load_campaign(root)['id'], 'control').trials_for('t1ctl_r01')
                   if t['status'] == 'interrupted']
    assert len(interrupted) == 1 and interrupted[0]['charged']
    assert (root / interrupted[0]['run_directory'] / 'cancel.observed').is_file()
    (root / 'cancel.requested').unlink()
    fake_native.hooks.clear()
    launches = len(fake_native.calls)
    waiting = run(fake_native, root)  # an unreconciled operation is never silently replayed
    assert waiting['derived_status'] == 'interrupted' and len(fake_native.calls) == launches
    result = reconcile(root)
    assert result['retry_operation']['kind'] == 'evaluation' and result['ledger_mutated'] is False
    done = run(fake_native, root)
    assert done['derived_status'] == 'completed' and done['charged_native_attempts'] == 38
    relaunch = contract.trial_id(interrupted[0]['candidate_id'], interrupted[0]['sequence'], 2)
    assert TrialJournal(CampaignLedger(root).store, ado.load_campaign(root)['id'], 'control').get(relaunch)['point_key'] == \
        interrupted[0]['point_key']
    reference = history(paired.control, 'control')
    mine = history(root, 'control')
    # One persistent search: the interrupted charge only shortens the same trajectory.
    assert mine == reference[:len(mine)] and len(mine) < len(reference)


def test_crash_after_trial_commit_before_observation_recovers_without_relaunch(fake_native, tmp_path, monkeypatch, paired):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    original = ado.CircuitT1Domain._observe
    calls = {'n': 0}

    def crash_once(self, *args):
        calls['n'] += 1
        if calls['n'] == 3:
            raise Crash('worker died after the trial commit')
        return original(self, *args)
    monkeypatch.setattr(ado.CircuitT1Domain, '_observe', crash_once)
    stop_after(monkeypatch, 2)
    with pytest.raises(Crash):
        run(fake_native, root)
    launches = len(fake_native.calls)
    interrupted = run(fake_native, root)
    assert interrupted['derived_status'] == 'interrupted' and len(fake_native.calls) == launches
    assert reconcile(root)['resolved_trials'] == []
    done = run(fake_native, root)
    assert done['derived_status'] == 'paused' and done['live_feedback_rounds'] == 2
    assert done['charged_native_attempts'] == 14 and len(fake_native.calls) == 14  # the observed trial never relaunched
    assert len(reference_prefix(paired, root)) > 12


def test_crash_between_reservation_and_launch_is_uncharged(fake_native, tmp_path, monkeypatch, paired):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    original = t1.evaluate_point
    calls = {'n': 0}

    def crash_before_ledger(*args, **kwargs):
        calls['n'] += 1
        if calls['n'] == 4:
            raise Crash('worker died before the ledger reservation')
        return original(*args, **kwargs)
    monkeypatch.setattr(t1, 'evaluate_point', crash_before_ledger)
    stop_after(monkeypatch, 2)
    with pytest.raises(Crash):
        run(fake_native, root)
    assert len(executions(root, 't1_trial')) == 3
    result = reconcile(root)
    assert result['resolved_trials'] == [{'trial_id': 't1ctl_r01_t02_a1', 'status': 'not_launched', 'charged': False}]
    done = run(fake_native, root)
    assert done['derived_status'] == 'paused' and done['charged_native_attempts'] == 14
    journal = TrialJournal(CampaignLedger(root).store, ado.load_campaign(root)['id'], 'control')
    assert journal.get('t1ctl_r01_t02_a2')['point_key'] == journal.get('t1ctl_r01_t02_a1')['point_key']
    assert len(reference_prefix(paired, root)) > 12


def test_crash_after_ledger_close_before_journal_commit_recovers_from_retained_output(fake_native, tmp_path, monkeypatch, paired):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    original = TrialJournal.finish
    calls = {'n': 0}

    def crash_once(self, trial, **kwargs):
        if kwargs.get('status') == 'completed' and not kwargs.get('recovered'):
            calls['n'] += 1
            if calls['n'] == 5:
                raise Crash('worker died before the terminal journal commit')
        return original(self, trial, **kwargs)
    monkeypatch.setattr(TrialJournal, 'finish', crash_once)
    stop_after(monkeypatch, 2)
    with pytest.raises(Crash):
        run(fake_native, root)
    launches = len(fake_native.calls)
    result = reconcile(root)
    assert result['resolved_trials'][0]['charged'] and len(fake_native.calls) == launches
    recovered = TrialJournal(CampaignLedger(root).store, ado.load_campaign(root)['id'], 'control').get(
        result['resolved_trials'][0]['trial_id'])
    assert recovered['recovered_from_retained'] is True and result['resolved_trials'][0]['trial_id'] == 't1ctl_r01_t03_a1'
    done = run(fake_native, root)
    assert done['derived_status'] == 'paused' and done['charged_native_attempts'] == 14 and len(fake_native.calls) == 14
    assert len(reference_prefix(paired, root)) > 12


def test_running_unclosed_receipt_blocks_reconcile_readiness_and_status(fake_native, tmp_path, monkeypatch):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    stop_after(monkeypatch, 1)
    run(fake_native, root)
    emulate_power_loss(root, 't1ctl_r02_t01_a1')
    before = CampaignLedger(root).snapshot()
    with pytest.raises(ArmBlocked, match='native_running_unclosed'):
        reconcile(root)
    readiness = ado.arm_readiness(root, repo_root=fake_native.repo_root, model_root=fake_native.model_root,
                                  native_probe=fake_native.probe)
    assert not readiness['ready'] and any(b.startswith('LEDGER_RUNNING_UNCLOSED') for b in readiness['blockers'])
    assert ado.arm_status(root)['derived_status'] == 'blocked_running_unclosed'
    assert CampaignLedger(root).snapshot() == before


class Clock:
    def __init__(self, now=1_900_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def test_deadline_stops_before_a_launch_and_is_partial_not_resumable(fake_native, tmp_path):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    clock = Clock()

    def advance(index, run_dir):
        if index == 4:  # mid-batch: the next launch has only 119 s of reserve left
            clock.now += contract.WALL_CLOCK_SECONDS - contract.COMMIT_MARGIN_SECONDS - 119
    fake_native.hooks.append(advance)
    status = run(fake_native, root, clock=clock)
    assert status['derived_status'] == 'deadline_reached' and status['partial']
    assert status['charged_native_attempts'] == 5 and len(fake_native.calls) == 5
    assert (root / ado.DEADLINE_FILE).is_file() and status['pending']['kind'] == 'evaluation'
    assert len(TrialJournal(CampaignLedger(root).store, ado.load_campaign(root)['id'], 'control').trials_for('t1ctl_r01')) == 3
    assert all(e['status'] != 'running' for e in executions(root))
    with pytest.raises(ArmBlocked, match='deadline'):
        run(fake_native, root, clock=clock)
    with pytest.raises(ArmBlocked, match='deadline'):
        reconcile(root)


def test_watchdog_deadline_interrupts_a_running_native_process(fake_native, tmp_path):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    clock = Clock()
    fake_native.modes = {2: 'hang'}

    def jump(index, run_dir):
        if index == 2:
            clock.now += contract.WALL_CLOCK_SECONDS
    fake_native.hooks.append(jump)
    status = run(fake_native, root, clock=clock)
    assert status['derived_status'] == 'deadline_reached' and len(fake_native.killed) == 1
    trial = TrialJournal(CampaignLedger(root).store, ado.load_campaign(root)['id'], 'control').trials_for('t1ctl_r01')[0]
    assert trial['status'] == 'interrupted' and trial['charged']
    assert 'deadline' in (root / trial['run_directory'] / 'cancel.observed').read_text(encoding='ascii')


def test_model_request_requires_its_full_bounded_reserve(fake_native, tmp_path):
    root = tmp_path / 'ado'
    campaign = init_arm(fake_native, root, 'ado')
    clock = Clock()
    domain = ado.CircuitT1Domain(root, campaign, CampaignLedger(root), client=FakeModel().client, clock=clock,
                                 repo_root=fake_native.repo_root, model_root=fake_native.model_root,
                                 native_probe=fake_native.probe)
    clock.now += contract.WALL_CLOCK_SECONDS - contract.COMMIT_MARGIN_SECONDS - 89.5
    with pytest.raises(InterruptedError, match='model request'):
        domain.require_model_call()
    assert executions(root, 'model') == [] and (root / ado.DEADLINE_FILE).is_file()


# ----- recoverable statuses, fatal failures and normal exhaustion ----------------------------
def test_nonconvergence_is_charged_feedback_and_three_consecutive_are_fatal(fake_native, tmp_path):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    fake_native.modes = {2: 'nonconvergence', 4: 'nonconvergence', 5: 'nonconvergence', 6: 'nonconvergence'}
    status = run(fake_native, root)
    trials = TrialJournal(CampaignLedger(root).store, ado.load_campaign(root)['id'], 'control').trials_for('t1ctl_r01')
    assert [t['status'] for t in trials][:5] == ['native_nonconvergence', 'completed', 'native_nonconvergence',
                                                'native_nonconvergence', 'native_nonconvergence']
    assert all(t['charged'] and t['rank'] is None for t in trials if t['status'] == 'native_nonconvergence')
    assert status['derived_status'] == 'failed' and status['terminal']['reason'] == 'systematic_native_failure'
    assert status['charged_native_attempts'] == 7


def test_fatal_log_marks_the_arm_failed_without_retry(fake_native, tmp_path):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    fake_native.modes = {3: 'mixed'}
    status = run(fake_native, root)
    assert status['derived_status'] == 'failed' and status['terminal']['reason'] == 'fatal_native_or_postprocessing'
    assert status['trials_by_status'].get('fatal') == 1 and status['charged_native_attempts'] == 4
    with pytest.raises(ArmBlocked):
        reconcile(root)


def baseline_bowl(elements, supplies, frequency, s_matrix):
    """Physically consistent landscape where every departure from the baseline worsens input match."""
    distance = (abs(elements['CQ'][3] / 45e-15 - 1) + abs(elements['LQ'][3] / 96e-12 - 1)
                + abs(supplies['VCC'] / 1.5 - 1) + abs(supplies['VBIAS'] / 1.1 - 1))
    shaped = s_matrix.copy()
    magnitude = abs(shaped[0, 0])
    shaped[0, 0] *= (magnitude + (0.999 - magnitude) * min(1.0, 50 * distance)) / magnitude
    return shaped


def test_normal_control_exhaustion_completes_with_actual_rounds_and_declared_unspent(fake_native, tmp_path):
    fake_native.s_modifier = baseline_bowl
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    status = run(fake_native, root)
    assert status['derived_status'] == 'completed', status
    assert status['exhaustion']['reason'] == 'search_exhausted'
    assert status['live_feedback_rounds'] == 5 and status['charged_native_attempts'] == 30
    assert status['exhaustion']['unspent_attempts'] == 8 and status['declared_unspent_attempts'] == 8
    state = state_of(root)
    assert state['evaluations'][-1]['compass']['termination'] == 'exhausted'
    assert state['evaluations'][-1]['unspent_attempts'] == 2 and state['verification']['native_launches'] == 0


def test_storage_exhaustion_stops_before_reservation_as_partial(fake_native, tmp_path, monkeypatch):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    real = t1.directory_bytes
    monkeypatch.setattr(t1, 'directory_bytes', lambda path: real(path) + (
        contract.ARM_STORAGE_BYTES if len(fake_native.calls) >= 3 else 0))
    status = run(fake_native, root)
    assert status['derived_status'] == 'failed' and status['terminal']['reason'] == 'storage_exhausted'
    assert status['charged_native_attempts'] == 3
    assert not TrialJournal(CampaignLedger(root).store, ado.load_campaign(root)['id'], 'control').trials_for('t1ctl_r01')[1:]


def test_source_drift_between_rounds_blocks_and_requires_a_new_campaign(fake_native, tmp_path, monkeypatch):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    with monkeypatch.context() as patch:
        stop_after(patch, 1)
        run(fake_native, root)
    (root / 'cancel.requested').unlink()
    target = fake_native.repo_root / 'python/metaclaw_core/yaml_io.py'
    target.write_text(target.read_text(encoding='utf-8') + '\n# concurrent edit\n', encoding='utf-8')
    status = run(fake_native, root)
    assert status['derived_status'] == 'blocked' and 'yaml_io.py' in status['error']
    readiness = ado.arm_readiness(root, repo_root=fake_native.repo_root, model_root=fake_native.model_root,
                                  native_probe=fake_native.probe)
    assert any('SOURCE_OR_MODEL_DRIFT' in b and 'start a new campaign' in b for b in readiness['blockers'])


def test_mid_run_drift_is_detected_before_the_next_batch(fake_native, tmp_path):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    target = fake_native.model_root / 'ngspice' / 'sg13g2_hbt_stat.lib'

    def edit(index, run_dir):
        if index == 4:
            target.write_text('* concurrently edited live model\n', encoding='ascii')
    fake_native.hooks.append(edit)
    status = run(fake_native, root)
    assert status['derived_status'] == 'blocked' and status['terminal']['reason'] == 'source_or_model_drift'
    assert status['charged_native_attempts'] == 8


def test_baseline_outside_the_model_envelope_fails_the_arm(fake_native, tmp_path):
    fake_native.thermal_resistance = 5000.0
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    status = run(fake_native, root)
    assert status['derived_status'] == 'failed' and 'Baseline is not' in status['error']
    assert status['trials_by_status'] == {'model_limit_violation': 1}


def test_verification_replay_detects_tampered_retained_output(paired, tmp_path):
    import shutil
    copy = tmp_path / 'control-copy'
    shutil.copytree(paired.control, copy)
    campaign = ado.load_campaign(copy)
    domain = ado.CircuitT1Domain(copy, campaign, CampaignLedger(copy), repo_root=paired.fake.repo_root,
                                 model_root=paired.fake.model_root, native_probe=paired.fake.probe)
    state = state_of(copy)
    baseline = state['candidates'][0]
    assert domain.verification(baseline, [])['passed']
    raw = copy / 'trials' / 't1ctl_r03_t02_a1' / 'reference_10_1.raw'
    lines = raw.read_text(encoding='ascii').splitlines()
    real, imag = (float(x) for x in lines[-1].split()[-1].split(','))
    lines[-1] = f'\t{real * 1.01!r},{imag!r}'
    raw.write_text('\n'.join(lines) + '\n', encoding='ascii')
    with pytest.raises(ReplayFailed):
        domain.verification(baseline, [])
    assert ado.read_terminal(copy)['reason'] == 'replay_verification_failed'


# ----- readiness, init and CLI ------------------------------------------------------------
def test_readiness_reports_missing_model_and_unavailable_service_without_inference(fake_native, tmp_path):
    root = tmp_path / 'ado'
    init_arm(fake_native, root, 'ado')
    kw = dict(repo_root=fake_native.repo_root, model_root=fake_native.model_root, native_probe=fake_native.probe)
    missing = FakeModel(installed=('gemma4:26b',))
    result = ado.arm_readiness(root, client=missing.client, **kw)
    assert not result['ready'] and any(b.startswith('MODEL_NOT_INSTALLED') for b in result['blockers'])
    assert missing.chats == [] and result['model_inference_requested'] is False

    def down(path, body, timeout):
        raise ModelIntervention('MODEL_UNAVAILABLE', 'no server')
    unavailable = OllamaClient('http://127.0.0.1:11434', synthetic_transport=True, transport=down)
    assert any(b.startswith('MODEL_UNAVAILABLE') for b in ado.arm_readiness(root, client=unavailable, **kw)['blockers'])
    changed = ado.arm_readiness(root, client=FakeModel().client, repo_root=fake_native.repo_root,
                                model_root=fake_native.model_root, native_probe=lambda: ('C:/other/ngspice.exe', 'ngspice-46'))
    assert any(b.startswith('NGSPICE_CHANGED') for b in changed['blockers'])
    assert executions(root) == []


def test_init_refuses_reuse_and_binds_a_frozen_campaign(fake_native, tmp_path):
    root = tmp_path / 'ado'
    campaign = init_arm(fake_native, root, 'ado')
    assert campaign['id'] == 't1ado_t1pair_test' and campaign['source_identity']['ngspice_version'].startswith('ngspice-')
    assert CampaignLedger(root).allocation == campaign['allocation']
    with pytest.raises(FileExistsError):
        init_arm(fake_native, root, 'ado')
    with pytest.raises(FileNotFoundError):
        ado.init_campaign(tmp_path / 'other', arm='control', pair_id='p', repo_root=fake_native.repo_root,
                          model_root=fake_native.model_root, validate_live=False, native_probe=lambda: (None, None))


def test_cli_status_and_reconcile_emit_yaml_and_fail_closed(fake_native, tmp_path, capsys, monkeypatch):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    stop_after(monkeypatch, 1)
    run(fake_native, root)
    assert ado.main(['status', '--root', str(root)]) == 0
    printed = yaml_io.loads(capsys.readouterr().out)
    assert printed['derived_status'] == 'paused' and printed['live_feedback_rounds'] == 1
    ado.mark_terminal(root, 'failed', 'test_terminal')
    assert ado.main(['reconcile', '--root', str(root), '--reason', 'retry']) == 1
    assert 'terminal' in yaml_io.loads(capsys.readouterr().out)['message']
    with pytest.raises(SystemExit):
        ado.main(['reconcile', '--root', str(root)])


def test_host_readiness_creates_nothing_and_reports_each_dependency(fake_native, tmp_path, monkeypatch):
    from metaclaw_solvers.rfic_amplifier import source_model
    names = ('cornerHBT.lib', 'sg13g2_hbt_mod.lib', 'sg13g2_hbt_mod_mismatch.lib', 'sg13g2_hbt_stat.lib')
    monkeypatch.setattr(source_model, 'admitted_models', lambda: tuple(fake_native.model_root / 'ngspice' / n for n in names))
    before = sorted(p.name for p in tmp_path.iterdir())
    ready = ado.host_readiness(repo_root=fake_native.repo_root, native_probe=fake_native.probe, client=FakeModel().client)
    assert ready['ready'] and ready['files_created'] is False and ready['program_budget']['native_attempt_total'] == 89
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    (fake_native.repo_root / t1.SNAPSHOT_SOURCES[0]).unlink()
    missing = ado.host_readiness(repo_root=fake_native.repo_root, native_probe=lambda: (None, None),
                                 client=FakeModel(installed=()).client)
    assert {b.split(':')[0] for b in missing['blockers']} == {'NGSPICE_UNAVAILABLE', 'SOURCE_MISSING', 'MODEL_NOT_INSTALLED'}


def copy_pair(paired, tmp_path):
    """Destructive comparison tests use byte copies; the shared reference pair stays pristine."""
    import shutil
    ado_copy, control_copy = tmp_path / 'pair' / 'ado', tmp_path / 'pair' / 'control'
    shutil.copytree(paired.ado, ado_copy)
    shutil.copytree(paired.control, control_copy)
    return ado_copy, control_copy


def compare_kw(paired, **kw):
    return dict(repo_root=paired.fake.repo_root, model_root=paired.fake.model_root, **kw)


def test_replay_only_compare_is_fair_but_never_scored_without_final_verification(paired, tmp_path):
    ado_copy, control_copy = copy_pair(paired, tmp_path)
    before = {root: CampaignLedger(root).snapshot() for root in (control_copy, ado_copy)}
    launches = len(paired.fake.calls)
    report = ado.compare(ado_copy, control_copy, tmp_path / 'compare', **compare_kw(paired))
    endpoint = report['primary_endpoint']
    assert report['status'] == 'partial' and endpoint['evaluable'] is False
    assert endpoint['failed_gates'] == ['final_verification'] and endpoint['verdict'] == 'not_evaluable'
    assert all(value for name, value in endpoint['gates'].items() if name != 'final_verification')
    assert report['claims']['t1_conditional_result'] == 'not_evaluable'
    assert report['protocol']['fairness_passed'] and report['protocol']['cross_arm_leakage'] == []
    assert report['protocol']['determinism']['b00']['relative_S_difference'] == 0.0
    assert report['protocol']['determinism']['p00']['passed']
    assert len(report['curve']['control']) == 38 and len(report['curve']['ado']) <= 38
    for name in ('ado', 'control'):
        ranks = [tuple(r['incumbent_rank']) for r in report['curve'][name] if r['incumbent_rank']]
        assert ranks == sorted(ranks, reverse=True)  # the incumbent never worsens along the charged axis
    assert report['final_verification']['status'] == 'not_run'
    assert report['claims']['model_rounds_completed'] == 6 and report['claims']['deterministic_rounds_completed'] == 6
    assert (tmp_path / 'compare' / 'comparison.yaml').is_file() and len(paired.fake.calls) == launches
    assert not (ado_copy / ado.BINDING_FILE).exists() and not (tmp_path / 'compare' / 'verification').exists()
    assert {root: CampaignLedger(root).snapshot() for root in (control_copy, ado_copy)} == before


def test_native_verification_scores_the_pair_once_in_a_durable_pair_ledger(paired, tmp_path):
    ado_copy, control_copy = copy_pair(paired, tmp_path)
    before = {root: CampaignLedger(root).snapshot() for root in (control_copy, ado_copy)}
    report = ado.compare(ado_copy, control_copy, tmp_path / 'first', native_verification=True, **compare_kw(paired))
    verification = report['final_verification']
    assert verification['status'] == 'completed', verification
    assert report['status'] == 'completed' and report['primary_endpoint']['evaluable']
    assert report['primary_endpoint']['verdict'] in ('ado_better', 'control_better', 'tie')
    assert report['primary_endpoint']['failed_gates'] == [] and verification['feeds_back_into_search'] is False
    counts = verification['counts']
    assert counts.get('t1_verify', 0) <= 2 and counts.get('qualification', 0) <= 8
    assert set(verification['allocation']['families']) == {'t1_verify', 'qualification'}
    fresh = [c for c in verification['checks'] if c['kind'] == 'fresh_best_point']
    composition = [c for c in verification['checks'] if c['kind'] == 'independent_direct_vs_composed']
    assert fresh and all(c['passed'] and c['metrics_status_equal'] and max(c['relative_S_difference'].values()) <= 1e-6
                         for c in fresh)
    assert all(c['execution_id'].startswith('exec_') and c['case'].endswith('_a1') for c in fresh)
    assert composition and all(c['passed'] and c['proposal_bound'] for c in composition), composition
    binding = yaml_io.read_yaml(ado_copy / ado.BINDING_FILE)
    assert binding == yaml_io.read_yaml(control_copy / ado.BINDING_FILE)
    assert Path(binding['verification_root']) == (tmp_path / 'first' / 'verification').resolve()
    assert {root: CampaignLedger(root).snapshot() for root in (control_copy, ado_copy)} == before
    # A report written elsewhere reuses the same pair ledger and launches nothing new.
    launches = len(paired.fake.calls)
    again = ado.compare(ado_copy, control_copy, tmp_path / 'second', native_verification=True, **compare_kw(paired))
    assert len(paired.fake.calls) == launches and again['final_verification']['counts'] == counts
    assert again['final_verification']['ledger'] == verification['ledger'] and again['status'] == 'completed'
    assert not (tmp_path / 'second' / 'verification').exists() and (tmp_path / 'second' / 'comparison.yaml').is_file()


def test_verification_is_refused_while_any_gate_before_it_fails(paired, tmp_path):
    ado_copy, control_copy = copy_pair(paired, tmp_path)
    ado.mark_terminal(ado_copy, 'failed', 'test_partial_arm')
    launches = len(paired.fake.calls)
    report = ado.compare(ado_copy, control_copy, tmp_path / 'refused', native_verification=True, **compare_kw(paired))
    assert report['final_verification']['status'] == 'refused' and 'arms_completed' in report['final_verification']['blocker']
    assert report['status'] == 'partial' and report['primary_endpoint']['verdict'] == 'not_evaluable'
    assert set(report['primary_endpoint']['failed_gates']) == {'arms_completed', 'final_verification'}
    assert len(paired.fake.calls) == launches and not (ado_copy / ado.BINDING_FILE).exists()


def test_fresh_rerun_must_reproduce_status_and_rank_not_only_s(paired, tmp_path):
    ado_copy, control_copy = copy_pair(paired, tmp_path)
    original = paired.fake.thermal_resistance
    paired.fake.thermal_resistance = 5000.0  # same S, but the fresh DC point now violates the heat bound
    try:
        report = ado.compare(ado_copy, control_copy, tmp_path / 'out', native_verification=True, **compare_kw(paired))
    finally:
        paired.fake.thermal_resistance = original
    fresh = [c for c in report['final_verification']['checks'] if c['kind'] == 'fresh_best_point']
    assert fresh and all(max(c['relative_S_difference'].values()) == 0.0 for c in fresh)
    assert all(not c['passed'] and not c['metrics_status_equal'] and c['status'] == 'model_limit_violation' for c in fresh)
    assert report['final_verification']['status'] == 'failed' and report['status'] == 'partial'
    assert report['primary_endpoint']['failed_gates'] == ['final_verification']


def test_charged_verification_interruption_blocks_the_stage_without_relaunch(paired, tmp_path):
    ado_copy, control_copy = copy_pair(paired, tmp_path)
    out = tmp_path / 'out'

    def cancel_first(index, run_dir):
        if 'fresh' in str(run_dir):
            (out / 'cancel.requested').write_text('stop\n', encoding='ascii')
    paired.fake.hooks.append(cancel_first)
    try:
        first = ado.compare(ado_copy, control_copy, out, native_verification=True, **compare_kw(paired))
    finally:
        paired.fake.hooks.remove(cancel_first)
    verification = first['final_verification']
    assert verification['status'] == 'blocked_interrupted' and first['status'] == 'partial'
    assert verification['counts'].get('t1_verify') == 1 and verification['counts'].get('qualification', 0) == 0
    assert len(verification['interrupted_attempts']) == 1
    marker = Path(verification['interrupted_attempts'][0]['attempt']) / 'cancel.observed'
    assert 'user_cancel' in marker.read_text(encoding='ascii')
    (out / 'cancel.requested').unlink()
    launches = len(paired.fake.calls)
    second = ado.compare(ado_copy, control_copy, out, native_verification=True, **compare_kw(paired))
    assert second['final_verification']['status'] == 'blocked_interrupted' and len(paired.fake.calls) == launches
    assert second['final_verification']['counts'] == verification['counts'] and second['status'] == 'partial'
    assert second['primary_endpoint']['failed_gates'] == ['final_verification']


def test_uncharged_verification_stop_resumes_at_no_cost(paired, tmp_path):
    ado_copy, control_copy = copy_pair(paired, tmp_path)
    out = tmp_path / 'out'
    stopped = ado.compare(ado_copy, control_copy, out, native_verification=True, deadline_seconds=60,
                          clock=Clock(100.0), **compare_kw(paired))
    assert stopped['final_verification']['status'] == 'interrupted'
    assert stopped['final_verification']['counts'].get('t1_verify', 0) == 0
    resumed = ado.compare(ado_copy, control_copy, out, native_verification=True, **compare_kw(paired))
    assert resumed['final_verification']['status'] == 'completed' and resumed['status'] == 'completed'


def test_corrupt_retained_fresh_output_is_a_gated_diagnostic_not_a_lost_report(paired, tmp_path):
    ado_copy, control_copy = copy_pair(paired, tmp_path)
    out = tmp_path / 'out'
    assert ado.compare(ado_copy, control_copy, out, native_verification=True, **compare_kw(paired))['status'] == 'completed'
    raw = next(Path(out / 'verification').glob('fresh/*/a1/reference_5_0.raw'))
    raw.unlink()
    report = ado.compare(ado_copy, control_copy, out, native_verification=True, **compare_kw(paired))
    fresh = [c for c in report['final_verification']['checks'] if c['kind'] == 'fresh_best_point']
    blocked = [c for c in fresh if c.get('status_detail') == 'blocked']
    assert len(blocked) == 1 and 'reference_5_0' in blocked[0]['error']['message']
    assert blocked[0]['error']['type'] == 'FileNotFoundError' and not blocked[0]['passed']
    assert report['final_verification']['status'] == 'failed' and report['status'] == 'partial'
    assert (out / 'comparison-2.yaml').is_file()


def test_event_binding_and_rank_binding_fail_closed_on_tampered_records(paired, tmp_path):
    _, control_copy = copy_pair(paired, tmp_path)
    campaign = ado.load_campaign(control_copy)
    ledger = CampaignLedger(control_copy)
    domain = ado.CircuitT1Domain(control_copy, campaign, ledger, repo_root=paired.fake.repo_root,
                                 model_root=paired.fake.model_root, native_probe=paired.fake.probe)
    state = state_of(control_copy)
    evaluation = deepcopy(state['evaluations'][3])
    assert domain.rank(evaluation) == tuple(evaluation['metrics']['rank'])
    forged = deepcopy(evaluation)
    forged['metrics']['rank'] = [1, 0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match='bound best trial'):
        domain.rank(forged)
    candidate = next(c for c in state['candidates'] if c['id'] == 't1ctl_r02')
    moved = deepcopy(candidate)
    moved['parameters']['start_state']['step'] = 1 if moved['parameters']['start_state']['step'] != 1 else 2
    with pytest.raises(ArmBlocked, match='previous round'):
        domain._plan_start_state(moved)
    events = events_of(control_copy, 't1ctl_r03')
    observe = next(e for e in events if e['kind'] == 'observe')
    tampered = {k: v for k, v in observe.items() if k not in ('revision', 'updated_at')}
    tampered['outcome_status'] = 'model_limit_violation'
    ledger.store.save(ado.EVENT_KIND, tampered, observe['revision'], 'test_tamper')
    with pytest.raises(ArmBlocked, match='not bound'):
        ado.CircuitT1Domain(control_copy, campaign, CampaignLedger(control_copy), repo_root=paired.fake.repo_root,
                            model_root=paired.fake.model_root, native_probe=paired.fake.probe).verification(
                                state['candidates'][0], [])
    assert ado.read_terminal(control_copy)['reason'] == 'replay_verification_failed'


def test_open_receipt_dominates_status_before_any_controller_state(fake_native, tmp_path):
    root = tmp_path / 'control'
    init_arm(fake_native, root, 'control')
    assert ado.arm_status(root)['derived_status'] == 'initialized'
    emulate_power_loss(root, 't1ctl_b00_t01_a1')
    assert ado.arm_status(root)['derived_status'] == 'blocked_running_unclosed'


# ----- smoke ---------------------------------------------------------------------------
def smoke(fake, root, **kw):
    return ado.smoke(root, repo_root=fake.repo_root, model_root=fake.model_root, validate_live=False,
                     native_probe=fake.probe, smoke_id='t1smk_test', **kw)


def test_smoke_preflights_the_packaged_reference_before_any_launch(fake_native, tmp_path):
    asset = fake_native.repo_root / t1.SMOKE_REFERENCE
    original = asset.read_bytes()
    asset.write_bytes(original.replace(b'VCC: 1.4', b'VCC: 1.5'))
    with pytest.raises(ValueError, match='fixture'):
        smoke(fake_native, tmp_path / 'bad')
    assert fake_native.calls == [] and not (tmp_path / 'bad').exists()
    asset.write_bytes(original)
    report = smoke(fake_native, tmp_path / 'good')
    assert report['status'] == 'final' and report['charged_native_attempts'] == 3 and len(fake_native.calls) == 3
    reproduction = report['retained_reproduction']
    assert reproduction['source'] == 'docs/roadmap/evidence/2026-09-24/rfic60/native/recovery-report.yaml'
    assert reproduction['frozen_reference'] == t1.SMOKE_REFERENCE and reproduction['fixture_identical']
    # The in-process fake is not ngspice, so the reproduction must fail rather than be relaxed.
    assert reproduction['complete_S_relative_difference'] > reproduction['tolerance_relative'] and not report['passed']
    assert report['perturbation_causality']['passed'] and report['timing']['maximum_seconds'] is not None
    assert (tmp_path / 'good' / 'snapshot' / 'source' / t1.SMOKE_REFERENCE).read_bytes() == original
    assert smoke(fake_native, tmp_path / 'good') == report and len(fake_native.calls) == 3


def test_charged_smoke_interruption_blocks_the_stage_without_a_failed_pilot_report(fake_native, tmp_path):
    root = tmp_path / 'smoke'
    fake_native.hooks.append(lambda index, run_dir: (root / 'cancel.requested').write_text('stop\n', encoding='ascii')
                             if index == 1 else None)
    first = smoke(fake_native, root)
    assert first['status'] == 'blocked_interrupted' and first['charged_native_attempts'] == 2
    assert first['evaluation'] == 'not_evaluated_charged_interruption' and first['perturbation_causality'] is None
    assert [item['trial_id'] for item in first['blocked_interruptions']] == ['t1smk_s02_t01_a1']
    assert first['trials']['baseline']['status'] == 'completed' and not (root / 'smoke-report.yaml').exists()
    (root / 'cancel.requested').unlink()
    fake_native.hooks.clear()
    second = smoke(fake_native, root)
    assert second['status'] == 'blocked_interrupted' and len(fake_native.calls) == 2
    assert second['charged_native_attempts'] == 2 and not (root / 'smoke-report.yaml').exists()


def test_smoke_detects_live_reference_drift_after_freezing(fake_native, tmp_path):
    root = tmp_path / 'smoke'
    fake_native.hooks.append(lambda index, run_dir: (root / 'cancel.requested').write_text('stop\n', encoding='ascii'))
    assert smoke(fake_native, root)['status'] == 'blocked_interrupted'
    (root / 'cancel.requested').unlink()
    fake_native.hooks.clear()
    asset = fake_native.repo_root / t1.SMOKE_REFERENCE
    asset.write_bytes(asset.read_bytes() + b'\n# concurrent edit\n')
    with pytest.raises(ArmBlocked, match='drift'):
        smoke(fake_native, root)


def test_smoke_deadline_stops_before_launch_without_charge_and_resumes(fake_native, tmp_path):
    clock = Clock(100.0)
    report = smoke(fake_native, tmp_path / 'smoke', deadline_seconds=60, clock=clock)
    assert report['status'] == 'interrupted' and report['charged_native_attempts'] == 0 and fake_native.calls == []
    assert report['evaluation'] == 'resumable_uncharged_stop' and not (tmp_path / 'smoke' / 'smoke-report.yaml').exists()
    resumed = smoke(fake_native, tmp_path / 'smoke')
    assert resumed['status'] == 'final' and resumed['charged_native_attempts'] == 3
