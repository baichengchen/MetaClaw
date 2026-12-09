"""T1 compact-circuit ADO: FeedbackController domain, planners, CLI and paired comparison.

The existing ``FeedbackController`` remains the outer loop. One controller
candidate is an experiment plan; each actual circuit is a separately journaled
trial with its own ledger receipt. The ADO arm asks the local model only for
controls, a start trial, a step and a hypothesis; the deterministic control arm
(``compass4d_persistent_restart8_v1``) makes no model calls. Neither arm reads
the other's store, ledger or cache. Results are conditional compact-circuit
screens (ideal fixtures, Q=13 assumption), never physical RF qualification.

Commands (``python -m metaclaw_solvers.rfic_amplifier.circuit_t1_ado``):
init, readiness, smoke, run, status, reconcile, compare. Only smoke, run and
``compare --native-verification`` can launch native work, always through a
finite ledger; readiness and status never launch ngspice or model inference.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import psutil

from metaclaw_core import yaml_io
from metaclaw_core import rfic_circuit_t1_contract as contract
from metaclaw_core.ado import lattice_search
from metaclaw_core.ado.campaign import AllocationExceeded, CampaignLedger
from metaclaw_core.ado.feedback import FeedbackController
from metaclaw_core.ado.ollama import ModelIntervention, OllamaClient
from metaclaw_core.ado.persistence import timestamp
from . import circuit_t1 as t1
from .circuit_t1 import ArmBlocked, ReplayFailed, TrialJournal

ROOT = t1.ROOT
EVENT_KIND = 'rfic_t1_search_event'
READINESS_SCHEMA = 'metahz.rfic-circuit-t1-readiness/1'
STATUS_SCHEMA = 'metahz.rfic-circuit-t1-arm-status/1'
MODEL_ATTEMPT_SCHEMA = 'metahz.rfic-circuit-t1-model-attempt/1'
CONTROL_DECISION_SCHEMA = 'metahz.rfic-circuit-t1-control-decision/1'
SMOKE_SCHEMA = 'metahz.rfic-circuit-t1-smoke/1'
VERIFICATION_SCHEMA = 'metahz.rfic-circuit-t1-replay-verification/1'
REJECTED_OUTPUT_CODES = frozenset({'MODEL_OUTPUT_INVALID', 'MODEL_OUTPUT_INCOMPLETE'})
TERMINAL_FILE, DEADLINE_FILE, START_FILE, CANCEL_FILE = ('arm-terminal.yaml', 'deadline-reached.yaml',
                                                          'arm-start.yaml', 'cancel.requested')


class StorageExhausted(RuntimeError):
    """The per-arm aggregate artifact cap cannot admit another launch."""


def _now_iso(clock=time.time):
    return datetime.fromtimestamp(clock(), timezone.utc).isoformat(timespec='milliseconds')


def load_campaign(root) -> dict:
    return contract.validate_campaign(yaml_io.read_yaml(Path(root) / 'campaign.yaml', max_bytes=1024 * 1024))


def read_terminal(root):
    path = Path(root) / TERMINAL_FILE
    return yaml_io.read_yaml(path) if path.is_file() else None


def mark_terminal(root, status, reason, detail=None) -> dict:
    """First terminal condition wins; later ones are appended, never overwritten."""
    record = {'schema': 'metahz.rfic-circuit-t1-terminal/1', 'status': status, 'reason': reason,
              'detail': None if detail is None else str(detail)[:4000], 'recorded_at': timestamp(),
              'resumable': False}
    path = Path(root) / TERMINAL_FILE
    try:
        yaml_io.write_yaml(path, record)
    except FileExistsError:
        index = 2
        while (Path(root) / f'arm-terminal-{index}.yaml').exists():
            index += 1
        yaml_io.write_yaml(Path(root) / f'arm-terminal-{index}.yaml', record)
    return record


def ensure_arm_start(root, campaign, clock=time.time) -> dict:
    path = Path(root) / START_FILE
    if path.is_file():
        return yaml_io.read_yaml(path)
    started = clock()
    record = {'schema': 'metahz.rfic-circuit-t1-arm-start/1', 'campaign_id': campaign['id'],
              'started_at': _now_iso(lambda: started), 'started_epoch_s': float(started),
              'deadline_epoch_s': float(started + campaign['limits']['wall_clock_seconds']),
              'commit_margin_seconds': campaign['limits']['commit_margin_seconds']}
    try:
        yaml_io.write_yaml(path, record)
    except FileExistsError:
        return yaml_io.read_yaml(path)
    return record


def _event_document(campaign_id, candidate_id, sequence, event, state_after) -> dict:
    kind = event['kind']
    point = event.get('point')
    return {'schema': contract.SEARCH_EVENT_SCHEMA, 'id': contract.event_id(candidate_id, sequence),
            'campaign_id': campaign_id, 'candidate_id': candidate_id, 'seq': sequence, 'kind': kind,
            'start_state': deepcopy(event.get('start_state')) if kind == 'start' else None,
            'point': deepcopy(point) if point is not None else None,
            'point_key': contract.point_key(point) if point is not None and contract.SPACE.contains(point) else None,
            'outcome': deepcopy(event.get('outcome')) if kind in ('observe', 'cache_hit') else None,
            'outcome_status': event.get('outcome_status'),
            'step': event.get('step') if kind == 'restart' else None,
            'state_after': deepcopy(state_after)}


def _summary(trial, digits=4) -> dict:
    m = trial['metrics']

    def r(value):
        return None if value is None else round(float(value), digits)
    return {'trial_id': trial['id'], 'point': trial['point'], 'status': trial['status'], 'feasible': trial['feasible'],
            'worst_normalized_violation': r(m['worst_normalized_violation']),
            'min_band_gain_dB': r(m['min_band_gain_dB']), 'worst_s11_dB': r(m['worst_s11_dB']),
            'worst_s22_dB': r(m['worst_s22_dB']), 'min_mu_band': r(m['min_mu_band']),
            'min_mu_prime_band': r(m['min_mu_prime_band']), 'min_mu_guard': r(m['min_mu_guard']),
            'min_mu_prime_guard': r(m['min_mu_prime_guard']), 'Pdc_mW': r(1000 * m['Pdc_W'])}


class RecordingTransport:
    """Bounded record of the real request and the real reply or transport error."""

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def __call__(self, path, body, timeout):
        entry = {'path': path, 'timeout_seconds': timeout, 'started_at': timestamp(),
                 'request': deepcopy(body)}
        self.calls.append(entry)
        try:
            response = self.inner(path, body, timeout)
        except BaseException as exc:
            entry['transport_error'] = {'type': type(exc).__name__, 'code': getattr(exc, 'code', None),
                                        'message': str(exc)[:2000]}
            raise
        if path == '/api/tags' and isinstance(response, dict) and isinstance(response.get('models'), list):
            # Installed names are enough to reproduce the admission decision.
            entry['response'] = {'models': [{'name': m.get('name')} for m in response['models'] if isinstance(m, dict)]}
        else:
            entry['response'] = deepcopy(response)
        entry['finished_at'] = timestamp()
        return response


class ControlPlanner:
    """compass4d_persistent_restart8_v1: one persistent four-control state, no model."""
    kind = 'deterministic_control'

    def propose(self, domain, parent, history, round_index, repair):
        proposal = domain.control_proposal(round_index + 1)
        if proposal is None:
            raise RuntimeError('Deterministic control comparator is exhausted; the exhaustion check must precede proposals')
        receipt = {'schema': CONTROL_DECISION_SCHEMA, 'planner': 'deterministic_control',
                   'schedule': contract.CONTROL_SCHEDULE, 'round': round_index + 1, 'model_calls': 0,
                   'feedback_evaluation_ids': [e['id'] for e in history]}
        return proposal, receipt

    def compile(self, domain, parent, proposal):
        if not isinstance(proposal, dict) or set(proposal) != {'schedule', 'start_state', 'first_new_point_key'}:
            raise ValueError('Deterministic control proposals carry exactly schedule, start_state and first_new_point_key')
        round_number = domain.current_round()
        expected = domain.control_proposal(round_number)
        if proposal != expected:
            raise ValueError('Control proposal differs from the deterministic persistent schedule')
        return {'id': contract.candidate_id(domain.arm, 'round', round_number), 'parameters': deepcopy(proposal),
                'plan': None, 'proposal_source': 'deterministic_control', 'attribution': 'deterministic_control',
                'parent_id': parent['id'], 'model_execution_id': None, 'fidelity_tier': contract.FIDELITY_TIER,
                'round_index': round_number}


class ModelPlanner:
    """Local Ollama experiment planner; numeric values come from the compass search."""
    kind = 'model'

    def __init__(self, campaign, client=None):
        self.config = campaign['planner']
        self.client = client or OllamaClient(self.config['endpoint'])
        self._pending = None

    def propose(self, domain, parent, history, round_index, repair):
        domain.require_model_call()
        usage = domain.ledger.snapshot()
        model_charged = sum(e['family'] == 'model' for e in usage['executions'])
        if model_charged >= contract.ARM_MODEL_REQUESTS:
            raise AllocationExceeded('ADO model request allowance is spent')
        offered = domain.offered_trials()
        schema = contract.plan_schema(parent['id'], [t['id'] for t in offered])
        evidence = domain.model_evidence(parent, round_index, repair, offered)
        round_candidate = contract.candidate_id(domain.arm, 'round', round_index + 1)
        attempt = 1 + sum(e['family'] == 'model' and str(e.get('case', '')).startswith(round_candidate + '_m')
                          for e in usage['executions'])
        timeout = int(min(self.config['timeout_seconds'], math.floor(domain.remaining_seconds())))
        recorder = RecordingTransport(self.client.transport)
        client = OllamaClient(self.config['endpoint'], transport=recorder, clock=self.client.clock,
                              synthetic_transport=self.client.synthetic_transport)
        with domain.ledger.run(family='model', case=f'{round_candidate}_m{attempt}',
                               engine='ollama ' + self.config['model'], timeout_seconds=timeout,
                               heavy=True) as execution:
            record = {'schema': MODEL_ATTEMPT_SCHEMA, 'campaign_id': domain.campaign['id'],
                      'execution_id': execution['id'], 'round': round_index + 1, 'attempt': attempt,
                      'decision_index': model_charged, 'timeout_seconds': timeout,
                      'offered_trial_ids': [t['id'] for t in offered], 'calls': recorder.calls,
                      'recorded_at': None, 'outcome': None, 'intervention_code': None, 'receipt': None}
            try:
                proposal, receipt = client.propose(
                    role=self.config['role'], model=self.config['model'], evidence=evidence, schema=schema,
                    decision_index=model_charged, master_seed=self.config['master_seed'], timeout_seconds=timeout,
                    context_tokens=self.config['context_tokens'], prompt_profile=self.config['prompt_profile'])
            except ModelIntervention as exc:
                rejected = exc.code in REJECTED_OUTPUT_CODES
                record.update(outcome='rejected_output' if rejected else 'fatal_intervention',
                              intervention_code=exc.code, error={'type': 'ModelIntervention', 'message': str(exc)})
                path = domain.retain_model_attempt(record)
                if not rejected:
                    domain.mark_failed('model_intervention_' + exc.code.lower(), exc)
                    raise
                # A malformed reply is a counted rejected attempt, never a success receipt.
                failure = {'schema': MODEL_ATTEMPT_SCHEMA, 'outcome': 'rejected_output', 'intervention_code': exc.code,
                           'execution_id': execution['id'], 'retained_request': path, 'model': self.config['model'],
                           'feedback_evaluation_ids': [e['id'] for e in history]}
                self._pending = None
                return {'invalid_model_output': exc.code, 'message': str(exc)}, failure
            except Exception as exc:
                record.update(outcome='transport_or_contract_error', error={'type': type(exc).__name__, 'message': str(exc)[:2000]})
                domain.retain_model_attempt(record)
                domain.mark_failed('model_request_error', exc)
                raise
            receipt = dict(receipt, execution_id=execution['id'], offered_trial_ids=[t['id'] for t in offered],
                           feedback_evaluation_ids=[e['id'] for e in history], round=round_index + 1, attempt=attempt)
            record.update(outcome='accepted', receipt=deepcopy(receipt))
            receipt['retained_request'] = domain.retain_model_attempt(record)
            self._pending = (parent['id'], deepcopy(proposal), execution['id'], round_index + 1)
            return proposal, receipt

    def compile(self, domain, parent, proposal):
        if not isinstance(proposal, dict):
            raise ValueError('Model plan must be a mapping')
        if 'invalid_model_output' in proposal:
            raise ValueError(f'Model output rejected ({proposal["invalid_model_output"]}): {proposal.get("message")}')
        pending = self._pending
        if pending is None or pending[0] != parent['id'] or pending[1] != proposal:
            raise ValueError('Compilation requires the exact pending model reply for this parent')
        offered = [t['id'] for t in domain.offered_trials()]
        plan = contract.parse_plan(proposal, parent_id=parent['id'], offered_trial_ids=offered)
        start = domain.journal.get(plan['start_trial_id'])
        state = lattice_search.initial_state(contract.SPACE, controls=plan['controls'], incumbent=start['indices'],
                                             incumbent_rank=start['rank'], step=plan['initial_step'],
                                             incumbent_ref=start['id'])
        key = lattice_search.dry_run(contract.SPACE, state, domain.cache())
        if key is None:
            raise ValueError('Plan is exhausted: every reachable move from this start, control set and step is already known')
        self._pending = None
        return {'id': contract.candidate_id(domain.arm, 'round', pending[3]),
                'parameters': {'controls': plan['controls'], 'start_trial_id': plan['start_trial_id'],
                               'initial_step': plan['initial_step'], 'first_new_point_key': key},
                'plan': plan, 'proposal_source': 'live_ADO', 'attribution': 'model_proposal',
                'parent_id': parent['id'], 'model_execution_id': pending[2],
                'fidelity_tier': contract.FIDELITY_TIER, 'round_index': pending[3]}


class CircuitT1Domain:
    """FeedbackDomain for one T1 arm; the controller owns rounds and attempts."""
    maximum_proposal_attempts = 3
    feedback_failure_statuses = frozenset({'no_eligible_trial'})

    def __init__(self, root, campaign, ledger, *, client=None, clock=time.time, repo_root=ROOT,
                 model_root=None, native_probe=None, check_model=True):
        self.root, self.campaign, self.ledger = Path(root).resolve(), campaign, ledger
        self.store, self.arm = ledger.store, campaign['arm']
        self.journal = TrialJournal(self.store, campaign['id'], self.arm)
        self.targets = campaign['targets']
        self.model_snapshot = self.root / 'snapshot' / 'models'
        self.clock, self.repo_root, self.model_root = clock, repo_root, model_root
        self.native_probe, self.check_model = native_probe, check_model
        self.cancel_path = self.root / CANCEL_FILE
        self.native_timeout = campaign['native']['per_trial_timeout_seconds']
        self.cancel_observed = None
        self.start = ensure_arm_start(self.root, campaign, clock)
        self.planner = ControlPlanner() if self.arm == 'control' else ModelPlanner(campaign, client)

    # ----- controller protocol -------------------------------------------------
    def readiness(self):
        return arm_readiness(self.root, campaign=self.campaign, ledger=self.ledger, repo_root=self.repo_root,
                             model_root=self.model_root, native_probe=self.native_probe,
                             client=getattr(self.planner, 'client', None), check_model=self.check_model,
                             include_pending=False)

    def baseline(self):
        return self._fixed_candidate('baseline', contract.BASELINE_INDICES, 'physical_baseline')

    def deliberate_perturbation(self, baseline):
        return self._fixed_candidate('perturbation', contract.PERTURBATION_INDICES, 'deliberate_geometry_perturbation',
                                     parent_id=baseline['id'])

    def propose(self, parent, history, round_index, repair):
        return self.planner.propose(self, parent, history, round_index, repair)

    def compile(self, parent, proposal):
        return self.planner.compile(self, parent, proposal)

    def evaluate(self, candidate, *, fresh=False):
        if fresh:
            raise ValueError('T1 search batches have no fresh mode; fresh verification uses its own ledger')
        self._require_open()
        self.require_source_identity()
        for trial in self.journal.trials_for(candidate['id']):
            if trial['status'] == 'reserved':
                self._resolve(trial)
        if candidate['parameters'].get('kind') == 'fixed_point':
            return self._fixed_batch(candidate)
        return self._search_batch(candidate)

    def rank(self, evaluation):
        """Rank a controller evaluation only through its bound, re-validated best trial."""
        contract.validate_batch(evaluation)
        if evaluation.get('eligible') is not True or evaluation['campaign_id'] != self.campaign['id']:
            raise ValueError('Only eligible T1 batch evaluations of this arm can be ranked')
        best = self.journal.get(evaluation['metrics']['best_trial_id'])
        if (best is None or best['status'] != 'completed' or best['candidate_id'] != evaluation['candidate_id']
                or best['rank'] != evaluation['metrics']['rank'] or best['feasible'] != evaluation['metrics']['feasible']):
            raise ValueError('Batch rank is not the rank of its bound best trial')
        return tuple(best['rank'])

    def verify_perturbation(self, baseline, perturbed):
        from .study60 import dc_voltage_agreement
        first = self.journal.get(baseline['metrics']['best_trial_id'])
        second = self.journal.get(perturbed['metrics']['best_trial_id'])
        agreement = dc_voltage_agreement(first['dc']['terminal_voltages_V'], second['dc']['terminal_voltages_V'])
        a, b = t1.complex_array(first['S']), t1.complex_array(second['S'])
        change = float(np.linalg.norm(b - a) / max(np.linalg.norm(a), 1e-15))
        result = {'baseline_trial_id': first['id'], 'perturbation_trial_id': second['id'],
                  'changed_control': 'cq_ff', 'dc_agreement': agreement, 'complete_S_relative_change': change,
                  'minimum_relative_change': 1e-6,
                  'passed': bool(agreement['passed'] and change > 1e-6),
                  'scope': 'CQ is DC-blocked: the native DC point must be unchanged while the complete S matrix changes'}
        if not result['passed']:
            raise RuntimeError('Deliberate CQ perturbation did not show DC-blocked causality with a changed S matrix')
        return result

    def verification(self, baseline, finalists):
        """Replay-only: exact re-parse of retained raw files and search events; no launch."""
        self.require_source_identity()
        trials = self.arm_trials()
        try:
            replayed = [t1.replay_trial(t, self.root, self.targets, self.model_snapshot)
                        for t in trials if t['status'] in contract.KNOWN_OUTCOMES]
            histories = 0
            state = self.controller_state()
            candidates = {c['id']: c for c in state['candidates']}
            for candidate_id in self.candidate_ids():
                events = self.events(candidate_id)
                if events:
                    lattice_search.replay(contract.SPACE, events)
                    self.bind_events(candidate_id, events)
                    if events[0]['start_state'] != self._plan_start_state(candidates[candidate_id]):
                        raise lattice_search.ReplayMismatch(f'{candidate_id}: search start differs from its plan')
                    histories += 1
        except (ReplayFailed, lattice_search.ReplayMismatch, ArmBlocked) as exc:
            self.mark_failed('replay_verification_failed', exc)
            raise
        best = self.best_trial()
        state = self.controller_state()
        finalist_trials = []
        for candidate in finalists:
            evaluation = next((e for e in reversed(state['evaluations']) if e['candidate_id'] == candidate['id']), None)
            finalist_trials.append(evaluation['metrics']['best_trial_id'] if evaluation else None)
        return {'schema': VERIFICATION_SCHEMA, 'mode': 'retained_raw_replay', 'native_launches': 0, 'model_calls': 0,
                'replayed_trials': len(replayed), 'replayed_search_histories': histories,
                'baseline_candidate_id': baseline['id'], 'finalist_candidate_ids': [c['id'] for c in finalists],
                'finalist_trial_ids': finalist_trials, 'best_trial_id': best['id'] if best else None, 'passed': True,
                'scope': 'Exact re-parse of retained native raw files and exact search-event replay. Fresh native '
                         're-execution and independent composition are separate compare-stage checks.'}

    def cancelled(self):
        if self.cancel_path.exists():
            self._observe_cancel('user_cancel')
            return True
        if self.remaining_seconds() < self.native_timeout:
            self._deadline()
            return True
        return False

    def search_exhausted(self):
        charged = self.charged_arm()
        if charged >= contract.ARM_NATIVE_ATTEMPTS:
            return {'reason': 'native_budget_spent', 'charged_attempts': charged, 'unspent_attempts': 0}
        if self.arm == 'control' and self.control_proposal() is None:
            return {'reason': 'search_exhausted', 'schedule': contract.CONTROL_SCHEDULE, 'charged_attempts': charged,
                    'unspent_attempts': contract.ARM_NATIVE_ATTEMPTS - charged}
        return None

    # ----- time, cancellation and terminal guards --------------------------------
    def remaining_seconds(self):
        return self.start['deadline_epoch_s'] - self.start['commit_margin_seconds'] - self.clock()

    def _observe_cancel(self, reason):
        if self.cancel_observed is None:
            self.cancel_observed = reason

    def _deadline(self):
        self._observe_cancel('deadline')
        try:
            yaml_io.write_yaml(self.root / DEADLINE_FILE, {'schema': 'metahz.rfic-circuit-t1-deadline/1',
                               'recorded_at': timestamp(), 'deadline_epoch_s': self.start['deadline_epoch_s'],
                               'resumable': False})
        except FileExistsError:
            pass

    def _cancel_check(self, run_dir):
        reason = self.cancel_observed
        if reason is None and self.cancel_path.exists():
            reason = 'user_cancel'
        elif reason is None and self.remaining_seconds() <= 0:
            reason = 'deadline'
        if reason is None:
            return False
        if reason == 'deadline':
            self._deadline()
        self._observe_cancel(reason)
        marker = Path(run_dir) / 'cancel.observed'
        if not marker.exists():
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            marker.write_text(f'reason: {reason}\nobserved_at: {timestamp()}\n', encoding='ascii')
        return True

    def require_model_call(self):
        self._require_open()
        if self.cancel_observed or self.cancel_path.exists():
            self._observe_cancel(self.cancel_observed or 'user_cancel')
            raise InterruptedError('Cancellation observed before a model request')
        if self.remaining_seconds() < self.campaign['limits']['model_minimum_remaining_seconds']:
            self._deadline()
            raise InterruptedError('Deadline reserve cannot admit a bounded model request')

    def _require_launch(self):
        self._require_open()
        if self.cancel_observed or self.cancel_path.exists():
            self._observe_cancel(self.cancel_observed or 'user_cancel')
            raise InterruptedError('Cancellation observed before a native launch')
        if self.remaining_seconds() < self.campaign['limits']['native_minimum_remaining_seconds']:
            self._deadline()
            raise InterruptedError('Deadline reserve cannot admit a bounded native launch')
        used = t1.directory_bytes(self.root)
        if not contract.launch_storage_admissible(used):
            self.mark_failed('storage_exhausted', f'{used} bytes used under the arm root')
            raise StorageExhausted('Per-arm artifact cap cannot admit another launch')

    def _require_open(self):
        terminal = read_terminal(self.root)
        if terminal is not None:
            raise ArmBlocked(f'Arm is terminal ({terminal["status"]}: {terminal["reason"]}); start a new campaign')
        if (self.root / DEADLINE_FILE).exists():
            raise InterruptedError('Arm deadline was reached; the arm is partial and not resumable')

    def mark_failed(self, reason, detail=None):
        return mark_terminal(self.root, 'failed', reason, detail)

    def mark_blocked(self, reason, detail=None):
        return mark_terminal(self.root, 'blocked', reason, detail)

    def require_source_identity(self):
        drift = t1.compare_snapshot(self.root, self.campaign['snapshot'], repo_root=self.repo_root,
                                    model_root=self.model_root)
        if drift:
            self.mark_blocked('source_or_model_drift', '; '.join(drift))
            raise ArmBlocked('Live source or model bytes differ from the campaign snapshot; start a new campaign: '
                             + '; '.join(drift[:5]))

    # ----- arm-local journal views --------------------------------------------
    def controller_state(self):
        try:
            return self.store.get(self.campaign['id'])
        except KeyError:
            return None

    def candidate_ids(self):
        """Deterministic candidate identities; absent ones simply have no trials or events.

        One controller candidate exists per fixed point or round, so the fixed
        pattern enumerates the arm without decoding the controller document.
        """
        rounds = self.campaign['search']['maximum_rounds']
        return [contract.candidate_id(self.arm, 'baseline'), contract.candidate_id(self.arm, 'perturbation')] + \
            [contract.candidate_id(self.arm, 'round', index) for index in range(1, rounds + 1)]

    def current_round(self):
        state = self.controller_state()
        return state['rounds'][-1]['index'] if state and state['rounds'] else 1

    def arm_trials(self):
        return [trial for candidate in self.candidate_ids() for trial in self.journal.trials_for(candidate)]

    def cache(self):
        known = {}
        for trial in self.arm_trials():
            if trial['status'] in contract.KNOWN_OUTCOMES and trial['point_key'] not in known:
                known[trial['point_key']] = {'rank': trial['rank'], 'ref': trial['id']}
        return known

    def eligible_trials(self):
        trials = self.arm_trials()
        eligible = [(tuple(t['rank']), index, t) for index, t in enumerate(trials) if t['status'] == 'completed']
        return [t for _, _, t in sorted(eligible, key=lambda item: item[:2])]

    def best_trial(self):
        eligible = self.eligible_trials()
        return eligible[0] if eligible else None

    def offered_trials(self):
        return self.eligible_trials()[:self.campaign['planner'].get('offered_trials', 8)]

    def charged_arm(self, executions=None):
        executions = self.ledger.snapshot()['executions'] if executions is None else executions
        return sum(e['family'] == 't1_trial' for e in executions)

    def charged_batch(self, candidate_id, executions=None):
        executions = self.ledger.snapshot()['executions'] if executions is None else executions
        return sum(e['family'] == 't1_trial' and str(e.get('case', '')).startswith(candidate_id + '_t')
                   for e in executions)

    def events(self, candidate_id):
        """Committed search events in order; immutable documents are memoized."""
        memo = self.__dict__.setdefault('_event_memo', {})
        result = []
        for sequence in range(1, 10_000):
            identity = contract.event_id(candidate_id, sequence)
            document = memo.get(identity)
            if document is None:
                try:
                    document = memo[identity] = self.store.get(identity)
                except KeyError:
                    break
            result.append(document)
        return result

    def _commit_event(self, candidate_id, sequence, event, state_after):
        document = _event_document(self.campaign['id'], candidate_id, sequence, event, state_after)
        # Immutable event: expected_revision=None admits only a new unique id.
        saved = self.store.save(EVENT_KIND, document, None, 'search_' + event['kind'])
        self.__dict__.setdefault('_event_memo', {})[saved['id']] = saved
        return saved

    def retain_model_attempt(self, record):
        record = dict(record, recorded_at=timestamp())
        directory = self.root / 'model-requests'
        directory.mkdir(parents=True, exist_ok=True)
        relative = f'model-requests/{record["execution_id"]}.yaml'
        yaml_io.write_yaml(self.root / relative, record, overwrite=False, max_bytes=2 * 1024 * 1024)
        return relative

    # ----- plans and search state -----------------------------------------------
    def _fixed_candidate(self, kind, indices, source, parent_id=None):
        return {'id': contract.candidate_id(self.arm, kind), 'parameters': {'kind': 'fixed_point', 'indices': dict(indices)},
                'plan': None, 'proposal_source': source, 'attribution': 'fixed_protocol', 'parent_id': parent_id,
                'model_execution_id': None, 'fidelity_tier': contract.FIDELITY_TIER, 'round_index': 0}

    def _baseline_trial(self):
        state = self.controller_state()
        baseline = state and state.get('baseline_id')
        evaluation = next((e for e in state['evaluations'] if e['candidate_id'] == baseline), None) if baseline else None
        if evaluation is None or not evaluation.get('eligible'):
            raise RuntimeError('Control schedule requires an eligible completed baseline')
        return self.journal.get(evaluation['metrics']['best_trial_id'])

    def control_state_before(self, round_index):
        """The persistent control state entering a round: the previous round's final state."""
        if round_index <= 1:
            base = self._baseline_trial()
            return lattice_search.initial_state(contract.SPACE, controls=list(contract.CONTROL_NAMES),
                                                incumbent=base['indices'], incumbent_rank=base['rank'],
                                                step=self.campaign['planner']['initial_step'],
                                                incumbent_ref=base['id'])
        previous = self.events(contract.candidate_id(self.arm, 'round', round_index - 1))
        if not previous:
            raise ArmBlocked(f'Control round {round_index - 1} has no retained search history to continue')
        return lattice_search.validate_state(contract.SPACE, previous[-1]['state_after'])

    def next_round_index(self):
        state = self.controller_state()
        return len(state['rounds']) + 1 if state else 1

    def control_start_state(self, round_index=None):
        return self.control_state_before(self.next_round_index() if round_index is None else round_index)

    def control_proposal(self, round_index=None):
        start = self.control_start_state(round_index)
        key = lattice_search.dry_run(contract.SPACE, start, self.cache(),
                                     restart_step=self.campaign['planner']['restart_step'])
        if key is None:
            return None
        return {'schedule': contract.CONTROL_SCHEDULE, 'start_state': start, 'first_new_point_key': key}

    def _plan_start_state(self, candidate):
        if self.arm == 'control':
            start = lattice_search.validate_state(contract.SPACE, candidate['parameters']['start_state'])
            # Cross-batch cursor integrity: a persistent search continues exactly.
            if start != self.control_state_before(candidate['round_index']):
                raise ArmBlocked(f'{candidate["id"]}: control start is not the previous round\'s final search state')
            return start
        plan = candidate['plan']
        start = self.journal.get(plan['start_trial_id'])
        if start is None or start['status'] != 'completed' or start['campaign_id'] != self.campaign['id']:
            raise ArmBlocked('Plan start trial is not an eligible trial of this arm')
        return lattice_search.initial_state(contract.SPACE, controls=plan['controls'], incumbent=start['indices'],
                                            incumbent_rank=start['rank'], step=plan['initial_step'],
                                            incumbent_ref=start['id'])

    def model_evidence(self, parent, round_index, repair, offered):
        state = self.controller_state()
        evaluations = {e['candidate_id']: e for e in state['evaluations']}
        plans = []
        for candidate in state['candidates']:
            if candidate.get('proposal_source') != 'live_ADO':
                continue
            evaluation = evaluations.get(candidate['id'])
            plans.append({'candidate_id': candidate['id'], 'controls': candidate['plan']['controls'],
                          'start_trial_id': candidate['plan']['start_trial_id'],
                          'initial_step': candidate['plan']['initial_step'],
                          'hypothesis': candidate['plan']['hypothesis'],
                          'charged_attempts': evaluation['charged_attempts'] if evaluation else None,
                          'best_trial_id': evaluation['metrics']['best_trial_id'] if evaluation else None,
                          'incumbent_before': evaluation['incumbent_before'] if evaluation else None,
                          'incumbent_after': evaluation['incumbent_after'] if evaluation else None,
                          'termination': evaluation['compass']['termination'] if evaluation else None})
        parent_eval = evaluations.get(parent['id'])
        charged = self.charged_arm()
        usage = self.ledger.snapshot()
        model_used = sum(e['family'] == 'model' for e in usage['executions'])
        return {
            'campaign_id': self.campaign['id'], 'arm': 'ado', 'fidelity_tier': contract.FIDELITY_TIER,
            'round': round_index + 1, 'maximum_rounds': self.campaign['search']['maximum_rounds'],
            'model_boundary': ('Unchanged IHP npn13G2 Nx=10 compact model with ideal RLC fixtures; series loss '
                               'from Q=13 at 60 GHz; ideal bias tees. Conditional circuit screen, not physical RF.'),
            'targets': deepcopy(self.targets['spec']), 'guard_rule': self.targets['metadata']['guard_rule'],
            'frequencies_GHz': {'band': [f // 1_000_000_000 for f in contract.BAND_HZ],
                                'guard': [f // 1_000_000_000 for f in contract.GUARD_HZ]},
            'controls': [{'name': c['name'], 'unit': c['unit'], 'minimum': c['minimum'] / c['scale'],
                          'maximum': c['maximum'] / c['scale'], 'lattice_increment': c['step'] / c['scale'],
                          'baseline': c['baseline'] / c['scale']} for c in contract.CONTROLS],
            'step_choices': list(contract.STEP_CHOICES),
            'parent': {'candidate_id': parent['id'],
                       'best_trial_id': parent_eval['metrics']['best_trial_id'] if parent_eval else None},
            'offered_trials': [_summary(t) for t in offered],
            'recent_plans': plans[-self.campaign['planner'].get('recent_plans', 6):],
            'budget': {'remaining_native_attempts': contract.ARM_NATIVE_ATTEMPTS - charged,
                       'next_batch_attempt_cap': min(contract.ATTEMPTS_PER_ROUND, contract.ARM_NATIVE_ATTEMPTS - charged),
                       'remaining_model_requests': contract.ARM_MODEL_REQUESTS - model_used},
            'previous_rejection': None if repair is None else str(repair)[:500],
            'instruction': ('Choose one experiment for the deterministic compass search: 1-4 controls, one offered '
                            'start trial, an initial step and a hypothesis under 300 characters. Do not repeat a plan '
                            'whose moves are already evaluated.'),
        }

    # ----- batch execution ------------------------------------------------------
    def _resolve(self, trial):
        try:
            return t1.resolve_reserved(self.journal, trial, self.ledger, self.root, self.targets, self.model_snapshot)
        except ArmBlocked as exc:
            if not str(exc).startswith('native_running_unclosed'):
                self.mark_blocked('reservation_unreconcilable', exc)
            raise

    def _launch(self, candidate, indices, sequence, attempt, *, purpose, incumbent_ref):
        self._require_launch()
        attribution = {'plan': candidate['attribution'],
                       'point': 'fixed_protocol' if purpose == 'fixed_point' else 'optimizer_refinement',
                       'model_execution_id': candidate.get('model_execution_id')}
        trial = self.journal.reserve(candidate_id=candidate['id'], sequence=sequence, attempt=attempt,
                                     indices=indices, attribution=attribution, purpose=purpose,
                                     search_incumbent_trial_id=incumbent_ref)
        run_dir = self.root / trial['run_directory']
        try:
            outcome = t1.evaluate_point(indices, run_dir, ledger=self.ledger, case=trial['id'],
                                        model_snapshot=self.model_snapshot, targets=self.targets,
                                        cancel_check=lambda: self._cancel_check(run_dir), family='t1_trial',
                                        timeout_seconds=self.native_timeout)
        except (Exception, KeyboardInterrupt) as exc:
            if isinstance(exc, KeyboardInterrupt):
                # An operator interrupt is a cancellation; the native wrapper's
                # exception path has already killed the owned process tree.
                self._observe_cancel('keyboard_interrupt')
                marker = run_dir / 'cancel.observed'
                if run_dir.is_dir() and not marker.exists():
                    marker.write_text(f'reason: keyboard_interrupt\nobserved_at: {timestamp()}\n', encoding='ascii')
            finished = self._record_failure(trial, run_dir, exc)
            if finished is not None and finished['status'] == 'native_nonconvergence':
                return finished
            raise
        receipts = t1.ledger_receipts(self.ledger, trial['id'], 't1_trial')
        native = dict(t1.native_summary(receipts[0]), model_binding=outcome['model_binding'])
        return self.journal.finish(trial, status=outcome['status'], charged=True, native=native, outcome=outcome)

    def _record_failure(self, trial, run_dir, exc):
        """Commit the attempt's terminal status; only nonconvergence lets the batch continue."""
        receipts = t1.ledger_receipts(self.ledger, trial['id'], 't1_trial')
        if len(receipts) > 1:
            self.mark_blocked('duplicate_ledger_receipts', trial['id'])
            return None
        receipt = receipts[0] if receipts else None
        error = {'type': type(exc).__name__, 'message': str(exc)[:2000]}
        if receipt is None:
            finished = self.journal.finish(trial, status='not_launched', charged=False, native=None, error=error)
            if not isinstance(exc, (InterruptedError, KeyboardInterrupt)):
                self.mark_failed('fatal_before_native_launch', exc)
            return finished
        kind = 'interrupted' if isinstance(exc, KeyboardInterrupt) else t1.classify_failure(exc, run_dir)
        finished = self.journal.finish(trial, status=kind, charged=True, native=t1.native_summary(receipt), error=error)
        if kind == 'fatal':
            self.mark_failed('fatal_native_or_postprocessing', exc)
        return finished

    def _run_trial(self, candidate, indices, sequence, attempt, *, purpose, incumbent_ref):
        trial = self._launch(candidate, indices, sequence, attempt, purpose=purpose, incumbent_ref=incumbent_ref)
        if trial['status'] == 'native_nonconvergence':
            self._check_consecutive_nonconvergence()
        return trial

    def _check_consecutive_nonconvergence(self):
        known = [t for t in self._charged_order() if t['status'] in contract.KNOWN_OUTCOMES]
        limit = self.campaign['native']['consecutive_nonconvergence_limit']
        tail = known[-limit:]
        if len(tail) == limit and all(t['status'] == 'native_nonconvergence' for t in tail):
            self.mark_failed('systematic_native_failure', [t['id'] for t in tail])
            raise RuntimeError(f'{limit} consecutive native nonconvergence results; the setup is treated as broken')

    def _charged_order(self):
        trials = {t['id']: t for t in self.arm_trials()}
        order = [e['case'] for e in self.ledger.snapshot()['executions'] if e['family'] == 't1_trial']
        return [trials[case] for case in order if case in trials]

    def _fixed_batch(self, candidate):
        indices = contract.validate_indices(candidate['parameters']['indices'])
        trials = self.journal.trials_for(candidate['id'])
        if not any(t['status'] in contract.KNOWN_OUTCOMES for t in trials):
            if any(t['status'] == 'fatal' for t in trials):
                raise ArmBlocked('A fatal fixed-protocol attempt cannot be retried')
            if self.charged_arm() >= contract.ARM_NATIVE_ATTEMPTS:
                self.mark_failed('budget_spent_before_fixed_protocol', candidate['id'])
                raise AllocationExceeded('Arm native attempts are spent before its fixed protocol point')
            self._run_trial(candidate, indices, 1, len(trials) + 1, purpose='fixed_point', incumbent_ref=None)
        return self._batch_document(candidate, None, None, 'fixed_point', None)

    def bind_events(self, candidate_id, events):
        """Every observation names the real, same-arm, canonical trial with the same point and rank."""
        canonical = {}
        for trial in self.arm_trials():
            if trial['status'] in contract.KNOWN_OUTCOMES:
                if trial['point_key'] in canonical:
                    raise ArmBlocked(f'{trial["point_key"]}: two known outcomes exist for one lattice point')
                canonical[trial['point_key']] = trial['id']
        for event in events:
            if event.get('campaign_id') != self.campaign['id'] or event.get('candidate_id') != candidate_id:
                raise ArmBlocked(f'{candidate_id}: search event belongs to another campaign or batch')
            if event['kind'] not in ('observe', 'cache_hit'):
                continue
            ref = event['outcome']['ref']
            trial = self.journal.get(ref)
            if (trial is None or trial['campaign_id'] != self.campaign['id']
                    or trial['status'] not in contract.KNOWN_OUTCOMES or trial['indices'] != event['point']
                    or trial['point_key'] != event['point_key'] or trial['rank'] != event['outcome']['rank']
                    or event.get('outcome_status') != trial['status'] or canonical.get(trial['point_key']) != ref):
                raise ArmBlocked(f'{candidate_id}: search event {event["seq"]} is not bound to its canonical trial {ref}')
            if event['kind'] == 'observe' and trial['candidate_id'] != candidate_id:
                raise ArmBlocked(f'{candidate_id}: observation {event["seq"]} names a trial of another batch')

    def _segment_restart_used(self, events):
        for event in reversed(events):
            if event['kind'] in ('observe', 'start'):
                return False
            if event['kind'] == 'restart':
                return True
        return False

    def _search_batch(self, candidate):
        cid = candidate['id']
        events = self.events(cid)
        try:
            derived = self._plan_start_state(candidate)
        except ArmBlocked as exc:
            self.mark_blocked('search_checkpoint_mismatch', exc)
            raise
        if not events:
            self._commit_event(cid, 1, {'kind': 'start', 'start_state': derived}, derived)
            events = self.events(cid)
        if events[0]['start_state'] != derived:
            self.mark_blocked('search_checkpoint_mismatch', f'{cid}: start state differs from its plan')
            raise ArmBlocked(f'{cid}: persisted search start differs from its plan')
        try:
            state = lattice_search.replay(contract.SPACE, events)
            self.bind_events(cid, events)
        except lattice_search.ReplayMismatch as exc:
            self.mark_blocked('search_checkpoint_mismatch', exc)
            raise ArmBlocked(f'{cid}: search checkpoint replay mismatch: {exc}') from exc
        except ArmBlocked as exc:
            self.mark_blocked('search_event_binding_mismatch', exc)
            raise
        sequence = len(events)
        observed = {e['outcome']['ref'] for e in events if e['kind'] == 'observe'}
        trials = self.journal.trials_for(cid)
        missing = [t for t in trials if t['status'] in contract.KNOWN_OUTCOMES and t['id'] not in observed]
        if len(missing) > 1:
            self.mark_blocked('search_checkpoint_mismatch', f'{cid}: several terminal trials lack observations')
            raise ArmBlocked(f'{cid}: several terminal trials lack their search observation')
        if missing:
            if lattice_search.candidate_point(state) != missing[0]['indices']:
                self.mark_blocked('search_checkpoint_mismatch', f'{cid}: unobserved trial is not the current move')
                raise ArmBlocked(f'{cid}: unobserved terminal trial is not the current search move')
            sequence += 1
            state = self._observe(cid, sequence, state, missing[0])
        restart_used = self._segment_restart_used(self.events(cid))
        restart_step = self.campaign['planner'].get('restart_step') if self.arm == 'control' else None
        termination = None
        while termination is None:
            state_before = state
            state, free, action, restart_used = lattice_search.advance(
                contract.SPACE, state, self.cache(), restart_step=restart_step, restart_used=restart_used)
            progress = state_before
            for event in free:
                progress = lattice_search.step(contract.SPACE, progress, event)
                sequence += 1
                if event['kind'] == 'cache_hit':
                    source = self.journal.get(event['outcome']['ref'])
                    event = dict(event, outcome_status=source['status'] if source else None)
                self._commit_event(cid, sequence, event, progress)
            if action is None:
                termination = 'exhausted' if self.arm == 'control' else 'converged'
                break
            executions = self.ledger.snapshot()['executions']
            charged_batch, charged_arm = self.charged_batch(cid, executions), self.charged_arm(executions)
            cap = min(contract.ATTEMPTS_PER_ROUND, contract.ARM_NATIVE_ATTEMPTS - (charged_arm - charged_batch))
            if charged_batch >= cap:
                termination = 'budget'
                break
            batch_trials = self.journal.trials_for(cid)
            last = batch_trials[-1] if batch_trials else None
            if last is not None and last['status'] in contract.UNKNOWN_OUTCOMES:
                if last['indices'] != action['point']:
                    self.mark_blocked('search_checkpoint_mismatch', f'{cid}: unresolved attempt is not the next move')
                    raise ArmBlocked(f'{cid}: unresolved attempt is not the deterministic next move')
                trial_sequence, attempt = last['sequence'], last['attempt'] + 1
            else:
                trial_sequence, attempt = (last['sequence'] + 1 if last else 1), 1
            trial = self._run_trial(candidate, action['point'], trial_sequence, attempt,
                                    purpose='search', incumbent_ref=state['incumbent_ref'])
            sequence += 1
            state = self._observe(cid, sequence, state, trial)
            restart_used = False
        return self._batch_document(candidate, derived, state, termination, self._cap(cid))

    def _cap(self, candidate_id):
        charged_batch, charged_arm = self.charged_batch(candidate_id), self.charged_arm()
        return min(contract.ATTEMPTS_PER_ROUND, contract.ARM_NATIVE_ATTEMPTS - (charged_arm - charged_batch))

    def _observe(self, candidate_id, sequence, state, trial):
        event = {'kind': 'observe', 'point': trial['indices'], 'outcome': {'rank': trial['rank'], 'ref': trial['id']},
                 'outcome_status': trial['status']}
        new_state = lattice_search.step(contract.SPACE, state, event)
        self._commit_event(candidate_id, sequence, event, new_state)
        return new_state

    def _batch_document(self, candidate, start_state, state, termination, cap):
        cid = candidate['id']
        trials = self.journal.trials_for(cid)
        events = self.events(cid)
        charged = sum(1 for t in trials if t['charged'])
        eligible = [(tuple(t['rank']), index, t) for index, t in enumerate(trials) if t['status'] == 'completed']
        best = min(eligible, key=lambda item: item[:2])[2] if eligible else None
        if cap is None:
            cap = max(charged, 1)
        search = start_state is not None
        compass = None
        if search:
            compass = {'controls': start_state['controls'], 'initial_step': start_state['step'],
                       'final_step': state['step'], 'converged': state['converged'],
                       'restarts': state['restarts'] - start_state['restarts'], 'termination': termination,
                       'event_count': len(events)}
        document = {
            'schema': contract.BATCH_SCHEMA, 'id': cid + '_batch', 'candidate_id': cid,
            'campaign_id': self.campaign['id'], 'arm': self.arm,
            'status': 'no_eligible_trial' if best is None else
                      'completed_feasible' if best['feasible'] else 'completed_infeasible',
            'eligible': best is not None,
            'metrics': {'feasible': bool(best and best['feasible']), 'best_trial_id': best['id'] if best else None,
                        'rank': best['rank'] if best else None, 'summary': _summary(best) if best else None},
            'trial_ids': [t['id'] for t in trials], 'charged_attempts': charged,
            'result_trials': sum(t['status'] in contract.KNOWN_OUTCOMES for t in trials),
            'cache_hits': sum(e['kind'] == 'cache_hit' for e in events),
            'skip_bounds': sum(e['kind'] == 'skip_bound' for e in events),
            'interrupted_attempts': sum(t['status'] == 'interrupted' for t in trials),
            'not_launched_attempts': sum(t['status'] == 'not_launched' for t in trials),
            'nonconvergent_attempts': sum(t['status'] == 'native_nonconvergence' for t in trials),
            'attempt_cap': cap,
            'unspent_attempts': max(0, cap - charged) if termination in ('converged', 'exhausted') else 0,
            'incumbent_before': start_state['incumbent_ref'] if search else None,
            'incumbent_after': state['incumbent_ref'] if search else (best['id'] if best else None),
            'compass': compass,
            'attribution': {'plan': candidate['attribution'],
                            'point': 'optimizer_refinement' if search else 'fixed_protocol',
                            'model_execution_id': candidate.get('model_execution_id')},
            'fidelity_tier': contract.FIDELITY_TIER,
        }
        return contract.validate_batch(document)


def _native_identity(native_probe=None):
    if native_probe is not None:
        return native_probe()
    from .source_model import native_executable
    from .circuit import native_version
    executable = native_executable()
    return (None, None) if executable is None else (str(executable), native_version())


def arm_readiness(root, *, campaign=None, ledger=None, repo_root=ROOT, model_root=None, native_probe=None,
                  client=None, check_model=True, include_pending=True) -> dict:
    """Read-only admission: no native launch, no model inference, no ledger change."""
    root = Path(root).resolve()
    campaign = campaign or load_campaign(root)
    ledger = ledger or CampaignLedger(root)
    blockers, checks = [], {}
    if ledger.allocation != campaign['allocation']:
        blockers.append('LEDGER_ALLOCATION_MISMATCH: the arm ledger does not hold this campaign allocation')
    terminal = read_terminal(root)
    if terminal:
        blockers.append(f'ARM_TERMINAL: {terminal["status"]} ({terminal["reason"]}); start a new campaign')
    if (root / DEADLINE_FILE).exists():
        blockers.append('DEADLINE_REACHED: arm is partial and not resumable')
    drift = t1.compare_snapshot(root, campaign['snapshot'], repo_root=repo_root, model_root=model_root)
    checks['snapshot'] = {'sources': len(campaign['snapshot']['sources']), 'models': len(campaign['snapshot']['models']),
                          'comparison': 'direct_byte_equality', 'drift': drift}
    blockers += ['SOURCE_OR_MODEL_DRIFT: ' + item + '; start a new campaign' for item in drift]
    try:
        from .native_boundary import snapshot_model_inputs
        snapshot_model_inputs(root / 'snapshot' / 'models')
        checks['snapshot_models'] = 'admitted_interface_present'
    except (OSError, ValueError) as exc:
        blockers.append(f'SNAPSHOT_MODELS_INVALID: {exc}')
    executable, version = _native_identity(native_probe)
    identity = campaign['source_identity']
    checks['ngspice'] = {'executable': executable, 'version': version, 'recorded_version': identity['ngspice_version'],
                         'identity_basis': 'version string and executable path only'}
    if executable is None:
        blockers.append('NGSPICE_UNAVAILABLE: admitted executable not found')
    elif version != identity['ngspice_version'] or executable != identity['ngspice_executable']:
        blockers.append('NGSPICE_CHANGED: live executable or version differs from the campaign binding')
    usage = ledger.snapshot()
    running = [e for e in usage['executions'] if e['status'] == 'running']
    if running:
        blockers.append('LEDGER_RUNNING_UNCLOSED: ' + ', '.join(f'{e["family"]}:{e["case"]}' for e in running))
    native_used = sum(e['family'] == 't1_trial' for e in usage['executions'])
    model_used = sum(e['family'] == 'model' for e in usage['executions'])
    used_bytes = t1.directory_bytes(root)
    checks['budget'] = {'native_charged': native_used, 'native_limit': campaign['allocation']['families']['t1_trial'],
                        'model_charged': model_used, 'model_limit': campaign['allocation']['families'].get('model', 0),
                        'charged_seconds': usage['charged_seconds'], 'total_seconds': campaign['allocation']['total_seconds']}
    checks['storage'] = {'used_bytes': used_bytes, 'aggregate_cap_bytes': contract.ARM_STORAGE_BYTES,
                         'launch_admissible': contract.launch_storage_admissible(used_bytes)}
    if not checks['storage']['launch_admissible']:
        blockers.append('STORAGE_EXHAUSTED: per-arm artifact cap cannot admit another launch')
    if campaign['arm'] == 'ado' and check_model:
        planner = campaign['planner']
        try:
            probe = client or OllamaClient(planner['endpoint'])
            installed = {m['name'] for m in probe.models(timeout_seconds=5.0)}
            checks['model'] = {'model': planner['model'], 'installed': planner['model'] in installed,
                               'inference_requested': False}
            if planner['model'] not in installed:
                blockers.append(f'MODEL_NOT_INSTALLED: {planner["model"]} is not in the local Ollama catalog')
        except ModelIntervention as exc:
            checks['model'] = {'model': planner['model'], 'error': exc.code}
            blockers.append(f'MODEL_UNAVAILABLE: {exc.code}')
        checks['model_compute'] = deepcopy(campaign['model_compute'])
    if include_pending:
        try:
            state = ledger.store.get(campaign['id'])
        except KeyError:
            state = None
        if state and state.get('pending'):
            blockers.append('PENDING_OPERATION: run reconcile with an explicit reason before resuming')
        checks['controller'] = None if state is None else {'status': state['status'], 'phase': state['phase'],
                                                          'live_feedback_rounds': state['live_feedback_rounds']}
    return {'schema': READINESS_SCHEMA, 'campaign_id': campaign['id'], 'arm': campaign['arm'],
            'ready': not blockers, 'blockers': blockers, 'checks': checks,
            'native_launched': False, 'model_inference_requested': False,
            'snapshot_files_that_must_not_change': campaign['snapshot']['sources']}


def host_readiness(*, model=contract.DEFAULT_MODEL, endpoint=contract.DEFAULT_ENDPOINT, repo_root=ROOT,
                   native_probe=None, client=None, check_model=True) -> dict:
    """Pre-campaign host check: creates no files, launches no simulation or inference.

    It reads the selected ngspice identity (``-v`` version query only), the
    admitted model interface, the presence of every snapshot source and the
    local Ollama tag list.
    """
    blockers, checks = [], {}
    executable, version = _native_identity(native_probe)
    checks['ngspice'] = {'executable': executable, 'version': version,
                         'identity_basis': 'version string and executable path only'}
    if executable is None or not str(version).startswith('ngspice-'):
        blockers.append('NGSPICE_UNAVAILABLE: no identified ngspice executable')
    try:
        from .source_model import admitted_models, MODEL_ROOT
        names = [p.name for p in admitted_models()]
        expected = [Path(item).name for item in t1.MODEL_FILES if item.startswith('ngspice/')]
        checks['models'] = {'root': str(MODEL_ROOT), 'admitted': names, 'matches_snapshot_list': names == expected}
        if names != expected:
            blockers.append('MODEL_SET_CHANGED: admitted model list differs from the snapshot list')
    except (OSError, ValueError) as exc:
        blockers.append(f'MODELS_UNAVAILABLE: {exc}')
    missing = [item for item in t1.SNAPSHOT_SOURCES if not (Path(repo_root) / item).is_file()]
    checks['sources'] = {'count': len(t1.SNAPSHOT_SOURCES), 'missing': missing}
    blockers += ['SOURCE_MISSING: ' + item for item in missing]
    if check_model:
        try:
            probe = client or OllamaClient(endpoint)
            installed = {m['name'] for m in probe.models(timeout_seconds=5.0)}
            checks['model'] = {'model': model, 'installed': model in installed, 'inference_requested': False}
            if model not in installed:
                blockers.append(f'MODEL_NOT_INSTALLED: {model} is not in the local Ollama catalog')
        except ModelIntervention as exc:
            checks['model'] = {'model': model, 'error': exc.code}
            blockers.append(f'MODEL_UNAVAILABLE: {exc.code}')
    return {'schema': READINESS_SCHEMA, 'scope': 'host', 'ready': not blockers, 'blockers': blockers,
            'checks': checks, 'native_launched': False, 'model_inference_requested': False,
            'files_created': False, 'program_budget': contract.program_arithmetic(),
            'snapshot_files_that_must_not_change': list(t1.SNAPSHOT_SOURCES)}


def init_campaign(root, *, arm, pair_id, campaign_id=None, model=contract.DEFAULT_MODEL,
                  endpoint=contract.DEFAULT_ENDPOINT, native_timeout_seconds=contract.NATIVE_TIMEOUT_SECONDS,
                  repo_root=ROOT, model_root=None, validate_live=True, native_probe=None) -> dict:
    """Freeze a new arm: snapshot, campaign document and finite ledger; nothing launches."""
    from .study60 import PROPOSAL_BOUNDS, SCHEMA as STUDY_SCHEMA
    root = Path(root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError('A new T1 arm requires a new or empty directory')
    executable, version = _native_identity(native_probe)
    if executable is None or not str(version).startswith('ngspice-'):
        raise FileNotFoundError('An identified ngspice executable is required to bind the campaign')
    campaign_id = campaign_id or f'{contract.ARM_PREFIX[arm]}_{pair_id}'
    root.mkdir(parents=True, exist_ok=True)
    snapshot = t1.capture_snapshot(root / 'snapshot', repo_root=repo_root, model_root=model_root,
                                   validate_live=validate_live)
    identity = {'contract_revision': contract.CONTRACT_REVISION, 'model_revision': contract.MODEL_REVISION,
                'ngspice_version': version, 'ngspice_executable': executable, 'study60_schema': STUDY_SCHEMA,
                'proposal_bounds': {key: list(value) for key, value in PROPOSAL_BOUNDS.items()}}
    campaign = contract.new_campaign(arm=arm, campaign_id=campaign_id, pair_id=pair_id, created_at=timestamp(),
                                     source_identity=identity, snapshot=snapshot, model=model, endpoint=endpoint,
                                     native_timeout_seconds=native_timeout_seconds)
    yaml_io.write_yaml(root / 'campaign.yaml', campaign)
    CampaignLedger(root, campaign['allocation'])
    return campaign


def run_arm(root, *, client=None, clock=time.time, repo_root=ROOT, model_root=None, native_probe=None,
            check_model=True) -> dict:
    root = Path(root).resolve()
    campaign = load_campaign(root)
    ledger = CampaignLedger(root)
    if ledger.allocation != campaign['allocation']:
        raise ValueError('Arm ledger allocation differs from the frozen campaign')
    terminal = read_terminal(root)
    if terminal is not None:
        raise ArmBlocked(f'Arm is terminal ({terminal["status"]}: {terminal["reason"]}); it cannot resume')
    if (root / DEADLINE_FILE).exists():
        raise ArmBlocked('Arm deadline was reached; the arm is partial and not resumable')
    domain = CircuitT1Domain(root, campaign, ledger, client=client, clock=clock, repo_root=repo_root,
                             model_root=model_root, native_probe=native_probe, check_model=check_model)
    controller = FeedbackController(ledger.store, campaign, domain)
    error = None
    try:
        controller.run()
    except Exception as exc:  # the controller has already committed its failed state
        error = f'{type(exc).__name__}: {exc}'
    status = arm_status(root)
    status['run_error'] = error
    return status


def reconcile_arm(root, reason, *, repo_root=ROOT, model_root=None) -> dict:
    """Explicit crash-window resolution; never relaunches, never mutates the ledger."""
    from metaclaw_solvers.rfic_inverse.recovery import reconcile as retry_pending
    root = Path(root).resolve()
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('An explicit reconciliation reason is required')
    campaign = load_campaign(root)
    ledger = CampaignLedger(root)
    terminal = read_terminal(root)
    if terminal is not None:
        raise ArmBlocked(f'Arm is terminal ({terminal["status"]}: {terminal["reason"]}); reconciliation is refused')
    if (root / DEADLINE_FILE).exists():
        raise ArmBlocked('deadline_reached: the arm is partial and not resumable')
    running = [e for e in ledger.snapshot()['executions'] if e['status'] == 'running']
    if running:
        raise ArmBlocked('native_running_unclosed: ' + ', '.join(f'{e["family"]}:{e["case"]}' for e in running)
                         + '; establish that the owned process stopped; no ledger mutation is performed')
    try:
        state = ledger.store.get(campaign['id'])
    except KeyError:
        return {'campaign_id': campaign['id'], 'resolved_trials': [], 'retry_operation': None,
                'message': 'No controller state exists; nothing to reconcile'}
    journal = TrialJournal(ledger.store, campaign['id'], campaign['arm'])
    resolved = []
    for candidate in state['candidates']:
        for trial in journal.trials_for(candidate['id']):
            if trial['status'] == 'reserved':
                try:
                    result = t1.resolve_reserved(journal, trial, ledger, root, campaign['targets'],
                                                 root / 'snapshot' / 'models')
                except ArmBlocked as exc:
                    mark_terminal(root, 'blocked', 'reservation_unreconcilable', exc)
                    raise
                resolved.append({'trial_id': result['id'], 'status': result['status'], 'charged': result['charged']})
    retry = None
    if state.get('pending'):
        receipt = {'schema': 'metahz.rfic-inverse-reconciliation/1', 'campaign_id': campaign['id'],
                   'state_revision': state['revision'], 'operation': deepcopy(state['pending']),
                   'action': 'retry_failed_operation', 'reason': reason}
        state = retry_pending(campaign, ledger, root, receipt)
        retry = state['retry_operation']
    return {'campaign_id': campaign['id'], 'resolved_trials': resolved, 'retry_operation': retry,
            'receipt_schema_note': 'Reuses the generic rfic_inverse reconciliation receipt schema',
            'ledger_mutated': False, 'native_launched': False}


def _state(ledger, campaign_id):
    try:
        return ledger.store.get(campaign_id)
    except KeyError:
        return None


def arm_status(root) -> dict:
    root = Path(root).resolve()
    campaign = load_campaign(root)
    ledger = CampaignLedger(root)
    state = _state(ledger, campaign['id'])
    usage = ledger.snapshot()
    journal = TrialJournal(ledger.store, campaign['id'], campaign['arm'])
    trials = [t for c in (state['candidates'] if state else []) for t in journal.trials_for(c['id'])]
    running = [e for e in usage['executions'] if e['status'] == 'running']
    terminal = read_terminal(root)
    deadline = (root / DEADLINE_FILE).exists()
    if terminal:
        derived = terminal['status']
    elif deadline:
        derived = 'deadline_reached'
    elif running:
        # Display heuristic only: a live foreign owner may still be running; reconcile never guesses.
        derived = 'running' if all(psutil.pid_exists(e.get('parent_pid', -1)) and e.get('parent_pid') != os.getpid()
                                   for e in running) else 'blocked_running_unclosed'
    elif state is None:
        derived = 'initialized'
    elif state['status'] == 'completed':
        derived = 'completed'
    elif state['status'] == 'cancelled' or state.get('pending') and (root / CANCEL_FILE).exists():
        derived = 'paused'
    elif state.get('pending'):
        derived = 'interrupted'
    else:
        derived = state['status']
    eligible = sorted(((tuple(t['rank']), i, t) for i, t in enumerate(trials) if t['status'] == 'completed'),
                      key=lambda item: item[:2])
    best = eligible[0][2] if eligible else None
    native = [e for e in usage['executions'] if e['family'] == 't1_trial']
    model = [e for e in usage['executions'] if e['family'] == 'model']
    counts = {}
    for trial in trials:
        counts[trial['status']] = counts.get(trial['status'], 0) + 1
    exhaustion = state.get('exhaustion') if state else None
    complete = derived == 'completed'
    return {'schema': STATUS_SCHEMA, 'campaign_id': campaign['id'], 'arm': campaign['arm'],
            'pair_id': campaign['pair_id'], 'derived_status': derived,
            'controller_status': state['status'] if state else None, 'phase': state['phase'] if state else None,
            'error': state['error'] if state else None, 'pending': state['pending'] if state else None,
            'retry_operation': state.get('retry_operation') if state else None,
            'live_feedback_rounds': state['live_feedback_rounds'] if state else 0,
            'rounds_started': len(state['rounds']) if state else 0, 'exhaustion': exhaustion,
            'charged_native_attempts': len(native), 'native_limit': campaign['allocation']['families']['t1_trial'],
            'model_requests': len(model), 'model_limit': campaign['allocation']['families'].get('model', 0),
            'model_seconds': sum(e.get('elapsed_seconds') or 0 for e in model),
            'declared_unspent_attempts': (campaign['allocation']['families']['t1_trial'] - len(native)) if complete else None,
            'trials_by_status': counts, 'best_trial_id': best['id'] if best else None,
            'best_rank': best['rank'] if best else None, 'best_point': best['point'] if best else None,
            'best_feasible': bool(best and best['feasible']), 'terminal': terminal, 'deadline_reached': deadline,
            'partial': not complete, 'scope': ('T1 conditional compact-circuit screen; not physical RF performance '
                                               'or broadband stability evidence')}


# ----- stage guard ---------------------------------------------------------------
class StageGuard:
    """Cancellation and deadline for the separate smoke and verification stages.

    Checked before every launch (no truncated launch is started) and inside the
    native watchdog, which writes ``cancel.observed`` into the attempt directory
    so a later resolution classifies the charged attempt as interrupted.
    """

    def __init__(self, root, cancel_check=None, deadline_seconds=None, clock=time.monotonic):
        self.root, self.cancel_check, self.clock = Path(root), cancel_check, clock
        self.deadline = None if deadline_seconds is None else clock() + float(deadline_seconds)
        self.observed = None

    def _reason(self):
        if self.observed:
            return self.observed
        if (self.root / CANCEL_FILE).exists():
            return 'user_cancel'
        if self.cancel_check is not None and self.cancel_check():
            return 'caller_cancel'
        if self.deadline is not None and self.clock() >= self.deadline:
            return 'deadline'
        return None

    def before_launch(self, reserve_seconds):
        reason = self._reason()
        if reason is None and self.deadline is not None and self.deadline - self.clock() < reserve_seconds:
            reason = 'deadline'
        if reason is not None:
            self.observed = reason
            raise InterruptedError(f'Stage stopped before a native launch: {reason}')

    def watchdog(self, directory):
        def check():
            reason = self._reason()
            if reason is None:
                return False
            self.observed = reason
            marker = Path(directory) / 'cancel.observed'
            if not marker.exists():
                Path(directory).mkdir(parents=True, exist_ok=True)
                marker.write_text(f'reason: {reason}\nobserved_at: {timestamp()}\n', encoding='ascii')
            return True
        return check


# ----- smoke ---------------------------------------------------------------------
SMOKE_POINTS = (('s01', 'baseline', contract.BASELINE_INDICES), ('s02', 'perturbation', contract.PERTURBATION_INDICES),
                ('s03', 'retained_s1', contract.RETAINED_S1_INDICES))


def _smoke_snapshot():
    return {'directory': 'snapshot', 'sources': list(t1.SMOKE_SOURCES), 'models': list(t1.MODEL_FILES)}


def smoke(root, *, repo_root=ROOT, model_root=None, validate_live=True, native_probe=None, smoke_id=None,
          cancel_check=None, deadline_seconds=None, clock=time.monotonic) -> dict:
    """Three charged launches in a separate ledger: baseline, perturbation, retained S1 point.

    The packaged retained reference is frozen into the smoke snapshot and
    admitted before any launch. The reviewed 89-attempt program has no retry
    slack: a stop before a launch (uncharged) returns ``interrupted`` and may
    resume at no cost, but once any smoke attempt is charged and interrupted the
    stage returns ``blocked_interrupted`` and never relaunches. Neither writes a
    final report, and neither is a scientific pilot result.
    """
    from .study60 import dc_voltage_agreement
    root = Path(root).resolve()
    if (root / 'smoke-report.yaml').exists():
        return yaml_io.read_yaml(root / 'smoke-report.yaml')
    targets = deepcopy(contract.TARGETS)
    if not (root / 'ado.sqlite3').exists():
        if root.exists() and any(root.iterdir()):
            raise FileExistsError('A new smoke requires a new or empty directory')
        executable, version = _native_identity(native_probe)
        if executable is None or not str(version).startswith('ngspice-'):
            raise FileNotFoundError('An identified ngspice executable is required for the smoke')
        # Admit the live reference before creating anything.
        t1.load_retained_reference(Path(repo_root) / t1.SMOKE_REFERENCE)
        root.mkdir(parents=True, exist_ok=True)
        t1.capture_snapshot(root / 'snapshot', repo_root=repo_root, model_root=model_root, validate_live=validate_live,
                            sources=t1.SMOKE_SOURCES)
        smoke_id = smoke_id or 't1smk_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
        allocation = contract.stage_allocation('smoke', smoke_id, timestamp())
        yaml_io.write_yaml(root / 'smoke-plan.yaml', {'schema': SMOKE_SCHEMA, 'smoke_id': smoke_id,
                           'allocation': allocation, 'points': [[a, b, dict(c)] for a, b, c in SMOKE_POINTS],
                           'ngspice_executable': executable, 'ngspice_version': version,
                           'reference': t1.SMOKE_REFERENCE})
        CampaignLedger(root, allocation)
    plan = yaml_io.read_yaml(root / 'smoke-plan.yaml')
    ledger = CampaignLedger(root)
    if ledger.allocation != plan['allocation']:
        raise ValueError('Smoke ledger allocation differs from its plan')
    drift = t1.compare_snapshot(root, _smoke_snapshot(), repo_root=repo_root, model_root=model_root)
    if drift:
        raise ArmBlocked('Smoke snapshot drift; use a new smoke directory: ' + '; '.join(drift[:5]))
    # Preflight from the frozen copy: a missing or invalid reference spends nothing.
    reference = t1.load_retained_reference(root / 'snapshot' / 'source' / t1.SMOKE_REFERENCE)
    if any(e['status'] == 'running' for e in ledger.snapshot()['executions']):
        raise ArmBlocked('native_running_unclosed in the smoke ledger')
    journal = TrialJournal(ledger.store, plan['smoke_id'], 'smoke')
    snapshot_models = root / 'snapshot' / 'models'
    guard = StageGuard(root, cancel_check, deadline_seconds, clock)
    for label, _, _ in SMOKE_POINTS:
        for trial in journal.trials_for(f't1smk_{label}'):
            if trial['status'] == 'reserved':
                t1.resolve_reserved(journal, trial, ledger, root, targets, snapshot_models)
    results, stopped = {}, None
    blocked = [t for label, _, _ in SMOKE_POINTS for t in journal.trials_for(f't1smk_{label}')
               if t['status'] == 'interrupted']
    for label, name, indices in SMOKE_POINTS if not blocked else ():
        candidate = f't1smk_{label}'
        trials = journal.trials_for(candidate)
        known = [t for t in trials if t['status'] in contract.KNOWN_OUTCOMES]
        if known:
            results[name] = known[0]
            continue
        if any(t['status'] == 'fatal' for t in trials):
            results[name] = trials[-1]
            continue
        if sum(e['family'] == 't1_trial' for e in ledger.snapshot()['executions']) >= plan['allocation']['families']['t1_trial']:
            results[name] = trials[-1] if trials else None
            continue
        try:
            guard.before_launch(contract.NATIVE_TIMEOUT_SECONDS)
        except InterruptedError as exc:
            stopped = str(exc)
            break
        trial = journal.reserve(candidate_id=candidate, sequence=1, attempt=len(trials) + 1, indices=indices,
                                attribution={'plan': 'fixed_protocol', 'point': 'fixed_protocol',
                                             'model_execution_id': None}, purpose='smoke')
        run_dir = root / trial['run_directory']
        try:
            outcome = t1.evaluate_point(indices, run_dir, ledger=ledger, case=trial['id'], model_snapshot=snapshot_models,
                                        targets=targets, cancel_check=guard.watchdog(run_dir))
        except Exception as exc:
            receipts = t1.ledger_receipts(ledger, trial['id'], 't1_trial')
            kind = t1.classify_failure(exc, run_dir) if receipts else 'not_launched'
            results[name] = journal.finish(trial, status=kind, charged=bool(receipts),
                                           native=t1.native_summary(receipts[0]) if receipts else None,
                                           error={'type': type(exc).__name__, 'message': str(exc)[:2000]})
            if kind == 'interrupted':
                blocked.append(results[name])
                break
            if kind == 'not_launched' and isinstance(exc, InterruptedError):
                stopped = str(exc)
                break
            continue
        receipt = t1.ledger_receipts(ledger, trial['id'], 't1_trial')[0]
        results[name] = journal.finish(trial, status=outcome['status'], charged=True,
                                       native=dict(t1.native_summary(receipt), model_binding=outcome['model_binding']),
                                       outcome=outcome)
    executions = [e for e in ledger.snapshot()['executions'] if e['family'] == 't1_trial']
    durations = [e['elapsed_seconds'] for e in executions
                 if e.get('elapsed_seconds') is not None and e['status'] == 'process_completed']
    maximum = max(durations) if durations else None
    if blocked:
        for label, name, _ in SMOKE_POINTS:
            trials = journal.trials_for(f't1smk_{label}')
            if trials and name not in results:
                results[name] = trials[-1]
    status = 'blocked_interrupted' if blocked else 'interrupted' if stopped else 'final'
    report = {'schema': SMOKE_SCHEMA, 'smoke_id': plan['smoke_id'], 'recorded_at': timestamp(),
              'status': status, 'stopped': stopped,
              'blocked_interruptions': [{'trial_id': t['id'], 'error': t['error'],
                                         'execution_id': (t['native'] or {}).get('execution_id')} for t in blocked],
              'charged_native_attempts': len(executions), 'native_limit': plan['allocation']['families']['t1_trial'],
              'trials': {name: {'trial_id': t['id'], 'status': t['status'], 'charged': t['charged'],
                                'execution_id': (t['native'] or {}).get('execution_id'),
                                'elapsed_seconds': (t['native'] or {}).get('elapsed_seconds'),
                                'peak_rss_bytes': (t['native'] or {}).get('peak_rss_bytes'),
                                'error': t['error'], 'summary': _summary(t) if t['status'] == 'completed' else None}
                         for name, t in results.items() if t is not None},
              'timing': {'durations_seconds': durations, 'maximum_seconds': maximum,
                         'timeout_seconds': contract.NATIVE_TIMEOUT_SECONDS,
                         'timeout_adequate': bool(maximum is not None and 4 * maximum <= contract.NATIVE_TIMEOUT_SECONDS),
                         'rule': 'Freeze 120 s only if 4 x maximum observed duration <= 120 s; three samples bound nothing statistically'},
              'perturbation_causality': None, 'retained_reproduction': None}
    base, pert, s1 = results.get('baseline'), results.get('perturbation'), results.get('retained_s1')
    if blocked:  # an interrupted stage is not scored; its checks stay unevaluated
        base = pert = s1 = None
    if base and pert and base['status'] == 'completed' and pert['status'] == 'completed':
        agreement = dc_voltage_agreement(base['dc']['terminal_voltages_V'], pert['dc']['terminal_voltages_V'])
        a, b = t1.complex_array(base['S']), t1.complex_array(pert['S'])
        change = float(np.linalg.norm(b - a) / max(np.linalg.norm(a), 1e-15))
        report['perturbation_causality'] = {'dc_agreement_passed': agreement['passed'],
                                            'maximum_dc_difference_V': agreement['maximum_absolute_error_V'],
                                            'complete_S_relative_change': change,
                                            'passed': bool(agreement['passed'] and change > 1e-6)}
    if s1 and s1['status'] in contract.MEASURED_STATUSES:
        case = reference['case']
        positions = [contract.FREQUENCIES_HZ.index(f) for f in reference['frequencies_Hz']]
        mine = t1.complex_array(s1['S'])[positions]
        relative = float(np.linalg.norm(mine - reference['S']) / max(np.linalg.norm(reference['S']), 1e-15))
        agreement = dc_voltage_agreement(case['dc_agreement']['direct_terminal_voltages_V'], s1['dc']['terminal_voltages_V'])
        pdc_relative = abs(s1['dc']['Pdc_total_W'] - case['Pdc_total_W']) / abs(case['Pdc_total_W'])
        tolerance = contract.TOLERANCES['smoke_reproduction_relative_S']
        provenance = reference['reference'].get('provenance') or {}
        report['retained_reproduction'] = {
            'source': provenance.get('source_path'), 'frozen_reference': t1.SMOKE_REFERENCE,
            'retained_campaign_id': reference['reference'].get('campaign_id'), 'fixture_identical': True,
            'frequencies_Hz': reference['frequencies_Hz'], 'complete_S_relative_difference': relative,
            'tolerance_relative': tolerance, 'dc_agreement_passed': agreement['passed'],
            'maximum_dc_difference_V': agreement['maximum_absolute_error_V'],
            'Pdc_relative_difference': pdc_relative,
            'passed': bool(relative <= tolerance and agreement['passed'])}
    report['passed'] = bool(status == 'final' and len(results) == 3
                            and all(t is not None and t['status'] == 'completed' for t in results.values())
                            and (report['perturbation_causality'] or {}).get('passed')
                            and (report['retained_reproduction'] or {}).get('passed'))
    report['evaluation'] = {'final': 'evaluated', 'interrupted': 'resumable_uncharged_stop',
                            'blocked_interrupted': 'not_evaluated_charged_interruption'}[status]
    report['claims'] = {'native_executed': any(e['status'] == 'process_completed' for e in executions),
                        'physical_rf_validation': False,
                        'scope': 'Native T1 execution pilot and retained-point reproduction only'}
    if status == 'final':
        yaml_io.write_yaml(root / 'smoke-report.yaml', report)
    return report


# ----- paired comparison ---------------------------------------------------------
PROTOCOL_KEYS = ('schema', 'contract_revision', 'fidelity_tier', 'pair_id', 'study', 'model_boundary', 'frequencies',
                 'controls', 'targets', 'baseline_indices', 'perturbation_indices', 'search', 'native', 'limits',
                 'tolerances', 'snapshot')
FAIRNESS_GATES = ('protocol_identical', 'snapshots_identical', 'no_cross_arm_leakage', 'determinism_baseline',
                  'determinism_perturbation', 'frozen_before_control_start', 'control_before_ado')
BINDING_FILE = 'final-verification.yaml'
BINDING_SCHEMA = 'metahz.rfic-circuit-t1-verification-binding/1'


def _arm_view(root):
    root = Path(root).resolve()
    campaign = load_campaign(root)
    ledger = CampaignLedger(root)
    state = _state(ledger, campaign['id'])
    journal = TrialJournal(ledger.store, campaign['id'], campaign['arm'])
    trials = {t['id']: t for c in (state['candidates'] if state else []) for t in journal.trials_for(c['id'])}
    executions = [e for e in ledger.snapshot()['executions']]
    start = yaml_io.read_yaml(root / START_FILE) if (root / START_FILE).is_file() else None
    return {'root': root, 'campaign': campaign, 'ledger': ledger, 'state': state, 'trials': trials,
            'executions': executions, 'status': arm_status(root), 'start': start}


def _curve(view):
    """Best eligible incumbent versus charged-attempt index; failures carry it forward."""
    best, rows = None, []
    for index, execution in enumerate([e for e in view['executions'] if e['family'] == 't1_trial'], 1):
        trial = view['trials'].get(execution['case'])
        status = trial['status'] if trial else 'unjournaled'
        if trial and trial['status'] == 'completed' and (best is None or tuple(trial['rank']) < tuple(best['rank'])):
            best = trial
        rows.append({'k': index, 'trial_id': execution['case'], 'status': status,
                     'incumbent_trial_id': best['id'] if best else None, 'incumbent_rank': best['rank'] if best else None,
                     'incumbent_feasible': bool(best and best['feasible'])})
    return rows


def _relative(a, b):
    a, b = np.asarray(a, complex), np.asarray(b, complex)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-15))


def point_label(indices):
    """Compact directory/case label in integer units (Windows paths stay well below MAX_PATH)."""
    units = contract.SPACE.units(indices)
    return 'p{cq_ff}-{lq_ph}-{vcc_v}-{vbias_v}'.format(**units)


def _parse_time(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00'))


def compare(ado_root, control_root, out, *, native_verification=False, repo_root=ROOT, model_root=None,
            native_probe=None, cancel_check=None, deadline_seconds=None, clock=time.monotonic) -> dict:
    """Paired report from both arms' own evidence; the verdict is gated, native checks use a pair ledger.

    A verdict exists only if both arms completed, the frozen protocol, snapshots
    and source identity match, no cross-arm evidence leaked, baseline and
    perturbation reproduced across arms, the control ran first from frozen
    campaigns, each arm's replay verification passed, and the separately
    budgeted final verification passed. Otherwise the endpoint is
    ``not_evaluable`` with every failed gate named; diagnostics are retained.
    """
    out = Path(out).resolve()
    ado, control = _arm_view(ado_root), _arm_view(control_root)
    if ado['campaign']['arm'] != 'ado' or control['campaign']['arm'] != 'control':
        raise ValueError('compare requires one ADO arm and one deterministic control arm')
    if ado['root'] == control['root']:
        raise ValueError('Paired arms require separate roots, ledgers and stores')
    protocol_differences = [key for key in PROTOCOL_KEYS if ado['campaign'][key] != control['campaign'][key]]
    for key in ('ngspice_version', 'ngspice_executable', 'contract_revision', 'model_revision'):
        if ado['campaign']['source_identity'][key] != control['campaign']['source_identity'][key]:
            protocol_differences.append('source_identity.' + key)
    snapshot_differences = t1.compare_snapshot_trees(ado['root'], control['root'], ado['campaign']['snapshot'])
    control_started = control['start']['started_at'] if control['start'] else None
    order = {'ado_created_at': ado['campaign']['created_at'], 'control_created_at': control['campaign']['created_at'],
             'control_started_at': control_started, 'ado_started_at': ado['start']['started_at'] if ado['start'] else None}
    order['both_frozen_before_control_start'] = bool(control_started and all(
        _parse_time(order[k]) < _parse_time(control_started) for k in ('ado_created_at', 'control_created_at')))
    order['control_started_before_ado'] = bool(control_started and order['ado_started_at']
                                               and _parse_time(control_started) <= _parse_time(order['ado_started_at']))
    leakage = []
    control_ids = set(control['trials'])
    requests = ado['root'] / 'model-requests'
    for path in sorted(requests.glob('*.yaml')) if requests.is_dir() else []:
        text = path.read_text(encoding='utf-8')
        if contract.ARM_PREFIX['control'] + '_' in text or any(identity in text for identity in control_ids):
            leakage.append(path.name)
        record = yaml_io.read_yaml(path, max_bytes=2 * 1024 * 1024)
        if any(identity not in ado['trials'] for identity in record.get('offered_trial_ids') or []):
            leakage.append(path.name + ':offered_foreign_trial')
    determinism = {}
    for candidate in ('b00', 'p00'):
        a = next((t for t in ado['trials'].values() if t['candidate_id'] == 't1ado_' + candidate and t['status'] == 'completed'), None)
        b = next((t for t in control['trials'].values() if t['candidate_id'] == 't1ctl_' + candidate and t['status'] == 'completed'), None)
        if a and b:
            difference = _relative(t1.complex_array(a['S']), t1.complex_array(b['S']))
            determinism[candidate] = {'relative_S_difference': difference, 'status_equal': a['status'] == b['status'],
                                      'rank_equal': a['rank'] == b['rank'],
                                      'passed': bool(difference <= contract.TOLERANCES['baseline_determinism_relative_S']
                                                     and a['rank'] == b['rank'])}
    curves = {'ado': _curve(ado), 'control': _curve(control)}
    limit = contract.ARM_NATIVE_ATTEMPTS
    replays = {name: (view['state'] or {}).get('verification') for name, view in (('ado', ado), ('control', control))}
    gates = {
        'arms_completed': all(view['status']['derived_status'] == 'completed' for view in (ado, control)),
        'protocol_identical': not protocol_differences,
        'snapshots_identical': not snapshot_differences,
        'no_cross_arm_leakage': not leakage,
        'determinism_baseline': bool(determinism.get('b00', {}).get('passed')),
        'determinism_perturbation': bool(determinism.get('p00', {}).get('passed')),
        'frozen_before_control_start': order['both_frozen_before_control_start'],
        'control_before_ado': order['control_started_before_ado'],
        'replay_verification_ado': bool((replays['ado'] or {}).get('passed') and replays['ado']['native_launches'] == 0),
        'replay_verification_control': bool((replays['control'] or {}).get('passed')
                                            and replays['control']['native_launches'] == 0),
        'final_verification': False,
    }
    pre_verification = [name for name in contract.COMPARISON_GATES if name != 'final_verification' and not gates[name]]
    if not native_verification:
        final_verification = {'status': 'not_run', 'ledger': None, 'checks': []}
    elif pre_verification:
        # Never spend the one-per-pair verification allowance on an unscoreable pair.
        final_verification = {'status': 'refused', 'ledger': None, 'checks': [],
                              'blocker': 'failed gates: ' + ', '.join(pre_verification)}
    else:
        final_verification = _native_verification(out, ado, control, repo_root=repo_root, model_root=model_root,
                                                  guard=StageGuard(out, cancel_check, deadline_seconds, clock))
    gates['final_verification'] = final_verification['status'] == 'completed'
    evaluable = all(gates.values())
    carried = {name: (curves[name][-1]['incumbent_rank'] if curves[name] else None) for name in curves}
    endpoint = {'axis': 'charged_attempt_index', 'k': limit, 'evaluable': evaluable, 'gates': gates,
                'failed_gates': [name for name in contract.COMPARISON_GATES if not gates[name]],
                'common_prefix': min(len(curves['ado']), len(curves['control'])),
                'ado_rank': carried['ado'], 'control_rank': carried['control']}
    for name, view in (('ado', ado), ('control', control)):
        if view['status']['derived_status'] == 'completed' and len(curves[name]) < limit:
            endpoint[name + '_unspent_attempts'] = limit - len(curves[name])
    if evaluable:
        verdict = contract.comparison_verdict(carried['ado'], carried['control'], ado['campaign']['tolerances'])
        endpoint['verdict'] = {'first_better': 'ado_better', 'second_better': 'control_better', 'tie': 'tie'}[verdict]
    else:
        endpoint['verdict'] = 'not_evaluable'
        endpoint['common_prefix_note'] = 'Descriptive only; an unscored pair has no verdict at k=38'
    diagnostics = {}
    for name, view in (('ado', ado), ('control', control)):
        rows = curves[name]
        first_feasible = next((r['k'] for r in rows if r['incumbent_feasible']), None)
        successful = [view['trials'][r['trial_id']] for r in rows
                      if r['trial_id'] in view['trials'] and r['status'] in contract.KNOWN_OUTCOMES]
        state = view['state'] or {}
        proposals = [p for row in state.get('rounds', []) for p in row.get('proposals', [])]
        model = [e for e in view['executions'] if e['family'] == 'model']
        diagnostics[name] = {
            'charged_attempts': len(rows), 'successful_results': len(successful),
            'first_feasible_charged_index': first_feasible,
            'first_feasible_result_index': next((i for i, t in enumerate(successful, 1) if t['feasible']), None),
            'live_feedback_rounds': state.get('live_feedback_rounds', 0), 'exhaustion': state.get('exhaustion'),
            'model_requests': len(model), 'model_rejections': sum(bool(p.get('rejection')) for p in proposals),
            'model_seconds': sum(e.get('elapsed_seconds') or 0 for e in model),
            'best_trial_id': view['status']['best_trial_id'], 'best_rank': view['status']['best_rank'],
            'derived_status': view['status']['derived_status']}
    report = {
        'schema': contract.COMPARISON_SCHEMA, 'status': 'completed' if evaluable else 'partial',
        'pair_id': ado['campaign']['pair_id'], 'created_at': timestamp(),
        'arms': {name: {'campaign_id': view['campaign']['id'], 'root': str(view['root']),
                        'status': view['status']} for name, view in (('ado', ado), ('control', control))},
        'protocol': {'differences': protocol_differences, 'snapshot_differences': snapshot_differences,
                     'order': order, 'cross_arm_leakage': leakage, 'determinism': determinism,
                     'fairness_passed': all(gates[name] for name in FAIRNESS_GATES),
                     'equal_budget': {'native_attempts_per_arm': limit, 'model_requests_ado': contract.ARM_MODEL_REQUESTS,
                                      'rounds': contract.ROUNDS, 'attempts_per_round': contract.ATTEMPTS_PER_ROUND}},
        'curve': curves, 'primary_endpoint': endpoint, 'diagnostics': diagnostics,
        'tolerances': deepcopy(ado['campaign']['tolerances']), 'replays': replays,
        'final_verification': final_verification,
        'claims': {'software_verified': 'reported separately by the automated test suite',
                   'native_executed': any(e['status'] == 'process_completed' for view in (ado, control)
                                          for e in view['executions'] if e['family'] == 't1_trial'),
                   'model_rounds_completed': diagnostics['ado']['live_feedback_rounds'],
                   'deterministic_rounds_completed': diagnostics['control']['live_feedback_rounds'],
                   't1_conditional_result': endpoint['verdict'], 'physical_qualification': 'not_started',
                   'agent_benefit': 'not_claimed_single_pair'},
        'scope': ('Single paired T1 campaign under ideal fixtures and a Q=13 assumption; demonstrates execution and a '
                  'conditional circuit comparison, not statistical superiority, broadband stability or physical RF.'),
    }
    contract.validate_comparison(report)
    out.mkdir(parents=True, exist_ok=True)
    index = 1
    while (out / (f'comparison-{index}.yaml' if index > 1 else 'comparison.yaml')).exists():
        index += 1
    yaml_io.write_yaml(out / (f'comparison-{index}.yaml' if index > 1 else 'comparison.yaml'), report)
    return report


def verification_binding(ado, control, out) -> dict:
    """One durable verification ledger per pair, recorded in both arm roots."""
    records = []
    for view in (ado, control):
        path = view['root'] / BINDING_FILE
        records.append(yaml_io.read_yaml(path) if path.is_file() else None)
    pair = ado['campaign']['pair_id']
    existing = [r for r in records if r is not None]
    if existing:
        record = existing[0]
        if any(r != record for r in existing) or record.get('pair_id') != pair or record.get('schema') != BINDING_SCHEMA:
            raise ArmBlocked('Arm roots carry conflicting final-verification bindings')
    else:
        record = {'schema': BINDING_SCHEMA, 'pair_id': pair, 'verification_root': str(Path(out).resolve() / 'verification'),
                  'verify_campaign_id': 't1ver_' + pair, 'created_at': timestamp(),
                  'ado_campaign_id': ado['campaign']['id'], 'control_campaign_id': control['campaign']['id']}
    for view, current in zip((ado, control), records):
        if current is None:  # also completes a binding interrupted between the two writes
            yaml_io.write_yaml(view['root'] / BINDING_FILE, record)
    return record


def _attempt_dirs(base):
    return sorted((p for p in Path(base).glob('a*') if p.is_dir() and p.name[1:].isdigit()), key=lambda p: int(p.name[1:]))


def charged_interruptions(root, ledger, verify_id) -> list[dict]:
    """Verification attempts that were charged and then cancelled or stopped by the deadline."""
    found = []
    for directory in sorted(Path(root).glob('fresh/*/a*')):
        receipts = t1.ledger_receipts(ledger, f'{verify_id}_fresh_{directory.parent.name}_{directory.name}')
        if receipts and receipts[0]['status'] == 'failed_or_interrupted' and (directory / 'cancel.observed').is_file():
            found.append({'kind': 'fresh_best_point', 'attempt': str(directory), 'execution_id': receipts[0]['id'],
                          'error': receipts[0].get('error')})
    executions = ledger.snapshot()['executions']
    for directory in sorted(Path(root).glob('comp/*/a*')):
        charged = [e for e in executions if e.get('run_directory')
                   and Path(e['run_directory']).resolve().is_relative_to(directory.resolve())]
        report = directory / 'study-report.yaml'
        error = (yaml_io.read_yaml(report).get('error') or {}) if report.is_file() else {}
        if charged and ((directory / 'cancel.observed').is_file() or error.get('type') == 'InterruptedError'):
            found.append({'kind': 'independent_direct_vs_composed', 'attempt': str(directory),
                          'execution_ids': [e['id'] for e in charged], 'error': error or None})
    return found


def _fresh_check(root, ledger, verify_id, members, snapshot_models, guard):
    trial, label = members[0][1], point_label(members[0][1]['indices'])
    base = root / 'fresh' / label
    record = {'kind': 'fresh_best_point', 'arms': [n for n, _ in members], 'trial_ids': [t['id'] for _, t in members],
              'point': trial['point'], 'point_key': trial['point_key'], 'source_snapshot': str(snapshot_models.parent)}
    attempts = _attempt_dirs(base)
    outcome, receipt = None, None
    for directory in attempts:
        case = f'{verify_id}_fresh_{label}_{directory.name}'
        receipts = t1.ledger_receipts(ledger, case)
        if len(receipts) > 1:
            return dict(record, passed=False, status_detail='blocked', error={'type': 'ArmBlocked', 'message': 'duplicate receipts'})
        if receipts and receipts[0]['status'] == 'running':
            return dict(record, passed=False, status_detail='blocked',
                        error={'type': 'ArmBlocked', 'message': f'{case} holds a running receipt'})
        if receipts and receipts[0]['status'] == 'process_completed':
            try:
                outcome = t1.replay_outcome({'run_directory': str(directory.relative_to(root)),
                                             'indices': trial['indices']}, root, contract.TARGETS, snapshot_models)
            except (OSError, ValueError, KeyError, IndexError) as exc:
                # Missing or corrupt retained output is a gated diagnostic, never a lost report.
                return dict(record, case=case, execution_id=receipts[0]['id'], passed=False, status_detail='blocked',
                            error={'type': type(exc).__name__, 'message': str(exc)[:2000]})
            receipt = receipts[0]
            break
    if outcome is None:
        last = attempts[-1] if attempts else None
        charged = last is not None and t1.ledger_receipts(ledger, f'{verify_id}_fresh_{label}_{last.name}')
        # Retry only an uncharged (never launched) or a cancelled/deadline-interrupted attempt.
        if charged and not (last / 'cancel.observed').is_file():
            return dict(record, passed=False, status_detail='failed',
                        error={'type': 'RuntimeError', 'message': f'{last.name} failed without cancellation; no retry'})
        directory = base / f'a{len(attempts) + 1}'
        case = f'{verify_id}_fresh_{label}_{directory.name}'
        record.update(case=case, run_directory=str(directory))
        guard.before_launch(contract.NATIVE_TIMEOUT_SECONDS)
        try:
            outcome = t1.evaluate_point(trial['indices'], directory, ledger=ledger, case=case,
                                        model_snapshot=snapshot_models, targets=contract.TARGETS,
                                        cancel_check=guard.watchdog(directory), family='t1_verify',
                                        timeout_seconds=contract.NATIVE_TIMEOUT_SECONDS)
        except InterruptedError:
            raise
        except Exception as exc:
            return dict(record, passed=False, status_detail='failed',
                        error={'type': type(exc).__name__, 'message': str(exc)[:2000]})
        receipt = t1.ledger_receipts(ledger, case)[0]
    from .study60 import dc_voltage_agreement
    tolerance = contract.TOLERANCES['fresh_rerun_relative_S']
    rank_tolerance = contract.TOLERANCES['fresh_rerun_rank_relative']
    differences, rank_differences, equalities = {}, {}, {}
    for name, member in members:
        differences[name] = _relative(t1.complex_array(outcome['S']), t1.complex_array(member['S']))
        same = outcome['status'] == member['status'] and outcome['eligible'] == member['eligible'] \
            and outcome['feasible'] == member['feasible']
        if same and outcome['rank'] is not None:
            deltas = [abs(a - b) / max(1.0, abs(b)) for a, b in zip(outcome['rank'], member['rank'])]
            rank_differences[name] = max(deltas)
            same = outcome['rank'][0] == member['rank'][0] and max(deltas) <= rank_tolerance
        dc = dc_voltage_agreement(member['dc']['terminal_voltages_V'], outcome['dc']['terminal_voltages_V'])
        equalities[name] = bool(same and dc['passed'])
    record.update(case=receipt['case'], execution_id=receipt['id'], elapsed_seconds=receipt.get('elapsed_seconds'),
                  status=outcome['status'], relative_S_difference=differences, tolerance_relative=tolerance,
                  rank_relative_difference=rank_differences, rank_tolerance_relative=rank_tolerance,
                  metrics_status_equal=all(equalities.values()), dc_agreement_required=True,
                  passed=bool(all(v <= tolerance for v in differences.values()) and all(equalities.values())))
    return record


def _composition_check(root, ledger, members, snapshot_models, guard):
    from . import study60
    trial, label = members[0][1], point_label(members[0][1]['indices'])
    proposal = t1.point_proposal(trial['indices'])
    base = root / 'comp' / label
    record = {'kind': 'independent_direct_vs_composed', 'arms': [n for n, _ in members], 'point': trial['point'],
              'point_key': trial['point_key']}
    report = None
    for directory in _attempt_dirs(base):
        path = directory / 'study-report.yaml'
        try:
            previous = yaml_io.read_yaml(path) if path.is_file() else None
        except (OSError, ValueError) as exc:
            return dict(record, study_root=str(directory), passed=False, status_detail='blocked',
                        error={'type': type(exc).__name__, 'message': str(exc)[:2000]})
        if previous is None:
            return dict(record, study_root=str(directory), passed=False,
                        error={'type': 'RuntimeError', 'message': 'Prior composition attempt left no report; no retry'})
        if previous.get('proposal') != proposal:
            return dict(record, study_root=str(directory), passed=False,
                        error={'type': 'ValueError', 'message': 'Retained composition belongs to another proposal'})
        if previous.get('status') == 'completed':
            report, record['study_root'] = previous, str(directory)
            break
        if (previous.get('error') or {}).get('type') != 'InterruptedError':
            return dict(record, study_root=str(directory), passed=False, error=previous.get('error'))
    if report is None:
        directory = base / f'a{len(_attempt_dirs(base)) + 1}'
        record['study_root'] = str(directory)
        guard.before_launch(4 * contract.LEGACY_QUALIFICATION_TIMEOUT_SECONDS)
        try:
            report = study60.run_study(directory, proposal, ledger, cancel_check=guard.watchdog(directory),
                                       model_snapshot=snapshot_models)
        except InterruptedError:
            raise
        except Exception as exc:
            path = directory / 'study-report.yaml'
            if path.is_file():
                record['retained_failed_report'] = str(path)
            return dict(record, passed=False, error={'type': type(exc).__name__, 'message': str(exc)[:2000]})
    directory = Path(record['study_root'])
    try:
        for case in ('baseline/direct', 'baseline/active', 's1/direct', 's1/active'):
            t1.verify_consumed_models(directory / case, snapshot_models)
    except (OSError, ValueError) as exc:
        return dict(record, passed=False, error={'type': type(exc).__name__, 'message': str(exc)[:2000]})
    cases = report.get('cases', [])
    proposal_case = next((c for c in cases if c['case_id'] == 's1'), None)
    record.update(status=report.get('status'), proposal_bound=report.get('proposal') == proposal,
                  complete_S_relative_error=proposal_case['composition']['complete_S_relative_error'] if proposal_case else None,
                  tolerance_relative=study60.COMPOSITION_RELATIVE_TOLERANCE,
                  receipt_ids=[c['native_solvers'] for c in cases],
                  passed=bool(report.get('status') == 'completed' and proposal_case and proposal_case['composition']['passed']
                              and report.get('proposal') == proposal))
    return record


def _native_verification(out, ado, control, *, repo_root, model_root, guard):
    """Durable per-pair ledger: 2 fresh best-point runs + up to 8 composition launches, reused, never reset."""
    binding = verification_binding(ado, control, out)
    root = Path(binding['verification_root'])
    ledger_root = root / 'ledger'
    allocation = contract.stage_allocation('verify', binding['verify_campaign_id'], binding['created_at'])
    if not (ledger_root / 'ado.sqlite3').exists():
        ledger_root.mkdir(parents=True, exist_ok=True)
        CampaignLedger(ledger_root, allocation)
    ledger = CampaignLedger(ledger_root)
    base = {'ledger': str(ledger_root), 'binding': binding}
    if ledger.allocation != allocation:
        return dict(base, status='blocked', checks=[], blocker='verification ledger allocation differs from its binding')
    drift = t1.compare_snapshot(ado['root'], ado['campaign']['snapshot'], repo_root=repo_root, model_root=model_root)
    if drift:
        return dict(base, status='blocked', checks=[], blocker='source_or_model_drift', drift=drift)
    if any(e['status'] == 'running' for e in ledger.snapshot()['executions']):
        return dict(base, status='blocked', checks=[], blocker='a verification receipt is still running')
    blocked = charged_interruptions(root, ledger, binding['verify_campaign_id'])
    if blocked:
        # No retry slack in the reviewed program: a charged interruption ends the stage.
        usage = ledger.snapshot()
        return dict(base, status='blocked_interrupted', checks=[], interrupted_attempts=blocked,
                    blocker='a charged verification attempt was interrupted; the stage never relaunches',
                    allocation=usage['allocation'], counts=usage['counts'], feeds_back_into_search=False)
    snapshot_models = ado['root'] / 'snapshot' / 'models'
    groups = {}
    for name, view in (('ado', ado), ('control', control)):
        best_id = view['status']['best_trial_id']
        if best_id:
            trial = view['trials'][best_id]
            groups.setdefault(trial['point_key'], []).append((name, trial))
    checks, interrupted = [], None
    try:
        for key in sorted(groups):
            members = groups[key]
            for check in (_fresh_check, _composition_check):
                try:
                    if check is _fresh_check:
                        checks.append(check(root, ledger, binding['verify_campaign_id'], members, snapshot_models, guard))
                    else:
                        checks.append(check(root, ledger, members, snapshot_models, guard))
                except InterruptedError:
                    raise
                except Exception as exc:  # retained as a failed, gated diagnostic
                    checks.append({'kind': 'fresh_best_point' if check is _fresh_check else 'independent_direct_vs_composed',
                                   'arms': [n for n, _ in members], 'point_key': key, 'passed': False,
                                   'status_detail': 'blocked', 'error': {'type': type(exc).__name__,
                                                                         'message': str(exc)[:2000]}})
    except InterruptedError as exc:
        interrupted = str(exc)
    usage = ledger.snapshot()
    blocked = charged_interruptions(root, ledger, binding['verify_campaign_id'])
    if blocked:
        status = 'blocked_interrupted'
    elif interrupted:
        status = 'interrupted'
    elif not checks:
        status = 'not_applicable'
    else:
        status = 'completed' if all(c.get('passed') for c in checks) else 'failed'
    return dict(base, status=status, interrupted=interrupted, interrupted_attempts=blocked,
                allocation=usage['allocation'], counts=usage['counts'],
                receipts=[{k: e.get(k) for k in ('id', 'family', 'case', 'status', 'elapsed_seconds')}
                          for e in usage['executions']],
                checks=checks, feeds_back_into_search=False,
                unused_budget={f: usage['allocation']['families'][f] - usage['counts'].get(f, 0)
                               for f in usage['allocation']['families']})


# ----- CLI -----------------------------------------------------------------------
def _print(value):
    sys.stdout.write(yaml_io.dumps(value, sort_keys=False))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='circuit_t1_ado', description=__doc__.split('\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    init = commands.add_parser('init', help='freeze a new arm (snapshot, campaign, ledger); no launch')
    init.add_argument('--arm', choices=contract.ARMS, required=True)
    init.add_argument('--pair', required=True)
    init.add_argument('--root', required=True)
    init.add_argument('--id')
    init.add_argument('--model', default=contract.DEFAULT_MODEL)
    init.add_argument('--endpoint', default=contract.DEFAULT_ENDPOINT)
    init.add_argument('--native-timeout', type=int, default=contract.NATIVE_TIMEOUT_SECONDS)
    readiness = commands.add_parser('readiness', help='read-only admission checks for an arm, or --host before init')
    target = readiness.add_mutually_exclusive_group(required=True)
    target.add_argument('--root')
    target.add_argument('--host', action='store_true')
    readiness.add_argument('--model', default=contract.DEFAULT_MODEL)
    for name, text in (('run', 'run or resume one arm'), ('status', 'derived arm status')):
        command = commands.add_parser(name, help=text)
        command.add_argument('--root', required=True)
    pilot = commands.add_parser('smoke', help='three-launch native smoke in its own ledger')
    pilot.add_argument('--root', required=True)
    pilot.add_argument('--deadline-seconds', type=float)
    reconcile = commands.add_parser('reconcile', help='explicit crash-window resolution; no launch')
    reconcile.add_argument('--root', required=True)
    reconcile.add_argument('--reason', required=True)
    comparison = commands.add_parser('compare', help='paired report; native checks only with --native-verification')
    comparison.add_argument('--ado-root', required=True)
    comparison.add_argument('--control-root', required=True)
    comparison.add_argument('--out', required=True)
    comparison.add_argument('--native-verification', action='store_true')
    comparison.add_argument('--deadline-seconds', type=float)
    args = parser.parse_args(argv)
    try:
        if args.command == 'init':
            campaign = init_campaign(args.root, arm=args.arm, pair_id=args.pair, campaign_id=args.id, model=args.model,
                                     endpoint=args.endpoint, native_timeout_seconds=args.native_timeout)
            _print({'initialized': campaign['id'], 'arm': campaign['arm'], 'root': str(Path(args.root).resolve()),
                    'allocation': campaign['allocation'], 'budget': contract.budget_arithmetic(campaign),
                    'native_launched': False})
        elif args.command == 'readiness':
            result = host_readiness(model=args.model) if args.host else arm_readiness(args.root)
            _print(result)
            return 0 if result['ready'] else 1
        elif args.command == 'run':
            result = run_arm(args.root)
            _print(result)
            return 0 if result['derived_status'] in ('completed', 'paused') else 1
        elif args.command == 'status':
            _print(arm_status(args.root))
        elif args.command == 'smoke':
            result = smoke(args.root, deadline_seconds=args.deadline_seconds)
            _print(result)
            return 0 if result.get('passed') else 1
        elif args.command == 'reconcile':
            _print(reconcile_arm(args.root, args.reason))
        elif args.command == 'compare':
            result = compare(args.ado_root, args.control_root, args.out, native_verification=args.native_verification,
                             deadline_seconds=args.deadline_seconds)
            _print(result)
            return 0 if result['status'] == 'completed' else 1
    except (ArmBlocked, FileExistsError, FileNotFoundError, ValueError, RuntimeError) as exc:
        _print({'error': type(exc).__name__, 'message': str(exc)})
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
