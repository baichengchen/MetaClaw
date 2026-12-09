"""Domain plug-in feedback execution within ADO's existing persistent architecture.

Domain adapters supply physical admission, metrics and the existing local model
client. This controller supplies no alternative optimizer or candidate heuristic.
It commits every proposal/evaluation before asking the model to continue.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Protocol

from .persistence import ArtifactStore, timestamp


DEFAULT_FEEDBACK_FAILURE_STATUSES = frozenset({'rejected_geometry', 'model_limit_violation'})


class FeedbackDomain(Protocol):
    def readiness(self) -> dict: ...
    def baseline(self) -> dict: ...
    def deliberate_perturbation(self, baseline: dict) -> dict: ...
    def propose(self, parent: dict, history: list[dict], round_index: int, repair: str | None) -> tuple[dict, dict]: ...
    def compile(self, parent: dict, proposal: dict) -> dict: ...
    def evaluate(self, candidate: dict, *, fresh: bool = False) -> dict: ...
    def rank(self, evaluation: dict) -> tuple: ...
    def verification(self, baseline: dict, finalists: list[dict]) -> dict: ...
    def cancelled(self) -> bool: ...
    # Optional opt-in declarations (legacy domains omit both):
    # feedback_failure_statuses: set of ineligible evaluation statuses that
    #   still complete a feedback round instead of failing the campaign.
    # search_exhausted() -> dict | None: typed normal exhaustion checked before
    #   a new round; the campaign then verifies with its actual round count.


def _declared_statuses(domain):
    declared = getattr(domain, 'feedback_failure_statuses', None)
    if declared is None:
        return None
    if (not isinstance(declared, (set, frozenset, list, tuple)) or not declared
            or any(type(item) is not str or not item for item in declared)):
        raise ValueError('Declared feedback failure statuses must be a nonempty set of strings')
    return frozenset(declared)


class FeedbackController:
    """Bounded proposal/evaluation/feedback mode for non-antenna ADO domains."""
    def __init__(self, store: ArtifactStore, campaign: dict, domain: FeedbackDomain):
        self.store, self.campaign, self.domain = store, deepcopy(campaign), domain
        self.id = campaign['id']
        self.proposal_attempt_limit = getattr(domain, 'maximum_proposal_attempts', 3)
        if type(self.proposal_attempt_limit) is not int or not 1 <= self.proposal_attempt_limit <= 3:
            raise ValueError('Integer domain proposal attempt limit from1to3 required')
        declared = _declared_statuses(domain)
        self.feedback_failure_statuses = DEFAULT_FEEDBACK_FAILURE_STATUSES if declared is None else declared
        try:
            self.state = store.get(self.id)
            if self.state['campaign'] != self.campaign:
                raise ValueError('Resume requires the exact frozen campaign')
            # Old generic campaigns used three attempts. A domain may reduce
            # this limit, but cannot silently change it across durable resume.
            if self.state.get('proposal_attempt_limit', 3) != self.proposal_attempt_limit:
                raise ValueError('Resume requires the original proposal attempt limit')
            # Declared statuses persist as a sorted list; legacy states carry none.
            retained = self.state.get('feedback_failure_statuses')
            if retained != (None if declared is None else sorted(declared)):
                raise ValueError('Resume requires the original feedback failure statuses')
        except KeyError:
            self.state = dict(id=self.id,schema='ado.domain-feedback/1',campaign=self.campaign,
                proposal_attempt_limit=self.proposal_attempt_limit,
                status='created',phase='readiness',rounds=[],candidates=[],evaluations=[],
                baseline_id=None,selected_id=None,best_feasible_id=None,stagnant_rounds=0,
                live_feedback_rounds=0,pending=None,verification=None,error=None)
            if declared is not None:
                self.state['feedback_failure_statuses'] = sorted(declared)
            self._save('created')

    def _search_exhausted(self):
        """Opt-in typed normal exhaustion; never an invented evaluation."""
        hook = getattr(self.domain, 'search_exhausted', None)
        if hook is None:
            return None
        record = hook()
        if record is None:
            return None
        if not isinstance(record, dict) or not isinstance(record.get('reason'), str) or not record['reason']:
            raise ValueError('Typed domain exhaustion requires an explicit reason')
        return dict(deepcopy(record), recorded_at=timestamp(),
                    live_feedback_rounds=self.state['live_feedback_rounds'],
                    next_round_index=len(self.state['rounds'])+1)

    def _save(self, operation):
        self.state = self.store.save('domain_campaign',self.state,self.state.get('revision'),operation)

    def _candidate(self, identity):
        return next(c for c in self.state['candidates'] if c['id']==identity)

    def _evaluation(self, identity):
        return next(e for e in reversed(self.state['evaluations']) if e['candidate_id']==identity)

    def _select(self):
        eligible = [e for e in self.state['evaluations'] if e.get('eligible') is True]
        eligible.sort(key=self.domain.rank)
        self.state['selected_id'] = eligible[0]['candidate_id'] if eligible else None
        feasible = [e for e in eligible if e['metrics']['feasible']]
        self.state['best_feasible_id'] = feasible[0]['candidate_id'] if feasible else None

    def _evaluate(self, candidate, *, fresh=False):
        retry=self.state.get('retry_operation')
        if retry:
            if retry.get('kind')!='evaluation' or retry.get('candidate_id')!=candidate['id']:
                raise ValueError('Explicit retry does not match this physical candidate')
            fresh=retry.get('fresh',False)
            self.state['retry_operation']=None
        if not any(c['id']==candidate['id'] for c in self.state['candidates']):
            self.state['candidates'].append(candidate)
        self.state['pending'] = {'kind':'evaluation','candidate_id':candidate['id'],'fresh':fresh}
        self._save('evaluation_reserved')
        result = self.domain.evaluate(candidate,fresh=fresh)
        if result.get('candidate_id') != candidate['id']:
            raise ValueError('Evaluation belongs to another physical candidate')
        self.state['evaluations'].append(result)
        self.state['pending'] = None
        self._select()
        self._save('evaluation_recorded')
        return result

    def _initial_evaluation(self,source,factory):
        existing=[c for c in self.state['candidates'] if c.get('proposal_source')==source]
        if len(existing)>1:raise ValueError('Ambiguous prior physical candidates require explicit reconciliation')
        candidate=existing[0] if existing else factory()
        retry=self.state.get('retry_operation') or {}
        if retry.get('kind')=='evaluation' and retry.get('candidate_id')==candidate['id']:
            return candidate,self._evaluate(candidate)
        results=[e for e in self.state['evaluations'] if e['candidate_id']==candidate['id']]
        if results:return candidate,results[-1]
        if existing and (self.state.get('retry_operation') or {}).get('candidate_id')!=candidate['id']:
            raise ValueError('Unfinished physical evaluation requires an exact explicit retry')
        return candidate,self._evaluate(candidate)

    def run(self):
        if self.state['status'] == 'completed':
            return self.state
        if self.state['pending']:
            # Never silently relabel or replay an uncertain native invocation.
            self.state.update(status='interrupted',error='An unfinished external operation requires explicit reconciliation')
            self._save('interrupted_operation_retained')
            return self.state
        self.state.update(status='running',error=None)
        self._save('started_or_resumed')
        try:
            readiness = self.domain.readiness()
            if not readiness.get('ready'):
                self.state.update(status='blocked',error='; '.join(readiness.get('blockers', ['Domain qualification incomplete'])))
                self._save('readiness_blocked')
                return self.state
            if not self.state['baseline_id']:
                self.state['phase']='baseline'
                baseline,result=self._initial_evaluation('physical_baseline',self.domain.baseline)
                if not result.get('eligible'):
                    raise RuntimeError('Baseline is not physically/numerically eligible')
                self.state['baseline_id']=baseline['id']
                self._save('baseline_completed')
            baseline=self._candidate(self.state['baseline_id'])
            if not self.state.get('perturbation_completed'):
                _,result=self._initial_evaluation('deliberate_geometry_perturbation',
                    lambda:self.domain.deliberate_perturbation(baseline))
                if not result.get('eligible'):
                    raise RuntimeError('Deliberate physical perturbation did not qualify')
                verify=getattr(self.domain,'verify_perturbation',None)
                if verify is not None:
                    self.state['geometry_causality']=verify(self._evaluation(baseline['id']),result)
                self.state['perturbation_completed']=True
                self._save('geometry_causality_verified')
            settings=self.campaign['search']
            completed=sum(bool(row.get('completed_at')) for row in self.state['rounds'])
            if completed!=self.state['live_feedback_rounds']:
                raise ValueError('Completed physical rounds differ from the retained feedback count')
            while self.state['live_feedback_rounds'] < settings['maximum_rounds']:
                if self.state.get('exhaustion'):
                    break
                if self.domain.cancelled():
                    self.state.update(status='cancelled',phase='cancelled')
                    self._save('cancelled');return self.state
                self.state['phase']='live_ado_feedback'
                unfinished=[row for row in self.state['rounds'] if not row.get('completed_at')]
                if len(unfinished)>1:raise ValueError('Multiple unfinished rounds require explicit reconciliation')
                if unfinished:
                    row=unfinished[0]
                    if row is not self.state['rounds'][-1]:raise ValueError('Unfinished round is not the current round')
                else:
                    exhausted=self._search_exhausted()
                    if exhausted is not None:
                        self.state['exhaustion']=exhausted
                        self._save('search_exhausted')
                        break
                    row=dict(index=len(self.state['rounds'])+1,started_at=timestamp(),
                        parent_id=self.state['selected_id'],proposals=[],evaluation_ids=[])
                    self.state['rounds'].append(row)
                    self._save('round_started');row=self.state['rounds'][-1]
                parent=self._candidate(row['parent_id'])
                old_key=self.domain.rank(self._evaluation(parent['id']))
                index=row['index']-1
                retry=self.state.get('retry_operation')
                if retry and retry.get('kind')=='evaluation':
                    if row.get('candidate_id',retry['candidate_id'])!=retry['candidate_id']:
                        raise ValueError('Retry candidate differs from the unfinished round')
                    row['candidate_id']=retry['candidate_id']
                result=None
                if row.get('candidate_id'):
                    candidate=self._candidate(row['candidate_id'])
                    results=[e for e in self.state['evaluations'] if e['candidate_id']==candidate['id']]
                    if retry:result=self._evaluate(candidate)
                    elif results:result=results[-1]
                    else:raise ValueError('Unfinished round evaluation requires explicit reconciliation')
                repair=next((p.get('rejection') for p in reversed(row['proposals']) if p.get('rejection')),None)
                attempts=row.get('model_attempts',len(row['proposals']))
                if type(attempts) is not int or not 0 <= attempts <= self.proposal_attempt_limit:
                    raise ValueError('Retained attempts exceed the original proposal attempt limit')
                for attempt in range(attempts,self.proposal_attempt_limit) if result is None else ():
                    retry=self.state.get('retry_operation')
                    if retry:
                        if retry.get('kind')!='model' or retry.get('round')!=index+1:
                            raise ValueError('Explicit retry differs from the unfinished model round')
                        self.state['retry_operation']=None
                    row=self.state['rounds'][-1];row['model_attempts']=attempt+1
                    self.state['pending']={'kind':'model','round':index+1,'attempt':attempt+1}
                    self._save('model_reserved')
                    proposal,receipt=self.domain.propose(parent,self.state['evaluations'],index,repair)
                    row=self.state['rounds'][-1]
                    row['proposals'].append(dict(proposal=proposal,receipt=receipt))
                    self.state['pending']=None
                    try:
                        candidate=self.domain.compile(parent,proposal)
                        if any(c['parameters']==candidate['parameters'] for c in self.state['candidates']):
                            raise ValueError('Repeated physical candidate; propose a fresh legal edit')
                    except ValueError as exc:
                        repair=str(exc);row['proposals'][-1]['rejection']=repair
                        self._save('proposal_rejected')
                        # _save round-trips the whole state, so retain its current row.
                        row=self.state['rounds'][-1]
                        continue
                    row['candidate_id']=candidate['id']
                    # _evaluate commits this row, candidate and pending token
                    # together before any external numerical work starts.
                    result=self._evaluate(candidate)
                    break
                if result is None:
                    raise RuntimeError(f'ado_model_or_contract_failed: {self.proposal_attempt_limit} bounded proposal attempts rejected')
                row=self.state['rounds'][-1]
                if result['id'] not in row['evaluation_ids']:row['evaluation_ids'].append(result['id'])
                if not result.get('eligible') and result.get('status') not in self.feedback_failure_statuses:
                    raise RuntimeError('Native infrastructure or numerical qualification failed')
                row.update(completed_at=timestamp(),feedback_consumed_from=[e['id'] for e in self.state['evaluations'][:-1]])
                self.state['live_feedback_rounds'] += 1
                new_key=self.domain.rank(self._evaluation(self.state['selected_id']))
                # Significant improvement uses the first differing ranking term.
                changed=next((float(a)-float(b) for a,b in zip(old_key,new_key) if a!=b),0.0)
                if changed > settings['improvement_resolution']:
                    self.state['stagnant_rounds']=0
                else:
                    self.state['stagnant_rounds']+=1
                self._save('feedback_round_completed')
                if (self.state['live_feedback_rounds'] >= settings['minimum_live_rounds']
                        and self.state['stagnant_rounds'] >= settings['stagnation_rounds']):
                    break
            # Only a recorded typed exhaustion may finish below the minimum; the
            # actual completed-round count is retained, never rounded up.
            if self.state['live_feedback_rounds']<settings['minimum_live_rounds'] and not self.state.get('exhaustion'):
                raise RuntimeError('Minimum completed physical feedback rounds have not been reached')
            self.state['phase']='final_verification';self._save('verification_started')
            ranked=sorted((e for e in self.state['evaluations'] if e.get('eligible')),key=self.domain.rank)
            ids=[]
            for e in ranked:
                if e['candidate_id'] not in ids and e['candidate_id']!=baseline['id']:
                    ids.append(e['candidate_id'])
            finalists=[self._candidate(i) for i in ids[:settings['maximum_finalists']]]
            operation=dict(kind='verification',baseline_id=baseline['id'],finalist_ids=[c['id'] for c in finalists])
            retry=self.state.get('retry_operation')
            if retry and retry!=operation:raise ValueError('Explicit retry differs from the bound final verification')
            self.state.update(retry_operation=None,pending=operation)
            self._save('verification_reserved')
            self.state['verification']=self.domain.verification(baseline,finalists)
            self.state.update(status='completed',phase='completed',pending=None)
            self._save('campaign_completed')
        except Exception as exc:
            self.state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
            self._save('campaign_failed')
            raise
        return self.state
