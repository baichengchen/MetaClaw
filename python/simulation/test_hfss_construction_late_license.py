"""Fake-only post-preflight admission: no checkout, PyAEDT or native launch."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import pytest

from adapters.hfss_construction import late_license as late

NOW = datetime(2026, 9, 7, 15, 30, tzinfo=timezone.utc)
WORKER = {'pid': 20, 'creation_time': 1000.0, 'executable': 'C:/runtime/python.exe'}
ROOT = {'pid': 10, 'creation_time': 900.0, 'executable': 'C:/runtime/python.exe'}


def worker(identity):
    return identity == WORKER


def controller(identity):
    return identity == ROOT


@pytest.fixture
def exchange():
    ready = late.make_ready(run_id='cbfq-fake', manifest_sha256='a'*64, runner_sha256='b'*64,
        nonce='c'*64, worker=WORKER, controller=ROOT, assert_worker=worker, bulk_preflight_verified=True)
    gate = {'schema': 'metaclaw.hfss_v242_powershell_license_gate/2.0', 'encoding': 'metaclaw.hfss-native-yaml/3', 'success': True,
        'run_binding': {'run_id': ready['run_id'], 'input_sha256': ready['manifest_sha256'],
                        'runner_sha256': ready['runner_sha256']},
        'checkouts': [{'feature': name, 'ready': True, 'exit_code': 0, 'out_record_present': True,
                      'feature_record_present': True, 'error_text_present': False}
                     for name in ('electronics_desktop', 'elec_solve_hfss')],
        'client_release_verified': True, 'post_probe_client_processes': [],
        'launch_before_utc': (NOW+timedelta(seconds=120)).isoformat()}
    approval = late.make_approval(ready, gate, expected=ready, assert_worker=worker,
                                  assert_controller=controller, now=NOW)
    return ready, approval, gate


class Clock:
    def __init__(self): self.elapsed = 0
    def monotonic(self): return self.elapsed
    def sleep(self, seconds): self.elapsed += seconds
    def utcnow(self): return NOW+timedelta(seconds=self.elapsed)


def waiting(exchange, *, clock=None, **kwargs):
    ready, approval, gate = exchange
    clock = clock or Clock()
    arguments = dict(read_response=lambda: (approval, gate), assert_worker=worker,
        assert_controller=controller, claim_launch=lambda result: True, stopped=lambda: False,
        monotonic=clock.monotonic, sleep=clock.sleep, utcnow=clock.utcnow)
    arguments.update(kwargs)
    return late.wait_for_approval(ready, **arguments)


def test_fresh_exchange_still_has_no_native_or_training_admission(exchange):
    claims = []
    result = waiting(exchange, claim_launch=lambda r: (claims.append(r) or True))
    assert result['fresh_gate_accepted'] is True
    assert result['native_launched'] is result['training_admitted'] is False
    assert claims == [result]


@pytest.mark.parametrize('field,value', [
    ('nonce', 'd'*64), ('manifest_sha256', 'd'*64), ('runner_sha256', 'd'*64),
    ('run_id', 'another-run'), ('purpose', 'solve'), ('native_launched', True)])
def test_root_refuses_another_ready_request(exchange, field, value):
    ready, _, _ = exchange
    changed = deepcopy(ready); changed[field] = value
    with pytest.raises(ValueError):
        late.validate_ready(changed, expected=ready, assert_worker=worker)


@pytest.mark.parametrize('field,value', [
    ('nonce', 'd'*64), ('request_sha256', 'd'*64), ('license_sha256', 'd'*64),
    ('native_launched', 0), ('protocol', 'another-protocol')])
def test_worker_refuses_replayed_or_changed_approval(exchange, field, value):
    ready, approval, gate = exchange
    changed = deepcopy(approval); changed[field] = value
    with pytest.raises(ValueError):
        late.accept_approval(ready, changed, gate, assert_worker=worker,
                             assert_controller=controller, now=NOW)


def test_integer_false_cannot_impersonate_native_state(exchange):
    ready, _, _ = exchange
    ready['native_launched'] = 0
    with pytest.raises(ValueError, match='must not have launched'):
        late.validate_ready(ready, expected=ready, assert_worker=worker)


@pytest.mark.parametrize('identity', [
    {'pid': True, 'creation_time': 1000, 'executable': 'python'},
    {'pid': 20, 'creation_time': float('nan'), 'executable': 'python'},
    {'pid': 20, 'creation_time': 1000, 'executable': ''}])
def test_incomplete_process_identity_cannot_request_a_gate(identity):
    with pytest.raises(ValueError):
        late.make_ready(run_id='fake', manifest_sha256='a'*64, runner_sha256='b'*64,
            nonce='c'*64, worker=identity, controller=ROOT, assert_worker=lambda _: True,
            bulk_preflight_verified=True)


def test_bulk_preflight_must_be_positive_before_checkout_request():
    with pytest.raises(ValueError, match='Bulk preflight'):
        late.make_ready(run_id='fake', manifest_sha256='a'*64, runner_sha256='b'*64,
            nonce='c'*64, worker=WORKER, controller=ROOT, assert_worker=worker,
            bulk_preflight_verified=1)


@pytest.mark.parametrize('mutation', ['feature', 'release', 'expired'])
def test_root_requires_current_complete_gate(exchange, mutation):
    ready, _, gate = exchange
    if mutation == 'feature': gate['checkouts'].pop()
    if mutation == 'release': gate['client_release_verified'] = False
    if mutation == 'expired': gate['launch_before_utc'] = NOW.isoformat()
    with pytest.raises(RuntimeError):
        late.make_approval(ready, gate, expected=ready, assert_worker=worker,
                           assert_controller=controller, now=NOW)


def test_controller_pid_reuse_cannot_be_hidden_by_good_receipts(exchange):
    with pytest.raises(RuntimeError, match='process assertion'):
        waiting(exchange, assert_controller=lambda _: False)


def test_absent_owner_assertion_is_not_success(exchange):
    with pytest.raises(RuntimeError, match='process assertion'):
        waiting(exchange, assert_worker=lambda _: None)


def test_wait_is_bounded_and_does_not_request_a_license(exchange):
    clock = Clock()
    with pytest.raises(TimeoutError):
        waiting(exchange, clock=clock, read_response=lambda: None, timeout=1)
    assert clock.elapsed == 1


def test_pending_response_can_become_one_exact_approval(exchange):
    clock = Clock(); ready, approval, gate = exchange
    def response(): return None if clock.elapsed < 0.5 else (approval, gate)
    assert waiting(exchange, clock=clock, read_response=response)['fresh_gate_accepted'] is True
    assert clock.elapsed == 0.5


def test_invalid_response_is_not_silently_retried(exchange):
    calls = []
    def response(): calls.append(True); return {}
    with pytest.raises(ValueError, match='Malformed'):
        waiting(exchange, read_response=response)
    assert len(calls) == 1


def test_slow_approval_read_cannot_exceed_wait_deadline(exchange):
    clock = Clock(); _, approval, gate = exchange
    def response(): clock.sleep(2); return approval, gate
    with pytest.raises(TimeoutError, match='Approval read'):
        waiting(exchange, clock=clock, read_response=response, timeout=1)


def test_launch_claim_is_durable_and_single_use(exchange):
    claims = []
    def claim(result):
        if claims: return False
        claims.append(result); return True
    waiting(exchange, claim_launch=claim)
    with pytest.raises(RuntimeError, match='single-use'):
        waiting(exchange, claim_launch=claim)
    assert len(claims) == 1


def test_gate_that_expires_during_claim_cannot_reach_native(exchange):
    clock = Clock(); ready, _, gate = exchange
    gate['launch_before_utc'] = (NOW+timedelta(seconds=1)).isoformat()
    approval = late.make_approval(ready, gate, expected=ready, assert_worker=worker,
                                  assert_controller=controller, now=NOW)
    def claim(_): clock.sleep(2); return True
    with pytest.raises(RuntimeError, match='expired'):
        waiting((ready, approval, gate), clock=clock, claim_launch=claim)


def test_cancellation_during_claim_remains_cancelled(exchange):
    state = {'stop': False}
    def claim(_): state['stop'] = True; return True
    with pytest.raises(RuntimeError, match='cancelled after launch claim'):
        waiting(exchange, claim_launch=claim, stopped=lambda: state['stop'])


@pytest.mark.parametrize('timeout', [0, 121, True, float('inf')])
def test_wait_cannot_disable_or_extend_the_admission_bound(exchange, timeout):
    with pytest.raises(ValueError, match='Bounded wait'):
        waiting(exchange, timeout=timeout)
